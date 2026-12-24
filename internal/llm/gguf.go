package llm

// GGUF loading: one downloaded .gguf file carries the config (typed
// metadata), the tokenizer (embedded vocab, merges, and pre-tokenizer
// tag), and the weights, so -model pointed at one runs a llama.cpp
// checkpoint with no other files. Weights dequantize to float32 on the way out of the
// container and then requantize through the same -q8/-q4 path as the
// safetensors loader. llama.cpp's converter permutes the attention q/k
// projections into interleaved rope order for the llama architecture
// only (its ROPE_NORM style; qwen2 stays half-split NEOX), so for llama
// checkpoints the permutation is undone here and the half-split RoPE
// code sees HF row order.

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"runtime/debug"
	"strings"
	"sync"
	"time"

	tensai "github.com/mattn/tensai"
	"github.com/mattn/tensai/encoding/gguf"
	"github.com/mattn/tensai/quant"
	"github.com/mattn/tensai/tokenizer"
)

// ggufTokenizer rebuilds a tokenizer.json from the metadata llama.cpp
// embeds and hands it to the tokenizer package's parser.
func ggufTokenizer(g *gguf.File) (*tokenizer.Tokenizer, error) {
	switch model, _ := g.String("tokenizer.ggml.model"); model {
	case "gpt2":
	case "llama": // SentencePiece: Gemma and the Llama-2 family
		return ggufSPMTokenizer(g)
	case "gemma4":
		return ggufSPMBPETokenizer(g)
	default:
		return nil, fmt.Errorf("unsupported tokenizer model %q", model)
	}
	tokens := g.Strings("tokenizer.ggml.tokens")
	if tokens == nil {
		return nil, fmt.Errorf("gguf has no embedded tokenizer")
	}
	merges := g.Strings("tokenizer.ggml.merges")
	types := g.Ints("tokenizer.ggml.token_type")

	pre, _ := g.String("tokenizer.ggml.pre")
	var preJSON string
	switch pre {
	case "smollm":
		preJSON = `{"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"ByteLevel","use_regex":true}]}`
	case "qwen2", "llama-bpe", "llama3", "smaug-bpe", "deepseek-r1-qwen":
		preJSON = `{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}`
	case "qwen35", "qwen4":
		// Qwen2's split with the word run taking combining marks and
		// numbers one digit at a time.
		preJSON = `{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}`
	case "k2-horizon":
		// Llama 3's split with the word run widened to take combining
		// marks and the zero-width joiners along with the letters.
		preJSON = `{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}|\\p{M}|\\u200C|\\u200D)+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}`
	case "gpt-4o", "inkling2":
		preJSON = `{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))*((?=[\\p{L}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))+((?=[\\p{L}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}`
	case "gpt-2", "olmo", "":
		preJSON = `{"type":"ByteLevel","use_regex":true}`
	default:
		return nil, fmt.Errorf("unsupported pre-tokenizer tag %q", pre)
	}

	vocab := make(map[string]int, len(tokens))
	for id, t := range tokens {
		vocab[t] = id
	}
	var specials []tokenizer.AddedToken
	for id, n := range types {
		// Type 3 marks control tokens (<|im_start|> and friends), type
		// 4 user-defined added tokens (Qwen3's <think> tags).
		if (n == 3 || n == 4) && id < len(tokens) {
			specials = append(specials, tokenizer.AddedToken{ID: id, Content: tokens[id]})
		}
	}
	t, err := tokenizer.NewBPE(vocab, merges, specials, json.RawMessage(preJSON))
	if err == nil && (pre == "qwen4" || pre == "inkling2") {
		// Qwen4 and Muse Glimmer (inkling2) were trained tiktoken-style: a
		// pre-token the vocabulary holds whole is never merged up to.
		t.SetIgnoreMerges(true)
	}
	return t, err
}

// ggufSPMBPETokenizer builds Gemma 4's tokenizer: SentencePiece
// normalization -- spaces to U+2581, no byte encoding -- over BPE merges.
// The token types say which tokens are matched verbatim rather than
// merged, which matters here beyond the turn markers: the vocabulary
// spells ordinary tokens like <div> and <=> the same way.
func ggufSPMBPETokenizer(g *gguf.File) (*tokenizer.Tokenizer, error) {
	tokens := g.Strings("tokenizer.ggml.tokens")
	if tokens == nil {
		return nil, fmt.Errorf("gguf has no embedded tokenizer")
	}
	merges := g.Strings("tokenizer.ggml.merges")
	if merges == nil {
		return nil, fmt.Errorf("gguf spm-bpe tokenizer has no merges")
	}
	types64 := g.Ints("tokenizer.ggml.token_type")
	if types64 == nil {
		return nil, fmt.Errorf("gguf spm-bpe tokenizer has no token types")
	}
	if len(tokens) != len(types64) {
		return nil, fmt.Errorf("gguf has %d tokens but %d token types", len(tokens), len(types64))
	}
	types := make([]int32, len(types64))
	for i, v := range types64 {
		types[i] = int32(v)
	}
	// llama.cpp defaults SentencePiece space-prefixing on when the key is
	// absent; Gemma 4 writes an explicit false.
	pre := true
	if v, ok := g.KV("tokenizer.ggml.add_space_prefix"); ok {
		pre, _ = v.(bool)
	}
	return tokenizer.NewSPMBPE(tokens, merges, types, pre)
}

// unpermuteRows reverses llama.cpp's rope interleave on a projection's
// output rows: gguf row (head, i, s) moves back to HF row (head, s, i).
func unpermuteRows(m *tensai.Matrix, heads int) {
	dim := m.Rows / heads
	half := dim / 2
	out := make([]float32, len(m.Data))
	for h := 0; h < heads; h++ {
		for s := 0; s < 2; s++ {
			for i := 0; i < half; i++ {
				src := (h*dim + i*2 + s) * m.Cols
				dst := (h*dim + s*half + i) * m.Cols
				copy(out[dst:dst+m.Cols], m.Data[src:src+m.Cols])
			}
		}
	}
	m.Data = out
}

func unpermuteVec(v []float32, heads int) []float32 {
	if v == nil || heads == 0 {
		return v
	}
	m := &tensai.Matrix{Rows: len(v), Cols: 1, Data: v}
	unpermuteRows(m, heads)
	return m.Data
}

// repackQ8 copies a Q8_0 tensor's blocks — laid out [out, in] with one
// f16 scale per 32 input values — into columns [colOff, colOff+out) of a
// transposed Q8GMatrix, integer work only: the weights never pass through
// float32. colMap permutes output rows on the way in (the llama-family
// q/k rope unpermutation).
func repackQ8(dst *quant.Q8GMatrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 32
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*34:]
			dst.Scale[dst.TableIndex(b, j)] = gguf.Float16(binary.LittleEndian.Uint16(blk))
			var sum int32
			for i := 0; i < 32; i++ {
				w := int8(blk[2+i])
				dst.Q[dst.Index(b*32+i, j)] = w
				sum += int32(w)
			}
			dst.ColSum64[dst.TableIndex(b, j)] = 64 * sum
		}
	}
}

// repackQ4 copies a Q4_0 tensor's blocks — [out, in] with an f16 scale
// and 32 offset-binary nibbles apiece (low nibbles first, then high) —
// into columns [colOff, colOff+out) of a transposed Group-32 Q4Matrix.
// The nibble encoding matches tensai's exactly, so this is integer work
// plus one f16 widen per block.
func repackQ4(dst *quant.Q4Matrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 32
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*18:]
			dst.Scale[dst.TableIndex(b, j)] = gguf.Float16(binary.LittleEndian.Uint16(blk))
			for l := 0; l < 16; l++ {
				q := blk[2+l]
				iLo := b*32 + l
				iHi := b*32 + l + 16
				dst.Q[dst.Index(iLo, j)] |= (q & 0x0F) << (4 * (iLo % 2))
				dst.Q[dst.Index(iHi, j)] |= (q >> 4) << (4 * (iHi % 2))
			}
		}
	}
}

// repackQ50 copies a Q5_0 tensor's blocks — [out, in] with an f16 scale,
// a 32-bit high-bit plane, and 32 offset-binary five-bit values apiece —
// into columns of a transposed Group-32 Q8GMatrix: the 5-bit values
// (offset removed they span -16..15) widen losslessly to int8.
func repackQ50(dst *quant.Q8GMatrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 32
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*22:]
			dst.Scale[dst.TableIndex(b, j)] = gguf.Float16(binary.LittleEndian.Uint16(blk))
			qh := binary.LittleEndian.Uint32(blk[2:])
			var sum int32
			for i := 0; i < 16; i++ {
				q := blk[6+i]
				lo := int8(uint8(q&0x0F)|uint8(qh>>i<<4&0x10)) - 16
				hi := int8(uint8(q>>4)|uint8(qh>>(i+12)&0x10)) - 16
				dst.Q[dst.Index(b*32+i, j)] = lo
				dst.Q[dst.Index(b*32+i+16, j)] = hi
				sum += int32(lo) + int32(hi)
			}
			dst.ColSum64[dst.TableIndex(b, j)] = 64 * sum
		}
	}
}

// repackQ504 narrows a Q5_0 tensor into a transposed Group-32 symmetric
// Q4Matrix: each five-bit value rounds to half its magnitude on the
// nibble grid and the scale doubles, losing one bit of weight precision
// with pure integer work.
func repackQ504(dst *quant.Q4Matrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 32
	nib := func(v int) uint8 {
		if v >= 0 {
			v++
		} else {
			v--
		}
		v /= 2
		if v > 7 {
			v = 7
		}
		return uint8(v + 8)
	}
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*22:]
			dst.Scale[dst.TableIndex(b, j)] = 2 * gguf.Float16(binary.LittleEndian.Uint16(blk))
			qh := binary.LittleEndian.Uint32(blk[2:])
			for i := 0; i < 16; i++ {
				q := blk[6+i]
				lo := int(uint8(q&0x0F)|uint8(qh>>i<<4&0x10)) - 16
				hi := int(uint8(q>>4)|uint8(qh>>(i+12)&0x10)) - 16
				iLo, iHi := b*32+i, b*32+i+16
				dst.Q[dst.Index(iLo, j)] |= nib(lo) << (4 * (iLo % 2))
				dst.Q[dst.Index(iHi, j)] |= nib(hi) << (4 * (iHi % 2))
			}
		}
	}
}

// ggufSPMTokenizer builds a SentencePiece tokenizer from the embedded
// vocabulary, scores, and token types.
func ggufSPMTokenizer(g *gguf.File) (*tokenizer.Tokenizer, error) {
	tokens := g.Strings("tokenizer.ggml.tokens")
	if tokens == nil {
		return nil, fmt.Errorf("gguf has no embedded tokenizer")
	}
	scores := g.Floats("tokenizer.ggml.scores")
	if scores == nil {
		return nil, fmt.Errorf("gguf spm tokenizer has no scores")
	}
	types64 := g.Ints("tokenizer.ggml.token_type")
	types := make([]int32, len(types64))
	for i, v := range types64 {
		types[i] = int32(v)
	}
	// llama.cpp defaults SentencePiece space-prefixing on when the key is
	// absent (Phi-3, the Llama-2 family); Gemma writes an explicit false.
	pre := true
	if v, ok := g.KV("tokenizer.ggml.add_space_prefix"); ok {
		pre, _ = v.(bool)
	}
	return tokenizer.NewSPM(tokens, scores, types, pre)
}

// kScaleMin unpacks the is-th 6-bit scale and min from a K-quant
// super-block's twelve packed bytes.
func kScaleMin(is int, q []byte) (sc, mn uint8) {
	if is < 4 {
		return q[is] & 63, q[is+4] & 63
	}
	return q[is+4]&0x0F | q[is-4]>>6<<4, q[is+4]>>4 | q[is]>>6<<4
}

// q4kShared reports whether every super-block of a Q4_K tensor repeats
// one scale and one min across its eight sub-groups, as Muse Glimmer's
// INT4 files do. A tensor quantized the usual way fails on its first
// block or so.
func q4kShared(raw []byte) bool {
	for ; len(raw) >= 144; raw = raw[144:] {
		q := raw[4:16]
		sc, mn := kScaleMin(0, q)
		// The packing of eight equal pairs, see kScaleMin.
		s, m, l := sc|sc>>4<<6, mn|mn>>4<<6, sc&0x0F|mn<<4
		for i := 0; i < 4; i++ {
			if q[i] != s || q[4+i] != m || q[8+i] != l {
				return false
			}
		}
	}
	return true
}

// repackQ4K copies a Q4_K tensor's super-blocks — [out, in] with eight
// 32-value sub-groups per 256, each carrying a 6-bit scale and min
// against two f16 super-factors — into columns of a transposed Group-32
// min-form Q4Matrix. Nibbles copy raw; the per-group scale and min pairs
// round to packed bfloat16, the only lossy step (~0.2% on the tables).
// A Group-256 destination keeps one pair a super-block, for tensors that
// pass q4kShared.
func repackQ4K(dst *quant.Q4Matrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 256
	per := 256 / dst.Group
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*144:]
			d := gguf.Float16(binary.LittleEndian.Uint16(blk))
			dmin := gguf.Float16(binary.LittleEndian.Uint16(blk[2:]))
			scales := blk[4:16]
			qs := blk[16:144]
			for is := 0; is < per; is++ {
				sc, mn := kScaleMin(is, scales)
				g := b*per + is
				dst.ScaleMin[dst.TableIndex(g, j)] = quant.PackScaleMin(d*float32(sc), dmin*float32(mn))
			}
			for c := 0; c < 4; c++ {
				for l := 0; l < 32; l++ {
					q := qs[32*c+l]
					iLo := b*256 + 64*c + l
					iHi := iLo + 32
					dst.Q[dst.Index(iLo, j)] |= (q & 0x0F) << (4 * (iLo % 2))
					dst.Q[dst.Index(iHi, j)] |= (q >> 4) << (4 * (iHi % 2))
				}
			}
		}
	}
}

// packQ4K repacks Q4_K tensors that share an input width into one
// min-form Q4Matrix, their outputs side by side. perms, when not nil,
// holds each tensor's row permutation for unpermuteMap.
func packQ4K(f *gguf.File, names []string, perms []int) (*qmat, error) {
	// One scale a super-block needs an eighth of the table, 17% less
	// memory for a decode step to read.
	group, in, total := 256, 0, 0
	raws, outs := make([][]byte, len(names)), make([]int, len(names))
	for i, name := range names {
		_, shape, _ := f.Info(name)
		_, raw, err := f.RawTensor(name)
		if err != nil {
			return nil, err
		}
		raws[i], outs[i], in = raw, shape[0], shape[1]
		total += outs[i]
		if group == 256 && !q4kShared(raw) {
			group = 32
		}
	}
	dst := quant.NewQ4Matrix(in, total, group, true)
	off := 0
	for i, raw := range raws {
		perm := 0
		if perms != nil {
			perm = perms[i]
		}
		repackQ4K(dst, raw, outs[i], in, off, unpermuteMap(outs[i], perm))
		off += outs[i]
	}
	return qmatQ4(dst), nil
}

// repackQ6K copies a Q6_K tensor's super-blocks — [out, in] with sixteen
// 16-value sub-groups per 256, each carrying an int8 scale against one
// f16 super-factor — into columns of a transposed Group-16 Q8GMatrix.
// The 6-bit values land in int8 exactly (they span ±32 after the offset),
// so only the per-group scale table touches floats.
func repackQ6K(dst *quant.Q8GMatrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 256
	var q [256]int8
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*210:]
			sc := blk[192:208]
			d := gguf.Float16(binary.LittleEndian.Uint16(blk[208:]))
			decodeQ6K(blk, &q)
			for is := 0; is < 16; is++ {
				var sum int32
				for k, w := range q[is*16 : is*16+16] {
					dst.Q[dst.Index(b*256+is*16+k, j)] = w
					sum += int32(w)
				}
				g := b*16 + is
				dst.Scale[dst.TableIndex(g, j)] = d * float32(int8(sc[is]))
				dst.ColSum64[dst.TableIndex(g, j)] = 64 * sum
			}
		}
	}
}

// decodeQ6K unpacks one 210-byte Q6_K super-block's 256 6-bit values
// (offset removed, scales not applied) into q.
func decodeQ6K(blk []byte, q *[256]int8) {
	ql := blk[:128]
	qh := blk[128:192]
	for n := 0; n < 256; n += 128 {
		qln := ql[n/2 : n/2+64]
		qhn := qh[n/4 : n/4+32]
		for l := 0; l < 32; l++ {
			q[n+l] = int8(qln[l]&0x0F|qhn[l]>>0&3<<4) - 32
			q[n+l+32] = int8(qln[l+32]&0x0F|qhn[l]>>2&3<<4) - 32
			q[n+l+64] = int8(qln[l]>>4|qhn[l]>>4&3<<4) - 32
			q[n+l+96] = int8(qln[l+32]>>4|qhn[l]>>6&3<<4) - 32
		}
	}
}

// repackQ6K4 narrows a Q6_K tensor — sixteen contiguous 16-value
// sub-groups per 256, each with an int8 scale against one f16
// super-factor — into columns of a transposed Group-32 min-form
// Q4Matrix, the same shape the Q4_K repack produces. Each pair of
// sub-groups renormalizes onto [0, 15] against its own span, losing at
// most two bits of weight precision, and the values stream straight
// from the mmap'd blocks — no float tensor is ever materialized. Used
// when -q4 asks for a 4-bit runtime; -q8 keeps all six bits via
// repackQ6K. (A Group-16 destination would preserve slightly more, but
// folding every 16 rows costs ~25% of decode throughput.)
func repackQ6K4(dst *quant.Q4Matrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 256
	var q [256]int8
	var v [32]float32
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*210:]
			sc := blk[192:208]
			d := gguf.Float16(binary.LittleEndian.Uint16(blk[208:]))
			decodeQ6K(blk, &q)
			for p := 0; p < 8; p++ {
				t1 := d * float32(int8(sc[2*p]))
				t2 := d * float32(int8(sc[2*p+1]))
				for k, w := range q[p*32 : p*32+16] {
					v[k] = t1 * float32(w)
				}
				for k, w := range q[p*32+16 : p*32+32] {
					v[16+k] = t2 * float32(w)
				}
				vmin, vmax := v[0], v[0]
				for _, w := range v[1:] {
					vmin, vmax = min(vmin, w), max(vmax, w)
				}
				g := b*8 + p
				// Quantize against the bfloat16-rounded pair the kernel
				// will unpack, so the rounding lands on the nibble choice
				// rather than stacking onto the reconstruction.
				packed := quant.PackScaleMin((vmax-vmin)/15, -vmin)
				dst.ScaleMin[dst.TableIndex(g, j)] = packed
				scale, mn := quant.UnpackScaleMin(packed)
				if scale == 0 {
					continue
				}
				inv := 1 / scale
				for k, w := range v {
					n := (w+mn)*inv + 0.5
					if n < 0 {
						n = 0
					} else if n > 15 {
						n = 15
					}
					gi := b*256 + p*32 + k
					dst.Q[dst.Index(gi, j)] |= uint8(n) << (4 * (gi % 2))
				}
			}
		}
	}
}

// decodeQ4K unpacks one 144-byte Q4_K super-block's 256 unsigned 4-bit
// values (scales not applied) into q.
func decodeQ4K(blk []byte, q *[256]uint8) {
	qs := blk[16:144]
	for c := 0; c < 4; c++ {
		for l := 0; l < 32; l++ {
			w := qs[32*c+l]
			q[64*c+l] = w & 0x0F
			q[64*c+l+32] = w >> 4
		}
	}
}

// repackQ4K8 requantizes a Q4_K tensor into columns of a transposed
// Group-32 Q8GMatrix, the -q8 counterpart of repackQ4K: the int8 grid is
// eight times finer than the stored nibbles, so the round trip costs
// well under the source's own quantization step.
func repackQ4K8(dst *quant.Q8GMatrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 256
	var q [256]uint8
	var v [32]float32
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*144:]
			d := gguf.Float16(binary.LittleEndian.Uint16(blk))
			dmin := gguf.Float16(binary.LittleEndian.Uint16(blk[2:]))
			scales := blk[4:16]
			decodeQ4K(blk, &q)
			for is := 0; is < 8; is++ {
				sc, mn := kScaleMin(is, scales)
				s, m := d*float32(sc), dmin*float32(mn)
				var amax float32
				for k, w := range q[is*32 : is*32+32] {
					v[k] = s*float32(w) - m
					amax = max(amax, v[k], -v[k])
				}
				g := b*8 + is
				s8 := amax / 127
				dst.Scale[dst.TableIndex(g, j)] = s8
				if s8 == 0 {
					continue
				}
				inv := 1 / s8
				var sum int32
				for k, w := range v {
					f := w * inv
					if f >= 0 {
						f += 0.5
					} else {
						f -= 0.5
					}
					n := int8(f)
					sum += int32(n)
					dst.Q[dst.Index(b*256+is*32+k, j)] = n
				}
				dst.ColSum64[dst.TableIndex(g, j)] = 64 * sum
			}
		}
	}
}

// decodeQ5K unpacks one 176-byte Q5_K super-block's 256 unsigned 5-bit
// values (scales not applied) into q.
func decodeQ5K(blk []byte, q *[256]uint8) {
	qh := blk[16:48]
	qs := blk[48:]
	u1, u2 := uint8(1), uint8(2)
	for j := 0; j < 256; j += 64 {
		qn := qs[j/2 : j/2+32]
		for l := 0; l < 32; l++ {
			hi1, hi2 := uint8(0), uint8(0)
			if qh[l]&u1 != 0 {
				hi1 = 16
			}
			if qh[l]&u2 != 0 {
				hi2 = 16
			}
			q[j+l] = qn[l]&0x0F | hi1
			q[j+32+l] = qn[l]>>4 | hi2
		}
		u1 <<= 2
		u2 <<= 2
	}
}

// repackQ5K8 requantizes a Q5_K tensor — eight 32-value sub-groups per
// 256, each with a 6-bit scale and min like Q4_K but five value bits —
// into columns of a transposed Group-32 Q8GMatrix. The int8 grid is four
// times finer than the stored five-bit one, so the round trip costs well
// under the source's own quantization step, and the values stream from
// the mmap'd blocks without materializing a float tensor. Used under
// -q8; -q4 narrows through repackQ5K4 instead.
func repackQ5K8(dst *quant.Q8GMatrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 256
	var q [256]uint8
	var v [32]float32
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*176:]
			d := gguf.Float16(binary.LittleEndian.Uint16(blk))
			dmin := gguf.Float16(binary.LittleEndian.Uint16(blk[2:]))
			scales := blk[4:16]
			decodeQ5K(blk, &q)
			for is := 0; is < 8; is++ {
				sc, mn := kScaleMin(is, scales)
				s, m := d*float32(sc), dmin*float32(mn)
				var amax float32
				for k, w := range q[is*32 : is*32+32] {
					v[k] = s*float32(w) - m
					amax = max(amax, v[k], -v[k])
				}
				g := b*8 + is
				s8 := amax / 127
				dst.Scale[dst.TableIndex(g, j)] = s8
				if s8 == 0 {
					continue
				}
				inv := 1 / s8
				var sum int32
				for k, w := range v {
					f := w * inv
					if f >= 0 {
						f += 0.5
					} else {
						f -= 0.5
					}
					n := int8(f)
					sum += int32(n)
					dst.Q[dst.Index(b*256+is*32+k, j)] = n
				}
				dst.ColSum64[dst.TableIndex(g, j)] = 64 * sum
			}
		}
	}
}

// repackQ5K4 narrows a Q5_K tensor into columns of a transposed Group-32
// min-form Q4Matrix: each sub-group's five-bit span renormalizes onto
// [0, 15] with integer rounding, losing at most one bit of weight
// precision, and only the packed scale/min pair touches floats.
func repackQ5K4(dst *quant.Q4Matrix, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 256
	var q [256]uint8
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*176:]
			d := gguf.Float16(binary.LittleEndian.Uint16(blk))
			dmin := gguf.Float16(binary.LittleEndian.Uint16(blk[2:]))
			scales := blk[4:16]
			decodeQ5K(blk, &q)
			for is := 0; is < 8; is++ {
				sc, mn := kScaleMin(is, scales)
				s, m := d*float32(sc), dmin*float32(mn)
				grp := q[is*32 : is*32+32]
				qlo, qhi := grp[0], grp[0]
				for _, w := range grp[1:] {
					qlo, qhi = min(qlo, w), max(qhi, w)
				}
				// w = s*q - m = s*(q-qref) + (s*qref - m): anchor the zero
				// nibble at the small end of the span (the large end when a
				// negative s flips it) and rescale the rest.
				qref, sgn := qlo, 1
				if s < 0 {
					qref, sgn = qhi, -1
				}
				span := int(qhi) - int(qlo)
				g := b*8 + is
				dst.ScaleMin[dst.TableIndex(g, j)] = quant.PackScaleMin(
					s*float32(sgn)*float32(span)/15, m-s*float32(qref))
				if span == 0 {
					continue
				}
				for k, w := range grp {
					nib := (sgn*(int(w)-int(qref))*30 + span) / (2 * span)
					gi := b*256 + is*32 + k
					dst.Q[dst.Index(gi, j)] |= uint8(nib) << (4 * (gi % 2))
				}
			}
		}
	}
}

// repackMXFP4 copies an MXFP4 tensor's blocks — [out, in] with one E8M0
// exponent and 32 FP4 codes apiece — into columns of a transposed
// MXFP4Matrix: the codes move verbatim, so the repack is exact.
func repackMXFP4(dst *quant.MXFP4Matrix, raw []byte, out, in, colOff int) {
	nb := in / 32
	for r := 0; r < out; r++ {
		j := colOff + r
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*17:]
			dst.Scale[dst.TableIndex(b, j)] = quant.MXFP4Scale(blk[0])
			var sum int32
			for i := 0; i < 16; i++ {
				q := blk[1+i]
				iLo, iHi := b*32+i, b*32+i+16
				dst.Q[dst.Index(iLo, j)] |= (q & 0x0F) << (4 * (iLo % 2))
				dst.Q[dst.Index(iHi, j)] |= (q >> 4) << (4 * (iHi % 2))
				sum += int32(quant.MXFP4Value(q&0x0F)) + int32(quant.MXFP4Value(q>>4))
			}
			dst.ColSum64[dst.TableIndex(b, j)] = 64 * sum
		}
	}
}

// repackPTQ1_0 copies a PTQ1_0 or PQ2_0 tensor's blocks -- laid out
// [out, in] with 128 trits under one f16 scale -- into columns [colOff,
// colOff+out) of a transposed TernaryMatrix. colMap permutes output
// rows on the way in.
func repackTernary(dst *quant.TernaryMatrix, typ string, raw []byte, out, in, colOff int, colMap func(int) int) {
	nb := in / 128
	bytes, decode := 28, gguf.DecodePTQ1_0
	if typ == "PQ2_0" {
		bytes, decode = 34, gguf.DecodePQ2_0
	}
	var w [128]int8
	for r := 0; r < out; r++ {
		j := colOff + r
		if colMap != nil {
			j = colOff + colMap(r)
		}
		for b := 0; b < nb; b++ {
			blk := raw[(r*nb+b)*bytes:]
			dst.Scale[dst.TableIndex(b, j)] = decode(blk[:bytes], &w)
			dst.SetGroup(b, j, &w)
		}
	}
}

// embedTable reads token embeddings from the file a row at a time,
// for a table too large to expand into float32.
type embedTable struct {
	f       rowSource
	name    string
	inverse *hadamard
}

// iqTypes maps the gguf names of the i-quants quant.IQMatrix multiplies
// as stored to their type ids.
var iqTypes = map[string]uint32{
	"IQ1_S": quant.IQ1S, "IQ1_M": quant.IQ1M,
	"IQ2_XXS": quant.IQ2XXS, "IQ2_XS": quant.IQ2XS, "IQ2_S": quant.IQ2S,
	"IQ3_XXS": quant.IQ3XXS, "IQ3_S": quant.IQ3S, "IQ4_XS": quant.IQ4XS,
}

// rowSource is a checkpoint that reads a tensor a few rows at a time:
// a gguf, or a safetensors file or set of shards.
type rowSource interface {
	TensorRows(name string, from, to int) (*tensai.Tensor, error)
}

// newEmbedTable reads rows from an open file, which stays open for the
// model's life: a gguf load hands over its own handle rather than the
// header being parsed a second time.
func newEmbedTable(src rowSource, name string) *embedTable {
	return &embedTable{f: src, name: name}
}

// row writes one token's embedding into dst, rotated back to the
// model's basis when the table stores rotated rows.
func (e *embedTable) row(token int, dst []float32) error {
	t, err := e.f.TensorRows(e.name, token, token+1)
	if err != nil {
		return err
	}
	copy(dst, t.Data)
	if e.inverse != nil {
		e.inverse.invert(dst)
	}
	return nil
}

// unpermuteMap returns the llama rope unpermutation as a row index map,
// or nil when heads is zero.
func unpermuteMap(rows, heads int) func(int) int {
	if heads == 0 {
		return nil
	}
	dim := rows / heads
	half := dim / 2
	return func(r int) int {
		h := r / dim
		c := r % dim
		return h*dim + (c%2)*half + c/2
	}
}

// headWidth is the model's head width, and ffRange how its feed-forward
// width is stated: one number, or the span a per-layer model varies over.
func headWidth(cfg config) int {
	if cfg.HeadDim != 0 {
		return cfg.HeadDim
	}
	return cfg.HiddenSize / cfg.Heads
}

func ffRange(cfg config) string {
	lo, hi := cfg.Intermediate, cfg.Intermediate
	for i, w := range cfg.FFPerLayer {
		if i == 0 {
			lo, hi = w, w
		}
		lo, hi = min(lo, w), max(hi, w)
	}
	if lo == hi {
		return fmt.Sprint(lo)
	}
	return fmt.Sprintf("%d-%d", lo, hi)
}

// blockShape sets the per-layer facts that derive from the config and
// architecture rather than from tensors, shared by the tensor load and
// the repack-cache path (which skips the tensors entirely).
func blockShape(b *qblock, cfg config, i int) {
	arch := cfg.ModelType
	// SmolLM3 skips RoPE on every fourth layer; the GGUF carries no
	// flag for it, matching llama.cpp's hardcoded rule.
	b.noPE = arch == "smollm3" && i%4 == 3
	switch arch {
	case "gemma3":
		// Five of every six layers attend over a sliding window
		// with the local rope base; the sixth is global. Sandwich
		// norms and the gelu-tanh gate round out the block. (The
		// converter already folds Gemma's +1 into norm weights.)
		b.geglu = true
		if (i+1)%6 != 0 {
			b.window = cfg.SlidingWin
			b.ropeTheta = 10000
		}
	case "gemma4":
		// Four of every five layers slide a window with the narrower
		// head and the local rope base; the fifth attends globally with
		// the wide head. The feed-forward width doubles halfway down.
		// Q and K carry their own norms, V is normalized without one,
		// and those norms set the scale the logits would otherwise get
		// from the head width.
		b.geglu = true
		b.vNorm = true
		b.unitQK = true
		b.ff = cfg.FFPerLayer[i]
		if len(cfg.KVPerLayer) == cfg.Layers {
			b.kvHeads = cfg.KVPerLayer[i]
		}
		if len(cfg.VFromK) == cfg.Layers {
			b.vFromK = cfg.VFromK[i]
		}
		b.headSz = cfg.HeadDim
		if cfg.SWAPattern[i] {
			b.window = cfg.SlidingWin
			b.ropeTheta = cfg.RopeThetaSWA
			b.headSz = cfg.HeadDimSWA
		}
		// Past KVFromStart a layer projects queries only and attends
		// against the last layer of its own kind that kept a cache.
		if i >= cfg.KVFromStart {
			b.kvShared = true
			b.kvFrom = cfg.KVFromStart - 1
			if cfg.SWAPattern[i] {
				b.kvFrom = cfg.KVFromStart - 2
			}
		}
	case "gpt-oss":
		// Even layers slide a 128-token window, the attention sinks
		// absorbing the mass that would have gone beyond it.
		if i%2 == 0 {
			b.window = cfg.SlidingWin
		}
	case "muse-glimmer":
		// Three of every four layers slide a window with RoPE; the fourth
		// attends globally with no positional encoding (NoPE). Post-attn
		// and post-FFN norms use post_norm_eps (1e-8) rather than
		// rms_norm_eps.
		b.postNormEps = cfg.PostNormEps
		if b.postNormEps == 0 {
			b.postNormEps = museDefaultPostNormEps
		}
		swa := (i+1)%4 != 0
		if i < len(cfg.SWAPattern) {
			swa = cfg.SWAPattern[i]
		}
		if swa {
			b.window = cfg.SlidingWin
			b.ropeTheta = cfg.RopeThetaSWA
		} else {
			b.noPE = true
		}
	}
	if cfg.NExpert > 0 {
		b.topK = cfg.NExpertUsed
		b.normTopK = arch == "qwen3moe" || arch == "qwen4exp"
		b.softmaxK = arch == "gpt-oss"
		b.oaiGLU = arch == "gpt-oss"
		b.experts = make([]expertFFN, cfg.NExpert)
	}
}

// loadGGUF builds the model and its tokenizer from a single .gguf file,
// quantizing each weight to `bits` (0 keeps float32) as it loads. With
// bits == 8 and direct set, tensors stored as Q8_0 repack straight into
// grouped-int8 matrices — no dequantize/requantize round trip, and finer
// (32-row) scales than the float path would produce. The GPU path has no
// grouped kernel yet, so -gpu passes direct=false.
// layoutName spells the quantized form a load produced. A gguf's own
// blocks repack straight into the grouped layout, while the requantized
// form goes through float32 for per-column scales; the two decode at
// different speeds, and which one a run gets depends on the gpu flag and
// on whether an earlier run left a requantized cache behind.
func layoutName(bits int, direct bool) string {
	if bits == 0 {
		return "float32"
	}
	if direct {
		return fmt.Sprintf("int%d, gguf blocks repacked", bits)
	}
	return fmt.Sprintf("int%d, requantized", bits)
}

func loadGGUF(path string, bits int, direct, keepIQ, cache bool, vlog io.Writer) (*qwen, *tokenizer.Tokenizer, error) {
	defer loadGC()()
	g, err := gguf.Open(path)
	if err != nil {
		return nil, nil, err
	}
	// The handle outlives the load when the embedding table reads
	// through it; the layers' pages are released as they repack.
	keep := false
	defer func() {
		if !keep {
			g.Close()
		}
	}()

	if st, err := os.Stat(path); err == nil {
		fmt.Fprintf(vlog, "reading %s (%.1f GiB)\n", path, float64(st.Size())/(1<<30))
	}
	arch, _ := g.String("general.architecture")
	switch arch {
	case "llama", "qwen2", "qwen3", "qwen35", "qwen4exp", "smollm3", "gemma3", "gemma4", "phi3", "qwen2moe", "qwen3moe", "gpt-oss", "k2-horizon", "muse-glimmer":
	case "modern-bert":
		return nil, nil, fmt.Errorf("%s is an embedding model, which turns text into vectors rather than generating it: use \"tensai embed\", or serve it for /v1/embeddings", path)
	default:
		return nil, nil, fmt.Errorf("unsupported architecture %q (this example speaks qwen2(+moe), qwen3(+moe), qwen35, qwen4exp, llama, smollm3, gemma3, gemma4, phi3, gpt-oss, k2-horizon, and muse-glimmer)", arch)
	}
	meta := func(key string) int64 {
		n, _ := g.Int(arch + "." + key)
		return n
	}
	if bits == BitsAuto {
		var why string
		bits, why = ggufBits(g)
		fmt.Fprintf(vlog, "width: int%d, %s\n", bits, why)
	}
	var cfg config
	cfg.ModelType = arch
	cfg.HiddenSize = int(meta("embedding_length"))
	cfg.Intermediate = int(meta("feed_forward_length"))
	cfg.Layers = int(meta("block_count"))
	cfg.Heads = int(meta("attention.head_count"))
	cfg.KVHeads = int(meta("attention.head_count_kv"))
	cfg.MaxPos = int(meta("context_length"))
	cfg.Vocab = int(meta("vocab_size"))
	cfg.HeadDim = int(meta("attention.key_length"))
	cfg.SlidingWin = int(meta("attention.sliding_window"))
	cfg.RMSEps, _ = g.Float(arch + ".attention.layer_norm_rms_epsilon")
	// K2-Horizon takes the RMS over groups of the row rather than the
	// whole of it (layernorm_num_groups); absent, the row is one group.
	cfg.NormGroups = int(meta("attention.group_norm_groups"))
	cfg.RopeTheta, _ = g.Float(arch + ".rope.freq_base")
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}
	if arch == "gemma4" {
		// gemma4 states several of its dimensions per layer, kv head
		// counts included, so it fills them in before the check below.
		if err := gemma4Config(g, &cfg); err != nil {
			return nil, nil, err
		}
	}
	if arch == "qwen35" {
		if err := qwen35Config(g, &cfg); err != nil {
			return nil, nil, err
		}
	}
	if arch == "qwen4exp" {
		if err := qwen4xConfig(g, &cfg); err != nil {
			return nil, nil, err
		}
	}
	if arch == "muse-glimmer" {
		if err := museGlimmerConfig(g, &cfg); err != nil {
			return nil, nil, err
		}
	}
	if cfg.HiddenSize == 0 || cfg.Layers == 0 || cfg.Heads == 0 || cfg.KVHeads == 0 {
		return nil, nil, fmt.Errorf("gguf is missing %s.* dimensions", arch)
	}
	if arch == "qwen2moe" || arch == "qwen3moe" || arch == "qwen4exp" || arch == "gpt-oss" {
		cfg.NExpert = int(meta("expert_count"))
		cfg.NExpertUsed = int(meta("expert_used_count"))
		// Older conversions omit the expert dims; the tensors carry them.
		if _, shape, ok := g.Info("blk.0.ffn_gate_exps.weight"); ok && len(shape) == 3 {
			cfg.MoeFF = shape[1]
		}
		if _, shape, ok := g.Info("blk.0.ffn_gate_shexp.weight"); ok {
			cfg.SharedFF = shape[0]
		}
		if cfg.NExpert == 0 || cfg.NExpertUsed == 0 || cfg.MoeFF == 0 {
			return nil, nil, fmt.Errorf("gguf is missing %s expert dimensions", arch)
		}
		// Qwen4's device path reads its weights from the file as stored,
		// so -gpu leaves the host copies in their direct form as well.
		if arch == "qwen4exp" && keepIQ {
			direct = true
		}
		if bits == 0 || !direct {
			return nil, nil, fmt.Errorf("%s needs -q8 or -q4 without -requant or -gpu (experts repack directly from the stored blocks)", arch)
		}
	}

	if typ, _ := g.String(arch + ".rope.scaling.type"); typ == "yarn" {
		cfg.YarnFactor, _ = g.Float(arch + ".rope.scaling.factor")
		cfg.YarnOrigCtx = int(meta("rope.scaling.original_context_length"))
		cfg.YarnBetaFast, _ = g.Float(arch + ".rope.scaling.yarn_beta_fast")
		cfg.YarnBetaSlow, _ = g.Float(arch + ".rope.scaling.yarn_beta_slow")
	}

	// Some models are stock blocks speaking their own turn markers; the
	// embedded chat template gives them away — DeepSeek's R1 distills
	// (qwen2/llama) and the Mistral instruct line (llama).
	tpl, _ := g.String("tokenizer.chat_template")
	cfg.ChatTemplate = tpl
	if strings.Contains(tpl, "<｜User｜>") {
		cfg.ChatStyle = "deepseek"
	} else if strings.Contains(tpl, "[INST]") {
		cfg.ChatStyle = "mistral"
	}
	if cfg.Vocab == 0 {
		// Phi-3 files omit vocab_size; the load gate's lm-head estimate
		// reads it off the embedding instead.
		if _, shape, ok := g.Info("token_embd.weight"); ok {
			cfg.Vocab = shape[0]
		}
	}
	if rd := int(meta("rope.dimension_count")); rd != 0 {
		hs := cfg.HiddenSize / cfg.Heads
		if cfg.HeadDim != 0 {
			hs = cfg.HeadDim
		}
		if rd != hs && arch != "qwen35" && arch != "qwen4exp" {
			return nil, nil, fmt.Errorf("partial rotary (%d of %d dims) is not supported", rd, hs)
		}
		cfg.PartialRotary = float64(rd) / float64(hs)
	}

	fmt.Fprintf(vlog, "%s: %d layers, hidden %d, %d heads over %d kv, head %d, ff %s, ctx %d, vocab %d\n",
		arch, cfg.Layers, cfg.HiddenSize, cfg.Heads, cfg.KVHeads, headWidth(cfg),
		ffRange(cfg), cfg.MaxPos, cfg.Vocab)
	tokStart := time.Now()
	tok, err := ggufTokenizer(g)
	if err != nil {
		return nil, nil, err
	}
	tokKind, _ := g.String("tokenizer.ggml.model")
	fmt.Fprintf(vlog, "tokenizer: %s, built in %v\n", tokKind, time.Since(tokStart).Round(time.Millisecond))

	tensor := func(name string) *tensai.Tensor {
		t, err := g.Tensor(name)
		if err != nil {
			panic(err)
		}
		return t
	}
	vecOpt := func(name string) []float32 {
		t, err := g.Tensor(name)
		if err != nil {
			return nil
		}
		return t.Data
	}
	// Projection weights arrive [out, in] like HF's; transpose for the
	// matvec and quantize immediately so the float32 copy dies here.
	trans := func(name string, unpermute int) *tensai.Matrix {
		m, err := tensor(name).Matrix()
		if err != nil {
			panic(err)
		}
		if unpermute > 0 {
			unpermuteRows(m, unpermute)
		}
		return m.T()
	}
	quantize := func(w *tensai.Matrix) (*tensai.Matrix, *qmat) {
		if bits == 0 {
			return w, nil
		}
		return nil, quantizeMat(w, bits)
	}
	lin := func(name string, unpermute int) (*tensai.Matrix, *qmat) {
		return quantize(trans(name, unpermute))
	}
	// allQ8 reports whether every named tensor is stored as Q8_0, the
	// precondition for the direct repack.
	allQ8 := func(names ...string) bool {
		if bits != 8 || !direct {
			return false
		}
		for _, name := range names {
			if typ, _, ok := g.Info(name); !ok || typ != "Q8_0" {
				return false
			}
		}
		return true
	}
	// allQ4 is the int4 twin of allQ8.
	allQ4 := func(names ...string) bool {
		if bits != 4 || !direct {
			return false
		}
		for _, name := range names {
			if typ, _, ok := g.Info(name); !ok || typ != "Q4_0" {
				return false
			}
		}
		return true
	}
	// allQ4K gates the Q4_K repacks: every tensor Q4_K with the input
	// dimension a whole number of 256-value super-blocks; the requested
	// bit width picks the destination (raw min-form int4 for -q4,
	// requantized int8 for -q8).
	allQ4K := func(names ...string) bool {
		if bits == 0 || !direct {
			return false
		}
		for _, name := range names {
			typ, shape, ok := g.Info(name)
			if !ok || typ != "Q4_K" || shape[1]%256 != 0 {
				return false
			}
		}
		return true
	}
	// allQ5K gates the Q5_K repacks; the requested bit width picks the
	// destination (requantized int8 for -q8, narrowed int4 for -q4).
	allQ5K := func(names ...string) bool {
		if bits == 0 || !direct {
			return false
		}
		for _, name := range names {
			typ, shape, ok := g.Info(name)
			if !ok || typ != "Q5_K" || shape[1]%256 != 0 {
				return false
			}
		}
		return true
	}
	// linDirect5K repacks Q5_K tensors: into a fused Group-32 Q8GMatrix
	// under -q8, or a Group-32 min-form Q4Matrix under -q4.
	linDirect5K := func(names []string, perms []int) *qmat {
		var outs []int
		var in int
		for _, name := range names {
			_, shape, _ := g.Info(name)
			outs = append(outs, shape[0])
			in = shape[1]
		}
		total := 0
		for _, o := range outs {
			total += o
		}
		if bits == 8 {
			dst := quant.NewQ8GMatrix(in, total, 0)
			colOff := 0
			for i, name := range names {
				_, raw, err := g.RawTensor(name)
				if err != nil {
					panic(err)
				}
				repackQ5K8(dst, raw, outs[i], in, colOff, unpermuteMap(outs[i], perms[i]))
				colOff += outs[i]
			}
			return qmatQ8G(dst)
		}
		dst := quant.NewQ4Matrix(in, total, 32, true)
		colOff := 0
		for i, name := range names {
			_, raw, err := g.RawTensor(name)
			if err != nil {
				panic(err)
			}
			repackQ5K4(dst, raw, outs[i], in, colOff, unpermuteMap(outs[i], perms[i]))
			colOff += outs[i]
		}
		return qmatQ4(dst)
	}
	// allQ6K gates the Q6_K repacks; the requested bit width picks the
	// destination (lossless int8 for -q8, narrowed int4 for -q4).
	allQ6K := func(names ...string) bool {
		if bits == 0 || !direct {
			return false
		}
		for _, name := range names {
			typ, shape, ok := g.Info(name)
			if !ok || typ != "Q6_K" || shape[1]%256 != 0 {
				return false
			}
		}
		return true
	}
	// linDirect6K repacks Q6_K tensors: into a fused Group-16 Q8GMatrix
	// under -q8 (int8 holds the 6-bit values exactly), or a Group-32
	// min-form Q4Matrix under -q4 (spans renormalized to nibbles).
	linDirect6K := func(names []string, perms []int) *qmat {
		var outs []int
		var in int
		for _, name := range names {
			_, shape, _ := g.Info(name)
			outs = append(outs, shape[0])
			in = shape[1]
		}
		total := 0
		for _, o := range outs {
			total += o
		}
		if bits == 8 {
			dst := quant.NewQ8GMatrix(in, total, 16)
			colOff := 0
			for i, name := range names {
				_, raw, err := g.RawTensor(name)
				if err != nil {
					panic(err)
				}
				repackQ6K(dst, raw, outs[i], in, colOff, unpermuteMap(outs[i], perms[i]))
				colOff += outs[i]
			}
			return qmatQ8G(dst)
		}
		dst := quant.NewQ4Matrix(in, total, 32, true)
		colOff := 0
		for i, name := range names {
			_, raw, err := g.RawTensor(name)
			if err != nil {
				panic(err)
			}
			repackQ6K4(dst, raw, outs[i], in, colOff, unpermuteMap(outs[i], perms[i]))
			colOff += outs[i]
		}
		return qmatQ4(dst)
	}
	// linDirect4K repacks Q4_K tensors into a fused min-form Q4Matrix
	// under -q4, or a fused Group-32 Q8GMatrix under -q8.
	linDirect4K := func(names []string, perms []int) *qmat {
		var outs []int
		var in int
		for _, name := range names {
			_, shape, _ := g.Info(name)
			outs = append(outs, shape[0])
			in = shape[1]
		}
		total := 0
		for _, o := range outs {
			total += o
		}
		if bits == 8 {
			dst := quant.NewQ8GMatrix(in, total, 0)
			colOff := 0
			for i, name := range names {
				_, raw, err := g.RawTensor(name)
				if err != nil {
					panic(err)
				}
				repackQ4K8(dst, raw, outs[i], in, colOff, unpermuteMap(outs[i], perms[i]))
				colOff += outs[i]
			}
			return qmatQ8G(dst)
		}
		q, err := packQ4K(g, names, perms)
		if err != nil {
			panic(err)
		}
		return q
	}
	// linDirect4 repacks Q4_0 tensors into a fused Group-32 Q4Matrix.
	linDirect4 := func(names []string, perms []int) *qmat {
		var outs []int
		var in int
		for _, name := range names {
			_, shape, _ := g.Info(name)
			outs = append(outs, shape[0])
			in = shape[1]
		}
		total := 0
		for _, o := range outs {
			total += o
		}
		dst := quant.NewQ4Matrix(in, total, 32, false)
		colOff := 0
		for i, name := range names {
			_, raw, err := g.RawTensor(name)
			if err != nil {
				panic(err)
			}
			repackQ4(dst, raw, outs[i], in, colOff, unpermuteMap(outs[i], perms[i]))
			colOff += outs[i]
		}
		return qmatQ4(dst)
	}
	// linDirect repacks one or more Q8_0 tensors into a fused grouped-int8
	// matrix, column ranges concatenated in order; perms maps each part's
	// output rows (nil for none).
	linDirect := func(names []string, perms []int) *qmat {
		var outs []int
		var in int
		for _, name := range names {
			_, shape, _ := g.Info(name)
			outs = append(outs, shape[0])
			in = shape[1]
		}
		total := 0
		for _, o := range outs {
			total += o
		}
		dst := quant.NewQ8GMatrix(in, total, 0)
		colOff := 0
		for i, name := range names {
			_, raw, err := g.RawTensor(name)
			if err != nil {
				panic(err)
			}
			repackQ8(dst, raw, outs[i], in, colOff, unpermuteMap(outs[i], perms[i]))
			colOff += outs[i]
		}
		return qmatQ8G(dst)
	}

	// allTernary reports whether every named tensor is a ternary
	// encoding, which always repacks directly: there is no width to
	// quantize it to, and expanding a 27B of them is not an option.
	allTernary := func(names ...string) bool {
		for _, name := range names {
			typ, shape, ok := g.Info(name)
			if !ok || (typ != "PTQ1_0" && typ != "PQ2_0") || shape[1]%128 != 0 {
				return false
			}
		}
		return true
	}
	linDirectT := func(names []string, perms []int) *qmat {
		var outs []int
		var in int
		for _, name := range names {
			_, shape, _ := g.Info(name)
			outs = append(outs, shape[0])
			in = shape[1]
		}
		total := 0
		for _, o := range outs {
			total += o
		}
		dst := quant.NewTernaryMatrix(in, total)
		colOff := 0
		for i, name := range names {
			typ, raw, err := g.RawTensor(name)
			if err != nil {
				panic(err)
			}
			repackTernary(dst, typ, raw, outs[i], in, colOff, unpermuteMap(outs[i], perms[i]))
			colOff += outs[i]
		}
		return qmatT(dst)
	}
	// allIQ reports whether every named tensor is an i-quant IQMatrix
	// multiplies as stored. Their types may differ: an Unsloth dynamic
	// mix fuses q, k and v of different widths, and each keeps its own.
	// Widening them instead would undo the point of the format — a
	// 1.56-bit weight costs eight bits at int8 and four and a half at
	// int4 — so they bypass the chosen width unless -requant asks.
	allIQ := func(names ...string) bool {
		if !keepIQ {
			return false
		}
		for _, name := range names {
			typ, shape, ok := g.Info(name)
			if !ok || iqTypes[typ] == 0 || len(shape) != 2 || shape[1]%256 != 0 {
				return false
			}
		}
		return true
	}
	// linDirectIQ keeps the tensors' blocks where the mapping holds them;
	// only rows a llama converter permuted are copied, into RoPE order.
	linDirectIQ := func(names []string, perms []int) *qmat {
		_, shape0, _ := g.Info(names[0])
		q, err := quant.NewIQMatrix(shape0[1])
		if err != nil {
			panic(err)
		}
		var src []iqRef
		for i, name := range names {
			typ, raw, err := g.RawTensor(name)
			if err != nil {
				panic(err)
			}
			_, shape, _ := g.Info(name)
			out, t := shape[0], iqTypes[typ]
			ref := iqRef{name: name}
			if m := unpermuteMap(out, perms[i]); m != nil {
				rb := len(raw) / out
				moved := make([]byte, len(raw))
				for r := 0; r < out; r++ {
					copy(moved[m(r)*rb:(m(r)+1)*rb], raw[r*rb:(r+1)*rb])
				}
				raw, ref = moved, iqRef{}
			}
			if err := q.Append(t, out, raw); err != nil {
				panic(fmt.Sprintf("%s: %v", name, err))
			}
			src = append(src, ref)
		}
		return qmatIQ(q, src)
	}
	// release lets the kernel drop a repacked tensor's pages, but not an
	// i-quant's: an IQMatrix multiplies straight out of the mapping, and
	// dropping its pages would only send the first token back to disk.
	release := func(name string) {
		if typ, _, ok := g.Info(name); ok && iqTypes[typ] == 0 {
			g.Release(name)
		}
	}
	// linDirectAuto picks the direct repack a fused weight group
	// qualifies for — stored blocks lining up with a runtime layout —
	// or nil when it must take the float detour.
	linDirectAuto := func(names []string, perms []int) *qmat {
		switch {
		case allTernary(names...):
			return linDirectT(names, perms)
		case allIQ(names...):
			return linDirectIQ(names, perms)
		case allQ8(names...):
			return linDirect(names, perms)
		case allQ4(names...):
			return linDirect4(names, perms)
		case allQ4K(names...):
			return linDirect4K(names, perms)
		case allQ5K(names...):
			return linDirect5K(names, perms)
		case allQ6K(names...):
			return linDirect6K(names, perms)
		}
		return nil
	}
	// A file in a rotated basis names the weights whose input the
	// transform applies to; each is wrapped as it is repacked, and
	// every name is checked off so an unapplied one is caught at load
	// rather than heard as noise.
	hspec, err := readHadamardSpec(g)
	if err != nil {
		return nil, nil, err
	}
	var rotMu sync.Mutex
	rotated := map[string]bool{}
	rotate := func(q *qmat, names []string) {
		if hspec == nil || !hspec.weights[names[0]] {
			for _, n := range names {
				if hspec != nil && hspec.weights[n] {
					panic(fmt.Sprintf("prism.hadamard: %s is rotated but is fused with %s, which is not", n, names[0]))
				}
			}
			return
		}
		h, err := hspec.forWidth(q.rows())
		if err != nil {
			panic(err)
		}
		rot := rotPlain
		if hspec.vGrouped && strings.HasSuffix(names[0], ".ssm_out.weight") && cfg.LinearKeyHeads != cfg.LinearValueHeads {
			h.perm = tiledToGrouped(cfg.LinearValueDim, cfg.LinearKeyHeads, cfg.LinearValueHeads/cfg.LinearKeyHeads)
			rot = rotGrouped
		}
		q.rotate(h, rot)
		rotMu.Lock()
		for _, n := range names {
			if !hspec.weights[n] {
				panic(fmt.Sprintf("prism.hadamard: %s is fused with rotated %s but is not rotated", n, names[0]))
			}
			rotated[n] = true
		}
		rotMu.Unlock()
	}
	linAuto := func(names []string, perms []int) (*tensai.Matrix, *qmat) {
		if q := linDirectAuto(names, perms); q != nil {
			rotate(q, names)
			return nil, q
		}
		if hspec != nil && hspec.weights[names[0]] {
			panic(fmt.Sprintf("prism.hadamard: %s is rotated but not stored ternary", names[0]))
		}
		var parts []*tensai.Matrix
		for i, name := range names {
			parts = append(parts, trans(name, perms[i]))
		}
		return quantize(hcat(parts))
	}

	// moeExpert repacks one expert's plane of the named 3D tensors —
	// [nExpert, out, in], each expert's slab contiguous — into a fused
	// quantized matrix, choosing the destination by the stored type the
	// way linDirectAuto does (Q8_0 stays int8 under either width).
	moeExpert := func(names []string, e int) *qmat {
		rowBytes := func(typ string, in int) int {
			switch typ {
			case "Q8_0":
				return in / 32 * 34
			case "Q4_0":
				return in / 32 * 18
			case "Q5_0":
				return in / 32 * 22
			case "MXFP4":
				return in / 32 * 17
			case "Q4_K":
				return in / 256 * 144
			case "Q5_K":
				return in / 256 * 176
			case "Q6_K":
				return in / 256 * 210
			}
			return 0
		}
		typ0, shape0, ok := g.Info(names[0])
		if !ok || len(shape0) != 3 {
			panic(fmt.Sprintf("moe: %s is not a 3D expert tensor", names[0]))
		}
		in := shape0[2]
		var outs []int
		total := 0
		// i-quant experts stay as stored, each tensor in its own type.
		iq := keepIQ && in%256 == 0
		for _, name := range names {
			typ, shape, ok := g.Info(name)
			iq = iq && ok && iqTypes[typ] != 0
			if !ok || (typ != typ0 && !iq) || shape[2] != in {
				panic(fmt.Sprintf("moe: %s disagrees with %s in type or shape", name, names[0]))
			}
			outs = append(outs, shape[1])
			total += shape[1]
		}
		if iq {
			q, err := quant.NewIQMatrix(in)
			if err != nil {
				panic(err)
			}
			var src []iqRef
			for i, name := range names {
				typ, raw, err := g.RawTensor(name)
				if err != nil {
					panic(err)
				}
				t := iqTypes[typ]
				size := outs[i] * in / 256 * quant.IQBlockBytes(t)
				if err := q.Append(t, outs[i], raw[e*size:(e+1)*size]); err != nil {
					panic(fmt.Sprintf("%s expert %d: %v", name, e, err))
				}
				src = append(src, iqRef{name: name, off: e * size})
			}
			return qmatIQ(q, src)
		}
		rb := rowBytes(typ0, in)
		if rb == 0 {
			panic(fmt.Sprintf("moe: expert tensor %s stored as %s is unsupported", names[0], typ0))
		}
		var q4 *quant.Q4Matrix
		var q8 *quant.Q8GMatrix
		var mx *quant.MXFP4Matrix
		var pack func(raw []byte, out, colOff int)
		switch {
		case typ0 == "MXFP4":
			mx = quant.NewMXFP4Matrix(in, total)
			pack = func(raw []byte, out, colOff int) { repackMXFP4(mx, raw, out, in, colOff) }
		case typ0 == "Q8_0":
			q8 = quant.NewQ8GMatrix(in, total, 0)
			pack = func(raw []byte, out, colOff int) { repackQ8(q8, raw, out, in, colOff, nil) }
		case typ0 == "Q4_0":
			q4 = quant.NewQ4Matrix(in, total, 32, false)
			pack = func(raw []byte, out, colOff int) { repackQ4(q4, raw, out, in, colOff, nil) }
		case typ0 == "Q5_0" && bits == 8:
			q8 = quant.NewQ8GMatrix(in, total, 0)
			pack = func(raw []byte, out, colOff int) { repackQ50(q8, raw, out, in, colOff, nil) }
		case typ0 == "Q5_0":
			q4 = quant.NewQ4Matrix(in, total, 32, false)
			pack = func(raw []byte, out, colOff int) { repackQ504(q4, raw, out, in, colOff, nil) }
		case typ0 == "Q4_K" && bits == 8:
			q8 = quant.NewQ8GMatrix(in, total, 0)
			pack = func(raw []byte, out, colOff int) { repackQ4K8(q8, raw, out, in, colOff, nil) }
		case typ0 == "Q4_K":
			q4 = quant.NewQ4Matrix(in, total, 32, true)
			pack = func(raw []byte, out, colOff int) { repackQ4K(q4, raw, out, in, colOff, nil) }
		case typ0 == "Q5_K" && bits == 8:
			q8 = quant.NewQ8GMatrix(in, total, 0)
			pack = func(raw []byte, out, colOff int) { repackQ5K8(q8, raw, out, in, colOff, nil) }
		case typ0 == "Q5_K":
			q4 = quant.NewQ4Matrix(in, total, 32, true)
			pack = func(raw []byte, out, colOff int) { repackQ5K4(q4, raw, out, in, colOff, nil) }
		case typ0 == "Q6_K" && bits == 8:
			q8 = quant.NewQ8GMatrix(in, total, 16)
			pack = func(raw []byte, out, colOff int) { repackQ6K(q8, raw, out, in, colOff, nil) }
		default: // Q6_K under -q4
			q4 = quant.NewQ4Matrix(in, total, 32, true)
			pack = func(raw []byte, out, colOff int) { repackQ6K4(q4, raw, out, in, colOff, nil) }
		}
		colOff := 0
		for i, name := range names {
			_, raw, err := g.RawTensor(name)
			if err != nil {
				panic(err)
			}
			pack(raw[e*rb*outs[i]:], outs[i], colOff)
			colOff += outs[i]
		}
		if mx != nil {
			return qmatMX(mx)
		}
		if q8 != nil {
			return qmatQ8G(q8)
		}
		return qmatQ4(q4)
	}

	// Only llama-converter architectures store q/k rows permuted
	// (llama.cpp's SmolLM3 and Muse Glimmer converters use NORM rope).
	qPerm, kPerm := 0, 0
	if arch == "llama" || arch == "smollm3" || arch == "muse-glimmer" {
		qPerm, kPerm = cfg.Heads, cfg.KVHeads
	}
	headSz := cfg.HiddenSize / cfg.Heads
	if cfg.HeadDim != 0 {
		headSz = cfg.HeadDim
	}
	// A valid repack cache stands in for the whole tensor load: the
	// weights map straight from the cache file as clean pages. A
	// ternary file caches under its own name whatever width was asked.
	ternary := allTernary("output.weight") || allTernary("token_embd.weight")
	if ternary {
		bits, direct = 0, true
	}
	// The repack cache does not hold Qwen4's hyper-connection and n-gram
	// weights yet, so a Qwen4 load always repacks.
	// i-quant tensors bypass the width unless -requant widens them; the
	// layout says so, since a speed quoted beside "int4" would otherwise
	// mislead.
	iqStored := false
	for _, name := range g.Names() {
		if typ, _, _ := g.Info(name); iqTypes[typ] != 0 {
			iqStored = true
			break
		}
	}
	useCache := cache && (bits != 0 || ternary) && arch != "qwen4exp"
	// -gpu keeps i-quants as stored over otherwise requantized weights, a
	// mix the requantized cache name does not tell apart from -requant.
	if iqStored && keepIQ && !direct {
		useCache = false
	}
	// Requantization's per-column scales decode materially faster than
	// the direct Q8_0 group scales. Once a user has paid its one-time
	// conversion cost, prefer that valid cache on ordinary -q8 runs too.
	// A missing, stale, or corrupt fast cache silently leaves the normal
	// direct-repack path unchanged.
	fmt.Fprintf(vlog, "repack cache: %s\n", map[bool]string{true: cachePath(path, bits, direct), false: "off"}[useCache])
	if useCache && direct && bits == 8 {
		fastPath := cachePath(path, bits, false)
		if m, err := loadWeightCache(fastPath, path, g, bits, false, cfg, headSz, hspec); err == nil {
			keep = true
			m.bits = bits
			fmt.Fprintf(os.Stderr, "using faster requantized cache: %s\n", fastPath)
			m.layout = layoutName(bits, false)
			return m, tok, nil
		}
	}
	layoutOf := func(direct bool) string {
		if iqStored && keepIQ {
			return layoutName(bits, direct) + " + i-quants as stored"
		}
		return layoutName(bits, direct)
	}
	cpath := cachePath(path, bits, direct)
	if useCache {
		if m, err := loadWeightCache(cpath, path, g, bits, direct, cfg, headSz, hspec); err == nil {
			keep = true
			m.bits = bits
			fmt.Fprintln(vlog, "weights mapped from the repack cache")
			m.layout = layoutOf(direct)
			if ternary {
				m.layout = "ternary"
			}
			return m, tok, nil
		} else if !os.IsNotExist(err) {
			fmt.Fprintf(os.Stderr, "repack cache unusable (%v); repacking\n", err)
		}
	}
	how := "requantizing through float32"
	if direct {
		how = "repacking the stored blocks"
	}
	into := fmt.Sprintf("int%d", bits)
	// A ternary file has no width to choose: its blocks repack as they
	// are, whatever the flags asked for.
	if ternary {
		how, into = "repacking the stored blocks", "ternary"
	}
	fmt.Fprintf(vlog, "%s into %s weights, %d layers over %d workers\n",
		how, into, cfg.Layers, min(runtime.NumCPU(), 8))
	repackStart := time.Now()
	m := &qwen{cfg: cfg, headSz: headSz, layout: layoutOf(direct), bits: bits}
	if ternary {
		m.layout = "ternary"
	}
	// The embedding table stays in the file and is read a row at a
	// time: a step needs one row, and a 262144-row table expanded to
	// float32 is a gigabyte in the cache and in memory for nothing.
	m.embedRows = newEmbedTable(g, "token_embd.weight")
	keep = true
	if hspec != nil && hspec.inverses["token_embd.weight"] {
		if m.embedRows.inverse, err = hspec.forWidth(cfg.HiddenSize); err != nil {
			return nil, nil, err
		}
	}
	var ropeFF []float32
	// Gemma scales embeddings by sqrt(hidden); embedScale does it per
	// token, since scaling the table would scale the tied lm head with
	// it. (gemma3 once scaled the table here: the direct repack read
	// the head from the stored blocks and never noticed, the
	// requantized path built it from the table and every logit came
	// out sqrt(hidden) times too large — the argmax it generates by
	// unchanged, the probabilities ask reads absurd.)
	if arch == "gemma4" {
		ropeFF = tensor("rope_freqs.weight").Data
		// Only the E-series carries per-layer embeddings; the dense
		// models state a width of zero and ship none of the tensors.
		if cfg.PLEDim > 0 {
			m.pleNorm = tensor("per_layer_proj_norm.weight").Data
			m.wPleIn, m.qPleIn = linAuto([]string{"per_layer_model_proj.weight"}, []int{0})
			m.ple, err = newPLETable(path, cfg)
			if err != nil {
				return nil, nil, err
			}
		}
	}
	m.blocks = make([]qblock, cfg.Layers)
	// Qwen4 has no output norm: the last hyper-connection mixer is it.
	var x4Block func(b *qblock, i int, p string)
	if arch == "qwen4exp" {
		x4Block, err = loadQwen4x(g, m, cfg, tensor, trans, linAuto, moeExpert)
		if err != nil {
			return nil, nil, err
		}
	} else {
		m.normW = tensor("output_norm.weight").Data
	}
	// Layers load concurrently, same as the safetensors path: dequantize,
	// transpose, and requantize are CPU-bound and independent per layer.
	var wg sync.WaitGroup
	sem := make(chan struct{}, min(runtime.NumCPU(), 8))
	stage := layerStage(cfg, headSz)
	// The lm head loads alongside the layers.
	wg.Add(1)
	go func() {
		defer wg.Done()
		defer release("output.weight")
		if _, _, ok := g.Info("output.weight"); ok {
			if q := linDirectAuto([]string{"output.weight"}, []int{0}); q != nil {
				rotate(q, []string{"output.weight"})
				m.qLmT = q
				return
			}
			lmStage := 3 * 4 * int64(cfg.Vocab) * int64(cfg.HiddenSize)
			got := loadGate.acquire(lmStage)
			defer loadGate.release(got)
			m.lmT, m.qLmT = lin("output.weight", 0)
			return
		}
		// Tied embedding: the quantized blocks repack directly too.
		if q := linDirectAuto([]string{"token_embd.weight"}, []int{0}); q != nil {
			m.qLmT = q
			return
		}
		// A tied table stored in a form with no direct repack goes
		// through float32 for the head alone.
		lmStage := 3 * 4 * int64(cfg.Vocab) * int64(cfg.HiddenSize)
		got := loadGate.acquire(lmStage)
		defer loadGate.release(got)
		em, err := tensor("token_embd.weight").Matrix()
		if err != nil {
			panic(err)
		}
		lmT := em.T()
		if bits == 0 {
			m.lmT = lmT
		} else {
			m.qLmT = quantizeMat(lmT, bits)
		}
	}()
	for i := range m.blocks {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			got := loadGate.acquire(stage)
			defer loadGate.release(got)
			b := &m.blocks[i]
			blockShape(b, cfg, i)
			p := fmt.Sprintf("blk.%d.", i)
			if x4Block != nil {
				x4Block(b, i, p)
				for _, name := range g.Names() {
					if strings.HasPrefix(name, p) {
						release(name)
					}
				}
				return
			}
			b.ln1 = tensor(p + "attn_norm.weight").Data
			if arch == "gpt-oss" {
				// gpt-oss names its pre-FFN norm the HF way; there is no
				// sandwich norm, so postAttn stays nil. Even layers slide
				// a 128-token window with the attention sinks absorbing
				// the mass that would have gone beyond it.
				b.ln2 = tensor(p + "post_attention_norm.weight").Data
				b.sinks = vecOpt(p + "attn_sinks.weight")
				b.bo = vecOpt(p + "attn_output.bias")
			} else {
				b.ln2 = vecOpt(p + "ffn_norm.weight")
				b.postAttn = vecOpt(p + "post_attention_norm.weight")
				b.postFFN = vecOpt(p + "post_ffw_norm.weight")
				if b.ln2 == nil && arch != "qwen35" {
					panic(fmt.Sprintf("%s: no ffn_norm.weight", p))
				}
			}
			b.qNorm = vecOpt(p + "attn_q_norm.weight")
			b.kNorm = vecOpt(p + "attn_k_norm.weight")
			if arch == "qwen35" {
				// The norm ahead of the feed-forward is named for what
				// it follows; there is no sandwich norm.
				b.ln2, b.postAttn = b.postAttn, nil
				if cfg.linearLayer(i) {
					b.delta = loadDeltaGGUF(cfg, p, tensor, trans, linAuto)
					b.wGU, b.qGU = linAuto([]string{p + "ffn_gate.weight", p + "ffn_up.weight"}, []int{0, 0})
					b.wDown, b.qDown = linAuto([]string{p + "ffn_down.weight"}, []int{0})
					for _, name := range g.Names() {
						if strings.HasPrefix(name, p) {
							release(name)
						}
					}
					return
				}
			}
			if _, _, ok := g.Info(p + "attn_qkv.weight"); ok {
				// Phi-3 ships q/k/v pre-fused in that order — the layout
				// the runtime wants, no permutation (NEOX rope).
				b.wQKV, b.qQKV = linAuto([]string{p + "attn_qkv.weight"}, []int{0})
			} else if b.kvShared {
				// A layer that attends against an earlier layer's cache
				// projects queries and nothing else.
				b.wQKV, b.qQKV = linAuto([]string{p + "attn_q.weight"}, []int{qPerm})
			} else if b.vFromK {
				// gemma4's larger models leave the value projection off
				// some layers and attend against the keys instead.
				b.wQKV, b.qQKV = linAuto(
					[]string{p + "attn_q.weight", p + "attn_k.weight"},
					[]int{qPerm, kPerm})
			} else {
				b.wQKV, b.qQKV = linAuto(
					[]string{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"},
					[]int{qPerm, kPerm, 0})
			}
			if arch == "gemma4" {
				if cfg.PLEDim > 0 {
					b.wPleGate, b.qPleGate = linAuto([]string{p + "inp_gate.weight"}, []int{0})
					b.wPleProj, b.qPleProj = linAuto([]string{p + "proj.weight"}, []int{0})
					b.plePost = tensor(p + "post_norm.weight").Data
				}
				b.outScale = vecOpt(p + "layer_output_scale.weight")
				if !cfg.SWAPattern[i] {
					b.ropeFF = ropeFF
				}
			}
			if _, _, ok := g.Info(p + "attn_gate.weight"); ok {
				b.wAttnGate, b.qAttnGate = linAuto([]string{p + "attn_gate.weight"}, []int{0})
			}
			b.wo, b.qo = linAuto([]string{p + "attn_output.weight"}, []int{0})
			switch {
			case cfg.NExpert > 0:
				b.router = trans(p+"ffn_gate_inp.weight", 0)
				b.routerBias = vecOpt(p + "ffn_gate_inp.bias")
				var gateB, upB, downB []float32
				if arch == "gpt-oss" {
					gateB = tensor(p + "ffn_gate_exps.bias").Data
					upB = tensor(p + "ffn_up_exps.bias").Data
					downB = tensor(p + "ffn_down_exps.bias").Data
				}
				for e := range b.experts {
					b.experts[e].qGU = moeExpert([]string{p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight"}, e)
					b.experts[e].qDown = moeExpert([]string{p + "ffn_down_exps.weight"}, e)
					if gateB != nil {
						ff := cfg.MoeFF
						gu := make([]float32, 2*ff)
						copy(gu[:ff], gateB[e*ff:(e+1)*ff])
						copy(gu[ff:], upB[e*ff:(e+1)*ff])
						b.experts[e].guBias = gu
						b.experts[e].downBias = downB[e*cfg.HiddenSize : (e+1)*cfg.HiddenSize]
					}
				}
				if arch == "qwen2moe" {
					_, b.sharedGU = linAuto([]string{p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"}, []int{0, 0})
					_, b.sharedDown = linAuto([]string{p + "ffn_down_shexp.weight"}, []int{0})
					b.sharedGate = vecOpt(p + "ffn_gate_inp_shexp.weight")
				}
			default:
				if _, _, ok := g.Info(p + "ffn_gate.weight"); ok {
					b.wGU, b.qGU = linAuto([]string{p + "ffn_gate.weight", p + "ffn_up.weight"}, []int{0, 0})
				} else {
					// Phi-3 fuses gate and up into one ffn_up, gate rows first —
					// transposed, exactly the [gate | up] column split downstream.
					b.wGU, b.qGU = linAuto([]string{p + "ffn_up.weight"}, []int{0})
				}
				b.wDown, b.qDown = linAuto([]string{p + "ffn_down.weight"}, []int{0})
			}
			b.bQKV = catVec(
				unpermuteVec(vecOpt(p+"attn_q.bias"), qPerm),
				unpermuteVec(vecOpt(p+"attn_k.bias"), kPerm),
				vecOpt(p+"attn_v.bias"))
			// The layer's file pages will not be read again: let them go
			// now so a big load's repacked weights are not the pages the
			// kernel chooses to evict.
			for _, name := range g.Names() {
				if strings.HasPrefix(name, p) {
					release(name)
				}
			}
		}(i)
	}
	wg.Wait()
	fmt.Fprintf(vlog, "weights ready in %v\n", time.Since(repackStart).Round(time.Millisecond))
	if hspec != nil {
		for n := range hspec.weights {
			if !rotated[n] {
				return nil, nil, fmt.Errorf("prism.hadamard: %s was not transformed at load", n)
			}
		}
		fmt.Fprintf(vlog, "hadamard: %d weights read through a %d-block rotation\n", len(rotated), hspec.block)
	}
	m.initRopeFreqs()
	if useCache {
		// Write the cache and serve this run from it too: the freshly
		// repacked weights sit in anonymous memory the kernel can only
		// evict through swap, while the same bytes in the file are
		// clean, droppable pages.
		if err := writeWeightCache(cpath, path, bits, direct, m); err != nil {
			fmt.Fprintf(os.Stderr, "repack cache not written: %v\n", err)
		} else if m2, err := loadWeightCache(cpath, path, g, bits, direct, cfg, headSz, hspec); err == nil {
			fmt.Fprintf(os.Stderr, "repack cache written: %s\n", cpath)
			m2.layout, m2.bits = m.layout, m.bits
			m = m2
			debug.FreeOSMemory()
		}
	}
	return m, tok, nil
}

// qwen35Config reads what a Qwen3.5 gguf says about its linear-attention
// layers, in the ssm.* keys llama.cpp's converter borrowed from Mamba:
// group_count is the key heads, time_step_rank the value heads,
// state_size the key width, inner_size the value width times its heads.
// Which layers are linear follows full_attention_interval, every
// interval-th layer attending; the tensors say the same, and are
// believed when they disagree.
func qwen35Config(g *gguf.File, cfg *config) error {
	meta := func(key string) int {
		n, _ := g.Int("qwen35." + key)
		return int(n)
	}
	cfg.ModelType = "qwen3_5"
	cfg.LinearKeyHeads = meta("ssm.group_count")
	cfg.LinearValueHeads = meta("ssm.time_step_rank")
	cfg.LinearKeyDim = meta("ssm.state_size")
	cfg.LinearConvK = meta("ssm.conv_kernel")
	if cfg.LinearKeyHeads == 0 || cfg.LinearValueHeads == 0 || cfg.LinearKeyDim == 0 || cfg.LinearConvK == 0 {
		return errors.New("gguf is missing qwen35.ssm.* dimensions")
	}
	cfg.LinearValueDim = meta("ssm.inner_size") / cfg.LinearValueHeads
	interval := meta("full_attention_interval")
	cfg.LayerTypes = make([]string, cfg.Layers)
	for i := range cfg.LayerTypes {
		linear := interval > 0 && (i+1)%interval != 0
		if _, _, ok := g.Info(fmt.Sprintf("blk.%d.ssm_out.weight", i)); ok {
			linear = true
		} else if _, _, ok := g.Info(fmt.Sprintf("blk.%d.attn_q.weight", i)); ok {
			linear = false
		}
		cfg.LayerTypes[i] = map[bool]string{true: "linear_attention", false: "full_attention"}[linear]
	}
	// The query projection carries the attention gate beside the queries
	// when it is twice as wide as they are.
	for i := range cfg.LayerTypes {
		if cfg.LayerTypes[i] == "full_attention" {
			if _, shape, ok := g.Info(fmt.Sprintf("blk.%d.attn_q.weight", i)); ok {
				cfg.AttnOutputGate = shape[0] == 2*cfg.Heads*cfg.HeadDim
			}
			break
		}
	}
	return nil
}

// newDeltaHeader is a gguf delta layer's geometry, before its weights:
// what the config says, with the value heads in the tiled order a
// converter leaves them in whenever they outnumber the key heads.
func newDeltaHeader(cfg config) *deltaWeights {
	return &deltaWeights{
		heads:   cfg.LinearValueHeads,
		kHeads:  cfg.LinearKeyHeads,
		tiled:   cfg.LinearKeyHeads != cfg.LinearValueHeads,
		kDim:    cfg.LinearKeyDim,
		vDim:    cfg.LinearValueDim,
		convK:   cfg.LinearConvK,
		convDim: cfg.LinearKeyHeads*cfg.LinearKeyDim*2 + cfg.LinearValueHeads*cfg.LinearValueDim,
	}
}

// loadDeltaGGUF reads a linear-attention layer from a gguf. The names are
// llama.cpp's: attn_qkv fuses q, k and v, attn_gate is z, ssm_alpha and
// ssm_beta the decay and write projections, and ssm_a holds -exp(A_log)
// rather than A_log itself. A converter tiles the value heads whenever
// there are more of them than key heads, and the layer reads them that
// way rather than the weights being put back.
func loadDeltaGGUF(cfg config, p string, tensor func(string) *tensai.Tensor,
	trans func(string, int) *tensai.Matrix,
	linAuto func([]string, []int) (*tensai.Matrix, *qmat)) *deltaWeights {
	d := newDeltaHeader(cfg)
	d.dtBias = tensor(p + "ssm_dt.bias").Data
	d.norm = tensor(p + "ssm_norm.weight").Data
	d.conv = tensor(p + "ssm_conv1d.weight").Data
	a := tensor(p + "ssm_a").Data
	d.aLog = make([]float32, len(a))
	for i, v := range a {
		d.aLog[i] = float32(math.Log(float64(-v)))
	}
	d.wQKV, d.qQKV = linAuto([]string{p + "attn_qkv.weight"}, []int{0})
	d.wZ, d.qZ = linAuto([]string{p + "attn_gate.weight"}, []int{0})
	d.wOut, d.qOut = linAuto([]string{p + "ssm_out.weight"}, []int{0})
	d.wA = trans(p+"ssm_alpha.weight", 0)
	d.wB = trans(p+"ssm_beta.weight", 0)
	d.wQZ, d.qQZ = linAuto([]string{p + "attn_qkv.weight", p + "attn_gate.weight"}, []int{0, 0})
	d.wAB = hcat([]*tensai.Matrix{d.wA, d.wB})
	if err := d.check(); err != nil {
		panic(err)
	}
	return d
}
