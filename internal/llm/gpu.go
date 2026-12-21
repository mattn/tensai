package llm

// GPU decode: every transformer block runs on the device — int8 weights
// resident via GPUQMatrix, the KV cache resident in two preallocated
// buffers per layer — so one token costs a handful of dispatches and a
// single download. The final norm and the lm_head join them when the
// device's storage limit has room for the vocabulary projection, which
// leaves only sampling on the CPU; where it does not fit, the hidden
// state comes back and the CPU finishes the token. The prompt still
// prefills through the batched CPU path; syncCache then copies the caches
// up once before decoding.

import (
	"errors"
	"fmt"
	"io"
	"math"

	tensai "github.com/mattn/tensai"
	"github.com/mattn/tensai/gpu"
	"github.com/mattn/tensai/quant"
)

// gpuMat is the resident weight interface both quantization widths
// satisfy.
type gpuMat interface {
	MatMul(*gpu.Tensor) (*gpu.Tensor, error)
	MatMulOpts(x, bias, dst *gpu.Tensor) (*gpu.Tensor, error)
	MatMulRMSNorm(x, norm *gpu.Tensor, eps float64, bias, dst *gpu.Tensor) (*gpu.Tensor, error)
	Free()
}

type gpuLayer struct {
	ln1, ln2                   *gpu.Tensor
	qNorm, kNorm               *gpu.Tensor // Qwen3/Gemma QK-norm; nil otherwise
	postAttn, postFFN          *gpu.Tensor // Gemma/Muse Glimmer sandwich norms; nil otherwise
	postNormEps                float64
	noPE                       bool
	window                     int
	ropeTheta                  float64
	geglu                      bool
	bq, bk, bv                 *gpu.Tensor
	bQKV                       *gpu.Tensor // fused q|k|v bias, when the split aligns
	qQKV                       gpuMat      // fused q|k|v projection; nil when split
	qAttnGate                  gpuMat      // muse-glimmer: attention output gate
	qq, qk, qv, qo, qGU, qDown gpuMat
	kc, vc                     *gpu.Tensor // [nCtx, kvDim]
	// The widths belong to the layer, not to the model: gemma4 alternates
	// two head widths and two feed-forward widths, and its deeper layers
	// project queries only and attend against an earlier layer's cache
	// (kvFrom, meaningful only when kvShared).
	headSz, qDim, kvDim, ff int
	kvHeads                 int
	kvShared                bool
	kvFrom                  int
	// gemma4: its logits carry no 1/sqrt(head) (qScale folds that back
	// into the queries), its values are normalized without a weight of
	// their own (vNorm is the ones vector that says so), its block
	// output takes a scalar, and its per-layer embedding is a second
	// residual through a gate and a projection.
	qScale             float32
	vNorm              *gpu.Tensor
	outScale           float32
	qPleGate, qPleProj gpuMat
	plePost            *gpu.Tensor
}

type gpuQwen struct {
	m      *qwen
	g      *gpu.Device
	layers []gpuLayer
	nCtx   int
	gpuLen int // cache positions currently valid on the GPU
	// The final norm and lm_head, resident when the device's storage
	// limit has room for the vocabulary projection — in one piece when it
	// fits, else as column slices with lmOff holding each slice's first
	// column and lmLogits collecting the slices for the one readback.
	// Empty on a device that cannot hold a slice, and decode falls back
	// to reading the hidden state back and finishing on the CPU.
	// pleDim is the width of one layer's slice of gemma4's per-layer
	// embedding, zero for every other architecture.
	pleDim   int
	gNorm    *gpu.Tensor
	lmHead   []gpuMat
	lmOff    []int
	lmLogits *gpu.Tensor
}

// sliceQ4 copies a column range out of a fused 4-bit quantized matrix;
// scales are per (group, column), so the slice is exact. Tile-aligned
// ranges (every fused projection boundary in practice) copy whole
// contiguous tile blocks; anything else moves nibble by nibble.
func sliceQ4(q *quant.Q4Matrix, lo, hi int) *quant.Q4Matrix {
	quads := (q.Rows + 3) / 4
	gsz := q.Group
	if gsz == 0 {
		gsz = 64
	}
	groups := (q.Rows + gsz - 1) / gsz
	cols := hi - lo
	out := quant.NewQ4Matrix(q.Rows, cols, q.Group, false)
	if lo%32 == 0 && cols%32 == 0 {
		block := quads * 64
		copy(out.Q[:(cols/32)*block], q.Q[(lo/32)*block:(hi/32)*block])
	} else {
		for j := 0; j < cols; j++ {
			for i := 0; i < 4*quads; i += 2 {
				b := q.Q[q.Index(i, lo+j)]
				out.Q[out.Index(i, j)] |= b & 0x0F << (4 * uint(i%2))
				out.Q[out.Index(i+1, j)] |= b >> 4 << (4 * uint((i+1)%2))
			}
		}
	}
	for g := 0; g < groups; g++ {
		for j := 0; j < cols; j++ {
			out.Scale[out.TableIndex(g, j)] = q.Scale[q.TableIndex(g, lo+j)]
		}
	}
	return out
}

// sliceQ copies a column range out of a fused quantized matrix: the GPU
// path keeps q, k, v (and gate, up) as separate resident weights, and
// per-column quantization makes the slice exact.
func sliceQ(q *quant.QMatrix, lo, hi int) *quant.QMatrix {
	quads := (q.Rows + 3) / 4
	cols := hi - lo
	out := &quant.QMatrix{
		Rows:     q.Rows,
		Cols:     cols,
		Q:        make([]int8, ((cols+31)/32)*quads*4*32+32),
		Scale:    make([]float32, cols),
		ColSum64: make([]int32, cols+8),
	}
	copy(out.Scale, q.Scale[lo:hi])
	copy(out.ColSum64, q.ColSum64[lo:hi])
	if lo%32 == 0 && cols%32 == 0 {
		block := quads * 4 * 32
		copy(out.Q[:(cols/32)*block], q.Q[(lo/32)*block:(hi/32)*block])
	} else {
		for j := 0; j < cols; j++ {
			for i := 0; i < 4*quads; i++ {
				out.Q[out.Index(i, j)] = q.Q[q.Index(i, lo+j)]
			}
		}
	}
	return out
}

// vecRange slices a fused bias, staying nil for biasless models.
func vecRange(v []float32, lo, hi int) []float32 {
	if v == nil {
		return nil
	}
	return v[lo:hi]
}

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

// errNoGPUWidth turns a model away from the GPU when one of its weights
// is in a form the device has no kernel for; decode then stays on the
// CPU.
var errNoGPUWidth = errors.New("gpu decode has no kernel for this model's weight format")

// gpuWidth reports whether a weight is in a width the GPU uploads.
func gpuWidth(q *qmat) bool { return q.q8 != nil || q.q4 != nil || q.iq != nil }

// sliceIQ takes a column range out of an i-quant matrix without copying:
// each output's blocks are contiguous, so a range of outputs is a range
// of every part it touches.
func sliceIQ(q *quant.IQMatrix, lo, hi int) *quant.IQMatrix {
	out := &quant.IQMatrix{Rows: q.Rows}
	rb := q.Rows / 256
	base := 0
	for _, p := range q.Parts {
		a, z := max(lo, base), min(hi, base+p.Cols)
		if a < z {
			bb := quant.IQBlockBytes(p.Type) * rb
			if err := out.Append(p.Type, z-a, p.Data[(a-base)*bb:(z-base)*bb]); err != nil {
				panic(err)
			}
		}
		base += p.Cols
	}
	return out
}

// tryUp uploads a whole quantized weight, reporting the error instead of
// panicking: the lm_head is the one weight big enough to be turned away by
// a device's storage limit, and that has to stay recoverable.
func tryUp(g *gpu.Device, q *qmat) (gpuMat, error) {
	if !gpuWidth(q) {
		return nil, errNoGPUWidth
	}
	var (
		m   gpuMat
		err error
	)
	switch {
	case q.q8 != nil:
		m, err = g.UploadQ8(q.q8)
	case q.iq != nil:
		m, err = g.UploadIQ(q.iq)
	default:
		m, err = g.UploadQ4(q.q4)
	}
	if err != nil {
		return nil, err
	}
	return m, nil
}

// upLm uploads the lm_head, split into column slices when the whole
// weight overflows the device's storage limit — an untied Q8 head over a
// 150K vocabulary is a few MB past dozen's 128MiB, and one buffer too
// many used to send the entire projection back to the CPU every token.
func upLm(g *gpu.Device, q *qmat) ([]gpuMat, []int, error) {
	if !gpuWidth(q) {
		return nil, nil, errNoGPUWidth
	}
	var rows, cols int
	var colBytes uint64
	switch {
	case q.q8 != nil:
		rows, cols = q.q8.Rows, q.q8.Cols
		colBytes = uint64(4 * ((rows + 3) / 4)) // one uploaded column, as UploadQ8 lays it out
	case q.iq != nil:
		rows, cols = q.iq.Rows, q.iq.Cols
		colBytes = uint64((q.iq.Bytes() + cols - 1) / cols)
		colBytes += colBytes / 16 // blocks pad to whole words
	default:
		rows, cols = q.q4.Rows, q.q4.Cols
		colBytes = uint64(2 * ((rows + 3) / 4))
	}
	chunk := cols
	if limit := g.StorageLimit(); limit != 0 && colBytes*uint64(cols) > limit {
		// A megabyte of slack covers the scale table and padding; slice
		// boundaries stay on 64 columns so every part copies whole tiles.
		chunk = int((limit-1<<20)/colBytes) &^ 63
		if chunk <= 0 {
			return nil, nil, fmt.Errorf("device stores %d bytes, one lm_head column is %d", limit, colBytes)
		}
	}
	var parts []gpuMat
	var offs []int
	for lo := 0; lo < cols; lo += chunk {
		hi := min(lo+chunk, cols)
		var part gpuMat
		var err error
		switch {
		case lo == 0 && hi == cols:
			part, err = tryUp(g, q)
		case q.q8 != nil:
			part, err = g.UploadQ8(sliceQ(q.q8, lo, hi))
		case q.iq != nil:
			part, err = g.UploadIQ(sliceIQ(q.iq, lo, hi))
		default:
			part, err = g.UploadQ4(sliceQ4(q.q4, lo, hi))
		}
		if err != nil {
			for _, p := range parts {
				p.Free()
			}
			return nil, nil, err
		}
		parts = append(parts, part)
		offs = append(offs, lo)
	}
	return parts, offs, nil
}

func (l *gpuLayer) free() {
	freeT := func(t **gpu.Tensor) {
		if *t != nil {
			(*t).Free()
			*t = nil
		}
	}
	freeM := func(m *gpuMat) {
		if *m != nil {
			(*m).Free()
			*m = nil
		}
	}
	freeT(&l.ln1)
	freeT(&l.ln2)
	freeT(&l.qNorm)
	freeT(&l.kNorm)
	freeT(&l.postAttn)
	freeT(&l.postFFN)
	freeT(&l.bq)
	freeT(&l.bk)
	freeT(&l.bv)
	freeT(&l.bQKV)
	freeT(&l.vNorm)
	freeT(&l.plePost)
	if !l.kvShared {
		freeT(&l.kc)
		freeT(&l.vc)
	} else {
		l.kc, l.vc = nil, nil
	}
	freeM(&l.qQKV)
	freeM(&l.qAttnGate)
	freeM(&l.qq)
	freeM(&l.qk)
	freeM(&l.qv)
	freeM(&l.qo)
	freeM(&l.qGU)
	freeM(&l.qDown)
	freeM(&l.qPleGate)
	freeM(&l.qPleProj)
}

// newGPUQwen uploads the model's transformer blocks to the GPU: the int8
// weight twins, the norm weights and biases, and zeroed KV caches sized
// for nCtx positions. When device memory fills up before all layers are
// uploaded, the remaining tail stays on the CPU.
func newGPUQwen(m *qwen, g *gpu.Device, nCtx int, logw, vlog io.Writer) (*gpuQwen, error) {
	return newGPUQwenCap(m, g, nCtx, len(m.blocks), logw, vlog)
}

func newGPUQwenCap(m *qwen, g *gpu.Device, nCtx, maxLayers int, logw, vlog io.Writer) (*gpuQwen, error) {
	if maxLayers <= 0 || maxLayers > len(m.blocks) {
		maxLayers = len(m.blocks)
	}
	vec := func(v []float32) (*gpu.Tensor, error) {
		if v == nil { // llama: no attention biases
			return nil, nil
		}
		return g.Upload(&tensai.Tensor{Shape: []int{len(v)}, Data: v})
	}
	gq := &gpuQwen{m: m, g: g, nCtx: nCtx, layers: make([]gpuLayer, maxLayers), pleDim: m.cfg.PLEDim}
	// A ones vector stands in for the weight gemma4's value norm does
	// not have, so the ordinary per-head norm kernel can run it.
	var vOnes *gpu.Tensor
	if m.cfg.ModelType == "gemma4" {
		ones := make([]float32, m.cfg.HeadDim)
		for i := range ones {
			ones[i] = 1
		}
		var err error
		vOnes, err = g.Upload(&tensai.Tensor{Shape: []int{len(ones)}, Data: ones})
		if err != nil {
			return nil, err
		}
	}
	// upSlice uploads a column range of a fused weight in whichever width
	// it was quantized to; up uploads a whole one.
	upSlice := func(q *qmat, lo, hi int) (gpuMat, error) {
		var (
			m   gpuMat
			err error
		)
		switch {
		case q.q8 != nil:
			m, err = g.UploadQ8(sliceQ(q.q8, lo, hi))
		case q.iq != nil:
			m, err = g.UploadIQ(sliceIQ(q.iq, lo, hi))
		default:
			m, err = g.UploadQ4(sliceQ4(q.q4, lo, hi))
		}
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	up := func(q *qmat) (gpuMat, error) { return tryUp(g, q) }

	uploadLayer := func(i int) (err error) {
		b := &m.blocks[i]
		l := &gq.layers[i]
		defer func() {
			if err != nil {
				l.free()
			}
		}()
		l.noPE = b.noPE
		l.window = b.window
		l.ropeTheta = b.ropeTheta
		l.geglu = b.geglu
		l.headSz = m.headSize(b)
		l.kvHeads = m.kvHeadCount(b)
		l.qDim = m.cfg.Heads * l.headSz
		l.kvDim = l.kvHeads * l.headSz
		l.ff = m.ffWidth(b)
		l.kvShared, l.kvFrom = b.kvShared, b.kvFrom
		hs, kvDim := l.qDim, l.kvDim
		// A half-precision KV cache halves the resident cache when the
		// device has shader-f16 and this layer's head grouping fits the
		// f16 kernel; gemma4's two widths can land either way.
		group := m.cfg.Heads / l.kvHeads
		useF16 := g.HasF16() && ((group > 1 && group <= 8) || (group > 8 && group%8 == 0)) && l.headSz <= 256
		// A view onto the fused result needs a 256-byte aligned offset,
		// so both the q and the q|k boundary have to sit on 64 floats.
		fuseQKV := hs%64 == 0 && kvDim%64 == 0
		if l.kvShared {
			// Nothing but queries comes out of the projection, so the
			// views that would carve k and v out never happen.
			fuseQKV = true
		}
		if l.ln1, err = vec(b.ln1); err != nil {
			return err
		}
		if l.ln2, err = vec(b.ln2); err != nil {
			return err
		}
		if l.qNorm, err = vec(b.qNorm); err != nil {
			return err
		}
		if l.kNorm, err = vec(b.kNorm); err != nil {
			return err
		}
		if l.postAttn, err = vec(b.postAttn); err != nil {
			return err
		}
		if l.postFFN, err = vec(b.postFFN); err != nil {
			return err
		}
		l.postNormEps = b.postNormEps
		if l.postNormEps == 0 {
			l.postNormEps = m.cfg.RMSEps
		}
		if b.qAttnGate != nil {
			if l.qAttnGate, err = up(b.qAttnGate); err != nil {
				return err
			}
		}
		// q, k, and v come out of one weight the loader already fused.
		// Splitting it costs two extra dispatches over matrices narrow
		// enough to leave the GPU idle -- measured on a Radeon 780M, the
		// three-way split runs the projection at 24.3 GB/s against 37.4
		// for the single fused dispatch. Keep it whole where the views
		// that carve q, k, and v back out of the result are legal, and
		// fall back to the split when they are not.
		if fuseQKV {
			if l.qQKV, err = up(b.qQKV); err != nil {
				return err
			}
			if l.bQKV, err = vec(b.bQKV); err != nil {
				return err
			}
		} else {
			if l.bq, err = vec(vecRange(b.bQKV, 0, hs)); err != nil {
				return err
			}
			if l.bk, err = vec(vecRange(b.bQKV, hs, hs+kvDim)); err != nil {
				return err
			}
			if l.bv, err = vec(vecRange(b.bQKV, hs+kvDim, hs+2*kvDim)); err != nil {
				return err
			}
			if l.qq, err = upSlice(b.qQKV, 0, hs); err != nil {
				return err
			}
			if l.qk, err = upSlice(b.qQKV, hs, hs+kvDim); err != nil {
				return err
			}
			if l.qv, err = upSlice(b.qQKV, hs+kvDim, hs+2*kvDim); err != nil {
				return err
			}
		}
		if b.unitQK {
			// The kernel divides by the square root of the head width;
			// multiplying the queries by it first leaves the logits
			// where gemma4 wants them, at no extra dispatch beyond the
			// one scale.
			l.qScale = float32(math.Sqrt(float64(l.headSz)))
		}
		if b.vNorm {
			if l.vNorm, err = vOnes.View(0, 1, l.headSz); err != nil {
				return err
			}
		}
		if len(b.outScale) > 0 {
			l.outScale = b.outScale[0]
		}
		if b.qPleGate != nil && b.qPleProj != nil {
			if l.qPleGate, err = up(b.qPleGate); err != nil {
				return err
			}
			if l.qPleProj, err = up(b.qPleProj); err != nil {
				return err
			}
			if l.plePost, err = vec(b.plePost); err != nil {
				return err
			}
		}
		if l.qo, err = up(b.qo); err != nil {
			return err
		}
		// gate and up stay one fused weight: one dispatch projects both,
		// and glu_split joins the halves.
		if l.qGU, err = up(b.qGU); err != nil {
			return err
		}
		if l.qDown, err = up(b.qDown); err != nil {
			return err
		}
		switch {
		case l.kvShared:
			// This layer writes no keys or values: it attends against
			// the cache an earlier layer of its own kind already fills.
			src := &gq.layers[l.kvFrom]
			l.kc, l.vc = src.kc, src.vc
		case useF16:
			if l.kc, err = g.NewF16Tensor(nCtx, kvDim); err != nil {
				return err
			}
			if l.vc, err = g.NewF16Tensor(nCtx, kvDim); err != nil {
				return err
			}
		default:
			if l.kc, err = g.NewZeroTensor(nCtx, kvDim); err != nil {
				return err
			}
			if l.vc, err = g.NewZeroTensor(nCtx, kvDim); err != nil {
				return err
			}
		}
		return nil
	}

	partial := false
	for i := 0; i < maxLayers; i++ {
		b := &m.blocks[i]
		if b.qQKV == nil || !gpuWidth(b.qQKV) {
			return nil, fmt.Errorf("gpu decode needs quantized weights (run with -q8 or -q4)")
		}
		for _, q := range []*qmat{b.qQKV, b.qAttnGate, b.qo, b.qGU, b.qDown} {
			if q != nil && !gpuWidth(q) {
				return nil, errNoGPUWidth
			}
		}
		// Flush staging writes every few layers so uploading a 30B model
		// does not accumulate gigabytes of pending QueueWriteBuffer
		// copies before the first submit.
		if i > 0 && i%4 == 0 {
			if err := g.Sync(); err != nil {
				return nil, fmt.Errorf("layer %d upload: %w", i, err)
			}
		}
		// A big model spends half a minute here; say how far along it is
		// rather than leaving the terminal silent.
		if i > 0 && i%8 == 0 {
			fmt.Fprintf(vlog, "  uploaded %d/%d layers\n", i, len(m.blocks))
		}
		if err := uploadLayer(i); err != nil {
			if i == 0 || errors.Is(err, errNoGPUWidth) {
				return nil, err
			}
			// Keep at least one layer of headroom on the device for
			// prefill/decode activation scratch and uniform buffers.
			keep := i
			if keep > 1 {
				keep--
				gq.layers[keep].free()
			}
			// Never split a shared-KV dependency across GPU and CPU.
			for k := keep; k < len(m.blocks); k++ {
				if m.blocks[k].kvShared && m.blocks[k].kvFrom < keep {
					for j := m.blocks[k].kvFrom; j < keep; j++ {
						gq.layers[j].free()
					}
					keep = m.blocks[k].kvFrom
				}
			}
			if keep == 0 {
				return nil, err
			}
			gq.layers = gq.layers[:keep]
			partial = true
			fmt.Fprintf(logw, "gpu memory full: %d/%d layers on gpu, remaining %d on cpu\n",
				keep, len(m.blocks), len(m.blocks)-keep)
			break
		}
	}
	// The lm_head is the single biggest weight in a small model — for
	// Qwen3-0.6B its 1024x151936 is a quarter of everything decode
	// streams — so leaving it on the CPU caps what moving the blocks can
	// buy. Upload it when it fits, and keep the final norm next to it so
	// the whole token, logits included, stays one submission. Devices
	// with a smaller storage limit just miss out and keep the CPU path.
	if !partial && len(gq.layers) == len(m.blocks) {
		if q := m.qLmT; q != nil {
			if parts, offs, err := upLm(g, q); err != nil {
				fmt.Fprintf(logw, "lm_head stays on the cpu: %v\n", err)
			} else if gn, err := vec(m.normW); err != nil {
				for _, p := range parts {
					p.Free()
				}
				fmt.Fprintf(logw, "lm_head stays on the cpu: %v\n", err)
			} else {
				var logits *gpu.Tensor
				if len(parts) > 1 {
					logits, err = g.Upload(tensai.NewTensor(1, m.cfg.Vocab))
				}
				if err != nil {
					gn.Free()
					for _, p := range parts {
						p.Free()
					}
					fmt.Fprintf(logw, "lm_head stays on the cpu: %v\n", err)
				} else {
					gq.lmHead, gq.lmOff = parts, offs
					gq.gNorm = gn
					gq.lmLogits = logits
				}
			}
		}
	}
	if err := g.Sync(); err != nil {
		return nil, fmt.Errorf("weight upload: %w", err)
	}
	// Warm every kernel the decode and both prefill batch sizes touch:
	// drivers like dozen compile a pipeline's GPU code at first dispatch,
	// which otherwise lands in the first timed prefill. The dummy tokens
	// rewind afterwards, and the real prefill overwrites their cache rows.
	warm := make([]int, 33)
	gq.prefill(warm, 0)
	gq.prefill(warm[:4], 33)
	gq.step(0, 37)
	gq.gpuLen = 0
	if len(gq.layers) < len(m.blocks) {
		m.reset()
	}
	return gq, nil
}

// qkv projects one row into q, k, and v. The fused weight does it in a
// single dispatch and hands back three views onto the result, so the
// caller frees the returned owner once and the views not at all; without
// it the three split weights each produce their own tensor and owner is
// nil. Only decode can take the fused path: a multi-row result interleaves
// q, k, and v per row, and no contiguous view covers that.
func (gq *gpuQwen) qkv(l *gpuLayer, x *gpu.Tensor, norm *gpu.Tensor, eps float64) (q, k, v, owner *gpu.Tensor) {
	if l.qQKV == nil {
		// Each projection re-derives the same inverse rms in its
		// prologue; that is still three dispatches against the four the
		// standalone norm made it.
		return must(l.qq.MatMulRMSNorm(x, norm, eps, l.bq, nil)),
			must(l.qk.MatMulRMSNorm(x, norm, eps, l.bk, nil)),
			must(l.qv.MatMulRMSNorm(x, norm, eps, l.bv, nil)), nil
	}
	f := must(l.qQKV.MatMulRMSNorm(x, norm, eps, l.bQKV, nil))
	if l.kvShared {
		// Queries only: there is nothing else in the row.
		return must(f.View(0, 1, l.qDim)), nil, nil, f
	}
	return must(f.View(0, 1, l.qDim)),
		must(f.View(l.qDim, 1, l.kvDim)),
		must(f.View(l.qDim+l.kvDim, 1, l.kvDim)), f
}

// qkvRows is qkv for a batch of token rows. The fused result is
// [rows, hs+2*kvDim] with q, k, and v side by side inside every row, so
// no contiguous view covers one of them and each is copied out instead.
// That copy is what lets the fused weight serve prefill as well, which
// is what keeps the split weights off the device entirely.
func (gq *gpuQwen) qkvRows(l *gpuLayer, a *gpu.Tensor) (q, k, v *gpu.Tensor) {
	if l.qQKV == nil {
		return must(l.qq.MatMulOpts(a, l.bq, nil)),
			must(l.qk.MatMulOpts(a, l.bk, nil)),
			must(l.qv.MatMulOpts(a, l.bv, nil))
	}
	f := must(l.qQKV.MatMulOpts(a, l.bQKV, nil))
	defer f.Free()
	if l.kvShared {
		return must(f.SliceCols(0, l.qDim)), nil, nil
	}
	return must(f.SliceCols(0, l.qDim)),
		must(f.SliceCols(l.qDim, l.kvDim)),
		must(f.SliceCols(l.qDim+l.kvDim, l.kvDim))
}

// prefill feeds a batch of tokens through the GPU-resident blocks — the
// batched twins of every decode op (row-batched RMSNorm and RoPE, the
// multi-row quantized matmuls, causal attention with the queries aligned
// to the cache end) — extending the resident KV cache and returning the
// next-token logits after the last position. With this, -gpu never
// touches the CPU KV cache at all.
func (gq *gpuQwen) prefill(tokens []int, startPos int) []float32 {
	// Batches split into chunks, the KV cache carrying across them: the
	// widest intermediate (a gate/up projection row) must fit the
	// device's storage-buffer limit, and a chunk caps at 512 tokens so
	// no single submission runs long enough for the OS's GPU watchdog
	// (Windows TDR behind dozen) to declare the device lost.
	chunk := 512
	if gq.m.cfg.HiddenSize >= 4096 {
		chunk = 32
	}
	if lim := gq.g.StorageLimit(); lim > 0 {
		w := gq.m.cfg.Intermediate
		if gq.m.cfg.MoeFF > w {
			w = gq.m.cfg.MoeFF
		}
		if c := int(lim / uint64(4*w)); c > 0 && c < chunk {
			chunk = c
		}
	}
	for len(tokens) > chunk {
		gq.prefillChunk(tokens[:chunk], startPos)
		tokens = tokens[chunk:]
		startPos += chunk
	}
	return gq.prefillChunk(tokens, startPos)
}

// pleRows builds gemma4's per-layer inputs for a batch and uploads them
// laid out layer by layer, so each layer's slice is a contiguous view:
// [layers][rows, dim]. The table row itself is read off disk on the host,
// which is where it belongs -- it is a different row for every token and
// nothing else in the model touches it.
func (gq *gpuQwen) pleRows(tokens []int, embed *tensai.Matrix) *gpu.Tensor {
	m := gq.m
	pe, err := m.pleInputs(tokens, embed)
	if err != nil {
		panic(err.Error())
	}
	dim, layers, n := gq.pleDim, m.cfg.Layers, len(tokens)
	out := tensai.NewTensor(layers, n, dim)
	for li := 0; li < layers; li++ {
		for t := 0; t < n; t++ {
			copy(out.Data[(li*n+t)*dim:], pe.Data[t*layers*dim+li*dim:t*layers*dim+(li+1)*dim])
		}
	}
	return must(gq.g.Upload(out))
}

// pleBlock is gemma4's second residual on the device: a gelu gate on the
// block output picks out this layer's slice of the token's per-layer
// embedding, and the projection of that goes back into the stream.
func (gq *gpuQwen) pleBlock(l *gpuLayer, li, rows int, x, pe *gpu.Tensor) {
	slice := must(pe.View(li*rows*gq.pleDim, rows, gq.pleDim))
	gate := must(l.qPleGate.MatMul(x))
	if err := gate.GeluMul(slice); err != nil {
		panic(err)
	}
	proj := must(l.qPleProj.MatMul(gate))
	gate.Free()
	np := must(proj.RMSNorm(l.plePost, gq.m.cfg.RMSEps))
	proj.Free()
	if err := x.Add(np); err != nil {
		panic(err)
	}
	np.Free()
}

func (gq *gpuQwen) prefillChunk(tokens []int, startPos int) []float32 {
	m := gq.m
	cfg := m.cfg
	hs := cfg.HiddenSize
	n := len(tokens)
	if startPos+n > gq.nCtx {
		panic(fmt.Sprintf("prefill of %d tokens exceeds gpu cache of %d", startPos+n, gq.nCtx))
	}

	flat := &tensai.Tensor{Shape: []int{n, hs}, Data: make([]float32, n*hs)}
	for t, tk := range tokens {
		row := flat.Data[t*hs : (t+1)*hs]
		m.embedRow(tk, row)
		if cfg.EmbedNorm {
			rmsnormInto(row, row, nil, cfg.RMSEps)
		}
	}
	if s := m.embedScale(); s != 0 {
		for i := range flat.Data {
			flat.Data[i] *= s
		}
	}
	var pe *gpu.Tensor
	if m.ple != nil {
		pe = gq.pleRows(tokens, &tensai.Matrix{Rows: n, Cols: hs, Data: flat.Data})
		defer pe.Free()
	}
	x := must(gq.g.Upload(flat))
	defer x.Free()
	if err := gq.g.BeginBatch(); err != nil {
		panic(err)
	}
	// Cut submissions every few layers so a deep model's prefill stays
	// well under Windows' 2-second GPU watchdog (TDR).
	flushEvery := 8
	if hs >= 4096 {
		flushEvery = 2
	}
	for i := range gq.layers {
		if i > 0 && i%flushEvery == 0 {
			if err := gq.g.Flush(); err != nil {
				panic(err)
			}
			if err := gq.g.BeginBatch(); err != nil {
				panic(err)
			}
		}
		l := &gq.layers[i]
		a := must(x.RMSNorm(l.ln1, cfg.RMSEps))
		q, k, v := gq.qkvRows(l, a)
		var attnGate *gpu.Tensor
		if l.qAttnGate != nil {
			attnGate = must(l.qAttnGate.MatMul(a))
		}
		a.Free()
		if l.qNorm != nil {
			nq := must(q.RMSNormEach(l.qNorm, cfg.RMSEps))
			q.Free()
			q = nq
			if k != nil {
				nk := must(k.RMSNormEach(l.kNorm, cfg.RMSEps))
				k.Free()
				k = nk
			}
		}
		theta := l.ropeTheta
		if theta == 0 {
			theta = cfg.RopeTheta
		}
		if !l.noPE {
			if err := q.RoPE(l.headSz, startPos, theta); err != nil {
				panic(err)
			}
			if k != nil {
				if err := k.RoPE(l.headSz, startPos, theta); err != nil {
					panic(err)
				}
			}
		}
		if l.qScale != 0 {
			if err := q.Scale(l.qScale); err != nil {
				panic(err)
			}
		}
		if k != nil {
			if l.vNorm != nil {
				nv := must(v.RMSNormEach(l.vNorm, cfg.RMSEps))
				v.Free()
				v = nv
			}
			if err := k.CopyRowsInto(l.kc, startPos*l.kvDim); err != nil {
				panic(err)
			}
			if err := v.CopyRowsInto(l.vc, startPos*l.kvDim); err != nil {
				panic(err)
			}
			k.Free()
			v.Free()
		}
		attn := must(q.GroupedCausalAttention(l.kc, l.vc, cfg.Heads, l.kvHeads, startPos+n, l.window))
		q.Free()
		if attnGate != nil {
			if err := attn.MulSigmoid(attnGate); err != nil {
				panic(err)
			}
			attnGate.Free()
		}
		// The residual add rides the projection's epilogue unless a
		// sandwich norm (Gemma) has to run in between.
		if l.postAttn == nil {
			must(l.qo.MatMulOpts(attn, nil, x))
			attn.Free()
		} else {
			proj := must(l.qo.MatMul(attn))
			attn.Free()
			np := must(proj.RMSNorm(l.postAttn, l.postNormEps))
			proj.Free()
			proj = np
			if err := x.Add(proj); err != nil {
				panic(err)
			}
			proj.Free()
		}

		a = must(x.RMSNorm(l.ln2, cfg.RMSEps))
		gu := must(l.qGU.MatMul(a))
		a.Free()
		gate := must(gu.GLUSplit(l.ff, l.geglu))
		gu.Free()
		if l.postFFN == nil {
			must(l.qDown.MatMulOpts(gate, nil, x))
			gate.Free()
		} else {
			down := must(l.qDown.MatMul(gate))
			gate.Free()
			nd := must(down.RMSNorm(l.postFFN, l.postNormEps))
			down.Free()
			down = nd
			if err := x.Add(down); err != nil {
				panic(err)
			}
			down.Free()
		}
		if pe != nil {
			gq.pleBlock(l, i, n, x, pe)
		}
		if l.outScale != 0 {
			if err := x.Scale(l.outScale); err != nil {
				panic(err)
			}
		}
	}
	gq.gpuLen = startPos + n
	if len(gq.layers) < len(m.blocks) {
		cur := must(x.Download())
		var cpuPE *tensai.Matrix
		if m.ple != nil {
			var err error
			if cpuPE, err = m.pleInputs(tokens, &tensai.Matrix{Rows: n, Cols: hs, Data: flat.Data}); err != nil {
				panic(err.Error())
			}
		}
		out := m.forwardBlocks(&tensai.Matrix{Rows: n, Cols: hs, Data: cur.Data}, cpuPE, len(gq.layers), startPos)
		a := make([]float32, hs)
		m.rmsnorm(a, out.Data[(n-1)*hs:n*hs], m.normW)
		return m.capLogits(mv(a, m.lmT, m.qLmT, nil))
	}
	// Only the final position's hidden state comes back; the download
	// flushes the batch.
	last := must(x.DownloadRange((n-1)*hs, hs))
	a := make([]float32, hs)
	m.rmsnorm(a, last.Data, m.normW)
	return m.capLogits(mv(a, m.lmT, m.qLmT, nil))
}

// step feeds one token at position pos through the GPU-resident blocks and
// returns the next-token logits. Same signature as the CPU step, so the
// decode loop swaps between them freely.
func (gq *gpuQwen) step(token, pos int) []float32 {
	m := gq.m
	cfg := m.cfg
	hs := cfg.HiddenSize
	row := make([]float32, hs)
	m.embedRow(token, row)
	if cfg.EmbedNorm {
		rmsnormInto(row, row, nil, cfg.RMSEps)
	}
	var pe *gpu.Tensor
	if s := m.embedScale(); s != 0 {
		for i := range row {
			row[i] *= s
		}
	}
	if m.ple != nil {
		pe = gq.pleRows([]int{token}, &tensai.Matrix{Rows: 1, Cols: hs, Data: row})
		defer pe.Free()
	}
	x := must(gq.g.Upload(&tensai.Tensor{Shape: []int{1, hs}, Data: row}))
	defer x.Free()
	// One submission for the whole token: every dispatch below is recorded
	// into a single command buffer, and the Download at the end flushes it.
	if err := gq.g.BeginBatch(); err != nil {
		panic(err)
	}
	stepEvery := 6
	if hs >= 4096 {
		stepEvery = 4
	}
	for i := range gq.layers {
		// A whole token is ~3ms of host-side encoding, serial with the
		// device under one submission. Cutting every few layers lets
		// the device chew the early layers while the host encodes the
		// late ones; a submission boundary costs ~0.24ms against it.
		if i > 0 && i%stepEvery == 0 {
			if err := gq.g.Flush(); err != nil {
				panic(err)
			}
			if err := gq.g.BeginBatch(); err != nil {
				panic(err)
			}
		}
		l := &gq.layers[i]
		q, k, v, qkvOwner := gq.qkv(l, x, l.ln1, cfg.RMSEps)
		var attnGate *gpu.Tensor
		if l.qAttnGate != nil {
			attnGate = must(l.qAttnGate.MatMulRMSNorm(x, l.ln1, cfg.RMSEps, nil, nil))
		}
		if l.qNorm != nil {
			nq := must(q.RMSNormEach(l.qNorm, cfg.RMSEps))
			q.Free()
			q = nq
			if k != nil {
				nk := must(k.RMSNormEach(l.kNorm, cfg.RMSEps))
				k.Free()
				k = nk
			}
		}
		theta := l.ropeTheta
		if theta == 0 {
			theta = cfg.RopeTheta
		}
		if l.qScale != 0 {
			if err := q.Scale(l.qScale); err != nil {
				panic(err)
			}
		}
		if k != nil && l.vNorm != nil {
			nv := must(v.RMSNormEach(l.vNorm, cfg.RMSEps))
			v.Free()
			v = nv
		}
		switch {
		case k == nil:
			// A layer that keeps no cache rotates its queries and reads
			// the keys and values an earlier layer already wrote.
			if !l.noPE {
				if err := q.RoPE(l.headSz, pos, theta); err != nil {
					panic(err)
				}
			}
		case !l.noPE && qkvOwner != nil && l.qNorm == nil && l.kc.IsF16():
			// One dispatch rotates q and k on the fused row and appends
			// the rotated k and the v straight into the caches. Every
			// small dispatch in this chain costs ~40us of dependent-
			// dispatch latency on dozen, so the three-in-one matters
			// more than any of the work inside.
			if err := qkvOwner.RopeCacheF16(l.kc, l.vc, l.headSz, l.qDim, l.kvDim, pos, theta, pos*l.kvDim); err != nil {
				panic(err)
			}
			k.Free()
			v.Free()
		default:
			if !l.noPE {
				if qkvOwner != nil && l.qNorm == nil {
					// q and k sit side by side in the fused row and the
					// heads are uniform, so one dispatch rotates both.
					qk := must(qkvOwner.View(0, 1, l.qDim+l.kvDim))
					if err := qk.RoPE(l.headSz, pos, theta); err != nil {
						panic(err)
					}
				} else {
					if err := q.RoPE(l.headSz, pos, theta); err != nil {
						panic(err)
					}
					if err := k.RoPE(l.headSz, pos, theta); err != nil {
						panic(err)
					}
				}
			}
			if err := k.CopyRowsInto(l.kc, pos*l.kvDim); err != nil {
				panic(err)
			}
			if err := v.CopyRowsInto(l.vc, pos*l.kvDim); err != nil {
				panic(err)
			}
			k.Free()
			v.Free()
		}
		if pos+1 > gq.gpuLen {
			gq.gpuLen = pos + 1
		}
		// A long-context decode leaves the split scratch to the output
		// projection, whose prologue folds the softmax combine — one
		// dependent dispatch fewer than reducing into a row first.
		attnFused := false
		if qo8, ok := l.qo.(*gpu.QMatrix); ok && l.postAttn == nil && l.qAttnGate == nil {
			if scr, slabs, err := q.GroupedCausalAttentionParts(l.kc, l.vc, cfg.Heads, l.kvHeads, pos+1, l.window); err != nil {
				panic(err)
			} else if scr != nil {
				must(qo8.MatMulAttnCombine(scr, slabs, l.headSz, cfg.Heads/l.kvHeads, nil, x))
				scr.Free()
				attnFused = true
			}
		}
		if !attnFused {
			attn := must(q.GroupedCausalAttention(l.kc, l.vc, cfg.Heads, l.kvHeads, pos+1, l.window))
			if attnGate != nil {
				if err := attn.MulSigmoid(attnGate); err != nil {
					panic(err)
				}
				attnGate.Free()
			}
			// The residual add rides the projection's epilogue unless a
			// sandwich norm (Gemma) has to run in between.
			if l.postAttn == nil {
				must(l.qo.MatMulOpts(attn, nil, x))
				attn.Free()
			} else {
				proj := must(l.qo.MatMul(attn))
				attn.Free()
				np := must(proj.RMSNorm(l.postAttn, l.postNormEps))
				proj.Free()
				proj = np
				if err := x.Add(proj); err != nil {
					panic(err)
				}
				proj.Free()
			}
		}
		q.Free()
		if qkvOwner != nil { // the buffer q, k, and v were views onto
			qkvOwner.Free()
		}

		gu := must(l.qGU.MatMulRMSNorm(x, l.ln2, cfg.RMSEps, nil, nil))
		gate := must(gu.GLUSplit(l.ff, l.geglu))
		gu.Free()
		if l.postFFN == nil {
			must(l.qDown.MatMulOpts(gate, nil, x))
			gate.Free()
		} else {
			down := must(l.qDown.MatMul(gate))
			gate.Free()
			nd := must(down.RMSNorm(l.postFFN, l.postNormEps))
			down.Free()
			down = nd
			if err := x.Add(down); err != nil {
				panic(err)
			}
			down.Free()
		}
		if pe != nil {
			gq.pleBlock(l, i, 1, x, pe)
		}
		if l.outScale != 0 {
			if err := x.Scale(l.outScale); err != nil {
				panic(err)
			}
		}
	}
	if len(gq.layers) < len(m.blocks) {
		xt := must(x.Download())
		var cpuPE []float32
		if m.ple != nil {
			peM, err := m.pleInputs([]int{token}, &tensai.Matrix{Rows: 1, Cols: hs, Data: row})
			if err != nil {
				panic(err.Error())
			}
			cpuPE = peM.Data
		}
		return m.stepBlocks(xt.Data, cpuPE, len(gq.layers), pos)
	}
	// With the lm_head resident the norm and the vocabulary projection
	// ride the same submission, and the one readback is the logits
	// themselves — the hidden state never crosses back. A sliced head
	// gathers its parts into one tensor first: a Download flushes and
	// waits, so two of them would cost a second round trip.
	if len(gq.lmHead) == 1 {
		logits := must(gq.lmHead[0].MatMulRMSNorm(x, gq.gNorm, cfg.RMSEps, nil, nil))
		defer logits.Free()
		return m.capLogits(must(logits.Download()).Data)
	}
	if len(gq.lmHead) > 1 {
		for i, part := range gq.lmHead {
			p := must(part.MatMulRMSNorm(x, gq.gNorm, cfg.RMSEps, nil, nil))
			if err := p.CopyRowsInto(gq.lmLogits, gq.lmOff[i]); err != nil {
				panic(err)
			}
			p.Free()
		}
		return m.capLogits(must(gq.lmLogits.Download()).Data)
	}
	xt := must(x.Download())
	a := make([]float32, hs)
	m.rmsnorm(a, xt.Data, m.normW)
	return m.capLogits(mv(a, m.lmT, m.qLmT, nil))
}
