package llm

// Qwen4 (llama.cpp's qwen4exp) keeps Qwen3.5's interleave of gated
// delta-rule and gated-attention layers and its routed experts, and adds
// three things around them:
//
//   - Hyper-connections. The residual is hc parallel streams instead of
//     one, and every layer norm is replaced by a mixer that normalizes
//     each stream, gates it through a low-rank projection and averages
//     the streams into the block's input. The block's output goes back
//     into every stream, scaled per stream by a weight the same mixer
//     computed. A final mixer stands in for the output norm.
//   - PLE n-gram embeddings on one delta layer: the token and its two
//     predecessors hash into rows of a huge table, whose sum is gated
//     into the streams and run through a dilated causal convolution.
//   - QSA on the attention layers: each token attends to the cells of
//     the top-scoring blocks of four plus the unfinished tail, picked by
//     a small indexer. Up to the indexer's budget (2048 positions) every
//     visible block is picked, which is ordinary causal attention; that
//     is what runs here, and longer contexts drift from the reference.

import (
	"fmt"
	"math"

	"github.com/mattn/tensai/encoding/gguf"
	"github.com/mattn/tensai/internal/kernels"
)

// hcMixer is one hyper-connection mixer: the grouped norm that replaces
// a layer norm, and the gates that collapse the streams.
type hcMixer struct {
	norm []float32 // [hc*hidden], the gammas, one row per stream
	down *qmat     // hc*hidden -> lowRank, then hc inject logits when inject
	up   *qmat     // lowRank -> hc*hidden
	// inject says down carries the per-stream scatter logits after its
	// low-rank rows; the final mixer has none, since nothing is added
	// back after it.
	inject bool
}

// x4PLE is the n-gram embedding on its one layer.
type x4PLE struct {
	layer      int
	key, value *qmat     // emb -> hc*hidden, emb -> hidden
	normKey    []float32 // [hc*hidden]
	normQuery  []float32
	normConv   []float32
	conv       []float32 // [hc*hidden, kernel], one filter per channel
	table      *gguf.File
	tableName  string
	heads, dim int // rows gathered per token, and their width
	ngram      int
	perGram    int
	kernel     int
	eos        int
	mult       []uint64
	offs       []uint64
	sizes      []uint64
}

// qwen4x is everything a qwen4exp model carries that the shared blocks
// do not, and the per-sequence state that goes with it.
type qwen4x struct {
	hc, lowRank int
	attn, ffn   []hcMixer // per layer: before the token mixer, before the MoE
	head        hcMixer
	ple         *x4PLE
	// toks is the sequence by position, which the n-gram hash reads its
	// predecessors from; pleHist the convolution's window of the
	// normalized inputs, oldest first.
	toks    []int
	pleHist []float32
	// file is the open gguf, which the GPU path reads the weights from
	// as stored.
	file *gguf.File
}

func (x *qwen4x) reset() {
	x.toks = x.toks[:0]
	clear(x.pleHist)
}

func sigmoid(v float32) float32 {
	return 1 / (1 + float32(math.Exp(float64(-v))))
}

// mix runs a mixer over the streams in res and returns the block input
// and, when the mixer has them, the per-stream scatter logits.
func (h *hcMixer) mix(res []float32, hc, hs, lowRank int, eps float64) (cur, inject []float32) {
	xn := make([]float32, hc*hs)
	for s := 0; s < hc; s++ {
		rmsnormInto(xn[s*hs:(s+1)*hs], res[s*hs:(s+1)*hs], h.norm[s*hs:(s+1)*hs], eps)
	}
	inv := 1 / float32(hc)
	lo := mv(xn, nil, h.down, nil)
	for i := range lo {
		lo[i] *= inv
	}
	if h.inject {
		inject = lo[lowRank : lowRank+hc]
	}
	lo = lo[:lowRank]
	for i, v := range lo {
		lo[i] = silu(v)
	}
	gate := mv(lo, nil, h.up, nil)
	cur = make([]float32, hs)
	for s := 0; s < hc; s++ {
		xs, gs := xn[s*hs:(s+1)*hs], gate[s*hs:(s+1)*hs]
		for i := range cur {
			cur[i] += xs[i] * sigmoid(gs[i])
		}
	}
	for i := range cur {
		cur[i] *= inv
	}
	return cur, inject
}

// combine adds a block's output back into every stream, each scaled by
// 2*sigmoid of its inject logit: centred on one, so a zero logit is a
// plain residual add.
func combine(res, out, inject []float32, hs int) {
	for s, l := range inject {
		w := 2 * sigmoid(l)
		row := res[s*hs : (s+1)*hs]
		for i, v := range out {
			row[i] += w * v
		}
	}
}

// pleRows hashes the token at pos and its predecessors into the table
// rows it gathers: for each n-gram length from 2 up, the tokens times
// their multipliers XORed together, taken modulo each head's bucket
// count. An EOS ends the window, and so does the start of the sequence.
func (p *x4PLE) pleRows(toks []int, pos int) []int {
	ctx := make([]uint64, p.ngram)
	ctx[0] = uint64(toks[pos])
	cut := false
	for s := 1; s < p.ngram; s++ {
		t := p.eos
		if !cut && pos-s >= 0 {
			t = toks[pos-s]
		}
		if t == p.eos {
			cut = true
		}
		if cut {
			t = p.eos
		}
		ctx[s] = uint64(t)
	}
	rows := make([]int, 0, p.heads)
	for n := 2; n <= p.ngram; n++ {
		mixed := ctx[0] * p.mult[0]
		for j := 1; j < n; j++ {
			mixed ^= ctx[j] * p.mult[j]
		}
		base := (n - 2) * p.perGram
		for g := 0; g < p.perGram; g++ {
			h := base + g
			rows = append(rows, int(mixed%p.sizes[h]+p.offs[h]))
		}
	}
	return rows
}

// gather reads the table rows the token at pos hashes to, side by side.
func (p *x4PLE) gather(toks []int, pos int) []float32 {
	return p.gatherRun(toks, pos, 1)
}

// gatherRun is gather for the n tokens from pos, one after another. The
// table is far bigger than memory and the rows land anywhere in it, so a
// row is a random read of the file: they go out at once, for the disk to
// serve side by side.
func (p *x4PLE) gatherRun(toks []int, pos, n int) []float32 {
	var rows []int
	for i := range n {
		rows = append(rows, p.pleRows(toks, pos+i)...)
	}
	emb := make([]float32, len(rows)*p.dim)
	errs := make(chan error, len(rows))
	sem := make(chan struct{}, 32)
	for i, r := range rows {
		sem <- struct{}{}
		go func() {
			defer func() { <-sem }()
			t, err := p.table.TensorRows(p.tableName, r, r+1)
			if err == nil {
				copy(emb[i*p.dim:(i+1)*p.dim], t.Data)
			}
			errs <- err
		}()
	}
	for range rows {
		if err := <-errs; err != nil {
			panic(err)
		}
	}
	return emb
}

// pleApply adds the n-gram embedding into the streams, in place.
func (x *qwen4x) pleApply(res []float32, pos, hs int, eps float64) {
	p := x.ple
	hc := x.hc
	emb := p.gather(x.toks, pos)
	key := mv(emb, nil, p.key, nil)
	value := mv(emb, nil, p.value, nil)
	gated := make([]float32, hc*hs)
	q := make([]float32, hs)
	scale := 1 / math.Sqrt(float64(hs))
	for s := 0; s < hc; s++ {
		k := key[s*hs : (s+1)*hs]
		rmsnormInto(k, k, p.normKey[s*hs:(s+1)*hs], eps)
		rmsnormInto(q, res[s*hs:(s+1)*hs], p.normQuery[s*hs:(s+1)*hs], eps)
		var dot float64
		for i := range q {
			dot += float64(k[i]) * float64(q[i])
		}
		dot *= scale
		// A signed square root before the sigmoid.
		mag := math.Sqrt(math.Max(math.Abs(dot), 1e-6))
		if dot < 0 {
			mag = -mag
		}
		g := sigmoid(float32(mag))
		row := gated[s*hs : (s+1)*hs]
		for i, v := range value {
			row[i] = v * g
		}
	}
	// The convolution reads the normalized gated values, dilated by the
	// n-gram size: taps at t, t-n, t-2n, ... over kernel taps.
	norm := make([]float32, hc*hs)
	for s := 0; s < hc; s++ {
		rmsnormInto(norm[s*hs:(s+1)*hs], gated[s*hs:(s+1)*hs], p.normConv[s*hs:(s+1)*hs], eps)
	}
	w := hc * hs
	histRows := (p.kernel - 1) * p.ngram
	if x.pleHist == nil {
		x.pleHist = make([]float32, histRows*w)
	}
	kw := p.kernel
	for c := 0; c < w; c++ {
		acc := p.conv[c*kw+kw-1] * norm[c]
		for k := 0; k < kw-1; k++ {
			// Tap k reads (kw-1-k)*ngram positions back; the history's
			// row histRows-d is d positions back.
			back := (kw - 1 - k) * p.ngram
			acc += p.conv[c*kw+k] * x.pleHist[(histRows-back)*w+c]
		}
		res[c] += gated[c] + silu(acc)
	}
	copy(x.pleHist, x.pleHist[w:])
	copy(x.pleHist[(histRows-1)*w:], norm)
}

// stepX4 runs one token through a Qwen4 model; the logits only when
// asked, since prefill wants them for its last token alone.
func (m *qwen) stepX4(token, pos int, logits bool) []float32 {
	x := m.x4
	cfg := m.cfg
	hs, hc, lr, eps := cfg.HiddenSize, x.hc, x.lowRank, cfg.RMSEps
	if pos > len(x.toks) {
		panic(fmt.Sprintf("qwen4: position %d after %d tokens", pos, len(x.toks)))
	}
	x.toks = append(x.toks[:pos], token)

	e := make([]float32, hs)
	m.embedRow(token, e)
	// The wide residual starts as hc copies of the embedding.
	res := make([]float32, hc*hs)
	for s := 0; s < hc; s++ {
		copy(res[s*hs:(s+1)*hs], e)
	}
	for li := range m.blocks {
		b := &m.blocks[li]
		if x.ple != nil && li == x.ple.layer {
			x.pleApply(res, pos, hs, eps)
		}
		cur, inject := x.attn[li].mix(res, hc, hs, lr, eps)
		var out []float32
		if b.delta != nil {
			if b.dstate == nil {
				b.dstate = b.delta.newState()
			}
			if m.dscratch == nil {
				m.dscratch = newDeltaScratch(b.delta, hs)
			}
			out = append([]float32(nil), b.delta.step(b.dstate, cur, m.dscratch)...)
		} else {
			out = m.attendX4(b, cur, pos)
		}
		combine(res, out, inject, hs)
		cur, inject = x.ffn[li].mix(res, hc, hs, lr, eps)
		combine(res, m.moeFFN(b, cur), inject, hs)
	}
	if !logits {
		return nil
	}
	cur, _ := x.head.mix(res, hc, hs, lr, eps)
	return mv(cur, m.lmT, m.qLmT, nil)
}

// attendX4 is a gated attention layer over the KV cache: the queries
// and their gate interleave per head in one projection, both q and k
// take a per-head norm, and the output is gated before it projects.
func (m *qwen) attendX4(b *qblock, a []float32, pos int) []float32 {
	cfg := m.cfg
	headSz := m.headSize(b)
	kvDim := cfg.KVHeads * headSz
	qDim := cfg.Heads * headSz
	row := mv(a, b.wQKV, b.qQKV, nil)
	q, gate := make([]float32, qDim), make([]float32, qDim)
	m.splitGate(row[:2*qDim], q, gate)
	m.qkNorm(q, b.qNorm, headSz)
	m.ropeHeads(q, cfg.Heads, headSz, pos, b)
	k := append([]float32(nil), row[2*qDim:2*qDim+kvDim]...)
	v := append([]float32(nil), row[2*qDim+kvDim:2*qDim+2*kvDim]...)
	m.qkNorm(k, b.kNorm, headSz)
	m.ropeHeads(k, cfg.KVHeads, headSz, pos, b)
	b.kc = append(b.kc[:pos], k)
	b.vc = append(b.vc[:pos], v)
	steps := len(b.kc)
	att := make([]float32, qDim)
	scores := make([]float32, steps)
	group := cfg.Heads / cfg.KVHeads
	for h := 0; h < cfg.Heads; h++ {
		m.attendHead(b, q, att, h, group, steps, scores)
	}
	kernels.MulSigmoid(att, gate)
	return mv(att, b.wo, b.qo, nil)
}
