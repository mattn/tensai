package llm

// DFlash2 speculative decoding on the CPU, as Muse Glimmer 1.5's drafter
// needs it. A decode step is bound by reading the target's weights from
// memory, and a pass that checks several rows reads them once, so a few
// accepted proposals a round are worth far more than what the draft adds.
//
// The draft's shape comes from its gguf. Unlike Qwen4's it attends
// without a causal mask: every row of a block sees the whole block. Its
// embeddings and output head are the target's.

import (
	"errors"
	"fmt"
	"runtime"
	"sync"

	tensai "github.com/mattn/tensai"
	"github.com/mattn/tensai/encoding/gguf"
	"github.com/mattn/tensai/internal/workpool"
)

// dfCPUCosts is in hundredths of a plain step, measured on a Ryzen 7
// 7735HS with Muse Glimmer 1.5 30B Q4_K. The rows of a pass run eight or
// four at a time.
var dfCPUCosts = dfCosts{
	verify: []float64{100, 133, 140, 140, 167, 177, 177, 177, 287, 287, 287, 287, 314, 314, 314, 314},
	draft:  45,
}

const (
	// dfPrefillRows bounds the rows of a prefill pass, for the features
	// kept of each: 133 KB a token for Muse Glimmer.
	dfPrefillRows = 256
	// dfHeadRows is how many proposals are scored at once. The rest of a
	// block follows only when these are all likely enough to be accepted.
	dfHeadRows     = 8
	dfLongSurvival = 0.5
)

// dfConvGroup is how many channels share one dynamic coefficient.
const dfConvGroup = 16

type dfCPULayer struct {
	attnBase, ffnBase []float32 // [side][tap][hidden]
	attnProj, ffnProj *qmat
	kv                *qmat // k and v alone, for the injected features
}

type dflash2CPU struct {
	dfDecoder
	f      *gguf.File // open while the draft is used: sel reads its mapping
	m      *qwen      // the target
	net    *qwen      // the draft's blocks and attention caches
	layers []dfCPULayer
	fc     *qmat
	// The fused features' norm, the final norm, the selector's gate.
	encNorm, outNorm []float32
	selHidden        *tensai.Matrix
	sel              *dfSelector
	taps             []int
	mask             []float32 // the mask token's embedding
	// The target's layer inputs at the taps, a row a token of its last pass.
	feat []float32
	// The position of the caches' first row, and the one after the last.
	first, next int
}

// newDFlash2CPU loads the draft at path for m.
func newDFlash2CPU(m *qwen, path string, nCtx int) (*dflash2CPU, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	d, err := loadDFlash2CPU(m, f, nCtx)
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("dflash2: %s: %w", path, err)
	}
	d.f, m.tap = f, d.record
	return d, nil
}

// close releases the draft's file; the draft cannot be used after.
func (d *dflash2CPU) close() error {
	d.m.tap = nil
	return d.f.Close()
}

func loadDFlash2CPU(m *qwen, f *gguf.File, nCtx int) (*dflash2CPU, error) {
	if a, _ := f.String("general.architecture"); a != "dflash" {
		return nil, fmt.Errorf("a %q model, not a DFlash2 draft", a)
	}
	num := func(k string) int {
		v, _ := f.Int("dflash." + k)
		return int(v)
	}
	cfg := config{
		ModelType: "dflash", Layers: num("block_count"), HiddenSize: num("embedding_length"),
		Intermediate: num("feed_forward_length"), Heads: num("attention.head_count"),
		KVHeads: num("attention.head_count_kv"), HeadDim: num("attention.key_length"),
		SlidingWin: num("attention.sliding_window"),
	}
	cfg.RMSEps, _ = f.Float("dflash.attention.layer_norm_rms_epsilon")
	cfg.RopeTheta, _ = f.Float("dflash.rope.freq_base")
	hs, block, rank, topK := cfg.HiddenSize, num("block_size"), num("selector_rank"), num("selector_top_k")
	switch causal, ok := f.KV("dflash.attention.causal"); {
	case hs != m.cfg.HiddenSize:
		return nil, fmt.Errorf("the draft's hidden size is %d, the model's %d", hs, m.cfg.HiddenSize)
	case !ok || causal != false:
		return nil, errors.New("only a draft with non-causal attention runs on the CPU")
	case cfg.Layers < 1 || cfg.Heads < 1 || cfg.KVHeads < 1 || cfg.Heads%cfg.KVHeads != 0 ||
		cfg.HeadDim < 2 || cfg.HeadDim%2 != 0 || cfg.Intermediate < 1 || cfg.RopeTheta <= 0 || cfg.SlidingWin < 0:
		return nil, fmt.Errorf("unsupported shape: %d layers, %d/%d heads of %d", cfg.Layers, cfg.Heads, cfg.KVHeads, cfg.HeadDim)
	case block < 2 || block > len(dfCPUCosts.verify):
		return nil, fmt.Errorf("unsupported block of %d", block)
	case num("conv_kernel_size") != 2 || num("conv_group_size") != dfConvGroup || hs%dfConvGroup != 0:
		return nil, fmt.Errorf("unsupported convolution: kernel %d, groups of %d", num("conv_kernel_size"), num("conv_group_size"))
	case rank < 1 || topK < 1 || topK > m.cfg.Vocab:
		return nil, fmt.Errorf("unsupported selector: rank %d, top %d", rank, topK)
	}
	// Muse Glimmer's draft scores the head's output as it is, without the
	// target's scale and cap. One that says otherwise would be misread.
	for _, k := range []string{"logit_scale", "final_logit_softcapping", "selector_softcap_after_correction"} {
		if _, ok := f.KV("dflash." + k); ok {
			return nil, fmt.Errorf("unsupported key dflash.%s", k)
		}
	}
	d := &dflash2CPU{m: m, first: -1, layers: make([]dfCPULayer, cfg.Layers)}
	d.dfDecoder = dfDecoder{dev: d, block: block, nCtx: nCtx, width: adaptiveWidth{costs: dfCPUCosts}}
	for _, l := range f.Ints("dflash.target_layers") {
		if l < 0 || int(l) >= len(m.blocks) {
			return nil, fmt.Errorf("the draft reads layer %d of a target of %d", l, len(m.blocks))
		}
		d.taps = append(d.taps, int(l))
	}
	mask, ok := f.Int("tokenizer.ggml.mask_token_id")
	if len(d.taps) == 0 || !ok || mask < 0 || int(mask) >= m.cfg.Vocab {
		return nil, errors.New("no target layers or no mask token")
	}
	d.mask = make([]float32, hs)
	m.embedRow(int(mask), d.mask)
	d.net = &qwen{cfg: cfg, headSz: cfg.HeadDim, blocks: make([]qblock, cfg.Layers)}

	// Everything else is a tensor, loaded several at a time.
	var wg sync.WaitGroup
	var mu sync.Mutex
	var failed error
	slots := make(chan struct{}, min(runtime.NumCPU(), 8))
	load := func(fn func() error) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			slots <- struct{}{}
			err := fn()
			<-slots
			if err != nil {
				mu.Lock()
				failed = err
				mu.Unlock()
			}
		}()
	}
	vec := func(dst *[]float32, n int, name string) {
		load(func() error {
			t, err := f.Tensor(name)
			if err == nil && len(t.Data) != n {
				err = fmt.Errorf("%s holds %d values, not %d", name, len(t.Data), n)
			}
			if err == nil {
				*dst = t.Data
			}
			return err
		})
	}
	mat := func(dst **qmat, in, out int, names ...string) {
		load(func() (err error) {
			*dst, err = dfMatrix(f, in, out, names...)
			return err
		})
	}
	qDim, kvDim := cfg.Heads*cfg.HeadDim, cfg.KVHeads*cfg.HeadDim
	mat(&d.fc, len(d.taps)*hs, hs, "fc.weight")
	vec(&d.encNorm, hs, "enc.output_norm.weight")
	vec(&d.outNorm, hs, "output_norm.weight")
	load(func() (err error) {
		d.selHidden, err = dfFloatMatrix(f, hs, rank, "selector_hidden.weight")
		return err
	})
	load(func() (err error) {
		if d.sel, err = newDFSelector(f, rank, topK); err != nil {
			return err
		}
		if want := 2 * rank * m.cfg.Vocab; len(d.sel.pred) != want || len(d.sel.succ) != want {
			return fmt.Errorf("the selector's tables are not %d tokens by %d", m.cfg.Vocab, rank)
		}
		return nil
	})
	for i := range d.layers {
		p := fmt.Sprintf("blk.%d.", i)
		l, b := &d.layers[i], &d.net.blocks[i]
		b.window = cfg.SlidingWin
		vec(&b.ln1, hs, p+"attn_norm.weight")
		vec(&b.ln2, hs, p+"ffn_norm.weight")
		vec(&b.qNorm, cfg.HeadDim, p+"attn_q_norm.weight")
		vec(&b.kNorm, cfg.HeadDim, p+"attn_k_norm.weight")
		vec(&l.attnBase, 4*hs, p+"attn_conv_base")
		vec(&l.ffnBase, 4*hs, p+"ffn_conv_base")
		mat(&l.attnProj, hs, 4*hs/dfConvGroup, p+"attn_conv_proj.weight")
		mat(&l.ffnProj, hs, 4*hs/dfConvGroup, p+"ffn_conv_proj.weight")
		mat(&b.qQKV, hs, qDim+2*kvDim, p+"attn_q.weight", p+"attn_k.weight", p+"attn_v.weight")
		mat(&l.kv, hs, 2*kvDim, p+"attn_k.weight", p+"attn_v.weight")
		mat(&b.qo, qDim, hs, p+"attn_output.weight")
		mat(&b.qGU, hs, 2*cfg.Intermediate, p+"ffn_gate.weight", p+"ffn_up.weight")
		mat(&b.qDown, cfg.Intermediate, hs, p+"ffn_down.weight")
	}
	wg.Wait()
	if failed != nil {
		return nil, failed
	}
	d.net.initRopeFreqs()
	return d, nil
}

// dfFloatMatrix reads tensors sharing an input width as one float32
// weight of in rows, their outputs side by side.
func dfFloatMatrix(f *gguf.File, in, out int, names ...string) (*tensai.Matrix, error) {
	w := tensai.NewMatrix(in, out)
	off := 0
	for _, name := range names {
		t, err := f.Tensor(name)
		if err != nil {
			return nil, err
		}
		if len(t.Shape) != 2 || t.Shape[1] != in || off+t.Shape[0] > out {
			return nil, fmt.Errorf("%s is %v, not of %d inputs and %d outputs", name, t.Shape, in, out)
		}
		for j := range t.Shape[0] {
			for i, v := range t.Data[j*in : (j+1)*in] {
				w.Data[i*out+off+j] = v
			}
		}
		off += t.Shape[0]
	}
	if off != out {
		return nil, fmt.Errorf("%v have %d outputs, not %d", names, off, out)
	}
	return w, nil
}

// dfMatrix is dfFloatMatrix quantized: Q4_K keeps its nibbles, and
// anything else goes to int8.
func dfMatrix(f *gguf.File, in, out int, names ...string) (*qmat, error) {
	direct, total := in%256 == 0, 0
	for _, name := range names {
		typ, shape, ok := f.Info(name)
		if !ok {
			return nil, fmt.Errorf("no tensor %s", name)
		}
		if len(shape) != 2 || shape[1] != in {
			return nil, fmt.Errorf("%s is %v, not of %d inputs", name, shape, in)
		}
		direct = direct && typ == "Q4_K"
		total += shape[0]
	}
	if direct && total == out {
		return packQ4K(f, names, nil)
	}
	w, err := dfFloatMatrix(f, in, out, names...)
	if err != nil {
		return nil, err
	}
	return quantizeMat(w, 8), nil
}

// record is the target's tap: it keeps the rows entering a tapped layer.
func (d *dflash2CPU) record(layer int, x []float32) {
	for k, l := range d.taps {
		if l != layer {
			continue
		}
		hs := d.m.cfg.HiddenSize
		w := len(d.taps) * hs
		if n := len(x) / hs * w; cap(d.feat) < n {
			d.feat = make([]float32, n)
		} else {
			d.feat = d.feat[:n]
		}
		for r := range len(x) / hs {
			copy(d.feat[r*w+k*hs:(r*w+k*hs)+hs], x[r*hs:(r+1)*hs])
		}
	}
}

// rewind drops the caches' rows from pos on, or all of them when they do
// not reach pos.
func (d *dflash2CPU) rewind(pos int) {
	if d.first < 0 || pos < d.first || pos > d.next {
		d.first = pos
	}
	d.net.truncate(pos - d.first)
	d.next = pos
}

// push adds rows of keys and values at pos on to a layer's cache; the kv
// rows, width apart, hold them side by side.
func (d *dflash2CPU) push(b *qblock, kv []float32, width, pos int) {
	n := d.net
	kvDim := n.cfg.KVHeads * n.headSz
	rows := len(kv) / width
	back := make([]float32, rows*2*kvDim)
	for r := range rows {
		row := back[r*2*kvDim : (r+1)*2*kvDim]
		copy(row, kv[(r+1)*width-2*kvDim:(r+1)*width])
		k, v := row[:kvDim:kvDim], row[kvDim:]
		n.qkNorm(k, b.kNorm, n.headSz)
		n.ropeHeads(k, n.cfg.KVHeads, n.headSz, pos+r, b)
		b.kc = append(b.kc, k)
		b.vc = append(b.vc, v)
	}
}

// norm rms-normalizes the rows of x by w.
func (d *dflash2CPU) norm(x *tensai.Matrix, w []float32) *tensai.Matrix {
	out := tensai.NewMatrix(x.Rows, x.Cols)
	workpool.Run(x.Rows, 1, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			rmsnormInto(out.Data[r*x.Cols:(r+1)*x.Cols], x.Data[r*x.Cols:(r+1)*x.Cols], w, d.net.cfg.RMSEps)
		}
	})
	return out
}

// inject fuses the features of the first n rows of the target's last
// pass, at positions pos on, into every layer's cache.
func (d *dflash2CPU) inject(pos, n int) {
	d.rewind(pos)
	w := len(d.taps) * d.m.cfg.HiddenSize
	g := d.norm(mmb(&tensai.Matrix{Rows: n, Cols: w, Data: d.feat[:n*w]}, nil, d.fc, nil), d.encNorm)
	for i := range d.layers {
		kv := mmb(g, nil, d.layers[i].kv, nil)
		d.push(&d.net.blocks[i], kv.Data, kv.Cols, pos)
	}
	d.next = pos + n
}

// dfConv mixes each row of x with the row before it, by coefficients that
// are a fixed part a channel (base) plus a predicted one a row and
// channel group (dyn). side picks the coefficients of the input or the
// output of a projection, and res is added to the result.
func dfConv(x, dyn *tensai.Matrix, base []float32, side int, res *tensai.Matrix) *tensai.Matrix {
	hs := x.Cols
	groups := hs / dfConvGroup
	out := tensai.NewMatrix(x.Rows, hs)
	b0 := base[side*2*hs : (side*2+1)*hs]
	b1 := base[(side*2+1)*hs : (side*2+2)*hs]
	workpool.Run(x.Rows, 1, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			dy := dyn.Data[r*dyn.Cols+side*2*groups:]
			o, cur := out.Data[r*hs:(r+1)*hs], x.Data[r*hs:(r+1)*hs]
			for c, v := range cur {
				o[c] = v * (dy[c/dfConvGroup] + b0[c])
			}
			if r > 0 {
				dy = dy[groups:]
				for c, v := range x.Data[(r-1)*hs : r*hs] {
					o[c] += v * (dy[c/dfConvGroup] + b1[c])
				}
			}
			if res != nil {
				for c, v := range res.Data[r*hs : (r+1)*hs] {
					o[c] += v
				}
			}
		}
	})
	return out
}

// attend runs a block's queries over the cache, which already holds the
// block's own keys and values: each row sees all of them and the window
// before it.
func (d *dflash2CPU) attend(b *qblock, qkv *tensai.Matrix, pos int) *tensai.Matrix {
	n := d.net
	heads, kvHeads := n.cfg.Heads, n.cfg.KVHeads
	group, qDim := heads/kvHeads, heads*n.headSz
	steps := len(b.kc)
	out := tensai.NewMatrix(qkv.Rows, qDim)
	workpool.Run(qkv.Rows, 1, func(lo, hi int) {
		scores, ws := make([]float32, group*steps), make([]float32, group*steps)
		for r := lo; r < hi; r++ {
			q := qkv.Data[r*qkv.Cols : r*qkv.Cols+qDim]
			n.qkNorm(q, b.qNorm, n.headSz)
			n.ropeHeads(q, heads, n.headSz, pos+r, b)
			start := 0
			if b.window > 0 {
				start = max(0, pos+r-d.first+1-b.window)
			}
			for kh := range kvHeads {
				n.attendSpan(b, q, out.Data[r*qDim:(r+1)*qDim], kh, group, start, steps, scores, ws)
			}
		}
	})
	return out
}

// forecast runs the block after anchor at pos through the draft and
// returns its normalized output rows. The caches come back as they were.
func (d *dflash2CPU) forecast(anchor, pos int) *tensai.Matrix {
	d.rewind(pos)
	hs := d.net.cfg.HiddenSize
	x := tensai.NewMatrix(d.block, hs)
	d.m.embedRow(anchor, x.Data[:hs])
	for r := 1; r < d.block; r++ {
		copy(x.Data[r*hs:], d.mask)
	}
	for i := range d.layers {
		l, b := &d.layers[i], &d.net.blocks[i]
		a := d.norm(x, b.ln1)
		dyn := mmb(a, nil, l.attnProj, nil)
		qkv := mmb(dfConv(a, dyn, l.attnBase, 0, nil), nil, b.qQKV, nil)
		d.push(b, qkv.Data, qkv.Cols, pos)
		att := d.attend(b, qkv, pos)
		x = dfConv(mmb(att, nil, b.qo, nil), dyn, l.attnBase, 1, x)

		a = d.norm(x, b.ln2)
		dyn = mmb(a, nil, l.ffnProj, nil)
		gu := mmb(dfConv(a, dyn, l.ffnBase, 0, nil), nil, b.qGU, nil)
		ff := d.net.cfg.Intermediate
		gate := tensai.NewMatrix(d.block, ff)
		workpool.Run(d.block, 1, func(lo, hi int) {
			for r := lo; r < hi; r++ {
				g := gate.Data[r*ff : (r+1)*ff]
				copy(g, gu.Data[r*2*ff:])
				activate(g, gu.Data[(r*2+1)*ff:(r*2+2)*ff], false)
			}
		})
		x = dfConv(mmb(gate, nil, b.qDown, nil), dyn, l.ffnBase, 1, x)
	}
	d.net.truncate(pos - d.first)
	return d.norm(x, d.outNorm)
}

func (d *dflash2CPU) propose(anchor, pos int) ([]int, []float64) {
	x := d.forecast(anchor, pos)
	hs := x.Cols
	gate := mmb(x, d.selHidden, nil, nil)
	var out []int
	var conf []float64
	prev, survival := anchor, 1.0
	// Row 0 is the anchor's and forecasts nothing.
	for lo := 1; lo < d.block && survival >= dfLongSurvival; lo += dfHeadRows {
		hi := min(lo+dfHeadRows, d.block)
		lg := mmb(&tensai.Matrix{Rows: hi - lo, Cols: hs, Data: x.Data[lo*hs : hi*hs]}, d.m.lmT, d.m.qLmT, nil)
		list := topPairs(lg, d.sel.topK)
		out, conf = d.sel.walk(prev, list, gate.Data[lo*gate.Cols:hi*gate.Cols], out, conf)
		prev = out[len(out)-1]
		for _, p := range conf[lo-1:] {
			survival *= p
		}
	}
	return out, conf
}

// topPairs returns the k largest values of each row as (column, value)
// pairs, largest first and the earlier column before an equal one.
func topPairs(m *tensai.Matrix, k int) []float32 {
	out := make([]float32, m.Rows*k*2)
	workpool.Run(m.Rows, 1, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			top := out[r*k*2 : (r+1)*k*2]
			n := 0
			for c, v := range m.Data[r*m.Cols : (r+1)*m.Cols] {
				if n == k && v <= top[2*k-1] {
					continue
				}
				i := min(n, k-1)
				for ; i > 0 && top[2*i-1] < v; i-- {
					top[2*i], top[2*i+1] = top[2*i-2], top[2*i-1]
				}
				top[2*i], top[2*i+1] = float32(c), v
				n = min(n+1, k)
			}
		}
	})
	return out
}

func (d *dflash2CPU) plain(token, pos int, greedy bool) []float32 {
	lg := d.step(token, pos)
	if greedy {
		return []float32{float32(sample(lg, 0, 1, nil))}
	}
	return lg
}

func (d *dflash2CPU) check(block []int, pos int, greedy bool) []float32 {
	lg := d.m.prefillLogits(block, pos)
	if !greedy {
		return lg.Data
	}
	out := make([]float32, lg.Rows)
	workpool.Run(lg.Rows, 1, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			out[r] = float32(sample(lg.Data[r*lg.Cols:(r+1)*lg.Cols], 0, 1, nil))
		}
	})
	return out
}

func (d *dflash2CPU) keep(pos, n int) {
	d.m.truncate(pos + n)
	d.inject(pos, n)
}

// prefill and step are the target's, the draft fed alongside.
func (d *dflash2CPU) prefill(tokens []int, pos int) []float32 {
	for len(tokens) > dfPrefillRows {
		d.m.forwardBatch(tokens[:dfPrefillRows], pos)
		d.inject(pos, dfPrefillRows)
		tokens, pos = tokens[dfPrefillRows:], pos+dfPrefillRows
	}
	lg := d.m.prefill(tokens, pos)
	d.inject(pos, len(tokens))
	return lg
}

func (d *dflash2CPU) step(token, pos int) []float32 {
	lg := d.m.step(token, pos)
	d.inject(pos, 1)
	return lg
}

// reset forgets the target's context and the draft's.
func (d *dflash2CPU) reset() {
	d.m.reset()
	d.net.truncate(0)
	d.first, d.next = -1, 0
}
