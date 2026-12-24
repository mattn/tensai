package llm

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	tensai "github.com/mattn/tensai"
)

// dfTestDraft is a small DFlash2 draft: its metadata, and its tensors as
// ggufs shape them, innermost dimension first.
type dfTestDraft struct {
	kv      map[string]any
	names   []string
	dims    map[string][]int
	tensors map[string][]float32
}

const (
	dfTestHidden = 32
	dfTestVocab  = 40
	dfTestHead   = 8
	dfTestHeads  = 4
	dfTestKV     = 2
	dfTestFF     = 48
	dfTestWindow = 6
	dfTestLayers = 2
	dfTestRank   = 3
)

func newDFTestDraft() *dfTestDraft {
	d := &dfTestDraft{dims: map[string][]int{}, tensors: map[string][]float32{}, kv: map[string]any{
		"general.architecture": "dflash", "dflash.block_count": uint32(dfTestLayers),
		"dflash.embedding_length": uint32(dfTestHidden), "dflash.feed_forward_length": uint32(dfTestFF),
		"dflash.attention.head_count": uint32(dfTestHeads), "dflash.attention.head_count_kv": uint32(dfTestKV),
		"dflash.attention.key_length": uint32(dfTestHead), "dflash.attention.sliding_window": uint32(dfTestWindow),
		"dflash.attention.causal": false, "dflash.attention.layer_norm_rms_epsilon": float32(1e-5),
		"dflash.rope.freq_base": float32(10000), "dflash.block_size": uint32(5),
		"dflash.conv_kernel_size": uint32(2), "dflash.conv_group_size": uint32(16),
		"dflash.selector_rank": uint32(dfTestRank), "dflash.selector_top_k": uint32(4),
		"dflash.target_layers": []int32{1, 3}, "tokenizer.ggml.mask_token_id": uint32(39),
	}}
	rng := rand.New(rand.NewPCG(7, 11))
	add := func(name string, mean, dev float64, dims ...int) {
		n := 1
		for _, v := range dims {
			n *= v
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(mean + dev*rng.NormFloat64())
		}
		d.names = append(d.names, name)
		d.dims[name], d.tensors[name] = dims, v
	}
	const hs, q, kv = dfTestHidden, dfTestHeads * dfTestHead, dfTestKV * dfTestHead
	add("fc.weight", 0, 0.2, 2*hs, hs)
	add("enc.output_norm.weight", 1, 0.1, hs)
	add("output_norm.weight", 1, 0.1, hs)
	add("selector_hidden.weight", 0, 0.3, hs, dfTestRank)
	add("selector_predecessor.weight", 0, 0.5, dfTestRank, dfTestVocab)
	add("selector_successor.weight", 0, 0.5, dfTestRank, dfTestVocab)
	for _, p := range []string{"blk.0.", "blk.1."} {
		add(p+"attn_norm.weight", 1, 0.1, hs)
		add(p+"ffn_norm.weight", 1, 0.1, hs)
		add(p+"attn_q_norm.weight", 1.5, 0.1, dfTestHead)
		add(p+"attn_k_norm.weight", 1, 0.1, dfTestHead)
		add(p+"attn_conv_base", 0.3, 0.3, hs, 2, 2)
		add(p+"ffn_conv_base", 0.3, 0.3, hs, 2, 2)
		add(p+"attn_conv_proj.weight", 0, 0.1, hs, 4*hs/16)
		add(p+"ffn_conv_proj.weight", 0, 0.1, hs, 4*hs/16)
		add(p+"attn_q.weight", 0, 0.2, hs, q)
		add(p+"attn_k.weight", 0, 0.2, hs, kv)
		add(p+"attn_v.weight", 0, 0.2, hs, kv)
		add(p+"attn_output.weight", 0, 0.2, q, hs)
		add(p+"ffn_gate.weight", 0, 0.2, hs, dfTestFF)
		add(p+"ffn_up.weight", 0, 0.2, hs, dfTestFF)
		add(p+"ffn_down.weight", 0, 0.2, dfTestFF, hs)
	}
	return d
}

// write stores the draft as a gguf of float32 tensors.
func (d *dfTestDraft) write(t *testing.T) string {
	t.Helper()
	le := binary.LittleEndian
	b := []byte("GGUF")
	str := func(s string) { b = append(le.AppendUint64(b, uint64(len(s))), s...) }
	b = le.AppendUint32(b, 3)
	b = le.AppendUint64(b, uint64(len(d.names)))
	b = le.AppendUint64(b, uint64(len(d.kv)))
	for k, v := range d.kv {
		str(k)
		switch v := v.(type) {
		case uint32:
			b = le.AppendUint32(le.AppendUint32(b, 4), v)
		case float32:
			b = le.AppendUint32(le.AppendUint32(b, 6), math.Float32bits(v))
		case bool:
			b = append(le.AppendUint32(b, 7), 0)
			if v {
				b[len(b)-1] = 1
			}
		case string:
			b = le.AppendUint32(b, 8)
			str(v)
		case []int32:
			b = le.AppendUint64(le.AppendUint32(le.AppendUint32(b, 9), 5), uint64(len(v)))
			for _, x := range v {
				b = le.AppendUint32(b, uint32(x))
			}
		default:
			t.Fatalf("%s: %T", k, v)
		}
	}
	var data []byte
	for _, n := range d.names {
		str(n)
		b = le.AppendUint32(b, uint32(len(d.dims[n])))
		for _, v := range d.dims[n] {
			b = le.AppendUint64(b, uint64(v))
		}
		b = le.AppendUint64(le.AppendUint32(b, 0), uint64(len(data)))
		for _, v := range d.tensors[n] {
			data = le.AppendUint32(data, math.Float32bits(v))
		}
		data = append(data, make([]byte, -len(data)&31)...)
	}
	b = append(b, make([]byte, -len(b)&31)...)
	p := filepath.Join(t.TempDir(), "draft.gguf")
	if err := os.WriteFile(p, append(b, data...), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

// dfTestTarget is a four-layer Muse Glimmer the test draft fits.
func dfTestTarget() *qwen {
	cfg := config{
		ModelType: "muse-glimmer", Layers: 4, Heads: 4, KVHeads: 2, HiddenSize: dfTestHidden, HeadDim: 8,
		Intermediate: 48, SlidingWin: 9, RopeTheta: 500000, RopeThetaSWA: 500000, RMSEps: 1e-5, PostNormEps: 1e-8,
		LogitCap: 20, LogitScale: 0.2, EmbedNorm: true, Vocab: dfTestVocab, SWAPattern: []bool{true, true, true, false},
	}
	rng := rand.New(rand.NewPCG(3, 5))
	vec := func(n int, mean, dev float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(mean + dev*rng.NormFloat64())
		}
		return v
	}
	mat := func(r, c int) *tensai.Matrix { return &tensai.Matrix{Rows: r, Cols: c, Data: vec(r*c, 0, 0.3)} }
	hs, qDim, kvDim := cfg.HiddenSize, 32, 16
	m := &qwen{cfg: cfg, headSz: 8, blocks: make([]qblock, 4), normW: vec(hs, 1, 0.1), lmT: mat(hs, cfg.Vocab)}
	m.embed = &tensai.Tensor{Shape: []int{cfg.Vocab, hs}, Data: vec(cfg.Vocab*hs, 0, 2)}
	for i := range m.blocks {
		b := &m.blocks[i]
		blockShape(b, cfg, i)
		b.ln1, b.ln2, b.postAttn, b.postFFN = vec(hs, 1, 0.1), vec(hs, 1, 0.1), vec(hs, 1, 0.1), vec(hs, 1, 0.1)
		b.qNorm, b.kNorm = vec(8, 3.87, 0.1), vec(8, 1, 0.1)
		b.wQKV, b.wAttnGate, b.wo = mat(hs, qDim+2*kvDim), mat(hs, qDim), mat(qDim, hs)
		b.wGU, b.wDown = mat(hs, 2*cfg.Intermediate), mat(cfg.Intermediate, hs)
	}
	m.initRopeFreqs()
	return m
}

func dfTestLoad(t *testing.T, d *dfTestDraft, m *qwen, nCtx int) *dflash2CPU {
	t.Helper()
	c, err := newDFlash2CPU(m, d.write(t), nCtx)
	if err != nil {
		t.Fatal(err)
	}
	// Windows cannot delete the file while it is open.
	t.Cleanup(func() {
		if err := c.close(); err != nil {
			t.Error(err)
		}
	})
	return c
}

type dfRows [][]float64

// reference computes the draft's normalized output for a block at
// position len(feats), straight from the definition: every position's
// keys and values, the injected ones from feats, and no cache.
func (d *dfTestDraft) reference(feats, block dfRows) dfRows {
	vec := func(n string) []float32 { return d.tensors[n] }
	norm := func(x dfRows, w []float32) dfRows {
		out := make(dfRows, len(x))
		for r, row := range x {
			var ss float64
			for _, v := range row {
				ss += v * v
			}
			for i, v := range row {
				out[r] = append(out[r], v/math.Sqrt(ss/float64(len(row))+1e-5)*float64(w[i]))
			}
		}
		return out
	}
	mul := func(x dfRows, name string) dfRows {
		w, in := vec(name), d.dims[name][0]
		out := make(dfRows, len(x))
		for r := range x {
			for j := range d.dims[name][1] {
				var s float64
				for i := range in {
					s += x[r][i] * float64(w[j*in+i])
				}
				out[r] = append(out[r], s)
			}
		}
		return out
	}
	conv := func(x, dyn dfRows, base []float32, side int) dfRows {
		out := make(dfRows, len(x))
		for r := range x {
			out[r] = make([]float64, dfTestHidden)
			for c := range out[r] {
				for tap := 0; tap < 2 && tap <= r; tap++ {
					k := dyn[r][side*2*2+tap*2+c/16] + float64(base[(side*2+tap)*dfTestHidden+c])
					out[r][c] += k * x[r-tap][c]
				}
			}
		}
		return out
	}
	add := func(a, b dfRows) dfRows {
		for r := range a {
			for i := range a[r] {
				a[r][i] += b[r][i]
			}
		}
		return a
	}
	// head h of row x at position p, normalized by w and rotated.
	head := func(x []float64, h, p int, w []float32) []float64 {
		v := slices.Clone(norm(dfRows{x[h*dfTestHead : (h+1)*dfTestHead]}, w)[0])
		for i := range dfTestHead / 2 {
			sn, cs := math.Sincos(float64(p) * math.Pow(10000, -2*float64(i)/dfTestHead))
			a, b := v[i], v[i+dfTestHead/2]
			v[i], v[i+dfTestHead/2] = a*cs-b*sn, b*cs+a*sn
		}
		return v
	}
	g := norm(mul(feats, "fc.weight"), vec("enc.output_norm.weight"))
	x, pos := block, len(feats)
	for _, p := range []string{"blk.0.", "blk.1."} {
		a := norm(x, vec(p+"attn_norm.weight"))
		dyn := mul(a, p+"attn_conv_proj.weight")
		c := conv(a, dyn, vec(p+"attn_conv_base"), 0)
		q := mul(c, p+"attn_q.weight")
		k := append(mul(g, p+"attn_k.weight"), mul(c, p+"attn_k.weight")...)
		v := append(mul(g, p+"attn_v.weight"), mul(c, p+"attn_v.weight")...)
		att := make(dfRows, len(x))
		for r := range x {
			for h := range dfTestHeads {
				kh := h * dfTestKV / dfTestHeads
				qh := head(q[r], h, pos+r, vec(p+"attn_q_norm.weight"))
				out, sum := make([]float64, dfTestHead), 0.0
				for j := max(0, pos+r-dfTestWindow+1); j < len(k); j++ {
					var s float64
					for i, kv := range head(k[j], kh, j, vec(p+"attn_k_norm.weight")) {
						s += qh[i] * kv
					}
					s = math.Exp(s / math.Sqrt(dfTestHead))
					sum += s
					for i := range out {
						out[i] += s * v[j][kh*dfTestHead+i]
					}
				}
				for _, o := range out {
					att[r] = append(att[r], o/sum)
				}
			}
		}
		x = add(conv(mul(att, p+"attn_output.weight"), dyn, vec(p+"attn_conv_base"), 1), x)
		a = norm(x, vec(p+"ffn_norm.weight"))
		dyn = mul(a, p+"ffn_conv_proj.weight")
		c = conv(a, dyn, vec(p+"ffn_conv_base"), 0)
		gate, up := mul(c, p+"ffn_gate.weight"), mul(c, p+"ffn_up.weight")
		for r := range gate {
			for i, z := range gate[r] {
				gate[r][i] = z / (1 + math.Exp(-z)) * up[r][i]
			}
		}
		x = add(conv(mul(gate, p+"ffn_down.weight"), dyn, vec(p+"ffn_conv_base"), 1), x)
	}
	return norm(x, vec("output_norm.weight"))
}

// The draft's block must match the definition computed without a cache,
// however the context reached it: in one pass, in steps, or again after a
// rewind. int8 weights leave a small difference.
func TestDFlash2CPUForecast(t *testing.T) {
	src, m := newDFTestDraft(), dfTestTarget()
	d := dfTestLoad(t, src, m, 64)
	ctx := []int{4, 8, 15, 16, 23, 2, 11, 38, 1}

	var feats dfRows
	d.prefill(ctx, 0)
	for r := range ctx {
		var row []float64
		for _, v := range d.feat[r*2*dfTestHidden : (r+1)*2*dfTestHidden] {
			row = append(row, float64(v))
		}
		feats = append(feats, row)
	}
	const anchor = 17
	block := make(dfRows, d.block)
	for r := range block {
		tk := 39
		if r == 0 {
			tk = anchor
		}
		for _, v := range m.embed.Data[tk*dfTestHidden : (tk+1)*dfTestHidden] {
			block[r] = append(block[r], float64(v))
		}
	}
	want := src.reference(feats, block)
	check := func(how string) {
		t.Helper()
		got := d.forecast(anchor, len(ctx))
		var diff, size float64
		for r := range want {
			for i, w := range want[r] {
				e := float64(got.Data[r*got.Cols+i]) - w
				diff, size = diff+e*e, size+w*w
			}
		}
		if rel := math.Sqrt(diff / size); rel > 0.03 {
			t.Errorf("%s: the block is off by %.3f of its size", how, rel)
		}
		if n := len(d.net.blocks[0].kc); n != len(ctx) {
			t.Errorf("%s: %d rows cached after a forecast, want %d", how, n, len(ctx))
		}
	}
	check("one pass")
	check("again")
	m.truncate(4)
	d.prefill(ctx[4:7], 4)
	d.step(ctx[7], 7)
	d.step(ctx[8], 8)
	check("after a rewind and steps")
	d.reset()
	for i, tk := range ctx {
		d.step(tk, i)
	}
	check("in steps")
}

// A tap must show the rows entering a layer: stopping the target's stack
// there gives the same rows.
func TestDFlash2CPUTaps(t *testing.T) {
	m := dfTestTarget()
	d := dfTestLoad(t, newDFTestDraft(), m, 64)
	ctx := []int{3, 1, 4}
	d.prefill(ctx, 0)
	for k, layer := range d.taps {
		cut := dfTestTarget()
		cut.blocks = cut.blocks[:layer]
		x := cut.forwardBatch(ctx, 0)
		for r := range ctx {
			if !slices.Equal(d.feat[(2*r+k)*dfTestHidden:(2*r+k+1)*dfTestHidden], x.Data[r*dfTestHidden:(r+1)*dfTestHidden]) {
				t.Errorf("layer %d, row %d: not the layer's input", layer, r)
			}
		}
	}
}

// dfOracle proposes the known continuation with every stride-th token
// wrong, so that rounds end in full, partial and no acceptance.
type dfOracle struct {
	*dflash2CPU
	truth  []int // by position
	stride int
}

func (o *dfOracle) propose(anchor, pos int) ([]int, []float64) {
	o.dflash2CPU.propose(anchor, pos) // must leave the caches alone
	var out []int
	var conf []float64
	for i := pos + 1; i < pos+o.block; i++ {
		tk := 0
		if i < len(o.truth) {
			tk = o.truth[i]
		}
		if i%o.stride == 0 {
			tk = (tk + 1) % dfTestVocab
		}
		out, conf = append(out, tk), append(conf, 0.9)
	}
	return out, conf
}

// Whatever is proposed, a greedy decode is the target's own, and the
// caches end up holding just what was fed.
func TestDFlash2CPUGreedyMatchesPlain(t *testing.T) {
	prompt := []int{7, 3, 9, 21, 30}
	const n = 40
	plainM := dfTestTarget()
	lg := plainM.prefill(prompt, 0)
	want := slices.Clone(prompt)
	for range n {
		next := sample(lg, 0, 1, nil)
		want = append(want, next)
		lg = plainM.step(next, len(want)-1)
	}
	never := func(int) bool { return false }
	src := newDFTestDraft()
	for _, stride := range []int{1, 3, 7, 1000} {
		m := dfTestTarget()
		d := dfTestLoad(t, src, m, 64)
		d.dev = &dfOracle{dflash2CPU: d, truth: want, stride: stride}
		got := slices.Clone(prompt)
		finish, pending, end := d.generate(d.prefill(prompt, 0), len(prompt), n, 0, 1, nil, never, func(tk int) bool {
			got = append(got, tk)
			return true
		})
		if !slices.Equal(got, want) {
			t.Errorf("stride %d: %v, want %v", stride, got[len(prompt):], want[len(prompt):])
		}
		if stride == 1000 && d.rounds > n/3 {
			t.Errorf("%d rounds for %d tokens with every proposal right", d.rounds, n)
		}
		fed := len(got)
		if pending >= 0 {
			fed--
		}
		if finish != "length" || end != fed || len(m.blocks[0].kc) != fed || d.next != fed {
			t.Errorf("stride %d: %s at %d with %d and %d cached, want %d", stride, finish, end, len(m.blocks[0].kc), d.next, fed)
		}
	}
	// The draft's own proposals, an end marker, and a full context.
	m := dfTestTarget()
	d := dfTestLoad(t, src, m, 30)
	var got []int
	finish, _, _ := d.generate(d.prefill(prompt, 0), len(prompt), n, 0, 1, nil, never, func(tk int) bool {
		got = append(got, tk)
		return true
	})
	if k := len(prompt) + len(got); finish != "length" || k != 29 || !slices.Equal(got, want[len(prompt):k]) {
		t.Errorf("a full context ended with %q after %v", finish, got)
	}
	at := slices.Index(want[len(prompt)+6:], want[len(prompt)+6]) + len(prompt) + 6
	first := slices.Index(want[len(prompt):], want[at])
	d.reset()
	got = nil
	finish, _, _ = d.generate(d.prefill(prompt, 0), len(prompt), n, 0, 1, nil, func(tk int) bool { return tk == want[at] }, func(tk int) bool {
		got = append(got, tk)
		return true
	})
	if finish != "stop" || len(got) != first {
		t.Errorf("an end marker ended with %q after %d tokens, want %d", finish, len(got), first)
	}
}

// Sampling through the draft must follow the target's distribution.
func TestDFlash2CPUSampling(t *testing.T) {
	prompt := []int{7, 3, 9}
	m := dfTestTarget()
	d := dfTestLoad(t, newDFTestDraft(), m, 64)
	first := d.prefill(prompt, 0)
	p1 := sampleDistribution(first, 0.8, 1)
	want := make([]float64, dfTestVocab)
	plain := dfTestTarget()
	for a, pa := range p1 {
		plain.reset()
		plain.prefill(prompt, 0)
		for b, pb := range sampleDistribution(plain.step(a, len(prompt)), 0.8, 1) {
			want[b] += pa * pb
		}
	}
	rng := rand.New(rand.NewPCG(1, 2))
	got := make([]float64, dfTestVocab)
	const n = 4000
	for range n {
		m.truncate(len(prompt))
		d.rewind(len(prompt))
		var out []int
		d.generate(slices.Clone(first), len(prompt), 2, 0.8, 1, rng, func(int) bool { return false }, func(tk int) bool {
			out = append(out, tk)
			return true
		})
		got[out[1]] += 1.0 / n
	}
	var tv float64
	for i := range got {
		tv += math.Abs(got[i]-want[i]) / 2
	}
	if tv > 0.05 {
		t.Errorf("the second token's distribution is %.3f away from the target's", tv)
	}
}

// dfTok spells the test vocabulary in runes of its own and maps any other
// text onto it, so that an answer sent back encodes to what it was.
type dfTok struct{}

func (dfTok) Encode(text string) []int {
	var ids []int
	for _, r := range text {
		if r >= 0x4e00 && r < 0x4e00+dfTestVocab {
			ids = append(ids, int(r-0x4e00))
		} else {
			ids = append(ids, int(r)%dfTestVocab)
		}
	}
	return ids
}

func (dfTok) Decode(ids []int) string {
	var b strings.Builder
	for _, id := range ids {
		b.WriteRune(rune(0x4e00 + id))
	}
	return b.String()
}

func (k dfTok) DecodeNext(_, id int) string { return k.Decode([]int{id}) }

// A server keeps its cache from one request to the next: a conversation
// that goes on must read the same with the draft as without it.
func TestDFlash2CPUServe(t *testing.T) {
	src := newDFTestDraft()
	serve := func(draft bool) (answers []string, rounds int) {
		m := dfTestTarget()
		s := &server{model: m, tok: dfTok{}, nCtx: 400, topP: 1, imEnd: -1, eot: -1,
			prefill: m.prefill, step: m.step, reset: m.reset}
		s.cache.enabled = true
		if draft {
			d := dfTestLoad(t, src, m, s.nCtx)
			s.df, s.prefill, s.step, s.reset = &d.dfDecoder, d.prefill, d.step, d.reset
		}
		talk := `{"role":"user","content":"hello"}`
		for _, next := range []string{"and then", "more", "again"} {
			w := post(t, s, `{"temperature":0,"max_tokens":11,"messages":[`+talk+`]}`)
			var got struct {
				Choices []struct {
					Message struct {
						Content string `json:"content"`
					} `json:"message"`
				} `json:"choices"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil || len(got.Choices) != 1 {
				t.Fatalf("%v: %s", err, w.Body)
			}
			a := got.Choices[0].Message.Content
			answers = append(answers, a)
			if n := len(m.blocks[0].kc); n < len(s.cache.live) {
				t.Errorf("draft %v: the server believes %d tokens are cached, the model holds %d", draft, len(s.cache.live), n)
			}
			talk += `,{"role":"assistant","content":"` + a + `"},{"role":"user","content":"` + next + `"}`
			if draft {
				rounds += s.df.rounds
			}
		}
		return answers, rounds
	}
	want, _ := serve(false)
	got, rounds := serve(true)
	if !slices.Equal(got, want) {
		t.Errorf("answers with the draft %q, without %q", got, want)
	}
	if rounds == 0 {
		t.Error("nothing was drafted")
	}
}

func TestDFlash2CPURejects(t *testing.T) {
	for name, c := range map[string]struct {
		edit func(*dfTestDraft)
		want string
	}{
		"architecture": {func(d *dfTestDraft) { d.kv["general.architecture"] = "qwen3" }, "not a DFlash2 draft"},
		"hidden size":  {func(d *dfTestDraft) { d.kv["dflash.embedding_length"] = uint32(64) }, "hidden size"},
		"causal":       {func(d *dfTestDraft) { d.kv["dflash.attention.causal"] = true }, "non-causal"},
		"no causal":    {func(d *dfTestDraft) { delete(d.kv, "dflash.attention.causal") }, "non-causal"},
		"block":        {func(d *dfTestDraft) { d.kv["dflash.block_size"] = uint32(17) }, "block of 17"},
		"taps":         {func(d *dfTestDraft) { d.kv["dflash.target_layers"] = []int32{1, 4} }, "layer 4"},
		"mask":         {func(d *dfTestDraft) { delete(d.kv, "tokenizer.ggml.mask_token_id") }, "mask token"},
		"scale":        {func(d *dfTestDraft) { d.kv["dflash.logit_scale"] = float32(0.2) }, "logit_scale"},
		"missing":      {func(d *dfTestDraft) { d.names = d.names[1:] }, "fc.weight"},
		"narrow": {func(d *dfTestDraft) {
			d.dims["blk.1.attn_v.weight"] = []int{dfTestHidden, 8}
			d.tensors["blk.1.attn_v.weight"] = d.tensors["blk.1.attn_v.weight"][:dfTestHidden*8]
		}, "outputs"},
	} {
		d := newDFTestDraft()
		c.edit(d)
		if _, err := newDFlash2CPU(dfTestTarget(), d.write(t), 64); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one about %q", name, err, c.want)
		}
	}
}
