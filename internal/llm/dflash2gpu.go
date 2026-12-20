package llm

// DFlash2 speculative decoding for Qwen4 on the device. The draft is a
// five-layer block-diffusion model: the target's hyper-connection mixer
// output at a few layers is fused into the draft's attention cache
// (inject), and a block of the anchor token followed by masks is run
// through it at once to forecast the next tokens (forecast). Its
// selector then picks a chain from each position's top candidates, the
// target checks the chain in one pass and keeps the prefix it agrees
// with, and the rows it keeps are injected for the next block.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"time"

	tensai "github.com/mattn/tensai"
	"github.com/mattn/tensai/encoding/gguf"
	"github.com/mattn/tensai/gpu"
)

const dflashWGSL = `
var<workgroup> dsc: array<f32, 2048>;
var<workgroup> dacc: array<f32, 256>;

// The draft's convolution over a block, a thread a channel of every row:
// b4[r][c] = b1[r][c] * (b2[r][s][0][c/16] + b3[s][0][c]) + b1[r-1][c] *
// (b2[r][s][1][c/16] + b3[s][1][c]), side s = p0, plus b5[r][c] when p1:
// b2 = the rows' dynamic coefficients, 512 a row, b3 = the static ones.
@compute @workgroup_size(256)
fn dn_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let r = gid.y;
    if (c >= 2048u) {
        return;
    }
    let side = P.p0;
    let j = r * 2048u + c;
    let dy = r * 512u + side * 256u + c / 16u;
    let bs = side * 4096u + c;
    var v = b1[j] * (b2[dy] + b3[bs]);
    if (r > 0u) {
        v += b1[j - 2048u] * (b2[dy + 128u] + b3[bs + 2048u]);
    }
    if (P.p1 != 0u) {
        v += b5[j];
    }
    b4[j] = v;
}

// The heads' norm and rotation, a workgroup a head of a row: heads below
// p2 are queries, normed by b2[0:128] into b3 (p2 heads a row); the rest
// are keys, normed by b2[128:256] into the cache b4 at the row's
// position, with their values copied into b5 (256 a position). p0 = the
// first row's position, p1 = b1's row width, p3, p4 = where a row's keys
// and values start, p5 = eps.
@compute @workgroup_size(256)
fn dn_qk(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let t = li.x;
    let h = wg.x;
    let r = wg.y;
    let isq = h < P.p2;
    var src = r * P.p1 + h * 128u;
    var nw = 0u;
    if (!isq) {
        src = r * P.p1 + P.p3 + (h - P.p2) * 128u;
        nw = 128u;
    }
    var x = 0.0;
    if (t < 128u) {
        x = b1[src + t];
    }
    let ss = wsum256(t, x * x);
    let inv = inverseSqrt(ss / 128.0 + bitcast<f32>(P.p5));
    if (t < 128u) {
        qs[t] = x * inv * b2[nw + t];
    }
    workgroupBarrier();
    if (t < 64u) {
        let pos = P.p0 + r;
        var ang = f32(pos) * pow(10000000.0, -f32(t) / 64.0);
        ang = ang - 6.283185307179586 * floor(ang / 6.283185307179586);
        let a = qs[t];
        let b = qs[t + 64u];
        let lo = a * cos(ang) - b * sin(ang);
        let hi = a * sin(ang) + b * cos(ang);
        if (isq) {
            let o = (r * P.p2 + h) * 128u;
            b3[o + t] = lo;
            b3[o + t + 64u] = hi;
        } else {
            let kh = h - P.p2;
            let o = pos * 256u + kh * 128u;
            b4[o + t] = lo;
            b4[o + t + 64u] = hi;
            let vs = r * P.p1 + P.p4 + kh * 128u;
            b5[o + t] = b1[vs + t];
            b5[o + t + 64u] = b1[vs + t + 64u];
        }
    }
}

// Causal attention of a block's queries over the cache, a workgroup a
// head of a row: the row at position p0 + r reads positions from p1, or
// the last p2 of them, through its own. p3 = heads, p4 = heads a kv
// head; b1 = queries, b2, b3 = key and value caches (256 a position), b4
// = out.
@compute @workgroup_size(256)
fn dn_attn(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let t = li.x;
    let h = wg.x;
    let r = wg.y;
    let end = P.p0 + r + 1u;
    var start = P.p1;
    if (end > P.p2 && end - P.p2 > start) {
        start = end - P.p2;
    }
    let n = end - start;
    let qb = (r * P.p3 + h) * 128u;
    if (t < 128u) {
        qs[t] = b1[qb + t];
    }
    workgroupBarrier();
    let kh = (h / P.p4) * 128u;
    var mx = -3.4e38;
    for (var i = t; i < n; i += 256u) {
        let kb = (start + i) * 256u + kh;
        var s = 0.0;
        for (var d = 0u; d < 128u; d++) {
            s += qs[d] * b2[kb + d];
        }
        s *= 0.08838834764831845;
        dsc[i] = s;
        mx = max(mx, s);
    }
    let m = wmax256(t, mx);
    var sum = 0.0;
    for (var i = t; i < n; i += 256u) {
        let e = exp(dsc[i] - m);
        dsc[i] = e;
        sum += e;
    }
    let tot = wsum256(t, sum);
    let d = t % 128u;
    var acc = 0.0;
    for (var i = t / 128u; i < n; i += 2u) {
        acc += dsc[i] * b3[(start + i) * 256u + kh + d];
    }
    dacc[t] = acc;
    workgroupBarrier();
    if (t < 128u) {
        b4[qb + t] = (dacc[t] + dacc[t + 128u]) / tot;
    }
}

// The top 16 of a row's p0 entries in chunks of 4096, a workgroup a
// chunk of a row: b2[row][chunk][k] = (id, value) pairs, best first. The
// entries are b1's row p2 + wg.y of values, or of (id, value) pairs when
// p1, ids as floats.
@compute @workgroup_size(256)
fn dn_topk(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let t = li.x;
    let n = P.p0;
    let rr = wg.y + P.p2;
    let base = wg.x * 4096u;
    var v: array<f32, 16>;
    var ids: array<u32, 16>;
    for (var j = 0u; j < 16u; j++) {
        let i = base + j * 256u + t;
        var val = -3.4e38;
        var id = 0xffffffffu;
        if (i < n) {
            if (P.p1 != 0u) {
                let a = (rr * n + i) * 2u;
                id = u32(b1[a]);
                val = b1[a + 1u];
            } else {
                id = i;
                val = b1[rr * n + i];
            }
        }
        v[j] = val;
        ids[j] = id;
    }
    for (var k = 0u; k < 16u; k++) {
        var bv = -3.4e38;
        var bi = 0xffffffffu;
        for (var j = 0u; j < 16u; j++) {
            if (v[j] > bv || (v[j] == bv && ids[j] < bi)) {
                bv = v[j];
                bi = ids[j];
            }
        }
        var best = 0.0;
        let w = wargmax(t, bv, bi, &best);
        for (var j = 0u; j < 16u; j++) {
            if (ids[j] == w) {
                v[j] = -3.4e38;
                ids[j] = 0xffffffffu;
            }
        }
        if (t == 0u) {
            let o = ((wg.y * nw.x + wg.x) * 16u + k) * 2u;
            b2[o] = f32(w);
            b2[o + 1u] = best;
        }
    }
}
`

// The draft's shape, which its kernels assume.
const (
	dfHidden = 2048
	dfHeads  = 16
	dfKV     = 2
	dfHead   = 128
	dfFF     = 6144
	dfDyn    = 512 // a row's conv coefficients: 2 sides, 2 taps, 128 groups
	dfTopK   = 16
	dfRank   = 256
	dfWindow = 2048
)

type dfKernels struct{ conv, qk, attn, topk *gpu.Kernel }

type dfLayer struct {
	attnNorm, ffnNorm, qkNorm, attnBase, ffnBase *gpu.Tensor
	attnProj, ffnProj, qkv, kv, o, gu, down      *gpu.IQMatrix
	kc, vc                                       *gpu.Tensor
}

type dflash2 struct {
	gx     *gpuX4
	f      *gguf.File
	k      dfKernels
	layers []dfLayer
	fc     *gpu.IQMatrix
	// The fused features' norm, the final norm, the selector's gate.
	encNorm, outNorm, selHidden *gpu.Tensor
	// The selector's tables, bfloat16 rows of dfRank a token.
	pred, succ []byte
	taps       []int
	block      int
	mask       []float32 // the mask token's embedding
	eps        float64
	// The first position injected, -1 before any, and the next.
	first, next int
	// The last block's confidences, and how many of a block to verify.
	conf  []float64
	width adaptiveWidth
	// How long the last speculate took after the prompt.
	decode time.Duration
	rounds int       // drafted in the last generate
	es     []float64 // nucleusProb's scratch
	// Scratch, a block's rows (or an injection's, up to x4MaxRows).
	in, h, h2, xn, cv, q, att, gate, lists, list, out *gpu.Tensor
	owned                                             []*gpu.Tensor
	mats                                              []*gpu.IQMatrix
}

// newDFlash2 loads a DFlash2 draft for the target on gx and points the
// target's feature taps at the layers it reads.
func newDFlash2(gx *gpuX4, path string) (d *dflash2, err error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	d = &dflash2{gx: gx, f: f, first: -1}
	defer func() {
		if r := recover(); r != nil {
			d.free()
			d, err = nil, fmt.Errorf("dflash2: %v", r)
		}
	}()
	if a, _ := f.String("general.architecture"); a != "dflash" {
		return nil, fmt.Errorf("dflash2: %s is a %q model", path, a)
	}
	want := map[string]int64{"block_count": 5, "embedding_length": dfHidden, "feed_forward_length": dfFF,
		"attention.head_count": dfHeads, "attention.head_count_kv": dfKV, "attention.key_length": dfHead,
		"attention.value_length": dfHead, "conv_kernel_size": 2, "conv_group_size": 16,
		"selector_rank": dfRank, "selector_top_k": dfTopK, "rope.dimension_count": dfHead,
		"attention.sliding_window": dfWindow}
	for k, v := range want {
		if got, _ := f.Int("dflash." + k); got != v {
			panic(fmt.Sprintf("dflash.%s is %d, the kernels run %d", k, got, v))
		}
	}
	if fb, _ := f.Float("dflash.rope.freq_base"); fb != 1e7 {
		panic(fmt.Sprintf("rope base %g, the kernel rotates by 1e7", fb))
	}
	bs, _ := f.Int("dflash.block_size")
	d.block = int(bs)
	if d.block < 2 || d.block > x4MaxRows {
		panic(fmt.Sprintf("block of %d", d.block))
	}
	d.eps, _ = f.Float("dflash.attention.layer_norm_rms_epsilon")
	for _, l := range f.Ints("dflash.target_layers") {
		d.taps = append(d.taps, int(l))
	}
	mask, ok := f.Int("tokenizer.ggml.mask_token_id")
	if !ok {
		panic("no mask token")
	}
	hs := gx.m.cfg.HiddenSize
	if hs != dfHidden {
		panic(fmt.Sprintf("target hidden size %d", hs))
	}
	d.mask = make([]float32, hs)
	gx.m.embedRow(int(mask), d.mask)

	g := gx.g
	ks := must(g.Compile(x4WGSL+dflashWGSL, "dn_conv", "dn_qk", "dn_attn", "dn_topk"))
	d.k = dfKernels{ks[0], ks[1], ks[2], ks[3]}
	vec := func(names ...string) *gpu.Tensor {
		var v []float32
		for _, n := range names {
			t := must(f.Tensor(n))
			v = append(v, t.Data...)
		}
		t := must(g.Upload(&tensai.Tensor{Shape: []int{1, len(v)}, Data: v}))
		d.owned = append(d.owned, t)
		return t
	}
	zeros := func(n int) *gpu.Tensor {
		t := must(g.NewZeroTensor(1, n))
		d.owned = append(d.owned, t)
		return t
	}
	mat := func(names ...string) *gpu.IQMatrix {
		q := ggufBlocks(g, f, names...)
		d.mats = append(d.mats, q)
		return q
	}
	d.fc = mat("fc.weight")
	if r, c := d.fc.Shape(); r != len(d.taps)*hs || c != hs {
		panic(fmt.Sprintf("fc of %dx%d for %d taps", r, c, len(d.taps)))
	}
	d.encNorm, d.outNorm = vec("enc.output_norm.weight"), vec("output_norm.weight")
	d.selHidden = vec("selector_hidden.weight")
	if d.selHidden.Size() != dfRank*hs {
		panic("selector gate shape")
	}
	// The selector tables are read as BF16; a file that quantized them
	// gets them widened back.
	bf16 := func(n string) []byte {
		typ, raw, err := f.RawTensor(n)
		if err != nil {
			panic(err)
		}
		if typ == "BF16" {
			return raw
		}
		t, err := f.Tensor(n)
		if err != nil {
			panic(err)
		}
		out := make([]byte, 2*len(t.Data))
		for i, v := range t.Data {
			b := math.Float32bits(v)
			b += 0x7fff + b>>16&1 // round to nearest, ties to even
			binary.LittleEndian.PutUint16(out[2*i:], uint16(b>>16))
		}
		return out
	}
	d.pred, d.succ = bf16("selector_predecessor.weight"), bf16("selector_successor.weight")
	nCtx := gx.nCtx
	d.layers = make([]dfLayer, 5)
	for i := range d.layers {
		p := fmt.Sprintf("blk.%d.", i)
		l := &d.layers[i]
		l.attnNorm, l.ffnNorm = vec(p+"attn_norm.weight"), vec(p+"ffn_norm.weight")
		l.qkNorm = vec(p+"attn_q_norm.weight", p+"attn_k_norm.weight")
		l.attnBase, l.ffnBase = vec(p+"attn_conv_base"), vec(p+"ffn_conv_base")
		l.attnProj, l.ffnProj = mat(p+"attn_conv_proj.weight"), mat(p+"ffn_conv_proj.weight")
		l.qkv = mat(p+"attn_q.weight", p+"attn_k.weight", p+"attn_v.weight")
		l.kv = mat(p+"attn_k.weight", p+"attn_v.weight")
		l.o = mat(p + "attn_output.weight")
		l.gu = mat(p+"ffn_gate.weight", p+"ffn_up.weight")
		l.down = mat(p + "ffn_down.weight")
		l.kc, l.vc = zeros(nCtx*dfKV*dfHead), zeros(nCtx*dfKV*dfHead)
	}
	R := x4MaxRows
	d.in, d.h, d.h2, d.xn, d.cv = zeros(R*hs), zeros(R*hs), zeros(R*hs), zeros(R*hs), zeros(R*hs)
	d.q, d.att = zeros(R*hs), zeros(R*hs)
	_, V := gx.lm.Shape()
	chunks := (V + 4095) / 4096
	d.lists = zeros(R * chunks * dfTopK * 2)
	// The final lists, then the gates: one readback a block.
	d.out = zeros(R*dfTopK*2 + R*dfRank)
	d.list, d.gate = must(d.out.View(0, R, dfTopK*2)), must(d.out.View(R*dfTopK*2, R, dfRank))
	masks := make([]float32, 0, (d.block-1)*hs)
	for range d.block - 1 {
		masks = append(masks, d.mask...)
	}
	must(0, d.in.Write(hs, masks))
	gx.setTaps(d.taps)
	return d, nil
}

func (d *dflash2) free() {
	if d == nil {
		return
	}
	for _, q := range d.mats {
		q.Free()
	}
	for _, t := range d.owned {
		t.Free()
	}
	d.mats, d.owned = nil, nil
	if d.f != nil {
		d.f.Close()
		d.f = nil
	}
}

// reset forgets the injected context.
func (d *dflash2) reset() { d.first, d.next = -1, 0 }

// norm rms-normalizes B rows of x by w into out.
func (d *dflash2) norm(x, w, out *gpu.Tensor, B int) {
	gx := d.gx
	gx.groups(gx.k.hcNorm, gpu.Params{dfHidden, f32bits(d.eps), 1}, B, 1, x, w, out)
}

// conv runs side of a layer's convolution over B rows of x into out,
// plus res when it is not nil.
func (d *dflash2) conv(x, dyn, base, out, res *gpu.Tensor, side, B int) {
	flag := uint32(0)
	if res != nil {
		flag = 1
	} else {
		res = d.h
	}
	d.gx.rowsOf(d.k.conv, gpu.Params{uint32(side), flag}, dfHidden, B, x, dyn, base, out, res)
}

// inject fuses the target's features of the n rows of its last pass, at
// positions pos on, into every layer's cache.
func (d *dflash2) inject(pos, n int) {
	gx := d.gx
	if d.first >= 0 && pos != d.next {
		panic(fmt.Sprintf("dflash2: injection at %d after %d", pos, d.next))
	}
	if pos+n > gx.nCtx {
		panic("dflash2: past the context")
	}
	if d.first < 0 {
		d.first = pos
	}
	g := gx.g
	must(0, g.BeginBatch())
	gx.lab("draft.inject")
	feat := view(gx.feat, n, len(d.taps)*dfHidden)
	fused := must(d.fc.MatMul(feat))
	d.norm(fused, d.encNorm, d.xn, n)
	fused.Free()
	xn := view(d.xn, n, dfHidden)
	for i := range d.layers {
		l := &d.layers[i]
		kv := must(l.kv.MatMul(xn))
		gx.groups(d.k.qk, gpu.Params{uint32(pos), dfKV * dfHead * 2, 0, 0, dfKV * dfHead, f32bits(d.eps)},
			dfKV, n, kv, l.qkNorm, d.q, l.kc, l.vc)
		kv.Free()
	}
	must(0, g.Flush())
	d.next = pos + n
}

// propose forecasts the block after anchor at pos and walks the
// selector: block-1 tokens, greedy.
func (d *dflash2) propose(anchor, pos int) []int {
	gx := d.gx
	if pos != d.next || d.first < 0 {
		panic(fmt.Sprintf("dflash2: forecast at %d, injected up to %d", pos, d.next))
	}
	B := d.block
	if pos+B > gx.nCtx {
		panic("dflash2: past the context")
	}
	hs := dfHidden
	row := make([]float32, hs)
	gx.m.embedRow(anchor, row)
	must(0, d.in.Write(0, row))
	g := gx.g
	must(0, g.BeginBatch())
	h, h2 := view(d.h, B, hs), view(d.h2, B, hs)
	xn, cv := view(d.xn, B, hs), view(d.cv, B, hs)
	res := view(d.in, B, hs)
	for i := range d.layers {
		l := &d.layers[i]
		gx.lab("draft.attn")
		d.norm(res, l.attnNorm, xn, B)
		dyn := must(l.attnProj.MatMul(xn))
		d.conv(xn, dyn, l.attnBase, cv, nil, 0, B)
		qkv := must(l.qkv.MatMul(cv))
		gx.groups(d.k.qk, gpu.Params{uint32(pos), uint32(hs + 2*dfKV*dfHead), dfHeads, uint32(hs), uint32(hs + dfKV*dfHead), f32bits(d.eps)},
			dfHeads+dfKV, B, qkv, l.qkNorm, d.q, l.kc, l.vc)
		qkv.Free()
		gx.groups(d.k.attn, gpu.Params{uint32(pos), uint32(d.first), dfWindow, dfHeads, dfHeads / dfKV}, dfHeads, B, d.q, l.kc, l.vc, d.att)
		proj := must(l.o.MatMul(view(d.att, B, hs)))
		d.conv(proj, dyn, l.attnBase, h2, res, 1, B)
		proj.Free()
		dyn.Free()
		gx.lab("draft.ffn")
		d.norm(h2, l.ffnNorm, xn, B)
		dyn = must(l.ffnProj.MatMul(xn))
		d.conv(xn, dyn, l.ffnBase, cv, nil, 0, B)
		gu := must(l.gu.MatMul(cv))
		proj = must(l.down.MatMulGLU(gu, nil))
		gu.Free()
		d.conv(proj, dyn, l.ffnBase, h, h2, 1, B)
		proj.Free()
		dyn.Free()
		res = h
	}
	gx.lab("draft.head")
	d.norm(h, d.outNorm, xn, B)
	gx.groups(gx.k.mvF32, gpu.Params{dfHidden, dfRank, uint32(B)}, (dfRank+3)/4, 1, xn, d.selHidden, d.gate)
	lg := must(gx.lm.MatMul(xn))
	_, V := gx.lm.Shape()
	chunks := (V + 4095) / 4096
	gx.lab("draft.topk")
	// Rows 1 on: the anchor's row forecasts nothing.
	gx.groups(d.k.topk, gpu.Params{uint32(V), 0, 1}, chunks, B-1, lg, d.lists)
	gx.groups(d.k.topk, gpu.Params{uint32(chunks * dfTopK), 1, 0}, 1, B-1, d.lists, d.list)
	lg.Free()
	out := must(d.out.Download()).Data
	nl := x4MaxRows * dfTopK * 2
	return d.walk(anchor, out[:nl], out[nl:], d.conf[:0])
}

// walk picks each position's candidate greedily under the selector:
// candidate c after token prev scores its logit plus pred[prev] . gate .
// succ[c]. It appends each pick's probability among the candidates to
// conf.
func (d *dflash2) walk(anchor int, list, gate []float32, conf []float64) []int {
	defer func() { d.conf = conf }()
	out := make([]int, 0, d.block-1)
	prev := anchor
	rowOf := func(tab []byte, id int) []byte { return tab[id*dfRank*2 : (id+1)*dfRank*2] }
	bf := func(b []byte, r int) float32 {
		return math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[r*2:])) << 16)
	}
	var cond [dfRank]float32
	for i := 1; i < d.block; i++ {
		g := gate[i*dfRank : (i+1)*dfRank]
		pr := rowOf(d.pred, prev)
		for r := range cond {
			cond[r] = bf(pr, r) * g[r]
		}
		best, bestScore := -1, float32(math.Inf(-1))
		var scores [dfTopK]float32
		for c := range dfTopK {
			e := list[((i-1)*dfTopK+c)*2:]
			id := int(e[0])
			sr := rowOf(d.succ, id)
			s := e[1]
			for r := range cond {
				s += cond[r] * bf(sr, r)
			}
			scores[c] = s
			if s > bestScore {
				best, bestScore = id, s
			}
		}
		var z float64
		for _, s := range scores {
			z += math.Exp(float64(s - bestScore))
		}
		conf = append(conf, 1/z)
		out = append(out, best)
		prev = best
	}
	return out
}

// pass runs tokens through the target at pos as gx.run does, a pass of
// at most x4MaxRows at a time, and injects their features into the
// draft, so that the draft keeps up with everything the target is fed.
// It reads back what want asks of the last pass.
func (d *dflash2) pass(tokens []int, pos, want int) []float32 {
	if len(tokens) == 0 {
		panic(errors.New("dflash2: a pass of no tokens"))
	}
	var out []float32
	for len(tokens) > 0 {
		n := min(x4MaxRows, len(tokens))
		w := x4LogitsNone
		if n == len(tokens) {
			w = want
		}
		out = d.gx.run(tokens[:n], pos, w, false)
		d.inject(pos, n)
		tokens, pos = tokens[n:], pos+n
	}
	return out
}

// prefill and step are the target's, the draft fed alongside.
func (d *dflash2) prefill(tokens []int, pos int) []float32 { return d.pass(tokens, pos, x4LogitsLast) }
func (d *dflash2) step(token, pos int) []float32           { return d.pass([]int{token}, pos, x4LogitsLast) }

// resetAll forgets the target's context and the draft's.
func (d *dflash2) resetAll() {
	d.gx.reset()
	d.reset()
	d.width.reset(false)
}

// generate decodes after a context of pos tokens whose last logits are
// lg: it samples at temp (greedy at 0) and topP, the draft proposing
// blocks the target verifies, until isEnd, limit tokens, the context or
// emit says stop. Verification under sampling is the exact rule for a
// draft that proposes one token a position: a proposal x is kept with
// the target's probability of x, and a rejected one is replaced by a draw
// from the target's distribution without it.
//
// It returns why it stopped -- stop, length or abort -- and the token
// that ended it when that token has not been fed (an end marker, or the
// last one emitted), -1 otherwise; the context then holds pos tokens.
func (d *dflash2) generate(lg []float32, pos, limit int, temp, topP float64, rng *rand.Rand,
	isEnd func(int) bool, emit func(int) bool) (finish string, pending, end int) {
	gx := d.gx
	nCtx := gx.nCtx
	d.rounds = 0
	d.width.reset(temp > 0)
	start := time.Now()
	defer func() { d.decode = time.Since(start) }()
	anchor := sample(lg, temp, topP, rng)
	want := x4LogitsLast
	if temp <= 0 {
		want = x4LogitsArgmax
	}
	pick := func(out []float32) int {
		if temp <= 0 {
			return int(out[len(out)-1])
		}
		return sample(out, temp, topP, rng)
	}
	gen := 0
	for {
		// anchor is chosen but not yet fed, at position pos.
		if isEnd(anchor) {
			return "stop", anchor, pos
		}
		if gen >= limit || pos >= nCtx-1 {
			return "length", -1, pos
		}
		if !emit(anchor) {
			return "abort", -1, pos
		}
		gen++
		if gen >= limit {
			return "length", anchor, pos
		}
		if d.width.plainFor > 0 || pos+d.block > nCtx-1 {
			// Drafting has been losing to plain steps, or the block would
			// run past the context: take one step.
			anchor = pick(d.pass([]int{anchor}, pos, want))
			pos++
			if d.width.plainFor > 0 {
				d.width.plainFor--
			}
			continue
		}
		props := d.propose(anchor, pos)
		props = props[:d.width.choose(d.conf)]
		block := append([]int{anchor}, props...)
		good, next := 0, -1
		if temp <= 0 {
			am := gx.run(block, pos, x4LogitsArgmax, true)
			for good < len(props) && props[good] == int(am[good]) {
				good++
			}
			next = int(am[good])
		} else {
			all := gx.run(block, pos, x4LogitsAll, true)
			V := len(all) / len(block)
			for ; good < len(props); good++ {
				row := all[good*V : (good+1)*V]
				x := props[good]
				px := nucleusProb(row, x, temp, topP, &d.es)
				if rng.Float64() < px {
					continue
				}
				// Rejected: a draw from the target's distribution without
				// x, by drawing again until it is not x where that is
				// likely to come soon, and from the whole distribution
				// otherwise.
				if px < 0.5 {
					for next = sample(row, temp, topP, rng); next == x; next = sample(row, temp, topP, rng) {
					}
				} else if px < 1 {
					p := sampleDistribution(row, temp, topP)
					p[x] = 0
					for i := range p {
						p[i] /= 1 - px
					}
					next = drawDistribution(p, rng)
				} else {
					next = sample(row, 0, 1, rng)
				}
				break
			}
			if next < 0 {
				next = sample(all[good*V:(good+1)*V], temp, topP, rng)
			}
		}
		d.width.observe(good)
		d.width.observeRound(1 + good)
		d.rounds++
		// What the round keeps stops at an end marker and at the limit.
		keep, stop := good, ""
		for i, t := range props[:good] {
			if isEnd(t) {
				keep, stop = i+1, "stop"
				break
			}
			if gen+i+1 >= limit {
				keep, stop = i+1, "length"
				break
			}
		}
		gx.commit(1 + keep)
		d.inject(pos, 1+keep)
		pos += 1 + keep
		for _, t := range props[:keep] {
			if isEnd(t) {
				return "stop", -1, pos
			}
			if !emit(t) {
				return "abort", -1, pos
			}
			gen++
		}
		if stop != "" {
			return stop, -1, pos
		}
		anchor = next
	}
}

// speculate generates n tokens greedily after prompt, from a fresh
// context; it reports the tokens and how many rounds it drafted.
func (d *dflash2) speculate(prompt []int, n int) ([]int, int) {
	d.resetAll()
	lg := d.prefill(prompt, 0)
	var out []int
	d.generate(lg, len(prompt), n, 0, 1, nil, func(int) bool { return false }, func(t int) bool {
		out = append(out, t)
		return true
	})
	return out, d.rounds
}

// adaptiveWidth picks how many of a block's proposals to verify: it
// learns how often a proposal of a given confidence is accepted and takes
// the width that makes the most tokens for a round's modeled cost. The
// costs are a fixed model rather than timings, so that a decode does not
// change with the machine's load: the width decides how the verify pass
// batches its rows, and with it the summing order and near ties.
type adaptiveWidth struct {
	hits, seen [8]float64
	rounds     int
	sel        []float64
	// Tokens a modeled millisecond while drafting, and how many plain
	// steps to take before drafting again.
	draftRate         float64
	plainFor, backoff int
	// What sampling adds on the host, zero for a greedy decode: a
	// proposal's probability for each row checked, and a draw a round.
	nucleusMs, sampleMs float64
}

// dfMaxBlock bounds the proposals a round verifies.
const dfMaxBlock = x4MaxRows

// dfVerifyMs is a target pass's cost by its rows (index rows-1) and
// dfDraftMs a round's drafting, its commit and injection, in milliseconds
// as measured on a Radeon 680M with Qwen4-35B-A3B UD-IQ1_S. The kernels
// step at five rows, where the dense matmuls take eight rows a workgroup.
var dfVerifyMs = [x4MaxRows]float64{62, 66, 74, 76, 93, 97, 102, 107, 114, 121, 127, 134, 140, 147, 153, 160}

const dfDraftMs = 22.0

// dfNucleusMs and dfSampleMs are what sampling adds on the host, measured
// on a Ryzen 7 7735HS over Qwen4's 248320-token vocabulary: the target's
// probability of one proposal, and one draw.
const (
	dfNucleusMs = 5.0
	dfSampleMs  = 2.0
)

// roundMs is a drafted round's modeled cost when it verifies n proposals.
func roundMs(n int) float64 { return dfDraftMs + dfVerifyMs[n] }

// cost is a round's modeled cost when it verifies n proposals and checks
// checked of their rows.
func (w *adaptiveWidth) cost(n int, checked float64) float64 {
	return roundMs(n) + w.nucleusMs*checked + w.sampleMs
}

// plainMs is a plain step's modeled cost.
func (w *adaptiveWidth) plainMs() float64 { return dfVerifyMs[0] + w.sampleMs }

// reset forgets the pace of the last decode; what it learned of the
// proposals' acceptance stays. sampling says whether the decode ahead
// samples, which costs a round more.
func (w *adaptiveWidth) reset(sampling bool) {
	w.draftRate, w.plainFor, w.backoff = 0, 0, 0
	w.nucleusMs, w.sampleMs = 0, 0
	if sampling {
		w.nucleusMs, w.sampleMs = dfNucleusMs, dfSampleMs
	}
}

// observeRound learns a drafted round's rate, and backs off to plain
// steps while they would be faster.
func (w *adaptiveWidth) observeRound(tokens int) {
	r := float64(tokens) / w.cost(len(w.sel), float64(min(tokens, len(w.sel))))
	if w.draftRate == 0 {
		w.draftRate = r
	} else {
		w.draftRate = 0.8*w.draftRate + 0.2*r
	}
	if w.rounds < 8 {
		return
	}
	if w.draftRate < 0.95/w.plainMs() {
		w.backoff = min(max(2*w.backoff, 4), 64)
		w.plainFor = w.backoff
	} else {
		w.backoff = 0
	}
}

func (w *adaptiveWidth) bucket(p float64) int { return min(int(p*8), 7) }

func (w *adaptiveWidth) choose(conf []float64) int {
	count := len(conf)
	if w.rounds >= 12 {
		survival, expected := 1.0, 1.0
		best := 1 / w.cost(0, 0)
		count = 0
		for i, p := range conf {
			b := w.bucket(p)
			// Rows checked: every one a rejection has not cut off yet.
			checked := expected
			survival *= (w.hits[b] + 6*p) / (w.seen[b] + 6)
			expected += survival
			if r := expected / w.cost(i+1, checked); r > best {
				best, count = r, i+1
			}
		}
	}
	w.sel = append(w.sel[:0], conf[:count]...)
	return count
}

// observe learns from a round that accepted accepted of the proposals
// choose let through.
func (w *adaptiveWidth) observe(accepted int) {
	n := len(w.sel)
	w.rounds++
	for i := range w.hits {
		w.hits[i] *= 0.97
		w.seen[i] *= 0.97
	}
	// After the first rejection the later rows had another history.
	for i, p := range w.sel[:min(accepted+1, n)] {
		b := w.bucket(p)
		w.seen[b]++
		if i < accepted {
			w.hits[b]++
		}
	}
}
