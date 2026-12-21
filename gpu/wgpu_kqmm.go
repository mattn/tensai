//go:build (wgpu && !wgpu24 && (linux || darwin || windows)) || (wgpu24 && (linux || darwin || windows))

package gpu

import (
	"fmt"
	"strings"
)

// kqmmWGSL is the multi-row block kernel, compiled after iqWGSL and
// kqWGSL with MR, its rows a workgroup, a constant. kq_q8x first
// quantizes the activations to int8 by 32s; in kq_mm a group of S lanes
// takes one output, each lane a quarter-block of it at a time, decoded
// once a piece and dotted four bytes at a time with all MR rows, so every
// weight is read and decoded once per MR rows and the rows' activations
// cost a quarter of their f32 reads.
const kqmmWGSL = `var<workgroup> kred: array<f32, 2048>;

// kq_q8x quantizes the m activation rows to int8 by 32s, for kq_mm:
// row r's quants at u32 r*rows/4 of iqo, packed four to a word, and the
// scales from pad5 on, after all m rows' quants.
@compute @workgroup_size(256, 1, 1)
fn kq_q8x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nbk = iqp.rows / 32u;
    let t = gid.x;
    if (t >= iqp.m * nbk) {
        return;
    }
    let r = t / nbk;
    let b = t % nbk;
    let base = xrow(r);
    var v: array<vec4<f32>, 8>;
    var amax = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        v[i] = xget(base, 8u * b + i);
        let a = abs(v[i]);
        amax = max(amax, max(max(a.x, a.y), max(a.z, a.w)));
    }
    let d = amax / 127.0;
    var id = 0.0;
    if (d > 0.0) {
        id = 1.0 / d;
    }
    let qb = r * (iqp.rows / 4u) + 8u * b;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let q = vec4<u32>(vec4<i32>(round(v[i] * id))) & vec4<u32>(0xffu);
        iqo[qb + i] = bitcast<f32>(q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u));
    }
    iqo[iqp.pad5 + t] = d;
}

// kxq is the int8 quants of elements e..e+15 of quantized row r.
fn kxq(r: u32, e: u32) -> vec4<u32> {
    return bitcast<vec4<u32>>(iqx[(r * iqp.rows + e) / 16u]);
}

// kxd is the scale of the 32 elements of quantized row r around e.
fn kxd(r: u32, e: u32) -> f32 {
    let i = iqp.pad5 + (r * iqp.rows + e) / 32u;
    return iqx[i / 4u][i % 4u];
}

var<private> kq: vec4<u32>;
var<private> ks: f32;
var<private> km: f32;

// kpiece decodes piece p (16 weights) of chunk c of the block at vec4 b:
// its quants into kq as non-negative int8 (signed for Q8_0), so that the
// weights are ks*kq - km; it returns where the piece's inputs start in
// the block.
fn kpiece(b: u32, c: u32, p: u32) -> u32 {
    let m = vec4<u32>(KM);
    let n4 = vec4<u32>(4u);
    switch IQTYPE {
        case 12u, 13u: {
            let j = 2u * c + p / 2u;
            let h = kqw[b];
            var w: vec4<u32>;
            if (IQTYPE == 12u) {
                w = kqw[b + 1u + 2u * c + p % 2u];
            } else {
                w = kqw[b + 3u + 2u * c + p % 2u];
            }
            var q = (w >> vec4<u32>(4u * (p / 2u))) & m;
            if (IQTYPE == 13u) {
                let hb = kqw[b + 1u + p % 2u];
                q = q | (((hb >> vec4<u32>(j)) & vec4<u32>(0x01010101u)) << n4);
            }
            kq = q;
            let dm = unpack2x16float(h.x);
            let sc = kscale4(h, j);
            ks = dm.x * sc.x;
            km = dm.y * sc.y;
            return 64u * c + 16u * p;
        }
        case 14u: {
            let n = c / 2u;
            let rr = c % 2u;
            let hi = p / 2u;
            let q = kqw[b + 4u * n + 2u * rr + p % 2u];
            let hb = kqw[b + 8u + 2u * n + p % 2u];
            kq = ((q >> vec4<u32>(4u * hi)) & m) | (((hb >> vec4<u32>(2u * rr + 4u * hi)) & vec4<u32>(0x03030303u)) << n4);
            let sc = bitcast<vec4<i32>>(kqw[b + 12u]);
            let si = 8u * n + 2u * rr + 4u * hi + p % 2u;
            ks = f16lo(kqw[b + 13u].x) * f32(extractBits(sc[si / 4u], 8u * (si % 4u), 8u));
            km = 32.0 * ks;
            return 128u * n + 32u * rr + 64u * hi + 16u * (p % 2u);
        }
        case 8u: {
            kq = kqw[b + 1u + 4u * c + p];
            ks = unpack2x16float(kqw[b][c])[p / 2u];
            km = 0.0;
            return 64u * c + 16u * p;
        }
        default: {
            return 0u;
        }
    }
}

fn kdot4(a: vec4<u32>, b: vec4<u32>) -> i32 {
    return dot4I8Packed(a.x, b.x) + dot4I8Packed(a.y, b.y) + dot4I8Packed(a.z, b.z) + dot4I8Packed(a.w, b.w);
}

// ksum is the sum of the four int8 in w. dot4I8Packed(0x01010101u, w)
// is the same sum, but on dzn, the Vulkan driver under WSL, it comes out
// wrong while the products with weight words come out right; the sums
// carry the K-quants' mins and IQ1's deltas into every output, so the
// error lands on every column of a row.
fn ksum(w: u32) -> i32 {
    let v = bitcast<i32>(w);
    return ((v << 24u) >> 24u) + ((v << 16u) >> 24u) + ((v << 8u) >> 24u) + (v >> 24u);
}

fn ksum4(w: vec4<u32>) -> i32 {
    return ksum(w.x) + ksum(w.y) + ksum(w.z) + ksum(w.w);
}

// ISub is one 32-weight sub-block of an i-quant as int8: its four
// eight-weight groups' values packed in w0 (groups 0, 1) and w1 (2, 3),
// two words a group, each group's scale in sc and, for IQ1, the scale
// times its delta less one (its values are stored plus one) in dl, which
// multiplies the group's activation sum.
struct ISub {
    w0: vec4<u32>,
    w1: vec4<u32>,
    sc: vec4<f32>,
    dl: vec4<f32>,
}

// sneg negates the bytes of v (magnitudes, none 0) whose bits of s4 are
// set.
fn sneg(v: u32, s4: u32) -> u32 {
    let b = (vec4<u32>(s4) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
    let m = (b.x * 0xffu) | ((b.y * 0xffu) << 8u) | ((b.z * 0xffu) << 16u) | ((b.w * 0xffu) << 24u);
    return (v ^ m) + (m & 0x01010101u);
}

// g2 is the signed group of IQ2's grid entry at word g, signs s8.
fn g2(g: u32, s8: u32) -> vec2<u32> {
    return vec2<u32>(sneg(iqt[g], s8 & 15u), sneg(iqt[g + 1u], s8 >> 4u));
}

// spread4 puts four two-bit codes, one a byte.
fn spread4(x: u32) -> u32 {
    return (x & 3u) | ((x & 0xcu) << 6u) | ((x & 0x30u) << 12u) | ((x & 0xc0u) << 18u);
}

// g1 is IQ1 grid entry idx as its codes, v+1 in 0..2 a byte, from the
// copy in workgroup memory; the -1 goes with the delta.
fn g1(idx: u32) -> vec2<u32> {
    let v = (g1s[idx / 2u] >> (16u * (idx % 2u))) & 0xffffu;
    return vec2<u32>(spread4(v & 0xffu), spread4(v >> 8u));
}

// g1e is IQ1's grid as signed bytes, staged per workgroup by load1e;
// g1g is entry idx of it.
var<workgroup> g1e: array<vec2<u32>, 2048>;

fn load1e(lid: u32) {
    for (var i = lid; i < 2048u; i = i + 256u) {
        g1e[i] = vec2<u32>(iqt[T1S + 2u * i], iqt[T1S + 2u * i + 1u]);
    }
    workgroupBarrier();
}

fn g1g(idx: u32) -> vec2<u32> {
    return g1e[idx];
}

// g2t and g2s are IQ2_XXS's grid and sign table, staged per workgroup
// by load2x; g2w is grid entry e signed by sign entry s.
var<workgroup> g2t: array<u32, 512>;
var<workgroup> g2s: array<u32, 128>;
var<workgroup> g2st: array<u32, 2048>;
var<workgroup> g3xxs: array<u32, 256>;
var<workgroup> g3s: array<u32, 512>;

fn load2x(lid: u32) {
    for (var i = lid; i < 512u; i = i + 256u) {
        g2t[i] = iqt[T2XXS + i];
    }
    if (lid < 128u) {
        g2s[lid] = iqt[TSIGNS + lid];
    }
    workgroupBarrier();
}

fn load2s(lid: u32) {
    for (var i = lid; i < 2048u; i = i + 256u) {
        g2st[i] = iqt[T2S + i];
    }
    workgroupBarrier();
}

fn load3xxs(lid: u32) {
    g3xxs[lid] = iqt[T3XXS + lid];
    if (lid < 128u) {
        g2s[lid] = iqt[TSIGNS + lid];
    }
    workgroupBarrier();
}

fn load3s(lid: u32) {
    for (var i = lid; i < 512u; i = i + 256u) {
        g3s[i] = iqt[T3S + i];
    }
    workgroupBarrier();
}

fn loadIQTab(lid: u32) {
    if (IQTYPE == 16u) {
        load2x(lid);
    } else if (IQTYPE == 18u) {
        load3xxs(lid);
    } else if (IQTYPE == 21u) {
        load3s(lid);
    } else if (IQTYPE == 22u) {
        load2s(lid);
    } else if (IQTYPE == 19u) {
        load1e(lid);
    } else if (isIQ1()) {
        load1s(lid);
    }
}

fn g2w(e: u32, s: u32) -> vec2<u32> {
    let s8 = g2s[s];
    return vec2<u32>(sneg(g2t[2u * e], s8 & 15u), sneg(g2t[2u * e + 1u], s8 >> 4u));
}

fn g2sw(e: u32, s8: u32) -> vec2<u32> {
    return vec2<u32>(sneg(g2st[2u * e], s8 & 15u), sneg(g2st[2u * e + 1u], s8 >> 4u));
}

fn g3w(i0: u32, i1: u32, s: u32) -> vec2<u32> {
    let s8 = g2s[s];
    return vec2<u32>(sneg(g3xxs[i0], s8 & 15u), sneg(g3xxs[i1], s8 >> 4u));
}

fn g3sw(i0: u32, i1: u32, s8: u32) -> vec2<u32> {
    return vec2<u32>(sneg(g3s[i0], s8 & 15u), sneg(g3s[i1], s8 >> 4u));
}

// isub decodes sub-block ib of the block at word bw.
fn isub(bw: u32, ib: u32) -> ISub {
    var r: ISub;
    switch IQTYPE {
        case 19u: { // IQ1_S
            let qs = iqw[bw + ib];
            let qh = half(iqw[bw + 8u + ib / 2u], ib % 2u);
            let dl = f16lo(iqw[bw + 12u]) * f32(2u * ((qh >> 12u) & 7u) + 1u);
            let a = g1g(by(qs, 0u) | ((qh & 7u) << 8u));
            let b = g1g(by(qs, 1u) | (((qh >> 3u) & 7u) << 8u));
            let c = g1g(by(qs, 2u) | (((qh >> 6u) & 7u) << 8u));
            let d = g1g(by(qs, 3u) | (((qh >> 9u) & 7u) << 8u));
            r.w0 = vec4<u32>(a, b);
            r.w1 = vec4<u32>(c, d);
            r.sc = vec4<f32>(dl);
            r.dl = vec4<f32>(dl * dsign((qh & 0x8000u) != 0u));
        }
        case 29u: { // IQ1_M
            let w12 = iqw[bw + 12u];
            let w13 = iqw[bw + 13u];
            let d = unpack2x16float(((w12 >> 12u) & 0xfu) | ((w12 >> 24u) & 0xf0u) | ((w13 >> 4u) & 0xf00u) | ((w13 >> 16u) & 0xf000u)).x;
            var sc = half(w12, 0u);
            if (ib / 2u == 1u) { sc = half(w12, 1u); }
            if (ib / 2u == 2u) { sc = half(w13, 0u); }
            if (ib / 2u == 3u) { sc = half(w13, 1u); }
            let sv = sc >> (6u * (ib % 2u));
            let dl1 = d * f32(2u * (sv & 7u) + 1u);
            let dl2 = d * f32(2u * ((sv >> 3u) & 7u) + 1u);
            let qs = iqw[bw + ib];
            let hw = half(iqw[bw + 8u + ib / 2u], ib % 2u);
            let h0 = hw & 0xffu;
            let h1 = hw >> 8u;
            r.w0 = vec4<u32>(g1(by(qs, 0u) | ((h0 << 8u) & 0x700u)), g1(by(qs, 1u) | ((h0 << 4u) & 0x700u)));
            r.w1 = vec4<u32>(g1(by(qs, 2u) | ((h1 << 8u) & 0x700u)), g1(by(qs, 3u) | ((h1 << 4u) & 0x700u)));
            r.sc = vec4<f32>(dl1, dl1, dl2, dl2);
            r.dl = r.sc * (vec4<f32>(dsign((h0 & 0x08u) != 0u), dsign((h0 & 0x80u) != 0u), dsign((h1 & 0x08u) != 0u), dsign((h1 & 0x80u) != 0u)) - vec4<f32>(1.0));
        }
        case 16u: { // IQ2_XXS
            let qs = iqw[bw + 2u * ib];
            let aux = iqw[bw + 2u * ib + 1u];
            let db = f16lo(iqw[bw + 16u]) * (0.5 + f32(aux >> 28u)) * 0.25;
            r.w0 = vec4<u32>(g2w(by(qs, 0u), aux & 127u), g2w(by(qs, 1u), (aux >> 7u) & 127u));
            r.w1 = vec4<u32>(g2w(by(qs, 2u), (aux >> 14u) & 127u), g2w(by(qs, 3u), (aux >> 21u) & 127u));
            r.sc = vec4<f32>(db);
            r.dl = vec4<f32>(0.0);
        }
        case 17u: { // IQ2_XS
            let sc = by(iqw[bw + 16u + ib / 4u], ib % 4u);
            let d = f16lo(iqw[bw + 18u]) * 0.25;
            let q0 = iqw[bw + 2u * ib];
            let q1 = iqw[bw + 2u * ib + 1u];
            let v0 = q0 & 0xffffu;
            let v1 = q0 >> 16u;
            let v2 = q1 & 0xffffu;
            let v3 = q1 >> 16u;
            r.w0 = vec4<u32>(g2(T2XS + 2u * (v0 & 511u), iqt[TSIGNS + (v0 >> 9u)]), g2(T2XS + 2u * (v1 & 511u), iqt[TSIGNS + (v1 >> 9u)]));
            r.w1 = vec4<u32>(g2(T2XS + 2u * (v2 & 511u), iqt[TSIGNS + (v2 >> 9u)]), g2(T2XS + 2u * (v3 & 511u), iqt[TSIGNS + (v3 >> 9u)]));
            let s0 = d * (0.5 + f32(sc & 15u));
            let s1 = d * (0.5 + f32(sc >> 4u));
            r.sc = vec4<f32>(s0, s0, s1, s1);
            r.dl = vec4<f32>(0.0);
        }
        case 22u: { // IQ2_S
            let qs = iqw[bw + ib];
            let sg = iqw[bw + 8u + ib];
            let qh = by(iqw[bw + 16u + ib / 4u], ib % 4u);
            let sc = by(iqw[bw + 18u + ib / 4u], ib % 4u);
            let d = f16lo(iqw[bw + 20u]) * 0.25;
            r.w0 = vec4<u32>(
                g2sw(by(qs, 0u) | ((qh << 8u) & 0x300u), by(sg, 0u)),
                g2sw(by(qs, 1u) | ((qh << 6u) & 0x300u), by(sg, 1u)));
            r.w1 = vec4<u32>(
                g2sw(by(qs, 2u) | ((qh << 4u) & 0x300u), by(sg, 2u)),
                g2sw(by(qs, 3u) | ((qh << 2u) & 0x300u), by(sg, 3u)));
            let s0 = d * (0.5 + f32(sc & 15u));
            let s1 = d * (0.5 + f32(sc >> 4u));
            r.sc = vec4<f32>(s0, s0, s1, s1);
            r.dl = vec4<f32>(0.0);
        }
        case 18u: { // IQ3_XXS
            let aux = iqw[bw + 16u + ib];
            let db = f16lo(iqw[bw + 24u]) * (0.5 + f32(aux >> 28u)) * 0.5;
            let q0 = iqw[bw + 2u * ib];
            let q1 = iqw[bw + 2u * ib + 1u];
            r.w0 = vec4<u32>(
                g3w(by(q0, 0u), by(q0, 1u), aux & 127u),
                g3w(by(q0, 2u), by(q0, 3u), (aux >> 7u) & 127u));
            r.w1 = vec4<u32>(
                g3w(by(q1, 0u), by(q1, 1u), (aux >> 14u) & 127u),
                g3w(by(q1, 2u), by(q1, 3u), (aux >> 21u) & 127u));
            r.sc = vec4<f32>(db);
            r.dl = vec4<f32>(0.0);
        }
        case 21u: { // IQ3_S
            let sc = (by(iqw[bw + 26u], ib / 2u) >> (4u * (ib % 2u))) & 15u;
            let db = f16lo(iqw[bw + 27u]) * f32(1u + 2u * sc);
            let qh = by(iqw[bw + 16u + ib / 4u], ib % 4u);
            let sg = iqw[bw + 18u + ib];
            let q0 = iqw[bw + 2u * ib];
            let q1 = iqw[bw + 2u * ib + 1u];
            r.w0 = vec4<u32>(
                g3sw(by(q0, 0u) | ((qh << 8u) & 256u), by(q0, 1u) | ((qh << 7u) & 256u), by(sg, 0u)),
                g3sw(by(q0, 2u) | ((qh << 6u) & 256u), by(q0, 3u) | ((qh << 5u) & 256u), by(sg, 1u)));
            r.w1 = vec4<u32>(
                g3sw(by(q1, 0u) | ((qh << 4u) & 256u), by(q1, 1u) | ((qh << 3u) & 256u), by(sg, 2u)),
                g3sw(by(q1, 2u) | ((qh << 2u) & 256u), by(q1, 3u) | ((qh << 1u) & 256u), by(sg, 3u)));
            r.sc = vec4<f32>(db);
            r.dl = vec4<f32>(0.0);
        }
        default: {
        }
    }
    return r;
}

// idot is a decoded sub-block's dot with int8 activations xq0|xq1, before
// their scale; sx is their groups' sums.
fn idot(d: ISub, xq0: vec4<u32>, xq1: vec4<u32>, sx: vec4<f32>) -> f32 {
    let g = vec4<f32>(
        f32(dot4I8Packed(d.w0.x, xq0.x) + dot4I8Packed(d.w0.y, xq0.y)),
        f32(dot4I8Packed(d.w0.z, xq0.z) + dot4I8Packed(d.w0.w, xq0.w)),
        f32(dot4I8Packed(d.w1.x, xq1.x) + dot4I8Packed(d.w1.y, xq1.y)),
        f32(dot4I8Packed(d.w1.z, xq1.z) + dot4I8Packed(d.w1.w, xq1.w)));
    return dot(d.sc, g) + dot(d.dl, sx);
}

// mmstore stores output j of row r with what the flags ask for.
fn mmstore(j: u32, r: u32, v: f32) {
    var o = v;
    let c = iqp.coff + j;
    if ((iqp.flags & 32u) != 0u) {
        for (var s = 0u; s < iqp.pad4; s = s + 1u) {
            let at = (r * iqp.pad4 + s) * iqp.ocols + c;
            iqo[at] = iqo[at] + 2.0 / (1.0 + exp(-iqb[r * iqp.pad4 + s])) * o;
        }
        return;
    }
    if ((iqp.flags & 1u) != 0u) {
        o = o + iqb[c];
    }
    let at = r * iqp.ocols + c;
    if ((iqp.flags & 2u) != 0u) {
        o = o + iqo[at];
    }
    iqo[at] = o;
}
`

// kqmmMain writes kq_mm for mr rows a workgroup and ko outputs a lane,
// unrolled so that every sum stays in a register: S = pad3 lanes take ko
// outputs over the rows kq_q8x quantized, each lane decoding a piece of
// its quarter-block of each output once and dotting them with each row's
// int8 activations; the lanes' sums meet in kred.
func kqmmMain(mr, ko int) string {
	var b strings.Builder
	p := func(format string, a ...any) { fmt.Fprintf(&b, format+"\n", a...) }
	p("@compute @workgroup_size(256, 1, 1)")
	p("fn kq_mm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {")
	p("    let S = iqp.pad3;")
	p("    let G = 256u / S;")
	p("    let s = lid.x %% S;")
	p("    let j0 = wid.x * G * %du + lid.x / S;", ko)
	p("    let r0 = wid.y * %du;", mr)
	p("    let bvw = iqp.bwords / 4u;")
	p("    let rv = iqp.nb * bvw;")
	p("    let T = iqp.nb * 4u;")
	for r := 0; r < mr; r++ {
		p("    let x%d = min(r0 + %du, iqp.m - 1u);", r, r)
		for k := 0; k < ko; k++ {
			p("    var a%d_%d = 0.0;", r, k)
		}
	}
	for k := 0; k < ko; k++ {
		p("    let w%d = iqp.woff / 4u + min(j0 + %du * G, iqp.cols - 1u) * rv;", k, k)
	}
	p("    for (var c = s; c < T; c = c + S) {")
	p("        let cb = (c / 4u) * bvw;")
	p("        let cq = c %% 4u;")
	p("        for (var pc = 0u; pc < 4u; pc = pc + 1u) {")
	for k := 0; k < ko; k++ {
		p("            let e%d = kpiece(w%d + cb, cq, pc);", k, k)
		p("            let q%d = kq;", k)
		p("            let s%d = ks;", k)
		p("            let m%d = km;", k)
	}
	p("            let xe = 256u * (c / 4u) + e0;")
	for r := 0; r < mr; r++ {
		p("            {")
		p("                let xq = kxq(x%d, xe);", r)
		p("                let dx = kxd(x%d, xe);", r)
		p("                let sx = f32(ksum4(xq));")
		for k := 0; k < ko; k++ {
			p("                a%d_%d = a%d_%d + dx * (s%d * f32(kdot4(q%d, xq)) - m%d * sx);", r, k, r, k, k, k, k)
		}
		p("            }")
	}
	p("        }")
	p("    }")
	p("    let nr = min(%du, iqp.m - r0);", mr)
	for k := 0; k < ko; k++ {
		for r := 0; r < mr; r++ {
			p("    kred[lid.x * %du + %du] = a%d_%d;", mr, r, r, k)
		}
		p("    workgroupBarrier();")
		p("    for (var o = lid.x; o < G * %du; o = o + 256u) {", mr)
		p("        let g = o / %du;", mr)
		p("        let q = o %% %du;", mr)
		p("        let jo = wid.x * G * %du + g + %du * G;", ko, k)
		p("        var v = 0.0;")
		p("        for (var t = 0u; t < S; t = t + 1u) {")
		p("            v = v + kred[(g * S + t) * %du + q];", mr)
		p("        }")
		p("        if (q < nr && jo < iqp.cols) {")
		p("            mmstore(jo, r0 + q, v);")
		p("        }")
		p("    }")
		p("    workgroupBarrier();")
	}
	p("}")
	return b.String()
}

// iqmmxMain writes iq_mmx, the expert kernel over int8 activations, ko
// outputs a lane: S = pad3 lanes to ko outputs, a pick (or with flag 4 a
// token's picks, weighted) a row of workgroups, each lane decoding a
// 32-weight sub-block of each output once a step and dotting it four
// bytes at a time with the pick's activations.
func iqmmxMain(ko int) string {
	var b strings.Builder
	p := func(format string, a ...any) { fmt.Fprintf(&b, format+"\n", a...) }
	p("@compute @workgroup_size(256, 1, 1)")
	p("fn iq_mmx(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {")
	p("    let S = iqp.pad3;")
	p("    let G = 256u / S;")
	p("    let s = lid.x %% S;")
	p("    let j0 = wid.x * G * %du + lid.x / S;", ko)
	p("    let pk = wid.y;")
	p("    loadIQTab(lid.x);")
	p("    let rs = iqp.nb * iqp.bwords;")
	p("    let mixed = (iqp.flags & 4u) != 0u;")
	p("    let per = iqp.nb * 8u;")
	p("    var T = per;")
	p("    if (mixed) {")
	p("        T = per * iqp.m;")
	p("    }")
	for k := 0; k < ko; k++ {
		p("    let w%d = min(j0 + %du * G, iqp.cols - 1u) * rs;", k, k)
		p("    var a%d = 0.0;", k)
	}
	p("    for (var c = s; c < T; c = c + S) {")
	p("        var pi = pk;")
	p("        var u = c;")
	p("        var wt = 1.0;")
	p("        var xr = 0u;")
	p("        if (mixed) {")
	p("            pi = pk * iqp.m + c / per;")
	p("            u = c %% per;")
	p("            wt = moeW[pi];")
	p("            xr = pi;")
	p("        } else if ((iqp.flags & 8u) != 0u) {")
	p("            xr = pk;")
	p("        } else if ((iqp.flags & 64u) != 0u) {")
	p("            xr = pk / iqp.pad2;")
	p("        }")
	p("        let bk = u / 8u;")
	p("        let ib = u %% 8u;")
	p("        let e = moeIds[pi];")
	p("        if (!eIn(e)) {")
	p("            wt = 0.0;")
	p("        }")
	p("        let eb = iqp.woff + eOff(e) + bk * iqp.bwords;")
	p("        let xe = 256u * bk + 32u * ib;")
	p("        let xq0 = kxq(xr, xe);")
	p("        let xq1 = kxq(xr, xe + 16u);")
	p("        let dx = kxd(xr, xe) * wt;")
	p("        var sx = vec4<f32>(0.0);")
	p("        if (IQTYPE == 19u || IQTYPE == 29u) {")
	p("            sx = vec4<f32>(f32(ksum(xq0.x) + ksum(xq0.y)), f32(ksum(xq0.z) + ksum(xq0.w)),")
	p("                f32(ksum(xq1.x) + ksum(xq1.y)), f32(ksum(xq1.z) + ksum(xq1.w)));")
	p("        }")
	for k := 0; k < ko; k++ {
		p("        a%d = a%d + dx * idot(isub(eb + w%d, ib), xq0, xq1, sx);", k, k, k)
	}
	p("    }")
	for k := 0; k < ko; k++ {
		p("    kred[lid.x] = a%d;", k)
		p("    workgroupBarrier();")
		p("    if (lid.x < G) {")
		p("        let jo = wid.x * G * %du + lid.x + %du * G;", ko, k)
		p("        var v = 0.0;")
		p("        for (var t = 0u; t < S; t = t + 1u) {")
		p("            v = v + kred[lid.x * S + t];")
		p("        }")
		p("        if (jo < iqp.cols && (mixed || eIn(moeIds[pk]))) {")
		p("            let at = iqp.coff + jo + pk * iqp.ocols;")
		p("            if ((iqp.flags & 2u) != 0u) {")
		p("                v = v + iqo[at];")
		p("            }")
		p("            iqo[at] = v;")
		p("        }")
		p("    }")
		p("    workgroupBarrier();")
	}
	p("}")
	return b.String()
}

// mmgShared is what every iq_mmg variant shares.
const mmgShared = `
var<workgroup> mmgN: u32;
var<workgroup> mmgC: u32;
var<workgroup> mmgE: u32;
`

// iqmmgMain writes iq_mmg<mr>, the experts over int8 activations with the
// picks grouped by expert: workgroup row g takes group g of the table in
// binding 6 (moeIds) -- the group count first, then each group's expert,
// its pick count and up to 16 picks -- and runs the expert over all its
// picks' rows, mr at a time while two or more remain (a short step's
// spare rows repeat its last and are not stored) and then the last one
// alone, each sub-block decoded once for the rows of a step: the decode,
// not the reads, is what a pick costs.
// Pick p reads activation row p / pad2 and writes output row p.
func iqmmgMain(mr, ko int) string {
	var b strings.Builder
	p := func(format string, a ...any) { fmt.Fprintf(&b, format+"\n", a...) }
	p("@compute @workgroup_size(256, 1, 1)")
	p("fn iq_mmg%d(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {", mr)
	p("    let g = wid.y;")
	p("    if (lid.x == 0u) {")
	p("        mmgN = moeIds[0];")
	p("    }")
	p("    if (g >= workgroupUniformLoad(&mmgN)) {")
	p("        return;")
	p("    }")
	p("    loadIQTab(lid.x);")
	p("    let gb = 1u + g * 18u;")
	p("    // A group whose expert another slice of the bank holds is that")
	p("    // slice's dispatch to run.")
	p("    if (lid.x == 0u) {")
	p("        mmgE = moeIds[gb];")
	p("    }")
	p("    if (!eIn(workgroupUniformLoad(&mmgE))) {")
	p("        return;")
	p("    }")
	p("    if (lid.x == 0u) {")
	p("        mmgC = moeIds[gb + 1u];")
	p("    }")
	p("    let cnt = workgroupUniformLoad(&mmgC);")
	p("    let S = iqp.pad3;")
	p("    let G = 256u / S;")
	p("    let s = lid.x %% S;")
	p("    let j0 = wid.x * G * %du + lid.x / S;", ko)
	p("    let rs = iqp.nb * iqp.bwords;")
	p("    let T = iqp.nb * 8u;")
	p("    let eo = iqp.woff + eOff(moeIds[gb]);")
	for k := 0; k < ko; k++ {
		p("    let w%d = eo + min(j0 + %du * G, iqp.cols - 1u) * rs;", k, k)
	}
	p("    var c0 = 0u;")
	if mr > 1 {
		mmgChunk(p, mr, ko, "c0 + 1u < cnt")
	}
	mmgChunk(p, 1, ko, "c0 < cnt")
	p("}")
	return b.String()
}

// mmgChunk writes iq_mmg's loop over a group's picks mr at a time while
// cond holds.
func mmgChunk(p func(string, ...any), mr, ko int, cond string) {
	p("    for (; %s; c0 = c0 + %du) {", cond, mr)
	for r := 0; r < mr; r++ {
		p("        let p%d = moeIds[gb + 2u + min(c0 + %du, cnt - 1u)];", r, r)
		p("        let x%d = p%d / iqp.pad2;", r, r)
		for k := 0; k < ko; k++ {
			p("        var a%d_%d = 0.0;", r, k)
		}
	}
	p("        for (var c = s; c < T; c = c + S) {")
	p("            let bk = c / 8u;")
	p("            let ib = c %% 8u;")
	p("            let xe = 256u * bk + 32u * ib;")
	for k := 0; k < ko; k++ {
		p("            let d%d = isub(w%d + bk * iqp.bwords, ib);", k, k)
	}
	for r := 0; r < mr; r++ {
		p("            {")
		p("                let xq0 = kxq(x%d, xe);", r)
		p("                let xq1 = kxq(x%d, xe + 16u);", r)
		p("                let dx = kxd(x%d, xe);", r)
		p("                var sx = vec4<f32>(0.0);")
		p("                if (isIQ1()) {")
		p("                    sx = vec4<f32>(f32(ksum(xq0.x) + ksum(xq0.y)), f32(ksum(xq0.z) + ksum(xq0.w)),")
		p("                        f32(ksum(xq1.x) + ksum(xq1.y)), f32(ksum(xq1.z) + ksum(xq1.w)));")
		p("                }")
		for k := 0; k < ko; k++ {
			p("                a%d_%d = a%d_%d + dx * idot(d%d, xq0, xq1, sx);", r, k, r, k, k)
		}
		p("            }")
	}
	p("        }")
	for k := 0; k < ko; k++ {
		for r := 0; r < mr; r++ {
			p("        kred[lid.x * %du + %du] = a%d_%d;", mr, r, r, k)
		}
		p("        workgroupBarrier();")
		p("        for (var o = lid.x; o < G * %du; o = o + 256u) {", mr)
		p("            let og = o / %du;", mr)
		p("            let q = o %% %du;", mr)
		p("            let jo = wid.x * G * %du + og + %du * G;", ko, k)
		p("            var v = 0.0;")
		p("            for (var t = 0u; t < S; t = t + 1u) {")
		p("                v = v + kred[(og * S + t) * %du + q];", mr)
		p("            }")
		p("            if (c0 + q < cnt && jo < iqp.cols) {")
		p("                iqo[moeIds[gb + 2u + c0 + q] * iqp.ocols + iqp.coff + jo] = v;")
		p("            }")
		p("        }")
		p("        workgroupBarrier();")
	}
	p("    }")
}

// iqmmMain writes iq_mm<mr>, the dense i-quant matmul over int8
// activations (kq_q8x): S = pad3 lanes cooperate on ko outputs across mr
// activation rows, decoding each 32-weight sub-block once from the
// workgroup-staged codebook and dotting it four bytes at a time via
// dot4I8Packed against all mr rows.
func iqmmMain(mr, ko int) string {
	var b strings.Builder
	p := func(format string, a ...any) { fmt.Fprintf(&b, format+"\n", a...) }
	p("@compute @workgroup_size(256, 1, 1)")
	p("fn iq_mm%d(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {", mr)
	p("    loadIQTab(lid.x);")
	p("    let S = iqp.pad3;")
	p("    let G = 256u / S;")
	p("    let s = lid.x %% S;")
	p("    let j0 = wid.x * G * %du + lid.x / S;", ko)
	p("    let r0 = wid.y * %du;", mr)
	p("    let rs = iqp.nb * iqp.bwords;")
	p("    let T = iqp.nb * 8u;")
	for r := 0; r < mr; r++ {
		p("    let x%d = min(r0 + %du, iqp.m - 1u);", r, r)
		for k := 0; k < ko; k++ {
			p("    var a%d_%d = 0.0;", r, k)
		}
	}
	for k := 0; k < ko; k++ {
		p("    let w%d = iqp.woff + min(j0 + %du * G, iqp.cols - 1u) * rs;", k, k)
	}
	p("    for (var c = s; c < T; c = c + S) {")
	p("        let bk = c / 8u;")
	p("        let ib = c %% 8u;")
	p("        let xe = 256u * bk + 32u * ib;")
	for k := 0; k < ko; k++ {
		p("        let d%d = isub(w%d + bk * iqp.bwords, ib);", k, k)
	}
	for r := 0; r < mr; r++ {
		p("        {")
		p("            let xq0 = kxq(x%d, xe);", r)
		p("            let xq1 = kxq(x%d, xe + 16u);", r)
		p("            let dx = kxd(x%d, xe);", r)
		p("            var sx = vec4<f32>(0.0);")
		p("            if (isIQ1()) {")
		p("                sx = vec4<f32>(f32(ksum(xq0.x) + ksum(xq0.y)), f32(ksum(xq0.z) + ksum(xq0.w)),")
		p("                    f32(ksum(xq1.x) + ksum(xq1.y)), f32(ksum(xq1.z) + ksum(xq1.w)));")
		p("            }")
		for k := 0; k < ko; k++ {
			p("            a%d_%d = a%d_%d + dx * idot(d%d, xq0, xq1, sx);", r, k, r, k, k)
		}
		p("        }")
	}
	p("    }")
	p("    let nr = min(%du, iqp.m - r0);", mr)
	for k := 0; k < ko; k++ {
		for r := 0; r < mr; r++ {
			p("    kred[lid.x * %du + %du] = a%d_%d;", mr, r, r, k)
		}
		p("    workgroupBarrier();")
		p("    for (var o = lid.x; o < G * %du; o = o + 256u) {", mr)
		p("        let g = o / %du;", mr)
		p("        let q = o %% %du;", mr)
		p("        let jo = wid.x * G * %du + g + %du * G;", ko, k)
		p("        var v = 0.0;")
		p("        for (var t = 0u; t < S; t = t + 1u) {")
		p("            v = v + kred[(g * S + t) * %du + q];", mr)
		p("        }")
		p("        if (q < nr && jo < iqp.cols) {")
		p("            mmstore(jo, r0 + q, v);")
		p("        }")
		p("    }")
		p("    workgroupBarrier();")
	}
	p("}")
	return b.String()
}
