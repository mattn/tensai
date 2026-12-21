//go:build (wgpu && !wgpu24 && (linux || darwin || windows)) || (wgpu24 && (linux || darwin || windows))

package gpu

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/mattn/tensai/internal/iqtab"
	"github.com/mattn/tensai/quant"
)

// The i-quant tables live in one storage buffer of u32 words, each
// 64-bit codebook entry as two words, the sign table and IQ4_NL's
// codebook one entry a word. The offsets here and in iqWGSL must agree.
const (
	iqTab1S    = 0                 // IQ1SGrid, 2048 x 2
	iqTab2XXS  = iqTab1S + 2048*2  // IQ2XXSGrid, 256 x 2
	iqTab2XS   = iqTab2XXS + 256*2 // IQ2XSGrid, 512 x 2
	iqTab2S    = iqTab2XS + 512*2  // IQ2SGrid, 1024 x 2
	iqTab3XXS  = iqTab2S + 1024*2  // IQ3XXSGrid, 256
	iqTab3S    = iqTab3XXS + 256   // IQ3SGrid, 512
	iqTabSigns = iqTab3S + 512     // KSignsIQ2XS, 128
	iqTabNL    = iqTabSigns + 128  // IQ4NL, 16 (as f32 bits)
	iqTab1S2   = iqTabNL + 16      // IQ1SGrid at two bits a weight, two entries a word
	iqTabWords = iqTab1S2 + 1024
)

func iqTables() []uint32 {
	t := make([]uint32, iqTabWords)
	put64 := func(off int, v []uint64) {
		for i, x := range v {
			t[off+2*i], t[off+2*i+1] = uint32(x), uint32(x>>32)
		}
	}
	put64(iqTab1S, iqtab.IQ1SGrid[:])
	put64(iqTab2XXS, iqtab.IQ2XXSGrid[:])
	put64(iqTab2XS, iqtab.IQ2XSGrid[:])
	put64(iqTab2S, iqtab.IQ2SGrid[:])
	copy(t[iqTab3XXS:], iqtab.IQ3XXSGrid[:])
	copy(t[iqTab3S:], iqtab.IQ3SGrid[:])
	for i, s := range iqtab.KSignsIQ2XS {
		t[iqTabSigns+i] = uint32(s)
	}
	for i, v := range iqtab.IQ4NL {
		t[iqTabNL+i] = math.Float32bits(float32(v))
	}
	// IQ1's codebook values are -1, 0 and 1: stored as v+1 in two bits,
	// an entry is sixteen bits and the whole grid fits workgroup memory.
	for e, g := range iqtab.IQ1SGrid {
		var code uint32
		for i := 0; i < 8; i++ {
			code |= uint32(int8(g>>(8*i))+1) << (2 * i)
		}
		t[iqTab1S2+e/2] |= code << (16 * (e % 2))
	}
	return t
}

// iqWGSL multiplies f32 activation rows by i-quant weights kept in the
// GGUF's own blocks. The upload pads each block to whole words and moves
// a leading f16 scale to its end (iqRotated), which puts every other
// field of every type on a word boundary: a sub-block then costs a few
// aligned loads. A workgroup owns sixteen outputs, sixteen lanes each; a
// lane walks every sixteenth 32-weight sub-block of its output, decodes
// it a vec4 at a time (unpack4x8 for the codebook bytes, an XOR of the
// float sign bit for the sign sets) against f32 activations, and the
// sixteen partials meet in shared memory.
const iqWGSL = `
struct IQParams {
    rows: u32, cols: u32, nb: u32, bwords: u32,
    typ: u32, woff: u32, coff: u32, ocols: u32,
    m: u32, flags: u32, pad0: u32, pad1: u32,
    pad2: u32, pad3: u32, pad4: u32, pad5: u32,
}
@group(0) @binding(0) var<uniform> iqp: IQParams;
@group(0) @binding(1) var<storage, read> iqw: array<u32>;
@group(0) @binding(2) var<storage, read> iqt: array<u32>;
@group(0) @binding(3) var<storage, read> iqx: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> iqo: array<f32>;
@group(0) @binding(5) var<storage, read> iqb: array<f32>;

// An expert bank too big for one buffer is bound a slice at a time:
// pad4 holds the slice's experts [lo, hi) as lo | hi << 16, 0 for a bank
// bound whole. eIn says whether expert e is in the slice, and eOff where
// its weights start in it, a pick outside clamped to a valid one whose
// product is then dropped.
fn eIn(e: u32) -> bool {
    let r = iqp.pad4;
    return r == 0u || (e >= (r & 0xffffu) && e < (r >> 16u));
}
fn eOff(e: u32) -> u32 {
    let r = iqp.pad4;
    if (r == 0u) {
        return e * iqp.pad0;
    }
    let lo = r & 0xffffu;
    return (clamp(e, lo, (r >> 16u) - 1u) - lo) * iqp.pad0;
}

const T1S: u32 = 0u;
const T2XXS: u32 = 4096u;
const T2XS: u32 = 4608u;
const T2S: u32 = 5632u;
const T3XXS: u32 = 7680u;
const T3S: u32 = 7936u;
const TSIGNS: u32 = 8448u;
const TNL: u32 = 8576u;
const T1S2: u32 = 8592u;

// g1s is IQ1's grid at two bits a weight, staged per workgroup by the
// IQ1 kernels (load1s); xs8 the sums of the activations' eight-weight
// groups of the sub-block in xs, which IQ1's delta multiplies.
var<workgroup> g1s: array<u32, 1024>;
var<private> xs8: array<f32, 4>;

fn isIQ1() -> bool {
    return IQTYPE == 19u || IQTYPE == 29u;
}

fn load1s(lid: u32) {
    for (var i = lid; i < 1024u; i = i + 256u) {
        g1s[i] = iqt[T1S2 + i];
    }
    workgroupBarrier();
}

// xrow is where activation row r starts, in vec4s: with flags 16 the
// input is gate|up rows twice as long, and xget hands out silu(gate)*up.
fn xrow(r: u32) -> u32 {
    if ((iqp.flags & 16u) != 0u) {
        return r * iqp.rows / 2u;
    }
    return r * iqp.rows / 4u;
}

fn xget(base: u32, off: u32) -> vec4<f32> {
    if ((iqp.flags & 16u) != 0u) {
        let g = iqx[base + off];
        return g / (vec4<f32>(1.0) + exp(-g)) * iqx[base + iqp.rows / 4u + off];
    }
    return iqx[base + off];
}

// xs holds the activations of the sub-block a lane is on, loaded once
// for every output the lane takes; sub and its helpers index it from 0.
var<private> xs: array<vec4<f32>, 8>;

fn loadxs(base: u32, off: u32) {
    for (var k = 0u; k < 8u; k = k + 1u) {
        xs[k] = xget(base, off + k);
    }
    if (isIQ1()) {
        for (var l = 0u; l < 4u; l = l + 1u) {
            xs8[l] = dot(xs[2u * l] + xs[2u * l + 1u], vec4<f32>(1.0));
        }
    }
}

fn by(w: u32, j: u32) -> u32 {
    return (w >> (8u * j)) & 0xffu;
}

fn half(w: u32, hi: u32) -> u32 {
    return (w >> (16u * hi)) & 0xffffu;
}

fn f16lo(w: u32) -> f32 {
    return unpack2x16float(w).x;
}

// sgn turns the low four bits of s into float sign-bit masks.
fn sgn(s: u32) -> vec4<u32> {
    return ((vec4<u32>(s) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u)) << vec4<u32>(31u);
}

// mag8 dots eight unsigned codebook bytes (lo then hi word), each negated
// where its bit of signs is set, with the activation vec4s xv and xv+1.
// unpack4x8unorm leaves the bytes over 255, which the caller multiplies
// back once per sub-block.
fn mag8(lo: u32, hi: u32, signs: u32, xv: u32) -> f32 {
    let a = bitcast<vec4<f32>>(bitcast<vec4<u32>>(unpack4x8unorm(lo)) ^ sgn(signs));
    let b = bitcast<vec4<f32>>(bitcast<vec4<u32>>(unpack4x8unorm(hi)) ^ sgn(signs >> 4u));
    return dot(a, xs[xv]) + dot(b, xs[xv + 1u]);
}

// one8 dots IQ1's eight codebook values in {-1, 0, 1}, each plus delta,
// with the activation vec4s xv and xv+1.
fn one8(idx: u32, delta: f32, xv: u32) -> f32 {
    let v = vec4<u32>((g1s[idx / 2u] >> (16u * (idx % 2u))) & 0xffffu);
    let a = vec4<f32>((v >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u)) - vec4<f32>(1.0);
    let b = vec4<f32>((v >> vec4<u32>(8u, 10u, 12u, 14u)) & vec4<u32>(3u)) - vec4<f32>(1.0);
    return dot(a, xs[xv]) + dot(b, xs[xv + 1u]) + delta * xs8[xv / 2u];
}

fn dsign(neg: bool) -> f32 {
    if (neg) { return -0.125; }
    return 0.125;
}

fn nl(n: u32) -> f32 {
    return bitcast<f32>(iqt[TNL + n]);
}

// sub dots sub-block ib of the block at word bw with the activations
// from vec4 index xv. Byte offsets in the comments are the rotated ones.
fn sub(bw: u32, ib: u32, xv: u32) -> f32 {
    switch IQTYPE {
        case 19u: { // IQ1_S: qs 0, qh 32, d 48
            let qs = iqw[bw + ib];
            let qh = half(iqw[bw + 8u + ib / 2u], ib % 2u);
            let dl = f16lo(iqw[bw + 12u]) * f32(2u * ((qh >> 12u) & 7u) + 1u);
            let delta = dsign((qh & 0x8000u) != 0u);
            var s = 0.0;
            for (var l = 0u; l < 4u; l = l + 1u) {
                s = s + one8(by(qs, l) | (((qh >> (3u * l)) & 7u) << 8u), delta, xv + 2u * l);
            }
            return dl * s;
        }
        case 29u: { // IQ1_M, as stored: qs 0, qh 32, scales 48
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
            let a = one8(by(qs, 0u) | ((h0 << 8u) & 0x700u), dsign((h0 & 0x08u) != 0u), xv)
                  + one8(by(qs, 1u) | ((h0 << 4u) & 0x700u), dsign((h0 & 0x80u) != 0u), xv + 2u);
            let b = one8(by(qs, 2u) | ((h1 << 8u) & 0x700u), dsign((h1 & 0x08u) != 0u), xv + 4u)
                  + one8(by(qs, 3u) | ((h1 << 4u) & 0x700u), dsign((h1 & 0x80u) != 0u), xv + 6u);
            return dl1 * a + dl2 * b;
        }
        case 16u: { // IQ2_XXS: per ib 4 index bytes and a word, d 64
            let qs = iqw[bw + 2u * ib];
            let aux = iqw[bw + 2u * ib + 1u];
            let db = f16lo(iqw[bw + 16u]) * (0.5 + f32(aux >> 28u)) * 0.25 * 255.0;
            var s = 0.0;
            for (var l = 0u; l < 4u; l = l + 1u) {
                let g = T2XXS + 2u * by(qs, l);
                s = s + mag8(iqt[g], iqt[g + 1u], iqt[TSIGNS + ((aux >> (7u * l)) & 127u)], xv + 2u * l);
            }
            return db * s;
        }
        case 17u: { // IQ2_XS: 16-bit codes 0, scales 64, d 72
            let sc = by(iqw[bw + 16u + ib / 4u], ib % 4u);
            var s = vec2<f32>(0.0, 0.0);
            for (var l = 0u; l < 4u; l = l + 1u) {
                let v = half(iqw[bw + 2u * ib + l / 2u], l % 2u);
                let g = T2XS + 2u * (v & 511u);
                s[l / 2u] = s[l / 2u] + mag8(iqt[g], iqt[g + 1u], iqt[TSIGNS + (v >> 9u)], xv + 2u * l);
            }
            return f16lo(iqw[bw + 18u]) * 0.25 * 255.0 * ((0.5 + f32(sc & 15u)) * s.x + (0.5 + f32(sc >> 4u)) * s.y);
        }
        case 22u: { // IQ2_S: qs 0, signs 32, qh 64, scales 72, d 80
            let qs = iqw[bw + ib];
            let sg = iqw[bw + 8u + ib];
            let qh = by(iqw[bw + 16u + ib / 4u], ib % 4u);
            let sc = by(iqw[bw + 18u + ib / 4u], ib % 4u);
            var s = vec2<f32>(0.0, 0.0);
            for (var l = 0u; l < 4u; l = l + 1u) {
                let g = T2S + 2u * (by(qs, l) | ((qh << (8u - 2u * l)) & 0x300u));
                s[l / 2u] = s[l / 2u] + mag8(iqt[g], iqt[g + 1u], by(sg, l), xv + 2u * l);
            }
            return f16lo(iqw[bw + 20u]) * 0.25 * 255.0 * ((0.5 + f32(sc & 15u)) * s.x + (0.5 + f32(sc >> 4u)) * s.y);
        }
        case 18u: { // IQ3_XXS: qs 0, aux words 64, d 96
            let aux = iqw[bw + 16u + ib];
            let db = f16lo(iqw[bw + 24u]) * (0.5 + f32(aux >> 28u)) * 0.5 * 255.0;
            var s = 0.0;
            for (var l = 0u; l < 4u; l = l + 1u) {
                let qs = iqw[bw + 2u * ib + l / 2u];
                let lo = iqt[T3XXS + by(qs, 2u * (l % 2u))];
                let hi = iqt[T3XXS + by(qs, 2u * (l % 2u) + 1u)];
                s = s + mag8(lo, hi, iqt[TSIGNS + ((aux >> (7u * l)) & 127u)], xv + 2u * l);
            }
            return db * s;
        }
        case 21u: { // IQ3_S: qs 0, qh 64, signs 72, scales 104, d 108
            let sc = (by(iqw[bw + 26u], ib / 2u) >> (4u * (ib % 2u))) & 15u;
            let db = f16lo(iqw[bw + 27u]) * f32(1u + 2u * sc) * 255.0;
            let qh = by(iqw[bw + 16u + ib / 4u], ib % 4u);
            let sg = iqw[bw + 18u + ib];
            var s = 0.0;
            for (var l = 0u; l < 4u; l = l + 1u) {
                let qs = iqw[bw + 2u * ib + l / 2u];
                let i1 = by(qs, 2u * (l % 2u)) | ((qh << (8u - 2u * l)) & 256u);
                let i2 = by(qs, 2u * (l % 2u) + 1u) | ((qh << (7u - 2u * l)) & 256u);
                s = s + mag8(iqt[T3S + i1], iqt[T3S + i2], by(sg, l), xv + 2u * l);
            }
            return db * s;
        }
        case 23u: { // IQ4_XS, as stored: d and high scale bits 0, low 4, qs 8
            let w0 = iqw[bw];
            let ls = ((by(iqw[bw + 1u], ib / 2u) >> (4u * (ib % 2u))) & 15u) | (((w0 >> (16u + 2u * ib)) & 3u) << 4u);
            let dl = f16lo(w0) * (f32(ls) - 32.0);
            var s = 0.0;
            for (var k = 0u; k < 4u; k = k + 1u) {
                let w = iqw[bw + 2u + 4u * ib + k];
                let lo = vec4<f32>(nl(w & 15u), nl((w >> 8u) & 15u), nl((w >> 16u) & 15u), nl((w >> 24u) & 15u));
                let hi = vec4<f32>(nl((w >> 4u) & 15u), nl((w >> 12u) & 15u), nl((w >> 20u) & 15u), nl(w >> 28u));
                s = s + dot(lo, xs[xv + k]) + dot(hi, xs[xv + 4u + k]);
            }
            return dl * s;
        }
        case 8u: { // Q8_0 by eights: eight f16 scales, then the int8 quants
            let d = unpack2x16float(iqw[bw + ib / 2u])[ib % 2u];
            var s = 0.0;
            for (var k = 0u; k < 8u; k = k + 1u) {
                let q = bitcast<vec4<i32>>(vec4<u32>(iqw[bw + 4u + 8u * ib + k]) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u);
                s = s + dot(vec4<f32>(q), xs[xv + k]);
            }
            return d * s;
        }
        case 12u: { // Q4_K: d and dmin, 12 scale bytes, qs 16
            let dm = unpack2x16float(iqw[bw]);
            let sm = kscale(bw, ib);
            let base = bw + 4u + 8u * (ib / 2u);
            let sh = 4u * (ib % 2u);
            var s = 0.0;
            var sx = 0.0;
            for (var k = 0u; k < 8u; k = k + 1u) {
                let xx = xs[xv + k];
                s = s + dot(unpack4x8unorm((iqw[base + k] >> sh) & 0x0f0f0f0fu), xx);
                sx = sx + dot(xx, vec4<f32>(1.0));
            }
            return dm.x * sm.x * 255.0 * s - dm.y * sm.y * sx;
        }
        case 13u: { // Q5_K: d and dmin, 12 scale bytes, qh 16, qs 48
            let dm = unpack2x16float(iqw[bw]);
            let sm = kscale(bw, ib);
            let base = bw + 12u + 8u * (ib / 2u);
            let sh = 4u * (ib % 2u);
            var s = 0.0;
            var sx = 0.0;
            for (var k = 0u; k < 8u; k = k + 1u) {
                let xx = xs[xv + k];
                let hb = (iqw[bw + 4u + k] >> ib) & 0x01010101u;
                s = s + dot(unpack4x8unorm(((iqw[base + k] >> sh) & 0x0f0f0f0fu) | (hb << 4u)), xx);
                sx = sx + dot(xx, vec4<f32>(1.0));
            }
            return dm.x * sm.x * 255.0 * s - dm.y * sm.y * sx;
        }
        case 14u: { // Q6_K: ql 0, qh 128, int8 scales 192, d 208
            let n = ib / 4u;
            let r = ib % 4u;
            let qlb = bw + 16u * n + 8u * (r % 2u);
            let qhb = bw + 32u + 8u * n;
            let qsh = 4u * (r / 2u);
            let hsh = 2u * r;
            var s = vec2<f32>(0.0, 0.0);
            var sx = vec2<f32>(0.0, 0.0);
            for (var k = 0u; k < 8u; k = k + 1u) {
                let xx = xs[xv + k];
                let v = unpack4x8unorm(((iqw[qlb + k] >> qsh) & 0x0f0f0f0fu) | (((iqw[qhb + k] >> hsh) & 0x03030303u) << 4u));
                s[k / 4u] = s[k / 4u] + dot(v, xx);
                sx[k / 4u] = sx[k / 4u] + dot(xx, vec4<f32>(1.0));
            }
            let i0 = 8u * n + 2u * r;
            let sc0 = f32(extractBits(bitcast<i32>(iqw[bw + 48u + i0 / 4u]), 8u * (i0 % 4u), 8u));
            let sc1 = f32(extractBits(bitcast<i32>(iqw[bw + 48u + (i0 + 1u) / 4u]), 8u * ((i0 + 1u) % 4u), 8u));
            let d = f16lo(iqw[bw + 52u]);
            return d * (sc0 * (255.0 * s.x - 32.0 * sx.x) + sc1 * (255.0 * s.y - 32.0 * sx.y));
        }
        default: {
            return 0.0;
        }
    }
}

// kscale unpacks sub-block j's 6-bit scale and min from a K-quant's 12
// packed bytes at byte 4.
fn kb(bw: u32, k: u32) -> u32 {
    return by(iqw[bw + 1u + k / 4u], k % 4u);
}

fn kscale(bw: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(f32(kb(bw, j) & 63u), f32(kb(bw, j + 4u) & 63u));
    }
    let a = kb(bw, j + 4u);
    return vec2<f32>(f32((a & 15u) | ((kb(bw, j - 4u) >> 6u) << 4u)), f32((a >> 4u) | ((kb(bw, j) >> 6u) << 4u)));
}

// The x-stationary layout: a lane owns one 32-weight sub-block of the
// input (iqp.pad3 = S lanes to a group, one per sub-block, looping when a
// row has more), loads its activations once, and dots them with that
// sub-block of K = iqp.pad1 outputs; the workgroup's G = 256/S groups take
// its G*K outputs interleaved, group g output g + k*G, so at each step the
// groups read adjacent rows. The partials meet in xred, K slots a lane.
var<workgroup> xred: array<f32, 4096>;
var<workgroup> xred2: array<f32, 256>;

// xsred sums the partials of each group's lanes: lane o of the first
// (256/S)*K gets the workgroup's output o, the rest 0.
fn xsred(lid: u32, S: u32, K: u32) -> f32 {
    workgroupBarrier();
    let G = 256u / S;
    let O = G * K;
    let P = 256u / O;
    let o = lid / P;
    let q = lid % P;
    var s = 0.0;
    if (o < O) {
        let base = (o / G) * 256u + (o % G) * S;
        for (var c = q; c < S; c = c + P) {
            s = s + xred[base + c];
        }
    }
    xred2[lid] = s;
    workgroupBarrier();
    var r = 0.0;
    if (lid < O) {
        for (var i = 0u; i < P; i = i + 1u) {
            r = r + xred2[lid * P + i];
        }
    }
    return r;
}

// xsdot adds w times sub-block ib of the lane's K outputs, rows jl + k*G
// at row words rs apart from row, into its slots. Four at a time, so
// their loads are in flight together; outputs past the last read the
// last one's row and are dropped.
fn xsdot(lid: u32, sb: u32, row: u32, rs: u32, ib: u32, jl: u32, G: u32, K: u32, w: f32) {
    let last = iqp.cols - 1u;
    var k = 0u;
    if (K >= 4u) {
        for (; k < K; k = k + 4u) {
            let j0 = jl + k * G;
            let a0 = sub(row + min(j0, last) * rs, ib, 0u);
            let a1 = sub(row + min(j0 + G, last) * rs, ib, 0u);
            let a2 = sub(row + min(j0 + 2u * G, last) * rs, ib, 0u);
            let a3 = sub(row + min(j0 + 3u * G, last) * rs, ib, 0u);
            let at = (sb + k) * 256u + lid;
            xred[at] = xred[at] + select(0.0, w * a0, j0 <= last);
            xred[at + 256u] = xred[at + 256u] + select(0.0, w * a1, j0 + G <= last);
            xred[at + 512u] = xred[at + 512u] + select(0.0, w * a2, j0 + 2u * G <= last);
            xred[at + 768u] = xred[at + 768u] + select(0.0, w * a3, j0 + 3u * G <= last);
        }
        return;
    }
    for (; k < K; k = k + 1u) {
        let j = jl + k * G;
        if (j <= last) {
            xred[(sb + k) * 256u + lid] = xred[(sb + k) * 256u + lid] + w * sub(row + j * rs, ib, 0u);
        }
    }
}

// xsclear zeroes a lane's K slots.
fn xsclear(lid: u32, K: u32) {
    for (var k = 0u; k < K; k = k + 1u) {
        xred[k * 256u + lid] = 0.0;
    }
}

// iqrows is how many activation rows a matmul workgroup takes (pad2), and
// iqnrows how many of them there are from row r0 on.
fn iqrows() -> u32 {
    return max(iqp.pad2, 1u);
}

fn iqnrows(r0: u32) -> u32 {
    return min(iqrows(), iqp.m - r0);
}

// iqsum stores lane lid's output of a matmul workgroup whose first output
// is j0 and first row r0: slot lid/G is row (lid/G)/K and output k =
// (lid/G)%K of group lid%G, with the bias and accumulation the flags ask
// for.
fn iqsum(lid: u32, j0: u32, G: u32, K: u32, r0: u32, v: f32) {
    let kv = lid / G;
    let rr = kv / K;
    let j = j0 + (kv % K) * G + lid % G;
    if (rr < iqnrows(r0) && j < iqp.cols) {
        let r = r0 + rr;
        var o = v;
        let c = iqp.coff + j;
        if ((iqp.flags & 32u) != 0u) {
            // Combine: each of the row's streams gains the output under
            // its gate.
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
}

@compute @workgroup_size(256, 1, 1)
fn iq_matmul(@builtin(workgroup_id) wid: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
    if (isIQ1()) {
        load1s(lid.x);
    }
    let S = iqp.pad3;
    let K = iqp.pad1;
    let G = 256u / S;
    let gi = lid.x / S;
    let j0 = wid.x * G * K;
    let r0 = wid.y * iqrows();
    let nr = iqnrows(r0);
    let rs = iqp.nb * iqp.bwords;
    let T = iqp.nb * 8u;
    xsclear(lid.x, nr * K);
    if (gi < G) {
        let jl = j0 + gi;
        for (var c = lid.x % S; c < T; c = c + S) {
            let b = c / 8u;
            let ib = c % 8u;
            let row = iqp.woff + b * iqp.bwords;
            for (var rr = 0u; rr < nr; rr = rr + 1u) {
                loadxs(xrow(r0 + rr), 64u * b + 8u * ib);
                xsdot(lid.x, rr * K, row, rs, ib, jl, G, K, 1.0);
            }
        }
    }
    let o = xsred(lid.x, S, nr * K);
    iqsum(lid.x, j0, G, K, r0, o);
}

// iq_moe multiplies by experts picked out of a bank that holds every
// expert of a layer, pad0 words apart, ids naming them. Unmixed, each
// workgroup row is one pick: its expert times activation row k (flags 8)
// or the one shared row, into output row k. Mixed (flags 4), the picks'
// products are summed under the weights w into a single output row: the
// picks' sub-blocks are one long row to the lanes.
@group(0) @binding(6) var<storage, read> moeIds: array<u32>;
@group(0) @binding(7) var<storage, read> moeW: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn iq_moe(@builtin(workgroup_id) wid: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
    if (isIQ1()) {
        load1s(lid.x);
    }
    let S = iqp.pad3;
    let K = iqp.pad1;
    let G = 256u / S;
    let gi = lid.x / S;
    let j0 = wid.x * G * K;
    let pk = wid.y;
    let rs = iqp.nb * iqp.bwords;
    let mixed = (iqp.flags & 4u) != 0u;
    let per = iqp.nb * 8u;
    var T = per;
    if (mixed) {
        // Row pk of the output sums that token's m picks.
        T = per * iqp.m;
    }
    xsclear(lid.x, K);
    if (gi < G) {
        let jl = j0 + gi;
        for (var c = lid.x % S; c < T; c = c + S) {
            var p = pk;
            var u = c;
            var w = 1.0;
            var xr = 0u;
            if (mixed) {
                p = pk * iqp.m + c / per;
                u = c % per;
                w = moeW[p];
                xr = p;
            } else if ((iqp.flags & 8u) != 0u) {
                xr = pk;
            } else if ((iqp.flags & 64u) != 0u) {
                xr = pk / iqp.pad2; // a token's picks share its row
            }
            let b = u / 8u;
            let ib = u % 8u;
            loadxs(xrow(xr), 64u * b + 8u * ib);
            let e = moeIds[p];
            if (!eIn(e)) {
                w = 0.0;
            }
            let row = iqp.woff + eOff(e) + b * iqp.bwords;
            xsdot(lid.x, 0u, row, rs, ib, jl, G, K, w);
        }
    }
    let o = xsred(lid.x, S, K);
    let j = j0 + lid.x;
    if (lid.x < G * K && j < iqp.cols && (mixed || eIn(moeIds[pk]))) {
        let at = iqp.coff + j + pk * iqp.ocols;
        var v = o;
        if ((iqp.flags & 2u) != 0u) {
            v = v + iqo[at];
        }
        iqo[at] = v;
    }
}`

// GGUF ids of the K-quants the block kernel decodes besides the
// i-quants.
const (
	typeQ4K = 12
	typeQ5K = 13
	typeQ6K = 14
	typeQ80 = 8 // taken eight 32-weight blocks at a time
)

// blockBytes is the size of one 256-weight block of GGUF type t the
// block kernel decodes, 0 for a type it does not.
func blockBytes(t uint32) int {
	switch t {
	case typeQ4K:
		return 144
	case typeQ5K:
		return 176
	case typeQ6K:
		return 210
	case typeQ80:
		return 8 * 34
	}
	return quant.IQBlockBytes(t)
}

// blockWords is how many words one block of type t takes on the device:
// its bytes padded to whole words, and for a K-quant to whole vec4s,
// which kq_matmul loads.
func blockWords(t uint32) int {
	w := (blockBytes(t) + 3) / 4
	if isKQuant(t) {
		w = (w + 3) &^ 3
	}
	return w
}

func isKQuant(t uint32) bool { return t == typeQ4K || t == typeQ5K || t == typeQ6K }

// iqRotated reports whether type t's blocks start with an f16 scale that
// the upload moves to the end of the block.
func iqRotated(t uint32) bool {
	switch t {
	case quant.IQ1M, quant.IQ4XS, typeQ4K, typeQ5K, typeQ6K, typeQ80:
		return false
	}
	return true
}

// iqPack lays the type-t blocks of src into dst the way the kernel reads
// them: each padded to whole words, a leading f16 scale moved to the end.
func iqPack(t uint32, src, dst []byte) {
	bb := blockBytes(t)
	stride := blockWords(t) * 4
	n := len(src) / bb
	if t == typeQ80 {
		// Eight blocks' f16 scales first, then their 256 quants, so the
		// quants sit on word boundaries.
		for b := 0; b < n; b++ {
			blk, out := src[b*bb:(b+1)*bb], dst[b*stride:]
			for i := 0; i < 8; i++ {
				copy(out[2*i:], blk[34*i:34*i+2])
				copy(out[16+32*i:], blk[34*i+2:34*i+34])
			}
		}
		return
	}
	if iqRotated(t) {
		for b := 0; b < n; b++ {
			blk, out := src[b*bb:(b+1)*bb], dst[b*stride:]
			copy(out[copy(out, blk[2:]):], blk[:2])
		}
	} else {
		for b := 0; b < n; b++ {
			copy(dst[b*stride:], src[b*bb:(b+1)*bb])
		}
	}
}

// IQMatrix is an i-quant weight matrix resident in Device memory, in the
// GGUF's own blocks: the same 1.56 to 4.25 bits a weight the file
// spends, decoded through codebook tables inside the kernel.
type IQMatrix struct {
	g          *Device
	bufs       []uintptr // one, or one a part when the parts are more than a buffer binds
	bytes      uint64
	rows, cols int
	parts      []iqGPUPart
	freed      bool
}

type iqGPUPart struct {
	typ          uint32
	col0, cols   int
	woff, bwords int
	buf          uintptr // where the part's words are, woff into it
	bytes        uint64
}

// iqPipe is the kernel specialized to one i-quant type: the type is a
// constant of its module, so the per-sub-block switch folds away.
type iqPipe struct {
	mod, pipe, lay   uintptr
	moe, moeLay      uintptr    // iq_moe, the expert-bank entry
	kq, kqLay        uintptr    // kq_matmul, for the K-quants
	mm, mmLay, mmMod [3]uintptr // kq_mm for 2, 4 and 8 rows a workgroup
	imm, immLay      [4]uintptr // iq_mm for 1, 2, 4 and 8 rows a workgroup
	q8x, q8xLay      uintptr    // kq_q8x, which quantizes kq_mm's rows
	mmx, mmxLay      uintptr    // iq_mmx, the experts over int8 activations
	mmg, mmgLay      [2]uintptr // iq_mmg1, iq_mmg4: the same with the picks grouped by expert
	err              error
}

// iqPipeFor compiles type t's kernel on first use, and uploads the
// codebook tables with the first one; the caller holds wgpuMu. A type
// the device's compiler rejects reports it and keeps reporting it.
func (g *Device) iqPipeFor(t uint32) (iqPipe, error) {
	p := &g.pipes
	if k, ok := p.iqPipes[t]; ok {
		return k, k.err
	}
	if p.iqPipes == nil {
		p.iqPipes = make(map[uint32]iqPipe)
	}
	var k iqPipe
	defer func() { p.iqPipes[t] = k }()
	if p.iqTab == 0 {
		tab := iqTables()
		p.iqTab = g.newBuffer(wgpuBufferUsageStorage|wgpuBufferUsageCopyDst, uint64(len(tab))*4)
		if p.iqTab == 0 {
			k.err = errors.New("tensai: gpu buffer allocation failed")
			return k, k.err
		}
		fnQueueWriteBuffer(g.queue, p.iqTab, 0, unsafe.Pointer(&tab[0]), uintptr(len(tab))*4)
		runtime.KeepAlive(&tab)
	}
	uncapturedCB = ""
	src := fmt.Sprintf("const IQTYPE: u32 = %du;\n", t) + iqWGSL + kqWGSL
	mmSrc := src + kqmmWGSL
	k.mod = g.makeModuleFrom(src)
	if k.mod != 0 && uncapturedCB == "" {
		k.pipe = g.makePipelineIn(k.mod, "iq_matmul")
	}
	if k.pipe == 0 || uncapturedCB != "" {
		k.err = fmt.Errorf("tensai: gpu i-quant kernel for type %d did not compile: %s", t, uncapturedCB)
		uncapturedCB = ""
		return k, k.err
	}
	k.lay = fnPipelineGetLayout(k.pipe, 0)
	k.moe = g.makePipelineIn(k.mod, "iq_moe")
	if k.moe == 0 || uncapturedCB != "" {
		k.err = fmt.Errorf("tensai: gpu i-quant expert kernel for type %d did not compile: %s", t, uncapturedCB)
		uncapturedCB = ""
		return k, k.err
	}
	k.moeLay = fnPipelineGetLayout(k.moe, 0)
	if isKQuant(t) {
		k.kq = g.makePipelineIn(k.mod, "kq_matmul")
		if k.kq == 0 || uncapturedCB != "" {
			k.err = fmt.Errorf("tensai: gpu K-quant kernel for type %d did not compile: %s", t, uncapturedCB)
			uncapturedCB = ""
			return k, k.err
		}
		k.kqLay = fnPipelineGetLayout(k.kq, 0)
	}
	if isKQuant(t) || t == typeQ80 {
		// The multi-row kernel; without it several rows take the
		// one-row kernels' path.
		for i := range k.mm {
			k.mmMod[i] = g.makeModuleFrom(mmSrc + kqmmMain(2<<i, mmOuts))
			if k.mmMod[i] != 0 && uncapturedCB == "" {
				k.mm[i] = g.makePipelineIn(k.mmMod[i], "kq_mm")
			}
			if k.mm[i] == 0 || uncapturedCB != "" {
				k.err = fmt.Errorf("tensai: gpu multi-row kernel for type %d did not compile: %s", t, uncapturedCB)
				uncapturedCB = ""
				return k, k.err
			}
			k.mmLay[i] = fnPipelineGetLayout(k.mm[i], 0)
		}
		k.q8x = g.makePipelineIn(k.mmMod[0], "kq_q8x")
		if k.q8x == 0 || uncapturedCB != "" {
			k.err = fmt.Errorf("tensai: gpu activation quantizer for type %d did not compile: %s", t, uncapturedCB)
			uncapturedCB = ""
			return k, k.err
		}
		k.q8xLay = fnPipelineGetLayout(k.q8x, 0)
	} else if hasMMX(t) {
		// The expert and dense i-quant kernels over int8 activations,
		// and their quantizer.
		k.mmMod[0] = g.makeModuleFrom(mmSrc + iqmmxMain(mmxOuts) + mmgShared + iqmmgMain(1, mmxOuts) + iqmmgMain(mmgRows, mmxOuts))
		if k.mmMod[0] != 0 && uncapturedCB == "" {
			k.mmx = g.makePipelineIn(k.mmMod[0], "iq_mmx")
		}
		for i, r := range []int{1, mmgRows} {
			if k.mmx != 0 && uncapturedCB == "" {
				k.mmg[i] = g.makePipelineIn(k.mmMod[0], fmt.Sprintf("iq_mmg%d", r))
			}
		}
		if k.mmx != 0 && uncapturedCB == "" {
			k.q8x = g.makePipelineIn(k.mmMod[0], "kq_q8x")
		}
		if k.mmx == 0 || k.mmg[0] == 0 || k.mmg[1] == 0 || k.q8x == 0 || uncapturedCB != "" {
			k.err = fmt.Errorf("tensai: gpu int8 expert kernel for type %d did not compile: %s", t, uncapturedCB)
			uncapturedCB = ""
			return k, k.err
		}
		k.mmxLay = fnPipelineGetLayout(k.mmx, 0)
		k.mmgLay[0] = fnPipelineGetLayout(k.mmg[0], 0)
		k.mmgLay[1] = fnPipelineGetLayout(k.mmg[1], 0)
		k.q8xLay = fnPipelineGetLayout(k.q8x, 0)

		k.mmMod[1] = g.makeModuleFrom(mmSrc + iqmmMain(1, mmOuts) + iqmmMain(2, mmOuts) + iqmmMain(4, mmOuts) + iqmmMain(8, mmOuts))
		if k.mmMod[1] != 0 && uncapturedCB == "" {
			for i := range k.imm {
				k.imm[i] = g.makePipelineIn(k.mmMod[1], fmt.Sprintf("iq_mm%d", 1<<i))
				if k.imm[i] == 0 || uncapturedCB != "" {
					k.err = fmt.Errorf("tensai: gpu int8 dense i-quant kernel for type %d did not compile: %s", t, uncapturedCB)
					uncapturedCB = ""
					return k, k.err
				}
				k.immLay[i] = fnPipelineGetLayout(k.imm[i], 0)
			}
		} else {
			k.err = fmt.Errorf("tensai: gpu int8 dense i-quant module for type %d did not compile: %s", t, uncapturedCB)
			uncapturedCB = ""
			return k, k.err
		}
	}
	return k, nil
}

// releaseIQ drops what iqPipeFor made; the caller holds wgpuMu.
func (g *Device) releaseIQ() {
	p := &g.pipes
	for _, k := range p.iqPipes {
		lays := append([]uintptr{k.lay, k.moeLay, k.kqLay, k.q8xLay, k.mmxLay, k.mmgLay[0], k.mmgLay[1]}, k.mmLay[:]...)
		lays = append(lays, k.immLay[:]...)
		for _, l := range lays {
			if l != 0 {
				fnLayoutRelease(l)
			}
		}
		pipes := append([]uintptr{k.pipe, k.moe, k.kq, k.q8x, k.mmx, k.mmg[0], k.mmg[1]}, k.mm[:]...)
		pipes = append(pipes, k.imm[:]...)
		for _, q := range pipes {
			if q != 0 {
				fnPipelineRelease(q)
			}
		}
		for _, m := range append([]uintptr{k.mod}, k.mmMod[:]...) {
			if m != 0 {
				fnShaderModRelease(m)
			}
		}
	}
	if p.iqTab != 0 {
		fnBufferRelease(p.iqTab)
	}
	if p.q8x != 0 {
		fnBufferRelease(p.q8x)
	}
	p.iqPipes, p.iqTab, p.q8x, p.q8xSize = nil, 0, 0, 0
}

// UploadIQ copies an i-quant matrix into Device memory as stored, each
// block padded to whole words.
func (g *Device) UploadIQ(q *quant.IQMatrix) (*IQMatrix, error) {
	if q.Rows == 0 || q.Cols == 0 {
		return nil, errors.New("tensai: cannot upload an empty matrix")
	}
	nb := q.Rows / 256
	// Adjacent parts of one type are one run of outputs to the kernel,
	// so they take one dispatch: q, k and v, or gate and up, side by side.
	var merged []quant.IQPart
	for _, p := range q.Parts {
		if n := len(merged); n > 0 && merged[n-1].Type == p.Type {
			last := &merged[n-1]
			last.Data = append(append([]byte(nil), last.Data...), p.Data...)
			last.Cols += p.Cols
			continue
		}
		merged = append(merged, p)
	}
	var parts []iqGPUPart
	words, col := 0, 0
	for _, p := range merged {
		bw := blockWords(p.Type)
		words = (words + 3) &^ 3 // kq_matmul indexes vec4s
		parts = append(parts, iqGPUPart{typ: p.Type, col0: col, cols: p.Cols, woff: words, bwords: bw})
		words += p.Cols * nb * bw
		col += p.Cols
	}
	packed := make([]byte, words*4)
	for i, p := range merged {
		iqPack(p.Type, p.Data, packed[parts[i].woff*4:])
	}
	// A matrix more than the device binds at once -- a vocabulary's
	// output projection, say -- goes up a run of columns a buffer, each
	// run its own dispatch as a part already is.
	split := g.maxStorage != 0 && uint64(len(packed)) > g.maxStorage
	if split {
		var runs []iqGPUPart
		for _, p := range parts {
			colBytes := uint64(nb * p.bwords * 4)
			per := int(g.maxStorage / colBytes)
			if per == 0 {
				return nil, g.checkSize(colBytes * 2)
			}
			for c := 0; c < p.cols; c += per {
				r := p
				r.col0, r.cols, r.woff = p.col0+c, min(per, p.cols-c), 0
				r.bytes = uint64(r.cols) * colBytes
				// Where the run starts in packed, for the upload below.
				r.buf = uintptr(p.woff*4) + uintptr(uint64(c)*colBytes)
				runs = append(runs, r)
			}
		}
		parts = runs
	}

	g.mu.Lock()
	defer g.mu.Unlock()
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if g.closed {
		return nil, errors.New("tensai: gpu is closed")
	}
	for _, p := range parts {
		if _, err := g.iqPipeFor(p.typ); err != nil {
			return nil, err
		}
	}
	size := uint64(len(packed))
	uncapturedCB = ""
	if split {
		var bufs []uintptr
		drop := func() {
			for _, b := range bufs {
				fnBufferRelease(b)
			}
		}
		for i := range parts {
			p := &parts[i]
			buf := g.newBuffer(wgpuBufferUsageStorage|wgpuBufferUsageCopyDst, p.bytes)
			if buf == 0 || uncapturedCB != "" {
				if buf != 0 {
					fnBufferRelease(buf)
				}
				drop()
				msg := uncapturedCB
				uncapturedCB = ""
				if msg == "" {
					msg = "gpu buffer allocation failed"
				}
				return nil, fmt.Errorf("tensai: %s", msg)
			}
			fnQueueWriteBuffer(g.queue, buf, 0, unsafe.Pointer(&packed[p.buf]), uintptr(p.bytes))
			p.buf = buf
			bufs = append(bufs, buf)
		}
		runtime.KeepAlive(&packed)
		return &IQMatrix{g: g, bufs: bufs, bytes: size, rows: q.Rows, cols: q.Cols, parts: parts}, nil
	}
	if err := g.checkSize(size); err != nil {
		return nil, err
	}
	buf := g.newBuffer(wgpuBufferUsageStorage|wgpuBufferUsageCopyDst, size)
	if buf == 0 || uncapturedCB != "" {
		if buf != 0 {
			fnBufferRelease(buf)
		}
		msg := uncapturedCB
		uncapturedCB = ""
		if msg == "" {
			msg = "gpu buffer allocation failed"
		}
		return nil, fmt.Errorf("tensai: %s", msg)
	}
	fnQueueWriteBuffer(g.queue, buf, 0, unsafe.Pointer(&packed[0]), uintptr(size))
	runtime.KeepAlive(&packed)
	for i := range parts {
		parts[i].buf, parts[i].bytes = buf, size
	}
	return &IQMatrix{g: g, bufs: []uintptr{buf}, bytes: size, rows: q.Rows, cols: q.Cols, parts: parts}, nil
}

// UploadBlocks copies a weight stored as GGUF blocks of type t -- an
// i-quant or Q4_K, Q5_K or Q6_K -- into Device memory as an IQMatrix:
// rows inputs by cols outputs, each output's blocks contiguous, the
// file's own layout for a 2-D tensor.
func (g *Device) UploadBlocks(t uint32, rows, cols int, data []byte) (*IQMatrix, error) {
	bb := blockBytes(t)
	if bb == 0 || rows%256 != 0 || cols <= 0 || len(data) != cols*rows/256*bb {
		return nil, fmt.Errorf("tensai: cannot upload %d bytes of type %d as %dx%d blocks", len(data), t, rows, cols)
	}
	return g.UploadIQ(&quant.IQMatrix{Rows: rows, Cols: cols, Parts: []quant.IQPart{{Type: t, Cols: cols, Data: data}}})
}

// Shape returns (rows, cols).
func (q *IQMatrix) Shape() (int, int) { return q.rows, q.cols }

// Free releases the Device buffer. Calling Free again is a no-op.
func (q *IQMatrix) Free() {
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if q.freed {
		return
	}
	q.freed = true
	for _, b := range q.bufs {
		q.g.dropBuffer(b)
	}
}

// MatMul computes x @ Q on the Device: x's last axis must equal the weight
// rows, and every leading axis is a batch of activation rows.
func (q *IQMatrix) MatMul(x *Tensor) (*Tensor, error) {
	return q.MatMulOpts(x, nil, nil)
}

// MatMulRMSNorm normalizes x by norm first, as its own dispatch.
func (q *IQMatrix) MatMulRMSNorm(x, norm *Tensor, eps float64, bias, dst *Tensor) (*Tensor, error) {
	nx, err := x.RMSNorm(norm, eps)
	if err != nil {
		return nil, err
	}
	defer nx.Free()
	return q.MatMulOpts(nx, bias, dst)
}

// MatMulOpts is MatMul with a per-column bias added when bias is non-nil
// and the product accumulated into dst, then returned, when dst is
// non-nil. Each part of the matrix is one dispatch.
func (q *IQMatrix) MatMulOpts(x, bias, dst *Tensor) (*Tensor, error) {
	return q.matmul(x, bias, dst, 0, 0)
}

// MatMulGLU computes silu(g) * u @ Q, x's rows each g|u twice as long as
// the weight rows, written into dst when it is non-nil.
func (q *IQMatrix) MatMulGLU(x, dst *Tensor) (*Tensor, error) {
	return q.matmul(x, nil, dst, 16, 0)
}

// MatMulCombine adds 2 sigmoid(inj[r][s]) times row r of x @ Q to each of
// the streams rows of res's row r.
func (q *IQMatrix) MatMulCombine(x, res, inj *Tensor, streams int) error {
	m := x.Size() / q.rows
	if streams <= 0 || res.Size() != m*streams*q.cols || inj.Size() < m*streams {
		return fmt.Errorf("tensai: gpu iqmatmul combine into %d streams of %d", streams, res.Size())
	}
	_, err := q.matmul(x, inj, res, 32, streams)
	return err
}

func (q *IQMatrix) matmul(x, bias, dst *Tensor, flags uint32, streams int) (*Tensor, error) {
	if q.freed || x.freed || (bias != nil && bias.freed) || (dst != nil && dst.freed) {
		return nil, errors.New("tensai: gpu tensor already freed")
	}
	if q.g != x.g {
		return nil, errors.New("tensai: gpu tensors belong to different GPUs")
	}
	n := len(x.shape)
	in := q.rows
	if flags&16 != 0 {
		in *= 2
	}
	if n == 0 || x.shape[n-1] != in {
		return nil, fmt.Errorf("tensai: gpu iqmatmul shape mismatch: %v @ %dx%d", x.shape, q.rows, q.cols)
	}
	m := x.Size() / in
	if m > 65535 {
		return nil, fmt.Errorf("tensai: gpu iqmatmul batch of %d rows exceeds 65535", m)
	}
	combine := flags&32 != 0

	if bias != nil && bias.Size() != q.cols && !combine {
		return nil, fmt.Errorf("tensai: gpu iqmatmul bias length %d != %d columns", bias.Size(), q.cols)
	}
	if dst != nil && dst.Size() != m*q.cols && !combine {
		return nil, fmt.Errorf("tensai: gpu iqmatmul dst of %d elements, want %d", dst.Size(), m*q.cols)
	}
	outShape := append(append([]int(nil), x.shape[:n-1]...), q.cols)

	g := q.g
	g.mu.Lock()
	defer g.mu.Unlock()
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if g.closed {
		return nil, errors.New("tensai: gpu is closed")
	}
	uncapturedCB = ""
	outBytes := uint64(m*q.cols) * 4
	if err := g.checkSize(outBytes); err != nil {
		return nil, err
	}
	biasEntry := wgpuBindGroupEntry{binding: 5, buffer: g.pipes.iqTab, size: iqTabWords * 4} // dummy; flags gate the read
	if bias != nil {
		if !combine {
			flags |= 1
		}
		biasEntry = bind(5, bias)
	}
	var out wgpuBindGroupEntry
	bufOut := uintptr(0)
	if dst != nil {
		if !combine {
			flags |= 2
		}
		out = bind(4, dst)
	} else {
		bufOut = g.takeOutBuffer(outBytes)
		out = wgpuBindGroupEntry{binding: 4, buffer: bufOut, size: outBytes}
	}
	// Quantize activations to int8 once when any part uses an int8 kernel:
	// K-quants/Q8_0 for multi-row batches (k.mm), and i-quants for both
	// single-row decode and multi-row prefill (k.imm).
	var q8x wgpuBindGroupEntry
	for _, p := range q.parts {
		k := g.pipes.iqPipes[p.typ]
		if k.q8x != 0 && (k.imm[0] != 0 || (m > 1 && k.mm[0] != 0)) {
			var err error
			if q8x, err = g.quantizeRows(k, x, q.rows, m, flags&16); err != nil {
				if dst == nil {
					g.dropBuffer(bufOut)
				}
				return nil, err
			}
			break
		}
	}
	// Each part writes its own run of columns.
	for _, p := range q.parts {
		// A lane takes one sub-block (a K-quant one quarter block) of
		// the input and K outputs, as many as leave the device enough
		// workgroups.
		per := 8
		if isKQuant(p.typ) {
			per = 4
		}
		lanes, kn, rows, wg, wgy := xsRows(q.rows/256*per, p.cols, m, 1)
		k := g.pipes.iqPipes[p.typ]
		mi := 0
		multiKQ := q8x.buffer != 0 && m > 1 && k.mm[0] != 0
		multiIQ := q8x.buffer != 0 && k.imm[0] != 0
		if multiKQ {
			// Several rows: the multi-row kernel reads each weight once
			// for a workgroup's rows, a group of lanes to an output.
			lanes, rows = mmShape(q.rows/256*4, p.cols, m)
			for 2<<mi < rows {
				mi++
			}
			rows = 2 << mi
			kn, wg, wgy = 1, (p.cols+256/lanes*mmOuts-1)/(256/lanes*mmOuts), (m+rows-1)/rows
		} else if multiIQ {
			lanes, rows = mmShape(q.rows/32, p.cols, m)
			for 1<<mi < rows {
				mi++
			}
			rows = 1 << mi
			kn, wg, wgy = 1, (p.cols+256/lanes*mmOuts-1)/(256/lanes*mmOuts), (m+rows-1)/rows
		}
		params := [16]uint32{
			uint32(q.rows), uint32(p.cols), uint32(q.rows / 256), uint32(p.bwords),
			p.typ, uint32(p.woff), uint32(p.col0), uint32(q.cols),
			uint32(m), flags, 0, uint32(kn), uint32(rows), uint32(lanes), uint32(streams), uint32(m * q.rows / 4),
		}
		if multiKQ || multiIQ {
			params[9] &^= 16 // the quantized rows are the GLU's product
		}
		bufParams, offParams, release := g.paramsBuffer(unsafe.Pointer(&params[0]), 64)
		entries := [6]wgpuBindGroupEntry{
			{binding: 0, buffer: bufParams, offset: offParams, size: 64},
			{binding: 1, buffer: p.buf, size: p.bytes},
			{binding: 2, buffer: g.pipes.iqTab, size: iqTabWords * 4},
			bind(3, x),
			out,
			biasEntry,
		}
		pipe, lay, es := k.pipe, k.lay, entries[:]
		gx := uint32(wg)
		if multiKQ {
			entries[3] = q8x
			es = append(entries[:2:2], entries[3:]...)
			pipe, lay = k.mm[mi], k.mmLay[mi]
		} else if multiIQ {
			entries[3] = q8x
			pipe, lay = k.imm[mi], k.immLay[mi]
		} else if k.kq != 0 {
			// No tables: the K-quants decode in arithmetic.
			es = append(entries[:2:2], entries[3:]...)
			pipe, lay = k.kq, k.kqLay
		}
		bg := g.cachedBindGroup(lay, es)
		runtime.KeepAlive(&entries)
		err := g.dispatch(pipe, bg, gx, uint32(wgy), 1)
		release()
		if err != nil {
			if dst == nil {
				g.dropBuffer(bufOut)
			}
			return nil, err
		}
	}
	if dst != nil {
		return dst, nil
	}
	return &Tensor{g: g, buf: bufOut, shape: outShape}, nil
}

// IQExperts is a bank of same-shaped i-quant experts resident in Device
// memory, one layer's gate, up or down projections of every expert, so a
// routed step multiplies by whichever experts it picks in one dispatch.
type IQExperts struct {
	g *Device
	// slices hold the experts, one buffer unless the bank is more than
	// the device binds at once.
	slices          []iqSlice
	bytes           uint64
	typ             uint32
	rows, cols, n   int
	bwords, estride int
	freed           bool
}

// iqSlice is the experts [lo, hi) of a bank in a buffer of their own.
type iqSlice struct {
	buf    uintptr
	bytes  uint64
	lo, hi int
}

// code is the slice as the kernels' pad4 takes it, 0 for a whole bank.
func (q *IQExperts) code(s iqSlice) uint32 {
	if len(q.slices) == 1 {
		return 0
	}
	return uint32(s.lo) | uint32(s.hi)<<16
}

// UploadIQExperts copies experts, each rows inputs by cols outputs in
// GGUF type t stored as the file stores one expert's slab, into Device
// memory: one buffer, or as many as the device's binding limit takes.
func (g *Device) UploadIQExperts(t uint32, rows, cols int, experts [][]byte) (*IQExperts, error) {
	bb := blockBytes(t)
	if bb == 0 || rows%256 != 0 || cols == 0 || len(experts) == 0 {
		return nil, fmt.Errorf("tensai: cannot upload %d experts of type %d, %dx%d", len(experts), t, rows, cols)
	}
	bw := blockWords(t)
	estride := cols * rows / 256 * bw
	packed := make([]byte, estride*4*len(experts))
	for e, data := range experts {
		if len(data) != cols*rows/256*bb {
			return nil, fmt.Errorf("tensai: expert %d holds %d bytes, want %d", e, len(data), cols*rows/256*bb)
		}
		iqPack(t, data, packed[e*estride*4:])
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if g.closed {
		return nil, errors.New("tensai: gpu is closed")
	}
	if _, err := g.iqPipeFor(t); err != nil {
		return nil, err
	}
	size := uint64(len(packed))
	ebytes := uint64(estride * 4)
	per := len(experts)
	if g.maxStorage != 0 && size > g.maxStorage {
		per = int(g.maxStorage / ebytes)
		if per == 0 || len(experts) > 0xffff {
			return nil, g.checkSize(ebytes * uint64(max(per, 1)) * 2)
		}
	}
	var slices []iqSlice
	drop := func() {
		for _, s := range slices {
			fnBufferRelease(s.buf)
		}
	}
	uncapturedCB = ""
	for lo := 0; lo < len(experts); lo += per {
		hi := min(lo+per, len(experts))
		n := uint64(hi-lo) * ebytes
		buf := g.newBuffer(wgpuBufferUsageStorage|wgpuBufferUsageCopyDst, n)
		if buf == 0 {
			drop()
			return nil, errors.New("tensai: gpu buffer allocation failed")
		}
		fnQueueWriteBuffer(g.queue, buf, 0, unsafe.Pointer(&packed[uint64(lo)*ebytes]), uintptr(n))
		slices = append(slices, iqSlice{buf: buf, bytes: n, lo: lo, hi: hi})
	}
	runtime.KeepAlive(&packed)
	// The write goes through host-visible staging that wgpu holds until
	// a submission retires, and that heap is a fraction of the device's
	// own (5 GiB against 11 on a Radeon 680M): a model's worth of banks
	// written back to back overflows it, which surfaces only as a failed
	// submit much later. An empty submission and a wait retire each
	// bank's staging before the next. A device out of memory still hands
	// back a buffer and says so only through the error callback, so that
	// is asked here too.
	if g.batchEnc == 0 {
		fnQueueSubmit(g.queue, 0, nil)
		fnDevicePoll(g.device, 1, nil)
	}
	if uncapturedCB != "" {
		err := fmt.Errorf("tensai: gpu expert bank of %d bytes: %s", size, uncapturedCB)
		uncapturedCB = ""
		drop()
		return nil, err
	}
	return &IQExperts{g: g, slices: slices, bytes: size, typ: t, rows: rows, cols: cols, n: len(experts), bwords: bw, estride: estride}, nil
}

// Bytes is the Device memory the bank holds.
func (q *IQExperts) Bytes() uint64 { return q.bytes }

// Free releases the Device buffer. Calling Free again is a no-op.
func (q *IQExperts) Free() {
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if q.freed {
		return
	}
	q.freed = true
	for _, s := range q.slices {
		q.g.dropBuffer(s.buf)
	}
}

// MatMulPicked writes, for each of the picks experts ids names (u32
// bits in an f32 tensor), its product into out's row k at columns
// [coff, coff+cols): row k of x times expert ids[k] when perPick, else
// x's one row. out's rows are ocols wide.
func (q *IQExperts) MatMulPicked(x, ids *Tensor, picks int, perPick bool, out *Tensor, ocols, coff int) error {
	var flags uint32
	if perPick {
		flags |= 8
	}
	return q.run(x, ids, nil, picks, 1, out, ocols, coff, flags)
}

// MatMulPickedRows is MatMulPicked for tokens rows of x at once, each
// with its own picks: out row t*picks+k is row t of x times expert
// ids[t*picks+k].
func (q *IQExperts) MatMulPickedRows(x, ids *Tensor, picks, tokens int, out *Tensor, ocols, coff int) error {
	return q.run(x, ids, nil, picks, tokens, out, ocols, coff, 64)
}

// MatMulMixed writes sum over the picks of w[k] times row k of x times
// expert ids[k] into out, or adds it to out when acc is set.
func (q *IQExperts) MatMulMixed(x, ids, w *Tensor, picks int, out *Tensor, acc bool) error {
	flags := uint32(4)
	if acc {
		flags |= 2
	}
	return q.run(x, ids, w, picks, 1, out, q.cols, 0, flags)
}

// MatMulMixedGLU is MatMulMixed of silu(g) * u, x's rows each g|u twice
// as long as the experts' input.
func (q *IQExperts) MatMulMixedGLU(x, ids, w *Tensor, picks int, out *Tensor, acc bool) error {
	return q.MatMulMixedRows(x, ids, w, picks, 1, out, true, acc)
}

// MatMulMixedRows is MatMulMixed (of silu(g) * u when glu) for tokens
// rows at once, each with its own picks: out row t sums the picks
// [t*picks, (t+1)*picks) of ids and w, each times its row of x.
func (q *IQExperts) MatMulMixedRows(x, ids, w *Tensor, picks, tokens int, out *Tensor, glu, acc bool) error {
	flags := uint32(4)
	if glu {
		flags |= 16
	}
	if acc {
		flags |= 2
	}
	return q.run(x, ids, w, picks, tokens, out, q.cols, 0, flags)
}

func (q *IQExperts) run(x, ids, w *Tensor, picks, tokens int, out *Tensor, ocols, coff int, flags uint32) error {
	if q.freed || x.freed || ids.freed || out.freed || (w != nil && w.freed) {
		return errors.New("tensai: gpu tensor already freed")
	}
	if flags&(4|64) == 0 {
		tokens = 1
	}
	all := picks * tokens
	if picks <= 0 || tokens <= 0 || all > 65535 || ids.Size() < all || (w != nil && w.Size() < all) {
		return fmt.Errorf("tensai: gpu expert matmul of %d picks", all)
	}
	xrows := 1
	if flags&(4|8) != 0 {
		xrows = all
	} else if flags&64 != 0 {
		xrows = tokens
	}
	if flags&16 != 0 {
		xrows *= 2
	}
	if x.Size() < xrows*q.rows {
		return fmt.Errorf("tensai: gpu expert matmul input of %d elements, want %d", x.Size(), xrows*q.rows)
	}
	orows := all
	if flags&4 != 0 {
		orows = tokens
	}
	if coff+q.cols > ocols || out.Size() < (orows-1)*ocols+coff+q.cols {
		return fmt.Errorf("tensai: gpu expert matmul output of %d elements too small", out.Size())
	}
	g := q.g
	g.mu.Lock()
	defer g.mu.Unlock()
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if g.closed {
		return errors.New("tensai: gpu is closed")
	}
	uncapturedCB = ""
	k := g.pipes.iqPipes[q.typ]
	if k.mmx != 0 {
		return q.runInt8(k, x, ids, w, picks, tokens, all, out, ocols, coff, flags)
	}
	// A lane takes a sub-block of a pick's input (mixed, of all the
	// picks' inputs end to end) and as many outputs as leave the device
	// enough workgroups.
	subs, ys := q.rows/256*8, all
	if flags&4 != 0 {
		subs, ys = subs*picks, tokens
	}
	lanes, kn, wg := xsShape(subs, q.cols, ys)
	params := [16]uint32{
		uint32(q.rows), uint32(q.cols), uint32(q.rows / 256), uint32(q.bwords),
		q.typ, 0, uint32(coff), uint32(ocols),
		uint32(picks), flags, uint32(q.estride), uint32(kn), uint32(picks), uint32(lanes),
	}
	wEntry := bind(7, ids) // stands in when unmixed; flags gate the read
	if w != nil {
		wEntry = bind(7, w)
	}
	for i, sl := range q.slices {
		params[14] = q.code(sl)
		if i > 0 && flags&4 != 0 {
			params[9] |= 2 // a later slice adds to the mixed row
		}
		bufParams, offParams, release := g.paramsBuffer(unsafe.Pointer(&params[0]), 64)
		defer release()
		entries := [7]wgpuBindGroupEntry{
			{binding: 0, buffer: bufParams, offset: offParams, size: 64},
			{binding: 1, buffer: sl.buf, size: sl.bytes},
			{binding: 2, buffer: g.pipes.iqTab, size: iqTabWords * 4},
			bind(3, x),
			bind(4, out),
			bind(6, ids),
			wEntry,
		}
		bg := g.cachedBindGroup(k.moeLay, entries[:])
		runtime.KeepAlive(&entries)
		if err := g.dispatch(k.moe, bg, uint32(wg), uint32(ys), 1); err != nil {
			return err
		}
	}
	return nil
}

// xsMinGroups is how many workgroups a dispatch keeps the device fed
// with; xsShape gives up outputs per lane to reach it.
var xsMinGroups = 32

// xsShape lays out an x-stationary dispatch over subs sub-blocks of input
// and cols outputs, ys rows of workgroups: lanes to a group (a lane a
// sub-block, at most 256), outputs per lane, and workgroups across.
func xsShape(subs, cols, ys int) (lanes, kn, wg int) {
	lanes, kn, _, wg, _ = xsRows(subs, cols, 1, ys)
	return lanes, kn, wg
}

// mmShape lays out kq_mm over chunks quarter-blocks of input, cols
// outputs and m rows: rows a workgroup (up to 8, rounded to a kernel's
// 2, 4 or 8) and lanes to an output.
func mmShape(chunks, cols, m int) (lanes, rows int) {
	rows = min(m, 8)
	lanes = 1
	for lanes < 32 && lanes*2 <= chunks {
		lanes *= 2
	}
	// Fewer lanes an output where the outputs leave enough workgroups.
	for lanes > 4 && (cols+128*mmOuts/lanes-1)/(128*mmOuts/lanes)*((m+rows-1)/rows) >= 96 {
		lanes /= 2
	}
	return lanes, rows
}

// mmOuts is kq_mm's KO, the outputs a lane takes.
const mmOuts = 2

// xsRows is xsShape for m activation rows: a workgroup takes rows of them
// (as many as it can hold sums for, so each weight it reads serves them
// all) and kn outputs a lane, over wgx by wgy workgroups, ys more rows of
// workgroups beyond.
func xsRows(subs, cols, m, ys int) (lanes, kn, rows, wgx, wgy int) {
	lanes = min(subs, 256)
	groups := 256 / lanes
	rows = min(m, 16, lanes)
	wgy = (m + rows - 1) / rows
	kn = 16 / rows
	for kn > 1 && (kn*rows > lanes || (cols+groups*kn-1)/(groups*kn)*wgy*ys < xsMinGroups) {
		kn /= 2
	}
	return lanes, kn, rows, (cols + groups*kn - 1) / (groups * kn), wgy
}

// quantizeRows runs kq_q8x over the m rows of x, each in of the matmul's
// input (silu(g) * u of twice that when glu is 16), into the device's
// int8 activation buffer, and returns its binding for kq_mm.
func (g *Device) quantizeRows(k iqPipe, x *Tensor, in, m int, glu uint32) (wgpuBindGroupEntry, error) {
	size := uint64(m*in/4+m*in/32) * 4
	size = (size + 15) &^ 15
	p := &g.pipes
	if p.q8xSize < size {
		if p.q8x != 0 {
			if g.batchEnc != 0 {
				// Earlier dispatches in this open batch may still reference
				// the old q8x buffer and its cached bind groups, so defer
				// recycling until after the batch submits.
				g.putBuffer(wgpuBufferUsageStorage, p.q8xSize, p.q8x)
			} else {
				g.dropBuffer(p.q8x)
			}
		}
		p.q8x = g.newBuffer(wgpuBufferUsageStorage, size)
		p.q8xSize = size
		if p.q8x == 0 {
			p.q8xSize = 0
			return wgpuBindGroupEntry{}, errors.New("tensai: gpu activation buffer allocation failed")
		}
	}
	params := [16]uint32{uint32(in), 0, 0, 0, 0, 0, 0, 0, uint32(m), glu, 15: uint32(m * in / 4)}
	bufParams, offParams, release := g.paramsBuffer(unsafe.Pointer(&params[0]), 64)
	defer release()
	entries := [3]wgpuBindGroupEntry{
		{binding: 0, buffer: bufParams, offset: offParams, size: 64},
		bind(3, x),
		{binding: 4, buffer: p.q8x, size: size},
	}
	bg := g.cachedBindGroup(k.q8xLay, entries[:])
	runtime.KeepAlive(&entries)
	n := (m*in/32 + 255) / 256
	if err := g.dispatch(k.q8x, bg, uint32(n), 1, 1); err != nil {
		return wgpuBindGroupEntry{}, err
	}
	return wgpuBindGroupEntry{binding: 3, buffer: p.q8x, size: size}, nil
}

// hasMMX reports whether the int8 i-quant kernels decode type t.
func hasMMX(t uint32) bool {
	switch t {
	case quant.IQ1S, quant.IQ1M, quant.IQ2XXS, quant.IQ2XS, quant.IQ2S, quant.IQ3XXS, quant.IQ3S:
		return true
	}
	return false
}

// mmxOuts is iq_mmx's outputs a lane.
const mmxOuts = 2

// runInt8 is run on iq_mmx: the activation rows quantized to int8 once,
// then every pick's sub-blocks dotted four bytes at a time.
func (q *IQExperts) runInt8(k iqPipe, x, ids, w *Tensor, picks, tokens, all int, out *Tensor, ocols, coff int, flags uint32) error {
	g := q.g
	nx := 1
	if flags&(4|8) != 0 {
		nx = all
	} else if flags&64 != 0 {
		nx = tokens
	}
	q8x, err := g.quantizeRows(k, x, q.rows, nx, flags&16)
	if err != nil {
		return err
	}
	T, ys := q.rows/32, all
	if flags&4 != 0 {
		T, ys = T*picks, tokens
	}
	// Few lanes to an output, each taking several sub-blocks, beat many
	// that each take one and then sum through workgroup memory.
	lanes := 1
	for lanes < mmxLanes && lanes*2 <= T {
		lanes *= 2
	}
	per := 256 / lanes * mmxOuts
	wg := (q.cols + per - 1) / per
	params := [16]uint32{
		uint32(q.rows), uint32(q.cols), uint32(q.rows / 256), uint32(q.bwords),
		q.typ, 0, uint32(coff), uint32(ocols),
		uint32(picks), flags &^ 16, uint32(q.estride), uint32(mmxOuts), uint32(picks), uint32(lanes), 0, uint32(nx * q.rows / 4),
	}
	wEntry := bind(7, ids) // stands in when unmixed; flags gate the read
	if w != nil {
		wEntry = bind(7, w)
	}
	for i, sl := range q.slices {
		params[14] = q.code(sl)
		if i > 0 && flags&4 != 0 {
			params[9] |= 2 // a later slice adds to the mixed row
		}
		bufParams, offParams, release := g.paramsBuffer(unsafe.Pointer(&params[0]), 64)
		defer release()
		entries := [7]wgpuBindGroupEntry{
			{binding: 0, buffer: bufParams, offset: offParams, size: 64},
			{binding: 1, buffer: sl.buf, size: sl.bytes},
			{binding: 2, buffer: g.pipes.iqTab, size: iqTabWords * 4},
			q8x,
			bind(4, out),
			bind(6, ids),
			wEntry,
		}
		bg := g.cachedBindGroup(k.mmxLay, entries[:])
		runtime.KeepAlive(&entries)
		if err := g.dispatch(k.mmx, bg, uint32(wg), uint32(ys), 1); err != nil {
			return err
		}
	}
	return nil
}

// mmgRows is iq_mmg's rows a step.
const mmgRows = 4

// mmxLanes and mmgLanes are the most lanes iq_mmx and iq_mmg give an
// output, as measured on an RDNA2 iGPU.
const (
	mmxLanes = 8
	mmgLanes = 4
)

// MatMulGrouped runs the experts over picks grouped by expert, as
// groups (u32 bits in an f32 tensor) lays them out: the group count,
// then at 1 + 18g group g's expert, its pick count (at most 16) and its
// picks. Pick p reads row p/perRow of x -- of silu(g) * u of x's rows,
// each twice the experts' input, when glu -- and writes row p of out
// (rows ocols wide, from column coff). x has xrows rows; at most
// maxGroups groups are run. single says no group has more than one pick,
// which a lighter kernel serves.
func (q *IQExperts) MatMulGrouped(x, groups *Tensor, maxGroups, perRow, xrows int, glu, single bool, out *Tensor, ocols, coff int) error {
	if q.freed || x.freed || groups.freed || out.freed {
		return errors.New("tensai: gpu tensor already freed")
	}
	if maxGroups <= 0 || maxGroups > 65535 || perRow <= 0 || groups.Size() < 1+18*maxGroups {
		return fmt.Errorf("tensai: gpu grouped expert matmul of %d groups", maxGroups)
	}
	in := q.rows
	if glu {
		in *= 2
	}
	if x.Size() < xrows*in {
		return fmt.Errorf("tensai: gpu grouped expert matmul input of %d elements, want %d", x.Size(), xrows*in)
	}
	g := q.g
	g.mu.Lock()
	defer g.mu.Unlock()
	wgpuMu.Lock()
	defer wgpuMu.Unlock()
	if g.closed {
		return errors.New("tensai: gpu is closed")
	}
	uncapturedCB = ""
	k := g.pipes.iqPipes[q.typ]
	if k.mmg[0] == 0 {
		return fmt.Errorf("tensai: gpu grouped expert matmul of type %d", q.typ)
	}
	var glf uint32
	if glu {
		glf = 16
	}
	q8x, err := g.quantizeRows(k, x, q.rows, xrows, glf)
	if err != nil {
		return err
	}
	T := q.rows / 32
	lanes := 1
	for lanes < mmgLanes && lanes*2 <= T {
		lanes *= 2
	}
	per := 256 / lanes * mmxOuts
	wg := (q.cols + per - 1) / per
	params := [16]uint32{
		uint32(q.rows), uint32(q.cols), uint32(q.rows / 256), uint32(q.bwords),
		q.typ, 0, uint32(coff), uint32(ocols),
		0, 0, uint32(q.estride), uint32(mmxOuts), uint32(perRow), uint32(lanes), 0, uint32(xrows * q.rows / 4),
	}
	v := 1
	if single {
		v = 0
	}
	// Each slice runs the groups of its own experts.
	for _, sl := range q.slices {
		params[14] = q.code(sl)
		bufParams, offParams, release := g.paramsBuffer(unsafe.Pointer(&params[0]), 64)
		defer release()
		entries := [6]wgpuBindGroupEntry{
			{binding: 0, buffer: bufParams, offset: offParams, size: 64},
			{binding: 1, buffer: sl.buf, size: sl.bytes},
			{binding: 2, buffer: g.pipes.iqTab, size: iqTabWords * 4},
			q8x,
			bind(4, out),
			bind(6, groups),
		}
		bg := g.cachedBindGroup(k.mmgLay[v], entries[:])
		runtime.KeepAlive(&entries)
		if err := g.dispatch(k.mmg[v], bg, uint32(wg), uint32(maxGroups), 1); err != nil {
			return err
		}
	}
	return nil
}
