package llm

// Qwen4 on the device, the whole token: the hyper-connection streams,
// the delta-rule state and the attention caches stay resident, every
// weight is uploaded as the gguf stores it (i-quant and K-quant blocks
// decoded in the matvec), the router picks the experts on the device,
// and a token is a few submissions with the logits the one readback.
// What the built-in operations do not cover -- the mixers, the delta
// rule, the routing, the n-gram embedding -- is the WGSL below.

import (
	"errors"
	"fmt"
	"io"
	"math"

	tensai "github.com/mattn/tensai"
	"github.com/mattn/tensai/encoding/gguf"
	"github.com/mattn/tensai/gpu"
	"github.com/mattn/tensai/quant"
)

const x4WGSL = `
struct Pm {
    p0: u32, p1: u32, p2: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32,
    p8: u32, p9: u32, p10: u32, p11: u32, p12: u32, p13: u32, p14: u32, p15: u32,
}
@group(0) @binding(0) var<uniform> P: Pm;
@group(0) @binding(1) var<storage, read_write> b1: array<f32>;
@group(0) @binding(2) var<storage, read_write> b2: array<f32>;
@group(0) @binding(3) var<storage, read_write> b3: array<f32>;
@group(0) @binding(4) var<storage, read_write> b4: array<f32>;
@group(0) @binding(5) var<storage, read_write> b5: array<f32>;
@group(0) @binding(6) var<storage, read_write> b6: array<f32>;
@group(0) @binding(7) var<storage, read_write> b7: array<f32>;

var<workgroup> red: array<f32, 256>;
var<workgroup> redi: array<u32, 256>;
var<workgroup> gids: array<u32, 256>;
var<workgroup> hbuf: array<f32, 256>;
var<workgroup> qs: array<f32, 128>;
var<workgroup> dqa: array<f32, 1024>;
var<workgroup> dka: array<f32, 1024>;
var<workgroup> dred: array<f32, 256>;
var<workgroup> dnorm: array<f32, 16>;
var<workgroup> ks: array<f32, 128>;

fn sig(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn wsum256(t: u32, v: f32) -> f32 {
    red[t] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (t < s) {
            red[t] = red[t] + red[t + s];
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

// wargmax reduces each thread's (v, id) to the largest v, the smallest id
// among equals: it returns the id, the value in best.
fn wargmax(t: u32, v: f32, id: u32, best: ptr<function, f32>) -> u32 {
    red[t] = v;
    redi[t] = id;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (t < s) {
            let ov = red[t + s];
            let oi = redi[t + s];
            if (ov > red[t] || (ov == red[t] && oi < redi[t])) {
                red[t] = ov;
                redi[t] = oi;
            }
        }
        workgroupBarrier();
    }
    *best = red[0];
    let r = redi[0];
    workgroupBarrier();
    return r;
}

// Each row's argmax, a workgroup a row: b2[row] = the index of the
// largest of b1's row of p0, as a float.
@compute @workgroup_size(256)
fn argmax(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let t = li.x;
    let n = P.p0;
    let rb = wg.x * n;
    var bv = -3.4e38;
    var bi = 0xffffffffu;
    for (var i = t; i < n; i += 256u) {
        let v = b1[rb + i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    var best = 0.0;
    let w = wargmax(t, bv, bi, &best);
    if (t == 0u) {
        b2[wg.x] = f32(w);
    }
}

fn wmax256(t: u32, v: f32) -> f32 {
    red[t] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (t < s) {
            red[t] = max(red[t], red[t + s]);
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn wsum128(t: u32, v: f32) -> f32 {
    red[t] = v;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (t < s) {
            red[t] = red[t] + red[t + s];
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

// b1 = streams, b2 = e: every stream of a row starts as its embedding.
// p0 = width, p1 = streams, row gid.y.
@compute @workgroup_size(256)
fn replicate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let r = gid.y;
    if (i < P.p0 * P.p1) {
        b1[r * P.p0 * P.p1 + i] = b2[r * P.p0 + i % P.p0];
    }
}

// b1 = buffer: zeroes p0 elements.
@compute @workgroup_size(256)
fn zero(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * 65535u * 256u + gid.x;
    if (i < P.p0) {
        b1[i] = 0.0;
    }
}

// One workgroup per stream of every row: b3 = rmsnorm(b1) * b2, p0 =
// width, p1 = eps, p2 = streams.
@compute @workgroup_size(256)
fn hc_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let hs = P.p0;
    let base = wg.x * hs;
    let nb = (wg.x % P.p2) * hs;
    let t = li.x;
    var ss = 0.0;
    for (var i = t; i < hs; i += 256u) {
        let v = b1[base + i];
        ss += v * v;
    }
    let inv = inverseSqrt(wsum256(t, ss) / f32(hs) + bitcast<f32>(P.p1));
    for (var i = t; i < hs; i += 256u) {
        b3[base + i] = b1[base + i] * inv * b2[nb + i];
    }
}

// b1 = the down projection, rows p3 wide, scaled by p2: silu of a row's
// first p0 into b2, the p1 inject logits after them into b3. Row gid.y.
@compute @workgroup_size(256)
fn hc_lo(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let r = gid.y;
    let inv = bitcast<f32>(P.p2);
    if (i < P.p0) {
        let v = b1[r * P.p3 + i] * inv;
        b2[r * P.p0 + i] = v * sig(v);
    }
    if (i < P.p1) {
        b3[r * P.p1 + i] = b1[r * P.p3 + P.p0 + i] * inv;
    }
}

// b3 = p2 * sum over the p1 streams of b1 * sigmoid(b2), p0 wide, row
// gid.y.
@compute @workgroup_size(256)
fn hc_cur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let hs = P.p0;
    if (i >= hs) {
        return;
    }
    let rb = gid.y * hs * P.p1;
    var acc = 0.0;
    for (var s = 0u; s < P.p1; s++) {
        acc += b1[rb + s * hs + i] * sig(b2[rb + s * hs + i]);
    }
    b3[gid.y * hs + i] = acc * bitcast<f32>(P.p2);
}

// The causal depthwise convolution over p0 channels with p1 taps, then
// silu, for p2 tokens in order: b1 = the tokens' projections (rows p3
// wide, the conv's input their first p0), b2 = filters, b3 = the window
// of the p1-1 tokens before the pass, oldest first, b4 = out, p0 a row,
// b5 = the pass's inputs, kept for a later commit. The window the pass
// reads is b3 then b5's rows; p4 of them are committed at the end.
@compute @workgroup_size(256)
fn delta_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let cd = P.p0;
    let kw = P.p1;
    if (c >= cd) {
        return;
    }
    let wr = kw - 1u;
    for (var r = 0u; r < P.p2; r++) {
        let x = b1[r * P.p3 + c];
        var acc = x * b2[c * kw + wr];
        for (var t = 0u; t < wr; t++) {
            let v = r + t; // in b3 ++ b5
            var h = 0.0;
            if (v < wr) {
                h = b3[v * cd + c];
            } else {
                h = b5[(v - wr) * cd + c];
            }
            acc += h * b2[c * kw + t];
        }
        b5[r * cd + c] = x;
        b4[r * cd + c] = acc * sig(acc);
    }
    win_shift(c, cd, wr, P.p4, 0u, 0u);
}

// win_shift commits n of b5's rows to the window b3 of wr rows, cd wide;
// wo and io are where the window and the rows start.
fn win_shift(c: u32, cd: u32, wr: u32, n: u32, wo: u32, io: u32) {
    if (n == 0u) {
        return;
    }
    for (var t = 0u; t < wr; t++) {
        let v = n + t;
        if (v < wr) {
            b3[wo + t * cd + c] = b3[wo + v * cd + c];
        } else {
            b3[wo + t * cd + c] = b5[io + (v - wr) * cd + c];
        }
    }
}

// Commits p2 rows of a verified pass's conv inputs b5 to the window b3:
// p0 channels, p1 taps; layer gid.y of buffers holding several, the
// windows p3 apart and the inputs p4.
@compute @workgroup_size(256)
fn delta_wcommit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c < P.p0) {
        win_shift(c, P.p0, P.p1 - 1u, P.p2, gid.y * P.p3, gid.y * P.p4);
    }
}

// The gated delta rule, a value head's 32 columns per workgroup: eight
// row groups of 32 threads, each thread holding 16 rows of its column
// of the state in registers, so the state is read once and written once.
// p0 = key width, p1 = value width (both 128), p2 = key heads, p3 =
// value heads, p4 = tiled, p5 = tokens, taken in order with the state
// in registers between them, p6 = the conv's width (a token's row of
// b1), p7 = 1 to leave the state as it was (a pass to verify), 2 to
// write no output (a commit). b1 = the convolved q|k|v, b2 = a|b, b3 =
// A_log|dt_bias|norm, b4 = state, b5 = out, before its norm.
@compute @workgroup_size(256)
fn delta_head(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let hi = wg.x;
    let t = li.x;
    let jj = t % 32u;
    let r = t / 32u;
    let kd = P.p0;
    let vd = P.p1;
    let kH = P.p2;
    let H = P.p3;
    let j = wg.y * 32u + jj;
    var kh = hi / (H / kH);
    if (P.p4 != 0u) {
        kh = hi % kH;
    }
    let keyDim = kd * kH;
    let base = hi * kd * vd + j;
    // Layer wg.z of buffers holding several, p8..p11 apart (a commit
    // runs every delta layer in one dispatch).
    let ob1 = wg.z * P.p8;
    let ob2 = wg.z * P.p9;
    let ob3 = wg.z * P.p10;
    // The thread's 16 rows in four vectors, so they stay in registers.
    let sb = wg.z * P.p11 + base + r * 16u * vd;
    var s0 = vec4<f32>(b4[sb], b4[sb + vd], b4[sb + 2u * vd], b4[sb + 3u * vd]);
    var s1 = vec4<f32>(b4[sb + 4u * vd], b4[sb + 5u * vd], b4[sb + 6u * vd], b4[sb + 7u * vd]);
    var s2 = vec4<f32>(b4[sb + 8u * vd], b4[sb + 9u * vd], b4[sb + 10u * vd], b4[sb + 11u * vd]);
    var s3 = vec4<f32>(b4[sb + 12u * vd], b4[sb + 13u * vd], b4[sb + 14u * vd], b4[sb + 15u * vd]);
    let A = exp(b3[ob3 + hi]);
    let n = P.p5;
    // Eight tokens at a time: their q and k, normalized, up front (none
    // depends on the state), then the recurrence, two barriers a token.
    for (var c0 = 0u; c0 < n; c0 += 8u) {
        let cn = min(8u, n - c0);
        {
            // Thread t takes token c0 + t / 32's elements l, l + 32, ...
            let tt = t / 32u;
            let l = t % 32u;
            var sq = 0.0;
            var sk = 0.0;
            if (tt < cn) {
                let xb = ob1 + (c0 + tt) * P.p6;
                for (var i = l; i < kd; i += 32u) {
                    let qv = b1[xb + kh * kd + i];
                    let kv = b1[xb + keyDim + kh * kd + i];
                    dqa[tt * kd + i] = qv;
                    dka[tt * kd + i] = kv;
                    sq += qv * qv;
                    sk += kv * kv;
                }
            }
            red[t] = sq;
            dred[t] = sk;
            workgroupBarrier();
            if (t < cn) {
                var a = 0.0;
                var b = 0.0;
                for (var u = 0u; u < 32u; u++) {
                    a += red[t * 32u + u];
                    b += dred[t * 32u + u];
                }
                dnorm[t] = inverseSqrt(a + 1e-6) * inverseSqrt(f32(kd));
                dnorm[8u + t] = inverseSqrt(b + 1e-6);
            }
            workgroupBarrier();
            if (tt < cn) {
                for (var i = l; i < kd; i += 32u) {
                    dqa[tt * kd + i] *= dnorm[tt];
                    dka[tt * kd + i] *= dnorm[8u + tt];
                }
            }
            workgroupBarrier();
        }
        // red and dred alternate: a token's second reduction is read
        // before the next token's first barrier, its first before its own
        // second.
        for (var tt = 0u; tt < cn; tt++) {
            let tk = c0 + tt;
            let xb = ob1 + tk * P.p6;
            let kb = tt * kd;
            let beta = sig(b2[ob2 + tk * 2u * H + H + hi]);
            let x = b2[ob2 + tk * 2u * H + hi] + b3[ob3 + H + hi];
            var sp = x;
            if (x <= 20.0) {
                sp = log(1.0 + exp(x));
            }
            let decay = exp(-A * sp);
            let o = kb + r * 16u;
            let k0 = vec4<f32>(dka[o], dka[o + 1u], dka[o + 2u], dka[o + 3u]);
            let k1 = vec4<f32>(dka[o + 4u], dka[o + 5u], dka[o + 6u], dka[o + 7u]);
            let k2 = vec4<f32>(dka[o + 8u], dka[o + 9u], dka[o + 10u], dka[o + 11u]);
            let k3 = vec4<f32>(dka[o + 12u], dka[o + 13u], dka[o + 14u], dka[o + 15u]);
            let mp = dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3);
            red[t] = mp;
            workgroupBarrier();
            var mem = 0.0;
            for (var g = 0u; g < 8u; g++) {
                mem += red[g * 32u + jj];
            }
            let delta = (b1[xb + 2u * keyDim + hi * vd + j] - mem * decay) * beta;
            s0 = s0 * decay + k0 * delta;
            s1 = s1 * decay + k1 * delta;
            s2 = s2 * decay + k2 * delta;
            s3 = s3 * decay + k3 * delta;
            let q0 = vec4<f32>(dqa[o], dqa[o + 1u], dqa[o + 2u], dqa[o + 3u]);
            let q1 = vec4<f32>(dqa[o + 4u], dqa[o + 5u], dqa[o + 6u], dqa[o + 7u]);
            let q2 = vec4<f32>(dqa[o + 8u], dqa[o + 9u], dqa[o + 10u], dqa[o + 11u]);
            let q3 = vec4<f32>(dqa[o + 12u], dqa[o + 13u], dqa[o + 14u], dqa[o + 15u]);
            let op = dot(q0, s0) + dot(q1, s1) + dot(q2, s2) + dot(q3, s3);
            dred[t] = op;
            workgroupBarrier();
            if (r == 0u && P.p7 != 2u) {
                var o = 0.0;
                for (var g = 0u; g < 8u; g++) {
                    o += dred[g * 32u + jj];
                }
                b5[tk * H * vd + hi * vd + j] = o;
            }
        }
        // The next chunk's staging overwrites dred.
        workgroupBarrier();
    }
    if (P.p7 != 1u) {
        for (var i = 0u; i < 4u; i++) {
            b4[sb + i * vd] = s0[i];
            b4[sb + (4u + i) * vd] = s1[i];
            b4[sb + (8u + i) * vd] = s2[i];
            b4[sb + (12u + i) * vd] = s3[i];
        }
    }
}

// The delta rule's gated norm, a head per workgroup: b1 = the heads'
// outputs, normalized in place and gated by sigmoid(z); b2 = the
// projection, rows p3 wide, z from p2 on; b3 = A_log|dt_bias|norm. p0 =
// value width (128), p1 = value heads; row wg.y.
@compute @workgroup_size(128)
fn delta_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let hi = wg.x;
    let j = li.x;
    let vd = P.p0;
    let at = wg.y * P.p1 * vd + hi * vd + j;
    let o = b1[at];
    let inv = inverseSqrt(wsum128(j, o * o) / f32(vd) + 1e-6);
    b1[at] = b3[2u * P.p1 + j] * o * inv * sig(b2[wg.y * P.p3 + P.p2 + hi * vd + j]);
}

// A float32 matvec against a weight stored output-major, four outputs a
// workgroup, 64 lanes to an output, eight rows at a time with their sums
// in registers: b3[r*p1 + j] = b1[r*p0 :] . b2[j*p0 : (j+1)*p0], p1 the
// outputs, p2 the rows.
var<workgroup> mvr: array<f32, 2048>;

@compute @workgroup_size(256)
fn mv_f32(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let t = li.x;
    let k = P.p0;
    let ol = t / 64u;
    let l = t % 64u;
    let o = min(wg.x * 4u + ol, P.p1 - 1u);
    let base = o * k;
    for (var r0 = 0u; r0 < P.p2; r0 += 8u) {
        var a0 = vec4<f32>(0.0);
        var a1 = vec4<f32>(0.0);
        let nr = P.p2 - r0;
        for (var i = l; i < k; i += 64u) {
            let w = b2[base + i];
            let x = (r0 * k) + i;
            a0 += w * vec4<f32>(b1[x], b1[x + min(1u, nr - 1u) * k], b1[x + min(2u, nr - 1u) * k], b1[x + min(3u, nr - 1u) * k]);
            a1 += w * vec4<f32>(b1[x + min(4u, nr - 1u) * k], b1[x + min(5u, nr - 1u) * k], b1[x + min(6u, nr - 1u) * k], b1[x + min(7u, nr - 1u) * k]);
        }
        for (var q = 0u; q < 4u; q++) {
            mvr[t * 8u + q] = a0[q];
            mvr[t * 8u + 4u + q] = a1[q];
        }
        workgroupBarrier();
        // 32 sums (output s / 8, row s % 8) of 64 lanes: eight threads a
        // sum take eight lanes each, then one adds their eight.
        let s = t / 8u;
        let p = t % 8u;
        var v = 0.0;
        for (var u = 0u; u < 8u; u++) {
            v += mvr[((s / 8u) * 64u + p * 8u + u) * 8u + s % 8u];
        }
        workgroupBarrier();
        mvr[t] = v;
        workgroupBarrier();
        if (t < 32u) {
            var sum = 0.0;
            for (var u = 0u; u < 8u; u++) {
                sum += mvr[t * 8u + u];
            }
            let oo = wg.x * 4u + t / 8u;
            let rr = r0 + t % 8u;
            if (oo < P.p1 && rr < P.p2) {
                b3[rr * P.p1 + oo] = sum;
            }
        }
        workgroupBarrier();
    }
}
// Gated attention's prologue, one workgroup per query head then per kv
// head, a thread per head dimension: the per-head norm, the partial
// NEOX rotation, the gate split out of the query row and k, v appended to
// the caches. p0 = heads, p1 = kv heads, p2 = head width (256), p3 =
// rotated width, p4 = the first row's position, p5 = eps, p6 = kv width,
// p7 = b1's row width; row wg.y at position p4 + wg.y. b1 = q|gate
// interleaved per head, then k, then v; b2 = q norm|k norm; b3 = cos,
// sin pairs, p3 a row; b4 = q out; b5 = gate out; b6, b7 = k and v
// caches.
@compute @workgroup_size(256)
fn attn_prep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let h = wg.x;
    let t = li.x;
    let hd = P.p2;
    let H = P.p0;
    let qw = 2u * H * hd;
    let rw = wg.y;
    let xb = rw * P.p7;
    let cb = rw * P.p3;
    let ob = rw * H * hd;
    var x = 0.0;
    var nw = 0.0;
    if (h < H) {
        x = b1[xb + 2u * h * hd + t];
        b5[ob + h * hd + t] = b1[xb + (2u * h + 1u) * hd + t];
        nw = b2[t];
    } else {
        x = b1[xb + qw + (h - H) * hd + t];
        nw = b2[hd + t];
    }
    let ss = wsum256(t, x * x);
    let y = x * inverseSqrt(ss / f32(hd) + bitcast<f32>(P.p5)) * nw;
    hbuf[t] = y;
    workgroupBarrier();
    let hr = P.p3 / 2u;
    var r = y;
    if (t < hr) {
        r = y * b3[cb + 2u * t] - hbuf[t + hr] * b3[cb + 2u * t + 1u];
    } else if (t < P.p3) {
        let i = t - hr;
        r = y * b3[cb + 2u * i] + hbuf[i] * b3[cb + 2u * i + 1u];
    }
    if (h < H) {
        b4[ob + h * hd + t] = r;
    } else {
        let kh = h - H;
        let o = (P.p4 + rw) * P.p6 + kh * hd + t;
        b6[o] = r;
        b7[o] = b1[xb + qw + P.p6 + kh * hd + t];
    }
}

// Attention over the cache, flash-decoding style, part one: a workgroup
// per (head, chunk of 64 positions, eight query rows) takes the chunk's
// scores, their max and exp-sum and the exp-weighted sum of its values,
// each key and value read once for the rows. p0 = heads, p1 = kv heads,
// p2 = positions cached, p3 = kv width, p4 = the logit scale, p5 = query
// rows (the last p5 positions, each seeing up to its own). b1 = q, b2, b3
// = k and v caches, b4 = the parts, 258 floats each: the sum, the max,
// the exp-sum.
var<workgroup> aq: array<f32, 2048>;
var<workgroup> asr: array<f32, 2048>;
var<workgroup> asc: array<f32, 512>;
var<workgroup> aml: array<f32, 16>;

@compute @workgroup_size(256)
fn attn_part(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let h = wg.x;
    let ch = wg.y;
    let r0 = wg.z * 8u;
    let t = li.x;
    let hd = 256u;
    let H = P.p0;
    let R = P.p5;
    let kvh = h / (H / P.p1);
    let nch = (P.p2 + 63u) / 64u;
    let sc = bitcast<f32>(P.p4);
    for (var r = 0u; r < 8u; r++) {
        var v = 0.0;
        if (r0 + r < R) {
            v = b1[((r0 + r) * H + h) * hd + t] * sc;
        }
        aq[r * 256u + t] = v;
    }
    workgroupBarrier();
    let p0 = ch * 64u;
    let p = p0 + t / 4u;
    let qd = (t % 4u) * 64u;
    var s: array<f32, 8>;
    for (var r = 0u; r < 8u; r++) {
        s[r] = 0.0;
    }
    if (p < P.p2) {
        let kb = p * P.p3 + kvh * hd + qd;
        for (var i = 0u; i < 64u; i++) {
            let k = b2[kb + i];
            for (var r = 0u; r < 8u; r++) {
                s[r] += aq[r * 256u + qd + i] * k;
            }
        }
    }
    for (var r = 0u; r < 8u; r++) {
        asr[r * 256u + t] = s[r];
    }
    workgroupBarrier();
    // 512 scores, two a thread: row e / 64, position e % 64.
    for (var e = t; e < 512u; e += 256u) {
        let r = e / 64u;
        let i = e % 64u;
        var v = -3.0e38;
        let n = P.p2 - (R - 1u - min(r0 + r, R - 1u));
        if (r0 + r < R && p0 + i < n) {
            v = asr[r * 256u + 4u * i] + asr[r * 256u + 4u * i + 1u] + asr[r * 256u + 4u * i + 2u] + asr[r * 256u + 4u * i + 3u];
        }
        asc[e] = v;
    }
    workgroupBarrier();
    if (t < 8u) {
        var m = -3.0e38;
        for (var i = 0u; i < 64u; i++) {
            m = max(m, asc[t * 64u + i]);
        }
        aml[t] = m;
    }
    workgroupBarrier();
    for (var e = t; e < 512u; e += 256u) {
        let v = asc[e];
        var x = 0.0;
        if (v > -1.0e38) {
            x = exp(v - aml[e / 64u]);
        }
        asc[e] = x;
    }
    workgroupBarrier();
    var acc: array<f32, 8>;
    for (var r = 0u; r < 8u; r++) {
        acc[r] = 0.0;
    }
    let vb = kvh * hd + t;
    let pn = min(64u, P.p2 - p0);
    for (var i = 0u; i < pn; i++) {
        let v = b3[(p0 + i) * P.p3 + vb];
        for (var r = 0u; r < 8u; r++) {
            acc[r] += asc[r * 64u + i] * v;
        }
    }
    for (var r = 0u; r < 8u; r++) {
        if (r0 + r < R) {
            let o = (((r0 + r) * H + h) * nch + ch) * 258u;
            b4[o + t] = acc[r];
            if (t == 0u) {
                var l = 0.0;
                for (var i = 0u; i < 64u; i++) {
                    l += asc[r * 64u + i];
                }
                b4[o + 256u] = aml[r];
                b4[o + 257u] = l;
            }
        }
    }
}
// Part two, a workgroup per (head, query row): the chunks merged, then
// the output gate. p0 = heads, p1 = positions cached (for the chunk
// count). b1 = parts, b2 = gate, b3 = out.
@compute @workgroup_size(256)
fn attn_merge(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let h = wg.x;
    let r = wg.y;
    let t = li.x;
    let H = P.p0;
    let nch = (P.p1 + 63u) / 64u;
    let base = (r * H + h) * nch * 258u;
    var m = -3.0e38;
    for (var c = 0u; c < nch; c++) {
        let l = b1[base + c * 258u + 257u];
        if (l > 0.0) {
            m = max(m, b1[base + c * 258u + 256u]);
        }
    }
    var acc = 0.0;
    var l = 0.0;
    for (var c = 0u; c < nch; c++) {
        let lc = b1[base + c * 258u + 257u];
        if (lc > 0.0) {
            let f = exp(b1[base + c * 258u + 256u] - m);
            acc += f * b1[base + c * 258u + t];
            l += f * lc;
        }
    }
    let i = (r * H + h) * 256u + t;
    b3[i] = acc / l * sig(b2[i]);
}

// The router, a workgroup a row: softmax over the p0 (at most 256)
// expert logits in b1, the top p1 picked, renormalized over the picks
// when p2. The expert ids go to b2 as u32 bits, their weights to b3.
@compute @workgroup_size(256)
fn moe_route(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let t = li.x;
    let n = P.p0;
    let rw = wg.x;
    var l = -3.0e38;
    if (t < n) {
        l = b1[rw * n + t];
    }
    let mx = wmax256(t, l);
    var e = 0.0;
    if (t < n) {
        e = exp(l - mx);
    }
    let sum = wsum256(t, e);
    var p = e / sum;
    if (t >= n) {
        p = -1.0;
    }
    var picked = 0.0;
    var myw = 0.0;
    var myi = 0u;
    for (var k = 0u; k < P.p1; k++) {
        red[t] = p;
        redi[t] = t;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (t < s) {
                let a = red[t + s];
                if (a > red[t] || (a == red[t] && redi[t + s] < redi[t])) {
                    red[t] = a;
                    redi[t] = redi[t + s];
                }
            }
            workgroupBarrier();
        }
        let best = redi[0];
        let bw = red[0];
        workgroupBarrier();
        picked += bw;
        if (t == k) {
            myw = bw;
            myi = best;
        }
        if (t == best) {
            p = -1.0;
        }
    }
    if (t < P.p1) {
        var w = myw;
        if (P.p2 != 0u) {
            w = myw / picked;
        }
        b2[rw * P.p1 + t] = bitcast<f32>(myi);
        b3[rw * P.p1 + t] = w;
    }
}

// The routed experts' picks grouped by expert, in one workgroup: b1 =
// the p0 picks' expert ids (u32 bits); b2 = the group count, then at 1 +
// 18g group g's expert, its pick count and its picks, in pick order.
@compute @workgroup_size(256)
fn moe_group(@builtin(local_invocation_id) li: vec3<u32>) {
    let t = li.x;
    let n = P.p0;
    // The ids in workgroup memory, for the scans below.
    var e = 0xffffffffu;
    if (t < n) {
        e = bitcast<u32>(b1[t]);
    }
    gids[t] = e;
    workgroupBarrier();
    var lead = false;
    if (t < n) {
        lead = true;
        for (var u = 0u; u < t; u++) {
            if (gids[u] == e) {
                lead = false;
                break;
            }
        }
    }
    redi[t] = select(0u, 1u, lead);
    workgroupBarrier();
    if (lead) {
        var gi = 0u;
        for (var u = 0u; u < t; u++) {
            gi += redi[u];
        }
        let gb = 1u + gi * 18u;
        b2[gb] = bitcast<f32>(e);
        var c = 0u;
        for (var u = t; u < n; u++) {
            if (gids[u] == e) {
                b2[gb + 2u + c] = bitcast<f32>(u);
                c++;
            }
        }
        b2[gb + 1u] = bitcast<f32>(c);
    }
    if (t == 0u) {
        var tot = 0u;
        for (var u = 0u; u < n; u++) {
            tot += redi[u];
        }
        b2[0] = bitcast<f32>(tot);
    }
}

// The shared expert's gate, its add to the routed experts' weighted sum
// and the combine into the streams, a workgroup per stream of every row:
// b5[row stream] += 2 sigmoid(b6[row stream]) * (sum over the row's p2
// picks of b7[pick] * b4[pick] + sigmoid(b1 . b2) * b3) of the row, p0
// wide, p1 streams.
@compute @workgroup_size(256)
fn moe_final(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let t = li.x;
    let hs = P.p0;
    let row = wg.x / P.p1;
    let rb = row * hs;
    var d = 0.0;
    for (var i = t; i < hs; i += 256u) {
        d += b1[rb + i] * b2[i];
    }
    let g = sig(wsum256(t, d));
    let c = 2.0 * sig(b6[wg.x]);
    let base = wg.x * hs;
    let k = P.p2;
    for (var i = t; i < hs; i += 256u) {
        var m = 0.0;
        for (var j = 0u; j < k; j++) {
            m += b7[row * k + j] * b4[(row * k + j) * hs + i];
        }
        b5[base + i] += c * (m + g * b3[rb + i]);
    }
}

// The n-gram embedding, one workgroup per stream, p6 tokens in order: p0
// = hidden, p1 = streams, p2 = eps, p3 = conv taps, p4 = history rows, p5
// = n-gram size, p7 = the rows to commit to the history at the end. b1 =
// key (every stream, a row a token), b2 = value, b3 = streams, b4 = key
// norm|query norm|conv norm, b5 = conv filters, b6 = history before the
// pass, b7 = the pass's rows; the history a token reads is b6 then b7.
@compute @workgroup_size(256)
fn ple(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let t = li.x;
    let hs = P.p0;
    let W = hs * P.p1;
    let base = wg.x * hs;
    let eps = bitcast<f32>(P.p2);
    let kw = P.p3;
    let rows = P.p4;
    for (var tk = 0u; tk < P.p6; tk++) {
        let kb = tk * W + base;
        let vb = tk * hs;
        var sk = 0.0;
        var sq = 0.0;
        var sv = 0.0;
        for (var i = t; i < hs; i += 256u) {
            let k = b1[kb + i];
            let r = b3[kb + i];
            let v = b2[vb + i];
            sk += k * k;
            sq += r * r;
            sv += v * v;
        }
        let ik = inverseSqrt(wsum256(t, sk) / f32(hs) + eps);
        let iq = inverseSqrt(wsum256(t, sq) / f32(hs) + eps);
        let tv = wsum256(t, sv);
        var d = 0.0;
        for (var i = t; i < hs; i += 256u) {
            d += (b1[kb + i] * ik * b4[base + i]) * (b3[kb + i] * iq * b4[W + base + i]);
        }
        let dot = wsum256(t, d) * inverseSqrt(f32(hs));
        var mag = sqrt(max(abs(dot), 1e-6));
        if (dot < 0.0) {
            mag = -mag;
        }
        let g = sig(mag);
        let ig = inverseSqrt(g * g * tv / f32(hs) + eps);
        for (var i = t; i < hs; i += 256u) {
            let c = base + i;
            let gated = b2[vb + i] * g;
            let nrm = gated * ig * b4[2u * W + c];
            var acc = b5[c * kw + kw - 1u] * nrm;
            for (var k = 0u; k + 1u < kw; k++) {
                let back = (kw - 1u - k) * P.p5;
                let v = tk + rows - back; // in b6 ++ b7
                var h = 0.0;
                if (v < rows) {
                    h = b6[v * W + c];
                } else {
                    h = b7[(v - rows) * W + c];
                }
                acc += b5[c * kw + k] * h;
            }
            b7[tk * W + c] = nrm;
            b3[tk * W + c] += gated + acc * sig(acc);
        }
    }
    workgroupBarrier();
    for (var i = t; i < hs; i += 256u) {
        hist_shift(base + i, W, rows, P.p7);
    }
}

// hist_shift commits n of the pass's rows b7 to the history b6 of rows
// rows, W wide, at column c.
fn hist_shift(c: u32, W: u32, rows: u32, n: u32) {
    if (n == 0u) {
        return;
    }
    for (var r = 0u; r < rows; r++) {
        let v = n + r;
        if (v < rows) {
            b6[r * W + c] = b6[v * W + c];
        } else {
            b6[r * W + c] = b7[(v - rows) * W + c];
        }
    }
}

// Commits p2 of a verified pass's n-gram rows b7 to the history b6: p0 =
// width (every stream), p1 = history rows.
@compute @workgroup_size(256)
fn ple_commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < P.p0) {
        hist_shift(gid.x, P.p0, P.p1, P.p2);
    }
}

// Copies the B rows of b1 (p0 wide) into slot p2 of b2's rows of p1.
@compute @workgroup_size(256)
fn tap(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < P.p0) {
        b2[gid.y * P.p1 + P.p2 * P.p0 + gid.x] = b1[gid.y * P.p0 + gid.x];
    }
}`

// x4Kernels is the compiled module, by entry point.
type x4Kernels struct {
	replicate, zero, hcNorm, hcLo, hcCur *gpu.Kernel
	deltaConv, deltaHead, attnPrep       *gpu.Kernel
	moeRoute, moeFinal, ple, deltaNorm   *gpu.Kernel
	mvF32, attnPart, attnMerge           *gpu.Kernel
	deltaWCommit, pleCommit, tap         *gpu.Kernel
	moeGroup, argmax                     *gpu.Kernel
}

type x4GPUMixer struct {
	norm     *gpu.Tensor
	down, up *gpu.IQMatrix // as the gguf stores them
	inject   int           // the inject logits after the low-rank rows, 0 or hc
}

type x4GPULayer struct {
	attn, ffn x4GPUMixer
	// A delta layer: the q|k|v|z projection, a|b in float32, the conv
	// filters, A_log|dt_bias|norm, the output projection, and the state
	// the layer carries -- the conv window and the per-head matrix.
	qz     *gpu.IQMatrix
	ab     *gpu.Tensor
	conv   *gpu.Tensor
	consts *gpu.Tensor
	out    *gpu.IQMatrix
	window *gpu.Tensor
	state  *gpu.Tensor
	// A pass's conv inputs, convolved q|k|v and a|b, a row a token, kept
	// so that a verified pass can commit its accepted rows.
	vin, vq, vab *gpu.Tensor
	// An attention layer: q|gate, k, v in one matrix, the output
	// projection, q norm|k norm, and the caches.
	qkv, o *gpu.IQMatrix
	norms  *gpu.Tensor
	kc, vc *gpu.Tensor
	// The MoE: the router in float32, the expert banks, the shared
	// expert's gate|up and down, and its gate vector.
	router       *gpu.Tensor
	gu, down     *gpu.IQExperts
	shGU, shDown *gpu.IQMatrix
	shGate       *gpu.Tensor
}

// x4MaxRows is how many tokens one pass of the model takes at most: a
// prompt goes through in runs of this many, each weight read once a run.
const x4MaxRows = 16

// x4DeltaPool holds every delta layer's state and pass rows in shared
// buffers, a layer's views a stride apart, so that a commit runs all the
// layers in one dispatch each instead of one a layer.
type x4DeltaPool struct {
	d                                   *deltaWeights // the first layer's shape, which all share
	n                                   int
	window, state, vin, vq, vab, consts *gpu.Tensor
	winS, stS, inS, qS, abS, csS        int
}

type gpuX4 struct {
	dpool  x4DeltaPool
	m      *qwen
	g      *gpu.Device
	k      x4Kernels
	layers []x4GPULayer
	head   x4GPUMixer
	lm     *gpu.IQMatrix
	nCtx   int
	// The PLE layer's weights and its convolution history.
	pleKey, pleValue     gpuMat
	pleNorms, pleConv    *gpu.Tensor
	pleHist, pleIn       *gpu.Tensor
	pleRows              *gpu.Tensor // a pass's history rows, until committed
	pleHistRows, pleTaps int
	// The draft's features: the attention mixer's output at the tap
	// layers, a row a token, the taps side by side.
	taps map[int]int
	feat *gpu.Tensor
	// A verified pass not yet committed: its position and length.
	vpos, vlen int
	// The resident activations, x4MaxRows rows each: the streams, the
	// normalized streams, one mixer's low-rank activation and inject
	// logits (one per mixer kind, since combine reads them after the
	// block), the block input, the tokens' embeddings and rotation
	// tables, and the per-block scratch.
	res, xn, act, injA, injF, injH *gpu.Tensor
	cur, e, cs                     *gpu.Tensor
	dOut                           *gpu.Tensor
	q, gate, att, attParts         *gpu.Tensor
	ids, w, gu, moeOut, moeGroups  *gpu.Tensor
	logits, amax                   *gpu.Tensor
	rot, attnBlock                 int
	owned                          []*gpu.Tensor
}

// expertBank gathers part p of every expert's weight, nil when the
// experts are not i-quants kept as stored in one type.
func expertBank(ex []expertFFN, down bool, p int) (uint32, int, int, [][]byte) {
	var typ uint32
	var rows, cols int
	slabs := make([][]byte, len(ex))
	for e := range ex {
		q := ex[e].qGU
		if down {
			q = ex[e].qDown
		}
		if q == nil || q.iq == nil || len(q.iq.Parts) <= p {
			return 0, 0, 0, nil
		}
		part := q.iq.Parts[p]
		if e == 0 {
			typ, rows, cols = part.Type, q.iq.Rows, part.Cols
		} else if part.Type != typ || part.Cols != cols || q.iq.Rows != rows {
			return 0, 0, 0, nil
		}
		slabs[e] = part.Data
	}
	return typ, rows, cols, slabs
}

// x4BlockTypes are the gguf block types the device decodes as stored.
var x4BlockTypes = map[string]uint32{"Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14}

func newGPUX4(m *qwen, g *gpu.Device, nCtx int, logw, vlog io.Writer) (gx *gpuX4, err error) {
	x := m.x4
	if x == nil || x.file == nil {
		return nil, errors.New("not a qwen4exp model")
	}
	cfg := m.cfg
	hs, hc, lr := cfg.HiddenSize, x.hc, x.lowRank
	W := hc * hs
	gx = &gpuX4{m: m, g: g, nCtx: nCtx, layers: make([]x4GPULayer, len(m.blocks)), attnBlock: -1}
	// Everything below panics on a failed upload or dispatch; the caller
	// gets it as an error with whatever was uploaded released.
	defer func() {
		if r := recover(); r != nil {
			gx.free()
			gx, err = nil, fmt.Errorf("qwen4 gpu: %v", r)
		}
	}()
	ks := must(g.Compile(x4WGSL, "replicate", "zero", "hc_norm", "hc_lo", "hc_cur",
		"delta_conv", "delta_head", "attn_prep", "moe_route", "moe_final", "ple", "delta_norm", "mv_f32",
		"attn_part", "attn_merge", "delta_wcommit", "ple_commit", "tap", "moe_group", "argmax"))
	gx.k = x4Kernels{ks[0], ks[1], ks[2], ks[3], ks[4], ks[5], ks[6], ks[7], ks[8], ks[9], ks[10], ks[11], ks[12], ks[13], ks[14], ks[15], ks[16], ks[17], ks[18], ks[19]}

	f := x.file
	vec := func(parts ...[]float32) *gpu.Tensor {
		var v []float32
		for _, p := range parts {
			v = append(v, p...)
		}
		t := must(g.Upload(&tensai.Tensor{Shape: []int{1, len(v)}, Data: v}))
		gx.owned = append(gx.owned, t)
		return t
	}
	zeros := func(n int) *gpu.Tensor {
		t := must(g.NewZeroTensor(1, n))
		gx.owned = append(gx.owned, t)
		return t
	}
	// mat uploads a float32 [in, out] weight output-major, for mv_f32.
	mat := func(w *tensai.Matrix) *gpu.Tensor {
		tr := make([]float32, len(w.Data))
		for i := 0; i < w.Rows; i++ {
			for j := 0; j < w.Cols; j++ {
				tr[j*w.Rows+i] = w.Data[i*w.Cols+j]
			}
		}
		t := must(g.Upload(&tensai.Tensor{Shape: []int{w.Cols, w.Rows}, Data: tr}))
		gx.owned = append(gx.owned, t)
		return t
	}
	blocks := func(names ...string) *gpu.IQMatrix { return ggufBlocks(g, f, names...) }
	mixer := func(h *hcMixer, down, up string) x4GPUMixer {
		mx := x4GPUMixer{norm: vec(h.norm), down: blocks(down), up: blocks(up)}
		if h.inject {
			mx.inject = hc
		}
		return mx
	}

	// The delta layers' buffers, pooled.
	{
		pool := &gx.dpool
		var cs []float32
		for i := range m.blocks {
			d := m.blocks[i].delta
			if d == nil {
				continue
			}
			if pool.d == nil {
				pool.d = d
				pool.winS = ((d.convK-1)*d.convDim + 63) &^ 63
				pool.stS = d.heads * d.kDim * d.vDim
				pool.inS = x4MaxRows * d.convDim
				pool.qS = pool.inS
				pool.abS = (x4MaxRows*2*d.heads + 63) &^ 63
				pool.csS = (2*d.heads + len(d.norm) + 63) &^ 63
			} else if d.convDim != pool.d.convDim || d.convK != pool.d.convK || d.heads != pool.d.heads || d.kHeads != pool.d.kHeads || d.tiled != pool.d.tiled || len(d.norm) != len(pool.d.norm) {
				panic("delta layers of different shapes")
			}
			row := make([]float32, pool.csS)
			copy(row, d.aLog)
			copy(row[d.heads:], d.dtBias)
			copy(row[2*d.heads:], d.norm)
			cs = append(cs, row...)
			pool.n++
		}
		if pool.n > 0 {
			pool.window = zeros(pool.n * pool.winS)
			pool.state = zeros(pool.n * pool.stS)
			pool.vin = zeros(pool.n * pool.inS)
			pool.vq = zeros(pool.n * pool.qS)
			pool.vab = zeros(pool.n * pool.abS)
			pool.consts = vec(cs)
		}
	}
	di := 0
	for i := range m.blocks {
		if i > 0 && i%8 == 0 {
			fmt.Fprintf(vlog, "  uploaded %d/%d layers\n", i, len(m.blocks))
		}
		b := &m.blocks[i]
		l := &gx.layers[i]
		p := fmt.Sprintf("blk.%d.", i)
		l.attn = mixer(&x.attn[i], p+"hc_attn_down_inject.weight", p+"hc_attn_up.weight")
		l.ffn = mixer(&x.ffn[i], p+"hc_ffn_down_inject.weight", p+"hc_ffn_up.weight")
		if d := b.delta; d != nil {
			if d.kDim != 128 || d.vDim != 128 {
				panic(fmt.Sprintf("delta heads of %dx%d, the kernel runs 128x128", d.kDim, d.vDim))
			}
			l.qz = blocks(p + "attn_qkv_gate.weight")
			l.ab = mat(d.wAB)
			l.conv = vec(d.conv)
			l.out = blocks(p + "ssm_out.weight")
			pool := &gx.dpool
			at := func(t *gpu.Tensor, stride, n int) *gpu.Tensor { return must(t.View(di*stride, 1, n)) }
			l.consts = at(pool.consts, pool.csS, 2*d.heads+len(d.norm))
			l.window = at(pool.window, pool.winS, (d.convK-1)*d.convDim)
			l.state = at(pool.state, pool.stS, pool.stS)
			l.vin = at(pool.vin, pool.inS, pool.inS)
			l.vq = at(pool.vq, pool.qS, pool.qS)
			l.vab = at(pool.vab, pool.abS, x4MaxRows*2*d.heads)
			di++
		} else {
			if hd := m.headSize(b); hd != 256 {
				panic(fmt.Sprintf("attention heads of %d, the kernel runs 256", hd))
			}
			if gx.attnBlock < 0 {
				gx.attnBlock = i
				gx.rot = m.rotaryDim(b)
			}
			l.qkv = blocks(p+"attn_q.weight", p+"attn_k.weight", p+"attn_v.weight")
			l.o = blocks(p + "attn_output.weight")
			l.norms = vec(b.qNorm, b.kNorm)
			kvDim := cfg.KVHeads * m.headSize(b)
			l.kc = must(g.NewZeroTensor(nCtx, kvDim))
			l.vc = must(g.NewZeroTensor(nCtx, kvDim))
			gx.owned = append(gx.owned, l.kc, l.vc)
		}
		l.router = mat(b.router)
		gt, gr, gc, gs := expertBank(b.experts, false, 0)
		ut, ur, uc, us := expertBank(b.experts, false, 1)
		dt, dr, dc, ds := expertBank(b.experts, true, 0)
		if gs == nil || us == nil || ds == nil || ut != gt || ur != gr || uc != gc {
			panic(fmt.Sprintf("layer %d's experts are not i-quants kept as stored", i))
		}
		// An expert's gate and up go side by side, one matrix of 2*ff
		// outputs, so one dispatch projects both for every pick.
		gu := make([][]byte, len(gs))
		for e := range gs {
			gu[e] = append(append([]byte(nil), gs[e]...), us[e]...)
		}
		l.gu = must(g.UploadIQExperts(gt, gr, 2*gc, gu))
		l.down = must(g.UploadIQExperts(dt, dr, dc, ds))
		l.shGU = blocks(p+"ffn_gate_shexp.weight", p+"ffn_up_shexp.weight")
		l.shDown = blocks(p + "ffn_down_shexp.weight")
		l.shGate = vec(b.sharedGate)
	}
	if gx.attnBlock < 0 {
		panic("no attention layer")
	}
	gx.head = mixer(&x.head, "output_hc_down.weight", "output_hc_up.weight")
	gx.lm = blocks("output.weight")
	R := x4MaxRows
	if p := x.ple; p != nil {
		gx.pleKey, gx.pleValue = must(tryUp(g, p.key)), must(tryUp(g, p.value))
		gx.pleNorms = vec(p.normKey, p.normQuery, p.normConv)
		gx.pleConv = vec(p.conv)
		gx.pleTaps = p.kernel
		gx.pleHistRows = (p.kernel - 1) * p.ngram
		gx.pleHist = zeros(gx.pleHistRows * W)
		gx.pleRows = zeros(R * W)
		gx.pleIn = zeros(R * p.heads * p.dim)
	}
	d0 := (*deltaWeights)(nil)
	for i := range m.blocks {
		if m.blocks[i].delta != nil {
			d0 = m.blocks[i].delta
			break
		}
	}
	qDim := cfg.Heads * 256
	gx.res, gx.xn = zeros(R*W), zeros(R*W)
	gx.act, gx.injA, gx.injF, gx.injH = zeros(R*lr), zeros(R*hc), zeros(R*hc), zeros(R*hc)
	gx.cur, gx.e, gx.cs = zeros(R*hs), zeros(R*hs), zeros(R*max(gx.rot, 2))
	gx.q, gx.gate, gx.att = zeros(R*qDim), zeros(R*qDim), zeros(R*qDim)
	gx.attParts = zeros(R * cfg.Heads * ((nCtx + 63) / 64) * 258)
	if d0 != nil {
		gx.dOut = zeros(R * d0.heads * d0.vDim)
	}
	topK := m.blocks[0].topK
	gx.ids, gx.w = zeros(R*topK), zeros(R*topK)
	gx.gu = zeros(R * topK * 2 * cfg.MoeFF)
	gx.moeOut = zeros(R * topK * hs)
	gx.moeGroups = zeros(1 + 18*R*topK)
	gx.logits = zeros(R * len(m.blocks[0].experts))
	gx.amax = zeros(R)
	// Compile every pipeline now rather than in the first timed token,
	// the multi-row kernels too.
	gx.run([]int{0, 0}, 0, x4LogitsAll, false)
	gx.reset()
	return gx, nil
}

// ggufBlocks uploads gguf weights as stored, side by side as one matrix;
// it panics on what the device does not decode.
func ggufBlocks(g *gpu.Device, f *gguf.File, names ...string) *gpu.IQMatrix {
	q := &quant.IQMatrix{}
	for _, n := range names {
		typ, raw, err := f.RawTensor(n)
		if err != nil {
			panic(err)
		}
		_, shape, _ := f.Info(n)
		id, ok := x4BlockTypes[typ]
		if !ok {
			id, ok = iqTypes[typ]
		}
		if !ok && len(shape) == 2 && shape[1]%32 == 0 && (typ == "BF16" || typ == "F16" || typ == "F32") {
			// A float matrix goes up as Q8_0, which the device decodes
			// and which keeps a draft's weights close enough.
			t, err := f.Tensor(n)
			if err != nil {
				panic(err)
			}
			raw, id, ok = q8_0Blocks(t.Data), x4BlockTypes["Q8_0"], true
		}
		if !ok || len(shape) != 2 {
			panic(fmt.Sprintf("%s is %s %v, which the device does not decode", n, typ, shape))
		}
		if q.Rows != 0 && q.Rows != shape[1] {
			panic(fmt.Sprintf("%s reads %d inputs, not %d", n, shape[1], q.Rows))
		}
		q.Rows = shape[1]
		q.Cols += shape[0]
		q.Parts = append(q.Parts, quant.IQPart{Type: id, Cols: shape[0], Data: raw})
	}
	return must(g.UploadIQ(q))
}

func (gx *gpuX4) free() {
	if gx == nil {
		return
	}
	fm := func(ms ...gpuMat) {
		for _, q := range ms {
			if q != nil {
				q.Free()
			}
		}
	}
	for i := range gx.layers {
		l := &gx.layers[i]
		for _, q := range []*gpu.IQMatrix{l.attn.down, l.attn.up, l.ffn.down, l.ffn.up, l.qz, l.out, l.qkv, l.o, l.shGU, l.shDown} {
			if q != nil {
				q.Free()
			}
		}
		for _, q := range []*gpu.IQExperts{l.gu, l.down} {
			if q != nil {
				q.Free()
			}
		}
	}
	fm(gx.pleKey, gx.pleValue)
	for _, q := range []*gpu.IQMatrix{gx.head.down, gx.head.up, gx.lm} {
		if q != nil {
			q.Free()
		}
	}
	for _, t := range gx.owned {
		t.Free()
	}
	gx.owned = nil
}

// reset clears what a sequence leaves on the device: the delta states,
// the conv windows and the n-gram history. The attention caches need no
// clearing, since a position is written before it is read.
func (gx *gpuX4) reset() {
	clearT := func(t *gpu.Tensor) {
		if t == nil {
			return
		}
		n := t.Size()
		gx.dispatch(gx.k.zero, gpu.Params{uint32(n)}, n, t)
	}
	for i := range gx.layers {
		clearT(gx.layers[i].window)
		clearT(gx.layers[i].state)
	}
	clearT(gx.pleHist)
	if err := gx.g.Flush(); err != nil {
		panic(err)
	}
}

// lab names the dispatches that follow when the device is profiling.
func (gx *gpuX4) lab(s string) { gx.g.ProfileLabel(s) }

// dispatch runs a kernel over n threads in workgroups of 256.
func (gx *gpuX4) dispatch(k *gpu.Kernel, p gpu.Params, n int, ts ...*gpu.Tensor) {
	wg := (n + 255) / 256
	y := (wg + 65534) / 65535
	x := min(wg, 65535)
	if err := k.Dispatch(p, x, y, 1, ts...); err != nil {
		panic(err)
	}
}

// rowsOf runs a kernel over n threads of each of rows rows (gid.y).
func (gx *gpuX4) rowsOf(k *gpu.Kernel, p gpu.Params, n, rows int, ts ...*gpu.Tensor) {
	if err := k.Dispatch(p, (n+255)/256, rows, 1, ts...); err != nil {
		panic(err)
	}
}

// groups1 runs a kernel as one workgroup.
func (gx *gpuX4) groups1(k *gpu.Kernel, p gpu.Params, ts ...*gpu.Tensor) {
	if err := k.Dispatch(p, 1, 1, 1, ts...); err != nil {
		panic(err)
	}
}

// groups runs a kernel over x by y workgroups.
func (gx *gpuX4) groups(k *gpu.Kernel, p gpu.Params, x, y int, ts ...*gpu.Tensor) {
	if err := k.Dispatch(p, x, y, 1, ts...); err != nil {
		panic(err)
	}
}

// view is the first rows rows of width elements of t, a resident buffer
// x4MaxRows rows long, for a pass of fewer rows.
func view(t *gpu.Tensor, rows, width int) *gpu.Tensor { return must(t.View(0, rows, width)) }

func f32bits(v float64) uint32 { return math.Float32bits(float32(v)) }

// mv multiplies the rows of the block input by an output-major float32
// weight.
func (gx *gpuX4) mv(w, out *gpu.Tensor, B int) {
	sh := w.Shape()
	if sh[1] > 2048 {
		panic(fmt.Sprintf("qwen4 gpu: a float32 matvec of %d inputs", sh[1]))
	}
	gx.groups(gx.k.mvF32, gpu.Params{uint32(sh[1]), uint32(sh[0]), uint32(B)}, (sh[0]+3)/4, 1, gx.cur, w, out)
}

// mix runs a mixer over B rows of streams res into gx.cur, its inject
// logits into inj.
func (gx *gpuX4) mix(mx *x4GPUMixer, inj, res *gpu.Tensor, B int) *gpu.Tensor {
	m := gx.m
	hs, hc, lr := m.cfg.HiddenSize, m.x4.hc, m.x4.lowRank
	xn := view(gx.xn, B, hc*hs)
	gx.lab("mix.norm")
	gx.groups(gx.k.hcNorm, gpu.Params{uint32(hs), f32bits(m.cfg.RMSEps), uint32(hc)}, B*hc, 1, res, mx.norm, xn)
	gx.lab("mix.down")
	lo := must(mx.down.MatMul(xn))
	_, loW := mx.down.Shape()
	inv := f32bits(1 / float64(hc))
	gx.lab("mix.lo")
	gx.rowsOf(gx.k.hcLo, gpu.Params{uint32(lr), uint32(mx.inject), inv, uint32(loW)}, max(lr, mx.inject), B, lo, gx.act, inj)
	lo.Free()
	gx.lab("mix.up")
	gate := must(mx.up.MatMul(view(gx.act, B, lr)))
	gx.lab("mix.cur")
	gx.rowsOf(gx.k.hcCur, gpu.Params{uint32(hs), uint32(hc), inv}, hs, B, xn, gate, gx.cur)
	gate.Free()
	return view(gx.cur, B, hs)
}

// combine adds a block's B rows of output x into the streams, each row's
// under its inject gates.
func (gx *gpuX4) combine(q *gpu.IQMatrix, x *gpu.Tensor, B int) {
	hs, hc := gx.m.cfg.HiddenSize, gx.m.x4.hc
	if err := q.MatMulCombine(x, view(gx.res, B, hc*hs), view(gx.injA, B, hc), hc); err != nil {
		panic(err)
	}
}

// deltaHead runs the delta rule over n rows of the layer's kept q|k|v
// and a|b: mode 0 a pass, 1 a pass to verify (the state kept as it
// was), 2 a commit (the state advanced, no output).
func (gx *gpuX4) deltaHead(l *x4GPULayer, d *deltaWeights, n int, mode uint32) {
	tiled := uint32(0)
	if d.tiled {
		tiled = 1
	}
	gx.groups(gx.k.deltaHead, gpu.Params{uint32(d.kDim), uint32(d.vDim), uint32(d.kHeads), uint32(d.heads), tiled, uint32(n), uint32(d.convDim), mode},
		d.heads, d.vDim/32, l.vq, l.vab, l.consts, l.state, gx.dOut)
}

// delta runs a delta layer on B rows of gx.cur, in order, and combines
// it into the streams; a pass to verify leaves the layer's state for a
// commit.
func (gx *gpuX4) delta(l *x4GPULayer, d *deltaWeights, B int, verify bool) {
	hs := gx.m.cfg.HiddenSize
	gx.lab("delta.qz")
	qz := must(l.qz.MatMul(view(gx.cur, B, hs)))
	_, qzW := l.qz.Shape()
	gx.lab("delta.ab")
	gx.mv(l.ab, l.vab, B)
	commit, mode := uint32(B), uint32(0)
	if verify {
		commit, mode = 0, 1
	}
	gx.lab("delta.conv")
	gx.dispatch(gx.k.deltaConv, gpu.Params{uint32(d.convDim), uint32(d.convK), uint32(B), uint32(qzW), commit}, d.convDim, qz, l.conv, l.window, l.vq, l.vin)
	gx.lab("delta.head")
	gx.deltaHead(l, d, B, mode)
	gx.lab("delta.norm")
	gx.groups(gx.k.deltaNorm, gpu.Params{uint32(d.vDim), uint32(d.heads), uint32(d.convDim), uint32(qzW)}, d.heads, B, gx.dOut, qz, l.consts)
	qz.Free()
	gx.lab("delta.out")
	gx.combine(l.out, view(gx.dOut, B, d.heads*d.vDim), B)
}

// attend runs an attention layer on B rows of gx.cur at positions pos
// on and combines it into the streams.
func (gx *gpuX4) attend(l *x4GPULayer, pos, B int) {
	cfg := gx.m.cfg
	hd := 256
	kvDim := cfg.KVHeads * hd
	gx.lab("attn.qkv")
	qkv := must(l.qkv.MatMul(view(gx.cur, B, cfg.HiddenSize)))
	_, qkvW := l.qkv.Shape()
	gx.lab("attn.prep")
	gx.groups(gx.k.attnPrep, gpu.Params{uint32(cfg.Heads), uint32(cfg.KVHeads), uint32(hd), uint32(gx.rot),
		uint32(pos), f32bits(cfg.RMSEps), uint32(kvDim), uint32(qkvW)},
		cfg.Heads+cfg.KVHeads, B, qkv, l.norms, gx.cs, gx.q, gx.gate, l.kc, l.vc)
	qkv.Free()
	gx.lab("attn.core")
	n := pos + B
	if err := gx.k.attnPart.Dispatch(gpu.Params{uint32(cfg.Heads), uint32(cfg.KVHeads), uint32(n), uint32(kvDim),
		f32bits(gx.m.qkScale(&gx.m.blocks[gx.attnBlock], hd)), uint32(B)}, cfg.Heads, (n+63)/64, (B+7)/8, gx.q, l.kc, l.vc, gx.attParts); err != nil {
		panic(err)
	}
	gx.lab("attn.merge")
	gx.groups(gx.k.attnMerge, gpu.Params{uint32(cfg.Heads), uint32(n)}, cfg.Heads, B, gx.attParts, gx.gate, gx.att)
	gx.lab("attn.o")
	gx.combine(l.o, view(gx.att, B, cfg.Heads*hd), B)
}

// moe runs the MoE on B rows of gx.cur and combines it into the streams.
func (gx *gpuX4) moe(l *x4GPULayer, b *qblock, B int) {
	cfg := gx.m.cfg
	ff, k := cfg.MoeFF, b.topK
	cur := view(gx.cur, B, cfg.HiddenSize)
	gx.lab("moe.router")
	gx.mv(l.router, gx.logits, B)
	norm := uint32(0)
	if b.normTopK {
		norm = 1
	}
	gx.lab("moe.route")
	gx.groups(gx.k.moeRoute, gpu.Params{uint32(len(b.experts)), uint32(k), norm}, B, 1, gx.logits, gx.ids, gx.w)
	// Grouped by expert, so that an expert several tokens picked is read
	// once for them all.
	gx.lab("moe.group")
	gx.groups1(gx.k.moeGroup, gpu.Params{uint32(B * k)}, gx.ids, gx.moeGroups)
	gx.lab("moe.gu")
	if err := l.gu.MatMulGrouped(cur, gx.moeGroups, B*k, k, B, false, B == 1, gx.gu, 2*ff, 0); err != nil {
		panic(err)
	}
	gx.lab("moe.down")
	if err := l.down.MatMulGrouped(gx.gu, gx.moeGroups, B*k, 1, B*k, true, B == 1, gx.moeOut, cfg.HiddenSize, 0); err != nil {
		panic(err)
	}
	gx.lab("moe.shgu")
	sgu := must(l.shGU.MatMul(cur))
	gx.lab("moe.shdown")
	sd := must(l.shDown.MatMulGLU(sgu, nil))
	sgu.Free()
	gx.lab("moe.final")
	gx.groups(gx.k.moeFinal, gpu.Params{uint32(cfg.HiddenSize), uint32(gx.m.x4.hc), uint32(k)}, B*gx.m.x4.hc, 1, cur, l.shGate, sd, gx.moeOut, gx.res, gx.injF, gx.w)
	sd.Free()
}

func (gx *gpuX4) ple(B int, verify bool) {
	m := gx.m
	p := m.x4.ple
	hs, hc := m.cfg.HiddenSize, m.x4.hc
	gx.lab("ple.kv")
	in := view(gx.pleIn, B, p.heads*p.dim)
	key := must(gx.pleKey.MatMul(in))
	value := must(gx.pleValue.MatMul(in))
	gx.lab("ple")
	commit := uint32(B)
	if verify {
		commit = 0
	}
	gx.groups(gx.k.ple, gpu.Params{uint32(hs), uint32(hc), f32bits(m.cfg.RMSEps), uint32(gx.pleTaps),
		uint32(gx.pleHistRows), uint32(p.ngram), uint32(B), commit}, hc, 1, key, value, gx.res, gx.pleNorms, gx.pleConv, gx.pleHist, gx.pleRows)
	key.Free()
	value.Free()
}

func (gx *gpuX4) step(token, pos int) []float32 {
	return gx.run([]int{token}, pos, x4LogitsLast, false)
}

// prefill runs the prompt x4MaxRows tokens a pass, each its own
// submissions, with nothing read back until the last pass's logits.
func (gx *gpuX4) prefill(tokens []int, startPos int) []float32 {
	if len(tokens) == 0 {
		panic("tensai: prefill of no tokens; the caller must keep one to produce logits from")
	}
	for len(tokens) > x4MaxRows {
		gx.run(tokens[:x4MaxRows], startPos, x4LogitsNone, false)
		tokens, startPos = tokens[x4MaxRows:], startPos+x4MaxRows
	}
	return gx.run(tokens, startPos, x4LogitsLast, false)
}

// x4FlushEvery is how many layers one submission records: the device
// starts on the early layers while the host encodes the later ones.
const x4FlushEvery = 8

// Which logits a pass reads back.
const (
	x4LogitsNone = iota
	x4LogitsLast // the last row's
	x4LogitsAll  // every row's, row after row
	// each row's argmax, as a float, instead of its logits
	x4LogitsArgmax
)

// run passes tokens, at positions pos on, through the model at once,
// each weight read once for them all, and returns the logits want asks
// for. A pass to verify leaves the recurrent state as it was, to commit
// some of its rows after.
func (gx *gpuX4) run(tokens []int, pos int, want int, verify bool) []float32 {
	m := gx.m
	x := m.x4
	cfg := m.cfg
	hs, hc := cfg.HiddenSize, x.hc
	W := hs * hc
	B := len(tokens)
	if B == 0 || B > x4MaxRows {
		panic(fmt.Sprintf("qwen4 gpu: a pass of %d tokens", B))
	}
	if pos+B > gx.nCtx {
		panic(fmt.Sprintf("qwen4 gpu: position %d past the %d-position cache", pos+B-1, gx.nCtx))
	}
	if pos > len(x.toks) {
		panic(fmt.Sprintf("qwen4: position %d after %d tokens", pos, len(x.toks)))
	}
	if gx.vlen > 0 {
		panic("qwen4 gpu: a pass before the verified one is committed")
	}
	x.toks = append(x.toks[:pos], tokens...)
	if verify {
		gx.vpos, gx.vlen = pos, B
	}
	e := make([]float32, B*hs)
	for r, tk := range tokens {
		m.embedRow(tk, e[r*hs:(r+1)*hs])
	}
	if err := gx.e.Write(0, e); err != nil {
		panic(err)
	}
	if gx.rot > 0 {
		var c32 []float32
		for r := range B {
			for _, v := range m.ropeTable(gx.rot, pos+r, &m.blocks[gx.attnBlock]) {
				c32 = append(c32, float32(v))
			}
		}
		if err := gx.cs.Write(0, c32); err != nil {
			panic(err)
		}
	}
	// The n-gram rows come off the mapped table while the first layers
	// are recorded and run.
	var pleIn chan []float32
	if x.ple != nil {
		pleIn = make(chan []float32, 1)
		go func() { pleIn <- x.ple.gatherRun(x.toks, pos, B) }()
	}
	g := gx.g
	if err := g.BeginBatch(); err != nil {
		panic(err)
	}
	res := view(gx.res, B, W)
	gx.lab("replicate")
	gx.rowsOf(gx.k.replicate, gpu.Params{uint32(hs), uint32(hc)}, W, B, gx.res, gx.e)
	for li := range gx.layers {
		// The first layers go out early, for the device to start on while
		// the rest are recorded.
		if li == 2 || (li > 0 && li%x4FlushEvery == 0) {
			if err := g.Flush(); err != nil {
				panic(err)
			}
			if err := g.BeginBatch(); err != nil {
				panic(err)
			}
		}
		l := &gx.layers[li]
		b := &m.blocks[li]
		if x.ple != nil && li == x.ple.layer {
			if err := g.Flush(); err != nil {
				panic(err)
			}
			if err := gx.pleIn.Write(0, <-pleIn); err != nil {
				panic(err)
			}
			if err := g.BeginBatch(); err != nil {
				panic(err)
			}
			pleIn = nil
			gx.ple(B, verify)
		}
		cur := gx.mix(&l.attn, gx.injA, res, B)
		if slot, ok := gx.taps[li]; ok {
			gx.lab("tap")
			gx.rowsOf(gx.k.tap, gpu.Params{uint32(hs), uint32(len(gx.taps) * hs), uint32(slot)}, hs, B, cur, gx.feat)
		}
		if b.delta != nil {
			gx.delta(l, b.delta, B, verify)
		} else {
			gx.attend(l, pos, B)
		}
		gx.mix(&l.ffn, gx.injF, res, B)
		gx.moe(l, b, B)
	}
	if want == x4LogitsNone {
		if err := g.Flush(); err != nil {
			panic(err)
		}
		return nil
	}
	rows := B
	if want == x4LogitsLast {
		res, rows = must(gx.res.View((B-1)*W, 1, W)), 1
	}
	cur := gx.mix(&gx.head, gx.injH, res, rows)
	gx.lab("lm")
	lg := must(gx.lm.MatMul(cur))
	defer lg.Free()
	if want == x4LogitsArgmax {
		_, V := gx.lm.Shape()
		gx.lab("argmax")
		gx.groups(gx.k.argmax, gpu.Params{uint32(V)}, rows, 1, lg, gx.amax)
		return must(gx.amax.Download()).Data[:rows]
	}
	return must(lg.Download()).Data
}

// commit keeps the first n rows of the verified pass: the delta layers'
// conv windows and states and the n-gram history advance by them, and
// the tokens after them are forgotten (their attention cache entries are
// overwritten by the next pass).
func (gx *gpuX4) commit(n int) {
	if gx.vlen == 0 || n < 0 || n > gx.vlen {
		panic(fmt.Sprintf("qwen4 gpu: commit of %d rows of a %d-row pass", n, gx.vlen))
	}
	m := gx.m
	m.x4.toks = m.x4.toks[:gx.vpos+n]
	gx.vlen = 0
	if n == 0 {
		return
	}
	g := gx.g
	if err := g.BeginBatch(); err != nil {
		panic(err)
	}
	gx.lab("commit")
	// Every delta layer at once: the window advances and the state replays
	// the kept rows.
	if pool := &gx.dpool; pool.n > 0 {
		d := pool.d
		must(0, gx.k.deltaWCommit.Dispatch(gpu.Params{uint32(d.convDim), uint32(d.convK), uint32(n), uint32(pool.winS), uint32(pool.inS)},
			(d.convDim+255)/256, pool.n, 1, nil, nil, pool.window, nil, pool.vin))
		tiled := uint32(0)
		if d.tiled {
			tiled = 1
		}
		must(0, gx.k.deltaHead.Dispatch(gpu.Params{uint32(d.kDim), uint32(d.vDim), uint32(d.kHeads), uint32(d.heads), tiled, uint32(n), uint32(d.convDim), 2,
			uint32(pool.qS), uint32(pool.abS), uint32(pool.csS), uint32(pool.stS)},
			d.heads, d.vDim/32, pool.n, pool.vq, pool.vab, pool.consts, pool.state, gx.dOut))
	}
	if gx.pleHist != nil {
		W := m.cfg.HiddenSize * m.x4.hc
		gx.dispatch(gx.k.pleCommit, gpu.Params{uint32(W), uint32(gx.pleHistRows), uint32(n)}, W, nil, nil, nil, nil, nil, gx.pleHist, gx.pleRows)
	}
	if err := g.Flush(); err != nil {
		panic(err)
	}
}

// setTaps names the layers whose attention mixer output the draft reads,
// in its order, and makes room for their rows.
func (gx *gpuX4) setTaps(layers []int) {
	gx.taps = map[int]int{}
	for i, l := range layers {
		gx.taps[l] = i
	}
	gx.feat = must(gx.g.NewZeroTensor(x4MaxRows, len(layers)*gx.m.cfg.HiddenSize))
	gx.owned = append(gx.owned, gx.feat)
}

// q8_0Blocks packs floats, a whole number of 32-value blocks, as GGUF's
// Q8_0: a float16 scale and 32 signed bytes a block.
func q8_0Blocks(v []float32) []byte {
	out := make([]byte, 0, len(v)/32*34)
	for i := 0; i < len(v); i += 32 {
		b := v[i : i+32]
		var amax float32
		for _, x := range b {
			amax = max(amax, float32(math.Abs(float64(x))))
		}
		d := amax / 127
		h := f32ToF16(d)
		d = f16ToF32(h)
		out = append(out, byte(h), byte(h>>8))
		for _, x := range b {
			q := 0.0
			if d != 0 {
				q = math.Round(float64(x / d))
			}
			out = append(out, byte(int8(max(-127, min(127, q)))))
		}
	}
	return out
}

// f32ToF16 rounds a float32 to the nearest float16, ties to even.
func f32ToF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int(b>>23&0xff) - 127 + 15
	man := b & 0x7fffff
	switch {
	case int(b>>23&0xff) == 0xff: // inf or nan
		if man != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	case exp >= 0x1f:
		return sign | 0x7c00
	case exp <= 0:
		if exp < -10 {
			return sign
		}
		man |= 0x800000
		shift := uint(14 - exp)
		h := man >> shift
		rem := man & (1<<shift - 1)
		half := uint32(1) << (shift - 1)
		if rem > half || rem == half && h&1 == 1 {
			h++
		}
		return sign | uint16(h)
	}
	h := uint32(exp)<<10 | man>>13
	rem := man & 0x1fff
	if rem > 0x1000 || rem == 0x1000 && h&1 == 1 {
		h++ // may carry into the exponent, which is still right
	}
	return sign | uint16(h)
}

// f16ToF32 widens a float16.
func f16ToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h >> 10 & 0x1f)
	man := uint32(h & 0x3ff)
	switch {
	case exp == 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | man<<13)
	case exp == 0:
		if man == 0 {
			return math.Float32frombits(sign)
		}
		f := float32(man) / (1 << 24)
		if sign != 0 {
			f = -f
		}
		return f
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | man<<13)
}
