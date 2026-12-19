//go:build (wgpu && !wgpu24 && (linux || darwin || windows)) || (wgpu24 && (linux || darwin || windows))

package gpu

// kqWGSL is the K-quant half of the block kernel module, compiled after
// iqWGSL. kq_matmul is iq_matmul for the K-quants, which decode without
// tables: a lane takes a 64-weight chunk of a block -- eight words of
// quants, two vec4 loads, whose low and high nibbles are two 32-weight
// sub-blocks -- and the block's scales come with one more load. Blocks
// are padded to whole vec4s (blockWords).
const kqWGSL = `
@group(0) @binding(1) var<storage, read> kqw: array<vec4<u32>>;

const KM: u32 = 0x0f0f0f0fu;

// kb4 is byte k of the 12 packed K-quant scale bytes in h.yzw.
fn kb4(h: vec4<u32>, k: u32) -> u32 {
    return by(h[1u + k / 4u], k % 4u);
}

fn kscale4(h: vec4<u32>, j: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(f32(kb4(h, j) & 63u), f32(kb4(h, j + 4u) & 63u));
    }
    let a = kb4(h, j + 4u);
    return vec2<f32>(f32((a & 15u) | ((kb4(h, j - 4u) >> 6u) << 4u)), f32((a >> 4u) | ((kb4(h, j) >> 6u) << 4u)));
}

// dq4 dots four words of unsigned bytes with four activation vec4s.
fn dq4(w: vec4<u32>, a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 {
    return dot(unpack4x8unorm(w.x), a) + dot(unpack4x8unorm(w.y), b) +
        dot(unpack4x8unorm(w.z), c) + dot(unpack4x8unorm(w.w), d);
}

fn s4(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 {
    return dot(a + b + c + d, vec4<f32>(1.0));
}

// kx holds a lane's 64 activations, kxs their two 32-weight sums
// (Q6_K: four 16-weight ones), loaded once by kload.
var<private> kx: array<vec4<f32>, 16>;
var<private> kxs: vec4<f32>;

// kload loads chunk c (of four) of the block whose activations start at
// vec4 xv.
fn kload(c: u32, base: u32, xv: u32) {
    if (IQTYPE == 14u) {
        let x = xv + 32u * (c / 2u) + 8u * (c % 2u);
        for (var k = 0u; k < 8u; k = k + 1u) {
            kx[k] = xget(base, x + k);
            kx[8u + k] = xget(base, x + 16u + k);
        }
        kxs = vec4<f32>(s4(kx[0], kx[1], kx[2], kx[3]), s4(kx[4], kx[5], kx[6], kx[7]),
            s4(kx[8], kx[9], kx[10], kx[11]), s4(kx[12], kx[13], kx[14], kx[15]));
    } else {
        let x = xv + 16u * c;
        for (var k = 0u; k < 16u; k = k + 1u) {
            kx[k] = xget(base, x + k);
        }
        kxs = vec4<f32>(s4(kx[0], kx[1], kx[2], kx[3]) + s4(kx[4], kx[5], kx[6], kx[7]),
            s4(kx[8], kx[9], kx[10], kx[11]) + s4(kx[12], kx[13], kx[14], kx[15]), 0.0, 0.0);
    }
}

// kdot dots chunk c of the block at vec4 b with the loaded activations.
fn kdot(b: u32, c: u32) -> f32 {
    let m = vec4<u32>(KM);
    let n4 = vec4<u32>(4u);
    switch IQTYPE {
        case 12u, 13u: {
            let j = 2u * c;
            let h = kqw[b];
            var l0: vec4<u32>;
            var l1: vec4<u32>;
            var u0: vec4<u32>;
            var u1: vec4<u32>;
            if (IQTYPE == 12u) {
                let w0 = kqw[b + 1u + 2u * c];
                let w1 = kqw[b + 2u + 2u * c];
                l0 = w0 & m;
                l1 = w1 & m;
                u0 = (w0 >> n4) & m;
                u1 = (w1 >> n4) & m;
            } else {
                let h0 = kqw[b + 1u];
                let h1 = kqw[b + 2u];
                let w0 = kqw[b + 3u + 2u * c];
                let w1 = kqw[b + 4u + 2u * c];
                let b1 = vec4<u32>(0x01010101u);
                l0 = (w0 & m) | (((h0 >> vec4<u32>(j)) & b1) << n4);
                l1 = (w1 & m) | (((h1 >> vec4<u32>(j)) & b1) << n4);
                u0 = ((w0 >> n4) & m) | (((h0 >> vec4<u32>(j + 1u)) & b1) << n4);
                u1 = ((w1 >> n4) & m) | (((h1 >> vec4<u32>(j + 1u)) & b1) << n4);
            }
            let dm = unpack2x16float(h.x);
            let sl = kscale4(h, j);
            let sh = kscale4(h, j + 1u);
            let lo = dq4(l0, kx[0], kx[1], kx[2], kx[3]) + dq4(l1, kx[4], kx[5], kx[6], kx[7]);
            let hi = dq4(u0, kx[8], kx[9], kx[10], kx[11]) + dq4(u1, kx[12], kx[13], kx[14], kx[15]);
            return dm.x * 255.0 * (sl.x * lo + sh.x * hi) - dm.y * (sl.y * kxs.x + sh.y * kxs.y);
        }
        case 14u: {
            let n = c / 2u;
            let rr = c % 2u;
            let b3 = vec4<u32>(0x03030303u);
            let si = 8u * n + 2u * rr;
            let q0 = kqw[b + 4u * n + 2u * rr];
            let q1 = kqw[b + 4u * n + 2u * rr + 1u];
            let h0 = kqw[b + 8u + 2u * n];
            let h1 = kqw[b + 9u + 2u * n];
            let sc = bitcast<vec4<i32>>(kqw[b + 12u]);
            let d = f16lo(kqw[b + 13u].x);
            // The low nibbles are sub-block rr, the high ones rr + 2;
            // each takes a scale per 16 weights.
            let a0 = dq4((q0 & m) | (((h0 >> vec4<u32>(2u * rr)) & b3) << n4), kx[0], kx[1], kx[2], kx[3]);
            let a1 = dq4((q1 & m) | (((h1 >> vec4<u32>(2u * rr)) & b3) << n4), kx[4], kx[5], kx[6], kx[7]);
            let c0 = dq4(((q0 >> n4) & m) | (((h0 >> vec4<u32>(2u * rr + 4u)) & b3) << n4), kx[8], kx[9], kx[10], kx[11]);
            let c1 = dq4(((q1 >> n4) & m) | (((h1 >> vec4<u32>(2u * rr + 4u)) & b3) << n4), kx[12], kx[13], kx[14], kx[15]);
            let s0 = f32(extractBits(sc[si / 4u], 8u * (si % 4u), 8u));
            let s1 = f32(extractBits(sc[(si + 1u) / 4u], 8u * ((si + 1u) % 4u), 8u));
            let s4v = f32(extractBits(sc[(si + 4u) / 4u], 8u * ((si + 4u) % 4u), 8u));
            let s5 = f32(extractBits(sc[(si + 5u) / 4u], 8u * ((si + 5u) % 4u), 8u));
            return d * (s0 * (255.0 * a0 - 32.0 * kxs.x) + s1 * (255.0 * a1 - 32.0 * kxs.y) +
                s4v * (255.0 * c0 - 32.0 * kxs.z) + s5 * (255.0 * c1 - 32.0 * kxs.w));
        }
        default: {
            return 0.0;
        }
    }
}

// kq_matmul is iq_matmul for the K-quants: a lane takes a quarter block.
@compute @workgroup_size(256, 1, 1)
fn kq_matmul(@builtin(workgroup_id) wid: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
    let S = iqp.pad3;
    let K = iqp.pad1;
    let G = 256u / S;
    let gi = lid.x / S;
    let j0 = wid.x * G * K;
    let r0 = wid.y * iqrows();
    let nr = iqnrows(r0);
    let bvw = iqp.bwords / 4u;
    let rv = iqp.nb * bvw;
    let T = iqp.nb * 4u;
    xsclear(lid.x, nr * K);
    if (gi < G) {
        let jl = j0 + gi;
        for (var c = lid.x % S; c < T; c = c + S) {
            let b = c / 4u;
            let row = iqp.woff / 4u + b * bvw;
            for (var rr = 0u; rr < nr; rr = rr + 1u) {
                kload(c % 4u, xrow(r0 + rr), 64u * b);
                for (var k = 0u; k < K; k = k + 1u) {
                    let j = jl + k * G;
                    if (j < iqp.cols) {
                        let at = (rr * K + k) * 256u + lid.x;
                        xred[at] = xred[at] + kdot(row + j * rv, c % 4u);
                    }
                }
            }
        }
    }
    let o = xsred(lid.x, S, nr * K);
    iqsum(lid.x, j0, G, K, r0, o);
}
`
