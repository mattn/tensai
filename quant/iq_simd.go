//go:build goexperiment.simd && amd64

package quant

import (
	"encoding/binary"
	"math"
	"simd/archsimd"

	"github.com/mattn/tensai"
	"github.com/mattn/tensai/internal/iqtab"
	"github.com/mattn/tensai/internal/simd"
)

// AVX2 kernels for IQMatrix. Every 32 weights become one Int8x32 and meet
// their 32 activations in VPMADDUBSW, which needs one unsigned operand:
// the codebook magnitudes are that operand as they stand, and their signs
// move onto the activations with VPSIGNB, the way llama.cpp's kernels do
// it. A VPMADDWD against the sub-scales then leaves eight int32 lanes of
// four weights each, already scaled, which is how the formats with a scale
// per 16 weights cost nothing extra.
//
// Decoding the weights - codebook lookups, sign bits, sub-scales - is most
// of what a column costs, and it is the same work for every activation row
// a column meets. So a block of 256 weights decodes once into an iqBlk, in
// L1, and every row of a batch takes its dot products from there: a prompt
// pays for one decode per block, however many tokens it has, and a single
// row (decode, MatVec) runs the very same loop with a batch of one, which
// keeps the two bit for bit equal.
//
// The sub-scales are small integers (IQ4_XS's run -32..31), and a block's
// eight sub-blocks sum as integers: one conversion and one FMA a block. An
// int32 lane holds four products a sub-block, so a block's sum stays under
// 8 x 4 x 127 x 127 x 32 < 2^24 (IQ4_XS, the widest), where float32 is
// still exact.
//
// No scalar float arithmetic happens between vector instructions: Go
// compiles it to legacy SSE, which with the upper halves of the ymm
// registers live merges into them and chains every iteration behind the
// last (it cost a factor of fifteen here). Each block's float factor is
// therefore computed in a scalar pass first, after a VZEROUPPER, and the
// vector loop reads it back as bits.

// iqBlk is one 256-weight block decoded for the dot loop: per 32 weights,
// the unsigned magnitudes, the multipliers that carry the weights' signs
// onto the activations (VPSIGNB: -1, or +1), and the sub-scale of each
// int16 lane VPMADDWD reads.
type iqBlk struct {
	mag [8]archsimd.Uint8x32
	sgn [8]archsimd.Int8x32
	sc  [8]archsimd.Int16x16
}

func iqCol(t uint32, row []byte, bb int, xs []int8, bs []tensai.Float, dsc []uint32) tensai.Float {
	var out [1]tensai.Float
	iqColRows(t, row, bb, xs, len(xs), bs, 1, dsc, out[:], 1)
	return out[0]
}

// iqColRows computes one output for n <= iqBatch activation rows: xs holds
// the rows, k int8s each, and bs their scales, k/256 a row; row r's result
// goes to out[r*stride]. dsc is scratch for (n+1)*k/256 factors.
func iqColRows(t uint32, row []byte, bb int, xs []int8, k int, bs []tensai.Float, n int, dsc []uint32, out []tensai.Float, stride int) {
	nb := k / 256
	if !simd.HasAVX2 {
		for r := 0; r < n; r++ {
			out[r*stride] = iqColGeneric(t, row, bb, xs[r*k:(r+1)*k], bs[r*nb:(r+1)*nb])
		}
		return
	}
	archsimd.ClearAVXUpperBits()
	// The scalar pass: the blocks' d decode once, then each row's factors.
	ds := dsc[n*nb : (n+1)*nb]
	kc := iqScales(t, row, bb, ds)
	for r := 0; r < n; r++ {
		iqCombine(ds, kc, bs[r*nb:(r+1)*nb], dsc[r*nb:(r+1)*nb])
	}
	var acc [iqBatch]archsimd.Float32x8
	var d iqBlk
	for b := 0; b < nb; b++ {
		iqDecodeBlk(t, row[b*bb:b*bb+bb], &d)
		for r := 0; r < n; r++ {
			x := xs[r*k+256*b : r*k+256*b+256]
			var p archsimd.Int32x8
			for ib := 0; ib < 8; ib++ {
				sx := simd.MulSignI8x32(simd.LoadI8x32(x[32*ib:]), d.sgn[ib])
				p = p.Add(d.mag[ib].DotProductPairsSaturated(sx).DotProductPairs(d.sc[ib]))
			}
			acc[r] = p.ConvertToFloat32().MulAdd(factor(dsc[r*nb+b]), acc[r])
		}
	}
	for r := 0; r < n; r++ {
		out[r*stride] = iqSum(acc[r])
	}
}

// iqSum adds the eight lanes the way every result is read.
func iqSum(acc archsimd.Float32x8) tensai.Float {
	var s [8]float32
	simd.StoreF32x8(acc, s[:])
	archsimd.ClearAVXUpperBits()
	return (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7])
}

// iqScales fills ds with each block's d as float bits, decoded once
// however many rows it goes to, and returns the constant the integer
// sub-scales leave out.
func iqScales(t uint32, row []byte, bb int, ds []uint32) float32 {
	if t == IQ1M {
		for b := range ds {
			blk := row[b*56:]
			sc0 := binary.LittleEndian.Uint16(blk[48:])
			sc1 := binary.LittleEndian.Uint16(blk[50:])
			sc2 := binary.LittleEndian.Uint16(blk[52:])
			sc3 := binary.LittleEndian.Uint16(blk[54:])
			ds[b] = math.Float32bits(f16to32(sc0>>12 | sc1>>8&0x00f0 | sc2>>4&0x0f00 | sc3&0xf000))
		}
		return 1.0 / 8
	}
	for b := range ds {
		ds[b] = math.Float32bits(f16to32(binary.LittleEndian.Uint16(row[b*bb:])))
	}
	switch t {
	case IQ1S:
		return 1.0 / 8
	case IQ2XXS, IQ2XS, IQ2S:
		return 0.25 * 0.5
	case IQ3XXS:
		return 0.5 * 0.5
	}
	return 1
}

// iqCombine is one row's factors from the blocks' d: d times the row's
// activation scale times k, as float bits.
func iqCombine(ds []uint32, k float32, bs []tensai.Float, dsc []uint32) {
	for b := range bs {
		dsc[b] = math.Float32bits(math.Float32frombits(ds[b]) * bs[b] * k)
	}
}

func factor(bits uint32) archsimd.Float32x8 {
	return archsimd.BroadcastUint32x8(bits).AsFloat32x8()
}

// iqDecodeBlk decodes one block of type t into d.
func iqDecodeBlk(t uint32, blk []byte, d *iqBlk) {
	switch t {
	case IQ1S:
		iqDecIQ1S(blk, d)
	case IQ1M:
		iqDecIQ1M(blk, d)
	case IQ2XXS:
		iqDecIQ2XXS(blk, d)
	case IQ2XS:
		iqDecIQ2XS(blk, d)
	case IQ2S:
		iqDecIQ2S(blk, d)
	case IQ3XXS:
		iqDecIQ3XXS(blk, d)
	case IQ3S:
		iqDecIQ3S(blk, d)
	case IQ4XS:
		iqDecIQ4XS(blk, d)
	}
}

// u64x4 gathers four codebook words into one vector.
func u64x4(a, b, c, d uint64) archsimd.Uint64x4 {
	return archsimd.Uint64x4{}.SetLo(archsimd.Uint64x2{}.SetElem(0, a).SetElem(1, b)).
		SetHi(archsimd.Uint64x2{}.SetElem(0, c).SetElem(1, d))
}

// scale16 is s in every int16 lane.
func scale16(s int32) archsimd.Int16x16 { return archsimd.BroadcastInt16x16(int16(s)) }

// lanes16 is a in the low eight int16 lanes - the four low int32 lanes
// VPMADDWD leaves - and b in the high eight.
func lanes16(a, b int32) archsimd.Int16x16 {
	return archsimd.Int16x16{}.SetLo(archsimd.BroadcastInt16x8(int16(a))).SetHi(archsimd.BroadcastInt16x8(int16(b)))
}

// Sign bits, one per weight, widen in the vector unit instead of through
// a table per byte: the four bytes of a sub-block's 32 bits go to every
// dword, VPSHUFB gives each output byte the byte its weight's bit is in,
// and a compare against that bit turns it into -1, which an OR with +1
// leaves alone and makes +1 of everything else.
var (
	signShuf = [32]int8{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
		2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3}
	signSel = [32]uint8{1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
		1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128}
)

// signs32 is the VPSIGNB multipliers of 32 sign bits, bit j for weight j.
func signs32(bits uint32, shuf archsimd.Int8x32, sel archsimd.Uint8x32, one archsimd.Int8x32) archsimd.Int8x32 {
	v := archsimd.BroadcastUint32x8(bits).AsUint8x32().PermuteOrZeroGrouped(shuf).And(sel)
	return v.Equal(sel).ToInt8x32().Or(one)
}

// ks4 is four 7-bit sign codes of the IQ2/IQ3_XXS formats as the 32 sign
// bits they stand for.
func ks4(a, b, c, d uint32) uint32 {
	k := &iqtab.KSignsIQ2XS
	return uint32(k[a&127]) | uint32(k[b&127])<<8 | uint32(k[c&127])<<16 | uint32(k[d&127])<<24
}

// iq1Weights turns four IQ1 codebook entries into 8g, then adds the
// per-group ±1 in delta, giving the exact integers 8(g±1/8).
func iq1Weights(g, delta archsimd.Uint64x4, m archsimd.Uint8x32) archsimd.Int8x32 {
	v := g.AsUint16x16().ShiftAllLeft(3).AsUint8x32().And(m).AsInt8x32()
	return v.Add(delta.AsInt8x32())
}

const (
	plus8  = 0x0101010101010101
	minus8 = 0xffffffffffffffff
)

// The formats whose decoded weights are signed integers w rather than a
// magnitude and its signs give |w| and w, which VPSIGNB and VPMADDUBSW
// turn back into w times the activations.

func iqDecIQ1S(blk []byte, d *iqBlk) {
	blk = blk[:50]
	m := archsimd.BroadcastUint8x32(0xf8)
	for ib := 0; ib < 8; ib++ {
		qh := binary.LittleEndian.Uint16(blk[34+2*ib:])
		q := blk[2+4*ib : 6+4*ib]
		g := u64x4(iqtab.IQ1SGrid[(uint16(q[0])|qh<<8&0x700)&2047],
			iqtab.IQ1SGrid[(uint16(q[1])|qh<<5&0x700)&2047],
			iqtab.IQ1SGrid[(uint16(q[2])|qh<<2&0x700)&2047],
			iqtab.IQ1SGrid[(uint16(q[3])|qh>>1&0x700)&2047])
		delta := uint64(plus8)
		if qh&0x8000 != 0 {
			delta = minus8
		}
		w := iq1Weights(g, archsimd.BroadcastUint64x4(delta), m)
		d.mag[ib], d.sgn[ib], d.sc[ib] = w.Abs().AsUint8x32(), w, scale16(int32(2*(qh>>12&7)+1))
	}
}

func iqDecIQ1M(blk []byte, d *iqBlk) {
	blk = blk[:56]
	m := archsimd.BroadcastUint8x32(0xf8)
	sign := func(bit uint16) uint64 {
		if bit != 0 {
			return minus8
		}
		return plus8
	}
	for ib := 0; ib < 8; ib++ {
		q := blk[4*ib : 4*ib+4]
		h0, h1 := uint16(blk[32+2*ib]), uint16(blk[33+2*ib])
		g := u64x4(iqtab.IQ1SGrid[(uint16(q[0])|h0<<8&0x700)&2047],
			iqtab.IQ1SGrid[(uint16(q[1])|h0<<4&0x700)&2047],
			iqtab.IQ1SGrid[(uint16(q[2])|h1<<8&0x700)&2047],
			iqtab.IQ1SGrid[(uint16(q[3])|h1<<4&0x700)&2047])
		delta := u64x4(sign(h0&0x08), sign(h0&0x80), sign(h1&0x08), sign(h1&0x80))
		w := iq1Weights(g, delta, m)
		s := int32(binary.LittleEndian.Uint16(blk[48+2*(ib/2):]) >> (6 * (ib % 2)))
		d.mag[ib], d.sgn[ib], d.sc[ib] = w.Abs().AsUint8x32(), w, lanes16(2*(s&7)+1, 2*(s>>3&7)+1)
	}
}

func iqDecIQ2XXS(blk []byte, d *iqBlk) {
	blk = blk[:66]
	shuf, sel, one := simd.LoadI8x32(signShuf[:]), simd.LoadU8x32(signSel[:]), archsimd.BroadcastInt8x32(1)
	g := &iqtab.IQ2XXSGrid
	for ib := 0; ib < 8; ib++ {
		q := blk[2+8*ib : 10+8*ib]
		aux := binary.LittleEndian.Uint32(q[4:])
		d.mag[ib] = u64x4(g[q[0]], g[q[1]], g[q[2]], g[q[3]]).AsUint8x32()
		d.sgn[ib] = signs32(ks4(aux, aux>>7, aux>>14, aux>>21), shuf, sel, one)
		d.sc[ib] = scale16(int32(2*(aux>>28) + 1))
	}
}

func iqDecIQ2XS(blk []byte, d *iqBlk) {
	blk = blk[:74]
	shuf, sel, one := simd.LoadI8x32(signShuf[:]), simd.LoadU8x32(signSel[:]), archsimd.BroadcastInt8x32(1)
	g := &iqtab.IQ2XSGrid
	for ib := 0; ib < 8; ib++ {
		q := blk[2+8*ib : 10+8*ib]
		v0 := uint32(binary.LittleEndian.Uint16(q))
		v1 := uint32(binary.LittleEndian.Uint16(q[2:]))
		v2 := uint32(binary.LittleEndian.Uint16(q[4:]))
		v3 := uint32(binary.LittleEndian.Uint16(q[6:]))
		d.mag[ib] = u64x4(g[v0&511], g[v1&511], g[v2&511], g[v3&511]).AsUint8x32()
		d.sgn[ib] = signs32(ks4(v0>>9, v1>>9, v2>>9, v3>>9), shuf, sel, one)
		sc := int32(blk[66+ib])
		d.sc[ib] = lanes16(2*(sc&15)+1, 2*(sc>>4)+1)
	}
}

func iqDecIQ2S(blk []byte, d *iqBlk) {
	blk = blk[:82]
	shuf, sel, one := simd.LoadI8x32(signShuf[:]), simd.LoadU8x32(signSel[:]), archsimd.BroadcastInt8x32(1)
	g := &iqtab.IQ2SGrid
	for ib := 0; ib < 8; ib++ {
		q := blk[2+4*ib : 6+4*ib]
		qh := uint32(blk[66+ib])
		d.mag[ib] = u64x4(g[(uint32(q[0])|qh<<8&0x300)&1023], g[(uint32(q[1])|qh<<6&0x300)&1023],
			g[(uint32(q[2])|qh<<4&0x300)&1023], g[(uint32(q[3])|qh<<2&0x300)&1023]).AsUint8x32()
		d.sgn[ib] = signs32(binary.LittleEndian.Uint32(blk[34+4*ib:]), shuf, sel, one)
		sc := int32(blk[74+ib])
		d.sc[ib] = lanes16(2*(sc&15)+1, 2*(sc>>4)+1)
	}
}

func iqDecIQ3XXS(blk []byte, d *iqBlk) {
	blk = blk[:98]
	shuf, sel, one := simd.LoadI8x32(signShuf[:]), simd.LoadU8x32(signSel[:]), archsimd.BroadcastInt8x32(1)
	g := &iqtab.IQ3XXSGrid
	for ib := 0; ib < 8; ib++ {
		q := blk[2+8*ib : 10+8*ib]
		aux := binary.LittleEndian.Uint32(blk[66+4*ib:])
		d.mag[ib] = u64x4(uint64(g[q[0]])|uint64(g[q[1]])<<32, uint64(g[q[2]])|uint64(g[q[3]])<<32,
			uint64(g[q[4]])|uint64(g[q[5]])<<32, uint64(g[q[6]])|uint64(g[q[7]])<<32).AsUint8x32()
		d.sgn[ib] = signs32(ks4(aux, aux>>7, aux>>14, aux>>21), shuf, sel, one)
		d.sc[ib] = scale16(int32(2*(aux>>28) + 1))
	}
}

// IQ3_S's 9-bit codebook indices keep their top bits apart, eight to a
// byte; the vector unit merges them sixteen at a time - each top bit,
// masked out of a broadcast of its byte, times the power of two that
// moves it to bit 8 - before the lookups read them back.
var (
	idxBit = [16]uint16{1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128}
	idxMul = [16]uint16{256, 128, 64, 32, 16, 8, 4, 2, 256, 128, 64, 32, 16, 8, 4, 2}
)

func iqDecIQ3S(blk []byte, d *iqBlk) {
	blk = blk[:110]
	var idx [64]uint16
	bit, mul := simd.LoadU16x16(idxBit[:]), simd.LoadU16x16(idxMul[:])
	for h := 0; h < 4; h++ {
		lo := simd.LoadU8x16(blk[2+16*h:]).ExtendToUint16()
		hi := archsimd.Uint16x16{}.SetLo(archsimd.BroadcastUint16x8(uint16(blk[66+2*h]))).
			SetHi(archsimd.BroadcastUint16x8(uint16(blk[67+2*h])))
		simd.StoreU16x16(lo.Or(hi.And(bit).Mul(mul)), idx[16*h:])
	}
	shuf, sel, one := simd.LoadI8x32(signShuf[:]), simd.LoadU8x32(signSel[:]), archsimd.BroadcastInt8x32(1)
	g := &iqtab.IQ3SGrid
	for ib := 0; ib < 8; ib++ {
		i := idx[8*ib : 8*ib+8]
		d.mag[ib] = u64x4(uint64(g[i[0]&511])|uint64(g[i[1]&511])<<32, uint64(g[i[2]&511])|uint64(g[i[3]&511])<<32,
			uint64(g[i[4]&511])|uint64(g[i[5]&511])<<32, uint64(g[i[6]&511])|uint64(g[i[7]&511])<<32).AsUint8x32()
		d.sgn[ib] = signs32(binary.LittleEndian.Uint32(blk[74+4*ib:]), shuf, sel, one)
		d.sc[ib] = scale16(1 + 2*int32(blk[106+ib/2]>>(4*(ib%2))&15))
	}
}

// iq4Table is the IQ4_NL codebook in both 128-bit lanes, for VPSHUFB.
var iq4Table = func() (t [32]int8) {
	copy(t[:16], iqtab.IQ4NL[:])
	copy(t[16:], iqtab.IQ4NL[:])
	return t
}()

func iqDecIQ4XS(blk []byte, d *iqBlk) {
	blk = blk[:136]
	lut := simd.LoadI8x32(iq4Table[:])
	m4 := archsimd.BroadcastUint8x16(15)
	sh := binary.LittleEndian.Uint16(blk[2:])
	for ib := 0; ib < 8; ib++ {
		v := simd.LoadU8x16(blk[8+16*ib : 24+16*ib])
		lo := v.And(m4)
		hi := v.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m4)
		idx := archsimd.Uint8x32{}.SetLo(lo).SetHi(hi).AsInt8x32()
		w := lut.PermuteOrZeroGrouped(idx)
		ls := int32(blk[4+ib/2]>>(4*(ib%2))&15) | int32(sh>>(2*ib)&3)<<4
		d.mag[ib], d.sgn[ib], d.sc[ib] = w.Abs().AsUint8x32(), w, scale16(ls-32)
	}
}
