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

// AVX2 kernels for IQMatrix, one per type, each walking a whole output's
// blocks so the call costs once per column. Every 32 weights become one
// Int8x32 and meet their 32 activations in VPMADDUBSW, which needs one
// unsigned operand: the codebook magnitudes are that operand as they
// stand, and their signs move onto the activations with VPSIGNB, the way
// llama.cpp's kernels do it. A VPMADDWD against ones then leaves eight
// int32 lanes of four weights each, and each lane takes its float factor
// there, which is how the formats with a scale per 16 weights cost
// nothing extra.
//
// No scalar float arithmetic happens between vector instructions: Go
// compiles it to legacy SSE, which with the upper halves of the ymm
// registers live merges into them and chains every iteration behind the
// last (it cost a factor of fifteen here). Each block's float factor is
// therefore computed in a scalar pass first, after a VZEROUPPER, and the
// vector loop reads it back as bits; sub-block scales stay integers until
// a vector conversion.

func iqCol(t uint32, row []byte, bb int, xs []int8, bs []tensai.Float, dsc []uint32) tensai.Float {
	if !simd.HasAVX2 {
		return iqColGeneric(t, row, bb, xs, bs)
	}
	archsimd.ClearAVXUpperBits()
	iqFactors(t, row, bb, bs, dsc)
	nb := len(bs)
	var acc archsimd.Float32x8
	switch t {
	case IQ1S:
		acc = iqColIQ1S(row, xs, dsc[:nb])
	case IQ1M:
		acc = iqColIQ1M(row, xs, dsc[:nb])
	case IQ2XXS:
		acc = iqColIQ2XXS(row, xs, dsc[:nb])
	case IQ2XS:
		acc = iqColIQ2XS(row, xs, dsc[:nb])
	case IQ2S:
		acc = iqColIQ2S(row, xs, dsc[:nb])
	case IQ3XXS:
		acc = iqColIQ3XXS(row, xs, dsc[:nb])
	case IQ3S:
		acc = iqColIQ3S(row, xs, dsc[:nb])
	case IQ4XS:
		acc = iqColIQ4XS(row, xs, dsc[:nb])
	}
	return iqSum(acc)
}

// iqSum adds the eight lanes the way every kernel's result is read.
func iqSum(acc archsimd.Float32x8) tensai.Float {
	var s [8]float32
	simd.StoreF32x8(acc, s[:])
	archsimd.ClearAVXUpperBits()
	return (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7])
}

// iqCol4 is iqCol for four activation rows at once. A prompt's rows all
// meet the same weights, and decoding them - the codebook lookups and
// the sign tables, most of what a column costs - is the same work for
// each row, so every 32 weights decode once here and go to all four.
// Each row's arithmetic is iqCol's, in the same order, so the results
// match it bit for bit.
func iqCol4(t uint32, row []byte, bb int, xs *[4][]int8, bs *[4][]tensai.Float, dsc *[4][]uint32, out *[4]tensai.Float) {
	if !simd.HasAVX2 {
		for r := range 4 {
			out[r] = iqColGeneric(t, row, bb, xs[r], bs[r])
		}
		return
	}
	archsimd.ClearAVXUpperBits()
	nb := len(bs[0])
	// The blocks' d decode once, into row 0's scratch, which takes its own
	// factors last.
	k := iqScales(t, row, bb, dsc[0][:nb])
	for r := 3; r >= 0; r-- {
		iqCombine(dsc[0], k, bs[r], dsc[r])
	}
	x0, x1, x2, x3 := xs[0], xs[1], xs[2], xs[3]
	d0, d1, d2, d3 := dsc[0][:nb], dsc[1][:nb], dsc[2][:nb], dsc[3][:nb]
	ones := archsimd.BroadcastInt16x16(1)
	var a0, a1, a2, a3 archsimd.Float32x8
	for b := 0; b < nb; b++ {
		blk := row[b*bb : b*bb+bb]
		var p0, p1, p2, p3 archsimd.Float32x8
		for ib := 0; ib < 8; ib++ {
			mag, sg, sc := iqSub(t, blk, ib)
			o := 256*b + 32*ib
			p0 = dotMag(mag, simd.MulSignI8x32(simd.LoadI8x32(x0[o:]), sg), ones).ConvertToFloat32().MulAdd(sc, p0)
			p1 = dotMag(mag, simd.MulSignI8x32(simd.LoadI8x32(x1[o:]), sg), ones).ConvertToFloat32().MulAdd(sc, p1)
			p2 = dotMag(mag, simd.MulSignI8x32(simd.LoadI8x32(x2[o:]), sg), ones).ConvertToFloat32().MulAdd(sc, p2)
			p3 = dotMag(mag, simd.MulSignI8x32(simd.LoadI8x32(x3[o:]), sg), ones).ConvertToFloat32().MulAdd(sc, p3)
		}
		a0 = p0.MulAdd(factor(d0[b]), a0)
		a1 = p1.MulAdd(factor(d1[b]), a1)
		a2 = p2.MulAdd(factor(d2[b]), a2)
		a3 = p3.MulAdd(factor(d3[b]), a3)
	}
	out[0] = iqSum(a0)
	out[1] = iqSum(a1)
	out[2] = iqSum(a2)
	out[3] = iqSum(a3)
}

// iqSub decodes sub-block ib of blk the way the type's iqCol kernel does:
// the unsigned magnitudes, what moves the weights' signs onto the
// activations, and the sub-scale per lane. The formats the kernels dot as
// signed weights w give |w| and w, which is what dotSigned does with them.
func iqSub(t uint32, blk []byte, ib int) (archsimd.Uint8x32, archsimd.Int8x32, archsimd.Float32x8) {
	switch t {
	case IQ1S:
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
		w := iq1Weights(g, archsimd.BroadcastUint64x4(delta), archsimd.BroadcastUint8x32(0xf8))
		return w.Abs().AsUint8x32(), w, scale(int32(2*(qh>>12&7) + 1))
	case IQ1M:
		sign := func(bit uint16) uint64 {
			if bit != 0 {
				return minus8
			}
			return plus8
		}
		q := blk[4*ib : 4*ib+4]
		h0, h1 := uint16(blk[32+2*ib]), uint16(blk[33+2*ib])
		g := u64x4(iqtab.IQ1SGrid[(uint16(q[0])|h0<<8&0x700)&2047],
			iqtab.IQ1SGrid[(uint16(q[1])|h0<<4&0x700)&2047],
			iqtab.IQ1SGrid[(uint16(q[2])|h1<<8&0x700)&2047],
			iqtab.IQ1SGrid[(uint16(q[3])|h1<<4&0x700)&2047])
		delta := u64x4(sign(h0&0x08), sign(h0&0x80), sign(h1&0x08), sign(h1&0x80))
		w := iq1Weights(g, delta, archsimd.BroadcastUint8x32(0xf8))
		s := int32(binary.LittleEndian.Uint16(blk[48+2*(ib/2):]) >> (6 * (ib % 2)))
		return w.Abs().AsUint8x32(), w, lanes(2*(s&7)+1, 2*(s>>3&7)+1)
	case IQ2XXS:
		q := blk[2+8*ib : 10+8*ib]
		aux := binary.LittleEndian.Uint32(q[4:])
		mag := u64x4(iqtab.IQ2XXSGrid[q[0]], iqtab.IQ2XXSGrid[q[1]], iqtab.IQ2XXSGrid[q[2]], iqtab.IQ2XXSGrid[q[3]])
		sg := u64x4(iqtab.Sign64[iqtab.KSignsIQ2XS[aux&127]], iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>7&127]],
			iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>14&127]], iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>21&127]])
		return mag.AsUint8x32(), sg.AsInt8x32(), scale(int32(2*(aux>>28) + 1))
	case IQ2XS:
		q := blk[2+8*ib : 10+8*ib]
		v0 := binary.LittleEndian.Uint16(q)
		v1 := binary.LittleEndian.Uint16(q[2:])
		v2 := binary.LittleEndian.Uint16(q[4:])
		v3 := binary.LittleEndian.Uint16(q[6:])
		mag := u64x4(iqtab.IQ2XSGrid[v0&511], iqtab.IQ2XSGrid[v1&511], iqtab.IQ2XSGrid[v2&511], iqtab.IQ2XSGrid[v3&511])
		sg := u64x4(iqtab.Sign64[iqtab.KSignsIQ2XS[v0>>9]], iqtab.Sign64[iqtab.KSignsIQ2XS[v1>>9]],
			iqtab.Sign64[iqtab.KSignsIQ2XS[v2>>9]], iqtab.Sign64[iqtab.KSignsIQ2XS[v3>>9]])
		sc := int32(blk[66+ib])
		return mag.AsUint8x32(), sg.AsInt8x32(), lanes(2*(sc&15)+1, 2*(sc>>4)+1)
	case IQ2S:
		q := blk[2+4*ib : 6+4*ib]
		sb := blk[34+4*ib : 38+4*ib]
		qh := uint16(blk[66+ib])
		mag := u64x4(iqtab.IQ2SGrid[(uint16(q[0])|qh<<8&0x300)&1023], iqtab.IQ2SGrid[(uint16(q[1])|qh<<6&0x300)&1023],
			iqtab.IQ2SGrid[(uint16(q[2])|qh<<4&0x300)&1023], iqtab.IQ2SGrid[(uint16(q[3])|qh<<2&0x300)&1023])
		sg := u64x4(iqtab.Sign64[sb[0]], iqtab.Sign64[sb[1]], iqtab.Sign64[sb[2]], iqtab.Sign64[sb[3]])
		sc := int32(blk[74+ib])
		return mag.AsUint8x32(), sg.AsInt8x32(), lanes(2*(sc&15)+1, 2*(sc>>4)+1)
	case IQ3XXS:
		g := func(a, b uint8) uint64 { return uint64(iqtab.IQ3XXSGrid[a]) | uint64(iqtab.IQ3XXSGrid[b])<<32 }
		q := blk[2+8*ib : 10+8*ib]
		aux := binary.LittleEndian.Uint32(blk[66+4*ib:])
		mag := u64x4(g(q[0], q[1]), g(q[2], q[3]), g(q[4], q[5]), g(q[6], q[7]))
		sg := u64x4(iqtab.Sign64[iqtab.KSignsIQ2XS[aux&127]], iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>7&127]],
			iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>14&127]], iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>21&127]])
		return mag.AsUint8x32(), sg.AsInt8x32(), scale(int32(2*(aux>>28) + 1))
	case IQ3S:
		g := func(a, b uint16) uint64 { return uint64(iqtab.IQ3SGrid[a&511]) | uint64(iqtab.IQ3SGrid[b&511])<<32 }
		q := blk[2+8*ib : 10+8*ib]
		sb := blk[74+4*ib : 78+4*ib]
		qh := uint16(blk[66+ib])
		mag := u64x4(g(uint16(q[0])|qh<<8&256, uint16(q[1])|qh<<7&256),
			g(uint16(q[2])|qh<<6&256, uint16(q[3])|qh<<5&256),
			g(uint16(q[4])|qh<<4&256, uint16(q[5])|qh<<3&256),
			g(uint16(q[6])|qh<<2&256, uint16(q[7])|qh<<1&256))
		sg := u64x4(iqtab.Sign64[sb[0]], iqtab.Sign64[sb[1]], iqtab.Sign64[sb[2]], iqtab.Sign64[sb[3]])
		sc := int32(blk[106+ib/2] >> (4 * (ib % 2)) & 15)
		return mag.AsUint8x32(), sg.AsInt8x32(), scale(1 + 2*sc)
	default: // IQ4XS
		m4 := archsimd.BroadcastUint8x16(15)
		v := simd.LoadU8x16(blk[8+16*ib : 24+16*ib])
		lo := v.And(m4)
		hi := v.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m4)
		idx := archsimd.Uint8x32{}.SetLo(lo).SetHi(hi).AsInt8x32()
		w := simd.LoadI8x32(iq4Table[:]).PermuteOrZeroGrouped(idx)
		sh := binary.LittleEndian.Uint16(blk[2:])
		ls := int32(blk[4+ib/2]>>(4*(ib%2))&15) | int32(sh>>(2*ib)&3)<<4
		return w.Abs().AsUint8x32(), w, scale(ls - 32)
	}
}

// iqFactors is the scalar pass ahead of a kernel: each block's d times its
// activation scale, times the constant the integer sub-scales leave out,
// as float bits in dsc. It runs with the upper halves of the ymm
// registers clear (see above).
func iqFactors(t uint32, row []byte, bb int, bs []tensai.Float, dsc []uint32) {
	// dsc holds the blocks' d first; each is read before it is replaced.
	k := iqScales(t, row, bb, dsc[:len(bs)])
	iqCombine(dsc, k, bs, dsc)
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

// iqCombine is one row's dsc from the blocks' d; dsc may be ds itself.
func iqCombine(ds []uint32, k float32, bs []tensai.Float, dsc []uint32) {
	for b := range bs {
		dsc[b] = math.Float32bits(math.Float32frombits(ds[b]) * bs[b] * k)
	}
}

// u64x4 gathers four codebook words into one vector.
func u64x4(a, b, c, d uint64) archsimd.Uint64x4 {
	return archsimd.Uint64x4{}.SetLo(archsimd.Uint64x2{}.SetElem(0, a).SetElem(1, b)).
		SetHi(archsimd.Uint64x2{}.SetElem(0, c).SetElem(1, d))
}

// lanes converts integer scales to floats, a in the four low lanes and b
// in the four high ones.
func lanes(a, b int32) archsimd.Float32x8 {
	return archsimd.Int32x8{}.SetLo(archsimd.BroadcastInt32x4(a)).SetHi(archsimd.BroadcastInt32x4(b)).ConvertToFloat32()
}

func scale(s int32) archsimd.Float32x8 {
	return archsimd.BroadcastInt32x8(s).ConvertToFloat32()
}

func factor(bits uint32) archsimd.Float32x8 {
	return archsimd.BroadcastUint32x8(bits).AsFloat32x8()
}

// dotMag is the lane sums of unsigned magnitudes against activations
// already carrying the weights' signs.
func dotMag(mag archsimd.Uint8x32, x archsimd.Int8x32, ones archsimd.Int16x16) archsimd.Int32x8 {
	return mag.DotProductPairsSaturated(x).DotProductPairs(ones)
}

// dotSigned is the lane sums of signed weights against activations.
func dotSigned(w, x archsimd.Int8x32, ones archsimd.Int16x16) archsimd.Int32x8 {
	return w.Abs().AsUint8x32().DotProductPairsSaturated(simd.MulSignI8x32(x, w)).DotProductPairs(ones)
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

func iqColIQ1S(row []byte, xs []int8, dsc []uint32) archsimd.Float32x8 {
	ones := archsimd.BroadcastInt16x16(1)
	m := archsimd.BroadcastUint8x32(0xf8)
	var acc archsimd.Float32x8
	for b := range dsc {
		blk := row[b*50 : b*50+50]
		var part archsimd.Float32x8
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
			x := simd.LoadI8x32(xs[256*b+32*ib:])
			part = dotSigned(w, x, ones).ConvertToFloat32().MulAdd(scale(int32(2*(qh>>12&7)+1)), part)
		}
		acc = part.MulAdd(factor(dsc[b]), acc)
	}
	return acc
}

func iqColIQ1M(row []byte, xs []int8, dsc []uint32) archsimd.Float32x8 {
	ones := archsimd.BroadcastInt16x16(1)
	m := archsimd.BroadcastUint8x32(0xf8)
	sign := func(bit uint16) uint64 {
		if bit != 0 {
			return minus8
		}
		return plus8
	}
	var acc archsimd.Float32x8
	for b := range dsc {
		blk := row[b*56 : b*56+56]
		var part archsimd.Float32x8
		for ib := 0; ib < 8; ib++ {
			q := blk[4*ib : 4*ib+4]
			h0, h1 := uint16(blk[32+2*ib]), uint16(blk[33+2*ib])
			g := u64x4(iqtab.IQ1SGrid[(uint16(q[0])|h0<<8&0x700)&2047],
				iqtab.IQ1SGrid[(uint16(q[1])|h0<<4&0x700)&2047],
				iqtab.IQ1SGrid[(uint16(q[2])|h1<<8&0x700)&2047],
				iqtab.IQ1SGrid[(uint16(q[3])|h1<<4&0x700)&2047])
			delta := u64x4(sign(h0&0x08), sign(h0&0x80), sign(h1&0x08), sign(h1&0x80))
			w := iq1Weights(g, delta, m)
			x := simd.LoadI8x32(xs[256*b+32*ib:])
			s := int32(binary.LittleEndian.Uint16(blk[48+2*(ib/2):]) >> (6 * (ib % 2)))
			part = dotSigned(w, x, ones).ConvertToFloat32().MulAdd(lanes(2*(s&7)+1, 2*(s>>3&7)+1), part)
		}
		acc = part.MulAdd(factor(dsc[b]), acc)
	}
	return acc
}

func iqColIQ2XXS(row []byte, xs []int8, dsc []uint32) archsimd.Float32x8 {
	ones := archsimd.BroadcastInt16x16(1)
	var acc archsimd.Float32x8
	for b := range dsc {
		blk := row[b*66 : b*66+66]
		var part archsimd.Float32x8
		for ib := 0; ib < 8; ib++ {
			q := blk[2+8*ib : 10+8*ib]
			aux := binary.LittleEndian.Uint32(q[4:])
			mag := u64x4(iqtab.IQ2XXSGrid[q[0]], iqtab.IQ2XXSGrid[q[1]], iqtab.IQ2XXSGrid[q[2]], iqtab.IQ2XXSGrid[q[3]])
			sg := u64x4(iqtab.Sign64[iqtab.KSignsIQ2XS[aux&127]], iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>7&127]],
				iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>14&127]], iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>21&127]])
			x := simd.MulSignI8x32(simd.LoadI8x32(xs[256*b+32*ib:]), sg.AsInt8x32())
			part = dotMag(mag.AsUint8x32(), x, ones).ConvertToFloat32().MulAdd(scale(int32(2*(aux>>28)+1)), part)
		}
		acc = part.MulAdd(factor(dsc[b]), acc)
	}
	return acc
}

func iqColIQ2XS(row []byte, xs []int8, dsc []uint32) archsimd.Float32x8 {
	ones := archsimd.BroadcastInt16x16(1)
	var acc archsimd.Float32x8
	for b := range dsc {
		blk := row[b*74 : b*74+74]
		var part archsimd.Float32x8
		for ib := 0; ib < 8; ib++ {
			q := blk[2+8*ib : 10+8*ib]
			v0 := binary.LittleEndian.Uint16(q)
			v1 := binary.LittleEndian.Uint16(q[2:])
			v2 := binary.LittleEndian.Uint16(q[4:])
			v3 := binary.LittleEndian.Uint16(q[6:])
			mag := u64x4(iqtab.IQ2XSGrid[v0&511], iqtab.IQ2XSGrid[v1&511], iqtab.IQ2XSGrid[v2&511], iqtab.IQ2XSGrid[v3&511])
			sg := u64x4(iqtab.Sign64[iqtab.KSignsIQ2XS[v0>>9]], iqtab.Sign64[iqtab.KSignsIQ2XS[v1>>9]],
				iqtab.Sign64[iqtab.KSignsIQ2XS[v2>>9]], iqtab.Sign64[iqtab.KSignsIQ2XS[v3>>9]])
			x := simd.MulSignI8x32(simd.LoadI8x32(xs[256*b+32*ib:]), sg.AsInt8x32())
			sc := int32(blk[66+ib])
			part = dotMag(mag.AsUint8x32(), x, ones).ConvertToFloat32().MulAdd(lanes(2*(sc&15)+1, 2*(sc>>4)+1), part)
		}
		acc = part.MulAdd(factor(dsc[b]), acc)
	}
	return acc
}

func iqColIQ2S(row []byte, xs []int8, dsc []uint32) archsimd.Float32x8 {
	ones := archsimd.BroadcastInt16x16(1)
	var acc archsimd.Float32x8
	for b := range dsc {
		blk := row[b*82 : b*82+82]
		var part archsimd.Float32x8
		for ib := 0; ib < 8; ib++ {
			q := blk[2+4*ib : 6+4*ib]
			sb := blk[34+4*ib : 38+4*ib]
			qh := uint16(blk[66+ib])
			mag := u64x4(iqtab.IQ2SGrid[(uint16(q[0])|qh<<8&0x300)&1023], iqtab.IQ2SGrid[(uint16(q[1])|qh<<6&0x300)&1023],
				iqtab.IQ2SGrid[(uint16(q[2])|qh<<4&0x300)&1023], iqtab.IQ2SGrid[(uint16(q[3])|qh<<2&0x300)&1023])
			sg := u64x4(iqtab.Sign64[sb[0]], iqtab.Sign64[sb[1]], iqtab.Sign64[sb[2]], iqtab.Sign64[sb[3]])
			x := simd.MulSignI8x32(simd.LoadI8x32(xs[256*b+32*ib:]), sg.AsInt8x32())
			sc := int32(blk[74+ib])
			part = dotMag(mag.AsUint8x32(), x, ones).ConvertToFloat32().MulAdd(lanes(2*(sc&15)+1, 2*(sc>>4)+1), part)
		}
		acc = part.MulAdd(factor(dsc[b]), acc)
	}
	return acc
}

func iqColIQ3XXS(row []byte, xs []int8, dsc []uint32) archsimd.Float32x8 {
	ones := archsimd.BroadcastInt16x16(1)
	g := func(a, b uint8) uint64 { return uint64(iqtab.IQ3XXSGrid[a]) | uint64(iqtab.IQ3XXSGrid[b])<<32 }
	var acc archsimd.Float32x8
	for b := range dsc {
		blk := row[b*98 : b*98+98]
		var part archsimd.Float32x8
		for ib := 0; ib < 8; ib++ {
			q := blk[2+8*ib : 10+8*ib]
			aux := binary.LittleEndian.Uint32(blk[66+4*ib:])
			mag := u64x4(g(q[0], q[1]), g(q[2], q[3]), g(q[4], q[5]), g(q[6], q[7]))
			sg := u64x4(iqtab.Sign64[iqtab.KSignsIQ2XS[aux&127]], iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>7&127]],
				iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>14&127]], iqtab.Sign64[iqtab.KSignsIQ2XS[aux>>21&127]])
			x := simd.MulSignI8x32(simd.LoadI8x32(xs[256*b+32*ib:]), sg.AsInt8x32())
			part = dotMag(mag.AsUint8x32(), x, ones).ConvertToFloat32().MulAdd(scale(int32(2*(aux>>28)+1)), part)
		}
		acc = part.MulAdd(factor(dsc[b]), acc)
	}
	return acc
}

func iqColIQ3S(row []byte, xs []int8, dsc []uint32) archsimd.Float32x8 {
	ones := archsimd.BroadcastInt16x16(1)
	g := func(a, b uint16) uint64 { return uint64(iqtab.IQ3SGrid[a&511]) | uint64(iqtab.IQ3SGrid[b&511])<<32 }
	var acc archsimd.Float32x8
	for b := range dsc {
		blk := row[b*110 : b*110+110]
		var part archsimd.Float32x8
		for ib := 0; ib < 8; ib++ {
			q := blk[2+8*ib : 10+8*ib]
			sb := blk[74+4*ib : 78+4*ib]
			qh := uint16(blk[66+ib])
			mag := u64x4(g(uint16(q[0])|qh<<8&256, uint16(q[1])|qh<<7&256),
				g(uint16(q[2])|qh<<6&256, uint16(q[3])|qh<<5&256),
				g(uint16(q[4])|qh<<4&256, uint16(q[5])|qh<<3&256),
				g(uint16(q[6])|qh<<2&256, uint16(q[7])|qh<<1&256))
			sg := u64x4(iqtab.Sign64[sb[0]], iqtab.Sign64[sb[1]], iqtab.Sign64[sb[2]], iqtab.Sign64[sb[3]])
			x := simd.MulSignI8x32(simd.LoadI8x32(xs[256*b+32*ib:]), sg.AsInt8x32())
			sc := int32(blk[106+ib/2] >> (4 * (ib % 2)) & 15)
			part = dotMag(mag.AsUint8x32(), x, ones).ConvertToFloat32().MulAdd(scale(1+2*sc), part)
		}
		acc = part.MulAdd(factor(dsc[b]), acc)
	}
	return acc
}

// iq4Table is the IQ4_NL codebook in both 128-bit lanes, for VPSHUFB.
var iq4Table = func() (t [32]int8) {
	copy(t[:16], iqtab.IQ4NL[:])
	copy(t[16:], iqtab.IQ4NL[:])
	return t
}()

func iqColIQ4XS(row []byte, xs []int8, dsc []uint32) archsimd.Float32x8 {
	ones := archsimd.BroadcastInt16x16(1)
	lut := simd.LoadI8x32(iq4Table[:])
	m4 := archsimd.BroadcastUint8x16(15)
	var acc archsimd.Float32x8
	for b := range dsc {
		blk := row[b*136 : b*136+136]
		sh := binary.LittleEndian.Uint16(blk[2:])
		var part archsimd.Float32x8
		for ib := 0; ib < 8; ib++ {
			v := simd.LoadU8x16(blk[8+16*ib : 24+16*ib])
			lo := v.And(m4)
			hi := v.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m4)
			idx := archsimd.Uint8x32{}.SetLo(lo).SetHi(hi).AsInt8x32()
			w := lut.PermuteOrZeroGrouped(idx)
			x := simd.LoadI8x32(xs[256*b+32*ib:])
			ls := int32(blk[4+ib/2]>>(4*(ib%2))&15) | int32(sh>>(2*ib)&3)<<4
			part = dotSigned(w, x, ones).ConvertToFloat32().MulAdd(scale(ls-32), part)
		}
		acc = part.MulAdd(factor(dsc[b]), acc)
	}
	return acc
}
