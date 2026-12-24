package quant

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/mattn/tensai"
	"github.com/mattn/tensai/internal/iqtab"
	"github.com/mattn/tensai/internal/workpool"
)

// GGUF type ids of the i-quants IQMatrix multiplies as stored.
const (
	IQ2XXS = 16
	IQ2XS  = 17
	IQ3XXS = 18
	IQ1S   = 19
	IQ3S   = 21
	IQ2S   = 22
	IQ4XS  = 23
	IQ1M   = 29
)

// IQBlockBytes returns the size of one 256-weight block of GGUF type t,
// or 0 when IQMatrix cannot multiply it.
func IQBlockBytes(t uint32) int {
	switch t {
	case IQ1S:
		return 50
	case IQ1M:
		return 56
	case IQ2XXS:
		return 66
	case IQ2XS:
		return 74
	case IQ2S:
		return 82
	case IQ3XXS:
		return 98
	case IQ3S:
		return 110
	case IQ4XS:
		return 136
	}
	return 0
}

// IQMatrix multiplies llama.cpp i-quant weights without widening them:
// the GGUF blocks stay exactly as the file stores them, 1.56 to 4.25 bits
// a weight, and each product decodes 32 weights at a time into int8
// against 8-bit activations. Rows is the input width and Cols the output
// count, the [in, out] orientation of the other quantized matrices, but
// the storage is the file's: each output's blocks are contiguous, so a
// kernel walks one output's row of blocks along the input.
//
// A matrix is a sequence of parts, each a run of outputs in one type, so
// projections fused along the output axis keep their own encodings: an
// Unsloth dynamic mix stores q, k and v at different widths.
type IQMatrix struct {
	Rows, Cols int
	Parts      []IQPart
}

// IQPart is a run of Cols outputs stored as GGUF type Type: Cols rows of
// Rows/256 blocks each.
type IQPart struct {
	Type uint32
	Cols int
	Data []byte
}

// NewIQMatrix returns an empty matrix of input width rows, which must be
// a whole number of 256-weight blocks.
func NewIQMatrix(rows int) (*IQMatrix, error) {
	if rows <= 0 || rows%256 != 0 {
		return nil, fmt.Errorf("tensai: i-quant input width %d is not a multiple of 256", rows)
	}
	return &IQMatrix{Rows: rows}, nil
}

// Append adds cols outputs stored as GGUF type t; data is their blocks
// in the file's order and is kept, not copied.
func (q *IQMatrix) Append(t uint32, cols int, data []byte) error {
	bb := IQBlockBytes(t)
	if bb == 0 {
		return fmt.Errorf("tensai: GGUF type %d is not an i-quant IQMatrix multiplies", t)
	}
	if want := cols * q.Rows / 256 * bb; len(data) != want {
		return fmt.Errorf("tensai: i-quant part of %d outputs holds %d bytes, want %d", cols, len(data), want)
	}
	q.Parts = append(q.Parts, IQPart{Type: t, Cols: cols, Data: data})
	q.Cols += cols
	return nil
}

// Bytes is the weight storage the matrix holds.
func (q *IQMatrix) Bytes() int {
	n := 0
	for _, p := range q.Parts {
		n += len(p.Data)
	}
	return n
}

// iqActs quantizes an activation row to int8 in [-127, 127] with one
// scale per 256-weight block, the granularity of the weight blocks it
// meets: a block's scale then folds into the block's float factor for
// free, and an outlier channel costs precision only in its own block.
func iqActs(x []tensai.Float, xs []int8, bs []tensai.Float) {
	for b := range bs {
		blk := x[256*b : 256*b+256]
		var amax tensai.Float
		for _, v := range blk {
			amax = max(amax, tensai.Float(math.Abs(float64(v))))
		}
		if amax == 0 {
			bs[b] = 0
			clear(xs[256*b : 256*b+256])
			continue
		}
		bs[b] = amax / 127
		inv := 127 / amax
		for i, v := range blk {
			xs[256*b+i] = int8(math.Round(float64(v * inv)))
		}
	}
}

// iqDecode expands sub-block ib (0..7) of one block of type t into its
// 32 integer weights and, for each run of four, the float factor that
// scales their dot product. The integers are exact: IQ1's codebook value
// plus or minus an eighth becomes 8g±1 under a factor carrying the 1/8.
func iqDecode(t uint32, blk []byte, ib int, w *[32]int8, f *[8]float32) {
	half := func(off int) float32 { return f16to32(binary.LittleEndian.Uint16(blk[off:])) }
	fill := func(lo, hi int, v float32) {
		for i := lo; i < hi; i++ {
			f[i] = v
		}
	}
	signed := func(dst []int8, mag uint64, signs uint8) {
		for j := range dst {
			v := int8(uint8(mag >> (8 * j)))
			if signs>>j&1 != 0 {
				v = -v
			}
			dst[j] = v
		}
	}
	iq1 := func(dst []int8, idx uint16, neg bool) {
		g := iqtab.IQ1SGrid[idx]
		d := int8(1)
		if neg {
			d = -1
		}
		for j := range dst {
			dst[j] = 8*int8(g>>(8*j)) + d
		}
	}
	switch t {
	case IQ1S:
		qh := binary.LittleEndian.Uint16(blk[34+2*ib:])
		fill(0, 8, half(0)*float32(2*(qh>>12&7)+1)/8)
		for l := 0; l < 4; l++ {
			iq1(w[8*l:8*l+8], uint16(blk[2+4*ib+l])|(qh>>(3*l)&7)<<8, qh&0x8000 != 0)
		}
	case IQ1M:
		var sc [4]uint16
		for i := range sc {
			sc[i] = binary.LittleEndian.Uint16(blk[48+2*i:])
		}
		d := f16to32(sc[0]>>12 | sc[1]>>8&0x00f0 | sc[2]>>4&0x0f00 | sc[3]&0xf000)
		s := sc[ib/2] >> (6 * (ib % 2))
		fill(0, 4, d*float32(2*(s&7)+1)/8)
		fill(4, 8, d*float32(2*(s>>3&7)+1)/8)
		q := blk[4*ib:]
		h0, h1 := uint16(blk[32+2*ib]), uint16(blk[33+2*ib])
		iq1(w[0:8], uint16(q[0])|h0<<8&0x700, h0&0x08 != 0)
		iq1(w[8:16], uint16(q[1])|h0<<4&0x700, h0&0x80 != 0)
		iq1(w[16:24], uint16(q[2])|h1<<8&0x700, h1&0x08 != 0)
		iq1(w[24:32], uint16(q[3])|h1<<4&0x700, h1&0x80 != 0)
	case IQ2XXS:
		q := blk[2+8*ib:]
		aux := binary.LittleEndian.Uint32(q[4:])
		fill(0, 8, half(0)*(0.5+float32(aux>>28))*0.25)
		for l := 0; l < 4; l++ {
			signed(w[8*l:8*l+8], iqtab.IQ2XXSGrid[q[l]], iqtab.KSignsIQ2XS[aux>>(7*l)&127])
		}
	case IQ2XS:
		d, sc := half(0), blk[66+ib]
		fill(0, 4, d*(0.5+float32(sc&15))*0.25)
		fill(4, 8, d*(0.5+float32(sc>>4))*0.25)
		for l := 0; l < 4; l++ {
			v := binary.LittleEndian.Uint16(blk[2+2*(4*ib+l):])
			signed(w[8*l:8*l+8], iqtab.IQ2XSGrid[v&511], iqtab.KSignsIQ2XS[v>>9])
		}
	case IQ2S:
		d, sc := half(0), blk[74+ib]
		fill(0, 4, d*(0.5+float32(sc&15))*0.25)
		fill(4, 8, d*(0.5+float32(sc>>4))*0.25)
		qh := uint16(blk[66+ib])
		for l := 0; l < 4; l++ {
			idx := uint16(blk[2+4*ib+l]) | qh<<(8-2*l)&0x300
			signed(w[8*l:8*l+8], iqtab.IQ2SGrid[idx], blk[34+4*ib+l])
		}
	case IQ3XXS:
		q := blk[2+8*ib:]
		aux := binary.LittleEndian.Uint32(blk[66+4*ib:])
		fill(0, 8, half(0)*(0.5+float32(aux>>28))*0.5)
		for l := 0; l < 4; l++ {
			mag := uint64(iqtab.IQ3XXSGrid[q[2*l]]) | uint64(iqtab.IQ3XXSGrid[q[2*l+1]])<<32
			signed(w[8*l:8*l+8], mag, iqtab.KSignsIQ2XS[aux>>(7*l)&127])
		}
	case IQ3S:
		sc := blk[106+ib/2] >> (4 * (ib % 2)) & 15
		fill(0, 8, half(0)*float32(1+2*sc))
		q := blk[2+8*ib:]
		qh := uint16(blk[66+ib])
		for l := 0; l < 4; l++ {
			i1 := uint16(q[2*l]) | qh<<(8-2*l)&256
			i2 := uint16(q[2*l+1]) | qh<<(7-2*l)&256
			mag := uint64(iqtab.IQ3SGrid[i1]) | uint64(iqtab.IQ3SGrid[i2])<<32
			signed(w[8*l:8*l+8], mag, blk[74+4*ib+l])
		}
	case IQ4XS:
		sh := binary.LittleEndian.Uint16(blk[2:])
		ls := int(blk[4+ib/2]>>(4*(ib%2))&15) | int(sh>>(2*ib)&3)<<4
		fill(0, 8, half(0)*float32(ls-32))
		q := blk[8+16*ib:]
		for j := 0; j < 16; j++ {
			w[j] = iqtab.IQ4NL[q[j]&15]
			w[j+16] = iqtab.IQ4NL[q[j]>>4]
		}
	}
}

// iqColGeneric is the portable dot product of one output's blocks with a
// quantized activation row.
func iqColGeneric(t uint32, row []byte, bb int, xs []int8, bs []tensai.Float) tensai.Float {
	var w [32]int8
	var f [8]float32
	var sum tensai.Float
	for b := range bs {
		blk := row[b*bb:]
		var part float32
		for ib := 0; ib < 8; ib++ {
			iqDecode(t, blk, ib, &w, &f)
			x := xs[256*b+32*ib:]
			for lane := 0; lane < 8; lane++ {
				var acc int32
				for k := 4 * lane; k < 4*lane+4; k++ {
					acc += int32(w[k]) * int32(x[k])
				}
				part += float32(acc) * f[lane]
			}
		}
		sum += part * bs[b]
	}
	return sum
}

// iqCols fills out[lo:hi] for one activation row.
func (q *IQMatrix) iqCols(out []tensai.Float, xs []int8, bs []tensai.Float, lo, hi int) {
	nb := q.Rows / 256
	dsc := make([]uint32, nb)
	base := 0
	for _, p := range q.Parts {
		a, z := max(lo, base), min(hi, base+p.Cols)
		bb := IQBlockBytes(p.Type)
		rb := nb * bb
		for j := a; j < z; j++ {
			out[j] = iqCol(p.Type, p.Data[(j-base)*rb:(j-base+1)*rb], bb, xs, bs, dsc)
		}
		base += p.Cols
	}
}

// MatVec computes out = x @ Q for a single activation row.
func (q *IQMatrix) MatVec(x, out []tensai.Float) error {
	if len(x) != q.Rows || len(out) != q.Cols {
		return fmt.Errorf("tensai: i-quant matvec shape mismatch: x=%d out=%d, want %dx%d",
			len(x), len(out), q.Rows, q.Cols)
	}
	xs := make([]int8, q.Rows)
	bs := make([]tensai.Float, q.Rows/256)
	iqActs(x, xs, bs)
	if matvecWorkerCount(q.Cols, q.Rows) == 1 {
		q.iqCols(out, xs, bs, 0, q.Cols)
		return nil
	}
	// Not workpool.Run: its resident pool stops at four workers, which is
	// what the int8 and int4 matvecs need to saturate memory bandwidth.
	// The i-quant kernels are bound by their codebook lookups instead, at
	// a few GB/s a core, so they want every core: measured on a 30B model,
	// all of them decode 2.3x faster than four. A call takes milliseconds,
	// so the goroutine wake Run exists to avoid does not register.
	workpool.Bulk(q.Cols, 8, func(lo, hi int) { q.iqCols(out, xs, bs, lo, hi) })
	return nil
}

// iqCols4 fills out[lo:hi] of rows r..r+3 of a batch: xs, bs and out
// hold the whole batch, row-major.
func (q *IQMatrix) iqCols4(out []tensai.Float, xs []int8, bs []tensai.Float, r, lo, hi int) {
	nb := q.Rows / 256
	var xr [4][]int8
	var br [4][]tensai.Float
	var dsc [4][]uint32
	scratch := make([]uint32, 4*nb)
	for i := range 4 {
		xr[i] = xs[(r+i)*q.Rows : (r+i+1)*q.Rows]
		br[i] = bs[(r+i)*nb : (r+i+1)*nb]
		dsc[i] = scratch[i*nb : (i+1)*nb]
	}
	var o [4]tensai.Float
	base := 0
	for _, p := range q.Parts {
		a, z := max(lo, base), min(hi, base+p.Cols)
		bb := IQBlockBytes(p.Type)
		rb := nb * bb
		for j := a; j < z; j++ {
			iqCol4(p.Type, p.Data[(j-base)*rb:(j-base+1)*rb], bb, &xr, &br, &dsc, &o)
			for i := range 4 {
				out[(r+i)*q.Cols+j] = o[i]
			}
		}
		base += p.Cols
	}
}

// MatMul computes out = x @ Q for a batch of activation rows. Each row
// quantizes once, and every output decodes its blocks once per four rows
// (iqCol4); the rows a batch has past a multiple of four go one by one.
func (q *IQMatrix) MatMul(x, out *tensai.Matrix) error {
	if x.Cols != q.Rows || out.Rows != x.Rows || out.Cols != q.Cols {
		return fmt.Errorf("tensai: i-quant matmul shape mismatch: x %dx%d out %dx%d, want %dx%d",
			x.Rows, x.Cols, out.Rows, out.Cols, q.Rows, q.Cols)
	}
	nb := q.Rows / 256
	xs := make([]int8, x.Rows*q.Rows)
	bs := make([]tensai.Float, x.Rows*nb)
	for r := 0; r < x.Rows; r++ {
		iqActs(x.Data[r*q.Rows:(r+1)*q.Rows], xs[r*q.Rows:(r+1)*q.Rows], bs[r*nb:(r+1)*nb])
	}
	run := func(lo, hi int) {
		r := 0
		for ; r+4 <= x.Rows; r += 4 {
			q.iqCols4(out.Data, xs, bs, r, lo, hi)
		}
		for ; r < x.Rows; r++ {
			q.iqCols(out.Data[r*q.Cols:(r+1)*q.Cols], xs[r*q.Rows:(r+1)*q.Rows], bs[r*nb:(r+1)*nb], lo, hi)
		}
	}
	if matvecWorkerCount(q.Cols, q.Rows) == 1 {
		run(0, q.Cols)
		return nil
	}
	workpool.Bulk(q.Cols, 8, run)
	return nil
}

// f16to32 widens an IEEE half.
func f16to32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	man := uint32(h) & 0x3ff
	switch {
	case exp == 0 && man == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		for man&0x400 == 0 {
			man <<= 1
			exp--
		}
		exp++
		man &= 0x3ff
	case exp == 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | man<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | man<<13)
}
