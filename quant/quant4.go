package quant

import (
	"fmt"
	"math"

	"github.com/mattn/tensai"
	"github.com/mattn/tensai/internal/workpool"
)

// q4Group is the number of input rows sharing one scale. 64 keeps
// Qwen-class models accurate while halving the per-group folding work of
// the conventional 32.
const q4Group = 64

// Q4Matrix is a weight matrix quantized to 4 bits with one scale per
// (64-row group, output column). Rows are stored in interleaved quads of
// two bytes per column, tiled 32 columns at a time: tile j/32 packs its
// row quads back to back (64 bytes apiece, see Index), so a kernel
// worker sweeping a tile range streams strictly sequential memory
// instead of striding across the full row width. Each byte holds two
// rows' nibbles (low nibble first), offset-binary (0..15 encodes -8..7),
// zero rows padding the final quad. The 256-bit kernel's nibble unpack
// turns those two bytes into four consecutive u8 lanes — exactly
// QMatrix's quad layout — so the same two-instruction multiply-add chain
// takes a column four rows deep, with activations re-centered to signed
// bytes and the nibble offset folded out through per-group activation
// sums.
type Q4Matrix struct {
	Rows, Cols int
	Q          []uint8 // row quads x 2*Cols, padded for 32-byte loads
	Scale      []tensai.Float
	// ScaleMin, when non-nil, switches the per-(group, column)
	// dequantization from the symmetric offset-binary form
	// scale*(nibble-8) to the asymmetric scale*nibble - min — the form
	// GGUF's Q4_K sub-blocks carry — with Scale unused. Each entry packs
	// the pair as bfloat16 (PackScaleMin), halving what the kernels
	// stream per group next to two float32 tables. Nil keeps the
	// symmetric form.
	ScaleMin []uint32
	Group    int // input rows per scale; 0 means the default q4Group (64)
}

// PackScaleMin rounds a min-form group's scale and min to bfloat16 and
// packs them into one ScaleMin entry (scale low, min high).
func PackScaleMin(scale, min tensai.Float) uint32 {
	return uint32(bf16(scale)) | uint32(bf16(min))<<16
}

// UnpackScaleMin is the inverse of PackScaleMin.
func UnpackScaleMin(u uint32) (scale, min tensai.Float) {
	return math.Float32frombits(u << 16), math.Float32frombits(u & 0xffff0000)
}

// bf16 rounds a float32 to nearest-even bfloat16, returning the top bits.
func bf16(f tensai.Float) uint16 {
	b := math.Float32bits(f)
	return uint16((b + 0x7fff + (b >> 16 & 1)) >> 16)
}

// q4Tile is the column-tile width of the nibble layout.
const q4Tile = 32

// Index returns the position in Q of the byte carrying column j of rows
// i and i+1 (the low and the high nibble; shift by 4*(i%2)).
func (q *Q4Matrix) Index(i, j int) int {
	quads := (q.Rows + 3) / 4
	return (j/q4Tile)*quads*2*q4Tile + (i/4)*2*q4Tile + (j%q4Tile)*2 + (i%4)/2
}

// TableIndex returns the position in Scale or ScaleMin of group g,
// column j. Tables are tile-major like the nibbles — tile, then group,
// then the 32 columns — so a kernel worker's table walk is sequential.
func (q *Q4Matrix) TableIndex(g, j int) int {
	groups := (q.Rows + q.group() - 1) / q.group()
	return ((j/q4Tile)*groups+g)*q4Tile + j%q4Tile
}

// NewQ4Matrix allocates the layout for rows x cols with `group` input
// rows per scale (0 for the default 64); minForm picks the packed
// asymmetric scale/min table over the symmetric Scale. The caller fills
// Q via Index and the table it asked for.
func NewQ4Matrix(rows, cols, group int, minForm bool) *Q4Matrix {
	if group == 0 {
		group = q4Group
	}
	quads := (rows + 3) / 4
	groups := (rows + group - 1) / group
	tiles := (cols + q4Tile - 1) / q4Tile
	q := &Q4Matrix{
		Rows:  rows,
		Cols:  cols,
		Q:     make([]uint8, tiles*quads*2*q4Tile+32),
		Group: group,
	}
	if minForm {
		q.ScaleMin = make([]uint32, tiles*groups*q4Tile)
	} else {
		q.Scale = make([]tensai.Float, tiles*groups*q4Tile)
	}
	return q
}

// group returns the effective scale-group length.
func (q *Q4Matrix) group() int {
	if q.Group != 0 {
		return q.Group
	}
	return q4Group
}

// Quantize4 quantizes group-wise, symmetric with round-to-nearest.
// Columns split across CPUs for large matrices, like Quantize.
func Quantize4(m *tensai.Matrix) (*Q4Matrix, error) {
	groups := (m.Rows + q4Group - 1) / q4Group
	q := NewQ4Matrix(m.Rows, m.Cols, 0, false)
	parallelCols(m.Rows, m.Cols, func(lo, hi int) {
		quantize4Columns(m, q, groups, lo, hi)
	})
	return q, nil
}

// quantize4Columns is Quantize's tiling for the nibble layout: a tile
// of q4Tile columns at a time, the rows of a scale group streaming past
// once per pass, one lane per column. See quantizeColumns for why the
// column-at-a-time shape was the wrong way round and why a zero scale
// needs no branch of its own.
//
// A scale group is a whole number of row quads, so a group's rows never
// straddle the quad a byte pairs them into, and the pad rows of a final
// partial quad take the zero nibble as part of writing the quad rather
// than in a pass of their own.
func quantize4Columns(m *tensai.Matrix, q *Q4Matrix, groups, colLo, colHi int) {
	quads := (q.Rows + 3) / 4
	var maxAbs, inv [q4Tile]tensai.Float
	var qs [q4Group * q4Tile]int8
	for t := colLo &^ (q4Tile - 1); t < colHi; t += q4Tile {
		j0, j1 := max(t, colLo), min(t+q4Tile, colHi)
		w := j1 - j0
		tile := (j0 / q4Tile) * quads * 2 * q4Tile
		for g := 0; g < groups; g++ {
			rlo := g * q4Group
			rhi := min(rlo+q4Group, m.Rows)
			rows := rhi - rlo
			clear(maxAbs[:w])
			maxAbsCols(maxAbs[:w], m.Data[rlo*m.Cols+j0:], m.Cols, rows)
			for c := 0; c < w; c++ {
				s := maxAbs[c] / 7
				q.Scale[q.TableIndex(g, j0+c)] = s
				if s == 0 {
					inv[c] = 0
				} else {
					inv[c] = 1 / s
				}
			}
			quant4Cols(qs[:rows*w], m.Data[rlo*m.Cols+j0:], inv[:w], m.Cols, rows, w)
			for k := 0; k < rows; k += 4 {
				base := tile + ((rlo+k)/4)*2*q4Tile + (j0%q4Tile)*2
				for c := 0; c < w; c++ {
					var n [4]uint8
					for r := range n {
						if k+r < rows {
							n[r] = uint8(qs[(k+r)*w+c] + 8)
						} else {
							n[r] = 8 // pad row: the zero nibble
						}
					}
					q.Q[base+c*2] = n[0] | n[1]<<4
					q.Q[base+c*2+1] = n[2] | n[3]<<4
				}
			}
		}
	}
}

// quant4ColsScalar rounds rows rows of a tile to the nibble range,
// half away from zero, into dst, row-major and w wide; the portable
// body behind quant4Cols, and the tail of the vector ones.
func quant4ColsScalar(dst []int8, data, inv []tensai.Float, stride, rows, w int) {
	tw := len(inv)
	for i := 0; i < rows; i++ {
		row := data[i*stride : i*stride+tw]
		out := dst[i*w : i*w+tw]
		for c, v := range row {
			v *= inv[c]
			if v >= 0 {
				v += 0.5
			} else {
				v -= 0.5
			}
			n := int(v)
			if n < -8 {
				n = -8
			} else if n > 7 {
				n = 7
			}
			out[c] = int8(n)
		}
	}
}

// packQuads re-centers the 7-bit activations to signed bytes and packs
// each quad into the u32 the kernels broadcast, so the scalar assembly
// runs once per call instead of once per column tile. The lane order is
// the kernel's own: packQuad ships next to each build's kernels.
func packQuads(xu []uint8) []uint32 {
	xq := make([]uint32, len(xu)/4)
	for i := range xq {
		xq[i] = packQuad(xu[4*i : 4*i+4 : 4*i+4])
	}
	return xq
}

// recenter maps one 7-bit offset-binary activation to its signed byte.
func recenter(u uint8) uint32 {
	return uint32(uint8(int8(int(u) - 64)))
}

// groupSums accumulates each scale group's activation sum. Walking the
// groups outermost keeps the per-element integer divide that indexing by
// position would need out of the loop entirely: at the down projection's
// 4864 rows that one divide was 8.3us of MatVec's 11.5us serial prologue,
// against 2.0us for this shape. The last group absorbs any quad padding
// past its boundary, which is what clamping the index used to do.
func groupSums(gsum []int32, xu []uint8, grp int) {
	for g := range gsum {
		lo := g * grp
		if lo >= len(xu) {
			gsum[g] = 0
			continue
		}
		hi := lo + grp
		if g == len(gsum)-1 || hi > len(xu) {
			hi = len(xu)
		}
		var s int32
		for _, u := range xu[lo:hi] {
			s += int32(u) - 64
		}
		gsum[g] = s
	}
}

// MatVec computes out = x @ Q for a single activation row: len(x) must be
// Rows and len(out) Cols. The activation row quantizes once per call, with
// its per-group sums carrying the nibble offset correction.
func (q *Q4Matrix) MatVec(x, out []tensai.Float) error {
	if len(x) != q.Rows || len(out) != q.Cols {
		return fmt.Errorf("tensai: q4matvec shape mismatch: x=%d out=%d, want %dx%d",
			len(x), len(out), q.Rows, q.Cols)
	}
	xu, sx := quantizeActs(x) // quad-padded, matching the weight layout
	xq := packQuads(xu)
	grp := q.group()
	gsum := make([]int32, (q.Rows+grp-1)/grp)
	groupSums(gsum, xu, grp)
	if matvecWorkerCount(q.Cols, q.Rows) == 1 {
		q4matvecCols(out, xu, xq, sx, gsum, q.Q, q.Scale, q.ScaleMin, grp, q.Cols, 0, q.Cols)
		return nil
	}
	// Tile-aligned chunks keep every worker's vector span inside whole
	// layout tiles, and its memory walk sequential.
	workpool.Run(q.Cols, q4Tile, func(lo, hi int) {
		q4matvecCols(out, xu, xq, sx, gsum, q.Q, q.Scale, q.ScaleMin, grp, q.Cols, lo, hi)
	})
	return nil
}

// MatMul computes out = x @ Q for a batch of activation rows — the
// prompt-prefill shape, mirroring QMatrix.MatMul: rows quantize to the
// same 7-bit form MatVec uses and the kernel processes them in blocks of
// four against one streaming pass over the nibbles.
func (q *Q4Matrix) MatMul(x, out *tensai.Matrix) error {
	if x.Cols != q.Rows || out.Rows != x.Rows || out.Cols != q.Cols {
		return fmt.Errorf("tensai: q4matmul shape mismatch: x %dx%d out %dx%d, want %dx%d",
			x.Rows, x.Cols, out.Rows, out.Cols, q.Rows, q.Cols)
	}
	rows := x.Rows
	grp := q.group()
	groups := (q.Rows + grp - 1) / grp
	xus := make([][]uint8, rows)
	xqs := make([][]uint32, rows)
	sxs := make([]tensai.Float, rows)
	gsums := make([][]int32, rows)
	prep := func(lo, hi int) {
		for r := lo; r < hi; r++ {
			xus[r], sxs[r] = quantizeActs(x.Data[r*x.Cols : (r+1)*x.Cols])
			xqs[r] = packQuads(xus[r])
			gsums[r] = make([]int32, groups)
			groupSums(gsums[r], xus[r], grp)
		}
	}
	if len(x.Data) < 1<<15 {
		prep(0, rows)
	} else {
		workpool.Bulk(rows, 1, prep)
	}
	// See padRows8: the row tail pads to a full block over a shared
	// scratch matrix so the weights stream once. A tail of exactly four
	// takes the four-row kernel instead of padding to eight — the madd
	// work scales with padded rows too, and speculative decoding's
	// four-row verification block must not pay double.
	var pxus [][]uint8
	var pxqs [][]uint32
	var psxs []tensai.Float
	var pgs [][]int32
	var scratch *tensai.Matrix
	rem := rows % 8
	if rem != 0 && rem != 4 {
		t := rows - rem
		pxus, psxs, scratch = padRows8(xus[t:], sxs[t:], len(xus[0]), q.Cols)
		pxqs = make([][]uint32, 8)
		for i := range pxqs {
			pxqs[i] = packQuads(pxus[i])
		}
		pgs = make([][]int32, 8)
		copy(pgs, gsums[t:])
		for i := rem; i < 8; i++ {
			pgs[i] = make([]int32, groups)
		}
	}
	// Each block's activations in the kernels' order, the tail's last.
	xis := make([][]uint32, (rows+7)/8)
	block := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			switch {
			case i < rows/8:
				xis[i] = q4interleave(xqs[8*i : 8*i+8])
			case rem == 4:
				xis[i] = q4interleave(xqs[8*i:])
			case rem < 4:
				xis[i] = q4interleave(pxqs[:4])
			default:
				xis[i] = q4interleave(pxqs)
			}
		}
	}
	if len(x.Data) < 1<<15 {
		block(0, len(xis))
	} else {
		workpool.Bulk(len(xis), 1, block)
	}
	run := func(lo, hi int) {
		var r int
		for ; r+8 <= rows; r += 8 {
			q4matmulCols8(out, xus[r:r+8], xqs[r:r+8], xis[r/8], sxs[r:r+8], gsums[r:r+8], r, q.Q, q.Scale, q.ScaleMin, grp, q.Cols, lo, hi)
		}
		switch {
		case rem == 0:
		case rem == 4:
			q4matmulCols4(out, xus[r:r+4], xqs[r:r+4], xis[r/8], sxs[r:r+4], gsums[r:r+4], r, q.Q, q.Scale, q.ScaleMin, grp, q.Cols, lo, hi)
		default:
			if rem < 4 {
				q4matmulCols4(scratch, pxus[:4], pxqs[:4], xis[r/8], psxs[:4], pgs[:4], 0, q.Q, q.Scale, q.ScaleMin, grp, q.Cols, lo, hi)
			} else {
				q4matmulCols8(scratch, pxus, pxqs, xis[r/8], psxs, pgs, 0, q.Q, q.Scale, q.ScaleMin, grp, q.Cols, lo, hi)
			}
			for i := 0; i < rem; i++ {
				copy(out.Data[(r+i)*q.Cols+lo:(r+i)*q.Cols+hi], scratch.Data[i*q.Cols+lo:i*q.Cols+hi])
			}
		}
	}
	workers := matvecWorkerCount(q.Cols, q.Rows*rows)
	if workers == 1 {
		run(0, q.Cols)
		return nil
	}
	// Tile-aligned, so the row-tail matvec's vector span starts on a
	// layout tile like the batch kernel's 8-column steps do.
	// A batch is compute-bound where a decode matvec is bandwidth-bound,
	// so it wants every CPU rather than the resident pool's four: the cap
	// that keeps idle spinners off a matvec's memory traffic only leaves
	// two thirds of the machine idle here.
	workpool.Bulk(q.Cols, q4Tile, run)
	return nil
}

// q4matmulCols4Generic is the four-row batched body: each nibble byte read
// once feeds four output rows.
func q4matmulCols4Generic(out *tensai.Matrix, xus [][]uint8, sxs []tensai.Float, gsums [][]int32, r0 int, qw []uint8, scale []tensai.Float, sm []uint32, group, cols, lo, hi int) {
	for r := 0; r < 4; r++ {
		clear(out.Data[(r0+r)*cols+lo : (r0+r)*cols+hi])
	}
	quads := len(xus[0]) / 4
	groups := len(gsums[0])
	var acc [4][]int32
	for r := range acc {
		acc[r] = make([]int32, hi-lo)
	}
	for g := 0; g < len(gsums[0]); g++ {
		ib := g * group / 4
		ie := min(ib+group/4, quads)
		for r := range acc {
			clear(acc[r])
		}
		for i4 := ib; i4 < ie; i4++ {
			row := qw[i4*2*q4Tile:]
			for r := 0; r < 4; r++ {
				x0 := int32(xus[r][4*i4]) - 64
				x1 := int32(xus[r][4*i4+1]) - 64
				x2 := int32(xus[r][4*i4+2]) - 64
				x3 := int32(xus[r][4*i4+3]) - 64
				a := acc[r]
				for j := lo; j < hi; j++ {
					o := (j/q4Tile)*quads*2*q4Tile + (j%q4Tile)*2
					b0, b1 := row[o], row[o+1]
					a[j-lo] += int32(b0&0x0F)*x0 + int32(b0>>4)*x1 +
						int32(b1&0x0F)*x2 + int32(b1>>4)*x3
				}
			}
		}
		if sm != nil {
			for r := 0; r < 4; r++ {
				o := out.Data[(r0+r)*cols:]
				gs := tensai.Float(gsums[r][g])
				for j := lo; j < hi; j++ {
					s, m := UnpackScaleMin(sm[((j/q4Tile)*groups+g)*q4Tile+j%q4Tile])
					o[j] += tensai.Float(acc[r][j-lo])*s - gs*m
				}
			}
		} else {
			for r := 0; r < 4; r++ {
				o := out.Data[(r0+r)*cols:]
				corr := 8 * gsums[r][g]
				for j := lo; j < hi; j++ {
					o[j] += tensai.Float(acc[r][j-lo]-corr) * scale[((j/q4Tile)*groups+g)*q4Tile+j%q4Tile]
				}
			}
		}
	}
	for r := 0; r < 4; r++ {
		o := out.Data[(r0+r)*cols:]
		for j := lo; j < hi; j++ {
			o[j] *= sxs[r]
		}
	}
}

// q4matvecColsGeneric accumulates out[lo:hi] in pure Go over the same
// 7-bit activations as the AVX2 kernel, so both builds agree exactly.
// q4matvecCols (see quant4_simd.go and quant4_generic.go) dispatches to
// the AVX2 kernel when available.
func q4matvecColsGeneric(out []tensai.Float, xu []uint8, sx tensai.Float, gsum []int32, qw []uint8, scale []tensai.Float, sm []uint32, group, cols, lo, hi int) {
	clear(out[lo:hi])
	quads := len(xu) / 4
	groups := len(gsum)
	acc := make([]int32, hi-lo)
	for g := 0; g < len(gsum); g++ {
		ib := g * group / 4
		ie := min(ib+group/4, quads)
		clear(acc)
		for i4 := ib; i4 < ie; i4++ {
			x0 := int32(xu[4*i4]) - 64
			x1 := int32(xu[4*i4+1]) - 64
			x2 := int32(xu[4*i4+2]) - 64
			x3 := int32(xu[4*i4+3]) - 64
			for tile := lo / q4Tile; tile <= (hi-1)/q4Tile; tile++ {
				j0 := max(lo, tile*q4Tile)
				j1 := min(hi, j0+(q4Tile-j0%q4Tile))
				row := qw[tile*quads*2*q4Tile+i4*2*q4Tile+(j0%q4Tile)*2:]
				for j := j0; j < j1; j++ {
					b0, b1 := row[0], row[1]
					acc[j-lo] += int32(b0&0x0F)*x0 + int32(b0>>4)*x1 +
						int32(b1&0x0F)*x2 + int32(b1>>4)*x3
					row = row[2:]
				}
			}
		}
		if sm != nil {
			gs := tensai.Float(gsum[g])
			for j := lo; j < hi; j++ {
				s, m := UnpackScaleMin(sm[((j/q4Tile)*groups+g)*q4Tile+j%q4Tile])
				out[j] += tensai.Float(acc[j-lo])*s - gs*m
			}
		} else {
			corr := 8 * gsum[g]
			for j := lo; j < hi; j++ {
				out[j] += tensai.Float(acc[j-lo]-corr) * scale[((j/q4Tile)*groups+g)*q4Tile+j%q4Tile]
			}
		}
	}
	for j := lo; j < hi; j++ {
		out[j] *= sx
	}
}
