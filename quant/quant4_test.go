package quant

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/mattn/tensai"
)

func TestQuantize4MatVec(t *testing.T) {
	rng := rand.New(rand.NewPCG(41, 0))
	for _, c := range []struct{ rows, cols int }{
		{768, 2304}, // parallel path
		{64, 32},
		{33, 10}, // odd rows: pad pair, partial final group
		{5, 7},   // odd columns, scalar tails everywhere
		{1, 2},
	} {
		m := tensai.RandomMatrix(c.rows, c.cols, rng)
		q, err := Quantize4(m)
		if err != nil {
			t.Fatal(err)
		}
		x := make([]tensai.Float, c.rows)
		for i := range x {
			x[i] = tensai.Float(rng.NormFloat64())
		}
		out := make([]tensai.Float, c.cols)
		if err := q.MatVec(x, out); err != nil {
			t.Fatalf("%dx%d: %v", c.rows, c.cols, err)
		}

		// Exact reference over the same nibbles and 7-bit activations.
		xu, sx := quantizeActs(x)
		groups := (c.rows + q4Group - 1) / q4Group
		want := make([]float64, c.cols)
		for j := 0; j < c.cols; j++ {
			for g := 0; g < groups; g++ {
				rlo, rhi := g*q4Group, min((g+1)*q4Group, c.rows)
				var acc, gs int64
				for i := rlo; i < rhi; i++ {
					nib := int64(q.Q[q.Index(i, j)]>>(4*(i%2))) & 0x0F
					xs := int64(xu[i]) - 64
					acc += nib * xs
					gs += xs
				}
				want[j] += float64(acc-8*gs) * float64(q.Scale[q.TableIndex(g, j)])
			}
			want[j] *= float64(sx)
		}
		var worst float64
		for j := range want {
			if diff := math.Abs(float64(out[j]) - want[j]); diff > 1e-3*(1+math.Abs(want[j])) {
				t.Fatalf("%dx%d col %d: got %v want %v", c.rows, c.cols, j, out[j], want[j])
			}
			var full float64
			for i := 0; i < c.rows; i++ {
				full += float64(x[i]) * float64(m.Data[i*c.cols+j])
			}
			if d := math.Abs(want[j] - full); d > worst {
				worst = d
			}
		}
		if worst > 2 { // int4 weights + 7-bit activations stay close
			t.Fatalf("%dx%d: quantization error %v too large", c.rows, c.cols, worst)
		}
	}

	q, err := Quantize4(tensai.NewMatrix(4, 4)) // all zeros: scales are zero
	if err != nil {
		t.Fatal(err)
	}
	out := make([]tensai.Float, 4)
	if err := q.MatVec(make([]tensai.Float, 4), out); err != nil {
		t.Fatal(err)
	}
	for _, v := range out {
		if v != 0 {
			t.Fatalf("zero matrix produced %v", out)
		}
	}
	if err := q.MatVec(make([]tensai.Float, 3), out); err == nil {
		t.Fatal("expected shape mismatch error")
	}
}

func TestQuantize4Group32(t *testing.T) {
	rng := rand.New(rand.NewPCG(43, 0))
	for _, c := range []struct{ rows, cols int }{
		{256, 96}, // several 32-row groups
		{100, 33}, // partial final group
	} {
		m := tensai.RandomMatrix(c.rows, c.cols, rng)
		// Build a Group-32 matrix by quantizing per 32-row group, the way
		// a GGUF Q4_0 repack does.
		groups := (c.rows + 31) / 32
		q := NewQ4Matrix(c.rows, c.cols, 32, false)
		for j := 0; j < c.cols; j++ {
			for g := 0; g < groups; g++ {
				rlo, rhi := g*32, min((g+1)*32, c.rows)
				var maxAbs tensai.Float
				for i := rlo; i < rhi; i++ {
					v := m.Data[i*c.cols+j]
					if v < 0 {
						v = -v
					}
					if v > maxAbs {
						maxAbs = v
					}
				}
				s := maxAbs / 7
				q.Scale[q.TableIndex(g, j)] = s
				for i := rlo; i < rhi; i++ {
					n := 0
					if s != 0 {
						v := m.Data[i*c.cols+j] / s
						if v >= 0 {
							v += 0.5
						} else {
							v -= 0.5
						}
						n = int(v)
						if n < -8 {
							n = -8
						} else if n > 7 {
							n = 7
						}
					}
					q.Q[q.Index(i, j)] |= uint8(n+8) << (4 * (i % 2))
				}
			}
			for i := c.rows; i < 4*((c.rows+3)/4); i++ {
				q.Q[q.Index(i, j)] |= 8 << (4 * (i % 2))
			}
		}

		x := make([]tensai.Float, c.rows)
		for i := range x {
			x[i] = tensai.Float(rng.NormFloat64())
		}
		out := make([]tensai.Float, c.cols)
		if err := q.MatVec(x, out); err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		xu, sx := quantizeActs(x)
		for j := 0; j < c.cols; j++ {
			var want float64
			for g := 0; g < groups; g++ {
				rlo, rhi := g*32, min((g+1)*32, c.rows)
				var acc, gs int64
				for i := rlo; i < rhi; i++ {
					nib := int64(q.Q[q.Index(i, j)]>>(4*(i%2))) & 0x0F
					xs := int64(xu[i]) - 64
					acc += nib * xs
					gs += xs
				}
				want += float64(acc-8*gs) * float64(q.Scale[q.TableIndex(g, j)])
			}
			want *= float64(sx)
			if diff := math.Abs(float64(out[j]) - want); diff > 1e-3*(1+math.Abs(want)) {
				t.Fatalf("%v col %d: got %v want %v", c, j, out[j], want)
			}
		}

		// Batch equals per-row MatVec bit for bit at this group length too.
		// 6 pads to one eight-row block, 9 runs a block plus a padded
		// tail, 12 a block plus the exact four-row kernel.
		for _, batch := range []int{6, 9, 12} {
			xb := tensai.RandomMatrix(batch, c.rows, rng)
			ob := tensai.NewMatrix(batch, c.cols)
			if err := q.MatMul(xb, ob); err != nil {
				t.Fatal(err)
			}
			row := make([]tensai.Float, c.cols)
			for r := 0; r < batch; r++ {
				if err := q.MatVec(xb.Data[r*c.rows:(r+1)*c.rows], row); err != nil {
					t.Fatal(err)
				}
				for j := range row {
					if ob.Data[r*c.cols+j] != row[j] {
						t.Fatalf("%v batch %d row %d col %d differs", c, batch, r, j)
					}
				}
			}
		}
	}
}

func TestQuantize4MinForm(t *testing.T) {
	rng := rand.New(rand.NewPCG(44, 0))
	for _, c := range []struct{ rows, cols int }{
		{256, 96},
		{100, 33}, // partial final group
	} {
		m := tensai.RandomMatrix(c.rows, c.cols, rng)
		// Asymmetric group quantization: value = scale*q - min, q in 0..15
		// — the form GGUF's Q4_K sub-blocks carry.
		groups := (c.rows + 31) / 32
		q := NewQ4Matrix(c.rows, c.cols, 32, true)
		for j := 0; j < c.cols; j++ {
			for g := 0; g < groups; g++ {
				rlo, rhi := g*32, min((g+1)*32, c.rows)
				lo, hi := m.Data[rlo*c.cols+j], m.Data[rlo*c.cols+j]
				for i := rlo; i < rhi; i++ {
					v := m.Data[i*c.cols+j]
					if v < lo {
						lo = v
					}
					if v > hi {
						hi = v
					}
				}
				// value = s*q + lo = s*q - min; the pack rounds the pair
				// to bfloat16, so quantize against what the kernel will
				// actually unpack.
				q.ScaleMin[q.TableIndex(g, j)] = PackScaleMin((hi-lo)/15, -lo)
				s, mn := UnpackScaleMin(q.ScaleMin[q.TableIndex(g, j)])
				lo = -mn
				for i := rlo; i < rhi; i++ {
					n := 0
					if s != 0 {
						n = int((m.Data[i*c.cols+j]-lo)/s + 0.5)
						if n > 15 {
							n = 15
						}
					}
					q.Q[q.Index(i, j)] |= uint8(n) << (4 * (i % 2))
				}
			}
			// Pad rows encode q=0; their min contribution must vanish, so
			// the pad rows rely on activation pads being exactly 64 (xs=0).
		}
		x := make([]tensai.Float, c.rows)
		for i := range x {
			x[i] = tensai.Float(rng.NormFloat64())
		}
		out := make([]tensai.Float, c.cols)
		if err := q.MatVec(x, out); err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		xu, sx := quantizeActs(x)
		for j := 0; j < c.cols; j++ {
			var want float64
			for g := 0; g < groups; g++ {
				rlo, rhi := g*32, min((g+1)*32, c.rows)
				var acc, gs int64
				for i := rlo; i < rhi; i++ {
					qv := int64(q.Q[q.Index(i, j)]>>(4*(i%2))) & 0x0F
					xs := int64(xu[i]) - 64
					acc += qv * xs
					gs += xs
				}
				sc, mn := UnpackScaleMin(q.ScaleMin[q.TableIndex(g, j)])
				want += float64(acc)*float64(sc) - float64(gs)*float64(mn)
			}
			want *= float64(sx)
			if diff := math.Abs(float64(out[j]) - want); diff > 1e-3*(1+math.Abs(want)) {
				t.Fatalf("%v col %d: got %v want %v", c, j, out[j], want)
			}
			// And the whole thing stays close to the float product.
			var full float64
			for i := 0; i < c.rows; i++ {
				full += float64(x[i]) * float64(m.Data[i*c.cols+j])
			}
			if diff := math.Abs(want - full); diff > 2 {
				t.Fatalf("%v col %d: quantization error %v too large", c, j, diff)
			}
		}

		// 6 pads to one eight-row block, 9 runs a block plus a padded
		// tail, 12 a block plus the exact four-row kernel.
		for _, batch := range []int{6, 9, 12} {
			xb := tensai.RandomMatrix(batch, c.rows, rng)
			ob := tensai.NewMatrix(batch, c.cols)
			if err := q.MatMul(xb, ob); err != nil {
				t.Fatal(err)
			}
			row := make([]tensai.Float, c.cols)
			for r := 0; r < batch; r++ {
				if err := q.MatVec(xb.Data[r*c.rows:(r+1)*c.rows], row); err != nil {
					t.Fatal(err)
				}
				for j := range row {
					if ob.Data[r*c.cols+j] != row[j] {
						t.Fatalf("%v batch %d row %d col %d differs", c, batch, r, j)
					}
				}
			}
		}
	}
}

func BenchmarkMatVecQ4Big(b *testing.B) {
	rng := rand.New(rand.NewPCG(33, 0))
	q, err := Quantize4(tensai.RandomMatrix(4096, 16384, rng))
	if err != nil {
		b.Fatal(err)
	}
	x := make([]tensai.Float, 4096)
	for i := range x {
		x[i] = tensai.Float(rng.NormFloat64())
	}
	out := make([]tensai.Float, 16384)
	b.SetBytes(4096 * 16384 / 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := q.MatVec(x, out); err != nil {
			b.Fatal(err)
		}
	}
}

// quantize4ColumnsRef is the column-at-a-time nibble quantizer the
// tiled one replaced, kept as the reference it answers to.
func quantize4ColumnsRef(m *tensai.Matrix, q *Q4Matrix, groups, colLo, colHi int) {
	for j := colLo; j < colHi; j++ {
		for g := 0; g < groups; g++ {
			rlo := g * q4Group
			rhi := min(rlo+q4Group, m.Rows)
			var maxAbs tensai.Float
			for i := rlo; i < rhi; i++ {
				v := m.Data[i*m.Cols+j]
				if v < 0 {
					v = -v
				}
				if v > maxAbs {
					maxAbs = v
				}
			}
			s := maxAbs / 7
			q.Scale[q.TableIndex(g, j)] = s
			inv := tensai.Float(0)
			if s != 0 {
				inv = 1 / s
			}
			for i := rlo; i < rhi; i++ {
				n := 0
				if inv != 0 {
					v := m.Data[i*m.Cols+j] * inv
					if v >= 0 {
						v += 0.5
					} else {
						v -= 0.5
					}
					n = int(v)
					if n < -8 {
						n = -8
					} else if n > 7 {
						n = 7
					}
				}
				q.Q[q.Index(i, j)] |= uint8(n+8) << (4 * (i % 2))
			}
		}
		for i := m.Rows; i < 4*((m.Rows+3)/4); i++ {
			q.Q[q.Index(i, j)] |= 8 << (4 * (i % 2)) // zero pad rows
		}
	}
}

// TestQuantize4TiledMatchesColumns pins the tiled nibble quantizer, and
// whichever vector body the build picks for it, to the column-at-a-time
// reference: shapes that straddle the tile width, the row quad and the
// scale group, with a zero column and one whose scale underflows.
func TestQuantize4TiledMatchesColumns(t *testing.T) {
	rng := rand.New(rand.NewPCG(29, 4))
	for _, shape := range [][2]int{{1, 1}, {3, 5}, {4, 32}, {66, 33}, {64, 64}, {130, 97}} {
		rows, cols := shape[0], shape[1]
		m := tensai.NewMatrix(rows, cols)
		for i := range m.Data {
			m.Data[i] = tensai.Float(rng.NormFloat64())
		}
		for i := 0; i < rows; i++ {
			m.Data[i*cols] = 0
			if cols > 1 {
				m.Data[i*cols+1] = math.Float32frombits(uint32(i%3) + 1)
			}
			if cols > 2 && i == rows/2 {
				m.Data[i*cols+2] = -1e30
			}
		}
		got, err := Quantize4(m)
		if err != nil {
			t.Fatal(err)
		}
		groups := (rows + q4Group - 1) / q4Group
		want := NewQ4Matrix(rows, cols, 0, false)
		quantize4ColumnsRef(m, want, groups, 0, cols)

		for i := range want.Q {
			if got.Q[i] != want.Q[i] {
				t.Fatalf("%dx%d: Q[%d] = %#x want %#x", rows, cols, i, got.Q[i], want.Q[i])
			}
		}
		for i := range want.Scale {
			if got.Scale[i] != want.Scale[i] {
				t.Fatalf("%dx%d: scale[%d] = %v want %v", rows, cols, i, got.Scale[i], want.Scale[i])
			}
		}
	}
}

// BenchmarkQuantize4 sizes the nibble quantize-at-load pass against the
// column-at-a-time body it replaced.
// The asymmetric (Q4_K) form streams the same nibbles as the symmetric
// one and should run at the same bandwidth; it once ran at a tenth of it
// on a legacy SSE reload inside the AVX loop.
func BenchmarkMatVecQ4MinForm(b *testing.B) {
	for _, group := range []int{32, 256} {
		b.Run(fmt.Sprintf("group%d", group), func(b *testing.B) {
			rng := rand.New(rand.NewPCG(33, 0))
			q := NewQ4Matrix(4096, 16384, group, true)
			for i := range q.Q {
				q.Q[i] = uint8(rng.IntN(256))
			}
			for i := range q.ScaleMin {
				q.ScaleMin[i] = PackScaleMin(0.01, 0.02)
			}
			x := make([]tensai.Float, 4096)
			for i := range x {
				x[i] = tensai.Float(rng.NormFloat64())
			}
			out := make([]tensai.Float, 16384)
			b.SetBytes(4096 * 16384 / 2)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := q.MatVec(x, out); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkQuantize4(b *testing.B) {
	const rows, cols = 4096, 4096
	m := tensai.NewMatrix(rows, cols)
	rng := rand.New(rand.NewPCG(8, 2))
	for i := range m.Data {
		m.Data[i] = tensai.Float(rng.NormFloat64())
	}
	groups := (rows + q4Group - 1) / q4Group
	b.Run("tiled", func(b *testing.B) {
		q := NewQ4Matrix(rows, cols, 0, false)
		b.SetBytes(int64(rows) * int64(cols) * 4)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			quantize4Columns(m, q, groups, 0, cols)
		}
	})
	b.Run("columns", func(b *testing.B) {
		q := NewQ4Matrix(rows, cols, 0, false)
		b.SetBytes(int64(rows) * int64(cols) * 4)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			quantize4ColumnsRef(m, q, groups, 0, cols)
		}
	})
}
