package quant

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/mattn/tensai"
	"github.com/mattn/tensai/encoding/gguf"
)

var iqTypes = []struct {
	name string
	typ  uint32
}{
	{"IQ1_S", IQ1S}, {"IQ1_M", IQ1M}, {"IQ2_XXS", IQ2XXS}, {"IQ2_XS", IQ2XS},
	{"IQ2_S", IQ2S}, {"IQ3_XXS", IQ3XXS}, {"IQ3_S", IQ3S}, {"IQ4_XS", IQ4XS},
}

// randomIQ fills cols outputs of rows inputs with random blocks of type t
// whose scales stay finite and modest.
func randomIQ(rng *rand.Rand, t uint32, rows, cols int) []byte {
	bb := IQBlockBytes(t)
	data := make([]byte, cols*rows/256*bb)
	for i := range data {
		data[i] = byte(rng.Uint32())
	}
	for b := 0; b < len(data)/bb; b++ {
		blk := data[b*bb : (b+1)*bb]
		if t == IQ1M {
			// The f16 scale is the scale words' top nibbles; keep its
			// exponent small.
			blk[55] = blk[55]&0x0f | 0x20
			blk[53] &= 0x0f
			continue
		}
		binary.LittleEndian.PutUint16(blk, 0x2000+uint16(rng.IntN(0x400))) // ~0.008..0.016
	}
	return data
}

// dequantRef decodes the blocks through the GGUF reader, the reference
// the encoding package checks against llama.cpp: [cols][rows] floats.
func dequantRef(t *testing.T, typ uint32, rows, cols int, data []byte) []float32 {
	t.Helper()
	var w bytes.Buffer
	put := func(v any) { binary.Write(&w, binary.LittleEndian, v) }
	w.WriteString("GGUF")
	put(uint32(3))
	put(uint64(1)) // tensors
	put(uint64(0)) // metadata
	put(uint64(1))
	w.WriteString("w")
	put(uint32(2))
	put(uint64(rows))
	put(uint64(cols))
	put(typ)
	put(uint64(0))
	for w.Len()%32 != 0 {
		w.WriteByte(0)
	}
	w.Write(data)
	f, err := gguf.NewFile(bytes.NewReader(w.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	tt, err := f.Tensor("w")
	if err != nil {
		t.Fatal(err)
	}
	return tt.Data
}

// iqDecode reproduces the reference weights exactly up to float rounding.
func TestIQDecodeMatchesGGUF(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, tc := range iqTypes {
		const rows, cols = 512, 3
		data := randomIQ(rng, tc.typ, rows, cols)
		ref := dequantRef(t, tc.typ, rows, cols, data)
		bb := IQBlockBytes(tc.typ)
		var w [32]int8
		var f [8]float32
		for j := 0; j < cols; j++ {
			for b := 0; b < rows/256; b++ {
				blk := data[(j*rows/256+b)*bb:]
				for ib := 0; ib < 8; ib++ {
					iqDecode(tc.typ, blk, ib, &w, &f)
					for k := 0; k < 32; k++ {
						got := float32(w[k]) * f[k/4]
						want := ref[j*rows+256*b+32*ib+k]
						if d := math.Abs(float64(got - want)); d > 1e-6*math.Abs(float64(want))+1e-12 {
							t.Fatalf("%s col %d block %d weight %d: %v, want %v", tc.name, j, b, 32*ib+k, got, want)
						}
					}
				}
			}
		}
	}
}

// The matrix product against the float reference, within what 8-bit
// activations cost, and the build's kernel against the portable one.
func TestIQMatVec(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for _, tc := range iqTypes {
		const rows = 768
		// Two parts of the same type stand in for a fused projection.
		q, err := NewIQMatrix(rows)
		if err != nil {
			t.Fatal(err)
		}
		d1 := randomIQ(rng, tc.typ, rows, 13)
		d2 := randomIQ(rng, tc.typ, rows, 7)
		if err := q.Append(tc.typ, 13, d1); err != nil {
			t.Fatal(err)
		}
		if err := q.Append(tc.typ, 7, d2); err != nil {
			t.Fatal(err)
		}
		ref := append(dequantRef(t, tc.typ, rows, 13, d1), dequantRef(t, tc.typ, rows, 7, d2)...)
		x := make([]tensai.Float, rows)
		for i := range x {
			x[i] = tensai.Float(rng.NormFloat64())
		}
		out := make([]tensai.Float, q.Cols)
		if err := q.MatVec(x, out); err != nil {
			t.Fatal(err)
		}
		xs := make([]int8, rows)
		bs := make([]tensai.Float, rows/256)
		iqActs(x, xs, bs)
		for j := 0; j < q.Cols; j++ {
			var want, norm float64
			for i := 0; i < rows; i++ {
				want += float64(x[i]) * float64(ref[j*rows+i])
				norm += math.Abs(float64(x[i]) * float64(ref[j*rows+i]))
			}
			if d := math.Abs(float64(out[j]) - want); d > 0.02*norm {
				t.Errorf("%s col %d: %v, want %v (|terms| %v)", tc.name, j, out[j], want, norm)
			}
			p, off := q.Parts[0], j
			if j >= 13 {
				p, off = q.Parts[1], j-13
			}
			bb := IQBlockBytes(p.Type)
			rb := rows / 256 * bb
			gen := iqColGeneric(p.Type, p.Data[off*rb:(off+1)*rb], bb, xs, bs)
			if d := math.Abs(float64(out[j] - gen)); d > 1e-5*norm {
				t.Errorf("%s col %d: kernel %v, portable %v", tc.name, j, out[j], gen)
			}
		}
		// The batched form agrees with row-by-row matvecs, bit for bit:
		// 21 rows are a full batch of iqBatch and a short one.
		const batch = iqBatch + 5
		xm := tensai.NewMatrix(batch, rows)
		for i := range xm.Data {
			xm.Data[i] = tensai.Float(rng.NormFloat64())
		}
		om := tensai.NewMatrix(batch, q.Cols)
		if err := q.MatMul(xm, om); err != nil {
			t.Fatal(err)
		}
		for r := 0; r < batch; r++ {
			if err := q.MatVec(xm.Data[r*rows:(r+1)*rows], out); err != nil {
				t.Fatal(err)
			}
			for j := range out {
				if om.Data[r*q.Cols+j] != out[j] {
					t.Fatalf("%s row %d col %d: matmul %v, matvec %v", tc.name, r, j, om.Data[r*q.Cols+j], out[j])
				}
			}
		}
	}
}

// BenchmarkIQMatMul is a 64-token prefill against one projection.
func BenchmarkIQMatMul(b *testing.B) {
	rng := rand.New(rand.NewPCG(7, 8))
	for _, tc := range iqTypes {
		b.Run(tc.name, func(b *testing.B) {
			const rows, cols, batch = 4096, 4096, 64
			q, _ := NewIQMatrix(rows)
			q.Append(tc.typ, cols, randomIQ(rng, tc.typ, rows, cols))
			x := tensai.NewMatrix(batch, rows)
			for i := range x.Data {
				x.Data[i] = tensai.Float(rng.NormFloat64())
			}
			out := tensai.NewMatrix(batch, cols)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				q.MatMul(x, out)
			}
		})
	}
}

func BenchmarkIQMatVec(b *testing.B) {
	rng := rand.New(rand.NewPCG(5, 6))
	for _, tc := range iqTypes {
		b.Run(tc.name, func(b *testing.B) {
			const rows, cols = 4096, 16384 // the shape of the int8/int4 Big benchmarks
			q, _ := NewIQMatrix(rows)
			q.Append(tc.typ, cols, randomIQ(rng, tc.typ, rows, cols))
			x := make([]tensai.Float, rows)
			for i := range x {
				x[i] = tensai.Float(rng.NormFloat64())
			}
			out := make([]tensai.Float, cols)
			b.SetBytes(int64(q.Bytes()))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				q.MatVec(x, out)
			}
		})
	}
}
