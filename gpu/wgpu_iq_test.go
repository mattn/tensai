//go:build (wgpu || wgpu24) && (linux || darwin || windows)

package gpu

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	tensai "github.com/mattn/tensai"
	"github.com/mattn/tensai/encoding/gguf"
	"github.com/mattn/tensai/quant"
)

// iqRandom fills cols outputs of rows inputs with random blocks of type t
// whose scales stay finite and modest.
func iqRandom(rng *rand.Rand, t uint32, rows, cols int) []byte {
	bb := quant.IQBlockBytes(t)
	data := make([]byte, cols*rows/256*bb)
	for i := range data {
		data[i] = byte(rng.Uint32())
	}
	for b := 0; b < len(data)/bb; b++ {
		blk := data[b*bb : (b+1)*bb]
		if t == quant.IQ1M {
			blk[55] = blk[55]&0x0f | 0x20
			blk[53] &= 0x0f
			continue
		}
		binary.LittleEndian.PutUint16(blk, 0x2000+uint16(rng.IntN(0x400)))
	}
	return data
}

// iqDequant decodes the blocks through the GGUF reader: [cols][rows].
func iqDequant(t *testing.T, typ uint32, rows, cols int, data []byte) []float32 {
	t.Helper()
	var w bytes.Buffer
	put := func(v any) { binary.Write(&w, binary.LittleEndian, v) }
	w.WriteString("GGUF")
	put(uint32(3))
	put(uint64(1))
	put(uint64(0))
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

func TestGPUIQMatMul(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()

	types := []struct {
		name string
		typ  uint32
	}{
		{"IQ1_S", quant.IQ1S}, {"IQ1_M", quant.IQ1M}, {"IQ2_XXS", quant.IQ2XXS}, {"IQ2_XS", quant.IQ2XS},
		{"IQ2_S", quant.IQ2S}, {"IQ3_XXS", quant.IQ3XXS}, {"IQ3_S", quant.IQ3S}, {"IQ4_XS", quant.IQ4XS},
	}
	rng := rand.New(rand.NewPCG(71, 0))
	const rows = 512
	for _, tc := range types {
		t.Run(tc.name, func(t *testing.T) {
			// Two parts, the second in IQ4_XS, as a mixed fused weight
			// stores them; the odd widths leave a partial workgroup.
			c1, c2 := 37, 9
			d1 := iqRandom(rng, tc.typ, rows, c1)
			d2 := iqRandom(rng, quant.IQ4XS, rows, c2)
			q, err := quant.NewIQMatrix(rows)
			if err != nil {
				t.Fatal(err)
			}
			if err := q.Append(tc.typ, c1, d1); err != nil {
				t.Fatal(err)
			}
			if err := q.Append(quant.IQ4XS, c2, d2); err != nil {
				t.Fatal(err)
			}
			ref := append(iqDequant(t, tc.typ, rows, c1, d1), iqDequant(t, quant.IQ4XS, rows, c2, d2)...)
			gq, err := g.UploadIQ(q)
			if err != nil {
				t.Fatal(err)
			}
			defer gq.Free()
			const m = 19 // past one workgroup's rows
			x := randTensor(rng, m, rows)
			gx, err := g.Upload(x)
			if err != nil {
				t.Fatal(err)
			}
			defer gx.Free()
			got, err := gq.MatMul(gx)
			if err != nil {
				t.Fatal(err)
			}
			defer got.Free()
			out, err := got.Download()
			if err != nil {
				t.Fatal(err)
			}
			tol := 1e-4
			if hasMMX(tc.typ) {
				tol = 1e-2
			}
			cols := c1 + c2
			for r := 0; r < m; r++ {
				for j := 0; j < cols; j++ {
					var want, mag float64
					for i := 0; i < rows; i++ {
						p := float64(x.Data[r*rows+i]) * float64(ref[j*rows+i])
						want += p
						mag += math.Abs(p)
					}
					gotv := float64(out.Data[r*cols+j])
					if diff := math.Abs(gotv - want); diff > tol*(1+mag) {
						t.Fatalf("row %d col %d: gpu=%v ref=%v", r, j, gotv, want)
					}
				}
			}
			// Single-row decode path as well.
			x1, err := gx.View(0, 1, rows)
			if err != nil {
				t.Fatal(err)
			}
			got1, err := gq.MatMul(x1)
			if err != nil {
				t.Fatal(err)
			}
			out1 := downloadT(t, got1)
			for j := 0; j < cols; j++ {
				var want, mag float64
				for i := 0; i < rows; i++ {
					p := float64(x.Data[i]) * float64(ref[j*rows+i])
					want += p
					mag += math.Abs(p)
				}
				if diff := math.Abs(float64(out1[j]) - want); diff > tol*(1+mag) {
					t.Fatalf("one-row col %d: gpu=%v ref=%v", j, out1[j], want)
				}
			}
		})
	}
}

// benchIQ times a run of independent matvecs over one resident i-quant
// weight in a single submission; SetBytes counts the blocks streamed.
func benchIQ(b *testing.B, typ uint32, rows, cols int) {
	g, err := Open()
	if err != nil {
		b.Skipf("wgpu unavailable: %v", err)
	}
	defer g.Close()
	rng := rand.New(rand.NewPCG(72, 0))
	q, err := quant.NewIQMatrix(rows)
	if err != nil {
		b.Fatal(err)
	}
	data := iqRandom(rng, typ, rows, cols)
	if err := q.Append(typ, cols, data); err != nil {
		b.Fatal(err)
	}
	gq, err := g.UploadIQ(q)
	if err != nil {
		b.Fatal(err)
	}
	defer gq.Free()
	x, err := g.Upload(randTensor(rng, 1, rows))
	if err != nil {
		b.Fatal(err)
	}
	defer x.Free()
	const reps = 16
	run := func() {
		if err := g.BeginBatch(); err != nil {
			b.Fatal(err)
		}
		var last *Tensor
		for i := 0; i < reps; i++ {
			o, err := gq.MatMul(x)
			if err != nil {
				b.Fatal(err)
			}
			if last != nil {
				last.Free()
			}
			last = o
		}
		if _, err := last.DownloadRange(0, 4); err != nil {
			b.Fatal(err)
		}
		last.Free()
	}
	run()
	b.SetBytes(int64(reps * len(data)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
}

func BenchmarkGPUIQ1S(b *testing.B)   { benchIQ(b, quant.IQ1S, 2048, 12288) }
func BenchmarkGPUIQ2XXS(b *testing.B) { benchIQ(b, quant.IQ2XXS, 2048, 12288) }
func BenchmarkGPUIQ3XXS(b *testing.B) { benchIQ(b, quant.IQ3XXS, 2048, 12288) }
func BenchmarkGPUIQ4XS(b *testing.B)  { benchIQ(b, quant.IQ4XS, 2048, 12288) }

// An expert's down projection: a narrow input, few outputs.
func BenchmarkGPUIQ1SNarrow(b *testing.B) { benchIQ(b, quant.IQ1S, 512, 2048) }

func TestGPUIQExperts(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(73, 0))
	// Each type runs with the bank in one buffer and, as on a device
	// that binds less (dzn binds 128 MiB), split two experts a buffer.
	type tc struct {
		typ    uint32
		sliced bool
	}
	var cases []tc
	for _, typ := range []uint32{quant.IQ1S, quant.IQ1M, quant.IQ2XXS, quant.IQ2XS} {
		cases = append(cases, tc{typ, false}, tc{typ, true})
	}
	for _, c := range cases {
		typ := c.typ
		const rows, cols, n = 512, 40, 5
		// The experts run over int8 activations.
		const tol = 1e-2
		var raw [][]byte
		var ref [][]float32
		for e := 0; e < n; e++ {
			d := iqRandom(rng, typ, rows, cols)
			raw = append(raw, d)
			ref = append(ref, iqDequant(t, typ, rows, cols, d))
		}
		limit := g.maxStorage
		if c.sliced {
			g.maxStorage = uint64(rows/256*blockWords(typ)*cols*4) * 2
		}
		bank, err := g.UploadIQExperts(typ, rows, cols, raw)
		g.maxStorage = limit
		if err != nil {
			t.Fatal(err)
		}
		if c.sliced && len(bank.slices) != 3 {
			t.Fatalf("type %d: %d slices, want 3", typ, len(bank.slices))
		}
		picks := []int{3, 0, 4}
		w := []float32{0.5, -0.25, 2}
		idf := make([]float32, len(picks))
		for i, p := range picks {
			idf[i] = math.Float32frombits(uint32(p))
		}
		x := randTensor(rng, len(picks), rows)
		up := func(v []float32) *Tensor {
			gt, err := g.Upload(&tensai.Tensor{Shape: []int{len(v)}, Data: v})
			if err != nil {
				t.Fatal(err)
			}
			return gt
		}
		gx, gids, gw := up(x.Data), up(idf), up(w)
		dot := func(e, j int, xr []float32) (s, mag float64) {
			for i := 0; i < rows; i++ {
				p := float64(xr[i]) * float64(ref[e][j*rows+i])
				s += p
				mag += math.Abs(p)
			}
			return
		}
		// Picked, per-pick rows, into columns [3, 3+cols) of rows cols+5 wide.
		ocols := cols + 5
		out := up(make([]float32, len(picks)*ocols))
		if err := bank.MatMulPicked(gx, gids, len(picks), true, out, ocols, 3); err != nil {
			t.Fatal(err)
		}
		got := downloadT(t, out)
		for k, e := range picks {
			for j := 0; j < cols; j++ {
				want, mag := dot(e, j, x.Data[k*rows:(k+1)*rows])
				if d := math.Abs(float64(got[k*ocols+3+j]) - want); d > tol*(1+mag) {
					t.Fatalf("type %d picked %d col %d: gpu=%v ref=%v", typ, k, j, got[k*ocols+3+j], want)
				}
			}
		}
		// Picked for two tokens' rows, three picks each.
		pr := up(make([]float32, 2*len(picks)*cols))
		id6 := append(append([]float32(nil), idf...), idf[2], idf[0], idf[1])
		e6 := append(append([]int(nil), picks...), picks[2], picks[0], picks[1])
		gid6 := up(id6)
		if err := bank.MatMulPickedRows(gx, gid6, len(picks), 2, pr, cols, 0); err != nil {
			t.Fatal(err)
		}
		got = downloadT(t, pr)
		for k, e := range e6 {
			tk := k / len(picks)
			for j := 0; j < cols; j++ {
				want, mag := dot(e, j, x.Data[tk*rows:(tk+1)*rows])
				if d := math.Abs(float64(got[k*cols+j]) - want); d > tol*(1+mag) {
					t.Fatalf("type %d picked rows %d col %d: gpu=%v ref=%v", typ, k, j, got[k*cols+j], want)
				}
			}
		}
		pr.Free()
		gid6.Free()
		// The same picks grouped by expert.
		grp := []float32{0}
		seen := map[int]int{}
		var order []int
		for p, e := range e6 {
			if _, ok := seen[e]; !ok {
				seen[e] = len(order)
				order = append(order, e)
			}
			_ = p
		}
		grp[0] = math.Float32frombits(uint32(len(order)))
		for _, e := range order {
			row := make([]float32, 18)
			row[0] = math.Float32frombits(uint32(e))
			n := 0
			for p, pe := range e6 {
				if pe == e {
					row[2+n] = math.Float32frombits(uint32(p))
					n++
				}
			}
			row[1] = math.Float32frombits(uint32(n))
			grp = append(grp, row...)
		}
		ggrp := up(grp)
		pg := up(make([]float32, len(e6)*cols))
		if err := bank.MatMulGrouped(gx, ggrp, len(order), len(picks), 2, false, false, pg, cols, 0); err != nil {
			t.Fatal(err)
		}
		got = downloadT(t, pg)
		if len(order) == len(e6) {
			if err := bank.MatMulGrouped(gx, ggrp, len(order), len(picks), 2, false, true, pg, cols, 0); err != nil {
				t.Fatal(err)
			}
			got = downloadT(t, pg)
		}
		for k, e := range e6 {
			tk := k / len(picks)
			for j := 0; j < cols; j++ {
				want, mag := dot(e, j, x.Data[tk*rows:(tk+1)*rows])
				if d := math.Abs(float64(got[k*cols+j]) - want); d > tol*(1+mag) {
					t.Fatalf("type %d grouped %d col %d: gpu=%v ref=%v", typ, k, j, got[k*cols+j], want)
				}
			}
		}
		// Grouped over silu(g) * u, a row a pick.
		gu6 := randTensor(rng, len(e6), 2*rows)
		ggu6 := up(gu6.Data)
		if err := bank.MatMulGrouped(ggu6, ggrp, len(order), 1, len(e6), true, false, pg, cols, 0); err != nil {
			t.Fatal(err)
		}
		got = downloadT(t, pg)
		for k, e := range e6 {
			xr := make([]float32, rows)
			for i := range xr {
				g, u := float64(gu6.Data[k*2*rows+i]), float64(gu6.Data[k*2*rows+rows+i])
				xr[i] = float32(g / (1 + math.Exp(-g)) * u)
			}
			for j := 0; j < cols; j++ {
				want, mag := dot(e, j, xr)
				if d := math.Abs(float64(got[k*cols+j]) - want); d > tol*(1+mag) {
					t.Fatalf("type %d grouped glu %d col %d: gpu=%v ref=%v", typ, k, j, got[k*cols+j], want)
				}
			}
		}
		for _, x := range []*Tensor{ggrp, pg, ggu6} {
			x.Free()
		}
		// Mixed, accumulating onto ones.
		ones := make([]float32, cols)
		for i := range ones {
			ones[i] = 1
		}
		mix := up(ones)
		if err := bank.MatMulMixed(gx, gids, gw, len(picks), mix, true); err != nil {
			t.Fatal(err)
		}
		got = downloadT(t, mix)
		for j := 0; j < cols; j++ {
			want, mag := 1.0, 0.0
			for k, e := range picks {
				s, m := dot(e, j, x.Data[k*rows:(k+1)*rows])
				want += float64(w[k]) * s
				mag += math.Abs(float64(w[k])) * m
			}
			if d := math.Abs(float64(got[j]) - want); d > tol*(1+mag) {
				t.Fatalf("type %d mixed col %d: gpu=%v ref=%v", typ, j, got[j], want)
			}
		}
		// Mixed over silu(g) * u of rows twice as long.
		gu := randTensor(rng, len(picks), 2*rows)
		ggu := up(gu.Data)
		glu := up(make([]float32, cols))
		if err := bank.MatMulMixedGLU(ggu, gids, gw, len(picks), glu, false); err != nil {
			t.Fatal(err)
		}
		got = downloadT(t, glu)
		for j := 0; j < cols; j++ {
			want, mag := 0.0, 0.0
			for k, e := range picks {
				xr := make([]float32, rows)
				for i := range xr {
					g, u := float64(gu.Data[k*2*rows+i]), float64(gu.Data[k*2*rows+rows+i])
					xr[i] = float32(g / (1 + math.Exp(-g)) * u)
				}
				s, m := dot(e, j, xr)
				want += float64(w[k]) * s
				mag += math.Abs(float64(w[k])) * m
			}
			if d := math.Abs(float64(got[j]) - want); d > tol*(1+mag) {
				t.Fatalf("type %d mixed glu col %d: gpu=%v ref=%v", typ, j, got[j], want)
			}
		}
		// Two tokens' picks at once, each over silu(g) * u of its rows.
		picks2 := []int{3, 0, 4, 1, 2, 3}
		w2 := []float32{0.5, -0.25, 2, 1, 0.75, -1}
		id2 := make([]float32, len(picks2))
		for i, p := range picks2 {
			id2[i] = math.Float32frombits(uint32(p))
		}
		gu2 := randTensor(rng, len(picks2), 2*rows)
		ggu2, gid2, gw2 := up(gu2.Data), up(id2), up(w2)
		rows2 := up(make([]float32, 2*cols))
		if err := bank.MatMulMixedRows(ggu2, gid2, gw2, 3, 2, rows2, true, false); err != nil {
			t.Fatal(err)
		}
		got = downloadT(t, rows2)
		for tk := 0; tk < 2; tk++ {
			for j := 0; j < cols; j++ {
				want, mag := 0.0, 0.0
				for k := 3 * tk; k < 3*tk+3; k++ {
					xr := make([]float32, rows)
					for i := range xr {
						g, u := float64(gu2.Data[k*2*rows+i]), float64(gu2.Data[k*2*rows+rows+i])
						xr[i] = float32(g / (1 + math.Exp(-g)) * u)
					}
					s, m := dot(picks2[k], j, xr)
					want += float64(w2[k]) * s
					mag += math.Abs(float64(w2[k])) * m
				}
				if d := math.Abs(float64(got[tk*cols+j]) - want); d > tol*(1+mag) {
					t.Fatalf("type %d mixed rows token %d col %d: gpu=%v ref=%v", typ, tk, j, got[tk*cols+j], want)
				}
			}
		}
		for _, x := range []*Tensor{ggu2, gid2, gw2, rows2} {
			x.Free()
		}
		for _, x := range []*Tensor{gx, gids, gw, out, mix, ggu, glu} {
			x.Free()
		}
		bank.Free()
	}
}

func downloadT(t *testing.T, x *Tensor) []float32 {
	t.Helper()
	d, err := x.Download()
	if err != nil {
		t.Fatal(err)
	}
	return d.Data
}

// TestGPUIQExpertsChain runs the decode-shaped sequence the hybrid MoE
// records in one batch: views of one upload for the input, ids and
// weights, gate and up into one scratch, GLUSplit, the mixed down.
func TestGPUIQExpertsChain(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(74, 0))
	const hs, ff, n, k = 512, 256, 6, 3
	bank := func(typ uint32, rows, cols int) *IQExperts {
		var raw [][]byte
		for e := 0; e < n; e++ {
			raw = append(raw, iqRandom(rng, typ, rows, cols))
		}
		b, err := g.UploadIQExperts(typ, rows, cols, raw)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	gate, up, down := bank(quant.IQ1S, hs, ff), bank(quant.IQ1S, hs, ff), bank(quant.IQ2XXS, ff, hs)
	in := make([]float32, hs+128)
	for i := 0; i < hs; i++ {
		in[i] = rng.Float32() - 0.5
	}
	for i, e := range []uint32{4, 1, 5} {
		in[hs+i] = math.Float32frombits(e)
		in[hs+64+i] = 0.3
	}
	tin, err := g.Upload(&tensai.Tensor{Shape: []int{len(in)}, Data: in})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := tin.View(0, hs)
	ids, _ := tin.View(hs, k)
	w, _ := tin.View(hs+64, k)
	gu, _ := g.NewZeroTensor(k, 2*ff)
	out, _ := g.NewZeroTensor(hs)
	for step := 0; step < 3; step++ {
		if err := g.BeginBatch(); err != nil {
			t.Fatal(err)
		}
		if err := gate.MatMulPicked(x, ids, k, false, gu, 2*ff, 0); err != nil {
			t.Fatal(err)
		}

		if err := up.MatMulPicked(x, ids, k, false, gu, 2*ff, ff); err != nil {
			t.Fatal(err)
		}
		act, err := gu.GLUSplit(ff, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := down.MatMulMixed(act, ids, w, k, out, false); err != nil {
			t.Fatal(err)
		}
		if err := g.Flush(); err != nil {
			t.Fatal("after down: ", err)
		}
		act.Free()
		downloadT(t, out)
	}
}

// BenchmarkGPUIQExpertsStep times one hybrid MoE layer at Qwen4's shapes
// (256 experts, top 8, hidden 2048, expert width 512): the upload, the
// four dispatches and the readback. Split reports the pieces.
func BenchmarkGPUIQExpertsStep(b *testing.B) {
	g, err := Open()
	if err != nil {
		b.Skipf("wgpu unavailable: %v", err)
	}
	defer g.Close()
	rng := rand.New(rand.NewPCG(75, 0))
	const hs, ff, n, k = 2048, 512, 256, 8
	bank := func(typ uint32, rows, cols int) *IQExperts {
		var raw [][]byte
		for e := 0; e < n; e++ {
			raw = append(raw, iqRandom(rng, typ, rows, cols))
		}
		q, err := g.UploadIQExperts(typ, rows, cols, raw)
		if err != nil {
			b.Fatal(err)
		}
		return q
	}
	gate, up, down := bank(quant.IQ2XXS, hs, ff), bank(quant.IQ2XXS, hs, ff), bank(quant.IQ2XS, ff, hs)
	gu, _ := g.NewZeroTensor(k, 2*ff)
	out, _ := g.NewZeroTensor(hs)
	in := make([]float32, hs+128)
	step := func(compute bool) {
		for i := 0; i < hs; i++ {
			in[i] = rng.Float32() - 0.5
		}
		for i := 0; i < k; i++ {
			in[hs+i] = math.Float32frombits(uint32(rng.IntN(n)))
			in[hs+64+i] = 0.125
		}
		tin, _ := g.Upload(&tensai.Tensor{Shape: []int{len(in)}, Data: in})
		x, _ := tin.View(0, hs)
		ids, _ := tin.View(hs, k)
		w, _ := tin.View(hs+64, k)
		g.BeginBatch()
		if compute {
			gate.MatMulPicked(x, ids, k, false, gu, 2*ff, 0)
			up.MatMulPicked(x, ids, k, false, gu, 2*ff, ff)
			act, _ := gu.GLUSplit(ff, false)
			down.MatMulMixed(act, ids, w, k, out, false)
			act.Free()
		}
		g.Flush()
		out.Download()
		tin.Free()
	}
	for _, gap := range []time.Duration{0, 2 * time.Millisecond, 5 * time.Millisecond} {
		for _, compute := range []bool{false, true} {
			step(compute)
			var busy time.Duration
			const reps = 100
			for i := 0; i < reps; i++ {
				if gap > 0 {
					// Keep a core busy the way a CPU layer would, rather
					// than sleeping.
					for end := time.Now().Add(gap); time.Now().Before(end); {
					}
				}
				start := time.Now()
				step(compute)
				busy += time.Since(start)
			}
			b.Logf("gap=%v compute=%v: %v per layer", gap, compute, busy/reps)
		}
	}
	for i := 0; i < b.N; i++ {
		step(true)
	}
}

func TestGPUKQuantMatMul(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(76, 0))
	for _, tc := range []struct {
		name string
		typ  uint32
		cols int
	}{{"Q4_K", typeQ4K, 37}, {"Q5_K", typeQ5K, 37}, {"Q6_K", typeQ6K, 37},
		{"Q4_K wide", typeQ4K, 4099}, {"Q5_K wide", typeQ5K, 4099}, {"Q6_K wide", typeQ6K, 4099},
		{"Q8_0", typeQ80, 37}, {"Q8_0 wide", typeQ80, 4099}} {
		const rows, m = 512, 19
		// Several rows go through int8 activations.
		const tol = 1e-2
		cols := tc.cols
		bb := blockBytes(tc.typ)
		data := make([]byte, cols*rows/256*bb)
		for i := range data {
			data[i] = byte(rng.Uint32())
		}
		for b := 0; b < len(data)/bb; b++ {
			blk := data[b*bb : (b+1)*bb]
			small := func(off int) { binary.LittleEndian.PutUint16(blk[off:], 0x1c00+uint16(rng.IntN(0x400))) }
			if tc.typ == typeQ80 {
				for i := 0; i < 8; i++ {
					small(34 * i)
				}
			} else if tc.typ == typeQ6K {
				small(208)
			} else {
				small(0)
				small(2)
			}
		}
		ref := iqDequant(t, tc.typ, rows, cols, data)
		// The wide cases also go up as a device that binds less takes
		// them: a run of columns a buffer.
		limit := g.maxStorage
		if tc.cols > 1000 {
			g.maxStorage = uint64(len(data)) / 3
		}
		gq, err := g.UploadBlocks(tc.typ, rows, cols, data)
		g.maxStorage = limit
		if err != nil {
			t.Fatal(err)
		}
		if tc.cols > 1000 && len(gq.bufs) < 3 {
			t.Fatalf("%s: %d buffers, want the matrix split", tc.name, len(gq.bufs))
		}
		x := randTensor(rng, m, rows)
		gx, _ := g.Upload(x)
		got, err := gq.MatMul(gx)
		if err != nil {
			t.Fatal(err)
		}
		out := downloadT(t, got)
		for r := 0; r < m; r++ {
			for j := 0; j < cols; j++ {
				var want, mag float64
				for i := 0; i < rows; i++ {
					p := float64(x.Data[r*rows+i]) * float64(ref[j*rows+i])
					want += p
					mag += math.Abs(p)
				}
				if d := math.Abs(float64(out[r*cols+j]) - want); d > tol*(1+mag) {
					t.Fatalf("%s row %d col %d: gpu=%v ref=%v", tc.name, r, j, out[r*cols+j], want)
				}
			}
		}
		// One row stays in f32.
		x1, _ := gx.View(0, rows)
		one := downloadT(t, mustT(t)(gq.MatMul(x1)))
		for j := 0; j < cols; j++ {
			var want, mag float64
			for i := 0; i < rows; i++ {
				p := float64(x.Data[i]) * float64(ref[j*rows+i])
				want += p
				mag += math.Abs(p)
			}
			if d := math.Abs(float64(one[j]) - want); d > 1e-4*(1+mag) {
				t.Fatalf("%s one row col %d: gpu=%v ref=%v", tc.name, j, one[j], want)
			}
		}
		// silu(g) * u of rows twice as long.
		x2 := randTensor(rng, m, 2*rows)
		gx2, _ := g.Upload(x2)
		got2, err := gq.MatMulGLU(gx2, nil)
		if err != nil {
			t.Fatal(err)
		}
		out2 := downloadT(t, got2)
		for r := 0; r < m; r++ {
			for j := 0; j < cols; j++ {
				var want, mag float64
				for i := 0; i < rows; i++ {
					gv, uv := float64(x2.Data[r*2*rows+i]), float64(x2.Data[r*2*rows+rows+i])
					p := float64(float32(gv/(1+math.Exp(-gv))*uv)) * float64(ref[j*rows+i])
					want += p
					mag += math.Abs(p)
				}
				if d := math.Abs(float64(out2[r*cols+j]) - want); d > tol*(1+mag) {
					t.Fatalf("%s glu row %d col %d: gpu=%v ref=%v", tc.name, r, j, out2[r*cols+j], want)
				}
			}
		}
		// Combined into three streams of ones a row, under their gates.
		{
			ones := make([]float32, m*3*cols)
			for i := range ones {
				ones[i] = 1
			}
			gates := make([]float32, m*3)
			for i := range gates {
				gates[i] = float32(i%5) - 2
			}
			res, _ := g.Upload(&tensai.Tensor{Shape: []int{m * 3 * cols}, Data: ones})
			inj, _ := g.Upload(&tensai.Tensor{Shape: []int{m * 3}, Data: gates})
			if err := gq.MatMulCombine(gx, res, inj, 3); err != nil {
				t.Fatal(err)
			}
			rc := downloadT(t, res)
			for r := 0; r < m; r++ {
				for s := 0; s < 3; s++ {
					l := float64(gates[r*3+s])
					for j := 0; j < cols; j++ {
						want := 1 + 2/(1+math.Exp(-l))*float64(out[r*cols+j])
						if d := math.Abs(float64(rc[(r*3+s)*cols+j]) - want); d > 1e-4*(1+math.Abs(want)) {
							t.Fatalf("%s combine row %d stream %d col %d: gpu=%v want %v", tc.name, r, s, j, rc[(r*3+s)*cols+j], want)
						}
					}
				}
			}
			res.Free()
			inj.Free()
		}
		got2.Free()
		gx2.Free()
		got.Free()
		gx.Free()
		gq.Free()
	}
}

// mustT fails t on a non-nil error and passes the tensor on.
func mustT(t *testing.T) func(*Tensor, error) *Tensor {
	return func(x *Tensor, err error) *Tensor {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
}
