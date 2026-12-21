//go:build (wgpu || wgpu24) && (linux || darwin || windows)

package gpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/mattn/tensai"
	"github.com/mattn/tensai/internal/dims"
	"github.com/mattn/tensai/internal/kernels"
	"github.com/mattn/tensai/quant"
)

func openTestGPU(t *testing.T) *Device {
	t.Helper()
	g, err := Open()
	if err != nil {
		t.Skipf("wgpu unavailable: %v", err)
	}
	return g
}

func TestGPUMatMul(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()

	rng := rand.New(rand.NewPCG(7, 0))
	cases := [][2][]int{
		{{3, 4}, {4, 5}},
		{{2, 3, 4}, {2, 4, 5}},
		{{3, 4}, {6, 4, 5}},
		{{6, 3, 4}, {4, 5}},
		{{2, 1, 3, 4}, {1, 5, 4, 2}},
		{{1, 17, 9}, {4, 9, 33}}, // not multiples of the 8x8 workgroup
	}
	for _, c := range cases {
		a, b := randTensor(rng, c[0]...), randTensor(rng, c[1]...)
		got, err := g.MatMul(a, b)
		if err != nil {
			t.Fatalf("gpu matmul %v*%v: %v", c[0], c[1], err)
		}
		want, err := tensai.MatMul(a, b)
		if err != nil {
			t.Fatalf("cpu matmul: %v", err)
		}
		if !dims.Same(got.Shape, want.Shape) {
			t.Fatalf("shape: got %v want %v", got.Shape, want.Shape)
		}
		for i := range want.Data {
			if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 1e-4 {
				t.Fatalf("%v*%v element %d: gpu=%v cpu=%v", c[0], c[1], i, got.Data[i], want.Data[i])
			}
		}
	}

	if _, err := g.MatMul(randTensor(rng, 2, 3), randTensor(rng, 4, 5)); err == nil {
		t.Fatal("expected shape mismatch error")
	}
	if _, err := g.MatMul(randTensor(rng, 4), randTensor(rng, 4, 5)); err == nil {
		t.Fatal("expected error for 1-D operand")
	}
}

func TestGPUAdapterSelection(t *testing.T) {
	// Power preference is a hint, so with any adapter set this must still
	// succeed and report a name.
	g, err := Open(LowPower)
	if err != nil {
		t.Skipf("wgpu unavailable: %v", err)
	}
	defer g.Close()
	if g.Name() == "" {
		t.Fatal("adapter name is empty")
	}
	t.Logf("adapter: %s", g.Name())

	x, err := tensai.NewTensorFromSlice([]tensai.Float{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	got, err := g.MatMul(x, x)
	if err != nil {
		t.Fatalf("gpu matmul: %v", err)
	}
	want := []tensai.Float{7, 10, 15, 22}
	for i, v := range want {
		if got.Data[i] != v {
			t.Fatalf("element %d: got %v want %v", i, got.Data[i], v)
		}
	}
}

func TestGPUTensorResident(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(11, 0))

	// A weight uploaded once serves several MatMuls without re-upload.
	w := randTensor(rng, 64, 32)
	gw, err := g.Upload(w)
	if err != nil {
		t.Fatalf("upload: %v", err)
	}
	defer gw.Free()
	if !dims.Same(gw.Shape(), []int{64, 32}) || gw.Size() != 64*32 {
		t.Fatalf("shape/size: %v %d", gw.Shape(), gw.Size())
	}
	for i := 0; i < 3; i++ {
		x := randTensor(rng, 4, 5, 64)
		gx, err := g.Upload(x)
		if err != nil {
			t.Fatalf("upload x: %v", err)
		}
		gy, err := gx.MatMul(gw)
		if err != nil {
			t.Fatalf("resident matmul: %v", err)
		}
		got, err := gy.Download()
		if err != nil {
			t.Fatalf("download: %v", err)
		}
		want, err := tensai.MatMul(x, w)
		if err != nil {
			t.Fatalf("cpu matmul: %v", err)
		}
		if !dims.Same(got.Shape, want.Shape) {
			t.Fatalf("shape: got %v want %v", got.Shape, want.Shape)
		}
		for j := range want.Data {
			if diff := math.Abs(float64(got.Data[j] - want.Data[j])); diff > 1e-4 {
				t.Fatalf("round %d element %d: gpu=%v cpu=%v", i, j, got.Data[j], want.Data[j])
			}
		}
		gy.Free()
		gx.Free()
	}
}

func TestGPUTensorChain(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(12, 0))

	// (a @ b) @ c entirely on the Device: the intermediate never touches the
	// host.
	a, b, c := randTensor(rng, 2, 4, 8), randTensor(rng, 2, 8, 3), randTensor(rng, 2, 3, 6)
	ga, err := g.Upload(a)
	if err != nil {
		t.Fatal(err)
	}
	defer ga.Free()
	gb, err := g.Upload(b)
	if err != nil {
		t.Fatal(err)
	}
	defer gb.Free()
	gc, err := g.Upload(c)
	if err != nil {
		t.Fatal(err)
	}
	defer gc.Free()

	ab, err := ga.MatMul(gb)
	if err != nil {
		t.Fatalf("a@b: %v", err)
	}
	defer ab.Free()
	abc, err := ab.MatMul(gc)
	if err != nil {
		t.Fatalf("(a@b)@c: %v", err)
	}
	got, err := abc.Download()
	if err != nil {
		t.Fatalf("download: %v", err)
	}
	wantAB, err := tensai.MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	want, err := tensai.MatMul(wantAB, c)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want.Data {
		if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 1e-4 {
			t.Fatalf("element %d: gpu=%v cpu=%v", i, got.Data[i], want.Data[i])
		}
	}

	if _, err := ab.MatMul(ab); err == nil {
		t.Fatal("expected shape mismatch error for (2,4,3)@(2,4,3)")
	}
	abc.Free()
	if _, err := abc.Download(); err == nil {
		t.Fatal("expected error downloading a freed tensor")
	}
	if _, err := abc.MatMul(ga); err == nil {
		t.Fatal("expected error using a freed tensor")
	}
	abc.Free() // second Free is a no-op
}

// cpuSoftmaxLast applies softmax along the last axis, in place.
func cpuSoftmaxLast(x *tensai.Tensor) {
	n := x.Shape[len(x.Shape)-1]
	for pos := 0; pos < len(x.Data); pos += n {
		row := x.Data[pos : pos+n]
		maxv := row[0]
		for _, v := range row[1:] {
			if v > maxv {
				maxv = v
			}
		}
		var sum tensai.Float
		for i, v := range row {
			row[i] = kernels.ExpF(v - maxv)
			sum += row[i]
		}
		for i := range row {
			row[i] /= sum
		}
	}
}

func TestGPUKernels(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(15, 0))

	// MatMulT against MatMul on a materialized transpose, batched.
	a, b := randTensor(rng, 3, 5, 8), randTensor(rng, 3, 7, 8)
	ga, _ := g.Upload(a)
	gb, _ := g.Upload(b)
	defer ga.Free()
	defer gb.Free()
	gt, err := ga.MatMulT(gb)
	if err != nil {
		t.Fatalf("matmul-t: %v", err)
	}
	defer gt.Free()
	got, err := gt.Download()
	if err != nil {
		t.Fatal(err)
	}
	bt, err := b.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	want, err := tensai.MatMul(a, bt)
	if err != nil {
		t.Fatal(err)
	}
	if !dims.Same(got.Shape, want.Shape) {
		t.Fatalf("matmul-t shape: got %v want %v", got.Shape, want.Shape)
	}
	for i := range want.Data {
		if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 1e-4 {
			t.Fatalf("matmul-t element %d: gpu=%v cpu=%v", i, got.Data[i], want.Data[i])
		}
	}
	if _, err := ga.MatMulT(gt); err == nil { // (3,5,8) @ (3,5,7)^T: k mismatch
		t.Fatal("expected matmul-t shape mismatch error")
	}

	// Scale in place.
	x := randTensor(rng, 4, 33)
	gx, _ := g.Upload(x)
	defer gx.Free()
	if err := gx.Scale(0.5); err != nil {
		t.Fatalf("scale: %v", err)
	}
	sGot, err := gx.Download()
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range x.Data {
		if diff := math.Abs(float64(sGot.Data[i] - v*0.5)); diff > 1e-6 {
			t.Fatalf("scale element %d: gpu=%v want=%v", i, sGot.Data[i], v*0.5)
		}
	}

	// Softmax over the last axis; 300 columns exercise the strided loops
	// beyond one 256-lane workgroup pass.
	for _, shape := range [][]int{{5, 30}, {2, 3, 300}} {
		y := randTensor(rng, shape...)
		gy, _ := g.Upload(y)
		sm, err := gy.Softmax()
		if err != nil {
			t.Fatalf("softmax %v: %v", shape, err)
		}
		smGot, err := sm.Download()
		if err != nil {
			t.Fatal(err)
		}
		cpuSoftmaxLast(y)
		for i := range y.Data {
			if diff := math.Abs(float64(smGot.Data[i] - y.Data[i])); diff > 1e-5 {
				t.Fatalf("softmax %v element %d: gpu=%v cpu=%v", shape, i, smGot.Data[i], y.Data[i])
			}
		}
		sm.Free()
		gy.Free()
	}
}

func TestGPUAttention(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(16, 0))

	// Batched single-head attention entirely on the Device vs the same math
	// on the CPU tensor ops.
	q, k, v := randTensor(rng, 2, 6, 8), randTensor(rng, 2, 6, 8), randTensor(rng, 2, 6, 8)
	gq, _ := g.Upload(q)
	gk, _ := g.Upload(k)
	gv, _ := g.Upload(v)
	defer gq.Free()
	defer gk.Free()
	defer gv.Free()

	out, err := gq.Attention(gk, gv)
	if err != nil {
		t.Fatalf("attention: %v", err)
	}
	defer out.Free()
	got, err := out.Download()
	if err != nil {
		t.Fatal(err)
	}

	kt, err := k.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	scores, err := tensai.MatMul(q, kt)
	if err != nil {
		t.Fatal(err)
	}
	scores.Scale(1 / kernels.SqrtF(8))
	cpuSoftmaxLast(scores)
	want, err := tensai.MatMul(scores, v)
	if err != nil {
		t.Fatal(err)
	}
	if !dims.Same(got.Shape, want.Shape) {
		t.Fatalf("shape: got %v want %v", got.Shape, want.Shape)
	}
	for i := range want.Data {
		if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 1e-4 {
			t.Fatalf("element %d: gpu=%v cpu=%v", i, got.Data[i], want.Data[i])
		}
	}
}

// cpuAttention is the reference softmax(q*k^T/sqrt(d))*v on CPU tensors.
func cpuAttention(t *testing.T, q, k, v *tensai.Tensor) *tensai.Tensor {
	t.Helper()
	kt, err := k.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	s, err := tensai.MatMul(q, kt)
	if err != nil {
		t.Fatal(err)
	}
	s.Scale(1 / kernels.SqrtF(tensai.Float(q.Shape[len(q.Shape)-1])))
	cpuSoftmaxLast(s)
	out, err := tensai.MatMul(s, v)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestGPUMultiHeadAttention(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(17, 0))

	const batch, seq, seqKV, heads, dh = 2, 5, 7, 3, 4
	const d = heads * dh
	q := randTensor(rng, batch, seq, d)
	k := randTensor(rng, batch, seqKV, d)
	v := randTensor(rng, batch, seqKV, d)
	gq, _ := g.Upload(q)
	gk, _ := g.Upload(k)
	gv, _ := g.Upload(v)
	defer gq.Free()
	defer gk.Free()
	defer gv.Free()

	out, err := gq.MultiHeadAttention(gk, gv, heads)
	if err != nil {
		t.Fatalf("multi-head attention: %v", err)
	}
	defer out.Free()
	got, err := out.Download()
	if err != nil {
		t.Fatal(err)
	}
	if !dims.Same(got.Shape, []int{batch, seq, d}) {
		t.Fatalf("shape: got %v", got.Shape)
	}

	// Reference: slice each head out of the packed layout, run single-head
	// attention on the CPU, and scatter the result back.
	want := tensai.NewTensor(batch, seq, d)
	for b := 0; b < batch; b++ {
		for h := 0; h < heads; h++ {
			slice := func(x *tensai.Tensor, rows int) *tensai.Tensor {
				s := tensai.NewTensor(rows, dh)
				for r := 0; r < rows; r++ {
					for c := 0; c < dh; c++ {
						s.Data[r*dh+c] = x.Data[(b*rows+r)*d+h*dh+c]
					}
				}
				return s
			}
			ho := cpuAttention(t, slice(q, seq), slice(k, seqKV), slice(v, seqKV))
			for r := 0; r < seq; r++ {
				for c := 0; c < dh; c++ {
					want.Data[(b*seq+r)*d+h*dh+c] = ho.Data[r*dh+c]
				}
			}
		}
	}
	for i := range want.Data {
		if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 1e-4 {
			t.Fatalf("element %d: gpu=%v cpu=%v", i, got.Data[i], want.Data[i])
		}
	}

	// heads=1 must agree with the single-head Attention path.
	qs := randTensor(rng, 2, 6, 8)
	ks := randTensor(rng, 2, 6, 8)
	vs := randTensor(rng, 2, 6, 8)
	gqs, _ := g.Upload(qs)
	gks, _ := g.Upload(ks)
	gvs, _ := g.Upload(vs)
	defer gqs.Free()
	defer gks.Free()
	defer gvs.Free()
	mh, err := gqs.MultiHeadAttention(gks, gvs, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer mh.Free()
	sh, err := gqs.Attention(gks, gvs)
	if err != nil {
		t.Fatal(err)
	}
	defer sh.Free()
	mhT, _ := mh.Download()
	shT, _ := sh.Download()
	for i := range shT.Data {
		if diff := math.Abs(float64(mhT.Data[i] - shT.Data[i])); diff > 1e-5 {
			t.Fatalf("heads=1 mismatch at %d: %v vs %v", i, mhT.Data[i], shT.Data[i])
		}
	}

	if _, err := gq.MultiHeadAttention(gk, gv, 5); err == nil {
		t.Fatal("expected error: 5 heads do not divide d=12")
	}
	if _, err := gq.MultiHeadAttention(gqs, gqs, 2); err == nil {
		t.Fatal("expected shape mismatch error")
	}
}

// cpuCausalAttention is single-head causal attention on the CPU: query i
// attends to key positions 0..i+(seqKV-seqQ).
func cpuCausalAttention(t *testing.T, q, k, v *tensai.Tensor) *tensai.Tensor {
	t.Helper()
	seq, d := q.Shape[0], q.Shape[1]
	seqKV := k.Shape[0]
	out := tensai.NewTensor(seq, d)
	scores := make([]float64, seqKV)
	for i := 0; i < seq; i++ {
		limit := i + seqKV - seq + 1
		maxs := math.Inf(-1)
		for j := 0; j < limit; j++ {
			var s float64
			for c := 0; c < d; c++ {
				s += float64(q.Data[i*d+c]) * float64(k.Data[j*d+c])
			}
			s /= math.Sqrt(float64(d))
			scores[j] = s
			if s > maxs {
				maxs = s
			}
		}
		var sum float64
		for j := 0; j < limit; j++ {
			scores[j] = math.Exp(scores[j] - maxs)
			sum += scores[j]
		}
		for j := 0; j < limit; j++ {
			p := float32(scores[j] / sum)
			for c := 0; c < d; c++ {
				out.Data[i*d+c] += p * v.Data[j*d+c]
			}
		}
	}
	return out
}

func TestGPUCausalAttention(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(19, 0))

	// Prefill shape: seqQ == seqKV, single head.
	q, k, v := randTensor(rng, 6, 8), randTensor(rng, 6, 8), randTensor(rng, 6, 8)
	gq, _ := g.Upload(q)
	gk, _ := g.Upload(k)
	gv, _ := g.Upload(v)
	defer gq.Free()
	defer gk.Free()
	defer gv.Free()
	out, err := gq.CausalAttention(gk, gv)
	if err != nil {
		t.Fatalf("causal attention: %v", err)
	}
	defer out.Free()
	got, err := out.Download()
	if err != nil {
		t.Fatal(err)
	}
	want := cpuCausalAttention(t, q, k, v)
	for i := range want.Data {
		if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 1e-4 {
			t.Fatalf("element %d: gpu=%v cpu=%v", i, got.Data[i], want.Data[i])
		}
	}

	// Chunked decode: 3 fresh queries against 7 cached positions.
	q2, k2, v2 := randTensor(rng, 3, 8), randTensor(rng, 7, 8), randTensor(rng, 7, 8)
	gq2, _ := g.Upload(q2)
	gk2, _ := g.Upload(k2)
	gv2, _ := g.Upload(v2)
	defer gq2.Free()
	defer gk2.Free()
	defer gv2.Free()
	out2, err := gq2.CausalAttention(gk2, gv2)
	if err != nil {
		t.Fatalf("causal attention kv>q: %v", err)
	}
	defer out2.Free()
	got2, err := out2.Download()
	if err != nil {
		t.Fatal(err)
	}
	want2 := cpuCausalAttention(t, q2, k2, v2)
	for i := range want2.Data {
		if diff := math.Abs(float64(got2.Data[i] - want2.Data[i])); diff > 1e-4 {
			t.Fatalf("kv>q element %d: gpu=%v cpu=%v", i, got2.Data[i], want2.Data[i])
		}
	}

	if _, err := gq2.CausalAttention(gq2, gq2); err != nil {
		t.Fatalf("seqKV == seqQ must be accepted: %v", err)
	}
	if _, err := gk2.CausalAttention(gq2, gq2); err == nil {
		t.Fatal("expected error for seqKV < seqQ")
	}
}

func TestGPUCausalMultiHead(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(20, 0))

	const seq, seqKV, heads, dh = 5, 9, 3, 4
	const d = heads * dh
	q, k, v := randTensor(rng, seq, d), randTensor(rng, seqKV, d), randTensor(rng, seqKV, d)
	gq, _ := g.Upload(q)
	gk, _ := g.Upload(k)
	gv, _ := g.Upload(v)
	defer gq.Free()
	defer gk.Free()
	defer gv.Free()
	out, err := gq.CausalMultiHeadAttention(gk, gv, heads)
	if err != nil {
		t.Fatalf("causal mha: %v", err)
	}
	defer out.Free()
	got, err := out.Download()
	if err != nil {
		t.Fatal(err)
	}

	// Reference: slice heads out, run single-head causal attention.
	want := tensai.NewTensor(seq, d)
	for h := 0; h < heads; h++ {
		slice := func(x *tensai.Tensor, rows int) *tensai.Tensor {
			s := tensai.NewTensor(rows, dh)
			for r := 0; r < rows; r++ {
				copy(s.Data[r*dh:(r+1)*dh], x.Data[r*d+h*dh:r*d+(h+1)*dh])
			}
			return s
		}
		ho := cpuCausalAttention(t, slice(q, seq), slice(k, seqKV), slice(v, seqKV))
		for r := 0; r < seq; r++ {
			copy(want.Data[r*d+h*dh:r*d+(h+1)*dh], ho.Data[r*dh:(r+1)*dh])
		}
	}
	for i := range want.Data {
		if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 1e-4 {
			t.Fatalf("element %d: gpu=%v cpu=%v", i, got.Data[i], want.Data[i])
		}
	}
}

func TestGPUDispatch2D(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(18, 0))

	// 70000 rows exceed the 65535 single-axis dispatch limit, exercising
	// the 2-D workgroup grid in softmax.
	x := randTensor(rng, 70000, 8)
	gx, err := g.Upload(x)
	if err != nil {
		t.Fatal(err)
	}
	defer gx.Free()
	sm, err := gx.Softmax()
	if err != nil {
		t.Fatalf("softmax: %v", err)
	}
	defer sm.Free()
	got, err := sm.Download()
	if err != nil {
		t.Fatal(err)
	}
	cpuSoftmaxLast(x)
	for i := range x.Data {
		if diff := math.Abs(float64(got.Data[i] - x.Data[i])); diff > 1e-5 {
			t.Fatalf("softmax element %d: gpu=%v cpu=%v", i, got.Data[i], x.Data[i])
		}
	}

	// 17.4M elements exceed 65535 workgroups of 256 lanes for scale.
	y := randTensor(rng, 68000, 256)
	gy, err := g.Upload(y)
	if err != nil {
		t.Fatal(err)
	}
	defer gy.Free()
	if err := gy.Scale(2); err != nil {
		t.Fatalf("scale: %v", err)
	}
	sGot, err := gy.Download()
	if err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{0, 12345, len(y.Data) / 2, len(y.Data) - 1} {
		if diff := math.Abs(float64(sGot.Data[i] - y.Data[i]*2)); diff > 1e-5 {
			t.Fatalf("scale element %d: gpu=%v want=%v", i, sGot.Data[i], y.Data[i]*2)
		}
	}
}

func TestGPUMatMulLarge(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()

	rng := rand.New(rand.NewPCG(8, 0))
	a, b := randTensor(rng, 8, 64, 96), randTensor(rng, 8, 96, 80)
	got, err := g.MatMul(a, b)
	if err != nil {
		t.Fatalf("gpu matmul: %v", err)
	}
	want, err := tensai.MatMul(a, b)
	if err != nil {
		t.Fatalf("cpu matmul: %v", err)
	}
	for i := range want.Data {
		// f32 accumulation order differs between CPU and Device.
		if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 1e-2 {
			t.Fatalf("element %d: gpu=%v cpu=%v", i, got.Data[i], want.Data[i])
		}
	}
}

func TestGPUQ8MatMul(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()

	rng := rand.New(rand.NewPCG(61, 0))
	for _, c := range []struct{ m, rows, cols int }{
		{1, 256, 512},
		{3, 64, 33},   // cols not a multiple of 4: guarded tail
		{5, 33, 7},    // odd rows: interleave pad must not leak
		{1, 33, 7},    // matvec over a partial last row quad
		{1, 86, 40},   // partial quad, owned by a lane past the first stride
		{40, 34, 64},  // integer path over a partial quad
		{70, 130, 33}, // tiled path: row, K-slice, and col tails at once
		{32, 64, 64},  // tiled path: exact tile boundaries
	} {
		w := tensai.RandomMatrix(c.rows, c.cols, rng)
		q := quant.Quantize(w)
		gq, err := g.UploadQ8(q)
		if err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		x := randTensor(rng, c.m, c.rows)
		gx, err := g.Upload(x)
		if err != nil {
			t.Fatal(err)
		}
		got, err := gq.MatMul(gx)
		if err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		out, err := got.Download()
		if err != nil {
			t.Fatal(err)
		}

		// Reference: the same dequantized weights on the CPU. The Device
		// multiplies f32 activations (no 7-bit activation step), so the
		// comparison is float tolerance, not bit equality. The integer
		// path additionally quantizes activations to int8 per row —
		// mirror it so the reference tracks what the kernel computes.
		if c.m >= 32 && g.IntDot() {
			for r := 0; r < c.m; r++ {
				row := x.Data[r*c.rows : (r+1)*c.rows]
				mx := 0.0
				for _, v := range row {
					mx = math.Max(mx, math.Abs(float64(v)))
				}
				scale := math.Max(mx, 1e-20) / 127
				for i, v := range row {
					q := math.RoundToEven(math.Min(127, math.Max(-127, float64(v)/scale)))
					row[i] = float32(q * scale)
				}
			}
		}
		for r := 0; r < c.m; r++ {
			for j := 0; j < c.cols; j++ {
				var want float64
				for i := 0; i < c.rows; i++ {
					wq := float64(q.Q[q.Index(i, j)]) * float64(q.Scale[j])
					want += float64(x.Data[r*c.rows+i]) * wq
				}
				gotv := float64(out.Data[r*c.cols+j])
				if diff := math.Abs(gotv - want); diff > 1e-3*(1+math.Abs(want)) {
					t.Fatalf("%v row %d col %d: gpu=%v cpu=%v", c, r, j, gotv, want)
				}
			}
		}
		got.Free()
		gx.Free()
		gq.Free()
	}

	q := quant.Quantize(tensai.RandomMatrix(8, 8, rng))
	gq, err := g.UploadQ8(q)
	if err != nil {
		t.Fatal(err)
	}
	defer gq.Free()
	gx, err := g.Upload(randTensor(rng, 2, 7))
	if err != nil {
		t.Fatal(err)
	}
	defer gx.Free()
	if _, err := gq.MatMul(gx); err == nil {
		t.Fatal("expected shape mismatch error")
	}
}

// BenchmarkGPUQ8MatVec measures the decode shape — one activation row
// against a large resident weight — for the int8 kernel next to the f32
// matmul it replaces. 2048x8192 keeps the f32 twin (64MB) under modest
// device storage limits (dzn stops at 128MB).
func TestGPUWindowedAttention(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(73, 0))

	const heads, kvHeads, dh = 2, 1, 8
	const d, kvDim = heads * dh, kvHeads * dh
	const seqKV, window = 9, 3
	k := randTensor(rng, seqKV, kvDim)
	v := randTensor(rng, seqKV, kvDim)
	gk, err := g.Upload(k)
	if err != nil {
		t.Fatal(err)
	}
	defer gk.Free()
	gv, err := g.Upload(v)
	if err != nil {
		t.Fatal(err)
	}
	defer gv.Free()
	for _, seq := range []int{1, 4} {
		q := randTensor(rng, seq, d)
		gq, err := g.Upload(q)
		if err != nil {
			t.Fatal(err)
		}
		got, err := gq.GroupedCausalAttention(gk, gv, heads, kvHeads, seqKV, window)
		if err != nil {
			t.Fatalf("seq %d: %v", seq, err)
		}
		out, err := got.Download()
		if err != nil {
			t.Fatal(err)
		}
		scale := 1 / math.Sqrt(dh)
		for qi := 0; qi < seq; qi++ {
			limit := qi + seqKV - seq + 1
			start := 0
			if limit > window {
				start = limit - window
			}
			for h := 0; h < heads; h++ {
				kvOff := (h / heads * kvHeads) * dh
				_ = kvOff
				scores := make([]float64, limit)
				maxs := math.Inf(-1)
				for j := start; j < limit; j++ {
					var s float64
					for c := 0; c < dh; c++ {
						s += float64(q.Data[qi*d+h*dh+c]) * float64(k.Data[j*kvDim+c])
					}
					scores[j] = s * scale
					maxs = math.Max(maxs, scores[j])
				}
				var sum float64
				for j := start; j < limit; j++ {
					scores[j] = math.Exp(scores[j] - maxs)
					sum += scores[j]
				}
				for c := 0; c < dh; c++ {
					var want float64
					for j := start; j < limit; j++ {
						want += scores[j] / sum * float64(v.Data[j*kvDim+c])
					}
					gotv := float64(out.Data[qi*d+h*dh+c])
					if diff := math.Abs(gotv - want); diff > 1e-4 {
						t.Fatalf("seq %d query %d head %d chan %d: got %v want %v", seq, qi, h, c, gotv, want)
					}
				}
			}
		}
		got.Free()
		gq.Free()
	}
}

// BenchmarkGPUQ8GEMM measures the batched integer-dot GEMM at a prefill
// shape (512 activation rows against a 4864x896 down projection).
func BenchmarkGPUQ8GEMM(b *testing.B) {
	g, err := Open()
	if err != nil {
		b.Skipf("wgpu unavailable: %v", err)
	}
	defer g.Close()
	if !g.IntDot() {
		b.Skip("no integer dot")
	}
	rng := rand.New(rand.NewPCG(63, 0))
	w := tensai.RandomMatrix(4864, 896, rng)
	gq, err := g.UploadQ8(quant.Quantize(w))
	if err != nil {
		b.Fatal(err)
	}
	defer gq.Free()
	gx, err := g.Upload(randTensor(rng, 512, 4864))
	if err != nil {
		b.Fatal(err)
	}
	defer gx.Free()
	b.SetBytes(2 * 512 * 4864 * 896) // int8 multiply-adds as "bytes": TOPS = GB/s / 1000
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := gq.MatMul(gx)
		if err != nil {
			b.Fatal(err)
		}
		out.Free()
	}
}

func BenchmarkGPUQ8MatVec(b *testing.B) {
	g, err := Open()
	if err != nil {
		b.Skipf("wgpu unavailable: %v", err)
	}
	defer g.Close()
	rng := rand.New(rand.NewPCG(62, 0))
	w := tensai.RandomMatrix(2048, 8192, rng)
	gq, err := g.UploadQ8(quant.Quantize(w))
	if err != nil {
		b.Fatal(err)
	}
	defer gq.Free()
	gx, err := g.Upload(randTensor(rng, 1, 2048))
	if err != nil {
		b.Fatal(err)
	}
	defer gx.Free()
	b.SetBytes(2048 * 8192)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := gq.MatMul(gx)
		if err != nil {
			b.Fatal(err)
		}
		out.Free()
	}
}

func BenchmarkGPUF32MatVec(b *testing.B) {
	g, err := Open()
	if err != nil {
		b.Skipf("wgpu unavailable: %v", err)
	}
	defer g.Close()
	rng := rand.New(rand.NewPCG(62, 0))
	wt := randTensor(rng, 2048, 8192)
	gw, err := g.Upload(wt)
	if err != nil {
		b.Fatal(err)
	}
	defer gw.Free()
	gx, err := g.Upload(randTensor(rng, 1, 2048))
	if err != nil {
		b.Fatal(err)
	}
	defer gx.Free()
	b.SetBytes(2048 * 8192 * 4)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := gx.MatMul(gw)
		if err != nil {
			b.Fatal(err)
		}
		out.Free()
	}
}

func TestGPUDecodeOps(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(71, 0))

	// RMSNorm against the scalar definition.
	x := randTensor(rng, 3, 64)
	w := randTensor(rng, 64)
	gx, err := g.Upload(x)
	if err != nil {
		t.Fatal(err)
	}
	defer gx.Free()
	gw, err := g.Upload(w)
	if err != nil {
		t.Fatal(err)
	}
	defer gw.Free()
	gn, err := gx.RMSNorm(gw, 1e-6)
	if err != nil {
		t.Fatal(err)
	}
	defer gn.Free()
	norm, err := gn.Download()
	if err != nil {
		t.Fatal(err)
	}
	for r := 0; r < 3; r++ {
		var ss float64
		for i := 0; i < 64; i++ {
			v := float64(x.Data[r*64+i])
			ss += v * v
		}
		inv := 1 / math.Sqrt(ss/64+1e-6)
		for i := 0; i < 64; i++ {
			want := float64(x.Data[r*64+i]) * inv * float64(w.Data[i])
			if diff := math.Abs(float64(norm.Data[r*64+i]) - want); diff > 1e-4 {
				t.Fatalf("rmsnorm row %d elem %d: got %v want %v", r, i, norm.Data[r*64+i], want)
			}
		}
	}

	// RoPE against the half-split rotation, rows at successive positions.
	const headSz, d, rows, pos0 = 8, 16, 3, 5
	rx := randTensor(rng, rows, d)
	grx, err := g.Upload(rx)
	if err != nil {
		t.Fatal(err)
	}
	defer grx.Free()
	if err := grx.RoPE(headSz, pos0, 10000); err != nil {
		t.Fatal(err)
	}
	rot, err := grx.Download()
	if err != nil {
		t.Fatal(err)
	}
	for r := 0; r < rows; r++ {
		for h := 0; h < d/headSz; h++ {
			for c := 0; c < headSz/2; c++ {
				freq := math.Pow(10000, -2*float64(c)/float64(headSz))
				sn, cs := math.Sincos(float64(pos0+r) * freq)
				i := r*d + h*headSz + c
				a, b := float64(rx.Data[i]), float64(rx.Data[i+headSz/2])
				wantA := a*cs - b*sn
				wantB := b*cs + a*sn
				if math.Abs(float64(rot.Data[i])-wantA) > 1e-4 || math.Abs(float64(rot.Data[i+headSz/2])-wantB) > 1e-4 {
					t.Fatalf("rope row %d head %d pair %d: got (%v,%v) want (%v,%v)",
						r, h, c, rot.Data[i], rot.Data[i+headSz/2], wantA, wantB)
				}
			}
		}
	}

	// Add with a broadcast bias, then SiluMul.
	a := randTensor(rng, 3, 32)
	bias := randTensor(rng, 32)
	up := randTensor(rng, 3, 32)
	ga, err := g.Upload(a)
	if err != nil {
		t.Fatal(err)
	}
	defer ga.Free()
	gb, err := g.Upload(bias)
	if err != nil {
		t.Fatal(err)
	}
	defer gb.Free()
	gu, err := g.Upload(up)
	if err != nil {
		t.Fatal(err)
	}
	defer gu.Free()
	if err := ga.Add(gb); err != nil {
		t.Fatal(err)
	}
	if err := ga.SiluMul(gu); err != nil {
		t.Fatal(err)
	}
	got, err := ga.Download()
	if err != nil {
		t.Fatal(err)
	}
	for r := 0; r < 3; r++ {
		for i := 0; i < 32; i++ {
			gv := float64(a.Data[r*32+i]) + float64(bias.Data[i])
			want := gv / (1 + math.Exp(-gv)) * float64(up.Data[r*32+i])
			if diff := math.Abs(float64(got.Data[r*32+i]) - want); diff > 1e-4 {
				t.Fatalf("silu(add) row %d elem %d: got %v want %v", r, i, got.Data[r*32+i], want)
			}
		}
	}

	// CopyRowsInto: append rows into a larger cache at an offset.
	cache, err := g.Upload(randTensor(rng, 8, 16))
	if err != nil {
		t.Fatal(err)
	}
	defer cache.Free()
	rowsT := randTensor(rng, 2, 16)
	grows, err := g.Upload(rowsT)
	if err != nil {
		t.Fatal(err)
	}
	defer grows.Free()
	if err := grows.CopyRowsInto(cache, 3*16); err != nil {
		t.Fatal(err)
	}
	back, err := cache.Download()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 32; i++ {
		if back.Data[3*16+i] != rowsT.Data[i] {
			t.Fatalf("copy elem %d: got %v want %v", i, back.Data[3*16+i], rowsT.Data[i])
		}
	}
	if err := grows.CopyRowsInto(cache, 7*16); err == nil {
		t.Fatal("expected overflow error")
	}
}

func TestGPUGroupedCausalAttention(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	rng := rand.New(rand.NewPCG(72, 0))

	const heads, kvHeads, dh = 4, 2, 8
	const d, kvDim = heads * dh, kvHeads * dh
	const seqKV, capacity = 6, 9 // cache holds more rows than are valid
	group := heads / kvHeads
	k := randTensor(rng, capacity, kvDim)
	v := randTensor(rng, capacity, kvDim)
	gk, err := g.Upload(k)
	if err != nil {
		t.Fatal(err)
	}
	defer gk.Free()
	gv, err := g.Upload(v)
	if err != nil {
		t.Fatal(err)
	}
	defer gv.Free()

	for _, seq := range []int{1, 3} { // decode and chunked prefill
		q := randTensor(rng, seq, d)
		gq, err := g.Upload(q)
		if err != nil {
			t.Fatal(err)
		}
		got, err := gq.GroupedCausalAttention(gk, gv, heads, kvHeads, seqKV, 0)
		if err != nil {
			t.Fatalf("seq %d: %v", seq, err)
		}
		out, err := got.Download()
		if err != nil {
			t.Fatal(err)
		}

		// Scalar reference: same math as the CPU decode loop.
		scale := 1 / math.Sqrt(dh)
		for qi := 0; qi < seq; qi++ {
			limit := qi + seqKV - seq + 1
			for h := 0; h < heads; h++ {
				kvOff := (h / group) * dh
				scores := make([]float64, limit)
				maxs := math.Inf(-1)
				for j := 0; j < limit; j++ {
					var s float64
					for c := 0; c < dh; c++ {
						s += float64(q.Data[qi*d+h*dh+c]) * float64(k.Data[j*kvDim+kvOff+c])
					}
					scores[j] = s * scale
					maxs = math.Max(maxs, scores[j])
				}
				var sum float64
				for j := range scores {
					scores[j] = math.Exp(scores[j] - maxs)
					sum += scores[j]
				}
				for c := 0; c < dh; c++ {
					var want float64
					for j := 0; j < limit; j++ {
						want += scores[j] / sum * float64(v.Data[j*kvDim+kvOff+c])
					}
					gotv := float64(out.Data[qi*d+h*dh+c])
					if diff := math.Abs(gotv - want); diff > 1e-4 {
						t.Fatalf("seq %d query %d head %d chan %d: got %v want %v", seq, qi, h, c, gotv, want)
					}
				}
			}
		}
		got.Free()
		gq.Free()
	}

	gq, err := g.Upload(randTensor(rng, 1, d))
	if err != nil {
		t.Fatal(err)
	}
	defer gq.Free()
	if _, err := gq.GroupedCausalAttention(gk, gv, 3, 2, seqKV, 0); err == nil {
		t.Fatal("expected error: kv heads do not divide heads")
	}
	if _, err := gq.GroupedCausalAttention(gk, gv, heads, kvHeads, capacity+1, 0); err == nil {
		t.Fatal("expected error: seqKV beyond cache")
	}
}

func TestGPUQ4MatMul(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()

	rng := rand.New(rand.NewPCG(63, 0))
	for _, c := range []struct{ m, rows, cols int }{
		{1, 256, 512},  // multiple full groups
		{3, 100, 33},   // partial final group, guarded column tail
		{2, 33, 7},     // odd rows: pad nibble must contribute zero
		{4, 128, 64},   // exactly one row tile
		{9, 130, 65},   // two full tiles and a one-row tail
		{70, 256, 128}, // many tiles, as a prompt or an image batch gives
		{32, 200, 96},  // exactly one tile of the batched kernel
		{33, 64, 12},   // one tile and one row, K exactly one group
		{40, 70, 20},   // batched, with a partial group at the end of K
	} {
		w := tensai.RandomMatrix(c.rows, c.cols, rng)
		q, err := quant.Quantize4(w)
		if err != nil {
			t.Fatal(err)
		}
		gq, err := g.UploadQ4(q)
		if err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		x := randTensor(rng, c.m, c.rows)
		gx, err := g.Upload(x)
		if err != nil {
			t.Fatal(err)
		}
		got, err := gq.MatMul(gx)
		if err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		out, err := got.Download()
		if err != nil {
			t.Fatal(err)
		}

		// Reference: the same dequantized nibbles on the CPU with f32
		// activations (the Device path skips the 7-bit activation step).
		for r := 0; r < c.m; r++ {
			for j := 0; j < c.cols; j++ {
				var want float64
				for i := 0; i < c.rows; i++ {
					nib := float64(q.Q[q.Index(i, j)]>>(4*(i%2))&0x0F) - 8
					sc := float64(q.Scale[q.TableIndex(i/64, j)])
					want += float64(x.Data[r*c.rows+i]) * nib * sc
				}
				gotv := float64(out.Data[r*c.cols+j])
				if diff := math.Abs(gotv - want); diff > 1e-3*(1+math.Abs(want)) {
					t.Fatalf("%v row %d col %d: gpu=%v cpu=%v", c, r, j, gotv, want)
				}
			}
		}
		got.Free()
		gx.Free()
		gq.Free()
	}

	q, err := quant.Quantize4(tensai.RandomMatrix(8, 8, rng))
	if err != nil {
		t.Fatal(err)
	}
	gq, err := g.UploadQ4(q)
	if err != nil {
		t.Fatal(err)
	}
	defer gq.Free()
	gx, err := g.Upload(randTensor(rng, 2, 7))
	if err != nil {
		t.Fatal(err)
	}
	defer gx.Free()
	if _, err := gq.MatMul(gx); err == nil {
		t.Fatal("expected shape mismatch error")
	}
}

// TestGPUMatMulTN checks the transposed-A product against the CPU, for the
// shapes a backward pass produces: a weight gradient is the activation
// transposed times the output gradient, and the batch axes broadcast the
// same way the forward product's do.
func TestGPUMatMulTN(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()

	rng := rand.New(rand.NewPCG(23, 0))
	cases := [][2][]int{
		{{4, 3}, {4, 5}},       // (3,4)^T-shaped weight gradient
		{{2, 4, 3}, {2, 4, 5}}, // batched
		{{2, 4, 3}, {4, 5}},    // broadcast b
		{{4, 3}, {2, 4, 5}},    // broadcast a
		{{64, 48}, {64, 96}},   // wide enough for the 64x64 kernel
		{{17, 9}, {17, 33}},    // not a multiple of any tile
	}
	for _, c := range cases {
		a, b := randTensor(rng, c[0]...), randTensor(rng, c[1]...)
		ga, err := g.Upload(a)
		if err != nil {
			t.Fatalf("upload: %v", err)
		}
		gb, err := g.Upload(b)
		if err != nil {
			t.Fatalf("upload: %v", err)
		}
		gc, err := ga.MatMulTN(gb)
		if err != nil {
			t.Fatalf("gpu matmul-tn %v*%v: %v", c[0], c[1], err)
		}
		got, err := gc.Download()
		if err != nil {
			t.Fatalf("download: %v", err)
		}
		want, err := tensai.MatMulTN(a, b)
		if err != nil {
			t.Fatalf("cpu matmul-tn: %v", err)
		}
		if !dims.Same(got.Shape, want.Shape) {
			t.Fatalf("%v*%v shape: got %v want %v", c[0], c[1], got.Shape, want.Shape)
		}
		for i := range want.Data {
			if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 1e-4 {
				t.Fatalf("%v*%v element %d: gpu=%v cpu=%v", c[0], c[1], i, got.Data[i], want.Data[i])
			}
		}
		ga.Free()
		gb.Free()
		gc.Free()
	}

	// A mismatched contracted axis must be rejected.
	ga, err := g.Upload(randTensor(rng, 4, 3))
	if err != nil {
		t.Fatalf("upload: %v", err)
	}
	defer ga.Free()
	gb, err := g.Upload(randTensor(rng, 5, 3))
	if err != nil {
		t.Fatalf("upload: %v", err)
	}
	defer gb.Free()
	if _, err := ga.MatMulTN(gb); err == nil {
		t.Fatal("expected shape mismatch error")
	}
}

func TestGPUMulSigmoid(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()

	rng := rand.New(rand.NewPCG(91, 0))
	a := randTensor(rng, 33, 4096)
	b := randTensor(rng, 33, 4096)
	want := make([]float32, len(a.Data))
	for i := range want {
		want[i] = float32(float64(a.Data[i]) / (1 + math.Exp(-float64(b.Data[i]))))
	}
	ga, err := g.Upload(a)
	if err != nil {
		t.Fatal(err)
	}
	defer ga.Free()
	gb, err := g.Upload(b)
	if err != nil {
		t.Fatal(err)
	}
	defer gb.Free()
	if err := g.BeginBatch(); err != nil {
		t.Fatal(err)
	}
	if err := ga.MulSigmoid(gb); err != nil {
		t.Fatal(err)
	}
	if err := g.Flush(); err != nil {
		t.Fatal(err)
	}
	got, err := ga.Download()
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if diff := math.Abs(float64(got.Data[i] - want[i])); diff > 1e-5 {
			t.Fatalf("element %d: got %v want %v", i, got.Data[i], want[i])
		}
	}
}

func TestGPUGroupedCausalAttention16xF16(t *testing.T) {
	g := openTestGPU(t)
	defer g.Close()
	if !g.HasF16() {
		t.Skip("device has no shader-f16")
	}
	const heads, kvHeads, dh = 32, 2, 128
	d, kvDim := heads*dh, kvHeads*dh
	rng := rand.New(rand.NewPCG(97, 0))
	for _, tc := range []struct {
		name      string
		seq, nkv  int
		window    int
	}{
		{"prefill-swa", 7, 19, 8},
		{"decode-split", 1, 300, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			q := randTensor(rng, tc.seq, d)
			k := randTensor(rng, tc.nkv, kvDim)
			v := randTensor(rng, tc.nkv, kvDim)
			gq, err := g.Upload(q)
			if err != nil {
				t.Fatal(err)
			}
			defer gq.Free()
			gk32, err := g.Upload(k)
			if err != nil {
				t.Fatal(err)
			}
			defer gk32.Free()
			gv32, err := g.Upload(v)
			if err != nil {
				t.Fatal(err)
			}
			defer gv32.Free()
			gk16, err := g.NewF16Tensor(tc.nkv, kvDim)
			if err != nil {
				t.Fatal(err)
			}
			defer gk16.Free()
			gv16, err := g.NewF16Tensor(tc.nkv, kvDim)
			if err != nil {
				t.Fatal(err)
			}
			defer gv16.Free()
			if err := gk32.CopyRowsInto(gk16, 0); err != nil {
				t.Fatal(err)
			}
			if err := gv32.CopyRowsInto(gv16, 0); err != nil {
				t.Fatal(err)
			}
			out32T, err := gq.GroupedCausalAttention(gk32, gv32, heads, kvHeads, tc.nkv, tc.window)
			if err != nil {
				t.Fatal(err)
			}
			defer out32T.Free()
			out16T, err := gq.GroupedCausalAttention(gk16, gv16, heads, kvHeads, tc.nkv, tc.window)
			if err != nil {
				t.Fatal(err)
			}
			defer out16T.Free()
			want, err := out32T.Download()
			if err != nil {
				t.Fatal(err)
			}
			got, err := out16T.Download()
			if err != nil {
				t.Fatal(err)
			}
			for i := range want.Data {
				if diff := math.Abs(float64(got.Data[i] - want.Data[i])); diff > 2e-3 {
					t.Fatalf("elem %d: f16=%v f32=%v", i, got.Data[i], want.Data[i])
				}
			}
		})
	}
}
