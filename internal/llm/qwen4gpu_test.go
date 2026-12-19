package llm

import (
	"io"
	"math"
	"os"
	"testing"
	"time"

	"github.com/mattn/tensai/gpu"
)

// TestQwen4GPU runs the same tokens through the CPU stepX4 and the
// device path and compares the logits position by position. The model
// is big, so it runs only when TENSAI_QWEN4 names its gguf.
//
// The two are not expected to agree to rounding. The host's int8 matvec
// quantizes its activation row to seven bits, which over a mixer's four
// streams is an error of its own (the device's mixer matches a float64
// reference where the host's is off by a quarter percent), so the
// reference runs the mixers exactly; and the host repacks Q5_K into
// narrower forms the device decodes as stored. What is left is a percent
// or two at the logits.
func TestQwen4GPU(t *testing.T) {
	path := os.Getenv("TENSAI_QWEN4")
	if path == "" {
		t.Skip("TENSAI_QWEN4 is not set")
	}
	m, _, err := loadGGUF(path, 8, false, true, false, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	g, err := gpu.Open(gpu.HighPerformance)
	if err != nil {
		t.Skip(err)
	}
	defer g.Close()
	exact := func(q *qmat) *qmat {
		w := q.q8
		return &qmat{cols: q.cols, q8: w, f: func(x, out []float32) error {
			parallelCols(w.Cols, func(lo, hi int) {
				for j := lo; j < hi; j++ {
					var acc float64
					for i := 0; i < w.Rows; i++ {
						acc += float64(x[i]) * float64(w.Q[w.Index(i, j)])
					}
					out[j] = float32(acc * float64(w.Scale[j]))
				}
			})
			return nil
		}}
	}
	x := m.x4
	for _, h := range [][]hcMixer{x.attn, x.ffn} {
		for i := range h {
			h[i].down, h[i].up = exact(h[i].down), exact(h[i].up)
		}
	}
	x.head.down, x.head.up = exact(x.head.down), exact(x.head.up)
	if x.ple != nil {
		x.ple.key, x.ple.value = exact(x.ple.key), exact(x.ple.value)
	}

	tokens := []int{9707, 11, 1246, 525, 498, 30, 358, 1079, 264, 1661, 1879}
	var want [][]float32
	for i, tk := range tokens {
		want = append(want, append([]float32(nil), m.stepX4(tk, i, true)...))
	}
	m.reset()
	gx, err := newGPUX4(m, g, 64, io.Discard, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	defer gx.free()
	agree := 0
	var steps [][]float32
	for i, tk := range tokens {
		got := gx.step(tk, i)
		steps = append(steps, append([]float32(nil), got...))
		var dot, nw, ng float64
		aw, ag := 0, 0
		for j := range got {
			dot += float64(got[j]) * float64(want[i][j])
			nw += float64(want[i][j]) * float64(want[i][j])
			ng += float64(got[j]) * float64(got[j])
			if want[i][j] > want[i][aw] {
				aw = j
			}
			if got[j] > got[ag] {
				ag = j
			}
		}
		cos := dot / math.Sqrt(nw*ng)
		t.Logf("pos %d: cosine %.5f, argmax cpu %d gpu %d", i, cos, aw, ag)
		// The device's int8 activations and summing order move near ties
		// in the routing, and a swapped expert moves a position's logits
		// (pos 3 swings between 0.949 and 0.958 with kernel changes that
		// are exact to 1e-6).
		if cos < 0.94 {
			t.Errorf("pos %d: logits diverge (cosine %.4f)", i, cos)
		}
		if aw == ag {
			agree++
		}
	}
	if agree < len(tokens)*2/3 {
		t.Errorf("argmax agrees at %d of %d positions", agree, len(tokens))
	}
	// The tokens in one pass, every row's logits against the steps'.
	gx.reset()
	all := gx.run(tokens, 0, x4LogitsAll, false)
	V := len(steps[0])
	for i := range tokens {
		got := all[i*V : (i+1)*V]
		var dot, nw, ng float64
		aw, ag := 0, 0
		for j := range got {
			dot += float64(got[j]) * float64(steps[i][j])
			nw += float64(steps[i][j]) * float64(steps[i][j])
			ng += float64(got[j]) * float64(got[j])
			if steps[i][j] > steps[i][aw] {
				aw = j
			}
			if got[j] > got[ag] {
				ag = j
			}
		}
		cos := dot / math.Sqrt(nw*ng)
		t.Logf("batched pos %d: cosine to the step %.5f, argmax %d %d", i, cos, aw, ag)
		if cos < 0.9 {
			t.Errorf("batched pos %d: logits diverge from the step's (cosine %.4f)", i, cos)
		}
	}
	// A pass to verify, three of its rows committed, then the rest again,
	// matches plain passes over the same rows, up to the order a batch
	// sums in (the verified pass had all six rows). (A different split sums in a different order, which
	// this model amplifies: a router pick can flip.)
	gx.reset()
	gx.run(tokens[:5], 0, x4LogitsNone, false)
	gx.run(tokens[5:8], 5, x4LogitsNone, false)
	split := gx.run(tokens[8:], 8, x4LogitsAll, false)
	gx.reset()
	gx.run(tokens[:5], 0, x4LogitsNone, false)
	gx.run(tokens[5:], 5, x4LogitsAll, true)
	gx.commit(3)
	rest := gx.run(tokens[8:], 8, x4LogitsAll, false)
	for i := range tokens[8:] {
		a, b := rest[i*V:(i+1)*V], split[i*V:(i+1)*V]
		var dot, na, nb float64
		for j := range a {
			dot += float64(a[j]) * float64(b[j])
			na += float64(a[j]) * float64(a[j])
			nb += float64(b[j]) * float64(b[j])
		}
		cos := dot / math.Sqrt(na*nb)
		t.Logf("after a commit, pos %d: cosine %.7f", 8+i, cos)
		if cos < 0.99 || argmaxOf(a) != argmaxOf(b) {
			t.Errorf("after a commit, pos %d: logits diverge (cosine %.6f, argmax %d %d)", 8+i, cos, argmaxOf(a), argmaxOf(b))
		}
	} // What a pass of B tokens costs, logits for all of them read back.
	for _, B := range []int{1, 2, 4, 8, 16} {
		toks := make([]int, B)
		for i := range toks {
			toks[i] = tokens[i%len(tokens)]
		}
		gx.run(toks, 0, x4LogitsAll, false)
		best := time.Hour
		for i := 0; i < 6; i++ {
			bt := time.Now()
			gx.run(toks, 0, x4LogitsAll, false)
			best = min(best, time.Since(bt))
		}
		t.Logf("a pass of %2d tokens: %v", B, best)
	}
	gx.reset()
	start := time.Now()
	const n = 16
	for i := 0; i < n; i++ {
		gx.step(tokens[i%len(tokens)], len(tokens)+i)
	}
	t.Logf("%.1f tok/s", n/time.Since(start).Seconds())
	if os.Getenv("TENSAI_GPU_PROFILE") != "" {
		if err := g.Profile(true); err != nil {
			t.Fatal(err)
		}
		g.ProfileReport()
		const pn = 8
		pstart := time.Now()
		for i := 0; i < pn; i++ {
			gx.step(tokens[i%len(tokens)], len(tokens)+n+i)
		}
		t.Logf("profiled wall time per token %v", time.Since(pstart)/pn)
		var sum time.Duration
		rep := g.ProfileReport()
		for _, e := range rep {
			sum += e.Time
		}
		t.Logf("device time per token %v", sum/pn)
		for _, e := range rep {
			t.Logf("%-12s %8.1fus/token %5.1f%% %4d dispatches/token", e.Label, float64(e.Time.Microseconds())/pn, 100*float64(e.Time)/float64(sum), e.Count/pn)
		}
		// One pass of eight.
		toks := make([]int, 8)
		for i := range toks {
			toks[i] = tokens[i%len(tokens)]
		}
		g.ProfileReport()
		const pp = 3
		for i := 0; i < pp; i++ {
			gx.run(toks, 0, x4LogitsAll, false)
		}
		sum = 0
		rep = g.ProfileReport()
		for _, e := range rep {
			sum += e.Time
		}
		t.Logf("device time for a pass of 8: %v", sum/pp)
		for _, e := range rep {
			t.Logf("8: %-12s %8.1fus %5.1f%% %4d dispatches", e.Label, float64(e.Time.Microseconds())/pp, 100*float64(e.Time)/float64(sum), e.Count/pp)
		}
		g.Profile(false)
	}
}

func parallelCols(n int, f func(lo, hi int)) {
	const w = 16
	done := make(chan struct{}, w)
	for k := 0; k < w; k++ {
		go func(k int) {
			f(n*k/w, n*(k+1)/w)
			done <- struct{}{}
		}(k)
	}
	for k := 0; k < w; k++ {
		<-done
	}
}

func argmaxOf(v []float32) int {
	b := 0
	for i := range v {
		if v[i] > v[b] {
			b = i
		}
	}
	return b
}
