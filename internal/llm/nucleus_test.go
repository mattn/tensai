package llm

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestNucleusProb checks the one-token probability against the whole
// distribution it stands in for.
func TestNucleusProb(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	lg := make([]float32, 5000)
	var es []float64
	for _, c := range []struct{ temp, topP float64 }{{0.7, 0.9}, {1, 1}, {0.3, 0.5}, {1.2, 0.95}} {
		for i := range lg {
			lg[i] = float32(rng.NormFloat64() * 3)
		}
		p := sampleDistribution(lg, c.temp, c.topP)
		for x := range lg {
			if got := nucleusProb(lg, x, c.temp, c.topP, &es); math.Abs(got-p[x]) > 1e-9 {
				t.Fatalf("temp %g topP %g token %d: %g, want %g", c.temp, c.topP, x, got, p[x])
			}
		}
	}
}
