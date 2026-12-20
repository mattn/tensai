package llm

import (
	"io"
	"os"
	"testing"
	"time"

	"github.com/mattn/tensai/gpu"
)

// TestQwen4DFlash2 decodes greedily twice, token by token and with the
// DFlash2 draft proposing blocks, and compares the text and the speed.
// It runs when TENSAI_QWEN4 and TENSAI_DFLASH2 name the target's and
// the draft's gguf.
//
// The two need not agree to the last token: the verify pass checks a
// block's rows in one batch, which sums in another order than steps do,
// and a near tie can go the other way.
func TestQwen4DFlash2(t *testing.T) {
	path, draft := os.Getenv("TENSAI_QWEN4"), os.Getenv("TENSAI_DFLASH2")
	if path == "" || draft == "" {
		t.Skip("TENSAI_QWEN4 or TENSAI_DFLASH2 is not set")
	}
	m, tok, err := loadGGUF(path, 8, false, true, false, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	g, err := gpu.Open(gpu.HighPerformance)
	if err != nil {
		t.Skip(err)
	}
	defer g.Close()
	gx, err := newGPUX4(m, g, 1024, io.Discard, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	defer gx.free()
	d, err := newDFlash2(gx, draft)
	if err != nil {
		t.Fatal(err)
	}
	defer d.free()

	chat := func(s string) []int {
		return tok.Encode("<|im_start|>user\n" + s + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
	}
	prompt := chat("Write a Python function that returns the first n primes.")
	const n = 160

	// Token by token.
	gx.reset()
	var lg []float32
	for off := 0; off < len(prompt); off += x4MaxRows {
		chunk := prompt[off:min(off+x4MaxRows, len(prompt))]
		lg = gx.run(chunk, off, x4LogitsLast, false)
	}
	plain := []int{argmaxOf(lg)}
	start := time.Now()
	for len(plain) < n {
		lg = gx.step(plain[len(plain)-1], len(prompt)+len(plain)-1)
		plain = append(plain, argmaxOf(lg))
	}
	t.Logf("plain: %.1f tok/s", float64(n-1)/time.Since(start).Seconds())

	// With the draft, after a warm-up for the pipelines and the width.
	d.speculate(prompt, n)
	spec, rounds := d.speculate(prompt, n)
	t.Logf("dflash2: %d tokens in %d rounds, %.1f tok/s: %q",
		len(spec), rounds, float64(len(spec)-1)/d.decode.Seconds(), tok.Decode(spec))
	same := 0
	for same < min(len(spec), len(plain)) && spec[same] == plain[same] {
		same++
	}
	t.Logf("the first %d tokens agree with the plain decode", same)
	if same < min(len(spec), len(plain)) {
		t.Logf("  then %q against %q", tok.Decode(spec[same:min(same+8, len(spec))]), tok.Decode(plain[same:min(same+8, len(plain))]))
	}
	if same < 8 {
		t.Errorf("the speculative decode diverges at token %d: %q", same, tok.Decode(spec[:same+1]))
	}

	// Code with an explanation, code alone, and Japanese with Ruby: the
	// draft does best on the first.
	for _, p := range []string{
		"Write a Python function that checks whether a string is a palindrome, and explain how it works.",
		"Write a Python script that reads a CSV file and prints the average of each numeric column. Only code, no explanation.",
		"Rubyで、配列の中から重複している要素だけを取り出すメソッドを書いて、日本語で説明してください。",
	} {
		out, r := d.speculate(chat(p), 192)
		t.Logf("%.24q: %d tokens, %d drafted rounds, %.1f tok/s", p, len(out), r, float64(len(out)-1)/d.decode.Seconds())
	}

	// Prose drafts worse; the decode falls back to plain steps when the
	// rounds do not pay.
	prose, rounds := d.speculate(chat("Explain how a bicycle stays upright while it is moving, in a few paragraphs."), 96)
	t.Logf("prose: %d tokens, %d drafted rounds, %.1f tok/s", len(prose), rounds, float64(len(prose)-1)/d.decode.Seconds())

	if os.Getenv("TENSAI_GPU_PROFILE") != "" {
		must(0, g.Profile(true))
		g.ProfileReport()
		_, pr := d.speculate(prompt, 64)
		rep := g.ProfileReport()
		var sum time.Duration
		for _, e := range rep {
			sum += e.Time
		}
		t.Logf("device time a round, with the prompt: %v (%d rounds)", sum/time.Duration(pr), pr)
		for _, e := range rep {
			t.Logf("  %-14s %8.1fus/round %5.1f%% %4d dispatches/round", e.Label, float64(e.Time.Microseconds())/float64(pr), 100*float64(e.Time)/float64(sum), e.Count/pr)
		}
		g.Profile(false)
	}
}
