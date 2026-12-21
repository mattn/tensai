package llm

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tensai "github.com/mattn/tensai"
	"github.com/mattn/tensai/gpu"
	"github.com/mattn/tensai/quant"
)

func museGlimmerTestConfig() config {
	cfg := config{
		ModelType:    "muse-glimmer",
		Layers:       52,
		Heads:        32,
		KVHeads:      2,
		HiddenSize:   6656,
		HeadDim:      128,
		Intermediate: 19968,
		SlidingWin:   2048,
		RopeTheta:    500000,
		RopeThetaSWA: 500000,
		RMSEps:       1e-5,
		PostNormEps:  1e-8,
		LogitCap:     20.0,
		LogitScale:   0.19611613513818404,
		QKScale:      3.87,
		EmbedNorm:    true,
		MaxPos:       1048576,
		Vocab:        202048,
	}
	for i := 0; i < cfg.Layers; i++ {
		cfg.SWAPattern = append(cfg.SWAPattern, (i+1)%4 != 0)
	}
	return cfg
}

func TestLoadMuseGlimmerConfig(t *testing.T) {
	raw := `{
		"architectures": ["MuseGlimmerForConditionalGeneration"],
		"model_type": "muse_glimmer",
		"text_config": {
			"model_type": "muse_glimmer_text",
			"hidden_size": 6656,
			"head_dim": 128,
			"intermediate_size": 19968,
			"num_hidden_layers": 4,
			"num_attention_heads": 32,
			"num_key_value_heads": 2,
			"rms_norm_eps": 1e-5,
			"post_norm_eps": 1e-8,
			"qk_scale_factor": 3.87,
			"output_multiplier": 0.19611613513818404,
			"final_logit_softcapping": 20.0,
			"sliding_window": 2048,
			"max_position_embeddings": 1048576,
			"tie_word_embeddings": false,
			"vocab_size": 202048,
			"layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
			"rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}
		}
	}`
	p := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(p, []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
	c, err := loadConfig(p)
	if err != nil {
		t.Fatal(err)
	}
	if c.ModelType != "muse-glimmer" || c.Prefix != "language_model." || !c.EmbedNorm {
		t.Fatalf("model=%q prefix=%q embedNorm=%v", c.ModelType, c.Prefix, c.EmbedNorm)
	}
	if c.HiddenSize != 6656 || c.HeadDim != 128 || c.Heads != 32 || c.KVHeads != 2 || c.Intermediate != 19968 {
		t.Errorf("dims: hidden=%d head=%d heads=%d kv=%d ff=%d", c.HiddenSize, c.HeadDim, c.Heads, c.KVHeads, c.Intermediate)
	}
	if c.SlidingWin != 2048 || c.RopeTheta != 500000 || c.PostNormEps != 1e-8 || c.QKScale != 3.87 {
		t.Errorf("attn: win=%d theta=%v postEps=%v qkScale=%v", c.SlidingWin, c.RopeTheta, c.PostNormEps, c.QKScale)
	}
	if c.LogitCap != 20 || math.Abs(c.LogitScale-0.19611613513818404) > 1e-12 {
		t.Errorf("logits: cap=%v scale=%v", c.LogitCap, c.LogitScale)
	}
	if len(c.SWAPattern) != 4 || !c.SWAPattern[0] || !c.SWAPattern[1] || !c.SWAPattern[2] || c.SWAPattern[3] {
		t.Errorf("SWAPattern = %v, want [true true true false]", c.SWAPattern)
	}
}

func TestMuseGlimmerBlockShape(t *testing.T) {
	cfg := museGlimmerTestConfig()
	m := &qwen{cfg: cfg, headSz: cfg.HeadDim, blocks: make([]qblock, cfg.Layers)}
	for i := range m.blocks {
		blockShape(&m.blocks[i], cfg, i)
	}
	m.initRopeFreqs()
	for i := range m.blocks {
		b := &m.blocks[i]
		if b.postNormEps != 1e-8 {
			t.Errorf("layer %d: postNormEps = %v, want 1e-8", i, b.postNormEps)
		}
		if (i+1)%4 == 0 {
			if !b.noPE || b.window != 0 || len(b.ropeFreq) != 0 {
				t.Errorf("global layer %d: noPE=%v window=%d ropeFreq=%d", i, b.noPE, b.window, len(b.ropeFreq))
			}
		} else {
			if b.noPE || b.window != 2048 || len(b.ropeFreq) != 64 {
				t.Errorf("local layer %d: noPE=%v window=%d ropeFreq=%d", i, b.noPE, b.window, len(b.ropeFreq))
			}
		}
	}
}

// A synthetic 4-layer Muse Glimmer (3 local SWA+RoPE + 1 global NoPE)
// exercises every piece of the architecture: weightless embedding norm,
// QK-norm with qk_scale_factor, separate sigmoid attention output gate,
// post-attn and post-FFN norms with eps=1e-8, logit_scale, and tanh
// softcap. Batched prefill and token-by-token step must agree, and the
// repack cache must preserve wAttnGate.
func TestMuseGlimmerPrefillMatchesStepAndCache(t *testing.T) {
	cfg := config{
		ModelType:    "muse-glimmer",
		Layers:       4,
		Heads:        4,
		KVHeads:      2,
		HiddenSize:   16,
		HeadDim:      4,
		Intermediate: 24,
		SlidingWin:   3,
		RopeTheta:    500000,
		RopeThetaSWA: 500000,
		RMSEps:       1e-5,
		PostNormEps:  1e-8,
		LogitCap:     20.0,
		LogitScale:   0.2,
		EmbedNorm:    true,
		Vocab:        12,
		SWAPattern:   []bool{true, true, true, false},
	}
	fillMat := func(r, c int, seed int) *tensai.Matrix {
		m := tensai.NewMatrix(r, c)
		for i := range m.Data {
			m.Data[i] = float32(math.Sin(float64((i+1)*(seed+3))) * 0.25)
		}
		return m
	}
	fillVec := func(n int, base float32, seed int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = base + float32(math.Cos(float64((i+1)*(seed+1)))*0.1)
		}
		return v
	}

	build := func() *qwen {
		m := &qwen{cfg: cfg, headSz: cfg.HeadDim}
		m.embed = tensai.NewTensor(cfg.Vocab, cfg.HiddenSize)
		for i := range m.embed.Data {
			m.embed.Data[i] = float32(math.Sin(float64(i+1)) * 2.0)
		}
		m.normW = fillVec(cfg.HiddenSize, 1.0, 1)
		m.lmT = fillMat(cfg.HiddenSize, cfg.Vocab, 2)
		m.blocks = make([]qblock, cfg.Layers)
		qDim := cfg.Heads * cfg.HeadDim
		kvDim := cfg.KVHeads * cfg.HeadDim
		for i := range m.blocks {
			b := &m.blocks[i]
			blockShape(b, cfg, i)
			b.ln1 = fillVec(cfg.HiddenSize, 1.0, 10+i)
			b.ln2 = fillVec(cfg.HiddenSize, 1.0, 20+i)
			b.postAttn = fillVec(cfg.HiddenSize, 1.0, 30+i)
			b.postFFN = fillVec(cfg.HiddenSize, 1.0, 40+i)
			b.qNorm = fillVec(cfg.HeadDim, 3.87, 50+i)
			b.kNorm = fillVec(cfg.HeadDim, 1.0, 60+i)
			b.wQKV = fillMat(cfg.HiddenSize, qDim+2*kvDim, 70+i)
			b.wAttnGate = fillMat(cfg.HiddenSize, qDim, 80+i)
			b.wo = fillMat(qDim, cfg.HiddenSize, 90+i)
			b.wGU = fillMat(cfg.HiddenSize, 2*cfg.Intermediate, 100+i)
			b.wDown = fillMat(cfg.Intermediate, cfg.HiddenSize, 110+i)
		}
		m.initRopeFreqs()
		return m
	}

	toks := []int{1, 5, 3, 9, 2}
	mBatch := build()
	gotBatch := mBatch.prefill(toks, 0)

	mStep := build()
	var gotStep []float32
	for pos, tk := range toks {
		gotStep = mStep.step(tk, pos)
	}
	for i := range gotBatch {
		if diff := math.Abs(float64(gotBatch[i] - gotStep[i])); diff > 1e-4 {
			t.Fatalf("logit[%d]: prefill=%v step=%v diff=%v", i, gotBatch[i], gotStep[i], diff)
		}
	}

	// Verify repack cache round-trip preserves wAttnGate and produces
	// identical logits.
	dir := t.TempDir()
	t.Cleanup(releaseWeightCaches)
	srcFile := filepath.Join(dir, "muse.gguf")
	if err := os.WriteFile(srcFile, []byte("fake"), 0o600); err != nil {
		t.Fatal(err)
	}
	cpath := cachePath(srcFile, 0, false)
	mFresh := build()
	if err := writeWeightCache(cpath, srcFile, 0, false, mFresh); err != nil {
		t.Fatal(err)
	}
	mCached, err := loadWeightCache(cpath, srcFile, nil, 0, false, cfg, cfg.HeadDim, nil)
	if err != nil {
		t.Fatal(err)
	}
	gotCached := mCached.prefill(toks, 0)
	for i := range gotBatch {
		if gotCached[i] != gotBatch[i] {
			t.Fatalf("cached logit[%d] = %v, want %v", i, gotCached[i], gotBatch[i])
		}
	}
}

func TestCapLogitsWithScale(t *testing.T) {
	m := &qwen{cfg: config{LogitScale: 0.2, LogitCap: 20}}
	logits := []float32{0, 100, -1000}
	m.capLogits(logits)
	// 100 * 0.2 = 20 -> 20 * tanh(1) ≈ 15.231883
	want1 := float32(20 * math.Tanh(1))
	if math.Abs(float64(logits[1]-want1)) > 1e-4 {
		t.Errorf("scaled+capped logit = %v, want %v", logits[1], want1)
	}
	if logits[2] >= -19.99 || logits[2] < -20 {
		t.Errorf("large negative logit = %v, want ~-20", logits[2])
	}
}

func TestMuseGlimmerSystemAndTemplate(t *testing.T) {
	now := time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC)
	sysLow := museGlimmerSystem("", now, "", nil, false)
	if !strings.Contains(sysLow, "Meta Superintelligence Labs") ||
		!strings.Contains(sysLow, "Knowledge cutoff: 2026-02-28.") ||
		!strings.Contains(sysLow, "Current date: 2026-12-21.") ||
		!strings.Contains(sysLow, "Reasoning strength: 8.") ||
		!strings.Contains(sysLow, `# Valid recipients: "self", "commentary", "user".`) {
		t.Errorf("unexpected low system prompt:\n%s", sysLow)
	}
	sysHigh := museGlimmerSystem("", now, "Answer concisely.", []toolDef{wikipediaTool()}, true)
	if !strings.Contains(sysHigh, "Answer concisely.") ||
		!strings.Contains(sysHigh, "Reasoning strength: 256.") ||
		!strings.Contains(sysHigh, "<atem:function_calls>") ||
		!strings.Contains(sysHigh, `"wikipedia"`) ||
		!strings.Contains(sysHigh, `"[func_name] (e.g., wikipedia)"`) {
		t.Errorf("unexpected high+tools system prompt:\n%s", sysHigh)
	}

	tm := templateFor("muse-glimmer", false)
	if tm.bos != "<|begin_of_text|>" || !tm.bareTurns || tm.toolCalls != "muse" {
		t.Fatalf("unexpected template: %+v", tm)
	}
	// Thought filter strips to=self reasoning and to=user header.
	for _, c := range []struct {
		pieces []string
		reason string
		answer string
	}{
		{
			[]string{" to=self", "<|message|>", "2+2=4", "<|eom|>", "<|start|>assistant", " to=user", "<|message|>", "4"},
			"2+2=4", "4",
		},
		{
			[]string{" to=user", "<|message|>", "Hello!"},
			"", "Hello!",
		},
	} {
		var out strings.Builder
		f := &thoughtFilter{w: &out, open: tm.reasonOpen, close: tm.reasonClose, answer: tm.answerOpen}
		for _, p := range c.pieces {
			f.Write([]byte(p))
		}
		f.flush()
		if out.String() != c.answer {
			t.Errorf("%q streamed as %q, want %q", c.pieces, out.String(), c.answer)
		}
		reason, rest := tm.split(strings.Join(c.pieces, ""))
		if reason != c.reason || rest != c.answer {
			t.Errorf("%q split = (%q, %q), want (%q, %q)", c.pieces, reason, rest, c.reason, c.answer)
		}
	}
}

func TestMuseGlimmerToolCallingAndServer(t *testing.T) {
	tm := templateFor("muse-glimmer", true)
	tools := []toolDef{wikipediaTool()}

	// Multi-turn render with tool call and tool result.
	msgs := []chatMessage{
		{Role: "user", Content: "Who wrote Go?"},
		{
			Role: "assistant",
			ToolCalls: []toolCall{{
				ID: "call_0", Type: "function",
				Function: callFunc{Name: "wikipedia", Arguments: `{"query": "Go (programming language)"}`},
			}},
		},
		{Role: "tool", ToolCallID: "call_0", Name: "wikipedia", Content: "Go was designed at Google."},
	}
	rendered := render(tm, msgs, "", tools)
	for _, want := range []string{
		"<|begin_of_text|><|start|>system<|message|>",
		"<|start|>user<|message|>Who wrote Go?<|eot|>",
		`<|start|>assistant to=wikipedia<|message|><atem:function_calls>`,
		`<atem:invoke name="wikipedia">`,
		`<atem:parameter name="query">Go (programming language)</atem:parameter>`,
		`<|start|>tool wikipedia<|message|><tool_output name="wikipedia">`,
		"Go was designed at Google.\n</tool_output><|eot|>",
	} {
		if !strings.Contains(rendered, want) {
			t.Errorf("rendered prompt missing %q:\n%s", want, rendered)
		}
	}
	if !strings.HasSuffix(rendered, "<|start|>assistant") {
		t.Errorf("rendered prompt should end with <|start|>assistant:\n%s", rendered)
	}

	// Parse reasoning + ATEM tool call via server (both non-streaming and streaming).
	pieces := []string{
		" to=self<|message|>", "Let me look it up.",
		"<|eom|><|start|>assistant to=wikipedia<|message|>",
		"<atem:function_calls>\n",
		`<atem:invoke name="wikipedia">` + "\n",
		`<atem:parameter name="query">Tokyo &amp; Kyoto</atem:parameter>` + "\n",
		"</atem:invoke>\n</atem:function_calls>",
	}
	body := `{"messages":[{"role":"user","content":"Tell me about Tokyo"}],"tools":[{"type":"function","function":{"name":"wikipedia","description":"Lookup","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}]}`

	s := scriptedServer(t, tm, pieces)
	w := post(t, s, body)
	var resp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content   string     `json:"content"`
				Reasoning string     `json:"reasoning_content"`
				ToolCalls []toolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("%v: %s", err, w.Body)
	}
	ch := resp.Choices[0]
	if ch.FinishReason != "tool_calls" || ch.Message.Reasoning != "Let me look it up." || len(ch.Message.ToolCalls) != 1 {
		t.Fatalf("unexpected response: %+v", ch)
	}
	tc := ch.Message.ToolCalls[0]
	if tc.Function.Name != "wikipedia" || tc.Function.Arguments != `{"query": "Tokyo &amp; Kyoto"}` {
		t.Errorf("tool call = %+v", tc.Function)
	}

	// Streaming must not leak the ATEM XML into reasoning_content or content.
	s2 := scriptedServer(t, tm, pieces)
	w2 := post(t, s2, strings.Replace(body, `{`, `{"stream":true,`, 1))
	var streamReason, streamContent strings.Builder
	var streamCalls []toolCall
	for _, line := range strings.Split(w2.Body.String(), "\n") {
		line = strings.TrimPrefix(line, "data: ")
		if line == "" || line == "[DONE]" {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content   string     `json:"content"`
					Reasoning string     `json:"reasoning_content"`
					ToolCalls []toolCall `json:"tool_calls"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(line), &chunk); err != nil {
			t.Fatalf("%v: %s", err, line)
		}
		if len(chunk.Choices) > 0 {
			d := chunk.Choices[0].Delta
			streamReason.WriteString(d.Reasoning)
			streamContent.WriteString(d.Content)
			streamCalls = append(streamCalls, d.ToolCalls...)
		}
	}
	if streamReason.String() != "Let me look it up." || streamContent.String() != "" || len(streamCalls) != 1 {
		t.Errorf("stream: reason=%q content=%q calls=%+v", streamReason.String(), streamContent.String(), streamCalls)
	}
}

func TestInspectMuseGlimmer(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"muse_glimmer"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	caps := Inspect(dir)
	if !caps.Tools || !caps.Think || caps.Embed {
		t.Errorf("Inspect(muse_glimmer) = %+v, want Tools=true Think=true Embed=false", caps)
	}
}

func TestEngineModelName(t *testing.T) {
	e := &Engine{opts: Options{GGUF: filepath.Join("cache", "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf")}}
	if got := e.ModelName(); got != "Muse-Glimmer-1.5-30B-UD-IQ2_XXS" {
		t.Errorf("ModelName(gguf) = %q", got)
	}
	e2 := &Engine{opts: Options{Repo: "meta-models/Muse-Glimmer-1.5-30B", Data: t.TempDir()}}
	if got := e2.ModelName(); got != "meta-models/Muse-Glimmer-1.5-30B" {
		t.Errorf("ModelName(repo) = %q", got)
	}
	if got := (&Engine{}).ModelName(); got != "tensai" {
		t.Errorf("ModelName(empty) = %q", got)
	}
}

func TestListenURL(t *testing.T) {
	for _, tt := range []struct {
		addr, want string
	}{
		{"127.0.0.1:8080", "http://127.0.0.1:8080"},
		{"localhost:8080", "http://localhost:8080"},
		{":8080", "http://localhost:8080"},
		{"[::1]:8080", "http://[::1]:8080"},
	} {
		if got := listenURL(tt.addr); got != tt.want {
			t.Errorf("listenURL(%q) = %q, want %q", tt.addr, got, tt.want)
		}
	}
}

func TestMuseGlimmerGPU(t *testing.T) {
	g, err := gpu.Open()
	if err != nil {
		t.Skipf("wgpu unavailable: %v", err)
	}
	defer g.Close()

	cfg := config{
		ModelType:    "muse-glimmer",
		Layers:       4,
		Heads:        32,
		KVHeads:      2,
		HiddenSize:   256,
		HeadDim:      128,
		Intermediate: 512,
		SlidingWin:   16,
		RopeTheta:    500000,
		RopeThetaSWA: 500000,
		RMSEps:       1e-5,
		PostNormEps:  1e-8,
		LogitCap:     20.0,
		LogitScale:   0.2,
		EmbedNorm:    true,
		Vocab:        64,
		SWAPattern:   []bool{true, true, true, false},
	}
	makeIQ := func(rows, cols int, typ uint32, seed int) *qmat {
		bb := quant.IQBlockBytes(typ)
		data := make([]byte, cols*(rows/256)*bb)
		for i := range data {
			data[i] = byte((i*31 + seed*17) & 0xff)
		}
		for b := 0; b < len(data)/bb; b++ {
			binary.LittleEndian.PutUint16(data[b*bb:], 0x2000)
		}
		q, err := quant.NewIQMatrix(rows)
		if err != nil {
			t.Fatal(err)
		}
		if err := q.Append(typ, cols, data); err != nil {
			t.Fatal(err)
		}
		return qmatIQ(q, nil)
	}
	fillVec := func(n int, base float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = base
		}
		return v
	}

	build := func() *qwen {
		m := &qwen{cfg: cfg, headSz: cfg.HeadDim}
		m.embed = tensai.NewTensor(cfg.Vocab, cfg.HiddenSize)
		for i := range m.embed.Data {
			m.embed.Data[i] = float32(math.Sin(float64(i+1))) * 0.5
		}
		m.normW = fillVec(cfg.HiddenSize, 1.0)
		m.qLmT = makeIQ(cfg.HiddenSize, cfg.Vocab, quant.IQ2XXS, 1)
		m.blocks = make([]qblock, cfg.Layers)
		qDim := cfg.Heads * cfg.HeadDim
		kvDim := cfg.KVHeads * cfg.HeadDim
		for i := range m.blocks {
			b := &m.blocks[i]
			blockShape(b, cfg, i)
			b.ln1 = fillVec(cfg.HiddenSize, 1.0)
			b.ln2 = fillVec(cfg.HiddenSize, 1.0)
			b.postAttn = fillVec(cfg.HiddenSize, 1.0)
			b.postFFN = fillVec(cfg.HiddenSize, 1.0)
			b.qNorm = fillVec(cfg.HeadDim, 3.87)
			b.kNorm = fillVec(cfg.HeadDim, 1.0)
			b.qQKV = makeIQ(cfg.HiddenSize, qDim+2*kvDim, quant.IQ2XXS, 10+i)
			b.qAttnGate = makeIQ(cfg.HiddenSize, qDim, quant.IQ2XXS, 20+i)
			b.qo = makeIQ(qDim, cfg.HiddenSize, quant.IQ2XXS, 30+i)
			b.qGU = makeIQ(cfg.HiddenSize, 2*cfg.Intermediate, quant.IQ2XXS, 40+i)
			b.qDown = makeIQ(cfg.Intermediate, cfg.HiddenSize, quant.IQ2XXS, 50+i)
		}
		m.initRopeFreqs()
		return m
	}

	toks := []int{1, 5, 3, 9, 2}
	mCPU := build()
	gotCPU := mCPU.prefill(toks, 0)
	stepCPU := mCPU.step(7, len(toks))

	for _, capLayers := range []int{cfg.Layers, 2} {
		// Compare GPU prefill+step against GPU token-by-token step
		// (must agree closely) and against CPU (within CPU int8
		// activation quantization noise).
		mBatch := build()
		gqBatch, err := newGPUQwenCap(mBatch, g, 64, capLayers, io.Discard, io.Discard)
		if err != nil {
			t.Fatalf("newGPUQwenCap(%d): %v", capLayers, err)
		}
		gotBatch := gqBatch.prefill(toks, 0)
		stepBatch := gqBatch.step(7, len(toks))

		mStep := build()
		gqStep, err := newGPUQwenCap(mStep, g, 64, capLayers, io.Discard, io.Discard)
		if err != nil {
			t.Fatalf("newGPUQwenCap(%d): %v", capLayers, err)
		}
		var gotStep []float32
		for pos, tk := range toks {
			gotStep = gqStep.step(tk, pos)
		}
		stepStep := gqStep.step(7, len(toks))
		for i := range gotBatch {
			// prefillChunk finishes lm_head on CPU (int8-quantized acts)
			// while full-GPU step runs lm_head on GPU (f32 acts), so
			// allow small int8 act-quantization noise on gotBatch vs
			// gotStep; the follow-up stepBatch vs stepStep must match
			// tightly on both full and partial GPU.
			if diff := math.Abs(float64(gotBatch[i] - gotStep[i])); diff > 0.05*(1+math.Abs(float64(gotStep[i]))) {
				t.Fatalf("cap=%d prefill vs step logit[%d]: batch=%v step=%v", capLayers, i, gotBatch[i], gotStep[i])
			}
			if diff := math.Abs(float64(stepBatch[i] - stepStep[i])); diff > 1e-3 {
				t.Fatalf("cap=%d next-step logit[%d]: batch=%v step=%v", capLayers, i, stepBatch[i], stepStep[i])
			}
			if diff := math.Abs(float64(gotBatch[i] - gotCPU[i])); diff > 0.15*(1+math.Abs(float64(gotCPU[i]))) {
				t.Fatalf("cap=%d prefill vs cpu logit[%d]: gpu=%v cpu=%v", capLayers, i, gotBatch[i], gotCPU[i])
			}
			if diff := math.Abs(float64(stepBatch[i] - stepCPU[i])); diff > 0.15*(1+math.Abs(float64(stepCPU[i]))) {
				t.Fatalf("cap=%d step vs cpu logit[%d]: gpu=%v cpu=%v", capLayers, i, stepBatch[i], stepCPU[i])
			}
		}
	}
}
