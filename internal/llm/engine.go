// Package llm wires tensai's kernels into a runnable language model:
// checkpoint download and loading, chat templates, sampling, generation
// (plain and speculative), the GPU decode path, and the OpenAI-compatible
// server. cmd/tensai is a thin flag parser over Engine.
package llm

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"os/user"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"

	tensai "github.com/mattn/tensai"
	"github.com/mattn/tensai/encoding/gguf"
	"github.com/mattn/tensai/gpu"
	"github.com/mattn/tensai/internal/sysmem"
	"github.com/mattn/tensai/tokenizer"
)

// DefaultRepo is the checkpoint Options.Repo defaults to.
const DefaultRepo = "Qwen/Qwen2.5-0.5B-Instruct"

// DefaultSystem is the system prompt Qwen-family models get; other
// families swap it for a neutral one (see Open), exactly when the caller
// left it at this default.
const DefaultSystem = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

// CacheRoot is the directory model caches live under
// (~/.cache/tensai on Linux).
func CacheRoot() string {
	if dir, err := os.UserCacheDir(); err == nil {
		return filepath.Join(dir, "tensai")
	}
	// UserCacheDir only fails when the environment does not say where
	// the home directory is. The account itself still knows, and a
	// multi-gigabyte download belongs there rather than in whatever
	// directory the command happened to start in.
	if u, err := user.Current(); err == nil && u.HomeDir != "" {
		return filepath.Join(u.HomeDir, ".cache", "tensai")
	}
	return "tensai-data"
}

// DefaultDataDir is where a repo's files live when Options.Data is
// empty: CacheRoot/org/name, so two organizations publishing the same
// name never share a directory. Downloads from before the org joined the
// path sit under the bare name, and one recorded as coming from this
// repo is still its home.
func DefaultDataDir(repo string) string {
	if repo == "" {
		repo = DefaultRepo
	}
	root := CacheRoot()
	legacy := filepath.Join(root, path.Base(repo))
	if !ValidRepo(repo) || Origin(legacy) == repo {
		return legacy
	}
	return filepath.Join(root, filepath.FromSlash(repo))
}

// ValidRepo reports whether repo is a plain org/name, the only form that
// is safe to turn into a path under the cache.
func ValidRepo(repo string) bool {
	org, name, ok := strings.Cut(repo, "/")
	return ok && org != "" && name != "" && org != "." && org != ".." && name != "." && name != ".." &&
		!strings.ContainsAny(name, "/\\") && !strings.ContainsAny(org, "\\")
}

// Options selects and configures a model. The zero value is not runnable:
// fill Data or GGUF, and usually Bits.
type Options struct {
	Data string // directory for downloaded model files
	Repo string // Hugging Face repo for missing files; DefaultRepo if empty
	GGUF string // load model and tokenizer from a single .gguf instead
	Bits int    // decode weights: 0 float32, 8 int8, 4 int4, BitsAuto to choose
	GPU  bool   // decode on the GPU (needs Bits and a wgpu build tag)
	// Verbose narrates what the model is doing to Log: what the file
	// says it is, how it is being read, what prompt it was handed, and
	// where a request's time went. Nothing here changes the output.
	Verbose bool
	Requant bool   // requantize gguf weights through float32
	NoCache bool   // skip the gguf repack cache file
	Draft   string // data directory of a smaller draft model (speculative decoding)
	// DFlash is a DFlash2 draft's .gguf, for a Qwen4 target decoding on
	// the GPU or a Muse Glimmer on the CPU: it proposes blocks the target
	// verifies in one pass.
	DFlash string
	SpecK  int  // draft tokens per speculative step
	Think  bool // let Qwen3-family models reason in a <think> block
	// Tools names the tools the model may call, comma-separated;
	// ToolNames lists what those can be. Empty offers none.
	Tools  string
	System string // system prompt; DefaultSystem adapts per model family
	Temp   float64
	TopP   float64
	Seed   int64
	// Repetition control, applied to the logits before sampling. Repeat
	// is llama.cpp's repeat penalty over the last RepeatLastN tokens
	// (1 or 0 is off; 64 positions when RepeatLastN is 0); Presence and
	// Frequency are OpenAI's penalties over what this completion has
	// generated. Ignored under speculative decoding.
	Repeat      float64
	RepeatLastN int
	Presence    float64
	Frequency   float64
	Log         io.Writer // load/timing chatter; nil silences it
}

// Engine is a loaded model ready to generate: the tokenizer, the chat
// template, optionally a draft model and a GPU residency.
type Engine struct {
	opts     Options
	model    *qwen
	draft    *qwen
	tok      *tokenizer.Tokenizer
	tm       tmpl
	system   string
	imEnd    int
	eot      int
	nCtx     int
	g        *gpu.Device
	gq       *gpuQwen
	df       *dfDecoder
	dfCPU    *dflash2CPU // what df runs on, when that is the CPU
	vlog     io.Writer
	tools    []toolDef
	prefill  func([]int, int) []float32
	step     func(int, int) []float32
	reset    func()
	truncate func(int)
	context  []int // the tail of what was fed, for the repeat penalty
	rng      *rand.Rand

	steps  int
	logits []float32
	// audioWeights is where the audio encoder's weights are, for a model
	// that has one; the server encodes a request's audio from them.
	audioWeights string
}

// ggufArch reads just the architecture out of a gguf's metadata, which
// is enough to know what the loader is about to be handed.
func ggufArch(path string) (string, error) {
	g, err := gguf.Open(path)
	if err != nil {
		return "", err
	}
	defer g.Close()
	arch, ok := g.String("general.architecture")
	if !ok {
		return "", fmt.Errorf("gguf has no architecture")
	}
	return arch, nil
}

// gpuCannotRun says why the device decoder cannot take a gguf, or ""
// when it can. The answer has to be known before the load, which repacks
// the weights differently for -gpu: a model the device cannot run
// belongs here, not in a failure after gigabytes of the wrong repacking.
func gpuCannotRun(path string) string {
	g, err := gguf.Open(path)
	if err != nil {
		return ""
	}
	defer g.Close()
	arch, _ := g.String("general.architecture")
	// K2-Horizon normalizes a row in groups, and the device kernels fold
	// one whole-row RMS into every projection's prologue.
	if n, _ := g.Int(arch + ".attention.group_norm_groups"); n > 1 {
		return fmt.Sprintf("this %s normalizes in %d groups, which the GPU path cannot do yet", arch, n)
	}
	if arch != "gemma4" {
		return ""
	}
	// gemma4's larger models leave the value projection off some layers
	// and attend against the keys; the device kernels have no copy for
	// that yet.
	layers, _ := g.Int("gemma4.block_count")
	for i := int64(0); i < layers; i++ {
		if _, _, ok := g.Info(fmt.Sprintf("blk.%d.attn_k.weight", i)); !ok {
			continue
		}
		if _, _, ok := g.Info(fmt.Sprintf("blk.%d.attn_v.weight", i)); !ok {
			return fmt.Sprintf("this %s takes its values from its keys, which the GPU path cannot do yet", arch)
		}
	}
	return ""
}

// Open downloads (if needed) and loads the model, the optional draft
// model, and the GPU residency, returning an Engine positioned at an
// empty context.
func Open(o Options) (*Engine, error) {
	// An empty Repo means the caller named a model already on disk, so
	// nothing here may reach the network: the default repo that fills in
	// below addresses a different checkpoint, and a file fetched from it
	// would be another model's.
	local := o.Repo == ""
	if o.Repo == "" {
		o.Repo = DefaultRepo
	}
	if o.Log == nil {
		o.Log = io.Discard
	}
	vlog := io.Discard
	if o.Verbose {
		vlog = o.Log
	}
	base := "https://huggingface.co/" + o.Repo + "/resolve/main/"

	var tok *tokenizer.Tokenizer
	var model *qwen
	var audioWeights string
	var err error
	start := time.Now()
	if o.GGUF != "" {
		// -gpu changes how the weights are repacked, so an architecture
		// the device path cannot run has to be caught before the load
		// rather than after it: reading one metadata key costs nothing
		// next to repacking a few gigabytes the wrong way.
		if o.GPU {
			if why := gpuCannotRun(o.GGUF); why != "" {
				fmt.Fprintf(o.Log, "%s; decoding on the CPU\n", why)
				o.GPU = false
			}
		}
		model, tok, err = loadGGUF(o.GGUF, o.Bits, !o.GPU && !o.Requant, !o.Requant, !o.NoCache, vlog)
		if err != nil {
			return nil, err
		}
		o.Bits = model.bits
	} else {
		weights, err := fetchWeights(base, o.Data)
		if err != nil {
			return nil, err
		}
		if o.Bits == BitsAuto {
			// A float checkpoint's weight count is its bytes over two.
			var why string
			o.Bits, why = pickBits("", weightBytes(weights)/2, sysmem.Available())
			fmt.Fprintf(vlog, "width: int%d, %s\n", o.Bits, why)
		}
		cfgPath, err := fetch(base, o.Data, "config.json")
		if err != nil {
			return nil, err
		}
		if tok, err = loadTokenizer(base, o.Data, cfgPath, local); err != nil {
			return nil, err
		}
		if model, err = loadQwen(cfgPath, weights, o.Bits); err != nil {
			return nil, err
		}
		if model.cfg.Audio {
			audioWeights = weights
		}
		model.cfg.ChatTemplate = chatTemplate(base, o.Data, local)
		if !local {
			recordOrigin(o.Data, o.Repo)
		}
	}
	// A delta layer's state is not a KV cache: nothing in it can be
	// indexed by position, so speculative decoding cannot roll it back,
	// and the GPU path has no kernel for it. Both say so rather than
	// producing nonsense.
	if model.hasDelta() {
		// Qwen4 has a device path of its own (qwen4gpu.go).
		if o.GPU && model.x4 == nil {
			return nil, fmt.Errorf("%s runs its linear-attention layers on the CPU only", model.cfg.ModelType)
		}
		if o.Draft != "" {
			return nil, fmt.Errorf("%s keeps a recurrent state that cannot be rolled back, so -draft cannot verify against it", model.cfg.ModelType)
		}
	}
	// The device kernels turn RoPE one way for every layer; PLaMo 3
	// mixes plain RoPE on its sliding layers with YaRN on its full ones.
	if o.GPU && model.cfg.ModelType == "plamo3" {
		fmt.Fprintln(o.Log, "plamo3 mixes plain and YaRN RoPE, which the GPU path cannot do yet; decoding on the CPU")
		o.GPU = false
	}
	how := "float32"
	if o.Bits != 0 {
		how = fmt.Sprintf("int%d", o.Bits)
	}
	if model.layout == "ternary" {
		how = "ternary"
	}
	if strings.HasSuffix(model.layout, "i-quants as stored") {
		how += " + i-quants as stored"
	}
	fmt.Fprintf(o.Log, "loaded %s (%d layers, hidden %d) as %s in %v\n",
		model.cfg.ModelType, model.cfg.Layers, model.cfg.HiddenSize, how, time.Since(start).Round(time.Millisecond))

	// The draft model shares the tokenizer, so it must come from the same
	// family (0.5B drafting for 7B, say).
	var draftM *qwen
	if o.Draft != "" {
		if o.GPU {
			return nil, fmt.Errorf("a draft model requires CPU decoding")
		}
		dw, err := fetchWeights(base, o.Draft)
		if err != nil {
			return nil, err
		}
		dc, err := fetch(base, o.Draft, "config.json")
		if err != nil {
			return nil, err
		}
		start := time.Now()
		if draftM, err = loadQwen(dc, dw, o.Bits); err != nil {
			return nil, err
		}
		fmt.Fprintf(o.Log, "loaded draft (%d layers, hidden %d) in %v\n",
			draftM.cfg.Layers, draftM.cfg.HiddenSize, time.Since(start).Round(time.Millisecond))
	}

	// A checkpoint of another architecture trained on the harmony format
	// -- LLM-jp-4 is a Llama -- speaks gpt-oss's markers, which only its
	// own template says. Muse Glimmer 1.5 shares <|start|>system<|message|>
	// but uses <|eot|> and recipient routing instead of harmony channels.
	if model.cfg.ChatStyle == "" && model.cfg.ModelType != "muse-glimmer" && strings.Contains(model.cfg.ChatTemplate, "<|start|>system<|message|>") {
		model.cfg.ChatStyle = "gpt-oss"
	}
	// LLM-jp-3's instruction models are Llamas too, prompted Alpaca-style
	// in Japanese.
	if model.cfg.ChatStyle == "" && strings.Contains(model.cfg.ChatTemplate, "### 指示:") {
		model.cfg.ChatStyle = "llm-jp-3"
	}
	style := model.cfg.ChatStyle
	if style == "" {
		style = model.cfg.ModelType
	}
	// An empty system prompt is a request for no system turn at all, so
	// only the sentinel means "the caller did not choose one".
	system := o.System
	if system == DefaultSystem {
		switch {
		case model.cfg.Audio:
			// Qwen2-Audio's chat template opens with this rather than
			// the Qwen identity.
			system = "You are a helpful assistant."
		case style == "gpt-oss":
			system = harmonySystem(model.cfg.ChatTemplate, time.Now())
		case style == "muse-glimmer" || style == "muse_glimmer":
			system = museGlimmerSystem(model.cfg.ChatTemplate, time.Now(), "", nil, o.Think)
		case style == "llm-jp-3":
			// The template writes this sentence for any system message,
			// whatever it says.
			system = llmjp3System
		case style == "deepseek", style == "plamo3":
			// DeepSeek recommends no system prompt for the R1 distills,
			// and PLaMo's translation records have nowhere to put one.
			system = ""
		case style != "qwen2" && style != "qwen3":
			system = "You are a helpful assistant."
		default:
			system = DefaultSystem
		}
	} else if (style == "muse-glimmer" || style == "muse_glimmer") && system != "" && !strings.Contains(system, "# Valid recipients:") {
		system = museGlimmerSystem(model.cfg.ChatTemplate, time.Now(), system, nil, o.Think)
	}
	tm := templateFor(style, o.Think)
	// The family table says which markers the model speaks, and only a
	// convention tensai renders can be offered at all -- so the
	// checkpoint's own template only ever takes the capability away,
	// never grants one the server could not write. A template that never
	// branches on tools is the checkpoint saying it was not prepared for
	// them, whatever its family does.
	if tpl := model.cfg.ChatTemplate; tpl != "" && !templateTakesTools(tpl) {
		tm.toolCalls = ""
	}
	stopID := func(i int) int {
		if i < len(tm.stops) {
			if id, ok := tok.ID(tm.stops[i]); ok {
				return id
			}
		}
		return -1
	}

	e := &Engine{
		opts: o, model: model, draft: draftM, tok: tok, tm: tm, audioWeights: audioWeights,
		system: system, imEnd: stopID(0), eot: stopID(1),
		rng:  rand.New(rand.NewPCG(uint64(o.Seed), 0)),
		vlog: vlog,
	}
	if e.tools, err = resolveTools(o.Tools); err != nil {
		return nil, err
	}
	fmt.Fprintf(vlog, "template: %s family, %d stop marker(s), tools=%s think=%v\n",
		style, len(tm.stops), or(tm.toolCalls, "none"), tm.reasonOpen != "")
	if system != "" {
		fmt.Fprintf(vlog, "system prompt: %q\n", system)
	} else {
		fmt.Fprintln(vlog, "system prompt: none")
	}
	e.nCtx = model.cfg.MaxPos
	if e.nCtx == 0 {
		e.nCtx = 4096
	}
	e.prefill, e.step = model.prefill, model.step
	e.reset = model.reset
	e.truncate = model.truncate

	if o.DFlash != "" {
		switch {
		case model.x4 != nil && !o.GPU:
			return nil, fmt.Errorf("a DFlash2 draft speeds up a Qwen4 model only on the GPU (-gpu)")
		case model.x4 == nil && o.GPU:
			return nil, fmt.Errorf("a DFlash2 draft speeds up a %s model only on the CPU; drop -gpu", model.cfg.ModelType)
		case model.hasDelta():
			return nil, fmt.Errorf("%s keeps a recurrent state that cannot be rolled back, so a DFlash2 draft cannot verify against it", model.cfg.ModelType)
		}
	}
	if o.DFlash != "" && !o.GPU {
		start := time.Now()
		d, err := newDFlash2CPU(model, o.DFlash, e.nCtx)
		if err != nil {
			return nil, err
		}
		fmt.Fprintf(o.Log, "loaded DFlash2 draft %s in %v\n", filepath.Base(o.DFlash), time.Since(start).Round(time.Millisecond))
		e.df, e.dfCPU = &d.dfDecoder, d
		e.prefill, e.step, e.reset = d.prefill, d.step, d.reset
		return e, nil
	}
	if o.GPU && model.x4 != nil {
		g, err := gpu.Open(gpu.HighPerformance)
		if err != nil {
			return nil, err
		}
		// The caches are float32 on the device; past QSA's 2048 the
		// attention drifts from the reference anyway.
		e.nCtx = min(e.nCtx, 8192)
		fmt.Fprintf(vlog, "uploading %d layers and a %d-position kv cache to %s\n", model.cfg.Layers, e.nCtx, g.Name())
		start := time.Now()
		gx, err := newGPUX4(model, g, e.nCtx, o.Log, vlog)
		if err != nil {
			g.Close()
			return nil, err
		}
		fmt.Fprintf(o.Log, "uploaded to %s in %v\n", g.Name(), time.Since(start).Round(time.Millisecond))
		e.g = g
		e.prefill, e.step = gx.prefill, gx.step
		e.reset = func() {
			model.reset()
			gx.reset()
		}
		if o.DFlash != "" {
			d, err := newDFlash2(gx, o.DFlash)
			if err != nil {
				gx.free()
				g.Close()
				return nil, err
			}
			fmt.Fprintf(o.Log, "DFlash2 draft %s\n", filepath.Base(o.DFlash))
			e.df = &d.dfDecoder
			e.prefill, e.step = d.prefill, d.step
			e.reset = func() {
				model.reset()
				d.resetAll()
			}
		}
		return e, nil
	}
	if o.GPU {
		if o.Bits == 0 {
			return nil, fmt.Errorf("GPU decoding requires quantized weights")
		}
		g, err := gpu.Open(gpu.HighPerformance)
		if err != nil {
			return nil, err
		}
		// The resident KV cache is two buffers per layer sized by the
		// context; a long-context model (Qwen3 declares 40960 positions)
		// would allocate several GB, so clamp to a 2GB total budget and to
		// the device's per-buffer storage limit.
		// Widths are per layer and a layer may share an earlier layer's
		// cache, so the budget counts what is actually allocated and the
		// per-buffer limit follows the widest one.
		total, widest := 0, 0
		for i := range model.blocks {
			b := &model.blocks[i]
			if b.kvShared {
				continue
			}
			kvDim := model.kvHeadCount(b) * model.headSize(b)
			total += kvDim
			widest = max(widest, kvDim)
		}
		kvBudget := 2 << 30
		if model.cfg.HiddenSize >= 4096 {
			// Large models leave much less device headroom after their
			// weights; cap the KV cache so the blocks still fit.
			kvBudget = 512 << 20
		}
		maxCtx := kvBudget / (2 * total * 4)
		if model.cfg.HiddenSize >= 4096 && maxCtx > 4096 {
			maxCtx = 4096
		}
		if lim := g.StorageLimit(); lim > 0 {
			if perBuf := int(lim / uint64(widest*4)); perBuf < maxCtx {
				maxCtx = perBuf
			}
		}
		if maxCtx < e.nCtx {
			fmt.Fprintf(o.Log, "gpu cache limited to %d positions by device memory\n", maxCtx)
			e.nCtx = maxCtx
		}
		fmt.Fprintf(vlog, "uploading %d layers and a %d-position kv cache to %s\n",
			model.cfg.Layers, e.nCtx, g.Name())
		start := time.Now()
		gq, err := newGPUQwen(model, g, e.nCtx, o.Log, vlog)
		if err != nil {
			g.Close()
			return nil, err
		}
		fmt.Fprintf(o.Log, "uploaded to %s in %v\n", g.Name(), time.Since(start).Round(time.Millisecond))
		e.g, e.gq = g, gq
		e.prefill, e.step = gq.prefill, gq.step
		e.reset = func() {
			model.reset()
			gq.gpuLen = 0
		}
		e.truncate = func(n int) {
			model.truncate(n)
			if gq.gpuLen > n {
				gq.gpuLen = n
			}
		}
	}
	return e, nil
}

// Reset drops the KV cache and rewinds the position counter, so the next
// Generate starts from an empty context instead of continuing the last
// one. Benchmarks use it to repeat the same prompt.
func (e *Engine) Reset() {
	e.reset()
	if e.draft != nil {
		e.draft.reset()
	}
	e.steps = 0
	e.logits = nil
	e.context = e.context[:0]
}

// GPUName reports the adapter the engine is running on, empty when
// decoding on the CPU. Backend names the binding generation the binary
// was built with.
// WeightLayout names the quantized form the decode kernels ran on. The
// same flags reach different layouts — the gpu path requantizes where
// the cpu path repacks a gguf's own blocks, and a requantized cache an
// earlier run left behind is preferred once it exists — so anything
// reporting a speed should report this beside it.
func (e *Engine) WeightLayout() string {
	if e.model == nil {
		return ""
	}
	if e.model.layout != "" {
		return e.model.layout
	}
	// A safetensors checkpoint has no stored blocks to repack: its
	// weights quantize from float32, which is the requantized form.
	return layoutName(e.opts.Bits, false)
}

func (e *Engine) GPUName() string {
	if e.g == nil {
		return ""
	}
	return e.g.Name()
}

// Close releases the GPU residency, if any.
func (e *Engine) Close() {
	if e.dfCPU != nil {
		e.dfCPU.close()
	}
	if e.g != nil {
		e.g.Close()
	}
}

// feed pushes tokens through the model, extending the KV cache; generate
// then samples until an end token, which is also fed so the cache stays
// aligned with the template for the next turn.
// penalty is the run's repetition control as the sampler wants it.
func (e *Engine) penalty() penalty {
	return penalty{Repeat: e.opts.Repeat, LastN: e.opts.RepeatLastN, Presence: e.opts.Presence, Frequency: e.opts.Frequency}
}

func (e *Engine) feed(ids []int) {
	// The repeat penalty looks back over the prompt as well as the
	// answer, so the engine keeps the tail of everything it fed.
	e.context = append(e.context, ids...)
	if n := len(e.context) - 4096; n > 0 {
		e.context = e.context[n:]
	}
	if len(ids) > 1 {
		if e.draft != nil {
			e.draft.prefill(ids, e.steps)
		}
		e.logits = e.prefill(ids, e.steps)
		e.steps += len(ids)
		return
	}
	for _, id := range ids {
		if e.draft != nil {
			e.draft.step(id, e.steps)
		}
		e.logits = e.step(id, e.steps)
		e.steps++
	}
}

// generate emits up to limit sampled tokens to w, speculatively when a
// draft model is loaded, and reports throughput to the Log writer. It
// returns the token count and why generation ended.
func (e *Engine) generate(w io.Writer, limit int) (int, string) {
	// A gemma4 opens its thinking channel whether or not thinking was
	// asked for, and an empty one in front of every answer is noise.
	// -think puts it back, since then it is what the reader wanted.
	// A template that opens the block in the prompt (Qwen4, ifm) leaves
	// only the close tag in the stream; -think shows the block whole, so
	// the open tag goes out first.
	opened := e.tm.reasonOpen != "" && strings.HasSuffix(e.tm.asstPrefill, e.tm.reasonOpen)
	if f := e.thoughtFilter(w, opened); f != nil {
		defer f.flush()
		w = f
	} else if opened && e.opts.Think {
		io.WriteString(w, e.tm.reasonOpen)
	}
	return e.sample(w, limit)
}

// thoughtFilter wraps w so the reasoning block does not reach it, or
// returns nil when there is nothing to take out. inReasoning says the
// prompt already opened the block, which is how a turn continuing after
// a tool result starts.
func (e *Engine) thoughtFilter(w io.Writer, inReasoning bool) *thoughtFilter {
	if e.tm.reasonOpen == "" || e.opts.Think {
		return nil
	}
	return &thoughtFilter{w: w, open: e.tm.reasonOpen, close: e.tm.reasonClose, answer: e.tm.answerOpen, inside: inReasoning}
}

// sample emits up to limit tokens to w, whatever they are: the caller
// decides what the reader sees.
func (e *Engine) sample(w io.Writer, limit int) (int, string) {
	start := time.Now()
	gen := 0
	prev := -1 // the last token shown, which a Unigram decode reads
	if e.draft != nil {
		var stats specStats
		var finish string
		e.logits, e.steps, finish, stats = generateSpeculative(e.model, e.draft, e.logits, e.steps,
			limit, e.nCtx, e.opts.SpecK, e.opts.Temp, e.opts.TopP, func(id int) bool {
				return id == e.imEnd || id == e.eot
			}, e.rng, func(id int) bool {
				fmt.Fprint(w, e.tok.DecodeNext(prev, id))
				prev = id
				gen++
				return true
			})
		fmt.Fprintln(w)
		fmt.Fprintf(e.opts.Log, "(%d tokens, %.1f tok/s, %d/%d drafts accepted)\n",
			gen, float64(gen)/time.Since(start).Seconds(), stats.accepted, stats.proposed)
		return gen, finish
	}
	if e.df != nil {
		finish, pending, end := e.df.generate(e.logits, e.steps, limit, e.opts.Temp, e.opts.TopP, e.rng,
			func(id int) bool { return id == e.imEnd || id == e.eot },
			func(id int) bool {
				fmt.Fprint(w, e.tok.DecodeNext(prev, id))
				prev = id
				gen++
				e.context = append(e.context, id)
				return true
			})
		e.steps = end
		took := time.Since(start)
		if pending >= 0 {
			// The end marker, or the last token shown, goes into the cache
			// as the plain loop leaves it.
			e.feed([]int{pending})
		}
		fmt.Fprintln(w)
		fmt.Fprintf(e.opts.Log, "(%d tokens, %.1f tok/s, %d drafted rounds)\n", gen, float64(gen)/took.Seconds(), e.df.rounds)
		return gen, finish
	}
	finish := "length"
	pen := newPenaltyState(e.penalty(), e.context)
	var elapsed time.Duration
	for ; gen < limit && e.steps < e.nCtx-1; gen++ {
		pen.apply(e.logits)
		next := sample(e.logits, e.opts.Temp, e.opts.TopP, e.rng)
		if next == e.imEnd || next == e.eot {
			// The end marker goes into the cache so a chat can carry on
			// after it, but it is not a token of the answer: the rate
			// stops here, or an answer that ended by itself would read
			// slower than one cut off at the limit.
			elapsed = time.Since(start)
			e.feed([]int{next})
			finish = "stop"
			break
		}
		fmt.Fprint(w, e.tok.DecodeNext(prev, next))
		prev = next
		e.feed([]int{next})
		pen.push([]int{next}, true)
	}
	if elapsed == 0 {
		elapsed = time.Since(start)
	}
	fmt.Fprintln(w)
	fmt.Fprintf(e.opts.Log, "(%d tokens, %.1f tok/s)\n",
		gen, float64(gen)/elapsed.Seconds())
	return gen, finish
}

// thoughtFilter passes a stream through with the reasoning block taken
// out: everything between the family's two markers is dropped, and a
// tail that could still grow into one is held until it is settled.
type thoughtFilter struct {
	w           io.Writer
	open, close string
	answer      string // an answer header to drop at the very start
	held        strings.Builder
	inside      bool
	started     bool // past the point where the answer header could be
}

func (f *thoughtFilter) Write(p []byte) (int, error) {
	f.held.WriteString(string(p))
	for {
		text := f.held.String()
		if !f.started && !f.inside && f.answer != "" {
			if strings.HasPrefix(text, f.answer) {
				f.held.Reset()
				f.held.WriteString(text[len(f.answer):])
				f.started = true
				continue
			}
			if strings.HasPrefix(f.answer, text) {
				return len(p), nil // it could still become the header
			}
		}
		f.started = true
		marker := f.open
		if f.inside {
			marker = f.close
		}
		if i := strings.Index(text, marker); i >= 0 {
			if !f.inside {
				if _, err := io.WriteString(f.w, text[:i]); err != nil {
					return 0, err
				}
			}
			f.held.Reset()
			f.held.WriteString(text[i+len(marker):])
			f.inside = !f.inside
			continue
		}
		keep := partialMarker(text, marker)
		out := text[:len(text)-keep]
		f.held.Reset()
		f.held.WriteString(text[len(text)-keep:])
		if !f.inside && out != "" {
			if _, err := io.WriteString(f.w, out); err != nil {
				return 0, err
			}
		}
		return len(p), nil
	}
}

// flush writes what is left, which is the answer unless the model was
// still inside a block it never closed.
func (f *thoughtFilter) flush() {
	if !f.inside && f.held.Len() > 0 {
		io.WriteString(f.w, f.held.String())
	}
	f.held.Reset()
}

// RunResult reports what one Generate call did.
type RunResult struct {
	PromptTokens     int
	CompletionTokens int
	Finish           string // "stop" or "length"
	Prefill          time.Duration
	Total            time.Duration
	// Content is the answer alone, set when tool calls were in play:
	// the rounds before the last one are the model talking to the
	// tools, and a caller collecting the stream would keep those too.
	Content string
}

// GenerateTools answers one question with tools in reach: the model may
// call one, the call runs here, its result goes back into the same
// conversation, and the model carries on. It renders and parses through
// the same code the server uses, so a family's turn structure and its
// convention for calls are whatever they already were.
func (e *Engine) GenerateTools(w io.Writer, prompt string, n int) RunResult {
	began := time.Now()
	_, res := e.toolRounds(w, []chatMessage{{Role: "user", Content: prompt}}, n)
	res.Total = time.Since(began)
	return res
}

// ChatTools is Chat with tools in reach. It keeps the conversation as
// messages rather than as a growing KV cache, since a tool result has to
// be written into the turn that called for it, and re-renders the whole
// thing each turn.
func (e *Engine) ChatTools(in io.Reader, w io.Writer, n int) {
	fmt.Fprintln(e.opts.Log, "chat mode: type a message, empty line or Ctrl-D to quit")
	sc := bufio.NewScanner(in)
	var msgs []chatMessage
	for {
		fmt.Fprint(w, "> ")
		if !sc.Scan() || strings.TrimSpace(sc.Text()) == "" {
			break
		}
		msgs = append(msgs, chatMessage{Role: "user", Content: sc.Text()})
		msgs, _ = e.toolRounds(w, msgs, n)
	}
}

// maxToolRounds caps how many times one question may go around the call
// loop, so a model that keeps asking for the same lookup stops.
const maxToolRounds = 4

// toolRounds generates until the model answers instead of calling,
// running every call it makes and appending both the call and its result
// to the conversation. It returns the conversation with the exchange in
// it.
func (e *Engine) toolRounds(w io.Writer, msgs []chatMessage, n int) ([]chatMessage, RunResult) {
	var total RunResult
	for round := 0; ; round++ {
		text := render(e.tm, msgs, e.system, e.tools)
		ids := e.tok.Encode(text)
		fmt.Fprintf(e.opts.Log, "prompt: %d tokens\n", len(ids))
		fmt.Fprintf(e.vlog, "rendered prompt: %s\n", clip(text, 600))
		e.Reset()
		start := time.Now()
		e.feed(ids)
		total.Prefill += time.Since(start)
		// Hold the whole turn until calls have been parsed. A call is for
		// the tool, not the reader, and must not leak into the answer.
		inReasoning := e.tm.reasonOpen != "" && strings.HasSuffix(text, e.tm.reasonOpen)
		var out strings.Builder
		gen, finish := e.sample(&out, n)
		// The prompt opened the reasoning block, so put the marker back
		// before reading the turn: what follows then parses the way a
		// turn the model wrote whole does.
		turn := out.String()
		total.PromptTokens += len(ids)
		total.CompletionTokens += gen
		total.Finish = finish

		content, visible, calls := e.finishToolTurn(turn, inReasoning)
		fmt.Fprintf(e.vlog, "turn %d: %s\n", round, clip(content, 600))
		if visible != "" {
			fmt.Fprintln(w, visible)
		}
		// A turn that spent its whole budget without saying anything
		// leaves an empty screen, which reads as a broken model rather
		// than as a limit that was reached: a thinking model can fill
		// the default budget with thought alone, and the round after a
		// tool result is the one where it does.
		if visible == "" && len(calls) == 0 && finish == "length" {
			fmt.Fprintf(e.opts.Log, "(nothing to show: the turn reached the %d-token limit before it answered; raise -n)\n", n)
		}
		msgs = append(msgs, chatMessage{Role: "assistant", Content: content, ToolCalls: calls})
		if len(calls) == 0 || round == maxToolRounds {
			total.Content = strings.TrimSpace(content)
			return msgs, total
		}
		for _, c := range calls {
			result := e.runTool(c)
			fmt.Fprintf(e.opts.Log, "[%s %s] %s\n", c.Function.Name, c.Function.Arguments, clip(result, 160))
			msgs = append(msgs, chatMessage{Role: "tool", ToolCallID: c.ID, Name: c.Function.Name, Content: result})
		}
	}
}

// finishToolTurn separates a generated tool turn into the conversation's
// answer, the text a terminal reader may see, and calls to execute. Calls are
// deliberately absent from visible; generation cannot safely stream until it
// knows whether a marker is ordinary prose or the start of a real call.
func (e *Engine) finishToolTurn(turn string, inReasoning bool) (content, visible string, calls []toolCall) {
	if inReasoning {
		turn = e.tm.reasonOpen + turn
	}
	reason, turn := e.tm.split(turn)
	content, calls = e.parseCalls(turn)
	visible = content
	if e.opts.Think && reason != "" {
		visible = e.tm.reasonOpen + reason + e.tm.reasonClose + visible
	}
	return
}

// parseCalls reads whatever calls the turn holds, in the convention the
// family speaks. A model that wrote the arguments but forgot the markers
// around them still gets its call, which the small ones need.
func (e *Engine) parseCalls(s string) (string, []toolCall) {
	switch e.tm.toolCalls {
	case "gemma4":
		content, calls := parseGemma4ToolCalls(s)
		if len(calls) == 0 {
			return parseLooseGemma4Calls(content, e.tools)
		}
		return content, calls
	case "qwen3xml":
		return parseXMLToolCalls(s, e.tools)
	case "muse":
		return parseMuseToolCalls(s, e.tools)
	}
	content, calls := parseToolCalls(s)
	if len(calls) == 0 {
		return parseLooseToolCalls(content, e.tools)
	}
	return content, calls
}

// runTool executes one call and returns what the model should read, an
// error included: a failure is something it can react to, and hiding it
// only makes it call again.
func (e *Engine) runTool(c toolCall) string {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	switch c.Function.Name {
	case "wikipedia":
		var args struct {
			Query string `json:"query"`
		}
		if err := json.Unmarshal([]byte(c.Function.Arguments), &args); err != nil || args.Query == "" {
			return "The call needs a query string."
		}
		out, err := wikipediaLookup(ctx, args.Query)
		if err != nil {
			return "The lookup failed: " + err.Error()
		}
		return out
	}
	return "No tool by that name is available."
}

// Question is one multiple-choice question for ScoreMany: the text the
// model reads and the options it chooses among.
type Question struct {
	Text    string   `json:"question"`
	Options []string `json:"options"`
}

// Score answers a question by measuring rather than generating. The
// question goes through the chat template exactly as Generate's would,
// and each option is scored as the log-likelihood the model assigns to
// writing it, token by token, as the opening of its answer; the result
// is the softmax over those, one probability per option. No token is
// sampled, so the model cannot answer anything outside the list, and
// what it does not know shows up as probability spread across the
// options rather than as a confident invention.
//
// The prompt's cache is computed once and rolled back between options,
// so the cost is one prefill plus a step per option token. Options are
// scored in the form given: "yes" and "Yes" are different tokens, and
// which one a model reaches for is a property of the model.
func (e *Engine) Score(question string, options []string) ([]float64, error) {
	res, err := e.ScoreMany("", []Question{{Text: question, Options: options}}, false)
	if err != nil {
		return nil, err
	}
	return res.Probs[0], nil
}

// ScoreResult is what ScoreMany measured: one probability per option of
// each question, and what it cost in tokens.
type ScoreResult struct {
	Probs [][]float64
	// PromptTokens is what was prefilled: the state once, then each
	// question. OptionTokens is what was scored: one per label, or the
	// length of each option's text.
	PromptTokens, OptionTokens int
}

// ScoreMany answers several questions about one state. The state opens
// the user turn and is prefilled once; each question is then appended
// to that cached prefix, scored the way Score scores, and rolled back,
// so N questions cost one prefill of the state plus one of each
// question, not N of the state. A question with no state is Score.
//
// With label set, the options are listed under the question lettered A,
// B, C and the model is asked for the letter, so every option costs one
// token however long its text: the answer is one read of the logits
// after the question, restricted to the letters. That is the form a
// classifier wants; the unlabeled form scores the option text itself,
// which is what a question that asks for a word in a particular form
// wants.
func (e *Engine) ScoreMany(state string, qs []Question, label bool) (ScoreResult, error) {
	var res ScoreResult
	if len(qs) == 0 {
		return res, errors.New("tensai: no questions to score")
	}
	for _, q := range qs {
		if len(q.Options) == 0 {
			return res, errors.New("tensai: no options to score")
		}
		if label && len(q.Options) > len(labels) {
			return res, fmt.Errorf("tensai: %d options, and only %d labels", len(q.Options), len(labels))
		}
	}
	if e.tm.foldSystem && e.system != "" {
		if state != "" {
			state = e.system + "\n\n" + state
		} else {
			state = e.system
		}
	}
	prefix := e.tm.bos + e.systemTurn() + e.tm.userOpen
	if state != "" {
		prefix += state + "\n\n"
	}
	pids := e.tok.Encode(prefix)
	e.Reset()
	start := time.Now()
	var live []int // what the cache holds
	if len(pids) > 0 {
		e.prefill(pids, 0)
		live = pids
	}
	e.steps = len(pids)
	res.PromptTokens = len(pids)
	snap := snapshotDelta(e.model)
	fmt.Fprintf(e.opts.Log, "state: %d tokens, prefill: %v\n", len(pids), time.Since(start).Round(time.Millisecond))
	res.Probs = make([][]float64, len(qs))
	for qi, q := range qs {
		text := prefix + q.Text
		options := q.Options
		if label {
			text += renderLabels(q.Options)
			options = labels[:len(q.Options)]
		}
		text += e.tm.userClose + e.tm.asstOpen + scorePrefill(e.tm, e.opts.Think)
		ids := e.tok.Encode(text)
		if qi == 0 {
			fmt.Fprintf(e.vlog, "rendered prompt: %s\n", clip(text, 600))
		}
		// The question extends the state's cache when the tokens agree
		// that far, which they do unless the tokenizer merged across
		// the boundary; then the whole prompt is prefilled, and the
		// next question finds the state's rows gone and does the same.
		// Two questions opening with the same words agree further, but
		// the recurrent state was only kept at the boundary.
		n := min(commonPrefix(live, ids), len(pids))
		if n == len(pids) && n < len(ids) {
			e.truncate(n)
			restoreDelta(e.model, snap)
		} else {
			e.Reset()
			n = 0
		}
		start = time.Now()
		base := e.prefill(ids[n:], n)
		e.steps = len(ids)
		live = ids
		res.PromptTokens += len(ids) - n
		fmt.Fprintf(e.opts.Log, "question %d: %d tokens, %d prefilled in %v\n",
			qi+1, len(ids), len(ids)-n, time.Since(start).Round(time.Millisecond))
		// The question's logits and any recurrent state are what every
		// option starts from; the KV cache rolls back by truncation.
		first := append([]float32(nil), base...)
		qsnap := snapshotDelta(e.model)
		ll := make([]float64, len(options))
		for i, opt := range options {
			toks := e.tok.Encode(opt)
			if len(toks) == 0 {
				return res, fmt.Errorf("tensai: option %q tokenizes to nothing", opt)
			}
			res.OptionTokens += len(toks)
			logits := first
			for j, id := range toks {
				ll[i] += logProb(logits, id)
				if j+1 < len(toks) {
					logits = e.step(id, e.steps)
					e.steps++
				}
			}
			fmt.Fprintf(e.vlog, "option %q: %d tokens, log-likelihood %.3f\n", opt, len(toks), ll[i])
			e.truncate(len(ids))
			e.steps = len(ids)
			restoreDelta(e.model, qsnap)
		}
		e.logits = first
		res.Probs[qi] = softmax64(ll)
	}
	return res, nil
}

// scorePrefill is what the assistant turn opens with when the next
// token is to be read as the answer. A thinking model writes its block
// first, empty when thinking is off: a gemma4 opens its channel and
// closes it before every answer, so the logits after the turn marker
// are for the channel opener and say nothing about the options. The
// empty block goes into the prompt so the read lands on the answer.
// A template whose prefill already holds the block is left alone, and
// so is one asked to think, since there is no scoring what it would
// have thought.
func scorePrefill(tm tmpl, think bool) string {
	pre := tm.asstPrefill
	if tm.reasonOpen == "" || think || strings.Contains(pre, tm.reasonClose) {
		return pre
	}
	return pre + tm.reasonOpen + tm.reasonClose
}

// labels are what the options are called when the model answers by
// label: the letters, the form a multiple-choice question takes in the
// text a model was trained on, and one token each in every tokenizer
// tried.
var labels = []string{
	"A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
	"N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
}

// renderLabels lists the options under a question, one per line behind
// its letter, and asks for the letter back.
func renderLabels(options []string) string {
	var sb strings.Builder
	for i, o := range options {
		sb.WriteString("\n" + labels[i] + ". " + o)
	}
	sb.WriteString("\nAnswer with the letter only.")
	return sb.String()
}

// logProb is log softmax of logits at id, in float64 for the sum.
func logProb(logits []float32, id int) float64 {
	if id < 0 || id >= len(logits) {
		return math.Inf(-1)
	}
	m := float64(logits[0])
	for _, v := range logits[1:] {
		if float64(v) > m {
			m = float64(v)
		}
	}
	var sum float64
	for _, v := range logits {
		sum += math.Exp(float64(v) - m)
	}
	return float64(logits[id]) - m - math.Log(sum)
}

// softmax64 normalizes log-likelihoods into probabilities.
func softmax64(ll []float64) []float64 {
	m := math.Inf(-1)
	for _, v := range ll {
		if v > m {
			m = v
		}
	}
	out := make([]float64, len(ll))
	var sum float64
	for i, v := range ll {
		out[i] = math.Exp(v - m)
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

// Generate runs one completion: the prompt goes through the model's chat
// template (or verbatim when raw), and up to n sampled tokens stream to w.
func (e *Engine) Generate(w io.Writer, prompt string, raw bool, n int) RunResult {
	text := prompt
	if !raw {
		text = e.render(prompt)
	}
	return e.run(w, text, e.tok.Encode(text), n)
}

// render wraps a single user turn in the chat template.
func (e *Engine) render(prompt string) string {
	text := e.tm.bos + e.systemTurn()
	if e.tm.foldSystem && e.system != "" {
		prompt = e.system + "\n\n" + prompt
	}
	return text + e.tm.userOpen + prompt + e.tm.closeUser(prompt) + e.tm.asstOpen + e.tm.asstPrefill
}

// GenerateWith is Generate with rows of input embeddings standing in for
// a placeholder token: the prompt names placeholder once, and it widens
// to one position per row, each fed its row in place of a token's
// embedding. It is how Qwen2-Audio's encoded audio reaches the model.
func (e *Engine) GenerateWith(w io.Writer, prompt, placeholder string, rows *tensai.Matrix, n int) (RunResult, error) {
	id, ok := e.tok.ID(placeholder)
	if !ok {
		return RunResult{}, fmt.Errorf("the tokenizer has no %s token", placeholder)
	}
	if hs := e.model.cfg.HiddenSize; rows.Cols != hs {
		return RunResult{}, fmt.Errorf("embeddings are %d wide, the model %d", rows.Cols, hs)
	}
	if e.draft != nil {
		return RunResult{}, fmt.Errorf("-draft cannot verify a prompt it has no embeddings for")
	}
	text := e.render(prompt)
	var ids []int
	seen := 0
	for _, tk := range e.tok.Encode(text) {
		if tk != id {
			ids = append(ids, tk)
			continue
		}
		seen++
		for r := range rows.Rows {
			ids = append(ids, e.model.cfg.Vocab+r)
		}
	}
	if seen != 1 {
		return RunResult{}, fmt.Errorf("the prompt holds %s %d times, want once", placeholder, seen)
	}
	e.model.soft = rows
	return e.run(w, text, ids, n), nil
}

// run feeds a rendered prompt's ids and samples the answer.
func (e *Engine) run(w io.Writer, text string, ids []int, n int) RunResult {
	fmt.Fprintf(e.opts.Log, "prompt: %d tokens\n", len(ids))
	fmt.Fprintf(e.vlog, "rendered prompt: %s\n", clip(text, 600))
	fmt.Fprintf(e.vlog, "sampling: temp %.2f, top-p %.2f, seed %d, limit %d tokens\n",
		e.opts.Temp, e.opts.TopP, e.opts.Seed, n)
	start := time.Now()
	e.feed(ids)
	prefill := time.Since(start)
	fmt.Fprintf(e.opts.Log, "prefill: %v\n", prefill.Round(time.Millisecond))
	if secs := prefill.Seconds(); secs > 0 {
		fmt.Fprintf(e.vlog, "prefill rate: %.1f tokens/s\n", float64(len(ids))/secs)
	}
	gen, finish := e.generate(w, n)
	fmt.Fprintf(e.opts.Log, "%d tokens total in %v\n",
		e.steps, time.Since(start).Round(time.Millisecond))
	return RunResult{
		PromptTokens: len(ids), CompletionTokens: gen, Finish: finish,
		Prefill: prefill, Total: time.Since(start),
	}
}

// Chat runs an interactive multi-turn loop: one line of in per turn, the
// KV cache carrying the conversation, until EOF or an empty line.
// last is the token the context ends in, -1 when it is empty.
func (e *Engine) last() int {
	if len(e.context) == 0 {
		return -1
	}
	return e.context[len(e.context)-1]
}

func (e *Engine) Chat(in io.Reader, w io.Writer, n int) {
	pre := e.tm.bos + e.systemTurn()
	if pre != "" {
		e.feed(e.tok.Encode(pre))
	}
	fmt.Fprintln(e.opts.Log, "chat mode: type a message, empty line or Ctrl-D to quit")
	sc := bufio.NewScanner(in)
	first := true
	for {
		fmt.Fprint(w, "> ")
		if !sc.Scan() || strings.TrimSpace(sc.Text()) == "" {
			break
		}
		text := sc.Text()
		if e.tm.foldSystem && first && e.system != "" {
			text = e.system + "\n\n" + text
		}
		first = false
		e.feed(e.tok.EncodeAfter(e.last(), e.tm.userOpen+text+e.tm.closeUser(text)+e.tm.asstOpen+e.tm.asstPrefill))
		e.generate(w, n)
		if !e.tm.bareTurns {
			e.feed(e.tok.EncodeAfter(e.last(), "\n"))
		}
		if e.steps >= e.nCtx-64 {
			fmt.Fprintln(e.opts.Log, "context window exhausted")
			break
		}
	}
}

// ModelName returns the display name of the loaded checkpoint: the
// GGUF file name without its extension, the Hugging Face repo, or the
// checkpoint directory name, falling back to "tensai".
func (e *Engine) ModelName() string {
	switch {
	case e.opts.GGUF != "":
		return strings.TrimSuffix(filepath.Base(e.opts.GGUF), ".gguf")
	case e.opts.Data != "":
		if orig := Origin(e.opts.Data); orig != "" {
			return orig
		}
		if e.opts.Repo != "" {
			return e.opts.Repo
		}
		return filepath.Base(e.opts.Data)
	case e.opts.Repo != "":
		return e.opts.Repo
	}
	return "tensai"
}

// Serve blocks on an OpenAI-compatible /v1/chat/completions server,
// with a demo page on GET /, and /v1/embeddings too when embed is not
// nil. A non-empty apiKey guards the /v1 routes behind an
// Authorization: Bearer header.
func (e *Engine) Serve(addr, apiKey string, embed *EmbedServer) error {
	s := &server{
		apiKey: apiKey, engine: e, embed: embed, modelName: e.ModelName(),
		model: e.model, tok: e.tok, system: e.system, nCtx: e.nCtx,
		temp: e.opts.Temp, topP: e.opts.TopP, penalty: e.penalty(), imEnd: e.imEnd, eot: e.eot,
		tm: e.tm, prefill: e.prefill, step: e.step, reset: e.reset,
		draft: e.draft, df: e.df, specK: e.opts.SpecK, vlog: e.vlog,
	}
	// An agent resends its system prompt and its tool definitions with
	// every question; caching them is the difference between paying for
	// thousands of tokens each time and paying once. The GPU path keeps
	// its own resident cache, which this does not reach.
	s.cache.enabled = !e.opts.GPU
	s.cache.hasDelta = e.model.hasDelta()
	if e.audioWeights != "" {
		id, ok := e.tok.ID(audioToken)
		if !ok {
			return fmt.Errorf("the tokenizer has no %s token", audioToken)
		}
		s.audio, s.audioID = &audioStore{weights: e.audioWeights}, id
	}
	return s.listen(addr)
}

// fetchAttempts is how many times a download is tried before giving up.
// The pause between them widens, so a server that is briefly unhappy gets
// a little room without a wedged one holding the load up for long.
const fetchAttempts = 5

// hfToken returns a Hugging Face access token, which gated repositories
// need: Gemma and Llama serve 401 without one. It looks where the
// huggingface tooling puts it -- the environment first, then the file
// "huggingface-cli login" writes -- so a machine already logged in needs
// no further setup. The answer is read once; a token that appears later
// takes a restart, which is what a long-running serve wants anyway.
func hfToken() string {
	hfTokenOnce.Do(func() {
		for _, env := range []string{"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"} {
			if v := strings.TrimSpace(os.Getenv(env)); v != "" {
				hfTokenValue = v
				return
			}
		}
		home := os.Getenv("HF_HOME")
		if home == "" {
			dir, err := os.UserHomeDir()
			if err != nil {
				return
			}
			home = filepath.Join(dir, ".cache", "huggingface")
		}
		b, err := os.ReadFile(filepath.Join(home, "token"))
		if err != nil {
			return
		}
		hfTokenValue = strings.TrimSpace(string(b))
	})
	return hfTokenValue
}

var (
	hfTokenOnce  sync.Once
	hfTokenValue string
)

// tokenHint explains what to do about a refused download, differently
// depending on whether a token was sent at all.
func tokenHint() string {
	if hfToken() == "" {
		return " (this repository is gated: accept its licence on huggingface.co," +
			" then set HF_TOKEN or run \"huggingface-cli login\")"
	}
	return " (the token in use does not have access: accept the repository's" +
		" licence on huggingface.co with the account that owns it)"
}

// fetch downloads name into dir unless it is already there. A partial
// download stays on disk as name.tmp and the next attempt resumes it with
// a Range request rather than starting a multi-gigabyte file over. The
// resume is guarded by If-Range against the recorded ETag, so a file that
// changed upstream restarts instead of splicing two versions together;
// without a recorded tag the partial is discarded rather than trusted.
// Fetch downloads one file of a Hugging Face repository into dir, if it
// is not there already, resuming and retrying as the private form does.
// base ends in a slash and dir is where name lands.
func Fetch(base, dir, name string) (string, error) { return fetch(base, dir, name) }

func fetch(base, dir, name string) (string, error) {
	path := filepath.Join(dir, name)
	if _, err := os.Stat(path); err == nil {
		return path, nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	tmp := path + ".tmp"
	var err error
	for attempt := 0; attempt < fetchAttempts; attempt++ {
		if attempt > 0 {
			pause := time.Duration(1<<uint(attempt-1)) * time.Second
			fmt.Fprintf(os.Stderr, "\n%s: %v; retrying in %v\n", name, err, pause)
			time.Sleep(pause)
		}
		var retry bool
		retry, err = fetchOnce(base, dir, name, tmp)
		if err == nil {
			fmt.Fprintln(os.Stderr)
			os.Remove(tmp + ".etag")
			return path, os.Rename(tmp, path)
		}
		if !retry {
			return "", err
		}
	}
	return "", fmt.Errorf("downloading %s: %w (after %d attempts)", name, err, fetchAttempts)
}

// fetchOnce makes one attempt at finishing tmp, reporting whether the
// failure is the kind another attempt could get past. A partial file is
// left where it is either way: it is what the next attempt resumes from.
func fetchOnce(base, dir, name, tmp string) (retry bool, err error) {
	req, err := http.NewRequest(http.MethodGet, base+name, nil)
	if err != nil {
		return false, err
	}
	if tok := hfToken(); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	var off int64
	tag, _ := os.ReadFile(tmp + ".etag")
	if fi, err := os.Stat(tmp); err == nil && fi.Size() > 0 && len(tag) > 0 {
		off = fi.Size()
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", off))
		req.Header.Set("If-Range", string(tag))
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return true, err
	}
	defer resp.Body.Close()

	switch resp.StatusCode {
	case http.StatusPartialContent:
		// The server kept our place; anything else means starting over.
	case http.StatusOK:
		off = 0
	case http.StatusRequestedRangeNotSatisfiable:
		// The partial is at least as long as the file: it is not a prefix
		// of anything the server will send, so drop it and try again.
		os.Remove(tmp)
		os.Remove(tmp + ".etag")
		return true, fmt.Errorf("downloading %s: %s", name, resp.Status)
	case http.StatusUnauthorized, http.StatusForbidden:
		// Gated repositories -- Gemma and Llama among them -- answer this
		// until the licence is accepted and a token is sent.
		return false, fmt.Errorf("downloading %s: %s%s", name, resp.Status, tokenHint())
	default:
		// 5xx and 429 may pass; a 404 will not.
		retry = resp.StatusCode >= 500 || resp.StatusCode == http.StatusTooManyRequests
		return retry, fmt.Errorf("downloading %s: %s", name, resp.Status)
	}

	flags := os.O_CREATE | os.O_WRONLY
	if off > 0 {
		flags |= os.O_APPEND
	} else {
		flags |= os.O_TRUNC
		if etag := resp.Header.Get("ETag"); etag != "" {
			os.WriteFile(tmp+".etag", []byte(etag), 0o644)
		} else {
			os.Remove(tmp + ".etag")
		}
	}
	f, err := os.OpenFile(tmp, flags, 0o644)
	if err != nil {
		return false, err
	}
	total := resp.ContentLength
	if total >= 0 {
		total += off
	}
	_, err = io.Copy(f, &progressReader{r: resp.Body, name: name, total: total, done: off})
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		// Whatever landed stays: the next attempt picks up from there.
		return true, err
	}
	return false, nil
}

// FetchGGUF downloads one GGUF file from a Hugging Face repo — a
// reference of the form org/repo/file.gguf, or org/repo/dir/file.gguf
// for one kept in a folder of the repo — into the cache root and returns
// the local path. The file keeps its own name and lands beside the other
// cached ggufs, so "tensai models" lists it and a later bare file name
// finds it. A split checkpoint (file-00001-of-00003.gguf) brings its
// other shards along, since it opens only with all of them beside it. An
// already-downloaded file returns immediately, and a partial one resumes.
func FetchGGUF(ref string) (string, error) {
	return fetchGGUF("https://huggingface.co/", CacheRoot(), ref)
}

func fetchGGUF(endpoint, dir, ref string) (string, error) {
	parts := strings.Split(ref, "/")
	name := parts[len(parts)-1]
	if len(parts) < 3 || !strings.HasSuffix(name, ".gguf") || name == ".gguf" || strings.Contains(ref, `\`) {
		return "", fmt.Errorf("gguf reference %q is not org/repo/file.gguf", ref)
	}
	for _, p := range parts {
		if p == "" || p == "." || p == ".." {
			return "", fmt.Errorf("gguf reference %q is not org/repo/file.gguf", ref)
		}
	}
	// Where the file sits: the repo, and the folder in it if any. The
	// origin record keeps both, so the listing prints a reference that
	// fetches the same file again.
	from := strings.Join(parts[:len(parts)-1], "/")
	repo := parts[0] + "/" + parts[1]
	base := endpoint + repo + "/resolve/main/"
	if len(parts) > 3 {
		base += strings.Join(parts[2:len(parts)-1], "/") + "/"
	}
	names := []string{name}
	if m := ggufShard.FindStringSubmatch(name); m != nil {
		n, _ := strconv.Atoi(m[3])
		names = names[:0]
		for i := 1; i <= n; i++ {
			names = append(names, fmt.Sprintf("%s-%05d-of-%s.gguf", m[1], i, m[3]))
		}
	}
	var path string
	for _, nm := range names {
		p, err := fetch(base, dir, nm)
		if err != nil {
			return "", err
		}
		recordGGUFOrigin(p, from)
		if nm == name {
			path = p
		}
	}
	return path, nil
}

// ggufShard matches llama.cpp's shard naming, prefix-00001-of-00003.gguf.
var ggufShard = regexp.MustCompile(`^(.+)-(\d{5})-of-(\d{5})\.gguf$`)

// recordGGUFOrigin is recordOrigin for a single cached gguf file, which
// has no directory of its own: where in which repo it came from lands in
// a sidecar next to it.
func recordGGUFOrigin(path, from string) {
	if path == "" || !strings.Contains(from, "/") {
		return
	}
	p := path + originSidecar
	if b, err := os.ReadFile(p); err == nil && string(b) == from {
		return
	}
	os.WriteFile(p, []byte(from), 0o644)
}

// originSidecar suffixes a cached gguf's origin marker.
const originSidecar = ".tensai-origin"

// GGUFOrigin returns where a cached gguf was downloaded from -- org/repo,
// or org/repo/dir for a file in a folder of the repo -- or "" when no
// valid record exists. That and the file name -- org/repo/file.gguf, as
// the listing prints it -- download the same file on another machine.
func GGUFOrigin(path string) string {
	b, err := os.ReadFile(path + originSidecar)
	if err != nil {
		return ""
	}
	from := strings.TrimSpace(string(b))
	parts := strings.Split(from, "/")
	if len(parts) < 2 || strings.ContainsAny(from, `\`) {
		return ""
	}
	for _, p := range parts {
		if p == "" || p == "." || p == ".." {
			return ""
		}
	}
	return from
}

// progressReader reports download progress on stderr, at most twice a
// second so slow terminals don't throttle the transfer.
type progressReader struct {
	r     io.Reader
	name  string
	total int64
	done  int64
	last  time.Time
}

func (p *progressReader) Read(b []byte) (int, error) {
	n, err := p.r.Read(b)
	p.done += int64(n)
	if now := time.Now(); now.Sub(p.last) > 500*time.Millisecond || err != nil {
		p.last = now
		if p.total > 0 {
			fmt.Fprintf(os.Stderr, "\rdownloading %s... %d%% (%d/%d MB)",
				p.name, p.done*100/p.total, p.done>>20, p.total>>20)
		} else {
			fmt.Fprintf(os.Stderr, "\rdownloading %s... %d MB", p.name, p.done>>20)
		}
	}
	return n, err
}

// fetchWeights returns the checkpoint path: a plain model.safetensors, or
// for sharded models the index file after downloading every shard.
// weightBytes is the size of a checkpoint's weight files: the one file,
// or every shard an index names.
func weightBytes(weights string) int64 {
	if !strings.HasSuffix(weights, ".index.json") {
		st, err := os.Stat(weights)
		if err != nil {
			return 0
		}
		return st.Size()
	}
	raw, err := os.ReadFile(weights)
	if err != nil {
		return 0
	}
	var parsed struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if json.Unmarshal(raw, &parsed) != nil {
		return 0
	}
	seen := map[string]bool{}
	var total int64
	for _, shard := range parsed.WeightMap {
		if seen[shard] {
			continue
		}
		seen[shard] = true
		if st, err := os.Stat(filepath.Join(filepath.Dir(weights), shard)); err == nil {
			total += st.Size()
		}
	}
	return total
}

// FetchWeights downloads a repo's weights into dir unless they are
// already there, and returns what to load them from: model.safetensors,
// or the index of its shards. tensai audio reads its encoder out of the
// same files before the language model loads.
func FetchWeights(repo, dir string) (string, error) {
	return fetchWeights("https://huggingface.co/"+repo+"/resolve/main/", dir)
}

func fetchWeights(base, dir string) (string, error) {
	if p := filepath.Join(dir, "model.safetensors"); exists(p) {
		return p, nil
	}
	idx := filepath.Join(dir, "model.safetensors.index.json")
	if !exists(idx) {
		// Try the single file first; fall back to the sharded index.
		if p, err := fetch(base, dir, "model.safetensors"); err == nil {
			return p, nil
		}
		if _, err := fetch(base, dir, "model.safetensors.index.json"); err != nil {
			return "", err
		}
	}
	raw, err := os.ReadFile(idx)
	if err != nil {
		return "", err
	}
	var parsed struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", err
	}
	shards := map[string]bool{}
	for _, s := range parsed.WeightMap {
		shards[s] = true
	}
	names := make([]string, 0, len(shards))
	for s := range shards {
		names = append(names, s)
	}
	sort.Strings(names)
	for _, s := range names {
		if _, err := fetch(base, dir, s); err != nil {
			return "", err
		}
	}
	return idx, nil
}

func exists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

type sampleCandidate struct {
	id int
	p  float64
}

type sampleScratch struct {
	ps      []float64
	buckets []uint16
	cands   []sampleCandidate
}

var sampleScratchPool sync.Pool

// sample picks the next token: greedy at temp <= 0, otherwise
// temperature softmax restricted to the nucleus — the smallest
// probability-sorted prefix whose mass reaches topP — so the long
// low-probability tail (where repetition loops and derailments live)
// never gets a lottery ticket. topP >= 1 keeps the whole distribution.
//
// Sorting all 150k vocabulary entries per token would dominate sampling,
// so the nucleus is found through a histogram over probability exponents:
// only the tokens above the crossing bucket — usually a few hundred —
// ever get sorted, and the result is exactly the sorted-prefix nucleus.
func sample(logits []float32, temp, topP float64, rng *rand.Rand) int {
	if temp <= 0 {
		best := 0
		for i, v := range logits {
			if v > logits[best] {
				best = i
			}
		}
		return best
	}
	scratch, _ := sampleScratchPool.Get().(*sampleScratch)
	if scratch == nil {
		scratch = &sampleScratch{}
	}
	if cap(scratch.ps) < len(logits) {
		scratch.ps = make([]float64, len(logits))
	}
	ps := scratch.ps[:len(logits)]
	if cap(scratch.buckets) < len(logits) {
		scratch.buckets = make([]uint16, len(logits))
	}
	buckets := scratch.buckets[:len(logits)]
	cands := scratch.cands[:0]
	defer func() {
		scratch.cands = cands[:0]
		sampleScratchPool.Put(scratch)
	}()
	maxl := logits[0]
	for _, v := range logits {
		if v > maxl {
			maxl = v
		}
	}
	// Bucket the probability mass by exponent (p in (0, 1], so Ilogb is
	// 0, -1, -2, ...); the crossing search below finds the bucket where
	// the running mass reaches the nucleus target.
	const nb = 1100
	bucket := func(p float64) int {
		b := -math.Ilogb(p)
		if b < 0 {
			b = 0
		} else if b >= nb {
			b = nb - 1
		}
		return b
	}
	// Exp over the vocabulary dominates sampling, so it fans out across
	// CPUs — each element (and its bucket) is independent — while the
	// mass accumulation stays a serial in-order pass, keeping the result
	// bit-identical to the fused serial loop.
	needBuckets := topP < 1
	expRange := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			p := math.Exp(float64(logits[i]-maxl) / temp)
			ps[i] = p
			if needBuckets && p > 0 {
				buckets[i] = uint16(bucket(p))
			}
		}
	}
	if workers := min(runtime.NumCPU(), len(logits)/4096); workers > 1 {
		var wg sync.WaitGroup
		chunk := (len(logits) + workers - 1) / workers
		for lo := chunk; lo < len(logits); lo += chunk {
			hi := min(lo+chunk, len(logits))
			wg.Add(1)
			go func(lo, hi int) {
				defer wg.Done()
				expRange(lo, hi)
			}(lo, hi)
		}
		expRange(0, chunk)
		wg.Wait()
	} else {
		expRange(0, len(logits))
	}
	var sum float64
	for _, p := range ps {
		sum += p
	}

	if topP >= 1 {
		// The full distribution needs no order at all — one CDF walk.
		r := rng.Float64() * sum
		for i, p := range ps {
			r -= p
			if r <= 0 {
				return i
			}
		}
		return len(ps) - 1
	}

	// Sum the mass per precomputed bucket and find the bucket where the
	// running mass crosses the nucleus target: every nucleus member has
	// p in a bucket at or above the crossing.
	var bsum [nb]float64
	for i, p := range ps {
		if p > 0 {
			bsum[buckets[i]] += p
		}
	}
	target := topP * sum
	var mass float64
	cut := nb - 1
	for b := 0; b < nb; b++ {
		mass += bsum[b]
		if mass >= target {
			cut = b
			break
		}
	}
	for i, p := range ps {
		if p > 0 && int(buckets[i]) <= cut {
			cands = append(cands, sampleCandidate{i, p})
		}
	}
	sort.Slice(cands, func(a, b int) bool { return cands[a].p > cands[b].p })
	mass = 0
	n := len(cands)
	for i, c := range cands {
		mass += c.p
		if mass >= target {
			n = i + 1
			break
		}
	}
	cands = cands[:n]
	r := rng.Float64() * mass
	for _, c := range cands {
		r -= c.p
		if r <= 0 {
			return c.id
		}
	}
	return cands[0].id
}

// originFile names the repo a cached model was downloaded from. A
// download from before the cache kept the organization in the path sits
// under the repo's last element alone, and this is the only record of
// where it came from: how the listing names it, and how DefaultDataDir
// knows it is still that repo's.
const originFile = ".tensai-origin"

// recordOrigin remembers where a download came from, so a listing can
// name something the user can act on somewhere else. Failing to write it
// costs the listing an organization, not the model, so the error is not
// worth failing a load over.
func recordOrigin(dir, repo string) {
	if dir == "" || !strings.Contains(repo, "/") {
		return
	}
	p := filepath.Join(dir, originFile)
	if b, err := os.ReadFile(p); err == nil && string(b) == repo {
		return
	}
	os.WriteFile(p, []byte(repo), 0o644)
}

// RecordOrigin notes that dir was downloaded from repo, so the listing
// can name it by the repo. Commands that fetch a checkpoint of their own
// (tensai image) call it the way the loader does for its downloads.
func RecordOrigin(dir, repo string) { recordOrigin(dir, repo) }

// Origin returns the repo a cached model was downloaded from, or "" for
// one that predates the record or was never downloaded at all.
func Origin(dir string) string {
	b, err := os.ReadFile(filepath.Join(dir, originFile))
	if err != nil {
		return ""
	}
	repo := strings.TrimSpace(string(b))
	// Only a plain org/name is worth handing back: it is going to be
	// printed and then typed at -model.
	if !ValidRepo(repo) || strings.Contains(repo, "..") {
		return ""
	}
	return repo
}

// chatTemplate returns the model's own Jinja chat template, or "" when
// the checkpoint does not ship one. Older checkpoints keep it in
// tokenizer_config.json; newer ones moved it to a file of its own and
// leave the JSON field empty. Neither file is needed to run the model,
// so a miss costs nothing but the answer -- and for a model the caller
// named on disk the files are read where they are, never downloaded,
// since the repo in hand is not the one they came from.
// loadTokenizer reads the checkpoint's tokenizer: tokenizer.json, or
// for PLaMo the tokenizer.jsonl its own tokenizer class reads, with the
// tokenizer_config.json beside it that sets its boundary thresholds.
func loadTokenizer(base, dir, cfgPath string, local bool) (*tokenizer.Tokenizer, error) {
	var peek struct {
		ModelType string `json:"model_type"`
	}
	if raw, err := os.ReadFile(cfgPath); err == nil {
		json.Unmarshal(raw, &peek)
	}
	if peek.ModelType != "plamo3" {
		path, err := fetch(base, dir, "tokenizer.json")
		if err != nil {
			return nil, err
		}
		return tokenizer.Load(path)
	}
	path, err := fetch(base, dir, "tokenizer.jsonl")
	if err != nil {
		return nil, err
	}
	if !local {
		// Optional: without it the thresholds are off, which only
		// changes how long runs of one character split.
		fetch(base, dir, "tokenizer_config.json")
	}
	return tokenizer.LoadPlamo(path)
}

func chatTemplate(base, dir string, local bool) string {
	get := func(name string) (string, bool) {
		if local {
			p := filepath.Join(dir, name)
			if _, err := os.Stat(p); err != nil {
				return "", false
			}
			raw, err := os.ReadFile(p)
			return string(raw), err == nil
		}
		p, err := fetch(base, dir, name)
		if err != nil {
			return "", false
		}
		raw, err := os.ReadFile(p)
		return string(raw), err == nil
	}
	if raw, ok := get("tokenizer_config.json"); ok {
		var cfg struct {
			ChatTemplate string `json:"chat_template"`
		}
		if json.Unmarshal([]byte(raw), &cfg) == nil && cfg.ChatTemplate != "" {
			return cfg.ChatTemplate
		}
	}
	if raw, ok := get("chat_template.jinja"); ok {
		return raw
	}
	return ""
}

// templateTakesTools reports whether a chat template branches on the
// tool definitions it may be handed. A template prepared for calling has
// to name that variable to render the signatures at all, so its absence
// is the checkpoint saying it was never prepared for this. The match is
// on the Jinja idioms that read the variable rather than the bare word,
// which also appears in templates that only mention tools in prose.
func templateTakesTools(tpl string) bool {
	flat := strings.ToLower(strings.Join(strings.Fields(tpl), " "))
	for _, idiom := range []string{
		"if tools",         // Qwen, Hermes, Mistral
		"if tools is",      // Llama 3.1 ("is not none")
		"in tools",         // "for tool in tools"
		"tools is defined", // Gemma-style guards
		"tools %}",         // bare interpolation of the list
		"tools|",           // filtered, e.g. "tools|tojson"
		"tools |",
	} {
		if strings.Contains(flat, idiom) {
			return true
		}
	}
	return false
}

// tmpl is the chat template family a model speaks: ChatML for the Qwen
// and SmolLM lines, Gemma's turn markers for gemma3 (which has no system
// role — the system prompt folds into the first user turn).
type tmpl struct {
	bos                 string
	sysOpen, sysClose   string
	userOpen, userClose string
	asstOpen, asstClose string
	// asstPrefill is what the template writes into an assistant turn
	// before the model speaks -- the empty think block a Qwen3 opens
	// with when thinking is off. It belongs to the turn being generated,
	// not to every turn in the history.
	asstPrefill string
	foldSystem  bool
	// bareTurns says nothing separates a finished answer from the next
	// turn; the rest put a newline after the end marker, as ChatML does.
	bareTurns bool
	// pickLang closes a user turn with a target language chosen from its
	// text (plamo3): English for text with kana in it, Japanese for
	// anything else, which is the pair the model is for.
	pickLang bool
	stops    []string
	// toolCalls names the function-calling convention the family was
	// trained on, empty when it has none. "hermes" is the one the ChatML
	// families speak: tool signatures inside a <tools> block appended to
	// the system turn, calls emitted as <tool_call> JSON, and results fed
	// back as <tool_response> inside a user turn.
	toolCalls string
	// reasonOpen and reasonClose bracket the block a thinking model fills
	// before it answers, empty for families that do not think out loud.
	// What is between them is the model reasoning, not its reply, and the
	// API keeps the two apart.
	reasonOpen, reasonClose string
	// answerOpen heads the answer when the model writes it without a
	// reasoning block in front (harmony's final channel); it is dropped
	// like the markers around the reasoning.
	answerOpen string
}

// or is the first non-empty of two strings, for naming a setting that
// may not be set.
func or(s, alt string) string {
	if s == "" {
		return alt
	}
	return s
}

// clip shortens a string for a log line, counting bytes and saying how
// much it dropped rather than leaving a silent truncation.
func clip(s string, n int) string {
	if len(s) <= n {
		return strconv.Quote(s)
	}
	return fmt.Sprintf("%s... (%d bytes total)", strconv.Quote(s[:n]), len(s))
}

// systemTurn renders the system turn, or nothing at all: a family that
// folds the system prompt into the first user turn has no turn to write,
// and an empty prompt means the caller asked for none, which is not the
// same as a turn with nothing in it.
func (e *Engine) systemTurn() string {
	if e.tm.foldSystem || e.system == "" {
		return ""
	}
	return e.tm.sysOpen + e.system + e.tm.sysClose
}

// harmonySystem is the harmony system block: identity, knowledge
// cutoff, reasoning effort, and the channel contract the model was
// trained on. gpt-oss gets the block tensai has always sent it; a model
// whose template names an identity of its own gets that identity, its
// cutoff, and the current date its template writes.
func harmonySystem(tpl string, now time.Time) string {
	const tail = "Reasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message."
	identity := templateDefault(tpl, "model_identity")
	if identity == "" || strings.Contains(identity, "OpenAI") {
		return "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\n" + tail
	}
	block := identity + "\n"
	if cutoff := templateDefault(tpl, "knowledge_cutoff"); cutoff != "" {
		block += "Knowledge cutoff: " + cutoff + "\n"
	}
	if strings.Contains(tpl, "conversation_start_date") {
		block += "Current date: " + now.Format("2006-01-02") + "\n"
	}
	return block + "\n" + tail
}

// templateDefault reads the default a Jinja chat template assigns a
// variable it lets the caller override: {%- set name = "value" %}.
func templateDefault(tpl, name string) string {
	m := regexp.MustCompile(`set ` + name + ` = "([^"]*)"`).FindStringSubmatch(tpl)
	if m == nil {
		return ""
	}
	return m[1]
}

// llmjp3System is the instruction preamble LLM-jp-3's template opens
// with.
const llmjp3System = "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。"

// split separates a turn's reasoning from its answer, dropping the
// markers around both.
func (tm tmpl) split(s string) (reason, rest string) {
	if tm.toolCalls == "muse" {
		return splitMuseTurn(s)
	}
	rest = s
	if tm.reasonOpen != "" {
		reason, rest = splitReasoning(s, tm.reasonOpen, tm.reasonClose)
	}
	if tm.answerOpen != "" {
		rest = strings.TrimSpace(strings.TrimPrefix(rest, tm.answerOpen))
	}
	return reason, rest
}

// closeUser is what follows a user message's text.
func (tm tmpl) closeUser(text string) string {
	if !tm.pickLang {
		return tm.userClose
	}
	lang := "ja"
	for _, r := range text {
		if unicode.In(r, unicode.Hiragana, unicode.Katakana) {
			lang = "en"
			break
		}
	}
	return "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + lang + "<|plamo:msg|>"
}

func templateFor(modelType string, think bool) tmpl {
	if modelType == "llm-jp-3" {
		// "### 指示:" and "### 応答:" are plain text; a finished answer
		// ends with the end-of-sequence token.
		return tmpl{
			bos:      "<s>",
			userOpen: "\n\n### 指示:\n", asstOpen: "\n\n### 応答:\n", asstClose: "</s>",
			stops: []string{"</s>"}, bareTurns: true,
		}
	}
	if modelType == "muse-glimmer" || modelType == "muse_glimmer" {
		// Muse Spark Open format: <|begin_of_text|>, <|start|>role<|message|>
		// ...<|eot|> blocks with no separator between turns. Assistant turns
		// route private reasoning to=self followed by <|eom|> and the reply
		// to=user followed by <|eot|>; tool calls use ATEM XML blocks.
		return tmpl{
			bos:     "<|begin_of_text|>",
			sysOpen: "<|start|>system<|message|>", sysClose: "<|eot|>",
			userOpen: "<|start|>user<|message|>", userClose: "<|eot|>",
			asstOpen: "<|start|>assistant", asstClose: "<|eot|>",
			bareTurns:   true,
			stops:       []string{"<|eot|>", "<|end_of_text|>"},
			toolCalls:   "muse",
			reasonOpen:  " to=self<|message|>",
			reasonClose: "<|eom|><|start|>assistant to=user<|message|>",
			answerOpen:  " to=user<|message|>",
		}
	}
	if modelType == "gpt-oss" {
		// The harmony format: role blocks between <|start|> and <|end|>,
		// the assistant answering in channels (analysis for reasoning,
		// final for the reply) and finishing with <|return|>.
		// The analysis channel is the reasoning, kept apart from the
		// answer like a <think> block; its closing marker runs on
		// through the final channel's header to the answer itself.
		return tmpl{
			sysOpen: "<|start|>system<|message|>", sysClose: "<|end|>",
			userOpen: "<|start|>user<|message|>", userClose: "<|end|>",
			asstOpen: "<|start|>assistant", asstClose: "<|return|>",
			stops:       []string{"<|return|>"},
			reasonOpen:  "<|channel|>analysis<|message|>",
			reasonClose: "<|end|><|start|>assistant<|channel|>final<|message|>",
			answerOpen:  "<|channel|>final<|message|>",
		}
	}
	if modelType == "mistral" {
		// Mistral instruct: user turns bracketed by [INST], no system
		// role (it folds into the first user turn), </s> closing each
		// assistant reply.
		return tmpl{
			bos:      "<s>",
			userOpen: "[INST] ", userClose: " [/INST]",
			asstClose:  "</s>",
			foldSystem: true,
			stops:      []string{"</s>"},
		}
	}
	if modelType == "deepseek" {
		// DeepSeek R1 distills: the system prompt (rarely used — DeepSeek
		// recommends none) sits bare after BOS, user turns have no closing
		// marker, and the model opens its answer with a <think> block on
		// its own.
		return tmpl{
			bos:      "<｜begin▁of▁sentence｜>",
			userOpen: "<｜User｜>",
			asstOpen: "<｜Assistant｜>", asstClose: "<｜end▁of▁sentence｜>",
			stops:       []string{"<｜end▁of▁sentence｜>"},
			reasonOpen:  "<think>",
			reasonClose: "</think>",
		}
	}
	if modelType == "k2-horizon" || modelType == "k2_horizon" {
		// K2-Horizon speaks ChatML with an ifm| prefix on the turn
		// markers and nothing between turns. Its template opens every
		// answer with a thinking block: <ifm|think> for the model to fill
		// when thinking is wanted, an empty one when it is not, exactly
		// the way Qwen3 is switched. The tags are plain text, not tokens.
		t := tmpl{
			bos:     "<|ifm|begin_of_text|>",
			sysOpen: "<|ifm|im_start|>system\n", sysClose: "<|ifm|im_end|>",
			userOpen: "<|ifm|im_start|>user\n", userClose: "<|ifm|im_end|>",
			asstOpen: "<|ifm|im_start|>assistant\n", asstClose: "<|ifm|im_end|>",
			stops: []string{"<|ifm|im_end|>", "<|ifm|endoftext|>"},
		}
		if think {
			// The open tag comes from the prompt, newline included, so
			// the turn starts inside the block; the marker carries the
			// newline so a prompt ending in it reads as opened.
			t.reasonOpen, t.reasonClose = "<ifm|think>\n", "</ifm|think>"
			t.asstPrefill = t.reasonOpen
		} else {
			t.asstPrefill = "<ifm|think>\n</ifm|think>\n"
		}
		return t
	}
	if modelType == "phi3" {
		// Phi-3's template has no system role either; its official
		// guidance folds the system prompt into the first user turn.
		return tmpl{
			bos:      "<s>",
			userOpen: "<|user|>\n", userClose: "<|end|>\n",
			asstOpen: "<|assistant|>\n", asstClose: "<|end|>\n",
			foldSystem: true,
			stops:      []string{"<|end|>", "<|endoftext|>"},
		}
	}
	if modelType == "gemma4" {
		// Gemma 4 replaced Gemma 3's turn markers: every turn opens with
		// <|turn>role and closes with <turn|>, and thinking is asked for
		// by a token at the top of the system turn, coming back in a
		// channel of its own rather than inline.
		t := tmpl{
			bos:     "<bos>",
			sysOpen: "<|turn>system\n", sysClose: "<turn|>\n",
			userOpen: "<|turn>user\n", userClose: "<turn|>\n",
			asstOpen: "<|turn>model\n", asstClose: "<turn|>\n",
			// The turn marker ends a reply; <eos> ends one that ran out
			// of anything to say, which is what a bare tool call is.
			stops:     []string{"<turn|>", "<eos>"},
			toolCalls: "gemma4",
			// The channel is the model's to open: it writes one whether
			// or not thinking was asked for, so what is inside is always
			// reasoning and never the answer. -think only asks for it.
			reasonOpen: "<|channel>thought\n", reasonClose: "<channel|>",
		}
		if think {
			t.sysOpen += "<|think|>\n"
		}
		return t
	}
	if modelType == "plamo3" {
		// PLaMo 3 Translate takes no conversation: a prompt is a PFML3
		// translation record, each user message an input element and
		// each answer the output after it. The record's header rides on
		// the BOS, and the <|plamo:tag|> that ends an output both stops
		// the decode and opens the next input, so a chat -- or a
		// /v1/chat/completions history -- is the translation history
		// the model was trained on. With no target language given the
		// model picks one; -raw takes a hand-built record with lang,
		// form, context, and glossary elements instead.
		return tmpl{
			bos:        "<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>",
			userOpen:   "input<|plamo:msg|>",
			userClose:  "<|plamo:tag|>output<|plamo:msg|>",
			asstClose:  "<|plamo:tag|>",
			foldSystem: true,
			bareTurns:  true,
			pickLang:   true,
			stops:      []string{"<|plamo:tag|>", "<|plamo:bos|>"},
		}
	}
	if modelType == "gemma3" {
		return tmpl{
			bos:      "<bos>",
			userOpen: "<start_of_turn>user\n", userClose: "<end_of_turn>\n",
			asstOpen: "<start_of_turn>model\n", asstClose: "<end_of_turn>\n",
			foldSystem: true,
			stops:      []string{"<end_of_turn>"},
		}
	}
	t := tmpl{
		sysOpen: "<|im_start|>system\n", sysClose: "<|im_end|>\n",
		userOpen: "<|im_start|>user\n", userClose: "<|im_end|>\n",
		asstOpen: "<|im_start|>assistant\n", asstClose: "<|im_end|>\n",
		stops:     []string{"<|im_end|>", "<|endoftext|>"},
		toolCalls: "hermes",
	}
	// Qwen3 and SmolLM3 disable their thinking mode by opening the
	// assistant turn with an empty think block; -think leaves it open.
	if modelType == "qwen3" || modelType == "qwen3_5" || modelType == "smollm3" {
		if think {
			t.reasonOpen, t.reasonClose = "<think>", "</think>"
		} else {
			t.asstPrefill = "<think>\n\n</think>\n\n"
		}
	}
	// Qwen4 opens every prompt with a system turn of its own naming the
	// reasoning effort, and closes an empty think block with no newlines.
	if modelType == "qwen4exp" {
		t.toolCalls = "qwen3xml"
		effort := "off"
		if think {
			// The prompt opens the block, so the turn starts inside it
			// and the engine reads the reasoning as reasoning.
			effort = "high"
			t.reasonOpen, t.reasonClose = "<think>", "</think>"
			t.asstPrefill = t.reasonOpen
		} else {
			t.asstPrefill = "<think></think>"
		}
		t.bos = "<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n"
		return t
	}
	// Qwen3.5 left the Hermes convention its predecessors speak: its
	// tools block is a system turn of its own, and a call is nested XML
	// rather than JSON.
	if modelType == "qwen3_5" {
		t.toolCalls = "qwen3xml"
	}
	return t
}
