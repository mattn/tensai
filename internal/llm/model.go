package llm

// Qwen2-, Qwen3-, and Llama-family inference: pre-norm transformer
// blocks with RMSNorm, rotary position embeddings, grouped-query
// attention, and a SwiGLU MLP, decoded one token at a time with a KV
// cache. The architectures share this block: Llama drops the attention
// biases, and Qwen3 drops them too while adding per-head QK-norm and an
// explicit head_dim (so the query dimension need not equal the hidden
// size). Dimensions come from config.json and any such checkpoint whose
// tokenizer.json is byte-level BPE works; every matvec runs on tensai's
// Dot kernel or, with -q8, the int8 kernel.

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"runtime"
	"runtime/debug"
	"strings"
	"sync"

	tensai "github.com/mattn/tensai"
	"github.com/mattn/tensai/encoding/safetensors"
	"github.com/mattn/tensai/internal/kernels"
	"github.com/mattn/tensai/internal/workpool"
	"github.com/mattn/tensai/quant"
)

type config struct {
	HiddenSize   int     `json:"hidden_size"`
	HeadDim      int     `json:"head_dim"`
	NoRopeLayers []int   `json:"no_rope_layers"` // smollm3: 1 = RoPE, 0 = NoPE
	SlidingWin   int     `json:"sliding_window"` // gemma3: local-attention span
	Intermediate int     `json:"intermediate_size"`
	Layers       int     `json:"num_hidden_layers"`
	Heads        int     `json:"num_attention_heads"`
	KVHeads      int     `json:"num_key_value_heads"`
	RMSEps       float64 `json:"rms_norm_eps"`
	// NormGroups splits a hidden-state row into this many equal groups,
	// each normalized by its own RMS (K2-Horizon); 0 or 1 is the usual
	// single group. The weights stay one per element either way.
	NormGroups   int     `json:"layernorm_num_groups"`
	RopeTheta    float64 `json:"rope_theta"`
	MaxPos       int     `json:"max_position_embeddings"`
	Vocab        int     `json:"vocab_size"`
	TieEmbedding bool    `json:"tie_word_embeddings"`
	EOS          int     `json:"eos_token_id"`
	ModelType    string  `json:"model_type"`
	// qwen3_5 (Qwen3.5 and up) interleaves two kinds of layer: most run a
	// gated delta rule over a fixed-size recurrent state, and every
	// FullAttnInterval-th runs ordinary attention over a KV cache.
	// LayerTypes names them one by one, as the checkpoint does.
	LayerTypes       []string `json:"layer_types"`
	FullAttnInterval int      `json:"full_attention_interval"`
	// AttnOutputGate: q_proj is twice as wide as the queries, the second
	// half gating the attention output.
	AttnOutputGate bool `json:"attn_output_gate"`
	// PartialRotary is the fraction of each head's dimensions RoPE turns,
	// 0 meaning all of them.
	PartialRotary float64 `json:"-"`
	// Gated delta-rule dimensions.
	LinearKeyHeads   int `json:"linear_num_key_heads"`
	LinearValueHeads int `json:"linear_num_value_heads"`
	LinearKeyDim     int `json:"linear_key_head_dim"`
	LinearValueDim   int `json:"linear_value_head_dim"`
	LinearConvK      int `json:"linear_conv_kernel_dim"`
	// Prefix is what the checkpoint calls the language model, empty for
	// the families that put it at the top level. qwen3_5 ships a vision
	// tower beside it, so its text weights sit under language_model.
	Prefix string `json:"-"`
	// Outer goes in front of every weight name, for checkpoints that nest
	// a complete language model under one (Qwen2-Audio).
	Outer string `json:"-"`
	// Audio marks a checkpoint with an audio encoder beside the language
	// model (Qwen2-Audio), whose prompts can carry encoded audio.
	Audio bool `json:"-"`
	// ChatStyle overrides the template family when it differs from the
	// architecture — DeepSeek's R1 distills are qwen2/llama blocks that
	// speak DeepSeek's turn markers. Set by the GGUF loader, never JSON.
	ChatStyle string `json:"-"`
	// ChatTemplate is the model's own Jinja template when the checkpoint
	// carries one. It is not rendered -- the turn markers come from the
	// family table -- but it is the only honest answer to whether this
	// checkpoint was prepared for tool calling, which its own template
	// either branches on or does not. Empty when the files hold none.
	ChatTemplate string `json:"-"`
	// MoE dimensions (qwen2moe/qwen3moe/gpt-oss), from GGUF metadata.
	NExpert     int `json:"-"`
	NExpertUsed int `json:"-"`
	MoeFF       int `json:"-"`
	SharedFF    int `json:"-"`
	// YaRN rope scaling (gpt-oss), from GGUF metadata; Factor 0 means
	// plain rope.
	YarnFactor   float64 `json:"-"`
	YarnOrigCtx  int     `json:"-"`
	YarnBetaFast float64 `json:"-"`
	YarnBetaSlow float64 `json:"-"`
	// YarnExact keeps the YaRN ramp's ends where they fall instead of
	// rounding them outward to whole dimensions, as Hugging Face's
	// truncate=false does (plamo3).
	YarnExact bool `json:"-"`
	// plamo3 interleaves sliding-window and full attention: every
	// SWAEvery-th layer is full, the rest see WindowSize positions and
	// turn RoPE at RopeLocalTheta without YaRN.
	WindowSize     int     `json:"window_size"`
	SWAEvery       int     `json:"sliding_window_pattern"`
	RopeLocalTheta float64 `json:"rope_local_theta"`
	// gemma4 varies its geometry layer by layer and the GGUF states it as
	// arrays: FFPerLayer the feed-forward width, SWAPattern which layers
	// slide a window (those use the narrower head and the local rope
	// base). Layers from KVFromStart on project queries only and attend
	// against an earlier layer's cache. PLEDim is the width of one
	// layer's slice of the per-layer embedding table, and LogitCap the
	// tanh the final logits pass through.
	FFPerLayer   []int   `json:"-"`
	KVPerLayer   []int   `json:"-"`
	VFromK       []bool  `json:"-"`
	SWAPattern   []bool  `json:"-"`
	HeadDimSWA   int     `json:"-"`
	RopeThetaSWA float64 `json:"-"`
	KVFromStart  int     `json:"-"`
	PLEDim       int     `json:"-"`
	LogitCap     float64 `json:"final_logit_softcapping"`
	// muse-glimmer scales logits by output_multiplier before tanh
	// softcapping, applies weightless RMSNorm to token embeddings, uses
	// post_norm_eps (1e-8) on its post-attention and post-FFN norms, and
	// scales RMS-normalized queries by qk_scale_factor.
	LogitScale  float64 `json:"output_multiplier"`
	PostNormEps float64 `json:"post_norm_eps"`
	QKScale     float64 `json:"qk_scale_factor"`
	EmbedNorm   bool    `json:"-"`
	// gptOss keeps the Hugging Face spelling of the fields above around
	// for the loader, which needs its per-layer attention spans.
	gptOss gptOssConfig `json:"-"`
}

// qmat abstracts the int8 and int4 twins behind one matvec call, plus the
// batched form prefill uses.
type qmat struct {
	cols int
	f    func(x, out []float32) error
	mm   func(x, out *tensai.Matrix) error
	rot  int                  // the rotation wrapped around f and mm, for the cache
	q8   *quant.QMatrix       // retained for GPU upload
	q4   *quant.Q4Matrix      // likewise, for the int4 twin
	q8g  *quant.Q8GMatrix     // retained for the repack cache
	mx   *quant.MXFP4Matrix   // likewise
	t    *quant.TernaryMatrix // likewise
	iq   *quant.IQMatrix      // i-quant blocks as the gguf stores them
	// iqSrc says where each of iq's parts lives in the gguf, so the
	// repack cache records a reference instead of a second copy of the
	// weights; a part with no name was copied (rows reordered) and is
	// cached as bytes.
	iqSrc []iqRef
}

// iqRef locates an IQMatrix part inside the gguf: the tensor and the
// byte offset of the part's first block within it.
type iqRef struct {
	name string
	off  int
}

func qmatQ8(q *quant.QMatrix) *qmat {
	return &qmat{cols: q.Cols, f: q.MatVec, mm: q.MatMul, q8: q}
}

func qmatQ4(q *quant.Q4Matrix) *qmat {
	return &qmat{cols: q.Cols, f: q.MatVec, mm: q.MatMul, q4: q}
}

func qmatQ8G(q *quant.Q8GMatrix) *qmat {
	return &qmat{cols: q.Cols, f: q.MatVec, mm: q.MatMul, q8g: q}
}

func qmatMX(q *quant.MXFP4Matrix) *qmat {
	return &qmat{cols: q.Cols, f: q.MatVec, mm: q.MatMul, mx: q}
}

func qmatT(q *quant.TernaryMatrix) *qmat {
	return &qmat{cols: q.Cols, f: q.MatVec, mm: q.MatMul, t: q}
}

func qmatIQ(q *quant.IQMatrix, src []iqRef) *qmat {
	return &qmat{cols: q.Cols, f: q.MatVec, mm: q.MatMul, iq: q, iqSrc: src}
}

// rows is the input width of the weight.
func (q *qmat) rows() int {
	switch {
	case q.q8 != nil:
		return q.q8.Rows
	case q.q4 != nil:
		return q.q4.Rows
	case q.q8g != nil:
		return q.q8g.Rows
	case q.mx != nil:
		return q.mx.Rows
	case q.t != nil:
		return q.t.Rows
	case q.iq != nil:
		return q.iq.Rows
	}
	return 0
}

func quantizeMat(m *tensai.Matrix, bits int) *qmat {
	switch bits {
	case 8:
		return qmatQ8(quant.Quantize(m))
	case 4:
		q, err := quant.Quantize4(m)
		if err != nil {
			panic(err)
		}
		return qmatQ4(q)
	}
	panic("unsupported quantization width")
}

// qblock holds one layer's weights. The q, k, and v projections fuse
// into one matrix (columns [q | k | v]) and gate/up into another, so a
// decode step streams four weight matrices instead of seven — quantization
// is per column, so the fused results are bit-identical to separate calls.
type qblock struct {
	ln1, ln2     []float32
	qNorm, kNorm []float32 // Qwen3/Gemma per-head QK-norm; nil otherwise
	postAttn     []float32 // Gemma/Muse Glimmer sandwich norms; nil otherwise
	postFFN      []float32
	postNormEps  float64        // eps for postAttn/postFFN; 0 = cfg.RMSEps
	noPE         bool           // smollm3/muse-glimmer: global layers skip RoPE
	headSz       int            // this layer's head width; gemma4 alternates 256 and 512
	ff           int            // this layer's feed-forward width; 0 = cfg.Intermediate
	kvHeads      int            // this layer's kv head count; 0 = cfg.KVHeads
	kvShared     bool           // gemma4: this layer keeps no cache of its own
	kvFrom       int            // the layer whose cache it attends against, when kvShared
	vNorm        bool           // gemma4: RMS-normalize V with no weight of its own
	vFromK       bool           // gemma4: this layer projects no values and attends against its keys
	unitQK       bool           // gemma4: attention logits are not divided by sqrt(head)
	ropeFF       []float32      // gemma4 global layers: per-pair rope frequency divisor
	window       int            // gemma3/muse-glimmer: sliding-attention span; 0 = full
	noYarn       bool           // plamo3 sliding layers: plain RoPE despite the config's YaRN
	ropeTheta    float64        // per-layer rope base; 0 = the config default
	ropeFreq     []float64      // precomputed theta^(-2*i/head_dim)
	geglu        bool           // gemma3: gelu-tanh gate instead of silu
	wQKV, wo     *tensai.Matrix // [in, out] after transposing HF's [out, in]
	bQKV         []float32
	wAttnGate    *tensai.Matrix // muse-glimmer: separate sigmoid gate on attn output
	qAttnGate    *qmat
	wGU, wDown   *tensai.Matrix
	qQKV, qo     *qmat
	qGU, qDown   *qmat
	// MoE: the router picks topK of the experts, whose small FFNs run in
	// place of the dense gate/up/down; qwen2moe adds an always-on shared
	// expert scaled by a sigmoid gate.
	router     *tensai.Matrix // [hidden, nExpert], float — tiny
	routerBias []float32
	experts    []expertFFN
	topK       int
	normTopK   bool      // qwen3moe renormalizes the top-k weights
	softmaxK   bool      // gpt-oss: softmax over the top-k logits, not all
	oaiGLU     bool      // gpt-oss: clamped swiglu with the (up+1) linear term
	sinks      []float32 // gpt-oss: per-head extra softmax logit
	bo         []float32 // attention output bias (gpt-oss)
	sharedGU   *qmat
	sharedDown *qmat
	// gemma4's per-layer embedding: a gelu gate on the block's output
	// picks up this layer's slice of the token's per-layer embedding and
	// projects it back to the hidden width as a second residual, after
	// which the whole block output takes a learned scalar.
	wPleGate, wPleProj *tensai.Matrix
	qPleGate, qPleProj *qmat
	plePost            []float32
	// outScale is the layer's output scalar, as the file stores it: one
	// value, or nothing on a layer that has none.
	outScale   []float32
	sharedGate []float32   // [hidden]; sigmoid(dot) scales the shared expert
	kc, vc     [][]float32 // KV cache, kvHeads*headDim per position
	dstate     *deltaState // recurrent state for a delta layer; nil until first use
	// delta holds a qwen3_5 linear-attention layer, which has no KV cache:
	// it carries a fixed-size recurrent state instead, so its cost per
	// token does not grow with the context. nil on a full-attention layer.
	delta *deltaWeights
}

// expertFFN is one expert's SwiGLU: fused gate|up and down projections,
// with gpt-oss carrying per-expert biases.
type expertFFN struct {
	qGU, qDown       *qmat
	guBias, downBias []float32
}

type qwen struct {
	cfg    config
	headSz int
	// layout names the quantized form the decode kernels run on, for
	// anything that reports a measurement: the same flags reach
	// different layouts, so a number without one cannot be compared.
	layout string
	embed  *tensai.Tensor // [vocab, hidden]
	lmT    *tensai.Matrix // [hidden, vocab]
	qLmT   *qmat
	normW  []float32
	blocks []qblock
	// tap, when set, sees the hidden rows entering each block: a DFlash2
	// draft reads the target there.
	tap func(layer int, x []float32)
	// gemma4's per-layer embeddings: ple reads one token's row of the
	// table, too large to dequantize whole, and pleIn projects the token
	// embedding into the same space to be averaged with it.
	ple     *pleTable
	wPleIn  *tensai.Matrix
	qPleIn  *qmat
	pleNorm []float32
	// dscratch is one token's working set for the delta layers, which all
	// share the same shapes; nil until a delta layer runs.
	dscratch *deltaScratch
	// embedRows stands in for embed when the table is read from the
	// file a row at a time rather than expanded: a ternary table of a
	// quarter million rows would be gigabytes in float32.
	embedRows *embedTable
	// bits is the width the weights were loaded at, which the loader
	// chose itself when asked to.
	bits int
	// soft holds input embeddings made outside the model (Qwen2-Audio's
	// audio), fed at positions whose token id is Vocab plus a row.
	soft *tensai.Matrix
	// x4 holds what a Qwen4 model adds to the blocks (hyper-connections
	// and the n-gram embedding); nil for every other family.
	x4 *qwen4x
}

// embedRow copies token's embedding into dst.
func (m *qwen) embedRow(token int, dst []float32) {
	if r := token - m.cfg.Vocab; r >= 0 && m.soft != nil && r < m.soft.Rows {
		hs := m.cfg.HiddenSize
		copy(dst, m.soft.Data[r*hs:(r+1)*hs])
		return
	}
	if m.embedRows != nil {
		if err := m.embedRows.row(token, dst); err != nil {
			panic(err)
		}
		return
	}
	hs := m.cfg.HiddenSize
	copy(dst, m.embed.Data[token*hs:(token+1)*hs])
}

func loadConfig(path string) (config, error) {
	var c config
	raw, err := os.ReadFile(path)
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, err
	}
	// qwen3_5 nests everything the text model needs under text_config and
	// keeps a vision tower beside it; the fields the loader reads are the
	// same ones, one level down.
	var outer struct {
		Text     json.RawMessage `json:"text_config"`
		RopeArgs struct {
			Theta   float64 `json:"rope_theta"`
			Partial float64 `json:"partial_rotary_factor"`
		} `json:"rope_parameters"`
	}
	if json.Unmarshal(raw, &outer) == nil && len(outer.Text) > 0 {
		modelType, tied := c.ModelType, c.TieEmbedding
		if err := json.Unmarshal(outer.Text, &c); err != nil {
			return c, fmt.Errorf("parsing text_config: %w", err)
		}
		if c.ModelType == "" || strings.HasSuffix(c.ModelType, "_text") {
			c.ModelType = modelType
		}
		c.TieEmbedding = c.TieEmbedding || tied
		c.Prefix = "language_model."
		if modelType == "qwen2_audio" {
			// Qwen2-Audio wraps a whole Qwen2 checkpoint under
			// language_model., names and all, and its text_config lists
			// only what differs from Qwen2Config's defaults.
			c.Prefix, c.Outer, c.Audio = "", "language_model.", true
			c.HiddenSize = cmp.Or(c.HiddenSize, 4096)
			c.Layers = cmp.Or(c.Layers, 32)
			c.Heads = cmp.Or(c.Heads, 32)
			c.KVHeads = cmp.Or(c.KVHeads, c.Heads)
		}
		var inner struct {
			RopeArgs struct {
				Theta   float64 `json:"rope_theta"`
				Partial float64 `json:"partial_rotary_factor"`
			} `json:"rope_parameters"`
		}
		if json.Unmarshal(outer.Text, &inner) == nil {
			outer.RopeArgs = inner.RopeArgs
		}
	}
	if outer.RopeArgs.Theta != 0 {
		c.RopeTheta = outer.RopeArgs.Theta
	}
	c.PartialRotary = outer.RopeArgs.Partial
	switch c.ModelType {
	case "qwen2", "qwen3", "llama", "smollm3":
	case "plamo3":
		if err := applyPlamo3(&c, raw); err != nil {
			return c, err
		}
	case "qwen3_5":
		if len(c.LayerTypes) != c.Layers {
			return c, fmt.Errorf("qwen3_5 config lists %d layer types for %d layers", len(c.LayerTypes), c.Layers)
		}
	case "muse_glimmer":
		if err := applyMuseGlimmer(&c); err != nil {
			return c, err
		}
	case "gpt_oss":
		var hf gptOssConfig
		if err := json.Unmarshal(raw, &hf); err != nil {
			return c, fmt.Errorf("parsing gpt-oss config: %w", err)
		}
		applyGptOss(&c, hf)
		c.gptOss = hf
		// config.json spells it with an underscore and the GGUF metadata
		// with a hyphen; the template family table knows the hyphen, and
		// without this the harmony channels leak into the answer.
		c.ChatStyle = "gpt-oss"
	default:
		return c, fmt.Errorf("unsupported model_type %q (this example speaks qwen2, qwen3, qwen3_5, llama, smollm3, plamo3, gpt_oss, and muse_glimmer)", c.ModelType)
	}
	return c, nil
}

// weightsFile is the part of safetensors.File and safetensors.Shards the
// loader needs.
type weightsFile interface {
	Tensor(string) (*tensai.Tensor, error)
	// Raw reads a packed tensor's bytes without widening them: gpt-oss's
	// experts sit in the file as MXFP4 and only the loader knows how to
	// read them.
	Raw(string) ([]byte, []int, error)
	Close() error
}

// outerNamed reads a language model nested under a prefix as if it
// stood at the top of the file.
type outerNamed struct {
	weightsFile
	prefix string
}

func (w outerNamed) Tensor(name string) (*tensai.Tensor, error) {
	return w.weightsFile.Tensor(w.prefix + name)
}

func (w outerNamed) Raw(name string) ([]byte, []int, error) {
	return w.weightsFile.Raw(w.prefix + name)
}

// loadQwen reads a checkpoint — a single model.safetensors or a sharded
// one via its index.json — quantizing each weight to `bits` (0 keeps
// float32) as it loads, so the full float32 model never has to fit in
// memory at once.
func loadQwen(cfgPath, weightsPath string, bits int) (*qwen, error) {
	defer loadGC()()
	cfg, err := loadConfig(cfgPath)
	if err != nil {
		return nil, err
	}
	var f weightsFile
	if strings.HasSuffix(weightsPath, ".index.json") {
		f, err = safetensors.OpenSharded(weightsPath)
	} else {
		f, err = safetensors.Open(weightsPath)
	}
	if err != nil {
		return nil, err
	}
	if cfg.Outer != "" {
		f = outerNamed{f, cfg.Outer}
	}
	defer f.Close()

	vec := func(name string) []float32 {
		t, err := f.Tensor(name)
		if err != nil {
			panic(err)
		}
		return t.Data
	}
	// normVec reads an RMSNorm weight. qwen3_5 and plamo3 store it
	// Gemma-style as the offset from one; muse-glimmer does the same on
	// its four per-layer norms (*layernorm.weight) while leaving the
	// final norm unshifted.
	normVec := func(name string) []float32 {
		v := vec(name)
		shift := cfg.ModelType == "qwen3_5" || cfg.ModelType == "plamo3" ||
			(cfg.ModelType == "muse-glimmer" && strings.HasSuffix(name, "layernorm.weight"))
		if shift {
			w := make([]float32, len(v))
			for i, x := range v {
				w[i] = 1 + x
			}
			return w
		}
		return v
	}
	normVecOpt := func(name string) []float32 {
		t, err := f.Tensor(name)
		if err != nil {
			return nil
		}
		if cfg.ModelType != "qwen3_5" && cfg.ModelType != "plamo3" {
			return t.Data
		}
		w := make([]float32, len(t.Data))
		for i, x := range t.Data {
			w[i] = 1 + x
		}
		return w
	}
	// vecOpt returns nil for weights the architecture does not have —
	// Llama-family checkpoints carry no attention biases.
	vecOpt := func(name string) []float32 {
		t, err := f.Tensor(name)
		if err != nil {
			return nil
		}
		return t.Data
	}
	// HF Linear weights are [out, in]; transpose once so matvec sees
	// [in, out], then quantize immediately so the float32 copy dies here.
	linq := func(name string) (*tensai.Matrix, *qmat) {
		t, err := f.Tensor(name)
		if err != nil {
			panic(err)
		}
		m, err := t.Matrix()
		if err != nil {
			panic(err)
		}
		w := m.T()
		if bits == 0 {
			return w, nil
		}
		return nil, quantizeMat(w, bits)
	}
	// linqFused transposes and column-concatenates several [out, in]
	// weights into one [in, sum(out)] matrix before quantizing.
	linqFused := func(names ...string) (*tensai.Matrix, *qmat) {
		var parts []*tensai.Matrix
		for _, name := range names {
			t, err := f.Tensor(name)
			if err != nil {
				panic(err)
			}
			m, err := t.Matrix()
			if err != nil {
				panic(err)
			}
			parts = append(parts, m.T())
		}
		w := hcat(parts)
		if bits == 0 {
			return w, nil
		}
		return nil, quantizeMat(w, bits)
	}

	// raw hands back a packed U8 tensor's bytes; gpt-oss's experts are
	// MXFP4 inside the file and expanding them to float32 would cost
	// gigabytes a layer.
	raw := func(name string) ([]byte, []int) {
		data, shape, err := f.Raw(name)
		if err != nil {
			panic(err)
		}
		return data, shape
	}
	// linqRouter keeps the router in float32: it is [hidden, nExpert],
	// far too small to be worth quantizing and too load-bearing to want
	// the error.
	linqRouter := func(name string) *tensai.Matrix {
		t, err := f.Tensor(name)
		if err != nil {
			panic(err)
		}
		mm, err := t.Matrix()
		if err != nil {
			panic(err)
		}
		return mm.T()
	}

	linqF32Fused := func(names ...string) *tensai.Matrix {
		parts := make([]*tensai.Matrix, len(names))
		for i, name := range names {
			t, err := f.Tensor(name)
			if err != nil {
				panic(err)
			}
			mm, err := t.Matrix()
			if err != nil {
				panic(err)
			}
			parts[i] = mm.T()
		}
		rows, cols := parts[0].Rows, 0
		for _, m := range parts {
			cols += m.Cols
		}
		out := tensai.NewMatrix(rows, cols)
		off := 0
		for _, m := range parts {
			for r := 0; r < rows; r++ {
				copy(out.Data[r*cols+off:], m.Data[r*m.Cols:(r+1)*m.Cols])
			}
			off += m.Cols
		}
		return out
	}

	headSz := cfg.HiddenSize / cfg.Heads
	if cfg.HeadDim != 0 {
		headSz = cfg.HeadDim
	}
	m := &qwen{cfg: cfg, headSz: headSz}
	// The embedding table stays in the file and every token reads its own
	// row, as a gguf load does: held as float32 it is vocabulary x hidden
	// x 4 bytes, 3.2GB for LLM-jp-4's 196608 words, of which a step needs
	// one row. A second handle serves the rows, since the load's own
	// closes when the weights are in.
	embedName := "model." + cfg.Prefix + "embed_tokens.weight"
	var rows rowSource
	if strings.HasSuffix(weightsPath, ".index.json") {
		rows, err = safetensors.OpenSharded(weightsPath)
	} else {
		rows, err = safetensors.Open(weightsPath)
	}
	if err != nil {
		return nil, err
	}
	if _, err := rows.TensorRows(cfg.Outer+embedName, 0, 1); err != nil {
		return nil, err
	}
	m.embedRows = newEmbedTable(rows, cfg.Outer+embedName)
	m.normW = normVec("model." + cfg.Prefix + "norm.weight")
	m.blocks = make([]qblock, cfg.Layers)
	// Layers load concurrently: reads are ReadAt against one descriptor
	// and the convert/transpose/quantize chain per tensor is CPU-bound, so
	// this is where an otherwise serial load spends nearly all its time.
	// The worker cap bounds the float32 staging copies alive at once.
	var wg sync.WaitGroup
	sem := make(chan struct{}, min(runtime.NumCPU(), 8))
	stage := layerStage(cfg, m.headSz)
	// The lm head — the largest single tensor — transposes and quantizes
	// alongside the layers (its own column loop is parallel too). One
	// whose staging is more than the gate holds goes first and alone
	// instead: the gate counts it as the whole budget, so beside the
	// layers it took LLM-jp-4's 196608-word head (a float32 copy and its
	// transpose, 6.4GB) on top of everything else, 12.7GB in all.
	lmStage := 3 * 4 * int64(cfg.Vocab) * int64(cfg.HiddenSize)
	alone := lmStage > loadGate.total
	wg.Add(1)
	lmHead := func() {
		defer wg.Done()
		got := loadGate.acquire(lmStage)
		defer loadGate.release(got)
		if cfg.TieEmbedding {
			// The tied head is the table transposed; it is read whole
			// here and dropped once quantized.
			t, err := f.Tensor(embedName)
			if err != nil {
				panic(err)
			}
			em, err := t.Matrix()
			if err != nil {
				panic(err)
			}
			lmT := em.T()
			if bits == 0 {
				m.lmT = lmT
			} else {
				m.qLmT = quantizeMat(lmT, bits)
			}
		} else {
			m.lmT, m.qLmT = linq("lm_head.weight")
		}
	}
	if alone {
		lmHead()
		runtime.GC()
	} else {
		go lmHead()
	}
	for i := range m.blocks {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			got := loadGate.acquire(stage)
			defer loadGate.release(got)
			b := &m.blocks[i]
			if cfg.ModelType == "plamo3" {
				loadPlamo3Block(b, cfg, i, vec, linq)
				return
			}
			p := fmt.Sprintf("model.%slayers.%d.", cfg.Prefix, i)
			if cfg.ModelType == "muse-glimmer" {
				blockShape(b, cfg, i)
				b.ln1 = normVec(p + "input_layernorm.weight")
				b.postAttn = normVec(p + "post_attention_layernorm.weight")
				b.ln2 = normVec(p + "pre_feedforward_layernorm.weight")
				b.postFFN = normVec(p + "post_feedforward_layernorm.weight")
				qScale := float32(cfg.QKScale)
				if qScale == 0 {
					qScale = 1
				}
				b.qNorm = make([]float32, m.headSz)
				b.kNorm = make([]float32, m.headSz)
				for j := range b.qNorm {
					b.qNorm[j] = qScale
					b.kNorm[j] = 1
				}
				b.wQKV, b.qQKV = linqFused(p+"self_attn.q_proj.weight", p+"self_attn.k_proj.weight", p+"self_attn.v_proj.weight")
				b.wAttnGate, b.qAttnGate = linq(p + "self_attn.gate_proj.weight")
				b.wo, b.qo = linq(p + "self_attn.o_proj.weight")
				b.wGU, b.qGU = linqFused(p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight")
				b.wDown, b.qDown = linq(p + "mlp.down_proj.weight")
				return
			}
			b.noPE = i < len(cfg.NoRopeLayers) && cfg.NoRopeLayers[i] == 0
			b.ln1 = normVec(p + "input_layernorm.weight")
			b.ln2 = normVec(p + "post_attention_layernorm.weight")
			b.qNorm = normVecOpt(p + "self_attn.q_norm.weight")
			b.kNorm = normVecOpt(p + "self_attn.k_norm.weight")
			if cfg.linearLayer(i) {
				b.delta = loadDelta(cfg, p, vec, linq, linqRouter, linqFused, linqF32Fused)
				b.wGU, b.qGU = linqFused(p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight")
				b.wDown, b.qDown = linq(p + "mlp.down_proj.weight")
				return
			}
			b.wQKV, b.qQKV = linqFused(p+"self_attn.q_proj.weight", p+"self_attn.k_proj.weight", p+"self_attn.v_proj.weight")
			b.bQKV = catVec(vecOpt(p+"self_attn.q_proj.bias"), vecOpt(p+"self_attn.k_proj.bias"), vecOpt(p+"self_attn.v_proj.bias"))
			b.wo, b.qo = linq(p + "self_attn.o_proj.weight")
			if cfg.ModelType == "gpt_oss" {
				// Sinks absorb the attention mass that the sliding
				// layers would otherwise have given to positions outside
				// their window.
				b.sinks = vecOpt(p + "self_attn.sinks")
				b.bo = vecOpt(p + "self_attn.o_proj.bias")
				if gptOssSlides(cfg.gptOss, i) {
					b.window = cfg.SlidingWin
				}
				loadGptOssExperts(b, cfg, p, bits, raw, vecOpt, linqRouter)
				return
			}
			b.wGU, b.qGU = linqFused(p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight")
			b.wDown, b.qDown = linq(p + "mlp.down_proj.weight")
		}(i)
	}
	wg.Wait()
	m.initRopeFreqs()
	return m, nil
}

func (m *qwen) initRopeFreqs() {
	for i := range m.blocks {
		b := &m.blocks[i]
		// A partial rotary factor rotates only the first rotDim of each
		// head, and the frequencies run over that width rather than the
		// whole head.
		rotDim := m.rotaryDim(b)
		half := rotDim / 2
		if b.noPE || half == 0 {
			continue
		}
		theta := b.ropeTheta
		if theta == 0 {
			theta = m.cfg.RopeTheta
		}
		b.ropeFreq = make([]float64, half)
		for j := range b.ropeFreq {
			f := math.Pow(theta, -2*float64(j)/float64(rotDim))
			// gemma4's global layers rotate only the first eighth of the
			// head: the rest divide by a frequency factor so large that
			// the angle vanishes. Folding the factors in here keeps the
			// rotation itself uniform.
			if len(b.ropeFF) == half {
				f /= float64(b.ropeFF[j])
			}
			b.ropeFreq[j] = f
		}
	}
}

// memGate bounds the float32 staging bytes alive at once during a
// parallel load: workers acquire their estimated footprint and block
// until it fits the budget. A request larger than the whole budget is
// capped, so it still runs — alone. Without this, eight workers each
// staging a 7B-class layer (over a gigabyte of sources, transposes, and
// fused copies apiece, and the untied lm head several times that) can
// exhaust the machine outright.
type memGate struct {
	mu    sync.Mutex
	cond  *sync.Cond
	avail int64
	total int64
}

func newMemGate(budget int64) *memGate {
	g := &memGate{avail: budget, total: budget}
	g.cond = sync.NewCond(&g.mu)
	return g
}

func (g *memGate) acquire(n int64) int64 {
	n = min(n, g.total)
	g.mu.Lock()
	for g.avail < n {
		g.cond.Wait()
	}
	g.avail -= n
	g.mu.Unlock()
	return n
}

func (g *memGate) release(n int64) {
	g.mu.Lock()
	g.avail += n
	g.mu.Unlock()
	g.cond.Broadcast()
}

// loadGate is shared by both loaders; 2GB of in-flight staging keeps a
// 16-core load fast for small models and a 7B load bounded.
var loadGate = newMemGate(2 << 30)

// loadGC collects harder while a load runs and returns what restores
// the setting. The gate bounds the staging copies alive at once, but a
// copy is only given back when the collector runs, and at the default
// GOGC=100 the heap grows to twice what is live -- with a 7B model's
// quantized weights accumulating, that peaked at 14GB of a 16GB machine
// for a model that keeps 7.
func loadGC() func() {
	prev := debug.SetGCPercent(25)
	return func() { debug.SetGCPercent(prev) }
}

// layerStage estimates one layer's peak float32 staging: the largest
// fused matrix (sources, transposes, and the concatenated copy overlap,
// so roughly three times its bytes).
func layerStage(cfg config, headSz int) int64 {
	qkv := int64(cfg.HiddenSize) * int64(cfg.Heads*headSz+2*cfg.KVHeads*headSz)
	gu := int64(cfg.HiddenSize) * int64(2*cfg.Intermediate)
	return 3 * 4 * max(qkv, gu)
}

// hcat concatenates matrices with equal rows along the columns.
func hcat(parts []*tensai.Matrix) *tensai.Matrix {
	rows := parts[0].Rows
	cols := 0
	for _, p := range parts {
		cols += p.Cols
	}
	out := tensai.NewMatrix(rows, cols)
	off := 0
	for _, p := range parts {
		for r := 0; r < rows; r++ {
			copy(out.Data[r*cols+off:], p.Data[r*p.Cols:(r+1)*p.Cols])
		}
		off += p.Cols
	}
	return out
}

// catVec concatenates bias vectors; all-nil stays nil (llama).
func catVec(vs ...[]float32) []float32 {
	var out []float32
	any := false
	for _, v := range vs {
		any = any || v != nil
		out = append(out, v...)
	}
	if !any {
		return nil
	}
	return out
}

// rmsnorm normalizes one hidden-state row with the model's norm shape.
// K2-Horizon divides the row into NormGroups equal parts and takes each
// part's own RMS, with the weight still one per element, so a grouped
// norm is the plain one run once per part over the matching slices.
func (m *qwen) rmsnorm(out, x, w []float32) {
	if g := m.cfg.NormGroups; g > 1 && len(x)%g == 0 {
		n := len(x) / g
		for i := 0; i < g; i++ {
			rmsnormInto(out[i*n:(i+1)*n], x[i*n:(i+1)*n], w[i*n:(i+1)*n], m.cfg.RMSEps)
		}
		return
	}
	rmsnormInto(out, x, w, m.cfg.RMSEps)
}

func rmsnormInto(out, x, w []float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := 1 / math.Sqrt(ss/float64(len(x))+eps)
	if w == nil {
		// gemma4 normalizes V with no weight of its own.
		for i, v := range x {
			out[i] = float32(float64(v) * inv)
		}
		return
	}
	for i, v := range x {
		out[i] = float32(float64(v)*inv) * w[i]
	}
}

// activate applies the gated activation in place: silu(gate)*up, or
// Gemma's tanh-approximated gelu when geglu is set.
func activate(gate, up []float32, geglu bool) {
	if geglu {
		tensai.GeluMul(gate, up)
		return
	}
	tensai.SiluMul(gate, up)
}

// moeFFN runs one token's activation through a block's sparse FFN: the
// router's softmax picks topK experts, each contributes its SwiGLU
// output scaled by its routing weight, and qwen2moe's shared expert
// adds its sigmoid-gated output on top.
// moePick is one routed expert and its mixing weight.
type moePick struct {
	e int
	w float32
}

// route turns one row's router logits into its top-k experts and
// weights; logits are consumed as scratch.
func (b *qblock) route(logits []float32) []moePick {
	picks := make([]moePick, 0, b.topK)
	if b.softmaxK {
		// gpt-oss: pick the top-k logits, softmax over just those.
		for e, w := range logits {
			if len(picks) < b.topK {
				picks = append(picks, moePick{e, w})
				continue
			}
			lo := 0
			for i := 1; i < len(picks); i++ {
				if picks[i].w < picks[lo].w {
					lo = i
				}
			}
			if w > picks[lo].w {
				picks[lo] = moePick{e, w}
			}
		}
		maxL := picks[0].w
		for _, p := range picks[1:] {
			maxL = max(maxL, p.w)
		}
		var sum float64
		for i := range picks {
			picks[i].w = float32(math.Exp(float64(picks[i].w - maxL)))
			sum += float64(picks[i].w)
		}
		for i := range picks {
			picks[i].w = float32(float64(picks[i].w) / sum)
		}
	} else {
		// Qwen MoE: softmax over all experts, then pick from the
		// probabilities.
		maxL := logits[0]
		for _, v := range logits[1:] {
			maxL = max(maxL, v)
		}
		var sum float64
		for i, v := range logits {
			e := math.Exp(float64(v - maxL))
			logits[i] = float32(e)
			sum += e
		}
		inv := float32(1 / sum)
		for i := range logits {
			logits[i] *= inv
		}
		for e, w := range logits {
			if len(picks) < b.topK {
				picks = append(picks, moePick{e, w})
				continue
			}
			lo := 0
			for i := 1; i < len(picks); i++ {
				if picks[i].w < picks[lo].w {
					lo = i
				}
			}
			if w > picks[lo].w {
				picks[lo] = moePick{e, w}
			}
		}
		if b.normTopK {
			var ws float32
			for _, p := range picks {
				ws += p.w
			}
			for i := range picks {
				picks[i].w /= ws
			}
		}
	}
	return picks
}

func (m *qwen) moeFFN(b *qblock, a []float32) []float32 {

	picks := b.route(mv(a, b.router, nil, b.routerBias))
	out := make([]float32, m.cfg.HiddenSize)
	moeFF := m.cfg.MoeFF
	for _, p := range picks {
		ex := &b.experts[p.e]
		gu := mv(a, nil, ex.qGU, ex.guBias)
		gate, up := gu[:moeFF], gu[moeFF:]
		if b.oaiGLU {
			kernels.SwigluOAI(gate, up)
		} else {
			tensai.SiluMul(gate, up)
		}
		d := mv(gate, nil, ex.qDown, ex.downBias)
		tensai.Axpy(p.w, d, out)
	}
	if b.sharedGU != nil {
		gu := mv(a, nil, b.sharedGU, nil)
		sf := m.cfg.SharedFF
		gate, up := gu[:sf], gu[sf:]
		tensai.SiluMul(gate, up)
		d := mv(gate, nil, b.sharedDown, nil)
		g := float32(1 / (1 + math.Exp(-float64(tensai.DotVec(b.sharedGate, a)))))
		tensai.Axpy(g, d, out)
	}
	return out
}

// mv computes x @ W (+ bias), on the quantized twin when it exists.
func mv(x []float32, w *tensai.Matrix, q *qmat, bias []float32) []float32 {
	cols := 0
	if q != nil {
		cols = q.cols
	} else {
		cols = w.Cols
	}
	out := make([]float32, cols)
	mvInto(out, x, w, q, bias)
	return out
}

// mvInto computes x @ W (+ bias) into out, on the quantized twin when it exists.
func mvInto(out, x []float32, w *tensai.Matrix, q *qmat, bias []float32) {
	if q != nil {
		if err := q.f(x, out); err != nil {
			panic(err)
		}
	} else {
		xm := &tensai.Matrix{Rows: 1, Cols: len(x), Data: x}
		om := &tensai.Matrix{Rows: 1, Cols: len(out), Data: out}
		if err := tensai.DotInto(om, xm, w); err != nil {
			panic(err)
		}
	}
	if bias != nil {
		for i := range out {
			out[i] += bias[i]
		}
	}
}

// mmb is mv for a batch of rows: x @ W (+ bias per row), on the quantized
// twin when it exists.
func mmb(x, w *tensai.Matrix, q *qmat, bias []float32) *tensai.Matrix {
	var out *tensai.Matrix
	if q != nil {
		out = tensai.NewMatrix(x.Rows, q.cols)
		if err := q.mm(x, out); err != nil {
			panic(err)
		}
	} else {
		o, err := tensai.Dot(x, w)
		if err != nil {
			panic(err)
		}
		out = o
	}
	if bias != nil {
		for r := 0; r < out.Rows; r++ {
			row := out.Data[r*out.Cols : (r+1)*out.Cols]
			for i := range bias {
				row[i] += bias[i]
			}
		}
	}
	return out
}

// attendHead runs one head of cached-KV attention: SIMD dot-product
// scores over the cache, a float32 softmax on the vector kernel, and
// SIMD weighted value accumulation into attn's slot for the head. Heads
// touch disjoint output ranges, so callers fan heads out across
// goroutines freely -- which is why decode uses it: at short and medium
// contexts the KV rows sit in L3 anyway, so attendGroup's shared
// streaming buys nothing there while head-level fan-out keeps every core
// busy.
//
// The softmax runs the same way attendGroup's does: scores land in a
// contiguous float32 row so the exponentials go through the vector
// kernel, and the normalization is one reciprocal rather than a divide
// per position. A scalar float64 exp per position costs about as much as
// the head's whole share of the dot products, which at decode's one row
// per token made the scalar tail, not the cache stream, the cost of
// attention.
func (m *qwen) attendHead(b *qblock, q, attn []float32, h, group, steps int, scores []float32) {
	// Sliding-window layers (Gemma) see only the last window positions.
	start := 0
	if b.window > 0 && steps > b.window {
		start = steps - b.window
	}
	d := m.headSize(b)
	qOff := h * d
	kvOff := (h / group) * d
	scale := float32(m.qkScale(b, d))
	qh := q[qOff : qOff+d]
	si := scores[:steps-start]
	maxs := float32(math.Inf(-1))
	for t := start; t < steps; t++ {
		s := tensai.DotVec(qh, b.kc[t][kvOff:kvOff+d]) * scale
		si[t-start] = s
		if s > maxs {
			maxs = s
		}
	}
	if b.sinks != nil && b.sinks[h] > maxs {
		maxs = b.sinks[h]
	}
	kernels.ExpShift(si, si, maxs)
	var sum float32
	for _, v := range si {
		sum += v
	}
	if b.sinks != nil {
		// The sink is an extra softmax slot with no value: it only
		// absorbs probability mass.
		sum += kernels.ExpF(b.sinks[h] - maxs)
	}
	inv := 1 / sum
	for i := range si {
		si[i] *= inv
	}
	kernels.AxpyRows(attn[qOff:qOff+d], si, b.vc[start:steps], kvOff)
}

// attendGroup runs one KV head's worth of cached-KV attention — the
// `group` query heads that share it — streaming each cached key and
// value row once for all of them: grouped SIMD scores (DotVecs), a
// per-head float64 softmax, and grouped SIMD value accumulation
// (Axpys). Per head the arithmetic order matches the old one-head-at-
// a-time path exactly, so the output is bit-identical; KV heads touch
// disjoint output ranges, so callers fan them out across goroutines.
// scores and ws each need group*steps float32s.
func (m *qwen) attendGroup(b *qblock, q, attn []float32, kh, group, steps int, scores, ws []float32) {
	// Sliding-window layers (Gemma, gpt-oss) see only the last window
	// positions.
	start := 0
	if b.window > 0 && steps > b.window {
		start = steps - b.window
	}
	m.attendSpan(b, q, attn, kh, group, start, steps, scores, ws)
}

// attendSpan is attendGroup over the cached positions [start, steps).
func (m *qwen) attendSpan(b *qblock, q, attn []float32, kh, group, start, steps int, scores, ws []float32) {
	d := m.headSize(b)
	qOff := kh * group * d
	kvOff := kh * d
	scale := m.qkScale(b, d)
	qg := q[qOff : qOff+group*d]
	for t := start; t < steps; t++ {
		tensai.DotVecs(qg, b.kc[t][kvOff:kvOff+d], ws[t*group:(t+1)*group])
	}
	fscale := float32(scale)
	for i := 0; i < group; i++ {
		// The scores gather into a contiguous row so the exponentials run
		// on the vector kernel: scalar exp and a per-position divide each
		// cost about as much as this head's whole share of the dot
		// products, and together they dominated the attention time.
		si := scores[i*steps : (i+1)*steps][start:steps]
		maxs := float32(math.Inf(-1))
		for t := start; t < steps; t++ {
			s := ws[t*group+i] * fscale
			si[t-start] = s
			if s > maxs {
				maxs = s
			}
		}
		h := kh*group + i
		if b.sinks != nil && b.sinks[h] > maxs {
			maxs = b.sinks[h]
		}
		kernels.ExpShift(si, si, maxs)
		var sum float32
		for _, v := range si {
			sum += v
		}
		if b.sinks != nil {
			// The sink is an extra softmax slot with no value: it only
			// absorbs probability mass.
			sum += kernels.ExpF(b.sinks[h] - maxs)
		}
		// One reciprocal for the row: a divide per position costs about
		// as much as the exponential next to it.
		inv := 1 / sum
		for t := start; t < steps; t++ {
			ws[t*group+i] = si[t-start] * inv
		}
	}
	og := attn[qOff : qOff+group*d]
	for t := start; t < steps; t++ {
		tensai.Axpys(ws[t*group:(t+1)*group], b.vc[t][kvOff:kvOff+d], og)
	}
}

// headSize is the layer's head width. Every model here but gemma4 uses one
// width throughout, and those blocks leave the field zero.
func (m *qwen) headSize(b *qblock) int {
	if b.headSz > 0 {
		return b.headSz
	}
	return m.headSz
}

// vRMSNorm normalizes each of V's heads with no weight of its own, which
// gemma4 does before caching them and nothing else here does.
func (m *qwen) vRMSNorm(v []float32, headSz int) {
	for o := 0; o < len(v); o += headSz {
		rmsnormInto(v[o:o+headSz], v[o:o+headSz], nil, m.cfg.RMSEps)
	}
}

// qkScale is what the attention logits are multiplied by. Every model
// here but gemma4 divides by the square root of the head width; gemma4
// leaves the logits alone, its learned QK norms setting the scale.
func (m *qwen) qkScale(b *qblock, d int) float64 {
	if b.unitQK {
		return 1
	}
	return 1 / math.Sqrt(float64(d))
}

// embedScale is what a token's embedding is multiplied by on the way in.
// Gemma scales by the square root of the hidden size; applying it per
// token rather than to the table leaves the tied lm head the values it
// was trained with. Derived rather than stored, because a model reaches
// the decoder through three loaders and two of them once forgot.
func (m *qwen) embedScale() float32 {
	switch m.cfg.ModelType {
	case "gemma3", "gemma4":
		return float32(math.Sqrt(float64(m.cfg.HiddenSize)))
	}
	return 0
}

// kvHeadCount is the layer's kv head count. gemma4's larger models
// narrow their global layers to a single kv head and leave the local
// ones wide, so the group a query head sits in changes from layer to
// layer; everything else here leaves the field zero.
func (m *qwen) kvHeadCount(b *qblock) int {
	if b.kvHeads > 0 {
		return b.kvHeads
	}
	return m.cfg.KVHeads
}

// ffWidth is the layer's feed-forward width. Only gemma4 varies it from
// layer to layer; the rest leave the field zero.
func (m *qwen) ffWidth(b *qblock) int {
	if b.ff > 0 {
		return b.ff
	}
	return m.cfg.Intermediate
}

// kvCache points a layer at the cache it attends against: its own, or an
// earlier layer's for the gemma4 blocks that project no keys or values.
// The source layer always runs first, so sharing the slices is enough.
func (m *qwen) kvCache(b *qblock) {
	if b.kvShared {
		src := &m.blocks[b.kvFrom]
		b.kc, b.vc = src.kc, src.vc
	}
}

// qkNorm applies Qwen3's per-head RMS normalization in place; w has one
// weight per head channel. A nil w (qwen2, llama) is a no-op.
func (m *qwen) qkNorm(v, w []float32, headSz int) {
	if w == nil {
		return
	}
	for o := 0; o < len(v); o += headSz {
		rmsnormInto(v[o:o+headSz], v[o:o+headSz], w, m.cfg.RMSEps)
	}
}

// qProjWidth is how wide the query projection is. qwen3_5 makes it twice
// the queries and spends the second half gating the attention output, so
// the fused qkv row is wider than the queries suggest.
func (m *qwen) qProjWidth(b *qblock) int {
	w := m.cfg.Heads * m.headSize(b)
	if m.cfg.AttnOutputGate {
		w *= 2
	}
	return w
}

// splitGate pulls the queries and their gate out of a q projection that
// holds both. They alternate per head -- head 0's queries, head 0's gate,
// head 1's -- so neither is a contiguous run of the row.
func (m *qwen) splitGate(row, q, gate []float32) {
	d := m.headSz
	for h := 0; h < m.cfg.Heads; h++ {
		copy(q[h*d:(h+1)*d], row[2*h*d:(2*h+1)*d])
		copy(gate[h*d:(h+1)*d], row[(2*h+1)*d:(2*h+2)*d])
	}
}

// rotaryDim is how much of each head RoPE turns: the whole thing unless
// the config asks for a fraction of it.
func (m *qwen) rotaryDim(b *qblock) int {
	d := m.headSize(b)
	if f := m.cfg.PartialRotary; f > 0 && f < 1 {
		return int(float64(d)*f) / 2 * 2
	}
	return d
}

// rope rotates one head in place, half-split style: pair (i, i+dh/2).
// A partial rotary factor turns only the first fraction of the head and
// leaves the rest as it is, which qwen3_5 uses to spend a 256-wide head
// on content while rotating 64 of it for position.
func (m *qwen) rope(h []float32, pos int, b *qblock) {
	m.ropeHeads(h, 1, len(h), pos, b)
}

// ropeHeads rotates n consecutive heads of width headSz. The angles
// depend on the position and the layer, not the head, so they are worked
// out once for all of them.
func (m *qwen) ropeHeads(x []float32, n, headSz, pos int, b *qblock) {
	rot := headSz
	if r := m.rotaryDim(b); r < headSz {
		if r < 2 {
			return
		}
		rot = r
	}
	cs := m.ropeTable(rot, pos, b)
	half := rot / 2
	for hd := 0; hd < n; hd++ {
		h := x[hd*headSz : hd*headSz+rot]
		for i := 0; i < half; i++ {
			cv, sv := cs[2*i], cs[2*i+1]
			a, b := float64(h[i]), float64(h[i+half])
			h[i] = float32(a*cv - b*sv)
			h[i+half] = float32(b*cv + a*sv)
		}
	}
}

// ropeTable is the cosine and sine of every rotated pair at pos, in
// pairs, YaRN folded in: what ropeHeads turns each head by, and what the
// GPU path hands its kernels.
func (m *qwen) ropeTable(rot, pos int, b *qblock) []float64 {
	theta := b.ropeTheta
	if theta == 0 {
		theta = m.cfg.RopeTheta
	}
	freqs := b.ropeFreq
	half := rot / 2
	cs := make([]float64, 2*half)
	if m.cfg.YarnFactor > 1 && !b.noYarn {
		// ggml's YaRN: dimensions below `low` keep their train-time
		// frequencies (extrapolation), above `high` divide by the factor
		// (interpolation), with a linear ramp between; the magnitudes
		// scale by 1 + 0.1*ln(factor).
		corr := func(r float64) float64 {
			return float64(rot) * math.Log(float64(m.cfg.YarnOrigCtx)/(r*2*math.Pi)) / (2 * math.Log(theta))
		}
		low, high := corr(m.cfg.YarnBetaFast), corr(m.cfg.YarnBetaSlow)
		if !m.cfg.YarnExact {
			low = math.Max(0, math.Floor(low))
			high = math.Min(float64(rot-1), math.Ceil(high))
		}
		mscale := 1 + 0.1*math.Log(m.cfg.YarnFactor)
		for i := 0; i < half; i++ {
			angle := float64(pos) * freqs[i]
			ramp := (float64(i) - low) / math.Max(0.001, high-low)
			ramp = 1 - math.Min(1, math.Max(0, ramp))
			angle = angle/m.cfg.YarnFactor*(1-ramp) + angle*ramp
			sv, cv := math.Sincos(angle)
			cs[2*i], cs[2*i+1] = cv*mscale, sv*mscale
		}
	} else {
		for i := 0; i < half; i++ {
			sv, cv := math.Sincos(float64(pos) * freqs[i])
			cs[2*i], cs[2*i+1] = cv, sv
		}
	}
	return cs
}

// prefill feeds a batch of tokens starting at startPos, extending the KV
// cache, and returns the next-token logits after the last one. It streams
// each weight matrix once per batch instead of once per token. In float32
// it lands within a part in a hundred thousand of feeding the tokens
// through step one by one. Quantized, the batched matmul and the matvec
// round an activation row differently -- a millionth at the layer it
// starts, which a deep model amplifies into about a tenth of the logit
// span by the end, without either being closer to a float32 run than the
// other. The lm_head runs only on the final position.
func (m *qwen) prefill(tokens []int, startPos int) []float32 {
	if len(tokens) == 0 {
		panic("tensai: prefill of no tokens; the caller must keep one to produce logits from")
	}
	if m.x4 != nil {
		// Qwen4 has no batched path yet: its tokens run one at a time.
		for i, tk := range tokens[:len(tokens)-1] {
			m.stepX4(tk, startPos+i, false)
		}
		return m.stepX4(tokens[len(tokens)-1], startPos+len(tokens)-1, true)
	}
	x := m.forwardBatch(tokens, startPos)
	hs := m.cfg.HiddenSize
	last := x.Data[(len(tokens)-1)*hs : len(tokens)*hs]
	a := make([]float32, hs)
	m.rmsnorm(a, last, m.normW)
	return m.capLogits(mv(a, m.lmT, m.qLmT, nil))
}

// prefillLogits is prefill with the lm_head applied to every position:
// row t holds the next-token logits after tokens[0..t]. Speculative
// decoding uses it to score a draft's proposals in one batched pass.
func (m *qwen) prefillLogits(tokens []int, startPos int) *tensai.Matrix {
	if m.x4 != nil {
		logits := tensai.NewMatrix(len(tokens), m.cfg.Vocab)
		for i, tk := range tokens {
			copy(logits.Data[i*m.cfg.Vocab:], m.stepX4(tk, startPos+i, true))
		}
		return logits
	}
	x := m.forwardBatch(tokens, startPos)
	hs := m.cfg.HiddenSize
	a := tensai.NewMatrix(x.Rows, hs)
	for t := 0; t < x.Rows; t++ {
		m.rmsnorm(a.Data[t*hs:(t+1)*hs], x.Data[t*hs:(t+1)*hs], m.normW)
	}
	logits := mmb(a, m.lmT, m.qLmT, nil)
	m.capLogits(logits.Data)
	return logits
}

// truncate rolls the KV cache back to n positions — how speculative
// decoding discards the tail a rejected draft left behind.
func (m *qwen) truncate(n int) {
	for i := range m.blocks {
		b := &m.blocks[i]
		if len(b.kc) > n {
			b.kc = b.kc[:n]
			b.vc = b.vc[:n]
		}
	}
}

// forwardBatch runs the transformer blocks over a batch of tokens,
// extending the KV cache, and returns the hidden states.
func (m *qwen) forwardBatch(tokens []int, startPos int) *tensai.Matrix {
	cfg := m.cfg
	hs := cfg.HiddenSize
	n := len(tokens)

	x := tensai.NewMatrix(n, hs)
	for t, tk := range tokens {
		row := x.Data[t*hs : (t+1)*hs]
		m.embedRow(tk, row)
		if cfg.EmbedNorm {
			rmsnormInto(row, row, nil, cfg.RMSEps)
		}
	}
	if s := m.embedScale(); s != 0 {
		for i := range x.Data {
			x.Data[i] *= s
		}
	}
	// gemma4 hands every block its own slice of each token's per-layer
	// embedding, read off disk and mixed with a projection of the token
	// embedding once per token.
	var pe *tensai.Matrix
	if m.ple != nil {
		var err error
		if pe, err = m.pleInputs(tokens, x); err != nil {
			panic(err.Error())
		}
	}
	return m.forwardBlocks(x, pe, 0, startPos)
}

// forwardBlocks runs transformer blocks [fromLayer, len(m.blocks)) over
// x in place, appending to each block's CPU KV cache from startPos.
// Called with fromLayer=0 for CPU prefill and fromLayer=len(gq.layers)
// when GPU memory only held a prefix of the layers.
func (m *qwen) forwardBlocks(x, pe *tensai.Matrix, fromLayer, startPos int) *tensai.Matrix {
	cfg := m.cfg
	hs := cfg.HiddenSize
	n := x.Rows
	a := tensai.NewMatrix(n, hs)
	norm := func(w []float32) {
		for t := 0; t < n; t++ {
			m.rmsnorm(a.Data[t*hs:(t+1)*hs], x.Data[t*hs:(t+1)*hs], w)
		}
	}
	var qbuf, gbuf []float32
	if cfg.AttnOutputGate {
		// Only models with one head width throughout have this gate, so
		// the buffers can be sized once.
		w := n * cfg.Heads * m.headSz
		qbuf, gbuf = make([]float32, w), make([]float32, w)
	}
	for li := fromLayer; li < len(m.blocks); li++ {
		if m.tap != nil {
			m.tap(li, x.Data)
		}
		b := &m.blocks[li]
		// gemma4 alternates head widths from layer to layer, so the
		// projection geometry belongs to the block rather than the model.
		headSz := m.headSize(b)
		kvHeads := m.kvHeadCount(b)
		group := cfg.Heads / kvHeads
		kvDim := kvHeads * headSz
		qDim := cfg.Heads * headSz
		qProjW := m.qProjWidth(b)
		qkvW := qProjW + 2*kvDim
		switch {
		case b.kvShared:
			// This layer projects queries only.
			qkvW = qProjW
		case b.vFromK:
			qkvW = qProjW + kvDim
		}
		norm(b.ln1)
		if b.delta != nil {
			// Only the convolution and the recurrence are sequential --
			// each token reads what the last one left. The projections
			// around them are ordinary matmuls, and they are most of the
			// arithmetic, so they run over the whole batch and the loop
			// carries just the state.
			d := b.delta
			if b.dstate == nil {
				b.dstate = d.newState()
			}
			if m.dscratch == nil {
				m.dscratch = newDeltaScratch(d, hs)
			}
			// The four inputs come from one activation, so they come out
			// of two matmuls rather than four: qkv and z share the
			// quantized weight, a and b the float one.
			qzB := mmb(a, d.wQZ, d.qQZ, nil)
			abB := mmb(a, d.wAB, nil, nil)
			mixed := tensai.NewMatrix(n, d.vDim*d.heads)
			d.mixBatch(b.dstate, qzB, abB, mixed, m.dscratch)
			outB := mmb(mixed, d.wOut, d.qOut, nil)
			for i := range x.Data {
				x.Data[i] += outB.Data[i]
			}
		} else {
			qkv := mmb(a, b.wQKV, b.qQKV, b.bQKV)
			var attnGate *tensai.Matrix
			if b.wAttnGate != nil || b.qAttnGate != nil {
				attnGate = mmb(a, b.wAttnGate, b.qAttnGate, nil)
			}
			// Two batch-wide backings detach the cache rows from the wide
			// fused buffer instead of 2n little allocations per layer.
			var kb, vb []float32
			if !b.kvShared {
				kb = make([]float32, n*kvDim)
				vb = make([]float32, n*kvDim)
			}
			for t := 0; t < n; t++ {
				pos := startPos + t
				row := qkv.Data[t*qkvW : (t+1)*qkvW]
				qr := row[:qDim]
				if cfg.AttnOutputGate {
					m.splitGate(row[:qProjW], qbuf[t*qDim:(t+1)*qDim], gbuf[t*qDim:(t+1)*qDim])
					qr = qbuf[t*qDim : (t+1)*qDim]
				}
				m.qkNorm(qr, b.qNorm, headSz)
				if !b.noPE {
					m.ropeHeads(qr, cfg.Heads, headSz, pos, b)
				}
				if b.kvShared {
					continue
				}
				kr := row[qProjW : qProjW+kvDim]
				vr := row[qProjW+kvDim:]
				if b.vFromK {
					// No value projection: the keys are the values,
					// taken before the key norm and the rotation.
					vr = vb[t*kvDim : (t+1)*kvDim : (t+1)*kvDim]
					copy(vr, kr)
				}
				m.qkNorm(kr, b.kNorm, headSz)
				if b.vNorm {
					m.vRMSNorm(vr, headSz)
				}
				if !b.noPE {
					m.ropeHeads(kr, kvHeads, headSz, pos, b)
				}
				kt := kb[t*kvDim : (t+1)*kvDim : (t+1)*kvDim]
				vt := vb[t*kvDim : (t+1)*kvDim : (t+1)*kvDim]
				copy(kt, kr)
				copy(vt, vr)
				b.kc = append(b.kc, kt)
				b.vc = append(b.vc, vt)
			}
			m.kvCache(b)

			// Causal attention: row t sees cache positions [0, startPos+t].
			// Rows are independent, so they fan out across CPUs — in blocks
			// sized so the dots per K load land on the 8-wide kernels, which
			// keeps a several-thousand-token prefill from drowning in
			// attention (see attendGroupBlock). Sliding windows shift the
			// start per row, so they keep the row path.
			// Eight rows per block puts nq on a multiple of eight — every
			// dot and axpy runs the 8-wide kernel — and halves the passes
			// over the K and V arrays besides.
			qb := 8
			if b.window > 0 {
				qb = 1
			}
			attn := tensai.NewMatrix(n, qDim)
			var wg sync.WaitGroup
			rowCh := make(chan int, (n+qb-1)/qb)
			for t := 0; t < n; t += qb {
				rowCh <- t
			}
			close(rowCh)
			nq := qb * group
			dh := headSz
			for w := min(runtime.NumCPU(), (n+qb-1)/qb); w > 0; w-- {
				wg.Add(1)
				go func() {
					defer wg.Done()
					scores := make([]float32, group*(startPos+n))
					ws := make([]float32, (startPos+n+qb)*nq)
					si := make([]float32, startPos+n+qb)
					packQ := make([]float32, nq*dh)
					packO := make([]float32, nq*dh)
					qrs := make([][]float32, qb)
					ars := make([][]float32, qb)
					qrow := func(t int) []float32 {
						if cfg.AttnOutputGate {
							return qbuf[t*qDim : (t+1)*qDim]
						}
						return qkv.Data[t*qkvW : t*qkvW+qDim]
					}
					for t0 := range rowCh {
						tEnd := min(t0+qb, n)
						if tEnd-t0 < qb || qb == 1 {
							// A short final block (and the window path) runs
							// row by row, exactly as before.
							for t := t0; t < tEnd; t++ {
								steps := startPos + t + 1
								qr := qrow(t)
								ar := attn.Data[t*qDim : (t+1)*qDim]
								for kh := 0; kh < kvHeads; kh++ {
									m.attendGroup(b, qr, ar, kh, group, steps, scores, ws)
								}
							}
							continue
						}
						for kh := 0; kh < kvHeads; kh++ {
							qOff := kh * group * dh
							for r := 0; r < qb; r++ {
								qrs[r] = qrow(t0 + r)[qOff : qOff+group*dh]
								ars[r] = attn.Data[(t0+r)*qDim+qOff : (t0+r)*qDim+qOff+group*dh]
							}
							m.attendGroupBlock(b, qrs, ars, kh, group, startPos+t0+1, ws, si, packQ, packO)
						}
					}
				}()
			}
			wg.Wait()

			if cfg.AttnOutputGate {
				kernels.MulSigmoid(attn.Data, gbuf)
			} else if attnGate != nil {
				kernels.MulSigmoid(attn.Data, attnGate.Data)
			}
			proj := mmb(attn, b.wo, b.qo, b.bo)
			if b.postAttn != nil {
				postEps := cfg.RMSEps
				if b.postNormEps > 0 {
					postEps = b.postNormEps
				}
				for t := 0; t < n; t++ {
					rmsnormInto(proj.Data[t*hs:(t+1)*hs], proj.Data[t*hs:(t+1)*hs], b.postAttn, postEps)
				}
			}
			for i := range x.Data {
				x.Data[i] += proj.Data[i]
			}
		}

		norm(b.ln2)
		var down *tensai.Matrix
		if len(b.experts) > 0 {
			// Each row routes to its own experts, so the batch runs
			// row-wise, rows spread across CPUs. (An expert-grouped GEMM
			// was tried and lost: the four-row kernel's multiply work
			// scales with rows x weights either way, the per-expert
			// weights sit in L3 across rows, and the orchestration cost
			// is real — a deeper batch kernel is the actual lever.)
			down = tensai.NewMatrix(n, hs)
			var wg sync.WaitGroup
			rowCh := make(chan int, n)
			for t := 0; t < n; t++ {
				rowCh <- t
			}
			close(rowCh)
			for w := 0; w < min(runtime.NumCPU(), n); w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for t := range rowCh {
						copy(down.Data[t*hs:(t+1)*hs], m.moeFFN(b, a.Data[t*hs:(t+1)*hs]))
					}
				}()
			}
			wg.Wait()
		} else {
			gu := mmb(a, b.wGU, b.qGU, nil)
			inter := m.ffWidth(b)
			gate := tensai.NewMatrix(n, inter)
			for t := 0; t < n; t++ {
				row := gu.Data[t*2*inter:]
				copy(gate.Data[t*inter:(t+1)*inter], row[:inter])
				activate(gate.Data[t*inter:(t+1)*inter], row[inter:2*inter], b.geglu)
			}
			down = mmb(gate, b.wDown, b.qDown, nil)
		}
		if b.postFFN != nil {
			postEps := cfg.RMSEps
			if b.postNormEps > 0 {
				postEps = b.postNormEps
			}
			for t := 0; t < n; t++ {
				rmsnormInto(down.Data[t*hs:(t+1)*hs], down.Data[t*hs:(t+1)*hs], b.postFFN, postEps)
			}
		}
		for i := range x.Data {
			x.Data[i] += down.Data[i]
		}
		if pe != nil {
			m.pleBatch(b, li, x, pe)
		}
		if len(b.outScale) > 0 {
			for i := range x.Data {
				x.Data[i] *= b.outScale[0]
			}
		}
	}
	return x
}

// step feeds one token at position pos and returns the next-token logits.
func (m *qwen) step(token, pos int) []float32 {
	if m.x4 != nil {
		return m.stepX4(token, pos, true)
	}
	cfg := m.cfg
	hs := cfg.HiddenSize

	x := make([]float32, hs)
	m.embedRow(token, x)
	if cfg.EmbedNorm {
		rmsnormInto(x, x, nil, cfg.RMSEps)
	}
	if s := m.embedScale(); s != 0 {
		for i := range x {
			x[i] *= s
		}
	}
	var pe []float32
	if m.ple != nil {
		emb := tensai.NewMatrix(1, hs)
		copy(emb.Data, x)
		peM, err := m.pleInputs([]int{token}, emb)
		if err != nil {
			panic(err.Error())
		}
		pe = peM.Data
	}
	return m.stepBlocks(x, pe, 0, pos)
}

// stepBlocks runs transformer blocks [fromLayer, len(m.blocks)) on a
// single hidden state x at position pos and returns the final logits.
func (m *qwen) stepBlocks(x, pe []float32, fromLayer, pos int) []float32 {
	cfg := m.cfg
	hs := cfg.HiddenSize
	a := make([]float32, hs)
	var pgate, pproj []float32
	if pe != nil {
		pgate, pproj = make([]float32, cfg.PLEDim), make([]float32, hs)
	}

	// Widths are per layer -- gemma4 alternates two head sizes -- so the
	// scratch is sized for the widest and re-sliced each block.
	maxHead := m.headSz
	for li := fromLayer; li < len(m.blocks); li++ {
		if h := m.blocks[li].headSz; h > maxHead {
			maxHead = h
		}
	}
	maxKV := cfg.KVHeads
	for li := fromLayer; li < len(m.blocks); li++ {
		maxKV = max(maxKV, m.kvHeadCount(&m.blocks[li]))
	}
	// Attention scores for this token: one contiguous row per head,
	// sized on first use and reused by every block below.
	var headScores []float32
	maxQ := cfg.Heads * maxHead
	qkv := make([]float32, maxQ+2*maxKV*maxHead+cfg.Heads*maxHead)
	attn := make([]float32, maxQ)
	var qbuf, gbuf []float32
	if cfg.AttnOutputGate {
		qbuf, gbuf = make([]float32, maxQ), make([]float32, maxQ)
	}
	var attnGateBuf []float32
	for li := fromLayer; li < len(m.blocks); li++ {
		if m.blocks[li].wAttnGate != nil || m.blocks[li].qAttnGate != nil {
			attnGateBuf = make([]float32, maxQ)
			break
		}
	}
	proj := make([]float32, hs)
	gu := make([]float32, 2*cfg.Intermediate)
	downBuf := make([]float32, hs)
	dim := cfg.PLEDim
	for li := fromLayer; li < len(m.blocks); li++ {
		if m.tap != nil {
			m.tap(li, x)
		}
		b := &m.blocks[li]
		headSz := m.headSize(b)
		kvHeads := m.kvHeadCount(b)
		group := cfg.Heads / kvHeads
		kvDim := kvHeads * headSz
		qDim := cfg.Heads * headSz
		qProjW := m.qProjWidth(b)
		qkvW := qProjW + 2*kvDim
		switch {
		case b.kvShared:
			// This layer projects queries only.
			qkvW = qProjW
		case b.vFromK:
			qkvW = qProjW + kvDim
		}
		m.rmsnorm(a, x, b.ln1)
		if b.delta != nil {
			if b.dstate == nil {
				b.dstate = b.delta.newState()
			}
			if m.dscratch == nil {
				m.dscratch = newDeltaScratch(b.delta, hs)
			}
			y := b.delta.step(b.dstate, a, m.dscratch)
			for i := range x {
				x[i] += y[i]
			}
			m.blockFFN(b, x, a, gu, downBuf)
			continue
		}
		row := qkv[:qkvW]
		mvInto(row, a, b.wQKV, b.qQKV, b.bQKV)
		if b.wAttnGate != nil || b.qAttnGate != nil {
			mvInto(attnGateBuf[:qDim], a, b.wAttnGate, b.qAttnGate, nil)
		}
		q := row[:qDim]
		if cfg.AttnOutputGate {
			m.splitGate(row[:qProjW], qbuf, gbuf)
			q = qbuf[:qDim]
		}
		m.qkNorm(q, b.qNorm, headSz)
		if !b.noPE {
			m.ropeHeads(q, cfg.Heads, headSz, pos, b)
		}
		if b.kvShared {
			m.kvCache(b)
		} else {
			k := row[qProjW : qProjW+kvDim]
			v := qkv[qProjW+kvDim : qProjW+2*kvDim]
			if b.vFromK {
				// No value projection: the keys are the values, taken
				// before the key norm and the rotation touch them.
				copy(v, k)
			} else {
				v = row[qProjW+kvDim:]
			}
			m.qkNorm(k, b.kNorm, headSz)
			if b.vNorm {
				m.vRMSNorm(v, headSz)
			}
			if !b.noPE {
				m.ropeHeads(k, kvHeads, headSz, pos, b)
			}
			// Copy k and v out of the fused row so the cache does not
			// retain the whole qkv buffer per position.
			b.kc = append(b.kc, append(make([]float32, 0, kvDim), k...))
			b.vc = append(b.vc, append(make([]float32, 0, kvDim), v...))
		}

		att := attn[:qDim]
		clear(att)
		steps := len(b.kc)
		// Short contexts run the heads serially; past that the dispatch
		// cost disappears into the O(steps*headSz) work per head.
		// One score row per head, grown once per token: a fresh buffer
		// per worker per layer was an allocation for every head of every
		// block, and the rows are disjoint so the heads stay independent.
		if len(headScores) < cfg.Heads*steps {
			headScores = make([]float32, cfg.Heads*steps)
		}
		if runtime.NumCPU() > 1 && cfg.Heads > 1 && steps >= 64 {
			workpool.Run(cfg.Heads, 1, func(lo, hi int) {
				for h := lo; h < hi; h++ {
					m.attendHead(b, q, att, h, group, steps, headScores[h*steps:(h+1)*steps])
				}
			})
		} else {
			for h := 0; h < cfg.Heads; h++ {
				m.attendHead(b, q, att, h, group, steps, headScores[h*steps:(h+1)*steps])
			}
		}
		if cfg.AttnOutputGate {
			kernels.MulSigmoid(att, gbuf[:qDim])
		} else if b.wAttnGate != nil || b.qAttnGate != nil {
			kernels.MulSigmoid(att, attnGateBuf[:qDim])
		}
		mvInto(proj, att, b.wo, b.qo, b.bo)
		if b.postAttn != nil {
			postEps := cfg.RMSEps
			if b.postNormEps > 0 {
				postEps = b.postNormEps
			}
			rmsnormInto(proj, proj, b.postAttn, postEps)
		}
		for i := range x {
			x[i] += proj[i]
		}

		m.blockFFN(b, x, a, gu, downBuf)
		if pe != nil {
			m.pleBlock(b, x, pe[li*dim:(li+1)*dim], pgate, pproj)
		}
		if len(b.outScale) > 0 {
			for i := range x {
				x[i] *= b.outScale[0]
			}
		}
	}

	m.rmsnorm(a, x, m.normW)
	return m.capLogits(mv(a, m.lmT, m.qLmT, nil))
}

// blockFFN runs the second half of a block in place on x: normalize,
// through the dense or routed feed-forward, and add the residual. Both
// kinds of first half — attention and the delta rule — end here.
func (m *qwen) blockFFN(b *qblock, x, a, gu, downBuf []float32) {
	cfg := m.cfg
	m.rmsnorm(a, x, b.ln2)
	var down []float32
	if len(b.experts) > 0 {
		down = m.moeFFN(b, a)
	} else {
		ff := m.ffWidth(b)
		mvInto(gu[:2*ff], a, b.wGU, b.qGU, nil)
		gate, up := gu[:ff], gu[ff:2*ff]
		activate(gate, up, b.geglu)
		mvInto(downBuf, gate, b.wDown, b.qDown, nil)
		down = downBuf
	}
	if b.postFFN != nil {
		postEps := cfg.RMSEps
		if b.postNormEps > 0 {
			postEps = b.postNormEps
		}
		rmsnormInto(down, down, b.postFFN, postEps)
	}
	for i := range x {
		x[i] += down[i]
	}
}
