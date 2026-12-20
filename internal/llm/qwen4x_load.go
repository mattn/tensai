package llm

import (
	"errors"
	"fmt"
	"math"

	"github.com/mattn/tensai"
	"github.com/mattn/tensai/encoding/gguf"
)

// qwen4xConfig reads what a Qwen4 gguf says beyond the shared keys: the
// delta-rule geometry under Qwen3.5's ssm.* names, which layers are
// recurrent (stated one by one), and where the trunk ends -- the last
// block_count layers include the multi-token-prediction block, which
// plain decoding never runs.
func qwen4xConfig(g *gguf.File, cfg *config) error {
	meta := func(key string) int {
		n, _ := g.Int("qwen4exp." + key)
		return int(n)
	}
	cfg.LinearKeyHeads = meta("ssm.group_count")
	cfg.LinearValueHeads = meta("ssm.time_step_rank")
	cfg.LinearKeyDim = meta("ssm.state_size")
	cfg.LinearConvK = meta("ssm.conv_kernel")
	if cfg.LinearKeyHeads == 0 || cfg.LinearValueHeads == 0 || cfg.LinearKeyDim == 0 || cfg.LinearConvK == 0 {
		return errors.New("gguf is missing qwen4exp.ssm.* dimensions")
	}
	cfg.LinearValueDim = meta("ssm.inner_size") / cfg.LinearValueHeads
	cfg.Layers -= meta("nextn_predict_layers")
	if cfg.Layers <= 0 {
		return errors.New("qwen4exp has no trunk layers before its MTP block")
	}
	rec := g.Bools("qwen4exp.attention.recurrent_layers")
	interval := meta("full_attention_interval")
	cfg.LayerTypes = make([]string, cfg.Layers)
	for i := range cfg.LayerTypes {
		linear := interval > 0 && (i+1)%interval != 0
		if i < len(rec) {
			linear = rec[i]
		}
		cfg.LayerTypes[i] = map[bool]string{true: "linear_attention", false: "full_attention"}[linear]
	}
	// The query projection always carries the output gate.
	cfg.AttnOutputGate = true
	return nil
}

// loadQwen4x reads the weights a Qwen4 model adds to the shared blocks
// and hands back the loader for one block, which the caller runs on its
// workers in place of the usual one.
func loadQwen4x(g *gguf.File, m *qwen, cfg config,
	tensor func(string) *tensai.Tensor,
	trans func(string, int) *tensai.Matrix,
	linAuto func([]string, []int) (*tensai.Matrix, *qmat),
	moeExpert func([]string, int) *qmat) (func(*qblock, int, string), error) {
	meta := func(key string) int {
		n, _ := g.Int("qwen4exp." + key)
		return int(n)
	}
	hs := cfg.HiddenSize
	x := &qwen4x{hc: meta("hyper_connection.count"), lowRank: meta("hyper_connection.low_rank"), file: g}
	if x.hc < 2 || x.lowRank == 0 {
		return nil, fmt.Errorf("qwen4exp: hyper-connection count %d, rank %d", x.hc, x.lowRank)
	}
	x.attn = make([]hcMixer, cfg.Layers)
	x.ffn = make([]hcMixer, cfg.Layers)
	// The mixers are small and steer every stream, so they keep int8
	// whatever width the experts and projections load at.
	q8 := func(name string) *qmat { return quantizeMat(trans(name, 0), 8) }
	mixer := func(norm, down, up string, inject bool) hcMixer {
		h := hcMixer{norm: tensor(norm).Data, down: q8(down), up: q8(up), inject: inject}
		want := x.lowRank
		if inject {
			want += x.hc
		}
		if len(h.norm) != x.hc*hs || h.down.cols != want || h.up.cols != x.hc*hs {
			panic(fmt.Sprintf("qwen4exp: mixer %s is %d/%d/%d wide, want %d/%d/%d",
				norm, len(h.norm), h.down.cols, h.up.cols, x.hc*hs, want, x.hc*hs))
		}
		return h
	}
	x.head = mixer("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false)

	if layers := g.Ints("qwen4exp.ple.layers"); len(layers) > 0 {
		if len(layers) != 1 {
			return nil, fmt.Errorf("qwen4exp: %d PLE layers, only one is supported", len(layers))
		}
		p := &x4PLE{
			layer:     int(layers[0]),
			table:     g,
			tableName: "per_layer_token_embd.weight",
			dim:       meta("embedding_length_per_layer_input"),
			ngram:     meta("ple.ngram_size"),
			perGram:   meta("ple.heads_per_ngram"),
			kernel:    meta("ple.conv_kernel"),
			eos:       meta("ple.eos_token_id"),
		}
		p.heads = (p.ngram - 1) * p.perGram
		u64 := func(key string) []uint64 {
			var out []uint64
			for _, v := range g.Ints("qwen4exp." + key) {
				out = append(out, uint64(v))
			}
			return out
		}
		p.mult, p.offs, p.sizes = u64("ple.layer_multipliers"), u64("ple.head_offsets"), u64("ple.head_vocab_sizes")
		if p.ngram < 2 || p.dim == 0 || p.kernel == 0 || len(p.mult) < p.ngram ||
			len(p.offs) < p.heads || len(p.sizes) < p.heads || p.layer >= cfg.Layers || !cfg.linearLayer(p.layer) {
			return nil, errors.New("qwen4exp: inconsistent PLE metadata")
		}
		for _, s := range p.sizes[:p.heads] {
			if s == 0 {
				return nil, errors.New("qwen4exp: a PLE head has no buckets")
			}
		}
		x.ple = p
	}
	m.x4 = x

	return func(b *qblock, i int, p string) {
		x.attn[i] = mixer(p+"hc_attn_norm.weight", p+"hc_attn_down_inject.weight", p+"hc_attn_up.weight", true)
		x.ffn[i] = mixer(p+"hc_ffn_norm.weight", p+"hc_ffn_down_inject.weight", p+"hc_ffn_up.weight", true)
		if cfg.linearLayer(i) {
			d := newDeltaHeader(cfg)
			d.sigmoidGate = true
			d.dtBias = tensor(p + "ssm_dt.bias").Data
			d.norm = tensor(p + "ssm_norm.weight").Data
			d.conv = tensor(p + "ssm_conv1d.weight").Data
			a := tensor(p + "ssm_a").Data
			d.aLog = make([]float32, len(a))
			for j, v := range a {
				d.aLog[j] = float32(math.Log(float64(-v)))
			}
			// qkv and z arrive as one projection, [qkv | z].
			d.wQZ, d.qQZ = linAuto([]string{p + "attn_qkv_gate.weight"}, []int{0})
			d.wOut, d.qOut = linAuto([]string{p + "ssm_out.weight"}, []int{0})
			// beta and alpha arrive as one too, beta first; the layer
			// reads [alpha | beta].
			ba := trans(p+"ssm_beta_alpha.weight", 0)
			h := d.heads
			if ba.Cols != 2*h {
				panic(fmt.Sprintf("%sssm_beta_alpha is %d wide, want %d", p, ba.Cols, 2*h))
			}
			ab := tensai.NewMatrix(ba.Rows, 2*h)
			for r := 0; r < ba.Rows; r++ {
				src, dst := ba.Data[r*2*h:(r+1)*2*h], ab.Data[r*2*h:(r+1)*2*h]
				copy(dst[:h], src[h:])
				copy(dst[h:], src[:h])
			}
			d.wAB = ab
			if err := d.check(); err != nil {
				panic(err)
			}
			b.delta = d
		} else {
			b.qNorm = tensor(p + "attn_q_norm.weight").Data
			b.kNorm = tensor(p + "attn_k_norm.weight").Data
			b.wQKV, b.qQKV = linAuto(
				[]string{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, []int{0, 0, 0})
			b.wo, b.qo = linAuto([]string{p + "attn_output.weight"}, []int{0})
		}
		b.router = trans(p+"ffn_gate_inp.weight", 0)
		for e := range b.experts {
			b.experts[e].qGU = moeExpert([]string{p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight"}, e)
			b.experts[e].qDown = moeExpert([]string{p + "ffn_down_exps.weight"}, e)
		}
		_, b.sharedGU = linAuto([]string{p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"}, []int{0, 0})
		_, b.sharedDown = linAuto([]string{p + "ffn_down_shexp.weight"}, []int{0})
		b.sharedGate = tensor(p + "ffn_gate_inp_shexp.weight").Data
		if pl := x.ple; pl != nil && pl.layer == i {
			pl.key = q8(p + "ple_key.weight")
			pl.value = q8(p + "ple_value.weight")
			pl.normKey = tensor(p + "ple_norm_key.weight").Data
			pl.normQuery = tensor(p + "ple_norm_query.weight").Data
			pl.normConv = tensor(p + "ple_norm_conv.weight").Data
			pl.conv = tensor(p + "ple_conv1d.weight").Data
			if pl.key.cols != x.hc*hs || pl.value.cols != hs || len(pl.conv) != x.hc*hs*pl.kernel {
				panic("qwen4exp: PLE weights do not match the hidden width")
			}
		}
	}, nil
}
