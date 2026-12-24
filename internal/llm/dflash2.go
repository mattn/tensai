package llm

// What DFlash2 speculative decoding shares between the devices it runs
// on: the selector that picks a chain of proposals, the width that
// decides how many of them to verify, and the decoding loop. The draft
// and the target behind them are a dfDevice, Qwen4 on the GPU
// (dflash2gpu.go) or a gguf target on the CPU (dflash2cpu.go).

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"time"

	"github.com/mattn/tensai/encoding/gguf"
)

// dfDevice is a DFlash2 draft and the target it drafts for, with their
// caches. Where a method returns logits, greedy asks for each row's
// largest token instead, one value a row.
type dfDevice interface {
	// propose forecasts the block after anchor at pos: its proposals and
	// the draft's confidence in each.
	propose(anchor, pos int) ([]int, []float64)
	// plain feeds the target one token and returns its next logits.
	plain(token, pos int, greedy bool) []float32
	// check runs the target over a block and returns every row's logits.
	// The rows count for nothing until keep.
	check(block []int, pos int, greedy bool) []float32
	// keep commits the first n rows of the block just checked at pos and
	// drops the rest.
	keep(pos, n int)
}

// dfDecoder drafts and verifies on a dfDevice.
type dfDecoder struct {
	dev   dfDevice
	block int // the draft's block: an anchor and block-1 proposals
	nCtx  int
	width adaptiveWidth
	// How long the last generate took, and the rounds it drafted.
	decode time.Duration
	rounds int
	es     []float64 // nucleusProb's scratch
}

// dfSelector scores a block's candidates by the pair: bfloat16 rows of
// rank values a token, one table for the token before and one for the
// candidate.
type dfSelector struct {
	pred, succ []byte
	rank, topK int
}

// newDFSelector reads a draft's selector tables. They are used as BF16;
// a file that quantized them gets them widened back.
func newDFSelector(f *gguf.File, rank, topK int) (*dfSelector, error) {
	s := &dfSelector{rank: rank, topK: topK}
	for name, tab := range map[string]*[]byte{
		"selector_predecessor.weight": &s.pred,
		"selector_successor.weight":   &s.succ,
	} {
		typ, raw, err := f.RawTensor(name)
		if err != nil {
			return nil, err
		}
		if typ != "BF16" {
			t, err := f.Tensor(name)
			if err != nil {
				return nil, err
			}
			raw = make([]byte, 2*len(t.Data))
			for i, v := range t.Data {
				b := math.Float32bits(v)
				b += 0x7fff + b>>16&1 // round to nearest, ties to even
				binary.LittleEndian.PutUint16(raw[2*i:], uint16(b>>16))
			}
		}
		*tab = raw
	}
	return s, nil
}

// walk picks a candidate greedily for each row of list, which holds topK
// (token, logit) pairs a row, and of gate: candidate c after token prev
// scores its logit plus pred[prev] . gate . succ[c]. It appends the picks
// to out and each pick's probability among the candidates to conf.
func (d *dfSelector) walk(prev int, list, gate []float32, out []int, conf []float64) ([]int, []float64) {
	rowOf := func(tab []byte, id int) []byte { return tab[id*d.rank*2 : (id+1)*d.rank*2] }
	bf := func(b []byte, r int) float32 {
		return math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[r*2:])) << 16)
	}
	cond := make([]float32, d.rank)
	scores := make([]float32, d.topK)
	for i := 0; i < len(gate)/d.rank; i++ {
		g := gate[i*d.rank : (i+1)*d.rank]
		pr := rowOf(d.pred, prev)
		for r := range cond {
			cond[r] = bf(pr, r) * g[r]
		}
		best, bestScore := -1, float32(math.Inf(-1))
		for c := range scores {
			e := list[(i*d.topK+c)*2:]
			id := int(e[0])
			sr := rowOf(d.succ, id)
			s := e[1]
			for r := range cond {
				s += cond[r] * bf(sr, r)
			}
			scores[c] = s
			if s > bestScore {
				best, bestScore = id, s
			}
		}
		var z float64
		for _, s := range scores {
			z += math.Exp(float64(s - bestScore))
		}
		conf = append(conf, 1/z)
		out = append(out, best)
		prev = best
	}
	return out, conf
}

// generate decodes after a context of pos tokens whose last logits are
// lg: it samples at temp (greedy at 0) and topP, the draft proposing
// blocks the target verifies, until isEnd, limit tokens, the context or
// emit says stop. Verification under sampling is the exact rule for a
// draft that proposes one token a position: a proposal x is kept with
// the target's probability of x, and a rejected one is replaced by a draw
// from the target's distribution without it.
//
// It returns why it stopped -- stop, length or abort -- and the token
// that ended it when that token has not been fed (an end marker, or the
// last one emitted), -1 otherwise; the context then holds pos tokens.
func (d *dfDecoder) generate(lg []float32, pos, limit int, temp, topP float64, rng *rand.Rand,
	isEnd func(int) bool, emit func(int) bool) (finish string, pending, end int) {
	nCtx, greedy := d.nCtx, temp <= 0
	d.rounds = 0
	d.width.reset(!greedy)
	start := time.Now()
	defer func() { d.decode = time.Since(start) }()
	anchor := sample(lg, temp, topP, rng)
	pick := func(out []float32) int {
		if greedy {
			return int(out[len(out)-1])
		}
		return sample(out, temp, topP, rng)
	}
	gen := 0
	for {
		// anchor is chosen but not yet fed, at position pos.
		if isEnd(anchor) {
			return "stop", anchor, pos
		}
		if gen >= limit || pos >= nCtx-1 {
			return "length", -1, pos
		}
		if !emit(anchor) {
			return "abort", -1, pos
		}
		gen++
		if gen >= limit {
			return "length", anchor, pos
		}
		if d.width.plainFor > 0 || pos+d.block > nCtx-1 {
			// Drafting has been losing to plain steps, or the block would
			// run past the context: take one step.
			anchor = pick(d.dev.plain(anchor, pos, greedy))
			pos++
			if d.width.plainFor > 0 {
				d.width.plainFor--
			}
			continue
		}
		props, conf := d.dev.propose(anchor, pos)
		props = props[:d.width.choose(conf)]
		block := append([]int{anchor}, props...)
		good, next := 0, -1
		if greedy {
			am := d.dev.check(block, pos, true)
			for good < len(props) && props[good] == int(am[good]) {
				good++
			}
			next = int(am[good])
		} else {
			all := d.dev.check(block, pos, false)
			V := len(all) / len(block)
			for ; good < len(props); good++ {
				row := all[good*V : (good+1)*V]
				x := props[good]
				px := nucleusProb(row, x, temp, topP, &d.es)
				if rng.Float64() < px {
					continue
				}
				// Rejected: a draw from the target's distribution without
				// x, by drawing again until it is not x where that is
				// likely to come soon, and from the whole distribution
				// otherwise.
				if px < 0.5 {
					for next = sample(row, temp, topP, rng); next == x; next = sample(row, temp, topP, rng) {
					}
				} else if px < 1 {
					p := sampleDistribution(row, temp, topP)
					p[x] = 0
					for i := range p {
						p[i] /= 1 - px
					}
					next = drawDistribution(p, rng)
				} else {
					next = sample(row, 0, 1, rng)
				}
				break
			}
			if next < 0 {
				next = sample(all[good*V:(good+1)*V], temp, topP, rng)
			}
		}
		d.width.observe(good)
		d.width.observeRound(1 + good)
		d.rounds++
		// What the round keeps stops at an end marker and at the limit.
		keep, stop := good, ""
		for i, t := range props[:good] {
			if isEnd(t) {
				keep, stop = i+1, "stop"
				break
			}
			if gen+i+1 >= limit {
				keep, stop = i+1, "length"
				break
			}
		}
		d.dev.keep(pos, 1+keep)
		pos += 1 + keep
		for _, t := range props[:keep] {
			if isEnd(t) {
				return "stop", -1, pos
			}
			if !emit(t) {
				return "abort", -1, pos
			}
			gen++
		}
		if stop != "" {
			return stop, -1, pos
		}
		anchor = next
	}
}

// adaptiveWidth picks how many of a block's proposals to verify: it
// learns how often a proposal of a given confidence is accepted and takes
// the width that makes the most tokens for a round's modeled cost. The
// costs are a fixed model rather than timings, so that a decode does not
// change with the machine's load: the width decides how the verify pass
// batches its rows, and with it the summing order and near ties.
type adaptiveWidth struct {
	costs      dfCosts
	hits, seen [8]float64
	rounds     int
	sel        []float64
	// Tokens a unit of modeled cost while drafting, and how many plain
	// steps to take before drafting again.
	draftRate         float64
	plainFor, backoff int
	// What sampling adds on the host, zero for a greedy decode: a
	// proposal's probability for each row checked, and a draw a round.
	nucleus, sample float64
}

// dfCosts is what a device's work costs, in any one unit.
type dfCosts struct {
	verify []float64 // a target pass by its rows (index rows-1)
	draft  float64   // a round's drafting, its commit and injection
	// What sampling adds on the host: the target's probability of one
	// proposal, and one draw.
	nucleus, sample float64
	// How many rounds verify every proposal, to learn from, before the
	// width is chosen.
	warm int
}

// cost is a round's modeled cost when it verifies n proposals and checks
// checked of their rows.
func (w *adaptiveWidth) cost(n int, checked float64) float64 {
	return w.costs.draft + w.costs.verify[n] + w.nucleus*checked + w.sample
}

// plainCost is a plain step's modeled cost.
func (w *adaptiveWidth) plainCost() float64 { return w.costs.verify[0] + w.sample }

// reset forgets the pace of the last decode; what it learned of the
// proposals' acceptance stays. sampling says whether the decode ahead
// samples, which costs a round more.
func (w *adaptiveWidth) reset(sampling bool) {
	w.draftRate, w.plainFor, w.backoff = 0, 0, 0
	w.nucleus, w.sample = 0, 0
	if sampling {
		w.nucleus, w.sample = w.costs.nucleus, w.costs.sample
	}
}

// observeRound learns a drafted round's rate, and backs off to plain
// steps while they would be faster.
func (w *adaptiveWidth) observeRound(tokens int) {
	r := float64(tokens) / w.cost(len(w.sel), float64(min(tokens, len(w.sel))))
	if w.draftRate == 0 {
		w.draftRate = r
	} else {
		w.draftRate = 0.8*w.draftRate + 0.2*r
	}
	if w.rounds < 8 {
		return
	}
	if w.draftRate < 0.95/w.plainCost() {
		w.backoff = min(max(2*w.backoff, 4), 64)
		w.plainFor = w.backoff
	} else {
		w.backoff = 0
	}
}

func (w *adaptiveWidth) bucket(p float64) int { return min(int(p*8), 7) }

func (w *adaptiveWidth) choose(conf []float64) int {
	count := len(conf)
	if w.rounds >= w.costs.warm {
		survival, expected := 1.0, 1.0
		best := 1 / w.cost(0, 0)
		count = 0
		for i, p := range conf {
			b := w.bucket(p)
			// Rows checked: every one a rejection has not cut off yet.
			checked := expected
			survival *= (w.hits[b] + 6*p) / (w.seen[b] + 6)
			expected += survival
			if r := expected / w.cost(i+1, checked); r > best {
				best, count = r, i+1
			}
		}
	}
	w.sel = append(w.sel[:0], conf[:count]...)
	return count
}

// observe learns from a round that accepted accepted of the proposals
// choose let through.
func (w *adaptiveWidth) observe(accepted int) {
	n := len(w.sel)
	w.rounds++
	for i := range w.hits {
		w.hits[i] *= 0.97
		w.seen[i] *= 0.97
	}
	// After the first rejection the later rows had another history.
	for i, p := range w.sel[:min(accepted+1, n)] {
		b := w.bucket(p)
		w.seen[b]++
		if i < accepted {
			w.hits[b]++
		}
	}
}
