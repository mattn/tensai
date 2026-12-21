// Package tokenizer loads Hugging Face tokenizer.json files and implements
// the byte-level BPE family they describe — the tokenizers of GPT-2,
// Llama 3, Qwen, and most other published byte-level models — with no
// dependencies.
//
// The pre-tokenization patterns these models use need lookahead and inline
// case-insensitive groups that regexp cannot express, so the two patterns
// that exist in the wild — the GPT-2 split and the cl100k-style split —
// are implemented as hand-written scanners; a tokenizer.json with any
// other pattern is rejected rather than silently mis-tokenized.
package tokenizer

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

type special struct {
	content string
	id      int
}

// Tokenizer encodes text to token ids and back.
type Tokenizer struct {
	vocab       map[string]int
	inverse     []string  // piece by id; "" where no id
	specials    []special // sorted longest-first
	byID        map[int]string
	ranks       map[[2]string]int
	cfg         splitConfig
	spm         bool
	spmBPE      bool // gemma4: SentencePiece normalization over BPE merges
	scores      []float32
	byteID      [256]int
	unkID       int
	spacePrefix bool
	// unigram selects the Viterbi search over scored pieces (see
	// unigram.go); fallback spells uncovered characters as byte tokens.
	unigram  bool
	fallback bool
	noPrefix bool    // no U+2581 in front of a segment (Metaspace "never")
	maxPiece int     // longest piece in bytes, the search's reach
	unkScore float64 // what an uncovered character costs
	byteEnc  [256]rune
	byteDec  map[rune]byte
	cache    map[string][]int
	// plamo selects PLaMo's search (see plamo.go): integer costs per
	// piece, and the thresholds that fence off runs of spaces and of
	// repeated characters (0 = off).
	plamo       bool
	plamoCost   []int64
	plamoSpaces int
	plamoRepeat int
	// ignoreMerges takes a pre-token whole when the vocabulary has it,
	// before any merge is tried (HF's BPE ignore_merges, Qwen4).
	ignoreMerges bool
}

// SetIgnoreMerges makes a pre-token that is itself a vocabulary entry
// encode as that entry, whatever the merges would have made of it, as a
// BPE model with ignore_merges does.
func (t *Tokenizer) SetIgnoreMerges(on bool) {
	t.ignoreMerges = on
	clear(t.cache)
}

// splitConfig selects between the two pre-tokenization scanners.
type splitConfig struct {
	ciContractions bool // (?i:'s|'t|...) instead of case-sensitive
	letterPrefix   bool // [^\r\n\p{L}\p{N}]? before letters instead of " ?"
	maxDigits      int  // 0: gpt2's " ?\p{N}+"; else \p{N}{1,maxDigits}
	newlineRuns    bool // punct tail [\r\n]* and the \s*[\r\n]+ alternative
	// individualDigits models HF's Digits(individual_digits) pre-tokenizer
	// running before the ByteLevel split (SmolLM2 and friends): every digit
	// is its own pre-token, so a digit never absorbs a preceding space, and
	// whitespace running into a digit behaves as if at end of text.
	individualDigits bool
	// caseWords selects o200k's case-aware word alternatives: a run from
	// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] then one from
	// [\p{Ll}\p{Lm}\p{Lo}\p{M}], with contractions attaching as a
	// suffix instead of splitting on their own.
	//
	// llama.cpp spells these classes as "any letter but ASCII a-z" and
	// "any letter but ASCII A-Z", which agrees for Latin and for the
	// unicased scripts but drops \p{M}: a combining mark ends the run
	// instead of continuing it, so "नमस्ते" splits mid-word. NFC keeps
	// those marks in Devanagari, Thai, and Hebrew, so the categories are
	// what the models were actually trained on and what this implements.
	caseWords bool
	// punctSlash admits '/' into the punctuation run's newline tail
	// (o200k's "[\r\n/]*").
	punctSlash bool
	// letterMarks widens the letter run from \p{L}+ to
	// (?:\p{L}|\p{M}|\u200C|\u200D)+ (K2-Horizon): combining marks and
	// the zero-width joiners stay inside a word instead of ending it,
	// which is what keeps Arabic, Devanagari and emoji sequences whole.
	letterMarks bool
	// markWords widens the letter run to [\p{L}\p{M}]+ (Qwen3.5): the
	// combining marks stay in the word, the joiners do not.
	markWords bool
}

var (
	gpt2Config   = splitConfig{}
	cl100kConfig = splitConfig{ciContractions: true, letterPrefix: true, maxDigits: 3, newlineRuns: true}
	o200kConfig  = splitConfig{ciContractions: true, letterPrefix: true, maxDigits: 3, newlineRuns: true, caseWords: true, punctSlash: true}
	// K2-Horizon: cl100k's split with marks and joiners kept in the word.
	k2Config = splitConfig{ciContractions: true, letterPrefix: true, maxDigits: 3, newlineRuns: true, letterMarks: true}
)

// jsonFile mirrors the subset of tokenizer.json this package understands.
type jsonFile struct {
	AddedTokens []struct {
		ID      int    `json:"id"`
		Content string `json:"content"`
	} `json:"added_tokens"`
	Normalizer   json.RawMessage `json:"normalizer"`
	PreTokenizer json.RawMessage `json:"pre_tokenizer"`
	Model        struct {
		Type   string          `json:"type"`
		Vocab  json.RawMessage `json:"vocab"`
		Merges json.RawMessage `json:"merges"`
		// Unigram's: the unknown piece and whether characters no
		// piece covers fall back to byte tokens.
		UnkID        *int `json:"unk_id"`
		ByteFallback bool `json:"byte_fallback"`
		// BPE's: encode a pre-token whole when it is in the vocab,
		// before applying merges (tiktoken-style models like Muse Glimmer).
		IgnoreMerges bool `json:"ignore_merges"`
	} `json:"model"`
}

type preTok struct {
	Type             string          `json:"type"`
	UseRegex         *bool           `json:"use_regex"`
	IndividualDigits *bool           `json:"individual_digits"`
	Pretokenizers    json.RawMessage `json:"pretokenizers"`
	Pattern          struct {
		Regex string `json:"Regex"`
	} `json:"pattern"`
}

// Load reads a tokenizer.json file.
func Load(path string) (*Tokenizer, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	t, err := Parse(raw)
	if err != nil {
		return nil, err
	}
	// Some checkpoints list part of their added tokens only in the
	// tokenizer_config.json beside it -- Qwen2-Audio's audio markers
	// among them -- and transformers reads both, so this does too.
	if raw, err := os.ReadFile(filepath.Join(filepath.Dir(path), "tokenizer_config.json")); err == nil {
		t.addConfigTokens(raw)
	}
	return t, nil
}

// addConfigTokens adds the added_tokens_decoder entries tokenizer.json
// left out. A config that does not parse adds nothing: the file is only
// consulted for what it may add.
func (t *Tokenizer) addConfigTokens(raw []byte) {
	var cfg struct {
		Added map[string]struct {
			Content string `json:"content"`
		} `json:"added_tokens_decoder"`
	}
	if json.Unmarshal(raw, &cfg) != nil {
		return
	}
	n := len(t.specials)
	for key, at := range cfg.Added {
		id, err := strconv.Atoi(key)
		if err != nil || at.Content == "" {
			continue
		}
		if _, ok := t.byID[id]; ok {
			continue
		}
		if _, ok := t.vocab[at.Content]; ok {
			continue
		}
		t.specials = append(t.specials, special{content: at.Content, id: id})
		t.byID[id] = at.Content
	}
	if len(t.specials) != n {
		sortSpecials(t)
	}
}

// AddedToken is a token matched verbatim in the input, the way a chat
// template's turn markers are.
type AddedToken struct {
	ID      int
	Content string
}

// NewBPE builds a byte-level BPE tokenizer from its parts, the way a
// gguf carries them: the vocabulary, the merges as "a b" lines in rank
// order, the added tokens, and the pre_tokenizer JSON that names the
// split. Parse reaches the same constructor through tokenizer.json;
// this one skips serializing a quarter million entries to get there.
func NewBPE(vocab map[string]int, merges []string, added []AddedToken, preTokenizer json.RawMessage) (*Tokenizer, error) {
	t, err := newBPE(vocab, preTokenizer)
	if err != nil {
		return nil, err
	}
	if err := t.setMerges(merges); err != nil {
		return nil, err
	}
	t.finishBPE(added)
	return t, nil
}

// Parse builds a Tokenizer from tokenizer.json bytes.
func Parse(raw []byte) (*Tokenizer, error) {
	var f jsonFile
	if err := json.Unmarshal(raw, &f); err != nil {
		return nil, fmt.Errorf("tokenizer: parsing json: %w", err)
	}
	// A Unigram model brings its own normalizer, checked there.
	if f.Model.Type == "Unigram" {
		return parseUnigram(&f, f.Model.Vocab)
	}
	// An NFC normalizer passes through: virtually all real-world text is
	// already NFC, and canonical composition tables are not worth a
	// dependency. Callers with decomposed input can pre-normalize it.
	if len(f.Normalizer) > 0 && string(f.Normalizer) != "null" {
		var norm struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(f.Normalizer, &norm); err != nil || norm.Type != "NFC" {
			return nil, fmt.Errorf("tokenizer: unsupported normalizer %s", f.Normalizer)
		}
	}
	if f.Model.Type != "" && f.Model.Type != "BPE" {
		return nil, fmt.Errorf("tokenizer: unsupported model type %q", f.Model.Type)
	}
	var vocab map[string]int
	if err := json.Unmarshal(f.Model.Vocab, &vocab); err != nil {
		return nil, fmt.Errorf("tokenizer: parsing vocab: %w", err)
	}
	t, err := newBPE(vocab, f.PreTokenizer)
	if err != nil {
		return nil, err
	}
	t.ignoreMerges = f.Model.IgnoreMerges
	if err := t.parseMerges(f.Model.Merges); err != nil {
		return nil, err
	}
	added := make([]AddedToken, len(f.AddedTokens))
	for i, at := range f.AddedTokens {
		added[i] = AddedToken{ID: at.ID, Content: at.Content}
	}
	t.finishBPE(added)
	return t, nil
}

// newBPE is the vocabulary and the split; merges and added tokens
// follow.
func newBPE(vocab map[string]int, preTokenizer json.RawMessage) (*Tokenizer, error) {
	if len(vocab) == 0 {
		return nil, fmt.Errorf("tokenizer: empty vocab")
	}
	t := &Tokenizer{
		vocab:   vocab,
		byID:    map[int]string{},
		ranks:   map[[2]string]int{},
		byteDec: map[rune]byte{},
		cache:   map[string][]int{},
	}
	maxID := -1
	for _, id := range t.vocab {
		maxID = max(maxID, id)
	}
	t.inverse = make([]string, maxID+1)
	for s, id := range t.vocab {
		if id >= 0 {
			t.inverse[id] = s
		}
	}
	cfg, err := detectSplit(preTokenizer)
	if err != nil {
		return nil, err
	}
	t.cfg = cfg
	return t, nil
}

// finishBPE registers the added tokens and the byte-level alphabet.
func (t *Tokenizer) finishBPE(added []AddedToken) {
	for _, at := range added {
		t.specials = append(t.specials, special{content: at.Content, id: at.ID})
		t.byID[at.ID] = at.Content
	}
	sortSpecials(t)

	// bytes_to_unicode: printable bytes map to themselves, the rest to
	// 256 and up, so every byte has a visible stand-in character.
	n := 0
	for b := 0; b < 256; b++ {
		if (b >= '!' && b <= '~') || (b >= 0xa1 && b <= 0xac) || (b >= 0xae && b <= 0xff) {
			t.byteEnc[b] = rune(b)
		} else {
			t.byteEnc[b] = rune(256 + n)
			n++
		}
		t.byteDec[t.byteEnc[b]] = byte(b)
	}
}

// detectSplit maps the pre_tokenizer JSON onto one of the two known
// scanners.
func detectSplit(raw json.RawMessage) (splitConfig, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return gpt2Config, fmt.Errorf("tokenizer: missing pre_tokenizer")
	}
	var p preTok
	if err := json.Unmarshal(raw, &p); err != nil {
		return gpt2Config, fmt.Errorf("tokenizer: parsing pre_tokenizer: %w", err)
	}
	switch p.Type {
	case "ByteLevel":
		if p.UseRegex == nil || *p.UseRegex {
			return gpt2Config, nil // ByteLevel's built-in regex is the GPT-2 split
		}
		return gpt2Config, fmt.Errorf("tokenizer: ByteLevel without a split pattern")
	case "Sequence":
		var subs []json.RawMessage
		if err := json.Unmarshal(p.Pretokenizers, &subs); err != nil {
			return gpt2Config, fmt.Errorf("tokenizer: parsing pre_tokenizer sequence: %w", err)
		}
		digits := false
		for _, sub := range subs {
			var sp preTok
			if err := json.Unmarshal(sub, &sp); err != nil {
				continue
			}
			switch {
			case sp.Type == "Split" && sp.Pattern.Regex != "":
				return classifyRegex(sp.Pattern.Regex)
			case sp.Type == "Digits":
				if sp.IndividualDigits == nil || !*sp.IndividualDigits {
					return gpt2Config, fmt.Errorf("tokenizer: Digits without individual_digits is unsupported")
				}
				digits = true
			case sp.Type == "ByteLevel" && (sp.UseRegex == nil || *sp.UseRegex):
				cfg := gpt2Config
				cfg.individualDigits = digits
				return cfg, nil
			}
		}
		return gpt2Config, fmt.Errorf("tokenizer: no Split pattern in pre_tokenizer sequence")
	case "Split":
		return classifyRegex(p.Pattern.Regex)
	}
	return gpt2Config, fmt.Errorf("tokenizer: unsupported pre_tokenizer type %q", p.Type)
}

func classifyRegex(re string) (splitConfig, error) {
	switch {
	case strings.HasPrefix(re, `'s|'t|'re|'ve|'m|'ll|'d`):
		return gpt2Config, nil
	case strings.HasPrefix(re, `[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*`):
		// o200k (gpt-4o and friends), in llama.cpp's lookahead spelling.
		return o200kConfig, nil
	case strings.HasPrefix(re, `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`):
		// The same split in tiktoken's own spelling, which is what the
		// Hugging Face tokenizer.json carries for o200k_base and for
		// gpt-oss's o200k_harmony.
		return o200kConfig, nil
	case strings.HasPrefix(re, `(?i:'s|'t|'re|'ve|'m|'ll|'d)`):
		cfg := cl100kConfig
		if strings.Contains(re, `\p{N}{1,3}`) {
			cfg.maxDigits = 3
		} else {
			cfg.maxDigits = 1
		}
		// K2-Horizon's word run admits marks and zero-width joiners;
		// Qwen3.5's the marks alone.
		if strings.Contains(re, `\p{M}|\u200C|\u200D`) {
			cfg.letterMarks = true
		} else if strings.Contains(re, `[\p{L}\p{M}]+`) {
			cfg.markWords = true
		}
		return cfg, nil
	}
	return gpt2Config, fmt.Errorf("tokenizer: unsupported split pattern %q", re)
}

func (t *Tokenizer) parseMerges(raw json.RawMessage) error {
	// merges are serialized either as ["a b", ...] or [["a","b"], ...].
	var asStrings []string
	if err := json.Unmarshal(raw, &asStrings); err == nil {
		return t.setMerges(asStrings)
	}
	var asPairs [][2]string
	if err := json.Unmarshal(raw, &asPairs); err != nil {
		return fmt.Errorf("tokenizer: parsing merges: %w", err)
	}
	for rank, p := range asPairs {
		t.ranks[p] = rank
	}
	return nil
}

// setMerges ranks the merges given as "a b" lines.
func (t *Tokenizer) setMerges(lines []string) error {
	if t.ranks == nil {
		t.ranks = make(map[[2]string]int, len(lines))
	}
	for rank, line := range lines {
		parts := strings.SplitN(line, " ", 2)
		if len(parts) != 2 {
			return fmt.Errorf("tokenizer: bad merge %q", line)
		}
		t.ranks[[2]string{parts[0], parts[1]}] = rank
	}
	return nil
}

// Len reports the number of ids the tokenizer can produce, including added
// tokens.
func (t *Tokenizer) Len() int {
	if t.plamo {
		return len(t.inverse)
	}
	return len(t.vocab) + len(t.byID)
}

// ID looks up a token by its content — the way to find special tokens like
// "<|im_start|>".
func (t *Tokenizer) ID(content string) (int, bool) {
	for _, sp := range t.specials {
		if sp.content == content {
			return sp.id, true
		}
	}
	id, ok := t.vocab[content]
	return id, ok
}

// Encode turns text into token ids. Special tokens appearing verbatim in
// the text are matched as themselves.
func (t *Tokenizer) Encode(s string) []int {
	var ids []int
	for len(s) > 0 {
		// Find the earliest special token occurrence; specials are sorted
		// longest-first, so overlapping specials resolve to the longest.
		cut, cutEnd, cutID := len(s), len(s), -1
		for _, sp := range t.specials {
			if i := strings.Index(s, sp.content); i >= 0 && i < cut {
				cut, cutEnd, cutID = i, i+len(sp.content), sp.id
			}
		}
		ids = append(ids, t.encodeText(s[:cut])...)
		if cutID >= 0 {
			ids = append(ids, cutID)
		}
		s = s[cutEnd:]
	}
	return ids
}

func (t *Tokenizer) encodeText(s string) []int {
	if t.plamo {
		return t.plamoEncode(s)
	}
	if t.unigram {
		return t.unigramEncode(s, true)
	}
	if t.spmBPE {
		return t.spmBPEEncode(s)
	}
	if t.spm {
		return t.spmEncode(s)
	}
	var ids []int
	for _, word := range t.split(s) {
		var sb strings.Builder
		for _, b := range []byte(word) {
			sb.WriteRune(t.byteEnc[b])
		}
		ids = append(ids, t.bpe(sb.String())...)
	}
	return ids
}

// Decode turns token ids back into text.
func (t *Tokenizer) Decode(ids []int) string {
	if t.plamo {
		return t.plamoDecode(ids)
	}
	if t.unigram {
		return t.unigramDecode(ids, true)
	}
	if t.spm {
		return t.spmDecode(ids)
	}
	var bs []byte
	for _, id := range ids {
		if sp, ok := t.byID[id]; ok {
			bs = append(bs, sp...)
			continue
		}
		for _, r := range t.piece(id) {
			bs = append(bs, t.byteDec[r])
		}
	}
	return string(bs)
}

// EncodeAfter is Encode for text that continues a sequence ending in
// prev, -1 for none: what a chat feeds turn by turn should come out as
// the tokens of the whole conversation encoded at once. Only a Unigram
// tokenizer needs the context, since its normalizer marks the start of
// every segment and text after an ordinary token is no segment start.
func (t *Tokenizer) EncodeAfter(prev int, s string) []int {
	if !t.unigram || s == "" {
		return t.Encode(s)
	}
	if _, special := t.byID[prev]; prev < 0 || special {
		return t.Encode(s)
	}
	// Up to the first added token the text continues the sequence.
	cut := len(s)
	for _, sp := range t.specials {
		if i := strings.Index(s, sp.content); i >= 0 && i < cut {
			cut = i
		}
	}
	return append(t.unigramEncode(s[:cut], false), t.Encode(s[cut:])...)
}

// DecodeNext renders one generated token given the one before it, -1
// for the first, so that a stream of single tokens concatenates to what
// Decode makes of the whole run. Only a Unigram tokenizer needs the
// context: the space its normalizer put at the head of a segment comes
// off after an added token, not in the middle of the text.
func (t *Tokenizer) DecodeNext(prev, id int) string {
	if !t.unigram {
		return t.Decode([]int{id})
	}
	_, special := t.byID[prev]
	return t.unigramDecode([]int{id}, prev < 0 || special)
}

// bpe merges one pre-token's stand-in characters by rank.
func (t *Tokenizer) bpe(word string) []int {
	if ids, ok := t.cache[word]; ok {
		return ids
	}
	if t.ignoreMerges {
		if id, ok := t.vocab[word]; ok {
			ids := []int{id}
			t.cache[word] = ids
			return ids
		}
	}
	parts := t.bpeParts(word)
	ids := make([]int, 0, len(parts))
	for _, p := range parts {
		if id, ok := t.vocab[p]; ok {
			ids = append(ids, id)
		}
	}
	t.cache[word] = ids
	return ids
}

// bpeParts merges a run's characters by rank and returns the pieces.
func (t *Tokenizer) bpeParts(word string) []string {
	parts := make([]string, 0, len(word))
	for _, r := range word {
		parts = append(parts, string(r))
	}
	for len(parts) > 1 {
		best, bestRank := -1, int(^uint(0)>>1)
		for i := 0; i < len(parts)-1; i++ {
			if r, ok := t.ranks[[2]string{parts[i], parts[i+1]}]; ok && r < bestRank {
				best, bestRank = i, r
			}
		}
		if best < 0 {
			break
		}
		merged := parts[best] + parts[best+1]
		parts = append(parts[:best], append([]string{merged}, parts[best+2:]...)...)
	}
	return parts
}

// split reproduces the model's pre-tokenization regex with a hand-written
// scanner; alternatives are tried in the regex's order at each position.
func (t *Tokenizer) split(s string) []string {
	rs := []rune(s)
	cfg := t.cfg
	var out []string
	i := 0
	for i < len(rs) {
		// Contractions — standalone alternatives in the gpt2/cl100k
		// patterns; o200k attaches them to the word instead.
		if !cfg.caseWords && rs[i] == '\'' && i+1 < len(rs) {
			if n := matchContraction(rs[i:], cfg.ciContractions); n > 0 {
				out = append(out, string(rs[i:i+n]))
				i += n
				continue
			}
		}
		start := i
		j := i

		// Letters, with either " ?" (gpt2) or "[^\r\n\p{L}\p{N}]?"
		// (cl100k) as the optional prefix.
		pfx := j
		word := unicode.IsLetter
		if cfg.letterMarks {
			word = isWordMark
		} else if cfg.markWords {
			word = isLetterOrMark
		}
		if cfg.letterPrefix {
			if !unicode.IsLetter(rs[j]) && !unicode.IsNumber(rs[j]) && rs[j] != '\r' && rs[j] != '\n' && j+1 < len(rs) && word(rs[j+1]) {
				pfx = j + 1
			}
		} else if rs[j] == ' ' && j+1 < len(rs) && word(rs[j+1]) {
			pfx = j + 1
		}
		if pfx < len(rs) && word(rs[pfx]) {
			j = pfx
			if cfg.caseWords {
				// o200k: an uppercase-ish run (letters except ASCII a-z)
				// then a lowercase-ish one (letters except ASCII A-Z) —
				// the backtracking-free reading of its two alternatives —
				// plus an optional contraction suffix.
				for j < len(rs) && isUpperWord(rs[j]) {
					j++
				}
				for j < len(rs) && isLowerWord(rs[j]) {
					j++
				}
				if j < len(rs) && rs[j] == '\'' {
					if n := matchContraction(rs[j:], true); n > 0 {
						j += n
					}
				}
			} else {
				for j < len(rs) && word(rs[j]) {
					j++
				}
			}
			out = append(out, string(rs[start:j]))
			i = j
			continue
		}

		// Numbers: " ?\p{N}+" (gpt2) or "\p{N}{1,max}" (cl100k), unless
		// a Digits pre-tokenizer already isolated every digit.
		if cfg.individualDigits && unicode.IsNumber(rs[j]) {
			out = append(out, string(rs[j]))
			i = j + 1
			continue
		}
		if cfg.maxDigits > 0 {
			if unicode.IsNumber(rs[j]) {
				for j < len(rs) && j-start < cfg.maxDigits && unicode.IsNumber(rs[j]) {
					j++
				}
				out = append(out, string(rs[start:j]))
				i = j
				continue
			}
		} else {
			d := j
			// A digit in its own segment never absorbs a space.
			if rs[d] == ' ' && d+1 < len(rs) && unicode.IsNumber(rs[d+1]) && !cfg.individualDigits {
				d++
			}
			if d < len(rs) && unicode.IsNumber(rs[d]) {
				j = d
				for j < len(rs) && unicode.IsNumber(rs[j]) {
					j++
				}
				out = append(out, string(rs[start:j]))
				i = j
				continue
			}
		}

		// Punctuation: " ?[^\s\p{L}\p{N}]+", with "[\r\n]*" appended in
		// the cl100k pattern.
		p := j
		if rs[p] == ' ' && p+1 < len(rs) && isPunct(rs[p+1]) {
			p++
		}
		if p < len(rs) && isPunct(rs[p]) {
			j = p
			for j < len(rs) && isPunct(rs[j]) {
				j++
			}
			if cfg.newlineRuns {
				for j < len(rs) && (rs[j] == '\r' || rs[j] == '\n' || (cfg.punctSlash && rs[j] == '/')) {
					j++
				}
			}
			out = append(out, string(rs[start:j]))
			i = j
			continue
		}

		// Whitespace run [start, j).
		for j < len(rs) && unicode.IsSpace(rs[j]) {
			j++
		}
		// "\s*[\r\n]+": up to and including the last newline of the run.
		if cfg.newlineRuns {
			last := -1
			for k := start; k < j; k++ {
				if rs[k] == '\r' || rs[k] == '\n' {
					last = k
				}
			}
			if last >= 0 {
				out = append(out, string(rs[start:last+1]))
				i = last + 1
				continue
			}
		}
		// "\s+(?!\S)" then "\s+": keep the last whitespace char for the
		// following token when something follows — but not for a digit,
		// which under individualDigits sits in its own segment, leaving
		// this run at a segment end.
		if j < len(rs) && j-start > 1 && !(cfg.individualDigits && unicode.IsNumber(rs[j])) {
			j--
		}
		if j == start {
			j++
		}
		out = append(out, string(rs[start:j]))
		i = j
	}
	return out
}

var contractions = []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}

func matchContraction(rs []rune, ci bool) int {
	rest := string(rs)
	lower := rest
	if ci {
		lower = strings.ToLower(rest)
	}
	for _, c := range contractions {
		if strings.HasPrefix(lower, c) {
			return len([]rune(c))
		}
	}
	return 0
}

// o200k's word classes. \p{Lm} and \p{Lo} sit in both, so a run of
// unicased letters can be consumed by either -- the span works out the
// same, which is all pre-tokenization needs.
func isUpperWord(r rune) bool {
	return unicode.Is(unicode.Lu, r) || unicode.Is(unicode.Lt, r) || isCaselessWord(r)
}

func isLowerWord(r rune) bool {
	return unicode.Is(unicode.Ll, r) || isCaselessWord(r)
}

// isWordMark is the K2-Horizon word class: a letter, a combining mark,
// or one of the two zero-width joiners.
func isWordMark(r rune) bool {
	return unicode.IsLetter(r) || unicode.Is(unicode.M, r) || r == 0x200C || r == 0x200D
}

// isLetterOrMark is the Qwen3.5 word class: a letter or a combining mark.
func isLetterOrMark(r rune) bool {
	return unicode.IsLetter(r) || unicode.Is(unicode.M, r)
}

func isCaselessWord(r rune) bool {
	return unicode.Is(unicode.Lm, r) || unicode.Is(unicode.Lo, r) || unicode.Is(unicode.M, r)
}

// isWordRune reports whether r can open either alternative.
func isWordRune(r rune) bool { return isUpperWord(r) || isLowerWord(r) }

func isPunct(r rune) bool {
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r)
}

// sortSpecials orders special tokens longest-first so overlapping matches
// resolve to the longest.
func sortSpecials(t *Tokenizer) {
	sort.Slice(t.specials, func(i, j int) bool {
		return len(t.specials[i].content) > len(t.specials[j].content)
	})
}

// piece is the vocabulary entry for id, or "" for an id outside it.
func (t *Tokenizer) piece(id int) string {
	if id < 0 || id >= len(t.inverse) {
		return ""
	}
	return t.inverse[id]
}
