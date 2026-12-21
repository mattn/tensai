package tokenizer

import (
	"reflect"
	"testing"
)

func TestParseIgnoreMerges(t *testing.T) {
	raw := []byte(`{
		"model": {
			"type": "BPE",
			"ignore_merges": true,
			"vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4},
			"merges": ["a b"]
		},
		"pre_tokenizer": {"type": "ByteLevel", "use_regex": true}
	}`)
	tok, err := Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Encode("abc"); !reflect.DeepEqual(got, []int{4}) {
		t.Errorf("Encode(\"abc\") with ignore_merges=true = %v, want [4]", got)
	}
}
