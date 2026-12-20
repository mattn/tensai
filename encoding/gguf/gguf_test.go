package gguf

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// writer builds a synthetic GGUF file for the tests.
type writer struct{ buf bytes.Buffer }

func (w *writer) u32(v uint32)  { binary.Write(&w.buf, binary.LittleEndian, v) }
func (w *writer) u64(v uint64)  { binary.Write(&w.buf, binary.LittleEndian, v) }
func (w *writer) f32(v float32) { w.u32(math.Float32bits(v)) }
func (w *writer) str(s string)  { w.u64(uint64(len(s))); w.buf.WriteString(s) }

// f32to16 is enough of a half encoder for the values the tests use.
func f32to16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16(bits>>16) & 0x8000
	exp := int32(bits>>23&0xff) - 127 + 15
	mant := bits >> 13 & 0x3ff
	if f == 0 {
		return sign
	}
	return sign | uint16(exp)<<10 | uint16(mant)
}

func buildTestFile(t *testing.T) []byte {
	t.Helper()
	var w writer
	w.u32(0x46554747) // GGUF
	w.u32(3)
	w.u64(6) // tensors
	w.u64(8) // metadata keys

	w.str("general.architecture")
	w.u32(8)
	w.str("llama")
	w.str("general.alignment")
	w.u32(4) // u32
	w.u32(64)
	w.str("llama.block_count")
	w.u32(4)
	w.u32(12)
	w.str("llama.rope.freq_base")
	w.u32(6)
	w.f32(10000)
	w.str("tokenizer.ggml.tokens")
	w.u32(9) // array of strings
	w.u32(8)
	w.u64(3)
	w.str("<s>")
	w.str("a")
	w.str("b")
	w.str("flag")
	w.u32(7) // bool
	w.buf.WriteByte(1)
	w.str("llama.feed_forward_length")
	w.u32(9) // array of u32
	w.u32(4)
	w.u64(3)
	w.u32(6144)
	w.u32(6144)
	w.u32(12288)
	w.str("llama.attention.sliding_window_pattern")
	w.u32(9) // array of bool
	w.u32(7)
	w.u64(2)
	w.buf.WriteByte(1)
	w.buf.WriteByte(0)

	// Tensor directory: offsets are relative to the aligned data section
	// and themselves aligned.
	type td struct {
		name       string
		dims       []uint64 // ne order: fastest first
		typ        uint32
		byteLength int64
	}
	tds := []td{
		{"f32t", []uint64{4, 2}, typeF32, 8 * 4},
		{"f16t", []uint64{4}, typeF16, 4 * 2},
		{"bf16t", []uint64{2}, typeBF16, 2 * 2},
		{"q8t", []uint64{32}, typeQ8_0, 34},
		{"q4t", []uint64{32}, typeQ4_0, 18},
		{"q41t", []uint64{32}, typeQ4_1, 20},
	}
	off := int64(0)
	offsets := make([]int64, len(tds))
	for i, d := range tds {
		offsets[i] = off
		w.str(d.name)
		w.u32(uint32(len(d.dims)))
		for _, n := range d.dims {
			w.u64(n)
		}
		w.u32(d.typ)
		w.u64(uint64(off))
		off = (off + d.byteLength + 63) &^ 63
	}

	// Pad to the 64-byte alignment the metadata declares.
	for w.buf.Len()%64 != 0 {
		w.buf.WriteByte(0)
	}
	data := w.buf.Len()

	// f32t: 0..7 as [2][4] row-major (ne (4,2) reversed).
	for i := 0; i < 8; i++ {
		w.f32(float32(i))
	}
	pad := func() {
		for (w.buf.Len()-data)%64 != 0 {
			w.buf.WriteByte(0)
		}
	}
	pad()
	for _, v := range []float32{1, -2, 0.5, 0} {
		binary.Write(&w.buf, binary.LittleEndian, f32to16(v))
	}
	pad()
	binary.Write(&w.buf, binary.LittleEndian, uint16(0x3FC0)) // bf16 1.5
	binary.Write(&w.buf, binary.LittleEndian, uint16(0xBF80)) // bf16 -1
	pad()
	// q8t: scale 0.5, values -16..15.
	binary.Write(&w.buf, binary.LittleEndian, f32to16(0.5))
	for i := 0; i < 32; i++ {
		w.buf.WriteByte(byte(int8(i - 16)))
	}
	pad()
	// q4t: scale 2, nibbles i%16 (low half of block) and 15-i%16 (high).
	binary.Write(&w.buf, binary.LittleEndian, f32to16(2))
	for i := 0; i < 16; i++ {
		w.buf.WriteByte(byte(i) | byte(15-i)<<4)
	}
	pad()
	// q41t: scale 0.25, min -1, nibble i for both halves.
	binary.Write(&w.buf, binary.LittleEndian, f32to16(0.25))
	binary.Write(&w.buf, binary.LittleEndian, f32to16(-1))
	for i := 0; i < 16; i++ {
		w.buf.WriteByte(byte(i) | byte(i)<<4)
	}
	return w.buf.Bytes()
}

func TestReadSynthetic(t *testing.T) {
	f, err := NewFile(bytes.NewReader(buildTestFile(t)))
	if err != nil {
		t.Fatal(err)
	}

	if arch, _ := f.String("general.architecture"); arch != "llama" {
		t.Fatalf("architecture: %q", arch)
	}
	if n, _ := f.Int("llama.block_count"); n != 12 {
		t.Fatalf("block_count: %d", n)
	}
	if v, _ := f.Float("llama.rope.freq_base"); v != 10000 {
		t.Fatalf("freq_base: %v", v)
	}
	if b, ok := f.KV("flag"); !ok || b != true {
		t.Fatalf("flag: %v %v", b, ok)
	}
	toks, _ := f.KV("tokenizer.ggml.tokens")
	if arr, ok := toks.([]string); !ok || len(arr) != 3 || arr[0] != "<s>" || arr[2] != "b" {
		t.Fatalf("tokens: %v", toks)
	}

	if got := f.Ints("llama.feed_forward_length"); len(got) != 3 || got[0] != 6144 || got[2] != 12288 {
		t.Fatalf("feed_forward_length: %v", got)
	}
	if got := f.Bools("llama.attention.sliding_window_pattern"); len(got) != 2 || !got[0] || got[1] {
		t.Fatalf("sliding_window_pattern: %v", got)
	}
	if f.Ints("llama.block_count") != nil || f.Bools("tokenizer.ggml.tokens") != nil {
		t.Fatal("a non-array or wrongly typed key produced an array")
	}

	typ, shape, ok := f.Info("f32t")
	if !ok || typ != "F32" || len(shape) != 2 || shape[0] != 2 || shape[1] != 4 {
		t.Fatalf("f32t info: %v %v %v", typ, shape, ok)
	}

	ft, err := f.Tensor("f32t")
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range ft.Data {
		if v != float32(i) {
			t.Fatalf("f32t[%d] = %v", i, v)
		}
	}

	// A row range reads one slice of the leading axis without touching the
	// rest, which is how a per-layer embedding table is read a token at a
	// time instead of all at once.
	row, err := f.TensorRows("f32t", 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got := row.Shape; len(got) != 2 || got[0] != 1 || got[1] != 4 {
		t.Fatalf("row shape = %v", got)
	}
	for i, v := range row.Data {
		if v != float32(4+i) {
			t.Fatalf("row[%d] = %v", i, v)
		}
	}
	if _, err := f.TensorRows("f32t", 1, 0); err == nil {
		t.Fatal("reversed row range accepted")
	}

	half, err := f.Tensor("f16t")
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{1, -2, 0.5, 0} {
		if half.Data[i] != want {
			t.Fatalf("f16t[%d] = %v want %v", i, half.Data[i], want)
		}
	}

	bf, err := f.Tensor("bf16t")
	if err != nil {
		t.Fatal(err)
	}
	if bf.Data[0] != 1.5 || bf.Data[1] != -1 {
		t.Fatalf("bf16t = %v", bf.Data)
	}

	q8, err := f.Tensor("q8t")
	if err != nil {
		t.Fatal(err)
	}
	for i := range q8.Data {
		if want := 0.5 * float32(i-16); q8.Data[i] != want {
			t.Fatalf("q8t[%d] = %v want %v", i, q8.Data[i], want)
		}
	}

	q4, err := f.Tensor("q4t")
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 16; i++ {
		if want := 2 * float32(i-8); q4.Data[i] != want {
			t.Fatalf("q4t[%d] = %v want %v", i, q4.Data[i], want)
		}
		if want := 2 * float32(15-i-8); q4.Data[16+i] != want {
			t.Fatalf("q4t[%d] = %v want %v", 16+i, q4.Data[16+i], want)
		}
	}

	q41, err := f.Tensor("q41t")
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 16; i++ {
		want := 0.25*float32(i) - 1
		if q41.Data[i] != want || q41.Data[16+i] != want {
			t.Fatalf("q41t[%d] = %v/%v want %v", i, q41.Data[i], q41.Data[16+i], want)
		}
	}

	if _, err := f.Tensor("missing"); err == nil {
		t.Fatal("expected error for a missing tensor")
	}
}

func TestBadInput(t *testing.T) {
	if _, err := NewFile(bytes.NewReader([]byte("nope"))); err == nil {
		t.Fatal("expected error for a bad magic")
	}
	var w writer
	w.u32(0x46554747)
	w.u32(1) // unsupported version
	w.u64(0)
	w.u64(0)
	if _, err := NewFile(bytes.NewReader(w.buf.Bytes())); err == nil {
		t.Fatal("expected error for version 1")
	}

	// An unsupported tensor encoding surfaces at Tensor, not Open.
	w = writer{}
	w.u32(0x46554747)
	w.u32(3)
	w.u64(1)
	w.u64(0)
	w.str("kq")
	w.u32(1)
	w.u64(256)
	w.u32(34) // TQ1_0: real but not decoded here
	w.u64(0)
	f, err := NewFile(bytes.NewReader(w.buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if typ, _, _ := f.Info("kq"); typ != "type34" {
		t.Fatalf("info: %q", typ)
	}
	if _, err := f.Tensor("kq"); err == nil {
		t.Fatal("expected error for TQ1_0")
	}
}

// A big tensor decodes on several workers, one block range each. The
// answer has to be the one the single-threaded walk gives, for every
// encoding the reader knows.
func TestParallelDequantMatchesSerial(t *testing.T) {
	f, err := NewFile(bytes.NewReader(buildTestFile(t)))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range f.Names() {
		was := parallelDequantMin
		parallelDequantMin = 1 << 30 // serial
		serial, err := f.Tensor(name)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		parallelDequantMin = 1 // every block range its own chunk
		split, err := f.Tensor(name)
		parallelDequantMin = was
		if err != nil {
			t.Fatalf("%s split: %v", name, err)
		}
		if len(serial.Data) != len(split.Data) {
			t.Fatalf("%s: %d values serial, %d split", name, len(serial.Data), len(split.Data))
		}
		for i := range serial.Data {
			if serial.Data[i] != split.Data[i] {
				t.Fatalf("%s[%d] = %v serial, %v split", name, i, serial.Data[i], split.Data[i])
			}
		}
	}
}

// The ternary decoders against blocks packed the reference way: every
// trit lands where the reference quantizer put it, and the scale reads.
func TestDecodeTernary(t *testing.T) {
	var w [128]int8
	for i := range w {
		w[i] = int8((i*7+3)%3) - 1
	}
	// PTQ1_0, packed as quantize_row_ptq1_0_ref does.
	blk := make([]byte, 28)
	x := w[:]
	j := 0
	for _, c := range []int{32, 16, 8} {
		for ; j+c <= 24; j += c {
			for m := 0; m < c; m++ {
				q := 0
				for n := 0; n < 5; n++ {
					q = q*3 + int(x[m+n*c]) + 1
				}
				blk[j+m] = byte((q*256 + 242) / 243)
			}
			x = x[5*c:]
		}
	}
	for h := 0; h < 2; h++ {
		q := 0
		for m := 0; m < 4; m++ {
			q = q*3 + int(x[h+m*2]) + 1
		}
		q *= 3
		blk[24+h] = byte((q*256 + 242) / 243)
	}
	binary.LittleEndian.PutUint16(blk[26:], 0x3C00) // 1.0
	var got [128]int8
	if s := DecodePTQ1_0(blk, &got); s != 1 {
		t.Fatalf("PTQ1_0 scale %v", s)
	}
	if got != w {
		t.Fatalf("PTQ1_0 decoded\n%v\nwant\n%v", got, w)
	}
	// PQ2_0.
	blk = make([]byte, 34)
	binary.LittleEndian.PutUint16(blk, 0x4000) // 2.0
	for i, v := range w {
		blk[2+i/4] |= byte(v+1) << (2 * uint(i%4))
	}
	if s := DecodePQ2_0(blk, &got); s != 2 {
		t.Fatalf("PQ2_0 scale %v", s)
	}
	if got != w {
		t.Fatalf("PQ2_0 decoded %v", got)
	}
}

// The IQ1 decoders against hand-packed blocks: indices split across the
// low byte and the high bits, the odd sub-scales, the delta signs, and
// IQ1_M's super-scale assembled from the scale words' top nibbles.
func TestDecodeIQ1(t *testing.T) {
	check := func(name string, got, want []float32) {
		t.Helper()
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s[%d] = %v, want %v", name, i, got[i], want[i])
			}
		}
	}
	fill := func(dst []float32, v float32) {
		for i := range dst {
			dst[i] = v
		}
	}

	// IQ1_S, d = 0.5.
	blk := make([]byte, 50)
	binary.LittleEndian.PutUint16(blk, 0x3800)
	// Sub-block 0: sub-scale 2 (dl = 2.5), delta +, groups 2 and 3 take
	// high bits 7.
	binary.LittleEndian.PutUint16(blk[34:], 2<<12|7<<6|7<<9)
	blk[2], blk[3], blk[4], blk[5] = 0x00, 0x01, 0xff, 0xfe
	// Sub-block 1: sub-scale 0 (dl = 0.5), delta -.
	binary.LittleEndian.PutUint16(blk[36:], 0x8000)
	want := make([]float32, 256)
	fill(want[0:8], -2.1875)  // entry 0: all -1
	fill(want[8:16], -2.1875) // entry 1: +1 then -1s
	want[8] = 2.8125
	fill(want[16:24], 2.8125) // entry 2047: all +1
	fill(want[24:32], 2.8125) // entry 2046: -1 then +1s
	want[24] = -2.1875
	fill(want[32:64], -0.5625)
	fill(want[64:], -0.4375)
	got := make([]float32, 256)
	if err := dequantBlocks(typeIQ1_S, "s", got, blk, 256); err != nil {
		t.Fatal(err)
	}
	check("IQ1_S", got, want)

	// IQ1_M, d = 1.0 (0x3C00) spread over the scale words' top nibbles.
	blk = make([]byte, 56)
	binary.LittleEndian.PutUint16(blk[48:], 1|2<<3) // block 0: dl1 = 3, dl2 = 5
	binary.LittleEndian.PutUint16(blk[52:], 0xC000)
	binary.LittleEndian.PutUint16(blk[54:], 0x3000)
	blk[32] = 0x07 | 0x80 // group 0 high bits 7; group 1 delta -
	blk[0], blk[1], blk[2], blk[3] = 0xff, 0x00, 0x01, 0x00
	want = make([]float32, 256)
	fill(want[0:8], 3.375)
	fill(want[8:16], -3.375)
	fill(want[16:24], -4.375)
	want[16] = 5.625
	fill(want[24:32], -4.375)
	fill(want[32:], -0.875)
	if err := dequantBlocks(typeIQ1_M, "m", got, blk, 256); err != nil {
		t.Fatal(err)
	}
	check("IQ1_M", got, want)
}

// shardFile builds one shard of a split checkpoint holding a single F32
// vector named name.
func shardFile(no, count uint16, name string, vals []float32) []byte {
	var w writer
	w.u32(0x46554747)
	w.u32(3)
	w.u64(1) // tensors
	w.u64(2) // metadata keys
	w.str("split.no")
	w.u32(2) // u16
	binary.Write(&w.buf, binary.LittleEndian, no)
	w.str("split.count")
	w.u32(2)
	binary.Write(&w.buf, binary.LittleEndian, count)
	w.str(name)
	w.u32(1)
	w.u64(uint64(len(vals)))
	w.u32(0) // F32
	w.u64(0)
	for w.buf.Len()%32 != 0 {
		w.buf.WriteByte(0)
	}
	for _, v := range vals {
		w.f32(v)
	}
	return w.buf.Bytes()
}

// A split checkpoint opens from its first shard and serves every
// shard's tensors as one file.
func TestOpenSplit(t *testing.T) {
	dir := t.TempDir()
	for i, s := range [][]byte{
		shardFile(0, 2, "a", []float32{1, 2}),
		shardFile(1, 2, "b", []float32{3, 4, 5}),
	} {
		name := filepath.Join(dir, fmt.Sprintf("m-%05d-of-00002.gguf", i+1))
		if err := os.WriteFile(name, s, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	f, err := Open(filepath.Join(dir, "m-00001-of-00002.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if got := f.Names(); len(got) != 2 || got[0] != "a" || got[1] != "b" {
		t.Fatalf("names %v", got)
	}
	b, err := f.Tensor("b")
	if err != nil {
		t.Fatal(err)
	}
	if b.Data[0] != 3 || b.Data[2] != 5 {
		t.Errorf("b read %v", b.Data)
	}
	if _, err := Open(filepath.Join(dir, "m-00002-of-00002.gguf")); err == nil {
		t.Error("opening the second shard on its own was accepted")
	}
}
