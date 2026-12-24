package llm

import (
	"encoding/binary"
	"math/rand/v2"
	"testing"

	"github.com/mattn/tensai/quant"
)

// q4kBlocks builds random Q4_K blocks; shared repeats each block's first
// scale and min over its eight sub-groups.
func q4kBlocks(rng *rand.Rand, n int, shared bool) []byte {
	raw := make([]byte, n*144)
	for b := range n {
		blk := raw[b*144:]
		binary.LittleEndian.PutUint16(blk, uint16(0x1400+rng.IntN(0x800)))
		binary.LittleEndian.PutUint16(blk[2:], uint16(0x1400+rng.IntN(0x800)))
		var sc, mn [8]byte
		for i := range sc {
			sc[i], mn[i] = byte(rng.IntN(64)), byte(rng.IntN(64))
			if shared {
				sc[i], mn[i] = sc[0], mn[0]
			}
		}
		for i := range 4 {
			blk[4+i] = sc[i] | sc[i+4]>>4<<6
			blk[8+i] = mn[i] | mn[i+4]>>4<<6
			blk[12+i] = sc[i+4]&15 | mn[i+4]<<4
		}
		for i := 16; i < 144; i++ {
			blk[i] = byte(rng.IntN(256))
		}
	}
	return raw
}

func TestQ4KShared(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 256))
	raw := q4kBlocks(rng, 200, true)
	if !q4kShared(raw) {
		t.Fatal("blocks of one scale and min were not recognized")
	}
	if q4kShared(q4kBlocks(rng, 200, false)) {
		t.Fatal("blocks of mixed scales were taken as shared")
	}
	// Any one bit of the last block's pairs makes it mixed.
	last := raw[199*144:]
	for bit := range 96 {
		last[4+bit/8] ^= 1 << (bit % 8)
		if q4kShared(raw) {
			t.Fatalf("scale bit %d changed and the block still counts as shared", bit)
		}
		last[4+bit/8] ^= 1 << (bit % 8)
	}
}

// The one-scale layout must hold the same weights as the usual one: the
// same nibbles, and for every row the same scale and min.
func TestRepackQ4KShared(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 257))
	const in, out = 768, 70
	raw := q4kBlocks(rng, in/256*out, true)
	perm := func(r int) int { return out - 1 - r }
	a, b := quant.NewQ4Matrix(in, out, 32, true), quant.NewQ4Matrix(in, out, 256, true)
	repackQ4K(a, raw, out, in, 0, perm)
	repackQ4K(b, raw, out, in, 0, perm)
	if string(a.Q) != string(b.Q) {
		t.Fatal("nibbles differ")
	}
	for i := range in {
		for j := range out {
			if x, y := a.ScaleMin[a.TableIndex(i/32, j)], b.ScaleMin[b.TableIndex(i/256, j)]; x != y {
				t.Fatalf("row %d column %d: scale %08x, want %08x", i, j, y, x)
			}
		}
	}
	x := make([]float32, in)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	ya, yb := make([]float32, out), make([]float32, out)
	if err := a.MatVec(x, ya); err != nil {
		t.Fatal(err)
	}
	if err := b.MatVec(x, yb); err != nil {
		t.Fatal(err)
	}
	for j := range ya {
		if d := ya[j] - yb[j]; d > 1e-3 || d < -1e-3 {
			t.Fatalf("column %d: %v, want %v", j, yb[j], ya[j])
		}
	}
}
