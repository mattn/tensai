package llm

import (
	"math"
	"testing"
)

// TestF16 checks the float16 rounding against values it must hit exactly
// and against the round trip of every float16.
func TestF16(t *testing.T) {
	for _, c := range []struct {
		f float32
		h uint16
	}{{0, 0}, {1, 0x3c00}, {-2, 0xc000}, {65504, 0x7bff}, {1e6, 0x7c00}, {6.1035156e-05, 0x0400}, {5.9604645e-08, 0x0001}, {1e-9, 0}} {
		if h := f32ToF16(c.f); h != c.h {
			t.Errorf("f32ToF16(%g) = %#04x, want %#04x", c.f, h, c.h)
		}
	}
	for h := 0; h < 0x10000; h++ {
		if h&0x7c00 == 0x7c00 && h&0x3ff != 0 {
			continue // nan
		}
		if back := f32ToF16(f16ToF32(uint16(h))); back != uint16(h) {
			t.Fatalf("%#04x round-trips to %#04x", h, back)
		}
	}
}

// TestQ8_0Blocks checks the packing against what it decodes back to.
func TestQ8_0Blocks(t *testing.T) {
	v := make([]float32, 64)
	for i := range v {
		v[i] = float32(math.Sin(float64(i))) * float32(1+i/32*9)
	}
	b := q8_0Blocks(v)
	if len(b) != 2*34 {
		t.Fatalf("%d bytes", len(b))
	}
	for blk := range 2 {
		d := f16ToF32(uint16(b[blk*34]) | uint16(b[blk*34+1])<<8)
		for i := range 32 {
			x := v[blk*32+i]
			y := d * float32(int8(b[blk*34+2+i]))
			if math.Abs(float64(x-y)) > float64(d)/2+1e-6 {
				t.Errorf("block %d value %d: %g decodes to %g", blk, i, x, y)
			}
		}
	}
}
