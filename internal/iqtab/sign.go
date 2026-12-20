package iqtab

// Sign64 widens a byte of sign bits into eight int8 multipliers, one per
// byte of the word: byte j is -1 (0xff) when bit j is set and +1 otherwise,
// so a vector sign-multiply applies an i-quant's sign byte to eight
// codebook magnitudes at once.
var Sign64 = func() (t [256]uint64) {
	for s := range t {
		for j := 0; j < 8; j++ {
			b := uint64(0x01)
			if s>>j&1 != 0 {
				b = 0xff
			}
			t[s] |= b << (8 * j)
		}
	}
	return t
}()

// IQ4NL is IQ4_NL's (and IQ4_XS's) nonlinear codebook as int8.
var IQ4NL = [16]int8{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
