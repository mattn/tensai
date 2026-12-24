//go:build !(goexperiment.simd && amd64)

package quant

import "github.com/mattn/tensai"

// iqCol is the portable dispatcher; GOEXPERIMENT=simd on amd64 selects
// the AVX2 kernels in iq_simd.go. dsc is the kernels' scratch.
func iqCol(t uint32, row []byte, bb int, xs []int8, bs []tensai.Float, dsc []uint32) tensai.Float {
	return iqColGeneric(t, row, bb, xs, bs)
}

// iqCol4 is iqCol for four activation rows.
func iqCol4(t uint32, row []byte, bb int, xs *[4][]int8, bs *[4][]tensai.Float, dsc *[4][]uint32, out *[4]tensai.Float) {
	for r := range 4 {
		out[r] = iqColGeneric(t, row, bb, xs[r], bs[r])
	}
}
