//go:build !(goexperiment.simd && amd64)

package quant

import "github.com/mattn/tensai"

// iqCol is the portable dispatcher; GOEXPERIMENT=simd on amd64 selects
// the AVX2 kernels in iq_simd.go. dsc is the kernels' scratch.
func iqCol(t uint32, row []byte, bb int, xs []int8, bs []tensai.Float, dsc []uint32) tensai.Float {
	return iqColGeneric(t, row, bb, xs, bs)
}

// iqColRows is iqCol for n activation rows of k int8s each; row r's result
// goes to out[r*stride].
func iqColRows(t uint32, row []byte, bb int, xs []int8, k int, bs []tensai.Float, n int, dsc []uint32, out []tensai.Float, stride int) {
	nb := k / 256
	for r := 0; r < n; r++ {
		out[r*stride] = iqColGeneric(t, row, bb, xs[r*k:(r+1)*k], bs[r*nb:(r+1)*nb])
	}
}
