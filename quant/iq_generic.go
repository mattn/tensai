//go:build !(goexperiment.simd && amd64)

package quant

import "github.com/mattn/tensai"

// iqCol is the portable dispatcher; GOEXPERIMENT=simd on amd64 selects
// the AVX2 kernels in iq_simd.go. dsc is the kernels' scratch.
func iqCol(t uint32, row []byte, bb int, xs []int8, bs []tensai.Float, dsc []uint32) tensai.Float {
	return iqColGeneric(t, row, bb, xs, bs)
}
