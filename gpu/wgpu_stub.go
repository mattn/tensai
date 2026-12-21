//go:build !((wgpu && !wgpu24 && (linux || darwin || windows)) || (wgpu24 && (linux || darwin || windows)))

package gpu

import (
	"errors"
	"time"

	"github.com/mattn/tensai"
	"github.com/mattn/tensai/quant"
)

// Device is the WebGPU compute backend. This build has it disabled; build with
// -tags wgpu (linux, darwin, or windows) and see wgpu.go for the runtime
// requirements.
type Device struct{}

// Power tells Open which adapter to prefer; unused in builds without
// the wgpu tag.
type Power uint32

const (
	Default         Power = 0
	LowPower        Power = 1
	HighPerformance Power = 2
)

var errNoWGPU = errors.New("tensai: built without wgpu support (rebuild with -tags wgpu)")

// BinOp names an element-wise binary operation; unused in builds without
// the wgpu tag.
type BinOp uint32

const (
	OpAdd BinOp = iota
	OpSub
	OpMul
	OpDiv
)

// Act names an activation; unused in builds without the wgpu tag.
type Act uint32

const (
	ActReLU Act = iota
	ActTanh
	ActSigmoid
	ActGELU
)

// Open always fails in builds without the wgpu tag.
func Open(power ...Power) (*Device, error) { return nil, errNoWGPU }

// Backend returns the empty string: this build has no GPU support.
func Backend() string { return "" }

// Name always returns "" in builds without the wgpu tag.
func (g *Device) Name() string { return "" }

// MatMul always fails in builds without the wgpu tag.
func (g *Device) MatMul(a, b *tensai.Tensor) (*tensai.Tensor, error) { return nil, errNoWGPU }

// MatMulTN is a no-op stub; build with -tags wgpu or wgpu24.
func (g *Device) MatMulTN(a, b *tensai.Tensor) (*tensai.Tensor, error) { return nil, errNoWGPU }

// MatMulNT is a no-op stub; build with -tags wgpu or wgpu24.
func (g *Device) MatMulNT(a, b *tensai.Tensor) (*tensai.Tensor, error) { return nil, errNoWGPU }

// Close is a no-op in builds without the wgpu tag.
func (g *Device) Close() {}

// StorageLimit returns 0 in builds without the wgpu tag.
func (g *Device) StorageLimit() uint64 { return 0 }

// Tensor is a Device-resident tensor. This build has it disabled; build
// with -tags wgpu or -tags wgpu24 to enable it.
type Tensor struct{}

// Upload always fails in builds without the wgpu tag.
func (g *Device) Upload(t *tensai.Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMul always fails in builds without the wgpu tag.
func (t *Tensor) MatMul(o *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMulT always fails in builds without the wgpu tag.
func (t *Tensor) MatMulT(o *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMulTN is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) MatMulTN(o *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// Scale always fails in builds without the wgpu tag.
func (t *Tensor) Scale(s tensai.Float) error { return errNoWGPU }

// Binary is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) Binary(op BinOp, o *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// Activate is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) Activate(a Act) (*Tensor, error) { return nil, errNoWGPU }

// ActivateGrad is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) ActivateGrad(a Act, grad *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// LayerNorm is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) LayerNorm(gain, bias *Tensor, eps tensai.Float) (*Tensor, error) {
	return nil, errNoWGPU
}

// LayerNormXhat is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) LayerNormXhat(eps tensai.Float) (*Tensor, error) { return nil, errNoWGPU }

// LayerNormGrad is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) LayerNormGrad(grad, gain *Tensor, eps tensai.Float) (*Tensor, error) {
	return nil, errNoWGPU
}

// SoftmaxGrad is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) SoftmaxGrad(grad *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// UploadIndices is a no-op stub; build with -tags wgpu or wgpu24.
func (g *Device) UploadIndices(ids []int) (*Tensor, error) { return nil, errNoWGPU }

// Embed is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) Embed(ids *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// EmbedGrad is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) EmbedGrad(grad, ids *Tensor) error { return errNoWGPU }

// Permute is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) Permute(perm ...int) (*Tensor, error) { return nil, errNoWGPU }

// SumCols is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) SumCols() (*Tensor, error) { return nil, errNoWGPU }

// AdamStep is a no-op stub; build with -tags wgpu or wgpu24.
func (t *Tensor) AdamStep(grad, m, v *Tensor, lr, beta1, beta2, rc1, rc2, eps, decay tensai.Float) error {
	return errNoWGPU
}

// Softmax always fails in builds without the wgpu tag.
func (t *Tensor) Softmax() (*Tensor, error) { return nil, errNoWGPU }

// Attention always fails in builds without the wgpu tag.
func (q *Tensor) Attention(k, v *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MultiHeadAttention always fails in builds without the wgpu tag.
func (q *Tensor) MultiHeadAttention(k, v *Tensor, heads int) (*Tensor, error) {
	return nil, errNoWGPU
}

// CausalAttention always fails in builds without the wgpu tag.
func (q *Tensor) CausalAttention(k, v *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// CausalMultiHeadAttention always fails in builds without the wgpu tag.
func (q *Tensor) CausalMultiHeadAttention(k, v *Tensor, heads int) (*Tensor, error) {
	return nil, errNoWGPU
}

// Download always fails in builds without the wgpu tag.
func (t *Tensor) Download() (*tensai.Tensor, error) { return nil, errNoWGPU }

// Free is a no-op in builds without the wgpu tag.
func (t *Tensor) Free() {}

// View always fails in builds without the wgpu tag.
func (t *Tensor) View(off int, shape ...int) (*Tensor, error) { return nil, errNoWGPU }

// SliceCols fails without a GPU build.
func (t *Tensor) SliceCols(off, cols int) (*Tensor, error) { return nil, errNoWGPU }

// Shape returns nil in builds without the wgpu tag.
func (t *Tensor) Shape() []int { return nil }

// Size returns 0 in builds without the wgpu tag.
func (t *Tensor) Size() int { return 0 }

// RMSNorm always fails in builds without the wgpu tag.
func (t *Tensor) RMSNorm(w *Tensor, eps float64) (*Tensor, error) { return nil, errNoWGPU }

// RoPE always fails in builds without the wgpu tag.
func (t *Tensor) RoPE(headSz, pos0 int, theta float64) error { return errNoWGPU }

// Add always fails in builds without the wgpu tag.
func (t *Tensor) Add(o *Tensor) error { return errNoWGPU }

// SiluMul always fails in builds without the wgpu tag.
func (t *Tensor) SiluMul(o *Tensor) error { return errNoWGPU }

// GLUSplit always fails in builds without the wgpu tag.
func (t *Tensor) GLUSplit(inter int, gelu bool) (*Tensor, error) { return nil, errNoWGPU }

// CopyRowsInto always fails in builds without the wgpu tag.
func (t *Tensor) CopyRowsInto(dst *Tensor, off int) error { return errNoWGPU }

// GroupedCausalAttention always fails in builds without the wgpu tag.
// GroupedCausalAttentionParts always fails in builds without the wgpu tag.
func (q *Tensor) GroupedCausalAttentionParts(k, v *Tensor, heads, kvHeads, seqKV, window int) (*Tensor, int, error) {
	return nil, 0, errNoWGPU
}

func (q *Tensor) GroupedCausalAttention(k, v *Tensor, heads, kvHeads, seqKV, window int) (*Tensor, error) {
	return nil, errNoWGPU
}

// GeluMul always fails in builds without the wgpu tag.
func (t *Tensor) GeluMul(o *Tensor) error { return errNoWGPU }

// MulSigmoid always fails in builds without the wgpu tag.
func (t *Tensor) MulSigmoid(o *Tensor) error { return errNoWGPU }

// QMatrix is a Device-resident int8 weight matrix. This build has it
// disabled; build with -tags wgpu or -tags wgpu24 to enable it.
type QMatrix struct{}

// UploadQ8 always fails in builds without the wgpu tag.
func (g *Device) UploadQ8(q *quant.QMatrix) (*QMatrix, error) { return nil, errNoWGPU }

// MatMul always fails in builds without the wgpu tag.
func (q *QMatrix) MatMul(x *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMulOpts always fails in builds without the wgpu tag.
func (q *QMatrix) MatMulOpts(x, bias, dst *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMulRMSNorm always fails in builds without the wgpu tag.
func (q *QMatrix) MatMulRMSNorm(x, norm *Tensor, eps float64, bias, dst *Tensor) (*Tensor, error) {
	return nil, errNoWGPU
}

// MatMulAttnCombine always fails in builds without the wgpu tag.
func (q *QMatrix) MatMulAttnCombine(scr *Tensor, slabs, dh, group int, bias, dst *Tensor) (*Tensor, error) {
	return nil, errNoWGPU
}

// Shape returns zeros in builds without the wgpu tag.
func (q *QMatrix) Shape() (int, int) { return 0, 0 }

// Free is a no-op in builds without the wgpu tag.
func (q *QMatrix) Free() {}

// IsF16 is always false in builds without the wgpu tag.
func (t *Tensor) IsF16() bool { return false }

// RopeCacheF16 always fails in builds without the wgpu tag.
func (t *Tensor) RopeCacheF16(kc, vc *Tensor, headSz, qw, kvDim, pos int, theta float64, dstOff int) error {
	return errNoWGPU
}

// BeginBatch always fails in builds without the wgpu tag.
func (g *Device) BeginBatch() error { return errNoWGPU }

// Flush is a no-op in builds without the wgpu tag.
func (g *Device) Flush() error { return nil }

// Sync is a no-op in builds without the wgpu tag.
func (g *Device) Sync() error { return nil }

// DownloadRange always fails in builds without the wgpu tag.
func (t *Tensor) DownloadRange(off, n int) (*tensai.Tensor, error) { return nil, errNoWGPU }

// Q4Matrix is a Device-resident int4 weight matrix. This build has it
// disabled; build with -tags wgpu or -tags wgpu24 to enable it.
type Q4Matrix struct{}

// UploadQ4 always fails in builds without the wgpu tag.
func (g *Device) UploadQ4(q *quant.Q4Matrix) (*Q4Matrix, error) { return nil, errNoWGPU }

// HasF16 reports false in builds without the wgpu tag.
func (g *Device) HasF16() bool { return false }

// IntDot always reports false in builds without the wgpu tag.
func (g *Device) IntDot() bool { return false }

// NewF16Tensor always fails in builds without the wgpu tag.
func (g *Device) NewF16Tensor(shape ...int) (*Tensor, error) { return nil, errNoWGPU }

// NewZeroTensor always fails in builds without the wgpu tag.
func (g *Device) NewZeroTensor(shape ...int) (*Tensor, error) { return nil, errNoWGPU }

// MatMul always fails in builds without the wgpu tag.
func (q *Q4Matrix) MatMul(x *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMulOpts always fails in builds without the wgpu tag.
func (q *Q4Matrix) MatMulOpts(x, bias, dst *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMulRMSNorm always fails in builds without the wgpu tag.
func (q *Q4Matrix) MatMulRMSNorm(x, norm *Tensor, eps float64, bias, dst *Tensor) (*Tensor, error) {
	return nil, errNoWGPU
}

// Shape returns zeros in builds without the wgpu tag.
func (q *Q4Matrix) Shape() (int, int) { return 0, 0 }

// Free is a no-op in builds without the wgpu tag.
func (q *Q4Matrix) Free() {}

// IQMatrix is a Device-resident i-quant weight matrix. This build has it
// disabled; build with -tags wgpu or -tags wgpu24 to enable it.
type IQMatrix struct{}

// UploadIQ always fails in builds without the wgpu tag.
func (g *Device) UploadIQ(q *quant.IQMatrix) (*IQMatrix, error) { return nil, errNoWGPU }

// MatMul always fails in builds without the wgpu tag.
func (q *IQMatrix) MatMul(x *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMulOpts always fails in builds without the wgpu tag.
func (q *IQMatrix) MatMulOpts(x, bias, dst *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMulRMSNorm always fails in builds without the wgpu tag.
func (q *IQMatrix) MatMulRMSNorm(x, norm *Tensor, eps float64, bias, dst *Tensor) (*Tensor, error) {
	return nil, errNoWGPU
}

// Shape returns zeros in builds without the wgpu tag.
func (q *IQMatrix) Shape() (int, int) { return 0, 0 }

// Free is a no-op in builds without the wgpu tag.
func (q *IQMatrix) Free() {}

// RMSNormEach always fails in builds without the wgpu tag.
func (t *Tensor) RMSNormEach(w *Tensor, eps float64) (*Tensor, error) { return nil, errNoWGPU }

// IQExperts is a Device-resident bank of i-quant experts. This build has
// it disabled; build with -tags wgpu or -tags wgpu24 to enable it.
type IQExperts struct{}

// UploadIQExperts always fails in builds without the wgpu tag.
func (g *Device) UploadIQExperts(t uint32, rows, cols int, experts [][]byte) (*IQExperts, error) {
	return nil, errNoWGPU
}

// Bytes returns zero in builds without the wgpu tag.
func (q *IQExperts) Bytes() uint64 { return 0 }

// Free is a no-op in builds without the wgpu tag.
func (q *IQExperts) Free() {}

// MatMulPicked always fails in builds without the wgpu tag.
func (q *IQExperts) MatMulPicked(x, ids *Tensor, picks int, perPick bool, out *Tensor, ocols, coff int) error {
	return errNoWGPU
}

// MatMulMixed always fails in builds without the wgpu tag.
func (q *IQExperts) MatMulMixed(x, ids, w *Tensor, picks int, out *Tensor, acc bool) error {
	return errNoWGPU
}

// Kernel is a compute entry point compiled from caller WGSL. This build
// has it disabled; build with -tags wgpu or -tags wgpu24 to enable it.
type Kernel struct{}

// Params is a kernel's uniform of sixteen 32-bit words.
type Params [16]uint32

// Compile always fails in builds without the wgpu tag.
func (g *Device) Compile(src string, entries ...string) ([]*Kernel, error) { return nil, errNoWGPU }

// Dispatch always fails in builds without the wgpu tag.
func (k *Kernel) Dispatch(p Params, x, y, z int, ts ...*Tensor) error { return errNoWGPU }

// Write always fails in builds without the wgpu tag.
func (t *Tensor) Write(off int, data []float32) error { return errNoWGPU }

// UploadBlocks always fails in builds without the wgpu tag.
func (g *Device) UploadBlocks(t uint32, rows, cols int, data []byte) (*IQMatrix, error) {
	return nil, errNoWGPU
}

// Profile is unavailable without the wgpu tag.
func (g *Device) Profile(on bool) error { return errNoWGPU }

// ProfileLabel is a no-op without the wgpu tag.
func (g *Device) ProfileLabel(s string) {}

// ProfileEntry is one label's share of the profiled time.
type ProfileEntry struct {
	Label string
	Time  time.Duration
	Count int
}

// ProfileReport is empty without the wgpu tag.
func (g *Device) ProfileReport() []ProfileEntry { return nil }

// MatMulGLU reports that GPU support is disabled.
func (q *IQMatrix) MatMulGLU(x, dst *Tensor) (*Tensor, error) { return nil, errNoWGPU }

// MatMulCombine reports that GPU support is disabled.
func (q *IQMatrix) MatMulCombine(x, res, inj *Tensor, streams int) error { return errNoWGPU }

// MatMulMixedGLU reports that GPU support is disabled.
func (q *IQExperts) MatMulMixedGLU(x, ids, w *Tensor, picks int, out *Tensor, acc bool) error {
	return errNoWGPU
}

// MatMulMixedRows reports that GPU support is disabled.
func (q *IQExperts) MatMulMixedRows(x, ids, w *Tensor, picks, tokens int, out *Tensor, glu, acc bool) error {
	return errNoWGPU
}

// MatMulPickedRows reports that GPU support is disabled.
func (q *IQExperts) MatMulPickedRows(x, ids *Tensor, picks, tokens int, out *Tensor, ocols, coff int) error {
	return errNoWGPU
}

// MatMulGrouped reports that GPU support is disabled.
func (q *IQExperts) MatMulGrouped(x, groups *Tensor, maxGroups, perRow, xrows int, glu, single bool, out *Tensor, ocols, coff int) error {
	return errNoWGPU
}
