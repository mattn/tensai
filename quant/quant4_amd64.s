//go:build goexperiment.simd && amd64

#include "textflag.h"

// Y8 masks nibbles, Y9 and Y10 hold a quad's low and high ones, and each
// row sums into a register of its own.

// ROW adds one row's two activation pairs, at off in its quad.
#define ROW(off, acc) \
	VPBROADCASTD off(DX), Y11 \
	VPMADDUBSW   Y11, Y9, Y11 \
	VPADDW       Y11, acc, acc \
	VPBROADCASTD off+4(DX), Y12 \
	VPMADDUBSW   Y12, Y10, Y12 \
	VPADDW       Y12, acc, acc

// WIDEN adds a row's int16 sums into its sixteen int32 ones.
#define WIDEN(off, x, y) \
	VPMOVSXWD    x, Y11 \
	VPADDD       off(DI), Y11, Y11 \
	VMOVDQU      Y11, off(DI) \
	VEXTRACTI128 $1, y, X12 \
	VPMOVSXWD    X12, Y12 \
	VPADDD       off+32(DI), Y12, Y12 \
	VMOVDQU      Y12, off+32(DI)

// func q4acc4(w *uint8, xi *uint32, n int, acc *int32)
TEXT ·q4acc4(SB), NOSPLIT, $0-32
	MOVQ w+0(FP), SI
	MOVQ xi+8(FP), DX
	MOVQ n+16(FP), CX
	MOVQ acc+24(FP), DI
	VPCMPEQW Y8, Y8, Y8
	VPSRLW   $12, Y8, Y8
	VPACKUSWB Y8, Y8, Y8 // 0x0F bytes

stretch:
	TESTQ CX, CX
	JLE   done
	MOVQ  $8, AX
	CMPQ  CX, AX
	CMOVQLT CX, AX
	SUBQ  AX, CX
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3

quad:
	VMOVDQU (SI), Y10
	VPAND   Y8, Y10, Y9
	VPSRLW  $4, Y10, Y10
	VPAND   Y8, Y10, Y10
	ROW(0, Y0)
	ROW(8, Y1)
	ROW(16, Y2)
	ROW(24, Y3)
	ADDQ $64, SI
	ADDQ $32, DX
	DECQ AX
	JNZ  quad

	WIDEN(0, X0, Y0)
	WIDEN(64, X1, Y1)
	WIDEN(128, X2, Y2)
	WIDEN(192, X3, Y3)
	JMP stretch

done:
	VZEROUPPER
	RET

// func q4acc8(w *uint8, xi *uint32, n int, acc *int32)
TEXT ·q4acc8(SB), NOSPLIT, $0-32
	MOVQ w+0(FP), SI
	MOVQ xi+8(FP), DX
	MOVQ n+16(FP), CX
	MOVQ acc+24(FP), DI
	VPCMPEQW Y8, Y8, Y8
	VPSRLW   $12, Y8, Y8
	VPACKUSWB Y8, Y8, Y8 // 0x0F bytes

stretch:
	TESTQ CX, CX
	JLE   done
	MOVQ  $8, AX
	CMPQ  CX, AX
	CMOVQLT CX, AX
	SUBQ  AX, CX
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	VPXOR Y4, Y4, Y4
	VPXOR Y5, Y5, Y5
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7

quad:
	VMOVDQU (SI), Y10
	VPAND   Y8, Y10, Y9
	VPSRLW  $4, Y10, Y10
	VPAND   Y8, Y10, Y10
	ROW(0, Y0)
	ROW(8, Y1)
	ROW(16, Y2)
	ROW(24, Y3)
	ROW(32, Y4)
	ROW(40, Y5)
	ROW(48, Y6)
	ROW(56, Y7)
	ADDQ $64, SI
	ADDQ $64, DX
	DECQ AX
	JNZ  quad

	WIDEN(0, X0, Y0)
	WIDEN(64, X1, Y1)
	WIDEN(128, X2, Y2)
	WIDEN(192, X3, Y3)
	WIDEN(256, X4, Y4)
	WIDEN(320, X5, Y5)
	WIDEN(384, X6, Y6)
	WIDEN(448, X7, Y7)
	JMP stretch

done:
	VZEROUPPER
	RET

// func q4foldMin(acc *int32, sm *uint32, gs, out *float32, stride, rows int)
TEXT ·q4foldMin(SB), NOSPLIT, $0-48
	MOVQ acc+0(FP), DI
	MOVQ sm+8(FP), SI
	MOVQ gs+16(FP), DX
	MOVQ out+24(FP), R8
	MOVQ stride+32(FP), R9
	MOVQ rows+40(FP), CX
	SHLQ $2, R9
	VMOVDQU (SI), Y2
	VMOVDQU 32(SI), Y3
	VPSLLD  $16, Y2, Y0 // scales, the entries' low halves
	VPSLLD  $16, Y3, Y1
	VPSRLD  $16, Y2, Y2 // mins, the high ones
	VPSRLD  $16, Y3, Y3
	VPSLLD  $16, Y2, Y2
	VPSLLD  $16, Y3, Y3
	VPXOR   Y9, Y9, Y9

row:
	VBROADCASTSS (DX), Y4
	VCVTDQ2PS    (DI), Y5
	VCVTDQ2PS    32(DI), Y6
	VMULPS       Y0, Y5, Y5
	VMULPS       Y1, Y6, Y6
	VMULPS       Y2, Y4, Y7
	VMULPS       Y3, Y4, Y8
	VSUBPS       Y7, Y5, Y5
	VSUBPS       Y8, Y6, Y6
	VADDPS       (R8), Y5, Y5
	VADDPS       32(R8), Y6, Y6
	VMOVUPS      Y5, (R8)
	VMOVUPS      Y6, 32(R8)
	VMOVDQU      Y9, (DI)
	VMOVDQU      Y9, 32(DI)
	ADDQ         $4, DX
	ADDQ         $64, DI
	ADDQ         R9, R8
	DECQ         CX
	JNZ          row
	VZEROUPPER
	RET

// func q4foldSym(acc *int32, scale *float32, corr *int32, out *float32, stride, rows int)
TEXT ·q4foldSym(SB), NOSPLIT, $0-48
	MOVQ acc+0(FP), DI
	MOVQ scale+8(FP), SI
	MOVQ corr+16(FP), DX
	MOVQ out+24(FP), R8
	MOVQ stride+32(FP), R9
	MOVQ rows+40(FP), CX
	SHLQ $2, R9
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VPXOR   Y9, Y9, Y9

row:
	VPBROADCASTD (DX), Y4
	VMOVDQU      (DI), Y5
	VMOVDQU      32(DI), Y6
	VPSUBD       Y4, Y5, Y5
	VPSUBD       Y4, Y6, Y6
	VCVTDQ2PS    Y5, Y5
	VCVTDQ2PS    Y6, Y6
	VMULPS       Y0, Y5, Y5
	VMULPS       Y1, Y6, Y6
	VADDPS       (R8), Y5, Y5
	VADDPS       32(R8), Y6, Y6
	VMOVUPS      Y5, (R8)
	VMOVUPS      Y6, 32(R8)
	VMOVDQU      Y9, (DI)
	VMOVDQU      Y9, 32(DI)
	ADDQ         $4, DX
	ADDQ         $64, DI
	ADDQ         R9, R8
	DECQ         CX
	JNZ          row
	VZEROUPPER
	RET
