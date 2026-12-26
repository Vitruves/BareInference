// Universal Apple AMX (M2/M3) + ARMv9 SME (M4/M5) accelerators for CPU LLM inference.
// Architecture-agnostic operators (no model-specific specialization):
//   1. k_amx_flash_attn_prefill: universal batched FlashAttention-2 (B_r=32, B_c=128) using
//      AMX FMA16 WIDE (FP16 x FP16 -> exact FP32 accumulation + STZI) on M2/M3 or
//      SME 2-way FP16->FP32 FMOPA on M4/M5. Supports any head_dim multiple of 32 (<=512),
//      causal mask, sliding-window attention with ring-buffer wrap, arbitrary scale, and softcap.
//   2. Apple M4/M5 ARMv9 SME (FEAT_SME, SVL=512-bit / 64B) runtime backend:
//      - sme_available(): sysctlbyname("hw.optional.arm.FEAT_SME") + rdsvl == 64 check.
//      - sme_fmopa_32x32_chunk(): exact IEEE-754 FP32 32x32 outer-product tile kernel.
//      - sme_fmopa_f16_32x32_chunk(): 2-way widening FP16->FP32 32x32 tile kernel with
//        optional per-token FP32 scale and arbitrary output stride.
#include "asm.h"

// Apple AMX instruction macros (M2/M3)
.macro AMX op, reg
    .inst   0x00201000 | (\op) << 5 | (\reg)
.endm
.macro LDX reg
    AMX     0, \reg
.endm
.macro LDY reg
    AMX     1, \reg
.endm
.macro STZI reg
    AMX     7, \reg
.endm
.macro FMA16 reg
    AMX     15, \reg
.endm
.macro AMX_ON
    nop
    nop
    nop
    AMX     17, 0
.endm
.macro AMX_OFF
    nop
    nop
    nop
    AMX     17, 1
.endm

#define FOUR_REGS   (1 << 62 | 1 << 60)     // LDX/LDY: 256 bytes (4 regs), 256B aligned
#define FMA16_WIDE  (1 << 62)               // FMA16: FP16 x FP16 -> FP32 Z (32x32 across all 64 Z rows)
#define FIRST       (1 << 27)               // Z = X * Y (zeroes accumulator)

// 8x8 NEON FP16 transpose butterfly (v0-v7 -> v16-v23; never touches callee-saved d8-d15)
.macro OPS_SHUFFLE a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7
    zip1    \b0\().8h, \a0\().8h, \a4\().8h
    zip2    \b1\().8h, \a0\().8h, \a4\().8h
    zip1    \b2\().8h, \a1\().8h, \a5\().8h
    zip2    \b3\().8h, \a1\().8h, \a5\().8h
    zip1    \b4\().8h, \a2\().8h, \a6\().8h
    zip2    \b5\().8h, \a2\().8h, \a6\().8h
    zip1    \b6\().8h, \a3\().8h, \a7\().8h
    zip2    \b7\().8h, \a3\().8h, \a7\().8h
.endm
.macro OPS_TRANSPOSE_8H
    OPS_SHUFFLE v0,  v1,  v2,  v3,  v4,  v5,  v6,  v7,  v16, v17, v18, v19, v20, v21, v22, v23
    OPS_SHUFFLE v16, v17, v18, v19, v20, v21, v22, v23, v0,  v1,  v2,  v3,  v4,  v5,  v6,  v7
    OPS_SHUFFLE v0,  v1,  v2,  v3,  v4,  v5,  v6,  v7,  v16, v17, v18, v19, v20, v21, v22, v23
.endm

.section __TEXT,__const
.p2align 6
ops_zero_block:
    .zero   1024                            // 512 FP16 zeros for row padding
fa_exp:
    .float  1.44269504, 0.693359375, -2.12194440e-4, 0.0        // log2(e), ln2 high, ln2 low
    .float  0.00138888889, 0.00833333333, 0.0416666667, 0.166666667

.text

// ================================================================
// Module 1: Apple M4/M5 ARMv9 SME (FEAT_SME, SVL = 64B) Backend
// ================================================================
// All SME instructions use .inst words verified against Apple clang (.arch armv9-a+sme)
// so this file compiles cleanly with -mcpu=apple-m2 while running natively on M4/M5.

// int64_t sme_available(void)
// Returns 1 iff macOS reports hw.optional.arm.FEAT_SME == 1 AND rdsvl == 64 bytes (Apple M4/M5).
FUNC sme_available
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    mov     x9, #4
    stp     xzr, x9, [sp, #16]
    STR     x0, "hw.optional.arm.FEAT_SME"
    add     x1, sp, #16
    add     x2, sp, #24
    mov     x3, #0
    mov     x4, #0
    bl      _sysctlbyname
    cbnz    w0, 8f
    ldr     w9, [sp, #16]
    cbz     w9, 8f
    // FEAT_SME is present: read Streaming Vector Length in bytes (safe in non-streaming mode)
    .inst   0x04bf5820                      // rdsvl x0, #1
    cmp     x0, #64
    cset    x0, eq
    b       9f
8:  mov     x0, #0
9:  ldp     x29, x30, [sp], #32
    ret

// void sme_fmopa_32x32_chunk(const float *W, const float *X, int64_t kc,
//                            float *C_acc, int64_t n_tok, void *unused, int32_t first_chunk)
// Exact IEEE-754 FP32 32x32 chunk microkernel using 4 ZA tiles (SVL = 64B = 16 FP32):
//   W: [kc][32] fp32 (stride 128B/k), X: [kc][32] fp32 (stride 128B/k), kc >= 1
//   C_acc: [n_tok][32] fp32 (stride 128B/row), n_tok in 1..32
//   first_chunk != 0: overwrite C_acc; == 0: accumulate into C_acc.
// Saves/restores d8-d15 around smstart/smstop (SME mode transitions zero z0-z31).
FUNC sme_fmopa_32x32_chunk
    SAVE_D8_D15
    .inst   0xd503477f                      // smstart
    .inst   0xc00800ff                      // zero {za}
    .inst   0x2598e3e0                      // ptrue p0.s, all
    // Outer-product accumulation over k = 0 .. kc - 1
1:  .inst   0xa540a000                      // ld1w {z0.s}, p0/z, [x0]
    .inst   0xa541a001                      // ld1w {z1.s}, p0/z, [x0, #1, mul vl]
    .inst   0xa540a022                      // ld1w {z2.s}, p0/z, [x1]
    .inst   0xa541a023                      // ld1w {z3.s}, p0/z, [x1, #1, mul vl]
    .inst   0x80800040                      // fmopa za0.s, p0/m, p0/m, z2.s, z0.s
    .inst   0x80810041                      // fmopa za1.s, p0/m, p0/m, z2.s, z1.s
    .inst   0x80800062                      // fmopa za2.s, p0/m, p0/m, z3.s, z0.s
    .inst   0x80810063                      // fmopa za3.s, p0/m, p0/m, z3.s, z1.s
    add     x0, x0, #128
    add     x1, x1, #128
    subs    x2, x2, #1
    b.ne    1b

    // Drain ZA0/ZA1 -> rows 0 .. min(16, n_tok) - 1
    mov     x9, #16
    cmp     x4, x9
    csel    x10, x4, x9, lo                 // lo_rows = min(16, n_tok)
    mov     x11, x3                         // save C_acc base for rows 16..31
    mov     w12, #0
2:  .inst   0xc0820000                      // mova z0.s, p0/m, za0h.s[w12, 0]
    .inst   0xc0820081                      // mova z1.s, p0/m, za1h.s[w12, 0]
    cbnz    w6, 3f
    .inst   0xa540a064                      // ld1w {z4.s}, p0/z, [x3]
    .inst   0xa541a065                      // ld1w {z5.s}, p0/z, [x3, #1, mul vl]
    .inst   0x65840000                      // fadd z0.s, z0.s, z4.s
    .inst   0x65850021                      // fadd z1.s, z1.s, z5.s
3:  .inst   0xe540e060                      // st1w {z0.s}, p0, [x3]
    .inst   0xe541e061                      // st1w {z1.s}, p0, [x3, #1, mul vl]
    add     x3, x3, #128
    add     w12, w12, #1
    cmp     w12, w10
    b.lo    2b

    // Drain ZA2/ZA3 -> rows 16 .. n_tok - 1 (if n_tok > 16)
    subs    x10, x4, #16
    b.le    6f
    add     x4, x11, #2048                  // C_acc + 16 * 128
    mov     w12, #0
4:  .inst   0xc0820102                      // mova z2.s, p0/m, za2h.s[w12, 0]
    .inst   0xc0820183                      // mova z3.s, p0/m, za3h.s[w12, 0]
    cbnz    w6, 5f
    .inst   0xa540a084                      // ld1w {z4.s}, p0/z, [x4]
    .inst   0xa541a085                      // ld1w {z5.s}, p0/z, [x4, #1, mul vl]
    .inst   0x65840042                      // fadd z2.s, z2.s, z4.s
    .inst   0x65850063                      // fadd z3.s, z3.s, z5.s
5:  .inst   0xe540e082                      // st1w {z2.s}, p0, [x4]
    .inst   0xe541e083                      // st1w {z3.s}, p0, [x4, #1, mul vl]
    add     x4, x4, #128
    add     w12, w12, #1
    cmp     w12, w10
    b.lo    4b

6:  .inst   0xd503467f                      // smstop
    LOAD_D8_D15
    ret

// void sme_fmopa_f16_32x32_chunk(const __fp16 *W, const __fp16 *X, int64_t kc,
//                                float *C_dst, int64_t n_tok, const float *scales,
//                                int64_t c_stride_bytes, int32_t first_chunk)
// 2-way widening FP16 x FP16 -> exact FP32 32x32 tile kernel (base FEAT_SME, SVL = 64B):
//   W: [kc][32] fp16 (stride 64B/k), X: [kc][32] fp16 (stride 64B/k), kc even >= 2.
//   Uses zip1/zip2 in streaming SVE to form (k, k+1) pairs with zero input repacking!
//   If scales != NULL: multiplies each output row t by scales[t] before write/accumulate.
FUNC sme_fmopa_f16_32x32_chunk
    SAVE_D8_D15
    .inst   0xd503477f                      // smstart
    .inst   0xc00800ff                      // zero {za}
    .inst   0x2598e3e0                      // ptrue p0.s, all
    .inst   0x2558e3e1                      // ptrue p1.h, all
    // Accumulate 2 K-steps per iteration into FP32 ZA0..ZA3
1:  .inst   0xa4a0a404                      // ld1h {z4.h}, p1/z, [x0]            (W[k][0..31])
    .inst   0xa4a1a405                      // ld1h {z5.h}, p1/z, [x0, #1, mul vl] (W[k+1][0..31])
    .inst   0xa4a0a426                      // ld1h {z6.h}, p1/z, [x1]            (X[k][0..31])
    .inst   0xa4a1a427                      // ld1h {z7.h}, p1/z, [x1, #1, mul vl] (X[k+1][0..31])
    .inst   0x05656080                      // zip1 z0.h, z4.h, z5.h              (W pairs 0..15)
    .inst   0x05656481                      // zip2 z1.h, z4.h, z5.h              (W pairs 16..31)
    .inst   0x056760c2                      // zip1 z2.h, z6.h, z7.h              (X pairs 0..15)
    .inst   0x056764c3                      // zip2 z3.h, z6.h, z7.h              (X pairs 16..31)
    .inst   0x81a00040                      // fmopa za0.s, p0/m, p0/m, z2.h, z0.h
    .inst   0x81a10041                      // fmopa za1.s, p0/m, p0/m, z2.h, z1.h
    .inst   0x81a00062                      // fmopa za2.s, p0/m, p0/m, z3.h, z0.h
    .inst   0x81a10063                      // fmopa za3.s, p0/m, p0/m, z3.h, z1.h
    add     x0, x0, #128
    add     x1, x1, #128
    subs    x2, x2, #2
    b.gt    1b

    // Drain ZA0/ZA1 -> rows 0 .. min(16, n_tok) - 1
    mov     x9, #16
    cmp     x4, x9
    csel    x10, x4, x9, lo                 // lo_rows
    mov     x11, x3                         // save C_dst base
    mov     x13, x5                         // save scales base (may be NULL)
    mov     w12, #0
2:  .inst   0xc0820000                      // mova z0.s, p0/m, za0h.s[w12, 0]
    .inst   0xc0820081                      // mova z1.s, p0/m, za1h.s[w12, 0]
    cbz     x5, 25f
    .inst   0x8540c0a6                      // ld1rw {z6.s}, p0/z, [x5]
    add     x5, x5, #4
    .inst   0x65860800                      // fmul z0.s, z0.s, z6.s
    .inst   0x65860821                      // fmul z1.s, z1.s, z6.s
25: cbnz    w7, 3f
    .inst   0xa540a064                      // ld1w {z4.s}, p0/z, [x3]
    .inst   0xa541a065                      // ld1w {z5.s}, p0/z, [x3, #1, mul vl]
    .inst   0x65840000                      // fadd z0.s, z0.s, z4.s
    .inst   0x65850021                      // fadd z1.s, z1.s, z5.s
3:  .inst   0xe540e060                      // st1w {z0.s}, p0, [x3]
    .inst   0xe541e061                      // st1w {z1.s}, p0, [x3, #1, mul vl]
    add     x3, x3, x6
    add     w12, w12, #1
    cmp     w12, w10
    b.lo    2b

    // Drain ZA2/ZA3 -> rows 16 .. n_tok - 1 (if n_tok > 16)
    subs    x10, x4, #16
    b.le    6f
    add     x4, x11, x6, lsl #4             // C_dst + 16 * c_stride_bytes
    add     x8, x13, #64                    // scales + 16 floats (unused if x13 == NULL)
    mov     w12, #0
4:  .inst   0xc0820102                      // mova z2.s, p0/m, za2h.s[w12, 0]
    .inst   0xc0820183                      // mova z3.s, p0/m, za3h.s[w12, 0]
    cbz     x13, 45f
    .inst   0x8540c106                      // ld1rw {z6.s}, p0/z, [x8]
    add     x8, x8, #4
    .inst   0x65860842                      // fmul z2.s, z2.s, z6.s
    .inst   0x65860863                      // fmul z3.s, z3.s, z6.s
45: cbnz    w7, 5f
    .inst   0xa540a084                      // ld1w {z4.s}, p0/z, [x4]
    .inst   0xa541a085                      // ld1w {z5.s}, p0/z, [x4, #1, mul vl]
    .inst   0x65840042                      // fadd z2.s, z2.s, z4.s
    .inst   0x65850063                      // fadd z3.s, z3.s, z5.s
5:  .inst   0xe540e082                      // st1w {z2.s}, p0, [x4]
    .inst   0xe541e083                      // st1w {z3.s}, p0, [x4, #1, mul vl]
    add     x4, x4, x6
    add     w12, w12, #1
    cmp     w12, w10
    b.lo    4b

6:  .inst   0xd503467f                      // smstop
    LOAD_D8_D15
    ret

// ================================================================
// Module 2: Universal AMX/SME Batched FlashAttention-2 (Prefill)
// ================================================================

// Pack `n_rows` (1..32) x `n_cols` (multiple of 8, <= 512) FP16 rows (stride `stride_bytes`)
// into transposed column-major `dst[n_cols][32]` FP16 (64 bytes per col), zero-padding rows >= n_rows.
//   x0 = src, x1 = stride_bytes, x2 = n_rows, x3 = n_cols, x4 = dst
// Clobbers: x5-x17, v0-v7, v16-v23 (preserves x19-x30, d8-d15).
.p2align 4
pack_f16_32_rows:
    ADDR    x7, ops_zero_block
    mov     x5, #0                          // r_base = 0, 8, 16, 24
1:  cmp     x5, x2
    b.hs    4f
    // Build 8 row pointers x8..x15
.macro PF16_ROW dst, off
    add     x16, x5, #\off
    madd    \dst, x16, x1, x0
    cmp     x16, x2
    csel    \dst, \dst, x7, lo
.endm
    PF16_ROW x8,  0
    PF16_ROW x9,  1
    PF16_ROW x10, 2
    PF16_ROW x11, 3
    PF16_ROW x12, 4
    PF16_ROW x13, 5
    PF16_ROW x14, 6
    PF16_ROW x15, 7
    add     x6, x4, x5, lsl #1              // out = dst + r_base * 2
    lsr     x16, x3, #3                     // groups of 8 cols
2:  ldr     q0, [x8], #16
    ldr     q1, [x9], #16
    ldr     q2, [x10], #16
    ldr     q3, [x11], #16
    ldr     q4, [x12], #16
    ldr     q5, [x13], #16
    ldr     q6, [x14], #16
    ldr     q7, [x15], #16
    OPS_TRANSPOSE_8H
    str     q16, [x6]
    str     q17, [x6, #64]
    str     q18, [x6, #128]
    str     q19, [x6, #192]
    str     q20, [x6, #256]
    str     q21, [x6, #320]
    str     q22, [x6, #384]
    str     q23, [x6, #448]
    add     x6, x6, #512
    subs    x16, x16, #1
    b.ne    2b
    b       6f
4:  // Zero-pad 8 rows for all n_cols columns
    movi    v0.2d, #0
    add     x6, x4, x5, lsl #1
    mov     x16, x3
5:  str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    5b
6:  add     x5, x5, #8
    cmp     x5, #32
    b.ne    1b
    ret

// AMX FMA16 WIDE (FP16 x FP16 -> exact FP32) 32x32 matmul (AMX already ON):
//   x0 = X ([K][32] fp16, 256B aligned)
//   x1 = Y ([K][32] fp16, 256B aligned)
//   x2 = K (multiple of 4, >= 4)
//   x3 = out ([n_rows][32] fp32, 64B aligned)
//   x4 = n_rows (1..32)
//   x5 = bytes from one row of out to the next, a multiple of 64
// Computes out[r][c] = sum_{k=0}^{K-1} Y[k][r] * X[k][c] in full FP32 via STZI.
.p2align 4
amx_fma16_wide_32x32:
    mov     x9, #FMA16_WIDE                 // k+0: x_off=0, y_off=0
    mov     x17, #(64 << 10)
    add     x17, x17, #64
    add     x10, x9,  x17                   // k+1
    add     x11, x10, x17                   // k+2
    add     x12, x11, x17                   // k+3
    mov     x17, #FOUR_REGS
    orr     x0, x0, x17
    orr     x1, x1, x17

    LDX     0
    LDY     1
    orr     x17, x9, #FIRST
    FMA16   17
    b       2f
1:  LDX     0
    LDY     1
    FMA16   9
2:  FMA16   10
    FMA16   11
    FMA16   12
    add     x0, x0, #256
    add     x1, x1, #256
    subs    x2, x2, #4
    b.ne    1b

    // STZI: de-interleave Z[2*r] and Z[2*r+1] directly into contiguous out[r][0..31] fp32
    mov     x10, x3                         // lo 16 floats (Z row 2*r, bit56=0)
    add     x11, x3, #64
    orr     x11, x11, #(1 << 56)            // hi 16 floats (Z row 2*r+1, bit56=1)
    mov     x17, #(2 << 56)
    add     x17, x17, x5
3:  STZI    10
    STZI    11
    add     x10, x10, x17
    add     x11, x11, x17
    subs    x4, x4, #1
    b.ne    3b
    ret

// struct amx_fa_args offsets (must match src/bare.h)
#define AFA_Q           0
#define AFA_K           8
#define AFA_V           16
#define AFA_OUT         24
#define AFA_QSTRIDE     32
#define AFA_OSTRIDE     40
#define AFA_H           48
#define AFA_BR          56
#define AFA_POS0        64
#define AFA_WIN         72
#define AFA_RING        80
#define AFA_SCALE       88
#define AFA_CAP         92

// The cached positions go by in tiles of FA_COLS. What follows the softmax (rescaling, the sums of P @ V and their way back
// from AMX) costs the same for a tile of 32 positions as for one of 128.
#define FA_COLS         128                 // a multiple of 32

// Local stack frame layout (256-byte aligned SP; all fixed base offsets encode in 1 add imm!)
//   [sp + 0    .. 255]   scalars (args copy + dynamic pointers + loop state)
//   [sp + 256  .. 383]   m[32] (fp32)
//   [sp + 384  .. 511]   l[32] (fp32)
//   [sp + 512  .. 639]   alpha[32] (fp32)
//   [sp + 4096 .. ]      P_row[32][FA_COLS] (fp16, 8 KB)
//   [sp + 12288 .. ]     S[32][FA_COLS] (fp32, 16 KB; reused as dO[32][32] in Phase 3)
//   [sp + 28672 .. ]     P_col[FA_COLS][32] (fp16, 8 KB, 256B aligned)
//   [sp + 36864 .. ]     V_slice[FA_COLS][32] (fp16, 8 KB, 256B aligned)
//   [sp + 45056 .. ]     dynamic: Q_col (H*64B), K_col (H*64B), O_acc (H*128B)
#define LF_SME          96
#define LF_QCOL         104
#define LF_KCOL         112
#define LF_OACC         120
#define LF_CURPOS       128
#define LF_CURSLOT      136
#define LF_REM          144
#define LF_BC           152
#define LF_KCP          160
#define LF_M            256
#define LF_L            384
#define LF_ALPHA        512
#define LF_PROW         4096
#define LF_S            12288
#define LF_PCOL         28672
#define LF_VSLICE       36864
#define LF_DYN          45056

// exp(x) for x <= 0, -inf included: the steps of EXPV (exp.h) without the upper limit, coefficients in whole registers.
// v22 = scale of the scores
.macro FA_CONST
    ADDR    x9, fa_exp
    ldp     q24, q25, [x9]
    dup     v26.4s, v25.s[1]
    dup     v27.4s, v25.s[2]
    dup     v31.4s, v25.s[3]
    movz    w9, #0xc2ae, lsl #16            // -87.0
    dup     v28.4s, w9
    fmov    v29.4s, #0.5
    fmov    v30.4s, #1.0
    ldr     s22, [sp, #AFA_SCALE]
.endm
.macro FA_EXP x, k, p, t
    fmax    \x\().4s, \x\().4s, v28.4s
    fmul    \k\().4s, \x\().4s, v24.s[0]
    frintn  \k\().4s, \k\().4s
    fmls    \x\().4s, \k\().4s, v24.s[1]
    fmls    \x\().4s, \k\().4s, v24.s[2]
    fcvtns  \k\().4s, \k\().4s
    mov     \p\().16b, v26.16b
    fmla    \p\().4s, \x\().4s, v25.s[0]
    mov     \t\().16b, v27.16b
    fmla    \t\().4s, \p\().4s, \x\().4s
    mov     \p\().16b, v31.16b
    fmla    \p\().4s, \t\().4s, \x\().4s
    mov     \t\().16b, v29.16b
    fmla    \t\().4s, \p\().4s, \x\().4s
    mov     \p\().16b, v30.16b
    fmla    \p\().4s, \t\().4s, \x\().4s
    mov     \t\().16b, v30.16b
    fmla    \t\().4s, \p\().4s, \x\().4s
    shl     \k\().4s, \k\().4s, #23
    add     \x\().4s, \t\().4s, \k\().4s
.endm

// void k_amx_flash_attn_prefill(const struct amx_fa_args *args, int64_t use_sme)
FUNC k_amx_flash_attn_prefill
    PROLOGUE
    mov     x19, x0                         // args ptr
    mov     x20, x1                         // use_sme (0 = AMX, 1 = SME)
    ldr     x21, [x19, #AFA_H]              // head_dim (multiple of 32, <= 512)

    // Dynamic stack allocation: LF_DYN + head_dim * 256 + 256 alignment slack (176 KB at most), probed every 16 KB
    lsl     x9, x21, #8                     // head_dim * 256
    add     x9, x9, #LF_DYN
    add     x9, x9, #256
    mov     x10, sp
    sub     x11, x10, x9
    and     x11, x11, #-256                 // target 256B-aligned SP
0:  sub     x10, x10, #16384
    cmp     x10, x11
    b.ls    1f
    ldr     xzr, [x10]                      // touch guard page cleanly on macOS worker threads
    b       0b
1:  mov     sp, x11
    ldr     xzr, [sp]

    // Copy struct amx_fa_args (96 bytes) into [sp + 0..95]
    ldp     q0, q1, [x19]
    ldp     q2, q3, [x19, #32]
    ldp     q4, q5, [x19, #64]
    stp     q0, q1, [sp]
    stp     q2, q3, [sp, #32]
    stp     q4, q5, [sp, #64]
    str     x20, [sp, #LF_SME]

    // Dynamic buffer pointers (all 256B aligned since H is multiple of 32)
    add     x9, sp, #LF_DYN                 // Q_col
    add     x10, x9, x21, lsl #6            // K_col = Q_col + H * 64
    add     x11, x10, x21, lsl #6           // O_acc = K_col + H * 64
    str     x9,  [sp, #LF_QCOL]
    str     x10, [sp, #LF_KCOL]
    str     x11, [sp, #LF_OACC]

    // Zero O_acc[0..br-1][0..H-1]
    ldr     x22, [sp, #AFA_BR]              // br (1..32)
    mul     x12, x22, x21                   // total floats = br * H (multiple of 32)
    movi    v0.4s, #0
2:  stp     q0, q0, [x11], #32
    stp     q0, q0, [x11], #32
    subs    x12, x12, #16
    b.ne    2b

    // Init m[0..31] = -inf, l[0..31] = 0.0
    movz    w9, #0xff80, lsl #16
    dup     v1.4s, w9
    add     x10, sp, #LF_M
    add     x11, sp, #LF_L
    mov     x12, #4
3:  stp     q1, q1, [x10], #32
    stp     q0, q0, [x11], #32
    subs    x12, x12, #1
    b.ne    3b

    // Pack Q[0..br-1][0..H-1] ONCE into Q_col[H][32]
    ldr     x0, [sp, #AFA_Q]
    ldr     x1, [sp, #AFA_QSTRIDE]
    mov     x2, x22                         // br
    mov     x3, x21                         // head_dim
    ldr     x4, [sp, #LF_QCOL]
    bl      pack_f16_32_rows

    // Compute KV range covering all tokens in [pos0 .. pos0 + br - 1]:
    //   kv_start = max(0, pos0 + 1 - window)
    //   kv_end   = pos0 + br - 1 (inclusive)
    //   rem      = kv_end - kv_start + 1
    ldp     x9, x10, [sp, #AFA_POS0]        // x9 = pos0, x10 = window
    add     x11, x9, #1
    sub     x11, x11, x10                   // pos0 + 1 - window
    cmp     x11, #0
    csel    x11, xzr, x11, lt               // kv_start
    add     x12, x9, x22                    // pos0 + br (= kv_end + 1)
    sub     x13, x12, x11                   // total_kv = (pos0 + br) - kv_start
    ldr     x14, [sp, #AFA_RING]
    udiv    x15, x11, x14
    msub    x15, x15, x14, x11              // cur_slot = kv_start % ring
    str     x11, [sp, #LF_CURPOS]
    str     x15, [sp, #LF_CURSLOT]
    str     x13, [sp, #LF_REM]

    // Enable AMX once for the entire KV tile loop (when backend == AMX)
    cbnz    x20, .Lfa_kv_loop
    AMX_ON

    // ---- KV tile loop (B_c <= FA_COLS contiguous positions, ring-wrap aware)
.Lfa_kv_loop:
    ldr     x19, [sp, #LF_REM]
    cbz     x19, .Lfa_done_kv
    ldr     x25, [sp, #LF_CURSLOT]
    mov     x26, #FA_COLS
    cmp     x19, x26
    csel    x26, x19, x26, lo               // bc = min(FA_COLS, rem)
    ldr     x9, [sp, #AFA_RING]
    sub     x9, x9, x25                     // slots left before ring wrap
    cmp     x26, x9
    csel    x26, x9, x26, hi                // clamp to contiguous run
    str     x26, [sp, #LF_BC]
    add     x9, x26, #3
    and     x9, x9, #~3
    str     x9, [sp, #LF_KCP]               // kc_p = (bc + 3) & ~3

    // ---- Phase 1: S = Q @ K^T (FP32), 32 positions at a time: K[cur_slot + x23 ..] -> K_col[H][32], zeros after the last one
    mov     x23, #0
9:  lsl     x1, x21, #1                     // k_stride = H * 2 bytes
    ldr     x0, [sp, #AFA_K]
    add     x9, x25, x23
    madd    x0, x9, x1, x0
    sub     x2, x26, x23
    mov     x9, #32
    cmp     x2, x9
    csel    x2, x2, x9, lo
    mov     x3, x21                         // head_dim
    ldr     x4, [sp, #LF_KCOL]
    bl      pack_f16_32_rows

    ldr     x0, [sp, #LF_KCOL]              // X = K_col
    ldr     x1, [sp, #LF_QCOL]              // Y = Q_col
    mov     x2, x21                         // K = head_dim
    add     x3, sp, #LF_S
    add     x3, x3, x23, lsl #2             // out = S[br][x23 ..] fp32
    mov     x4, x22                         // br
    cbnz    x20, 10f
    mov     x5, #(4 * FA_COLS)
    bl      amx_fma16_wide_32x32
    b       11f
10: mov     x5, #0                          // scales = NULL
    mov     x6, #(4 * FA_COLS)
    mov     w7, #1                          // first_chunk = 1 (overwrite)
    bl      _sme_fmopa_f16_32x32_chunk
11: add     x23, x23, #32
    cmp     x23, x26
    b.lo    9b

    // ---- Phase 2: Vectorized Online Softmax per query token t = 0 .. br - 1
    // Applies exact causal + sliding-window mask, scale, optional softcap, exp, updates m/l/alpha,
    // and writes contiguous FP16 P_row[t][0..bc-1]. Only the groups of 16 positions that token t sees are computed.
    FA_CONST
    mov     x23, #0                         // t = 0 .. br - 1
.Lfa_sm_tok:
    ldp     x9, x10, [sp, #AFA_POS0]        // x9 = pos0, x10 = window
    add     x9, x9, x23                     // p_q = pos0 + t
    ldr     x11, [sp, #LF_CURPOS]
    // j_lo = max(0, (p_q - window + 1) - cur_pos)
    sub     x13, x9, x10
    add     x13, x13, #1
    sub     x13, x13, x11
    cmp     x13, #0
    csel    x13, xzr, x13, lt
    // j_hi = min(bc, (p_q + 1) - cur_pos)
    add     x14, x9, #1
    sub     x14, x14, x11
    cmp     x14, x26
    csel    x14, x26, x14, gt
    cmp     x13, x14
    b.ge    .Lfa_sm_skip                    // no valid keys for this token in this tile!

    and     x27, x13, #~15                  // computed: positions x27 to x28
    add     x28, x14, #15
    and     x28, x28, #~15
    add     x24, sp, #LF_S
    add     x24, x24, x23, lsl #9           // s_row = S + t * 4 * FA_COLS
.if FA_COLS != 128
.error "strides of S and P_row"
.endif
    // Mask S[t][x27..j_lo-1] and S[t][j_hi..x28-1] with -inf
    movz    w10, #0xff80, lsl #16           // -inf
    mov     x11, x27
20: cmp     x11, x13
    b.hs    21f
    str     w10, [x24, x11, lsl #2]
    add     x11, x11, #1
    b       20b
21: mov     x11, x14
22: cmp     x11, x28
    b.hs    23f
    str     w10, [x24, x11, lsl #2]
    add     x11, x11, #1
    b       22b
23: add     x24, x24, x27, lsl #2           // the first one computed
    sub     x19, x28, x27                   // how many

    // The scale (positive, so -inf stays) is applied on the fly, except before a softcap (preserves -inf)
    fmov    s23, s22
    ldr     s0, [sp, #AFA_CAP]
    fcmp    s0, #0.0
    b.eq    25f
    mov     x11, x24
    mov     x12, x19
24: ldp     q1, q2, [x11]
    ldp     q3, q4, [x11, #32]
    fmul    v1.4s, v1.4s, v22.s[0]
    fmul    v2.4s, v2.4s, v22.s[0]
    fmul    v3.4s, v3.4s, v22.s[0]
    fmul    v4.4s, v4.4s, v22.s[0]
    stp     q1, q2, [x11], #32
    stp     q3, q4, [x11], #32
    subs    x12, x12, #16
    b.ne    24b
    mov     x0, x24
    mov     x1, x19
    bl      _k_softcap
    FA_CONST
    fmov    s23, #1.0

25: // Find m_tile = scale * max(S[t]), which is the maximum of the scaled scores
    movz    w10, #0xff80, lsl #16
    dup     v1.4s, w10
    mov     v2.16b, v1.16b
    mov     v3.16b, v1.16b
    mov     v4.16b, v1.16b
    mov     x11, x24
    mov     x12, x19
26: ldp     q5, q6, [x11], #32
    ldp     q7, q16, [x11], #32
    fmax    v1.4s, v1.4s, v5.4s
    fmax    v2.4s, v2.4s, v6.4s
    fmax    v3.4s, v3.4s, v7.4s
    fmax    v4.4s, v4.4s, v16.4s
    subs    x12, x12, #16
    b.ne    26b
    fmax    v1.4s, v1.4s, v2.4s
    fmax    v3.4s, v3.4s, v4.4s
    fmax    v1.4s, v1.4s, v3.4s
    fmaxv   s1, v1.4s
    fmul    s1, s1, s23                     // s1 = m_tile

    // Update m[t] and compute alpha[t] = exp(m_old - m_new)
    add     x14, sp, #LF_M
    ldr     s2, [x14, x23, lsl #2]          // m_old
    fmax    s3, s2, s1                      // m_new
    str     s3, [x14, x23, lsl #2]
    dup     v20.4s, v3.s[0]
    fcmp    s2, s3
    b.eq    27f                             // m_old == m_new -> alpha = 1.0
    fmov    w15, s2
    movz    w10, #0xff80, lsl #16
    cmp     w15, w10
    b.eq    28f                             // m_old == -inf -> alpha = 0.0
    fsub    s17, s2, s3                     // m_old - m_new < 0
    dup     v17.4s, v17.s[0]
    FA_EXP  v17, v5, v6, v7
    b       29f
27: fmov    s17, #1.0
    b       29f
28: movi    d17, #0
29: add     x14, sp, #LF_ALPHA
    str     s17, [x14, x23, lsl #2]

    // Vectorized P = exp(S[t] - m_new), sum l_tile, pack contiguous FP16 -> P_row[t], zeros where nothing was computed
    add     x12, sp, #LF_PROW
    add     x12, x12, x23, lsl #8           // P_row + t * 2 * FA_COLS
    movi    v18.2d, #0                      // l_tile accum 0
    movi    v19.2d, #0                      // l_tile accum 1
    cbz     x27, 30f
    mov     x13, x27
291:stp     q18, q19, [x12], #32
    subs    x13, x13, #16
    b.ne    291b
30:
.rept 2
    ldp     q0, q1, [x24], #32
    fmul    v0.4s, v0.4s, v23.s[0]
    fmul    v1.4s, v1.4s, v23.s[0]
    fsub    v0.4s, v0.4s, v20.4s
    fsub    v1.4s, v1.4s, v20.4s
    FA_EXP  v0, v2, v4, v6
    FA_EXP  v1, v3, v5, v7
    fadd    v18.4s, v18.4s, v0.4s
    fadd    v19.4s, v19.4s, v1.4s
    fcvtn   v0.4h, v0.4s
    fcvtn2  v0.8h, v1.4s
    str     q0, [x12], #16
.endr
    subs    x19, x19, #16
    b.ne    30b

    // l[t] = l[t] * alpha[t] + l_tile
    fadd    v18.4s, v18.4s, v19.4s
    faddp   v18.4s, v18.4s, v18.4s
    faddp   s18, v18.2s
    add     x14, sp, #LF_L
    ldr     s5, [x14, x23, lsl #2]
    fmadd   s18, s5, s17, s18
    str     s18, [x14, x23, lsl #2]
    b       31f

.Lfa_sm_skip:
    // Token t has zero visible keys in this KV tile: alpha[t] = 1.0, P_row[t] = 0
    fmov    s4, #1.0
    add     x14, sp, #LF_ALPHA
    str     s4, [x14, x23, lsl #2]
    add     x12, sp, #LF_PROW
    add     x12, x12, x23, lsl #8
    mov     x28, #0

31: movi    v0.2d, #0                       // zeros up to a multiple of 16 positions
32: cmp     x28, x26
    b.hs    33f
    stp     q0, q0, [x12], #32
    add     x28, x28, #16
    b       32b
33: add     x23, x23, #1
    cmp     x23, x22
    b.lo    .Lfa_sm_tok

    // Transpose P_row[br][bc] -> P_col[bc][32] (for Y operand of P @ V)
    add     x0, sp, #LF_PROW
    mov     x1, #(2 * FA_COLS)
    mov     x2, x22                         // br
    add     x3, x26, #7
    and     x3, x3, #~7
    add     x4, sp, #LF_PCOL
    bl      pack_f16_32_rows

    // ---- Phase 3a: Lazy Online Rescale O_acc[t][0..H-1] *= alpha[t] (skip 0.0 or 1.0!)
    ldr     x24, [sp, #LF_OACC]
    lsl     x27, x21, #2                    // o_acc row stride = H * 4 bytes
    mov     x23, #0
35: add     x14, sp, #LF_ALPHA
    ldr     s0, [x14, x23, lsl #2]
    fmov    w9, s0
    cbz     w9, 37f                         // alpha == 0.0 (first tile, O_acc already 0)
    movz    w10, #0x3f80, lsl #16
    cmp     w9, w10
    b.eq    37f                             // alpha == 1.0 (no new max)
    dup     v0.4s, v0.s[0]
    madd    x0, x23, x27, x24
    mov     x1, x21
36: ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    fmul    v1.4s, v1.4s, v0.4s
    fmul    v2.4s, v2.4s, v0.4s
    fmul    v3.4s, v3.4s, v0.4s
    fmul    v4.4s, v4.4s, v0.4s
    stp     q1, q2, [x0], #32
    stp     q3, q4, [x0], #32
    subs    x1, x1, #16
    b.ne    36b
37: add     x23, x23, #1
    cmp     x23, x22
    b.lo    35b

    // ---- Phase 3b: Batched Value Accumulation O_acc += P @ V in 32-dim slices
    lsl     x28, x21, #1                    // v_stride = H * 2 bytes
    ldr     x19, [sp, #AFA_V]
    madd    x19, x25, x28, x19              // v_tile_base = V + cur_slot * H * 2
    mov     x23, #0                         // d0 = 0, 32, ..., H - 32
40: // Gather bc rows of V[cur_slot + k][d0..d0+31] into V_slice[0..bc-1] (zero transpose!)
    add     x0, x19, x23, lsl #1            // src = v_tile_base + d0 * 2
    add     x1, sp, #LF_VSLICE              // dst = V_slice
    mov     x2, x26                         // bc
41: ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    add     x0, x0, x28
    stp     q0, q1, [x1], #32
    stp     q2, q3, [x1], #32
    subs    x2, x2, #1
    b.ne    41b
    // Zero-pad rows bc .. kc_p - 1 (at most 3 rows) to prevent 0 * NaN
    ldr     x2, [sp, #LF_KCP]
    subs    x2, x2, x26
    b.eq    43f
    movi    v0.2d, #0
42: stp     q0, q0, [x1], #32
    stp     q0, q0, [x1], #32
    subs    x2, x2, #1
    b.ne    42b
43: // dO[br][32] = P_col^T @ V_slice (reusing FA_S buffer!)
    add     x0, sp, #LF_VSLICE              // X = V_slice
    add     x1, sp, #LF_PCOL                // Y = P_col
    ldr     x2, [sp, #LF_KCP]               // K = kc_p (multiple of 4)
    add     x3, sp, #LF_S                   // out = dO[br][32] fp32
    mov     x4, x22                         // br
    cbnz    x20, 44f
    mov     x5, #128
    bl      amx_fma16_wide_32x32
    b       45f
44: mov     x5, #0
    mov     x6, #128
    mov     w7, #1
    bl      _sme_fmopa_f16_32x32_chunk
45: // O_acc[t][d0..d0+31] += dO[t][0..31] for t = 0 .. br - 1
    add     x0, sp, #LF_S                   // dO cursor
    add     x1, x24, x23, lsl #2            // O_acc + d0 * 4
    mov     x2, x22                         // br
46: ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    add     x0, x0, #128
    ldp     q16, q17, [x1]
    ldp     q18, q19, [x1, #32]
    ldp     q20, q21, [x1, #64]
    ldp     q22, q23, [x1, #96]
    fadd    v16.4s, v16.4s, v0.4s
    fadd    v17.4s, v17.4s, v1.4s
    fadd    v18.4s, v18.4s, v2.4s
    fadd    v19.4s, v19.4s, v3.4s
    fadd    v20.4s, v20.4s, v4.4s
    fadd    v21.4s, v21.4s, v5.4s
    fadd    v22.4s, v22.4s, v6.4s
    fadd    v23.4s, v23.4s, v7.4s
    stp     q16, q17, [x1]
    stp     q18, q19, [x1, #32]
    stp     q20, q21, [x1, #64]
    stp     q22, q23, [x1, #96]
    add     x1, x1, x27                     // next token in O_acc
    subs    x2, x2, #1
    b.ne    46b

    add     x23, x23, #32
    cmp     x23, x21
    b.lo    40b

    // Advance KV tile (cur_pos, cur_slot with wrap, rem)
    ldr     x9, [sp, #LF_CURPOS]
    add     x9, x9, x26
    str     x9, [sp, #LF_CURPOS]
    add     x25, x25, x26
    ldr     x10, [sp, #AFA_RING]
    cmp     x25, x10
    csel    x25, xzr, x25, hs
    str     x25, [sp, #LF_CURSLOT]
    ldr     x11, [sp, #LF_REM]
    sub     x11, x11, x26
    str     x11, [sp, #LF_REM]
    b       .Lfa_kv_loop

.Lfa_done_kv:
    cbnz    x20, 50f
    AMX_OFF

50: // ---- Phase 4: Final Normalization out[t][0..H-1] = O_acc[t][0..H-1] / l[t]
    ldr     x24, [sp, #LF_OACC]
    ldr     x25, [sp, #AFA_OUT]
    ldr     x26, [sp, #AFA_OSTRIDE]
    lsl     x27, x21, #2                    // O_acc row stride = H * 4
    fmov    s1, #1.0
    mov     x23, #0
51: add     x14, sp, #LF_L
    ldr     s0, [x14, x23, lsl #2]
    fdiv    s0, s1, s0                      // 1.0 / l[t]
    dup     v0.4s, v0.s[0]
    madd    x0, x23, x27, x24               // src = O_acc[t]
    madd    x1, x23, x26, x25               // dst = out[t]
    mov     x2, x21                         // head_dim
52: ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x0], #32
    fmul    v2.4s, v2.4s, v0.4s
    fmul    v3.4s, v3.4s, v0.4s
    fmul    v4.4s, v4.4s, v0.4s
    fmul    v5.4s, v5.4s, v0.4s
    stp     q2, q3, [x1], #32
    stp     q4, q5, [x1], #32
    subs    x2, x2, #16
    b.ne    52b
    add     x23, x23, #1
    cmp     x23, x22
    b.lo    51b

    mov     sp, x29
    EPILOGUE
