// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Universal Apple AMX (M2/M3) + ARMv9 SME (M4/M5) accelerators for CPU LLM inference.
// Architecture-agnostic operators (no model-specific specialization):
//   1. k_amx_flash_attn_prefill: universal batched FlashAttention-2 (B_r=32, B_c=128) using
//      AMX FMA16 WIDE (FP16 x FP16 -> exact FP32 accumulation + STZI) on M2/M3 or
//      SME 2-way FP16->FP32 FMOPA on M4/M5. Supports any head_dim multiple of 32 (<=768),
//      causal mask, sliding-window attention with ring-buffer wrap, arbitrary scale, and softcap.
//   2. Apple M4/M5 ARMv9 SME (FEAT_SME, SVL=512-bit / 64B) runtime backend:
//      - sme_available(): sysctlbyname("hw.optional.arm.FEAT_SME") + rdsvl == 64 check.
//      - sme_fmopa_32x32_chunk(): exact IEEE-754 FP32 32x32 outer-product tile kernel.
//      - sme_fmopa_f16_32x32_chunk(): 2-way widening FP16->FP32 32x32 tile kernel with
//        optional per-token FP32 scale and arbitrary output stride.
#include "asm.h"
#include "exp2.h"

// Apple AMX instruction macros (M2/M3)
.macro AMX op, reg
    .inst   0x00201000 | (\op) << 5 | (\reg)
.endm
.macro LDX reg
    AMX     0, \reg
    LOAD_FOUR 0, \reg
.endm
.macro LDY reg
    AMX     1, \reg
    LOAD_FOUR 1, \reg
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
    .zero   2048                            // 1024 FP16 zeros for row padding
.p2align 6
fa_mask:                                    // added to 32 scores: 0, or -inf for tokens that do not see the key
    .fill   32, 4, 0
    .fill   32, 4, 0xff800000
    .fill   32, 4, 0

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
    stp     x29, x30, [sp, #-16]!
    bl      _sme_fmopa_f16_32x32_inner
    ldp     x29, x30, [sp], #16
    .inst   0xd503467f                      // smstop
    LOAD_D8_D15
    ret

// Inner body assuming Streaming SVE + ZA are already active (hoists smstart/smstop across panel loops!)
FUNC sme_fmopa_f16_32x32_inner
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

6:  ret

// ================================================================
// Module 2: Universal AMX/SME Batched FlashAttention-2 (Prefill)
// ================================================================

// Pack `n_rows` (1..32) x `n_cols` (multiple of 8, <= 1024) FP16 rows (stride `stride_bytes`)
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
#define AFA_SINK        96
#define AFA_HAS_SINK    100
#define AFA_HEADS       104

// The cached positions go by in tiles of FA_COLS. What follows the softmax (rescaling, the sums of P @ V and their way back
// from AMX) costs the same for a tile of 32 positions as for one of 128.
#define FA_COLS         128                 // a multiple of 32

// Local stack frame layout (256-byte aligned SP; all fixed base offsets encode in 1 add imm!)
//   [sp + 0    .. 255]   scalars (args copy + dynamic pointers + loop state), d8-d15
//   [sp + 4096 .. ]      S[FA_COLS][32] (fp32, 16 KB; reused as dO[32][32] in Phase 3)
//   [sp + 20480 .. ]     V_slice[FA_COLS][32] (fp16, 8 KB, 256B aligned)
//   [sp + 28672 .. ]     dynamic: K_col (H * 2 FA_COLS B), then for each head SF_SIZE, Q_col (H * 64 B), O_acc (H * 128 B)
#define LF_SME          96
#define LF_QCOL         104
#define LF_KCOL         112
#define LF_OACC         120
#define LF_CURPOS       128
#define LF_CURSLOT      136
#define LF_REM          144
#define LF_KCP          152
#define LF_SCALE        160
#define LF_HEADS        168
#define LF_SOFT         176
#define LF_KEEP         192
#define LF_S            4096
#define LF_VSLICE       20480
#define LF_DYN          28672
// of LF_SOFT, a head: its largest score and the sum of its weights so far, what the last tile made of the sums before it, and
// the weights of the tile
#define SF_M            0
#define SF_L            128
#define SF_ALPHA        256
#define SF_P            512
#define SF_SIZE         (SF_P + FA_COLS * 64)

// The scores of a key, x16, plus 32 floats at x15
.macro FA_MASK
    ldp     q0, q1, [x15]
    ldp     q2, q3, [x15, #32]
    ldp     q4, q5, [x15, #64]
    ldp     q6, q7, [x15, #96]
    ldp     q16, q17, [x16]
    ldp     q18, q19, [x16, #32]
    ldp     q20, q21, [x16, #64]
    ldp     q22, q23, [x16, #96]
    fadd    v0.4s, v0.4s, v16.4s
    fadd    v1.4s, v1.4s, v17.4s
    fadd    v2.4s, v2.4s, v18.4s
    fadd    v3.4s, v3.4s, v19.4s
    fadd    v4.4s, v4.4s, v20.4s
    fadd    v5.4s, v5.4s, v21.4s
    fadd    v6.4s, v6.4s, v22.4s
    fadd    v7.4s, v7.4s, v23.4s
    stp     q0, q1, [x16]
    stp     q2, q3, [x16, #32]
    stp     q4, q5, [x16, #64]
    stp     q6, q7, [x16, #96]
.endm
// Weights of 8 tokens for a key: exponents of the maximum in \b0, \b1, sums in \l0, \l1
.macro FA_WEIGHTS b0, b1, l0, l1
    ldp     q0, q1, [x0], #32
    FA_EXP  v0, \b0, v2, v4, v6, 0
    FA_EXP  v1, \b1, v3, v5, v7, 0
    fadd    \l0\().4s, \l0\().4s, v0.4s
    fadd    \l1\().4s, \l1\().4s, v1.4s
    fcvtn   v0.4h, v0.4s
    fcvtn2  v0.8h, v1.4s
    str     q0, [x1], #16
.endm

// void k_amx_flash_attn_prefill(const struct amx_fa_args *args, int64_t use_sme)
FUNC k_amx_flash_attn_prefill
    PROLOGUE
    mov     x19, x0                         // args ptr
    mov     x20, x1                         // use_sme (0 = AMX, 1 = SME)
    ldr     x21, [x19, #AFA_H]              // head_dim (multiple of 32, <= 768)

    ldr     x28, [x19, #AFA_HEADS]          // heads, 0 = 1
    cmp     x28, #0
    csinc   x28, x28, xzr, ne

    // Dynamic stack allocation: LF_DYN + 256 H + heads (SF_SIZE + 192 H) + 256 alignment slack, probed every 16 KB: 292 KB for heads of 512 values in all,
    // 415 KB for the most there may be, 2 heads of 576. The stack of a thread has 512 KB
    lsl     x9, x21, #8                     // K_col: head_dim * 256
    add     x10, x21, x21, lsl #1
    mov     x11, #SF_SIZE
    add     x10, x11, x10, lsl #6
    madd    x9, x10, x28, x9
    mov     x11, #(LF_DYN + 256)
    add     x9, x9, x11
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

    // Copy the first 96 bytes of struct amx_fa_args into [sp + 0..95]
    ldp     q0, q1, [x19]
    ldp     q2, q3, [x19, #32]
    ldp     q4, q5, [x19, #64]
    stp     q0, q1, [sp]
    stp     q2, q3, [sp, #32]
    stp     q4, q5, [sp, #64]
    str     x20, [sp, #LF_SME]
    stp     d8, d9, [sp, #LF_KEEP]
    stp     d10, d11, [sp, #(LF_KEEP + 16)]
    stp     d12, d13, [sp, #(LF_KEEP + 32)]
    stp     d14, d15, [sp, #(LF_KEEP + 48)]

    // Dynamic buffer pointers (all 256B aligned since H is multiple of 32)
    add     x9, sp, #LF_DYN                 // K_col
    add     x10, x9, x21, lsl #8            // soft = K_col + H * 256
    mov     x14, #SF_SIZE
    madd    x11, x14, x28, x10              // Q_col = soft + heads * SF_SIZE
    mul     x12, x21, x28
    add     x13, x11, x12, lsl #6           // O_acc = Q_col + heads * H * 64
    str     x9,  [sp, #LF_KCOL]
    stp     x28, x10, [sp, #LF_HEADS]
    str     x11, [sp, #LF_QCOL]
    str     x13, [sp, #LF_OACC]

    // Zero O_acc[heads][0..br-1][0..H-1]
    ldr     x22, [sp, #AFA_BR]              // br (1..32)
    lsl     x12, x12, #5
    movi    v0.4s, #0
2:  stp     q0, q0, [x13], #32
    stp     q0, q0, [x13], #32
    subs    x12, x12, #16
    b.ne    2b

    // Init m[0..31] = has_sink ? sink : -inf, l[0..31] = has_sink ? 1.0 : 0.0
    ldr     w11, [x19, #AFA_HAS_SINK]
    movz    w9, #0xff80, lsl #16
    dup     v1.4s, w9
    cbz     w11, 3f
    ldr     s1, [x19, #AFA_SINK]
    dup     v1.4s, v1.s[0]
    fmov    v0.4s, #1.0
3:  mov     x13, x10
    mov     x12, #4
4:  stp     q0, q0, [x13, #SF_L]
    stp     q1, q1, [x13], #32
    subs    x12, x12, #1
    b.ne    4b
    add     x10, x10, x14
    subs    x28, x28, #1
    b.ne    3b

    // Pack Q[0..br-1][0..H-1] of each head ONCE into its Q_col[H][32]
    ldr     x24, [sp, #AFA_Q]
    ldp     x28, x27, [sp, #LF_HEADS]
    ldr     x27, [sp, #LF_QCOL]
5:  mov     x0, x24
    ldr     x1, [sp, #AFA_QSTRIDE]
    mov     x2, x22                         // br
    mov     x3, x21                         // head_dim
    mov     x4, x27
    bl      pack_f16_32_rows
    add     x24, x24, x21, lsl #1
    add     x27, x27, x21, lsl #6
    subs    x28, x28, #1
    b.ne    5b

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
    add     x9, x26, #3
    and     x9, x9, #~3
    str     x9, [sp, #LF_KCP]               // kc_p = (bc + 3) & ~3

    // K[cur_slot ..] -> K_col[4][H][32], 32 positions at a time, zeros after the last one: once for all heads
    mov     x23, #0
8:  lsl     x1, x21, #1                     // k_stride = H * 2 bytes
    ldr     x0, [sp, #AFA_K]
    add     x9, x25, x23
    madd    x0, x9, x1, x0
    sub     x2, x26, x23                    // rows, as many as 32
    mov     x9, #32
    cmp     x2, x9
    csel    x2, x2, x9, lo
    mov     x3, x21                         // head_dim
    ldr     x4, [sp, #LF_KCOL]
    lsl     x9, x23, #1
    madd    x4, x9, x21, x4
    bl      pack_f16_32_rows
    add     x23, x23, #32
    cmp     x23, x26
    b.lo    8b
    mov     x28, #0                         // head

    // ---- Phase 1: S = K @ Q^T (FP32), 32 positions at a time. A row per position, so that a lane of the softmax is a token,
    // and the weights are in the order that P @ V reads.
fa_amx_head:
    mov     x23, #0
9:  ldr     x0, [sp, #LF_QCOL]              // X = Q_col of the head
    mul     x9, x28, x21
    add     x0, x0, x9, lsl #6
    ldr     x1, [sp, #LF_KCOL]              // Y = K_col
    lsl     x9, x23, #1
    madd    x1, x9, x21, x1
    mov     x2, x21                         // K = head_dim
    add     x3, sp, #LF_S
    add     x3, x3, x23, lsl #7             // out = S[x23 ..][32] fp32
    sub     x4, x26, x23                    // positions
    mov     x9, #32
    cmp     x4, x9
    csel    x4, x4, x9, lo
    cbnz    x20, 10f
    mov     x5, #128
    bl      amx_fma16_wide_32x32
    b       11f
10: mov     x5, #0                          // scales = NULL
    mov     x6, #128
    mov     w7, #1                          // first_chunk = 1 (overwrite)
    bl      _sme_fmopa_f16_32x32_chunk
11: add     x23, x23, #32
    cmp     x23, x26
    b.lo    9b

    // ---- Phase 2: Online Softmax, all tokens at once: 32 lanes in 8 registers. First the optional softcap.
    ldr     s22, [sp, #AFA_SCALE]
    ldr     s0, [sp, #AFA_CAP]
    fcmp    s0, #0.0
    b.eq    13f
    add     x0, sp, #LF_S
    lsl     x1, x26, #5
    mov     x11, x0
    mov     x12, x1
12: ldp     q1, q2, [x11]
    ldp     q3, q4, [x11, #32]
    fmul    v1.4s, v1.4s, v22.s[0]
    fmul    v2.4s, v2.4s, v22.s[0]
    fmul    v3.4s, v3.4s, v22.s[0]
    fmul    v4.4s, v4.4s, v22.s[0]
    stp     q1, q2, [x11], #32
    stp     q3, q4, [x11], #32
    subs    x12, x12, #16
    b.ne    12b
    bl      _k_softcap
    fmov    s22, #1.0
13: str     s22, [sp, #LF_SCALE]

    // -inf where a token does not see a position: those after it (tokens 0 .. p - pos0 - 1 of position p) ...
    ldp     x9, x10, [sp, #AFA_POS0]        // x9 = pos0, x10 = window
    ldr     x11, [sp, #LF_CURPOS]
    ADDR    x12, fa_mask
    sub     x13, x11, x9                    // p - pos0, p = first position of the tile
    mov     x14, #1
    cmp     x13, x14
    csel    x14, x13, x14, gt               // tokens that do not see it: from 1 up
    sub     x17, x14, x13                   // the first such position in the tile
14: cmp     x17, x26
    b.ge    15f
    mov     x15, #64
    sub     x15, x15, x14
    add     x15, x12, x15, lsl #2
    add     x16, sp, #LF_S
    add     x16, x16, x17, lsl #7
    FA_MASK
    add     x14, x14, #1
    add     x17, x17, #1
    b       14b
15: // ... and those that have left its window (tokens p + window - pos0 and up)
    add     x14, x13, x10
    mov     x17, #0
16: cmp     x14, x22
    b.ge    17f
    cmp     x17, x26
    b.ge    17f
    mov     x15, #32
    sub     x15, x15, x14
    add     x15, x12, x15, lsl #2
    add     x16, sp, #LF_S
    add     x16, x16, x17, lsl #7
    FA_MASK
    add     x14, x14, #1
    add     x17, x17, #1
    b       16b

17: // The largest score of each token
    movz    w10, #0xff80, lsl #16           // -inf
    .irp    r, v0, v1, v2, v3, v4, v5, v6, v7
    dup     \r\().4s, w10
    .endr
    add     x0, sp, #LF_S
    mov     x12, x26
18: ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x0], #32
    ldp     q20, q21, [x0], #32
    ldp     q22, q23, [x0], #32
    fmax    v0.4s, v0.4s, v16.4s
    fmax    v1.4s, v1.4s, v17.4s
    fmax    v2.4s, v2.4s, v18.4s
    fmax    v3.4s, v3.4s, v19.4s
    fmax    v4.4s, v4.4s, v20.4s
    fmax    v5.4s, v5.4s, v21.4s
    fmax    v6.4s, v6.4s, v22.4s
    fmax    v7.4s, v7.4s, v23.4s
    subs    x12, x12, #1
    b.ne    18b

    // m = max(m_old, tile), alpha = exp(m_old - m), l = l alpha + sum of the weights exp(S - m). Exponent of \r: v8 + \r
    FA_EXP_CONST
    ldr     s29, [sp, #LF_SCALE]
    ldr     x14, [sp, #LF_SOFT]
    mov     x9, #SF_SIZE
    madd    x14, x9, x28, x14               // SF_M of the head
    add     x15, x14, #SF_L
    add     x16, x14, #SF_ALPHA
    add     x1, x14, #SF_P
.macro FA_MAX r, b, l
    ldr     q30, [x14]                      // m_old
    fmul    v\r\().4s, v\r\().4s, v29.s[0]
    fmax    v\r\().4s, v\r\().4s, v30.4s
    str     q\r, [x14], #16
    fsub    v30.4s, v30.4s, v\r\().4s
    mov     v\b\().16b, v28.16b
    fmls    v\b\().4s, v\r\().4s, v24.s[2]
    FA_EXP  v30, v28, v31, v\r, v\l, 2
    str     q30, [x16], #16
    ldr     q\l, [x15], #16
    fmul    v\l\().4s, v\l\().4s, v30.4s
.endm
    FA_MAX  0, 8, 16
    FA_MAX  1, 9, 17
    FA_MAX  2, 10, 18
    FA_MAX  3, 11, 19
    FA_MAX  4, 12, 20
    FA_MAX  5, 13, 21
    FA_MAX  6, 14, 22
    FA_MAX  7, 15, 23
    fmul    s29, s29, v24.s[2]
    mov     v24.s[0], v29.s[0]              // scale log2(e)

    add     x0, sp, #LF_S
    mov     x12, x26
19: FA_WEIGHTS v8, v9, v16, v17
    FA_WEIGHTS v10, v11, v18, v19
    FA_WEIGHTS v12, v13, v20, v21
    FA_WEIGHTS v14, v15, v22, v23
    subs    x12, x12, #1
    b.ne    19b
    sub     x15, x15, #128
    stp     q16, q17, [x15]
    stp     q18, q19, [x15, #32]
    stp     q20, q21, [x15, #64]
    stp     q22, q23, [x15, #96]
    ldr     x12, [sp, #LF_KCP]              // zeros up to a multiple of 4 positions
    movi    v0.2d, #0
20: cmp     x12, x26
    b.eq    21f
    stp     q0, q0, [x1], #32
    stp     q0, q0, [x1], #32
    sub     x12, x12, #1
    b       20b
21: add     x28, x28, #1
    ldr     x9, [sp, #LF_HEADS]
    cmp     x28, x9
    b.lo    fa_amx_head

    // ---- Phase 3: Batched Value Accumulation O_acc = O_acc * alpha + P @ V in 32-dim slices, V read once for all heads
    lsl     x28, x21, #1                    // v_stride = H * 2 bytes
    lsl     x27, x21, #2                    // O_acc row stride = H * 4 bytes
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
43: mov     x24, #0                         // head
fa_amx_values:                              // dO[br][32] = P^T @ V_slice (reusing the S buffer!)
    add     x0, sp, #LF_VSLICE              // X = V_slice
    ldr     x1, [sp, #LF_SOFT]
    mov     x9, #SF_SIZE
    madd    x1, x9, x24, x1
    add     x1, x1, #SF_P                   // Y = P of the head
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
45: // O_acc[t][d0..d0+31] = O_acc[t][d0..d0+31] * alpha[t] + dO[t][0..31] for t = 0 .. br - 1
    add     x0, sp, #LF_S                   // dO cursor
    ldr     x3, [sp, #LF_SOFT]
    mov     x9, #SF_SIZE
    madd    x3, x9, x24, x3
    add     x3, x3, #SF_ALPHA
    ldr     x1, [sp, #LF_OACC]
    mul     x9, x24, x21
    add     x1, x1, x9, lsl #7
    add     x1, x1, x23, lsl #2             // O_acc of the head + d0 * 4
    mov     x2, x22                         // br
46: ldr     s24, [x3], #4
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    add     x0, x0, #128
    ldp     q16, q17, [x1]
    ldp     q18, q19, [x1, #32]
    ldp     q20, q21, [x1, #64]
    ldp     q22, q23, [x1, #96]
    fmla    v0.4s, v16.4s, v24.s[0]
    fmla    v1.4s, v17.4s, v24.s[0]
    fmla    v2.4s, v18.4s, v24.s[0]
    fmla    v3.4s, v19.4s, v24.s[0]
    fmla    v4.4s, v20.4s, v24.s[0]
    fmla    v5.4s, v21.4s, v24.s[0]
    fmla    v6.4s, v22.4s, v24.s[0]
    fmla    v7.4s, v23.4s, v24.s[0]
    stp     q0, q1, [x1]
    stp     q2, q3, [x1, #32]
    stp     q4, q5, [x1, #64]
    stp     q6, q7, [x1, #96]
    add     x1, x1, x27                     // next token in O_acc
    subs    x2, x2, #1
    b.ne    46b
    add     x24, x24, #1
    ldr     x9, [sp, #LF_HEADS]
    cmp     x24, x9
    b.lo    fa_amx_values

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
    ldp     x28, x14, [sp, #LF_HEADS]
    add     x14, x14, #SF_L
    mov     x15, #SF_SIZE
    fmov    s1, #1.0
49: mov     x23, #0
51: ldr     s0, [x14, x23, lsl #2]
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
    add     x24, x24, x21, lsl #7           // the next head
    add     x25, x25, x27
    add     x14, x14, x15
    subs    x28, x28, #1
    b.ne    49b

    ldp     d8, d9, [sp, #LF_KEEP]
    ldp     d10, d11, [sp, #(LF_KEEP + 16)]
    ldp     d12, d13, [sp, #(LF_KEEP + 32)]
    ldp     d14, d15, [sp, #(LF_KEEP + 48)]
    mov     sp, x29
    EPILOGUE
