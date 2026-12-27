// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Hand-written ARM64 NEON assembly kernels for Bandwidth-Optimized OLR-W2 (v2):
//   y = P_i8^T * alpha_eff + W2_g128 * r,   where alpha = Q * x,   r = x - Q^T * alpha
//
// Microarchitectural optimizations for Apple Silicon (M2/M3):
//   1. Group-128 W2 scales (544 B per 16x128 = 2.125 bpw, 4x fewer float conversions)
//   2. Non-temporal `ldnp` streaming for W2 weights (reaches ~96% LPDDR5 peak & preserves hot P in L2)
//   3. Compact int8 subspace image P16_i8 (16 B per basis vector per 16 rows) with contiguous & indexed paths
#include "asm.h"
.text

// ---------------------------------------------------------------- k_olr_project
// float k_olr_project(const float *Q, int64_t k, int64_t n, const float *x, float *alpha, float *r)
//   2-pass Modified Gram-Schmidt (n multiple of 16); returns innovation ratio ||r|| / ||x|| in s0.
FUNC k_olr_project
    PROLOGUE
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x4
    mov     x23, x5

    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    mov     x9, x3
    mov     x10, x5
    mov     x11, x2
1:  ldp     q0, q1, [x9], #32
    ldp     q2, q3, [x9], #32
    stp     q0, q1, [x10], #32
    stp     q2, q3, [x10], #32
    fmla    v28.4s, v0.4s, v0.4s
    fmla    v29.4s, v1.4s, v1.4s
    fmla    v30.4s, v2.4s, v2.4s
    fmla    v31.4s, v3.4s, v3.4s
    subs    x11, x11, #16
    b.ne    1b
    fadd    v28.4s, v28.4s, v29.4s
    fadd    v30.4s, v30.4s, v31.4s
    fadd    v28.4s, v28.4s, v30.4s
    faddp   v28.4s, v28.4s, v28.4s
    faddp   s28, v28.2s

    cbz     x20, .Lproj_norm

    // Pass 1: Modified Gram-Schmidt
    mov     x24, #0
    mov     x12, x19
.Lp1_row:
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    mov     x9, x12
    mov     x10, x23
    mov     x11, x21
2:  ldp     q16, q17, [x9], #32
    ldp     q18, q19, [x9], #32
    ldp     q20, q21, [x10], #32
    ldp     q22, q23, [x10], #32
    fmla    v0.4s, v16.4s, v20.4s
    fmla    v1.4s, v17.4s, v21.4s
    fmla    v2.4s, v18.4s, v22.4s
    fmla    v3.4s, v19.4s, v23.4s
    subs    x11, x11, #16
    b.ne    2b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x22, x24, lsl #2]
    dup     v4.4s, v0.s[0]

    mov     x9, x12
    mov     x10, x23
    mov     x11, x21
3:  ldp     q16, q17, [x9], #32
    ldp     q18, q19, [x9], #32
    ldp     q20, q21, [x10]
    ldp     q22, q23, [x10, #32]
    fmls    v20.4s, v16.4s, v4.4s
    fmls    v21.4s, v17.4s, v4.4s
    fmls    v22.4s, v18.4s, v4.4s
    fmls    v23.4s, v19.4s, v4.4s
    stp     q20, q21, [x10], #32
    stp     q22, q23, [x10], #32
    subs    x11, x11, #16
    b.ne    3b

    add     x12, x12, x21, lsl #2
    add     x24, x24, #1
    cmp     x24, x20
    b.lo    .Lp1_row

    // Pass 2: Reorthogonalization
    mov     x24, #0
    mov     x12, x19
.Lp2_row:
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    mov     x9, x12
    mov     x10, x23
    mov     x11, x21
4:  ldp     q16, q17, [x9], #32
    ldp     q18, q19, [x9], #32
    ldp     q20, q21, [x10], #32
    ldp     q22, q23, [x10], #32
    fmla    v0.4s, v16.4s, v20.4s
    fmla    v1.4s, v17.4s, v21.4s
    fmla    v2.4s, v18.4s, v22.4s
    fmla    v3.4s, v19.4s, v23.4s
    subs    x11, x11, #16
    b.ne    4b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    ldr     s1, [x22, x24, lsl #2]
    fadd    s1, s1, s0
    str     s1, [x22, x24, lsl #2]
    dup     v4.4s, v0.s[0]

    mov     x9, x12
    mov     x10, x23
    mov     x11, x21
5:  ldp     q16, q17, [x9], #32
    ldp     q18, q19, [x9], #32
    ldp     q20, q21, [x10]
    ldp     q22, q23, [x10, #32]
    fmls    v20.4s, v16.4s, v4.4s
    fmls    v21.4s, v17.4s, v4.4s
    fmls    v22.4s, v18.4s, v4.4s
    fmls    v23.4s, v19.4s, v4.4s
    stp     q20, q21, [x10], #32
    stp     q22, q23, [x10], #32
    subs    x11, x11, #16
    b.ne    5b

    add     x12, x12, x21, lsl #2
    add     x24, x24, #1
    cmp     x24, x20
    b.lo    .Lp2_row

.Lproj_norm:
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    mov     x10, x23
    mov     x11, x21
6:  ldp     q16, q17, [x10], #32
    ldp     q18, q19, [x10], #32
    fmla    v0.4s, v16.4s, v16.4s
    fmla    v1.4s, v17.4s, v17.4s
    fmla    v2.4s, v18.4s, v18.4s
    fmla    v3.4s, v19.4s, v19.4s
    subs    x11, x11, #16
    b.ne    6b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fcmp    s28, #0.0
    b.le    7f
    fdiv    s0, s0, s28
    fsqrt   s0, s0
    EPILOGUE
7:  fmov    s0, wzr
    EPILOGUE

// ---------------------------------------------------------------- k_olr_quant_r128
// void k_olr_quant_r128(const float *r, int64_t nb128, int8_t *rq, float *rmeta)
//   Quantizes residual r in 128-element groups matching W2_g128 scales.
//   x0 = r (nb128*128 floats), x1 = nb128, x2 = rq (int8), x3 = rmeta ({scale, 1.5*sum(rq)} per 128)
FUNC k_olr_quant_r128
    movz    w9, #0x42fe, lsl #16            // 127.0f
    fmov    s28, w9
    movz    w9, #0x3c01, lsl #16            // 1/127.0f
    movk    w9, #0x0204
    fmov    s29, w9
    fmov    s30, #1.5
.Lq128_blk:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    mov     x9, x0
    mov     w10, #8                         // 8 x 16 = 128 floats
1:  ldp     q0, q1, [x9], #32
    ldp     q2, q3, [x9], #32
    fabs    v0.4s, v0.4s
    fabs    v1.4s, v1.4s
    fabs    v2.4s, v2.4s
    fabs    v3.4s, v3.4s
    fmax    v16.4s, v16.4s, v0.4s
    fmax    v17.4s, v17.4s, v1.4s
    fmax    v18.4s, v18.4s, v2.4s
    fmax    v19.4s, v19.4s, v3.4s
    subs    w10, w10, #1
    b.ne    1b
    fmax    v16.4s, v16.4s, v17.4s
    fmax    v18.4s, v18.4s, v19.4s
    fmax    v16.4s, v16.4s, v18.4s
    fmaxv   s24, v16.4s
    fcmp    s24, #0.0
    b.eq    2f
    fdiv    s25, s28, s24                   // inv_scale = 127 / max
    fmul    s24, s24, s29                   // scale = max / 127
    b       3f
2:  fmov    s25, wzr
    fmov    s24, wzr
3:  movi    v26.4s, #0
    mov     w10, #4                         // 4 x 32 = 128 floats
4:  ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x0], #32
    fmul    v0.4s, v0.4s, v25.s[0]
    fmul    v1.4s, v1.4s, v25.s[0]
    fmul    v2.4s, v2.4s, v25.s[0]
    fmul    v3.4s, v3.4s, v25.s[0]
    fmul    v4.4s, v4.4s, v25.s[0]
    fmul    v5.4s, v5.4s, v25.s[0]
    fmul    v6.4s, v6.4s, v25.s[0]
    fmul    v7.4s, v7.4s, v25.s[0]
    fcvtns  v0.4s, v0.4s
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v6.4s, v6.4s
    fcvtns  v7.4s, v7.4s
    add     v16.4s, v0.4s, v1.4s
    add     v17.4s, v2.4s, v3.4s
    add     v18.4s, v4.4s, v5.4s
    add     v19.4s, v6.4s, v7.4s
    add     v16.4s, v16.4s, v17.4s
    add     v18.4s, v18.4s, v19.4s
    add     v16.4s, v16.4s, v18.4s
    add     v26.4s, v26.4s, v16.4s
    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v0.8b, v0.8h
    sqxtn2  v0.16b, v2.8h
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v6.4h, v6.4s
    sqxtn2  v6.8h, v7.4s
    sqxtn   v4.8b, v4.8h
    sqxtn2  v4.16b, v6.8h
    stp     q0, q4, [x2], #32
    subs    w10, w10, #1
    b.ne    4b
    addv    s26, v26.4s
    scvtf   s26, s26
    fmul    s26, s26, s30                   // 1.5f * sum(rq[0..127])
    stp     s24, s26, [x3], #8
    subs    x1, x1, #1
    b.ne    .Lq128_blk
    ret

// ---------------------------------------------------------------- k_olr_w2_dot16_v2
// void k_olr_w2_dot16_v2(const uint8_t *w2_g128, const int8_t *rq, const float *rmeta, int64_t nb128,
//                        const struct olr_p_desc *pdesc, float *out)
//   struct olr_p_desc { const int8_t *P16_i8; const float *alpha_eff; const int32_t *idx; int64_t k_act; };
//   Note: when idx != NULL, alpha_eff[t] corresponds to idx[t] (compacted by caller).
.macro OLR_W2_STEP w, a, lane
    and     v22.16b, \w\().16b, v28.16b     // bits 0-1 -> rows 0..3   (x 1)
    and     v23.16b, \w\().16b, v29.16b     // bits 2-3 -> rows 4..7   (x 4)
    and     v24.16b, \w\().16b, v30.16b     // bits 4-5 -> rows 8..11  (x 16)
    ushr    v25.16b, \w\().16b, #6          // bits 6-7 -> rows 12..15 (x 1)
    sdot    v16.4s, v22.16b, \a\().4b[\lane]
    sdot    v17.4s, v23.16b, \a\().4b[\lane]
    sdot    v18.4s, v24.16b, \a\().4b[\lane]
    sdot    v19.4s, v25.16b, \a\().4b[\lane]
.endm

.macro P_INT8_FMA aref
    sxtl    v18.8h, v16.8b
    sxtl2   v19.8h, v16.16b
    sxtl    v20.4s, v18.4h
    sxtl2   v21.4s, v18.8h
    sxtl    v22.4s, v19.4h
    sxtl2   v23.4s, v19.8h
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    fmla    v0.4s, v20.4s, \aref
    fmla    v1.4s, v21.4s, \aref
    fmla    v2.4s, v22.4s, \aref
    fmla    v3.4s, v23.4s, \aref
.endm

FUNC k_olr_w2_dot16_v2
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

    // 1. Exact subspace term: v0..v3 = P16_i8^T * alpha_eff (cached L2 loads)
    cbz     x4, .Lw2_v2_init
    ldp     x9, x10, [x4]                   // x9 = P16_i8, x10 = alpha_eff
    ldp     x11, x12, [x4, #16]             // x11 = active_idx (or NULL), x12 = k_act
    cbz     x12, .Lw2_v2_init
    cbnz    x11, .Lp_indexed

    cmp     x12, #4
    b.lo    .Lp_contig_tail
.Lp_contig4:
    ldr     q24, [x10], #16
    ldp     q16, q17, [x9], #32
    P_INT8_FMA v24.s[0]
    mov     v16.16b, v17.16b
    P_INT8_FMA v24.s[1]
    ldp     q16, q17, [x9], #32
    P_INT8_FMA v24.s[2]
    mov     v16.16b, v17.16b
    P_INT8_FMA v24.s[3]
    sub     x12, x12, #4
    cmp     x12, #4
    b.hs    .Lp_contig4
.Lp_contig_tail:
    cbz     x12, .Lw2_v2_init
.Lp_contig1:
    ldr     s24, [x10], #4
    ldr     q16, [x9], #16
    P_INT8_FMA v24.s[0]
    subs    x12, x12, #1
    b.ne    .Lp_contig1
    b       .Lw2_v2_init

.Lp_indexed:
    ldr     w13, [x11], #4
    ldr     s24, [x10], #4
    add     x14, x9, x13, lsl #4
    ldr     q16, [x14]
    P_INT8_FMA v24.s[0]
    subs    x12, x12, #1
    b.ne    .Lp_indexed

    // 2. Non-temporal (`ldnp`) W2 group-128 residual matvec: v0..v3 += W2_g128 * r
.Lw2_v2_init:
    movi    v28.16b, #0x03
    movi    v29.16b, #0x0c
    movi    v30.16b, #0x30
.Lw2_v2_blk:
    ldnp    q4, q5, [x0]                    // 16 fp16 scales (non-temporal)
    add     x0, x0, #32
    ldr     d26, [x2], #8                   // v26.s[0] = rscale, v26.s[1] = rbias
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0

    mov     w9, #4
.Lw2_sub32:
    ldp     q6, q7, [x1], #32
    ldnp    q20, q21, [x0]
    OLR_W2_STEP v20, v6, 0
    OLR_W2_STEP v21, v6, 1
    ldnp    q20, q21, [x0, #32]
    OLR_W2_STEP v20, v6, 2
    OLR_W2_STEP v21, v6, 3
    ldnp    q20, q21, [x0, #64]
    OLR_W2_STEP v20, v7, 0
    OLR_W2_STEP v21, v7, 1
    ldnp    q20, q21, [x0, #96]
    OLR_W2_STEP v20, v7, 2
    OLR_W2_STEP v21, v7, 3
    add     x0, x0, #128
    subs    w9, w9, #1
    b.ne    .Lw2_sub32

    dup     v27.4s, v26.s[1]
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s, #2
    scvtf   v18.4s, v18.4s, #4
    scvtf   v19.4s, v19.4s
    fsub    v16.4s, v16.4s, v27.4s
    fsub    v17.4s, v17.4s, v27.4s
    fsub    v18.4s, v18.4s, v27.4s
    fsub    v19.4s, v19.4s, v27.4s

    fcvtl   v20.4s, v4.4h
    fcvtl2  v21.4s, v4.8h
    fcvtl   v22.4s, v5.4h
    fcvtl2  v23.4s, v5.8h
    fmul    v20.4s, v20.4s, v26.s[0]
    fmul    v21.4s, v21.4s, v26.s[0]
    fmul    v22.4s, v22.4s, v26.s[0]
    fmul    v23.4s, v23.4s, v26.s[0]
    fmla    v0.4s, v16.4s, v20.4s
    fmla    v1.4s, v17.4s, v21.4s
    fmla    v2.4s, v18.4s, v22.4s
    fmla    v3.4s, v19.4s, v23.4s

    subs    x3, x3, #1
    b.ne    .Lw2_v2_blk

    stp     q0, q1, [x5]
    stp     q2, q3, [x5, #32]
    ret

// ---------------------------------------------------------------- k_olr_project_fast
// void k_olr_project_fast(const float *Q, int64_t k, int64_t n, const float *x, float *alpha, float *r)
//   Single-pass orthonormal projection (2x faster than 2-pass MGS when Q is already orthonormal):
//   alpha[j] = dot(Q[j], x), r = x - sum_j alpha[j] * Q[j].  n multiple of 16.
//   Four rows of Q at a time: their dots with the current r in one pass (16 sums, as many as FMLA needs
//   to run at 4 per cycle), then all four are taken off r in another.
.macro DOT_ROW q, a, b, c, d                // adds row \q . r (v24-v27)
    ldp     q28, q29, [\q], #32
    ldp     q30, q31, [\q], #32
    fmla    \a\().4s, v28.4s, v24.4s
    fmla    \b\().4s, v29.4s, v25.4s
    fmla    \c\().4s, v30.4s, v26.4s
    fmla    \d\().4s, v31.4s, v27.4s
.endm
.macro TAKE_ROW q, lane                     // v24-v27 -= v0[lane] * row \q
    ldp     q28, q29, [\q], #32
    ldp     q30, q31, [\q], #32
    fmls    v24.4s, v28.4s, v0.s[\lane]
    fmls    v25.4s, v29.4s, v0.s[\lane]
    fmls    v26.4s, v30.4s, v0.s[\lane]
    fmls    v27.4s, v31.4s, v0.s[\lane]
.endm
.macro SUM4 a, b, c, d
    fadd    \a\().4s, \a\().4s, \b\().4s
    fadd    \c\().4s, \c\().4s, \d\().4s
    fadd    \a\().4s, \a\().4s, \c\().4s
.endm

FUNC k_olr_project_fast
    mov     x9, x5                          // r = x
    mov     x14, x2
1:  ldp     q0, q1, [x3], #32
    ldp     q2, q3, [x3], #32
    stp     q0, q1, [x9], #32
    stp     q2, q3, [x9], #32
    subs    x14, x14, #16
    b.ne    1b
    lsl     x8, x2, #2                      // bytes of a row

2:  subs    x1, x1, #4
    b.lo    5f
    add     x10, x0, x8
    add     x11, x10, x8
    add     x12, x11, x8
    mov     x9, x0
    add     x0, x12, x8                     // the next four
    mov     x13, x5
    mov     x14, x2
.irp v, 0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23
    movi    v\v\().4s, #0
.endr
3:  ldp     q24, q25, [x13], #32
    ldp     q26, q27, [x13], #32
    DOT_ROW x9,  v0,  v1,  v2,  v3
    DOT_ROW x10, v4,  v5,  v6,  v7
    DOT_ROW x11, v16, v17, v18, v19
    DOT_ROW x12, v20, v21, v22, v23
    subs    x14, x14, #16
    b.ne    3b
    SUM4    v0,  v1,  v2,  v3
    SUM4    v4,  v5,  v6,  v7
    SUM4    v16, v17, v18, v19
    SUM4    v20, v21, v22, v23
    faddp   v0.4s, v0.4s, v4.4s
    faddp   v16.4s, v16.4s, v20.4s
    faddp   v0.4s, v0.4s, v16.4s
    str     q0, [x4], #16
    sub     x9, x9, x8                      // back to the start of the rows
    sub     x10, x10, x8
    sub     x11, x11, x8
    sub     x12, x12, x8
    mov     x13, x5
    mov     x14, x2
4:  ldp     q24, q25, [x13]
    ldp     q26, q27, [x13, #32]
    TAKE_ROW x9,  0
    TAKE_ROW x10, 1
    TAKE_ROW x11, 2
    TAKE_ROW x12, 3
    stp     q24, q25, [x13], #32
    stp     q26, q27, [x13], #32
    subs    x14, x14, #16
    b.ne    4b
    b       2b

5:  adds    x1, x1, #4                      // the last ones, one by one
    b.eq    9f
6:  movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    mov     x9, x0
    mov     x13, x5
    mov     x14, x2
7:  ldp     q24, q25, [x13], #32
    ldp     q26, q27, [x13], #32
    DOT_ROW x9, v0, v1, v2, v3
    subs    x14, x14, #16
    b.ne    7b
    SUM4    v0, v1, v2, v3
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x4], #4
    mov     x13, x5
    mov     x14, x2
8:  ldp     q24, q25, [x13]
    ldp     q26, q27, [x13, #32]
    TAKE_ROW x0, 0
    stp     q24, q25, [x13], #32
    stp     q26, q27, [x13], #32
    subs    x14, x14, #16
    b.ne    8b
    subs    x1, x1, #1
    b.ne    6b
9:  ret

// ---------------------------------------------------------------- k_w4_dot8_nt
// void k_w4_dot8_nt(const uint8_t *w, const int8_t *qs, const float *scales, size_t nb, float *out)
//   Non-temporal (`ldnp`) 8-row W4 matvec: reaches ~90.5 GB/s on 4 P-cores while preserving hot P in L2!
.macro W4_NT_STEP w, a, lane
    shl     v24.16b, \w\().16b, #4
    and     v25.16b, \w\().16b, v31.16b
    sdot    v2.4s, v24.16b, \a\().4b[\lane]
    sdot    v3.4s, v25.16b, \a\().4b[\lane]
.endm

FUNC k_w4_dot8_nt
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v31.16b, #0xf0
1:  ldnp    q4, q16, [x0]
    ldnp    q17, q18, [x0, #32]
    ldnp    q19, q20, [x0, #64]
    ldnp    q21, q22, [x0, #96]
    ldr     q23, [x0, #128]
    add     x0, x0, #W4_BLOCK
    ldp     q6, q7, [x1], #32
    movi    v2.4s, #0
    movi    v3.4s, #0
    W4_NT_STEP v16, v6, 0
    W4_NT_STEP v17, v6, 1
    W4_NT_STEP v18, v6, 2
    W4_NT_STEP v19, v6, 3
    W4_NT_STEP v20, v7, 0
    W4_NT_STEP v21, v7, 1
    W4_NT_STEP v22, v7, 2
    W4_NT_STEP v23, v7, 3
    ld1r    {v28.4s}, [x2], #4
    fcvtl   v5.4s, v4.4h
    fcvtl2  v4.4s, v4.8h
    scvtf   v2.4s, v2.4s, #4
    scvtf   v3.4s, v3.4s, #4
    fmul    v5.4s, v5.4s, v28.4s
    fmul    v4.4s, v4.4s, v28.4s
    fmla    v0.4s, v2.4s, v5.4s
    fmla    v1.4s, v3.4s, v4.4s
    subs    x3, x3, #1
    b.ne    1b
    stp     q0, q1, [x4]
    ret

// ---------------------------------------------------------------- k_w2_dot16_nt
// void k_w2_dot16_nt(const uint8_t *w, size_t n, const int8_t *codes, float bias, float *out)
//   Non-temporal (`ldnp`) 16-row W2 screen matvec: preserves hot OLR subspace P in L2 during draft lm_head!
//   Two banks of sums: four SDOT of latency 3 in a row on one sum would take 12 cycles per 64 bytes, more
//   than the 8 of the 32 instructions.
.macro W2_NT_STEP w, a, lane, s0, s1, s2, s3
    and     v24.16b, \w\().16b, v28.16b
    and     v25.16b, \w\().16b, v29.16b
    and     v26.16b, \w\().16b, v30.16b
    ushr    v27.16b, \w\().16b, #6
    sdot    \s0\().4s, v24.16b, \a\().4b[\lane]
    sdot    \s1\().4s, v25.16b, \a\().4b[\lane]
    sdot    \s2\().4s, v26.16b, \a\().4b[\lane]
    sdot    \s3\().4s, v27.16b, \a\().4b[\lane]
.endm

FUNC k_w2_dot16_nt
    ldnp    q4, q5, [x0]                    // the scales, kept on the stack
    ldnp    q6, q7, [x0, #32]
    add     x0, x0, #64
    stp     q4, q5, [sp, #-64]!
    stp     q6, q7, [sp, #32]
    dup     v16.4s, v0.s[0]
.irp v, 0,1,2,3,4,5,6,7
    movi    v\v\().4s, #0
.endr
    movi    v28.16b, #0x03
    movi    v29.16b, #0x0c
    movi    v30.16b, #0x30
1:  ldr     q17, [x2], #16
    ldnp    q18, q19, [x0]
    ldnp    q20, q21, [x0, #32]
    add     x0, x0, #64
    W2_NT_STEP v18, v17, 0, v0, v1, v2, v3
    W2_NT_STEP v19, v17, 1, v4, v5, v6, v7
    W2_NT_STEP v20, v17, 2, v0, v1, v2, v3
    W2_NT_STEP v21, v17, 3, v4, v5, v6, v7
    subs    x1, x1, #16
    b.ne    1b
    add     v0.4s, v0.4s, v4.4s
    add     v1.4s, v1.4s, v5.4s
    add     v2.4s, v2.4s, v6.4s
    add     v3.4s, v3.4s, v7.4s
    ldp     q6, q7, [sp, #32]
    ldp     q4, q5, [sp], #64
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s, #2
    scvtf   v2.4s, v2.4s, #4
    scvtf   v3.4s, v3.4s
    fsub    v0.4s, v0.4s, v16.4s
    fsub    v1.4s, v1.4s, v16.4s
    fsub    v2.4s, v2.4s, v16.4s
    fsub    v3.4s, v3.4s, v16.4s
    fmul    v0.4s, v0.4s, v4.4s
    fmul    v1.4s, v1.4s, v5.4s
    fmul    v2.4s, v2.4s, v6.4s
    fmul    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x3]
    stp     q2, q3, [x3, #32]
    ret
