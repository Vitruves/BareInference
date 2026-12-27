// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Vector kernels that the architectures of src/arch share: products, norm, activations. Any n, unless a comment says otherwise.
#include "asm.h"
#include "act.h"

.section __TEXT,__const
EXPT_DATA expm1_2x, 2.88539004, -0.346573591, -10.0, 10.0, 2.0, 1.99999988, 1.33332348, 0.66667521, 0.267729521, 0.0888481066
EXPT_DATA expm1_x, 1.44269502, -0.693147182, -20.0, 20.0, 1.0, 0.49999997, 0.166665435, 0.0416672006, 0.00836654752, 0.00138825167
EXPT_DATA expm1_half, 0.721347511, -1.38629436, -80.0, 40.0, 0.5, 0.124999993, 0.0208331794, 0.00260420004, 0.00026145461, 2.16914323e-05
// erfc(x / sqrt(2)) = exp(-x q(x)), q fitted on 0 to 5.6, the highest coefficient first
.p2align 5
erf_const:
    .float  1.96501151e-06, 0.0, 0.0, 0.0
    FLOAT4  9.0                             // from there on the product is 0 next to x
    FLOAT4  -2.72945308e-05
    FLOAT4  0.000129050284
    FLOAT4  9.49171153e-05
    FLOAT4  -0.00489598978
    FLOAT4  0.0363875777
    FLOAT4  0.318298876
    FLOAT4  0.797885299
one_floats:
    FLOAT4  1.0
    FLOAT4  1.0
no_floats:                                  // x + -0 is x, also for x = -0
    FLOAT4  -0.0
    FLOAT4  -0.0
.text

// ---------------------------------------------------------------- products

// float k_dotf(const float *a, const float *b, size_t n). 8 sums of 4: the loads decide, not the latency of the additions.
FUNC k_dotf
    .irp    r, v0.2d, v1.2d, v2.2d, v3.2d, v4.2d, v5.2d, v6.2d, v7.2d
    movi    \r, #0
    .endr
    subs    x2, x2, #32
    b.lo    2f
1:  ldp     q16, q17, [x0]
    ldp     q18, q19, [x1]
    ldp     q20, q21, [x0, #32]
    ldp     q22, q23, [x1, #32]
    fmla    v0.4s, v16.4s, v18.4s
    fmla    v1.4s, v17.4s, v19.4s
    fmla    v2.4s, v20.4s, v22.4s
    fmla    v3.4s, v21.4s, v23.4s
    ldp     q16, q17, [x0, #64]
    ldp     q18, q19, [x1, #64]
    ldp     q20, q21, [x0, #96]
    ldp     q22, q23, [x1, #96]
    fmla    v4.4s, v16.4s, v18.4s
    fmla    v5.4s, v17.4s, v19.4s
    fmla    v6.4s, v20.4s, v22.4s
    fmla    v7.4s, v21.4s, v23.4s
    add     x0, x0, #128
    add     x1, x1, #128
    subs    x2, x2, #32
    b.hs    1b
2:  add     x2, x2, #28                     // 4 less than what is left
    tbnz    x2, #63, 4f
3:  ldr     q16, [x0], #16
    ldr     q18, [x1], #16
    fmla    v0.4s, v16.4s, v18.4s
    subs    x2, x2, #4
    b.hs    3b
4:  adds    x2, x2, #4
    movi    d24, #0
    b.eq    6f
5:  ldr     s16, [x0], #4
    ldr     s18, [x1], #4
    fmadd   s24, s16, s18, s24
    subs    x2, x2, #1
    b.ne    5b
6:  fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v4.4s, v4.4s, v6.4s
    fadd    v0.4s, v0.4s, v4.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fadd    s0, s0, s24
    ret

// \op of the vectors at x0 and x1 into x0: 16 floats, then 4, then the rest
.macro PAIRWISE op:vararg
    subs    x2, x2, #16
    b.lo    2f
1:  ldp     q4, q5, [x0]
    ldp     q6, q7, [x0, #32]
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    \op v4, v16
    \op v5, v17
    \op v6, v18
    \op v7, v19
    stp     q4, q5, [x0], #32
    stp     q6, q7, [x0], #32
    subs    x2, x2, #16
    b.hs    1b
2:  adds    x2, x2, #12
    b.mi    4f
3:  ldr     q4, [x0]
    ldr     q16, [x1], #16
    \op v4, v16
    str     q4, [x0], #16
    subs    x2, x2, #4
    b.hs    3b
4:  adds    x2, x2, #4
    b.eq    5f
    LAST_IN 4, x0, x2
    LAST_IN 16, x1, x2
    \op v4, v16
    LAST_OUT 4, x0, x2
5:  ret
.endm
.macro ADD_SCALED y, x
    fmla    \y\().4s, \x\().4s, v0.s[0]
.endm
.macro TIMES y, x
    fmul    \y\().4s, \y\().4s, \x\().4s
.endm
// void k_axpy(float *y, const float *x, size_t n, float s): y += s x
FUNC k_axpy
    PAIRWISE ADD_SCALED
// void k_mulv(float *x, const float *y, size_t n): x *= y
FUNC k_mulv
    PAIRWISE TIMES

// ---------------------------------------------------------------- passes that also return the sum of squares of what they write

// \body gives two vectors in v16 and v17 and moves its pointers on. n (x2) is a multiple of 16. 8 sums of 4: with fewer the latency
// of the additions decides, not the number of them.
.macro SQUARES a, b, body
    \body
    fmla    \a\().4s, v16.4s, v16.4s
    fmla    \b\().4s, v17.4s, v17.4s
    stp     q16, q17, [x0], #32
.endm
.macro SQUARES_PASS body
    .irp    r, v0.2d, v1.2d, v2.2d, v3.2d, v4.2d, v5.2d, v6.2d, v7.2d
    movi    \r, #0
    .endr
    tbz     x2, #4, 1f
    SQUARES v0, v1, \body
    SQUARES v2, v3, \body
    subs    x2, x2, #16
    b.eq    2f
1:  SQUARES v0, v1, \body
    SQUARES v2, v3, \body
    SQUARES v4, v5, \body
    SQUARES v6, v7, \body
    subs    x2, x2, #32
    b.ne    1b
2:  fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v4.4s, v4.4s, v6.4s
    fadd    v0.4s, v0.4s, v4.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    ret
.endm
.macro TO_ADD
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x1], #32
    fmla    v16.4s, v18.4s, v30.s[0]
    fmla    v17.4s, v19.4s, v30.s[0]
.endm
// float k_axpy_squares(float *y, const float *x, size_t n, float s): y += s x
FUNC k_axpy_squares
    fmov    s30, s0
    SQUARES_PASS TO_ADD
.macro TO_TIMES
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x1], #32
    fmul    v16.4s, v16.4s, v18.4s
    fmul    v17.4s, v17.4s, v19.4s
.endm
// float k_mulv_squares(float *x, const float *y, size_t n): x *= y
FUNC k_mulv_squares
    SQUARES_PASS TO_TIMES
.macro TO_BLEND
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x3], #32
    ldp     q20, q21, [x1], #32
    ldp     q22, q23, [x4], #32
    fmul    v16.4s, v16.4s, v18.4s
    fmul    v17.4s, v17.4s, v19.4s
    fmul    v20.4s, v20.4s, v30.s[0]
    fmul    v21.4s, v21.4s, v30.s[0]
    fmla    v16.4s, v20.4s, v22.4s
    fmla    v17.4s, v21.4s, v23.4s
.endm
// float k_blend_squares(float *x, const float *y, size_t n, const float *a, const float *b, float s): x = a x + b s y
FUNC k_blend_squares
    fmov    s30, s0
    SQUARES_PASS TO_BLEND

// void k_mul_scale(float *dst, const float *x, const float *y, size_t n, float s): dst = s x y. n: multiple of 16
FUNC k_mul_scale
1:
.rept 2
    ldp     q4, q5, [x1], #32
    ldp     q16, q17, [x2], #32
    fmul    v4.4s, v4.4s, v0.s[0]
    fmul    v5.4s, v5.4s, v0.s[0]
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v17.4s
    stp     q4, q5, [x0], #32
.endr
    subs    x3, x3, #16
    b.ne    1b
    ret

// void k_mix_rows(float *out, const float *x, int64_t stride, const float *w, int64_t rows, int64_t n)
// The sum of w[r] times row r of x, rows stride floats apart. n: multiple of 16. Four rows at a time in one pass over n.
.macro MIX_PASS rows, more
    mov     x9, x0
    mov     x10, x1
    add     x11, x1, x2
    add     x12, x1, x2, lsl #1
    add     x13, x11, x2, lsl #1
    mov     x14, x5
11: .if \more
    ldp     q16, q17, [x9]
    ldp     q18, q19, [x9, #32]
    MIX_ROW fmla, x10, 0
    .else
    MIX_ROW fmul, x10, 0
    .endif
    .if \rows > 1
    MIX_ROW fmla, x11, 1
    .endif
    .if \rows > 2
    MIX_ROW fmla, x12, 2
    .endif
    .if \rows > 3
    MIX_ROW fmla, x13, 3
    .endif
    stp     q16, q17, [x9], #32
    stp     q18, q19, [x9], #32
    subs    x14, x14, #16
    b.ne    11b
.endm
.macro MIX_ROW op, x, lane
    ldp     q4, q5, [\x], #32
    ldp     q6, q7, [\x], #32
    \op v16.4s, v4.4s, v0.s[\lane]
    \op v17.4s, v5.4s, v0.s[\lane]
    \op v18.4s, v6.4s, v0.s[\lane]
    \op v19.4s, v7.4s, v0.s[\lane]
.endm
FUNC k_mix_rows
    lsl     x2, x2, #2
    tst     x4, #3                          // first the rows that are not in a group of four
    b.eq    4f
    tbz     x4, #1, 1f
    tbnz    x4, #0, 3f
    ldr     d0, [x3], #8
    MIX_PASS 2, 0
    b       5f
1:  ldr     s0, [x3], #4
    MIX_PASS 1, 0
    b       5f
3:  ldr     d0, [x3], #8
    ld1     {v0.s}[2], [x3], #4
    MIX_PASS 3, 0
    b       5f
4:  ldr     q0, [x3], #16
    MIX_PASS 4, 0
    sub     x4, x4, #4
    add     x1, x1, x2, lsl #2
    b       6f
5:  and     x9, x4, #3
    madd    x1, x9, x2, x1
    sub     x4, x4, x9
6:  cbz     x4, 8f
7:  ldr     q0, [x3], #16
    MIX_PASS 4, 1
    add     x1, x1, x2, lsl #2
    subs    x4, x4, #4
    b.ne    7b
8:  ret

// float k_hc_mix4(float *x, const float *y, const float *w, const float *mix, size_t n)
// 4 streams, n floats each, x[d] = w[d] y + the sum of mix[d][s] x[s]. Returns the sum of squares. 8 floats of all streams at a time:
// 48 products in 12 cycles, which is all the processor can do.
.macro HC_STREAM d, m, x, a, b
    fmul    v16.4s, v24.4s, v28.s[\d]
    fmul    v17.4s, v25.4s, v28.s[\d]
    fmla    v16.4s, v0.4s, \m\().s[0]
    fmla    v17.4s, v1.4s, \m\().s[0]
    fmla    v16.4s, v2.4s, \m\().s[1]
    fmla    v17.4s, v3.4s, \m\().s[1]
    fmla    v16.4s, v4.4s, \m\().s[2]
    fmla    v17.4s, v5.4s, \m\().s[2]
    fmla    v16.4s, v6.4s, \m\().s[3]
    fmla    v17.4s, v7.4s, \m\().s[3]
    stp     q16, q17, [\x], #32
    fmla    \a\().4s, v16.4s, v16.4s
    fmla    \b\().4s, v17.4s, v17.4s
.endm
FUNC k_hc_mix4
    ldr     q28, [x2]
    ldp     q29, q30, [x3]
    ldp     q31, q27, [x3, #32]
    lsl     x5, x4, #2
    add     x6, x0, x5
    add     x7, x0, x5, lsl #1
    add     x8, x6, x5, lsl #1
    .irp    r, v18.2d, v19.2d, v20.2d, v21.2d, v22.2d, v23.2d
    movi    \r, #0
    .endr
1:  ldp     q0, q1, [x0]
    ldp     q2, q3, [x6]
    ldp     q4, q5, [x7]
    ldp     q6, q7, [x8]
    ldp     q24, q25, [x1], #32
    HC_STREAM 0, v29, x0, v18, v19
    HC_STREAM 1, v30, x6, v20, v21
    HC_STREAM 2, v31, x7, v22, v23
    HC_STREAM 3, v27, x8, v18, v19
    subs    x4, x4, #8
    b.ne    1b
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v20.4s, v20.4s, v21.4s
    fadd    v22.4s, v22.4s, v23.4s
    fadd    v18.4s, v18.4s, v20.4s
    fadd    v0.4s, v18.4s, v22.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    ret

// void k_hc_gated(float *out, const float *v, const float *up, int64_t hc, int64_t s, int64_t n)
// The mean of v[j] sigmoid(up[j]) over hc streams, s floats apart. n: multiple of 8
FUNC k_hc_gated
    EXPT_LOAD exp_minus
    scvtf   s31, x3
    fdiv    s31, s30, s31
    lsl     x4, x4, #2
1:  mov     x6, x1
    mov     x7, x2
    mov     x8, x3
    movi    v20.2d, #0
    movi    v21.2d, #0
2:  ldp     q0, q1, [x7]
    ldp     q18, q19, [x6]
    EXPT_CLAMP v0, v0
    EXPT_CLAMP v1, v1
    EXPT    v0, v2, v3, v4
    EXPT    v1, v5, v6, v7
    fadd    v16.4s, v2.4s, v30.4s
    fadd    v17.4s, v5.4s, v30.4s
    fmla    v16.4s, v2.4s, v3.4s
    fmla    v17.4s, v5.4s, v6.4s
    fdiv    v18.4s, v18.4s, v16.4s
    fdiv    v19.4s, v19.4s, v17.4s
    fadd    v20.4s, v20.4s, v18.4s
    fadd    v21.4s, v21.4s, v19.4s
    add     x6, x6, x4
    add     x7, x7, x4
    subs    x8, x8, #1
    b.ne    2b
    fmul    v20.4s, v20.4s, v31.s[0]
    fmul    v21.4s, v21.4s, v31.s[0]
    stp     q20, q21, [x0], #32
    add     x1, x1, #32
    add     x2, x2, #32
    subs    x5, x5, #8
    b.ne    1b
    ret

// ---------------------------------------------------------------- norm

// Two of the values at x10, less the guess of the mean, to the sums \a and \b and to those of squares \c and \d
.macro DEVIATIONS a, b, c, d
    ldp     q24, q25, [x10], #32
    fsub    v24.4s, v24.4s, v30.4s
    fsub    v25.4s, v25.4s, v30.4s
    fadd    \a\().4s, \a\().4s, v24.4s
    fadd    \b\().4s, \b\().4s, v25.4s
    fmla    \c\().4s, v24.4s, v24.4s
    fmla    \d\().4s, v25.4s, v25.4s
.endm
.macro SUM_64 d, a, b, c, e, more           // \d = sum of four vectors and \more, in 64 bits
    fadd    \a\().4s, \a\().4s, \b\().4s
    fadd    \c\().4s, \c\().4s, \e\().4s
    fadd    \a\().4s, \a\().4s, \c\().4s
    fcvtl   \b\().2d, \a\().2s
    fcvtl2  \c\().2d, \a\().4s
    fadd    \b\().2d, \b\().2d, \c\().2d
    faddp   \d, \b\().2d
    fadd    \d, \d, \more
.endm
// void k_layernorm(float *dst, const float *src, const float *w, const float *b, size_t n, float eps)
// (x - mean) / sqrt(variance + eps) * w + b, w and b may be NULL. One pass for sum and squares, around a first guess of the mean,
// which keeps the difference of the two exact enough in 32 bits; one for the result.
FUNC k_layernorm
    fmov    s31, s0
    movi    v30.2d, #0                      // the guess: the mean of the first 16
    cmp     x4, #16
    b.lo    1f
    ldp     q1, q2, [x1]
    ldp     q3, q4, [x1, #32]
    fadd    v1.4s, v1.4s, v2.4s
    fadd    v3.4s, v3.4s, v4.4s
    fadd    v1.4s, v1.4s, v3.4s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    movz    w9, #0x3d80, lsl #16            // 1 / 16
    fmov    s2, w9
    fmul    s1, s1, s2
    dup     v30.4s, v1.s[0]
1:  .irp    r, v0.2d, v1.2d, v2.2d, v3.2d, v4.2d, v5.2d, v6.2d, v7.2d, v16.2d, v17.2d, v18.2d, v19.2d, v28.2d, v29.2d
    movi    \r, #0
    .endr
    mov     x10, x1
    subs    x11, x4, #32
    b.lo    3f
2:  DEVIATIONS v0, v1, v4, v5
    DEVIATIONS v2, v3, v6, v7
    DEVIATIONS v0, v1, v16, v17
    DEVIATIONS v2, v3, v18, v19
    subs    x11, x11, #32
    b.hs    2b
3:  adds    x11, x11, #32
    b.eq    5f
4:  ldr     s24, [x10], #4
    fsub    s24, s24, s30
    fcvt    d24, s24
    fadd    d28, d28, d24
    fmadd   d29, d24, d24, d29
    subs    x11, x11, #1
    b.ne    4b
5:  fadd    v4.4s, v4.4s, v16.4s
    fadd    v5.4s, v5.4s, v17.4s
    fadd    v6.4s, v6.4s, v18.4s
    fadd    v7.4s, v7.4s, v19.4s
    SUM_64  d20, v0, v1, v2, v3, d28
    SUM_64  d21, v4, v5, v6, v7, d29
    ucvtf   d1, x4
    fdiv    d20, d20, d1                    // mean - guess
    fdiv    d21, d21, d1
    fmsub   d21, d20, d20, d21              // variance
    fcvt    d2, s30
    fadd    d20, d20, d2
    fcvt    s20, d20
    fcvt    s21, d21
    fadd    s21, s21, s31
    fsqrt   s21, s21
    fmov    s1, #1.0
    fdiv    s31, s1, s21                    // 1 / deviation
    dup     v30.4s, v20.s[0]                // mean

    mov     x13, #32                        // a missing vector is read again and again from 8 constants
    mov     x14, #4
    cmp     x2, #0
    csel    x9, x13, xzr, ne
    csel    x10, x14, xzr, ne
    ADDR    x12, one_floats
    csel    x2, x2, x12, ne
    cmp     x3, #0
    csel    x11, x13, xzr, ne
    csel    x14, x14, xzr, ne
    ADDR    x12, no_floats
    csel    x3, x3, x12, ne
    subs    x4, x4, #16
    b.lo    7f
6:
.rept 2
    ldp     q0, q1, [x1], #32
    ldp     q4, q5, [x2]
    ldp     q16, q17, [x3]
    add     x2, x2, x9
    add     x3, x3, x11
    fsub    v0.4s, v0.4s, v30.4s
    fsub    v1.4s, v1.4s, v30.4s
    fmul    v4.4s, v4.4s, v31.s[0]
    fmul    v5.4s, v5.4s, v31.s[0]
    fmla    v16.4s, v0.4s, v4.4s
    fmla    v17.4s, v1.4s, v5.4s
    stp     q16, q17, [x0], #32
.endr
    subs    x4, x4, #16
    b.hs    6b
7:  adds    x4, x4, #16
    b.eq    9f
8:  ldr     s0, [x1], #4
    ld1     {v4.s}[0], [x2], x10
    ld1     {v16.s}[0], [x3], x14
    fsub    s0, s0, s30
    fmul    s4, s4, s31
    fmadd   s16, s0, s4, s16
    str     s16, [x0], #4
    subs    x4, x4, #1
    b.ne    8b
9:  ret

// ---------------------------------------------------------------- activations, in place: void k_silu(float *x, size_t n) and so on

.macro EACH body                            // v0 = \body of v0, for all of x
    subs    x1, x1, #4
    b.lo    2f
1:  ldr     q0, [x0]
    \body
    str     q0, [x0], #16
    subs    x1, x1, #4
    b.hs    1b
2:  adds    x1, x1, #4
    b.eq    3f
    LAST_IN 0, x0, x1
    \body
    LAST_OUT 0, x0, x1
3:  ret
.endm

FUNC k_silu
    EXPT_LOAD exp_minus
    EACH    DO_SILU

.macro DO_SIGMOID
    EXPT_CLAMP v1, v0
    EXPT    v1, v2, v3, v4
    fadd    v5.4s, v2.4s, v30.4s
    fmla    v5.4s, v2.4s, v3.4s
    fdiv    v0.4s, v30.4s, v5.4s
.endm
FUNC k_sigmoid
    EXPT_LOAD exp_minus
    EACH    DO_SIGMOID

.macro GELU_ARG d, x, t                     // \d = 2 z = x (a + b x^2), gelu(x) = x (1 + tanh(z)) / 2 = x / (1 + exp(-2 z))
    fmul    \t\().4s, \x\().4s, \x\().4s
    mov     \d\().16b, v20.16b
    fmla    \d\().4s, \t\().4s, v31.4s
    fmul    \d\().4s, \d\().4s, \x\().4s
.endm
.macro GELU_LOAD
    EXPT_LOAD exp_minus
    LIT4    v20, w9, 0x3fcc422a             // 1.59576917 = 2 sqrt(2 / pi)
    LIT4    v31, w9, 0x3d922279             // that times 0.044715
.endm
.macro DO_GELU
    GELU_ARG v1, v0, v2
    EXPT_CLAMP v1, v1
    EXPT    v1, v2, v3, v4
    fadd    v5.4s, v2.4s, v30.4s
    fmla    v5.4s, v2.4s, v3.4s
    fdiv    v0.4s, v0.4s, v5.4s
.endm
FUNC k_gelu
    GELU_LOAD
    EACH    DO_GELU

// max(x, 0) - |x| erfc(|x| / sqrt(2)) / 2. The half is in the exponent of 2^n
.macro DO_GELU_ERF
    fabs    v6.4s, v0.4s
    fmin    v1.4s, v6.4s, v17.4s
    HORNER_START v7, v1
    HORNER2 v7, v5, v1, v19, v20
    HORNER2 v7, v5, v1, v21, v22
    HORNER2 v7, v5, v1, v23, v31
    fmul    v1.4s, v7.4s, v1.4s
    EXPT    v1, v2, v3, v4
    fmla    v2.4s, v2.4s, v3.4s
    movi    v5.2d, #0
    fmax    v0.4s, v0.4s, v5.4s
    fmls    v0.4s, v6.4s, v2.4s
.endm
FUNC k_gelu_erf
    EXPT_LOAD exp_minus
    mov     w9, #1
    dup     v5.4s, w9
    sub     v25.4s, v25.4s, v5.4s           // 2^(n - 1)
    ADDR    x9, erf_const
    ldp     q16, q17, [x9]
    ldp     q18, q19, [x9, #32]
    ldp     q20, q21, [x9, #64]
    ldp     q22, q23, [x9, #96]
    ldr     q31, [x9, #128]
    EACH    DO_GELU_ERF

.macro DO_TANH                              // m / (m + 2) with m = expm1(2x)
    EXPT_CLAMP v1, v0
    EXPM1   v2, v1, v3, v4
    fadd    v4.4s, v2.4s, v31.4s
    fdiv    v0.4s, v2.4s, v4.4s
.endm
FUNC k_tanh
    EXPT6_LOAD expm1_2x
    fmov    v31.4s, #2.0
    EACH    DO_TANH

FUNC k_softplus
    SOFTPLUS_LOAD
    EACH    DO_SOFTPLUS

.macro DO_RELU
    fmax    v0.4s, v0.4s, v31.4s
.endm
FUNC k_relu
    movi    v31.2d, #0
    EACH    DO_RELU
.macro DO_RELU2
    fmax    v0.4s, v0.4s, v31.4s
    fmul    v0.4s, v0.4s, v0.4s
.endm
FUNC k_relu2
    movi    v31.2d, #0
    EACH    DO_RELU2

// ---------------------------------------------------------------- gated units, whole vectors: rows end at a multiple of 4

.macro GATED arg                            // u *= act(g)
    ldr     q0, [x1], #16
    ldr     q6, [x0]
    .if \arg
    GELU_ARG v1, v0, v2
    EXPT_CLAMP v1, v1
    .else
    EXPT_CLAMP v1, v0
    .endif
    EXPT    v1, v2, v3, v4
    fadd    v5.4s, v2.4s, v30.4s
    fmla    v5.4s, v2.4s, v3.4s
    fmul    v0.4s, v0.4s, v6.4s
    fdiv    v0.4s, v0.4s, v5.4s
    str     q0, [x0], #16
.endm
// void k_silu_mul(float *u, const float *g, size_t n): what k_swiglu does, with the result in the other vector
FUNC k_silu_mul
    EXPT_LOAD exp_minus
1:  GATED   0
    subs    x2, x2, #4
    b.hi    1b
    ret
FUNC k_gelu_mul
    GELU_LOAD
1:  GATED   1
    subs    x2, x2, #4
    b.hi    1b
    ret

// void k_situ(float *u, const float *g, size_t n, float beta, float linear)
// u = beta tanh(g / beta) sigmoid(g) u, or linear tanh(u / linear) instead of u. beta tanh(z) = m / ((m + 2) / beta) with
// m = expm1(2z), and sigmoid(x) = e / (1 + e) with e = exp(x), which is (m + 1)^2 for beta = 4, the value of all models so far:
// one division for all three. Within the limits no product overflows, and beyond them the functions are 1.
.macro SITU four, linear
    ldr     q0, [x1], #16
    ldr     q5, [x0]
    .if \four                               // the table is that of expm1(x / 2)
    EXPT_CLAMP v1, v0
    EXPM1   v2, v1, v3, v4                  // m
    fmla    v3.4s, v3.4s, v4.4s             // m + 1, exact when m is close to -1
    fmul    v6.4s, v3.4s, v3.4s             // e
    .else                                   // and here that of expm1(x)
    fmul    v1.4s, v0.4s, v31.s[0]
    EXPT_CLAMP v1, v1
    EXPM1   v2, v1, v3, v4
    fmax    v1.4s, v0.4s, v16.4s
    fmin    v1.4s, v1.4s, v17.4s
    EXPT6   v1, v6, v3, v4
    fmla    v6.4s, v6.4s, v3.4s
    .endif
    mov     v7.16b, v18.16b
    fmla    v7.4s, v2.4s, v31.s[1]          // (m + 2) / beta
    fmul    v2.4s, v2.4s, v6.4s
    fadd    v6.4s, v6.4s, v30.4s
    fmul    v7.4s, v7.4s, v6.4s
    .if \linear
    fmul    v1.4s, v5.4s, v31.s[2]
    EXPT_CLAMP v1, v1
    EXPM1   v5, v1, v3, v4
    mov     v6.16b, v19.16b
    fmla    v6.4s, v5.4s, v31.s[3]
    fmul    v7.4s, v7.4s, v6.4s
    .endif
    fmul    v2.4s, v2.4s, v5.4s
    fdiv    v2.4s, v2.4s, v7.4s
    str     q2, [x0], #16
.endm
.macro SITU_LOOP four, linear
1:  SITU    \four, \linear
    subs    x2, x2, #4
    b.hi    1b
    ret
.endm
FUNC k_situ
    fmov    s2, #1.0
    fmov    s3, #4.0
    fdiv    s6, s2, s0
    fdiv    s7, s2, s1
    fadd    s5, s6, s6
    ins     v31.s[0], v5.s[0]               // 2 / beta, 1 / beta, then those of linear
    ins     v31.s[1], v6.s[0]
    dup     v18.4s, v5.s[0]
    fcmp    s0, s3
    b.ne    4f
    EXPT6_LOAD expm1_half
    fcmp    s1, #0.0
    b.gt    3f
    SITU_LOOP 1, 0
3:  fmul    s5, s7, s3                      // 4 / linear: the table halves it
    ins     v31.s[2], v5.s[0]
    ins     v31.s[3], v7.s[0]
    fadd    s5, s7, s7
    dup     v19.4s, v5.s[0]
    SITU_LOOP 1, 1
4:  LIT4    v16, w9, 0xc2a00000             // -80
    LIT4    v17, w9, 0x42200000             // 40
    EXPT6_LOAD expm1_x
    fcmp    s1, #0.0
    b.gt    5f
    SITU_LOOP 0, 0
5:  fadd    s5, s7, s7
    ins     v31.s[2], v5.s[0]
    ins     v31.s[3], v7.s[0]
    dup     v19.4s, v5.s[0]
    SITU_LOOP 0, 1
