// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Gates, decays and steps: what an exponential makes of the output of a matrix, for whole rows. Any n, unless a comment says otherwise.
#include "asm.h"
#include "act.h"

.macro TAKE_EXP d, x                        // \d = exp(-x) for any x, changes v1-v4
    EXPT_CLAMP v1, \x
    EXPT    v1, v2, v3, v4
    fmla    v2.4s, v2.4s, v3.4s
    mov     \d\().16b, v2.16b
.endm
.macro TAKE_SIGMOID d, x                    // 1 / (1 + exp(-x)), changes v1-v5
    EXPT_CLAMP v1, \x
    EXPT    v1, v2, v3, v4
    fadd    v5.4s, v2.4s, v30.4s
    fmla    v5.4s, v2.4s, v3.4s
    fdiv    \d\().4s, v30.4s, v5.4s
.endm

// ---------------------------------------------------------------- decays of recurrent states

.macro DECAY                                // v0 = x + b, v9 = a -> v2 = exp(a softplus(x + b)), v8 = softplus
    DO_SOFTPLUS
    fmul    v1.4s, v0.4s, v9.4s
    mov     v8.16b, v0.16b
    fneg    v1.4s, v1.4s
    EXPT_CLAMP v1, v1
    EXPT    v1, v2, v3, v4
    fmla    v2.4s, v2.4s, v3.4s
.endm
.macro DECAYS steps
    stp     d8, d9, [sp, #-16]!
    SOFTPLUS_LOAD
    subs    x4, x4, #4
    b.lo    2f
1:  ldr     q0, [x1], #16
    ldr     q8, [x2], #16
    ldr     q9, [x3], #16
    fadd    v0.4s, v0.4s, v8.4s
    DECAY
    .if \steps
    mov     v3.16b, v8.16b
    st2     {v2.4s, v3.4s}, [x0], #32
    .else
    str     q2, [x0], #16
    .endif
    subs    x4, x4, #4
    b.hs    1b
2:  adds    x4, x4, #4
    b.eq    3f
    LAST_IN 0, x1, x4
    LAST_IN 8, x2, x4
    LAST_IN 9, x3, x4
    fadd    v0.4s, v0.4s, v8.4s
    DECAY
    .if \steps
    zip1    v0.4s, v2.4s, v8.4s
    zip2    v1.4s, v2.4s, v8.4s
    cmp     x4, #2
    b.lo    4f
    str     q0, [x0], #16
    b.eq    3f
    mov     v0.16b, v1.16b
4:  str     d0, [x0]
    .else
    LAST_OUT 2, x0, x4
    .endif
3:  ldp     d8, d9, [sp], #16
    ret
.endm
// void k_decays(float *o, const float *x, const float *b, const float *a, size_t n): o = exp(a softplus(x + b))
FUNC k_decays
    DECAYS  0
// void k_steps(float *o, const float *x, const float *b, const float *a, size_t n): o[2 i] = the same, o[2 i + 1] = softplus(x + b)
FUNC k_steps
    DECAYS  1

// Kimi Delta Attention: a decay for each column, x in place, n a multiple of 4.
// void k_decay_softplus(float *x, const float *b, size_t n, float a): exp(a softplus(x + b))
FUNC k_decay_softplus
    stp     d8, d9, [sp, #-16]!
    dup     v9.4s, v0.s[0]
    SOFTPLUS_LOAD
1:  ldr     q0, [x0]
    ldr     q8, [x1], #16
    fadd    v0.4s, v0.4s, v8.4s
    DECAY
    str     q2, [x0], #16
    subs    x2, x2, #4
    b.hi    1b
    ldp     d8, d9, [sp], #16
    ret
// void k_decay_unit(float *x, const float *b, size_t n, float a): exp(-softplus(a (x + b))), which is 1 / (1 + exp(a (x + b)))
FUNC k_decay_unit
    fneg    s0, s0
    dup     v16.4s, v0.s[0]
    EXPT_LOAD exp_minus
1:  ldr     q0, [x0]
    ldr     q6, [x1], #16
    fadd    v0.4s, v0.4s, v6.4s
    fmul    v0.4s, v0.4s, v16.4s
    TAKE_SIGMOID v0, v0
    str     q0, [x0], #16
    subs    x2, x2, #4
    b.hi    1b
    ret
// void k_decay_above(float *x, const float *b, size_t n, float a, float low): exp(low sigmoid(a (x + b)))
FUNC k_decay_above
    fneg    s1, s1
    dup     v16.4s, v0.s[0]
    dup     v17.4s, v1.s[0]
    EXPT_LOAD exp_minus
1:  ldr     q0, [x0]
    ldr     q6, [x1], #16
    fadd    v0.4s, v0.4s, v6.4s
    fmul    v0.4s, v0.4s, v16.4s
    TAKE_SIGMOID v0, v0
    fmul    v0.4s, v0.4s, v17.4s
    TAKE_EXP v0, v0
    str     q0, [x0], #16
    subs    x2, x2, #4
    b.hi    1b
    ret

// ---------------------------------------------------------------- Mamba-2

// void k_add_silu(float *y, const float *x, const float *z, int64_t d, int64_t n, int64_t ys, int64_t xs, float skip):
// y = (y + skip x) silu(z) for n tokens of d channels, a multiple of 4; ys, xs: bytes between the tokens, xs of z too
FUNC k_add_silu
    dup     v16.4s, v0.s[0]
    EXPT_LOAD exp_minus
1:  mov     x8, #0
    mov     x10, x3
2:  ldr     q0, [x2, x8]
    ldr     q6, [x0, x8]
    ldr     q7, [x1, x8]
    fmla    v6.4s, v7.4s, v16.4s
    DO_SILU
    fmul    v0.4s, v0.4s, v6.4s
    str     q0, [x0, x8]
    add     x8, x8, #16
    subs    x10, x10, #4
    b.hi    2b
    add     x0, x0, x5
    add     x1, x1, x6
    add     x2, x2, x6
    subs    x4, x4, #1
    b.ne    1b
    ret

// ---------------------------------------------------------------- RWKV-7. n: a multiple of 4

// void k_rwkv_gates(float *w, const float *w0, float *a, const float *a0, size_t n): w = exp(-exp(-0.5) sigmoid(w + w0)), a = sigmoid(a + a0)
FUNC k_rwkv_gates
    EXPT_LOAD exp_minus
    LIT4    v16, w9, 0x3f1b459e             // 0.606531
1:  ldr     q0, [x0]
    ldr     q6, [x1], #16
    fadd    v0.4s, v0.4s, v6.4s
    TAKE_SIGMOID v0, v0
    fmul    v0.4s, v0.4s, v16.4s
    TAKE_EXP v0, v0
    str     q0, [x0], #16
    ldr     q0, [x2]
    ldr     q6, [x3], #16
    fadd    v0.4s, v0.4s, v6.4s
    TAKE_SIGMOID v0, v0
    str     q0, [x2], #16
    subs    x4, x4, #4
    b.hi    1b
    ret
// void k_rwkv_first(float *v, const float *first, const float *r, const float *r0, size_t n): v += (first - v) sigmoid(r + r0)
FUNC k_rwkv_first
    EXPT_LOAD exp_minus
1:  ldr     q0, [x2], #16
    ldr     q6, [x3], #16
    fadd    v0.4s, v0.4s, v6.4s
    TAKE_SIGMOID v0, v0
    ldr     q6, [x0]
    ldr     q7, [x1], #16
    fsub    v7.4s, v7.4s, v6.4s
    fmla    v6.4s, v7.4s, v0.4s
    str     q6, [x0], #16
    subs    x4, x4, #4
    b.hi    1b
    ret
// float k_rwkv_keys(float *kn, float *b, float *k, const float *a, const float *r, const float *kk, const float *ka, const float *rk, size_t n):
// kn = k kk / |k kk|, b = kn a, k += (a - 1) k ka; returns the sum of k r rk
FUNC k_rwkv_keys
    ldr     x8, [sp]
    movi    v0.2d, #0
    movi    v1.2d, #0
    mov     x9, x8
    mov     x10, x2
    mov     x11, x0
1:  ldr     q2, [x10], #16
    ldr     q3, [x5], #16
    fmul    v2.4s, v2.4s, v3.4s
    str     q2, [x11], #16
    fmla    v0.4s, v2.4s, v2.4s
    subs    x9, x9, #4
    b.hi    1b
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fsqrt   s0, s0
    movz    w9, #0x2b8c, lsl #16            // 1e-12
    movk    w9, #0xbccc
    fmov    s2, w9
    fmax    s0, s0, s2
    fmov    s2, #1.0
    fdiv    s0, s2, s0
    fmov    v2.4s, #1.0
2:  ldr     q3, [x0]
    ldr     q4, [x3], #16
    ldr     q5, [x2]
    ldr     q6, [x6], #16
    fmul    v3.4s, v3.4s, v0.s[0]
    fmul    v7.4s, v3.4s, v4.4s
    fsub    v4.4s, v4.4s, v2.4s
    fmul    v6.4s, v6.4s, v5.4s
    str     q3, [x0], #16
    str     q7, [x1], #16
    fmla    v5.4s, v4.4s, v6.4s
    ldr     q3, [x4], #16
    ldr     q4, [x7], #16
    str     q5, [x2], #16
    fmul    v3.4s, v3.4s, v4.4s
    fmla    v1.4s, v5.4s, v3.4s
    subs    x8, x8, #4
    b.hi    2b
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s0, v1.2s
    ret
// void k_rwkv_end(float *y, const float *v, const float *g, size_t n, float rk): y = (y + rk v) g
FUNC k_rwkv_end
    subs    x3, x3, #16
    b.lo    2f
1:  ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    ldp     q5, q6, [x1], #32
    ldp     q7, q16, [x1], #32
    ldp     q17, q18, [x2], #32
    ldp     q19, q20, [x2], #32
    fmla    v1.4s, v5.4s, v0.s[0]
    fmla    v2.4s, v6.4s, v0.s[0]
    fmla    v3.4s, v7.4s, v0.s[0]
    fmla    v4.4s, v16.4s, v0.s[0]
    fmul    v1.4s, v1.4s, v17.4s
    fmul    v2.4s, v2.4s, v18.4s
    fmul    v3.4s, v3.4s, v19.4s
    fmul    v4.4s, v4.4s, v20.4s
    stp     q1, q2, [x0], #32
    stp     q3, q4, [x0], #32
    subs    x3, x3, #16
    b.hs    1b
2:  adds    x3, x3, #16
    b.eq    4f
3:  ldr     q1, [x0]
    ldr     q2, [x1], #16
    ldr     q3, [x2], #16
    fmla    v1.4s, v2.4s, v0.s[0]
    fmul    v1.4s, v1.4s, v3.4s
    str     q1, [x0], #16
    subs    x3, x3, #4
    b.hi    3b
4:  ret
// void k_lerp(float *y, const float *a, const float *x, const float *f, size_t n): y = x + (a - x) f, any n
FUNC k_lerp
    subs    x4, x4, #16
    b.lo    2f
1:  ldp     q0, q1, [x1], #32
    ldp     q2, q3, [x1], #32
    ldp     q4, q5, [x2], #32
    ldp     q6, q7, [x2], #32
    ldp     q16, q17, [x3], #32
    ldp     q18, q19, [x3], #32
    fsub    v0.4s, v0.4s, v4.4s
    fsub    v1.4s, v1.4s, v5.4s
    fsub    v2.4s, v2.4s, v6.4s
    fsub    v3.4s, v3.4s, v7.4s
    fmla    v4.4s, v0.4s, v16.4s
    fmla    v5.4s, v1.4s, v17.4s
    fmla    v6.4s, v2.4s, v18.4s
    fmla    v7.4s, v3.4s, v19.4s
    stp     q4, q5, [x0], #32
    stp     q6, q7, [x0], #32
    subs    x4, x4, #16
    b.hs    1b
2:  adds    x4, x4, #16
    b.eq    4f
3:  ldr     s0, [x1], #4
    ldr     s4, [x2], #4
    ldr     s16, [x3], #4
    fsub    s0, s0, s4
    fmadd   s4, s0, s16, s4
    str     s4, [x0], #4
    subs    x4, x4, #1
    b.ne    3b
4:  ret

// ---------------------------------------------------------------- experts. n is rounded up to whole vectors

// void k_silu_mul_clamped(float *u, const float *g, size_t n, const float p[5]): x = min(g, p[0]), x = min(x / (1 + exp(-p[1] x)), p[2]),
// u = x (min(max(u, -p[3]), p[3]) + p[4])
FUNC k_silu_mul_clamped
    EXPT_LOAD exp_minus
    ldp     q16, q17, [x3]
    ldr     s21, [x3, #16]
    dup     v17.4s, v16.s[1]
    dup     v18.4s, v16.s[2]
    dup     v19.4s, v16.s[3]
    dup     v16.4s, v16.s[0]
    dup     v21.4s, v21.s[0]
    fneg    v20.4s, v19.4s
1:  ldr     q0, [x1], #16
    ldr     q6, [x0]
    fmin    v0.4s, v0.4s, v16.4s
    fmul    v1.4s, v0.4s, v17.4s
    fmin    v6.4s, v6.4s, v19.4s
    fmax    v6.4s, v6.4s, v20.4s
    EXPT_CLAMP v1, v1
    EXPT    v1, v2, v3, v4
    fadd    v6.4s, v6.4s, v21.4s
    fadd    v5.4s, v2.4s, v30.4s
    fmla    v5.4s, v2.4s, v3.4s
    fdiv    v0.4s, v0.4s, v5.4s
    fmin    v0.4s, v0.4s, v18.4s
    fmul    v0.4s, v0.4s, v6.4s
    str     q0, [x0], #16
    subs    x2, x2, #4
    b.hi    1b
    ret
// void k_relu_mul(float *u, const float *g, size_t n): u *= max(g, 0)
FUNC k_relu_mul
    movi    v7.2d, #0
    subs    x2, x2, #16
    b.lo    2f
1:  ldp     q0, q1, [x1], #32
    ldp     q2, q3, [x1], #32
    ldp     q4, q5, [x0]
    ldp     q6, q16, [x0, #32]
    fmax    v0.4s, v0.4s, v7.4s
    fmax    v1.4s, v1.4s, v7.4s
    fmax    v2.4s, v2.4s, v7.4s
    fmax    v3.4s, v3.4s, v7.4s
    fmul    v0.4s, v0.4s, v4.4s
    fmul    v1.4s, v1.4s, v5.4s
    fmul    v2.4s, v2.4s, v6.4s
    fmul    v3.4s, v3.4s, v16.4s
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    subs    x2, x2, #16
    b.hs    1b
2:  adds    x2, x2, #16
    b.eq    4f
3:  ldr     q0, [x1], #16
    ldr     q1, [x0]
    fmax    v0.4s, v0.4s, v7.4s
    fmul    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    subs    x2, x2, #4
    b.hi    3b
4:  ret
// void k_at_most(float *x, size_t n, float most): x = min(x, most)
FUNC k_at_most
    dup     v7.4s, v0.s[0]
1:  ldr     q0, [x0]
    fmin    v0.4s, v0.4s, v7.4s
    str     q0, [x0], #16
    subs    x1, x1, #4
    b.hi    1b
    ret
