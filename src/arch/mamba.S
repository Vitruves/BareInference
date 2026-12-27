// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Mamba-1 for 8 channels: mamba.c
#include "asm.h"
#include "act.h"

.section __TEXT,__const
.p2align 5
exp2_const:                                 // 2^r = 1 + r p(r) for |r| <= 1/2: the coefficients of exp_minus (vec.S) times powers of ln2
    FLOAT4  12583039.0                      // 1.5 * 2^23 + 127
    FLOAT4  12582913.0                      // where 2^n is the smallest normal number
    FLOAT4  0.693147004
    FLOAT4  0.240222409
    FLOAT4  0.0555073470
    FLOAT4  0.00967156608
    .float  0.00132646586, 1.44269502, 0.0, 0.0
.text

// A place of the state: s = s exp(dt a) + u B, y += s C, with a <= 0 and dt >= 0. The exponent n of 2^(a dt / ln2) is rounded and
// taken off with one operation each, both straight from the product. The new s is left in \p.
.macro PLACE a, dt, s, u, y, k, n, p, q
    mov     \k\().16b, v16.16b
    fmla    \k\().4s, \a\().4s, \dt\().4s
    fmax    \k\().4s, \k\().4s, v17.4s
    fsub    \n\().4s, v16.4s, \k\().4s
    fmla    \n\().4s, \a\().4s, \dt\().4s   // the rest
    shl     \k\().4s, \k\().4s, #23
    fmul    \s\().4s, \s\().4s, \k\().4s
    mov     \p\().16b, v21.16b
    fmla    \p\().4s, \n\().4s, v22.s[0]
    mov     \q\().16b, v20.16b
    fmla    \q\().4s, \p\().4s, \n\().4s
    mov     \p\().16b, v19.16b
    fmla    \p\().4s, \q\().4s, \n\().4s
    mov     \q\().16b, v18.16b
    fmla    \q\().4s, \p\().4s, \n\().4s
    fmul    \q\().4s, \q\().4s, \n\().4s
    mov     \p\().16b, \s\().16b
    fmla    \p\().4s, \s\().4s, \q\().4s
    fmla    \p\().4s, \u\().4s, v30.4s
    fmla    \y\().4s, \p\().4s, v31.4s
.endm

// void k_mamba1(const m1_run *g): all tokens. dt = softplus(ends + dt_b), y = d x, the st places with u = dt x, x = y silu(z)
FUNC k_mamba1
    SAVE_D8_D15
    stp     x19, x20, [sp, #-16]!
    ldp     x10, x11, [x0]                  // s, a
    ldp     x12, x13, [x0, #16]             // ends, dt_b
    ldp     x14, x15, [x0, #32]             // d, x
    ldp     x16, x17, [x0, #48]             // z, B
    ldp     x19, x3, [x0, #64]              // C, and the bytes from a token to the next: of ends, B and C,
    ldp     x4, x5, [x0, #80]               // of x, of z
    ldp     x6, x7, [x0, #96]               // places, tokens
1:  SOFTPLUS_LOAD
    ldp     q0, q12, [x12]
    ldp     q1, q2, [x13]
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v12.4s, v12.4s, v2.4s
    DO_SOFTPLUS
    mov     v13.16b, v0.16b
    mov     v0.16b, v12.16b
    DO_SOFTPLUS
    ldp     q1, q2, [x15]
    ldp     q3, q4, [x14]
    fmul    v8.4s, v1.4s, v13.4s            // u
    fmul    v9.4s, v2.4s, v0.4s
    fmul    v10.4s, v1.4s, v3.4s            // y
    fmul    v11.4s, v2.4s, v4.4s
    ADDR    x9, exp2_const
    ldp     q16, q17, [x9]
    ldp     q18, q19, [x9, #32]
    ldp     q20, q21, [x9, #64]
    ldr     q22, [x9, #96]
    fmul    v13.4s, v13.4s, v22.s[1]
    fmul    v12.4s, v0.4s, v22.s[1]
    mov     x0, x10
    mov     x1, x11
    mov     x2, x17
    mov     x20, x19
    mov     x8, x6
2:  ldp     q23, q24, [x1], #32
    ldp     q6, q7, [x0]
    ld1r    {v30.4s}, [x2], #4
    ld1r    {v31.4s}, [x20], #4
    PLACE   v23, v13, v6, v8, v10, v25, v26, v27, v28
    str     q27, [x0]
    PLACE   v24, v12, v7, v9, v11, v25, v26, v27, v28
    str     q27, [x0, #16]
    add     x0, x0, #32
    subs    x8, x8, #1
    b.ne    2b
    EXPT_LOAD exp_minus
    ldr     q0, [x16]
    DO_SILU
    fmul    v10.4s, v10.4s, v0.4s
    ldr     q0, [x16, #16]
    DO_SILU
    fmul    v11.4s, v11.4s, v0.4s
    stp     q10, q11, [x15]
    add     x12, x12, x3
    add     x17, x17, x3
    add     x19, x19, x3
    add     x15, x15, x4
    add     x16, x16, x5
    subs    x7, x7, #1
    b.ne    1b
    ldp     x19, x20, [sp], #16
    LOAD_D8_D15
    ret
