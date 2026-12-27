// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Vector exp(x), shared by src/kernels.S and model-specific activation kernels.
// Expects exp_const (defined in src/kernels.S) to be linked.
#pragma once

.macro EXP_CONST
    adrp    x9, exp_const@PAGE
    add     x9, x9, exp_const@PAGEOFF
    ldp     q24, q25, [x9]
    ldr     q26, [x9, #32]
    dup     v27.4s, v26.s[0]                // clamp high
    dup     v28.4s, v26.s[1]                // clamp low
    dup     v29.4s, v26.s[2]                // 0.5
    fmov    v30.4s, #1.0
.endm

// x = exp(x): x = k ln2 + r with |r| <= ln2/2, degree 6 polynomial in r, exponent += k
.macro EXPV x, k, p, t
    fmin    \x\().4s, \x\().4s, v27.4s
    fmax    \x\().4s, \x\().4s, v28.4s
    fmul    \k\().4s, \x\().4s, v24.s[0]
    frintn  \k\().4s, \k\().4s
    fmls    \x\().4s, \k\().4s, v24.s[1]
    fmls    \x\().4s, \k\().4s, v24.s[2]
    fcvtns  \k\().4s, \k\().4s
    dup     \p\().4s, v25.s[1]
    fmla    \p\().4s, \x\().4s, v25.s[0]
    dup     \t\().4s, v25.s[2]
    fmla    \t\().4s, \p\().4s, \x\().4s
    dup     \p\().4s, v25.s[3]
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

// x = exp(-x), to the last bit what EXPV gives for -x, in 15 operations instead of 19: the steps of EXPV with the sign of
// r turned, and the coefficients in whole registers. EXPN_CONST comes after EXP_CONST; from then on EXPV is wrong.
.macro EXPN_CONST                           // v20-v22: coefficients, v27, v28: the limits of -x with their signs turned
    dup     v20.4s, v25.s[1]
    dup     v21.4s, v25.s[2]
    dup     v22.4s, v25.s[3]
    fneg    v27.4s, v27.4s                  // -88: lowest x
    fneg    v28.4s, v28.4s                  // 87: highest x
.endm
.macro EXPN x, k, p, t
    fmax    \x\().4s, \x\().4s, v27.4s
    fmin    \x\().4s, \x\().4s, v28.4s
    fmul    \k\().4s, \x\().4s, v24.s[0]
    frintn  \k\().4s, \k\().4s
    fmls    \x\().4s, \k\().4s, v24.s[1]
    fmls    \x\().4s, \k\().4s, v24.s[2]
    fcvtns  \k\().4s, \k\().4s
    mov     \p\().16b, v20.16b
    fmls    \p\().4s, \x\().4s, v25.s[0]
    mov     \t\().16b, v21.16b
    fmls    \t\().4s, \p\().4s, \x\().4s
    mov     \p\().16b, v22.16b
    fmls    \p\().4s, \t\().4s, \x\().4s
    mov     \t\().16b, v29.16b
    fmls    \t\().4s, \p\().4s, \x\().4s
    mov     \p\().16b, v30.16b
    fmls    \p\().4s, \t\().4s, \x\().4s
    mov     \t\().16b, v30.16b
    fmls    \t\().4s, \p\().4s, \x\().4s
    shl     \k\().4s, \k\().4s, #23
    sub     \x\().4s, \t\().4s, \k\().4s
.endm

// exp(c x) for a constant c in 12 operations, where EXPV takes 19 and EXPN 15. n = c x / ln2 rounded comes out of the low bits of
// a sum with a large number, which holds the bias of the exponent as well: a shift makes 2^n of them. The rest r = x - n ln2 / c is
// scaled by the coefficients. exp(c r) = 1 + r p(r), p of degree 4 fitted on the interval: off by 9.2e-8, no more than a rounding.
// EXPT_DATA goes to a section of constants. EXPT_LOAD sets v22-v30 (limits, coefficients, 1.0) and changes x9.
.macro FLOAT4 v
    .float  \v, \v, \v, \v
.endm
.macro EXPT_DATA name, a, b, lo, hi, d0, d1, d2, d3, d4, d5=0
.p2align 5
\name:
    FLOAT4  \lo
    FLOAT4  \hi
    .float  \a, \b, \d4, \d5
    FLOAT4  12583039.0                       // 1.5 * 2^23 + 127
    FLOAT4  \d3
    FLOAT4  \d2
    FLOAT4  \d1
    FLOAT4  \d0
.endm
.macro EXPT_LOAD name
    ADDR    x9, \name
    ldp     q22, q23, [x9]
    ldp     q24, q25, [x9, #32]
    ldp     q26, q27, [x9, #64]
    ldp     q28, q29, [x9, #96]
    fmov    v30.4s, #1.0
.endm
// k = 2^n and p = r p(r), so that exp(c x) = k + k p. x is within the limits of the table, or EXPT_CLAMP comes first.
.macro EXPT x, k, p, t
    mov     \k\().16b, v25.16b
    fmla    \k\().4s, \x\().4s, v24.s[0]
    fsub    \t\().4s, \k\().4s, v25.4s
    fmla    \x\().4s, \t\().4s, v24.s[1]
    shl     \k\().4s, \k\().4s, #23
    mov     \t\().16b, v26.16b
    fmla    \t\().4s, \x\().4s, v24.s[2]
    mov     \p\().16b, v27.16b
    fmla    \p\().4s, \t\().4s, \x\().4s
    mov     \t\().16b, v28.16b
    fmla    \t\().4s, \p\().4s, \x\().4s
    mov     \p\().16b, v29.16b
    fmla    \p\().4s, \t\().4s, \x\().4s
    fmul    \p\().4s, \p\().4s, \x\().4s
.endm
.macro EXPT_CLAMP d, x
    fmax    \d\().4s, \x\().4s, v22.4s
    fmin    \d\().4s, \d\().4s, v23.4s
.endm
// The same with a polynomial of degree 5 (tables with d5), p(0) = c exactly: k + k p - 1 is exact near 0 as well. v21 = d4.
.macro EXPT6_LOAD name
    EXPT_LOAD \name
    dup     v21.4s, v24.s[2]
.endm
.macro EXPT6 x, k, p, t
    mov     \k\().16b, v25.16b
    fmla    \k\().4s, \x\().4s, v24.s[0]
    fsub    \t\().4s, \k\().4s, v25.4s
    fmla    \x\().4s, \t\().4s, v24.s[1]
    shl     \k\().4s, \k\().4s, #23
    mov     \p\().16b, v21.16b
    fmla    \p\().4s, \x\().4s, v24.s[3]
    mov     \t\().16b, v26.16b
    fmla    \t\().4s, \p\().4s, \x\().4s
    mov     \p\().16b, v27.16b
    fmla    \p\().4s, \t\().4s, \x\().4s
    mov     \t\().16b, v28.16b
    fmla    \t\().4s, \p\().4s, \x\().4s
    mov     \p\().16b, v29.16b
    fmla    \p\().4s, \t\().4s, \x\().4s
    fmul    \p\().4s, \p\().4s, \x\().4s
.endm
.macro EXPM1 m, x, k, p                     // m = expm1(c x), changes x
    EXPT6   \x, \k, \p, \m
    fsub    \m\().4s, \k\().4s, v30.4s
    fmla    \m\().4s, \k\().4s, \p\().4s
.endm
// \d = exp(x) for the weights of attention: x <= 0, -inf included, and a result that is rounded to 16 bits, so a polynomial of
// degree 3 is enough (off by 3e-6). v24-v29 are the constants of the table expw_const, which the file has to have.
.macro EXPW_LOAD
    ADDR    x9, expw_const
    ldp     q24, q25, [x9]
    ldp     q26, q27, [x9, #32]
    ldp     q28, q29, [x9, #64]
.endm
.macro EXPW d, x, k, t
    fmax    \x\().4s, \x\().4s, v29.4s
    mov     \k\().16b, v25.16b
    fmla    \k\().4s, \x\().4s, v24.s[0]
    fsub    \t\().4s, \k\().4s, v25.4s
    fmla    \x\().4s, \t\().4s, v24.s[1]
    shl     \k\().4s, \k\().4s, #23
    mov     \d\().16b, v26.16b
    fmla    \d\().4s, \x\().4s, v24.s[2]
    mov     \t\().16b, v27.16b
    fmla    \t\().4s, \d\().4s, \x\().4s
    mov     \d\().16b, v28.16b
    fmla    \d\().4s, \t\().4s, \x\().4s
    fmul    \t\().4s, \d\().4s, \x\().4s
    mov     \d\().16b, \k\().16b
    fmla    \d\().4s, \k\().4s, \t\().4s
.endm
