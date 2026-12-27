// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// What more than one assembly file of src/arch needs: the last floats of a vector, and activations: tables, constants in registers, then
// v0 = f(v0)
#pragma once
#include "exp.h"

.section __TEXT,__const
EXPT_DATA exp_minus, -1.44269502, 0.693147182, -88.0, 87.0, -0.999999702, 0.499991477, -0.166676387, 0.0418981612, -0.00829027221
.p2align 5
log1p_const:                                // of log(1 + u) / u, the highest coefficient first
    .float  5.384055135e-03, 0.0, 0.0, 0.0
    FLOAT4  -3.011093798e-02
    FLOAT4  7.921069641e-02
    FLOAT4  -1.374661850e-01
    FLOAT4  1.914511472e-01
    FLOAT4  -2.485294533e-01
    FLOAT4  3.332034350e-01
    FLOAT4  -4.999955259e-01
    FLOAT4  9.999999745e-01
.text

.macro LIT4 v, w, bits                      // four times a float, given by its bits
    movz    \w, #((\bits) >> 16), lsl #16
    movk    \w, #((\bits) & 0xffff)
    dup     \v\().4s, \w
.endm
// The last \n = 1 to 3 floats at \x, in the low lanes of v\v with zeros after them, and back. Change x12 and the flags.
.macro LAST_IN v, x, n
    cmp     \n, #2
    ldr     s\v, [\x]
    b.lo    Lin\@
    ldr     d\v, [\x]
    b.eq    Lin\@
    add     x12, \x, #8
    ld1     {v\v\().s}[2], [x12]
Lin\@:
.endm
.macro LAST_OUT v, x, n
    cmp     \n, #2
    b.lo    Lone\@
    str     d\v, [\x]
    b.eq    Lout\@
    add     x12, \x, #8
    st1     {v\v\().s}[2], [x12]
    b       Lout\@
Lone\@:
    str     s\v, [\x]
Lout\@:
.endm

.macro DO_SILU                              // x / (1 + exp(-x)), after EXPT_LOAD exp_minus
    EXPT_CLAMP v1, v0
    EXPT    v1, v2, v3, v4
    fadd    v5.4s, v2.4s, v30.4s
    fmla    v5.4s, v2.4s, v3.4s
    fdiv    v0.4s, v0.4s, v5.4s
.endm

// \p = c0 x + c1, then \p x + c for the registers \more, in turn in \p and \t: an odd number of them leaves the result in \t
.macro HORNER_START p, x
    mov     \p\().16b, v18.16b
    fmla    \p\().4s, \x\().4s, v16.s[0]
.endm
.macro HORNER2 p, t, x, c, d
    mov     \t\().16b, \c\().16b
    fmla    \t\().4s, \p\().4s, \x\().4s
    mov     \p\().16b, \d\().16b
    fmla    \p\().4s, \t\().4s, \x\().4s
.endm

.macro SOFTPLUS_LOAD
    EXPT_LOAD exp_minus
    ADDR    x9, log1p_const
    ldp     q16, q18, [x9]
    ldp     q19, q20, [x9, #32]
    ldp     q21, q22, [x9, #64]
    ldp     q31, q17, [x9, #96]
    ldr     q6, [x9, #128]
.endm
.macro DO_SOFTPLUS                          // log(1 + exp(x)) = max(x, 0) + log1p(u), u = exp(-|x|), log1p a polynomial
    fabs    v1.4s, v0.4s
    fmin    v1.4s, v1.4s, v23.4s
    EXPT    v1, v2, v3, v4
    fmla    v2.4s, v2.4s, v3.4s
    HORNER_START v7, v2
    HORNER2 v7, v5, v2, v19, v20
    HORNER2 v7, v5, v2, v21, v22
    HORNER2 v7, v5, v2, v31, v17
    mov     v5.16b, v6.16b
    fmla    v5.4s, v7.4s, v2.4s
    movi    v7.2d, #0
    fmax    v0.4s, v0.4s, v7.4s
    fmla    v0.4s, v5.4s, v2.4s
.endm
