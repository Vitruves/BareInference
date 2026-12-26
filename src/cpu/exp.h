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
