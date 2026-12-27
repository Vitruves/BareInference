// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Weights of the attention kernels: a short exponential of scores minus their maximum. fa_exp is in kernels.S.
#pragma once

.macro FA_EXP_CONST                         // v24 = log2(e), a4, log2(e), 127; v25-v27 = a3, a2, a1; v28 = 127
    ADDR    x9, fa_exp
    ldp     q24, q27, [x9]
    dup     v25.4s, v27.s[0]
    dup     v26.4s, v27.s[1]
    dup     v27.4s, v27.s[2]
    dup     v28.4s, v24.s[3]                // 127
.endm

// \x = 2^(\b + \x c), c = lane \c of v24, as the bits of a float: \b has the exponent bias in it. 8 operations: with t = n + f,
// 2^t has the bits (n + f + (2^f - 1 - f)) 2^23. Off by 3e-6. Below 2^-127, and where x is -inf or the sum is no number, the
// conversion to unsigned gives 0, so nothing has to be clamped or masked.
.macro FA_EXP x, b, t, f, p, c
    mov     \t\().16b, \b\().16b
    fmla    \t\().4s, \x\().4s, v24.s[\c]
    frintm  \f\().4s, \t\().4s
    fsub    \f\().4s, \t\().4s, \f\().4s
    mov     \p\().16b, v25.16b
    fmla    \p\().4s, \f\().4s, v24.s[1]
    mov     \x\().16b, v26.16b
    fmla    \x\().4s, \p\().4s, \f\().4s
    mov     \p\().16b, v27.16b
    fmla    \p\().4s, \x\().4s, \f\().4s
    fmla    \t\().4s, \p\().4s, \f\().4s
    fcvtzu  \x\().4s, \t\().4s, #23
.endm
