// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Causal convolutions over tokens, channel by channel and in place: conv.c
#include "asm.h"
#include "act.h"

// void k_conv(const conv_run *g). 8 channels go through all tokens. With 3 or 4 taps the rows before the token stay in registers;
// other counts, and 4 channels alone, take them from a buffer.
// x1 w, x2 b, x3 hist, x4 x, x5 bytes from tap to tap, x6 from token to token, x7 tokens, x8 taps, x10 channels left, x11 silu
.macro CONV_VECTOR at, taps, silu, f0, f1, f2, f3, r0, r1, r2, b
    ldr     q31, [x9, #\at]
    fmul    v0.4s, \r0\().4s, \f0\().4s
    mov     \r0\().16b, \r1\().16b
    fmla    v0.4s, \r1\().4s, \f1\().4s
    .if \taps == 4
    mov     \r1\().16b, \r2\().16b
    fmla    v0.4s, \r2\().4s, \f2\().4s
    fmla    v0.4s, v31.4s, \f3\().4s
    mov     \r2\().16b, v31.16b
    .else
    fmla    v0.4s, v31.4s, \f2\().4s
    mov     \r1\().16b, v31.16b
    .endif
    fadd    v0.4s, v0.4s, \b\().4s
    .if \silu
    DO_SILU
    .endif
    str     q0, [x9, #\at]
.endm
.macro CONV_8 taps, silu
    mov     x9, x4
    mov     x12, x7
Ltoken\@:
    CONV_VECTOR 0, \taps, \silu, v6, v7, v8, v9, v14, v15, v16, v20
    CONV_VECTOR 16, \taps, \silu, v10, v11, v12, v13, v17, v18, v19, v21
    add     x9, x9, x6
    subs    x12, x12, #1
    b.ne    Ltoken\@
.endm
// 8 or 4 channels, any taps. The rows of the history and those of the tokens go one behind the other into a buffer, so that a token
// finds its taps in a line. x9 rows of the history, x12 all rows, x16 bytes of a row in the buffer. more: what the token adds to the
// taps, the newest first: x21, x20 bytes from token to token, times v16
.macro CONV_ANY wide, more
    sub     x9, x8, #1
    add     x12, x9, x7
    mov     x14, sp
    lsl     x12, x12, #4 + \wide
    sub     sp, sp, x12
    mov     x15, sp
    str     x14, [sp, #-16]!
    mov     x14, x3
    mov     x13, x9
Lhist\@:
    .if \wide
    ldp     q0, q1, [x14]
    stp     q0, q1, [x15], #32
    .else
    ldr     q0, [x14]
    str     q0, [x15], #16
    .endif
    add     x14, x14, x5
    subs    x13, x13, #1
    b.ne    Lhist\@
    mov     x14, x4
    mov     x13, x7
Lin\@:
    .if \wide
    ldp     q0, q1, [x14]
    stp     q0, q1, [x15], #32
    .else
    ldr     q0, [x14]
    str     q0, [x15], #16
    .endif
    add     x14, x14, x6
    subs    x13, x13, #1
    b.ne    Lin\@
    .if \more == 0
    movi    v20.4s, #0x80, lsl #24          // x + -0 is x
    mov     v21.16b, v20.16b
    cbz     x2, Lbias\@
    .if \wide
    ldp     q20, q21, [x2], #32
    .else
    ldr     q20, [x2], #16
    .endif
Lbias\@:
    .endif
    add     x15, sp, #16                    // the oldest row of the first token
    mov     x14, x4
    mov     x13, #0
Ltoken\@:
    mov     x16, x15
    mov     x17, x1
    mov     x12, x8
    .if \more
    madd    x2, x13, x20, x21
    add     x2, x2, x8, lsl #2
    .endif
    movi    v0.2d, #0
    movi    v6.2d, #0
Ltap\@:
    .if \wide
    ldp     q1, q2, [x17]
    ldp     q3, q4, [x16], #32
    .else
    ldr     q1, [x17]
    ldr     q3, [x16], #16
    .endif
    .if \more
    ldr     s5, [x2, #-4]!
    fmul    s5, s5, s16
    dup     v5.4s, v5.s[0]
    fadd    v1.4s, v1.4s, v5.4s
    .if \wide
    fadd    v2.4s, v2.4s, v5.4s
    .endif
    .endif
    fmla    v0.4s, v3.4s, v1.4s
    .if \wide
    fmla    v6.4s, v4.4s, v2.4s
    .endif
    add     x17, x17, x5
    subs    x12, x12, #1
    b.ne    Ltap\@
    .if \more == 0
    fadd    v0.4s, v0.4s, v20.4s
    fadd    v6.4s, v6.4s, v21.4s
    cbz     x11, Lplain\@
    DO_SILU
    .if \wide
    mov     v7.16b, v0.16b
    mov     v0.16b, v6.16b
    DO_SILU
    mov     v6.16b, v0.16b
    mov     v0.16b, v7.16b
    .endif
Lplain\@:
    .endif
    .if \wide
    stp     q0, q6, [x14]
    add     x15, x15, #32
    .else
    str     q0, [x14]
    add     x15, x15, #16
    .endif
    add     x14, x14, x6
    add     x13, x13, #1
    cmp     x13, x7
    b.ne    Ltoken\@
    mov     x14, x3                         // what the next tokens read: x15 is their oldest row
    mov     x13, x9
Lkeep\@:
    .if \wide
    ldp     q0, q1, [x15], #32
    stp     q0, q1, [x14]
    .else
    ldr     q0, [x15], #16
    str     q0, [x14]
    .endif
    add     x14, x14, x5
    subs    x13, x13, #1
    b.ne    Lkeep\@
    ldr     x14, [sp]
    mov     sp, x14
    add     x1, x1, #16 << \wide
    add     x3, x3, #16 << \wide
    add     x4, x4, #16 << \wide
.endm
FUNC k_conv
    SAVE_D8_D15
    ldp     x1, x2, [x0]
    ldp     x3, x4, [x0, #16]
    ldp     x5, x6, [x0, #32]
    ldp     x7, x8, [x0, #48]
    ldp     x10, x11, [x0, #64]
    EXPT_LOAD exp_minus
1:  cmp     x10, #8
    b.lo    5f
    cmp     x8, #4
    b.hi    5f
    cmp     x8, #3
    b.lo    5f
    movi    v20.4s, #0x80, lsl #24          // x + -0 is x
    mov     v21.16b, v20.16b
    cbz     x2, 2f
    ldp     q20, q21, [x2], #32
2:  add     x13, x1, x5
    add     x14, x3, x5
    ldp     q6, q10, [x1]
    ldp     q7, q11, [x13]
    add     x13, x13, x5
    ldp     q8, q12, [x13]
    ldp     q14, q17, [x3]
    ldp     q15, q18, [x14]
    cmp     x8, #3
    b.eq    3f
    add     x13, x13, x5
    add     x15, x14, x5
    ldp     q9, q13, [x13]
    ldp     q16, q19, [x15]
    cbz     x11, 21f
    CONV_8  4, 1
    b       22f
21: CONV_8  4, 0
22: stp     q16, q19, [x15]
    b       4f
3:  cbz     x11, 31f
    CONV_8  3, 1
    b       4f
31: CONV_8  3, 0
4:  stp     q14, q17, [x3]
    stp     q15, q18, [x14]
    add     x1, x1, #32
    add     x3, x3, #32
    add     x4, x4, #32
    subs    x10, x10, #8
    b.hi    1b
    b       9f
5:  cmp     x10, #8
    b.lo    6f
    CONV_ANY 1, 0
    subs    x10, x10, #8
    b.hi    1b
    b       9f
6:  CONV_ANY 0, 0
    subs    x10, x10, #4
    b.hi    1b
9:  LOAD_D8_D15
    ret

// void k_token_conv(const conv_run *g): weights of the channel plus scale times those of the token, 4 channels at a time
FUNC k_token_conv
    stp     x19, x20, [sp, #-32]!
    str     x21, [sp, #16]
    ldr     x1, [x0]
    ldp     x3, x4, [x0, #16]
    ldp     x5, x6, [x0, #32]
    ldp     x10, x21, [x0, #64]
    ldr     x21, [x0, #80]
    ldr     x20, [x0, #88]
    ldr     s16, [x0, #96]
    ldp     x7, x8, [x0, #48]
1:  cmp     x10, #8
    b.lo    2f
    CONV_ANY 1, 1
    subs    x10, x10, #8
    b.hi    1b
    b       3f
2:  CONV_ANY 0, 1
3:
    ldr     x21, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret
