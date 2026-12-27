// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Rows of the K formats and of IQ2 times one vector of 8-bit codes, for any number of rows:
//   void k_NAME(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows, [sums])
// w: rows rb bytes apart. hi: the codes, scales: one for 32 of them. nb: blocks of 256 (Q5_0, Q5_1: of 32) in a row.
// What decides is how many of the four vector operations of a cycle a block takes: the layouts are in ggml's order, and the comments
// say what each trick saves.
#include "asm.h"

.section __TEXT,__const
.p2align 4
to_words:                                   // bytes 0-3, 4-7, 8-11, 12-15 -> 32 bits each: one tbl instead of two extensions
    .byte 0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3, 255, 255, 255
    .byte 4, 255, 255, 255, 5, 255, 255, 255, 6, 255, 255, 255, 7, 255, 255, 255
    .byte 8, 255, 255, 255, 9, 255, 255, 255, 10, 255, 255, 255, 11, 255, 255, 255
    .byte 12, 255, 255, 255, 13, 255, 255, 255, 14, 255, 255, 255, 15, 255, 255, 255
each_bit:
    .byte 1, 1, 2, 2, 4, 4, 8, 8, 16, 16, 32, 32, 64, 64, 128, 128
    .byte 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
    .byte 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6
    .space 16
q2_shifts:                                  // of the scales: 16 for the planes of 1 times the code, 4 for 4 times, 1 for 16 times
    .byte 4, 4, 2, 2, 0, 0, 4, 4, 4, 4, 2, 2, 0, 0, 4, 4
q3_const:
    .float 1.0, 0.25, 0.0625, 1.0
    .long 2, 2, 4, 4, 6, 6, 2, 2
q5_const:
    .byte 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
    .byte 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
    .byte 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
ninth_bit:
    .byte 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
    .byte 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
.text

.macro SUM4 d, a, b, c, e                   // the sum of each of the four vectors, side by side
    addp    \a\().4s, \a\().4s, \b\().4s
    addp    \c\().4s, \c\().4s, \e\().4s
    addp    \d\().4s, \a\().4s, \c\().4s
.endm
.macro ZERO4 a, b, c, d
    movi    \a\().2d, #0
    movi    \b\().2d, #0
    movi    \c\().2d, #0
    movi    \d\().2d, #0
.endm
.macro ROW_START                            // x8 w, x9 codes, x10 scales, x11 sums, x12 blocks left, v28 the result
    mov     x8, x0
    mov     x9, x2
    mov     x10, x3
    mov     x11, x7
    mov     x12, x4
    movi    v28.2d, #0
.endm
.macro ROW_END
    faddp   v28.4s, v28.4s, v28.4s
    faddp   s28, v28.2s
    add     x0, x0, x1
    str     s28, [x5], #4
    subs    x6, x6, #1
.endm

// ---------------------------------------------------------------- Q4_K, Q5_K: {f16 d, dmin; 8 scales and 8 minimums of 6 bits; codes}

// The scales to the bytes of v24, the minimums to those of v25: the integer units do it, which have nothing else to do
.macro K_SCALES
    ldp     w13, w14, [x8, #4]
    ldr     w15, [x8, #12]
    ldr     s26, [x8]
    and     w16, w13, #0x3f3f3f3f
    lsr     w13, w13, #2
    and     w17, w15, #0x0f0f0f0f
    and     w13, w13, #0x30303030
    lsr     w15, w15, #4
    orr     w17, w17, w13
    and     w13, w14, #0x3f3f3f3f
    lsr     w14, w14, #2
    and     w15, w15, #0x0f0f0f0f
    and     w14, w14, #0x30303030
    orr     x16, x16, x17, lsl #32
    orr     w14, w14, w15
    orr     x13, x13, x14, lsl #32
    fmov    d24, x16
    fmov    d25, x13
    fcvtl   v26.4s, v26.4h
.endm
// v12, v13: the sums of 8 times 32 products. result += d sum(scale products act) - dmin sum(minimum sum of the codes)
.macro K_RESULT
    tbl     v14.16b, {v24.16b}, v30.16b
    tbl     v15.16b, {v24.16b}, v29.16b
    ldp     q0, q1, [x10], #32
    mul     v12.4s, v12.4s, v14.4s
    mul     v13.4s, v13.4s, v15.4s
    tbl     v14.16b, {v25.16b}, v30.16b
    tbl     v15.16b, {v25.16b}, v29.16b
    ldp     q2, q3, [x11], #32
    scvtf   v12.4s, v12.4s
    scvtf   v13.4s, v13.4s
    ucvtf   v14.4s, v14.4s
    ucvtf   v15.4s, v15.4s
    fmul    v12.4s, v12.4s, v0.4s
    fmul    v14.4s, v14.4s, v2.4s
    fmla    v12.4s, v13.4s, v1.4s
    fmla    v14.4s, v15.4s, v3.4s
    fmla    v28.4s, v12.4s, v26.s[0]
    fmls    v28.4s, v14.4s, v26.s[1]
.endm
.macro CODES at                             // the next 128 codes
    ldp     q4, q5, [x9, #\at]
    ldp     q6, q7, [x9, #\at + 32]
    ldp     q16, q17, [x9, #\at + 64]
    ldp     q18, q19, [x9, #\at + 96]
.endm
.macro DOTS a0, a1, b0, b1, c0, c1, d0, d1, to
    ZERO4   v20, v21, v22, v23
    sdot    v20.4s, \a0\().16b, v4.16b
    sdot    v21.4s, \b0\().16b, v6.16b
    sdot    v22.4s, \c0\().16b, v16.16b
    sdot    v23.4s, \d0\().16b, v18.16b
    sdot    v20.4s, \a1\().16b, v5.16b
    sdot    v21.4s, \b1\().16b, v7.16b
    sdot    v22.4s, \c1\().16b, v17.16b
    sdot    v23.4s, \d1\().16b, v19.16b
    SUM4    \to, v20, v21, v22, v23
.endm
.macro NIBBLES at                           // v8-v11 the low halves, v0-v3 the high ones
    ldp     q0, q1, [x8, #\at]
    ldp     q2, q3, [x8, #\at + 32]
    and     v8.16b, v0.16b, v31.16b
    and     v9.16b, v1.16b, v31.16b
    and     v10.16b, v2.16b, v31.16b
    and     v11.16b, v3.16b, v31.16b
    ushr    v0.16b, v0.16b, #4
    ushr    v1.16b, v1.16b, #4
    ushr    v2.16b, v2.16b, #4
    ushr    v3.16b, v3.16b, #4
.endm
.macro K_CONST
    ADDR    x13, to_words
    movi    v31.16b, #0x0f
    ldp     q30, q29, [x13]
.endm
FUNC k_q4_k_dot_rows_q8_pre                 // block of 144 bytes
    SAVE_D8_D15
    K_CONST
1:  ROW_START
2:  prfm    pldl1strm, [x8, #432]
    K_SCALES
    NIBBLES 16
    CODES   0
    DOTS    v8, v9, v0, v1, v10, v11, v2, v3, v12
    NIBBLES 80
    CODES   128
    DOTS    v8, v9, v0, v1, v10, v11, v2, v3, v13
    K_RESULT
    add     x8, x8, #144
    add     x9, x9, #256
    subs    x12, x12, #1
    b.ne    2b
    ROW_END
    b.ne    1b
    LOAD_D8_D15
    ret

.macro FIFTH a, b, op, by, but=v27         // bit 4 of \a and \b from the bits of v20, v21, which are shifted first. but: 0xef
    .ifc \op, none
    bcax    \a\().16b, \a\().16b, v20.16b, \but\().16b
    bcax    \b\().16b, \b\().16b, v21.16b, \but\().16b
    .else
    \op    v22.16b, v20.16b, #\by
    \op    v23.16b, v21.16b, #\by
    bcax    \a\().16b, \a\().16b, v22.16b, \but\().16b
    bcax    \b\().16b, \b\().16b, v23.16b, \but\().16b
    .endif
.endm
FUNC k_q5_k_dot_rows_q8_pre                 // block of 176 bytes: a fifth bit for each code, 32 bytes, before the others
    SAVE_D8_D15
    K_CONST
    movi    v27.16b, #0xef
1:  ROW_START
2:  prfm    pldl1strm, [x8, #528]
    K_SCALES
    ldp     q20, q21, [x8, #16]
    NIBBLES 48
    CODES   0
    FIFTH   v8, v9, shl, 4
    FIFTH   v0, v1, shl, 3
    FIFTH   v10, v11, shl, 2
    FIFTH   v2, v3, shl, 1
    DOTS    v8, v9, v0, v1, v10, v11, v2, v3, v12
    ldp     q20, q21, [x8, #16]
    NIBBLES 112
    CODES   128
    FIFTH   v8, v9, none, 0
    FIFTH   v0, v1, ushr, 1
    FIFTH   v10, v11, ushr, 2
    FIFTH   v2, v3, ushr, 3
    DOTS    v8, v9, v0, v1, v10, v11, v2, v3, v13
    K_RESULT
    add     x8, x8, #176
    add     x9, x9, #256
    subs    x12, x12, #1
    b.ne    2b
    ROW_END
    b.ne    1b
    LOAD_D8_D15
    ret

// ---------------------------------------------------------------- Q6_K: {u8 low[128], high[64]; i8 scale[16]; f16 d}, codes minus 32

// The 6 bits of a code go to the top of a byte. With the highest one turned that is 4 (code - 32) with its sign, so nothing is left
// to subtract: the sums of the codes are not read. The conversion to float takes the 4 back.
.macro Q6_64 l0, l1, h, x0, x1, x2, x3, d0, d1, d2, d3      // 64 codes: the halves of two bytes of l, 2 bits each of h
    eor     \h\().16b, \h\().16b, v31.16b
    shl     v8.16b, \l0\().16b, #2
    shl     v9.16b, \l1\().16b, #2
    ushr    v10.16b, \h\().16b, #2
    shl     v11.16b, \h\().16b, #2
    sli     v8.16b, \h\().16b, #6
    sli     v9.16b, v10.16b, #6
    and     \l0\().16b, \l0\().16b, v30.16b
    and     \l1\().16b, \l1\().16b, v30.16b
    sdot    \d0\().4s, v8.16b, \x0\().16b
    sdot    \d1\().4s, v9.16b, \x1\().16b
    sri     v11.16b, \l0\().16b, #2
    sri     \h\().16b, \l1\().16b, #2
    sdot    \d2\().4s, v11.16b, \x2\().16b
    sdot    \d3\().4s, \h\().16b, \x3\().16b
.endm
.macro Q6_128 low, high, at, s0, s1         // the sums of 16 products each in s0 and s1
    ldp     q0, q1, [x8, #\low]
    ldp     q2, q3, [x8, #\low + 32]
    ldp     q14, q15, [x8, #\high]
    CODES   \at
    ZERO4   v20, v21, v22, v23
    ZERO4   v24, v25, v26, v27
    Q6_64   v0, v2, v14, v4, v6, v16, v18, v20, v22, v24, v26
    Q6_64   v1, v3, v15, v5, v7, v17, v19, v21, v23, v25, v27
    SUM4    \s0, v20, v21, v22, v23
    SUM4    \s1, v24, v25, v26, v27
.endm
.macro Q6_HALF low, high, at, scale        // scale: sshll or sshll2 of the 16 scales in v29
    Q6_128  \low, \high, \at, v12, v13
    \scale
    ldr     q3, [x10], #16
    sshll   v1.4s, v0.4h, #0
    sshll2  v0.4s, v0.8h, #0
    mul     v12.4s, v12.4s, v1.4s
    mul     v13.4s, v13.4s, v0.4s
    addp    v12.4s, v12.4s, v13.4s
    scvtf   v12.4s, v12.4s, #2
    fmul    v12.4s, v12.4s, v3.4s
.endm
FUNC k_q6_k_dot_rows_q8_pre
    SAVE_D8_D15
    movi    v31.16b, #0xaa                  // the higher bit of each pair
    movi    v30.16b, #0xf0
1:  ROW_START
2:  prfm    pldl1strm, [x8, #632]
    ldr     q29, [x8, #192]
    Q6_HALF 0, 128, 0, "sshll v0.8h, v29.8b, #0"
    ldr     h2, [x8, #208]
    fcvt    s2, h2
    fmla    v28.4s, v12.4s, v2.s[0]
    Q6_HALF 64, 160, 128, "sshll2 v0.8h, v29.16b, #0"
    ldr     h2, [x8, #208]
    fcvt    s2, h2
    fmla    v28.4s, v12.4s, v2.s[0]
    add     x8, x8, #210
    add     x9, x9, #256
    subs    x12, x12, #1
    b.ne    2b
    ROW_END
    b.ne    1b
    LOAD_D8_D15
    ret

// ---------------------------------------------------------------- Q2_K: {u8 scale and minimum[16], codes[64]; f16 d, dmin}

// The planes of 2 bits stay where they are in the bytes: 4 or 16 times the code, which the scales, 16, 4 or 1 times as big, make even
.macro Q2_128 at, x, t0, t1                 // the 128 codes at \at. v9 scales, v10 minimums
    ldp     q0, q1, [x8, #\at]
    ldp     q4, q5, [x9, #\x]
    ldp     q6, q7, [x9, #\x + 32]
    ZERO4   v24, v25, v26, v27
    ZERO4   v12, v13, v14, v15
    and     v2.16b, v0.16b, v31.16b
    and     v3.16b, v1.16b, v31.16b
    and     v20.16b, v0.16b, v30.16b
    and     v21.16b, v1.16b, v30.16b
    sdot    v24.4s, v2.16b, v4.16b
    sdot    v25.4s, v3.16b, v5.16b
    sdot    v26.4s, v20.16b, v6.16b
    sdot    v27.4s, v21.16b, v7.16b
    ldp     q4, q5, [x9, #\x + 64]
    ldp     q6, q7, [x9, #\x + 96]
    and     v2.16b, v0.16b, v29.16b
    and     v3.16b, v1.16b, v29.16b
    ushr    v0.16b, v0.16b, #6
    ushr    v1.16b, v1.16b, #6
    sdot    v12.4s, v2.16b, v4.16b
    sdot    v13.4s, v3.16b, v5.16b
    sdot    v14.4s, v0.16b, v6.16b
    sdot    v15.4s, v1.16b, v7.16b
    SUM4    v24, v24, v25, v26, v27
    SUM4    v12, v12, v13, v14, v15
    ldp     q4, q5, [x11], #32
    tbl     v0.16b, {v9.16b}, \t0\().16b
    tbl     v1.16b, {v9.16b}, \t1\().16b
    tbl     v2.16b, {v10.16b}, \t0\().16b
    tbl     v3.16b, {v10.16b}, \t1\().16b
    mul     v24.4s, v24.4s, v0.4s
    mul     v12.4s, v12.4s, v1.4s
    mul     v4.4s, v4.4s, v2.4s
    mul     v5.4s, v5.4s, v3.4s
    addp    v24.4s, v24.4s, v12.4s
    addp    v4.4s, v4.4s, v5.4s
    ldr     q6, [x10], #16
    scvtf   v24.4s, v24.4s, #4
    scvtf   v4.4s, v4.4s
    fmul    v24.4s, v24.4s, v8.s[0]
    fmls    v24.4s, v4.4s, v8.s[1]
    fmla    v28.4s, v24.4s, v6.4s
.endm
FUNC k_q2_k_dot_rows_q8_pre
    SAVE_D8_D15
    ADDR    x13, to_words
    movi    v31.16b, #0x03
    ldp     q16, q17, [x13]
    movi    v30.16b, #0x0c
    ldp     q18, q19, [x13, #32]
    movi    v29.16b, #0x30
    movi    v22.16b, #0x0f
    ADDR    x14, q2_shifts
    ldr     q23, [x14]
1:  ROW_START
2:  ldr     q9, [x8]
    ldr     s8, [x8, #80]
    ushr    v10.16b, v9.16b, #4
    and     v9.16b, v9.16b, v22.16b
    fcvtl   v8.4s, v8.4h
    ushl    v9.16b, v9.16b, v23.16b
    Q2_128  16, 0, v16, v17
    Q2_128  48, 128, v18, v19
    add     x8, x8, #84
    add     x9, x9, #256
    subs    x12, x12, #1
    b.ne    2b
    ROW_END
    b.ne    1b
    LOAD_D8_D15
    ret

// ---------------------------------------------------------------- Q3_K: {u8 high[32], low[64], scale[12]; f16 d}, codes minus 4

// As Q2_K, with a third bit for each code. Once for all rows: 4 times the sums of the codes and the scales, both in the unit of
// their plane, which leaves one subtraction
.macro Q3_PAIR p, j, op, by, bit            // plane \p, in v2 and v3, and bit \j of v20, v21, moved to \bit
    .ifc \op, none
    bcax    v2.16b, v2.16b, v20.16b, \bit\().16b
    bcax    v3.16b, v3.16b, v21.16b, \bit\().16b
    .else
    \op    v4.16b, v20.16b, #\by
    \op    v5.16b, v21.16b, #\by
    bcax    v2.16b, v2.16b, v4.16b, \bit\().16b
    bcax    v3.16b, v3.16b, v5.16b, \bit\().16b
    .endif
.endm
.macro Q3_DOT x, a, b
    ldp     q6, q7, [x9, #\x]
    movi    \a\().2d, #0
    movi    \b\().2d, #0
    sdot    \a\().4s, v2.16b, v6.16b
    sdot    \b\().4s, v3.16b, v7.16b
.endm
.macro Q3_128 at, x, lo, o0, b0, o1, b1, o2, b2, o3, b3
    ldp     q0, q1, [x8, #\at]
    and     v2.16b, v0.16b, v31.16b
    and     v3.16b, v1.16b, v31.16b
    Q3_PAIR 0, 0, \o0, \b0, v16
    Q3_DOT  \x, v24, v25
    and     v2.16b, v0.16b, v30.16b
    and     v3.16b, v1.16b, v30.16b
    Q3_PAIR 1, 1, \o1, \b1, v17
    Q3_DOT  \x + 32, v26, v27
    and     v2.16b, v0.16b, v29.16b
    and     v3.16b, v1.16b, v29.16b
    Q3_PAIR 2, 2, \o2, \b2, v18
    Q3_DOT  \x + 64, v12, v13
    ushr    v2.16b, v0.16b, #6
    ushr    v3.16b, v1.16b, #6
    Q3_PAIR 3, 3, \o3, \b3, v16
    Q3_DOT  \x + 96, v14, v15
    SUM4    v24, v24, v25, v26, v27
    SUM4    v12, v12, v13, v14, v15
    ldp     q4, q5, [x11], #32
    .if \lo
    sshll   v0.8h, v9.8b, #0
    .else
    sshll2  v0.8h, v9.16b, #0
    .endif
    sub     v24.4s, v24.4s, v4.4s
    sub     v12.4s, v12.4s, v5.4s
    sshll   v1.4s, v0.4h, #0
    sshll2  v0.4s, v0.8h, #0
    mul     v24.4s, v24.4s, v1.4s
    mul     v12.4s, v12.4s, v0.4s
    ldr     q6, [x10], #16
    addp    v24.4s, v24.4s, v12.4s
    scvtf   v24.4s, v24.4s
    fmul    v24.4s, v24.4s, v6.4s
    fmla    v28.4s, v24.4s, v8.s[0]
.endm
FUNC k_q3_k_dot_rows_q8_pre
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    SAVE_D8_D15
    ADDR    x13, q3_const
    add     x8, x4, x4, lsl #1
    lsl     x8, x8, #5
    sub     sp, sp, x8                      // 96 bytes for a block: 8 scales, 16 sums
    ldp     q0, q1, [x13]                   // 1, 1/4, 1/16, 1 and what the sums are shifted by
    ldr     q2, [x13, #32]
    mov     x9, sp
    add     x11, x9, x4, lsl #5
    lsl     x12, x4, #1
1:  ldr     q3, [x3], #16
    ldp     q4, q5, [x7], #32
    fmul    v3.4s, v3.4s, v0.4s
    ushl    v4.4s, v4.4s, v1.4s
    ushl    v5.4s, v5.4s, v2.4s
    str     q3, [x9], #16
    stp     q4, q5, [x11], #32
    subs    x12, x12, #1
    b.ne    1b
    mov     x3, sp
    add     x7, x3, x4, lsl #5
    movi    v31.16b, #0x03
    movi    v30.16b, #0x0c
    movi    v29.16b, #0x30
    movi    v16.16b, #0xfb
    movi    v17.16b, #0xef
    movi    v18.16b, #0xbf
    movi    v19.16b, #0x0f
    movi    v22.16b, #0x30
    movi    v23.16b, #32
1:  ROW_START
2:  ldr     w14, [x8, #104]                 // 16 scales: 4 bits, then 2 more in 4 bytes, minus 32
    ldr     d9, [x8, #96]
    lsl     w15, w14, #4
    lsl     w16, w14, #2
    lsr     w17, w14, #2
    orr     x15, x15, x16, lsl #32
    orr     x14, x14, x17, lsl #32
    fmov    d10, x15
    fmov    d11, x14
    ushr    v8.8b, v9.8b, #4
    and     v9.8b, v9.8b, v19.8b
    zip1    v10.2d, v10.2d, v11.2d
    zip1    v9.2d, v9.2d, v8.2d
    and     v10.16b, v10.16b, v22.16b
    ldr     h8, [x8, #108]
    orr     v9.16b, v9.16b, v10.16b
    fcvt    s8, h8
    sub     v9.16b, v9.16b, v23.16b
    ldp     q20, q21, [x8]
    Q3_128  32, 0, 1, shl, 2, shl, 3, shl, 4, ushr, 1
    Q3_128  64, 128, 0, ushr, 2, ushr, 1, none, 0, ushr, 5
    add     x8, x8, #110
    add     x9, x9, #256
    subs    x12, x12, #1
    b.ne    2b
    ROW_END
    b.ne    1b
    add     x8, x4, x4, lsl #1
    lsl     x8, x8, #5
    add     sp, sp, x8
    LOAD_D8_D15
    ldp     x29, x30, [sp], #16
    ret

// ---------------------------------------------------------------- Q5_0: {f16 d; u32 fifth bits; codes[16]}, minus 16. Q5_1: {f16 d, minimum; ..}

// Without its fifth bit a code is 16 less: with ones over its 4 bits it has its sign, and Q5_0 has nothing to subtract
.macro Q5_32 at, x, sum
    ldur    s0, [x8, #\at - 4]
    ldur    q1, [x8, #\at]
    ldp     q4, q5, [x9, #\x]
    tbl     v2.16b, {v0.16b}, v16.16b
    tbl     v3.16b, {v0.16b}, v17.16b
    and     v6.16b, v1.16b, v31.16b
    ushr    v7.16b, v1.16b, #4
    cmtst   v2.16b, v2.16b, v18.16b
    cmtst   v3.16b, v3.16b, v18.16b
    movi    \sum\().2d, #0
    bcax    v6.16b, v6.16b, v19.16b, v2.16b
    bcax    v7.16b, v7.16b, v19.16b, v3.16b
    sdot    \sum\().4s, v6.16b, v4.16b
    sdot    \sum\().4s, v7.16b, v5.16b
.endm
.macro Q5_ROWS name, size, minimum
FUNC \name
    ADDR    x13, q5_const
    movi    v31.16b, #0x0f
    ldp     q16, q17, [x13]
    movi    v19.16b, #0xf0
    ldr     q18, [x13, #32]
    fmov    v30.4s, #16.0
1:  ROW_START
    subs    x12, x12, #4
    b.lo    3f
2:  Q5_32   \size - 16, 0, v24
    Q5_32   2 * \size - 16, 32, v25
    Q5_32   3 * \size - 16, 64, v26
    Q5_32   4 * \size - 16, 96, v27
    SUM4    v24, v24, v25, v26, v27
    ldr     q6, [x10], #16
    .if \minimum
    ldr     w13, [x8]
    ldr     w14, [x8, #\size]
    ldr     w15, [x8, #2 * \size]
    ldr     w16, [x8, #3 * \size]
    orr     x13, x13, x14, lsl #32
    orr     x15, x15, x16, lsl #32
    fmov    d0, x13
    fmov    d1, x15
    ldr     q7, [x11], #16
    uzp1    v2.4h, v0.4h, v1.4h
    uzp2    v3.4h, v0.4h, v1.4h
    .else
    ldrh    w13, [x8]
    ldrh    w14, [x8, #\size]
    ldrh    w15, [x8, #2 * \size]
    ldrh    w16, [x8, #3 * \size]
    orr     w13, w13, w14, lsl #16
    orr     w15, w15, w16, lsl #16
    orr     x13, x13, x15, lsl #32
    fmov    d2, x13
    .endif
    fcvtl   v2.4s, v2.4h
    scvtf   v24.4s, v24.4s
    fmul    v24.4s, v24.4s, v6.4s
    .if \minimum
    fcvtl   v3.4s, v3.4h
    fmla    v3.4s, v2.4s, v30.4s
    fmla    v28.4s, v3.4s, v7.4s
    .endif
    fmla    v28.4s, v24.4s, v2.4s
    add     x8, x8, #4 * \size
    add     x9, x9, #128
    subs    x12, x12, #4
    b.hs    2b
3:  adds    x12, x12, #4
    b.eq    5f
4:  Q5_32   \size - 16, 0, v24             // the last blocks, fewer than 4
    ldr     h2, [x8]
    ldr     s6, [x10], #4
    addv    s24, v24.4s
    fcvt    s2, h2
    scvtf   s24, s24
    fmul    s24, s24, s6
    .if \minimum
    ldr     h3, [x8, #2]
    ldr     s7, [x11], #4
    fcvt    s3, h3
    fmadd   s3, s2, s30, s3
    fmul    s3, s3, s7
    fadd    v28.4s, v28.4s, v3.4s
    .endif
    fmul    s24, s24, s2
    fadd    v28.4s, v28.4s, v24.4s
    add     x8, x8, #\size
    add     x9, x9, #32
    subs    x12, x12, #1
    b.ne    4b
5:  ROW_END
    b.ne    1b
    ret
.endm
    Q5_ROWS k_q5_0_dot_rows_q8_pre, 22, 0
    Q5_ROWS k_q5_1_dot_rows_q8_pre, 24, 1

// ---------------------------------------------------------------- IQ2, IQ3: codes are places in a grid of sizes, signs apart

// The signs go to the codes of the vector, not to the sizes: with -x and x ^ -x made once for all rows one bcax gives x or -x.
// 16 values are two halves with a byte of signs each; their bytes are interleaved, so that those two bytes 8 times are the signs in
// order. The integer units take the places apart. One bfi, ld1r or address that counts up costs more here than it saves.
// x15 grid, x9 pairs of 16 negated codes and what turns them back, v30 signs, v31 the bit of each byte, v16-v19 to_words
// With TWO the codes of a second token are 512 bytes further, and its sums go to \also: the sizes and the signs are unpacked only once.
// x23 its scales, x24 its distance, x25 its results, x26 its first scale, v29 its result
.set TWO, 0
.macro SIGNED_SUM j, x, sum, first, also    // the sizes in v0 times the 16 codes at \x, signs j of v30
    dup     v2.8h, v30.h[\j]
    ldp     q3, q4, [x9, #(\x)]
    .if TWO
    ldp     q5, q6, [x9, #(\x + 512)]
    .endif
    cmtst   v2.16b, v2.16b, v31.16b
    .if \first
    movi    \sum\().2d, #0
    .if TWO
    movi    \also\().2d, #0
    .endif
    .endif
    .if TWO
    bcax    v5.16b, v5.16b, v6.16b, v2.16b
    .endif
    bcax    v2.16b, v3.16b, v4.16b, v2.16b
    sdot    \sum\().4s, v0.16b, v2.16b
    .if TWO
    sdot    \also\().4s, v0.16b, v5.16b
    .endif
.endm
.macro NEGATED from, at                     // 32 codes -> two pairs of their negatives and what turns those back
    ldp     q0, q2, [\from], #32
    ext     v1.16b, v0.16b, v0.16b, #8
    ext     v3.16b, v2.16b, v2.16b, #8
    zip1    v0.16b, v0.16b, v1.16b
    zip1    v2.16b, v2.16b, v3.16b
    neg     v1.16b, v0.16b
    neg     v3.16b, v2.16b
    eor     v0.16b, v0.16b, v1.16b
    eor     v2.16b, v2.16b, v3.16b
    stp     q1, q0, [x9, #\at]
    stp     q3, q2, [x9, #(\at + 32)]
.endm
.macro GRID_START grid, skip                // the frame, the constants and the codes. The grid is \skip bytes behind a symbol
    PROLOGUE
    SAVE_D8_D15
    .if TWO
    mov     x24, x8
    mov     x25, x9
    .endif
    ADDR    x13, to_words
    ADDR    x14, each_bit
    ldp     q16, q17, [x13]
    ldp     q18, q19, [x13, #32]
    ldp     q31, q20, [x14]
    ldp     q21, q23, [x14, #32]
    adrp    x15, \grid@GOTPAGE
    ldr     x15, [x15, \grid@GOTPAGEOFF]
    .if \skip
    add     x15, x15, #\skip
    .endif
    lsl     x8, x4, #(9 + TWO)
    sub     sp, sp, x8
    mov     x9, sp
    .if TWO
    add     x17, x2, x24
    add     x26, x3, x24
    mov     x12, x4
1:  mov     w13, #8
2:  NEGATED x2, 0
    NEGATED x17, 512
    add     x9, x9, #64
    subs    w13, w13, #1
    b.ne    2b
    add     x9, x9, #512
    .else
    lsl     x12, x4, #3
1:  NEGATED x2, 0
    add     x9, x9, #64
    .endif
    subs    x12, x12, #1
    b.ne    1b
    mov     x2, sp
.endm
.macro GRID_ROW
    ROW_START
    .if TWO
    mov     x23, x26
    movi    v29.2d, #0
    .endif
.endm
.macro GRID_NEXT bytes                      // the next block, then the next row
    add     x9, x9, #(512 << TWO)
    add     x8, x8, #\bytes
    subs    x12, x12, #1
    b.ne    2b
    .if TWO
    faddp   v29.4s, v29.4s, v29.4s
    faddp   s29, v29.2s
    str     s29, [x25], #4
    .endif
    ROW_END
    b.ne    1b
    lsl     x8, x4, #(9 + TWO)
    add     sp, sp, x8
    LOAD_D8_D15
    EPILOGUE
.endm
.macro EVEN_SIGNS                           // v30 has 7 signs in each byte, the 8th makes the number of minus signs even
    cnt     v0.16b, v30.16b
    sli     v30.16b, v0.16b, #7
.endm
.macro SEVENS                               // 4 x 7 bits at the bottom of each word of v30 -> bytes
    shl     v0.4s, v30.4s, #2
    bit     v30.16b, v0.16b, v20.16b
    shl     v0.8h, v30.8h, #1
    bit     v30.16b, v0.16b, v21.16b
    and     v30.16b, v30.16b, v23.16b
    EVEN_SIGNS
.endm
.macro SEVENS_CONST
    movi    v20.2d, #0xffff0000ffff0000
    movi    v21.2d, #0xff00ff00ff00ff00
    movi    v23.16b, #0x7f
.endm
.macro NIBBLE_SCALES at                     // 16 scales of 4 bits -> 2 s + 1, in the order of the values, to v22
    ldur    x16, [x8, #\at]
    movi    v22.16b, #1
    and     x17, x16, #0x0f0f0f0f0f0f0f0f
    lsr     x16, x16, #4
    fmov    d0, x17
    and     x16, x16, #0x0f0f0f0f0f0f0f0f
    fmov    d1, x16
    zip1    v0.16b, v0.16b, v1.16b
    sli     v22.16b, v0.16b, #1
.endm
.macro ADD_RESULT sum, bits, scales=x10, r=v28     // 4 sums of 32 products, their scales inside
    ldr     q2, [\scales], #16
    ldr     h3, [x8]
    .if \bits
    scvtf   \sum\().4s, \sum\().4s, #\bits
    .else
    scvtf   \sum\().4s, \sum\().4s
    .endif
    fcvt    s3, h3
    fmul    \sum\().4s, \sum\().4s, v2.4s
    fmla    \r\().4s, \sum\().4s, v3.s[0]
.endm
.macro ADD_16S t0, t1                       // 8 sums of 16 products, a scale for each in v22
    .if TWO                                 // added up in IQ2_128, or there would not be enough registers
    tbl     v0.16b, {v22.16b}, \t0\().16b
    tbl     v1.16b, {v22.16b}, \t1\().16b
    mul     v24.4s, v24.4s, v0.4s
    mul     v12.4s, v12.4s, v1.4s
    mul     v8.4s, v8.4s, v0.4s
    mul     v25.4s, v25.4s, v1.4s
    addp    v24.4s, v24.4s, v12.4s
    addp    v8.4s, v8.4s, v25.4s
    ADD_RESULT v24, 3
    ADD_RESULT v8, 3, x23, v29
    .exitm
    .endif
    SUM4    v24, v24, v25, v26, v27
    SUM4    v12, v12, v13, v14, v15
    tbl     v0.16b, {v22.16b}, \t0\().16b
    tbl     v1.16b, {v22.16b}, \t1\().16b
    mul     v24.4s, v24.4s, v0.4s
    mul     v12.4s, v12.4s, v1.4s
    addp    v24.4s, v24.4s, v12.4s
    ADD_RESULT v24, 3
.endm

// ---- IQ2: grids of 8 bytes, a place for 8 values
.macro ADD_SCALED bits                      // 4 sums of 32 products, their scales in v22
    SUM4    v24, v24, v25, v26, v27
    mul     v24.4s, v24.4s, v22.4s
    .if TWO
    SUM4    v8, v8, v9, v10, v11
    mul     v8.4s, v8.4s, v22.4s
    .endif
    ADD_RESULT v24, \bits
    .if TWO
    ADD_RESULT v8, \bits, x23, v29
    .endif
.endm
.macro IQ2_16 from, at, step, bits, j, x, sum, first=1, also=v8
    ubfx    x16, \from, #\at, #\bits
    ubfx    x17, \from, #(\at + \step), #\bits
    ldr     d0, [x15, x16, lsl #3]
    ldr     d1, [x15, x17, lsl #3]
    zip1    v0.16b, v0.16b, v1.16b
    SIGNED_SUM \j, \x, \sum, \first, \also
.endm
.macro IQ2_128 bits, x                      // 16 places, 16 bits each, in x13, x14, x19, x20
    .if TWO
    IQ2_16  x13, 0, 16, \bits, 0, \x, v24, 1, v8
    IQ2_16  x13, 32, 16, \bits, 1, \x + 32, v25, 1, v9
    IQ2_16  x14, 0, 16, \bits, 2, \x + 64, v26, 1, v10
    IQ2_16  x14, 32, 16, \bits, 3, \x + 96, v27, 1, v11
    SUM4    v24, v24, v25, v26, v27
    SUM4    v8, v8, v9, v10, v11
    IQ2_16  x19, 0, 16, \bits, 4, \x + 128, v12, 1, v25
    IQ2_16  x19, 32, 16, \bits, 5, \x + 160, v13, 1, v26
    IQ2_16  x20, 0, 16, \bits, 6, \x + 192, v14, 1, v27
    IQ2_16  x20, 32, 16, \bits, 7, \x + 224, v15, 1, v9
    SUM4    v12, v12, v13, v14, v15
    SUM4    v25, v25, v26, v27, v9
    .exitm
    .endif
    IQ2_16  x13, 0, 16, \bits, 0, \x, v24
    IQ2_16  x13, 32, 16, \bits, 1, \x + 32, v25
    IQ2_16  x14, 0, 16, \bits, 2, \x + 64, v26
    IQ2_16  x14, 32, 16, \bits, 3, \x + 96, v27
    IQ2_16  x19, 0, 16, \bits, 4, \x + 128, v12
    IQ2_16  x19, 32, 16, \bits, 5, \x + 160, v13
    IQ2_16  x20, 0, 16, \bits, 6, \x + 192, v14
    IQ2_16  x20, 32, 16, \bits, 7, \x + 224, v15
.endm

.macro IQ2S_128 low, sign, high, x          // the 2 higher bits of 16 places are in 4 bytes: next to the lower ones
    ldur    q5, [x8, #\low]
    ldur    q30, [x8, #\sign]
    ldur    s6, [x8, #\high]
    tbl     v6.16b, {v6.16b}, v20.16b
    ushl    v6.16b, v6.16b, v21.16b
    zip1    v7.16b, v5.16b, v6.16b
    zip2    v5.16b, v5.16b, v6.16b
    fmov    x13, d7
    umov    x14, v7.d[1]
    fmov    x19, d5
    umov    x20, v5.d[1]
    IQ2_128 10, \x
.endm
.macro IQ2_S_ROWS                           // {f16 d; u8 low[32], sign[32]; high[8], scale[8]}
    GRID_START _iq2_s_grid, 0
1:  GRID_ROW
2:  prfm    pldl1strm, [x8, #328]
    IQ2S_128 2, 34, 66, 0
    NIBBLE_SCALES 74
    ADD_16S v16, v17
    IQ2S_128 18, 50, 70, 256
    ADD_16S v18, v19
    GRID_NEXT 82
.endm
FUNC k_iq2_s_dot_rows_q8
    IQ2_S_ROWS
.set TWO, 1
FUNC k_iq2_s_dot2_rows
    IQ2_S_ROWS
.set TWO, 0

.macro IQ2XS_128 at, x
    ldur    q0, [x8, #\at]
    ldur    q1, [x8, #\at + 16]
    ldur    x13, [x8, #\at]
    ldur    x14, [x8, #\at + 8]
    uzp2    v30.16b, v0.16b, v1.16b
    ldur    x19, [x8, #\at + 16]
    ldur    x20, [x8, #\at + 24]
    ushr    v30.16b, v30.16b, #1
    EVEN_SIGNS
    IQ2_128 9, \x
.endm
.macro IQ2_XS_ROWS                          // {f16 d; u16 places[32]: 9 bits and 7 signs; scale[8]}
    GRID_START _iq2_xs_grid, 0
1:  GRID_ROW
2:  IQ2XS_128 2, 0
    NIBBLE_SCALES 66
    ADD_16S v16, v17
    IQ2XS_128 34, 256
    ADD_16S v18, v19
    GRID_NEXT 74
.endm
FUNC k_iq2_xs_dot_rows_q8
    IQ2_XS_ROWS
.set TWO, 1
FUNC k_iq2_xs_dot2_rows
    IQ2_XS_ROWS
.set TWO, 0

.macro IQ2XXS_128 at, x
    ldur    q0, [x8, #\at]
    ldur    q1, [x8, #\at + 16]
    ldur    w13, [x8, #\at]
    ldur    w14, [x8, #\at + 8]
    uzp2    v30.4s, v0.4s, v1.4s
    ldur    w19, [x8, #\at + 16]
    ldur    w20, [x8, #\at + 24]
    ushr    v22.4s, v30.4s, #27             // 2 s and a sign, which the 1 replaces
    orr     v22.4s, #1
    SEVENS
    IQ2_16  x13, 0, 8, 8, 0, \x, v24, 1, v8
    IQ2_16  x13, 16, 8, 8, 1, \x + 32, v24, 0, v8
    IQ2_16  x14, 0, 8, 8, 2, \x + 64, v25, 1, v9
    IQ2_16  x14, 16, 8, 8, 3, \x + 96, v25, 0, v9
    IQ2_16  x19, 0, 8, 8, 4, \x + 128, v26, 1, v10
    IQ2_16  x19, 16, 8, 8, 5, \x + 160, v26, 0, v10
    IQ2_16  x20, 0, 8, 8, 6, \x + 192, v27, 1, v11
    IQ2_16  x20, 16, 8, 8, 7, \x + 224, v27, 0, v11
    ADD_SCALED 3
.endm
.macro IQ2_XXS_ROWS                         // {f16 d; 8 x {u8 places[4]; 4 x 7 signs, 4 bits of scale}}
    GRID_START _iq2_xxs_grid, 0
    SEVENS_CONST
1:  GRID_ROW
2:  IQ2XXS_128 2, 0
    IQ2XXS_128 34, 256
    GRID_NEXT 66
.endm
FUNC k_iq2_xxs_dot_rows_q8
    IQ2_XXS_ROWS
.set TWO, 1
FUNC k_iq2_xxs_dot2_rows
    IQ2_XXS_ROWS
.set TWO, 0

// ---- IQ3: grids of 4 bytes, a place for 4 values. The layouts are in iq3.h
.macro IQ3_16 from, at, step, bits, j, x, sum, first, also
    ubfx    x16, \from, #\at, #\bits
    ubfx    x17, \from, #(\at + \step), #\bits
    ubfx    x21, \from, #(\at + 2 * \step), #\bits
    ubfx    x22, \from, #(\at + 3 * \step), #\bits
    ldr     s0, [x15, x16, lsl #2]
    ldr     s1, [x15, x17, lsl #2]
    ldr     s5, [x15, x21, lsl #2]
    ldr     s6, [x15, x22, lsl #2]
    zip1    v0.2s, v0.2s, v1.2s
    zip1    v5.2s, v5.2s, v6.2s
    zip1    v0.16b, v0.16b, v5.16b
    SIGNED_SUM \j, \x, \sum, \first, \also
.endm
.macro IQ3XXS_128 at, words, x
    ldur    q30, [x8, #\words]
    ldur    x13, [x8, #\at]
    ldur    x14, [x8, #\at + 8]
    ldur    x19, [x8, #\at + 16]
    ldur    x20, [x8, #\at + 24]
    ushr    v22.4s, v30.4s, #27
    orr     v22.4s, #1
    SEVENS
    IQ3_16  x13, 0, 8, 8, 0, \x, v24, 1, v8
    IQ3_16  x13, 32, 8, 8, 1, \x + 32, v24, 0, v8
    IQ3_16  x14, 0, 8, 8, 2, \x + 64, v25, 1, v9
    IQ3_16  x14, 32, 8, 8, 3, \x + 96, v25, 0, v9
    IQ3_16  x19, 0, 8, 8, 4, \x + 128, v26, 1, v10
    IQ3_16  x19, 32, 8, 8, 5, \x + 160, v26, 0, v10
    IQ3_16  x20, 0, 8, 8, 6, \x + 192, v27, 1, v11
    IQ3_16  x20, 32, 8, 8, 7, \x + 224, v27, 0, v11
    ADD_SCALED 2
.endm
.macro IQ3_XXS_ROWS
    GRID_START _iq3_grid, 0
    SEVENS_CONST
1:  GRID_ROW
2:  prfm    pldl1strm, [x8, #392]
    IQ3XXS_128 2, 66, 0
    IQ3XXS_128 34, 82, 256
    GRID_NEXT 98
.endm
FUNC k_iq3_xxs_dot_rows_q8
    IQ3_XXS_ROWS
.set TWO, 1
FUNC k_iq3_xxs_dot2_rows
    IQ3_XXS_ROWS
.set TWO, 0

.macro IQ3S_64 at, bits, j, x, s0, s1, a0, a1      // 16 places, their ninth bits: 2 bytes
    ldur    q5, [x8, #\at]
    ldur    h6, [x8, #\bits]
    tbl     v6.16b, {v6.16b}, v20.16b
    cmtst   v6.16b, v6.16b, v21.16b
    zip1    v7.16b, v5.16b, v6.16b
    zip2    v5.16b, v5.16b, v6.16b
    fmov    x13, d7
    umov    x14, v7.d[1]
    fmov    x19, d5
    umov    x20, v5.d[1]
    IQ3_16  x13, 0, 16, 9, \j, \x, \s0, 1, \a0
    IQ3_16  x14, 0, 16, 9, \j + 1, \x + 32, \s0, 0, \a0
    IQ3_16  x19, 0, 16, 9, \j + 2, \x + 64, \s1, 1, \a1
    IQ3_16  x20, 0, 16, 9, \j + 3, \x + 96, \s1, 0, \a1
.endm
.macro IQ3S_128 at, bits, sign, x, t
    ldur    q30, [x8, #\sign]
    IQ3S_64 \at, \bits, 0, \x, v24, v25, v8, v9
    IQ3S_64 \at + 16, \bits + 2, 4, \x + 128, v26, v27, v10, v11
    SUM4    v24, v24, v25, v26, v27
    tbl     v0.16b, {v22.16b}, \t\().16b
    mul     v24.4s, v24.4s, v0.4s
    .if TWO
    SUM4    v8, v8, v9, v10, v11
    mul     v8.4s, v8.4s, v0.4s
    .endif
    ADD_RESULT v24, 0
    .if TWO
    ADD_RESULT v8, 0, x23, v29
    .endif
.endm
.macro IQ3_S_ROWS
    GRID_START _iq3_grid, 1024
    ADDR    x13, ninth_bit
    ldp     q20, q21, [x13]
1:  GRID_ROW
2:  prfm    pldl1strm, [x8, #440]
    ldur    w16, [x8, #106]
    movi    v22.16b, #1
    and     w17, w16, #0x0f0f0f0f
    lsr     w16, w16, #4
    fmov    s0, w17
    and     w16, w16, #0x0f0f0f0f
    fmov    s1, w16
    zip1    v0.16b, v0.16b, v1.16b
    sli     v22.16b, v0.16b, #1
    IQ3S_128 2, 66, 74, 0, v16
    IQ3S_128 34, 70, 90, 256, v17
    GRID_NEXT 110
.endm
FUNC k_iq3_s_dot_rows_q8
    IQ3_S_ROWS
.set TWO, 1
FUNC k_iq3_s_dot2_rows
    IQ3_S_ROWS
.set TWO, 0

// ---------------------------------------------------------------- two tokens: a model that guesses its next token, see rows_few in engine.S
//   void k_NAME_dot2_rows(w, rb, hi, scales, nb, out, rows, sums, delta, out1), also for IQ2 and IQ3 above
// Each row is unpacked once and multiplied by both. The arrays of the second token are delta bytes after those of the first (in x8,
// its results go to x9). Every result is the same, to the last bit, as from the kernel for one token: the same steps on the same numbers.
.macro PAIR_START                           // x19 codes, x20 scales, x21 sums, x22 results, x23 distance: the second token
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x23, [sp, #32]
    mov     x23, x8
    mov     x22, x9
    SAVE_D8_D15
.endm
.macro PAIR_END
    LOAD_D8_D15
    ldp     x21, x22, [sp, #16]
    ldr     x23, [sp, #32]
    ldp     x19, x20, [sp], #48
    ret
.endm
.macro ROW_START2 r                         // v28 and \r the results
    ROW_START
    add     x19, x9, x23
    add     x20, x10, x23
    add     x21, x11, x23
    movi    \r\().2d, #0
.endm
.macro ROW_END2 r
    faddp   \r\().4s, \r\().4s, \r\().4s
    faddp   v0.2s, \r\().2s, \r\().2s
    str     s0, [x22], #4
    ROW_END
.endm
.macro CODES2 at
    ldp     q4, q5, [x19, #\at]
    ldp     q6, q7, [x19, #\at + 32]
    ldp     q16, q17, [x19, #\at + 64]
    ldp     q18, q19, [x19, #\at + 96]
.endm
.macro K_DOTS2 at, s0, s1                   // the 128 codes in v8-v11 and v0-v3
    CODES   \at
    DOTS    v8, v9, v0, v1, v10, v11, v2, v3, \s0
    CODES2  \at
    DOTS    v8, v9, v0, v1, v10, v11, v2, v3, \s1
.endm
.macro K_ADD scales, sums, s0, s1, r        // K_RESULT with the scales in v4, v5 and the minimums in v6, v7
    ldp     q0, q1, [\scales], #32
    ldp     q2, q3, [\sums], #32
    mul     \s0\().4s, \s0\().4s, v4.4s
    mul     \s1\().4s, \s1\().4s, v5.4s
    scvtf   \s0\().4s, \s0\().4s
    scvtf   \s1\().4s, \s1\().4s
    fmul    \s0\().4s, \s0\().4s, v0.4s
    fmul    v8.4s, v6.4s, v2.4s
    fmla    \s0\().4s, \s1\().4s, v1.4s
    fmla    v8.4s, v7.4s, v3.4s
    fmla    \r\().4s, \s0\().4s, v26.s[0]
    fmls    \r\().4s, v8.4s, v26.s[1]
.endm
.macro K_RESULT2
    tbl     v4.16b, {v24.16b}, v30.16b
    tbl     v5.16b, {v24.16b}, v29.16b
    tbl     v6.16b, {v25.16b}, v30.16b
    tbl     v7.16b, {v25.16b}, v29.16b
    ucvtf   v6.4s, v6.4s
    ucvtf   v7.4s, v7.4s
    K_ADD   x10, x11, v12, v13, v28
    K_ADD   x20, x21, v14, v15, v27
.endm
.macro PAIR_NEXT bytes, r
    add     x8, x8, #\bytes
    add     x9, x9, #256
    add     x19, x19, #256
    subs    x12, x12, #1
    b.ne    2b
    ROW_END2 \r
    b.ne    1b
    PAIR_END
.endm
FUNC k_q4_k_dot2_rows
    PAIR_START
    K_CONST
1:  ROW_START2 v27
2:  prfm    pldl1strm, [x8, #432]
    K_SCALES
    NIBBLES 16
    K_DOTS2 0, v12, v14
    NIBBLES 80
    K_DOTS2 128, v13, v15
    K_RESULT2
    PAIR_NEXT 144, v27

FUNC k_q5_k_dot2_rows
    PAIR_START
    K_CONST
1:  ROW_START2 v27
2:  prfm    pldl1strm, [x8, #528]
    K_SCALES
    ldp     q20, q21, [x8, #16]
    NIBBLES 48
    movi    v4.16b, #0xef
    FIFTH   v8, v9, shl, 4, v4
    FIFTH   v0, v1, shl, 3, v4
    FIFTH   v10, v11, shl, 2, v4
    FIFTH   v2, v3, shl, 1, v4
    K_DOTS2 0, v12, v14
    ldp     q20, q21, [x8, #16]
    NIBBLES 112
    movi    v4.16b, #0xef
    FIFTH   v8, v9, none, 0, v4
    FIFTH   v0, v1, ushr, 1, v4
    FIFTH   v10, v11, ushr, 2, v4
    FIFTH   v2, v3, ushr, 3, v4
    K_DOTS2 128, v13, v15
    K_RESULT2
    PAIR_NEXT 176, v27

.macro Q6_CODES l0, l1, h, d0, d1, d2, d3   // Q6_64 without the products: d3 is h
    eor     \h\().16b, \h\().16b, v21.16b
    shl     \d0\().16b, \l0\().16b, #2
    shl     \d1\().16b, \l1\().16b, #2
    ushr    v22.16b, \h\().16b, #2
    shl     \d2\().16b, \h\().16b, #2
    sli     \d0\().16b, \h\().16b, #6
    sli     \d1\().16b, v22.16b, #6
    and     \l0\().16b, \l0\().16b, v20.16b
    and     \l1\().16b, \l1\().16b, v20.16b
    sri     \d2\().16b, \l0\().16b, #2
    sri     \h\().16b, \l1\().16b, #2
.endm
.macro Q6_DOTS s0, s1
    ZERO4   v20, v21, v22, v23
    ZERO4   v24, v25, v26, v27
    sdot    v20.4s, v8.16b, v4.16b
    sdot    v21.4s, v11.16b, v5.16b
    sdot    v22.4s, v9.16b, v6.16b
    sdot    v23.4s, v12.16b, v7.16b
    sdot    v24.4s, v10.16b, v16.16b
    sdot    v25.4s, v13.16b, v17.16b
    sdot    v26.4s, v14.16b, v18.16b
    sdot    v27.4s, v15.16b, v19.16b
    SUM4    \s0, v20, v21, v22, v23
    SUM4    \s1, v24, v25, v26, v27
.endm
.macro Q6_ADD scales, s0, s1, r             // v4, v5: the scales; s2: d
    ldr     q3, [\scales], #16
    mul     \s0\().4s, \s0\().4s, v4.4s
    mul     \s1\().4s, \s1\().4s, v5.4s
    addp    \s0\().4s, \s0\().4s, \s1\().4s
    scvtf   \s0\().4s, \s0\().4s, #2
    fmul    \s0\().4s, \s0\().4s, v3.4s
    fmla    \r\().4s, \s0\().4s, v2.s[0]
.endm
.macro Q6_HALF2 low, high, at, widen
    ldp     q0, q1, [x8, #\low]
    ldp     q2, q3, [x8, #\low + 32]
    ldp     q14, q15, [x8, #\high]
    movi    v21.16b, #0xaa
    movi    v20.16b, #0xf0
    Q6_CODES v0, v2, v14, v8, v9, v10, v14
    Q6_CODES v1, v3, v15, v11, v12, v13, v15
    CODES   \at
    Q6_DOTS v0, v1
    CODES2  \at
    Q6_DOTS v31, v3
    \widen
    ldr     h2, [x8, #208]
    sshll   v4.4s, v5.4h, #0
    sshll2  v5.4s, v5.8h, #0
    fcvt    s2, h2
    mov     v6.16b, v3.16b
    Q6_ADD  x10, v0, v1, v28
    Q6_ADD  x20, v31, v6, v30
.endm
FUNC k_q6_k_dot2_rows
    PAIR_START
1:  ROW_START2 v30
2:  prfm    pldl1strm, [x8, #632]
    ldr     q29, [x8, #192]
    Q6_HALF2 0, 128, 0, "sshll v5.8h, v29.8b, #0"
    Q6_HALF2 64, 160, 128, "sshll2 v5.8h, v29.16b, #0"
    PAIR_NEXT 210, v30
