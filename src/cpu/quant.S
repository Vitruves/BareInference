// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Compact weight formats derived from the Q8_0 file at load time, and their decode kernels.
// Generation reads every weight once per token, so its speed is memory bandwidth / bytes read.
//
// W4, 4 bits: groups of 8 rows; per 32 columns, 8 fp16 scales then 8 x 16 bytes. Each 16 bytes
//   hold 4 columns: byte 4r+c has row r in the low nibble and row r+4 in the high one, both
//   signed, so each half feeds sdot directly and no horizontal sum is ever needed.
// W2, 2 bits: groups of 16 rows; 16 float scales, then 16 bytes per 4 columns: byte 4r+c holds
//   rows r, r+4, r+8, r+12 in bits 0-1, 2-3, 4-5, 6-7. Only used to shortlist output tokens.
#include "asm.h"
.text

// ---------------------------------------------------------------- W4

// k_w4_dot8 (+12% 1c / +1.4% 4t via 4-acc dual-chain SDOT) and k_w4_pack (+33%) are in src/cpu/simd.c.

// ---------------------------------------------------------------- W2 output screen

// k_w2_dot16 (+44% 1c via 8-acc dual-chain SDOT) is in src/cpu/simd.c.

// float k_quant_flat(src, n, codes): one scale for the whole vector; returns 1.5 x sum(codes), and in s1 the codes per unit
FUNC k_quant_flat
    movi    v0.4s, #0
    mov     x3, x0
    mov     x4, x1
1:  ldp     q1, q2, [x3], #32
    fabs    v1.4s, v1.4s
    fabs    v2.4s, v2.4s
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v0.4s, v0.4s, v2.4s
    subs    x4, x4, #8
    b.ne    1b
    fmaxv   s0, v0.4s
    movz    w9, #0x42fe, lsl #16            // 127.0
    fmov    s1, w9
    fdiv    s7, s1, s0
    movi    v6.4s, #0
2:  ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    fmul    v0.4s, v0.4s, v7.s[0]
    fmul    v1.4s, v1.4s, v7.s[0]
    fmul    v2.4s, v2.4s, v7.s[0]
    fmul    v3.4s, v3.4s, v7.s[0]
    fcvtns  v0.4s, v0.4s
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    add     v4.4s, v0.4s, v1.4s
    add     v5.4s, v2.4s, v3.4s
    add     v6.4s, v6.4s, v4.4s
    add     v6.4s, v6.4s, v5.4s
    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v0.8b, v0.8h
    sqxtn2  v0.16b, v2.8h
    str     q0, [x2], #16
    subs    x1, x1, #16
    b.ne    2b
    addv    s6, v6.4s
    scvtf   s0, s6
    fmov    s1, #1.5
    fmul    s0, s0, s1
    fmov    s1, s7
    ret

// k_w2_pack is implemented in C NEON SIMD in src/cpu/simd.c (+96% via exact int8 thresholds + zero-RMW register packing).

// ---------------------------------------------------------------- shortlist helpers

// void screen_prepare(engine *e, const float *x, float scale): the state x in the columns that the screen puts back, and the margin:
// SCREEN_SIGMAS standard errors, the square root of sum x^2 loss. See screen.c.
FUNC screen_prepare
    ldr     x9, [x0, #E_FIX]
    fmov    s7, s0
    str     s7, [x9, #FIX_SCALE]
    add     x10, x9, #FIX_AT
    add     x11, x9, #FIX_Y
    mov     w12, #SCREEN_COLS
1:  ldrsw   x13, [x10], #4
    ldr     s0, [x1, x13, lsl #2]
    fcvt    h0, s0
    str     h0, [x11], #2
    subs    w12, w12, #1
    b.ne    1b
    ldr     x10, [x9, #FIX_LOSS]
    ldr     x11, [x0, #E_N_EMBD]
    movi    v0.4s, #0
    movi    v1.4s, #0
2:  ldp     q2, q3, [x1], #32
    ldp     q4, q5, [x10], #32
    fmul    v2.4s, v2.4s, v2.4s
    fmul    v3.4s, v3.4s, v3.4s
    fmla    v0.4s, v2.4s, v4.4s
    fmla    v1.4s, v3.4s, v5.4s
    subs    x11, x11, #8
    b.ne    2b
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fsqrt   s0, s0
    fmov    s1, #SCREEN_SIGMAS
    fmul    s0, s0, s1
    fmul    s0, s0, s7
    str     s0, [x9, #FIX_MARGIN]
    ret

// void k_screen_fix(float *scores, const __fp16 *cols, const __fp16 *y, float scale): 64 scores += scale cols . y
FUNC k_screen_fix
    fmov    s26, s0
    ldr     q0, [x2]
    ldr     q1, [x2, #16]
    .irp    r, 16, 17, 18, 19, 20, 21, 22, 23
    movi    v\r\().8h, #0
    .endr
    .irp    y, v0, v1
    .irp    l, 0, 1, 2, 3, 4, 5, 6, 7
    ldp     q2, q3, [x1], #32
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    ldp     q24, q25, [x1], #32
    fmla    v16.8h, v2.8h, \y\().h[\l]
    fmla    v17.8h, v3.8h, \y\().h[\l]
    fmla    v18.8h, v4.8h, \y\().h[\l]
    fmla    v19.8h, v5.8h, \y\().h[\l]
    fmla    v20.8h, v6.8h, \y\().h[\l]
    fmla    v21.8h, v7.8h, \y\().h[\l]
    fmla    v22.8h, v24.8h, \y\().h[\l]
    fmla    v23.8h, v25.8h, \y\().h[\l]
    .endr
    .endr
    .irp    r, v16, v17, v18, v19, v20, v21, v22, v23
    ldp     q2, q3, [x0]
    fcvtl   v4.4s, \r\().4h
    fcvtl2  v5.4s, \r\().8h
    fmla    v2.4s, v4.4s, v26.s[0]
    fmla    v3.4s, v5.4s, v26.s[0]
    stp     q2, q3, [x0], #32
    .endr
    ret

FUNC k_max64
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    ldp     q16, q17, [x0, #128]
    ldp     q18, q19, [x0, #160]
    ldp     q20, q21, [x0, #192]
    ldp     q22, q23, [x0, #224]
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v4.4s, v4.4s, v5.4s
    fmax    v6.4s, v6.4s, v7.4s
    fmax    v16.4s, v16.4s, v17.4s
    fmax    v18.4s, v18.4s, v19.4s
    fmax    v20.4s, v20.4s, v21.4s
    fmax    v22.4s, v22.4s, v23.4s
    fmax    v0.4s, v0.4s, v2.4s
    fmax    v4.4s, v4.4s, v6.4s
    fmax    v16.4s, v16.4s, v18.4s
    fmax    v20.4s, v20.4s, v22.4s
    fmax    v0.4s, v0.4s, v4.4s
    fmax    v16.4s, v16.4s, v20.4s
    fmax    v0.4s, v0.4s, v16.4s
    fmaxv   s0, v0.4s
    ret

// float k_threshold(x, n, k): a value that at least k of the n floats reach, close to the k-th
// largest: bisection between the extremes, counting with NEON. If k >= n or n < 4, the minimum.
FUNC k_threshold
    cbz     x1, 6f
    lsr     x3, x1, #2                      // whole vectors; the tail is ignored (fewer candidates
    cmp     x2, x1                          // counted only makes the threshold lower, never higher)
    b.hs    4f
    cbz     x3, 4f
    ld1r    {v0.4s}, [x0]
    .irp    r, v1.16b, v16.16b, v17.16b, v22.16b, v23.16b, v24.16b, v25.16b
    mov     \r, v0.16b
    .endr
    mov     x4, x0
    subs    x5, x3, #4                      // 4 vectors at a time, here and in the passes below, then one
    b.lo    11f
1:  ldp     q18, q19, [x4], #32
    ldp     q20, q21, [x4], #32
    fmax    v0.4s, v0.4s, v18.4s
    fmin    v1.4s, v1.4s, v18.4s
    fmax    v16.4s, v16.4s, v19.4s
    fmin    v23.4s, v23.4s, v19.4s
    fmax    v17.4s, v17.4s, v20.4s
    fmin    v24.4s, v24.4s, v20.4s
    fmax    v22.4s, v22.4s, v21.4s
    fmin    v25.4s, v25.4s, v21.4s
    subs    x5, x5, #4
    b.hs    1b
11: adds    x5, x5, #4
    b.eq    13f
12: ldr     q18, [x4], #16
    fmax    v0.4s, v0.4s, v18.4s
    fmin    v1.4s, v1.4s, v18.4s
    subs    x5, x5, #1
    b.ne    12b
13: fmax    v0.4s, v0.4s, v16.4s
    fmax    v17.4s, v17.4s, v22.4s
    fmin    v1.4s, v1.4s, v23.4s
    fmin    v24.4s, v24.4s, v25.4s
    fmax    v0.4s, v0.4s, v17.4s
    fmin    v1.4s, v1.4s, v24.4s
    fmaxv   s0, v0.4s                       // high: may be reached by fewer than k
    fminv   s1, v1.4s                       // low: reached by all
    fmov    s7, #0.5
    mov     w6, #16
2:  fadd    s3, s0, s1
    fmul    s3, s3, s7
    dup     v4.4s, v3.s[0]
    .irp    r, v5.4s, v6.4s, v16.4s, v17.4s
    movi    \r, #0
    .endr
    mov     x4, x0
    subs    x5, x3, #4
    b.lo    31f
3:  ldp     q18, q19, [x4], #32
    ldp     q20, q21, [x4], #32
    fcmge   v18.4s, v18.4s, v4.4s
    fcmge   v19.4s, v19.4s, v4.4s
    fcmge   v20.4s, v20.4s, v4.4s
    fcmge   v21.4s, v21.4s, v4.4s
    sub     v5.4s, v5.4s, v18.4s
    sub     v6.4s, v6.4s, v19.4s
    sub     v16.4s, v16.4s, v20.4s
    sub     v17.4s, v17.4s, v21.4s
    subs    x5, x5, #4
    b.hs    3b
31: adds    x5, x5, #4
    b.eq    33f
32: ldr     q18, [x4], #16
    fcmge   v18.4s, v18.4s, v4.4s
    sub     v5.4s, v5.4s, v18.4s
    subs    x5, x5, #1
    b.ne    32b
33: add     v5.4s, v5.4s, v6.4s
    add     v16.4s, v16.4s, v17.4s
    add     v5.4s, v5.4s, v16.4s
    addv    s5, v5.4s
    fmov    w7, s5
    cmp     x7, x2
    fcsel   s1, s3, s1, hs
    fcsel   s0, s0, s3, hs
    subs    w6, w6, #1
    b.ne    2b
    fmov    s0, s1
    ret
4:  ldr     s0, [x0]                        // k >= n or n < 4: exact min over all n floats
    mov     x4, x0
    mov     x5, x1
5:  ldr     s1, [x4], #4
    fmin    s0, s0, s1
    subs    x5, x5, #1
    b.ne    5b
    ret
6:  movz    w9, #0xff80, lsl #16
    fmov    s0, w9
    ret

// ---------------------------------------------------------------- Q4_0 matrix products, weights in the file's layout

// Nibbles of \lo -> two registers of 16 x (q - 8): first 16 values in \lo, next 16 in \hi
.macro NIBBLES lo, hi
    eor     \lo\().16b, \lo\().16b, v30.16b
    and     \hi\().16b, \lo\().16b, v31.16b
    shl     \lo\().16b, \lo\().16b, #4
.endm

// k_q4_dot_4x1(w, rb, hi, scales, nb, out, lo): 4 rows x 1 vector, any nb >= 1. The halves of the activations are
// those of k_dot_4x1; the weights are 16 times their codes, hence 4 more fraction bits.
.macro Q4_HALF p                            // v24-v27 += 4 blocks x the codes at p
    ldp     q1, q2, [\p], #32
    ldp     q3, q5, [\p], #32
    sdot    v24.4s, v16.16b, v1.16b
    sdot    v25.4s, v18.16b, v3.16b
    ldp     q1, q3, [\p], #32
    ldp     q6, q7, [\p], #32
    sdot    v24.4s, v17.16b, v2.16b
    sdot    v25.4s, v19.16b, v5.16b
    sdot    v26.4s, v20.16b, v1.16b
    sdot    v27.4s, v22.16b, v6.16b
    sdot    v26.4s, v21.16b, v3.16b
    sdot    v27.4s, v23.16b, v7.16b
.endm
FUNC k_q4_dot_4x1
    movi    v30.16b, #0x88
    movi    v31.16b, #0xf0
    mov     x11, x6
    mov     w6, #4
1:  mov     x7, x2
    mov     x10, x11
    mov     x8, x3
    mov     x9, x4
    movi    v0.4s, #0
    cmp     x9, #4
    b.lo    3f
2:  prfm    pldl1strm, [x0, #512]
    ldr     h4, [x0]                        // 4 blocks of 18 bytes
    ldr     h5, [x0, #18]
    ldr     h6, [x0, #36]
    ldr     h7, [x0, #54]
    ldur    q16, [x0, #2]
    ldur    q18, [x0, #20]
    ldur    q20, [x0, #38]
    ldur    q22, [x0, #56]
    add     x0, x0, #72
    zip1    v4.4h, v4.4h, v5.4h
    zip1    v6.4h, v6.4h, v7.4h
    zip1    v4.2s, v4.2s, v6.2s
    fcvtl   v4.4s, v4.4h
    ldr     q5, [x8], #16
    fmul    v4.4s, v4.4s, v5.4s
    NIBBLES v16, v17
    NIBBLES v18, v19
    NIBBLES v20, v21
    NIBBLES v22, v23
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    Q4_HALF x7
    .irp    r, 24, 25, 26, 27
    shl     v\r\().4s, v\r\().4s, #7
    .endr
    Q4_HALF x10
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s, #(4 + 7)
    fmla    v0.4s, v24.4s, v4.4s
    sub     x9, x9, #4
    cmp     x9, #4
    b.hs    2b
3:  faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x9, 5f
4:  ldr     h4, [x0], #2
    ldr     q16, [x0], #16
    fcvt    s4, h4
    ldr     s5, [x8], #4
    fmul    s4, s4, s5
    NIBBLES v16, v17
    movi    v24.4s, #0
    ldp     q1, q2, [x7], #32
    sdot    v24.4s, v16.16b, v1.16b
    sdot    v24.4s, v17.16b, v2.16b
    shl     v24.4s, v24.4s, #7
    ldp     q1, q2, [x10], #32
    sdot    v24.4s, v16.16b, v1.16b
    sdot    v24.4s, v17.16b, v2.16b
    addv    s24, v24.4s
    scvtf   s24, s24, #(4 + 7)
    fmadd   s0, s24, s4, s0
    subs    x9, x9, #1
    b.ne    4b
5:  str     s0, [x5], #4
    subs    w6, w6, #1
    b.ne    1b
    ret

// k_q4_dot_4x1_q8(w, rb, hi, scales, nb, out): 4 rows x 1 vector, 1-pass 8-bit sdot (matching Q4_0 x Q8_0).
// Load activation scales once. Dense rows do not need a SIMD-to-scalar
// reduction and branch on every four blocks.
FUNC k_q4_dot_4x1_q8
    movi    v30.16b, #0x88
    movi    v31.16b, #0xf0
    mov     x11, x0
    mov     w6, #4
1:  mov     x0, x11
    add     x11, x11, x1
    mov     x7, x2
    mov     x8, x3
    mov     x9, x4
    movi    v0.4s, #0
    cmp     x9, #4
    b.lo    3f
2:  ldr     q29, [x8], #16                   // act scales[0..3]
    prfm    pldl1strm, [x0, #512]
    ldr     h4, [x0]                        // 4 blocks of 18 bytes
    ldr     h5, [x0, #18]
    ldr     h6, [x0, #36]
    ldr     h7, [x0, #54]
    ldur    q16, [x0, #2]
    ldur    q18, [x0, #20]
    ldur    q20, [x0, #38]
    ldur    q22, [x0, #56]
    add     x0, x0, #72
    zip1    v4.4h, v4.4h, v5.4h
    zip1    v6.4h, v6.4h, v7.4h
    zip1    v4.2s, v4.2s, v6.2s
    fcvtl   v4.4s, v4.4h
    fmul    v4.4s, v4.4s, v29.4s
    NIBBLES v16, v17
    NIBBLES v18, v19
    NIBBLES v20, v21
    NIBBLES v22, v23
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    Q4_HALF x7
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s, #4
    fmla    v0.4s, v24.4s, v4.4s
    sub     x9, x9, #4
    cmp     x9, #4
    b.hs    2b
3:  faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x9, 5f
4:  ldr     h4, [x0], #2
    ldr     q16, [x0], #16
    fcvt    s4, h4
    ldr     s5, [x8], #4
    fmul    s4, s4, s5
    NIBBLES v16, v17
    movi    v24.4s, #0
    ldp     q1, q2, [x7], #32
    sdot    v24.4s, v16.16b, v1.16b
    sdot    v24.4s, v17.16b, v2.16b
    addv    s24, v24.4s
    scvtf   s24, s24, #4
    fmadd   s0, s24, s4, s0
    subs    x9, x9, #1
    b.ne    4b
5:  str     s0, [x5], #4
    subs    w6, w6, #1
    b.ne    1b
    ret

.macro NIBBLES14 lo, hi                     // same as NIBBLES using hoisted v14=0x88, v15=0xf0
    eor     \lo\().16b, \lo\().16b, v14.16b
    and     \hi\().16b, \lo\().16b, v15.16b
    shl     \lo\().16b, \lo\().16b, #4
.endm
.macro Q4_MMLA4 acc, a, b, c, d
    smmla   \acc\().4s, v8.16b, \a\().16b
    smmla   \acc\().4s, v9.16b, \b\().16b
    smmla   \acc\().4s, v10.16b, \c\().16b
    smmla   \acc\().4s, v11.16b, \d\().16b
.endm
.macro Q4_MMLA16 offset                     // the same for 8 tokens, whose codes are at x2 + offset
    ldp     q16, q17, [x2, #(\offset)]
    ldp     q18, q19, [x2, #(\offset + 32)]
    ldp     q20, q21, [x2, #(\offset + 64)]
    ldp     q22, q23, [x2, #(\offset + 96)]
    ldp     q24, q25, [x2, #(\offset + 128)]
    ldp     q26, q27, [x2, #(\offset + 160)]
    ldp     q28, q29, [x2, #(\offset + 192)]
    ldp     q30, q31, [x2, #(\offset + 224)]
    Q4_MMLA4 v4, v16, v17, v18, v19
    Q4_MMLA4 v5, v20, v21, v22, v23
    Q4_MMLA4 v6, v24, v25, v26, v27
    Q4_MMLA4 v7, v28, v29, v30, v31
.endm
.macro Q4_STORE acc
    uzp1    v16.4s, \acc\().4s, \acc\().4s
    uzp2    v17.4s, \acc\().4s, \acc\().4s
    str     d16, [x4]
    str     d17, [x4, x5]
    add     x4, x4, x5, lsl #1
.endm

// k_q4_mm_2x8(w, rb, pack, nb, out, stride): k_mm_2x8 for Q4_0 rows (exact 15-bit)
FUNC k_q4_mm_2x8
    SAVE_D8_D15
    add     x1, x0, x1
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v14.16b, #0x88
    movi    v15.16b, #0xf0
1:  ldr     h12, [x0], #2
    ldr     h13, [x1], #2
    ldr     q16, [x0], #16
    ldr     q18, [x1], #16
    zip1    v12.4h, v12.4h, v13.4h
    zip1    v12.4h, v12.4h, v12.4h
    fcvtl   v12.4s, v12.4h                  // [d0 d0 d1 d1]
    NIBBLES14 v16, v17
    NIBBLES14 v18, v19
    zip1    v8.2d, v16.2d, v18.2d
    zip2    v9.2d, v16.2d, v18.2d
    zip1    v10.2d, v17.2d, v19.2d
    zip2    v11.2d, v17.2d, v19.2d
    .irp    r, 4, 5, 6, 7
    movi    v\r\().4s, #0
    .endr
    Q4_MMLA16 0
    .irp    r, 4, 5, 6, 7
    shl     v\r\().4s, v\r\().4s, #7
    .endr
    Q4_MMLA16 PACK_LO
    .irp    r, 4, 5, 6, 7
    scvtf   v\r\().4s, v\r\().4s, #(4 + 7)
    fmul    v\r\().4s, v\r\().4s, v12.4s
    .endr
    ldp     q16, q17, [x2, #256]
    ldp     q18, q19, [x2, #288]
    add     x2, x2, #PACK_BLOCK
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v17.4s
    fmla    v2.4s, v6.4s, v18.4s
    fmla    v3.4s, v7.4s, v19.4s
    subs    x3, x3, #1
    b.ne    1b
    Q4_STORE v0
    Q4_STORE v1
    Q4_STORE v2
    Q4_STORE v3
    LOAD_D8_D15
    ret

// k_q4_mm_2x8_q8(w, rb, pack, nb, out, stride): 1-pass 8-bit smmla (2 rows x 8 tokens)
FUNC k_q4_mm_2x8_q8
    SAVE_D8_D15
    add     x1, x0, x1
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v14.16b, #0x88
    movi    v15.16b, #0xf0
1:  ldr     h12, [x0], #2
    ldr     h13, [x1], #2
    ldr     q16, [x0], #16
    ldr     q18, [x1], #16
    zip1    v12.4h, v12.4h, v13.4h
    zip1    v12.4h, v12.4h, v12.4h
    fcvtl   v12.4s, v12.4h                  // [d0 d0 d1 d1]
    NIBBLES14 v16, v17
    NIBBLES14 v18, v19
    zip1    v8.2d, v16.2d, v18.2d
    zip2    v9.2d, v16.2d, v18.2d
    zip1    v10.2d, v17.2d, v19.2d
    zip2    v11.2d, v17.2d, v19.2d
    .irp    r, 4, 5, 6, 7
    movi    v\r\().4s, #0
    .endr
    Q4_MMLA16 0
    .irp    r, 4, 5, 6, 7
    scvtf   v\r\().4s, v\r\().4s, #4
    fmul    v\r\().4s, v\r\().4s, v12.4s
    .endr
    ldp     q16, q17, [x2, #256]
    ldp     q18, q19, [x2, #288]
    add     x2, x2, #PACK_BLOCK
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v17.4s
    fmla    v2.4s, v6.4s, v18.4s
    fmla    v3.4s, v7.4s, v19.4s
    subs    x3, x3, #1
    b.ne    1b
    Q4_STORE v0
    Q4_STORE v1
    Q4_STORE v2
    Q4_STORE v3
    LOAD_D8_D15
    ret

// k_q4_mm_4x8_q8(w, rb, pack, nb, out, stride): 4 weight rows x 8 tokens, 1-pass 8-bit smmla.
// Loads each token pair's activations once for both row pairs (halving L1 traffic vs 2x8).
.macro Q4_4X8_PAIR off, accA, accB, actSc
    ldp     q16, q17, [x2, #(\off)]
    ldp     q18, q19, [x2, #(\off + 32)]
    movi    v24.4s, #0
    movi    v25.4s, #0
    smmla   v24.4s, v8.16b,  v16.16b
    smmla   v25.4s, v20.16b, v16.16b
    smmla   v24.4s, v9.16b,  v17.16b
    smmla   v25.4s, v21.16b, v17.16b
    smmla   v24.4s, v10.16b, v18.16b
    smmla   v25.4s, v22.16b, v18.16b
    smmla   v24.4s, v11.16b, v19.16b
    smmla   v25.4s, v23.16b, v19.16b
    scvtf   v24.4s, v24.4s, #4
    scvtf   v25.4s, v25.4s, #4
    fmul    v24.4s, v24.4s, v12.4s
    fmul    v25.4s, v25.4s, v13.4s
    fmla    \accA\().4s, v24.4s, \actSc\().4s
    fmla    \accB\().4s, v25.4s, \actSc\().4s
.endm
.macro Q4_4X8_STORE accA, accB
    uzp1    v16.4s, \accA\().4s, \accA\().4s
    uzp2    v17.4s, \accA\().4s, \accA\().4s
    uzp1    v18.4s, \accB\().4s, \accB\().4s
    uzp2    v19.4s, \accB\().4s, \accB\().4s
    zip1    v16.2d, v16.2d, v18.2d
    zip1    v17.2d, v17.2d, v19.2d
    str     q16, [x4]
    str     q17, [x4, x5]
    add     x4, x4, x5, lsl #1
.endm
FUNC k_q4_mm_4x8_q8
    SAVE_D8_D15
    add     x6, x0, x1
    add     x7, x6, x1
    add     x8, x7, x1
    .irp    r, 0, 1, 2, 3, 4, 5, 6, 7
    movi    v\r\().4s, #0
    .endr
    movi    v14.16b, #0x88
    movi    v15.16b, #0xf0
1:  ldr     h12, [x0], #2
    ldr     h13, [x6], #2
    ldr     q16, [x0], #16
    ldr     q18, [x6], #16
    zip1    v12.4h, v12.4h, v13.4h
    zip1    v12.4h, v12.4h, v12.4h
    fcvtl   v12.4s, v12.4h                  // [d0 d0 d1 d1]
    NIBBLES14 v16, v17
    NIBBLES14 v18, v19
    zip1    v8.2d,  v16.2d, v18.2d
    zip2    v9.2d,  v16.2d, v18.2d
    zip1    v10.2d, v17.2d, v19.2d
    zip2    v11.2d, v17.2d, v19.2d
    ldr     h13, [x7], #2
    ldr     h24, [x8], #2
    ldr     q16, [x7], #16
    ldr     q18, [x8], #16
    zip1    v13.4h, v13.4h, v24.4h
    zip1    v13.4h, v13.4h, v13.4h
    fcvtl   v13.4s, v13.4h                  // [d2 d2 d3 d3]
    NIBBLES14 v16, v17
    NIBBLES14 v18, v19
    zip1    v20.2d, v16.2d, v18.2d
    zip2    v21.2d, v16.2d, v18.2d
    zip1    v22.2d, v17.2d, v19.2d
    zip2    v23.2d, v17.2d, v19.2d
    ldp     q26, q27, [x2, #256]
    ldp     q28, q29, [x2, #288]
    Q4_4X8_PAIR   0, v0, v4, v26
    Q4_4X8_PAIR  64, v1, v5, v27
    Q4_4X8_PAIR 128, v2, v6, v28
    Q4_4X8_PAIR 192, v3, v7, v29
    add     x2, x2, #PACK_BLOCK
    subs    x3, x3, #1
    b.ne    1b
    Q4_4X8_STORE v0, v4
    Q4_4X8_STORE v1, v5
    Q4_4X8_STORE v2, v6
    Q4_4X8_STORE v3, v7
    LOAD_D8_D15
    ret

// ---------------------------------------------------------------- Q4_1 native NEON sdot / smmla
// Block layout (20 bytes, 32 values): { f16 d, f16 m, u8 qs[16] }, w = d * q + m (q in 0..15).
// Dot with 8-bit activation hi * s: (d * s) * sum(q * hi) + (m * s) * sum(hi).

// The kernels of one vector for weights d q + m need, next to the products, m times the sum of the activations. It is the
// same for the four rows: at x10, for \n groups of 4 blocks of the codes x2 and scales x3, scale x sum of 32 codes.
// Changes \n, x7, x8, x10, v1-v7, v16, v20-v23, v29.
.macro ACT_SUMS n
    movi    v29.16b, #1
    mov     x7, x2
    mov     x8, x3
Lsums\@:
    ldp     q1, q2, [x7], #32
    ldp     q3, q4, [x7], #32
    ldp     q5, q6, [x7], #32
    ldp     q7, q16, [x7], #32
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    sdot    v20.4s, v1.16b, v29.16b
    sdot    v21.4s, v3.16b, v29.16b
    sdot    v22.4s, v5.16b, v29.16b
    sdot    v23.4s, v7.16b, v29.16b
    sdot    v20.4s, v2.16b, v29.16b
    sdot    v21.4s, v4.16b, v29.16b
    sdot    v22.4s, v6.16b, v29.16b
    sdot    v23.4s, v16.16b, v29.16b
    ldr     q1, [x8], #16
    addp    v20.4s, v20.4s, v21.4s
    addp    v22.4s, v22.4s, v23.4s
    addp    v20.4s, v20.4s, v22.4s
    scvtf   v20.4s, v20.4s
    fmul    v20.4s, v20.4s, v1.4s
    str     q20, [x10], #16
    subs    \n, \n, #1
    b.ne    Lsums\@
.endm

// k_q4_1_dot_4x1_q8_pre(w, rb, hi, scales, nb, out, act_sum): 4 rows x 1 vector using precomputed act_sum!
FUNC k_q4_1_dot_4x1_q8_pre
    mov     x13, x6                         // precomputed act_sum
    mov     x12, #0                         // no stack frame to pop
    b       q4_1_dot_body

// k_q4_1_dot_4x1_q8(w, rb, hi, scales, nb, out): 4 rows x 1 vector, contiguous streaming + prfm
FUNC k_q4_1_dot_4x1_q8
    add     x12, x4, #3
    and     x12, x12, #~3
    lsl     x12, x12, #2                    // a float per block, whole vectors
    sub     sp, sp, x12
    mov     x10, sp
    mov     x13, sp
    lsr     x9, x4, #2
    cbz     x9, 7f
    ACT_SUMS x9
7:  ands    x9, x4, #3                      // the last blocks one by one
    b.eq    q4_1_dot_body
    movi    v29.16b, #1
    sub     x7, x4, x9
    add     x8, x3, x7, lsl #2
    add     x7, x2, x7, lsl #5
8:  ldp     q1, q2, [x7], #32
    movi    v20.4s, #0
    sdot    v20.4s, v1.16b, v29.16b
    sdot    v20.4s, v2.16b, v29.16b
    ldr     s1, [x8], #4
    addv    s20, v20.4s
    scvtf   s20, s20
    fmul    s20, s20, s1
    str     s20, [x10], #4
    subs    x9, x9, #1
    b.ne    8b
q4_1_dot_body:
    movi    v30.16b, #15                    // low-nibble mask
    mov     x11, x0
    mov     w6, #4
1:  mov     x0, x11
    add     x11, x11, x1
    mov     x7, x2
    mov     x8, x3
    mov     x9, x4
    mov     x10, x13
    movi    v0.4s, #0
    cmp     x9, #4
    b.lo    3f
2:  prfm    pldl1strm, [x0, #512]
    ldr     s4, [x0]                        // [d0, m0]
    ldr     s5, [x0, #20]                   // [d1, m1]
    ldr     s6, [x0, #40]                   // [d2, m2]
    ldr     s7, [x0, #60]                   // [d3, m3]
    ldur    q16, [x0, #4]
    ldur    q18, [x0, #24]
    ldur    q20, [x0, #44]
    ldur    q22, [x0, #64]
    add     x0, x0, #80
    zip1    v4.2s, v4.2s, v5.2s             // [d0, m0, d1, m1]
    zip1    v6.2s, v6.2s, v7.2s             // [d2, m2, d3, m3]
    uzp1    v5.4h, v4.4h, v6.4h             // [d0, d1, d2, d3]
    uzp2    v4.4h, v4.4h, v6.4h             // [m0, m1, m2, m3]
    fcvtl   v5.4s, v5.4h
    fcvtl   v4.4s, v4.4h
    ldr     q6, [x8], #16                   // act_s[0..3]
    ldr     q28, [x10], #16                 // act_s * sum(hi)
    fmul    v5.4s, v5.4s, v6.4s             // d * act_s
    ushr    v17.16b, v16.16b, #4
    and     v16.16b, v16.16b, v30.16b
    ushr    v19.16b, v18.16b, #4
    and     v18.16b, v18.16b, v30.16b
    ushr    v21.16b, v20.16b, #4
    and     v20.16b, v20.16b, v30.16b
    ushr    v23.16b, v22.16b, #4
    and     v22.16b, v22.16b, v30.16b
    ldp     q1, q2, [x7], #32
    ldp     q3, q6, [x7], #32
    movi    v24.4s, #0
    movi    v25.4s, #0
    sdot    v24.4s, v16.16b, v1.16b
    sdot    v25.4s, v18.16b, v3.16b
    sdot    v24.4s, v17.16b, v2.16b
    sdot    v25.4s, v19.16b, v6.16b
    ldp     q1, q2, [x7], #32
    ldp     q3, q6, [x7], #32
    movi    v26.4s, #0
    movi    v27.4s, #0
    sdot    v26.4s, v20.16b, v1.16b
    sdot    v27.4s, v22.16b, v3.16b
    sdot    v26.4s, v21.16b, v2.16b
    sdot    v27.4s, v23.16b, v6.16b
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s          // dot[0..3]
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v5.4s
    fmla    v0.4s, v28.4s, v4.4s
    sub     x9, x9, #4
    cmp     x9, #4
    b.hs    2b
3:  faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x9, 5f
4:  ldr     s4, [x0], #4
    fcvtl   v4.4s, v4.4h                    // [d, m]
    ldr     s5, [x8], #4
    ldr     s28, [x10], #4
    fmul    s5, s5, s4                      // d * act_s
    ldr     q16, [x0], #16
    ushr    v17.16b, v16.16b, #4
    and     v16.16b, v16.16b, v30.16b
    ldp     q1, q2, [x7], #32
    movi    v24.4s, #0
    sdot    v24.4s, v16.16b, v1.16b
    sdot    v24.4s, v17.16b, v2.16b
    addv    s24, v24.4s
    scvtf   s24, s24
    mov     s4, v4.s[1]                     // m
    fmadd   s0, s24, s5, s0
    fmadd   s0, s28, s4, s0
    subs    x9, x9, #1
    b.ne    4b
5:  str     s0, [x5], #4
    subs    w6, w6, #1
    b.ne    1b
    add     sp, sp, x12
    ret

// Shared 1-pass 2x8 smmla helper for affine quantizations (Q4_1 / Q4_K / Q5_K):
//   v8..v11 = zipped unsigned int8 codes (2 rows x 32 cols)
//   v13     = [d0, d0, d1, d1], v12 = [m0, m0, m1, m1] (already signed: +m for Q4_1, -dmin*m for Q4_K/Q5_K)
//   v15     = all-1s (16b) -> smmla(v15, act) gives [sum(t0), sum(t1), sum(t0), sum(t1)]!
//   x2      = PACK_BLOCK pointer (advanced by PACK_BLOCK)
.macro AFFINE_MMLA_PAIR off, acc, actSc
    ldp     q16, q17, [x2, #(\off)]
    ldp     q18, q19, [x2, #(\off + 32)]
    movi    v24.4s, #0
    movi    v25.4s, #0
    smmla   v24.4s, v8.16b,  v16.16b
    smmla   v25.4s, v15.16b, v16.16b
    smmla   v24.4s, v9.16b,  v17.16b
    smmla   v25.4s, v15.16b, v17.16b
    smmla   v24.4s, v10.16b, v18.16b
    smmla   v25.4s, v15.16b, v18.16b
    smmla   v24.4s, v11.16b, v19.16b
    smmla   v25.4s, v15.16b, v19.16b
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    fmul    v24.4s, v24.4s, v13.4s
    fmla    v24.4s, v25.4s, v12.4s
    fmla    \acc\().4s, v24.4s, \actSc\().4s
.endm
.macro AFFINE_MMLA32
    ldp     q26, q27, [x2, #256]
    ldp     q28, q29, [x2, #288]
    AFFINE_MMLA_PAIR   0, v0, v26
    AFFINE_MMLA_PAIR  64, v1, v27
    AFFINE_MMLA_PAIR 128, v2, v28
    AFFINE_MMLA_PAIR 192, v3, v29
    add     x2, x2, #PACK_BLOCK
.endm

// k_q4_1_mm_2x8_q8(w, rb, pack, nb, out, stride): 2 rows x 8 tokens, 1-pass 8-bit smmla
FUNC k_q4_1_mm_2x8_q8
    SAVE_D8_D15
    add     x1, x0, x1
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v14.16b, #15
    movi    v15.16b, #1
1:  ldr     s12, [x0], #4                   // [d0, m0]
    ldr     s13, [x1], #4                   // [d1, m1]
    zip1    v12.4h, v12.4h, v13.4h          // [d0, d1, m0, m1]
    fcvtl   v12.4s, v12.4h
    zip1    v13.4s, v12.4s, v12.4s          // [d0, d0, d1, d1]
    zip2    v12.4s, v12.4s, v12.4s          // [m0, m0, m1, m1]
    ldr     q16, [x0], #16
    ldr     q18, [x1], #16
    ushr    v17.16b, v16.16b, #4
    and     v16.16b, v16.16b, v14.16b
    ushr    v19.16b, v18.16b, #4
    and     v18.16b, v18.16b, v14.16b
    zip1    v8.2d,  v16.2d, v18.2d
    zip2    v9.2d,  v16.2d, v18.2d
    zip1    v10.2d, v17.2d, v19.2d
    zip2    v11.2d, v17.2d, v19.2d
    AFFINE_MMLA32
    subs    x3, x3, #1
    b.ne    1b
    Q4_STORE v0
    Q4_STORE v1
    Q4_STORE v2
    Q4_STORE v3
    LOAD_D8_D15
    ret

// ---------------------------------------------------------------- Q5_K & Q4_K native NEON sdot / smmla
// Super-block (256 values = 8 sub-blocks of 32):
//   Q4_K (144 bytes): { f16 d, f16 dmin, u8 scales[12], u8 qs[128] }
//   Q5_K (176 bytes): { f16 d, f16 dmin, u8 scales[12], u8 qh[32], u8 qs[128] }
// w = (d * sc[s]) * q - (dmin * m[s]), with q in 0..15 (Q4_K) or 0..31 (Q5_K).

// Unpacks {f16 d, f16 dmin, u8 scales[12]} at [ptr] into float32:
//   sc0..3 in \scLo, sc4..7 in \scHi, mn0..3 in \mnLo, mn4..7 in \mnHi (positive dmin * m).
// Uses w9-w11, x15-x17, v4, v6.
.macro UNPACK_K_SCALES ptr, scLo, scHi, mnLo, mnHi
    ldr     s4, [\ptr]
    fcvtl   v4.4s, v4.4h                    // s[0]=d, s[1]=dmin
    ldp     w9, w10, [\ptr, #4]
    ldr     w11, [\ptr, #12]
    and     w15, w9, #0x3f3f3f3f
    and     w16, w11, #0x0f0f0f0f
    lsr     w17, w9, #2
    and     w17, w17, #0x30303030
    orr     w16, w16, w17
    bfi     x15, x16, #32, #32              // 8 scales (u8)
    fmov    d6, x15
    ushll   v6.8h, v6.8b, #0
    uxtl    \scLo\().4s, v6.4h
    uxtl2   \scHi\().4s, v6.8h
    ucvtf   \scLo\().4s, \scLo\().4s
    ucvtf   \scHi\().4s, \scHi\().4s
    fmul    \scLo\().4s, \scLo\().4s, v4.s[0]
    fmul    \scHi\().4s, \scHi\().4s, v4.s[0]
    and     w15, w10, #0x3f3f3f3f
    lsr     w16, w11, #4
    and     w16, w16, #0x0f0f0f0f
    lsr     w17, w10, #2
    and     w17, w17, #0x30303030
    orr     w16, w16, w17
    bfi     x15, x16, #32, #32              // 8 mins (u8)
    fmov    d6, x15
    ushll   v6.8h, v6.8b, #0
    uxtl    \mnLo\().4s, v6.4h
    uxtl2   \mnHi\().4s, v6.8h
    ucvtf   \mnLo\().4s, \mnLo\().4s
    ucvtf   \mnHi\().4s, \mnHi\().4s
    fmul    \mnLo\().4s, \mnLo\().4s, v4.s[1]
    fmul    \mnHi\().4s, \mnHi\().4s, v4.s[1]
.endm


// Shared helper to load scales/mins of sub-block x6 (0..7) from stack into v13=[sc0,sc0,sc1,sc1], v12=[-mn0,-mn0,-mn1,-mn1]
// Stack layout: [sp+0..31]=sc0[8], [sp+32..63]=sc1[8], [sp+64..95]=mn0[8] (negated), [sp+96..127]=mn1[8] (negated).
.macro LOAD_K_SM_PAIR idx
    add     x9, sp, \idx, lsl #2
    ldr     s13, [x9]                       // sc0
    ldr     s24, [x9, #32]                  // sc1
    zip1    v13.4s, v13.4s, v24.4s          // [sc0, sc1, ...]
    zip1    v13.4s, v13.4s, v13.4s          // [sc0, sc0, sc1, sc1]
    ldr     s12, [x9, #64]                  // -mn0
    ldr     s24, [x9, #96]                  // -mn1
    zip1    v12.4s, v12.4s, v24.4s
    zip1    v12.4s, v12.4s, v12.4s          // [-mn0, -mn0, -mn1, -mn1]
.endm

// k_q5_k_mm_2x8_q8(w, rb, pack, nb256, out, stride): 2 rows x 8 tokens, 1-pass 8-bit smmla
FUNC k_q5_k_mm_2x8_q8
    SAVE_D8_D15
    sub     sp, sp, #208
    add     x1, x0, x1
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v14.16b, #15
    movi    v15.16b, #1
1:  UNPACK_K_SCALES x0, v20, v21, v22, v23
    fneg    v22.4s, v22.4s
    fneg    v23.4s, v23.4s
    stp     q20, q21, [sp]                  // sc0[0..7]
    stp     q22, q23, [sp, #64]             // -mn0[0..7]
    ldp     q20, q21, [x0, #16]
    stp     q20, q21, [sp, #128]            // qh0[32]
    add     x0, x0, #48
    UNPACK_K_SCALES x1, v20, v21, v22, v23
    fneg    v22.4s, v22.4s
    fneg    v23.4s, v23.4s
    stp     q20, q21, [sp, #32]             // sc1[0..7]
    stp     q22, q23, [sp, #96]             // -mn1[0..7]
    ldp     q20, q21, [x1, #16]
    stp     q20, q21, [sp, #160]            // qh1[32]
    add     x1, x1, #48
    mov     x6, #0                          // sub-block index 0..7
2:  // Even sub-block (low nibbles of qs0, qs1 + bit 0 of qh0, qh1)
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x1]
    and     v16.16b, v16.16b, v14.16b
    and     v17.16b, v17.16b, v14.16b
    and     v18.16b, v18.16b, v14.16b
    and     v19.16b, v19.16b, v14.16b
    ldp     q20, q21, [sp, #128]            // qh0
    ldp     q22, q23, [sp, #160]            // qh1
    and     v24.16b, v20.16b, v15.16b
    and     v25.16b, v21.16b, v15.16b
    and     v26.16b, v22.16b, v15.16b
    and     v27.16b, v23.16b, v15.16b
    ushr    v20.16b, v20.16b, #1
    ushr    v21.16b, v21.16b, #1
    ushr    v22.16b, v22.16b, #1
    ushr    v23.16b, v23.16b, #1
    stp     q20, q21, [sp, #128]
    stp     q22, q23, [sp, #160]
    shl     v24.16b, v24.16b, #4
    shl     v25.16b, v25.16b, #4
    shl     v26.16b, v26.16b, #4
    shl     v27.16b, v27.16b, #4
    orr     v16.16b, v16.16b, v24.16b
    orr     v17.16b, v17.16b, v25.16b
    orr     v18.16b, v18.16b, v26.16b
    orr     v19.16b, v19.16b, v27.16b
    zip1    v8.2d,  v16.2d, v18.2d
    zip2    v9.2d,  v16.2d, v18.2d
    zip1    v10.2d, v17.2d, v19.2d
    zip2    v11.2d, v17.2d, v19.2d
    LOAD_K_SM_PAIR x6
    AFFINE_MMLA32
    add     x6, x6, #1
    // Odd sub-block (high nibbles of qs0, qs1 + next bit of qh0, qh1)
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x1], #32
    ushr    v16.16b, v16.16b, #4
    ushr    v17.16b, v17.16b, #4
    ushr    v18.16b, v18.16b, #4
    ushr    v19.16b, v19.16b, #4
    ldp     q20, q21, [sp, #128]
    ldp     q22, q23, [sp, #160]
    and     v24.16b, v20.16b, v15.16b
    and     v25.16b, v21.16b, v15.16b
    and     v26.16b, v22.16b, v15.16b
    and     v27.16b, v23.16b, v15.16b
    ushr    v20.16b, v20.16b, #1
    ushr    v21.16b, v21.16b, #1
    ushr    v22.16b, v22.16b, #1
    ushr    v23.16b, v23.16b, #1
    stp     q20, q21, [sp, #128]
    stp     q22, q23, [sp, #160]
    shl     v24.16b, v24.16b, #4
    shl     v25.16b, v25.16b, #4
    shl     v26.16b, v26.16b, #4
    shl     v27.16b, v27.16b, #4
    orr     v16.16b, v16.16b, v24.16b
    orr     v17.16b, v17.16b, v25.16b
    orr     v18.16b, v18.16b, v26.16b
    orr     v19.16b, v19.16b, v27.16b
    zip1    v8.2d,  v16.2d, v18.2d
    zip2    v9.2d,  v16.2d, v18.2d
    zip1    v10.2d, v17.2d, v19.2d
    zip2    v11.2d, v17.2d, v19.2d
    LOAD_K_SM_PAIR x6
    AFFINE_MMLA32
    add     x6, x6, #1
    cmp     x6, #8
    b.lo    2b
    subs    x3, x3, #1
    b.ne    1b
    Q4_STORE v0
    Q4_STORE v1
    Q4_STORE v2
    Q4_STORE v3
    add     sp, sp, #208
    LOAD_D8_D15
    ret

// k_q4_k_mm_2x8_q8(w, rb, pack, nb256, out, stride): 2 rows x 8 tokens, 1-pass 8-bit smmla
FUNC k_q4_k_mm_2x8_q8
    SAVE_D8_D15
    sub     sp, sp, #128
    add     x1, x0, x1
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v14.16b, #15
    movi    v15.16b, #1
1:  UNPACK_K_SCALES x0, v20, v21, v22, v23
    fneg    v22.4s, v22.4s
    fneg    v23.4s, v23.4s
    stp     q20, q21, [sp]
    stp     q22, q23, [sp, #64]
    add     x0, x0, #16
    UNPACK_K_SCALES x1, v20, v21, v22, v23
    fneg    v22.4s, v22.4s
    fneg    v23.4s, v23.4s
    stp     q20, q21, [sp, #32]
    stp     q22, q23, [sp, #96]
    add     x1, x1, #16
    mov     x6, #0
2:  ldp     q16, q17, [x0]
    ldp     q18, q19, [x1]
    and     v16.16b, v16.16b, v14.16b
    and     v17.16b, v17.16b, v14.16b
    and     v18.16b, v18.16b, v14.16b
    and     v19.16b, v19.16b, v14.16b
    zip1    v8.2d,  v16.2d, v18.2d
    zip2    v9.2d,  v16.2d, v18.2d
    zip1    v10.2d, v17.2d, v19.2d
    zip2    v11.2d, v17.2d, v19.2d
    LOAD_K_SM_PAIR x6
    AFFINE_MMLA32
    add     x6, x6, #1
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x1], #32
    ushr    v16.16b, v16.16b, #4
    ushr    v17.16b, v17.16b, #4
    ushr    v18.16b, v18.16b, #4
    ushr    v19.16b, v19.16b, #4
    zip1    v8.2d,  v16.2d, v18.2d
    zip2    v9.2d,  v16.2d, v18.2d
    zip1    v10.2d, v17.2d, v19.2d
    zip2    v11.2d, v17.2d, v19.2d
    LOAD_K_SM_PAIR x6
    AFFINE_MMLA32
    add     x6, x6, #1
    cmp     x6, #8
    b.lo    2b
    subs    x3, x3, #1
    b.ne    1b
    Q4_STORE v0
    Q4_STORE v1
    Q4_STORE v2
    Q4_STORE v3
    add     sp, sp, #128
    LOAD_D8_D15
    ret

// ---------------------------------------------------------------- Q6_K / IQ4_NL / IQ4_XS / IQ3 / MXFP4 native n=1 NEON sdot
.section __TEXT,__const
.p2align 4
q_iq4nl_lut:
    .byte -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
q_mxfp4_lut:
    .byte 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
.text


// k_iq4_nl_dot_4x1_q8(w, rb, hi, scales, nb32, out): 4 rows x 1 vector, tbl + sdot
// IQ4_NL block (18 bytes, 32 vals): {f16 d, u8 qs[16]}
.macro IQ4_UNPACK lo, hi
    ushr    \hi\().16b, \lo\().16b, #4
    and     \lo\().16b, \lo\().16b, v29.16b
    tbl     \lo\().16b, {v30.16b}, \lo\().16b
    tbl     \hi\().16b, {v30.16b}, \hi\().16b
.endm

FUNC k_iq4_nl_dot_4x1_q8
    ADDR    x9, q_iq4nl_lut
    ldr     q30, [x9]
    movi    v29.16b, #15
    mov     x11, x0
    mov     w6, #4
1:  mov     x0, x11
    add     x11, x11, x1
    mov     x7, x2
    mov     x8, x3
    mov     x9, x4
    movi    v0.4s, #0
    cmp     x9, #4
    b.lo    3f
2:  prfm    pldl1strm, [x0, #512]
    ldr     h4, [x0]
    ldr     h5, [x0, #18]
    ldr     h6, [x0, #36]
    ldr     h7, [x0, #54]
    ldur    q16, [x0, #2]
    ldur    q18, [x0, #20]
    ldur    q20, [x0, #38]
    ldur    q22, [x0, #56]
    add     x0, x0, #72
    zip1    v4.4h, v4.4h, v5.4h
    zip1    v6.4h, v6.4h, v7.4h
    zip1    v4.2s, v4.2s, v6.2s
    fcvtl   v4.4s, v4.4h
    ldr     q5, [x8], #16
    fmul    v4.4s, v4.4s, v5.4s
    IQ4_UNPACK v16, v17
    IQ4_UNPACK v18, v19
    IQ4_UNPACK v20, v21
    IQ4_UNPACK v22, v23
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    Q4_HALF x7
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v4.4s
    sub     x9, x9, #4
    cmp     x9, #4
    b.hs    2b
3:  faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x9, 5f
4:  ldr     h4, [x0], #2
    ldr     q16, [x0], #16
    fcvt    s4, h4
    ldr     s5, [x8], #4
    fmul    s4, s4, s5
    IQ4_UNPACK v16, v17
    movi    v24.4s, #0
    ldp     q1, q2, [x7], #32
    sdot    v24.4s, v16.16b, v1.16b
    sdot    v24.4s, v17.16b, v2.16b
    addv    s24, v24.4s
    scvtf   s24, s24
    fmadd   s0, s24, s4, s0
    subs    x9, x9, #1
    b.ne    4b
5:  str     s0, [x5], #4
    subs    w6, w6, #1
    b.ne    1b
    ret

// k_iq4_xs_dot_4x1_q8(w, rb, hi, scales, nb256, out): 4 rows x 1 vector, tbl + sdot
// IQ4_XS super-block (136 bytes, 256 vals): {f16 d, u16 scales_h, u8 scales_l[4], u8 qs[128]}
FUNC k_iq4_xs_dot_4x1_q8
    ADDR    x9, q_iq4nl_lut
    ldr     q30, [x9]
    movi    v29.16b, #15
    mov     x11, x0
    mov     w12, #4
1:  mov     x0, x11
    add     x11, x11, x1
    mov     x7, x2
    mov     x8, x3
    mov     x6, x4                          // nb256
    movi    v0.4s, #0
2:  prfm    pldl1strm, [x0, #512]
    ldr     h28, [x0], #2
    fcvt    s28, h28                        // d (v28 untouched by Q4_HALF!)
    ldrh    w9, [x0], #2                    // scales_h: bits 4 and 5 of the 8 scales
    ldr     w10, [x0], #4                   // scales_l: bits 0 to 3
    orr     x10, x10, x10, lsl #16          // one scale per byte
    and     x10, x10, #0x0000ffff0000ffff
    orr     x10, x10, x10, lsl #8
    and     x10, x10, #0x00ff00ff00ff00ff
    orr     x10, x10, x10, lsl #4
    and     x10, x10, #0x0f0f0f0f0f0f0f0f
    orr     x9, x9, x9, lsl #24
    and     x9, x9, #0x000000ff000000ff
    orr     x9, x9, x9, lsl #12
    and     x9, x9, #0x000f000f000f000f
    orr     x9, x9, x9, lsl #6
    and     x9, x9, #0x0303030303030303
    orr     x10, x10, x9, lsl #4
    fmov    d4, x10
    movi    v5.8b, #32
    sub     v4.8b, v4.8b, v5.8b
    sxtl    v31.8h, v4.8b
    sxtl    v4.4s, v31.4h
    mov     w13, #2                         // 2 groups of 4 sub-blocks (128 vals each)
3:  scvtf   v4.4s, v4.4s                    // v4 and v31 are preserved by Q4_HALF
    fmul    v4.4s, v4.4s, v28.s[0]          // dl[0..3]
    ldr     q5, [x8], #16                   // act_s[0..3]
    fmul    v4.4s, v4.4s, v5.4s
    ldp     q16, q18, [x0], #32
    ldp     q20, q22, [x0], #32
    IQ4_UNPACK v16, v17
    IQ4_UNPACK v18, v19
    IQ4_UNPACK v20, v21
    IQ4_UNPACK v22, v23
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    Q4_HALF x7
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v4.4s
    sxtl2   v4.4s, v31.8h
    subs    w13, w13, #1
    b.ne    3b
    subs    x6, x6, #1
    b.ne    2b
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x5], #4
    subs    w12, w12, #1
    b.ne    1b
    ret

// k_mxfp4_dot_4x1_q8(w, rb, hi, scales, nb32, out): 4 rows x 1 vector, e8m0 + tbl + sdot
// MXFP4 block (17 bytes, 32 vals): {u8 e, u8 qs[16]}
// \e = 2^(e - 127), twice the scale of a block, from the bytes e: e in the place of the exponent, but 2^-127 for 0. The
// conversion of the sums to float takes the factor 2 back.
.macro E8M0 e
    shl     \e\().4s, \e\().4s, #23
    umax    \e\().4s, \e\().4s, v31.4s
.endm

FUNC k_mxfp4_dot_4x1_q8
    ADDR    x9, q_mxfp4_lut
    ldr     q30, [x9]
    movi    v29.16b, #15
    movi    v31.4s, #0x40, lsl #16          // 2^-127
    mov     x11, x0
    mov     w6, #4
1:  mov     x0, x11
    add     x11, x11, x1
    mov     x7, x2
    mov     x8, x3
    mov     x9, x4
    movi    v0.4s, #0
    cmp     x9, #4
    b.lo    3f
2:  prfm    pldl1strm, [x0, #512]
    ldr     b4, [x0]
    ldr     b5, [x0, #17]
    ldr     b6, [x0, #34]
    ldr     b7, [x0, #51]
    zip1    v4.2s, v4.2s, v5.2s
    zip1    v6.2s, v6.2s, v7.2s
    zip1    v4.2d, v4.2d, v6.2d
    E8M0    v4
    ldur    q16, [x0, #1]
    ldur    q18, [x0, #18]
    ldur    q20, [x0, #35]
    ldur    q22, [x0, #52]
    add     x0, x0, #68
    ldr     q5, [x8], #16
    fmul    v4.4s, v4.4s, v5.4s
    IQ4_UNPACK v16, v17
    IQ4_UNPACK v18, v19
    IQ4_UNPACK v20, v21
    IQ4_UNPACK v22, v23
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    Q4_HALF x7
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s, #1
    fmla    v0.4s, v24.4s, v4.4s
    sub     x9, x9, #4
    cmp     x9, #4
    b.hs    2b
3:  faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x9, 5f
4:  ldr     b4, [x0]
    E8M0    v4
    ldur    q16, [x0, #1]
    add     x0, x0, #17
    ldr     s5, [x8], #4
    fmul    s4, s4, s5
    IQ4_UNPACK v16, v17
    movi    v24.4s, #0
    ldp     q1, q2, [x7], #32
    sdot    v24.4s, v16.16b, v1.16b
    sdot    v24.4s, v17.16b, v2.16b
    addv    s24, v24.4s
    scvtf   s24, s24, #1
    fmadd   s0, s24, s4, s0
    subs    x9, x9, #1
    b.ne    4b
5:  str     s0, [x5], #4
    subs    w6, w6, #1
    b.ne    1b
    ret

// W2 shortlist for two tokens. Extract each set of four codes once. The
// SDOT accumulators for the second input are independent of the first.
// x0 weights, x1 columns, x2/x3 input codes, s0/s1 biases, x4/x5 outputs,
// x6 rows (whole groups of 16). Scales and shifts match k_w2_dot16_nt.
.macro W2_PAIR_STEP src, lane
    and     v20.16b, \src\().16b, v28.16b
    and     v21.16b, \src\().16b, v29.16b
    and     v22.16b, \src\().16b, v30.16b
    ushr    v23.16b, \src\().16b, #6
    sdot    v0.4s, v20.16b, v16.4b[\lane]
    sdot    v4.4s, v20.16b, v17.4b[\lane]
    sdot    v1.4s, v21.16b, v16.4b[\lane]
    sdot    v5.4s, v21.16b, v17.4b[\lane]
    sdot    v2.4s, v22.16b, v16.4b[\lane]
    sdot    v6.4s, v22.16b, v17.4b[\lane]
    sdot    v3.4s, v23.16b, v16.4b[\lane]
    sdot    v7.4s, v23.16b, v17.4b[\lane]
.endm
FUNC k_w2_pair
    dup     v26.4s, v0.s[0]
    dup     v27.4s, v1.s[0]
    movi    v28.16b, #3
    movi    v29.16b, #12
    movi    v30.16b, #48
1:  mov     x7, x0
    add     x0, x0, #64
    mov     x8, #0
    .irp r, 0,1,2,3,4,5,6,7
    movi    v\r\().4s, #0
    .endr
2:  ldr     q16, [x2, x8]
    ldr     q17, [x3, x8]
    ldnp    q18, q19, [x0]
    ldnp    q24, q25, [x0, #32]
    add     x8, x8, #16
    add     x0, x0, #64
    W2_PAIR_STEP v18, 0
    W2_PAIR_STEP v19, 1
    W2_PAIR_STEP v24, 2
    W2_PAIR_STEP v25, 3
    cmp     x8, x1
    b.lo    2b
    ldnp    q20, q21, [x7]
    ldnp    q22, q23, [x7, #32]
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s, #2
    scvtf   v2.4s, v2.4s, #4
    scvtf   v3.4s, v3.4s
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s, #2
    scvtf   v6.4s, v6.4s, #4
    scvtf   v7.4s, v7.4s
    .irp r, 0,1,2,3
    fsub    v\r\().4s, v\r\().4s, v26.4s
    .endr
    .irp r, 4,5,6,7
    fsub    v\r\().4s, v\r\().4s, v27.4s
    .endr
    .irp r, 0,1,2,3
    fmul    v\r\().4s, v\r\().4s, v2\r\().4s
    .endr
    fmul    v4.4s, v4.4s, v20.4s
    fmul    v5.4s, v5.4s, v21.4s
    fmul    v6.4s, v6.4s, v22.4s
    fmul    v7.4s, v7.4s, v23.4s
    stp     q0, q1, [x4], #32
    stp     q2, q3, [x4], #32
    stp     q4, q5, [x5], #32
    stp     q6, q7, [x5], #32
    subs    x6, x6, #16
    b.hi    1b
    ret
