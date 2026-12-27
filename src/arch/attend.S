// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Attention over one run of positions, and the three steps of a tile of them for k_attend_runs (ops.c), which has the other cases:
// scores, softmax, sum of the values. Heads of any size from 8 on.
#include "asm.h"
#include "exp.h"

.section __TEXT,__const
.p2align 5
expw_const:                                 // of EXPW: 1 / ln2, -ln2, coefficients, lowest x
    .float  1.44269502, -0.693147182, 0.0415136814, 0.0
    FLOAT4  12583039.0
    FLOAT4  0.167875916
    FLOAT4  0.50003022
    FLOAT4  0.9999668
    FLOAT4  -87.0
last_lanes:                                 // from place r on: all but the last r of 8 lanes are 0
    .short  0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1
.text

// void k_scores(float *x, const __fp16 *q, const __fp16 *k, int64_t n, int64_t h, int64_t ahead): x[i] = q . k[i], up to 3 more of
// them. ahead: bytes from the keys to the values of the same positions, which come from memory meanwhile, or 0.
.macro DOT8 a, b, x, y
    fmlal   \a\().4s, \x\().4h, \y\().4h
    fmlal2  \b\().4s, \x\().4h, \y\().4h
.endm
.macro KEYS_16 key, a, b, c, d
    ldp     q26, q27, [\key], #32
    DOT8    \a, \b, v24, v26
    DOT8    \c, \d, v25, v27
.endm
FUNC k_scores
    lsl     x6, x4, #1                      // bytes of a key
    sub     x7, x3, #1
    madd    x7, x7, x6, x2                  // the last key: read for those missing in the last four
    ands    x15, x4, #7
    ADDR    x16, last_lanes
    add     x16, x16, x15, lsl #1
    lsl     x15, x15, #1
    sub     x15, x15, #16                   // from where the whole vectors end to the last 8 values
1:  mov     x8, x1
    mov     x9, x2
    .irp    key, x10, x11, x12
    add     x2, x2, x6
    cmp     x2, x7
    csel    \key, x2, x7, lo
    .endr
    add     x2, x2, x6
    .irp    v, 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23
    movi    v\v\().2d, #0
    .endr
    lsr     x13, x4, #4
    cbz     x13, 3f
2:  prfm    pldl1keep, [x9, x5]
    ldp     q24, q25, [x8], #32
    KEYS_16 x9, v0, v1, v2, v3
    prfm    pldl1keep, [x11, x5]
    KEYS_16 x10, v4, v5, v6, v7
    KEYS_16 x11, v16, v17, v18, v19
    KEYS_16 x12, v20, v21, v22, v23
    subs    x13, x13, #1
    b.ne    2b
3:  tbz     x4, #3, 4f
    ldr     q24, [x8], #16
    ldr     q25, [x9], #16
    ldr     q26, [x10], #16
    ldr     q27, [x11], #16
    ldr     q28, [x12], #16
    DOT8    v0, v1, v24, v25
    DOT8    v4, v5, v24, v26
    DOT8    v16, v17, v24, v27
    DOT8    v20, v21, v24, v28
4:  cmp     x15, #-16
    b.eq    5f
    ldr     q24, [x8, x15]                  // the last 8 values, without those that are in the sums already
    ldr     q29, [x16]
    and     v24.16b, v24.16b, v29.16b
    ldr     q25, [x9, x15]
    ldr     q26, [x10, x15]
    ldr     q27, [x11, x15]
    ldr     q28, [x12, x15]
    DOT8    v2, v3, v24, v25
    DOT8    v6, v7, v24, v26
    DOT8    v18, v19, v24, v27
    DOT8    v22, v23, v24, v28
5:  fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v20.4s, v20.4s, v21.4s
    fadd    v22.4s, v22.4s, v23.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v4.4s, v4.4s, v6.4s
    fadd    v16.4s, v16.4s, v18.4s
    fadd    v20.4s, v20.4s, v22.4s
    faddp   v0.4s, v0.4s, v4.4s
    faddp   v16.4s, v16.4s, v20.4s
    faddp   v0.4s, v0.4s, v16.4s
    str     q0, [x0], #16
    subs    x3, x3, #4
    b.gt    1b
    ret

// float k_weights(__fp16 *w, const float *x, int64_t n, float *state, float scale): one more tile of a running softmax, n a multiple
// of 16. state: the highest score so far and the sum of exp(score - highest); w = exp(scale x - highest). Returns what the sums of
// the tiles before have to be multiplied by.
FUNC k_weights
    EXPW_LOAD
    ldp     s16, s17, [x3]                  // highest, sum
    dup     v2.4s, v16.s[0]
    mov     v3.16b, v2.16b
    mov     x4, x1
    mov     x5, x2
1:  ldp     q4, q5, [x4], #32
    ldp     q6, q7, [x4], #32
    fmul    v4.4s, v4.4s, v0.s[0]
    fmul    v5.4s, v5.4s, v0.s[0]
    fmul    v6.4s, v6.4s, v0.s[0]
    fmul    v7.4s, v7.4s, v0.s[0]
    fmax    v4.4s, v4.4s, v5.4s
    fmax    v6.4s, v6.4s, v7.4s
    fmax    v2.4s, v2.4s, v4.4s
    fmax    v3.4s, v3.4s, v6.4s
    subs    x5, x5, #16
    b.ne    1b
    fmax    v2.4s, v2.4s, v3.4s
    fmaxv   s2, v2.4s
    dup     v18.4s, v2.s[0]
    fsub    s16, s16, s2
    EXPW    v1, v16, v3, v4                 // keep
    movi    v19.2d, #0
    movi    v20.2d, #0
2:  ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    .irp    v, v4, v5, v6, v7
    fmul    \v\().4s, \v\().4s, v0.s[0]
    fsub    \v\().4s, \v\().4s, v18.4s
    .endr
    EXPW    v21, v4, v2, v3
    EXPW    v22, v5, v2, v3
    EXPW    v23, v6, v2, v3
    EXPW    v16, v7, v2, v3
    fadd    v19.4s, v19.4s, v21.4s
    fadd    v20.4s, v20.4s, v22.4s
    fadd    v19.4s, v19.4s, v23.4s
    fadd    v20.4s, v20.4s, v16.4s
    fcvtn   v21.4h, v21.4s
    fcvtn2  v21.8h, v22.4s
    fcvtn   v23.4h, v23.4s
    fcvtn2  v23.8h, v16.4s
    stp     q21, q23, [x0], #32
    subs    x2, x2, #16
    b.ne    2b
    fadd    v19.4s, v19.4s, v20.4s
    faddp   v19.4s, v19.4s, v19.4s
    faddp   s19, v19.2s
    fmadd   s17, s17, s1, s19
    stp     s18, s17, [x3]
    fmov    s0, s1
    ret

// void k_mix_tile(float *o, const __fp16 *v, const __fp16 *w, int64_t n, int64_t h, float keep): o = o keep + sum of w[t] v[t].
// 64 columns through all rows, then 32, 16 and 8, for which the rows take turns in 16 sums so that none waits for the one before.
.macro MIX8 at, a, b
    ldr     q1, [x7, #\at]
    fmlal   \a\().4s, v1.4h, v4.h[0]
    fmlal2  \b\().4s, v1.4h, v4.h[0]
.endm
.macro NEXT_ROW
    ldr     h4, [x8], #2
.endm
.macro MIX_64
    NEXT_ROW
    MIX8    0, v16, v17
    MIX8    16, v18, v19
    MIX8    32, v20, v21
    MIX8    48, v22, v23
    MIX8    64, v24, v25
    MIX8    80, v26, v27
    MIX8    96, v28, v29
    MIX8    112, v30, v31
    add     x7, x7, x6
.endm
.macro MIX_32 a, b, c, d, e, f, g, h
    NEXT_ROW
    MIX8    0, \a, \b
    MIX8    16, \c, \d
    MIX8    32, \e, \f
    MIX8    48, \g, \h
    add     x7, x7, x6
.endm
.macro MIX_16 a, b, c, d
    NEXT_ROW
    MIX8    0, \a, \b
    MIX8    16, \c, \d
    add     x7, x7, x6
.endm
.macro MIX_8 a, b
    NEXT_ROW
    MIX8    0, \a, \b
    add     x7, x7, x6
.endm
.macro CLEAR regs:vararg
    .irp    v, \regs
    movi    \v, #0
    .endr
.endm
.macro FOLD a, b
    fadd    \a\().4s, \a\().4s, \b\().4s
.endm
.macro KEEP regs:vararg
    .irp    v, \regs
    fmul    \v, \v, v0.s[0]
    .endr
.endm
.macro EIGHT_COLUMNS                        // at x0 and x1, into v16 and v17
    ldp     q16, q17, [x0]
    KEEP    v16.4s, v17.4s
    CLEAR   v18.4s, v19.4s, v20.4s, v21.4s, v22.4s, v23.4s, v24.4s, v25.4s, v26.4s, v27.4s, v28.4s, v29.4s, v30.4s, v31.4s
    mov     x7, x1
    mov     x8, x2
    subs    x9, x3, #8
    b.lt    Lrest\@
Lrows\@:
    MIX_8   v16, v17
    MIX_8   v18, v19
    MIX_8   v20, v21
    MIX_8   v22, v23
    MIX_8   v24, v25
    MIX_8   v26, v27
    MIX_8   v28, v29
    MIX_8   v30, v31
    subs    x9, x9, #8
    b.ge    Lrows\@
Lrest\@:
    adds    x9, x9, #8
    b.eq    Lsum\@
Lone\@:
    MIX_8   v16, v17
    subs    x9, x9, #1
    b.ne    Lone\@
Lsum\@:
    .irp    r, v18.4s, v20.4s, v22.4s, v24.4s, v26.4s, v28.4s, v30.4s
    fadd    v16.4s, v16.4s, \r
    .endr
    .irp    r, v19.4s, v21.4s, v23.4s, v25.4s, v27.4s, v29.4s, v31.4s
    fadd    v17.4s, v17.4s, \r
    .endr
.endm
FUNC k_mix_tile
    lsl     x6, x4, #1                      // bytes of a row
    ands    x12, x4, #7
    b.eq    1f
    mov     x10, x0                         // the last 8 columns, some of which are in whole vectors too: stored at the end
    mov     x11, x1
    sub     x5, x4, #8
    add     x0, x0, x5, lsl #2
    add     x1, x1, x5, lsl #1
    mov     x13, x0
    EIGHT_COLUMNS
    mov     v6.16b, v16.16b
    mov     v7.16b, v17.16b
    mov     x0, x10
    mov     x1, x11
1:  subs    x4, x4, #64
    b.lt    4f
2:  ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x0, #64]
    ldp     q22, q23, [x0, #96]
    ldp     q24, q25, [x0, #128]
    ldp     q26, q27, [x0, #160]
    ldp     q28, q29, [x0, #192]
    ldp     q30, q31, [x0, #224]
    KEEP    v16.4s, v17.4s, v18.4s, v19.4s, v20.4s, v21.4s, v22.4s, v23.4s, v24.4s, v25.4s, v26.4s, v27.4s, v28.4s, v29.4s, v30.4s, v31.4s
    mov     x7, x1
    mov     x8, x2
    mov     x9, x3
3:  MIX_64
    subs    x9, x9, #1
    b.ne    3b
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x0], #32
    stp     q20, q21, [x0], #32
    stp     q22, q23, [x0], #32
    stp     q24, q25, [x0], #32
    stp     q26, q27, [x0], #32
    stp     q28, q29, [x0], #32
    stp     q30, q31, [x0], #32
    add     x1, x1, #128
    subs    x4, x4, #64
    b.ge    2b
4:  tbz     x4, #5, 7f
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x0, #64]
    ldp     q22, q23, [x0, #96]
    KEEP    v16.4s, v17.4s, v18.4s, v19.4s, v20.4s, v21.4s, v22.4s, v23.4s
    CLEAR   v24.4s, v25.4s, v26.4s, v27.4s, v28.4s, v29.4s, v30.4s, v31.4s
    mov     x7, x1
    mov     x8, x2
    subs    x9, x3, #2
    b.lt    6f
5:  MIX_32  v16, v17, v18, v19, v20, v21, v22, v23
    MIX_32  v24, v25, v26, v27, v28, v29, v30, v31
    subs    x9, x9, #2
    b.ge    5b
6:  tbz     x9, #0, 61f
    MIX_32  v16, v17, v18, v19, v20, v21, v22, v23
61: FOLD    v16, v24
    FOLD    v17, v25
    FOLD    v18, v26
    FOLD    v19, v27
    FOLD    v20, v28
    FOLD    v21, v29
    FOLD    v22, v30
    FOLD    v23, v31
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x0], #32
    stp     q20, q21, [x0], #32
    stp     q22, q23, [x0], #32
    add     x1, x1, #64
7:  tbz     x4, #4, 11f
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    KEEP    v16.4s, v17.4s, v18.4s, v19.4s
    CLEAR   v20.4s, v21.4s, v22.4s, v23.4s, v24.4s, v25.4s, v26.4s, v27.4s, v28.4s, v29.4s, v30.4s, v31.4s
    mov     x7, x1
    mov     x8, x2
    subs    x9, x3, #4
    b.lt    9f
8:  MIX_16  v16, v17, v18, v19
    MIX_16  v20, v21, v22, v23
    MIX_16  v24, v25, v26, v27
    MIX_16  v28, v29, v30, v31
    subs    x9, x9, #4
    b.ge    8b
9:  adds    x9, x9, #4
    b.eq    10f
91: MIX_16  v16, v17, v18, v19
    subs    x9, x9, #1
    b.ne    91b
10: FOLD    v16, v20
    FOLD    v17, v21
    FOLD    v18, v22
    FOLD    v19, v23
    FOLD    v24, v28
    FOLD    v25, v29
    FOLD    v26, v30
    FOLD    v27, v31
    FOLD    v16, v24
    FOLD    v17, v25
    FOLD    v18, v26
    FOLD    v19, v27
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x0], #32
    add     x1, x1, #32
11: tbz     x4, #3, 12f
    EIGHT_COLUMNS
    stp     q16, q17, [x0]
12: cbz     x12, 13f
    stp     q6, q7, [x13]
13: ret

// void k_attend_run(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out, int64_t share, int64_t hk, int64_t hv, int64_t n,
//                   float scale, const float *sink): what k_attend_runs does for one run without a cap or anything to add. n > 0, hv a multiple of 8
#define A_X     0                           // scores of a tile, up to 3 more
#define A_W     144                         // its weights
#define A_SHARE 208
#define A_HV    216
#define A_OUT   224
#define A_AHEAD 232                         // bytes from keys to values, 0 if their sizes differ
#define A_STATE 240                         // [share]: highest score, sum
#define A_SCALE 248
FUNC k_attend_run
    PROLOGUE
    ldr     x9, [x29, #96]                  // sink
    lsl     x10, x4, #3
    add     x10, x10, #15
    and     x10, x10, #~15
    sub     sp, sp, x10
    mov     x11, sp
    sub     sp, sp, #256
    stp     x4, x6, [sp, #A_SHARE]
    sub     x12, x2, x1
    cmp     x5, x6
    csel    x12, x12, xzr, eq
    stp     x3, x12, [sp, #A_OUT]
    str     x11, [sp, #A_STATE]
    str     s0, [sp, #A_SCALE]
    mov     x19, x0
    mov     x20, x1                         // keys and values of the tile
    mov     x21, x2
    mov     x22, x7                         // positions left
    mov     x24, x5
    mov     w12, #0xff800000                // -inf, 0: nothing yet
    mov     w13, #0
    mov     x14, x4
1:  cbz     x9, 11f
    ldr     w12, [x9], #4                   // the sink has a score, and no value
    mov     w13, #0x3f800000
11: stp     w12, w13, [x11], #8
    subs    x14, x14, #1
    b.ne    1b
    mul     x14, x4, x6
    movi    v0.2d, #0
2:  stp     q0, q0, [x3], #32
    subs    x14, x14, #8
    b.ne    2b
3:  mov     x23, #32                        // a tile stays in the first cache for all of the heads
    cmp     x22, x23
    csel    x23, x22, x23, lo
    mov     x25, x19
    ldp     x28, x9, [sp, #A_SHARE]
    ldr     x26, [sp, #A_OUT]
    ldr     x27, [sp, #A_STATE]
4:  add     x0, sp, #A_X
    mov     x1, x25
    mov     x2, x20
    mov     x3, x23
    mov     x4, x24
    ldr     x5, [sp, #A_AHEAD]
    bl      _k_scores
    add     x2, x23, #15
    and     x2, x2, #~15
    mov     w10, #0xff800000
    mov     x9, x23
5:  cmp     x9, x2
    b.eq    6f
    str     w10, [sp, x9, lsl #2]
    add     x9, x9, #1
    b       5b
6:  add     x0, sp, #A_W
    add     x1, sp, #A_X
    mov     x3, x27
    ldr     s0, [sp, #A_SCALE]
    bl      _k_weights
    mov     x0, x26
    mov     x1, x21
    add     x2, sp, #A_W
    mov     x3, x23
    ldr     x4, [sp, #A_HV]
    bl      _k_mix_tile
    ldr     x9, [sp, #A_HV]
    add     x25, x25, x24, lsl #1
    add     x26, x26, x9, lsl #2
    add     x27, x27, #8
    subs    x28, x28, #1
    b.ne    4b
    mul     x10, x23, x24
    mul     x9, x23, x9
    add     x20, x20, x10, lsl #1
    add     x21, x21, x9, lsl #1
    subs    x22, x22, x23
    b.ne    3b
    ldp     x11, x9, [sp, #A_SHARE]
    ldr     x10, [sp, #A_OUT]
    ldr     x12, [sp, #A_STATE]
7:  ldr     s1, [x12, #4]                   // out / sum
    add     x12, x12, #8
    fmov    s0, #1.0
    fdiv    s1, s0, s1
    mov     x13, x9
8:  ldp     q2, q3, [x10]
    fmul    v2.4s, v2.4s, v1.s[0]
    fmul    v3.4s, v3.4s, v1.s[0]
    stp     q2, q3, [x10], #32
    subs    x13, x13, #8
    b.ne    8b
    subs    x11, x11, #1
    b.ne    7b
    mov     sp, x29
    EPILOGUE
