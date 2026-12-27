// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// NEON kernels (ARMv8.6: dotprod, i8mm, fp16, fp16fml). Contracts are in bare.h.
#include "asm.h"
#include "exp.h"
#include "exp2.h"
.text

// ---------------------------------------------------------------- Q8_0 matrix products

// Activations have 16 bits in two halves, a = 128 hi + lo: hi in -127..127, lo in -64..63. Both halves meet the same
// weights while these are in registers, so that the extra precision costs arithmetic but no memory. The sums fit in
// 32 bits: 32 x 128 x 16319 < 2^27. The scales are those of hi, hence the 7 fraction bits when sums become floats.
// With hi alone, the scales give the usual 8-bit product.

// k_dot_4x1(w, rb, hi, scales, nb, out, lo): 4 weight rows x 1 activation vector (exact 15-bit).
// Streams 1 contiguous row at a time (4 blocks = 136 bytes + prfm pldl1strm) instead of 4 strided
// streams so Apple Silicon hardware prefetchers saturate LPDDR5 (+43% bandwidth on M3).
FUNC k_dot_4x1
    mov     x11, x6                         // lo
    mov     x12, x0                         // row cursor
    mov     w6, #4
1:  mov     x0, x12
    add     x12, x12, x1
    mov     x7, x2                          // hi
    mov     x10, x11                        // lo
    mov     x8, x3                          // scales
    mov     x9, x4                          // nb
    fmov    s0, wzr
    cmp     x9, #4
    b.lo    3f
2:  prfm    pldl1strm, [x0, #640]
    ldr     h4, [x0]
    ldr     h5, [x0, #34]
    ldr     h6, [x0, #68]
    ldr     h7, [x0, #102]
    zip1    v4.4h, v4.4h, v5.4h
    zip1    v6.4h, v6.4h, v7.4h
    zip1    v4.2s, v4.2s, v6.2s
    fcvtl   v4.4s, v4.4h
    ldr     q5, [x8], #16
    fmul    v4.4s, v4.4s, v5.4s
    add     x13, x0, #2
    add     x14, x0, #36
    ldnp    q16, q17, [x13]
    ldnp    q18, q19, [x14]
    ldp     q20, q21, [x7], #32
    ldp     q22, q23, [x7], #32
    movi    v24.4s, #0
    movi    v25.4s, #0
    sdot    v24.4s, v16.16b, v20.16b
    sdot    v25.4s, v18.16b, v22.16b
    sdot    v24.4s, v17.16b, v21.16b
    sdot    v25.4s, v19.16b, v23.16b
    shl     v24.4s, v24.4s, #7
    shl     v25.4s, v25.4s, #7
    ldp     q20, q21, [x10], #32
    ldp     q22, q23, [x10], #32
    sdot    v24.4s, v16.16b, v20.16b
    sdot    v25.4s, v18.16b, v22.16b
    sdot    v24.4s, v17.16b, v21.16b
    sdot    v25.4s, v19.16b, v23.16b
    add     x13, x0, #70
    add     x14, x0, #104
    ldnp    q16, q17, [x13]
    ldnp    q18, q19, [x14]
    add     x0, x0, #136
    ldp     q20, q21, [x7], #32
    ldp     q22, q23, [x7], #32
    movi    v26.4s, #0
    movi    v27.4s, #0
    sdot    v26.4s, v16.16b, v20.16b
    sdot    v27.4s, v18.16b, v22.16b
    sdot    v26.4s, v17.16b, v21.16b
    sdot    v27.4s, v19.16b, v23.16b
    shl     v26.4s, v26.4s, #7
    shl     v27.4s, v27.4s, #7
    ldp     q20, q21, [x10], #32
    ldp     q22, q23, [x10], #32
    sdot    v26.4s, v16.16b, v20.16b
    sdot    v27.4s, v18.16b, v22.16b
    sdot    v26.4s, v17.16b, v21.16b
    sdot    v27.4s, v19.16b, v23.16b
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s, #7
    dup     s5, v4.s[1]
    dup     s6, v4.s[2]
    dup     s7, v4.s[3]
    dup     s25, v24.s[1]
    dup     s26, v24.s[2]
    dup     s27, v24.s[3]
    fmadd   s0, s24, s4, s0
    fmadd   s0, s25, s5, s0
    fmadd   s0, s26, s6, s0
    fmadd   s0, s27, s7, s0
    sub     x9, x9, #4
    cmp     x9, #4
    b.hs    2b
3:  cbz     x9, 5f
4:  ldr     h4, [x0], #2
    ldp     q16, q17, [x0], #32
    fcvt    s4, h4
    ldr     s5, [x8], #4
    fmul    s4, s4, s5
    ldp     q20, q21, [x7], #32
    movi    v24.4s, #0
    sdot    v24.4s, v16.16b, v20.16b
    sdot    v24.4s, v17.16b, v21.16b
    shl     v24.4s, v24.4s, #7
    ldp     q20, q21, [x10], #32
    sdot    v24.4s, v16.16b, v20.16b
    sdot    v24.4s, v17.16b, v21.16b
    addv    s24, v24.4s
    scvtf   s24, s24, #7
    fmadd   s0, s24, s4, s0
    subs    x9, x9, #1
    b.ne    4b
5:  str     s0, [x5], #4
    subs    w6, w6, #1
    b.ne    1b
    ret

// Q8_0 for two tokens. Four rows share both activation vectors. Only
// integer products change lanes, the FMA still visits blocks in order.
// v16-v23 weights, v24-v27 dots for token 0, v28-v31 for token 1.
.macro Q8_DOT4X2 a, b
    ldp     q5, q6, [\a], #32
    ldp     q7, q2, [\b], #32
    sdot    v24.4s, v16.16b, v5.16b
    sdot    v25.4s, v18.16b, v5.16b
    sdot    v26.4s, v20.16b, v5.16b
    sdot    v27.4s, v22.16b, v5.16b
    sdot    v28.4s, v16.16b, v7.16b
    sdot    v29.4s, v18.16b, v7.16b
    sdot    v30.4s, v20.16b, v7.16b
    sdot    v31.4s, v22.16b, v7.16b
    sdot    v24.4s, v17.16b, v6.16b
    sdot    v25.4s, v19.16b, v6.16b
    sdot    v26.4s, v21.16b, v6.16b
    sdot    v27.4s, v23.16b, v6.16b
    sdot    v28.4s, v17.16b, v2.16b
    sdot    v29.4s, v19.16b, v2.16b
    sdot    v30.4s, v21.16b, v2.16b
    sdot    v31.4s, v23.16b, v2.16b
.endm
.macro Q8_PAIR_BLOCK
    ldr     h1, [x0], #2
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x10], #32
    ldp     q20, q21, [x11], #32
    movi    v22.4s, #0
    movi    v23.4s, #0
    sdot    v22.4s, v16.16b, v18.16b
    sdot    v23.4s, v16.16b, v20.16b
    sdot    v22.4s, v17.16b, v19.16b
    sdot    v23.4s, v17.16b, v21.16b
    ldp     q18, q19, [x12], #32
    ldp     q20, q21, [x13], #32
    ldr     s2, [x14], #4
    ldr     s3, [x15], #4
    fcvt    s1, h1
    zip1    v2.2s, v2.2s, v3.2s
    shl     v22.4s, v22.4s, #7
    shl     v23.4s, v23.4s, #7
    sdot    v22.4s, v16.16b, v18.16b
    sdot    v23.4s, v16.16b, v20.16b
    sdot    v22.4s, v17.16b, v19.16b
    sdot    v23.4s, v17.16b, v21.16b
    fmul    v2.2s, v2.2s, v1.s[0]
    addp    v22.4s, v22.4s, v23.4s
    addp    v22.4s, v22.4s, v22.4s
    scvtf   v22.2s, v22.2s, #7
    fmla    v0.2s, v22.2s, v2.2s
.endm
// x0 weights, x2 hi, x3 scales, x4 blocks, x5 out, x6 rows, x7 lo,
// x8 byte offset to the second activation pack, x9 second output.
FUNC k_q8_dot2_rows
    cbz     x6, 5f
    cmp     x6, #4
    b.lo    6f
    cbz     x4, 6f
    stp     x19, x20, [sp, #-16]!
1:  mov     x10, x2
    add     x11, x2, x8
    mov     x12, x7
    add     x13, x7, x8
    mov     x14, x3
    add     x15, x3, x8
    add     x16, x0, x1
    add     x17, x16, x1
    add     x19, x17, x1
    mov     x20, x4
    movi    v0.2d, #0
    movi    v1.2d, #0
2:  ldr     h2, [x0], #2
    ldr     h3, [x16], #2
    ldr     h4, [x17], #2
    ldr     h5, [x19], #2
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x16], #32
    ldp     q20, q21, [x17], #32
    ldp     q22, q23, [x19], #32
    zip1    v2.4h, v2.4h, v3.4h
    zip1    v4.4h, v4.4h, v5.4h
    zip1    v2.2s, v2.2s, v4.2s
    fcvtl   v2.4s, v2.4h
    ldr     s3, [x14], #4
    ldr     s4, [x15], #4
    fmul    v3.4s, v2.4s, v3.s[0]
    fmul    v4.4s, v2.4s, v4.s[0]
    .irp    r, v24.4s, v25.4s, v26.4s, v27.4s, v28.4s, v29.4s, v30.4s, v31.4s
    movi    \r, #0
    .endr
    Q8_DOT4X2 x10, x11
    .irp    r, v24.4s, v25.4s, v26.4s, v27.4s, v28.4s, v29.4s, v30.4s, v31.4s
    shl     \r, \r, #7
    .endr
    Q8_DOT4X2 x12, x13
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s, #7
    fmla    v0.4s, v24.4s, v3.4s
    addp    v28.4s, v28.4s, v29.4s
    addp    v30.4s, v30.4s, v31.4s
    addp    v28.4s, v28.4s, v30.4s
    scvtf   v28.4s, v28.4s, #7
    fmla    v1.4s, v28.4s, v4.4s
    subs    x20, x20, #1
    b.ne    2b
    str     q0, [x5], #16
    str     q1, [x9], #16
    mov     x0, x19
    sub     x6, x6, #4
    cmp     x6, #4
    b.hs    1b
    ldp     x19, x20, [sp], #16
    cbnz    x6, 6f
5:  ret
6:  // Remaining rows use the same dot in one lane per token.
1:  mov     x10, x2
    add     x11, x2, x8
    mov     x12, x7
    add     x13, x7, x8
    mov     x14, x3
    add     x15, x3, x8
    movi    v0.2s, #0
    mov     x16, x4
    cbz     x16, 4f
    tbnz    x4, #0, 3f
2:  prfm    pldl1strm, [x0, #640]
    Q8_PAIR_BLOCK
3:  Q8_PAIR_BLOCK
    subs    x16, x16, #2
    b.hi    2b
4:  str     s0, [x5], #4
    st1     {v0.s}[1], [x9], #4
    subs    x6, x6, #1
    b.ne    1b
    ret

// smmla of the 4 zipped weight chunks v8-v11 with one pair of tokens
.macro MMLA4 acc, a, b, c, d
    smmla   \acc\().4s, v8.16b, \a\().16b
    smmla   \acc\().4s, v9.16b, \b\().16b
    smmla   \acc\().4s, v10.16b, \c\().16b
    smmla   \acc\().4s, v11.16b, \d\().16b
.endm
.macro MMLA16 offset                        // the same for 8 tokens, whose codes are at x2 + offset
    ldp     q16, q17, [x2, #(\offset)]
    ldp     q18, q19, [x2, #(\offset + 32)]
    ldp     q20, q21, [x2, #(\offset + 64)]
    ldp     q22, q23, [x2, #(\offset + 96)]
    ldp     q24, q25, [x2, #(\offset + 128)]
    ldp     q26, q27, [x2, #(\offset + 160)]
    ldp     q28, q29, [x2, #(\offset + 192)]
    ldp     q30, q31, [x2, #(\offset + 224)]
    MMLA4   v4, v16, v17, v18, v19
    MMLA4   v5, v20, v21, v22, v23
    MMLA4   v6, v24, v25, v26, v27
    MMLA4   v7, v28, v29, v30, v31
.endm
// v0-v3 += scales v12 x (32 columns of the weights v8-v11 with the 8 tokens at x2)
.macro MM_BLOCK
    .irp    r, v4.4s, v5.4s, v6.4s, v7.4s
    movi    \r, #0
    .endr
    MMLA16  0
    .irp    r, v4.4s, v5.4s, v6.4s, v7.4s
    shl     \r, \r, #7
    .endr
    MMLA16  PACK_LO
    .irp    r, v4.4s, v5.4s, v6.4s, v7.4s
    scvtf   \r, \r, #7
    fmul    \r, \r, v12.4s
    .endr
    ldp     q16, q17, [x2, #256]
    ldp     q18, q19, [x2, #288]
    add     x2, x2, #PACK_BLOCK
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v17.4s
    fmla    v2.4s, v6.4s, v18.4s
    fmla    v3.4s, v7.4s, v19.4s
.endm
// [r0c0 r0c1 r1c0 r1c1] -> out[c0][r0,r1], out[c1][r0,r1]
.macro STORE_PAIR acc
    uzp1    v16.4s, \acc\().4s, \acc\().4s
    uzp2    v17.4s, \acc\().4s, \acc\().4s
    str     d16, [x4]
    str     d17, [x4, x5]
    add     x4, x4, x5, lsl #1
.endm

// 2 weight rows x 8 tokens: the prefill path, limited by compute. The zips that pair the
// weight rows are shared by the 8 tokens, so weights stay in the file's own layout.
FUNC k_mm_2x8
    SAVE_D8_D15
    add     x1, x0, x1
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
1:  ldr     h12, [x0], #2
    ldr     h13, [x1], #2
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x1], #32
    zip1    v12.4h, v12.4h, v13.4h
    zip1    v12.4h, v12.4h, v12.4h
    fcvtl   v12.4s, v12.4h                  // [d0 d0 d1 d1]
    zip1    v8.2d, v16.2d, v18.2d
    zip2    v9.2d, v16.2d, v18.2d
    zip1    v10.2d, v17.2d, v19.2d
    zip2    v11.2d, v17.2d, v19.2d
    MM_BLOCK
    subs    x3, x3, #1
    b.ne    1b
    STORE_PAIR v0
    STORE_PAIR v1
    STORE_PAIR v2
    STORE_PAIR v3
    LOAD_D8_D15
    ret

// ---------------------------------------------------------------- Q8_0 rows by 4 ("R4"), for the layers
// The same codes and scales as in the file, hence the same results to the last bit, in the order in which they are used.
// Four rows are one stream of memory instead of four: the hardware then reads ahead well enough to use all the memory
// bandwidth (91 GB/s instead of 69 with 4 threads of an M3). For 64 columns, 272 bytes: 2 x 4 fp16 scales, then for
// every 8 columns the 8 codes of rows 0, 1, 2 and 3.

// k_r4_pack(q8, rb, nb, out): 4 Q8_0 rows -> one R4 group, nb even
FUNC k_r4_pack
    add     x5, x0, x1
    add     x6, x5, x1
    add     x7, x6, x1
1:  mov     x9, #0
2:  add     x10, x3, x9, lsl #3
    ldr     h0, [x0], #2
    ldr     h1, [x5], #2
    ldr     h2, [x6], #2
    ldr     h3, [x7], #2
    str     h0, [x10]
    str     h1, [x10, #2]
    str     h2, [x10, #4]
    str     h3, [x10, #6]
    add     x10, x3, #16
    add     x10, x10, x9, lsl #7
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x5], #32
    ldp     q4, q5, [x6], #32
    ldp     q6, q7, [x7], #32
    zip1    v16.2d, v0.2d, v2.2d
    zip1    v17.2d, v4.2d, v6.2d
    zip2    v18.2d, v0.2d, v2.2d
    zip2    v19.2d, v4.2d, v6.2d
    zip1    v20.2d, v1.2d, v3.2d
    zip1    v21.2d, v5.2d, v7.2d
    zip2    v22.2d, v1.2d, v3.2d
    zip2    v23.2d, v5.2d, v7.2d
    stp     q16, q17, [x10]
    stp     q18, q19, [x10, #32]
    stp     q20, q21, [x10, #64]
    stp     q22, q23, [x10, #96]
    add     x9, x9, #1
    cmp     x9, #2
    b.ne    2b
    add     x3, x3, #272
    subs    x2, x2, #2
    b.ne    1b
    ret

// k_r4_dot1(w, hi, scales, nb, out, lo): 4 rows x 1 token
.macro R4_HALF p                            // v4, v5 += 4 rows x 32 of the codes at p
    ldp     q24, q26, [\p], #32
    dup     v25.2d, v24.d[1]
    dup     v24.2d, v24.d[0]
    dup     v27.2d, v26.d[1]
    dup     v26.2d, v26.d[0]
    sdot    v4.4s, v16.16b, v24.16b
    sdot    v5.4s, v17.16b, v24.16b
    sdot    v4.4s, v18.16b, v25.16b
    sdot    v5.4s, v19.16b, v25.16b
    sdot    v4.4s, v20.16b, v26.16b
    sdot    v5.4s, v21.16b, v26.16b
    sdot    v4.4s, v22.16b, v27.16b
    sdot    v5.4s, v23.16b, v27.16b
.endm
.macro R4_SUMS
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x0], #32
    ldp     q20, q21, [x0], #32
    ldp     q22, q23, [x0], #32
    movi    v4.4s, #0
    movi    v5.4s, #0
    R4_HALF x1
    shl     v4.4s, v4.4s, #7
    shl     v5.4s, v5.4s, #7
    R4_HALF x5
    addp    v4.4s, v4.4s, v5.4s
    scvtf   v4.4s, v4.4s, #7
.endm
FUNC k_r4_dot1
    movi    v0.4s, #0
1:  ldr     q1, [x0], #16
    ldr     d3, [x2], #8
    fcvtl   v2.4s, v1.4h
    fcvtl2  v1.4s, v1.8h
    fmul    v2.4s, v2.4s, v3.s[0]
    fmul    v1.4s, v1.4s, v3.s[1]
    R4_SUMS
    fmla    v0.4s, v4.4s, v2.4s
    R4_SUMS
    fmla    v0.4s, v4.4s, v1.4s
    subs    x3, x3, #2
    b.ne    1b
    str     q0, [x4]
    ret

// k_r4_unpack(r4, rb, nb, out): the inverse of k_r4_pack, for what wants another order
FUNC k_r4_unpack
    add     x5, x3, x1
    add     x6, x5, x1
    add     x7, x6, x1
1:  mov     x9, #0
2:  add     x10, x0, x9, lsl #3
    ldr     h0, [x10]
    ldr     h1, [x10, #2]
    ldr     h2, [x10, #4]
    ldr     h3, [x10, #6]
    str     h0, [x3], #2
    str     h1, [x5], #2
    str     h2, [x6], #2
    str     h3, [x7], #2
    add     x10, x0, #16
    add     x10, x10, x9, lsl #7
    ldp     q16, q17, [x10]
    ldp     q18, q19, [x10, #32]
    ldp     q20, q21, [x10, #64]
    ldp     q22, q23, [x10, #96]
    zip1    v0.2d, v16.2d, v18.2d
    zip2    v2.2d, v16.2d, v18.2d
    zip1    v4.2d, v17.2d, v19.2d
    zip2    v6.2d, v17.2d, v19.2d
    zip1    v1.2d, v20.2d, v22.2d
    zip2    v3.2d, v20.2d, v22.2d
    zip1    v5.2d, v21.2d, v23.2d
    zip2    v7.2d, v21.2d, v23.2d
    stp     q0, q1, [x3], #32
    stp     q2, q3, [x5], #32
    stp     q4, q5, [x6], #32
    stp     q6, q7, [x7], #32
    add     x9, x9, #1
    cmp     x9, #2
    b.ne    2b
    add     x0, x0, #272
    subs    x2, x2, #2
    b.ne    1b
    ret

// k_r4_mm(w, pair, pack, nb, out, stride): k_mm_2x8 for rows 0, 1 (pair 0) or 2, 3 (pair 1) of a group. R4 holds the
// rows already paired as smmla wants them.
FUNC k_r4_mm
    SAVE_D8_D15
    add     x6, x0, x1, lsl #4
    add     x6, x6, #16                     // codes
    add     x0, x0, x1, lsl #2              // scales
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
.macro R4_MM_BLOCK n
    ldr     q8, [x6, #(128 * \n)]
    ldr     q9, [x6, #(128 * \n + 32)]
    ldr     q10, [x6, #(128 * \n + 64)]
    ldr     q11, [x6, #(128 * \n + 96)]
    ldr     s12, [x0, #(8 * \n)]
    zip1    v12.4h, v12.4h, v12.4h
    fcvtl   v12.4s, v12.4h                  // [d0 d0 d1 d1]
    MM_BLOCK
.endm
1:  R4_MM_BLOCK 0
    R4_MM_BLOCK 1
    add     x0, x0, #272
    add     x6, x6, #272
    subs    x3, x3, #2
    b.ne    1b
    STORE_PAIR v0
    STORE_PAIR v1
    STORE_PAIR v2
    STORE_PAIR v3
    LOAD_D8_D15
    ret

// ---------------------------------------------------------------- Q8_0 conversions

.macro TO_CODES r
    fmul    \r\().4s, \r\().4s, v1.s[0]
    fcvtns  \r\().4s, \r\().4s
.endm

// k_quant_row is implemented in C NEON SIMD in src/cpu/simd.c (+18% P-core / +43% E-core, bit-exact).

// 32 floats at x0 -> hi in v16, v17, lo in v18, v19, the scale of hi in s4. s30 = 16319 = 127 x 128 + 63, s31 = 128 / s30
.macro MAX_ABS r
    fabs    v1.4s, \r\().4s
    fmax    v0.4s, v0.4s, v1.4s
.endm
.macro QUANT32_WIDE
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x0], #32
    ldp     q20, q21, [x0], #32
    ldp     q22, q23, [x0], #32
    fabs    v0.4s, v16.4s
    .irp    r, v17, v18, v19, v20, v21, v22, v23
    MAX_ABS \r
    .endr
    fmaxv   s0, v0.4s
    fdiv    s1, s30, s0
    fmul    s4, s0, s31
    .irp    r, v16, v17, v18, v19, v20, v21, v22, v23
    TO_CODES \r
    .endr
    uzp1    v0.8h, v16.8h, v17.8h           // |a| <= 16319 fits in 16 bits
    uzp1    v1.8h, v18.8h, v19.8h
    uzp1    v2.8h, v20.8h, v21.8h
    uzp1    v3.8h, v22.8h, v23.8h
    rshrn   v16.8b, v0.8h, #7               // hi = (a + 64) >> 7
    rshrn2  v16.16b, v1.8h, #7
    rshrn   v17.8b, v2.8h, #7
    rshrn2  v17.16b, v3.8h, #7
    uzp1    v18.16b, v0.16b, v1.16b         // lo = a - 128 hi: the 7 low bits of a, the highest of them its sign
    uzp1    v19.16b, v2.16b, v3.16b
    shl     v18.16b, v18.16b, #1
    shl     v19.16b, v19.16b, #1
    sshr    v18.16b, v18.16b, #1
    sshr    v19.16b, v19.16b, #1
.endm
.macro WIDE_CONST
    movz    w9, #0xfc00
    movk    w9, #0x467e, lsl #16            // 16319.0
    fmov    s30, w9
    movz    w9, #0x4300, lsl #16            // 128.0
    fmov    s31, w9
    fdiv    s31, s31, s30
.endm

// k_quant_wide(src, nb, hi, scales, lo): the activation of a single token
FUNC k_quant_wide
    WIDE_CONST
1:  QUANT32_WIDE
    stp     q16, q17, [x2], #32
    stp     q18, q19, [x4], #32
    str     s4, [x3], #4
    subs    x1, x1, #1
    b.ne    1b
    ret

// k_quant_wide_sums(src, nb, hi, scales, lo, act_sum, sum16):
// 15-bit activation quant + precomputed per-32 (sum(hi)*scale) and per-16 (int32 sum(hi)) for K-quants & affine formats.
FUNC k_quant_wide_sums
    WIDE_CONST
1:  QUANT32_WIDE
    stp     q16, q17, [x2], #32
    stp     q18, q19, [x4], #32
    str     s4, [x3], #4
    saddlv  h20, v16.16b
    saddlv  h21, v17.16b
    smov    w10, v20.h[0]
    smov    w11, v21.h[0]
    stp     w10, w11, [x6], #8
    add     w10, w10, w11
    scvtf   s20, w10
    fmul    s20, s20, s4
    str     s20, [x5], #4
    subs    x1, x1, #1
    b.ne    1b
    ret

// k_quant_q8_sums(src, nb, hi, scales, act_sum, sum16):
// Fast 8-bit activation quant (skips lo halves) + precomputed act_sum[nb] & sum16[2*nb].
FUNC k_quant_q8_sums
    movz    w9, #0x42fe, lsl #16            // 127.0f
    fmov    s30, w9
    fmov    s31, #1.0
    fdiv    s31, s31, s30                   // 1.0f / 127.0f
1:  ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x0], #32
    ldp     q20, q21, [x0], #32
    ldp     q22, q23, [x0], #32
    fabs    v0.4s, v16.4s
    .irp    r, v17, v18, v19, v20, v21, v22, v23
    MAX_ABS \r
    .endr
    fmaxv   s0, v0.4s
    fdiv    s1, s30, s0
    fmul    s4, s0, s31
    .irp    r, v16, v17, v18, v19, v20, v21, v22, v23
    TO_CODES \r
    .endr
    sqxtn   v0.4h, v16.4s
    sqxtn2  v0.8h, v17.4s
    sqxtn   v1.4h, v18.4s
    sqxtn2  v1.8h, v19.4s
    sqxtn   v2.4h, v20.4s
    sqxtn2  v2.8h, v21.4s
    sqxtn   v3.4h, v22.4s
    sqxtn2  v3.8h, v23.4s
    sqxtn   v16.8b, v0.8h
    sqxtn2  v16.16b, v1.8h
    sqxtn   v17.8b, v2.8h
    sqxtn2  v17.16b, v3.8h
    stp     q16, q17, [x2], #32
    str     s4, [x3], #4
    saddlv  h20, v16.16b
    saddlv  h21, v17.16b
    smov    w10, v20.h[0]
    smov    w11, v21.h[0]
    stp     w10, w11, [x5], #8
    add     w10, w10, w11
    scvtf   s20, w10
    fmul    s20, s20, s4
    str     s20, [x4], #4
    subs    x1, x1, #1
    b.ne    1b
    ret

// Writes one token's column straight into the interleaved layout k_mm_2x8 reads: 8 codes of hi every 16 bytes, lo
// PACK_LO bytes further, and its scale twice in [s0 s1 s0 s1].
FUNC k_quant_pack
    WIDE_CONST
1:  QUANT32_WIDE
    add     x9, x2, #16
    add     x10, x2, #48
    str     d16, [x2]
    str     d17, [x2, #32]
    st1     {v16.d}[1], [x9]
    st1     {v17.d}[1], [x10]
    add     x11, x2, #PACK_LO
    add     x9, x9, #PACK_LO
    add     x10, x10, #PACK_LO
    str     d18, [x11]
    str     d19, [x11, #32]
    st1     {v18.d}[1], [x9]
    st1     {v19.d}[1], [x10]
    str     s4, [x3]
    str     s4, [x3, #8]
    add     x2, x2, #PACK_BLOCK
    add     x3, x3, #PACK_BLOCK
    subs    x1, x1, #1
    b.ne    1b
    ret

// k_dequant_row is implemented via FEAT_FP16 + FEAT_FHM in src/cpu/simd.c (+66.5%, bit-exact).

// ---------------------------------------------------------------- vector operations (n multiple of 16)

// s0 = sum of the squares of the \n values at \x, a multiple of 16. Eight chains of additions: with four, a sum of 4 values
// per cycle is all that the latency of fmla allows. Changes \x, \n, v0-v7, v16-v23.
.macro SUM_SQUARES x, n
    .irp    r, v0.4s, v1.4s, v2.4s, v3.4s, v4.4s, v5.4s, v6.4s, v7.4s
    movi    \r, #0
    .endr
    tbz     \n, #4, Lsquares\@
    ldp     q0, q1, [\x], #32               // an odd 16
    ldp     q2, q3, [\x], #32
    fmul    v0.4s, v0.4s, v0.4s
    fmul    v1.4s, v1.4s, v1.4s
    fmul    v2.4s, v2.4s, v2.4s
    fmul    v3.4s, v3.4s, v3.4s
    subs    \n, \n, #16
    b.eq    Lsquared\@
Lsquares\@:
    ldp     q16, q17, [\x], #32
    ldp     q18, q19, [\x], #32
    ldp     q20, q21, [\x], #32
    ldp     q22, q23, [\x], #32
    fmla    v0.4s, v16.4s, v16.4s
    fmla    v1.4s, v17.4s, v17.4s
    fmla    v2.4s, v18.4s, v18.4s
    fmla    v3.4s, v19.4s, v19.4s
    fmla    v4.4s, v20.4s, v20.4s
    fmla    v5.4s, v21.4s, v21.4s
    fmla    v6.4s, v22.4s, v22.4s
    fmla    v7.4s, v23.4s, v23.4s
    subs    \n, \n, #32
    b.ne    Lsquares\@
Lsquared\@:
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
.endm
.macro EPS6 s                               // 1e-6
    movz    w9, #0x37bd
    movk    w9, #0x3586, lsl #16
    fmov    \s, w9
.endm

FUNC k_rmsnorm                              // eps = 1e-6
    EPS6    s0
    b       _k_rmsnorm_eps

FUNC k_add
1:  ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    subs    x2, x2, #16
    b.ne    1b
    ret

FUNC k_to_f16
1:  ldp     q0, q1, [x1], #32
    ldp     q2, q3, [x1], #32
    fcvtn   v0.4h, v0.4s
    fcvtn2  v0.8h, v1.4s
    fcvtn   v2.4h, v2.4s
    fcvtn2  v2.8h, v3.4s
    stp     q0, q2, [x0], #32
    subs    x2, x2, #16
    b.ne    1b
    ret

// Rotates pairs (x[i], x[i+64]), the rotate_half convention.
FUNC k_rope
    add     x2, x0, #(HEAD_DIM * 2)
    add     x3, x1, #(HEAD_DIM * 2)
    mov     w4, #(HEAD_DIM / 16)
1:  ldp     q0, q1, [x0]
    ldp     q2, q3, [x2]
    ldp     q4, q5, [x1], #32               // cos
    ldp     q6, q7, [x3], #32               // sin
    fmul    v16.4s, v0.4s, v4.4s
    fmul    v17.4s, v1.4s, v5.4s
    fmul    v18.4s, v2.4s, v4.4s
    fmul    v19.4s, v3.4s, v5.4s
    fmls    v16.4s, v2.4s, v6.4s
    fmls    v17.4s, v3.4s, v7.4s
    fmla    v18.4s, v0.4s, v6.4s
    fmla    v19.4s, v1.4s, v7.4s
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x2], #32
    subs    w4, w4, #1
    b.ne    1b
    ret

// Index of the maximum, the first of them, any n >= 1. The largest value of every 1024 tells in which of these blocks to
// look for it. NaN are ignored; 0 when there is nothing else.
FUNC k_argmax
    movz    w9, #0xff80, lsl #16            // -inf
    fmov    s0, w9                          // best so far
    mov     x2, x0
    mov     x3, x1                          // values left
    mov     x4, x0                          // the block that holds the best
1:  mov     x5, #1024
    cmp     x3, x5
    csel    x5, x3, x5, lo
    sub     x3, x3, x5
    mov     x6, x2
    ld1r    {v1.4s}, [x2]
    mov     v2.16b, v1.16b
    mov     v3.16b, v1.16b
    mov     v4.16b, v1.16b
    subs    x5, x5, #16
    b.lo    3f
2:  ldp     q16, q17, [x2], #32
    ldp     q18, q19, [x2], #32
    fmaxnm  v1.4s, v1.4s, v16.4s
    fmaxnm  v2.4s, v2.4s, v17.4s
    fmaxnm  v3.4s, v3.4s, v18.4s
    fmaxnm  v4.4s, v4.4s, v19.4s
    subs    x5, x5, #16
    b.hs    2b
3:  fmaxnm  v1.4s, v1.4s, v2.4s
    fmaxnm  v3.4s, v3.4s, v4.4s
    fmaxnm  v1.4s, v1.4s, v3.4s
    fmaxnmv s1, v1.4s
    adds    x5, x5, #16                     // 0 to 15 at the end
    b.eq    5f
4:  ldr     s2, [x2], #4
    fmaxnm  s1, s1, s2
    subs    x5, x5, #1
    b.ne    4b
5:  fcmp    s1, s0
    fcsel   s0, s1, s0, gt
    csel    x4, x6, x4, gt
    cbnz    x3, 1b
    dup     v0.4s, v0.s[0]
    add     x5, x0, x1, lsl #2              // end
6:  add     x6, x4, #64
    cmp     x6, x5
    b.hi    8f
    ldp     q16, q17, [x4]
    ldp     q18, q19, [x4, #32]
    fcmeq   v16.4s, v16.4s, v0.4s
    fcmeq   v17.4s, v17.4s, v0.4s
    fcmeq   v18.4s, v18.4s, v0.4s
    fcmeq   v19.4s, v19.4s, v0.4s
    uzp1    v16.8h, v16.8h, v17.8h
    uzp1    v18.8h, v18.8h, v19.8h
    uzp1    v16.16b, v16.16b, v18.16b
    shrn    v16.8b, v16.8h, #4              // 4 bits per value
    fmov    x7, d16
    cbnz    x7, 7f
    mov     x4, x6
    b       6b
7:  rbit    x7, x7
    clz     x7, x7                          // 4 x lane
    sub     x4, x4, x0                      // 4 x index
    add     x0, x4, x7
    lsr     x0, x0, #2
    ret
8:  cmp     x4, x5                          // the last values one by one
    b.hs    9f
    ldr     s1, [x4], #4
    fcmp    s1, s0
    b.ne    8b
    sub     x0, x4, x0
    lsr     x0, x0, #2
    sub     x0, x0, #1
    ret
9:  mov     x0, #0                          // all NaN
    ret

// ---------------------------------------------------------------- exp, softmax, SwiGLU

.section __TEXT,__const
.p2align 4
.globl exp_const
exp_const:
    .float  1.44269504, 0.693359375, -2.12194440e-4, 0.0        // log2(e), ln2 high, ln2 low
    .float  0.00138888889, 0.00833333333, 0.0416666667, 0.166666667
    .float  88.0, -87.0, 0.5, 1.0
.globl fa_exp
fa_exp:                                     // log2(e), then 2^f - 1 - f = f (a1 + f (a2 + f (a3 + f a4))) for f in 0..1, see exp2.h
    .float  0.0, 0.0134266857, 1.44269504, 127.0
    .float  0.052242469, 0.241280213, -0.306955159, 0.0
EXPT_DATA exp_minus_const, -1.44269502, 0.693147182, -88.0, 87.0, -0.999999702, 0.499991477, -0.166676387, 0.0418981612, -0.00829027221
.text

// k_softmax is implemented in C NEON SIMD in src/cpu/simd.c (+23% via 4-way 16-float ILP, bit-exact).

// Fast Newton-Raphson vector reciprocal (24-bit exact FP32, fully pipelined on all NEON pipes; no fdiv stall!)
// For 2 independent denominators a, b -> r_a, r_b using scratch ta, tb.
.macro FRECP2 ra, rb, a, b, ta, tb
    frecpe  \ra\().4s, \a\().4s
    frecpe  \rb\().4s, \b\().4s
    frecps  \ta\().4s, \a\().4s, \ra\().4s
    frecps  \tb\().4s, \b\().4s, \rb\().4s
    fmul    \ra\().4s, \ra\().4s, \ta\().4s
    fmul    \rb\().4s, \rb\().4s, \tb\().4s
    frecps  \ta\().4s, \a\().4s, \ra\().4s
    frecps  \tb\().4s, \b\().4s, \rb\().4s
    fmul    \ra\().4s, \ra\().4s, \ta\().4s
    fmul    \rb\().4s, \rb\().4s, \tb\().4s
.endm
// Scalar rsqrt(x) via frsqrte + 2 Newton-Raphson steps (full 24-bit FP32 accuracy, ~9 cycles vs ~20 for fsqrt+fdiv)
.macro FRSQRT_S dst, x, t
    frsqrte \dst, \x
    fmul    \t, \dst, \dst
    frsqrts \t, \x, \t
    fmul    \dst, \dst, \t
    fmul    \t, \dst, \dst
    frsqrts \t, \x, \t
    fmul    \dst, \dst, \t
.endm

// \d = 1 + exp(-x). Two of them side by side leave less waiting in the processor than one after the other.
.macro ONE_EXPN d, x, k, p, t
    EXPT_CLAMP \t, \x
    EXPT    \t, \k, \p, \d
    fadd    \d\().4s, \k\().4s, v30.4s
    fmla    \d\().4s, \k\().4s, \p\().4s
.endm
// gate = silu(gate) * up, silu(x) = x / (1 + exp(-x)). n multiple of 8.
FUNC k_swiglu
    EXPT_LOAD exp_minus_const
1:  ldp     q0, q1, [x0]
    ONE_EXPN v2, v0, v4, v5, v6
    ONE_EXPN v3, v1, v7, v16, v17
    ldp     q18, q19, [x1], #32
    fmul    v0.4s, v0.4s, v18.4s
    fmul    v1.4s, v1.4s, v19.4s
    fdiv    v0.4s, v0.4s, v2.4s
    fdiv    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x0], #32
    subs    x2, x2, #8
    b.ne    1b
    ret

// x[i] *= sigmoid(g[i]). n multiple of 8. Leaves x0 past the end of x.
FUNC k_sigmoid_mul
    EXPT_LOAD exp_minus_const
1:  ldp     q0, q1, [x1], #32
    ONE_EXPN v2, v0, v4, v5, v6
    ONE_EXPN v3, v1, v7, v16, v17
    ldp     q18, q19, [x0]
    fdiv    v0.4s, v18.4s, v2.4s
    fdiv    v1.4s, v19.4s, v3.4s
    stp     q0, q1, [x0], #32
    subs    x2, x2, #8
    b.ne    1b
    ret

// k_rmsnorm_eps(dst, src, w, n, eps): n multiple of 16, w may be NULL (unit weights)
// Leaves in s0 what it multiplied src by: bare_finish needs it.
FUNC k_rmsnorm_eps
    fmov    s24, s0
    mov     x4, x1
    mov     x5, x3
    SUM_SQUARES x4, x5
    ucvtf   s1, x3
    fdiv    s0, s0, s1
    fadd    s1, s0, s24
    FRSQRT_S s0, s1, s2
    dup     v1.4s, v0.s[0]
    cbz     x2, 3f
    tbz     x3, #4, 2f
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    ldp     q16, q17, [x2], #32
    ldp     q18, q19, [x2], #32
    fmul    v4.4s, v4.4s, v1.4s
    fmul    v5.4s, v5.4s, v1.4s
    fmul    v6.4s, v6.4s, v1.4s
    fmul    v7.4s, v7.4s, v1.4s
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v17.4s
    fmul    v6.4s, v6.4s, v18.4s
    fmul    v7.4s, v7.4s, v19.4s
    stp     q4, q5, [x0], #32
    stp     q6, q7, [x0], #32
    subs    x3, x3, #16
    b.eq    4f
2:  ldp     q4, q5, [x1]
    ldp     q6, q7, [x1, #32]
    ldp     q16, q17, [x2]
    ldp     q18, q19, [x2, #32]
    fmul    v4.4s, v4.4s, v1.4s
    fmul    v5.4s, v5.4s, v1.4s
    fmul    v6.4s, v6.4s, v1.4s
    fmul    v7.4s, v7.4s, v1.4s
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v17.4s
    fmul    v6.4s, v6.4s, v18.4s
    fmul    v7.4s, v7.4s, v19.4s
    stp     q4, q5, [x0]
    stp     q6, q7, [x0, #32]
    ldp     q4, q5, [x1, #64]
    ldp     q6, q7, [x1, #96]
    add     x1, x1, #128
    ldp     q16, q17, [x2, #64]
    ldp     q18, q19, [x2, #96]
    add     x2, x2, #128
    fmul    v4.4s, v4.4s, v1.4s
    fmul    v5.4s, v5.4s, v1.4s
    fmul    v6.4s, v6.4s, v1.4s
    fmul    v7.4s, v7.4s, v1.4s
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v17.4s
    fmul    v6.4s, v6.4s, v18.4s
    fmul    v7.4s, v7.4s, v19.4s
    stp     q4, q5, [x0, #64]
    stp     q6, q7, [x0, #96]
    add     x0, x0, #128
    subs    x3, x3, #32
    b.ne    2b
4:  ret
3:  ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    fmul    v4.4s, v4.4s, v1.4s
    fmul    v5.4s, v5.4s, v1.4s
    fmul    v6.4s, v6.4s, v1.4s
    fmul    v7.4s, v7.4s, v1.4s
    stp     q4, q5, [x0], #32
    stp     q6, q7, [x0], #32
    subs    x3, x3, #16
    b.ne    3b
    ret

// k_rope_any(x, cos_sin, rot_dim): NEOX rotate_half pairs (x[i], x[i + rot/2]), rot_dim multiple of 16
FUNC k_rope_any
    add     x3, x0, x2, lsl #1
    add     x4, x1, x2, lsl #1
1:  ldp     q0, q1, [x0]
    ldp     q2, q3, [x3]
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x4], #32
    fmul    v16.4s, v0.4s, v4.4s
    fmul    v17.4s, v1.4s, v5.4s
    fmul    v18.4s, v2.4s, v4.4s
    fmul    v19.4s, v3.4s, v5.4s
    fmls    v16.4s, v2.4s, v6.4s
    fmls    v17.4s, v3.4s, v7.4s
    fmla    v18.4s, v0.4s, v6.4s
    fmla    v19.4s, v1.4s, v7.4s
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x3], #32
    subs    x2, x2, #16
    b.ne    1b
    ret

// k_rope_interleaved is implemented via FEAT_FCMA (vcmlaq_f32 / vcmlaq_rot90_f32) in src/cpu/simd.c (+168%, bit-exact).

// k_attn_scores_any and k_attn_mix_any are implemented in C NEON SIMD in src/cpu/simd.c (+17% / +27%).

// ---------------------------------------------------------------- attention over the fp16 cache

// out[i] = q . k[i]. 16-bit sums, as few as there are lanes, cost less precision than the fp16 cache itself.
FUNC k_attn_scores
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x0, #64]
    ldp     q22, q23, [x0, #96]
    ldp     q24, q25, [x0, #128]
    ldp     q26, q27, [x0, #160]
    ldp     q28, q29, [x0, #192]
    ldp     q30, q31, [x0, #224]
1:  ldp     q2, q3, [x1]                    // two chains of 8 products per lane: consecutive keys overlap
    ldp     q4, q5, [x1, #32]
    fmul    v0.8h, v2.8h, v16.8h
    fmul    v1.8h, v3.8h, v17.8h
    ldp     q6, q7, [x1, #64]
    fmla    v0.8h, v4.8h, v18.8h
    fmla    v1.8h, v5.8h, v19.8h
    ldp     q2, q3, [x1, #96]
    fmla    v0.8h, v6.8h, v20.8h
    fmla    v1.8h, v7.8h, v21.8h
    ldp     q4, q5, [x1, #128]
    fmla    v0.8h, v2.8h, v22.8h
    fmla    v1.8h, v3.8h, v23.8h
    ldp     q6, q7, [x1, #160]
    fmla    v0.8h, v4.8h, v24.8h
    fmla    v1.8h, v5.8h, v25.8h
    ldp     q2, q3, [x1, #192]
    fmla    v0.8h, v6.8h, v26.8h
    fmla    v1.8h, v7.8h, v27.8h
    ldp     q4, q5, [x1, #224]
    fmla    v0.8h, v2.8h, v28.8h
    fmla    v1.8h, v3.8h, v29.8h
    add     x1, x1, #(HEAD_DIM * 2)
    fmla    v0.8h, v4.8h, v30.8h
    fmla    v1.8h, v5.8h, v31.8h
    fcvtl   v2.4s, v0.4h
    fcvtl2  v3.4s, v0.8h
    fcvtl   v4.4s, v1.4h
    fcvtl2  v5.4s, v1.8h
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v2.4s, v2.4s, v4.4s
    faddp   v2.4s, v2.4s, v2.4s
    faddp   s2, v2.2s
    str     s2, [x3], #4
    subs    x2, x2, #1
    b.ne    1b
    ret

// out = sum a[i] * v[i], in two halves of 64 values so the accumulators stay in registers
FUNC k_attn_mix
    mov     x4, x3
    movi    v0.2d, #0
    mov     w6, #(HEAD_DIM / 8)
1:  stp     q0, q0, [x4], #32
    subs    w6, w6, #1
    b.ne    1b
2:  mov     x6, #32                         // 16-bit sums of 32 values at most, then 32 bits
    cmp     x2, x6
    csel    x6, x2, x6, lo
    sub     x2, x2, x6
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi    v\r\().2d, #0
    .endr
3:  ldr     s0, [x0], #4
    fcvt    h0, s0
    ldp     q1, q2, [x1]
    ldp     q3, q4, [x1, #32]
    ldp     q5, q6, [x1, #64]
    fmla    v16.8h, v1.8h, v0.h[0]
    fmla    v17.8h, v2.8h, v0.h[0]
    fmla    v18.8h, v3.8h, v0.h[0]
    fmla    v19.8h, v4.8h, v0.h[0]
    ldp     q1, q2, [x1, #96]
    ldp     q3, q4, [x1, #128]
    fmla    v20.8h, v5.8h, v0.h[0]
    fmla    v21.8h, v6.8h, v0.h[0]
    fmla    v22.8h, v1.8h, v0.h[0]
    fmla    v23.8h, v2.8h, v0.h[0]
    ldp     q5, q6, [x1, #160]
    ldp     q1, q2, [x1, #192]
    fmla    v24.8h, v3.8h, v0.h[0]
    fmla    v25.8h, v4.8h, v0.h[0]
    fmla    v26.8h, v5.8h, v0.h[0]
    fmla    v27.8h, v6.8h, v0.h[0]
    ldp     q3, q4, [x1, #224]
    add     x1, x1, #(HEAD_DIM * 2)
    fmla    v28.8h, v1.8h, v0.h[0]
    fmla    v29.8h, v2.8h, v0.h[0]
    fmla    v30.8h, v3.8h, v0.h[0]
    fmla    v31.8h, v4.8h, v0.h[0]
    subs    x6, x6, #1
    b.ne    3b
    mov     x4, x3
    .irp r, v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31
    ldp     q1, q2, [x4]
    fcvtl   v3.4s, \r\().4h
    fcvtl2  v4.4s, \r\().8h
    fadd    v1.4s, v1.4s, v3.4s
    fadd    v2.4s, v2.4s, v4.4s
    stp     q1, q2, [x4], #32
    .endr
    cbnz    x2, 2b
    ret

// ---------------------------------------------------------------- Gated Delta Net (Qwen3.5)

// k_conv4(p0, p1, p2, p3, w, n, out): out[i] = sum of pj[i] w[i][j], oldest token first
FUNC k_conv4
1:  ld4     {v0.4s-v3.4s}, [x4], #64
    ldr     q4, [x0], #16
    ldr     q5, [x1], #16
    ldr     q6, [x2], #16
    ldr     q7, [x3], #16
    fmul    v4.4s, v4.4s, v0.4s
    fmla    v4.4s, v5.4s, v1.4s
    fmla    v4.4s, v6.4s, v2.4s
    fmla    v4.4s, v7.4s, v3.4s
    str     q4, [x6], #16
    subs    x5, x5, #4
    b.ne    1b
    ret

// k_l2norm(x): 128 values, x / sqrt(x.x + 1e-6)
FUNC k_l2norm
    mov     x1, x0
    mov     x2, #128
    SUM_SQUARES x1, x2
    EPS6    s1
    fadd    s1, s0, s1
    FRSQRT_S s0, s1, s2
    dup     v0.4s, v0.s[0]
    mov     w2, #4
2:  ldp     q2, q3, [x0]
    ldp     q4, q5, [x0, #32]
    ldp     q6, q7, [x0, #64]
    ldp     q16, q17, [x0, #96]
    fmul    v2.4s, v2.4s, v0.4s
    fmul    v3.4s, v3.4s, v0.4s
    fmul    v4.4s, v4.4s, v0.4s
    fmul    v5.4s, v5.4s, v0.4s
    fmul    v6.4s, v6.4s, v0.4s
    fmul    v7.4s, v7.4s, v0.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v0.4s
    stp     q2, q3, [x0]
    stp     q4, q5, [x0, #32]
    stp     q6, q7, [x0, #64]
    stp     q16, q17, [x0, #96]
    add     x0, x0, #128
    subs    w2, w2, #1
    b.ne    2b
    ret


// k_rope64(x, cos_sin): rotates the pairs (x[i], x[i + 32]) of the first 64 values
FUNC k_rope64
    mov     w2, #4
    add     x3, x0, #128
    add     x4, x1, #128
1:  ldp     q0, q1, [x0]
    ldp     q2, q3, [x3]
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x4], #32
    fmul    v16.4s, v0.4s, v4.4s
    fmul    v17.4s, v1.4s, v5.4s
    fmul    v18.4s, v2.4s, v4.4s
    fmul    v19.4s, v3.4s, v5.4s
    fmls    v16.4s, v2.4s, v6.4s
    fmls    v17.4s, v3.4s, v7.4s
    fmla    v18.4s, v0.4s, v6.4s
    fmla    v19.4s, v1.4s, v7.4s
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x3], #32
    subs    w2, w2, #1
    b.ne    1b
    ret

.section __TEXT,__const
.p2align 4
log1p_const:
    .float  0.0909090909, 0.1111111111, 0.1428571429, 0.2000000000  // 1/11, 1/9, 1/7, 1/5
    .float  0.3333333333, 2.0, 0.0, 0.0                             // 1/3, 2.0
.text

// Pure NEON qwen35_gates(const float *ab, float *out, int64_t heads, const float *dt, const float *a):
//   out[i]         = exp(log1p(exp(ab[i] + dt[i])) * a[i])      (exact to <2e-7, zero libm calls!)
//   out[heads + i] = 1 / (1 + exp(-ab[heads + i]))
// Computes softplus(z) = max(z,0) + log1p(exp(-|z|)), with log1p(t) = 2y*(1 + y^2/3 + ... + y^10/11), y = t/(2+t) in [0,1/3].
.macro GDN_GATES_4
    fadd    v0.4s, v0.4s, v1.4s             // z = ab + dt
    movi    v4.4s, #0
    fmax    v5.4s, v0.4s, v4.4s             // m = max(z, 0)
    fabs    v0.4s, v0.4s
    fneg    v0.4s, v0.4s                    // u = -|z| <= 0
    EXPV    v0, v6, v7, v16                 // t = exp(-|z|) in [0, 1]
    dup     v17.4s, v31.s[1]                // 2.0
    fadd    v17.4s, v17.4s, v0.4s           // 2 + t
    fneg    v3.4s, v3.4s                    // -beta
    EXPV    v3, v6, v7, v16                 // exp(-beta)
    fadd    v3.4s, v3.4s, v30.4s            // 1 + exp(-beta)
    FRECP2  v18, v19, v17, v3, v6, v7       // v18 = 1/(2+t), v19 = sigmoid(beta)
    fmul    v0.4s, v0.4s, v18.4s            // y = t / (2 + t) in [0, 1/3]
    fmul    v4.4s, v0.4s, v0.4s             // y^2
    dup     v6.4s, v23.s[1]                 // 1/9
    fmla    v6.4s, v4.4s, v23.s[0]          // 1/9 + y^2/11
    dup     v7.4s, v23.s[2]                 // 1/7
    fmla    v7.4s, v6.4s, v4.4s
    dup     v6.4s, v23.s[3]                 // 1/5
    fmla    v6.4s, v7.4s, v4.4s
    dup     v7.4s, v31.s[0]                 // 1/3
    fmla    v7.4s, v6.4s, v4.4s
    mov     v6.16b, v30.16b                 // 1.0
    fmla    v6.4s, v7.4s, v4.4s
    fadd    v0.4s, v0.4s, v0.4s             // 2y
    fmla    v5.4s, v0.4s, v6.4s             // softplus(z) = m + log1p(t)
    fmul    v5.4s, v5.4s, v2.4s             // softplus(z) * a
    EXPV    v5, v6, v7, v16                 // exp(softplus(z) * a)
.endm

FUNC qwen35_gates
    EXP_CONST
    ADDR    x9, log1p_const
    ldp     q23, q31, [x9]
    add     x5, x0, x2, lsl #2              // &ab[heads]
    add     x6, x1, x2, lsl #2              // &out[heads]
    mov     x7, x2
    cmp     x7, #4
    b.lo    2f
1:  ldr     q0, [x0], #16
    ldr     q1, [x3], #16
    ldr     q2, [x4], #16
    ldr     q3, [x5], #16
    GDN_GATES_4
    str     q5, [x1], #16
    str     q19, [x6], #16
    sub     x7, x7, #4
    cmp     x7, #4
    b.hs    1b
2:  cbz     x7, 4f                          // tail (1..3 heads)
3:  ldr     s0, [x0], #4
    ldr     s1, [x3], #4
    ldr     s2, [x4], #4
    ldr     s3, [x5], #4
    GDN_GATES_4
    str     s5, [x1], #4
    str     s19, [x6], #4
    subs    x7, x7, #1
    b.ne    3b
4:  ret

// ---------------------------------------------------------------- Gemma & wide-head NEON kernels

FUNC k_scale
    dup     v0.4s, v0.s[0]
1:  ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    fmul    v1.4s, v1.4s, v0.4s
    fmul    v2.4s, v2.4s, v0.4s
    fmul    v3.4s, v3.4s, v0.4s
    fmul    v4.4s, v4.4s, v0.4s
    stp     q1, q2, [x0], #32
    stp     q3, q4, [x0], #32
    subs    x1, x1, #16
    b.ne    1b
    ret

FUNC k_mix
    dup     v0.4s, v0.s[0]
    dup     v1.4s, v1.s[0]
1:  ldp     q2, q3, [x0]
    ldp     q4, q5, [x0, #32]
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    fmul    v2.4s, v2.4s, v0.4s
    fmul    v3.4s, v3.4s, v0.4s
    fmul    v4.4s, v4.4s, v0.4s
    fmul    v5.4s, v5.4s, v0.4s
    fmla    v2.4s, v16.4s, v1.4s
    fmla    v3.4s, v17.4s, v1.4s
    fmla    v4.4s, v18.4s, v1.4s
    fmla    v5.4s, v19.4s, v1.4s
    stp     q2, q3, [x0], #32
    stp     q4, q5, [x0], #32
    subs    x2, x2, #16
    b.ne    1b
    ret

FUNC k_bf16_row
1:  ldp     q0, q2, [x0], #32
    shll2   v1.4s, v0.8h, #16
    shll    v0.4s, v0.4h, #16
    shll2   v3.4s, v2.8h, #16
    shll    v2.4s, v2.4h, #16
    stp     q0, q1, [x2], #32
    stp     q2, q3, [x2], #32
    subs    x1, x1, #16
    b.ne    1b
    ret

// Native FEAT_BF16 (bfcvt + bfdot) on M2+, with AdvSIMD shll + fmla fallback for M1.
#ifdef __ARM_FEATURE_BF16
.macro BF16_ROW lo, hi, w
    ldp     q16, q17, [\w], #32
    bfdot   \lo\().4s, v16.8h, v24.8h
    bfdot   \hi\().4s, v17.8h, v25.8h
.endm
FUNC k_bf16_dot4
    add     x5, x0, x1
    add     x6, x5, x1
    add     x7, x6, x1
    fmov    s28, s0
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
    movi    v\r\().4s, #0
    .endr
1:  prfm    pldl1strm, [x0, #256]
    prfm    pldl1strm, [x5, #256]
    prfm    pldl1strm, [x6, #256]
    prfm    pldl1strm, [x7, #256]
    ldp     q24, q25, [x2], #32
    ldp     q26, q27, [x2], #32
    bfcvtn  v24.4h, v24.4s
    bfcvtn2 v24.8h, v25.4s
    bfcvtn  v25.4h, v26.4s
    bfcvtn2 v25.8h, v27.4s
    BF16_ROW v0, v1, x0
    BF16_ROW v2, v3, x5
    BF16_ROW v4, v5, x6
    BF16_ROW v6, v7, x7
    subs    x3, x3, #16
    b.ne    1b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    faddp   v0.4s, v0.4s, v2.4s
    faddp   v4.4s, v4.4s, v6.4s
    faddp   v0.4s, v0.4s, v4.4s
    fmul    v0.4s, v0.4s, v28.s[0]
    str     q0, [x4]
    ret

// k_bf16_dot4x2(w, rb, x0, x1, cols, out0, out1, rows): 4 rows x 2 tokens in a single weight pass
.macro BF16_ROW2 a0, a1, b0, b1, w
    ldp     q16, q17, [\w], #32
    bfdot   \a0\().4s, v16.8h, v24.8h
    bfdot   \a1\().4s, v17.8h, v25.8h
    bfdot   \b0\().4s, v16.8h, v26.8h
    bfdot   \b1\().4s, v17.8h, v27.8h
.endm
FUNC k_bf16_dot4x2
    SAVE_D8_D15
2:  mov     x9, x0
    add     x10, x9, x1
    add     x11, x10, x1
    add     x12, x11, x1
    add     x0, x12, x1
    mov     x13, x2
    mov     x14, x3
    mov     x15, x4
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    movi    v\r\().4s, #0
    .endr
1:  prfm    pldl1strm, [x9, #256]
    prfm    pldl1strm, [x10, #256]
    prfm    pldl1strm, [x11, #256]
    prfm    pldl1strm, [x12, #256]
    ldp     q18, q19, [x13], #32
    ldp     q20, q21, [x13], #32
    bfcvtn  v24.4h, v18.4s
    bfcvtn2 v24.8h, v19.4s
    bfcvtn  v25.4h, v20.4s
    bfcvtn2 v25.8h, v21.4s
    ldp     q18, q19, [x14], #32
    ldp     q20, q21, [x14], #32
    bfcvtn  v26.4h, v18.4s
    bfcvtn2 v26.8h, v19.4s
    bfcvtn  v27.4h, v20.4s
    bfcvtn2 v27.8h, v21.4s
    BF16_ROW2 v0, v1, v8, v9, x9
    BF16_ROW2 v2, v3, v10, v11, x10
    BF16_ROW2 v4, v5, v12, v13, x11
    BF16_ROW2 v6, v7, v14, v15, x12
    subs    x15, x15, #16
    b.ne    1b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    faddp   v0.4s, v0.4s, v2.4s
    faddp   v4.4s, v4.4s, v6.4s
    faddp   v0.4s, v0.4s, v4.4s
    str     q0, [x5], #16
    fadd    v8.4s, v8.4s, v9.4s
    fadd    v10.4s, v10.4s, v11.4s
    fadd    v12.4s, v12.4s, v13.4s
    fadd    v14.4s, v14.4s, v15.4s
    faddp   v8.4s, v8.4s, v10.4s
    faddp   v12.4s, v12.4s, v14.4s
    faddp   v8.4s, v8.4s, v12.4s
    str     q8, [x6], #16
    subs    x7, x7, #4
    b.hi    2b
    LOAD_D8_D15
    ret
#else
.macro BF16_ROW_M1 lo, hi, w
    ldp     q16, q17, [\w], #32
    shll    v18.4s, v16.4h, #16
    shll2   v19.4s, v16.8h, #16
    shll    v20.4s, v17.4h, #16
    shll2   v21.4s, v17.8h, #16
    fmla    \lo\().4s, v18.4s, v24.4s
    fmla    \lo\().4s, v19.4s, v25.4s
    fmla    \hi\().4s, v20.4s, v26.4s
    fmla    \hi\().4s, v21.4s, v27.4s
.endm
FUNC k_bf16_dot4
    add     x5, x0, x1
    add     x6, x5, x1
    add     x7, x6, x1
    fmov    s28, s0
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7
    movi    v\r\().4s, #0
    .endr
1:  ldp     q24, q25, [x2], #32
    ldp     q26, q27, [x2], #32
    BF16_ROW_M1 v0, v1, x0
    BF16_ROW_M1 v2, v3, x5
    BF16_ROW_M1 v4, v5, x6
    BF16_ROW_M1 v6, v7, x7
    subs    x3, x3, #16
    b.ne    1b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    faddp   v0.4s, v0.4s, v2.4s
    faddp   v4.4s, v4.4s, v6.4s
    faddp   v0.4s, v0.4s, v4.4s
    fmul    v0.4s, v0.4s, v28.s[0]
    str     q0, [x4]
    ret

.macro BF16_ROW2_M1 a0, a1, b0, b1, w
    ldp     q16, q17, [\w], #32
    shll    v18.4s, v16.4h, #16
    shll2   v19.4s, v16.8h, #16
    shll    v20.4s, v17.4h, #16
    shll2   v21.4s, v17.8h, #16
    fmla    \a0\().4s, v18.4s, v24.4s
    fmla    \a0\().4s, v19.4s, v25.4s
    fmla    \a1\().4s, v20.4s, v26.4s
    fmla    \a1\().4s, v21.4s, v27.4s
    fmla    \b0\().4s, v18.4s, v28.4s
    fmla    \b0\().4s, v19.4s, v29.4s
    fmla    \b1\().4s, v20.4s, v30.4s
    fmla    \b1\().4s, v21.4s, v31.4s
.endm
FUNC k_bf16_dot4x2
    SAVE_D8_D15
2:  mov     x9, x0
    add     x10, x9, x1
    add     x11, x10, x1
    add     x12, x11, x1
    add     x0, x12, x1
    mov     x13, x2
    mov     x14, x3
    mov     x15, x4
    .irp r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    movi    v\r\().4s, #0
    .endr
1:  ldp     q24, q25, [x13], #32
    ldp     q26, q27, [x13], #32
    ldp     q28, q29, [x14], #32
    ldp     q30, q31, [x14], #32
    BF16_ROW2_M1 v0, v1, v8, v9, x9
    BF16_ROW2_M1 v2, v3, v10, v11, x10
    BF16_ROW2_M1 v4, v5, v12, v13, x11
    BF16_ROW2_M1 v6, v7, v14, v15, x12
    subs    x15, x15, #16
    b.ne    1b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    faddp   v0.4s, v0.4s, v2.4s
    faddp   v4.4s, v4.4s, v6.4s
    faddp   v0.4s, v0.4s, v4.4s
    str     q0, [x5], #16
    fadd    v8.4s, v8.4s, v9.4s
    fadd    v10.4s, v10.4s, v11.4s
    fadd    v12.4s, v12.4s, v13.4s
    fadd    v14.4s, v14.4s, v15.4s
    faddp   v8.4s, v8.4s, v10.4s
    faddp   v12.4s, v12.4s, v14.4s
    faddp   v8.4s, v8.4s, v12.4s
    str     q8, [x6], #16
    subs    x7, x7, #4
    b.hi    2b
    LOAD_D8_D15
    ret
#endif

FUNC k_add_norm                             // eps = 1e-6
    fmov    s28, s0
    mov     x4, x1
    mov     x5, x3
    SUM_SQUARES x4, x5
    fmov    s20, s28
    ucvtf   s1, x3
    fdiv    s0, s0, s1
    EPS6    s1
    fadd    s1, s0, s1
    FRSQRT_S s0, s1, s2
    fmul    s0, s20, s0                     // scale / rms
    dup     v1.4s, v0.s[0]
    dup     v2.4s, v20.s[0]
2:  ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    ldp     q16, q17, [x2], #32
    ldp     q18, q19, [x2], #32
    ldp     q24, q25, [x0]
    ldp     q26, q27, [x0, #32]
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v17.4s
    fmul    v6.4s, v6.4s, v18.4s
    fmul    v7.4s, v7.4s, v19.4s
    fmul    v24.4s, v24.4s, v2.4s
    fmul    v25.4s, v25.4s, v2.4s
    fmul    v26.4s, v26.4s, v2.4s
    fmul    v27.4s, v27.4s, v2.4s
    fmla    v24.4s, v4.4s, v1.4s
    fmla    v25.4s, v5.4s, v1.4s
    fmla    v26.4s, v6.4s, v1.4s
    fmla    v27.4s, v7.4s, v1.4s
    stp     q24, q25, [x0], #32
    stp     q26, q27, [x0], #32
    subs    x3, x3, #16
    b.ne    2b
    ret

.macro GELU_ARG d, x, t                     // \d = x (a + b x^2) = 2 z, gelu(x) = x (1 + tanh(z)) / 2 = x / (1 + exp(-2 z))
    fmul    \t\().4s, \x\().4s, \x\().4s
    mov     \d\().16b, v20.16b
    fmla    \d\().4s, \t\().4s, v21.4s
    fmul    \d\().4s, \d\().4s, \x\().4s
.endm
FUNC k_geglu
    EXPT_LOAD exp_minus_const
    movz    w9, #0x3fcc, lsl #16
    movk    w9, #0x422a
    dup     v20.4s, w9                      // 1.59576917 = 2 sqrt(2 / pi)
    movz    w9, #0x3d92, lsl #16
    movk    w9, #0x2279
    dup     v21.4s, w9                      // that times 0.044715
1:  ldp     q0, q1, [x0]
    GELU_ARG v18, v0, v4
    GELU_ARG v19, v1, v7
    ONE_EXPN v2, v18, v4, v5, v6
    ONE_EXPN v3, v19, v7, v16, v17
    ldp     q18, q19, [x1], #32
    fmul    v0.4s, v0.4s, v18.4s
    fmul    v1.4s, v1.4s, v19.4s
    fdiv    v0.4s, v0.4s, v2.4s
    fdiv    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x0], #32
    subs    x2, x2, #8
    b.ne    1b
    ret

FUNC k_softcap
    cmp     x1, #0
    b.le    3f
    fmov    s22, s0
    fmov    s1, #1.0
    fdiv    s23, s1, s0
    fadd    s23, s23, s23
    EXP_CONST
    fmov    v31.4s, #2.0
    movz    w9, #0xff80, lsl #16
    dup     v21.4s, w9
4:  mov     x3, x1                          // values to look at one vector after the other
    cmp     x1, #64
    b.lt    1f
    mov     x3, #64
    ldp     q0, q1, [x0]                    // most logits are -inf when a screen chose the others: 64 at a time
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    ldp     q16, q17, [x0, #128]
    ldp     q18, q19, [x0, #160]
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v4.4s, v4.4s, v5.4s
    fmax    v6.4s, v6.4s, v7.4s
    fmax    v16.4s, v16.4s, v17.4s
    fmax    v18.4s, v18.4s, v19.4s
    ldp     q1, q3, [x0, #192]
    ldp     q5, q7, [x0, #224]
    fmax    v0.4s, v0.4s, v2.4s
    fmax    v4.4s, v4.4s, v6.4s
    fmax    v16.4s, v16.4s, v18.4s
    fmax    v1.4s, v1.4s, v3.4s
    fmax    v5.4s, v5.4s, v7.4s
    fmax    v0.4s, v0.4s, v4.4s
    fmax    v1.4s, v1.4s, v5.4s
    fmax    v0.4s, v0.4s, v16.4s
    fmax    v0.4s, v0.4s, v1.4s
    fmaxv   s0, v0.4s
    fmov    w10, s0
    cmp     w10, w9
    b.ne    1f
    add     x0, x0, #256
    subs    x1, x1, #64
    b.gt    4b
    ret
1:  ldr     q0, [x0]
    fcmeq   v20.4s, v0.4s, v21.4s
    uminv   s1, v20.4s
    fmov    w10, s1
    cbnz    w10, 2f
    fmul    v1.4s, v0.4s, v23.s[0]
    EXPV    v1, v2, v3, v4
    fadd    v1.4s, v1.4s, v30.4s
    fdiv    v1.4s, v31.4s, v1.4s
    fsub    v1.4s, v30.4s, v1.4s
    fmul    v1.4s, v1.4s, v22.s[0]
    bit     v1.16b, v0.16b, v20.16b
    str     q1, [x0]
2:  add     x0, x0, #16
    sub     x1, x1, #4
    subs    x3, x3, #4
    b.gt    1b
    cmp     x1, #0
    b.gt    4b
3:  ret

FUNC k_ropeh
    b       _k_rope_any

// k_attn_scoresh is implemented via 4-key tiled FEAT_FHM in src/cpu/simd.c (+6.8%).

.macro ADD16 d0, d1, d2, d3, a, b
    fmlal   \d0\().4s, \a\().4h, v0.h[0]
    fmlal2  \d1\().4s, \a\().4h, v0.h[0]
    fmlal   \d2\().4s, \b\().4h, v0.h[0]
    fmlal2  \d3\().4s, \b\().4h, v0.h[0]
.endm
FUNC k_attn_addh
    lsl     x8, x4, #1
1:  mov     x5, x0
    mov     x6, x1
    mov     x7, x2
    ldp     q16, q17, [x3]
    ldp     q18, q19, [x3, #32]
    ldp     q20, q21, [x3, #64]
    ldp     q22, q23, [x3, #96]
    ldp     q24, q25, [x3, #128]
    ldp     q26, q27, [x3, #160]
    ldp     q28, q29, [x3, #192]
    ldp     q30, q31, [x3, #224]
2:  ldr     s0, [x5], #4
    fcvt    h0, s0
    ldp     q1, q2, [x6]
    ldp     q3, q4, [x6, #32]
    ldp     q5, q6, [x6, #64]
    ADD16   v16, v17, v18, v19, v1, v2
    ldp     q1, q2, [x6, #96]
    add     x6, x6, x8
    ADD16   v20, v21, v22, v23, v3, v4
    ADD16   v24, v25, v26, v27, v5, v6
    ADD16   v28, v29, v30, v31, v1, v2
    subs    x7, x7, #1
    b.ne    2b
    stp     q16, q17, [x3], #32
    stp     q18, q19, [x3], #32
    stp     q20, q21, [x3], #32
    stp     q22, q23, [x3], #32
    stp     q24, q25, [x3], #32
    stp     q26, q27, [x3], #32
    stp     q28, q29, [x3], #32
    stp     q30, q31, [x3], #32
    add     x1, x1, #128
    subs    x4, x4, #64
    b.ne    1b
    ret

// ---------------------------------------------------------------- FlashAttention-2 GQA (ARM64 NEON)
// void k_flash_attn_gqa(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out,
//                       int64_t G, int64_t head_dim, int64_t len, uint64_t ring_start,
//                       float scale, float cap)
//
// Tiled online-softmax FlashAttention-2 (B_c = 32 keys, zero O(n_ctx) scratch) with GQA KV-sharing:
//   - Processes Q-heads in chunks of 4, 2, or 1 sharing the same KV head: K and V are loaded ONCE per chunk.
//   - Handles any head_dim multiple of 32 (64, 96, 128, 256, 512), ring-buffer wrap, arbitrary scale, optional cap.
//   - Full FP32 accumulation (fmlal/fmlal2) and vectorized NEON EXPV online softmax.
//   - Never touches callee-saved vector registers d8-d15.
#define FA_Q      0
#define FA_K      8
#define FA_V      16
#define FA_O      24
#define FA_G      32
#define FA_H      40
#define FA_LEN    48
#define FA_RING   56
#define FA_START  64
#define FA_SCALE  72
#define FA_CAP    76
#define FA_GCNT   80
#define FA_TLEN   88
#define FA_SLOT   96
#define FA_REM    104
#define FA_M      112                       // float m[4]
#define FA_L      128                       // float l[4]
#define FA_ALPHA  144                       // float alpha[4]
#define FA_S      160                       // float S[4][32] = 512 B
#define FA_P      672                       // __fp16 P[32][4] = 256 B (transposed: 8 B/pos)
#define FA_W      928                       // __fp16 W[4][32] = 256 B: the same, one head after the other
#define FA_FRAME  1184

// Accumulators \a-\d += 16 values of the pair \x, \y times those of the pair \u, \v
.macro FA_DOT16 a, b, c, d, x, y, u, v
    fmlal   \a\().4s, \x\().4h, \u\().4h
    fmlal2  \b\().4s, \x\().4h, \u\().4h
    fmlal   \c\().4s, \y\().4h, \v\().4h
    fmlal2  \d\().4s, \y\().4h, \v\().4h
.endm
// Four products at a time have 16 accumulators, as many as fmlal can use (4 per cycle, 4 cycles each): the speed does
// not depend on how many keys fit in the processor's window, which matters from 256 values per head on.
.macro FA_ZERO16
    .irp    r, v0.4s, v1.4s, v2.4s, v3.4s, v4.4s, v5.4s, v6.4s, v7.4s
    movi    \r, #0
    .endr
    .irp    r, v16.4s, v17.4s, v18.4s, v19.4s, v20.4s, v21.4s, v22.4s, v23.4s
    movi    \r, #0
    .endr
.endm
.macro FA_SUM16                             // v0 = sums of v0-v3, v4-v7, v16-v19, v20-v23
    fadd    v0.4s, v0.4s, v1.4s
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
.endm
.macro FA_ONE_BY_4                          // 16 values at x24 times those at x0, x1, x2 and x3
    ldp     q24, q25, [x24], #32
    ldp     q26, q27, [x0], #32
    ldp     q28, q29, [x1], #32
    ldp     q30, q31, [x2], #32
    FA_DOT16 v0, v1, v2, v3, v24, v25, v26, v27
    ldp     q26, q27, [x3], #32
    FA_DOT16 v4, v5, v6, v7, v24, v25, v28, v29
    FA_DOT16 v16, v17, v18, v19, v24, v25, v30, v31
    FA_DOT16 v20, v21, v22, v23, v24, v25, v26, v27
.endm
.macro FA_TWO_BY_2                          // 16 values of the keys at x24 and x2 times those of the queries at x0 and x1
    ldp     q24, q25, [x24], #32
    ldp     q26, q27, [x2], #32
    ldp     q28, q29, [x0], #32
    ldp     q30, q31, [x1], #32
    FA_DOT16 v0, v1, v2, v3, v24, v25, v28, v29
    FA_DOT16 v4, v5, v6, v7, v26, v27, v28, v29
    FA_DOT16 v16, v17, v18, v19, v24, v25, v30, v31
    FA_DOT16 v20, v21, v22, v23, v26, v27, v30, v31
.endm

// 16 values of a position, in \x and \y, times lane \lane of the weights in v2
.macro FA_V16 d0, d1, d2, d3, x, y, lane
    fmlal   \d0\().4s, \x\().4h, v2.h[\lane]
    fmlal2  \d1\().4s, \x\().4h, v2.h[\lane]
    fmlal   \d2\().4s, \y\().4h, v2.h[\lane]
    fmlal2  \d3\().4s, \y\().4h, v2.h[\lane]
.endm
// The sums so far, when a tile raises the maximum: registers \regs times lane \lane of FA_ALPHA, in v3
.macro FA_RESCALE lane, a, b, c, d
    fmul    \a\().4s, \a\().4s, v3.s[\lane]
    fmul    \b\().4s, \b\().4s, v3.s[\lane]
    fmul    \c\().4s, \c\().4s, v3.s[\lane]
    fmul    \d\().4s, \d\().4s, v3.s[\lane]
.endm

FUNC k_flash_attn_gqa
    PROLOGUE
    sub     sp, sp, #FA_FRAME
    stp     x0, x1, [sp, #FA_Q]
    stp     x2, x3, [sp, #FA_V]
    stp     x4, x5, [sp, #FA_G]
    mov     w9, w7                          // first_slot = low 32 bits
    lsr     x10, x7, #32                    // ring       = high 32 bits
    stp     x6, x10, [sp, #FA_LEN]
    str     x9, [sp, #FA_START]
    stp     s0, s1, [sp, #FA_SCALE]

    // ---- 4, 2, or 1 Q-heads per pass
fa_group:
    ldr     x9, [sp, #FA_G]
    cbz     x9, fa_done
    mov     x10, #4
    cmp     x9, #4
    b.hs    1f
    mov     x10, #2
    cmp     x9, #2
    b.hs    1f
    mov     x10, #1
1:  str     x10, [sp, #FA_GCNT]

    // Zero O[0..g_cnt-1][0..H-1]
    ldr     x0, [sp, #FA_O]
    ldr     x1, [sp, #FA_H]
    mul     x1, x1, x10                     // total floats to zero (multiple of 32)
    movi    v0.4s, #0
2:  stp     q0, q0, [x0], #32
    stp     q0, q0, [x0], #32
    subs    x1, x1, #16
    b.ne    2b

    // Init m[0..3] = -inf, l[0..3] = 0.0, cur_slot = start, rem = len
    movz    w9, #0xff80, lsl #16
    dup     v1.4s, w9
    str     q1, [sp, #FA_M]
    str     q0, [sp, #FA_L]
    ldr     x9, [sp, #FA_START]
    ldr     x10, [sp, #FA_LEN]
    stp     x9, x10, [sp, #FA_SLOT]

    // ---- KV tile loop (B_c = 32 contiguous positions, ring-wrap aware)
fa_tile:
    ldp     x19, x20, [sp, #FA_SLOT]        // x19 = cur_slot, x20 = rem
    cbz     x20, fa_norm
    mov     x21, #32
    cmp     x20, x21
    csel    x21, x20, x21, lo               // t_len = min(32, rem)
    ldr     x9, [sp, #FA_RING]
    sub     x9, x9, x19                     // positions left before ring wrap
    cmp     x21, x9
    csel    x21, x9, x21, hi                // clamp to contiguous run
    str     x21, [sp, #FA_TLEN]

    // ---- Phase 1: Q . K^T -> FA_S[g][0..t_len-1]. Meanwhile the values of the same positions, x5 bytes from their keys,
    // come from memory: phase 3 reads them in slices across the positions, an order in which nothing would fetch them early.
    ldr     x22, [sp, #FA_H]                // head_dim
    lsl     x23, x22, #1                    // bytes per key
    ldp     x24, x5, [sp, #FA_K]
    sub     x5, x5, x24
    madd    x24, x19, x23, x24              // k_tile = K + cur_slot * h_bytes
    ldr     x25, [sp, #FA_Q]                // q0
    add     x26, sp, #FA_S                  // S cursor (advances by 4 bytes/key)
    mov     x27, x21                        // keys left
    ldr     x9, [sp, #FA_GCNT]
    cmp     x9, #4
    b.eq    fa_keys4
    cmp     x9, #2
    b.eq    fa_keys2

    // 1 query x 4 keys. The keys missing in the last four are read as the last one: their scores are not used.
    mov     x6, x24                         // first key
    sub     x9, x21, #1
    madd    x7, x9, x23, x24                // last key
1:  mov     x24, x25
    mov     x0, x6
    .irp    k, 1, 2, 3
    add     x6, x6, x23
    cmp     x6, x7
    csel    x\k, x6, x7, lo
    .endr
    add     x6, x6, x23
    prfm    pldl1strm, [x3, #512]
    FA_ZERO16
    mov     x4, x22
2:  prfm    pldl1keep, [x0, x5]
    prfm    pldl1keep, [x1, x5]
    prfm    pldl1keep, [x2, x5]
    prfm    pldl1keep, [x3, x5]
    FA_ONE_BY_4
    FA_ONE_BY_4
    subs    x4, x4, #32
    b.ne    2b
    FA_SUM16
    str     q0, [x26], #16
    subs    x27, x27, #4
    b.gt    1b
    b       fa_softmax

    // 2 queries x 2 keys. An odd last key is read twice.
fa_keys2:
    add     x28, x25, x23                   // q1
1:  prfm    pldl1strm, [x24, #512]
    add     x2, x24, x23
    cmp     x27, #1
    csel    x2, x24, x2, eq
    prfm    pldl1strm, [x2, #512]
    mov     x0, x25
    mov     x1, x28
    FA_ZERO16
    mov     x4, x22
2:  prfm    pldl1keep, [x24, x5]
    prfm    pldl1keep, [x2, x5]
    FA_TWO_BY_2
    FA_TWO_BY_2
    subs    x4, x4, #32
    b.ne    2b
    FA_SUM16                                // [q0 k0, q0 k1, q1 k0, q1 k1]
    add     x9, x26, #128
    str     d0, [x26], #8
    st1     {v0.d}[1], [x9]
    add     x24, x24, x23
    subs    x27, x27, #2
    b.gt    1b
    b       fa_softmax

    // 4 queries x 1 key
fa_keys4:
    add     x19, x25, x23                   // q1
    add     x20, x19, x23                   // q2
    add     x28, x20, x23                   // q3
1:  prfm    pldl1strm, [x24, #512]
    mov     x0, x25
    mov     x1, x19
    mov     x2, x20
    mov     x3, x28
    FA_ZERO16
    mov     x4, x22
2:  prfm    pldl1keep, [x24, x5]
    FA_ONE_BY_4
    FA_ONE_BY_4
    subs    x4, x4, #32
    b.ne    2b
    FA_SUM16                                // [dot0, dot1, dot2, dot3]
    mov     s1, v0.s[1]
    mov     s2, v0.s[2]
    mov     s3, v0.s[3]
    str     s1, [x26, #128]
    str     s2, [x26, #256]
    str     s3, [x26, #384]
    str     s0, [x26], #4
    subs    x27, x27, #1
    b.ne    1b

    // ---- Phase 2: Vectorized Online Softmax per head g = 0..g_cnt-1
    // Updates FA_M[g], FA_L[g], FA_ALPHA[g], and writes fp16 weights to FA_W[g], then transposed into FA_P[j][g].
fa_softmax:
    ldr     x21, [sp, #FA_TLEN]
    ldr     x22, [sp, #FA_GCNT]
    ldp     s31, s0, [sp, #FA_SCALE]
    fcmp    s0, #0.0
    b.eq    2f
    add     x0, sp, #FA_S                   // Optional softcap (Gemma 2)
    lsl     x1, x22, #5
    mov     x9, x1
    mov     x10, x0
1:  ldp     q1, q2, [x10]
    fmul    v1.4s, v1.4s, v31.s[0]
    fmul    v2.4s, v2.4s, v31.s[0]
    stp     q1, q2, [x10], #32
    subs    x9, x9, #8
    b.ne    1b
    bl      _k_softcap
    fmov    s31, #1.0
2:  FA_EXP_CONST
    fmul    s30, s31, v24.s[2]
    mov     v24.s[0], v30.s[0]              // scale log2(e)
    add     x24, sp, #FA_S
    add     x14, sp, #FA_M                  // m, then l and alpha, 16 bytes from one to the next
    add     x12, sp, #FA_W
fa_head:
    movz    w10, #0xff80, lsl #16           // Pad [t_len .. 31] with -inf
    mov     x11, x21
1:  cmp     x11, #32
    b.hs    2f
    str     w10, [x24, x11, lsl #2]
    add     x11, x11, #1
    b       1b
2:  ldp     q16, q17, [x24], #32
    ldp     q18, q19, [x24], #32
    ldp     q20, q21, [x24], #32
    ldp     q22, q23, [x24], #32
    fmax    v0.4s, v16.4s, v17.4s
    fmax    v1.4s, v18.4s, v19.4s
    fmax    v2.4s, v20.4s, v21.4s
    fmax    v3.4s, v22.4s, v23.4s
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v0.4s, v0.4s, v2.4s
    fmaxv   s0, v0.4s

    // m = max(m_old, tile), alpha = exp(m_old - m), weights = exp(S - m), l = l alpha + their sum
    ldr     s2, [x14]
    fmul    s0, s0, s31
    fmax    s0, s0, s2
    str     s0, [x14]
    fsub    s2, s2, s0
    mov     v29.16b, v28.16b
    fmls    v29.4s, v0.4s, v24.s[2]
    dup     v29.4s, v29.s[0]
    FA_EXP  v2, v28, v5, v6, v7, 2
    .irp    r, v16, v17, v18, v19, v20, v21, v22, v23
    FA_EXP  \r, v29, v5, v6, v7, 0
    .endr
    fadd    v0.4s, v16.4s, v17.4s
    fadd    v1.4s, v18.4s, v19.4s
    fadd    v3.4s, v20.4s, v21.4s
    fadd    v4.4s, v22.4s, v23.4s
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v3.4s, v3.4s, v4.4s
    fadd    v0.4s, v0.4s, v3.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    ldr     s5, [x14, #(FA_L - FA_M)]
    str     s2, [x14, #(FA_ALPHA - FA_M)]
    fmadd   s0, s5, s2, s0
    str     s0, [x14, #(FA_L - FA_M)]
    add     x14, x14, #4
    fcvtn   v16.4h, v16.4s
    fcvtn2  v16.8h, v17.4s
    fcvtn   v18.4h, v18.4s
    fcvtn2  v18.8h, v19.4s
    fcvtn   v20.4h, v20.4s
    fcvtn2  v20.8h, v21.4s
    fcvtn   v22.4h, v22.4s
    fcvtn2  v22.8h, v23.4s
    stp     q16, q18, [x12], #32
    stp     q20, q22, [x12], #32
    subs    x22, x22, #1
    b.ne    fa_head

    add     x11, sp, #FA_W                  // 4 rows of 32 weights -> 32 x 4, whatever the missing rows hold
    add     x12, sp, #FA_P
    mov     w13, #4
1:  ldr     q0, [x11]
    ldr     q1, [x11, #64]
    ldr     q2, [x11, #128]
    ldr     q3, [x11, #192]
    add     x11, x11, #16
    st4     {v0.8h-v3.8h}, [x12], #64
    subs    w13, w13, #1
    b.ne    1b

    // ---- Phase 3: O[g] = O[g] * alpha[g] + sum_j P_f16[j][g] * V[j], V loaded once for all the heads
    ldr     x19, [sp, #FA_SLOT]
    ldr     x21, [sp, #FA_TLEN]
    ldr     x22, [sp, #FA_H]                // head_dim
    lsl     x23, x22, #1                    // v_stride (bytes per pos = H * 2)
    lsl     x24, x22, #2                    // o_stride (bytes per head = H * 4)
    ldr     x25, [sp, #FA_V]
    madd    x25, x19, x23, x25              // v_tile = V + cur_slot * v_stride
    ldr     x26, [sp, #FA_O]                // o0
    mov     x27, x22                        // values left
    ldr     x9, [sp, #FA_GCNT]
    cmp     x9, #4
    b.eq    fa_values4
    cmp     x9, #2
    b.eq    fa_values2

    // 1 head: slices of 64 values, then 32 if they are left
1:  ldr     q3, [sp, #FA_ALPHA]
    mov     x0, x25                         // v cursor
    add     x1, sp, #FA_P                   // p cursor
    mov     x2, x21                         // t_len
    ldp     q16, q17, [x26]
    ldp     q18, q19, [x26, #32]
    ldp     q20, q21, [x26, #64]
    ldp     q22, q23, [x26, #96]
    FA_RESCALE 0, v16, v17, v18, v19
    FA_RESCALE 0, v20, v21, v22, v23
    cmp     x27, #64
    b.lo    3f
    ldp     q24, q25, [x26, #128]
    ldp     q26, q27, [x26, #160]
    ldp     q28, q29, [x26, #192]
    ldp     q30, q31, [x26, #224]
    FA_RESCALE 0, v24, v25, v26, v27
    FA_RESCALE 0, v28, v29, v30, v31
2:  ldp     q0, q1, [x0]
    ldp     q3, q4, [x0, #32]
    ldp     q5, q6, [x0, #64]
    ldr     h2, [x1], #8
    FA_V16  v16, v17, v18, v19, v0, v1, 0
    ldp     q0, q1, [x0, #96]
    add     x0, x0, x23
    FA_V16  v20, v21, v22, v23, v3, v4, 0
    FA_V16  v24, v25, v26, v27, v5, v6, 0
    FA_V16  v28, v29, v30, v31, v0, v1, 0
    subs    x2, x2, #1
    b.ne    2b
    stp     q16, q17, [x26], #32
    stp     q18, q19, [x26], #32
    stp     q20, q21, [x26], #32
    stp     q22, q23, [x26], #32
    stp     q24, q25, [x26], #32
    stp     q26, q27, [x26], #32
    stp     q28, q29, [x26], #32
    stp     q30, q31, [x26], #32
    add     x25, x25, #128
    subs    x27, x27, #64
    b.ne    1b
    b       fa_next
3:  ldp     q0, q1, [x0]
    ldp     q3, q4, [x0, #32]
    add     x0, x0, x23
    ldr     h2, [x1], #8
    FA_V16  v16, v17, v18, v19, v0, v1, 0
    FA_V16  v20, v21, v22, v23, v3, v4, 0
    subs    x2, x2, #1
    b.ne    3b
    stp     q16, q17, [x26]
    stp     q18, q19, [x26, #32]
    stp     q20, q21, [x26, #64]
    stp     q22, q23, [x26, #96]
    b       fa_next

    // 2 heads: slices of 32 values
fa_values2:
    add     x28, x26, x24                   // o1
1:  ldr     q3, [sp, #FA_ALPHA]
    ldp     q16, q17, [x26]
    ldp     q18, q19, [x26, #32]
    ldp     q20, q21, [x26, #64]
    ldp     q22, q23, [x26, #96]
    ldp     q24, q25, [x28]
    ldp     q26, q27, [x28, #32]
    ldp     q28, q29, [x28, #64]
    ldp     q30, q31, [x28, #96]
    FA_RESCALE 0, v16, v17, v18, v19
    FA_RESCALE 0, v20, v21, v22, v23
    FA_RESCALE 1, v24, v25, v26, v27
    FA_RESCALE 1, v28, v29, v30, v31
    mov     x0, x25
    add     x1, sp, #FA_P
    mov     x2, x21
2:  ldp     q0, q1, [x0]
    ldp     q3, q4, [x0, #32]
    add     x0, x0, x23
    ldr     s2, [x1], #8                    // [p0, p1]
    FA_V16  v16, v17, v18, v19, v0, v1, 0
    FA_V16  v20, v21, v22, v23, v3, v4, 0
    FA_V16  v24, v25, v26, v27, v0, v1, 1
    FA_V16  v28, v29, v30, v31, v3, v4, 1
    subs    x2, x2, #1
    b.ne    2b
    stp     q16, q17, [x26], #32
    stp     q18, q19, [x26], #32
    stp     q20, q21, [x26], #32
    stp     q22, q23, [x26], #32
    stp     q24, q25, [x28], #32
    stp     q26, q27, [x28], #32
    stp     q28, q29, [x28], #32
    stp     q30, q31, [x28], #32
    add     x25, x25, #64
    subs    x27, x27, #32
    b.ne    1b
    b       fa_next

    // 4 heads: slices of 16 values
fa_values4:
    add     x19, x26, x24                   // o1
    add     x20, x19, x24                   // o2
    add     x28, x20, x24                   // o3
1:  ldr     q3, [sp, #FA_ALPHA]
    ldp     q16, q17, [x26]
    ldp     q18, q19, [x26, #32]
    ldp     q20, q21, [x19]
    ldp     q22, q23, [x19, #32]
    ldp     q24, q25, [x20]
    ldp     q26, q27, [x20, #32]
    ldp     q28, q29, [x28]
    ldp     q30, q31, [x28, #32]
    FA_RESCALE 0, v16, v17, v18, v19
    FA_RESCALE 1, v20, v21, v22, v23
    FA_RESCALE 2, v24, v25, v26, v27
    FA_RESCALE 3, v28, v29, v30, v31
    mov     x0, x25
    add     x1, sp, #FA_P
    mov     x2, x21
2:  ldp     q0, q1, [x0]
    add     x0, x0, x23
    ldr     d2, [x1], #8                    // [p0, p1, p2, p3]
    FA_V16  v16, v17, v18, v19, v0, v1, 0
    FA_V16  v20, v21, v22, v23, v0, v1, 1
    FA_V16  v24, v25, v26, v27, v0, v1, 2
    FA_V16  v28, v29, v30, v31, v0, v1, 3
    subs    x2, x2, #1
    b.ne    2b
    stp     q16, q17, [x26], #32
    stp     q18, q19, [x26], #32
    stp     q20, q21, [x19], #32
    stp     q22, q23, [x19], #32
    stp     q24, q25, [x20], #32
    stp     q26, q27, [x20], #32
    stp     q28, q29, [x28], #32
    stp     q30, q31, [x28], #32
    add     x25, x25, #32
    subs    x27, x27, #16
    b.ne    1b

fa_next:
    ldp     x19, x20, [sp, #FA_SLOT]        // cur_slot, rem
    ldr     x21, [sp, #FA_TLEN]
    ldr     x9, [sp, #FA_RING]
    add     x19, x19, x21
    cmp     x19, x9
    csel    x19, xzr, x19, hs               // wrap around ring
    sub     x20, x20, x21
    stp     x19, x20, [sp, #FA_SLOT]
    b       fa_tile

    // ---- Phase 4: Final normalization O[g] *= 1.0f / l[g]
fa_norm:
    ldr     x22, [sp, #FA_GCNT]
    ldr     x24, [sp, #FA_H]
    ldr     x0, [sp, #FA_O]
    mov     x23, #0
1:  add     x14, sp, #FA_L
    ldr     s0, [x14, x23, lsl #2]
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    mov     x1, x24
2:  ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    fmul    v1.4s, v1.4s, v0.s[0]
    fmul    v2.4s, v2.4s, v0.s[0]
    fmul    v3.4s, v3.4s, v0.s[0]
    fmul    v4.4s, v4.4s, v0.s[0]
    stp     q1, q2, [x0], #32
    stp     q3, q4, [x0], #32
    subs    x1, x1, #16
    b.ne    2b
    add     x23, x23, #1
    cmp     x23, x22
    b.lo    1b

    // Advance Q, O, G_rem to next GQA chunk
    ldr     x9, [sp, #FA_G]
    sub     x9, x9, x22
    str     x9, [sp, #FA_G]
    str     x0, [sp, #FA_O]                 // the end of these heads
    mul     x10, x22, x24
    ldr     x11, [sp, #FA_Q]
    add     x11, x11, x10, lsl #1
    str     x11, [sp, #FA_Q]
    b       fa_group

fa_done:
    add     sp, sp, #FA_FRAME
    EPILOGUE
