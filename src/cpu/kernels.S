// NEON kernels (ARMv8.6: dotprod, i8mm, fp16, fp16fml). Contracts are in bare.h.
#include "asm.h"
#include "exp.h"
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
    movi    v0.4s, #0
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
    ldur    q16, [x0, #2]
    ldur    q17, [x0, #18]
    ldur    q18, [x0, #36]
    ldur    q19, [x0, #52]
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
    ldur    q16, [x0, #70]
    ldur    q17, [x0, #86]
    ldur    q18, [x0, #104]
    ldur    q19, [x0, #120]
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
    mov     s25, v24.s[1]
    mov     s5,  v4.s[1]
    mov     s26, v24.s[2]
    mov     s6,  v4.s[2]
    mov     s27, v24.s[3]
    mov     s7,  v4.s[3]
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
.text

// k_softmax is implemented in C NEON SIMD in src/cpu/simd.c (+23% via 4-way 16-float ILP, bit-exact).

// gate = silu(gate) * up, silu(x) = x / (1 + exp(-x)). n multiple of 8.
FUNC k_swiglu
    EXP_CONST
    EXPN_CONST
1:  ldp     q0, q1, [x0]
    mov     v2.16b, v0.16b
    mov     v3.16b, v1.16b
    EXPN    v2, v4, v5, v6
    EXPN    v3, v7, v16, v17
    ldp     q18, q19, [x1], #32
    fadd    v2.4s, v2.4s, v30.4s
    fadd    v3.4s, v3.4s, v30.4s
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
    EXP_CONST
    EXPN_CONST
1:  ldp     q2, q3, [x1], #32
    EXPN    v2, v4, v5, v6
    EXPN    v3, v7, v16, v17
    ldp     q18, q19, [x0]
    fadd    v2.4s, v2.4s, v30.4s
    fadd    v3.4s, v3.4s, v30.4s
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
    fadd    s0, s0, s24
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    cbz     x2, 3f
2:  ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    ldp     q16, q17, [x2], #32
    ldp     q18, q19, [x2], #32
    fmul    v4.4s, v4.4s, v0.s[0]
    fmul    v5.4s, v5.4s, v0.s[0]
    fmul    v6.4s, v6.4s, v0.s[0]
    fmul    v7.4s, v7.4s, v0.s[0]
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v17.4s
    fmul    v6.4s, v6.4s, v18.4s
    fmul    v7.4s, v7.4s, v19.4s
    stp     q4, q5, [x0], #32
    stp     q6, q7, [x0], #32
    subs    x3, x3, #16
    b.ne    2b
    ret
3:  ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    fmul    v4.4s, v4.4s, v0.s[0]
    fmul    v5.4s, v5.4s, v0.s[0]
    fmul    v6.4s, v6.4s, v0.s[0]
    fmul    v7.4s, v7.4s, v0.s[0]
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
    fadd    s0, s0, s1
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    mov     w2, #16
2:  ldp     q2, q3, [x0]
    fmul    v2.4s, v2.4s, v0.s[0]
    fmul    v3.4s, v3.4s, v0.s[0]
    stp     q2, q3, [x0], #32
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

// void qwen35_gates(const float *ab, float *out, int64_t heads, const float *dt, const float *a)
FUNC qwen35_gates
    PROLOGUE
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x24, #0
1:  ldr     s0, [x19, x24, lsl #2]
    ldr     s1, [x22, x24, lsl #2]
    fadd    s0, s0, s1
    fcvt    d0, s0
    bl      _exp
    bl      _log1p
    ldr     s1, [x23, x24, lsl #2]
    fcvt    d1, s1
    fmul    d0, d0, d1
    bl      _exp
    fcvt    s0, d0
    str     s0, [x20, x24, lsl #2]
    add     x25, x24, x21
    ldr     s0, [x19, x25, lsl #2]
    fcvt    d0, s0
    fneg    d0, d0
    bl      _exp
    fmov    d1, #1.0
    fadd    d0, d0, d1
    fdiv    d0, d1, d0
    fcvt    s0, d0
    str     s0, [x20, x25, lsl #2]
    add     x24, x24, #1
    cmp     x24, x21
    b.lo    1b
    EPILOGUE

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

.macro BF16_ROW lo, hi, w
    ldp     q16, q17, [\w], #32
    shll    v18.4s, v16.4h, #16
    shll2   v19.4s, v16.8h, #16
    shll    v20.4s, v17.4h, #16
    shll2   v21.4s, v17.8h, #16
    fmla    \lo\().4s, v18.4s, v24.4s
    fmla    \hi\().4s, v19.4s, v25.4s
    fmla    \lo\().4s, v20.4s, v26.4s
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

FUNC k_add_norm                             // eps = 1e-6
    fmov    s28, s0
    mov     x4, x1
    mov     x5, x3
    SUM_SQUARES x4, x5
    fmov    s20, s28
    ucvtf   s1, x3
    fdiv    s0, s0, s1
    EPS6    s1
    fadd    s0, s0, s1
    fsqrt   s0, s0
    fdiv    s0, s20, s0                     // scale / rms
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
    fmul    v24.4s, v24.4s, v20.s[0]
    fmul    v25.4s, v25.4s, v20.s[0]
    fmul    v26.4s, v26.4s, v20.s[0]
    fmul    v27.4s, v27.4s, v20.s[0]
    fmla    v24.4s, v4.4s, v0.s[0]
    fmla    v25.4s, v5.4s, v0.s[0]
    fmla    v26.4s, v6.4s, v0.s[0]
    fmla    v27.4s, v7.4s, v0.s[0]
    stp     q24, q25, [x0], #32
    stp     q26, q27, [x0], #32
    subs    x3, x3, #16
    b.ne    2b
    ret

.section __TEXT,__const
.p2align 4
gelu_const:
    .float  1.5957691216, 0.044715, 0.0, 0.0
.text

.macro GELU_ARG d, x                       // changes v4, v5
    fmul    v4.4s, \x\().4s, \x\().4s
    mov     v5.16b, v30.16b
    fmla    v5.4s, v4.4s, v31.s[1]
    fmul    v4.4s, \x\().4s, v31.s[0]
    fmul    \d\().4s, v5.4s, v4.4s
.endm

FUNC k_geglu
    EXP_CONST
    ADDR    x9, gelu_const
    ldr     q31, [x9]
    EXPN_CONST
1:  ldp     q0, q1, [x0]
    GELU_ARG v2, v0
    GELU_ARG v3, v1
    EXPN    v2, v4, v5, v6
    EXPN    v3, v7, v16, v17
    ldp     q18, q19, [x1], #32
    fadd    v2.4s, v2.4s, v30.4s
    fadd    v3.4s, v3.4s, v30.4s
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
    EXP_CONST                               // v24-v30; k_softcap sets the same
    ldr     x21, [sp, #FA_TLEN]
    ldr     x22, [sp, #FA_GCNT]
    mov     x23, #0                         // g
fa_head:
    add     x24, sp, #FA_S
    add     x24, x24, x23, lsl #7           // s_ptr = FA_S + g * 128
    // Pad [t_len .. 31] with -inf
    movz    w10, #0xff80, lsl #16
    mov     x11, x21
1:  cmp     x11, #32
    b.hs    2f
    str     w10, [x24, x11, lsl #2]
    add     x11, x11, #1
    b       1b
2:  ldp     s1, s2, [sp, #FA_SCALE]
    ldp     q16, q17, [x24]
    ldp     q18, q19, [x24, #32]
    ldp     q20, q21, [x24, #64]
    ldp     q22, q23, [x24, #96]
    .irp    r, 16, 17, 18, 19, 20, 21, 22, 23
    fmul    v\r\().4s, v\r\().4s, v1.s[0]
    .endr
    // Optional softcap (Gemma 2)
    fcmp    s2, #0.0
    b.eq    3f
    stp     q16, q17, [x24]
    stp     q18, q19, [x24, #32]
    stp     q20, q21, [x24, #64]
    stp     q22, q23, [x24, #96]
    fmov    s0, s2
    mov     x0, x24
    mov     x1, #32
    bl      _k_softcap
    ldp     q16, q17, [x24]
    ldp     q18, q19, [x24, #32]
    ldp     q20, q21, [x24, #64]
    ldp     q22, q23, [x24, #96]
3:  fmax    v0.4s, v16.4s, v17.4s
    fmax    v1.4s, v18.4s, v19.4s
    fmax    v2.4s, v20.4s, v21.4s
    fmax    v3.4s, v22.4s, v23.4s
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v0.4s, v0.4s, v2.4s
    fmaxv   s1, v0.4s                       // s1 = m_tile

    // Online max update + alpha = exp(m_old - m_new)
    add     x14, sp, #FA_M
    ldr     s2, [x14, x23, lsl #2]          // m_old
    fmax    s3, s2, s1                      // m_new
    str     s3, [x14, x23, lsl #2]
    fcmp    s2, s3
    b.eq    3f                              // m_old == m_new -> alpha = 1.0
    fmov    w15, s2
    movz    w10, #0xff80, lsl #16
    cmp     w15, w10
    b.eq    4f                              // m_old == -inf (first tile) -> alpha = 0.0
    fsub    s4, s2, s3                      // m_old - m_new < 0
    dup     v4.4s, v4.s[0]
    EXPV    v4, v5, v6, v7                  // s4 = exp(m_old - m_new)
    b       5f
3:  fmov    s4, #1.0
    b       5f
4:  movi    d4, #0
5:  add     x14, sp, #FA_ALPHA
    str     s4, [x14, x23, lsl #2]

    // P = exp(S - m_new) as fp16, and its sum l_tile
    dup     v31.4s, v3.s[0]                 // m_new
    .irp    r, v16, v17, v18, v19, v20, v21, v22, v23
    fsub    \r\().4s, \r\().4s, v31.4s
    EXPV    \r, v5, v6, v7
    .endr
    fadd    v0.4s, v16.4s, v17.4s
    fadd    v1.4s, v18.4s, v19.4s
    fadd    v2.4s, v20.4s, v21.4s
    fadd    v3.4s, v22.4s, v23.4s
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    add     x14, sp, #FA_L
    ldr     s5, [x14, x23, lsl #2]
    fmadd   s0, s5, s4, s0                  // l[g] = l[g] * alpha + l_tile
    str     s0, [x14, x23, lsl #2]
    fcvtn   v16.4h, v16.4s
    fcvtn2  v16.8h, v17.4s
    fcvtn   v18.4h, v18.4s
    fcvtn2  v18.8h, v19.4s
    fcvtn   v20.4h, v20.4s
    fcvtn2  v20.8h, v21.4s
    fcvtn   v22.4h, v22.4s
    fcvtn2  v22.8h, v23.4s
    add     x12, sp, #FA_W
    add     x12, x12, x23, lsl #6
    stp     q16, q18, [x12]
    stp     q20, q22, [x12, #32]
    add     x23, x23, #1
    cmp     x23, x22
    b.lo    fa_head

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
