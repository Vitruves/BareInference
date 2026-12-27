// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Unified .bare Apple M3 native hardware tile kernels (100% pure hand-written ARM64 NEON / i8mm assembly).
// Covers all 10 precision families (B2, B3, B4, B4A, B4I, B4M, B5, B6, B8, B16) for all 20 GGML quantizations.
#include "gguf.h"
#include "bare.h"

.text

// Stub decoder in type_table for tiled formats (never called as a 1D row vector)
FUNC k_dequant_b_stub
    STR     x0, "cannot dequantize a tiled .bare matrix as a 1D vector"
    b       _bare_fail

// ---------------------------------------------------------------- NEON affine Q4_1 row quantizer
// void k_quant_q4_1_row(const float *src, int64_t n_cols, uint8_t *dst): n_cols multiple of 32
// Output per 32 values (20 bytes): { fp16 d, fp16 min, u8 qs[16] } with lo=0..15, hi=16..31.
FUNC k_quant_q4_1_row
    lsr     x1, x1, #5
    movi    v26.4s, #0
    movz    w10, #0x4170, lsl #16           // 15.0f
    dup     v27.4s, w10
    fmov    s31, s27                        // 15.0f
1:  ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x0], #32
    ldp     q20, q21, [x0], #32
    ldp     q22, q23, [x0], #32
    fmaxnm  v0.4s, v16.4s, v17.4s
    fmaxnm  v1.4s, v18.4s, v19.4s
    fmaxnm  v2.4s, v20.4s, v21.4s
    fmaxnm  v3.4s, v22.4s, v23.4s
    fmaxnm  v0.4s, v0.4s, v1.4s
    fmaxnm  v2.4s, v2.4s, v3.4s
    fmaxnm  v0.4s, v0.4s, v2.4s
    fmaxnmv s0, v0.4s                       // max
    fminnm  v4.4s, v16.4s, v17.4s
    fminnm  v5.4s, v18.4s, v19.4s
    fminnm  v6.4s, v20.4s, v21.4s
    fminnm  v7.4s, v22.4s, v23.4s
    fminnm  v4.4s, v4.4s, v5.4s
    fminnm  v6.4s, v6.4s, v7.4s
    fminnm  v4.4s, v4.4s, v6.4s
    fminnmv s4, v4.4s                       // min
    fsub    s1, s0, s4                      // max - min
    fdiv    s1, s1, s31                     // d = (max - min) / 15.0f
    fcmp    s1, #0.0
    fmov    s2, #1.0
    fdiv    s2, s2, s1
    fmov    s3, wzr
    fcsel   s2, s3, s2, eq                  // id = d ? 1/d : 0
    fcvt    h1, s1
    fcvt    h5, s4
    str     h1, [x2], #2
    str     h5, [x2], #2
    fcvt    s4, h5                          // use exact stored fp16 min for rounding
    dup     v28.4s, v4.s[0]
.macro Q41_R r
    fsub    \r\().4s, \r\().4s, v28.4s
    fmul    \r\().4s, \r\().4s, v2.s[0]
    frintn  \r\().4s, \r\().4s
    fmax    \r\().4s, \r\().4s, v26.4s
    fmin    \r\().4s, \r\().4s, v27.4s
    fcvtzs  \r\().4s, \r\().4s
.endm
    Q41_R   v16
    Q41_R   v17
    Q41_R   v18
    Q41_R   v19
    Q41_R   v20
    Q41_R   v21
    Q41_R   v22
    Q41_R   v23
    xtn     v16.4h, v16.4s
    xtn2    v16.8h, v17.4s
    xtn     v18.4h, v18.4s
    xtn2    v18.8h, v19.4s
    xtn     v16.8b, v16.8h
    xtn2    v16.16b, v18.8h
    xtn     v20.4h, v20.4s
    xtn2    v20.8h, v21.4s
    xtn     v22.4h, v22.4s
    xtn2    v22.8h, v23.4s
    xtn     v20.8b, v20.8h
    xtn2    v20.16b, v22.8h
    shl     v20.16b, v20.16b, #4
    orr     v16.16b, v16.16b, v20.16b
    str     q16, [x2], #16
    subs    x1, x1, #1
    b.ne    1b
    ret

// ---------------------------------------------------------------- NEON tile packers (1..32 rows -> nb blocks)
// k_b8_pack_q8, k_b4_pack_q4, k_b4a_pack_q4_1, k_bp4_pack_q4 live in src/cpu/simd.c (L1d-tiled 4-row NEON transpose).

// void k_b4a_pack_q4_k(const uint8_t *q4k, size_t rb, size_t nb32, size_t nrows, uint8_t *out)
// Direct NEON conversion of up to 32 rows of Q4_K (nb32 = 8 * n_superblocks) into nb32 * B4A_BLOCK (640B).
// Unpacks the 8 affine sub-blocks of 32 per 256-superblock directly (zero float roundtrip!).
FUNC k_b4a_pack_q4_k
    PROLOGUE
    lsr     x19, x2, #3                     // n_sb = nb32 / 8
    cbz     x19, 9f
    mov     x20, x0                         // q4k
    mov     x21, x1                         // rb
    mov     x22, x3                         // nrows
    mov     x23, x4                         // out
    movz    w24, #0x3f3f
    movk    w24, #0x3f3f, lsl #16
    movz    w25, #0x0f0f
    movk    w25, #0x0f0f, lsl #16
    movz    w26, #0x3030
    movk    w26, #0x3030, lsl #16
    movi    v30.16b, #0x0f
    movi    v31.16b, #0xf0
    mov     x27, #0                         // sb = 0..n_sb-1
1:  mov     w9, #(8 * B4A_BLOCK)
    madd    x28, x27, x9, x23               // out_sb (8 consecutive B4A blocks)
    // Zero-pad trailing rows nrows..31 across all 8 sub-blocks first if nrows < 32
    cmp     x22, #32
    b.hs    15f
    mov     x9, #0
11: mov     w10, #B4A_BLOCK
    madd    x11, x9, x10, x28
    mov     x12, x22
12: strh    wzr, [x11, x12, lsl #1]
    add     x13, x11, #64
    strh    wzr, [x13, x12, lsl #1]
    add     x13, x11, #128
    add     x13, x13, x12, lsl #2
    str     wzr, [x13]
    str     wzr, [x13, #128]
    str     wzr, [x13, #256]
    str     wzr, [x13, #384]
    add     x12, x12, #1
    cmp     x12, #32
    b.lo    12b
    add     x9, x9, #1
    cmp     x9, #8
    b.lo    11b
15: mov     w9, #144
    madd    x0, x27, x9, x20                // src_sb (row 0)
    mov     x1, #0                          // r = 0..nrows-1
2:  cmp     x1, x22
    b.hs    8f
    // Unpack 8 scales -> v4 (f16x8) and 8 negated mins -> v5 (f16x8)
    ldr     s2, [x0]                        // [d, dmin] fp16
    fcvtl   v2.4s, v2.4h                    // s[0] = d, s[1] = dmin
    mov     s3, v2.s[1]
    fneg    s3, s3                          // -dmin
    ldp     w9, w10, [x0, #4]
    ldr     w11, [x0, #12]
    and     w12, w9, w24
    and     w13, w11, w25
    lsr     w14, w9, #2
    and     w14, w14, w26
    orr     w13, w13, w14
    bfi     x12, x13, #32, #32              // 8 x u8 scales
    fmov    d4, x12
    ushll   v4.8h, v4.8b, #0
    uxtl    v6.4s, v4.4h
    uxtl2   v7.4s, v4.8h
    ucvtf   v6.4s, v6.4s
    ucvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v2.s[0]
    fmul    v7.4s, v7.4s, v2.s[0]
    fcvtn   v4.4h, v6.4s
    fcvtn2  v4.8h, v7.4s                    // v4.8h = 8 fp16 scales
    and     w12, w10, w24
    lsr     w13, w11, #4
    and     w13, w13, w25
    lsr     w14, w10, #2
    and     w14, w14, w26
    orr     w13, w13, w14
    bfi     x12, x13, #32, #32              // 8 x u8 mins
    fmov    d5, x12
    ushll   v5.8h, v5.8b, #0
    uxtl    v6.4s, v5.4h
    uxtl2   v7.4s, v5.8h
    ucvtf   v6.4s, v6.4s
    ucvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v3.s[0]           // -dmin * m
    fmul    v7.4s, v7.4s, v3.s[0]
    fcvtn   v5.4h, v6.4s
    fcvtn2  v5.8h, v7.4s                    // v5.8h = 8 fp16 negated mins

    // Store 8 (scale, min) pairs and 4 pairs of 32-byte qs -> 8 Layout-Y B4A blocks
    add     x2, x0, #16                     // qs pointer
    mov     x3, x28                         // current B4A block base
    .irp    pair, 0, 1, 2, 3
    add     x9, x3, x1, lsl #1
    st1     {v4.h}[2*\pair], [x9]
    add     x9, x9, #64
    st1     {v5.h}[2*\pair], [x9]
    add     x10, x3, #B4A_BLOCK
    add     x9, x10, x1, lsl #1
    st1     {v4.h}[2*\pair+1], [x9]
    add     x9, x9, #64
    st1     {v5.h}[2*\pair+1], [x9]
    ldp     q0, q1, [x2], #32
    // Sub-block 2*pair (low nibbles): lo=q0&0f, hi=(q1&0f)<<4
    and     v6.16b, v0.16b, v30.16b
    and     v7.16b, v1.16b, v30.16b
    shl     v7.16b, v7.16b, #4
    orr     v6.16b, v6.16b, v7.16b
    add     x9, x3, #128
    add     x9, x9, x1, lsl #2
    st1     {v6.s}[0], [x9]
    add     x9, x9, #128
    st1     {v6.s}[1], [x9]
    add     x9, x9, #128
    st1     {v6.s}[2], [x9]
    add     x9, x9, #128
    st1     {v6.s}[3], [x9]
    // Sub-block 2*pair+1 (high nibbles): lo=q0>>4, hi=q1&f0
    ushr    v6.16b, v0.16b, #4
    and     v7.16b, v1.16b, v31.16b
    orr     v6.16b, v6.16b, v7.16b
    add     x9, x10, #128
    add     x9, x9, x1, lsl #2
    st1     {v6.s}[0], [x9]
    add     x9, x9, #128
    st1     {v6.s}[1], [x9]
    add     x9, x9, #128
    st1     {v6.s}[2], [x9]
    add     x9, x9, #128
    st1     {v6.s}[3], [x9]
    add     x3, x3, #(2 * B4A_BLOCK)
    .endr
    add     x0, x0, x21
    add     x1, x1, #1
    b       2b
8:  add     x27, x27, #1
    cmp     x27, x19
    b.lo    1b
9:  EPILOGUE

// ---------------------------------------------------------------- one token: 32 rows in one stream of ldnp

// Store 32 floats v0..v7 into [out], clipped to nrows (1..32).
.macro B_STORE_32 out, nrows
    cmp     \nrows, #32
    b.lo    91f
    stp     q0, q1, [\out]
    stp     q2, q3, [\out, #32]
    stp     q4, q5, [\out, #64]
    stp     q6, q7, [\out, #96]
    b       92f
91: sub     sp, sp, #128
    stp     q0, q1, [sp]
    stp     q2, q3, [sp, #32]
    stp     q4, q5, [sp, #64]
    stp     q6, q7, [sp, #96]
    mov     x9, sp
93: ldr     w10, [x9], #4
    str     w10, [\out], #4
    subs    \nrows, \nrows, #1
    b.ne    93b
    add     sp, sp, #128
92:
.endm

.macro ZERO1 reg
    movi    \reg\().2d, #0
.endm
.macro ZERO regs:vararg
    .irp    r, \regs
    ZERO1   \r
    .endr
.endm

// Sum of the 32 activations in v24 and v25, to v23.h[0]. The steps below leave v23 alone.
.macro XSUM
    saddlv  h23, v24.16b
    saddlv  h26, v25.16b
    add     v23.4h, v23.4h, v26.4h
.endm
// v8..v15 = -(sum << shift): the offset of the codes of a symmetric format, for a whole block at once
.macro XSUM_BIAS shift
    XSUM
    sshll   v23.4s, v23.4h, #\shift
    neg     v23.4s, v23.4s
    dup     v8.4s, v23.s[0]
    .irp    r, v9.4s, v10.4s, v11.4s, v12.4s, v13.4s, v14.4s, v15.4s
    dup     \r, v23.s[0]
    .endr
.endm

// Integers to floats. The codes were multiplied by 2^shift, the sums of a block stay below 2^24: this is exact.
.macro TO_FLOAT reg, shift
.if \shift
    scvtf   \reg\().4s, \reg\().4s, #\shift
.else
    scvtf   \reg\().4s, \reg\().4s
.endif
.endm

// Block sums times their scales, to the results. x9 = block (scales, then minima), v24 = scale of the activations
.macro ACC_SYM o0, o1, a0, a1, sc_off, shift=0
    ldr     q28, [x9, #\sc_off]
    TO_FLOAT \a0, \shift
    TO_FLOAT \a1, \shift
    fcvtl   v29.4s, v28.4h
    fcvtl2  v30.4s, v28.8h
    fmul    v29.4s, v29.4s, v24.4s
    fmul    v30.4s, v30.4s, v24.4s
    fmla    \o0\().4s, \a0\().4s, v29.4s
    fmla    \o1\().4s, \a1\().4s, v30.4s
.endm
.macro ACC_SYM_32 shift=0
    ld1r    {v24.4s}, [x2], #4
    ACC_SYM v0, v1, v8,  v9,   0, \shift
    ACC_SYM v2, v3, v10, v11, 16, \shift
    ACC_SYM v4, v5, v12, v13, 32, \shift
    ACC_SYM v6, v7, v14, v15, 48, \shift
.endm
.macro ACC_AFF o0, o1, a0, a1, sc_off, shift
    ldr     q26, [x9, #(\sc_off + 64)]
    ACC_SYM \o0, \o1, \a0, \a1, \sc_off, \shift
    fcvtl   v27.4s, v26.4h
    fcvtl2  v26.4s, v26.8h
    fmla    \o0\().4s, v27.4s, v25.4s
    fmla    \o1\().4s, v26.4s, v25.4s
.endm
.macro ACC_AFF_32 shift=0                   // after XSUM
    ld1r    {v24.4s}, [x2], #4
    sshll   v23.4s, v23.4h, #0
    scvtf   v23.4s, v23.4s
    fmul    v23.4s, v23.4s, v24.4s
    dup     v25.4s, v23.s[0]                // sum of the activations, times their scale
    ACC_AFF v0, v1, v8,  v9,   0, \shift
    ACC_AFF v2, v3, v10, v11, 16, \shift
    ACC_AFF v4, v5, v12, v13, 32, \shift
    ACC_AFF v6, v7, v14, v15, 48, \shift
.endm

// void k_b8_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo, size_t nrows)
// 32 rows in ONE linear sequential ldnp stream, full 15-bit (hi*128 + lo) exact Q8_0 precision!
// Uses all 32 NEON regs (v0-v7 f32 acc, v8-v15 hi_acc, v16-v23 lo_acc, v24-v27 x, v28-v31 w). Zero spills!
.macro B8_CHUNK vHi, vLo, lane
    ldnp    q28, q29, [x0]
    ldnp    q30, q31, [x0, #32]
    sdot    v8.4s,  v28.16b, \vHi\().4b[\lane]
    sdot    v9.4s,  v29.16b, \vHi\().4b[\lane]
    sdot    v10.4s, v30.16b, \vHi\().4b[\lane]
    sdot    v11.4s, v31.16b, \vHi\().4b[\lane]
    sdot    v16.4s, v28.16b, \vLo\().4b[\lane]
    sdot    v17.4s, v29.16b, \vLo\().4b[\lane]
    sdot    v18.4s, v30.16b, \vLo\().4b[\lane]
    sdot    v19.4s, v31.16b, \vLo\().4b[\lane]
    ldnp    q28, q29, [x0, #64]
    ldnp    q30, q31, [x0, #96]
    add     x0, x0, #128
    sdot    v12.4s, v28.16b, \vHi\().4b[\lane]
    sdot    v13.4s, v29.16b, \vHi\().4b[\lane]
    sdot    v14.4s, v30.16b, \vHi\().4b[\lane]
    sdot    v15.4s, v31.16b, \vHi\().4b[\lane]
    sdot    v20.4s, v28.16b, \vLo\().4b[\lane]
    sdot    v21.4s, v29.16b, \vLo\().4b[\lane]
    sdot    v22.4s, v30.16b, \vLo\().4b[\lane]
    sdot    v23.4s, v31.16b, \vLo\().4b[\lane]
.endm

.macro B8_ACC_PAIR o0, o1, h0, h1, l0, l1, sc_off
    ldr     q28, [x9, #\sc_off]
    shl     \h0\().4s, \h0\().4s, #7
    shl     \h1\().4s, \h1\().4s, #7
    add     \h0\().4s, \h0\().4s, \l0\().4s
    add     \h1\().4s, \h1\().4s, \l1\().4s
    scvtf   \h0\().4s, \h0\().4s, #7
    scvtf   \h1\().4s, \h1\().4s, #7
    fcvtl   v29.4s, v28.4h
    fcvtl2  v30.4s, v28.8h
    fmul    v29.4s, v29.4s, v24.4s
    fmul    v30.4s, v30.4s, v24.4s
    fmla    \o0\().4s, \h0\().4s, v29.4s
    fmla    \o1\().4s, \h1\().4s, v30.4s
.endm

FUNC k_b8_dot_32x1
    SAVE_D8_D15
    ZERO    v0, v1, v2, v3, v4, v5, v6, v7
1:  mov     x9, x0                          // fp16 scales[32]
    add     x0, x0, #64
    ldp     q24, q25, [x1], #32             // x_hi
    ldp     q26, q27, [x5], #32             // x_lo
    ZERO    v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23
    B8_CHUNK v24, v26, 0
    B8_CHUNK v24, v26, 1
    B8_CHUNK v24, v26, 2
    B8_CHUNK v24, v26, 3
    B8_CHUNK v25, v27, 0
    B8_CHUNK v25, v27, 1
    B8_CHUNK v25, v27, 2
    B8_CHUNK v25, v27, 3
    ld1r    {v24.4s}, [x2], #4              // x_scale
    B8_ACC_PAIR v0, v1, v8,  v9,  v16, v17, 0
    B8_ACC_PAIR v2, v3, v10, v11, v18, v19, 16
    B8_ACC_PAIR v4, v5, v12, v13, v20, v21, 32
    B8_ACC_PAIR v6, v7, v14, v15, v22, v23, 48
    subs    x3, x3, #1
    b.ne    1b
    B_STORE_32 x4, x6
    LOAD_D8_D15
    ret

// The other formats keep only the high halves:
// void k_b*_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows)
.macro DOT_ENTER
    SAVE_D8_D15
    ZERO    v0, v1, v2, v3, v4, v5, v6, v7
.endm
.macro DOT_LEAVE
    subs    x3, x3, #1
    b.ne    1b
    B_STORE_32 x4, x5
    LOAD_D8_D15
    ret
.endm

// 128 bytes = 32 rows x 8 nibbles (lo=4*lane..+3, hi=16+4*lane..+3).
// Expects v16 = 0x0f mask, v24 = x[0..15], v25 = x[16..31], accs in v8..v15.
.macro B4_STEP acc, wreg, lane
    and     v18.16b, \wreg\().16b, v16.16b
    ushr    v19.16b, \wreg\().16b, #4
    sdot    \acc\().4s, v18.16b, v24.4b[\lane]
    sdot    \acc\().4s, v19.16b, v25.4b[\lane]
.endm
.macro B4L_STEP acc, wreg, lane             // v17 = values of the 16 codes
    and     v18.16b, \wreg\().16b, v16.16b
    ushr    v19.16b, \wreg\().16b, #4
    tbl     v18.16b, {v17.16b}, v18.16b
    tbl     v19.16b, {v17.16b}, v19.16b
    sdot    \acc\().4s, v18.16b, v24.4b[\lane]
    sdot    \acc\().4s, v19.16b, v25.4b[\lane]
.endm
.macro CHUNK step, lane
    ldnp    q28, q29, [x0]
    ldnp    q30, q31, [x0, #32]
    \step   v8,  v28, \lane
    \step   v9,  v29, \lane
    \step   v10, v30, \lane
    \step   v11, v31, \lane
    ldnp    q28, q29, [x0, #64]
    ldnp    q30, q31, [x0, #96]
    add     x0, x0, #128
    \step   v12, v28, \lane
    \step   v13, v29, \lane
    \step   v14, v30, \lane
    \step   v15, v31, \lane
.endm
// The same with the high bits of the codes, 128 bytes at hbase. A step may change its two registers.
.macro CHUNK_HI step, lane, hbase
    ldnp    q26, q27, [\hbase]
    ldnp    q28, q29, [x0]
    \step   v8,  v28, v26, \lane
    \step   v9,  v29, v27, \lane
    ldnp    q26, q27, [\hbase, #32]
    ldnp    q30, q31, [x0, #32]
    \step   v10, v30, v26, \lane
    \step   v11, v31, v27, \lane
    ldnp    q26, q27, [\hbase, #64]
    ldnp    q28, q29, [x0, #64]
    \step   v12, v28, v26, \lane
    \step   v13, v29, v27, \lane
    ldnp    q26, q27, [\hbase, #96]
    ldnp    q30, q31, [x0, #96]
    add     x0, x0, #128
    \step   v14, v30, v26, \lane
    \step   v15, v31, v27, \lane
.endm

FUNC k_b4_dot_32x1                          // Q4_0
    DOT_ENTER
    movi    v16.16b, #15
1:  mov     x9, x0
    add     x0, x0, #64
    ldp     q24, q25, [x1], #32
    XSUM_BIAS 3                             // codes - 8
    CHUNK   B4_STEP, 0
    CHUNK   B4_STEP, 1
    CHUNK   B4_STEP, 2
    CHUNK   B4_STEP, 3
    ACC_SYM_32
    DOT_LEAVE

FUNC k_b4a_dot_32x1                         // Q4_1, Q4_K: scales, minima
    DOT_ENTER
    movi    v16.16b, #15
1:  mov     x9, x0
    add     x0, x0, #128
    ldp     q24, q25, [x1], #32
    XSUM
    ZERO    v8, v9, v10, v11, v12, v13, v14, v15
    CHUNK   B4_STEP, 0
    CHUNK   B4_STEP, 1
    CHUNK   B4_STEP, 2
    CHUNK   B4_STEP, 3
    ACC_AFF_32
    DOT_LEAVE

.section __TEXT,__const
.p2align 4
b4i_lut:
    .byte -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
b4m_lut:
    .byte 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
.text

.macro B4L_DOT_KERNEL name, lut_sym         // IQ4_NL, IQ4_XS and MXFP4: the codes are places in a table
FUNC \name
    DOT_ENTER
    ADDR    x9, \lut_sym
    ldr     q17, [x9]
    movi    v16.16b, #15
1:  mov     x9, x0
    add     x0, x0, #64
    ldp     q24, q25, [x1], #32
    ZERO    v8, v9, v10, v11, v12, v13, v14, v15
    CHUNK   B4L_STEP, 0
    CHUNK   B4L_STEP, 1
    CHUNK   B4L_STEP, 2
    CHUNK   B4L_STEP, 3
    ACC_SYM_32
    DOT_LEAVE
.endm
B4L_DOT_KERNEL k_b4i_dot_32x1, b4i_lut
B4L_DOT_KERNEL k_b4m_dot_32x1, b4m_lut

.macro B2_STEP acc, wreg, p                 // v16 = 3
    and     v18.16b, \wreg\().16b, v16.16b
    ushr    v19.16b, \wreg\().16b, #2
    and     v19.16b, v19.16b, v16.16b
    ushr    v20.16b, \wreg\().16b, #4
    and     v20.16b, v20.16b, v16.16b
    ushr    v21.16b, \wreg\().16b, #6
    sdot    \acc\().4s, v18.16b, v24.4b[\p]
    sdot    \acc\().4s, v19.16b, v24.4b[\p+2]
    sdot    \acc\().4s, v20.16b, v25.4b[\p]
    sdot    \acc\().4s, v21.16b, v25.4b[\p+2]
.endm

FUNC k_b2_dot_32x1                          // scales, minima, 2 x 128 bytes of 2 bits
    DOT_ENTER
    movi    v16.16b, #3
1:  mov     x9, x0
    add     x0, x0, #128
    ldp     q24, q25, [x1], #32
    XSUM
    ZERO    v8, v9, v10, v11, v12, v13, v14, v15
    CHUNK   B2_STEP, 0
    CHUNK   B2_STEP, 1
    ACC_AFF_32
    DOT_LEAVE

// 4 codes of 3 bits per byte: the low 2 bits of code i in bits 2i of wreg, its high bit in bit 2i + p of hreg.
// Codes 0 and 2, then 1 and 3, are put together in the two halves of a byte. v16 = 0x33, v17 = 0x44, v22 = 7
.macro B3_STEP acc, wreg, hreg, p
    shl     v18.16b, \hreg\().16b, #(2 - \p)
    bit     v18.16b, \wreg\().16b, v16.16b
    ushr    v19.16b, \wreg\().16b, #2
.if \p
    ushr    \hreg\().16b, \hreg\().16b, #1
.endif
    bit     v19.16b, \hreg\().16b, v17.16b
    ushr    v20.16b, v18.16b, #4
    ushr    v21.16b, v19.16b, #4            // its top bit was already 0
    and     v18.16b, v18.16b, v22.16b
    and     v19.16b, v19.16b, v22.16b
    and     v20.16b, v20.16b, v22.16b
    sdot    \acc\().4s, v18.16b, v24.4b[\p]
    sdot    \acc\().4s, v19.16b, v24.4b[\p+2]
    sdot    \acc\().4s, v20.16b, v25.4b[\p]
    sdot    \acc\().4s, v21.16b, v25.4b[\p+2]
.endm

FUNC k_b3_dot_32x1                          // scales, 2 x 128 bytes of 2 bits, 128 bytes of high bits
    DOT_ENTER
    movi    v16.16b, #0x33
    movi    v17.16b, #0x44
    movi    v22.16b, #7
1:  mov     x9, x0
    add     x12, x0, #320
    add     x0, x0, #64
    ldp     q24, q25, [x1], #32
    XSUM_BIAS 2                             // codes - 4
    CHUNK_HI B3_STEP, 0, x12
    CHUNK_HI B3_STEP, 1, x12
    add     x0, x0, #128
    ACC_SYM_32
    DOT_LEAVE

// 2 codes of 5 bits per byte, their high bits in bits lane and lane + 4 of hreg. A code goes to the top of its byte (times 8,
// unsigned): the high bit is shifted there, sri puts the low bits below and leaves zeros under them. v16 = 0xf0
.macro B5_STEP acc, wreg, hreg, lane
.if \lane == 0
    shl     v18.16b, \wreg\().16b, #3
    sli     v18.16b, \hreg\().16b, #7
.else
    shl     v18.16b, \hreg\().16b, #(7 - \lane)
    shl     v20.16b, \wreg\().16b, #4
    sri     v18.16b, v20.16b, #1
.endif
    usdot   \acc\().4s, v18.16b, v24.4b[\lane]
    and     v20.16b, \wreg\().16b, v16.16b
.if \lane < 3
    shl     \hreg\().16b, \hreg\().16b, #(3 - \lane)
.endif
    sri     \hreg\().16b, v20.16b, #1
    usdot   \acc\().4s, \hreg\().16b, v25.4b[\lane]
.endm

FUNC k_b5_dot_32x1                          // scales, minima, 4 x 128 bytes of 4 bits, 128 bytes of high bits
    DOT_ENTER
    movi    v16.16b, #0xf0
1:  mov     x9, x0
    add     x12, x0, #640
    add     x0, x0, #128
    ldp     q24, q25, [x1], #32
    XSUM
    ZERO    v8, v9, v10, v11, v12, v13, v14, v15
    CHUNK_HI B5_STEP, 0, x12
    CHUNK_HI B5_STEP, 1, x12
    CHUNK_HI B5_STEP, 2, x12
    CHUNK_HI B5_STEP, 3, x12
    add     x0, x0, #128
    ACC_AFF_32 3
    DOT_LEAVE

// 2 codes of 6 bits per byte, their high 2 bits in bits 0 and 4 of hreg, or 2 and 6 for lanes 2 and 3. As above, times 4.
.macro B6_STEP acc, wreg, hreg, lane
.if \lane < 2
    shl     v18.16b, \wreg\().16b, #2
    sli     v18.16b, \hreg\().16b, #6
    shl     \hreg\().16b, \hreg\().16b, #2
.else
    shl     v18.16b, \hreg\().16b, #4
    shl     v20.16b, \wreg\().16b, #4
    sri     v18.16b, v20.16b, #2
.endif
    usdot   \acc\().4s, v18.16b, v24.4b[\lane]
    and     v20.16b, \wreg\().16b, v16.16b
    sri     \hreg\().16b, v20.16b, #2
    usdot   \acc\().4s, \hreg\().16b, v25.4b[\lane]
.endm

FUNC k_b6_dot_32x1                          // scales, 4 x 128 bytes of 4 bits, 2 x 128 bytes of high bits
    DOT_ENTER
    movi    v16.16b, #0xf0
1:  mov     x9, x0
    add     x12, x0, #576
    add     x13, x0, #704
    add     x0, x0, #64
    ldp     q24, q25, [x1], #32
    XSUM_BIAS 7                             // 4 x (codes - 32)
    CHUNK_HI B6_STEP, 0, x12
    CHUNK_HI B6_STEP, 1, x13
    CHUNK_HI B6_STEP, 2, x12
    CHUNK_HI B6_STEP, 3, x13
    add     x0, x0, #256
    ACC_SYM_32 2
    DOT_LEAVE

// ---------------------------------------------------------------- 8 tokens: smmla on pairs of rows

// void k_b*_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows)
// A wide tile and its activations are larger than the L1 cache, and each of the 16 pairs of rows reads all their lines: they go
// through MM_BLOCKS blocks at a time, and the sums so far wait in out. Same order of additions, same results.
//   x6 not the first round   x7 blocks of this round   x9 row   x10 weights   x11 activations   x12 results
//   x13 blocks left   x14 rows left   x16 sums of the activations, for the formats with minima
//   v0-v3 results, 2 rows x 2 tokens each   v8-v11 codes of both rows, 8 columns each   v12 scales   v13 minima
#define MM_BLOCKS 64                        // up to 78 KB, B5 and B6 86 to 90 KB
#define MM_BLOCKS_B8 48                     // 80 KB

.macro MM_STORE acc                         // 2 rows (1 when x14 = 1) of 2 tokens
    uzp1    v16.4s, \acc\().4s, \acc\().4s
    uzp2    v17.4s, \acc\().4s, \acc\().4s
    cmp     x14, #1
    b.eq    81f
    str     d16, [x12]
    str     d17, [x12, x4]
    b       82f
81: str     s16, [x12]
    str     s17, [x12, x4]
82: add     x12, x12, x4, lsl #1
.endm
.macro MM_LOAD acc                          // the same back
    cmp     x14, #1
    b.eq    81f
    ldr     d16, [x12]
    ldr     d17, [x12, x4]
    b       82f
81: ldr     s16, [x12]
    ldr     s17, [x12, x4]
82: zip1    \acc\().4s, v16.4s, v17.4s
    add     x12, x12, x4, lsl #1
.endm

.macro MM_ENTER blocks, minima=0
    mov     x6, #0
10: mov     x7, #\blocks
    cmp     x2, x7
    csel    x7, x2, x7, lo
.if \minima                                 // once per block: sums of the activations times their scales, [t0 t1 t0 t1]
    movi    v7.16b, #1
    mov     x11, x1
    mov     x13, x7
    mov     x16, sp
11: ldp     q16, q17, [x11]
    ldp     q18, q19, [x11, #32]
    ldp     q20, q21, [x11, #64]
    ldp     q22, q23, [x11, #96]
    ldp     q24, q25, [x11, #128]
    ldp     q26, q27, [x11, #160]
    ldp     q28, q29, [x11, #192]
    ldp     q30, q31, [x11, #224]
    ZERO    v0, v1, v2, v3
    .irp    r, v16.16b, v17.16b, v18.16b, v19.16b
    smmla   v0.4s, v7.16b, \r
    .endr
    .irp    r, v20.16b, v21.16b, v22.16b, v23.16b
    smmla   v1.4s, v7.16b, \r
    .endr
    .irp    r, v24.16b, v25.16b, v26.16b, v27.16b
    smmla   v2.4s, v7.16b, \r
    .endr
    .irp    r, v28.16b, v29.16b, v30.16b, v31.16b
    smmla   v3.4s, v7.16b, \r
    .endr
    ldp     q4, q5, [x11, #256]
    ldp     q6, q16, [x11, #288]
    .irp    r, v0.4s, v1.4s, v2.4s, v3.4s
    scvtf   \r, \r
    .endr
    fmul    v0.4s, v0.4s, v4.4s
    fmul    v1.4s, v1.4s, v5.4s
    fmul    v2.4s, v2.4s, v6.4s
    fmul    v3.4s, v3.4s, v16.4s
    stp     q0, q1, [x16], #32
    stp     q2, q3, [x16], #32
    add     x11, x11, #PACK_BLOCK
    subs    x13, x13, #1
    b.ne    11b
.endif
    mov     x9, #0
1:  cmp     x9, x5
    b.hs    9f
    sub     x14, x5, x9
    mov     x10, x0
    mov     x11, x1
    mov     x13, x7
.if \minima
    mov     x16, sp
.endif
    cbnz    x6, 12f
    ZERO    v0, v1, v2, v3
    b       2f
12: add     x12, x3, x9, lsl #2
    MM_LOAD v0
    MM_LOAD v1
    MM_LOAD v2
    MM_LOAD v3
2:                                          // one block
.endm
.macro MM_LEAVE block
    add     x10, x10, #\block
    add     x11, x11, #PACK_BLOCK
    subs    x13, x13, #1
    b.ne    2b
    add     x12, x3, x9, lsl #2
    MM_STORE v0
    MM_STORE v1
    MM_STORE v2
    MM_STORE v3
    add     x9, x9, #2
    b       1b
9:  mov     w8, #\block
    madd    x0, x7, x8, x0
    mov     w8, #PACK_BLOCK
    madd    x1, x7, x8, x1
    mov     x6, #1
    subs    x2, x2, x7
    b.ne    10b
.endm

.macro MM_SCALES reg, off                   // [a a b b] from the 16-bit floats of both rows
    add     x15, x10, x9, lsl #1
    ldr     s\reg, [x15, #\off]
    fcvtl   v\reg\().4s, v\reg\().4h
    zip1    v\reg\().4s, v\reg\().4s, v\reg\().4s
.endm
.macro MM_CODES off                         // x15 = first codes of both rows
    add     x15, x10, #\off
    add     x15, x15, x9, lsl #2
.endm
// v20 = 8 bytes of row 0, 8 bytes of row 1: codes 0-7 in the low half of the bytes, 16-23 in the high one. v21 = 8-15 and 24-31
.macro MM_NIBBLES off
    MM_CODES \off
    ldr     d16, [x15]
    ldr     d17, [x15, #128]
    ldr     d18, [x15, #256]
    ldr     d19, [x15, #384]
    zip1    v20.4s, v16.4s, v17.4s
    zip1    v21.4s, v18.4s, v19.4s
.endm

// 2 tokens x 2 rows of a block: v8-v11 are codes times 2^shift
.macro MM_PAIR off, acc, act_scale, shift, op
    ldp     q16, q17, [x11, #\off]
    ldp     q18, q19, [x11, #(\off + 32)]
    movi    v24.2d, #0
    \op     v24.4s, v8.16b,  v16.16b
    \op     v24.4s, v9.16b,  v17.16b
    \op     v24.4s, v10.16b, v18.16b
    \op     v24.4s, v11.16b, v19.16b
    TO_FLOAT v24, \shift
    fmul    v24.4s, v24.4s, v12.4s
    fmla    \acc\().4s, v24.4s, \act_scale\().4s
.endm
.macro MM_PRODUCTS shift=0, op=smmla
    ldp     q26, q27, [x11, #256]
    ldp     q28, q29, [x11, #288]
    MM_PAIR   0, v0, v26, \shift, \op
    MM_PAIR  64, v1, v27, \shift, \op
    MM_PAIR 128, v2, v28, \shift, \op
    MM_PAIR 192, v3, v29, \shift, \op
.endm
.macro MM_MINIMA                            // v13 = minima of the rows
    ldp     q20, q21, [x16], #32
    ldp     q22, q23, [x16], #32
    fmla    v0.4s, v13.4s, v20.4s
    fmla    v1.4s, v13.4s, v21.4s
    fmla    v2.4s, v13.4s, v22.4s
    fmla    v3.4s, v13.4s, v23.4s
.endm

.macro B8_MMLA4 acc, a, b, c, d
    smmla   \acc\().4s, v8.16b,  \a\().16b
    smmla   \acc\().4s, v9.16b,  \b\().16b
    smmla   \acc\().4s, v10.16b, \c\().16b
    smmla   \acc\().4s, v11.16b, \d\().16b
.endm
.macro B8_MMLA16 offset
    ldp     q16, q17, [x11, #(\offset)]
    ldp     q18, q19, [x11, #(\offset + 32)]
    ldp     q20, q21, [x11, #(\offset + 64)]
    ldp     q22, q23, [x11, #(\offset + 96)]
    ldp     q24, q25, [x11, #(\offset + 128)]
    ldp     q26, q27, [x11, #(\offset + 160)]
    ldp     q28, q29, [x11, #(\offset + 192)]
    ldp     q30, q31, [x11, #(\offset + 224)]
    B8_MMLA4 v4, v16, v17, v18, v19
    B8_MMLA4 v5, v20, v21, v22, v23
    B8_MMLA4 v6, v24, v25, v26, v27
    B8_MMLA4 v7, v28, v29, v30, v31
.endm

FUNC k_b8_mm_32x8                           // both halves of the activations: 15 bits, exact
    SAVE_D8_D15
    MM_ENTER MM_BLOCKS_B8
    MM_SCALES 12, 0
    MM_CODES 64
    ldr     d16, [x15]
    ldr     d17, [x15, #128]
    ldr     d18, [x15, #256]
    ldr     d19, [x15, #384]
    ldr     d20, [x15, #512]
    ldr     d21, [x15, #640]
    ldr     d22, [x15, #768]
    ldr     d23, [x15, #896]
    zip1    v8.4s,  v16.4s, v17.4s          // [r0 c0..7,   r1 c0..7]
    zip1    v9.4s,  v18.4s, v19.4s          // [r0 c8..15,  r1 c8..15]
    zip1    v10.4s, v20.4s, v21.4s          // [r0 c16..23, r1 c16..23]
    zip1    v11.4s, v22.4s, v23.4s          // [r0 c24..31, r1 c24..31]
    ZERO    v4, v5, v6, v7
    B8_MMLA16 0
    shl     v4.4s, v4.4s, #7
    shl     v5.4s, v5.4s, #7
    shl     v6.4s, v6.4s, #7
    shl     v7.4s, v7.4s, #7
    B8_MMLA16 PACK_LO
    scvtf   v4.4s, v4.4s, #7
    scvtf   v5.4s, v5.4s, #7
    scvtf   v6.4s, v6.4s, #7
    scvtf   v7.4s, v7.4s, #7
    fmul    v4.4s, v4.4s, v12.4s
    fmul    v5.4s, v5.4s, v12.4s
    fmul    v6.4s, v6.4s, v12.4s
    fmul    v7.4s, v7.4s, v12.4s
    ldp     q16, q17, [x11, #256]
    ldp     q18, q19, [x11, #288]
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v17.4s
    fmla    v2.4s, v6.4s, v18.4s
    fmla    v3.4s, v7.4s, v19.4s
    MM_LEAVE B8_BLOCK
    LOAD_D8_D15
    ret

FUNC k_b4_mm_32x8                           // Q4_0: code ^ 8 is code - 8 in 4 signed bits, at the top of a byte 16 times that
    SAVE_D8_D15
    movi    v14.16b, #0xf0
    movi    v15.16b, #0x88
    MM_ENTER MM_BLOCKS
    MM_SCALES 12, 0
    MM_NIBBLES 64
    eor     v20.16b, v20.16b, v15.16b
    eor     v21.16b, v21.16b, v15.16b
    shl     v8.16b,  v20.16b, #4
    shl     v9.16b,  v21.16b, #4
    and     v10.16b, v20.16b, v14.16b
    and     v11.16b, v21.16b, v14.16b
    MM_PRODUCTS 4
    MM_LEAVE B4_BLOCK
    LOAD_D8_D15
    ret

FUNC k_b4a_mm_32x8                          // Q4_1, Q4_K
    SAVE_D8_D15
    sub     sp, sp, #(64 * MM_BLOCKS)
    movi    v14.16b, #15
    MM_ENTER MM_BLOCKS, 1
    MM_SCALES 12, 0
    MM_SCALES 13, 64
    MM_NIBBLES 128
    and     v8.16b,  v20.16b, v14.16b
    and     v9.16b,  v21.16b, v14.16b
    ushr    v10.16b, v20.16b, #4
    ushr    v11.16b, v21.16b, #4
    MM_PRODUCTS
    MM_MINIMA
    MM_LEAVE B4A_BLOCK
    add     sp, sp, #(64 * MM_BLOCKS)
    LOAD_D8_D15
    ret

.macro B4L_MM_KERNEL name, lut_sym          // IQ4_NL, IQ4_XS, MXFP4
FUNC \name
    SAVE_D8_D15
    ADDR    x9, \lut_sym
    ldr     q15, [x9]
    movi    v14.16b, #15
    MM_ENTER MM_BLOCKS
    MM_SCALES 12, 0
    MM_NIBBLES 64
    and     v8.16b,  v20.16b, v14.16b
    and     v9.16b,  v21.16b, v14.16b
    ushr    v10.16b, v20.16b, #4
    ushr    v11.16b, v21.16b, #4
    tbl     v8.16b,  {v15.16b}, v8.16b
    tbl     v9.16b,  {v15.16b}, v9.16b
    tbl     v10.16b, {v15.16b}, v10.16b
    tbl     v11.16b, {v15.16b}, v11.16b
    MM_PRODUCTS
    MM_LEAVE B4I_BLOCK
    LOAD_D8_D15
    ret
.endm
B4L_MM_KERNEL k_b4i_mm_32x8, b4i_lut
B4L_MM_KERNEL k_b4m_mm_32x8, b4m_lut

// VQ2 (2D Gaussian 16-centroid LUT, 2.50 bpw): hardware tbl + zip1 + ARMv8.6 smmla
FUNC k_vq2_mm_32x8
    SAVE_D8_D15
    ADDR    x9, _bare_vq2_cb0
    ldr     q15, [x9]
    ADDR    x9, _bare_vq2_cb1
    ldr     q13, [x9]
    movi    v14.16b, #15
    MM_ENTER MM_BLOCKS
    MM_SCALES 12, 0
    MM_CODES 64
    ldr     d16, [x15]
    ldr     d17, [x15, #128]
    and     v18.16b, v16.16b, v14.16b       // [r p0..3, r1 p0..3]
    ushr    v19.16b, v16.16b, #4            // [r p8..11, r1 p8..11]
    and     v20.16b, v17.16b, v14.16b       // [r p4..7, r1 p4..7]
    ushr    v21.16b, v17.16b, #4            // [r p12..15, r1 p12..15]
    tbl     v22.16b, {v15.16b}, v18.16b
    tbl     v23.16b, {v13.16b}, v18.16b
    zip1    v8.16b,  v22.16b, v23.16b       // [r c0..7, r1 c0..7]
    tbl     v22.16b, {v15.16b}, v20.16b
    tbl     v23.16b, {v13.16b}, v20.16b
    zip1    v9.16b,  v22.16b, v23.16b       // [r c8..15, r1 c8..15]
    tbl     v22.16b, {v15.16b}, v19.16b
    tbl     v23.16b, {v13.16b}, v19.16b
    zip1    v10.16b, v22.16b, v23.16b       // [r c16..23, r1 c16..23]
    tbl     v22.16b, {v15.16b}, v21.16b
    tbl     v23.16b, {v13.16b}, v21.16b
    zip1    v11.16b, v22.16b, v23.16b       // [r c24..31, r1 c24..31]
    MM_PRODUCTS
    MM_LEAVE VQ2_BLOCK
    LOAD_D8_D15
    ret

// VQ3 (2D Gaussian 64-centroid LUT, 3.50 bpw = 448 B/tile): hand-written ARM64 SHA3 bcax + tbl4 + sdot (0 spills; -32 insns/block!)
.macro VQ3_DOT_PAIR acc, q0_off, q1_off, qh_off
    ldr     q20, [x0, #\q0_off]
    ldr     q21, [x0, #\qh_off]
    and     v22.16b, v20.16b, v16.16b
    shl     v23.16b, v21.16b, #4
    bcax    v22.16b, v22.16b, v23.16b, v17.16b
    tbl     v23.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v22.16b
    tbl     v22.16b, {v28.16b, v29.16b, v30.16b, v31.16b}, v22.16b
    sdot    \acc\().4s, v23.16b, v18.4b[0]
    sdot    \acc\().4s, v22.16b, v19.4b[0]
    ushr    v22.16b, v20.16b, #4
    shl     v23.16b, v21.16b, #2
    bcax    v22.16b, v22.16b, v23.16b, v17.16b
    tbl     v23.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v22.16b
    tbl     v22.16b, {v28.16b, v29.16b, v30.16b, v31.16b}, v22.16b
    sdot    \acc\().4s, v23.16b, v18.4b[2]
    sdot    \acc\().4s, v22.16b, v19.4b[2]
    ldr     q20, [x0, #\q1_off]
    and     v22.16b, v20.16b, v16.16b
    bcax    v22.16b, v22.16b, v21.16b, v17.16b
    tbl     v23.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v22.16b
    tbl     v22.16b, {v28.16b, v29.16b, v30.16b, v31.16b}, v22.16b
    sdot    \acc\().4s, v23.16b, v18.4b[1]
    sdot    \acc\().4s, v22.16b, v19.4b[1]
    ushr    v22.16b, v20.16b, #4
    ushr    v23.16b, v21.16b, #2
    bcax    v22.16b, v22.16b, v23.16b, v17.16b
    tbl     v23.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v22.16b
    tbl     v22.16b, {v28.16b, v29.16b, v30.16b, v31.16b}, v22.16b
    sdot    \acc\().4s, v23.16b, v18.4b[3]
    sdot    \acc\().4s, v22.16b, v19.4b[3]
.endm

// void k_vq3_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows)
FUNC k_vq3_dot_32x1
    SAVE_D8_D15
    ZERO    v0, v1, v2, v3
    ZERO    v4, v5, v6, v7
    ADDR    x9, _bare_vq3_cb0
    ldp     q24, q25, [x9]
    ldp     q26, q27, [x9, #32]
    ADDR    x9, _bare_vq3_cb1
    ldp     q28, q29, [x9]
    ldp     q30, q31, [x9, #32]
    movi    v16.16b, #0x0f
    movi    v17.16b, #0xcf                  // ~0x30 for FEAT_SHA3 bcax (v22 ^ (v23 & 0x30))
1:  prfm    pldl1strm, [x0, #896]
    prfm    pldl1strm, [x0, #1024]
    ldp     q20, q21, [x1], #32
    uzp1    v18.16b, v20.16b, v21.16b
    uzp2    v19.16b, v20.16b, v21.16b
    ZERO    v8, v9, v10, v11
    ZERO    v12, v13, v14, v15
    VQ3_DOT_PAIR v8,   64, 192, 320
    VQ3_DOT_PAIR v9,   80, 208, 336
    VQ3_DOT_PAIR v10,  96, 224, 352
    VQ3_DOT_PAIR v11, 112, 240, 368
    VQ3_DOT_PAIR v12, 128, 256, 384
    VQ3_DOT_PAIR v13, 144, 272, 400
    VQ3_DOT_PAIR v14, 160, 288, 416
    VQ3_DOT_PAIR v15, 176, 304, 432
    ldr     s18, [x2], #4
    ldp     q19, q20, [x0, #0]
    ldp     q21, q22, [x0, #32]
    add     x0, x0, #VQ3_BLOCK
    fcvtl   v23.4s, v19.4h
    scvtf   v8.4s,  v8.4s
    fmul    v23.4s, v23.4s, v18.s[0]
    fmla    v0.4s,  v8.4s,  v23.4s
    fcvtl2  v23.4s, v19.8h
    scvtf   v9.4s,  v9.4s
    fmul    v23.4s, v23.4s, v18.s[0]
    fmla    v1.4s,  v9.4s,  v23.4s
    fcvtl   v23.4s, v20.4h
    scvtf   v10.4s, v10.4s
    fmul    v23.4s, v23.4s, v18.s[0]
    fmla    v2.4s,  v10.4s, v23.4s
    fcvtl2  v23.4s, v20.8h
    scvtf   v11.4s, v11.4s
    fmul    v23.4s, v23.4s, v18.s[0]
    fmla    v3.4s,  v11.4s, v23.4s
    fcvtl   v23.4s, v21.4h
    scvtf   v12.4s, v12.4s
    fmul    v23.4s, v23.4s, v18.s[0]
    fmla    v4.4s,  v12.4s, v23.4s
    fcvtl2  v23.4s, v21.8h
    scvtf   v13.4s, v13.4s
    fmul    v23.4s, v23.4s, v18.s[0]
    fmla    v5.4s,  v13.4s, v23.4s
    fcvtl   v23.4s, v22.4h
    scvtf   v14.4s, v14.4s
    fmul    v23.4s, v23.4s, v18.s[0]
    fmla    v6.4s,  v14.4s, v23.4s
    fcvtl2  v23.4s, v22.8h
    scvtf   v15.4s, v15.4s
    fmul    v23.4s, v23.4s, v18.s[0]
    fmla    v7.4s,  v15.4s, v23.4s
    subs    x3, x3, #1
    b.ne    1b
    cmp     x5, #32
    b.lo    2f
    stp     q0, q1, [x4]
    stp     q2, q3, [x4, #32]
    stp     q4, q5, [x4, #64]
    stp     q6, q7, [x4, #96]
    LOAD_D8_D15
    ret
2:  sub     sp, sp, #128
    stp     q0, q1, [sp]
    stp     q2, q3, [sp, #32]
    stp     q4, q5, [sp, #64]
    stp     q6, q7, [sp, #96]
    mov     x9, sp
3:  ldr     w10, [x9], #4
    str     w10, [x4], #4
    subs    x5, x5, #1
    b.ne    3b
    add     sp, sp, #128
    LOAD_D8_D15
    ret

// VQ3 batched 2-8 token SMMLA kernel: SHA3 bcax + tbl4 + zip1 + ARMv8.6 smmla
FUNC k_vq3_mm_32x8
    SAVE_D8_D15
    movi    v14.16b, #0x0f
    movi    v15.16b, #0xcf                  // ~0x30 for FEAT_SHA3 bcax
    MM_ENTER MM_BLOCKS
    MM_SCALES 12, 0
    MM_CODES 64
    ldr     d16, [x15]
    ldr     d17, [x15, #128]
    ldr     d18, [x15, #256]
    ADDR    x15, _bare_vq3_cb0
    ldp     q24, q25, [x15]
    ldp     q26, q27, [x15, #32]
    ADDR    x15, _bare_vq3_cb1
    ldp     q28, q29, [x15]
    ldp     q30, q31, [x15, #32]
    and     v19.16b, v16.16b, v14.16b       // i0 (p0..3)
    shl     v23.16b, v18.16b, #4
    bcax    v19.16b, v19.16b, v23.16b, v15.16b
    ushr    v21.16b, v16.16b, #4            // i2 (p8..11)
    shl     v23.16b, v18.16b, #2
    bcax    v21.16b, v21.16b, v23.16b, v15.16b
    and     v20.16b, v17.16b, v14.16b       // i1 (p4..7)
    bcax    v20.16b, v20.16b, v18.16b, v15.16b
    ushr    v22.16b, v17.16b, #4            // i3 (p12..15)
    ushr    v23.16b, v18.16b, #2
    bcax    v22.16b, v22.16b, v23.16b, v15.16b
    tbl     v16.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v19.16b
    tbl     v17.16b, {v28.16b, v29.16b, v30.16b, v31.16b}, v19.16b
    zip1    v8.16b,  v16.16b, v17.16b
    tbl     v16.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v20.16b
    tbl     v17.16b, {v28.16b, v29.16b, v30.16b, v31.16b}, v20.16b
    zip1    v9.16b,  v16.16b, v17.16b
    tbl     v16.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v21.16b
    tbl     v17.16b, {v28.16b, v29.16b, v30.16b, v31.16b}, v21.16b
    zip1    v10.16b, v16.16b, v17.16b
    tbl     v16.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v22.16b
    tbl     v17.16b, {v28.16b, v29.16b, v30.16b, v31.16b}, v22.16b
    zip1    v11.16b, v16.16b, v17.16b
    MM_PRODUCTS
    MM_LEAVE VQ3_BLOCK
    LOAD_D8_D15
    ret

FUNC k_b2_mm_32x8
    SAVE_D8_D15
    sub     sp, sp, #(64 * MM_BLOCKS)
    movi    v14.16b, #3
    MM_ENTER MM_BLOCKS, 1
    MM_SCALES 12, 0
    MM_SCALES 13, 64
    MM_CODES 128
    ldr     d16, [x15]
    ldr     d17, [x15, #128]
    zip1    v20.4s, v16.4s, v17.4s          // codes 0-7, 8-15, 16-23, 24-31 in bits 0, 2, 4, 6
    ushr    v9.16b,  v20.16b, #2
    ushr    v10.16b, v20.16b, #4
    ushr    v11.16b, v20.16b, #6
    and     v8.16b,  v20.16b, v14.16b
    and     v9.16b,  v9.16b,  v14.16b
    and     v10.16b, v10.16b, v14.16b
    MM_PRODUCTS
    MM_MINIMA
    MM_LEAVE B2_BLOCK
    add     sp, sp, #(64 * MM_BLOCKS)
    LOAD_D8_D15
    ret

// The low 2 bits of codes 0-7, 8-15, 16-23, 24-31 are in bits 0, 2, 4, 6 of v20, their high bits in the same places of v21, there
// inverted: code ^ 4 is code - 4 in 3 signed bits, at the top of a byte 32 times that.
FUNC k_b3_mm_32x8
    SAVE_D8_D15
    movi    v13.16b, #0x44
    movi    v14.16b, #0x88
    movi    v15.16b, #0xe0
    MM_ENTER MM_BLOCKS
    MM_SCALES 12, 0
    MM_CODES 64
    ldr     d16, [x15]
    ldr     d17, [x15, #128]
    ldr     d18, [x15, #256]
    zip1    v20.4s, v16.4s, v17.4s
    ushr    v19.8b, v18.8b, #1
    zip1    v21.4s, v18.4s, v19.4s
    mvn     v21.16b, v21.16b
    shl     v22.16b, v20.16b, #1            // 0-7 in bits 1-3, 16-23 in bits 5-7
    shl     v23.16b, v21.16b, #3
    bit     v22.16b, v23.16b, v14.16b
    shl     v8.16b,  v22.16b, #4
    and     v10.16b, v22.16b, v15.16b
    ushr    v22.16b, v20.16b, #2            // 8-15 in bits 0-2, 24-31 in bits 4-6
    bit     v22.16b, v21.16b, v13.16b
    shl     v9.16b,  v22.16b, #5
    shl     v11.16b, v22.16b, #1
    and     v11.16b, v11.16b, v15.16b
    MM_PRODUCTS 5
    MM_LEAVE B3_BLOCK
    LOAD_D8_D15
    ret

// 5 bits, unsigned, times 8: the high bits of codes 0-7, 8-15, 16-23, 24-31 are in bits 0, 2, 4, 6 of v22.
FUNC k_b5_mm_32x8
    SAVE_D8_D15
    sub     sp, sp, #(64 * MM_BLOCKS)
    movi    v14.16b, #0xf0
    MM_ENTER MM_BLOCKS, 1
    MM_SCALES 12, 0
    MM_SCALES 13, 64
    MM_NIBBLES 128
    ldr     d22, [x15, #512]
    ushr    v23.8b, v22.8b, #1
    zip1    v22.4s, v22.4s, v23.4s
    shl     v8.16b,  v20.16b, #3
    sli     v8.16b,  v22.16b, #7
    shl     v9.16b,  v22.16b, #5
    shl     v24.16b, v21.16b, #4
    sri     v9.16b,  v24.16b, #1
    shl     v10.16b, v22.16b, #3
    and     v24.16b, v20.16b, v14.16b
    sri     v10.16b, v24.16b, #1
    shl     v11.16b, v22.16b, #1
    and     v24.16b, v21.16b, v14.16b
    sri     v11.16b, v24.16b, #1
    MM_PRODUCTS 3, usmmla
    MM_MINIMA
    MM_LEAVE B5_BLOCK
    add     sp, sp, #(64 * MM_BLOCKS)
    LOAD_D8_D15
    ret

// The high 2 bits of codes 0-7, 8-15, 16-23, 24-31 are in bits 0, 2, 4, 6 of v22. Code ^ 32 is code - 32 in 6 signed bits, at
// the top of a byte 4 times that.
FUNC k_b6_mm_32x8
    SAVE_D8_D15
    movi    v14.16b, #0xf0
    movi    v15.16b, #0xaa
    MM_ENTER MM_BLOCKS
    MM_SCALES 12, 0
    MM_NIBBLES 64
    ldr     d22, [x15, #512]
    ldr     d23, [x15, #640]
    zip1    v22.4s, v22.4s, v23.4s
    eor     v22.16b, v22.16b, v15.16b
    shl     v8.16b,  v20.16b, #2
    sli     v8.16b,  v22.16b, #6
    shl     v9.16b,  v22.16b, #4
    shl     v24.16b, v21.16b, #4
    sri     v9.16b,  v24.16b, #2
    shl     v10.16b, v22.16b, #2
    and     v24.16b, v20.16b, v14.16b
    sri     v10.16b, v24.16b, #2
    mov     v11.16b, v22.16b
    and     v24.16b, v21.16b, v14.16b
    sri     v11.16b, v24.16b, #2
    MM_PRODUCTS 2
    MM_LEAVE B6_BLOCK
    LOAD_D8_D15
    ret

// ---------------------------------------------------------------- B16: lossless FP16 (2048 B: 8 x 256B [c4][r][k])
// Uses 15-bit exact x reconstruction from (hi, lo, scale) — 16x more precise than fp16!

// Reconstruct 16 floats from 16 bytes hi (vh) + 16 bytes lo (vl) * scale (v24.s[0]) -> 4 float4 regs d0..d3
.macro RECON16 vh, vl, d0, d1, d2, d3
    sxtl    v20.8h, \vh\().8b
    sxtl2   v21.8h, \vh\().16b
    sxtl    v22.8h, \vl\().8b
    sxtl2   v23.8h, \vl\().16b
    shl     v20.8h, v20.8h, #7
    shl     v21.8h, v21.8h, #7
    add     v20.8h, v20.8h, v22.8h
    add     v21.8h, v21.8h, v23.8h
    sxtl    \d0\().4s, v20.4h
    sxtl2   \d1\().4s, v20.8h
    sxtl    \d2\().4s, v21.4h
    sxtl2   \d3\().4s, v21.8h
    scvtf   \d0\().4s, \d0\().4s, #7
    scvtf   \d1\().4s, \d1\().4s, #7
    scvtf   \d2\().4s, \d2\().4s, #7
    scvtf   \d3\().4s, \d3\().4s, #7
    fmul    \d0\().4s, \d0\().4s, v24.s[0]
    fmul    \d1\().4s, \d1\().4s, v24.s[0]
    fmul    \d2\().4s, \d2\().4s, v24.s[0]
    fmul    \d3\().4s, \d3\().4s, v24.s[0]
.endm

// Accumulate 4 rows x 4 fp16 at [x0, #off] dot vX -> acc.4s
.macro B16_4ROWS acc, vx, off
    ldnp    q28, q29, [x0, #\off]
    fcvtl   v16.4s, v28.4h
    fcvtl2  v17.4s, v28.8h
    fcvtl   v18.4s, v29.4h
    fcvtl2  v19.4s, v29.8h
    fmul    v16.4s, v16.4s, \vx\().4s
    fmul    v17.4s, v17.4s, \vx\().4s
    fmul    v18.4s, v18.4s, \vx\().4s
    fmul    v19.4s, v19.4s, \vx\().4s
    faddp   v16.4s, v16.4s, v17.4s
    faddp   v18.4s, v18.4s, v19.4s
    faddp   v16.4s, v16.4s, v18.4s
    fadd    \acc\().4s, \acc\().4s, v16.4s
.endm

// void k_b16_dot_32x1_q(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo, size_t nrows)
// Note: exported as _k_b16_dot_32x1 (takes 15-bit quantized x matching rows_b8!)
FUNC k_b16_dot_32x1
    SAVE_D8_D15
    .irp    r, v0, v1, v2, v3, v4, v5, v6, v7
    movi    \r\().4s, #0
    .endr
1:  ldp     q26, q27, [x1], #32             // x_hi
    ldp     q30, q31, [x5], #32             // x_lo
    ldr     s24, [x2], #4                   // x_scale
    RECON16 v26, v30, v8,  v9,  v10, v11
    RECON16 v27, v31, v12, v13, v14, v15
    .irp    vx, v8, v9, v10, v11, v12, v13, v14, v15
    B16_4ROWS v0, \vx, 0
    B16_4ROWS v1, \vx, 32
    B16_4ROWS v2, \vx, 64
    B16_4ROWS v3, \vx, 96
    B16_4ROWS v4, \vx, 128
    B16_4ROWS v5, \vx, 160
    B16_4ROWS v6, \vx, 192
    B16_4ROWS v7, \vx, 224
    add     x0, x0, #256
    .endr
    subs    x3, x3, #1
    b.ne    1b
    B_STORE_32 x4, x6
    LOAD_D8_D15
    ret

// void k_b16_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows)
// 15-bit exact activations, 32-bit sums; the weights are read and converted once for the 8 tokens.
FUNC k_b16_mm_32x8
    PROLOGUE
    SAVE_D8_D15
    sub     sp, sp, #4096                   // [sp] = sums[8 tok][32 row], [sp+1024] = x[8 tok][32 col], [sp+2048] = w[32 col][32 row]
    sub     sp, sp, #2048
    mov     x19, x0                         // w
    mov     x20, x1                         // pack
    mov     x21, x2                         // nb
    mov     x22, x3                         // out
    mov     x23, x4                         // stride_bytes
    mov     x24, x5                         // nrows
    mov     x0, sp
    mov     x1, #1024
    bl      _bzero
1:  // Reconstruct x[8 tok][32 col] from pack block into [sp+1024..2047]
    // PACK_BLOCK layout: pair p (0..3) at p*64, each k=0..3 has 8B tok(2p) then 8B tok(2p+1)
    add     x25, sp, #1024
    mov     x26, #0                         // p = 0..3
2:  add     x9, x20, #256
    add     x9, x9, x26, lsl #4
    ldp     s24, s25, [x9]                  // scale tok(2p), tok(2p+1)
    lsl     x10, x26, #6                    // p * 64
    add     x11, x20, x10                   // hi pair base
    add     x12, x11, #PACK_LO              // lo pair base
    // Gather 32 bytes for tok(2p) into v0, v1 (hi) and v2, v3 (lo)
    ldr     d0, [x11, #0]
    ldr     d4, [x11, #16]
    ins     v0.d[1], v4.d[0]
    ldr     d1, [x11, #32]
    ldr     d4, [x11, #48]
    ins     v1.d[1], v4.d[0]
    ldr     d2, [x12, #0]
    ldr     d4, [x12, #16]
    ins     v2.d[1], v4.d[0]
    ldr     d3, [x12, #32]
    ldr     d4, [x12, #48]
    ins     v3.d[1], v4.d[0]
    RECON16 v0, v2, v8,  v9,  v10, v11
    RECON16 v1, v3, v12, v13, v14, v15
    lsl     x13, x26, #8                    // (2p) * 128 bytes
    add     x13, x25, x13
    stp     q8,  q9,  [x13, #0]
    stp     q10, q11, [x13, #32]
    stp     q12, q13, [x13, #64]
    stp     q14, q15, [x13, #96]
    // Gather 32 bytes for tok(2p+1)
    fmov    s24, s25
    ldr     d0, [x11, #8]
    ldr     d4, [x11, #24]
    ins     v0.d[1], v4.d[0]
    ldr     d1, [x11, #40]
    ldr     d4, [x11, #56]
    ins     v1.d[1], v4.d[0]
    ldr     d2, [x12, #8]
    ldr     d4, [x12, #24]
    ins     v2.d[1], v4.d[0]
    ldr     d3, [x12, #40]
    ldr     d4, [x12, #56]
    ins     v3.d[1], v4.d[0]
    RECON16 v0, v2, v8,  v9,  v10, v11
    RECON16 v1, v3, v12, v13, v14, v15
    add     x13, x13, #128
    stp     q8,  q9,  [x13, #0]
    stp     q10, q11, [x13, #32]
    stp     q12, q13, [x13, #64]
    stp     q14, q15, [x13, #96]
    add     x26, x26, #1
    cmp     x26, #4
    b.lo    2b

    // The columns of the block as 32-bit floats, once for the 8 tokens: ld4 takes the groups of 4 columns apart
    mov     x9, x19
    add     x10, sp, #2048
    mov     x11, #8
3:  .irp    off, 0, 32, 64, 96              // 8 rows
    ld4     {v0.8h-v3.8h}, [x9], #64
    fcvtl   v4.4s, v0.4h
    fcvtl2  v5.4s, v0.8h
    fcvtl   v6.4s, v1.4h
    fcvtl2  v7.4s, v1.8h
    fcvtl   v16.4s, v2.4h
    fcvtl2  v17.4s, v2.8h
    fcvtl   v18.4s, v3.4h
    fcvtl2  v19.4s, v3.8h
    stp     q4, q5, [x10, #\off]
    stp     q6, q7, [x10, #(128 + \off)]
    stp     q16, q17, [x10, #(256 + \off)]
    stp     q18, q19, [x10, #(384 + \off)]
    .endr
    add     x10, x10, #512
    subs    x11, x11, #1
    b.ne    3b

    // Two tokens at a time: 16 sums, as many as 4 units of latency 4 need
    mov     x10, sp                         // sums
    mov     x11, x25                        // activations
    mov     x26, #4
4:  ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    ldp     q8, q9, [x10, #128]
    ldp     q10, q11, [x10, #160]
    ldp     q12, q13, [x10, #192]
    ldp     q14, q15, [x10, #224]
    add     x12, sp, #2048
    mov     x13, #8
5:  ldr     q25, [x11, #128]
    ldr     q24, [x11], #16
    .irp    k, 0, 1, 2, 3                   // a column
    ldp     q16, q17, [x12, #(128 * \k)]
    ldp     q18, q19, [x12, #(128 * \k + 32)]
    ldp     q20, q21, [x12, #(128 * \k + 64)]
    ldp     q22, q23, [x12, #(128 * \k + 96)]
    fmla    v0.4s,  v16.4s, v24.s[\k]
    fmla    v1.4s,  v17.4s, v24.s[\k]
    fmla    v2.4s,  v18.4s, v24.s[\k]
    fmla    v3.4s,  v19.4s, v24.s[\k]
    fmla    v4.4s,  v20.4s, v24.s[\k]
    fmla    v5.4s,  v21.4s, v24.s[\k]
    fmla    v6.4s,  v22.4s, v24.s[\k]
    fmla    v7.4s,  v23.4s, v24.s[\k]
    fmla    v8.4s,  v16.4s, v25.s[\k]
    fmla    v9.4s,  v17.4s, v25.s[\k]
    fmla    v10.4s, v18.4s, v25.s[\k]
    fmla    v11.4s, v19.4s, v25.s[\k]
    fmla    v12.4s, v20.4s, v25.s[\k]
    fmla    v13.4s, v21.4s, v25.s[\k]
    fmla    v14.4s, v22.4s, v25.s[\k]
    fmla    v15.4s, v23.4s, v25.s[\k]
    .endr
    add     x12, x12, #512
    subs    x13, x13, #1
    b.ne    5b
    stp     q0, q1, [x10]
    stp     q2, q3, [x10, #32]
    stp     q4, q5, [x10, #64]
    stp     q6, q7, [x10, #96]
    stp     q8, q9, [x10, #128]
    stp     q10, q11, [x10, #160]
    stp     q12, q13, [x10, #192]
    stp     q14, q15, [x10, #224]
    add     x10, x10, #256
    add     x11, x11, #128                  // the second token
    subs    x26, x26, #1
    b.ne    4b

    add     x19, x19, #B16_BLOCK
    add     x20, x20, #PACK_BLOCK
    subs    x21, x21, #1
    b.ne    1b

    // Copy acc[0..7][0..nrows-1] to out
    mov     x26, #0
4:  mov     x9, sp
    add     x9, x9, x26, lsl #7
    madd    x10, x26, x23, x22
    mov     x11, x24
5:  ldr     w12, [x9], #4
    str     w12, [x10], #4
    subs    x11, x11, #1
    b.ne    5b
    add     x26, x26, #1
    cmp     x26, #8
    b.lo    4b

    add     sp, sp, #2048
    add     sp, sp, #4096
    LOAD_D8_D15
    EPILOGUE

// ================================================================
// .bare v3 32x128 Superblock Kernels (pure ARM64 ldnp + sdot, ZERO XSUM_BIAS, zero-block skip!)
//   B4S  (type 52): 2112B / 32x128 = 4.125 bpw (-8.3% DRAM vs Q4_0/B4), pre-signed 4-bit [-8..+7]
//   B4AS (type 53): 2176B / 32x128 = 4.250 bpw (-15% vs B4A, -5.6% vs Q4_K), affine + precomputed act_sum
// ================================================================

// Ultra-fast B4S unpack: shl #4 (16*lo) + and #0xf0 (16*hi) -> 1 shift + 1 and (4-pipe NEON), divided by 16 FREE in scvtf #4!
.macro B4S_PAIR a0, a1, r0, r1, lane
    shl     v20.16b, \r0\().16b, #4         // 16 * signed_lo [-128..+112]
    shl     v21.16b, \r1\().16b, #4
    and     v22.16b, \r0\().16b, v27.16b    // 16 * signed_hi [-128..+112] (runs on all 4 SIMD pipes!)
    and     v23.16b, \r1\().16b, v27.16b
    sdot    \a0\().4s, v20.16b, v24.4b[\lane]
    sdot    \a1\().4s, v21.16b, v24.4b[\lane]
    sdot    \a0\().4s, v22.16b, v25.4b[\lane]
    sdot    \a1\().4s, v23.16b, v25.4b[\lane]
.endm

.macro B4S_GROUP lane
    ldnp    q28, q29, [x0]
    ldnp    q30, q31, [x0, #32]
    B4S_PAIR v8,  v9,  v28, v29, \lane
    B4S_PAIR v10, v11, v30, v31, \lane
    ldnp    q28, q29, [x0, #64]
    ldnp    q30, q31, [x0, #96]
    add     x0, x0, #128
    B4S_PAIR v12, v13, v28, v29, \lane
    B4S_PAIR v14, v15, v30, v31, \lane
.endm

.macro B4S_ACC_PAIR_SH4 o0, o1, a0, a1, sc_reg
    scvtf   \a0\().4s, \a0\().4s, #4        // exact /16.0 in hardware (0 extra cycles!)
    scvtf   \a1\().4s, \a1\().4s, #4
    fcvtl   v28.4s, \sc_reg\().4h
    fcvtl2  v29.4s, \sc_reg\().8h
    fmul    v28.4s, v28.4s, v26.4s
    fmul    v29.4s, v29.4s, v26.4s
    fmla    \o0\().4s, \a0\().4s, v28.4s
    fmla    \o1\().4s, \a1\().4s, v29.4s
.endm

.macro B4S_ACC_PAIR o0, o1, a0, a1, sc_reg
    scvtf   \a0\().4s, \a0\().4s
    scvtf   \a1\().4s, \a1\().4s
    fcvtl   v28.4s, \sc_reg\().4h
    fcvtl2  v29.4s, \sc_reg\().8h
    fmul    v28.4s, v28.4s, v26.4s
    fmul    v29.4s, v29.4s, v26.4s
    fmla    \o0\().4s, \a0\().4s, v28.4s
    fmla    \o1\().4s, \a1\().4s, v29.4s
.endm

// void k_b4s_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t nrows)
FUNC k_b4s_dot_32x1
    SAVE_D8_D15
    ZERO    v0, v1, v2, v3, v4, v5, v6, v7
    lsr     x3, x3, #2                      // nb128 = nb32 / 4
    cbz     x3, 9f
    movi    v27.16b, #0xf0
1:  prfm    pldl1strm, [x0, #2112]
    prfm    pldl1strm, [x0, #2240]
    prfm    pldl1strm, [x0, #2368]
    ldp     q16, q17, [x0]                  // 32 x f16 scales loaded ONCE per 128 cols!
    ldp     q18, q19, [x0, #32]
    add     x0, x0, #64
    mov     w11, #4
2:  ldp     q24, q25, [x1], #32             // 32 int8 activations
    ld1r    {v26.4s}, [x2], #4              // x_scale
    ZERO    v8, v9, v10, v11, v12, v13, v14, v15
    B4S_GROUP 0
    B4S_GROUP 1
    B4S_GROUP 2
    B4S_GROUP 3
    B4S_ACC_PAIR_SH4 v0, v1, v8,  v9,  v16
    B4S_ACC_PAIR_SH4 v2, v3, v10, v11, v17
    B4S_ACC_PAIR_SH4 v4, v5, v12, v13, v18
    B4S_ACC_PAIR_SH4 v6, v7, v14, v15, v19
    subs    w11, w11, #1
    b.ne    2b
    subs    x3, x3, #1
    b.ne    1b
9:  B_STORE_32 x4, x5
    LOAD_D8_D15
    ret

.macro B4AS_PAIR a0, a1, r0, r1, lane
    and     v20.16b, \r0\().16b, v27.16b
    and     v21.16b, \r1\().16b, v27.16b
    sdot    \a0\().4s, v20.16b, v24.4b[\lane]
    sdot    \a1\().4s, v21.16b, v24.4b[\lane]
    ushr    v20.16b, \r0\().16b, #4
    ushr    v21.16b, \r1\().16b, #4
    sdot    \a0\().4s, v20.16b, v25.4b[\lane]
    sdot    \a1\().4s, v21.16b, v25.4b[\lane]
.endm

.macro B4AS_GROUP lane
    ldnp    q28, q29, [x0]
    ldnp    q30, q31, [x0, #32]
    B4AS_PAIR v8,  v9,  v28, v29, \lane
    B4AS_PAIR v10, v11, v30, v31, \lane
    ldnp    q28, q29, [x0, #64]
    ldnp    q30, q31, [x0, #96]
    add     x0, x0, #128
    B4AS_PAIR v12, v13, v28, v29, \lane
    B4AS_PAIR v14, v15, v30, v31, \lane
.endm

// void k_b4as_dot_32x1_pre(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t nrows, const float *act_sum)
FUNC k_b4as_dot_32x1_pre
    SAVE_D8_D15
    ZERO    v0, v1, v2, v3, v4, v5, v6, v7
    lsr     x3, x3, #2                      // nb128 = nb32 / 4
    cbz     x3, 9f
    movi    v27.16b, #0x0f
1:  prfm    pldl1strm, [x0, #2176]
    prfm    pldl1strm, [x0, #2304]
    prfm    pldl1strm, [x0, #2432]
    // 1. Add min[0..31] * sum(act_sum[0..3]) ONCE per 128 cols!
    ldr     q26, [x6], #16
    faddp   v26.4s, v26.4s, v26.4s
    faddp   s26, v26.2s
    dup     v26.4s, v26.s[0]
    ldp     q28, q29, [x0, #64]
    ldp     q30, q31, [x0, #96]
    fcvtl   v20.4s, v28.4h
    fcvtl2  v21.4s, v28.8h
    fmla    v0.4s, v20.4s, v26.4s
    fmla    v1.4s, v21.4s, v26.4s
    fcvtl   v20.4s, v29.4h
    fcvtl2  v21.4s, v29.8h
    fmla    v2.4s, v20.4s, v26.4s
    fmla    v3.4s, v21.4s, v26.4s
    fcvtl   v20.4s, v30.4h
    fcvtl2  v21.4s, v30.8h
    fmla    v4.4s, v20.4s, v26.4s
    fmla    v5.4s, v21.4s, v26.4s
    fcvtl   v20.4s, v31.4h
    fcvtl2  v21.4s, v31.8h
    fmla    v6.4s, v20.4s, v26.4s
    fmla    v7.4s, v21.4s, v26.4s
    // 2. Load 32 x f16 scales ONCE for all 4 sub-blocks
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    add     x0, x0, #128
    mov     w11, #4
2:  ldp     q24, q25, [x1], #32
    ld1r    {v26.4s}, [x2], #4
    ZERO    v8, v9, v10, v11, v12, v13, v14, v15
    B4AS_GROUP 0
    B4AS_GROUP 1
    B4AS_GROUP 2
    B4AS_GROUP 3
    B4S_ACC_PAIR v0, v1, v8,  v9,  v16
    B4S_ACC_PAIR v2, v3, v10, v11, v17
    B4S_ACC_PAIR v4, v5, v12, v13, v18
    B4S_ACC_PAIR v6, v7, v14, v15, v19
    subs    w11, w11, #1
    b.ne    2b
    subs    x3, x3, #1
    b.ne    1b
9:  B_STORE_32 x4, x5
    LOAD_D8_D15
    ret
