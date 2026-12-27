// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Universal ARM64 NEON SIMD dequantization, format conversion, screen packing, and exact output scoring
// for all standard GGML weight types: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K,
// Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4.
#include "gguf.h"
#include "iq3.h"

.section __TEXT,__const
.p2align 4
// Bit mask for unpacking 16 bits of a halfword into 16 bytes via cmtst
q5_bitmask:
    .byte 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
q5_bytes:                                   // for tbl: each of 4 bytes, 8 times
    .byte 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
    .byte 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
q4_0_high:                                  // high byte of fp16(q - 8): the low one is 0 for these 16 numbers
    .byte 0xc8, 0xc7, 0xc6, 0xc5, 0xc4, 0xc2, 0xc0, 0xbc, 0x00, 0x3c, 0x40, 0x42, 0x44, 0x45, 0x46, 0x47
// Non-linear 4-bit LUT for IQ4_NL and IQ4_XS (signed int8)
iq4nl_lut:
    .byte -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
// E2M1 x 2 LUT for MXFP4 (signed int8)
mxfp4_lut:
    .byte 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
.globl _iq3_grid
_iq3_grid:
    .long IQ3_XXS_GRID, IQ3_S_GRID

// Dispatch table indexed by ggml_type (0..39): { blck_size (8), type_bytes (8), decoder_fn (8) } = 24 bytes
.section __DATA,__const
.p2align 3
#define MAX_GGML_TYPE 56
.macro TINFO blck, bytes, fn
    .quad \blck, \bytes, \fn
.endm
.macro TNONE
    .quad 0, 0, 0
.endm
type_table:
    TINFO   1,   4, _k_dequant_f32          //  0: F32
    TINFO   1,   2, _k_dequant_f16          //  1: F16
    TINFO  32,  18, _k_dequant_q4_0         //  2: Q4_0
    TINFO  32,  20, _k_dequant_q4_1         //  3: Q4_1
    TNONE                                   //  4
    TNONE                                   //  5
    TINFO  32,  22, _k_dequant_q5_0         //  6: Q5_0
    TINFO  32,  24, _k_dequant_q5_1         //  7: Q5_1
    TINFO  32,  34, _k_dequant_row          //  8: Q8_0 (in kernels.S)
    TNONE                                   //  9: Q8_1 (activations only)
    TINFO 256,  84, _k_dequant_q2_k         // 10: Q2_K
    TINFO 256, 110, _k_dequant_q3_k         // 11: Q3_K
    TINFO 256, 144, _k_dequant_q4_k         // 12: Q4_K
    TINFO 256, 176, _k_row_q5_k             // 13: Q5_K
    TINFO 256, 210, _k_row_q6_k             // 14: Q6_K
    TNONE                                   // 15: Q8_K
    TINFO 256,  66, _k_dequant_iq2_xxs      // 16: IQ2_XXS (these and 21, 22 in iq.c)
    TINFO 256,  74, _k_dequant_iq2_xs       // 17: IQ2_XS
    TINFO 256,  98, _k_dequant_iq3_xxs      // 18: IQ3_XXS
    TNONE                                   // 19: IQ1_S
    TINFO  32,  18, _k_dequant_iq4_nl       // 20: IQ4_NL
    TINFO 256, 110, _k_dequant_iq3_s        // 21: IQ3_S
    TINFO 256,  82, _k_dequant_iq2_s        // 22: IQ2_S
    TINFO 256, 136, _k_dequant_iq4_xs       // 23: IQ4_XS
    TNONE                                   // 24: I8
    TNONE                                   // 25: I16
    TNONE                                   // 26: I32
    TNONE                                   // 27: I64
    TNONE                                   // 28: F64
    TNONE                                   // 29: IQ1_M
    TINFO   1,   2, _k_dequant_bf16         // 30: BF16
    TNONE                                   // 31
    TNONE                                   // 32
    TNONE                                   // 33
    TINFO 256,  54, _k_dequant_tq1_0        // 34: TQ1_0
    TINFO 256,  66, _k_dequant_tq2_0        // 35: TQ2_0
    TINFO  32,  18, _k_dequant_b_stub       // 36: TYPE_B4  (32x32 tile = 576B = 18B/row avg)
    TINFO  32,  34, _k_dequant_b_stub       // 37: TYPE_B8  (32x32 tile = 1088B = 34B/row avg)
    TINFO  32,  20, _k_dequant_b_stub       // 38: TYPE_B4A (32x32 tile = 640B = 20B/row avg)
    TINFO  32,  17, _k_dequant_mxfp4        // 39: MXFP4
    TINFO  32,  12, _k_dequant_b_stub       // 40: TYPE_B2  (32x32 tile =  384B = 12B/row avg)
    TINFO  32,  14, _k_dequant_b_stub       // 41: TYPE_B3  (32x32 tile =  448B = 14B/row avg)
    TINFO  32,  18, _k_dequant_b_stub       // 42: TYPE_B4I (32x32 tile =  576B = 18B/row avg)
    TINFO  32,  18, _k_dequant_b_stub       // 43: TYPE_B4M (32x32 tile =  576B = 18B/row avg)
    TINFO  32,  24, _k_dequant_b_stub       // 44: TYPE_B5  (32x32 tile =  768B = 24B/row avg)
    TINFO  32,  26, _k_dequant_b_stub       // 45: TYPE_B6  (32x32 tile =  832B = 26B/row avg)
    TINFO  32,  64, _k_dequant_b_stub       // 46: TYPE_B16 (32x32 tile = 2048B = 64B/row avg)
    TINFO  32,  18, _k_dequant_b_stub       // 47: TYPE_BP4 (32x32 3-plane split-bitplane tile = 576B = 18B/row avg)
    TNONE                                   // 48: virtual TYPE_BP4_H3
    TNONE                                   // 49: virtual TYPE_BP4_H2
    TINFO  32,  10, _k_dequant_b_stub       // 50: TYPE_VQ2 (32x32 2D Gaussian VQ LUT tile = 320B = 10B/row avg)
    TINFO  32,  14, _k_dequant_b_stub       // 51: TYPE_VQ3 (32x32 2D Gaussian 64-centroid VQ LUT tile = 448B = 14B/row avg)
    TINFO 128,  66, _k_dequant_b_stub       // 52: TYPE_B4S  (32x128 pre-signed 4-bit superblock = 2112B = 4.125 bpw)
    TINFO 128,  68, _k_dequant_b_stub       // 53: TYPE_B4AS (32x128 affine 4-bit superblock     = 2176B = 4.250 bpw)
    TINFO 128,  34, _k_dequant_b_stub       // 54: TYPE_VQ2S (32x128 Hadamard 16c 2D-VQ superblock = 1088B = 2.125 bpw)
    TINFO 128,  50, _k_dequant_b_stub       // 55: TYPE_VQ3S (32x128 Hadamard 64c 2D-VQ superblock = 1600B = 3.125 bpw)
    TINFO  32,  50, _k_dequant_b_stub       // 56: TYPE_B12 (32x32 tile = 1600B = 50B/row avg)

.text
// ---------------------------------------------------------------- shared helper macro

// Every decoder ends in one of these: 16 int8 codes in \r -> 16 floats at [x2], code * scale + v6. Codes become fp16, which is
// exact and takes half the instructions of fp32; the product is exact, so all three round once, like the plain formula.
.macro CODES_FP16 r
    sxtl    v16.8h, \r\().8b
    sxtl2   v18.8h, \r\().16b
    scvtf   v16.8h, v16.8h
    scvtf   v18.8h, v18.8h
.endm
// The codes are already in v16 and v18, the scale is the fp16 in v0.h[0]
.macro PUT_FP16
    mov     v20.16b, v6.16b
    mov     v21.16b, v6.16b
    mov     v22.16b, v6.16b
    mov     v23.16b, v6.16b
    fmlal   v20.4s, v16.4h, v0.h[0]
    fmlal2  v21.4s, v16.4h, v0.h[0]
    fmlal   v22.4s, v18.4h, v0.h[0]
    fmlal2  v23.4s, v18.4h, v0.h[0]
    stp     q20, q21, [x2], #32
    stp     q22, q23, [x2], #32
.endm
// Scale: the fp16 in v0.h[0]
.macro PUT16H r
    CODES_FP16 \r
    PUT_FP16
.endm
// Scale: the fp16 in v0.h[0] times the integer in every byte of v7. |code * integer| <= 2048 is exact in fp16.
.macro PUT16M r
    smull   v16.8h, \r\().8b, v7.8b
    smull2  v18.8h, \r\().16b, v7.16b
    scvtf   v16.8h, v16.8h
    scvtf   v18.8h, v18.8h
    PUT_FP16
.endm
// Scale: the fp32 in v0.s[0], and no v6
.macro WIDEN_FP16
    fcvtl2  v17.4s, v16.8h
    fcvtl   v16.4s, v16.4h
    fcvtl2  v19.4s, v18.8h
    fcvtl   v18.4s, v18.4h
.endm
.macro PUT16 r
    CODES_FP16 \r
    WIDEN_FP16
    fmul    v16.4s, v16.4s, v0.s[0]
    fmul    v17.4s, v17.4s, v0.s[0]
    fmul    v18.4s, v18.4s, v0.s[0]
    fmul    v19.4s, v19.4s, v0.s[0]
    stp     q16, q17, [x2], #32
    stp     q18, q19, [x2], #32
.endm

// ---------------------------------------------------------------- float / half / bf16 decoders (x1 = count)

FUNC k_dequant_f32
    cmp     x1, #16
    b.lo    2f
1:  ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    stp     q0, q1, [x2], #32
    stp     q2, q3, [x2], #32
    sub     x1, x1, #16
    cmp     x1, #16
    b.hs    1b
2:  cbz     x1, 4f
3:  ldr     s0, [x0], #4
    str     s0, [x2], #4
    subs    x1, x1, #1
    b.ne    3b
4:  ret

FUNC k_dequant_f16
    cmp     x1, #16
    b.lo    2f
1:  ldp     q0, q2, [x0], #32
    fcvtl   v1.4s, v0.4h
    fcvtl2  v4.4s, v0.8h
    fcvtl   v3.4s, v2.4h
    fcvtl2  v5.4s, v2.8h
    stp     q1, q4, [x2], #32
    stp     q3, q5, [x2], #32
    sub     x1, x1, #16
    cmp     x1, #16
    b.hs    1b
2:  cbz     x1, 4f
3:  ldr     h0, [x0], #2
    fcvt    s0, h0
    str     s0, [x2], #4
    subs    x1, x1, #1
    b.ne    3b
4:  ret

FUNC k_dequant_bf16
    cmp     x1, #16
    b.lo    2f
1:  ldp     q0, q2, [x0], #32
    shll2   v1.4s, v0.8h, #16
    shll    v0.4s, v0.4h, #16
    shll2   v3.4s, v2.8h, #16
    shll    v2.4s, v2.4h, #16
    stp     q0, q1, [x2], #32
    stp     q2, q3, [x2], #32
    sub     x1, x1, #16
    cmp     x1, #16
    b.hs    1b
2:  cbz     x1, 4f
3:  ldrh    w9, [x0], #2
    lsl     w9, w9, #16
    str     w9, [x2], #4
    subs    x1, x1, #1
    b.ne    3b
4:  ret

// ---------------------------------------------------------------- 32-element block decoders (x1 = blocks)

FUNC k_dequant_q4_0                         // {f16 d, 16 bytes nibbles}: d * (q - 8)
    ADDR    x9, q4_0_high
    ldr     q7, [x9]
    movi    v6.4s, #0
    movi    v5.16b, #15
1:  ldr     h0, [x0], #2
    ldr     q1, [x0], #16
    and     v2.16b, v1.16b, v5.16b
    ushr    v3.16b, v1.16b, #4
    tbl     v2.16b, {v7.16b}, v2.16b
    tbl     v3.16b, {v7.16b}, v3.16b
    shll    v16.8h, v2.8b, #8
    shll2   v18.8h, v2.16b, #8
    PUT_FP16
    shll    v16.8h, v3.8b, #8
    shll2   v18.8h, v3.16b, #8
    PUT_FP16
    subs    x1, x1, #1
    b.ne    1b
    ret

FUNC k_row_q4_0                             // x1 = 256-value groups
    lsl     x1, x1, #3
    b       _k_dequant_q4_0

FUNC k_dequant_q4_1                         // {f16 d, f16 m, 16 bytes nibbles}: d * q + m
    movi    v5.16b, #15
1:  ldr     s0, [x0], #4                    // d, m
    fcvtl   v4.4s, v0.4h
    dup     v6.4s, v4.s[1]
    ldr     q1, [x0], #16
    and     v2.16b, v1.16b, v5.16b
    ushr    v3.16b, v1.16b, #4
    PUT16H  v2
    PUT16H  v3
    subs    x1, x1, #1
    b.ne    1b
    ret

FUNC k_row_q4_1
    lsl     x1, x1, #3
    b       _k_dequant_q4_1

FUNC k_row_q8_0
    lsl     x1, x1, #3
    b       _k_dequant_row

// 32 codes of 5 bits at x0 -> v2, v3: the fifth bits, then 16 bytes of nibbles.
// v5 = 15, v28 = 16, v29 = q5_bitmask, v30, v31 = q5_bytes
.macro CODES5
    ldr     s25, [x0], #4                   // qh
    ldr     q1, [x0], #16
    tbl     v26.16b, {v25.16b}, v30.16b
    tbl     v27.16b, {v25.16b}, v31.16b
    cmtst   v26.16b, v26.16b, v29.16b
    cmtst   v27.16b, v27.16b, v29.16b
    and     v2.16b, v1.16b, v5.16b
    ushr    v3.16b, v1.16b, #4
    and     v26.16b, v26.16b, v28.16b
    and     v27.16b, v27.16b, v28.16b
    orr     v2.16b, v2.16b, v26.16b
    orr     v3.16b, v3.16b, v27.16b
.endm
.macro CODES5_CONST
    ADDR    x9, q5_bitmask
    ldr     q29, [x9]
    ldp     q30, q31, [x9, #16]
    movi    v28.16b, #16
    movi    v5.16b, #15
.endm

FUNC k_dequant_q5_0                         // {f16 d, u32 qh, 16 bytes qs}: d * ((q | hb) - 16)
    CODES5_CONST
    movi    v6.4s, #0
1:  ldr     h0, [x0], #2
    CODES5
    sub     v2.16b, v2.16b, v28.16b
    sub     v3.16b, v3.16b, v28.16b
    PUT16H  v2
    PUT16H  v3
    subs    x1, x1, #1
    b.ne    1b
    ret

FUNC k_dequant_q5_1                         // {f16 d, f16 m, u32 qh, 16 bytes qs}: d * (q | hb) + m
    CODES5_CONST
1:  ldr     s0, [x0], #4                    // d, m
    fcvtl   v4.4s, v0.4h
    dup     v6.4s, v4.s[1]
    CODES5
    PUT16H  v2
    PUT16H  v3
    subs    x1, x1, #1
    b.ne    1b
    ret

FUNC k_dequant_iq4_nl                       // {f16 d, 16 bytes qs}: d * iq4nl_lut[q]
    ADDR    x9, iq4nl_lut
    ldr     q28, [x9]
    movi    v5.16b, #15
    movi    v6.4s, #0
1:  ldr     h0, [x0], #2
    ldr     q1, [x0], #16
    and     v2.16b, v1.16b, v5.16b
    ushr    v3.16b, v1.16b, #4
    tbl     v2.16b, {v28.16b}, v2.16b
    tbl     v3.16b, {v28.16b}, v3.16b
    PUT16H  v2
    PUT16H  v3
    subs    x1, x1, #1
    b.ne    1b
    ret

FUNC k_dequant_mxfp4                        // {u8 e, 16 bytes qs}: e8m0_half(e) * mxfp4_lut[q]
    ADDR    x9, mxfp4_lut
    ldr     q28, [x9]
    movi    v5.16b, #15
1:  ldrb    w9, [x0], #1
    cmp     w9, #2
    b.hs    2f
    movz    w10, #0x0020, lsl #16           // 0x00200000 << e
    lsl     w10, w10, w9
    b       3f
2:  sub     w10, w9, #1
    lsl     w10, w10, #23                   // 2^(e - 128)
3:  fmov    s0, w10
    ldr     q1, [x0], #16
    and     v2.16b, v1.16b, v5.16b
    ushr    v3.16b, v1.16b, #4
    tbl     v2.16b, {v28.16b}, v2.16b
    tbl     v3.16b, {v28.16b}, v3.16b
    PUT16   v2
    PUT16   v3
    subs    x1, x1, #1
    b.ne    1b
    ret

// ---------------------------------------------------------------- 256-element K/IQ/TQ decoders (x1 = blocks)

// Q2_K: {u8 scales[16], u8 qs[64], f16 d, f16 dmin} = 84 bytes
FUNC k_dequant_q2_k
    sub     sp, sp, #80                     // 16 offsets -dmin m, then 16 scales
    movi    v5.16b, #3
    movi    v4.16b, #15
1:  ldr     s0, [x0, #80]                   // d, dmin
    ldr     q1, [x0]                        // scales in the low nibbles, m in the high ones
    fcvtl   v2.4s, v0.4h
    fneg    v2.4s, v2.4s
    ushr    v3.16b, v1.16b, #4
    and     v1.16b, v1.16b, v4.16b
    CODES_FP16 v3
    WIDEN_FP16
    fmul    v16.4s, v16.4s, v2.s[1]
    fmul    v17.4s, v17.4s, v2.s[1]
    fmul    v18.4s, v18.4s, v2.s[1]
    fmul    v19.4s, v19.4s, v2.s[1]
    stp     q16, q17, [sp]
    stp     q18, q19, [sp, #32]
    str     q1, [sp, #64]
    mov     x9, sp                          // offsets cursor
    add     x13, sp, #64                    // scales cursor
    add     x10, x0, #16                    // qs cursor
    mov     w11, #2                         // 2 halves of 128 values
2:  ldp     q24, q25, [x10], #32            // 32 bytes of qs
    mov     w12, #4                         // 4 shifts: 0, 2, 4, 6
3:  ld1r    {v6.4s}, [x9], #4
    ld1r    {v7.16b}, [x13], #1
    and     v2.16b, v24.16b, v5.16b
    PUT16M  v2
    ld1r    {v6.4s}, [x9], #4
    ld1r    {v7.16b}, [x13], #1
    and     v3.16b, v25.16b, v5.16b
    PUT16M  v3
    ushr    v24.16b, v24.16b, #2
    ushr    v25.16b, v25.16b, #2
    subs    w12, w12, #1
    b.ne    3b
    subs    w11, w11, #1
    b.ne    2b
    add     x0, x0, #84
    subs    x1, x1, #1
    b.ne    1b
    add     sp, sp, #80
    ret

// Q3_K: {u8 hmask[32], u8 qs[64], u8 scales[12], f16 d} = 110 bytes
FUNC k_dequant_q3_k
    sub     sp, sp, #32                     // 16 unpacked signed scales
    movi    v5.16b, #3
    movi    v6.4s, #0
    movi    v31.16b, #4
1:  ldr     h0, [x0, #108]                  // d
    // Unpack 12 bytes at x0+96 into 16 6-bit scales (minus 32)
    ldp     w9, w10, [x0, #96]              // aux[0], aux[1]
    ldr     w11, [x0, #104]                 // tmp = aux[2]
    movz    w12, #0x0f0f
    movk    w12, #0x0f0f, lsl #16
    movz    w13, #0x3030
    movk    w13, #0x3030, lsl #16
    lsr     w14, w9, #4                     // aux[2] = ((aux[0]>>4)&0x0f) | ((tmp & 0x30))
    and     w14, w14, w12
    and     w15, w11, w13
    orr     w14, w14, w15
    lsr     w15, w10, #4                    // aux[3] = ((aux[1]>>4)&0x0f) | (((tmp>>2) & 0x30))
    and     w15, w15, w12
    lsr     w16, w11, #2
    and     w16, w16, w13
    orr     w15, w15, w16
    and     w9, w9, w12                     // aux[0] = (aux[0]&0x0f) | ((tmp<<4) & 0x30)
    lsl     w16, w11, #4
    and     w16, w16, w13
    orr     w9, w9, w16
    and     w10, w10, w12                   // aux[1] = (aux[1]&0x0f) | ((tmp<<2) & 0x30)
    lsl     w16, w11, #2
    and     w16, w16, w13
    orr     w10, w10, w16
    stp     w9, w10, [sp]
    stp     w14, w15, [sp, #8]
    ldr     q26, [sp]
    movi    v27.16b, #32
    sub     v26.16b, v26.16b, v27.16b       // 16 signed scales in [-32..31]
    str     q26, [sp]

    ldp     q28, q29, [x0]                  // hmask[0..31]
    add     x10, x0, #32                    // qs cursor
    mov     x9, sp                          // scales cursor
    mov     w11, #2                         // 2 halves of 128 values
    mov     w16, #1                         // hmask bit m
2:  ldp     q24, q25, [x10], #32            // 32 bytes of qs
    mov     w12, #4                         // 4 shifts
3:  dup     v30.16b, w16
    // first 16 values
    ld1r    {v7.16b}, [x9], #1
    and     v2.16b, v24.16b, v5.16b
    cmtst   v17.16b, v28.16b, v30.16b       // 0xff where hmask bit == 1
    bic     v17.16b, v31.16b, v17.16b       // 4 where hmask bit == 0, else 0
    sub     v2.16b, v2.16b, v17.16b
    PUT16M  v2
    // next 16 values
    ld1r    {v7.16b}, [x9], #1
    and     v3.16b, v25.16b, v5.16b
    cmtst   v17.16b, v29.16b, v30.16b
    bic     v17.16b, v31.16b, v17.16b
    sub     v3.16b, v3.16b, v17.16b
    PUT16M  v3
    ushr    v24.16b, v24.16b, #2
    ushr    v25.16b, v25.16b, #2
    lsl     w16, w16, #1
    subs    w12, w12, #1
    b.ne    3b
    subs    w11, w11, #1
    b.ne    2b
    add     x0, x0, #110
    subs    x1, x1, #1
    b.ne    1b
    add     sp, sp, #32
    ret

// The first 16 bytes of Q4_K and Q5_K, {f16 d, f16 dmin, 12 bytes with 8 scales and 8 m of 6 bits} at x0:
// v0.h[0] = d, v28 = the scales (bytes), v26, v27 = the offsets -dmin m. Changes w9-w17, v4 and v29.
.macro K_SCALES
    ldr     s0, [x0]
    fcvtl   v4.4s, v0.4h
    fneg    v4.4s, v4.4s
    ldp     w9, w10, [x0, #4]
    ldr     w11, [x0, #12]
    movz    w12, #0x3f3f
    movk    w12, #0x3f3f, lsl #16
    movz    w13, #0x0f0f
    movk    w13, #0x0f0f, lsl #16
    movz    w14, #0x3030
    movk    w14, #0x3030, lsl #16
    and     w15, w9, w12
    and     w16, w11, w13
    lsr     w17, w9, #2
    and     w17, w17, w14
    orr     w16, w16, w17
    bfi     x15, x16, #32, #32              // 8 scales
    fmov    d28, x15
    and     w15, w10, w12
    lsr     w16, w11, #4
    and     w16, w16, w13
    lsr     w17, w10, #2
    and     w17, w17, w14
    orr     w16, w16, w17
    bfi     x15, x16, #32, #32              // 8 m
    fmov    d29, x15
    ushll   v29.8h, v29.8b, #0
    ucvtf   v29.8h, v29.8h
    fcvtl   v26.4s, v29.4h
    fcvtl2  v27.4s, v29.8h
    fmul    v26.4s, v26.4s, v4.s[1]
    fmul    v27.4s, v27.4s, v4.s[1]
.endm
.macro K_SCALE i                            // sub-block i = 0 or 1 of the pair
    dup     v7.16b, v28.b[\i]
    dup     v6.4s, v26.s[\i]
.endm
.macro K_NEXT_PAIR
    ext     v28.16b, v28.16b, v28.16b, #2
    ext     v26.16b, v26.16b, v27.16b, #8
    ext     v27.16b, v27.16b, v27.16b, #8
.endm

// Q4_K: {f16 d, f16 dmin, u8 scales[12], u8 qs[128]} = 144 bytes
FUNC k_dequant_q4_k
    movi    v5.16b, #15
1:  K_SCALES
    add     x0, x0, #16
    mov     w9, #4
2:  ldp     q1, q2, [x0], #32
    K_SCALE 0
    and     v3.16b, v1.16b, v5.16b
    PUT16M  v3
    and     v3.16b, v2.16b, v5.16b
    PUT16M  v3
    K_SCALE 1
    ushr    v3.16b, v1.16b, #4
    PUT16M  v3
    ushr    v3.16b, v2.16b, #4
    PUT16M  v3
    K_NEXT_PAIR
    subs    w9, w9, #1
    b.ne    2b
    subs    x1, x1, #1
    b.ne    1b
    ret

// 16 codes: the low (shift = 0) or high nibbles of low, and above them the lowest bits of high, which moves on by \bits.
// The mask that drops the other bits of high comes last.
.macro NIBBLE_AND low, high, shift, bits, mask
.if \shift
    ushr    v3.16b, \low\().16b, #4
.else
    mov     v3.16b, \low\().16b
.endif
    sli     v3.16b, \high\().16b, #4
    ushr    \high\().16b, \high\().16b, #\bits
    and     v3.16b, v3.16b, \mask\().16b
.endm

// Q5_K: {f16 d, f16 dmin, 12 bytes scales/mins, 32 bytes qh, 128 bytes qs} = 176 bytes
FUNC k_row_q5_k
    movi    v31.16b, #31
1:  K_SCALES
    ldp     q24, q25, [x0, #16]
    add     x0, x0, #48
    mov     w9, #4
2:  ldp     q1, q2, [x0], #32
    K_SCALE 0
    NIBBLE_AND v1, v24, 0, 1, v31
    PUT16M  v3
    NIBBLE_AND v2, v25, 0, 1, v31
    PUT16M  v3
    K_SCALE 1
    NIBBLE_AND v1, v24, 1, 1, v31
    PUT16M  v3
    NIBBLE_AND v2, v25, 1, 1, v31
    PUT16M  v3
    K_NEXT_PAIR
    subs    w9, w9, #1
    b.ne    2b
    subs    x1, x1, #1
    b.ne    1b
    ret

// Q6_K: {128 bytes ql, 64 bytes qh, 16 int8 scales, f16 d} = 210 bytes
FUNC k_row_q6_k
    movi    v31.16b, #63
    movi    v30.16b, #32
1:  ldr     h4, [x0, #208]
    fcvt    s4, h4
    ldr     q5, [x0, #192]
    add     x10, x0, #128
    CODES_FP16 v5
    WIDEN_FP16
    fmul    v20.4s, v16.4s, v4.s[0]         // the 16 scales in fp32
    fmul    v21.4s, v17.4s, v4.s[0]
    fmul    v22.4s, v18.4s, v4.s[0]
    fmul    v23.4s, v19.4s, v4.s[0]
.macro Q6_16 low, high, shift, scale, i
    NIBBLE_AND \low, \high, \shift, 2, v31
    sub     v3.16b, v3.16b, v30.16b
    CODES_FP16 v3
    WIDEN_FP16
    fmul    v16.4s, v16.4s, \scale\().s[\i]
    fmul    v17.4s, v17.4s, \scale\().s[\i]
    fmul    v18.4s, v18.4s, \scale\().s[\i]
    fmul    v19.4s, v19.4s, \scale\().s[\i]
    stp     q16, q17, [x2], #32
    stp     q18, q19, [x2], #32
.endm
.macro Q6_HALF s0, s1
    ldp     q24, q25, [x0], #32
    ldp     q26, q27, [x0], #32
    ldp     q1, q2, [x10], #32
    Q6_16   v24, v1, 0, \s0, 0
    Q6_16   v25, v2, 0, \s0, 1
    Q6_16   v26, v1, 0, \s0, 2
    Q6_16   v27, v2, 0, \s0, 3
    Q6_16   v24, v1, 1, \s1, 0
    Q6_16   v25, v2, 1, \s1, 1
    Q6_16   v26, v1, 1, \s1, 2
    Q6_16   v27, v2, 1, \s1, 3
.endm
    Q6_HALF v20, v21
    Q6_HALF v22, v23
    add     x0, x0, #82
    subs    x1, x1, #1
    b.ne    1b
    ret

// IQ4_XS: {f16 d, u16 scales_h, u8 scales_l[4], u8 qs[128]} = 136 bytes
FUNC k_dequant_iq4_xs
    ADDR    x9, iq4nl_lut
    ldr     q28, [x9]
    movi    v5.16b, #15
1:  ldr     h4, [x0], #2
    fcvt    s4, h4                          // d
    ldrh    w9, [x0], #2                    // scales_h
    ldr     w10, [x0], #4                   // scales_l (4 bytes = 8 nibbles)
    mov     w11, #8                         // 8 sub-blocks of 32 values
2:  and     w12, w10, #15                   // low 4 bits of scale
    and     w13, w9, #3                     // high 2 bits of scale
    orr     w12, w12, w13, lsl #4
    sub     w12, w12, #32
    scvtf   s0, w12
    fmul    s0, s0, s4                      // dl = d * (ls - 32)
    lsr     w10, w10, #4
    lsr     w9, w9, #2
    ldr     q1, [x0], #16
    and     v2.16b, v1.16b, v5.16b
    ushr    v3.16b, v1.16b, #4
    tbl     v2.16b, {v28.16b}, v2.16b
    tbl     v3.16b, {v28.16b}, v3.16b
    PUT16   v2
    PUT16   v3
    subs    w11, w11, #1
    b.ne    2b
    subs    x1, x1, #1
    b.ne    1b
    ret

// TQ2_0: {u8 qs[64], f16 d} = 66 bytes -> 2 halves of 32 bytes x 4 shifts of 2 bits, code - 1
FUNC k_dequant_tq2_0
    movi    v5.16b, #3
    movi    v6.4s, #0
    movi    v7.16b, #1
1:  ldr     h0, [x0, #64]
    mov     w9, #2
2:  ldp     q24, q25, [x0], #32
    mov     w10, #4
3:  and     v2.16b, v24.16b, v5.16b
    and     v3.16b, v25.16b, v5.16b
    sub     v2.16b, v2.16b, v7.16b
    sub     v3.16b, v3.16b, v7.16b
    PUT16H  v2
    PUT16H  v3
    ushr    v24.16b, v24.16b, #2
    ushr    v25.16b, v25.16b, #2
    subs    w10, w10, #1
    b.ne    3b
    subs    w9, w9, #1
    b.ne    2b
    add     x0, x0, #2                      // skip fp16 d
    subs    x1, x1, #1
    b.ne    1b
    ret

// IQ3_XXS and IQ3_S, see iq3.h. Every product is exact.
.macro IQ3_ROW name, kind, bytes
FUNC \name
    SAVE_D8_D15
    IQ3_CONST \kind
1:  IQ3_HEAD \kind
    mov     w11, #8                         // sub-blocks of 32 values
2:  IQ3_32  \kind, 2, 3
    mov     v0.16b, v10.16b
    PUT16   v2
    PUT16   v3
    ext     v10.16b, v10.16b, v11.16b, #4
    ext     v11.16b, v11.16b, v11.16b, #4
    subs    w11, w11, #1
    b.ne    2b
    add     x0, x0, #\bytes
    subs    x1, x1, #1
    b.ne    1b
    LOAD_D8_D15
    ret
.endm
    IQ3_ROW k_dequant_iq3_xxs, XXS, 98
    IQ3_ROW k_dequant_iq3_s, S, 110

// TQ1_0: {u8 qs[48], u8 qh[4], f16 d} = 54 bytes -> 5 trits/byte (qs[0..31], qs[32..47]), 4 trits/byte (qh[0..3])
// Extracts next trit of 16 bytes \q into \t: t = ((q * 3) >> 8) - 1; q = (q * 3) & 0xff
.macro TRIT16 q, t
    umull   v26.8h, \q\().8b, v30.8b
    umull2  v27.8h, \q\().16b, v30.16b
    uzp2    \t\().16b, v26.16b, v27.16b     // high byte = (q * 3) >> 8
    uzp1    \q\().16b, v26.16b, v27.16b     // low byte  = (q * 3) & 0xff
    sub     \t\().16b, \t\().16b, v31.16b
.endm
FUNC k_dequant_tq1_0
    movi    v6.4s, #0
    movi    v30.16b, #3
    movi    v31.16b, #1
1:  ldr     h0, [x0, #52]
    fcvt    s1, h0
    // qs[0..31] -> 5 x 32 values
    ldp     q24, q25, [x0], #32
    mov     w9, #5
2:  TRIT16  v24, v2
    TRIT16  v25, v3
    PUT16H  v2
    PUT16H  v3
    subs    w9, w9, #1
    b.ne    2b
    // qs[32..47] -> 5 x 16 values
    ldr     q24, [x0], #16
    mov     w9, #5
3:  TRIT16  v24, v2
    PUT16H  v2
    subs    w9, w9, #1
    b.ne    3b
    // qh[0..3] -> 4 x 4 values (16 values)
    ldr     s24, [x0], #4                   // 4 bytes in low lane
    mov     w9, #4
4:  TRIT16  v24, v2
    sxtl    v16.8h, v2.8b
    sxtl    v16.4s, v16.4h
    scvtf   v16.4s, v16.4s
    fmul    v16.4s, v16.4s, v1.s[0]
    str     q16, [x2], #16
    subs    w9, w9, #1
    b.ne    4b
    add     x0, x0, #2                      // skip fp16 d
    subs    x1, x1, #1
    b.ne    1b
    ret

// ---------------------------------------------------------------- universal type lookup & dispatch

// int64_t bare_type_row_bytes(int64_t type, int64_t n_cols): -1 if unsupported or n_cols % blck != 0
FUNC bare_type_row_bytes
    cmp     x0, #MAX_GGML_TYPE
    b.hi    1f
    ADDR    x9, type_table
    add     x10, x0, x0, lsl #1             // type * 3
    add     x9, x9, x10, lsl #3             // type * 24
    ldp     x10, x11, [x9]                  // blck_size, type_bytes
    cbz     x10, 1f
    udiv    x12, x1, x10
    msub    x13, x12, x10, x1
    cbnz    x13, 1f
    mul     x0, x12, x11
    ret
1:  mov     x0, #-1
    ret

// void bare_dequant_row(int64_t type, const uint8_t *src, int64_t n_cols, float *dst)
FUNC bare_dequant_row
    cmp     x0, #MAX_GGML_TYPE
    b.hi    1f
    ADDR    x9, type_table
    add     x10, x0, x0, lsl #1
    add     x9, x9, x10, lsl #3
    ldr     x10, [x9]                       // blck_size
    ldr     x11, [x9, #16]                  // fn
    cbz     x11, 1f
    mov     x0, x1                          // src
    udiv    x1, x2, x10                     // n_blocks
    mov     x2, x3                          // dst
    br      x11
1:  mov     x1, x0
    STR     x0, "unsupported ggml tensor type %lld"
    b       _bare_fail

// ---------------------------------------------------------------- NEON row quantizers (float -> Q8_0 / Q4_0)

// k_convert_q8(w, groups, out, row_fn, bytes): kept for qwen35/tests/kernels.c compatibility
FUNC k_convert_q8
    PROLOGUE
    sub     sp, sp, #(1024 + 256 + 32)
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
1:  mov     x0, x19
    mov     x1, #1
    mov     x2, sp
    blr     x22
    mov     x0, sp
    mov     x1, #8
    add     x2, sp, #1024
    add     x3, sp, #1280
    bl      _k_quant_row
    add     x9, sp, #1024
    add     x10, sp, #1280
    mov     w11, #8
2:  ldr     s0, [x10], #4
    fcvt    h0, s0
    ldp     q1, q2, [x9], #32
    str     h0, [x21], #2
    stp     q1, q2, [x21], #32
    subs    w11, w11, #1
    b.ne    2b
    add     x19, x19, x23
    subs    x20, x20, #1
    b.ne    1b
    add     sp, sp, #(1024 + 256 + 32)
    EPILOGUE

// void k_quant_q8_row(const float *src, int64_t n_cols, uint8_t *dst): n_cols multiple of 32. The arithmetic of k_quant_row,
// written straight into blocks. An all-zero block gives 0 * inf = NaN, which fcvtns turns into the 0 we want.
FUNC k_quant_q8_row
    lsr     x1, x1, #5                      // blocks of 32
    movz    w9, #0x42fe, lsl #16            // 127.0
    fmov    s30, w9
    fmov    s31, #1.0
    fdiv    s31, s31, s30
1:  ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x0], #32
    ldp     q20, q21, [x0], #32
    ldp     q22, q23, [x0], #32
    fabs    v0.4s, v16.4s
    fabs    v1.4s, v17.4s
    fabs    v2.4s, v18.4s
    fabs    v3.4s, v19.4s
    fabs    v4.4s, v20.4s
    fabs    v5.4s, v21.4s
    fabs    v6.4s, v22.4s
    fabs    v7.4s, v23.4s
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v4.4s, v4.4s, v5.4s
    fmax    v6.4s, v6.4s, v7.4s
    fmax    v0.4s, v0.4s, v2.4s
    fmax    v4.4s, v4.4s, v6.4s
    fmax    v0.4s, v0.4s, v4.4s
    fmaxv   s0, v0.4s
    fdiv    s1, s30, s0
    fmul    s4, s0, s31
    fcvt    h4, s4
    .irp    r, v16, v17, v18, v19, v20, v21, v22, v23
    fmul    \r\().4s, \r\().4s, v1.s[0]
    .endr
    .irp    r, v16, v17, v18, v19, v20, v21, v22, v23
    fcvtns  \r\().4s, \r\().4s
    .endr
    uzp1    v16.8h, v16.8h, v17.8h          // |code| <= 127
    uzp1    v18.8h, v18.8h, v19.8h
    uzp1    v20.8h, v20.8h, v21.8h
    uzp1    v22.8h, v22.8h, v23.8h
    uzp1    v16.16b, v16.16b, v18.16b
    uzp1    v17.16b, v20.16b, v22.16b
    str     h4, [x2], #2
    stp     q16, q17, [x2], #32
    subs    x1, x1, #1
    b.ne    1b
    ret

// void k_quant_q4_row(const float *src, int64_t n_cols, uint8_t *dst): NEON symmetric Q4_0, n_cols % 32 == 0
FUNC k_quant_q4_row
    lsr     x1, x1, #5                      // blocks of 32
    fmov    v28.4s, #8.0
    movi    v26.4s, #0
    movz    w10, #0x4170, lsl #16           // 15.0
    dup     v27.4s, w10
    fmov    s31, #-8.0
1:  ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x0], #32
    ldp     q20, q21, [x0], #32
    ldp     q22, q23, [x0], #32
    // Find signed extreme value (largest |x| with its sign) -> maps to -8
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
    fabs    s1, s0
    fabs    s5, s4
    fcmp    s1, s5
    fcsel   s0, s0, s4, gt                  // signed max-abs
    fdiv    s1, s0, s31                     // d = max / -8.0
    fcmp    s1, #0.0
    fmov    s2, #1.0
    fdiv    s2, s2, s1                      // id = 1/d (or 0 if d == 0)
    fmov    s3, wzr
    fcsel   s2, s3, s2, eq
    fcvt    h1, s1
    str     h1, [x2], #2
.macro Q4_R r
    fmul    \r\().4s, \r\().4s, v2.s[0]
    fadd    \r\().4s, \r\().4s, v28.4s
    frintn  \r\().4s, \r\().4s
    fmax    \r\().4s, \r\().4s, v26.4s
    fmin    \r\().4s, \r\().4s, v27.4s
    fcvtzs  \r\().4s, \r\().4s
.endm
    Q4_R    v16
    Q4_R    v17
    Q4_R    v18
    Q4_R    v19
    Q4_R    v20
    Q4_R    v21
    Q4_R    v22
    Q4_R    v23
    xtn     v16.4h, v16.4s
    xtn2    v16.8h, v17.4s
    xtn     v18.4h, v18.4s
    xtn2    v18.8h, v19.4s
    xtn     v16.8b, v16.8h
    xtn2    v16.16b, v18.8h                 // low 16 nibbles
    xtn     v20.4h, v20.4s
    xtn2    v20.8h, v21.4s
    xtn     v22.4h, v22.4s
    xtn2    v22.8h, v23.4s
    xtn     v20.8b, v20.8h
    xtn2    v20.16b, v22.8h                 // high 16 nibbles
    shl     v20.16b, v20.16b, #4
    orr     v16.16b, v16.16b, v20.16b
    str     q16, [x2], #16
    subs    x1, x1, #1
    b.ne    1b
    ret

// ---------------------------------------------------------------- parallel converters & screen builder

// const float *bare_to_f32(const uint8_t *src, int64_t type, int64_t n_elems)
FUNC bare_to_f32
    cmp     x1, #TYPE_F32
    b.ne    1f
    ret
1:  PROLOGUE
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    lsl     x0, x2, #2
    bl      _bare_alloc
    mov     x22, x0
    mov     x0, x20
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      _bare_dequant_row
    mov     x0, x22
    EPILOGUE

// dispatch_apply_f worker: x0 = {src, type, cols, src_rb, dst, dst_rb, quant_fn}
.p2align 4
conv_row_job:
    PROLOGUE
    mov     x19, x0
    mov     x20, x1                         // row index
    ldr     x21, [x19, #16]                 // cols
    lsl     x0, x21, #2
    bl      _malloc
    cmp     x0, #0
    FAIL_IF eq, "out of memory"
    mov     x22, x0
    ldr     x0, [x19, #8]                   // type
    ldr     x9, [x19, #0]                   // src
    ldr     x10, [x19, #24]                 // src_rb
    madd    x1, x20, x10, x9
    mov     x2, x21
    mov     x3, x22
    bl      _bare_dequant_row
    mov     x0, x22
    mov     x1, x21
    ldr     x9, [x19, #32]                  // dst
    ldr     x10, [x19, #40]                 // dst_rb
    madd    x2, x20, x10, x9
    ldr     x9, [x19, #48]                  // quant_fn
    blr     x9
    mov     x0, x22
    bl      _free
    EPILOGUE

// uint8_t *bare_to_q8_into(const uint8_t *src, int64_t type, int64_t cols, int64_t rows, uint8_t *dst)
FUNC bare_to_q8_into
    PROLOGUE
    sub     sp, sp, #64
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x0, x20
    mov     x1, x21
    bl      _bare_type_row_bytes
    cmp     x0, #0
    mov     x1, x20
    FAIL_IF lt, "unsupported ggml tensor type %lld"
    mov     x24, x0                         // src_rb
    lsr     x9, x21, #5
    mov     w10, #34
    mul     x25, x9, x10                    // dst_rb
    cmp     x20, #TYPE_Q8_0
    b.ne    1f
    mov     x0, x23
    mov     x1, x19
    mul     x2, x25, x22
    bl      _memcpy
    mov     x0, x23
    b       2f
1:  stp     x19, x20, [sp]
    stp     x21, x24, [sp, #16]
    stp     x23, x25, [sp, #32]
    ADDR    x9, _k_quant_q8_row
    str     x9, [sp, #48]
    mov     x0, x22
    mov     x1, #0
    mov     x2, sp
    ADDR    x3, conv_row_job
    bl      _dispatch_apply_f
    mov     x0, x23
2:  add     sp, sp, #64
    EPILOGUE

// const uint8_t *bare_to_q8(const uint8_t *src, int64_t type, int64_t cols, int64_t rows)
FUNC bare_to_q8
    cmp     x1, #TYPE_Q8_0
    b.ne    1f
    ret
1:  PROLOGUE
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    lsr     x9, x2, #5
    mov     w10, #34
    mul     x0, x9, x10
    mul     x0, x0, x3
    bl      _bare_alloc
    mov     x4, x0
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x22
    bl      _bare_to_q8_into
    EPILOGUE

// uint8_t *bare_to_q4_into(const uint8_t *src, int64_t type, int64_t cols, int64_t rows, uint8_t *dst)
FUNC bare_to_q4_into
    PROLOGUE
    sub     sp, sp, #64
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x0, x20
    mov     x1, x21
    bl      _bare_type_row_bytes
    cmp     x0, #0
    mov     x1, x20
    FAIL_IF lt, "unsupported ggml tensor type %lld"
    mov     x24, x0
    lsr     x9, x21, #5
    mov     w10, #18
    mul     x25, x9, x10
    cmp     x20, #TYPE_Q4_0
    b.ne    1f
    mov     x0, x23
    mov     x1, x19
    mul     x2, x25, x22
    bl      _memcpy
    mov     x0, x23
    b       2f
1:  stp     x19, x20, [sp]
    stp     x21, x24, [sp, #16]
    stp     x23, x25, [sp, #32]
    ADDR    x9, _k_quant_q4_row
    str     x9, [sp, #48]
    mov     x0, x22
    mov     x1, #0
    mov     x2, sp
    ADDR    x3, conv_row_job
    bl      _dispatch_apply_f
    mov     x0, x23
2:  add     sp, sp, #64
    EPILOGUE

// bare_pack_screen and bare_pack_screen_at are implemented in C NEON SIMD in src/core/screen.c.


// ---------------------------------------------------------------- universal embedding & 4-row exact output

// void bare_embed_row(const engine *e, int64_t token, float *out)
FUNC bare_embed_row
    PROLOGUE
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     x22, [x19, #E_EMBD_TYPE]
    ldr     x23, [x19, #E_N_EMBD]
    mov     x0, x22
    mov     x1, x23
    bl      _bare_type_row_bytes
    ldr     x9, [x19, #E_EMBD]
    madd    x1, x20, x0, x9
    mov     x0, x22
    mov     x2, x23
    mov     x3, x21
    bl      _bare_dequant_row
    EPILOGUE

// void bare_rows4(const void *e, int64_t row, float *out): exact scores of 4 output rows of ANY GGML type
// against the normalized hidden state (15-bit quantized in e->pack, exact f32 in e->scratch).
FUNC bare_rows4
    // Fast 15-bit exact NEON sdot paths (zero 16KB stack dequant roundtrip!) when 4 full rows remain
    ldr     x9, [x0, #E_N_VOCAB]
    add     x10, x1, #4
    cmp     x10, x9
    b.hi    0f
    ldr     x9, [x0, #E_OUT_TYPE]
    ldr     x10, [x0, #E_N_EMBD]
    cmp     x9, #TYPE_Q6_K
    b.eq    10f
    cmp     x9, #TYPE_Q4_0
    b.eq    11f
    cmp     x9, #TYPE_Q8_0
    b.eq    12f
    b       0f
10: tst     x10, #255
    b.ne    0f
    lsr     x4, x10, #8                     // nb256
    mov     w9, #210
    mul     x9, x4, x9                      // rb
    ldr     x10, [x0, #E_OUTPUT]
    madd    x10, x1, x9, x10                // w
    mov     x5, x2                          // out
    ldr     x2, [x0, #E_PACK]               // hi
    ldr     x11, [x0, #E_WIDTH]
    add     x3, x2, x11                     // scales
    add     x6, x3, x11, lsl #1             // lo
    mov     x0, x10
    mov     x1, x9
    b       _k_q6_k_dot_4x1
11: tst     x10, #31
    b.ne    0f
    lsr     x4, x10, #5                     // nb32
    mov     w9, #18
    mul     x9, x4, x9                      // rb
    ldr     x10, [x0, #E_OUTPUT]
    madd    x10, x1, x9, x10
    mov     x5, x2
    ldr     x2, [x0, #E_PACK]
    ldr     x11, [x0, #E_WIDTH]
    add     x3, x2, x11
    add     x6, x3, x11, lsl #1
    mov     x0, x10
    mov     x1, x9
    b       _k_q4_dot_4x1
12: tst     x10, #31
    b.ne    0f
    lsr     x4, x10, #5                     // nb32
    mov     w9, #34
    mul     x9, x4, x9                      // rb
    ldr     x10, [x0, #E_OUTPUT]
    madd    x10, x1, x9, x10
    mov     x5, x2
    ldr     x2, [x0, #E_PACK]
    ldr     x11, [x0, #E_WIDTH]
    add     x3, x2, x11
    add     x6, x3, x11, lsl #1
    mov     x0, x10
    mov     x1, x9
    b       _k_dot_4x1
0:  PROLOGUE
    mov     x19, x0                         // engine
    mov     x20, x1                         // starting row
    mov     x21, x2                         // out[4]
    ldr     x22, [x19, #E_OUT_TYPE]
    ldr     x23, [x19, #E_N_EMBD]
    mov     x0, x22
    mov     x1, x23
    bl      _bare_type_row_bytes
    mov     x24, x0                         // row bytes
    ldr     x9, [x19, #E_OUTPUT]
    madd    x25, x20, x24, x9               // first row ptr
    ldr     x26, [x19, #E_SCRATCH]          // normalized hidden state
    // Stack buffer for 1 decoded row: round up n_embd * 4 to 16B
    lsl     x27, x23, #2
    add     x27, x27, #15
    and     x27, x27, #~15
    sub     sp, sp, x27
    mov     w28, #4
1:  ldr     x9, [x19, #E_N_VOCAB]
    cmp     x20, x9
    b.hs    3f
    mov     x0, x22
    mov     x1, x25
    mov     x2, x23
    mov     x3, sp
    bl      _bare_dequant_row
    mov     x0, sp
    mov     x1, x26
    mov     x2, #0
    mov     x3, x23
    mov     x4, #1
    mov     x5, x21
    mov     x6, #0
    bl      _k_f32_dot_1xN
    add     x21, x21, #4
    add     x25, x25, x24
    b       4f
3:  movz    w9, #0xff80, lsl #16            // -inf for padded rows >= n_vocab
    str     w9, [x21], #4
4:  add     x20, x20, #1
    subs    w28, w28, #1
    b.ne    1b
    add     sp, sp, x27
    EPILOGUE

// void k_f32_dot_1xN(const float *w, const float *x, int64_t x_stride_bytes, int64_t cols,
//                    int64_t n_tok, float *dst, int64_t dst_stride_bytes)
// Leaf NEON dot product of one decoded L1-hot row w[cols] against n_tok activation rows x[t][cols].
// Processes pairs of tokens simultaneously (8 FMA accumulators, loading w once per 2 tokens). cols is a multiple of 16.
FUNC k_f32_dot_1xN
    cmp     x4, #1
    b.eq    4f
1:  cmp     x4, #2
    b.lo    3f
    mov     x9, x0                          // w
    mov     x10, x1                         // x[t]
    add     x11, x1, x2                     // x[t+1]
    mov     x12, x3                         // cols (multiple of 32)
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
2:  ldp     q16, q17, [x9], #32
    ldp     q18, q19, [x9], #32
    ldp     q20, q21, [x10], #32
    ldp     q22, q23, [x10], #32
    fmla    v0.4s, v16.4s, v20.4s
    fmla    v1.4s, v17.4s, v21.4s
    fmla    v2.4s, v18.4s, v22.4s
    fmla    v3.4s, v19.4s, v23.4s
    ldp     q20, q21, [x11], #32
    ldp     q22, q23, [x11], #32
    fmla    v4.4s, v16.4s, v20.4s
    fmla    v5.4s, v17.4s, v21.4s
    fmla    v6.4s, v18.4s, v22.4s
    fmla    v7.4s, v19.4s, v23.4s
    subs    x12, x12, #16
    b.ne    2b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    fadd    v4.4s, v4.4s, v6.4s
    faddp   v4.4s, v4.4s, v4.4s
    faddp   s4, v4.2s
    str     s0, [x5]
    add     x5, x5, x6
    str     s4, [x5]
    add     x5, x5, x6
    add     x1, x1, x2, lsl #1
    sub     x4, x4, #2
    b       1b
3:  cbz     x4, 6f
4:  mov     x9, x0                          // a token alone: also 8 chains of sums, or the latency of fmla would decide
    mov     x10, x1
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
    subs    x12, x3, #32
    b.lo    55f
5:  ldp     q16, q17, [x9], #32
    ldp     q18, q19, [x9], #32
    ldp     q20, q21, [x9], #32
    ldp     q22, q23, [x9], #32
    ldp     q24, q25, [x10], #32
    ldp     q26, q27, [x10], #32
    ldp     q28, q29, [x10], #32
    ldp     q30, q31, [x10], #32
    fmla    v0.4s, v16.4s, v24.4s
    fmla    v1.4s, v17.4s, v25.4s
    fmla    v2.4s, v18.4s, v26.4s
    fmla    v3.4s, v19.4s, v27.4s
    fmla    v4.4s, v20.4s, v28.4s
    fmla    v5.4s, v21.4s, v29.4s
    fmla    v6.4s, v22.4s, v30.4s
    fmla    v7.4s, v23.4s, v31.4s
    subs    x12, x12, #32
    b.hs    5b
55: tbz     x12, #4, 56f                    // -32 or -16: 16 more
    ldp     q16, q17, [x9]
    ldp     q18, q19, [x9, #32]
    ldp     q24, q25, [x10]
    ldp     q26, q27, [x10, #32]
    fmla    v0.4s, v16.4s, v24.4s
    fmla    v1.4s, v17.4s, v25.4s
    fmla    v2.4s, v18.4s, v26.4s
    fmla    v3.4s, v19.4s, v27.4s
56: fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x5]
6:  ret
