// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Q8_0 matrix products on Apple's matrix unit (AMX), programmed directly. The assembler does not know
// these instructions, so they are written as numbers. Apple documents none of this: M3
// only (8 x 16 bit products). Encodings: https://github.com/corsix/amx
//
// The weights are rearranged once: for 256 rows and 32 columns, 256 codes per column, then the 256
// scales (16-bit floats). The 4 performance cores share one matrix unit, so what counts is how much
// each of its instructions does. Depending on the number of tokens:
//   1        vecint: 256 weights times one activation, 4 blocks of columns side by side
//   2 - 8    vecint: the same for 4 tokens
//   9 - 31   matint: 64 weights times 16 tokens
//   32 on    fma16: 32 weights times 64 tokens, as 16-bit floats: worth converting the weights. The sums
//            are 16-bit floats too, twice as fast; a last group of at most 32 tokens has 32-bit sums
// The integer forms take activations of 16 bits and add up blocks of 32 columns in 32 bits; NEON then
// multiplies these sums by the scales of the blocks.
#include "asm.h"

.macro AMX op, reg                          // the operand is always one general register, by number
    .inst   0x00201000 | (\op) << 5 | (\reg)
.endm
.macro LDX reg
    AMX     0, \reg
.endm
.macro LDY reg
    AMX     1, \reg
.endm
.macro STZ reg
    AMX     5, \reg
.endm
.macro STZI reg
    AMX     7, \reg
.endm
.macro FMA16 reg
    AMX     15, \reg
.endm
.macro VECINT reg
    AMX     18, \reg
.endm
.macro MATINT reg
    AMX     20, \reg
.endm
.macro AMX_ON
    nop
    nop
    nop
    AMX     17, 0
.endm
.macro AMX_OFF
    nop
    nop
    nop
    AMX     17, 1
.endm
#define FOUR_REGS (1 << 62 | 1 << 60)       // ldx, ldy: 256 bytes, aligned
#define TWO_REGS  (1 << 62)                 // stz: 128 bytes, aligned
#define I8_I16    (1 << 63 | 1 << 26 | 12 << 42)    // signed 8-bit x, signed 16-bit y, 32-bit z
#define OUTER     (8 << 47)                 // matint: every x times every y
#define CLEAR     (3 << 32)                 // matint: z = 0
#define FOUR_VEC  (1 << 31 | 1 << 25)       // vecint: 4 registers of x, to z rows 16 apart
#define ONE_Y     (7 << 32)                 // vecint: all times the y at the offset
#define NEW_SUM   (10 << 47)                // vecint: x * y instead of z + x * y

#define WIDE      (1 << 62)                 // fma16: 32-bit sums
#define FIRST     (1 << 27)                 // fma16: x * y instead of z + x * y

#define CODES 8192                          // bytes of codes in a block of 256 rows and 32 columns
#define BLOCK AMX_BLOCK
#define MANY  AMX_MANY
#define FEW   8                             // up to here vecint is faster, it does no work for absent tokens

// A product, seen by one thread: struct amx_product
#define A_W       0
#define A_ROWS    8
#define A_COLS    16
#define A_N       24
#define A_OUT     32
#define A_STRIDE  40                        // floats between the results of two tokens
#define A_WORK    48                        // activations: 256 scales, then the codes
#define A_NEXT    56                        // address of the counter of rows, shared by the threads
#define A_TILE    64                        // 64 * cols bytes of this thread
#define WORK_CODES AMX_CODES

// Rotates the index bits of 8 registers by one; three times transposes 8 rows.
.macro SHUFFLE count, size, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7
    zip1    \b0\().\count\size, \a0\().\count\size, \a4\().\count\size
    zip2    \b1\().\count\size, \a0\().\count\size, \a4\().\count\size
    zip1    \b2\().\count\size, \a1\().\count\size, \a5\().\count\size
    zip2    \b3\().\count\size, \a1\().\count\size, \a5\().\count\size
    zip1    \b4\().\count\size, \a2\().\count\size, \a6\().\count\size
    zip2    \b5\().\count\size, \a2\().\count\size, \a6\().\count\size
    zip1    \b6\().\count\size, \a3\().\count\size, \a7\().\count\size
    zip2    \b7\().\count\size, \a3\().\count\size, \a7\().\count\size
.endm
.macro TRANSPOSE count, size                       // v0-v7 -> v16-v23
    SHUFFLE \count, \size, v0, v1, v2, v3, v4, v5, v6, v7, v16, v17, v18, v19, v20, v21, v22, v23
    SHUFFLE \count, \size, v16, v17, v18, v19, v20, v21, v22, v23, v0, v1, v2, v3, v4, v5, v6, v7
    SHUFFLE \count, \size, v0, v1, v2, v3, v4, v5, v6, v7, v16, v17, v18, v19, v20, v21, v22, v23
.endm

.macro TWO_COLUMNS reg
    st1     {\reg\().d}[0], [x16], x17
    st1     {\reg\().d}[1], [x16], x17
.endm
.macro PACK_16_COLUMNS                      // 8 rows at x4-x11, columns to x16
    ldr     q0, [x4], #16
    ldr     q1, [x5], #16
    ldr     q2, [x6], #16
    ldr     q3, [x7], #16
    ldr     q4, [x8], #16
    ldr     q5, [x9], #16
    ldr     q6, [x10], #16
    ldr     q7, [x11], #16
    TRANSPOSE 16, b
    .irp r, v16, v17, v18, v19, v20, v21, v22, v23
    TWO_COLUMNS \r
    .endr
.endm

.text
// void k_amx_pack(const uint8_t *q8, size_t rb, size_t nb, uint8_t *out): 256 rows -> nb * AMX_BLOCK bytes
FUNC k_amx_pack
    mov     x13, #0                         // group of 8 rows
1:  add     x12, x3, x13, lsl #3
    .irp r, 4, 5, 6, 7, 8, 9, 10, 11
    mov     x\r, x0
    add     x0, x0, x1
    .endr
    ubfx    x14, x13, #3, #2                // the scales are in the order of the sums: 64 rows, row mod 4, row / 4
    ubfx    x15, x13, #0, #3
    lsl     x14, x14, #7
    add     x14, x14, x15, lsl #2
    add     x14, x14, #CODES
    add     x14, x14, x3
    mov     x15, x2
2:  mov     x16, x12
    mov     x17, #256
    ldr     h0, [x4], #2
    ldr     h1, [x5], #2
    ldr     h2, [x6], #2
    ldr     h3, [x7], #2
    ldr     h4, [x8], #2
    ldr     h5, [x9], #2
    ldr     h6, [x10], #2
    ldr     h7, [x11], #2
    str     h0, [x14]
    str     h1, [x14, #32]
    str     h2, [x14, #64]
    str     h3, [x14, #96]
    str     h4, [x14, #2]
    str     h5, [x14, #34]
    str     h6, [x14, #66]
    str     h7, [x14, #98]
    PACK_16_COLUMNS
    PACK_16_COLUMNS
    mov     w16, #BLOCK
    add     x12, x12, x16
    add     x14, x14, x16
    subs    x15, x15, #1
    b.ne    2b
    add     x13, x13, #1
    cmp     x13, #32
    b.ne    1b
    ret

// s0 = what takes the x2 floats at x1 to 16 bits, s1 = 1 / s0. Changes v0-v7, x2, x3
.p2align 4
range:
    movi    v0.4s, #0x2f, lsl #24           // tiny, for a vector of zeros
    mov     x3, x1
    .irp r, v1, v2, v3
    mov     \r\().16b, v0.16b
    .endr
1:  ldp     q4, q5, [x3], #32
    ldp     q6, q7, [x3], #32
    fabs    v4.4s, v4.4s
    fabs    v5.4s, v5.4s
    fabs    v6.4s, v6.4s
    fabs    v7.4s, v7.4s
    fmax    v0.4s, v0.4s, v4.4s
    fmax    v1.4s, v1.4s, v5.4s
    fmax    v2.4s, v2.4s, v6.4s
    fmax    v3.4s, v3.4s, v7.4s
    subs    x2, x2, #16
    b.ne    1b
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v0.4s, v0.4s, v2.4s
    fmaxv   s1, v0.4s
    mov     w3, #32767
    scvtf   s2, w3
    fdiv    s0, s2, s1
    fdiv    s1, s1, s2
    ret

// void k_amx_quant(const float *x, size_t cols, size_t t, size_t n, uint8_t *work): activations of token t of
// n, in the layout that amx_work reads for n tokens. The integer forms go up to 32767.
FUNC k_amx_quant
    mov     x9, x30
    mov     x10, x0
    mov     x11, x1
    mov     x12, x2
    mov     x13, x3
    mov     x1, x10
    mov     x2, x11
    bl      range
    mov     x30, x9
    str     s1, [x4, x12, lsl #2]
    add     x5, x4, #WORK_CODES
    mov     x6, #64
    cmp     x13, #MANY
    b.hs    3f
    cmp     x13, #FEW
    b.hi    2f
    mul     x9, x11, x12                    // 16 bits, token after token
    add     x5, x5, x9, lsl #1
1:  ldp     q4, q5, [x10], #32
    fmul    v4.4s, v4.4s, v0.s[0]
    fmul    v5.4s, v5.4s, v0.s[0]
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    str     q4, [x5], #16
    subs    x11, x11, #8
    b.ne    1b
    ret
2:  lsr     x9, x12, #4                     // 32 bits, of which AMX reads 16: 16 tokens per column
    mul     x9, x9, x11
    add     x5, x5, x9, lsl #6
    and     x9, x12, #15
    add     x5, x5, x9, lsl #2
4:  ldr     q4, [x10], #16
    fmul    v4.4s, v4.4s, v0.s[0]
    fcvtns  v4.4s, v4.4s
    .irp i, 0, 1, 2, 3
    st1     {v4.s}[\i], [x5], x6
    .endr
    subs    x11, x11, #4
    b.ne    4b
    ret
3:  movi    v2.4s, #0x44, lsl #24           // 512: 16-bit floats up to 64, so that the 16-bit sums, below
    fdiv    s0, s0, s2                      // 64 times the sum of a row's weights, stay under 65504
    fmul    s1, s1, s2
    str     s1, [x4, x12, lsl #2]
    lsl     x9, x11, #8                     // a row per token behind the panels, for k_amx_columns
    add     x5, x5, x9
    mul     x9, x11, x12
    add     x5, x5, x9, lsl #1
5:  ldp     q4, q5, [x10], #32
    ldp     q6, q7, [x10], #32
    .irp r, v4, v5, v6, v7
    fmul    \r\().4s, \r\().4s, v0.s[0]
    .endr
    fcvtn   v4.4h, v4.4s
    fcvtn2  v4.8h, v5.4s
    fcvtn   v6.4h, v6.4s
    fcvtn2  v6.8h, v7.4s
    stp     q4, q6, [x5], #32
    subs    x11, x11, #16
    b.ne    5b
    ret

// void k_amx_columns(uint8_t *work, size_t cols, size_t job): when all tokens of a batch of MANY or more
// are in work, turns them into panels of 32 tokens, column after column. A job is 256 columns of a
// panel, so that no cache line is written by two threads: cols / 256 jobs per panel, all to be done.
FUNC k_amx_columns
    add     x0, x0, #WORK_CODES
    lsr     x9, x1, #8
    udiv    x10, x2, x9                     // panel
    msub    x11, x10, x9, x2                // columns / 256
    mul     x12, x10, x1
    lsl     x12, x12, #6                    // bytes of 32 tokens, as rows or as columns
    add     x13, x0, x1, lsl #8
    add     x13, x13, x12
    add     x13, x13, x11, lsl #9           // rows
    add     x14, x0, x12
    add     x14, x14, x11, lsl #14          // columns
    lsl     x15, x1, #1                     // bytes per row
    mov     x16, #32
1:  mov     x17, x13
    mov     x9, x14
    mov     x10, #4                         // 8 columns: 4 times 8 tokens
2:  .irp r, q0, q1, q2, q3, q4, q5, q6, q7
    ldr     \r, [x17]
    add     x17, x17, x15
    .endr
    TRANSPOSE 8, h
    str     q16, [x9]
    str     q17, [x9, #64]
    str     q18, [x9, #128]
    str     q19, [x9, #192]
    str     q20, [x9, #256]
    str     q21, [x9, #320]
    str     q22, [x9, #384]
    str     q23, [x9, #448]
    add     x9, x9, #16
    subs    x10, x10, #1
    b.ne    2b
    add     x13, x13, #16
    add     x14, x14, #512
    subs    x16, x16, #1
    b.ne    1b
    ret

// void amx_work(const struct amx_product *p): one thread's part of out[t][r] = w[r] . x[t], until no row
// is left. rows and cols are multiples of 256.
FUNC amx_work
    ldr     x9, [x0, #A_N]
    cmp     x9, #MANY
    b.hs    tiles_f16
    cmp     x9, #FEW
    b.hi    tiles
    cmp     x9, #1
    b.ne    tiles4
    b       tiles1

// Adds blocks of sums, times their scales, to the results of 64 rows. x0 = sums, x1 = bytes from one
// block of sums to the next, x2 = scales, x3 = blocks, x4 = results, x5 = 0 to start from zero, x6 = 0
// or the token's scale, after the last blocks. Until then the results are in the order of the sums.
// Row 16 j + 4 lane + q is in register 16 + 4 j + q. Changes v0-v7, v16-v31, x0, x2, x3, x7
.macro EIGHT a, b
    ldp     q0, q1, [x0], #32
    ldr     q2, [x2], #16
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    fcvtl   v3.4s, v2.4h
    fcvtl2  v2.4s, v2.8h
    fmla    \a\().4s, v0.4s, v3.4s
    fmla    \b\().4s, v1.4s, v2.4s
.endm
.p2align 4
accumulate:
    sub     x1, x1, #256
    mov     w7, #(BLOCK - 128)
    cbz     x5, 1f
    ld1     {v16.4s-v19.4s}, [x4], #64
    ld1     {v20.4s-v23.4s}, [x4], #64
    ld1     {v24.4s-v27.4s}, [x4], #64
    ld1     {v28.4s-v31.4s}, [x4]
    sub     x4, x4, #192
    b       2f
1:  .irp r, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31
    movi    \r\().2d, #0
    .endr
2:  EIGHT   v16, v20
    EIGHT   v24, v28
    EIGHT   v17, v21
    EIGHT   v25, v29
    EIGHT   v18, v22
    EIGHT   v26, v30
    EIGHT   v19, v23
    EIGHT   v27, v31
    add     x0, x0, x1
    add     x2, x2, x7
    subs    x3, x3, #1
    b.ne    2b
    cbz     x6, 3f
    ld1r    {v0.4s}, [x6]
    .irp r, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31
    fmul    \r\().4s, \r\().4s, v0.4s
    .endr
    st4     {v16.4s-v19.4s}, [x4], #64
    st4     {v20.4s-v23.4s}, [x4], #64
    st4     {v24.4s-v27.4s}, [x4], #64
    st4     {v28.4s-v31.4s}, [x4]
    ret
3:  st1     {v16.4s-v19.4s}, [x4], #64
    st1     {v20.4s-v23.4s}, [x4], #64
    st1     {v24.4s-v27.4s}, [x4], #64
    st1     {v28.4s-v31.4s}, [x4]
    ret

.macro ENTER bytes                          // x19 = request, x20 = blocks per row, x22 = bytes per 256 rows
    PROLOGUE
    sub     x9, sp, #\bytes
    and     sp, x9, #-256
    mov     x19, x0
    ldr     x20, [x19, #A_COLS]
    lsr     x20, x20, #5
    mov     w9, #BLOCK
    mul     x22, x20, x9
    AMX_ON
.endm
.macro LEAVE
    AMX_OFF
    mov     sp, x29
    EPILOGUE
.endm
.macro NEXT rows, done                      // x24 = row
    ldr     x9, [x19, #A_NEXT]
    mov     x10, #\rows
    ldadd   x10, x24, [x9]
    and     x24, x24, #0xffffffff           // above: the pass
    ldr     x9, [x19, #A_ROWS]
    cmp     x24, x9
    b.hs    \done
.endm

.macro VEC_OPERAND reg                      // vecint of 4 x registers and one y lane, z = x * y
    movz    \reg, #0x8000, lsl #48          // I8_I16 | FOUR_VEC | ONE_Y | NEW_SUM
    .irp    bits, 12 << 42, 10 << 47, 7 << 32, 1 << 31 | 1 << 25, 1 << 26
    mov     x9, #(\bits)
    orr     \reg, \reg, x9
    .endr
.endm
.macro STORE_Z                              // all 64 rows to x10. Changes x9
    mov     x9, #TWO_REGS
    orr     x10, x10, x9
    mov     x9, #(2 << 56)
    add     x9, x9, #128
    .rept   32
    STZ     10
    add     x10, x10, x9
    .endr
.endm

// One thread, one token: takes 256 rows at a time. Four blocks side by side, so that no product waits
// for the previous one: block s is in z rows 16 g + 4 s + q. x0 = request
.p2align 4
tiles1:
    ENTER   4096
1:  NEXT    256, 9f
    ldr     x25, [x19, #A_W]
    lsr     x9, x24, #8
    madd    x25, x9, x22, x25               // block
    ldr     x23, [x19, #A_WORK]
    add     x23, x23, #WORK_CODES           // codes of the token
    mov     x21, #0                         // blocks done
2:  mov     x9, #FOUR_REGS
    orr     x8, x23, x9
    LDY     8                               // 32 columns in each of y0-y3
    orr     x10, x25, x9
    mov     w17, #BLOCK
    add     x11, x10, x17
    add     x12, x11, x17
    add     x13, x12, x17
    mov     x9, #(4 << 56)
    add     x11, x11, x9                    // odd blocks go through x4-x7
    add     x13, x13, x9
    VEC_OPERAND x4
    add     x5, x4, #(256 << 10)
    mov     x9, #(4 << 20)                  // next z rows, next y register
    add     x9, x9, #64
    add     x5, x5, x9
    add     x6, x4, x9, lsl #1
    add     x7, x5, x9, lsl #1
    mov     x14, #32
    mov     x15, #(10 << 47)
    sub     x15, x15, #2                    // from x * y to z + x * y, next column
3:  LDX     10
    VECINT  4
    LDX     11
    VECINT  5
    LDX     12
    VECINT  6
    LDX     13
    VECINT  7
    .irp r, x10, x11, x12, x13
    add     \r, \r, #256
    .endr
    .irp r, x4, x5, x6, x7
    sub     \r, \r, x15
    .endr
    mov     x15, #-2
    subs    x14, x14, #1
    b.ne    3b
    mov     x10, sp
    STORE_Z
    mov     x28, #0                         // 64 rows
4:  mov     x0, sp
    add     x0, x0, x28, lsl #10
    mov     x1, #256
    add     x2, x25, #CODES
    add     x2, x2, x28, lsl #7
    mov     x3, #4
    ldr     x4, [x19, #A_OUT]
    add     x4, x4, x24, lsl #2
    add     x4, x4, x28, lsl #8
    mov     x5, x21
    ldr     x6, [x19, #A_WORK]
    add     x9, x21, #4
    cmp     x9, x20
    csel    x6, x6, xzr, eq
    bl      accumulate
    add     x28, x28, #1
    cmp     x28, #4
    b.ne    4b
    mov     w9, #(4 * BLOCK)
    add     x25, x25, x9
    add     x23, x23, #256
    add     x21, x21, #4
    cmp     x21, x20
    b.lo    2b
    b       1b
9:  LEAVE

// One thread, few tokens: takes 256 rows at a time, 4 tokens after 4. Token t is in z rows 16 g + 4 t + q.
// x0 = request
#define GROUP 8                             // blocks between two passes of NEON
.p2align 4
tiles4:
    ENTER   GROUP * 4096
1:  NEXT    256, 9f
    mov     x26, #0                         // token
2:  ldr     x25, [x19, #A_W]
    lsr     x9, x24, #8
    madd    x25, x9, x22, x25               // block
    ldr     x23, [x19, #A_WORK]
    add     x23, x23, #WORK_CODES
    lsl     x9, x20, #6                     // 2 bytes per column
    madd    x23, x9, x26, x23               // codes of the tokens
    ldr     x27, [x19, #A_N]
    sub     x27, x27, x26
    mov     x9, #4
    cmp     x27, x9
    csel    x27, x27, x9, lo                // tokens
    mov     x21, #0                         // blocks done
3:  mov     x28, sp                         // sums
    mov     x8, x25
    mov     x17, #GROUP
4:  lsl     x9, x20, #6
    mov     x10, x23
    mov     x11, #(1 << 56)
    add     x11, x11, x9
    mov     x12, x27
5:  LDY     10                              // 32 columns of token t in yt
    add     x10, x10, x11
    subs    x12, x12, #1
    b.ne    5b
    VEC_OPERAND x4
    mov     x9, #(4 << 20)                  // next z rows, next y register
    add     x9, x9, #64
    add     x5, x4, x9
    add     x6, x5, x9
    add     x7, x6, x9
    mov     x9, #FOUR_REGS
    orr     x10, x8, x9
    mov     x11, #(4 << 56)                 // columns alternate between x0-x3 and x4-x7
    add     x11, x11, #256
    mov     x12, #(-4 << 56)
    add     x12, x12, #256
    mov     x15, #(10 << 47)
    sub     x15, x15, #2
    sub     x15, x15, #(256 << 10)          // from x * y to z + x * y, next column, other x registers
    mov     x13, #(256 << 10)
    sub     x13, x13, #2
    mov     x14, #(256 << 10)
    add     x14, x14, #2
    mov     x16, #16
6:  LDX     10
    add     x10, x10, x11
    .irp r, 4, 5, 6, 7
    VECINT  \r
    sub     x\r, x\r, x15
    .endr
    LDX     10
    add     x10, x10, x12
    .irp r, 4, 5, 6, 7
    VECINT  \r
    sub     x\r, x\r, x13
    .endr
    neg     x15, x14
    subs    x16, x16, #1
    b.ne    6b
    mov     x10, x28
    STORE_Z
    add     x28, x28, #4096
    add     x23, x23, #64
    mov     w9, #BLOCK
    add     x8, x8, x9
    subs    x17, x17, #1
    b.ne    4b

    mov     x28, #0                         // 16 g + 4 t
7:  and     x9, x28, #12
    cmp     x27, x9, lsr #2
    b.ls    8f                              // no such token
    mov     x0, sp
    add     x0, x0, x28, lsl #6
    mov     x1, #4096
    lsr     x10, x28, #4
    add     x2, x25, #CODES
    add     x2, x2, x10, lsl #7
    mov     x3, #GROUP
    add     x9, x26, x9, lsr #2
    ldr     x4, [x19, #A_OUT]
    ldr     x11, [x19, #A_STRIDE]
    madd    x11, x11, x9, x24
    add     x11, x11, x10, lsl #6
    add     x4, x4, x11, lsl #2
    mov     x5, x21
    ldr     x6, [x19, #A_WORK]
    add     x6, x6, x9, lsl #2
    add     x9, x21, #GROUP
    cmp     x9, x20
    csel    x6, x6, xzr, eq
    bl      accumulate
8:  add     x28, x28, #4
    cmp     x28, #64
    b.ne    7b
    mov     w9, #BLOCK
    add     x25, x25, x9, lsl #3            // GROUP blocks
    add     x21, x21, #GROUP
    cmp     x21, x20
    b.lo    3b
    add     x26, x26, #4
    ldr     x9, [x19, #A_N]
    cmp     x26, x9
    b.lo    2b
    b       1b
9:  LEAVE

// One thread, many tokens: takes 64 rows at a time, 16 tokens after 16. Token t is in z rows 4 t + q.
// x0 = request
.p2align 4
tiles:
    ENTER   GROUP * 4096
1:  NEXT    64, 9f
    mov     x26, #0                         // token
2:  ldr     x25, [x19, #A_W]
    lsr     x9, x24, #8
    madd    x25, x9, x22, x25               // block
    ldr     x23, [x19, #A_WORK]
    add     x23, x23, #WORK_CODES
    lsl     x9, x20, #7                     // 64 bytes per column, 16 tokens
    madd    x23, x9, x26, x23               // codes of the tokens
    ldr     x27, [x19, #A_N]
    sub     x27, x27, x26
    mov     x9, #16
    cmp     x27, x9
    csel    x27, x27, x9, lo                // tokens
    mov     x21, #0                         // blocks done
3:  mov     x28, sp                         // sums
    movz    x0, #0x8000, lsl #48            // I8_I16 | OUTER
    mov     x9, #(12 << 42)
    orr     x0, x0, x9
    mov     x9, #OUTER
    orr     x0, x0, x9
    orr     x0, x0, #(1 << 26)
    mov     x9, #(64 << 10)
    add     x9, x9, #64                     // next registers
    .irp r, 1, 2, 3, 4, 5, 6, 7
    add     x\r, x0, x9
    add     x9, x9, #(64 << 10)
    add     x9, x9, #64
    .endr
    and     x9, x24, #255
    add     x8, x25, x9                     // codes of the weights
    mov     x17, #GROUP
4:  mov     x9, #CLEAR
    orr     x16, x0, x9
    MATINT  16
    mov     x10, x8
    mov     x11, #(1 << 56)
    add     x11, x11, #256                  // next column, next register
    mov     x9, #FOUR_REGS
    orr     x12, x23, x9
    mov     x9, #(4 << 56)
    add     x9, x9, #256
    add     x13, x12, x9
    mov     x14, #4
5:  LDY     12
    .irp r, 0, 1, 2, 3
    LDX     10
    add     x10, x10, x11
    MATINT  \r
    .endr
    LDY     13
    .irp r, 4, 5, 6, 7
    LDX     10
    add     x10, x10, x11
    MATINT  \r
    .endr
    add     x12, x12, #512
    add     x13, x13, #512
    subs    x14, x14, #1
    b.ne    5b
    mov     x9, #TWO_REGS
    orr     x10, x28, x9
    mov     x11, #(2 << 56)
    add     x11, x11, #128
    lsl     x9, x27, #1
6:  STZ     10
    add     x10, x10, x11
    subs    x9, x9, #1
    b.ne    6b
    add     x28, x28, #4096
    add     x23, x23, #2048
    mov     w9, #BLOCK
    add     x8, x8, x9
    subs    x17, x17, #1
    b.ne    4b

    mov     x28, #0                         // token among these 16
7:  mov     x0, sp
    add     x0, x0, x28, lsl #8
    mov     x1, #4096
    and     x9, x24, #255
    add     x2, x25, #CODES
    add     x2, x2, x9, lsl #1
    mov     x3, #GROUP
    add     x9, x26, x28
    ldr     x4, [x19, #A_OUT]
    ldr     x10, [x19, #A_STRIDE]
    madd    x10, x10, x9, x24
    add     x4, x4, x10, lsl #2
    mov     x5, x21
    ldr     x6, [x19, #A_WORK]
    add     x6, x6, x9, lsl #2
    add     x9, x21, #GROUP
    cmp     x9, x20
    csel    x6, x6, xzr, eq
    bl      accumulate
    add     x28, x28, #1
    cmp     x28, x27
    b.ne    7b
    mov     w9, #BLOCK
    add     x25, x25, x9, lsl #3            // GROUP blocks
    add     x21, x21, #GROUP
    cmp     x21, x20
    b.lo    3b
    add     x26, x26, #16
    ldr     x9, [x19, #A_N]
    cmp     x26, x9
    b.lo    2b
    b       1b
9:  LEAVE

// One thread, many tokens: takes 32 rows at a time. x0 = request, x1 = job
.p2align 4
tiles_f16:
    ENTER   4096
    ldr     x23, [x19, #A_TILE]             // 32 rows as 16-bit floats
1:  NEXT    32, 99f
    ldr     x0, [x19, #A_W]
    lsr     x9, x24, #8
    madd    x0, x9, x22, x0                 // block
    and     x1, x24, #255
    and     x2, x24, #192
    ubfx    x9, x24, #5, #1
    add     x2, x2, x9, lsl #3              // 64 rows of scales are in the order of the sums
    add     x2, x0, x2, lsl #1
    add     x2, x2, #CODES
    add     x0, x0, x1
    mov     w7, #BLOCK
    mov     x8, x23
    mov     x9, x20
2:  ldr     q0, [x2]
    ldr     q1, [x2, #32]
    ldr     q2, [x2, #64]
    ldr     q3, [x2, #96]
    st4     {v0.8h-v3.8h}, [sp]
    ldp     q4, q5, [sp]
    ldp     q6, q7, [sp, #32]
    mov     x3, x0
    mov     x4, #32
3:  ldp     q0, q1, [x3]
    add     x3, x3, #256
    sxtl    v16.8h, v0.8b
    sxtl2   v17.8h, v0.16b
    sxtl    v18.8h, v1.8b
    sxtl2   v19.8h, v1.16b
    .irp r, v16, v17, v18, v19
    scvtf   \r\().8h, \r\().8h
    .endr
    fmul    v16.8h, v16.8h, v4.8h
    fmul    v17.8h, v17.8h, v5.8h
    fmul    v18.8h, v18.8h, v6.8h
    fmul    v19.8h, v19.8h, v7.8h
    stp     q16, q17, [x8], #32
    stp     q18, q19, [x8], #32
    subs    x4, x4, #1
    b.ne    3b
    add     x0, x0, x7
    add     x2, x2, x7
    subs    x9, x9, #1
    b.ne    2b

    // times each panel of tokens
    ldr     x26, [x19, #A_OUT]
    add     x26, x26, x24, lsl #2
    ldr     x27, [x19, #A_N]
    ldr     x28, [x19, #A_WORK]
    add     x28, x28, #WORK_CODES
4:  cmp     x27, #32
    b.hi    pair
    mov     x0, #WIDE                       // operands of the 8 products of a round: x and y offsets
    mov     x9, #(64 << 10)
    add     x9, x9, #64
    .irp r, 1, 2, 3, 4, 5, 6, 7
    add     x\r, x0, x9
    add     x9, x9, #(64 << 10)
    add     x9, x9, #64
    .endr
    orr     x13, x0, #FIRST
    mov     x9, #FOUR_REGS
    orr     x14, x23, x9                    // weights to x0-x3, x4-x7
    orr     x16, x28, x9                    // tokens to y0-y3, y4-y7
    mov     x9, #(4 << 56)
    add     x9, x9, #256
    add     x15, x14, x9
    add     x17, x16, x9
    lsl     x12, x20, #5
5:  LDX     14
    LDY     16
    FMA16   13
    FMA16   1
    FMA16   2
    FMA16   3
    LDX     15
    LDY     17
    FMA16   4
    FMA16   5
    FMA16   6
    FMA16   7
    mov     x13, x0
    add     x14, x14, #512
    add     x15, x15, #512
    add     x16, x16, #512
    add     x17, x17, #512
    subs    x12, x12, #8
    b.ne    5b

    // z holds 32 results per token; stzi stores half of them
    mov     x9, #32
    cmp     x27, x9
    csel    x12, x27, x9, lo
    ldr     x9, [x19, #A_STRIDE]
    lsl     x9, x9, #2
    mov     x10, x26
    mov     x11, #(1 << 56)
    add     x11, x11, #64
    add     x11, x11, x10
    madd    x26, x9, x12, x26
    mov     x13, #(1 << 57)
    add     x9, x9, x13
6:  STZI    10
    STZI    11
    add     x10, x10, x9
    add     x11, x11, x9
    subs    x12, x12, #1
    b.ne    6b
    ldr     x11, [x19, #A_N]                // back to the scale of the activations
    sub     x11, x11, x27
    ldr     x12, [x19, #A_WORK]
    add     x11, x12, x11, lsl #2
    mov     x9, #32
    cmp     x27, x9
    csel    x12, x27, x9, lo
    ldr     x9, [x19, #A_STRIDE]
    msub    x10, x9, x12, xzr
    add     x10, x26, x10, lsl #2
7:  ld1r    {v4.4s}, [x11], #4
    ld1     {v0.4s-v3.4s}, [x10], #64
    ld1     {v16.4s-v19.4s}, [x10]
    sub     x10, x10, #64
    .irp r, v0, v1, v2, v3, v16, v17, v18, v19
    fmul    \r\().4s, \r\().4s, v4.4s
    .endr
    st1     {v0.4s-v3.4s}, [x10], #64
    st1     {v16.4s-v19.4s}, [x10]
    sub     x10, x10, #64
    add     x10, x10, x9, lsl #2
    subs    x12, x12, #1
    b.ne    7b
    lsl     x9, x20, #11
    add     x28, x28, x9
    subs    x27, x27, #32
    b.gt    4b
    b       1b
99: LEAVE

    // two panels, up to 64 tokens: z holds 32 results of token t in row 2 (t % 32) + t / 32
pair:
    mov     x0, #0                          // operands: column c of 4 in x c, y c and y 4 + c
    mov     x9, #(1 << 20)
    add     x4, x9, #256
    mov     x9, #(64 << 10)
    add     x9, x9, #64
    .irp r, 1, 2, 3
    add     x\r, x0, x9
    add     x9, x9, #(64 << 10)
    add     x9, x9, #64
    .endr
    mov     x9, #(64 << 10)
    add     x9, x9, #64
    add     x5, x4, x9
    add     x6, x5, x9
    add     x7, x6, x9
    mov     x9, #FOUR_REGS
    orr     x14, x23, x9                    // weights to x0-x3
    orr     x16, x28, x9                    // tokens to y0-y3, y4-y7
    lsl     x10, x20, #11                   // bytes per panel
    mov     x9, #(4 << 56)
    add     x17, x16, x9
    add     x17, x17, x10
    lsl     x12, x20, #5
    mov     x11, #FIRST
    LDX     14
    LDY     16
    LDY     17
    orr     x13, x0, x11
    orr     x15, x4, x11
    FMA16   13
    FMA16   15
    b       6f
5:  LDX     14
    LDY     16
    LDY     17
    FMA16   0
    FMA16   4
6:  FMA16   1
    FMA16   5
    FMA16   2
    FMA16   6
    FMA16   3
    FMA16   7
    add     x14, x14, #256
    add     x16, x16, #256
    add     x17, x17, #256
    subs    x12, x12, #4
    b.ne    5b

    mov     x9, #TWO_REGS                   // z to the stack: token t of both panels side by side
    mov     x11, sp
    orr     x10, x9, x11
    mov     x9, #(2 << 56)
    add     x9, x9, #128
    mov     x12, #32
7:  STZ     10
    add     x10, x10, x9
    subs    x12, x12, #1
    b.ne    7b
    ldr     x11, [x19, #A_N]                // to 32 bits and the scale of the activations
    sub     x11, x11, x27
    ldr     x12, [x19, #A_WORK]
    add     x11, x12, x11, lsl #2
    ldr     x9, [x19, #A_STRIDE]
    mov     x10, #0                         // token
    mov     x15, sp
8:  ld1r    {v4.4s}, [x11], #4
    ubfiz   x12, x10, #7, #5
    ubfx    x13, x10, #5, #1
    add     x12, x12, x13, lsl #6
    add     x12, x15, x12
    ldp     q0, q1, [x12]
    ldp     q2, q3, [x12, #32]
    fcvtl   v16.4s, v0.4h
    fcvtl2  v17.4s, v0.8h
    fcvtl   v18.4s, v1.4h
    fcvtl2  v19.4s, v1.8h
    fcvtl   v20.4s, v2.4h
    fcvtl2  v21.4s, v2.8h
    fcvtl   v22.4s, v3.4h
    fcvtl2  v23.4s, v3.8h
    .irp r, v16, v17, v18, v19, v20, v21, v22, v23
    fmul    \r\().4s, \r\().4s, v4.4s
    .endr
    stp     q16, q17, [x26]
    stp     q18, q19, [x26, #32]
    stp     q20, q21, [x26, #64]
    stp     q22, q23, [x26, #96]
    add     x26, x26, x9, lsl #2
    add     x10, x10, #1
    cmp     x10, x27
    b.hs    9f
    cmp     x10, #64
    b.lo    8b
9:    lsl     x9, x20, #12
    add     x28, x28, x9
    subs    x27, x27, #64
    b.gt    4b
    b       1b

// ---------------------------------------------------------------- engine

.text

// int64_t amx_available(void): 1 on the chips these instructions were tried on
FUNC amx_available
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    mov     x9, #4
    stp     xzr, x9, [sp, #16]
    STR     x0, "hw.cpufamily"
    add     x1, sp, #16
    add     x2, sp, #24
    mov     x3, #0
    mov     x4, #0
    bl      _sysctlbyname                   // leaves 0 when it fails
    ldr     w9, [sp, #16]
    mov     x0, #0
.macro FAMILY high, low
    movz    w10, #\high, lsl #16
    movk    w10, #\low
    cmp     w9, w10
    cinc    x0, x0, eq
.endm
    FAMILY  0xfa33, 0x415e                  // M3
    FAMILY  0x5f4d, 0xea93                  // M3 Pro
    FAMILY  0x7201, 0x5832                  // M3 Max
    ldp     x29, x30, [sp], #32
    ret
