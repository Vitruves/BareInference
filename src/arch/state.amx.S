// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The states of recurrent layers on the matrix unit of the processor (AMX, M2 and M3): products of small matrices in 32 bits.
// recur.c puts a layer together from them, 32 tokens at once.
#include "asm.h"

.macro AMX op, reg
    .inst   0x00201000 | (\op) << 5 | (\reg)
.endm
.macro LDX reg
    AMX     0, \reg
.endm
.macro LDY reg
    AMX     1, \reg
.endm
.macro LDZ reg
    AMX     4, \reg
.endm
.macro STZ reg
    AMX     5, \reg
.endm
.macro FMA32 reg
    AMX     12, \reg
.endm
.macro AMX_SWITCH off
    nop
    nop
    nop
    AMX     17, \off
.endm
#define FIRST   (1 << 27)                   // z = x * y, whatever was in z

// Rows \i of x and y, 128 bytes each, into the pairs 2 \i of registers, and their products into 4 tiles of 16 x 16. With 4 rows in
// turn no product waits for the one before it in the same tile.
.macro TILES i, at_x, at_y, step, first=0
    add     x16, x14, \at_x
    LDX     16
    add     x16, x15, \at_y
    LDY     16
    .irp    tile, x4, x5, x6, x7
    .if     \first
    orr     x16, \tile, #FIRST
    .else
    add     x16, \tile, \step
    .endif
    FMA32   16
    .endr
.endm
.macro FOUR_ROWS first=0
    TILES   0, x20, x20, xzr, \first
    TILES   1, x21, x24, x1
    TILES   2, x22, x25, x2
    TILES   3, x23, x26, x3
    add     x14, x14, x12, lsl #2
    add     x15, x15, x11, lsl #2
.endm
// x13 rows of 128 bytes at x17, x10 bytes apart: 0 to 15 are the pairs of z from 0 on in steps of 4, 16 to 31 those from 2 on
.macro Z_ROWS op
    add     x16, x17, x20                   // two registers at a time
    movz    x9, #0x400, lsl #48
    add     x9, x9, x10
    mov     x19, x13
    cmp     x13, #16
    b.ls    1f
    mov     x19, #16
1:  \op    16
    add     x16, x16, x9
    subs    x19, x19, #1
    b.ne    1b
    subs    x19, x13, #16
    b.ls    3f
    movz    x16, #0x4200, lsl #48
    add     x16, x16, x17
    add     x16, x16, x10, lsl #4
2:  \op    16
    add     x16, x16, x9
    subs    x19, x19, #1
    b.ne    2b
3:
.endm

// void k_amx_tn(const struct amx_tn *p): out[i][j] = sum over k of y[k][i] x[k][j], added to what is there if p->keep.
// 128 bytes of alignment for all three and their strides; k: a multiple of 4; n: the rows of x and out have room for a multiple of
// 32, those of y for m rounded up to one.
FUNC k_amx_tn
    PROLOGUE
    mov     x27, x0
    AMX_SWITCH 0
    ldp     x10, x11, [x27, #24]            // strides of out, y and x, in floats
    ldr     x12, [x27, #40]
    lsl     x10, x10, #2
    lsl     x11, x11, #2
    lsl     x12, x12, #2
    mov     x4, #0                          // the tiles: x offset << 10, y offset, row of z << 20
    mov     x5, #0x110000
    movz    x6, #0x40
    movk    x6, #0x20, lsl #16
    movz    x7, #0x40
    movk    x7, #0x31, lsl #16
    movz    x1, #0x80                       // the same tiles from the next pairs of registers
    movk    x1, #0x2, lsl #16
    movz    x2, #0x100
    movk    x2, #0x4, lsl #16
    movz    x3, #0x180
    movk    x3, #0x6, lsl #16
    movz    x20, #0x4000, lsl #48           // two registers, which, offset: rows 0 to 3 of x and then of y
    movz    x21, #0x4200, lsl #48
    movz    x22, #0x4400, lsl #48
    movz    x23, #0x4600, lsl #48
    add     x24, x21, x11
    add     x25, x22, x11, lsl #1
    add     x26, x23, x11
    add     x26, x26, x11, lsl #1
    add     x21, x21, x12
    add     x22, x22, x12, lsl #1
    add     x23, x23, x12
    add     x23, x23, x12, lsl #1
    mov     x28, #0                         // j
4:  mov     x0, #0                          // i
5:  ldr     x13, [x27, #56]
    sub     x13, x13, x0
    mov     x9, #32
    cmp     x13, x9
    csel    x13, x13, x9, lo                // rows of this block
    ldp     x17, x15, [x27]                 // out, y, x
    ldr     x14, [x27, #16]
    madd    x17, x0, x10, x17
    add     x17, x17, x28, lsl #2
    add     x15, x15, x0, lsl #2
    add     x14, x14, x28, lsl #2
    ldr     x8, [x27, #48]                  // k
    ldr     x9, [x27, #72]
    cbz     x9, 6f
    Z_ROWS  LDZ
    b       7f
6:  FOUR_ROWS 1
    subs    x8, x8, #4
    b.eq    8f
7:  FOUR_ROWS
    subs    x8, x8, #4
    b.ne    7b
8:  Z_ROWS  STZ
    add     x0, x0, #32
    ldr     x9, [x27, #56]
    cmp     x0, x9
    b.lo    5b
    add     x28, x28, #32
    ldr     x9, [x27, #64]
    cmp     x28, x9
    b.lo    4b
    AMX_SWITCH 1
    EPILOGUE

// void k_turn(float *dst, int64_t ds, const float *src, int64_t ss, int64_t rows, int64_t cols, const float *by)
// dst[c][r] = src[r][c] by[r], strides in floats, rows and cols multiples of 4. 32 rows at a time: a line of the cache is written
// in one go.
FUNC k_turn
    stp     x19, x20, [sp, #-16]!
    lsl     x1, x1, #2
    lsl     x3, x3, #2
1:  mov     x9, #32
    cmp     x4, x9
    csel    x9, x4, x9, lo                  // rows of this block
    mov     x10, x2
    mov     x11, x0
    mov     x13, x5
2:  mov     x12, x6
    mov     x14, x10                        // 4 columns
    add     x15, x10, x3, lsl #1
    mov     x16, x11
    add     x17, x11, x1, lsl #1
    mov     x19, x9
4:  ldr     q16, [x12], #16
    ldr     q0, [x14]
    ldr     q1, [x14, x3]
    ldr     q2, [x15]
    ldr     q3, [x15, x3]
    add     x14, x14, x3, lsl #2
    add     x15, x15, x3, lsl #2
    trn1    v4.4s, v0.4s, v1.4s
    trn2    v5.4s, v0.4s, v1.4s
    trn1    v6.4s, v2.4s, v3.4s
    trn2    v7.4s, v2.4s, v3.4s
    trn1    v0.2d, v4.2d, v6.2d
    trn1    v1.2d, v5.2d, v7.2d
    trn2    v2.2d, v4.2d, v6.2d
    trn2    v3.2d, v5.2d, v7.2d
    fmul    v0.4s, v0.4s, v16.4s
    fmul    v1.4s, v1.4s, v16.4s
    fmul    v2.4s, v2.4s, v16.4s
    fmul    v3.4s, v3.4s, v16.4s
    str     q1, [x16, x1]
    str     q0, [x16], #16
    str     q3, [x17, x1]
    str     q2, [x17], #16
    subs    x19, x19, #4
    b.ne    4b
    add     x10, x10, #16
    add     x11, x11, x1, lsl #2
    subs    x13, x13, #4
    b.ne    2b
    add     x2, x2, x3, lsl #5
    add     x6, x6, #128
    add     x0, x0, #128
    subs    x4, x4, x9
    b.ne    1b
    ldp     x19, x20, [sp], #16
    ret
