// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// M1. A build for it (make on an M1, or make CPU=apple-m1 elsewhere) runs on every Apple chip; other builds do not change at all.
// The chip lacks i8mm and bf16: macros with the names of the instructions do their work with sdot and fmla. They are slow, but
// the matrix unit does all products of several tokens, and a single token needs none of them except in B5, B6 and BF16.
// Its matrix unit loads pairs of registers where later ones load four, without a word: LOAD_FOUR adds the second pair.
#pragma once
#ifndef BARE_M1
.macro LOAD_FOUR op, reg
.endm
#else

.macro LOAD_FOUR op, reg                    // after a load by x\reg, aligned to 256 bytes, first register 0 or 4. Keeps the flags
    tbz     x\reg, #60, Lpair\@
    .rept   2                               // there and back: only a pair (later chips would load four), 2 registers and 128 bytes on
    eor     x\reg, x\reg, #(1 << 60)
    eor     x\reg, x\reg, #(1 << 57)
    eor     x\reg, x\reg, #128
    .ifndef Lload\@
Lload\@:
    AMX     \op, \reg
    .endif
    .endr
Lpair\@:
.endm

// sets \sym to the number of a register written v0\s to v31\s
.macro M1_TRY sym, reg, s, i
    .ifc    \reg, v\i\s
    .set    \sym, \i
    .endif
.endm
.macro M1_NUMBER sym, reg, s
    .irp    i, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    M1_TRY  \sym, \reg, \s, \i
    .endr
.endm
// M1_A, M1_B, M1_C = registers other than M1_D, M1_N, M1_M, kept below the stack pointer, where nobody writes (128 bytes)
.macro M1_BORROW
    .set    M1_A, -1
    .set    M1_B, -1
    .set    M1_C, -1
    .irp    i, 0, 1, 2, 3, 4, 5
    .if     \i != M1_D && \i != M1_N && \i != M1_M
    .if     M1_A < 0
    .set    M1_A, \i
    .elseif M1_B < 0
    .set    M1_B, \i
    .elseif M1_C < 0
    .set    M1_C, \i
    .endif
    .endif
    .endr
    .inst   0xad3e03e0 | M1_B << 10 | M1_A  // stp qA, qB, [sp, #-64]
    .inst   0x3c9e03e0 | M1_C               // str qC, [sp, #-32]
.endm
.macro M1_RETURN
    .inst   0xad7e03e0 | M1_B << 10 | M1_A  // ldp qA, qB, [sp, #-64]
    .inst   0x3cde03e0 | M1_C               // ldr qC, [sp, #-32]
.endm
.macro M1_OP base, d, n, m=0
    .inst   \base | (\m) << 16 | (\n) << 5 | (\d)
.endm
#define M1_DUP0  0x4e080400                 // dup   d.2d, n.d[0]
#define M1_DUP1  0x4e180400                 // dup   d.2d, n.d[1]
#define M1_ZERO  0x6f00e400                 // movi  d.2d, #0
#define M1_TOPS  0x4f04e400                 // movi  d.16b, #0x80
#define M1_SDOT  0x4e809400                 // sdot  d.4s, n.16b, m.16b
#define M1_LANE  0x4f80e000                 // sdot  d.4s, n.16b, m.4b[lane]
#define M1_ADDP  0x4ea0bc00                 // addp  d.4s, n.4s, m.4s
#define M1_ADD   0x4ea08400                 // add   d.4s, n.4s, m.4s
#define M1_SUB   0x6ea08400                 // sub   d.4s, n.4s, m.4s
#define M1_EOR   0x6e201c00                 // eor   d.16b, n.16b, m.16b
#define M1_SHL   0x4f305400                 // shl   d.4s, n.4s, #16
#define M1_USHR  0x6f300400                 // ushr  d.4s, n.4s, #16
#define M1_FMLA  0x4e20cc00                 // fmla  d.4s, n.4s, m.4s

.macro M1_ROWS n                            // d += the rows of n (8 bytes each) times those of m, by way of B and C
    M1_OP   M1_ZERO, M1_B, 0
    M1_OP   M1_ZERO, M1_C, 0
    M1_OP   M1_DUP0, M1_A, \n
    M1_OP   M1_SDOT, M1_B, M1_A, M1_M
    M1_OP   M1_DUP1, M1_A, \n
    M1_OP   M1_SDOT, M1_C, M1_A, M1_M
    M1_OP   M1_ADDP, M1_B, M1_B, M1_C
.endm
.macro smmla d, n, m
    M1_NUMBER M1_D, \d, .4s
    M1_NUMBER M1_N, \n, .16b
    M1_NUMBER M1_M, \m, .16b
    M1_BORROW
    M1_ROWS M1_N
    M1_OP   M1_ADD, M1_D, M1_D, M1_B
    M1_RETURN
.endm
.macro usmmla d, n, m                       // n - 128 is signed: the rows of m times that, minus those times -128
    M1_NUMBER M1_D, \d, .4s
    M1_NUMBER M1_N, \n, .16b
    M1_NUMBER M1_M, \m, .16b
    M1_BORROW
    M1_OP   M1_TOPS, M1_A, 0
    M1_OP   M1_EOR, M1_N, M1_N, M1_A
    M1_ROWS M1_N
    M1_OP   M1_ADD, M1_D, M1_D, M1_B
    M1_OP   M1_TOPS, M1_A, 0
    M1_OP   M1_EOR, M1_N, M1_N, M1_A
    M1_OP   M1_ZERO, M1_B, 0
    M1_OP   M1_SDOT, M1_B, M1_A, M1_M
    M1_OP   M1_ADDP, M1_B, M1_B, M1_B       // the sums of both rows of m, twice
    M1_OP   M1_SUB, M1_D, M1_D, M1_B
    M1_RETURN
.endm
.macro M1_TRY_LANE m, lane, i
    .ifc    \m, v\i\().4b[\lane]
    .set    M1_M, \i
    .set    M1_L, (\lane & 1) << 21 | (\lane >> 1) << 11
    .endif
.endm
.macro M1_LANES m, lane
    .irp    i, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    M1_TRY_LANE \m, \lane, \i
    .endr
.endm
.macro usdot d, n, m                        // m = v0.4b[lane] to v31.4b[lane]
    M1_NUMBER M1_D, \d, .4s
    M1_NUMBER M1_N, \n, .16b
    M1_LANES \m, 0
    M1_LANES \m, 1
    M1_LANES \m, 2
    M1_LANES \m, 3
    M1_BORROW
    M1_OP   M1_TOPS, M1_A, 0
    M1_OP   M1_EOR, M1_B, M1_N, M1_A
    M1_OP   (M1_LANE | M1_L), M1_D, M1_B, M1_M
    M1_OP   M1_ZERO, M1_C, 0
    M1_OP   (M1_LANE | M1_L), M1_C, M1_A, M1_M
    M1_OP   M1_SUB, M1_D, M1_D, M1_C
    M1_RETURN
.endm
.macro bfdot d, n, m                        // a bf16 is the upper half of a float
    M1_NUMBER M1_D, \d, .4s
    M1_NUMBER M1_N, \n, .8h
    M1_NUMBER M1_M, \m, .8h
    M1_BORROW
    M1_OP   M1_SHL, M1_A, M1_N
    M1_OP   M1_SHL, M1_B, M1_M
    M1_OP   M1_FMLA, M1_D, M1_A, M1_B
    M1_OP   M1_USHR, M1_A, M1_N
    M1_OP   M1_USHR, M1_B, M1_M
    M1_OP   M1_SHL, M1_A, M1_A
    M1_OP   M1_SHL, M1_B, M1_B
    M1_OP   M1_FMLA, M1_D, M1_A, M1_B
    M1_RETURN
.endm
.macro bfcvtn d, n
    rshrn   \d, \n, #16
.endm
.macro bfcvtn2 d, n
    rshrn2  \d, \n, #16
.endm
#endif
