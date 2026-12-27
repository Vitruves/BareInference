// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// A small assembler for the M3 GPU (AGX3, applegpu_g15), as macros that emit machine code.
//
// Apple does not document this instruction set. The encodings below were read from the compiler's
// output with the help of github.com/xLPMG/agx-disassembler, corrected where the bytes disagreed
// with it, and tried one by one on the hardware. Registers are plain numbers, 32 bits each, seen
// as two halves (x or z in the low one, y or w in the high one) when they hold 16-bit floats.
//
// - Results of loads arrive later: a load names one of 6 slots, GWAIT blocks until a slot is done.
// - The arithmetic below consumes its sources: reading a half twice gives 0 the second time.

.macro GNOP
    .byte   0x06, 0x00
.endm
.macro GSTOP
    .byte   0x0e, 0x00, 0x00, 0x00
.endm
// The compiler always follows a wait with three nops; so do we.
.macro GWAIT slot
    .byte   0x06, 0x02 << (\slot)
    GNOP
    GNOP
    GNOP
.endm

// 14-byte load. kind: 0x17 = 4 registers, 0x11 = 1 register, 0x01 = one low half.
//   address = base + (index << log2) + offset, offset in bytes, a multiple of 4. gpr = 1: the base is
//   a register pair, given by its first register; 0: a uniform pair, given by half its first register.
.macro GLOAD dst, kind, base, gpr, index, offset, log2, slot
    .byte   0x67, 0x00, 0x54, (\dst) << 1
    .byte   \base, \index, 0x20, 0x00
    .byte   (\kind) | (((\slot) - 1) & 3) << 6
    .byte   ((\slot) - 1) >> 2 | (\gpr) << 3 | ((\offset) >> 2 & 1) << 7
    .byte   ((\offset) >> 3) & 0xff
    .byte   0x40 | (\offset) >> 11
    .byte   0x40 | (\gpr) << 5 | ((\log2) + 1) << 1, 0x00
.endm

// Four signed bytes of register src -> c / 127 as halves: x, y in xy and z, w in zw
.macro GUNPACK xy, zw, src
    .byte   0x17, 0x04, 0x54, ((\xy) & 63) << 1
    .byte   0x01, (\src) << 2, 0x10, 0xba
    .byte   0x17, 0x04, 0x54, ((\zw) & 63) << 1
    .byte   0x01, (\src) << 2 | 2, 0x10, 0xba
.endm

// Float arithmetic: 32-bit results, 16-bit factors. op: 0 = add, 1 = multiply, 2 = multiply-add
.macro GF32 dst, a, op, b
.if (\dst) > 47
    .error  "results above r47 need an encoding we do not know"
.endif
    .byte   0x09 | ((\dst) & 15) << 4, \a, 0x38 | (\op) | ((\dst) >> 4 & 3) << 6, \b
.endm
.macro GMUL dst, a, b                       // dst = low(a) * low(b)
    GF32    \dst, (\a) << 1, 1, (\b) << 1
.endm
.macro GMAC dst, a, b                       // dst += low(a) * low(b)
    GF32    \dst, (\a) << 1, 2, (\b) << 1
.endm
.macro GMAC_HI dst, a, b                    // dst += high(a) * high(b)
    GF32    \dst, (\a) << 1, 6, (\b) << 1
    .byte   0x98, (\dst) << 1
.endm
// The same, but register b (a for GMUL_KEEP) can be read again
.macro GMUL_KEEP dst, a, b
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 0x80, 0x31 | ((\dst) >> 4 & 3) << 6, (\b) << 1
.endm
.macro GMAC_KEEP dst, a, b
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1, 0x2a | ((\dst) >> 4 & 3) << 6, (\b) << 1 | 0x80
.endm
.macro GMAC_HI_KEEP dst, a, b
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1, 0x2e | ((\dst) >> 4 & 3) << 6, (\b) << 1 | 0x80
    .byte   0x98, (\dst) << 1
.endm
.macro GADD dst, a, b                       // 32-bit registers
    GF32    \dst, (\a) << 1 | 1, 0, (\b) << 1 | 1
.endm
.macro GMAC32 dst, a, b                     // dst += a * low(b), a of 32 bits
    GF32    \dst, (\a) << 1 | 1, 2, (\b) << 1
.endm
.macro GMUL32 dst, a, b                     // dst = a * low(b)
    GF32    \dst, (\a) << 1 | 1, 1, (\b) << 1
.endm
.macro GMUL32_HI dst, a, b                  // dst = a * high(b), a of 32 bits
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x3d | ((\dst) >> 4 & 3) << 6, (\b) << 1
    .byte   0x10, 0x00
.endm
.macro GMAC32_KEEP dst, a, b                // dst += a * low(b), a of 32 bits, keep b (< 64)
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x2a | ((\dst) >> 4 & 3) << 6, (\b) << 1 | 0x80
.endm
.macro GMAC32_HI dst, a, b                  // dst += a * high(b), a of 32 bits
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x3e | ((\dst) >> 4 & 3) << 6, (\b) << 1
    .byte   0x81, (\dst) << 1, 0x12, 0x00
.endm
.macro GMAC32_HI_KEEP_A dst, a, b           // dst += a * high(b), keeping 32-bit a (< 32)
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 0x81, 0x36 | ((\dst) >> 4 & 3) << 6, (\b) << 1
    .byte   0x81, (\dst) << 1, 0x12, 0x00
.endm
.macro GMAC32_HI_KEEP dst, a, b             // dst += a * high(b), a of 32 bits, keep b (< 64)
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x2e | ((\dst) >> 4 & 3) << 6, (\b) << 1 | 0x80
    .byte   0x90, (\dst) << 1
.endm
.macro GFMAC dst, a, b                      // dst += a * b, both 32-bit floats
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x1a | ((\dst) >> 4 & 3) << 6, (\b) << 1 | 1
.endm
.macro GFMUL dst, a, b                      // dst = a * b, both 32-bit floats
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x3e | ((\dst) >> 4 & 3) << 6, (\b) << 1 | 1
    .byte   0x80, 0x00
.endm

// Non-indexed 64-bit GPR load (base < 8, arbitrary byte offset): *(base + offset)
.macro GLOAD_GPR dst, kind, base, offset, slot
    .byte   0x67, 0x00, 0x54, (\dst) << 1
    .byte   \base, 0x00, 0x00, 0x00
    .byte   (\kind) | (((\slot) - 1) & 3) << 6
    .byte   ((\slot) - 1) >> 2 | ((\offset) & 3) << 5 | ((\offset) >> 2 & 1) << 7
    .byte   ((\offset) >> 3) & 0xff, 0x40 | (\offset) >> 11, 0x22, 0x00
.endm

// Indexed 64-bit GPR load (base < 8, arbitrary byte offset): *(base + (index << log2) + offset)
.macro GLOAD_IDX dst, kind, base, index, offset, log2, slot
    .byte   0x67, 0x00, 0x54, (\dst) << 1
    .byte   \base, \index, 0x20, 0x00
    .byte   (\kind) | (((\slot) - 1) & 3) << 6
    .byte   ((\slot) - 1) >> 2 | ((\offset) & 3) << 5 | ((\offset) >> 2 & 1) << 7
    .byte   ((\offset) >> 3) & 0xff, 0x40 | (\offset) >> 11
    .byte   0x60 | ((\log2) + 1) << 1, 0x00
.endm

// 16-bit half register moves & conversions (dst < 32, src < 64)
.macro GZERO_LO dst                         // dst.l = 0
    .byte   0x03 | ((\dst) & 15) << 4, 0x00, 0x20 | ((\dst) >> 4 & 1) << 6, 0x00
.endm
.macro GMOV_HALF dst, dhi, src, shi         // dst.(l/h) = src.(l/h), keeping src when dhi == 0
    .byte   0x03 | ((\dst) & 15) << 4, ((\src) << 1) | (\shi), 0x29 | ((\dst) >> 4 & 1) << 6, ((1 - (\dhi)) << 6) | (\dhi)
.endm
.macro GU2F dst, src                        // dst = float(uint32(src))
    .byte   0xa7, 0x07, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0xac, 0x20
.endm
.macro GS2F dst, src                        // dst = float(int32(src))
    .byte   0xa7, 0x07, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0xac, 0x60
.endm
.macro GS8F dst, src                        // dst = float(int8(src))
    .byte   0xa7, 0x07, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0xb4, 0x70
.endm

// 8-element dot product: acc = dot(u0:u0+1, x0:x0+1) + dot(u0+2:u0+3, x1:x1+1) (40 bytes)
.macro DOT8_R acc, u0, x0, x1, keep
.if \keep
    GMUL_KEEP    \acc, \x0,       \u0
    GMAC_HI_KEEP \acc, \u0,       \x0
    GMAC_KEEP    \acc, (\u0) + 1, (\x0) + 1
    GMAC_HI_KEEP \acc, (\u0) + 1, (\x0) + 1
    GMAC_KEEP    \acc, (\u0) + 2, \x1
    GMAC_HI_KEEP \acc, (\u0) + 2, \x1
    GMAC_KEEP    \acc, (\u0) + 3, (\x1) + 1
    GMAC_HI_KEEP \acc, (\u0) + 3, (\x1) + 1
.else
    GMUL         \acc, \u0,       \x0
    GMAC_HI      \acc, \u0,       \x0
    GMAC         \acc, (\u0) + 1, (\x0) + 1
    GMAC_HI      \acc, (\u0) + 1, (\x0) + 1
    GMAC         \acc, (\u0) + 2, \x1
    GMAC_HI      \acc, (\u0) + 2, \x1
    GMAC         \acc, (\u0) + 3, (\x1) + 1
    GMAC_HI      \acc, (\u0) + 3, (\x1) + 1
.endif
.endm
.macro DOT8 acc, x0, x1, keep
    DOT8_R \acc, 56, \x0, \x1, \keep
.endm

// xs = sum(x0:x0+1, x1:x1+1) / 127 using uniform u5:u6 = 1/127.0h, keeping x0..x1+1 (64 bytes)
.macro SUM8_KEEP xs, tmp, x0, x1
    .byte   0x09 | ((\xs)  & 15) << 4, 0x0a, 0x25 | ((\xs)  >> 4 & 3) << 6, (\x0) << 1 | 0x80, 0x80, 0x00
    .byte   0x09 | ((\tmp) & 15) << 4, 0x0a, 0x25 | ((\tmp) >> 4 & 3) << 6, (\x1) << 1 | 0x80, 0x80, 0x00
    .byte   0x09 | ((\xs)  & 15) << 4, 0x0a, 0x26 | ((\xs)  >> 4 & 3) << 6, (\x0) << 1 | 0x80, 0x81, (\xs)  << 1, 0x9a, 0x00
    .byte   0x09 | ((\tmp) & 15) << 4, 0x0a, 0x26 | ((\tmp) >> 4 & 3) << 6, (\x1) << 1 | 0x80, 0x81, (\tmp) << 1, 0x9a, 0x00
    .byte   0x09 | ((\xs)  & 15) << 4, 0x0c, 0x26 | ((\xs)  >> 4 & 3) << 6, ((\x0) + 1) << 1 | 0x80, 0x81, (\xs)  << 1, 0x82, 0x00
    .byte   0x09 | ((\tmp) & 15) << 4, 0x0c, 0x26 | ((\tmp) >> 4 & 3) << 6, ((\x1) + 1) << 1 | 0x80, 0x81, (\tmp) << 1, 0x82, 0x00
    .byte   0x09 | ((\xs)  & 15) << 4, 0x0c, 0x26 | ((\xs)  >> 4 & 3) << 6, ((\x0) + 1) << 1 | 0x80, 0x81, (\xs)  << 1, 0x9a, 0x00
    .byte   0x09 | ((\tmp) & 15) << 4, 0x0c, 0x26 | ((\tmp) >> 4 & 3) << 6, ((\x1) + 1) << 1 | 0x80, 0x81, (\tmp) << 1, 0x9a, 0x00
    GADD    \xs, \xs, \tmp
.endm
.macro GFNMS dst, a, b                      // dst -= a * b, all 32-bit floats
    .byte   0x09 | (((\dst) & 15) << 4), ((\a) << 1) | 1, 0x1e | ((((\dst) >> 4) & 3) << 6), ((\b) << 1) | 1
    .byte   0x81, (\dst) << 1, 0x02, 0x08
.endm
.macro GFNMS_KEEP dst, a, b                 // dst -= a * b, keeping 32-bit b (< 32)
    .byte   0x09 | (((\dst) & 15) << 4), ((\a) << 1) | 1, 0x0e | ((((\dst) >> 4) & 3) << 6), ((\b) << 1) | 0x81
    .byte   0x81, (\dst) << 1, 0x02, 0x08
.endm

// 32-bit integer / bitwise ALU macros (verified on M3 applegpu_g15)
.macro GMOV dst, src
    .byte   0x0b | ((\dst) & 15) << 4, (\src) << 1, 0x09 | ((\dst) >> 4 & 1) << 6, 0x00
.endm
.macro GOR4 dst, a, b
    .byte   0x0b | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x3c | ((\dst) >> 4 & 1) << 6, (\b) << 1 | 1
.endm
.macro GSHR_IMM dst, src, sh
    .byte   0xa7, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2, ((\sh) << 2) | 2, 0x00, 0xf0, 0x10, 0x01, 0x00
.endm
.macro GSHR_IMM_H dst, src, sh
    .byte   0xa7, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2, ((\sh) << 2) | 2, 0x00, 0xd0, 0x10, 0x01, 0x00
.endm
.macro GSHR_REG dst, src, sh_reg
    .byte   0xa7, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2, (\sh_reg) << 3, 0x00, 0xf0, 0x11, 0x05, 0x00
.endm
.macro GBFE_REG dst, src, sh_reg, bits
    .byte   0xa7, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2, (\sh_reg) << 3, 0x00, 0xf0, 0x11, ((\bits) << 4) | 0x05, 0x00
.endm
.macro GBFE_REG16 dst, src, sh_reg16, bits
    .byte   0xa7, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2, ((\sh_reg16) << 3) | 2, 0x00, 0xf0, 0x10, ((\bits) << 4) | 0x05, 0x00
.endm
.macro GBFE_IMM dst, src, sh, bits
    .byte   0xa7, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2, (\sh) << 2, 0x00, 0xf0, 0x11, ((\bits) << 4) | 0x01, 0x00
.endm
.macro GAND_U dst, src, ureg
    .byte   0x0b | ((\dst) & 15) << 4, (\src) << 1 | 1, 0x2f | ((\dst) >> 4 & 3) << 6, (\ureg) << 1 | 1, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00
.endm
.macro GAND_U_KEEP dst, src, ureg
    .byte   0x0b | ((\dst) & 15) << 4, (\src) << 1 | 0x81, 0x27 | ((\dst) >> 4 & 3) << 6, (\ureg) << 1 | 1, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00
.endm
.macro GXOR_U dst, src, ureg
    .byte   0x0b | ((\dst) & 15) << 4, (\src) << 1 | 1, 0x2e | ((\dst) >> 4 & 3) << 6, (\ureg) << 1 | 1, 0x02, 0x0a, 0x00, 0x00, 0x00, 0x00
.endm
.macro GAND_IMM6 dst, src, imm6
    .byte   0x0b | ((\dst) & 15) << 4, (\src) << 1 | 1, 0x2f | ((\dst) >> 4 & 3) << 6, 0x80 | (\imm6), 0x10, 0x02, 0x00, 0x00, 0x00, 0x00
.endm
.macro GAND_IMM6_H dst, src, imm6
    .byte   0x0b | ((\dst) & 15) << 4, (\src) << 1, 0x2f | ((\dst) >> 4 & 3) << 6, 0x80 | (\imm6), 0x10, 0x02, 0x00, 0x00, 0x00, 0x00
.endm
.macro GSHL_IMM4 dst, src
    .byte   0x9f, 0x01, 0x54, (\dst) << 1, 0x03, 0x00, ((\src) & 31) << 3, 0x88 | ((\src) >> 5 & 1), 0x14, 0x04
.endm
.macro GIADD_U dst, src, ureg
    .byte   0x9f, 0x01, 0x54, (\dst) << 1, 0x03, (\src) << 2, (\ureg) << 3, 0xa8, 0x17, 0x01
.endm
.macro GIADD_REG dst, a, b
    .byte   0x9f, 0x01, 0x54, (\dst) << 1, 0x03, (\a) << 2, ((\b) & 31) << 3, 0xa8 | ((\b) >> 5 & 1), 0x17, 0x05
.endm
.macro GIADD_LSL4 dst, a, b
    .byte   0x9f, 0x01, 0x54, (\dst) << 1, 0x03, (\a) << 2, ((\b) & 31) << 3, 0xa8 | ((\b) >> 5 & 1), 0x16, 0x05
.endm
.macro GIADD_LSL2 dst, a, b
    .byte   0x9f, 0x01, 0x54, (\dst) << 1, 0x03, (\a) << 2, ((\b) & 31) << 3, 0xa8 | ((\b) >> 5 & 1), 0x16, 0x15
.endm
.macro GISUB_IMM dst, src, imm6
    .byte   0x1f, 0x01, 0x54, (\dst) << 1, 0x03, (\src) << 2, (\imm6) << 2, 0x28, 0x13, 0x01
.endm
.macro GIMUL_U dst, src, ureg
    .byte   0x9f, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2, (\ureg) << 3, 0x00, 0xd0, 0x26, 0x02, 0x00
.endm

// Control flow, SIMD group, threadgroup barrier, SFU, FP32/FP16 ALU & conversion macros (verified on M3)
.macro GPOP_EXEC n                          // pop n levels from execution mask stack (6B)
    .byte   0x0f, 0x06, 0x04, \n, 0x00, 0x00
.endm
.macro GTG_BARRIER                          // threadgroup_barrier(mem_flags::mem_threadgroup) (6B)
    .byte   0x07, 0x04, 0x54, 0x61, 0x09, 0x00
.endm
.macro GJMP_BACK target                     // backward loop jump (10B)
    .byte   0x0f, 0x00, 0x54
    .long   (\target) - . + 3
    .short  -1
    .byte   0x00
.endm
.macro GJMP_NONE target                     // forward jmp_exec_none (10B)
    .byte   0x0f, 0x01, 0x54
    .long   (\target) - . + 3
    .short  0
    .byte   0x00
.endm
.macro GSIMD_SUM dst, src                   // dst = simd_sum(src), keeping src (8B)
    .byte   0x3f, 0x06, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0x14, 0x12
.endm
.macro GFRCP dst, src                       // dst = 1.0f / src (10B)
    .byte   0xaf, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0x10, 0x48, 0x20, 0x00
.endm
.macro GFRSQRT dst, src                     // dst = rsqrt(src) (10B)
    .byte   0xaf, 0x01, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0xb0, 0x40, 0x00, 0x00
.endm
.macro GFEXP2 dst, src                      // dst = exp2(src) (10B)
    .byte   0xaf, 0x02, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0xb0, 0x40, 0x00, 0x00
.endm
.macro GFLOG2 dst, src                      // dst = log2(src) (10B)
    .byte   0x2f, 0x02, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0xb0, 0x40, 0x00, 0x00
.endm
.macro GFMUL32 dst, a, b                    // dst = a * b, 32-bit floats (4B)
    GF32    \dst, (\a) << 1 | 1, 1, (\b) << 1 | 1
.endm
.macro GFMAC32 dst, a, b                    // dst += a * b, 32-bit floats (4B)
    GF32    \dst, (\a) << 1 | 1, 2, (\b) << 1 | 1
.endm
.macro GFMAC32_3 dst, a, b, c               // dst = a * b + c, 32-bit floats (6B)
    GF32    \dst, (\a) << 1 | 1, 6, (\b) << 1 | 1
    .byte   0x80, (\c) << 1
.endm
.macro GFMUL32_KEEP dst, a, b               // dst = a * b, keeping f32 b (< 32) (4B)
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x29 | ((\dst) >> 4 & 3) << 6, (\b) << 1 | 0x81
.endm
.macro GFMUL32_U dst, a, ureg               // dst = a * ureg (6B: uniform bank in bytes 4..5 = 00 02)
    .byte   0x09 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x0d | ((\dst) >> 4 & 3) << 6, (\ureg) << 1 | 1, 0x00, 0x02
.endm
.macro GFADD1 dst, src                      // dst = src + 1.0f (6B)
    .byte   0x09 | ((\dst) & 15) << 4, 0xb1, 0x34 | ((\dst) >> 4 & 3) << 6, (\src) << 1 | 1, 0x80, 0x00
.endm
.macro GFADD_NEG15 dst, src                 // dst = src - 1.5f (6B)
    .byte   0x09 | ((\dst) & 15) << 4, 0xb9, 0x3c | ((\dst) >> 4 & 3) << 6, (\src) << 1 | 1, 0x80, 0x00
.endm
.macro GFADD_NEG8 dst, src                  // dst = src - 8.0f (6B)
    .byte   0x09 | ((\dst) & 15) << 4, 0xe1, 0x3c | ((\dst) >> 4 & 3) << 6, (\src) << 1 | 1, 0x80, 0x00
.endm
.macro GFNEG_MUL_U dst, ureg, src           // dst = -(src * ureg), keeping f32 src (< 32) (6B)
    .byte   0x09 | ((\dst) & 15) << 4, (\ureg) << 1 | 1, 0x25 | ((\dst) >> 4 & 3) << 6, (\src) << 1 | 0x81, 0x80, 0x08
.endm
.macro GF16_MUL_LO dst, a, b                // dst.l = half(a * b), f32 a, b (4B)
    .byte   0x01 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x19 | ((\dst) >> 4 & 3) << 6, (\b) << 1 | 1
.endm
.macro GF16_MUL_HI dst, a, b                // dst.h = half(a * b), f32 a, b (6B)
    .byte   0x01 | ((\dst) & 15) << 4, (\a) << 1 | 1, 0x1d | ((\dst) >> 4 & 3) << 6, (\b) << 1 | 1, 0x04, 0x00
.endm
.macro GF16_CVT_LO dst, src                 // dst.l = half(src), f32 src (6B)
    .byte   0x01 | ((\dst) & 15) << 4, (\src) << 1 | 1, 0x1c | ((\dst) >> 4 & 3) << 6, 0x81, 0x00, 0x02
.endm
.macro GF16_CVT_HI dst, src                 // dst.h = half(src), f32 src (6B)
    .byte   0x01 | ((\dst) & 15) << 4, (\src) << 1 | 1, 0x1c | ((\dst) >> 4 & 3) << 6, 0x81, 0x04, 0x02
.endm
.macro GU8F dst, src                        // dst = float(uint8(low(src))) (8B)
    .byte   0xa7, 0x07, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0xb4, 0x30
.endm
.macro GU8F_HI dst, src                     // dst = float(uint8(high16(src))) (8B)
    .byte   0xa7, 0x07, 0x54, (\dst) << 1, 0x03, (\src) << 2 | 2, 0xb4, 0x30
.endm
.macro GBYTE1 dst, src                      // dst.l = (src >> 8) & 0xff (12B)
    .byte   0xa7, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2, 0x22, 0x00, 0xc0, 0x10, 0x01, 0x00
.endm
.macro GBYTE3 dst, src                      // dst.l = (src >> 24) & 0xff (12B)
    .byte   0xa7, 0x00, 0x54, (\dst) << 1, 0x03, (\src) << 2 | 2, 0x22, 0x00, 0xc0, 0x10, 0x01, 0x00
.endm
.macro GSTORE src, kind, base, index, b6, b9, b11, b12
    .byte   0xe7, 0x00, 0x54, (\src) << 1, \base, \index, \b6, 0x00, \kind, \b9, 0x00, \b11, \b12, 0x00
.endm
// M3 hardware matrix multiply-accumulate: simdgroup_float8x8 += simdgroup_half8x8 * simdgroup_half8x8 (12B)
.macro GSG_MMA b1, b2, b3, b4, b5, b6, b7, b8, b9
    .byte   0xcf, \b1, \b2, \b3, \b4, \b5, \b6, \b7, \b8, \b9, 0x24, 0x01
.endm
