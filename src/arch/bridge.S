// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// From C to the stages of engine.S and forward.S, which keep the engine in x19 to x24.
// Each function takes x0 engine, x1 stage counter, x2 scratch, x3 tokens, and returns the counter of the next stage.
#include "model.h"
#include "stage.h"
#include "gguf.h"
.text
.macro ENTER
    PROLOGUE
    mov     x19, x0
    mov     x22, x1
    mov     x24, x2
    mov     x23, x3
    mov     x21, #0
.endm
.macro LEAVE
    mov     x0, x22
    EPILOGUE
.endm

// x11 = the engines for a few tokens, or 0: in a longer pass two tokens of an expert are not a few, or the bits would depend on what came before
.macro FEW_ENGINES
    ldr     x11, [x19, #E_N]
    cmp     x11, #FEW_TOKENS
    ldr     x11, [x19, #E_FEW]
    csel    x11, x11, xzr, ls
.endm
// x19 = the engine with the activations of token \t. Changes x9, x10
.macro ENGINE_OF t
    ldr     x9, [x19, #E_FEW]
    sub     x10, \t, #1
    mov     x19, #E_SIZE
    madd    x19, x10, x19, x9
.endm

// int64_t *arch_matmul(e, stage, scratch, n, w, cols, rows, dst, stride, type): stride and type on the stack.
// n: tokens, and above 32 bits the first of them. Up to token FEW_TOKENS each one is computed like a single one: all threads take rows for
// all of them (d8 and d9: see share_rows).
FUNC arch_matmul
    ENTER
    sub     sp, sp, #64
    stp     d8, d9, [sp, #16]
    fmov    d8, xzr
    ldp     x9, x10, [x29, #96]             // stride, type
    strb    w10, [sp]
    sub     x20, sp, #ML_TYPES              // u_matmul reads the type at x20 + ML_TYPES + x5
    lsr     x12, x23, #32                   // the first token
    mov     w23, w23
    add     x13, x12, x23
    cmp     x13, #1
    b.eq    1f
    cmp     x13, #FEW_TOKENS
    b.hi    1f
    FEW_ENGINES
    cbz     x11, 1f
    tst     x6, #3
    b.eq    2f
    cmp     w10, #TYPE_B4                   // rows that share_rows cannot take, unless they are tiles
    b.lo    3f
    cmp     w10, #TYPE_MXFP4
    b.eq    3f
    cmp     w10, #TYPE_B12
    b.hi    3f
2:  orr     x12, x23, x12, lsl #8
    lsl     x14, x9, #2
    fmov    d8, x12
    fmov    d9, x14
    mov     x23, #1
1:  mov     x0, x4
    mov     x1, x5
    mov     x2, x6
    mov     x3, x7
    mov     x4, x9
    mov     x5, #0
    mov     x6, x23
    bl      _u_matmul
    b       9f
3:  mov     x25, x4                         // one after the other
    mov     x26, x5
    mov     x27, x6
    mov     x28, x7
    stp     x12, x23, [sp, #32]
    str     x19, [sp, #48]
    mov     x23, #1
4:  ldr     x11, [sp, #32]
    ldr     x19, [sp, #48]
    cbz     x11, 5f
    ENGINE_OF x11
5:  mov     x0, x25
    mov     x1, x26
    mov     x2, x27
    mov     x3, x28
    ldr     x4, [x29, #96]
    add     x28, x28, x4, lsl #2
    mov     x5, #0
    mov     x6, #1
    bl      _u_matmul
    ldp     x11, x12, [sp, #32]
    add     x11, x11, #1
    subs    x12, x12, #1
    stp     x11, x12, [sp, #32]
    b.ne    4b
9:  ldp     d8, d9, [sp, #16]
    add     sp, sp, #64
    LEAVE

// void arch_quant(e, stage, scratch, n, src, blocks, token)
FUNC arch_quant
    ENTER
    cmp     x23, #1
    b.ls    1f
    cmp     x23, #FEW_TOKENS
    b.hi    1f
    FEW_ENGINES
    cbz     x11, 1f
    mov     x23, #1                         // the only one, of its own engine
    cbz     x6, 1f
    ENGINE_OF x6
    mov     x6, #0
1:  mov     x0, x6
    mov     x1, x4
    mov     x2, x5
    bl      _stage_quant
    LEAVE

// void arch_quant_chunk(e, stage, scratch, n, src_slice, off_floats, nb_chunk, token)
FUNC arch_quant_chunk
    ENTER
    cmp     x23, #1
    b.ls    1f
    cmp     x23, #FEW_TOKENS
    b.hi    2f
    FEW_ENGINES
    cbz     x11, 2f
    mov     x23, #1
    cbz     x7, 1f
    ENGINE_OF x7
1:  mov     x0, x4
    mov     x1, x5
    mov     x2, x6
    bl      _stage_quant_chunk
2:  LEAVE

// int64_t *arch_columns(e, stage, scratch, n, cols)
FUNC arch_columns
    ENTER
    mov     x0, x4
    bl      _stage_columns
    LEAVE

// int64_t *arch_barrier(e, stage, scratch, n)
FUNC arch_barrier
    ENTER
    BARRIER
    LEAVE

// void arch_ahead(e, stage, scratch, n, w)
FUNC arch_ahead
    ENTER
    cmp     x23, #FEW_TOKENS
    ldr     x9, [x19, #E_FEW]
    ccmp    x9, #0, #4, ls
    csinc   x23, x23, xzr, eq               // a few tokens wait for memory like one
    mov     x0, x4
    bl      _stage_ahead
    LEAVE

// void arch_last(e, stage, scratch, want): the normalized last state in E_SCRATCH, ready for the logits. By one thread.
FUNC arch_last
    ENTER
    mov     x28, x3
    ldr     x1, [x19, #E_SCRATCH]
    ldr     x2, [x19, #E_N_EMBD]
    lsr     x2, x2, #5
    bl      _stage_quant_single
    cmp     x28, #WANT_TOP
    b.ne    2f
    ldr     x9, [x19, #E_ARCH]
    ldr     w9, [x9, #M_SCREEN_BITS]
    fmov    s1, #1.0
    cmp     w9, #2
    b.ne    1f
    ldr     x0, [x19, #E_SCRATCH]
    ldr     x1, [x19, #E_N_EMBD]
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x2, x9, lsl #1
    bl      _k_quant_flat
    str     s0, [x19, #E_BIAS]
1:  fmov    s0, s1
    mov     x0, x19
    ldr     x1, [x19, #E_SCRATCH]
    bl      _screen_prepare
2:  LEAVE

// void arch_logits(e, stage, scratch, n, want): what follows arch_last in forward.S, by all threads
FUNC arch_logits
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     d8, [sp, #16]
    fmov    d8, xzr                         // for one token, see share_rows
    bl      logits
    ldr     d8, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
logits:
    ENTER
    mov     x28, x4
    ldr     x27, [x19, #E_ARCH]
    b       _pass_output                    // returns for us

// Raw W2 scores of a verified token and a prediction. A helper can return
// both sets of scores through share_rows, just like a paired projection.
FUNC arch_screen_pair
    ENTER
    stp     d8, d9, [sp, #-16]!
    mov     x4, x3                          // CPU prefix, in whole groups of 64
    ldr     x9, [x19, #E_N_VOCAB]
    add     x9, x9, #63
    and     x9, x9, #~63
    lsl     x9, x9, #2
    fmov    d9, x9
    mov     w9, #2
    movk    w9, #1, lsl #16
    fmov    d8, x9
    adr     x0, screen_pair_rows
    ldr     x1, [x19, #E_SCREEN]
    ldr     x2, [x19, #E_N_EMBD]
    ldr     x3, [x19, #E_LOGITS]
    lsr     x5, x2, #2
    add     x5, x5, #4
    mov     x6, #32
    mov     x7, #0
    mov     x8, #256
    bl      share_rows
    IS_HELPER
    b.hs    1f
    str     xzr, [x19, #E_AHEAD]            // only scattered output rows remain
1:
    ldp     d8, d9, [sp], #16
    END_STAGE
    LEAVE

.p2align 4
screen_pair_rows:
    mov     x4, x1
    add     x5, x1, x3
    ldr     x6, [x0, #J_ROWS]
    ldr     x1, [x0, #J_BLOCKS]
    ldr     x0, [x0, #J_W]
    ldr     x9, [x19, #E_FEW]
    ldr     x10, [x19, #E_WIDTH]
    ldr     x2, [x19, #E_PACK]
    ldr     x3, [x9, #E_PACK]
    add     x2, x2, x10, lsl #1
    add     x3, x3, x10, lsl #1
    ldr     s0, [x19, #E_BIAS]
    ldr     s1, [x9, #E_BIAS]
    b       _k_w2_pair

// Raw W2 scores for a single token on the CPU prefix [0 .. rows).
FUNC arch_screen_one
    ENTER
    str     d8, [sp, #-16]!
    fmov    d8, xzr                         // single token: prevent share_rows from reading stale d8 when E_FEW != NULL
    mov     x4, x3
    adr     x0, screen_one_rows
    ldr     x1, [x19, #E_SCREEN]
    ldr     x2, [x19, #E_N_EMBD]
    ldr     x3, [x19, #E_LOGITS]
    lsr     x5, x2, #2
    add     x5, x5, #4
    mov     x6, #32
    mov     x7, #0
    mov     x8, #256
    bl      share_rows
    IS_HELPER
    b.hs    1f
    str     xzr, [x19, #E_AHEAD]
1:  ldr     d8, [sp], #16
    END_STAGE
    LEAVE

.p2align 4
screen_one_rows:
    stp     x25, x26, [sp, #-32]!
    stp     x27, x30, [sp, #16]
    ldr     x25, [x0, #J_W]
    ldr     x26, [x0, #J_BLOCKS]
    ldr     x27, [x0, #J_ROWS]
    mov     x11, x1
1:  mov     x0, x25
    add     x25, x25, x26, lsl #2           // 16 rows * (n_embd / 4 + 4) = 4 * n_embd + 64 bytes
    add     x25, x25, #64
    mov     x1, x26
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x2, x9, lsl #1
    ldr     s0, [x19, #E_BIAS]
    mov     x3, x11
    add     x11, x11, #64
    str     x11, [sp, #-16]!
    bl      _k_w2_dot16_nt
    ldr     x11, [sp], #16
    subs    x27, x27, #16
    b.hi    1b
    ldp     x27, x30, [sp, #16]
    ldp     x25, x26, [sp], #32
    ret

// Same threshold and exact rescoring as arch_logits after the W2 products.
FUNC arch_shortlist
    ENTER
    ldr     x20, [x19, #E_N_VOCAB]
    ldr     x21, [x19, #E_LOGITS]
    b       _stage_shortlist
