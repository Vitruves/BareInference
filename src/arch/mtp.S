// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Generation with a head that guesses the token after the next one: see arch_step in arch.h and the fields in mtp.h.
#include "model.h"
#include "asm.h"
#include "mtp.h"
.text

// x0 = MTP_*, x1 = tokens, x2 = how many, x3 = position of the first
.p2align 4
run:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    str     w0, [x20, #MT_NOW]
    mov     x0, x19
    mov     x4, #WANT_TOP
    bl      _model_forward
    str     wzr, [x20, #MT_NOW]
    ldp     x29, x30, [sp], #16
    ret

// w0 = the first of the highest logits, s0 = about its probability, scanning only rescored 64-row blocks.
.p2align 4
best_token:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    add     x1, sp, #16
    mov     x0, x19
    bl      _arch_mtp_best
    ldr     w0, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// s0 = compute ticks since \from (subtracting transient disk wait ticks since \waited_base so cold
// compulsory misses on decode_only MTP layers do not trick arch_step into disabling guesses).
.macro ELAPSED from, waited_base=x23
    isb
    mrs     x9, cntvct_el0
    sub     x9, x9, \from
    ldr     x10, [x19, #E_WAITED]
    sub     x10, x10, \waited_base
    cmp     x9, x10
    csel    x10, x10, xzr, hi
    sub     x9, x9, x10
    ucvtf   s0, x9
.endm
// Average at \at with the new value s0, which weighs \part; the first one as it is. A single long interruption must not decide
.macro AVERAGE at, part
    ldr     s1, [x20, #\at]
    fadd    s2, s1, s1
    fmin    s3, s0, s2
    fmov    s2, #\part
    fsub    s3, s3, s1
    fmadd   s2, s3, s2, s1
    fcmp    s1, #0.0
    fcsel   s2, s0, s2, eq
    str     s2, [x20, #\at]
.endm
.macro ADD_TO at
    ldr     s1, [x20, #\at]
    fadd    s1, s1, s0
    str     s1, [x20, #\at]
.endm

#define TURN_GUESS  64                      // steps before the other way is measured again: when guesses are better, when they are not
#define TURN_PLAIN  8
#define TRY_GUESS   6                       // steps of such a measurement
#define TRY_PLAIN   2

// void arch_step(engine *e, int32_t token, int64_t pos)
// x19 engine, x20 amtp, x21 position, x22 time of the call, x23/x27 E_WAITED bases, x24 arch, w25 = 1 when the guess was right,
// x26 time after the head; [sp]: the token and the guess for the one after it
FUNC arch_step
    PROLOGUE
    sub     sp, sp, #16
    mov     x19, x0
    mov     x21, x2
    str     w1, [sp]
    mrs     x22, cntvct_el0
    ldr     x23, [x0, #E_WAITED]
    ldr     x9, [x0, #E_ARCH]
    ldr     x24, [x9, #M_EXT]
    cbz     x24, 8f
    add     x20, x24, #A_MTP
    ldr     w9, [x20, #MT_HAS]
    cbz     w9, 8f
    cbz     x21, 8f
    add     x9, x21, #2
    ldr     x10, [x24, #A_N_CTX]
    cmp     x9, x10
    b.hi    8f

    mov     w25, #0
    ldr     w9, [x20, #MT_LATE]
    cbz     w9, 1f
    ldr     x10, [x24, #A_NEXT]
    sub     x10, x10, #1
    cmp     x10, x21
    b.ne    1f
    ldr     w10, [x20, #MT_GUESS]
    cmp     w10, w1
    cset    w25, eq
1:  ldr     x9, [x20, #MT_ASKED]            // what the last guess says about the next ones
    cmp     x9, x21
    b.ne    2f
    str     xzr, [x20, #MT_ASKED]
    mov     w9, #1
    scvtf   s2, w9, #4                      // each one weighs a sixteenth
    ldp     w9, w10, [x20, #MT_SURE]
    cmp     w10, w1
    cset    w10, eq
    add     x9, x20, w9, uxtw #2
    ldr     s0, [x9, #MT_RATE]
    scvtf   s1, w10
    fsub    s1, s1, s0
    fmadd   s0, s1, s2, s0
    str     s0, [x9, #MT_RATE]
    ldr     s0, [x20, #MT_RIGHT]
    scvtf   s1, w25
    fsub    s1, s1, s0
    fmadd   s0, s1, s2, s0
    str     s0, [x20, #MT_RIGHT]
2:  cbz     w25, 3f
    mov     w9, #-1                         // right: the token has been computed already, but for its output
    str     w9, [x20, #MT_GUESS]
    ldr     x9, [x20, #MT_HITS]
    add     x9, x9, #1
    str     x9, [x20, #MT_HITS]
    mov     x9, #1
    str     x9, [x20, #MT_ROW]
    mov     x0, #MTP_OUTPUT
    mov     x1, sp
    mov     x2, #1
    mov     x3, x21
    bl      run
    ELAPSED x22
    ADD_TO  MT_SPENT
    ADD_TO  MT_PAIR
    b       9f

3:  ldr     s0, [x20, #MT_PAIR]             // the last guess is over
    fcmp    s0, #0.0
    b.eq    31f
    str     wzr, [x20, #MT_PAIR]
    AVERAGE MT_PASS + 4, 0.25
31: ldr     s0, [x20, #MT_SPENT]
    fcmp    s0, #0.0
    b.eq    32f
    str     wzr, [x20, #MT_SPENT]
    AVERAGE MT_COST + 4, 0.125
32: ldp     w10, w11, [x20, #MT_WAY]        // now, better
    ldr     w9, [x20, #MT_LEFT]
    subs    w9, w9, #1
    b.gt    6f
    cmp     w10, w11
    b.ne    4f
    eor     w10, w10, #1                    // the other way for some steps
    cmp     w10, #0
    mov     w9, #TRY_GUESS
    mov     w12, #TRY_PLAIN
    csel    w9, w9, w12, ne
    b       5f
4:  ldp     s0, s1, [x20, #MT_COST]         // a step with the head gives 1 + right tokens
    ldr     s2, [x20, #MT_RIGHT]
    fmadd   s2, s2, s0, s0
    fcmp    s2, s1
    cset    w10, gt
    mov     w11, w10
    mov     w9, #TURN_GUESS
    mov     w12, #TURN_PLAIN
    csel    w9, w9, w12, gt
5:  stp     w10, w11, [x20, #MT_WAY]
6:  str     w9, [x20, #MT_LEFT]
    cbz     w10, 7f

    mov     w9, #1
    str     w9, [x20, #MT_ON]
    ldr     x3, [x20, #MT_DONE]             // the head: what it has not read, then the guess
    sub     x2, x21, x3
    stp     x3, x2, [x20, #MT_FROM]
    str     xzr, [x20, #MT_ROW]
    ldr     x9, [x20, #MT_TEXT]
    ldr     w10, [sp]
    str     w10, [x9, x21, lsl #2]
    add     x1, x9, x3, lsl #2
    add     x1, x1, #4
    mov     x0, #MTP_HEAD
    bl      run
    str     x21, [x20, #MT_DONE]
    bl      best_token                      // also when the tokens are drawn: a guess drawn with the same random number is not right more often (523 to 521 of 750)
    str     w0, [sp, #4]
    add     x9, x21, #1
    str     x9, [x20, #MT_ASKED]
    fmov    s1, #MT_LEVELS
    fmul    s0, s0, s1
    fcvtzs  w9, s0
    mov     w10, #(MT_LEVELS - 1)
    cmp     w9, w10
    csel    w9, w9, w10, lo
    stp     w9, w0, [x20, #MT_SURE]
    add     x9, x20, w9, uxtw #2
    ldr     s3, [x9, #MT_RATE]
    isb
    mrs     x26, cntvct_el0
    ldr     x27, [x19, #E_WAITED]
    ldp     s1, s2, [x20, #MT_PASS]         // is it worth two tokens at once? Until both ways have been measured: the one that has not
    fcmp    s1, #0.0
    b.eq    61f
    fmadd   s1, s1, s3, s1
    fcmp    s1, s2
    b.le    61f
    str     w0, [x20, #MT_GUESS]
    ldr     x9, [x20, #MT_TRIES]
    add     x9, x9, #1
    str     x9, [x20, #MT_TRIES]
    mov     x9, #1
    str     x9, [x20, #MT_UNSURE]
    mov     x0, x19                         // the model: the token and the guess at once, with the output of the token
    mov     x1, sp
    mov     x2, #2
    mov     x3, x21
    mov     x4, #WANT_TOP
    bl      _model_forward
    str     xzr, [x20, #MT_UNSURE]
    ELAPSED x26, x27
    str     s0, [x20, #MT_PAIR]
    ELAPSED x22, x23
    str     s0, [x20, #MT_SPENT]
    b       9f
61: ldr     x9, [x20, #MT_HELD]             // the token alone
    add     x9, x9, #1
    str     x9, [x20, #MT_HELD]
    mov     x0, x19
    mov     x1, sp
    mov     x2, #1
    mov     x3, x21
    mov     x4, #WANT_TOP
    bl      _model_forward
    ELAPSED x26, x27
    AVERAGE MT_PASS, 0.25
    ELAPSED x22, x23
    str     s0, [x20, #MT_SPENT]
    b       9f

7:  mov     x0, x19                         // without the head, on trial or because it is faster
    mov     x1, sp
    mov     x2, #1
    mov     x3, x21
    mov     x4, #WANT_TOP
    bl      _model_forward
    ELAPSED x22
    AVERAGE MT_COST, 0.25
    AVERAGE MT_PASS, 0.25
    b       9f

8:  mov     x0, x19
    mov     x1, sp
    mov     x2, #1
    mov     x3, x21
    mov     x4, #WANT_TOP
    bl      _model_forward
9:  add     sp, sp, #16
    EPILOGUE
