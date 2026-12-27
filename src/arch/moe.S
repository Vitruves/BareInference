// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The experts of one token, or of a few, from the packed activations to the weighted sums: few.h says what moe.c prepares.
// The rows of all chosen experts are one range that all threads share, on any number of cores: the efficiency cores take
// part like in the products of a single matrix (share_rows). Any format does: the rows go through the kernels it has for one token.
#include "model.h"
#include "stage.h"
#include "few.h"
.text

// void arch_rows_of(engine *e, int64_t type, int64_t cols, mrows *r): what u_matmul would give to share_rows, which only notes it down
FUNC arch_rows_of
    PROLOGUE
    sub     sp, sp, #48
    stp     d8, d9, [sp, #16]
    mov     x25, x0
    mov     x26, x1
    mov     x27, x2
    mov     x28, x3
    mov     x0, #E_SIZE                     // an engine like this one, but for a few tokens
    bl      _malloc
    cbz     x0, 2f
    mov     x19, x0
    mov     x1, x25
    mov     x2, #E_SIZE
    bl      _memcpy
    str     x19, [x19, #E_FEW]
    stp     xzr, xzr, [x28]
    stp     xzr, xzr, [x28, #FR_RB]
    movi    d8, #0xffffffffffffffff
    fmov    d9, x28
    strb    w26, [sp]
    sub     x20, sp, #ML_TYPES
    mov     x21, #0
    mov     x22, x19                        // counters that nobody reads
    mov     x23, #1
    mov     x24, #0
    mov     x0, #0
    mov     x1, x27
    mov     x2, #64
    mov     x3, #0
    mov     x4, #0
    mov     x5, #0
    mov     x6, #1
    bl      _u_matmul
    mov     x0, x19
    bl      _free
    ldr     x9, [x28, #FR_RUN]
    bl      kernel_both
    stp     x10, x12, [x28, #FR_BOTH]
2:  ldp     d8, d9, [sp, #16]
    add     sp, sp, #48
    EPILOGUE

// Rows of the gates (or ups) of the experts in turn: x0 = job, x1 = results. J_W is a row number, J_BLOCKS the mfew.
// x20 row, x21 rows left, x22 results, x23 mfew, x25 its mrows, x26 which matrix of a pair; x24 stays the scratch of the thread
.p2align 4
rows_gate:
    mov     x9, #0
    b       rows_in
.p2align 4
rows_up:
    mov     x9, #1
    b       rows_in
rows_down:
    mov     x9, #2
rows_in:
    PROLOGUE
    sub     sp, sp, #(J_SIZE + 16)
    str     x19, [sp, #J_SIZE]
    ldr     x20, [x0, #J_W]
    ldr     x21, [x0, #J_ROWS]
    ldr     x23, [x0, #J_BLOCKS]
    mov     x22, x1
    mov     w10, #FR_SIZE
    madd    x25, x9, x10, x23
    lsl     x26, x9, #3
    ldr     x9, [x25, #FR_BLOCKS]
    str     x9, [sp, #J_BLOCKS]
1:  ldp     x9, x10, [x23, #MF_FF]
    cmp     x26, #16
    csel    x9, x10, x9, eq                 // rows of a down: w instead of ff
    udiv    x10, x20, x9
    msub    x11, x10, x9, x20               // the row within its expert
    sub     x12, x9, x11
    cmp     x21, x12
    csel    x27, x21, x12, lo
    ldr     x13, [x23, #MF_TURN]
    ldr     x28, [x13, x10, lsl #3]
    ldr     x14, [x28, x26]
    ldr     x15, [x25, #FR_RB]
    madd    x14, x11, x15, x14
    str     x14, [sp, #J_W]
    str     x27, [sp, #J_ROWS]
    ldp     x19, x9, [x28, #FP_IN]
    cmp     x26, #16
    csel    x19, x9, x19, eq                // the hidden values for a down
    mov     x0, sp
    mov     x1, x22
    ldr     x9, [x25, #FR_RUN]
    blr     x9
    add     x22, x22, x27, lsl #2
    add     x20, x20, x27
    subs    x21, x21, x27
    b.ne    1b
    ldr     x19, [sp, #J_SIZE]
    add     sp, sp, #(J_SIZE + 16)
    EPILOGUE

// The same for experts that both tokens chose: x3 = bytes between the results of the two. J_W counts the rows of token 0.
// x20 row, x21 rows left, x22 results, x23 mfew, x25 its mrows, x26 which matrix of a pair, x27 rows now, x28 pair
.p2align 4
rows_gate_both:
    mov     x9, #0
    b       rows_in_both
.p2align 4
rows_up_both:
    mov     x9, #1
    b       rows_in_both
rows_down_both:
    mov     x9, #2
rows_in_both:
    PROLOGUE
    stp     x19, x3, [sp, #-16]!
    ldr     x20, [x0, #J_W]
    ldr     x21, [x0, #J_ROWS]
    ldr     x23, [x0, #J_BLOCKS]
    mov     x22, x1
    mov     w10, #FR_SIZE
    madd    x25, x9, x10, x23
    lsl     x26, x9, #3
1:  ldp     x9, x10, [x23, #MF_FF]
    cmp     x26, #16
    csel    x9, x10, x9, eq
    udiv    x10, x20, x9
    msub    x11, x10, x9, x20               // the row within its expert
    sub     x12, x9, x11
    cmp     x21, x12
    csel    x27, x21, x12, lo
    ldr     x13, [x23, #MF_TURN]
    ldr     x28, [x13, x10, lsl #3]
    ldr     x0, [x28, x26]
    ldr     x1, [x25, #FR_RB]
    madd    x0, x11, x1, x0
    ldp     x19, x9, [x28, #FP_IN]
    cmp     x26, #16
    csel    x19, x9, x19, eq
    ldr     x8, [x19, #E_FEW]
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9
    ldr     x4, [x25, #FR_BLOCKS]
    mov     x5, x22
    mov     x6, x27
    ldp     x10, x12, [x25, #FR_BOTH]
    madd    x7, x9, x12, x2
    ldr     x8, [x8, #E_PACK]
    sub     x8, x8, x2
    ldr     x9, [sp, #8]
    add     x9, x22, x9
    blr     x10
    add     x22, x22, x27, lsl #2
    add     x20, x20, x27
    subs    x21, x21, x27
    b.ne    1b
    ldr     x19, [sp], #16
    EPILOGUE

// Rows of the sums: of each expert of the token the rows of down, times its weight, in the order of the ranks.
// x20 row, x21 rows left, x22 results, x23 mfew, x25 experts left, x26 row within the token, x27 rows now, x28 pair
#define SUM_ACC  (J_SIZE + 16)
#define SUM_TMP  (SUM_ACC + 256)
#define SUM_NEXT (SUM_TMP + 256)
#define SUM_SIZE (SUM_NEXT + 256 * DOWN_RANKS)
.p2align 4
rows_sum:
    mov     x3, #0
rows_sum_both:                              // x3 bytes to the second result, including when a helper runs this job
    PROLOGUE
    sub     sp, sp, #SUM_SIZE
    stp     x19, x3, [sp, #J_SIZE]
    ldr     x20, [x0, #J_W]
    ldr     x21, [x0, #J_ROWS]
    ldr     x23, [x0, #J_BLOCKS]
    mov     x22, x1
    ldr     x9, [x23, #(MF_ROWS + 2 * FR_SIZE + FR_BLOCKS)]
    str     x9, [sp, #J_BLOCKS]
1:  ldr     x9, [x23, #MF_W]
    udiv    x10, x20, x9
    msub    x26, x10, x9, x20
    sub     x12, x9, x26
    cmp     x21, x12
    csel    x27, x21, x12, lo
    ldr     x25, [x23, #MF_USED]
    mul     x10, x10, x25
    ldr     x28, [x23, #MF_PAIR]
    add     x28, x28, x10, lsl #FP_LOG
    str     x27, [sp, #J_ROWS]
    movi    v0.2d, #0
    add     x9, sp, #SUM_ACC
    mov     w10, #8
2:  stp     q0, q0, [x9], #32
    subs    w10, w10, #1
    b.ne    2b
3:  ldr     x9, [x23, #MF_PART]
    cbz     x9, Lneed_down
    ldr     x10, [x23, #MF_PAIR]
    sub     x11, x28, x10
    lsr     x11, x11, #FP_LOG
    cmp     x11, #(2 * DOWN_RANKS)
    b.hs    Lneed_down
    add     x10, x23, #MF_DONE
    ldr     x10, [x10, x11, lsl #3]
    cbz     x10, Lneed_down
    add     x10, x10, x26, lsl #2
    b       71f                             // same weight and rank as a product made here
Lneed_down:
    ldr     x14, [x28, #(FP_W + 16)]
    ldr     x15, [x23, #(MF_ROWS + 2 * FR_SIZE + FR_RB)]
    madd    x14, x26, x15, x14
    str     x14, [sp, #J_W]
    ldr     x19, [x28, #FP_MID]
    ldr     x9, [sp, #(J_SIZE + 8)]
    cbz     x9, Lsingle_down
    ldr     x10, [x23, #MF_PAIR]
    sub     x11, x28, x10
    lsr     x11, x11, #FP_LOG
    cmp     x11, #(2 * DOWN_RANKS)          // a helper whose job was taken back may see a later layer
    b.hs    Lsingle_down
    add     x12, x23, #MF_TWIN
    ldr     w12, [x12, x11, lsl #2]
    cmp     w12, #DOWN_RANKS
    b.hs    Lsingle_down
    cmp     x20, x26
    b.ne    Lsaved_down
    // Both tokens chose this expert. Compute both products, but save the
    // second one until we reach its rank in the other token's sum.
    ldr     x11, [x23, #MF_USED]
    add     x11, x11, x12
    add     x10, x10, x11, lsl #FP_LOG
    ldr     x8, [x10, #FP_MID]
    ldr     x8, [x8, #E_PACK]
    ldr     x2, [x19, #E_PACK]
    sub     x8, x8, x2
    ldr     x11, [x19, #E_WIDTH]
    add     x3, x2, x11
    ldp     x10, x7, [x23, #(MF_ROWS + 2 * FR_SIZE + FR_BOTH)]
    cbz     x10, Lsingle_down
    madd    x7, x11, x7, x2
    mov     x0, x14
    mov     x1, x15
    ldr     x4, [sp, #J_BLOCKS]
    add     x5, sp, #SUM_TMP
    mov     x6, x27
    add     x9, sp, #SUM_NEXT
    add     x9, x9, x12, lsl #8
    blr     x10
    b       7f
Lsaved_down:
    add     x10, sp, #SUM_NEXT
    add     x10, x10, x12, lsl #8
    b       71f
Lsingle_down:
    mov     x0, sp
    add     x1, sp, #SUM_TMP
    ldr     x9, [x23, #(MF_ROWS + 2 * FR_SIZE + FR_RUN)]
    blr     x9
    ldr     x12, [x23, #MF_BIAS]
    cbz     x12, 7f
    ldrsw   x9, [x28, #FP_E]
    ldr     x10, [x23, #MF_W]
    madd    x9, x9, x10, x26
    add     x12, x12, x9, lsl #2
    add     x10, sp, #SUM_TMP
    mov     x11, x27
6:  ldp     q0, q1, [x12], #32              // whole experts have a multiple of 32 rows: nothing past the end
    ldp     q4, q5, [x10]
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    stp     q0, q1, [x10], #32
    subs    x11, x11, #8
    b.hi    6b
7:  add     x10, sp, #SUM_TMP
71: ldr     s16, [x28, #FP_WEIGHT]
    add     x9, sp, #SUM_ACC
    mov     x11, x27
4:  ldp     q0, q1, [x9]
    ldp     q2, q3, [x9, #32]
    ldp     q4, q5, [x10], #32
    ldp     q6, q7, [x10], #32
    fmla    v0.4s, v4.4s, v16.s[0]
    fmla    v1.4s, v5.4s, v16.s[0]
    fmla    v2.4s, v6.4s, v16.s[0]
    fmla    v3.4s, v7.4s, v16.s[0]
    stp     q0, q1, [x9], #32
    stp     q2, q3, [x9], #32
    subs    x11, x11, #16
    b.hi    4b
    add     x28, x28, #FP_SIZE
    subs    x25, x25, #1
    b.ne    3b
    add     x9, sp, #SUM_ACC
    mov     x11, x27
5:  ldp     q0, q1, [x9], #32
    stp     q0, q1, [x22], #32
    subs    x11, x11, #8
    b.hi    5b
    ldr     x9, [sp, #(J_SIZE + 8)]
    cbz     x9, 8f
    ldr     x10, [x23, #MF_W]
    cmp     x20, x10
    b.hs    8f
    add     x20, x20, x10
    sub     x22, x22, x27, lsl #2
    add     x22, x22, x9
    b       1b
8:
    add     x20, x20, x27
    subs    x21, x21, x27
    b.ne    1b
    ldr     x19, [sp, #J_SIZE]
    add     sp, sp, #SUM_SIZE
    EPILOGUE

// A range of rows for all threads: \run computes them, from row \first (of so many experts) on, \count experts
.macro EXPERT_ROWS run, results, first, count, width=MF_FF
    adr     x0, \run
    ldr     x9, [x20, #\width]
    mul     x1, \first, x9
    ldr     x3, [x20, #\results]
    add     x3, x3, x1, lsl #2
    mul     x4, \count, x9
    bl      range
    // How many rows there are changes from layer to layer, and a helper may come here when the others are layers ahead: it must
    // find the counter past any number of rows
    IS_HELPER
    b.hs    Lopen\@
    mov     w9, #(1 << 20)
    ldaddl  x9, x9, [x22]
Lopen\@:
    END_STAGE
.endm
// A projection for [from, to) in turn. Last come the experts common to both tokens.
// Use the same stages with empty ranges: a helper can be behind by a layer.
.macro PROJECT run, both, results, from, to, same, width=MF_FF
    ldr     x25, [x20, #(MF_SAME + 8 * \same)]
    sub     x28, \to, \from
    .ifc \run,rows_down
    ldr     x9, [x20, #MF_PART]
    cmp     x9, #0
    csel    x25, x25, xzr, ne
    csel    x28, x28, xzr, ne
    .endif
    subs    x28, x28, x25, lsl #1
    csel    x28, x28, xzr, gt
    EXPERT_ROWS \run, \results, \from, x28, \width
    tbz     x21, #2, Lend\@
    add     x28, \from, x28
    ldr     x9, [x20, #\width]
    mul     x9, x9, x25
    lsl     x9, x9, #2
    fmov    d9, x9
    mov     w9, #2
    movk    w9, #1, lsl #16
    fmov    d8, x9
    EXPERT_ROWS \both, \results, x28, x25, \width
    fmov    d8, xzr
Lend\@:
.endm

// Wait only for the next projection. Other cores finish rows of the previous one.
.macro WAIT_WEIGHTS through
    NEXT_JOB x25
    cbnz    x25, Lready\@
    cmp     x26, x27
    b.eq    Lready\@
    mov     w0, #\through
    bl      _a_stream_wait_few
Lready\@:
    END_STAGE
    BARRIER
.endm
.p2align 4
range:
    mov     x2, x20
    mov     x5, #EXPERT_ROW_INDEX
    mov     x6, #32
    mov     x7, #0
    mov     x8, #64
    b       share_rows

// x28 pair, x20 mfew. Same activation and quantization for either part.
.p2align 4
pack_pair:
    stp     x19, x30, [sp, #-16]!
    ldr     x9, [x20, #MF_GLU]
    cbz     x9, 6f
    ldr     x0, [x20, #MF_M]
    mov     x1, x28
    blr     x9
    b       7f
6:  ldp     x1, x0, [x28, #FP_G]
    ldr     x2, [x20, #MF_FF]
    bl      _k_silu_mul
7:  mov     x0, #0
    ldr     x1, [x28, #FP_U]
    ldr     x2, [x20, #MF_FF]
    lsr     x2, x2, #5
    ldr     x19, [x28, #FP_MID]
    bl      _stage_quant
    ldp     x19, x30, [sp], #16
    ret

// int64_t *moe_few(engine *e, int64_t *stage, float *scratch, const mfew *f, int64_t flags)
// x20 mfew, x21 flags, x26 pairs in memory, x27 all pairs. The number of stages only depends on the flags.
FUNC moe_few
    PROLOGUE
    sub     sp, sp, #16
    stp     d8, d9, [sp]
    fmov    d8, xzr                         // rows of one token each, see share_rows
    mov     x19, x0
    mov     x22, x1
    mov     x24, x2
    mov     x20, x3
    mov     x21, x4
    mov     x23, #1
    ldr     x27, [x20, #MF_GPU]
    ldr     x26, [x20, #MF_HERE]
    tbz     x21, #0, Lhot_up
    PROJECT rows_gate, rows_gate_both, MF_G, x27, x26, 0
Lhot_up:
    PROJECT rows_up, rows_up_both, MF_U, x27, x26, 0
    tbz     x21, #4, Lno_early
    // Finish resident CPU experts while reads and the GPU's gates are in flight.
    // Even when all the weights were here, every thread visits the same stages.
    BARRIER
    ldr     x9, [x20, #MF_PART]
    cbz     x9, Lpacked
Lpack:
    NEXT_JOB x25
    add     x25, x25, x27
    cmp     x25, x26
    b.hs    Lpacked
    ldr     x9, [x20, #MF_TURN]
    ldr     x28, [x9, x25, lsl #3]
    bl      pack_pair
    b       Lpack
Lpacked:
    END_STAGE
    BARRIER
    PROJECT rows_down, rows_down_both, MF_PART, x27, x26, 0, MF_W
Lno_early:
    ldr     x27, [x20, #MF_PAIRS]
    tbz     x21, #1, 4f
    tbz     x21, #0, Lcold_up
    WAIT_WEIGHTS 0
    PROJECT rows_gate, rows_gate_both, MF_G, x26, x27, 1
Lcold_up:
    WAIT_WEIGHTS 1
    PROJECT rows_up, rows_up_both, MF_U, x26, x27, 1
4:  BARRIER
    tbz     x21, #4, Lpack_all
    // One core consumes the GPU batch. Others can already pack the newly
    // loaded experts and finish the reads of down. Only rows_sum needs both.
    NEXT_JOB x25
    cbnz    x25, Lcpu_pack
    ldr     x9, [x20, #MF_GPU]
    cbz     x9, Lcpu_pack
    bl      _a_moe_wait_gpu
    ldr     x9, [x20, #MF_PART]
    cbz     x9, Lgpu_pack
    ldr     x9, [x20, #MF_TURN]
    ldr     x10, [x9]
    ldr     x11, [x20, #MF_PAIR]
    sub     x10, x10, x11
    lsr     x10, x10, #FP_LOG
    add     x11, x20, #MF_DONE
    ldr     x11, [x11, x10, lsl #3]
    cbnz    x11, Lcpu_pack
Lgpu_pack:
    ldr     x9, [x20, #MF_TURN]
    ldr     x28, [x9, x25, lsl #3]
    bl      pack_pair
    add     x25, x25, #1
    ldr     x9, [x20, #MF_GPU]
    cmp     x25, x9
    b.lo    Lgpu_pack
Lcpu_pack:
    END_STAGE
    ldr     x9, [x20, #MF_PART]
    cbnz    x9, Lpack_late
Lpack_all:
    ldr     x25, [x20, #MF_GPU]
    b       Lnext_pack
Lpack_late:
    mov     x25, x26
Lnext_pack:
    NEXT_JOB x10
    add     x10, x10, x25
    cmp     x10, x27
    b.hs    8f
    ldr     x9, [x20, #MF_TURN]
    ldr     x28, [x9, x10, lsl #3]
    bl      pack_pair
    b       Lnext_pack
8:  END_STAGE
    tbz     x21, #1, 9f
    NEXT_JOB x25
    cbnz    x25, 81f
    cmp     x26, x27
    b.eq    81f
    mov     w0, #2                          // down, before any thread starts rows_sum
    bl      _a_stream_wait_few
81: END_STAGE
9:
    BARRIER

    adr     x0, rows_sum
    mov     x1, #0
    ldr     x3, [x20, #MF_Y]
    ldr     x9, [x20, #MF_W]
    tbz     x21, #3, 10f
    adr     x0, rows_sum_both
    mov     x4, x9
    lsl     x9, x9, #2
    fmov    d9, x9
    mov     w9, #2
    movk    w9, #1, lsl #16                // the job itself takes both tokens
    fmov    d8, x9
    b       11f
10:
    ldr     x10, [x20, #MF_USED]
    udiv    x10, x27, x10                   // tokens
    mul     x4, x9, x10
11: bl      range
    END_STAGE
    BARRIER
    ldp     d8, d9, [sp]
    add     sp, sp, #16
    mov     x0, x22
    EPILOGUE
