// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Threads, and the stages that forward passes are made of. The passes are in src/models/.
//
// Every thread runs the whole forward pass. A stage is a list of jobs handed out by an atomic
// counter, so a thread slowed down by the OS takes fewer jobs instead of delaying the others.
// BARRIER ends a stage whose results the next one reads. Counters are zeroed before each pass.
//
// Registers held through the pass (the local subroutines rely on them):
//   x19 engine   x20 layer   x21 layer index   x22 counter of the current stage
//   x23 n tokens x24 thread scratch            x25-x28 stage locals
#include "model.h"
#include "stage.h"
#include "gguf.h"
.text

// ---------------------------------------------------------------- threads

// Helpers, on the efficiency cores, compute rows of matrices along with the others. A
// helper describes its job in its scratch, computes the rows aside, then takes the description back and only then
// copies them to their place. Whoever arrives last at a barrier takes back the jobs that helpers still hold, and does
// them, except for jobs reading the current routing plan. A helper that
// the system stopped for long finds its job gone, and counters marked for another pass.
// The scratch of a helper (H_) and a job (J_): stage.h

// Two-phase adaptive wait on [x10] (E_GEN) until it compares \cond to x11:
//   1. Fast timed spin (~61 us for P-cores with shift=14, ~30 us for helpers with shift=15)
//   2. Dekker-ordered Darwin futex park (_os_sync_wait_on_address), zero CPU burn under preemption/throttling
.macro WAIT_GEN cond, shift
    ldar    x13, [x10]
    cmp     x13, x11
    b.\cond 14\@f
    mrs     x14, cntfrq_el0
    mrs     x15, cntvct_el0
    add     x15, x15, x14, lsr #\shift
10\@:
    mov     w14, #64
11\@:
    ldar    x13, [x10]
    cmp     x13, x11
    b.\cond 14\@f
    yield
    subs    w14, w14, #1
    b.ne    11\@b
    mrs     x14, cntvct_el0
    cmp     x14, x15
    b.lo    10\@b
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x10, x11, [sp, #16]
    add     x12, x19, #E_GEN_WAIT
    mov     x9, #1
    ldaddal x9, x9, [x12]                   // publish waiter before re-checking E_GEN (RCsc Dekker)
12\@:
    ldar    x13, [x10]
    cmp     x13, x11
    b.\cond 13\@f
    mov     x0, x10                         // addr = &e->gen
    mov     x1, x13                         // expected = observed E_GEN
    mov     x2, #8
    mov     w3, #0                          // OS_SYNC_WAIT_ON_ADDRESS_NONE
    bl      _os_sync_wait_on_address
    ldp     x10, x11, [sp, #16]
    b       12\@b
13\@:
    add     x12, x19, #E_GEN_WAIT
    mov     x9, #-1
    ldaddal x9, x9, [x12]
    ldp     x29, x30, [sp], #32
14\@:
.endm
.p2align 4
.globl _stage_barrier
_stage_barrier:
    IS_HELPER
    b.hs    4f
    add     x10, x19, #E_GEN
    ldr     x11, [x10]
    add     x12, x19, #E_ARRIVED
    mov     x9, #1
    ldaddal x9, x13, [x12]
    add     x13, x13, #1
    ldr     x14, [x19, #E_N_THREADS]
    cmp     x13, x14
    b.ne    1f
    add     x10, x19, #E_BUSY
    ldar    x13, [x10]
    cbz     x13, 3f
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x11, [sp, #16]
    bl      take_back
    ldr     x11, [sp, #16]
    ldp     x29, x30, [sp], #32
3:
    add     x12, x19, #E_ARRIVED
    add     x10, x19, #E_GEN
    str     xzr, [x12]
    add     x11, x11, #1
    stlr    x11, [x10]                      // release store to E_GEN
    add     x12, x19, #E_GEN_WAIT
    ldar    x9, [x12]                       // RCsc ordered after stlr: L1 hit on same cache line
    cbz     x9, 7f
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x0, x10
    mov     x1, #8
    mov     w2, #0                          // OS_SYNC_WAKE_BY_ADDRESS_NONE
    bl      _os_sync_wake_by_address_all
    ldp     x29, x30, [sp], #16
    ret
// Waiting costs memory bandwidth, which is what limits single tokens: fetch the weights that come next (_stage_ahead)
// into the shared L2 cache meanwhile. Cap to 64 x 2 KB = 128 KB so a preempted thread never causes a 10 ms spin convoy.
1:  add     x12, x19, #E_AHEAD
    ldr     x13, [x12]
    cbz     x13, 6f
    mov     w14, #64                        // at most 128 KB (~15 us), then yield cleanly via WAIT_GEN
5:  ldar    x13, [x10]
    cmp     x13, x11
    b.ne    7f
    mov     x9, #2048
    ldadd   x9, x9, [x12]
    .irp    i, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    prfm    pldl2keep, [x9, #(128 * \i)]
    .endr
    mov     w9, #300                        // about the pace of memory
51: ldr     x13, [x10]
    cmp     x13, x11
    b.ne    5b
    subs    w9, w9, #1
    b.ne    51b
    subs    w14, w14, #1
    b.ne    5b
6:  WAIT_GEN ne, 14
7:  ret
4:  ldr     x11, [x24, #H_GEN]              // a helper only follows
    add     x11, x11, #1
    str     x11, [x24, #H_GEN]
    add     x10, x19, #E_GEN
    WAIT_GEN ge, 15
    ret

// Names the weights at x0 as those that the next products read, for the threads that will wait at a barrier until then.
// The order of the matrices in the file says nothing about it. Only for single tokens. The first thread that comes sets
// the address; for the others it is set already, and may have advanced. Changes x0, x9, x10.
.p2align 4
.globl _stage_ahead
_stage_ahead:
    cmp     x23, #1
    b.ne    1f
    IS_HELPER                               // it may be late by a pass
    b.hs    1f
    add     x10, x19, #E_AHEAD_OF
    ldr     x9, [x10]
    cmp     x9, x0
    b.eq    1f
    swp     x0, x9, [x10]
    cmp     x9, x0
    b.eq    1f
    str     x0, [x19, #E_AHEAD]
1:  ret

// Does the jobs that helpers hold, until none is left.
.p2align 4
take_back:
    stp     x29, x30, [sp, #-(64 + J_SIZE)]!
    mov     x29, sp
    stp     x25, x26, [sp, #16]
    stp     x27, x28, [sp, #32]
    mrs     x9, cntfrq_el0
    mrs     x10, cntvct_el0
    add     x10, x10, x9, lsr #15           // ~30 us fast re-scan before parking on E_BUSY
    stp     x10, xzr, [sp, #48]             // [sp,#48]=deadline, [sp,#56]=parked(0)
1:  mov     w28, #0                         // stolen_any = 0
    ldp     x9, x10, [x19, #E_SCRATCH]
    ldr     x11, [x19, #E_N_THREADS]
    madd    x25, x11, x10, x9
    add     x25, x25, #H_JOB
    ldr     x26, [x19, #E_HELPERS]
2:  ldar    x27, [x25]
    cbz     x27, 3f
    add     x9, x25, #64
    ld1     {v0.2d-v3.2d}, [x25]
    ld1     {v4.2d-v6.2d}, [x9]
    add     x0, sp, #64
    add     x9, sp, #128
    st1     {v0.2d-v3.2d}, [x0]
    st1     {v4.2d-v6.2d}, [x9]
    mov     x9, x27
    casal   x9, xzr, [x25]                  // still the same job: then the copy is right, and ours
    cmp     x9, x27
    b.ne    3f
    mov     w28, #1
    ldr     x9, [x0, #J_RUN]
    ldr     x1, [x0, #J_OUT]
    ldr     x2, [x0, #J_MAX]
    ldr     x3, [x0, #J_APART]
    blr     x9
    add     x9, x19, #E_BUSY
    mov     x10, #-1
    ldaddal x10, x10, [x9]
3:  ldr     x9, [x19, #E_SCRATCH_SZ]
    add     x25, x25, x9
    subs    x26, x26, #1
    b.ne    2b
    add     x9, x19, #E_BUSY
    ldar    x27, [x9]
    cbz     x27, 4f
    cbnz    w28, 1b                         // stole a job: re-scan immediately
    ldr     x9, [sp, #56]
    cbnz    x9, 35f
    mrs     x9, cntvct_el0
    ldr     x10, [sp, #48]
    cmp     x9, x10
    b.hs    34f
    yield                                   // a helper is between two of these steps
    b       1b
34: add     x9, x19, #E_BUSY_WAIT
    mov     x10, #1
    ldaddal x10, x11, [x9]                  // publish waiter BEFORE final Dekker scan
    str     x10, [sp, #56]                  // parked = 1
    b       1b
35: add     x0, x19, #E_BUSY
    mov     x1, x27
    mov     x2, #8
    mov     w3, #0                          // OS_SYNC_WAIT_ON_ADDRESS_NONE
    mov     w4, #32                         // OS_CLOCK_MACH_ABSOLUTE_TIME
    mov     x5, #0x20000                    // ~131 us timeout (closes H_JOB publish window)
    bl      _os_sync_wait_on_address_with_timeout
    b       1b
4:  ldr     x9, [sp, #56]
    cbz     x9, 5f
    add     x9, x19, #E_BUSY_WAIT
    mov     x10, #-1
    ldaddal x10, x11, [x9]
5:  ldp     x25, x26, [sp, #16]
    ldp     x27, x28, [sp, #32]
    ldp     x29, x30, [sp], #(64 + J_SIZE)
    ret

// The rows of a matrix, shared by all threads. x0 = what computes a job, x1 = matrix, x2 = blocks per row, x3 = results,
// x4 = rows, x5 = bytes per row, x6 = rows per job of a helper (at most 64), x7 = maxima of 64 rows, if it computes them.
// x8 = rows per job of a performance core, a multiple of 64. The efficiency cores are slower, but have their own way to memory.
// x24 = scratch of the thread. Everybody waits for the last job, so when about two jobs per thread are left, the performance
// cores take 32 rows at a time (128 bytes of results: no shared cache line), unless the maxima of 64 rows are wanted.
// With E_FEW, d8 and d9 say for which tokens: J_FEW and J_APART, or 0 for the only one (arch_matmul). Not with maxima.
.macro DESCRIBE step                        // the job at x27: up to step rows from x28
    madd    x9, x28, x21, x20
    add     x10, x23, x28, lsl #2
    stp     x9, x10, [x27, #J_W]
    sub     x9, x26, x28
    cmp     x9, \step
    csel    x9, x9, \step, lo
    lsr     x10, x28, #6
    add     x10, x25, x10, lsl #2
    stp     x9, x10, [x27, #J_ROWS]
.endm
.p2align 4
.globl share_rows
share_rows:
    PROLOGUE
    sub     sp, sp, #(J_SIZE + 16)
    mov     x20, x1
    mov     x21, x5
    mov     x23, x3
    mov     x25, x7
    mov     x26, x4
    mov     x27, sp
    mov     x12, #0
    ldr     x9, [x19, #E_FEW]
    cbz     x9, 0f
    fmov    x12, d8
    cbz     x12, 0f
    cmn     x12, #1
    b.eq    16f
    fmov    x13, d9
    mov     x14, x0
    mov     x15, x6
    tbnz    x12, #16, 0f                    // it takes both tokens itself (moe.S)
    adr     x0, rows_few
.macro DESCRIBE_FEW
    stp     x12, x13, [x27, #J_FEW]
    stp     x14, x15, [x27, #J_EACH]
    str     x21, [x27, #J_RB]
.endm
0:  IS_HELPER
    b.hs    2f
    // Publish the actual operation and extent in the same cache line as
    // the counter. A late helper may have seen a different output path
    // (one W2 screen versus a pair with a variable prefix, for example).
    ldr     x9, [x19, #E_GEN]
    stp     x0, x26, [x22, #C_RUN]
    stp     x20, x23, [x22, #C_BASE]
    add     x10, x22, #C_GEN
    stlr    x9, [x10]
    stp     x0, x2, [x27, #J_RUN]
    DESCRIBE_FEW
    str     x8, [sp, #J_SIZE]
    mov     x28, #0
    b       15f
1:  ldr     x11, [sp, #J_SIZE]
    ldaddal x11, x28, [x22]
    and     x28, x28, #0xffffffff           // above: the pass
    cmp     x28, x26
    b.hs    9f
    DESCRIBE x11
    mov     x0, x27
    ldr     x1, [x27, #J_OUT]
    ldr     x2, [x27, #J_MAX]
    ldr     x3, [x27, #J_APART]
    ldr     x9, [x27, #J_RUN]
    blr     x9
15: cbnz    x25, 1b
    sub     x9, x26, x28                    // rows left when the last job was taken
    ldr     x10, [x19, #E_N_THREADS]
    cmp     x9, x10, lsl #7
    b.hi    1b
    mov     x11, #32
    str     x11, [sp, #J_SIZE]
    b       1b

2:  sub     x22, x22, x10                   // the real counter
    add     x10, x22, #C_GEN
    ldar    x9, [x10]
    ldr     x10, [x24, #H_GEN]
    cmp     x9, x10
    b.ne    9f
    ldp     x9, x10, [x22, #C_RUN]
    cmp     x9, x0
    ccmp    x10, x26, #0, eq
    ldp     x9, x10, [x22, #C_BASE]
    ccmp    x9, x20, #0, eq
    ccmp    x10, x23, #0, eq
    b.ne    9f
    add     x27, x24, #H_JOB
    stp     x0, x2, [x27, #J_RUN]
    DESCRIBE_FEW
    str     x6, [x27, #J_STEP]
3:  ldr     x9, [x22]
    ldr     x14, [x24, #H_PASS]
    cmp     x14, x9, lsr #32
    b.ne    9f
    mov     w28, w9
    cmp     x28, x26
    b.hs    9f
    add     x10, x19, #E_BUSY               // before taking rows: from then on the barrier counts on them
    mov     x11, #1
    ldaddal x11, x11, [x10]
    ldr     x11, [x27, #J_STEP]
4:  add     x12, x9, x11
    mov     x13, x9
    casal   x13, x12, [x22]
    cmp     x13, x9
    b.eq    5f
    mov     x9, x13
    cmp     x14, x9, lsr #32
    b.ne    7f
    mov     w28, w9
    cmp     x28, x26
    b.lo    4b
7:  mov     x11, #-1
    ldaddal x11, x11, [x10]
    add     x10, x19, #E_BUSY_WAIT
    ldar    x11, [x10]
    cbz     x11, 9f
    add     x0, x19, #E_BUSY
    mov     x1, #8
    mov     w2, #0
    bl      _os_sync_wake_by_address_all
    b       9f
5:  DESCRIBE x11
    ldr     x9, [x24, #H_SEQ]
    add     x9, x9, #1
    str     x9, [x24, #H_SEQ]
    stlr    x9, [x27]
    add     x10, x19, #E_BUSY_WAIT
    ldar    x11, [x10]
    cbz     x11, 51f
    add     x0, x19, #E_BUSY
    mov     x1, #8
    mov     w2, #0
    bl      _os_sync_wake_by_address_all
51: mov     x0, x27
    add     x1, x24, #H_OUT
    add     x2, x24, #H_MAX
    mov     x3, #((H_MAX - H_OUT) / FEW_TOKENS)    // a helper takes 32 rows at most, unless it is for a single token
    ldr     x9, [x27, #J_RUN]
    blr     x9
    ldr     x9, [x24, #H_SEQ]
    mov     x10, x9
    casal   x10, xzr, [x27]
    cmp     x10, x9
    b.ne    3b                              // somebody else has done it
    ldp     x10, x11, [x27, #J_OUT]
    add     x12, x24, #H_OUT
6:  ldr     q0, [x12], #16
    str     q0, [x10], #16
    subs    x11, x11, #4
    b.hi    6b
    ldrb    w13, [x27, #J_FEW]              // the results of the other tokens
    subs    w13, w13, #1
    b.le    62f
    ldp     x10, x11, [x27, #J_OUT]
    ldr     x14, [x27, #J_APART]
    add     x12, x24, #H_OUT
61: add     x10, x10, x14
    add     x12, x12, #((H_MAX - H_OUT) / FEW_TOKENS)
    mov     x15, #0
63: ldr     q0, [x12, x15]
    str     q0, [x10, x15]
    add     x15, x15, #16
    cmp     x15, x11, lsl #2
    b.lo    63b
    subs    w13, w13, #1
    b.ne    61b
62:
    cbz     x25, 8f
    ldr     s0, [x24, #H_MAX]
    ldr     x10, [x27, #J_MAX]
    str     s0, [x10]
8:  add     x10, x19, #E_BUSY
    mov     x11, #-1
    ldaddal x11, x11, [x10]
    add     x10, x19, #E_BUSY_WAIT
    ldar    x11, [x10]
    cbz     x11, 3b
    add     x0, x19, #E_BUSY
    mov     x1, #8
    mov     w2, #0
    bl      _os_sync_wake_by_address_all
    b       3b
9:  add     sp, sp, #(J_SIZE + 16)
    EPILOGUE
16: fmov    x13, d9                         // arch_rows_of only asks how
    stp     x0, x2, [x13]
    str     x5, [x13, #16]
    b       9b

// What computes a job: x0 = job, x1 = results, x2 = where their maximum goes
.macro JOB
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x25, x26, [sp, #16]
    stp     x27, x28, [sp, #32]
    str     x2, [sp, #48]
    ldr     x25, [x0, #J_W]
    ldr     x26, [x0, #J_BLOCKS]
    mov     x27, x1
    ldr     x28, [x0, #J_ROWS]
.endm
.macro JOB_END
    ldp     x25, x26, [sp, #16]
    ldp     x27, x28, [sp, #32]
    ldp     x29, x30, [sp], #64
    ret
.endm
// A few tokens: some rows for one, then for the next while they are in the first cache. So all formats go through the kernels for a
// single token, with the same results to the last bit; what differs is the engine in x19, which has the activations of that token.
// x3 bytes between the results of two tokens. x20 engine, x21 rows left, x22 W, x23 results, x25 tokens left, x26 job, x27 rows now
.p2align 4
rows_few:
    PROLOGUE
    sub     sp, sp, #(J_SIZE + 16)
    str     x3, [sp, #J_SIZE]
    mov     x20, x19
    mov     x26, x0
    ldr     x21, [x0, #J_ROWS]
    ldr     x22, [x0, #J_W]
    mov     x23, x1
    ldr     x9, [x0, #J_BLOCKS]
    str     x9, [sp, #J_BLOCKS]
    ldr     x9, [x0, #J_FEW]
    cmp     x9, #2                          // tokens 0 and 1
    b.ne    1f
    ldr     x9, [x0, #J_EACH]
    adr     x10, rows_bf16_exact
    cmp     x9, x10
    b.ne    0f
    tst     x21, #3
    b.ne    1f
    mov     x0, x22
    ldr     x1, [x26, #J_RB]
    ldr     x9, [x19, #E_ARCH]
    ldr     x2, [x9, #M_XACT]
    ldr     x9, [x19, #E_FEW]
    ldr     x9, [x9, #E_ARCH]
    ldr     x3, [x9, #M_XACT]
    ldr     x4, [x26, #J_BLOCKS]
    mov     x5, x23
    ldr     x9, [sp, #J_SIZE]
    add     x6, x23, x9
    mov     x7, x21
    bl      _k_bf16_dot4x2
    b       3f
0:  bl      kernel_both
    cbz     x10, 1f
    bl      both
    blr     x10
    b       3f
1:  ldr     x27, [x26, #J_SOME]
    cmp     x21, x27
    csel    x27, x21, x27, lo
    str     x22, [sp, #J_W]
    str     x27, [sp, #J_ROWS]
    ldr     x9, [x26, #J_FEW]
    and     x25, x9, #0xff
    lsr     x10, x9, #8                     // the first token
    mov     x28, x23
    mov     x19, x20
    cbz     x10, 2f
    ldr     x19, [x20, #E_FEW]
    sub     x10, x10, #1
    mov     x11, #E_SIZE
    madd    x19, x10, x11, x19
2:  mov     x0, sp
    mov     x1, x28
    ldr     x9, [x26, #J_EACH]
    blr     x9
    ldr     x9, [sp, #J_SIZE]
    add     x28, x28, x9
    add     x10, x19, #E_SIZE
    cmp     x19, x20
    ldr     x9, [x20, #E_FEW]
    csel    x19, x9, x10, eq
    subs    x25, x25, #1
    b.ne    2b
    ldr     x9, [x26, #J_RB]
    madd    x22, x27, x9, x22
    add     x23, x23, x27, lsl #2
    subs    x21, x21, x27
    b.ne    1b
3:  add     sp, sp, #(J_SIZE + 16)
    EPILOGUE
// x9 = what computes rows for one token -> x10 = the kernel that unpacks them once for two tokens, or 0; x12 = where it reads the sums,
// in widths. Changes nothing else.
.globl kernel_both
kernel_both:
.macro BOTH rows, fn, sums
    adr     x10, \rows
    mov     x12, #\sums
    cmp     x9, x10
    ADDR    x10, \fn
    b.eq    9f
.endm
    BOTH    rows_q8, _k_q8_dot2_rows, 3
    BOTH    rows_q4_k, _k_q4_k_dot2_rows, 4
    BOTH    rows_q5_k, _k_q5_k_dot2_rows, 4
    BOTH    rows_q6_k, _k_q6_k_dot2_rows, 5
    BOTH    rows_iq2_xxs, _k_iq2_xxs_dot2_rows, 0
    BOTH    rows_iq2_xs, _k_iq2_xs_dot2_rows, 0
    BOTH    rows_iq2_s, _k_iq2_s_dot2_rows, 0
    BOTH    rows_iq3_xxs, _k_iq3_xxs_dot2_rows, 0
    BOTH    rows_iq3_s, _k_iq3_s_dot2_rows, 0
    mov     x10, #0
9:  ret
both:                                       // the arguments of a kernel for two tokens. x12: where the sums are, in widths
    mov     x0, x22
    ldr     x1, [x26, #J_RB]
    ldr     x2, [x19, #E_PACK]
    ldr     x11, [x19, #E_WIDTH]
    add     x3, x2, x11
    ldr     x4, [x26, #J_BLOCKS]
    mov     x5, x23
    mov     x6, x21
    madd    x7, x11, x12, x2
    ldr     x8, [x19, #E_FEW]
    ldr     x8, [x8, #E_PACK]
    sub     x8, x8, x2
    ldr     x9, [sp, #J_SIZE]
    add     x9, x23, x9
    ret

.p2align 4
rows_q8:                                    // Q8_0
    JOB
1:  mov     w9, #34
    mul     x1, x26, x9                     // bytes per row
    mov     x0, x25
    add     x25, x25, x1, lsl #2
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9
    add     x6, x3, x9, lsl #1              // the low halves, 3 x WIDTH after the high ones
    mov     x4, x26
    mov     x5, x27
    bl      _k_dot_4x1
    add     x27, x27, #16
    subs    x28, x28, #4
    b.hi    1b
    JOB_END
.p2align 4
rows_q4:                                    // Q4_0 in-place (1-pass 8-bit sdot + streaming prefetch)
    JOB
1:  mov     w9, #18
    mul     x1, x26, x9                     // bytes per row
    mov     x0, x25
    add     x25, x25, x1, lsl #2
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9
    mov     x4, x26
    mov     x5, x27
    bl      _k_q4_dot_4x1_q8
    add     x27, x27, #16
    subs    x28, x28, #4
    b.hi    1b
    JOB_END
.macro ROWS_BARE_Q8 name, blk_bytes, fn
.p2align 4
\name:
    JOB
1:  mov     x0, x25
    mov     w9, #\blk_bytes
    madd    x25, x26, x9, x25
    ldr     x1, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x1, x9
    mov     x3, x26
    mov     x4, x27
    cmp     x28, #32
    mov     x5, #32
    csel    x5, x28, x5, lo
    bl      \fn
    add     x27, x27, #128
    subs    x28, x28, #32
    b.hi    1b
    JOB_END
.endm
.macro ROWS_BARE_Q15 name, blk_bytes, fn
.p2align 4
\name:
    JOB
1:  mov     x0, x25
    mov     w9, #\blk_bytes
    madd    x25, x26, x9, x25
    ldr     x1, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x1, x9
    add     x5, x2, x9, lsl #1
    mov     x3, x26
    mov     x4, x27
    cmp     x28, #32
    mov     x6, #32
    csel    x6, x28, x6, lo
    bl      \fn
    add     x27, x27, #128
    subs    x28, x28, #32
    b.hi    1b
    JOB_END
.endm
.section __DATA,__data
.p2align 2
bp4_cpu_mode:
.globl _bp4_cpu_mode, _bp4_eff_mode
_bp4_cpu_mode:
    .long 0                                 // 0=exact 4-bit (H2+M1+L1), 1=H3 3-bit, 2=H2 2-bit, 3=mix, 4=mix2
_bp4_eff_mode:
    .long 0                                 // effective per-matrix mode (0, 1, or 2)
.text
.globl _bare_set_bp4_mode
.p2align 4
_bare_set_bp4_mode:
    ADDR    x9, _bp4_cpu_mode
    str     w0, [x9]
    cmp     w0, #2
    mov     w10, #1
    csel    w10, w0, w10, ls
    ADDR    x9, _bp4_eff_mode
    str     w10, [x9]
    ret

.p2align 4
rows_bp4:                                   // TYPE_BP4 (bkc.py pure tbl LUT-SIMD, progressive mode-aware!)
    JOB
1:  mov     x0, x25
    mov     w9, #BP4_BLOCK
    madd    x25, x26, x9, x25
    ldr     x1, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x1, x9
    mov     x3, x26
    mov     x4, x27
    cmp     x28, #32
    mov     x5, #32
    csel    x5, x28, x5, lo
    ADDR    x9, _bp4_eff_mode
    ldr     w9, [x9]
    cbz     w9, 2f
    cmp     w9, #1
    b.eq    3f
    bl      _k_bp4_h2_dot_32x1
    b       4f
3:  bl      _k_bp4_h3_dot_32x1
    b       4f
2:  bl      _k_bp4_dot_32x1
4:  add     x27, x27, #128
    subs    x28, x28, #32
    b.hi    1b
    JOB_END

ROWS_BARE_Q15 rows_b8,  B8_BLOCK,  _k_b8_dot_32x1
ROWS_BARE_Q15 rows_b16, B16_BLOCK, _k_b16_dot_32x1
ROWS_BARE_Q15 rows_b12, B12_BLOCK, _k_b12_dot_32x1
ROWS_BARE_Q8  rows_b4,  B4_BLOCK,  _k_b4_dot_32x1
ROWS_BARE_Q8  rows_b4a, B4A_BLOCK, _k_b4a_dot_32x1
ROWS_BARE_Q8  rows_b2,  B2_BLOCK,  _k_b2_dot_32x1
ROWS_BARE_Q8  rows_b3,  B3_BLOCK,  _k_b3_dot_32x1
ROWS_BARE_Q8  rows_b4i, B4I_BLOCK, _k_b4i_dot_32x1
ROWS_BARE_Q8  rows_b4m, B4M_BLOCK, _k_b4m_dot_32x1
ROWS_BARE_Q8  rows_b5,  B5_BLOCK,  _k_b5_dot_32x1
ROWS_BARE_Q8  rows_b6,  B6_BLOCK,  _k_b6_dot_32x1
ROWS_BARE_Q8  rows_vq2, VQ2_BLOCK, _k_vq2_dot_32x1
ROWS_BARE_Q8  rows_vq3, VQ3_BLOCK, _k_vq3_dot_32x1
// .bare v3 32x128 superblock tiles (x26 = nb32, tile stride = (nb32 >> 2) * blk_bytes)
// rotated: the activation as k_quant_rotated leaves it, at 6 E_WIDTH
.macro ROWS_BARE_128 name, blk_bytes, fn, rotated=0
.p2align 4
\name:
    JOB
1:  mov     x0, x25
    lsr     x9, x26, #2                     // nb128 = nb32 / 4
    mov     w10, #\blk_bytes
    madd    x25, x9, x10, x25
    ldr     x1, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
.if \rotated
    add     x1, x1, x9, lsl #2
    add     x1, x1, x9, lsl #1
.endif
    add     x2, x1, x9
    mov     x3, x26                         // nb32
    mov     x4, x27
    cmp     x28, #32
    mov     x5, #32
    csel    x5, x28, x5, lo
    bl      \fn
    add     x27, x27, #128
    subs    x28, x28, #32
    b.hi    1b
    JOB_END
.endm
ROWS_BARE_128 rows_b4s,  B4S_BLOCK,  _k_b4s_dot_32x1
ROWS_BARE_128 rows_vq2s, VQ2S_BLOCK, _k_vq2s_dot_32x1, 1
ROWS_BARE_128 rows_vq3s, VQ3S_BLOCK, _k_vq3s_dot_32x1, 1
.p2align 4
rows_b4as:                                  // TYPE_B4AS: uses precomputed act_sum at E_PACK + 4*E_WIDTH!
    JOB
1:  mov     x0, x25
    lsr     x9, x26, #2
    mov     w10, #B4AS_BLOCK
    madd    x25, x9, x10, x25
    ldr     x1, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x1, x9
    add     x6, x1, x9, lsl #2              // E_PACK + 4*E_WIDTH = precomputed act_sum
    mov     x3, x26
    mov     x4, x27
    cmp     x28, #32
    mov     x5, #32
    csel    x5, x28, x5, lo
    bl      _k_b4as_dot_32x1_pre
    add     x27, x27, #128
    subs    x28, x28, #32
    b.hi    1b
    JOB_END
.p2align 4
rows_q4_1:                                  // Q4_1 in-place (native NEON sdot + precomputed act_sum!)
    JOB
1:  mov     w9, #20
    mul     x1, x26, x9
    mov     x0, x25
    add     x25, x25, x1, lsl #2
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9
    add     x6, x2, x9, lsl #2              // E_PACK + 4*E_WIDTH = precomputed act_sum
    mov     x4, x26
    mov     x5, x27
    bl      _k_q4_1_dot_4x1_q8_pre
    add     x27, x27, #16
    subs    x28, x28, #4
    b.hi    1b
    JOB_END
// Formats whose kernel takes all the rows of a job in place, x26 = blocks per row
.macro ROWS_N name, blk_bytes, fn
.p2align 4
\name:
    JOB
    mov     w9, #\blk_bytes
    mul     x1, x26, x9
    mov     x0, x25
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9
    mov     x4, x26
    mov     x5, x27
    mov     x6, x28
    bl      \fn
    JOB_END
.endm
// Formats with precomputed act_sum (E_PACK + 4*E_WIDTH) or sum16 (E_PACK + 5*E_WIDTH) from _stage_quant_single
.macro ROWS_N_PRE name, blk_bytes, fn, width_mult
.p2align 4
\name:
    JOB
    mov     w9, #\blk_bytes
    mul     x1, x26, x9
    mov     x0, x25
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9
    mov     x4, x26
    mov     x5, x27
    mov     x6, x28
    mov     w10, #\width_mult
    madd    x7, x9, x10, x2                 // precomputed act_sum (4) or sum16 (5)
    bl      \fn
    JOB_END
.endm
ROWS_N_PRE rows_q5_k, 176, _k_q5_k_dot_rows_q8_pre, 4
ROWS_N_PRE rows_q4_k, 144, _k_q4_k_dot_rows_q8_pre, 4
ROWS_N_PRE rows_q6_k, 210, _k_q6_k_dot_rows_q8_pre, 5
ROWS_N_PRE rows_q2_k,  84, _k_q2_k_dot_rows_q8_pre, 5
ROWS_N_PRE rows_q3_k, 110, _k_q3_k_dot_rows_q8_pre, 5
ROWS_N_PRE rows_q5_0,  22, _k_q5_0_dot_rows_q8_pre, 4
ROWS_N_PRE rows_q5_1,  24, _k_q5_1_dot_rows_q8_pre, 4
ROWS_N rows_iq2_xxs, 66, _k_iq2_xxs_dot_rows_q8
ROWS_N rows_iq2_xs, 74, _k_iq2_xs_dot_rows_q8
ROWS_N rows_iq2_s, 82, _k_iq2_s_dot_rows_q8
ROWS_N rows_iq3_xxs, 98, _k_iq3_xxs_dot_rows_q8
ROWS_N rows_iq3_s, 110, _k_iq3_s_dot_rows_q8
// Formats whose kernel takes 4 rows in place, x26 = blocks per row
.macro ROWS_4 name, blk_bytes, fn
.p2align 4
\name:
    JOB
1:  mov     w9, #\blk_bytes
    mul     x1, x26, x9
    mov     x0, x25
    add     x25, x25, x1, lsl #2
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9
    mov     x4, x26
    mov     x5, x27
    bl      \fn
    add     x27, x27, #16
    subs    x28, x28, #4
    b.hi    1b
    JOB_END
.endm
ROWS_4 rows_iq4_nl,   18, _k_iq4_nl_dot_4x1_q8
ROWS_4 rows_iq4_xs,  136, _k_iq4_xs_dot_4x1_q8
ROWS_4 rows_mxfp4,    17, _k_mxfp4_dot_4x1_q8
.p2align 4
rows_r4:                                    // Q8_0, 4 rows interleaved
    JOB
1:  mov     x0, x25
    mov     w9, #R4_BLOCK
    madd    x25, x26, x9, x25
    ldr     x1, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x1, x9
    add     x5, x2, x9, lsl #1
    mov     x3, x26
    mov     x4, x27
    bl      _k_r4_dot1
    add     x27, x27, #16
    subs    x28, x28, #4
    b.hi    1b
    JOB_END
.p2align 4
rows_w4:                                    // W4, 8 rows interleaved
    JOB
1:  mov     x0, x25
    mov     w9, #W4_BLOCK
    madd    x25, x26, x9, x25
    ldr     x1, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x1, x9
    mov     x3, x26
    mov     x4, x27
    bl      _k_w4_dot8_nt
    add     x27, x27, #32
    subs    x28, x28, #8
    b.hi    1b
    JOB_END
.p2align 4
rows_w4_screen:                             // 4-bit W4 output screen (Gemma 4), multiples of 64 rows, non-temporal ldnp
    JOB
    add     x28, x28, #63
    and     x28, x28, #~63
    ldr     x9, [x19, #E_SCREEN]
    sub     x9, x25, x9
    mov     w10, #(W4_BLOCK * 8)            // bytes per 64 rows (8 groups of 8 rows)
    mul     x10, x26, x10
    udiv    x9, x9, x10                     // 64-row blocks before this job
    ldr     x10, [x19, #E_FIX]
    ldr     x10, [x10, #FIX_COLS]
    add     x9, x10, x9, lsl #11            // 64 rows x 16 fp16 cols = 2048 bytes per block
    str     x9, [sp, #56]
1:  mov     x0, x25
    mov     w9, #W4_BLOCK
    madd    x25, x26, x9, x25
    ldr     x1, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x1, x9
    mov     x3, x26
    mov     x4, x27
    bl      _k_w4_dot8_nt
    add     x27, x27, #32
    sub     x28, x28, #8
    tst     x28, #63
    b.ne    1b
    sub     x0, x27, #256
    ldr     x1, [sp, #56]
    add     x9, x1, #2048
    str     x9, [sp, #56]
    ldr     x2, [x19, #E_FIX]
    ldr     s0, [x2, #FIX_SCALE]
    add     x2, x2, #FIX_Y
    bl      _k_screen_fix
    sub     x0, x27, #256
    bl      _k_max64
    ldr     x2, [sp, #48]
    str     s0, [x2], #4
    str     x2, [sp, #48]
    cbnz    x28, 1b
    JOB_END
.p2align 4
rows_w2:                                    // the output screen, 16 rows interleaved, a multiple of 64 rows
    JOB
    add     x28, x28, #63
    and     x28, x28, #~63
    ldr     x9, [x19, #E_SCREEN]
    sub     x9, x25, x9
    lsl     x10, x26, #7
    add     x10, x10, #64
    udiv    x9, x9, x10                     // groups of 16 rows before this job
    ldr     x10, [x19, #E_FIX]
    ldr     x10, [x10, #FIX_COLS]
    add     x9, x10, x9, lsl #9
    str     x9, [sp, #56]
1:  mov     x0, x25
    lsl     x1, x26, #5
    add     x25, x25, x1, lsl #2
    add     x25, x25, #64
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x2, x9, lsl #1
    ldr     s0, [x19, #E_BIAS]
    mov     x3, x27
    bl      _k_w2_dot16_nt
    add     x27, x27, #64
    sub     x28, x28, #16
    tst     x28, #63
    b.ne    1b
    sub     x0, x27, #256
    ldr     x1, [sp, #56]
    add     x9, x1, #2048
    str     x9, [sp, #56]
    ldr     x2, [x19, #E_FIX]
    ldr     s0, [x2, #FIX_SCALE]
    add     x2, x2, #FIX_Y
    bl      _k_screen_fix
    sub     x0, x27, #256
    bl      _k_max64
    ldr     x2, [sp, #48]
    str     s0, [x2], #4
    str     x2, [sp, #48]
    cbnz    x28, 1b
    JOB_END

.p2align 4
rows_any:                                   // any other format: a row in 32-bit floats, then its exact product.
    JOB                                     // J_BLOCKS holds the columns, and above 32 bits the type
    lsr     x0, x26, #32
    mov     w1, w26
    bl      _bare_type_row_bytes
    str     x0, [sp, #56]
1:  mov     x0, x25
    lsr     x9, x26, #32
    cbz     x9, 2f                          // TYPE_F32: in place
    mov     x0, x9
    mov     x1, x25
    mov     w2, w26
    add     x3, x24, #H_ROW
    bl      _bare_dequant_row
    add     x0, x24, #H_ROW
2:  ldr     x9, [x19, #E_ARCH]
    ldr     x1, [x9, #M_XACT]
    mov     x2, #0
    mov     w3, w26
    mov     x4, #1
    mov     x5, x27
    mov     x6, #0
    bl      _k_f32_dot_1xN
    ldr     x9, [sp, #56]
    add     x25, x25, x9
    add     x27, x27, #4
    subs    x28, x28, #1
    b.ne    1b
    JOB_END

.p2align 4
rows_bf16:                                  // BF16, times the embedding of the only token as it was before M_EMBD_SCALE
    JOB
1:  mov     x0, x25
    lsl     x1, x26, #1                     // J_BLOCKS holds the columns
    add     x25, x25, x1, lsl #2
    ldr     x2, [x19, #E_X]
    mov     x3, x26
    mov     x4, x27
    ldr     x9, [x19, #E_ARCH]
    ldr     s1, [x9, #M_EMBD_SCALE]
    fmov    s0, #1.0
    fdiv    s0, s0, s1
    bl      _k_bf16_dot4
    add     x27, x27, #16
    subs    x28, x28, #4
    b.hi    1b
    JOB_END

.p2align 4
rows_bf16_exact:                            // BF16 in place, times the exact activations
    JOB
1:  mov     x0, x25
    lsl     x1, x26, #1                     // J_BLOCKS holds the columns
    add     x25, x25, x1, lsl #2
    ldr     x9, [x19, #E_ARCH]
    ldr     x2, [x9, #M_XACT]
    mov     x3, x26
    mov     x4, x27
    fmov    s0, #1.0
    bl      _k_bf16_dot4
    add     x27, x27, #16
    subs    x28, x28, #4
    b.hi    1b
    JOB_END

// void bare_thread(engine *e, int64_t tid): the performance cores first, then the helpers.
// While a text is generated the next pass comes within microseconds, but it takes longer than that to wake a thread, and
// the one that wakes it loses time too. So after a pass a thread first looks out for the next one for a quarter of a
// millisecond; if it comes, the semaphore no longer needs the system.
.globl _bare_thread
.p2align 4
_bare_thread:
    PROLOGUE
    mov     x19, x0
    mov     x25, x1
    ldp     x9, x10, [x19, #E_SCRATCH]
    madd    x26, x10, x25, x9
    mrs     x20, cntfrq_el0
    lsr     x20, x20, #12
    add     x21, x19, #E_GEN0
    b       12f
1:  mrs     x10, cntvct_el0
    add     x10, x10, x20
11: ldar    x9, [x21]
    cmp     x9, x27
    b.ne    12f
    yield
    mrs     x9, cntvct_el0
    cmp     x9, x10
    b.lo    11b
12: ldr     x9, [x19, #E_N_THREADS]
    ldr     x0, [x19, #E_SEM]
    ldr     x10, [x19, #E_SEM2]
    cmp     x25, x9
    csel    x0, x0, x10, lo
    mov     x1, #-1
    bl      _dispatch_semaphore_wait
    ldar    x27, [x21]                      // the pass
    ldr     x9, [x19, #E_N_THREADS]
    cmp     x25, x9
    b.lo    2f
    and     x10, x27, #0xffffffff
    stp     x27, x10, [x26]                 // H_GEN, H_PASS
2:  mov     x0, x19
    mov     x1, x25
    ldr     x9, [x19, #E_PASS]
    blr     x9
    b       1b

// Do helpers take part in this pass? x0 engine, x2 = tokens -> x21 = 1 or 0. Changes x9-x11. Only for single tokens: a
// prompt waits for arithmetic, not for memory. And only where they help: on an M3 they add their own way to memory, on
// an M1 the performance cores already use all there is. Two passes in 64 go the other way, to compare.
// A few tokens (E_FEW) are like one. x20 = 1: this pass is one of those that are compared.
.p2align 4
ask_helpers:
    mov     x20, #0
    mov     x21, #0
    ldr     x9, [x0, #E_HELPERS]
    cbz     x9, 2f
    cmp     x2, #1
    b.eq    3f
    ldr     x9, [x0, #E_FEW]
    cmp     x2, #FEW_TOKENS
    ccmp    x9, #0, #4, ls
    b.eq    2f
3:  ldr     x9, [x0, #E_BRIEF]
    cbz     x9, 4f
    add     x11, x0, #E_TIMES
    ldp     x10, x11, [x11]
    cmp     x10, #0
    ccmp    x11, x10, #0, ne                // without a comparison yet: with helpers
    cset    x21, lo
    ret
4:  mov     x20, #1
    ldr     x9, [x0, #E_TURNS]
    add     x10, x9, #1
    str     x10, [x0, #E_TURNS]
    cmp     x9, #2                          // first two passes warm up weights: use helpers
    b.hs    0f
    mov     x21, #1
    ret
0:  cmp     x9, #HELPER_TRIALS              // next 8 timed passes: 4 without, 4 with helpers
    b.hs    1f
    and     x21, x9, #1
    ret
1:  add     x11, x0, #E_TIMES
    ldp     x10, x11, [x11]
    cmp     x11, x10
    cset    x21, lo
    and     x9, x9, #127                    // re-probe once every 128 passes
    cmp     x9, #127
    cinc    x21, x21, eq
    and     x21, x21, #1
2:  ret

// void bare_forward(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want_logits)
.globl _bare_forward
.p2align 4
_bare_forward:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x2, [sp, #48]
    mov     x19, x0
    bl      ask_helpers
    str     x20, [sp, #56]
    isb
    mrs     x22, cntvct_el0
    ldr     x9, [x0, #E_WAITED]
    sub     x22, x22, x9
    ldr     x12, [x0, #E_GEN]
    lsl     x13, x12, #32
    ldr     x9, [x0, #E_COUNTERS]
    ldr     x10, [x0, #E_STAGES]
1:  str     x13, [x9], #COUNTER_SIZE
    subs    x10, x10, #1
    b.ne    1b
    dmb     ish                             // a late helper that sees the new request also sees that its pass is over
    str     x1, [x0, #E_TOKENS]
    stp     x2, x3, [x0, #E_N]
    str     x4, [x0, #E_WANT]
    str     xzr, [x0, #E_AHEAD]
    str     xzr, [x0, #E_AHEAD_OF]
    add     x9, x0, #E_GEN0
    stlr    x12, [x9]
    ldr     x20, [x0, #E_N_THREADS]
2:  subs    x20, x20, #1
    b.eq    3f
    ldr     x0, [x19, #E_SEM]
    bl      _dispatch_semaphore_signal      // publishes the writes above to the workers
    b       2b
3:  cbz     x21, 5f
    ldr     x20, [x19, #E_HELPERS]
4:  ldr     x0, [x19, #E_SEM2]
    bl      _dispatch_semaphore_signal
    subs    x20, x20, #1
    b.ne    4b
5:  mov     x0, x19
    mov     x1, #0
    ldr     x9, [x19, #E_PASS]
    blr     x9
    ldr     x9, [sp, #56]
    ldr     x10, [x19, #E_TURNS]
    cmp     x9, #1
    ccmp    x10, #2, #0, eq                 // the first two passes also bring the weights into memory
    b.ls    7f
    isb
    mrs     x9, cntvct_el0
    sub     x9, x9, x22
    ldr     x10, [x19, #E_WAITED]           // the disk says nothing about the helpers
    sub     x9, x9, x10
    add     x10, x19, #E_TIMES
    ldr     x11, [x10, x21, lsl #3]
    cbz     x11, 6f
    lsl     x12, x11, #1                    // a single long interruption must not decide
    cmp     x9, x12
    csel    x9, x9, x12, lo
    sub     x9, x9, x11                     // average over about 4 passes
    add     x9, x11, x9, asr #2
6:  str     x9, [x10, x21, lsl #3]
7:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #64
    ret

// ---------------------------------------------------------------- shared stages

// Quantizes x1 (x2 blocks) as the activation of token x0, in the layout the next matmul reads.
.p2align 4
.globl _stage_quant
_stage_quant:
    // If model has non-Q8/Q4 native matrices (M_XACT != NULL), save exact FP32 activations. From AMX_FP_MIN_ANY tokens
    // on, the universal AMX engine computes all that would read them (see u_matmul), except for F32 matrices.
    ldr     x9, [x19, #E_ARCH]
    cbz     x9, 4f
    ldr     w11, [x9, #M_HAS_F32]
    ldr     x9, [x9, #M_XACT]
    cbz     x9, 4f
    cmp     x23, #AMX_FP_MIN_ANY
    b.lo    43f
    cbnz    w11, 43f
    ldr     x10, [x19, #E_AMX_FP]
    ldr     x11, [x19, #E_AMX_LAYERS]
    cbz     x10, 43f
    cbz     x11, 4f
43: ldr     x10, [x19, #E_WIDTH]
    mul     x10, x10, x0
    add     x9, x9, x10, lsl #2
    mov     x10, x1
    mov     x11, x2                         // nb (32 floats = 128 bytes each)
44: ldp     q0, q1, [x10], #32
    ldp     q2, q3, [x10], #32
    stp     q0, q1, [x9], #32
    stp     q2, q3, [x9], #32
    ldp     q0, q1, [x10], #32
    ldp     q2, q3, [x10], #32
    stp     q0, q1, [x9], #32
    stp     q2, q3, [x9], #32
    subs    x11, x11, #1
    b.ne    44b
4:  ldr     x9, [x19, #E_AMX_LAYERS]        // for several tokens: one alone waits for memory
    cmp     x23, #1
    ccmp    x9, #0, #4, ne
    b.eq    45f
    mov     x9, x0
    mov     x0, x1
    lsl     x1, x2, #5
    mov     x2, x9
    mov     x3, x23
    ldr     x4, [x19, #E_AMX_WORK]
    b       _k_amx_quant
45: cbnz    x9, 5f                          // legacy AMX active with n==1 -> single-token NEON
    ldr     x9, [x19, #E_AMX_FP]            // universal zero-copy AMX FP engine
    cbz     x9, 5f
    cmp     x23, #AMX_FP_MIN                // n >= 8: AMX handles ALL GGUF and .bare types (no E_PACK double-pack!)
    b.hs    46f
455:cmp     x23, #AMX_FP_MIN_ANY            // 4 <= n < 8: if model has non-Q8/Q4 (M_XACT != NULL), also pack FP16 for AMX!
    b.lo    5f
    ldr     x10, [x19, #E_ARCH]
    cbz     x10, 5f
    ldr     x10, [x10, #424]                // M_XACT
    cbz     x10, 5f
458:// Pack FP16 for AMX AND fall through to _k_quant_pack for NEON smmla
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x0, x1, [sp, #16]
    str     x2, [sp, #32]
    mov     x3, x9
    mov     x9, x0
    mov     x0, x1
    lsl     x1, x2, #5
    mov     x2, x9
    bl      _k_amx_fp_quant
    ldp     x0, x1, [sp, #16]
    ldr     x2, [sp, #32]
    ldp     x29, x30, [sp], #48
    b       5f
46: mov     x3, x9
    mov     x9, x0
    mov     x0, x1                          // src f32
    lsl     x1, x2, #5                      // cols = nb * 32
    mov     x2, x9                          // tok
    b       _k_amx_fp_quant
5:  cmp     x23, #1
    b.ne    1f
    adr     x4, 51f
    b       quant_and_rotate
51: // n == 1 layer quant: skip 15-bit lo halves when M_NO_LO != 0 (Q4/K-quant/B4/BP4/VQ2/VQ3!)
    ldr     x9, [x19, #E_ARCH]
    cbz     x9, 52f
    ldr     w9, [x9, #M_NO_LO]
    cbz     w9, 52f
    mov     x0, x1                          // src
    mov     x1, x2                          // nb
    ldr     x2, [x19, #E_PACK]              // hi
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9                      // scales
    add     x4, x2, x9, lsl #2              // act_sum (4 * E_WIDTH)
    add     x5, x4, x9                      // sum16   (5 * E_WIDTH)
    b       _k_quant_q8_sums
.globl _stage_quant_single
_stage_quant_single:                        // hi (+0), scales (+W), screen (+2W), lo (+3W), act_sum (+4W), sum16 (+5W), rotated (+6W), its scales (+7W)
    adr     x4, 52f
quant_and_rotate:                           // x4(x1 floats, x2 blocks of 32), and the second form when the model needs it
    ADDR    x9, _bare_rotated
    ldr     w9, [x9]
    cbnz    w9, 53f
    br      x4
53: stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x1, x2, [sp, #16]
    blr     x4
    ldp     x0, x1, [sp, #16]
    ldp     x29, x30, [sp], #32
    mov     x10, #0                         // the first float
54: ldr     x2, [x19, #E_PACK]              // x0 floats, x1 blocks, from x10 on
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x2, x9, lsl #2
    add     x2, x2, x9, lsl #1
    add     x3, x2, x9
    add     x2, x2, x10
    add     x3, x3, x10, lsr #3
    b       _k_quant_rotated
52: mov     x0, x1
    mov     x1, x2
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9                      // scales
    add     x4, x3, x9, lsl #1              // lo      (3 * E_WIDTH)
    add     x5, x2, x9, lsl #2              // act_sum (4 * E_WIDTH)
    add     x6, x5, x9                      // sum16   (5 * E_WIDTH)
    b       _k_quant_wide_sums
1:  stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x25, x26, [sp, #16]
    str     x27, [sp, #32]
    mov     x25, x0
    mov     x26, x2
    mov     x27, x1
2:  mov     w9, #PACK_BLOCK                 // group t/8, pair (t%8)/2, lane t%2
    mul     x9, x9, x26
    lsr     x10, x25, #3
    ldr     x11, [x19, #E_PACK]
    madd    x11, x9, x10, x11
    ubfx    x12, x25, #1, #2
    and     x13, x25, #1
    add     x2, x11, x12, lsl #6
    add     x2, x2, x13, lsl #3
    add     x3, x11, #256
    add     x3, x3, x12, lsl #4
    add     x3, x3, x13, lsl #2
    mov     x0, x27
    mov     x1, x26
    bl      _k_quant_pack
    ADDR    x9, _bare_rotated
    ldr     w9, [x9]
    cbz     w9, 4f
    mov     w9, #(MAX_BATCH / 8 * PACK_BLOCK)
    mov     w10, #ROTATED_BLOCK
    madd    x9, x25, x10, x9                // bytes for each block before those of this token
    ldr     x2, [x19, #E_PACK]
    madd    x2, x9, x26, x2
    add     x3, x2, x26, lsl #5
    mov     x0, x27
    mov     x1, x26
    bl      _k_quant_rotated
4:  add     x25, x25, #1                    // the last token also zeroes the unused columns
    cmp     x25, x23
    b.lo    3f
    ldr     x27, [x19, #E_ZEROS]
    tst     x25, #7
    b.ne    2b
3:  ldp     x25, x26, [sp, #16]
    ldr     x27, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret

// Parallel n == 1 slice quantizer for chunked elementwise stages (x0=src, x1=off_floats [mult of 1024], x2=nb_chunk).
// Zero false sharing across P-cores (all 6 destination buffers are >= 128B aligned!).
.globl _stage_quant_chunk
.p2align 4
_stage_quant_chunk:
    ADDR    x9, _bare_rotated
    ldr     w9, [x9]
    cbz     w9, 3f
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x0, x1, [sp, #16]
    str     x2, [sp, #32]
    bl      3f
    ldp     x0, x10, [sp, #16]
    ldr     x1, [sp, #32]
    ldp     x29, x30, [sp], #48
    b       54b
3:  ldr     x9, [x19, #E_ARCH]
    cbz     x9, 1f
    ldr     x10, [x9, #M_XACT]
    cbz     x10, 1f
    add     x10, x10, x1, lsl #2
    mov     x11, x0
    mov     x12, x2
0:  ldp     q0, q1, [x11], #32
    ldp     q2, q3, [x11], #32
    stp     q0, q1, [x10], #32
    stp     q2, q3, [x10], #32
    ldp     q0, q1, [x11], #32
    ldp     q2, q3, [x11], #32
    stp     q0, q1, [x10], #32
    stp     q2, q3, [x10], #32
    subs    x12, x12, #1
    b.ne    0b
1:  mov     x10, x1                         // off_floats
    mov     x1, x2                          // nb_chunk
    ldr     x2, [x19, #E_PACK]
    ldr     x11, [x19, #E_WIDTH]
    add     x3, x2, x11                     // scales base
    add     x4, x3, x11, lsl #1             // lo base (3W)
    add     x5, x2, x11, lsl #2             // act_sum base (4W)
    add     x6, x5, x11                     // sum16 base (5W)
    add     x2, x2, x10                     // hi + off
    add     x3, x3, x10, lsr #3             // scales + (off/32)*4
    add     x4, x4, x10                     // lo + off
    add     x5, x5, x10, lsr #3             // act_sum + (off/32)*4
    add     x6, x6, x10, lsr #2             // sum16 + (off/16)*4
    cbz     x9, 2f
    ldr     w12, [x9, #M_NO_LO]
    cbz     w12, 2f
    mov     x4, x5
    mov     x5, x6
    b       _k_quant_q8_sums
2:  b       _k_quant_wide_sums

// Stage: residual x += y when x0 != 0, then quantize norm(x) with weights x1. Ends with a barrier.
.p2align 4
.globl _stage_norm
_stage_norm:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x25, x26, [sp, #16]
    stp     x27, x28, [sp, #32]
    mov     x27, x0
    mov     x28, x1
1:  NEXT_JOB x25
    cmp     x25, x23
    b.hs    3f
    ROW     x26, E_X, E_N_EMBD, x25
    cbz     x27, 2f
    mov     x0, x26
    ROW     x1, E_Y, E_N_EMBD, x25
    ldr     x2, [x19, #E_N_EMBD]
    bl      _k_add
2:  mov     x0, x24
    mov     x1, x26
    mov     x2, x28
    ldr     x3, [x19, #E_N_EMBD]
    bl      _k_rmsnorm
    mov     x0, x25
    mov     x1, x24
    ldr     x2, [x19, #E_N_EMBD]
    lsr     x2, x2, #5
    bl      _stage_quant
    b       1b
3:  END_STAGE
    BARRIER
    ldr     x0, [x19, #E_N_EMBD]
    bl      _stage_columns
    ldp     x25, x26, [sp, #16]
    ldp     x27, x28, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret

// Stage after quant_input on x0 columns, for the AMX products of large batches. Ends with a barrier.
.p2align 4
.globl _stage_columns
_stage_columns:
    ldr     x9, [x19, #E_AMX_LAYERS]
    cmp     x23, #AMX_MANY
    ccmp    x9, #0, #4, hs
    b.ne    1f
    cbnz    x9, 0f
    ldr     x9, [x19, #E_AMX_FP]
    cbz     x9, 0f
    cmp     x23, #AMX_FP_MIN
    b.hs    10f
    cmp     x23, #AMX_FP_MIN_ANY
    b.lo    0f
    ldr     x10, [x19, #E_ARCH]
    cbz     x10, 0f
    ldr     x10, [x10, #424]                // M_XACT
    cbnz    x10, 10f
0:  ret
1:  stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x25, [sp, #16]
    str     x0, [sp, #24]
2:  NEXT_JOB x2
    ldr     x1, [sp, #24]
    add     x9, x23, #31
    lsr     x9, x9, #5                      // panels
    lsr     x10, x1, #8
    mul     x9, x9, x10
    cmp     x2, x9
    b.hs    3f
    ldr     x0, [x19, #E_AMX_WORK]
    bl      _k_amx_columns
    b       2b
3:  END_STAGE
    BARRIER
    ldr     x25, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
10: stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x25, [sp, #16]
    str     x0, [sp, #24]
11: NEXT_JOB x3
    ldr     x1, [sp, #24]                   // cols
    add     x9, x23, #31
    lsr     x9, x9, #5                      // n_panels
    add     x10, x1, #255
    lsr     x10, x10, #8                    // n_chunks
    mul     x9, x9, x10
    cmp     x3, x9
    b.hs    12f
    ldr     x0, [x19, #E_AMX_FP]
    mov     x2, x23
    bl      _k_amx_fp_columns
    b       11b
12: END_STAGE
    BARRIER
    ldr     x25, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// Stage: dst = W * packed activations. No barrier, so independent products can overlap.
// x0 W, x1 columns, x2 rows, x3 dst, x4 dst stride in floats
// x5 tokens for Q8_0 weights, 0 for W4 weights and a single token, -1 for AMX weights, -2 for R4 weights and a single token
// For a single token the performance cores take 64 rows at a time, the efficiency cores 16: they are slower, and
// everybody waits for the last job. These have their own port to memory, which the others cannot use.
#define MM_ROWS  32                         // 128 bytes of output per token: no shared cache line
.p2align 4
.globl _stage_matmul
_stage_matmul:
    PROLOGUE
    sub     sp, sp, #96
    str     x4, [sp]
    mov     x20, x0
    lsr     x21, x1, #5                     // blocks per row
    mov     w9, #34
    mul     x23, x21, x9                    // bytes per row
    mov     x24, x2
    mov     x25, x3
    cmp     x5, #1
    b.ls    10f
    cmn     x5, #2
    b.eq    12f
    IS_HELPER
    b.hs    9f
    tbnz    x5, #63, 13f

4:  add     x5, x5, #7
    lsr     x5, x5, #3
    str     x5, [sp, #8]                    // groups of 8 tokens
5:  NEXT_JOB x26
    lsl     x26, x26, #5
    cmp     x26, x24
    b.hs    9f
    add     x9, x26, #MM_ROWS
    cmp     x9, x24
    csel    x9, x9, x24, lo
    str     x9, [sp, #16]
    mov     x28, #0                         // group
6:  mov     x27, x26                        // row
7:  ldr     x2, [x19, #E_PACK]
    mov     w9, #PACK_BLOCK
    mul     x9, x9, x21
    madd    x2, x9, x28, x2
    mov     x3, x21
    ldr     x5, [sp]
    lsl     x5, x5, #2
    lsl     x9, x28, #3
    madd    x4, x9, x5, x25
    add     x4, x4, x27, lsl #2
    ldr     x9, [x19, #E_LAYERS_R4]
    cbz     x9, 71f
    and     x9, x27, #~3
    madd    x0, x9, x23, x20
    ubfx    x1, x27, #1, #1
    bl      _k_r4_mm
    b       72f
71: madd    x0, x27, x23, x20
    mov     x1, x23
    bl      _k_mm_2x8
72:
    add     x27, x27, #2
    ldr     x9, [sp, #16]
    cmp     x27, x9
    b.lo    7b
    add     x28, x28, #1
    ldr     x9, [sp, #8]
    cmp     x28, x9
    b.lo    6b
    b       5b

10: mov     w9, #(W4_BLOCK / 8)
    mul     x9, x21, x9                     // bytes per row
    adr     x0, rows_q8
    adr     x10, rows_w4
    csel    x0, x0, x10, eq
    csel    x5, x23, x9, eq
11: mov     x1, x20
    mov     x4, x2
    mov     x2, x21
    mov     x6, #16
    mov     x7, #0
    mov     x8, #64
    ldr     x24, [sp, #(96 + 56)]
    bl      share_rows
    b       9f

12: adr     x0, rows_r4
    mov     x5, x23                         // as many bytes as Q8_0
    b       11b

13: ldp     x9, x10, [x19, #E_SCRATCH]      // this thread's scratch tells its index
    ldp     x11, x12, [sp, #(96 + 48)]      // x23 tokens, x24 scratch
    sub     x12, x12, x9
    udiv    x12, x12, x10
    ldr     x9, [x19, #E_WIDTH]
    mul     x12, x12, x9
    ldr     x13, [x19, #E_AMX_WORK]
    ldr     x10, [x19, #E_AMX_TILES]
    add     x10, x10, x12, lsl #6
    stp     x0, x2, [sp]                    // struct amx_product
    stp     x1, x11, [sp, #16]
    stp     x3, x4, [sp, #32]
    stp     x13, x22, [sp, #48]
    str     x10, [sp, #64]
    mov     x0, sp
    bl      _amx_work

9:  add     sp, sp, #96
    ldp     x19, x20, [sp, #16]
    ldr     x21, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    END_STAGE                               // x22 is advanced, not restored
    ret

// Stage: dst = W * packed activations for Q4_0 weights in place. Same contract as _stage_matmul (x5 = n tokens).
.p2align 4
.globl _stage_matmul_q4
_stage_matmul_q4:
    PROLOGUE
    sub     sp, sp, #96
    str     x4, [sp]
    mov     x20, x0
    lsr     x21, x1, #5                     // blocks per row
    mov     w9, #18
    mul     x23, x21, x9                    // bytes per row
    mov     x24, x2
    mov     x25, x3
    cmp     x5, #1
    b.ls    10f
    IS_HELPER
    b.hs    9f
    add     x5, x5, #7
    lsr     x5, x5, #3
    str     x5, [sp, #8]                    // groups of 8 tokens
5:  NEXT_JOB x26
    lsl     x26, x26, #5
    cmp     x26, x24
    b.hs    9f
    add     x9, x26, #MM_ROWS
    cmp     x9, x24
    csel    x9, x9, x24, lo
    str     x9, [sp, #16]
    mov     x28, #0                         // group
6:  mov     x27, x26                        // row
7:  ldr     x9, [sp, #16]
    sub     x10, x9, x27
    cmp     x10, #4
    b.lo    75f
    madd    x0, x27, x23, x20
    mov     x1, x23
    ldr     x2, [x19, #E_PACK]
    mov     w9, #PACK_BLOCK
    mul     x9, x9, x21
    madd    x2, x9, x28, x2
    mov     x3, x21
    ldr     x5, [sp]
    lsl     x5, x5, #2
    lsl     x9, x28, #3
    madd    x4, x9, x5, x25
    add     x4, x4, x27, lsl #2
    bl      _k_q4_mm_4x8_q8
    add     x27, x27, #4
    ldr     x9, [sp, #16]
    cmp     x27, x9
    b.lo    7b
    b       78f
75: madd    x0, x27, x23, x20
    mov     x1, x23
    ldr     x2, [x19, #E_PACK]
    mov     w9, #PACK_BLOCK
    mul     x9, x9, x21
    madd    x2, x9, x28, x2
    mov     x3, x21
    ldr     x5, [sp]
    lsl     x5, x5, #2
    lsl     x9, x28, #3
    madd    x4, x9, x5, x25
    add     x4, x4, x27, lsl #2
    bl      _k_q4_mm_2x8_q8
    add     x27, x27, #2
    ldr     x9, [sp, #16]
    cmp     x27, x9
    b.lo    75b
78: add     x28, x28, #1
    ldr     x9, [sp, #8]
    cmp     x28, x9
    b.lo    6b
    b       5b
10: adr     x0, rows_q4
    mov     x1, x20
    mov     x4, x2
    mov     x2, x21
    mov     x5, x23
    mov     x6, #16
    mov     x7, #0
    mov     x8, #64
    ldr     x24, [sp, #(96 + 56)]
    bl      share_rows
9:  add     sp, sp, #96
    ldp     x19, x20, [sp, #16]
    ldr     x21, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    END_STAGE
    ret

// Stage: native Q4_1 / Q5_K / Q4_K matmuls with P+E core share_rows and 1-pass smmla prefill.
.macro STAGE_MATMUL_QUANT name, shift, blk_bytes, pack_mult, rows_fn, mm_fn
.p2align 4
.globl \name
\name:
    PROLOGUE
    sub     sp, sp, #96
    str     x4, [sp]
    mov     x20, x0
    lsr     x21, x1, #\shift                // blocks (or super-blocks) per row
    mov     w9, #\blk_bytes
    mul     x23, x21, x9                    // bytes per row
    mov     x24, x2
    mov     x25, x3
    cmp     x5, #1
    b.ls    10f
    IS_HELPER
    b.hs    9f
    add     x5, x5, #7
    lsr     x5, x5, #3
    str     x5, [sp, #8]
5:  NEXT_JOB x26
    lsl     x26, x26, #5
    cmp     x26, x24
    b.hs    9f
    add     x9, x26, #MM_ROWS
    cmp     x9, x24
    csel    x9, x9, x24, lo
    str     x9, [sp, #16]
    mov     x28, #0
6:  mov     x27, x26
7:  madd    x0, x27, x23, x20
    mov     x1, x23
    ldr     x2, [x19, #E_PACK]
    mov     w9, #(PACK_BLOCK * \pack_mult)
    mul     x9, x9, x21
    madd    x2, x9, x28, x2
    mov     x3, x21
    ldr     x5, [sp]
    lsl     x5, x5, #2
    lsl     x9, x28, #3
    madd    x4, x9, x5, x25
    add     x4, x4, x27, lsl #2
    bl      \mm_fn
    add     x27, x27, #2
    ldr     x9, [sp, #16]
    cmp     x27, x9
    b.lo    7b
    add     x28, x28, #1
    ldr     x9, [sp, #8]
    cmp     x28, x9
    b.lo    6b
    b       5b
10: adr     x0, \rows_fn
    mov     x1, x20
    mov     x4, x2
    mov     x2, x21
    mov     x5, x23
    mov     x6, #16
    mov     x7, #0
    mov     x8, #64
    ldr     x24, [sp, #(96 + 56)]
    bl      share_rows
9:  add     sp, sp, #96
    ldp     x19, x20, [sp, #16]
    ldr     x21, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    END_STAGE
    ret
.endm
STAGE_MATMUL_QUANT _stage_matmul_q4_1, 5,  20, 1, rows_q4_1, _k_q4_1_mm_2x8_q8
STAGE_MATMUL_QUANT _stage_matmul_q5_k, 8, 176, 8, rows_q5_k, _k_q5_k_mm_2x8_q8
STAGE_MATMUL_QUANT _stage_matmul_q4_k, 8, 144, 8, rows_q4_k, _k_q4_k_mm_2x8_q8

// Stage: .bare v2 Apple M3 hardware tiles (B8, B4, B4A): 32-row ldnp+sdot decode + P+E helpers + E_AHEAD + smmla prefill!
.macro STAGE_MATMUL_BARE name, row_bytes, rows_fn, mm_fn
.p2align 4
.globl \name
\name:
    PROLOGUE
    sub     sp, sp, #96
    str     x4, [sp]
    mov     x20, x0                         // w base
    lsr     x21, x1, #5                     // nb = cols / 32
    mov     w9, #\row_bytes
    mul     x23, x21, x9                    // avg bytes per row (32 * x23 == exact tile bytes!)
    mov     x24, x2                         // rows
    mov     x25, x3                         // dst
    cmp     x5, #1
    b.ls    10f
    IS_HELPER
    b.hs    9f
    add     x5, x5, #7
    lsr     x5, x5, #3
    str     x5, [sp, #8]                    // token groups
5:  NEXT_JOB x26
    lsl     x26, x26, #5                    // 1 tile = 32 rows per job
    cmp     x26, x24
    b.hs    9f
    sub     x9, x24, x26
    cmp     x9, #32
    mov     x10, #32
    csel    x9, x9, x10, lo                 // nrows in this tile (1..32)
    str     x9, [sp, #16]
    mov     x28, #0                         // token group
6:  madd    x0, x26, x23, x20               // tile ptr (x26 is multiple of 32!)
    ldr     x1, [x19, #E_PACK]
    mov     w9, #PACK_BLOCK
    mul     x9, x9, x21
    madd    x1, x9, x28, x1
    mov     x2, x21
    ldr     x4, [sp]
    lsl     x4, x4, #2                      // stride_bytes
    lsl     x9, x28, #3
    madd    x3, x9, x4, x25
    add     x3, x3, x26, lsl #2
    ldr     x5, [sp, #16]                   // nrows
    bl      \mm_fn
    add     x28, x28, #1
    ldr     x9, [sp, #8]
    cmp     x28, x9
    b.lo    6b
    b       5b
10: adr     x0, \rows_fn
    mov     x1, x20
    mov     x4, x2
    mov     x2, x21
    mov     x5, x23
    mov     x6, #32                         // E-core helper step: 1 exact 32-row tile!
    mov     x7, #0
    mov     x8, #64                         // P-core step: 2 exact 32-row tiles!
    ldr     x24, [sp, #(96 + 56)]
    bl      share_rows
9:  add     sp, sp, #96
    ldp     x19, x20, [sp, #16]
    ldr     x21, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    END_STAGE
    ret
.endm
STAGE_MATMUL_BARE _stage_matmul_b8,  34, rows_b8,  _k_b8_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b4,  18, rows_b4,  _k_b4_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b4a, 20, rows_b4a, _k_b4a_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b2,  12, rows_b2,  _k_b2_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b3,  14, rows_b3,  _k_b3_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b4i, 18, rows_b4i, _k_b4i_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b4m, 18, rows_b4m, _k_b4m_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b5,  24, rows_b5,  _k_b5_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b6,  26, rows_b6,  _k_b6_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b16, 64, rows_b16, _k_b16_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_b12, 50, rows_b12, _k_b12_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_bp4, 18, rows_bp4, _k_bp4_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_vq2, 10, rows_vq2, _k_vq2_mm_32x8
STAGE_MATMUL_BARE _stage_matmul_vq3, 14, rows_vq3, _k_vq3_mm_32x8

// Stage: .bare v3 32x128 superblock tiles (B4S, B4AS, VQ2S, VQ3S): row_bytes_128 = 66, 68, 34, 50
.macro STAGE_MATMUL_BARE_128 name, row_bytes_128, rows_fn, mm_fn, rotated=0
.p2align 4
.globl \name
\name:
    PROLOGUE
    sub     sp, sp, #96
    str     x4, [sp]
    mov     x20, x0                         // w base
    lsr     x21, x1, #5                     // nb32 = cols / 32
    lsr     x9, x1, #7                      // nb128 = cols / 128
    mov     w10, #\row_bytes_128
    mul     x23, x9, x10                    // exact avg bytes per row (32 * x23 == nb128 * BLOCK)
    mov     x24, x2                         // rows
    mov     x25, x3                         // dst
    cmp     x5, #1
    b.ls    10f
    IS_HELPER
    b.hs    9f
    add     x5, x5, #7
    lsr     x5, x5, #3
    str     x5, [sp, #8]
5:  NEXT_JOB x26
    lsl     x26, x26, #5
    cmp     x26, x24
    b.hs    9f
    sub     x9, x24, x26
    cmp     x9, #32
    mov     x10, #32
    csel    x9, x9, x10, lo
    str     x9, [sp, #16]
    mov     x28, #0
6:  madd    x0, x26, x23, x20
    ldr     x1, [x19, #E_PACK]
.if \rotated
    mov     w9, #(MAX_BATCH / 8 * PACK_BLOCK)
    mov     w10, #(8 * ROTATED_BLOCK)
    madd    x9, x28, x10, x9
    madd    x1, x9, x21, x1
.else
    mov     w9, #PACK_BLOCK
    mul     x9, x9, x21
    madd    x1, x9, x28, x1
.endif
    mov     x2, x21
    ldr     x4, [sp]
    lsl     x4, x4, #2
    lsl     x9, x28, #3
    madd    x3, x9, x4, x25
    add     x3, x3, x26, lsl #2
    ldr     x5, [sp, #16]
    bl      \mm_fn
    add     x28, x28, #1
    ldr     x9, [sp, #8]
    cmp     x28, x9
    b.lo    6b
    b       5b
10: adr     x0, \rows_fn
    mov     x1, x20
    mov     x4, x2
    mov     x2, x21
    mov     x5, x23
    mov     x6, #32
    mov     x7, #0
    mov     x8, #64
    ldr     x24, [sp, #(96 + 56)]
    bl      share_rows
9:  add     sp, sp, #96
    ldp     x19, x20, [sp, #16]
    ldr     x21, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    END_STAGE
    ret
.endm
STAGE_MATMUL_BARE_128 _stage_matmul_b4s,  66, rows_b4s,  _k_b4s_mm_32x8
STAGE_MATMUL_BARE_128 _stage_matmul_b4as, 68, rows_b4as, _k_b4as_mm_32x8
STAGE_MATMUL_BARE_128 _stage_matmul_vq2s, 34, rows_vq2s, _k_vq2s_mm_32x8, 1
STAGE_MATMUL_BARE_128 _stage_matmul_vq3s, 50, rows_vq3s, _k_vq3s_mm_32x8, 1

// Single-token (n==1) native sdot + P+E core share_rows for the formats without a product of several tokens
.macro STAGE_MATMUL_DOT1 name, shift, blk_bytes, rows_fn
.p2align 4
.globl \name
\name:
    PROLOGUE
    mov     x20, x0
    lsr     x21, x1, #\shift
    mov     w9, #\blk_bytes
    mul     x23, x21, x9                    // bytes per row
    adr     x0, \rows_fn
    mov     x1, x20
    mov     x4, x2
    mov     x2, x21
    mov     x5, x23
    mov     x6, #16
    mov     x7, #0
    mov     x8, #64
    ldr     x24, [sp, #56]
    bl      share_rows
    ldp     x19, x20, [sp, #16]
    ldr     x21, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    END_STAGE
    ret
.endm
STAGE_MATMUL_DOT1 _stage_matmul_q6_k_1,   8, 210, rows_q6_k
STAGE_MATMUL_DOT1 _stage_matmul_q2_k_1,   8,  84, rows_q2_k
STAGE_MATMUL_DOT1 _stage_matmul_q3_k_1,   8, 110, rows_q3_k
STAGE_MATMUL_DOT1 _stage_matmul_q5_0_1,   5,  22, rows_q5_0
STAGE_MATMUL_DOT1 _stage_matmul_q5_1_1,   5,  24, rows_q5_1
STAGE_MATMUL_DOT1 _stage_matmul_bf16_exact_1, 0, 2, rows_bf16_exact
STAGE_MATMUL_DOT1 _stage_matmul_iq4_nl_1, 5,  18, rows_iq4_nl
STAGE_MATMUL_DOT1 _stage_matmul_iq4_xs_1, 8, 136, rows_iq4_xs
STAGE_MATMUL_DOT1 _stage_matmul_iq3_xxs_1, 8, 98, rows_iq3_xxs
STAGE_MATMUL_DOT1 _stage_matmul_iq3_s_1,  8, 110, rows_iq3_s
STAGE_MATMUL_DOT1 _stage_matmul_iq2_xxs_1, 8, 66, rows_iq2_xxs
STAGE_MATMUL_DOT1 _stage_matmul_iq2_xs_1, 8,  74, rows_iq2_xs
STAGE_MATMUL_DOT1 _stage_matmul_iq2_s_1,  8,  82, rows_iq2_s
STAGE_MATMUL_DOT1 _stage_matmul_mxfp4_1,  5,  17, rows_mxfp4
STAGE_MATMUL_DOT1 _stage_matmul_bf16_1,   0,   2, rows_bf16    // Gemma 4's projection of the embedding, see model_pass

// Stage: dst = W * xact for ANY native GGML quantization type (zero-copy from mmap, exact FP32 dot!).
// x0 W, x1 cols, x2 rows, x3 dst, x4 dst_stride (floats), x5 n_tok, x6 ggml_type
.p2align 4
.globl _stage_matmul_any
_stage_matmul_any:
    PROLOGUE
    sub     sp, sp, #64
    cmp     x5, #1
    b.ne    0f
    tst     x2, #3                          // helpers copy their results by 4
    b.eq    10f
0:  IS_HELPER
    b.hs    9f
    mov     x20, x0                         // W
    mov     x21, x1                         // cols
    mov     x24, x2                         // rows
    mov     x25, x3                         // dst
    lsl     x4, x4, #2                      // dst_stride_bytes
    stp     x4, x5, [sp]                    // [sp]=dst_stride_bytes, [sp+8]=n_tok
    str     x6, [sp, #16]                   // [sp+16]=ggml_type
    mov     x0, x6
    bl      _bare_type_row_bytes
    str     x0, [sp, #24]                   // [sp+24]=row_bytes
    ldr     x9, [x19, #E_ARCH]
    ldr     x9, [x9, #424]                  // M_XACT
    ldr     x10, [x19, #E_WIDTH]
    lsl     x10, x10, #2                    // x_stride_bytes
    stp     x9, x10, [sp, #32]              // [sp+32]=xact, [sp+40]=x_stride_bytes
1:  NEXT_JOB x26
    lsl     x26, x26, #4                    // 16 rows per job
    cmp     x26, x24
    b.hs    9f
    add     x27, x26, #16
    cmp     x27, x24
    csel    x27, x27, x24, lo
2:  ldr     x9, [sp, #24]                   // row_bytes
    madd    x1, x26, x9, x20                // W + r * rb
    ldr     x0, [sp, #16]                   // type
    cmp     x0, #TYPE_F32
    b.eq    3f
    mov     x2, x21                         // cols
    ldr     x3, [sp, #(64 + 56)]            // caller's thread-local x24 scratch!
    bl      _bare_dequant_row
    ldr     x0, [sp, #(64 + 56)]
    b       4f
3:  mov     x0, x1                          // F32: zero copy even into L1!
4:  ldp     x1, x2, [sp, #32]               // xact, x_stride_bytes
    mov     x3, x21                         // cols
    ldp     x6, x4, [sp]                    // dst_stride_bytes, n_tok
    add     x5, x25, x26, lsl #2            // dst + r * 4
    bl      _k_f32_dot_1xN
    add     x26, x26, #1
    cmp     x26, x27
    b.lo    2b
    b       1b
10: mov     x20, x0                         // one token: the efficiency cores help
    mov     x21, x1
    mov     x24, x2
    mov     x25, x3
    mov     x26, x6
    mov     x0, x6
    bl      _bare_type_row_bytes
    mov     x5, x0
    adr     x0, rows_any
    mov     x1, x20
    orr     x2, x21, x26, lsl #32
    mov     x3, x25
    mov     x4, x24
    mov     x6, #16
    mov     x7, #0
    mov     x8, #64
    ldr     x24, [sp, #(64 + 56)]
    bl      share_rows
9:  add     sp, sp, #64
    ldp     x19, x20, [sp, #16]
    ldr     x21, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    END_STAGE
    ret

// ---------------------------------------------------------------- end of the pass

// Logits of the last token, what = x28 (WANT_*): x += y, norm, output matrix. A pass jumps here with the
// frame of PROLOGUE, which this code closes.
.p2align 4
.globl _stage_logits
_stage_logits:
    cbz     x28, 15f
    NEXT_JOB x25
    cbnz    x25, 14f
    sub     x25, x23, #1
    ROW     x26, E_X, E_N_EMBD, x25
    mov     x0, x26
    ROW     x1, E_Y, E_N_EMBD, x25
    ldr     x2, [x19, #E_N_EMBD]
    bl      _k_add
    mov     x0, x24
    mov     x1, x26
    ldr     x2, [x19, #E_OUT_NORM]
    ldr     x3, [x19, #E_N_EMBD]
    bl      _k_rmsnorm
    mov     x1, x24
    ldr     x2, [x19, #E_N_EMBD]
    lsr     x2, x2, #5
    bl      _stage_quant_single
    cmp     x28, #WANT_TOP
    b.ne    14f
    mov     x0, x24
    ldr     x1, [x19, #E_N_EMBD]
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x2, x9, lsl #1
    bl      _k_quant_flat
    str     s0, [x19, #E_BIAS]
    fmov    s0, s1
    mov     x0, x19
    mov     x1, x24
    bl      _screen_prepare
14: END_STAGE
    BARRIER
    cmp     x28, #WANT_TOP
    b.eq    screen
    ldr     x0, [x19, #E_OUTPUT]
    ldr     x1, [x19, #E_N_EMBD]
    ldr     x2, [x19, #E_N_VOCAB]
    ldr     x3, [x19, #E_LOGITS]
    mov     x4, #0
    mov     x5, #1
    bl      _stage_matmul
    BARRIER
15: EPILOGUE

// Exact logits for the likely tokens only, -inf elsewhere. The W2 screen scores the whole
// vocabulary reading 4 times fewer bytes than the Q8_0 matrix, then every group of 4 rows that
// holds one of the SHORTLIST best scores is computed again from the exact output weights.
.globl _stage_screen
_stage_screen:
screen:
    ldr     x20, [x19, #E_N_VOCAB]
    ldr     x21, [x19, #E_LOGITS]
    adr     x0, rows_w2
    ldr     x1, [x19, #E_SCREEN]
    ldr     x2, [x19, #E_N_EMBD]
    lsr     x5, x2, #2
    add     x5, x5, #4                      // a byte for 4 weights, a scale
    lsr     x2, x2, #5
    mov     x3, x21
    mov     x4, x20
    mov     x6, #64
    ldr     x7, [x19, #E_BLOCKMAX]
    mov     x8, #256
    bl      share_rows
    IS_HELPER
    b.hs    65f                             // the rest is short
    str     xzr, [x19, #E_AHEAD]            // and reads single rows
    END_STAGE
    BARRIER
    b       _stage_shortlist

// 4-bit W4 output screen (Gemma 4): P+E cores via share_rows + non-temporal ldnp, then _stage_shortlist
.globl _stage_screen_w4
_stage_screen_w4:
    ldr     x20, [x19, #E_N_VOCAB]
    ldr     x21, [x19, #E_LOGITS]
    adr     x0, rows_w4_screen
    ldr     x1, [x19, #E_SCREEN]
    ldr     x2, [x19, #E_N_EMBD]
    lsr     x2, x2, #5                      // nb
    mov     w9, #(W4_BLOCK / 8)             // 18 bytes per row per block
    mul     x5, x2, x9
    mov     x3, x21
    mov     x4, x20
    mov     x6, #64
    ldr     x7, [x19, #E_BLOCKMAX]
    mov     x8, #256
    bl      share_rows
    IS_HELPER
    b.hs    65f
    str     xzr, [x19, #E_AHEAD]
    END_STAGE
    BARRIER

    // The k-th largest block maximum is reached by at least k scores.
.globl _stage_shortlist
_stage_shortlist:
    NEXT_JOB x25
    cbnz    x25, 4f
    ldr     x0, [x19, #E_BLOCKMAX]
    add     x1, x20, #63
    lsr     x1, x1, #6
    ldr     x9, [x19, #E_FIX]
    ldrsw   x2, [x9, #FIX_RANK]
    bl      _k_threshold
    ldr     x9, [x19, #E_FIX]
    ldr     s1, [x9, #FIX_MARGIN]           // lower by what the screen may be wrong
    fsub    s0, s0, s1
    str     s0, [x19, #E_THRESH]
4:  END_STAGE
    BARRIER

    ldr     x23, [x19, #E_N_EMBD]
    lsr     x23, x23, #5                    // blocks per row
5:  NEXT_JOB x25                            // 512 rows per job
    lsl     x25, x25, #9
    cmp     x25, x20
    b.hs    6f
    add     x26, x25, #512
    cmp     x26, x20
    csel    x26, x26, x20, lo
    bl      rescore
    b       5b
6:  BARRIER
65: EPILOGUE

// Rows x25 to x26 (multiples of 64): exact logits where the screen reaches the threshold, else -inf.
// x19 engine, x21 logits, x23 blocks per row. Changes x25, x27, x28.
.p2align 4
rescore:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
1:  add     x27, x21, x25, lsl #2
    ldr     s1, [x19, #E_THRESH]
    movz    w9, #0xff80, lsl #16            // -inf
    dup     v2.4s, w9
    lsr     x10, x25, #6
    ldr     x11, [x19, #E_BLOCKMAX]
    ldr     s0, [x11, x10, lsl #2]
    fcmp    s0, s1
    b.ge    3f
    mov     w10, #8                         // nothing in these 64 rows
2:  stp     q2, q2, [x27], #32
    subs    w10, w10, #1
    b.ne    2b
    add     x25, x25, #64
    b       7f
3:  mov     w28, #16                        // 16 groups of 4 rows
4:  cmp     x25, x26
    b.hs    45f
    ldr     q0, [x27]
    fmaxv   s0, v0.4s
    ldr     s1, [x19, #E_THRESH]
    fcmp    s0, s1
    b.ge    5f
45: movz    w9, #0xff80, lsl #16
    dup     v2.4s, w9
    str     q2, [x27]
    b       6f
5:  ldr     x9, [x19, #E_ROWS4]
    cbz     x9, 55f
    mov     x0, x19
    mov     x1, x25
    mov     x2, x27
    blr     x9
    b       6f
55: ldr     x0, [x19, #E_OUTPUT]
    mov     w1, #34
    mul     x1, x1, x23
    madd    x0, x1, x25, x0
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x3, x2, x9
    add     x6, x3, x9, lsl #1
    mov     x4, x23
    mov     x5, x27
    bl      _k_dot_4x1
6:  add     x27, x27, #16
    add     x25, x25, #4
    subs    w28, w28, #1
    b.ne    4b
7:  cmp     x25, x26
    b.lo    1b
    ldp     x29, x30, [sp], #16
    ret

// The two long parts of bare_finish, for dispatch_apply_f: x0 = engine, x1 = index of the job.
#define FINISH_FIX    11                    // log2 of the rows per job: an efficiency core must not hold up the end for long
#define FINISH_EXACT  9
.macro FINISH_ROWS shift                    // x19 engine, x21 logits, rows x25 to x26
    mov     x19, x0
    lsl     x25, x1, #\shift
    ldr     x21, [x19, #E_LOGITS]
    ldr     x9, [x19, #E_N_VOCAB]
    add     x26, x25, #(1 << \shift)
    cmp     x26, x9
    csel    x26, x26, x9, lo
.endm
.macro FINISH_APPLY shift, job
    ldr     x0, [x19, #E_N_VOCAB]
    add     x0, x0, #(1 << \shift)
    sub     x0, x0, #1
    lsr     x0, x0, #\shift
    mov     x1, #0
    mov     x2, x19
    adr     x3, \job
    bl      _dispatch_apply_f
.endm
.p2align 4
finish_fix:                                 // puts back what the screen lost, then the best score of every 64 rows
    PROLOGUE
    FINISH_ROWS FINISH_FIX
    ldr     x27, [x19, #E_BLOCKMAX]
1:  add     x0, x21, x25, lsl #2
    ldr     x2, [x19, #E_FIX]
    ldr     x1, [x2, #FIX_COLS]
    cbz     x1, 2f                          // WANT_DIRECT: nothing was lost
    add     x1, x1, x25, lsl #5             // 16 columns of 16-bit floats per row
    ldr     s0, [x2, #FIX_SCALE]
    add     x2, x2, #FIX_Y
    bl      _k_screen_fix
2:  add     x0, x21, x25, lsl #2
    bl      _k_max64
    lsr     x9, x25, #6
    str     s0, [x27, x9, lsl #2]
    add     x25, x25, #64
    cmp     x25, x26
    b.lo    1b
    EPILOGUE
.p2align 4
finish_exact:
    PROLOGUE
    FINISH_ROWS FINISH_EXACT
    ldr     x23, [x19, #E_N_EMBD]
    lsr     x23, x23, #5
    bl      rescore
    EPILOGUE

// void bare_finish(engine *e, const float *x, int64_t want): end of a GPU pass.
// x is the last token's final hidden state; for WANT_TOP the GPU left the screen's scores in logits, for WANT_DIRECT
// those of the output matrix, whose number of rows is then a multiple of 64.
.globl _bare_finish
.p2align 4
_bare_finish:
    PROLOGUE
    mov     x19, x0
    mov     x24, x2
    ldr     x23, [x19, #E_N_EMBD]
    ldr     x21, [x19, #E_LOGITS]
    ldr     x26, [x19, #E_N_VOCAB]
    ldr     x0, [x19, #E_SCRATCH]
    ldr     x2, [x19, #E_OUT_NORM]
    mov     x3, x23
    ldr     x9, [x19, #E_ARCH]
    cbz     x9, 10f
    ldr     s0, [x9, #296]                  // M_RMS_EPS
    bl      _k_rmsnorm_eps
    b       11f
10: bl      _k_rmsnorm
11: fmov    s1, #1.0                        // the screen scores the state before its normalization, by s0
    fdiv    s0, s1, s0
    cmp     x24, #WANT_DIRECT
    fcsel   s0, s1, s0, eq
    ldr     x9, [x19, #E_FIX]
    str     s0, [x9, #FIX_SCALE]
    ldr     x1, [x19, #E_SCRATCH]
    lsr     x23, x23, #5
    mov     x2, x23
    bl      _stage_quant_single
    movz    w9, #0xff80, lsl #16            // -inf: every row is computed
    cmp     x24, #WANT_TOP
    ccmp    x24, #WANT_DIRECT, #4, ne
    b.ne    2f
    ldr     x9, [x19, #E_FIX]
    ldr     s0, [x9, #FIX_SCALE]
    mov     x0, x19
    ldr     x1, [x19, #E_SCRATCH]
    bl      _screen_prepare
    FINISH_APPLY FINISH_FIX, finish_fix
    ldr     x0, [x19, #E_BLOCKMAX]
    ldr     x1, [x19, #E_N_VOCAB]
    add     x1, x1, #63
    lsr     x1, x1, #6
    ldr     x9, [x19, #E_FIX]
    ldrsw   x2, [x9, #FIX_RANK]
    bl      _k_threshold
    ldr     x9, [x19, #E_FIX]
    ldr     s1, [x9, #FIX_MARGIN]           // lower by what the screen may be wrong
    fsub    s0, s0, s1
    fmov    w9, s0
2:  str     w9, [x19, #E_THRESH]
    FINISH_APPLY FINISH_EXACT, finish_exact
    EPILOGUE
