// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// What the forward passes share: see engine.S for the registers and the stages.
#pragma once
#include "asm.h"

#define H_GEN   0                           // scratch of a helper: the generation it is in,
#define H_PASS  8                           // its pass,
#define H_SEQ   16                          // number of its last job,
#define H_JOB   128                         // the job,
#define H_OUT   256                         // and its results
#define H_MAX   512
#define H_ROW   1024                        // room for a row of floats, in the scratch of any thread
#define J_ID    0                           // a job: its number, 0 when nobody holds it,
#define J_RUN   8                           // what computes it (x0 job, x1 results, x2 their maximum),
#define J_BLOCKS 16                         // blocks per row,
#define J_STEP  24                          // rows per job of a helper,
#define J_W     32                          // first row, where the results go, number of rows, where the maximum goes
#define J_OUT   40
#define J_ROWS  48
#define J_MAX   56
#define J_FEW   64                          // of a few tokens: the first << 8 | how many, bytes between their results,
#define J_APART 72
#define J_EACH  80                          // what computes the job for one of them,
#define J_SOME  88                          // rows for one token before the next one has them, bytes per row
#define J_RB    96
#define J_SIZE  112
#define EXPERT_ROW_INDEX 1                 // moe.S advances a row number and reads a mutable routing plan

// Published in the padding of each row counter before helpers may join.
#define C_GEN   8
#define C_RUN   16                         // operation and row count
#define C_BASE  32                         // input and output

.macro NEXT_JOB dst
    mov     x9, #1
    ldadd   x9, \dst, [x22]
    and     \dst, \dst, #0xffffffff         // above: the pass
.endm
// lo for the threads of the performance cores, hs for helpers. x10 = E_CLOSED; uses x9
.macro IS_HELPER
    ldr     x9, [x19, #E_COUNTERS]
    ldr     x10, [x19, #E_CLOSED]
    add     x9, x9, x10
    cmp     x22, x9
.endm
.macro END_STAGE
    add     x22, x22, #COUNTER_SIZE
.endm
.macro BARRIER
    bl      _stage_barrier
.endm
// dst = base field + index * stride, stride in floats held in field
.macro ROW dst, base, stride, index
    ldr     \dst, [x19, #\base]
    ldr     x9, [x19, #\stride]
    mul     x9, x9, \index
    add     \dst, \dst, x9, lsl #2
.endm

.macro MATMUL weight, cols, rows, dst, stride
    ldr     x0, [x20, #\weight]
    ldr     x1, [x19, #\cols]
    ldr     x2, [x19, #\rows]
    ldr     x3, [x19, #\dst]
    ldr     x4, [x19, #\stride]
    ldr     x5, [sp, #8]
    bl      _stage_matmul
.endm

// dst = cache field + ((layer * n_kv + head) * ctx + position) * 256 bytes
.macro CACHE_ROW dst, field, head, position
    ldr     \dst, [x19, #\field]
    ldr     x9, [x19, #E_N_KV]
    madd    x9, x21, x9, \head
    ldr     x10, [x19, #E_N_CTX]
    madd    x9, x9, x10, \position
    add     \dst, \dst, x9, lsl #8
.endm
