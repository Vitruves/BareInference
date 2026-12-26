// What the forward passes share: see engine.S for the registers and the stages.
#pragma once
#include "asm.h"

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
