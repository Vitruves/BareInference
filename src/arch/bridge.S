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

// int64_t *arch_matmul(e, stage, scratch, n, w, cols, rows, dst, stride, type): stride and type on the stack
FUNC arch_matmul
    ENTER
    ldp     x9, x10, [x29, #96]             // stride, type
    sub     sp, sp, #16
    strb    w10, [sp]
    sub     x20, sp, #ML_TYPES              // u_matmul reads the type at x20 + ML_TYPES + x5
    mov     x0, x4
    mov     x1, x5
    mov     x2, x6
    mov     x3, x7
    mov     x4, x9
    mov     x5, #0
    mov     x6, x23
    bl      _u_matmul
    add     sp, sp, #16
    LEAVE

// void arch_quant(e, stage, scratch, n, src, blocks, token)
FUNC arch_quant
    ENTER
    mov     x0, x6
    mov     x1, x4
    mov     x2, x5
    bl      _stage_quant
    LEAVE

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
    ENTER
    mov     x28, x4
    ldr     x27, [x19, #E_ARCH]
    b       _pass_output                    // returns for us
