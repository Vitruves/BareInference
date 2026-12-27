// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Assembly <-> Metal bridge: objc_msgSend straight from assembly, no Objective-C.
//
// The GPU works on the memory the NEON code uses (KV cache, rope table, 2-bit screen, logits), so a
// pass can run on either side and the next one on the other. A dispatch costs three messages:
// pipeline, one block of raw GPU addresses and integers, thread counts.
#include "metal.h"

.globl _metal_state
.zerofill __DATA,__bss,_metal_state,G_SIZE,4

.section __TEXT,__const
sel_names:                                  // order of S_*
        .asciz "newCommandQueue"
        .asciz "newLibraryWithData:error:"
        .asciz "newFunctionWithName:"
        .asciz "newComputePipelineStateWithFunction:error:"
        .asciz "stringWithUTF8String:"
        .asciz "newBufferWithLength:options:"
        .asciz "newBufferWithBytesNoCopy:length:options:deallocator:"
        .asciz "contents"
        .asciz "gpuAddress"
        .asciz "commandBufferWithUnretainedReferences"
        .asciz "computeCommandEncoderWithDispatchType:"
        .asciz "useResources:count:usage:"
        .asciz "setComputePipelineState:"
        .asciz "setBytes:length:atIndex:"
        .asciz "setThreadgroupMemoryLength:atIndex:"
        .asciz "dispatchThreadgroups:threadsPerThreadgroup:"
        .asciz "memoryBarrierWithScope:"
        .asciz "endEncoding"
        .asciz "commit"
        .asciz "waitUntilCompleted"
        .asciz "status"
        .asciz "newSharedEvent"
        .asciz "encodeSignalEvent:value:"
        .asciz "encodeWaitForEvent:value:"
        .asciz "signaledValue"
        .asciz "setSignaledValue:"
nsstring: .asciz "NSString"
.p2align 4
family_names:                               // order of P_*, 16 bytes each
    .asciz  "mv_%d"
    .p2align 4
    .asciz  "mm_%d"
    .p2align 4
    .asciz  "mm16_%d"
    .p2align 4
    .asciz  "few_%d"
    .p2align 4
    .asciz  "attend_%d"
    .p2align 4
    .asciz  "attend_cap_%d"
    .p2align 4
    .asciz  "prompt_%d"
    .p2align 4
    .asciz  "attend_join"
    .p2align 4
    .asciz  "residual_%d"
    .p2align 4
    .asciz  "silu_%d"
    .p2align 4
    .asciz  "gelu_%d"
    .p2align 4
    .asciz  "project1_%d"
    .p2align 4
    .asciz  "project2_%d"
    .p2align 4
    .asciz  "project4_%d"
    .p2align 4
    .asciz  "screen_%d"
    .p2align 4
    .asciz  "screens_%d"
    .p2align 4
    .asciz  "close"
    .p2align 4
    .asciz  "add_bias"
    .p2align 4
    .asciz  "gate"
    .p2align 4
    .asciz  "split"
    .p2align 4
    .asciz  "zero"
    .p2align 4
    .asciz  "gate_ple"
    .p2align 4
    .asciz  "ple"
    .p2align 4
    .asciz  "ple_one"
    .p2align 4
    .asciz  "convolve"
    .p2align 4
    .asciz  "convolve_keep"
    .p2align 4
    .asciz  "delta_gates"
    .p2align 4
    .asciz  "delta"
    .p2align 4
    .asciz  "delta_out"
    .p2align 4
    .asciz  "mvn_%d"
    .p2align 4
    .asciz  "mm64_%d"
    .p2align 4
.zerofill __DATA,__bss,pipelines,(P_FAMILIES * 64 * 8),4
.text
// ---------------------------------------------------------------- weights for the GPU

// k_g8_pack(q8, rb, nb, out): 32 Q8_0 rows -> per block, 32 fp16 scales then 8 x 32 x 4 codes
.globl _k_g8_pack
.p2align 4
_k_g8_pack:
    mov     w8, #128
1:  mov     x4, x0
    mov     x5, x3
    add     x6, x3, #64
    mov     w7, #32
2:  ldr     h0, [x4]
    str     h0, [x5], #2
    ldur    q1, [x4, #2]
    ldur    q2, [x4, #18]
    mov     x9, x6
    st1     {v1.s}[0], [x9], x8
    st1     {v1.s}[1], [x9], x8
    st1     {v1.s}[2], [x9], x8
    st1     {v1.s}[3], [x9], x8
    st1     {v2.s}[0], [x9], x8
    st1     {v2.s}[1], [x9], x8
    st1     {v2.s}[2], [x9], x8
    st1     {v2.s}[3], [x9], x8
    add     x6, x6, #4
    add     x4, x4, x1
    subs    w7, w7, #1
    b.ne    2b
    add     x0, x0, #34
    add     x3, x3, #1088
    subs    x2, x2, #1
    b.ne    1b
    ret

// dispatch_apply_f worker: x0 = {q8, blocks per row, out}, x1 = group of 32 rows
.p2align 4
g8_job:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    ldp     x9, x19, [x0]                   // blocks per row
    ldr     x10, [x0, #16]
    ldr     x5, [x0, #32]
    mov     w2, #34
    mul     x20, x2, x19                    // bytes per source row
    lsl     x3, x1, #5
    madd    x10, x3, x20, x10               // G8 has the same size as Q8_0
    str     x10, [sp, #32]
    mov     x0, x9
    mov     x1, x20
    mov     x2, x19
    mov     x4, #32
    bl      _bare_rows
    ldr     x3, [sp, #32]
    str     x1, [sp, #32]
    mov     x1, x20
    mov     x2, x19
    bl      _k_g8_pack
    ldr     x0, [sp, #32]
    bl      _free
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// x0 = q8, x1 = columns, x2 = rows, engine x22. Packs at the arena cursor x26, returns the gpu address.
.p2align 4
.globl _metal_g8
_metal_g8:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    lsr     x1, x1, #5
    stp     x0, x1, [sp, #16]
    str     x26, [sp, #32]
    ldr     x9, [x22, #E_LAYERS]            // is the file itself in R4?
    ldr     x10, [x22, #E_LAYERS_R4]
    cmp     x9, x10
    cset    x9, eq
    str     x9, [sp, #48]
    mov     w9, #34
    mul     x9, x9, x1
    mul     x9, x9, x2
    ldp     x10, x11, [x19, #G_ARENA]
    sub     x12, x26, x10
    add     x12, x12, x11
    str     x12, [sp, #40]
    add     x26, x26, x9
    add     x26, x26, #255
    and     x26, x26, #~255
    lsr     x0, x2, #5
    mov     x1, #0                          // DISPATCH_APPLY_AUTO
    add     x2, sp, #16
    adrp    x3, g8_job@PAGE
    add     x3, x3, g8_job@PAGEOFF
    bl      _dispatch_apply_f
    ldr     x0, [sp, #40]
    ldp     x29, x30, [sp], #64
    ret

// x0 = floats, x1 = count. Copies them at the arena cursor, returns the gpu address.
.p2align 4
.globl _metal_arena
_metal_arena:
    ldp     x10, x11, [x19, #G_ARENA]
    sub     x12, x26, x10
    add     x12, x12, x11
1:  ldp     q0, q1, [x0], #32
    stp     q0, q1, [x26], #32
    subs    x1, x1, #8
    b.ne    1b
    add     x26, x26, #255
    and     x26, x26, #~255
    mov     x0, x12
    ret

// x0 = page-aligned memory, x1 = bytes, x2 = index in G_BUFS. Returns the gpu address, 0 on failure.
.p2align 4
.globl _metal_wrap
_metal_wrap:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x2, [sp, #16]
    mov     x2, x0
    mov     w9, #0x3fff
    add     x3, x1, x9
    bic     x3, x3, x9
    mov     x4, #0x100                      // shared, no hazard tracking
    mov     x5, #0
    ldr     x0, [x19, #G_DEVICE]
    MSG     S_WRAP
    b       2f
// x0 = bytes, x2 = index in G_BUFS
.globl _metal_new_buffer
_metal_new_buffer:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x2, [sp, #16]
    mov     x2, x0
    mov     x3, #0x100
    ldr     x0, [x19, #G_DEVICE]
    MSG     S_BUFFER
2:  ldr     x9, [sp, #16]
    add     x10, x19, #G_BUFS
    str     x0, [x10, x9, lsl #3]
    MSG     S_ADDRESS                       // messaging nil returns 0
    ldp     x29, x30, [sp], #32
    ret

// Device, queue and library. x0, x1 = metallib and its end, x19 = _metal_state. Returns 0 on failure.
.p2align 4
.globl _metal_open
_metal_open:
    PROLOGUE
    mov     x24, x0
    mov     x25, x1
    bl      _MTLCreateSystemDefaultDevice
    str     x0, [x19, #G_DEVICE]
    cbz     x0, 90f

    ADDR    x20, sel_names
    mov     x21, #0
1:  mov     x0, x20
    bl      _sel_registerName
    add     x9, x19, #G_SELS
    str     x0, [x9, x21, lsl #3]
    mov     x0, x20
    bl      _strlen
    add     x20, x20, x0
    add     x20, x20, #1
    add     x21, x21, #1
    cmp     x21, #N_SELS
    b.lo    1b

    ldr     x0, [x19, #G_DEVICE]
    MSG     S_QUEUE
    str     x0, [x19, #G_QUEUE]
    cbz     x0, 90f
    mov     x0, x24
    sub     x1, x25, x24
    mov     x2, #0
    mov     x3, #0
    bl      _dispatch_data_create
    mov     x2, x0
    add     x3, x19, #G_ERROR
    ldr     x0, [x19, #G_DEVICE]
    MSG     S_LIBRARY
    cbz     x0, 90f
    str     x0, [x19, #G_LIBRARY]
    ldr     x0, [x19, #G_DEVICE]
    MSG     S_SHARED_EVENT
    str     x0, [x19, #G_EVENT]
    mov     x0, #1
90: EPILOGUE                                // x0 = 0 when a step returned nil

// ---------------------------------------------------------------- encoding

// Encodes one dispatch with the arguments in G_ARGS. x0 pipeline, x1, x2 threadgroups, x3 threads each
.p2align 4
.globl _metal_dispatch
_metal_dispatch:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x9, #1
    stp     x1, x2, [x19, #G_SIZES]
    stp     x9, x3, [x19, #(G_SIZES + 16)]
    stp     x9, x9, [x19, #(G_SIZES + 32)]
    ADDR    x9, pipelines
    add     x9, x9, x0, lsl #3
    ldar    x2, [x9]
    cbz     x2, 2f
1:  mov     x0, x20
    MSG     S_SETPIPE
    mov     x0, x20
    add     x2, x19, #G_ARGS
    mov     x3, #ARGS_SIZE
    mov     x4, #0
    MSG     S_SETBYTES
    mov     x0, x20
    add     x2, x19, #G_SIZES               // structs over 16 bytes are passed by address
    add     x3, x19, #(G_SIZES + 24)
    MSG     S_DISPATCH
    ldp     x29, x30, [sp], #16
    ret
2:  bl      make_pipeline
    b       1b

FUNC metal_prepare
    ADDR    x9, pipelines
    add     x9, x9, x0, lsl #3
    ldar    x9, [x9]
    cbnz    x9, 1f
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    ADDR    x19, _metal_state
    str     x0, [sp, #24]
    bl      _objc_autoreleasePoolPush
    ldr     x9, [sp, #24]
    str     x0, [sp, #24]
    mov     x0, x9
    bl      make_pipeline
    ldr     x0, [sp, #24]
    bl      _objc_autoreleasePoolPop
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
1:  ret

// The pipeline of kernel x0 (P_*), made when it is first used or in parallel by make_kernels.
// Thread-safe: uses stack-local NSError* and release store to pipelines[x21]. Returns pipeline in x2.
.p2align 4
make_pipeline:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x21, x22, [sp, #16]
    mov     x21, x0
    sub     sp, sp, #16
    and     x9, x0, #63
    str     x9, [sp]                        // variadic
    add     x0, x29, #32
    mov     x1, #48
    ADDR    x2, family_names
    lsr     x9, x21, #6
    add     x2, x2, x9, lsl #4
    bl      _snprintf
    add     sp, sp, #16
    ADDR    x0, nsstring
    bl      _objc_getClass
    add     x2, x29, #32
    MSG     S_STRING
    mov     x2, x0
    ldr     x0, [x19, #G_LIBRARY]
    MSG     S_FUNCTION
    mov     x22, x0
    add     x1, x29, #32
    cmp     x0, #0
    FAIL_IF eq, "the GPU kernel %s does not exist"
    mov     x1, x0
    ldr     x0, [x19, #G_DEVICE]
    bl      _metal_pipeline
    add     x1, x29, #32
    cmp     x0, #0
    FAIL_IF eq, "Metal cannot make the GPU kernel %s"
    ADDR    x9, pipelines
    add     x9, x9, x21, lsl #3
    stlr    x0, [x9]
    mov     x21, x0
    mov     x0, x22
    bl      _objc_release
    mov     x2, x21
    ldp     x21, x22, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

.p2align 4
.globl _metal_fence
_metal_fence:                                      // later dispatches see the writes of earlier ones
    mov     x0, x20
    mov     x2, #1                          // buffers
    ldr     x1, [x19, #(G_SELS + 8 * S_BARRIER)]
    b       _objc_msgSend

// uint64_t metal_event_get(void *ev)
FUNC metal_event_get
    ADDR    x9, _metal_state
    ldr     x1, [x9, #(G_SELS + 8 * S_GET_SIG)]
    b       _objc_msgSend

// void metal_event_set(void *ev, uint64_t val)
FUNC metal_event_set
    mov     x2, x1
    ADDR    x9, _metal_state
    ldr     x1, [x9, #(G_SELS + 8 * S_SET_SIG)]
    b       _objc_msgSend

// void *metal_gpu_device(void)
FUNC metal_gpu_device
    ADDR    x9, _metal_state
    ldr     x0, [x9, #G_DEVICE]
    ret

// Messages used once for binary archive loading: [x0 text], arguments in x2-x5
.macro SEND text
    stp     x0, x2, [sp, #-48]!
    stp     x3, x4, [sp, #16]
    str     x5, [sp, #32]
    STR     x0, "\text"
    bl      _sel_registerName
    mov     x1, x0
    ldp     x3, x4, [sp, #16]
    ldr     x5, [sp, #32]
    ldp     x0, x2, [sp], #48
    bl      _objc_msgSend
.endm
.macro CLASS text
    STR     x0, "\text"
    bl      _objc_getClass
.endm

// int64_t metal_agx_batch(const char *path, const struct { const char *name; int64_t pipe; } *list, int64_t n):
// Opens the patched Metal binary archive at `path` ONCE and loads each hand-written AGX3 GPU machine-code
// pipeline into `pipelines[pipe]` using MTLPipelineOptionFailOnBinaryArchiveMiss (0 = absent or wrong GPU,
// leaving that slot untouched so Metal transparently compiles from gpu.metallib). Returns count loaded.
FUNC metal_agx_batch
    PROLOGUE
    mov     x20, x0                         // path
    mov     x27, x1                         // list
    mov     x28, x2                         // count
    ADDR    x19, _metal_state
    bl      _objc_autoreleasePoolPush
    mov     x21, x0
    CLASS   "NSString"
    mov     x2, x20
    SEND    "stringWithUTF8String:"
    mov     x23, x0
    mov     x20, #0                         // loaded count
    CLASS   "NSURL"
    mov     x2, x23
    SEND    "fileURLWithPath:"
    mov     x23, x0
    CLASS   "MTLBinaryArchiveDescriptor"
    SEND    "new"
    mov     x24, x0
    mov     x2, x23
    SEND    "setUrl:"
    ldr     x0, [x19, #G_DEVICE]
    mov     x2, x24
    add     x3, x19, #G_ERROR
    SEND    "newBinaryArchiveWithDescriptor:error:"
    cbz     x0, 8f
    mov     x24, x0
    CLASS   "NSArray"
    mov     x2, x24
    SEND    "arrayWithObject:"
    mov     x24, x0                         // @[archive]
1:  cbz     x28, 8f
    ldp     x23, x22, [x27], #16            // fn_name, pipe_idx
    sub     x28, x28, #1
    CLASS   "NSString"
    mov     x2, x23
    SEND    "stringWithUTF8String:"
    mov     x2, x0
    ldr     x0, [x19, #G_LIBRARY]
    SEND    "newFunctionWithName:"
    cbz     x0, 1b
    mov     x25, x0
    CLASS   "MTLComputePipelineDescriptor"
    SEND    "new"
    mov     x26, x0
    mov     x2, x25
    SEND    "setComputeFunction:"
    mov     x0, x26
    mov     x2, x24
    SEND    "setBinaryArchives:"
    ldr     x0, [x19, #G_DEVICE]
    mov     x2, x26
    mov     x3, #4                          // MTLPipelineOptionFailOnBinaryArchiveMiss
    mov     x4, #0
    add     x5, x19, #G_ERROR
    SEND    "newComputePipelineStateWithDescriptor:options:reflection:error:"
    cbz     x0, 1b
    ADDR    x9, pipelines
    str     x0, [x9, x22, lsl #3]
    add     x20, x20, #1
    b       1b
8:  mov     x0, x21
    bl      _objc_autoreleasePoolPop
    mov     x0, x20
    EPILOGUE
