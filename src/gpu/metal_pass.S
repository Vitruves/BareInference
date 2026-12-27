// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// A forward pass on the GPU, encoded in ARM64 assembly (objc_msgSend, no Objective-C).
//   Mode 0: weights in the mapped file, any format, any architecture.
//   Mode 1 (Qwen3 with Q8_0 or B8 weights) and mode 2 (Gemma 4 E2B with Q8_0): the matrices are copied into tiles of 32 rows (B8),
//   and a single token goes through kernels that merge products with what follows them. Mode 1 also encodes the next token
//   while the GPU computes this one. Prompts take the same path in all modes.
#include "metal.h"
#include "model.h"
#include "gguf.h"
#include "wave.h"

// Private fields inside _metal_state (G_OWN .. G_OWN + 255)
#define GX_NBUFS     (G_OWN + 0)
#define GX_MODE      (G_OWN + 8)
#define GX_XG        (G_OWN + 16)
#define GX_YG        (G_OWN + 24)
#define GX_CG        (G_OWN + 32)
#define GX_GBG       (G_OWN + 40)
#define GX_PLE       (G_OWN + 48)
#define GX_PLEG      (G_OWN + 56)
#define GX_PLE_CPU   (G_OWN + 64)
#define GX_H_CPU     (G_OWN + 72)
#define GX_PROJ      (G_OWN + 80)
#define GX_PNORM     (G_OWN + 88)
#define GX_ROPE_SWA  (G_OWN + 96)
#define GX_STATE     (G_OWN + 104)
#define GX_CONV      (G_OWN + 112)
#define GX_FILE      (G_OWN + 120)
#define GX_FILE_BASE (G_OWN + 128)
#define GX_FILE_LEN  (G_OWN + 136)
#define GX_ARENA_CPU (G_OWN + 144)
#define GX_ARENA_GPU (G_OWN + 152)
#define GX_DRAFT_LAYERS (G_OWN + 160)
#define GX_DRAFT_PROJ   (G_OWN + 168)
#define GX_SCR_CPU      (G_OWN + 176)
#define GX_SCR_GPU      (G_OWN + 184)
#define GX_SCR_STRIDE   (G_OWN + 192)
#define GX_DRAFT_SCR    (G_OWN + 200)
#define GX_DRAFT_FIX    (G_OWN + 208)
#define GX_DRAFT_G4     (G_OWN + 216)
#define GX_ACT_G4       (G_OWN + 224)
#define GX_OUT         (G_OWN + 232)    // output matrix for WANT_DIRECT, or 0
#define GX_HYBRID      (G_OWN + 240)    // 1 when hybrid GPU+CPU AMX co-execution is active for this pass
#define GX_GDN_TRC_ON  (G_OWN + 248)    // 1 during traced GDN verify pass (zero-reforward rollback)
#define GX_GDN_ST_BAK  (G_OWN + 256)    // GPU addr of backup GDN state
#define GX_GDN_CV_BAK  (G_OWN + 264)    // GPU addr of backup GDN conv
#define GX_GDN_TRC_A   (G_OWN + 272)    // GPU addr of raw QKV trace [n_rec][max_b][gdn_ch]
#define GX_GDN_TRC_C   (G_OWN + 280)    // GPU addr of post-conv QKV trace [n_rec][max_b][gdn_ch]
#define GX_GDN_TRC_GB  (G_OWN + 288)    // GPU addr of gates trace [n_rec][max_b][2*gdn_vh]
#define GX_GDN_TRC_B   (G_OWN + 296)    // max_b (e.g. 16)
#define GX_BP4_MODE    (G_OWN + 304)    // 0=exact 4-bit, 1=H3 3-bit, 2=H2 2-bit, 3=mixed H2/H3 draft
#define GX_SKIP        (G_OWN + 312)    // const uint8_t* per-layer skip plan (0=full, 1=skip MLP, 2=skip full) or NULL
#define GX_RW_MASK     (G_OWN + 320)    // bitmask of G_BUFS[0..15] that Metal kernels write to (others use MTLResourceUsageRead)

#define SPLIT        4                      // layers per command buffer for long in-place batches
#define ONE_F32      0x3f80                 // high 16 bits of 1.0f

.zerofill __DATA,__bss,gpu_cmds,2112,4

.section __TEXT,__const
.p2align 4
.globl _bare_metallib, _bare_metallib_end           // for bare audit
_bare_metallib:
metallib:     .incbin "build/gpu.metallib"
metallib_end:
_bare_metallib_end:

.text
// ---------------------------------------------------------------- setup helpers

// Packs x1 cols x x2 rows of Q8_0 at x0 into G8 arena cursor x26; NULL stays NULL.
// Calls madvise(MADV_DONTNEED) on file pages when x3 != 0 (to keep RSS low on large G8 models).
.p2align 4
pack_g8_opt:
    cbz     x0, 1f
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    mul     x9, x1, x2
    add     x9, x9, x9, lsr #4
    stp     x0, x9, [sp, #16]
    str     x3, [sp, #32]
    bl      _metal_g8
    ldr     x3, [sp, #32]
    cbz     x3, 2f
    str     x0, [sp, #32]
    ldp     x0, x1, [sp, #16]
    add     x1, x1, x0
    mov     x9, #0x3fff
    add     x0, x0, x9
    bic     x0, x0, x9
    bic     x1, x1, x9
    subs    x1, x1, x0
    b.ls    3f
    mov     w2, #4                          // MADV_DONTNEED
    bl      _madvise
3:  ldr     x0, [sp, #32]
2:  ldp     x29, x30, [sp], #48
1:  ret

// Copies x1 floats at x0 into G8 arena cursor x26; NULL stays NULL.
.p2align 4
copy_vec_opt:
    cbz     x0, 1f
    b       _metal_arena
1:  ret

// Maps a CPU pointer (in m->file [GX_FILE_BASE..+LEN] or m->arena) to its GPU address. NULL -> 0.
.p2align 4
cpu_to_gpu:
    cbz     x0, 2f
    ldr     x9, [x19, #GX_FILE_BASE]
    ldr     x10, [x19, #GX_FILE_LEN]
    sub     x11, x0, x9
    ldr     x12, [x19, #GX_FILE]
    cmp     x11, x10
    b.lo    1f
    ldr     x9, [x19, #GX_ARENA_CPU]
    sub     x11, x0, x9
    ldr     x12, [x19, #GX_ARENA_GPU]
1:  add     x0, x11, x12
2:  ret

// Converts BF16 [x2 rows][x1 cols] at x0 to Q8_0 (via _bare_to_q8) -> returns Q8_0 ptr
.p2align 4
ple_bf16_to_q8:
    mov     x3, x2                          // rows
    mov     x2, x1                          // cols
    mov     x1, #TYPE_BF16
    b       _bare_to_q8

// ---------------------------------------------------------------- model_gpu_init

// int64_t model_gpu_init(engine *e): 1 on success, 0 if Metal is unavailable or lacks kernels for this model
FUNC model_gpu_init
    PROLOGUE
    mov     x22, x0                         // engine
    bl      _model_gpu_lacks
    cbz     x0, 1f
    mov     x0, #0
    EPILOGUE
1:  sub     sp, sp, #48
    ldr     x28, [x22, #E_ARCH]             // model
    ADDR    x19, _metal_state
    bl      _objc_autoreleasePoolPush
    str     x0, [sp]
    // Release any stale lookahead command buffer from a previous model
    ldr     x0, [x19, #G_AHEAD]
    cbz     x0, 0f
    str     xzr, [x19, #G_AHEAD]
    bl      _objc_release
0:  ADDR    x0, metallib
    ADDR    x1, metallib_end
    bl      _metal_open
    cbz     x0, 90f

    // Determine GPU mode: 1 = fast_q8 (G8), 2 = gemma_fused (G8), 0 = in-place universal
    mov     x9, #0
    ldr     w10, [x28, #M_FAST_Q8]
    cbnz    w10, 05f
    ldr     w10, [x28, #M_ALL_B8]
    tst     w10, #2
    b.eq    1f
05: mov     x9, #1
    b       2f
1:  ldr     w10, [x28, #M_GEMMA_FUSED]
    cbz     w10, 2f
    mov     x9, #2
2:  str     x9, [x19, #GX_MODE]
    mov     x0, x22
    bl      _model_gpu_kernels
    mov     x25, #0                         // buffer index in G_BUFS
    str     xzr, [x19, #GX_RW_MASK]

    // Allocate GPU mlayer table (same ML_SIZE, holds GPU addresses)
    ldr     x0, [x22, #E_N_LAYER]
    mov     x1, #ML_SIZE
    bl      _calloc
    cbz     x0, 90f
    str     x0, [x19, #G_LAYERS]

    // ---- Shared buffers: rope_main, optional rope_swa, kv, screen, logits, optional state/conv
.macro MARK_RW idx
    ldr     x9, [x19, #GX_RW_MASK]
    mov     x10, #1
    lsl     x10, x10, \idx
    orr     x9, x9, x10
    str     x9, [x19, #GX_RW_MASK]
.endm
.macro WRAP_BUF dst_off, bytes
    mov     x1, \bytes
    mov     x2, x25
    bl      _metal_wrap
    cbz     x0, 90f
    str     x0, [x19, #\dst_off]
    add     x25, x25, #1
.endm
.macro WRAP_BUF_RW dst_off, bytes
    mov     x1, \bytes
    mov     x2, x25
    bl      _metal_wrap
    cbz     x0, 90f
    str     x0, [x19, #\dst_off]
    MARK_RW x25
    add     x25, x25, #1
.endm
    ldr     x0, [x28, #M_ROPE_MAIN]
    ldr     x9, [x28, #M_ROPE_MAIN_SZ]
    WRAP_BUF G_ROPEG, x9
    str     xzr, [x19, #GX_ROPE_SWA]
    ldr     x0, [x28, #M_ROPE_SWA]
    cbz     x0, 3f
    ldr     x9, [x28, #M_ROPE_SWA_SZ]
    WRAP_BUF GX_ROPE_SWA, x9
3:  ldr     x0, [x28, #M_KV]
    ldr     x9, [x28, #M_KV_BYTES]
    WRAP_BUF_RW G_KCG, x9
    // Output screen (W2 or W4, padded to 64-row blocks)
    ldr     x9, [x22, #E_N_EMBD]
    ldr     x10, [x22, #E_N_VOCAB]
    add     x10, x10, #63
    bic     x10, x10, #63
    ldr     w11, [x28, #M_SCREEN_BITS]
    cmp     w11, #4
    b.eq    31f
    lsl     x11, x9, #2
    add     x11, x11, #64
    lsr     x12, x10, #4
    mul     x11, x11, x12
    b       32f
31: mul     x11, x9, x10
    lsr     x11, x11, #8
    mov     w12, #W4_BLOCK
    mul     x11, x11, x12
32: ldr     x0, [x22, #E_SCREEN]
    cbz     x0, 33f                         // no screen, every pass is WANT_DIRECT
    WRAP_BUF G_SCREENG, x11
33:
    ldr     x0, [x22, #E_LOGITS]
    ldr     x9, [x22, #E_N_VOCAB]
    add     x9, x9, #63
    and     x9, x9, #~63
    lsl     x9, x9, #2
    WRAP_BUF_RW G_LOGITSG, x9

    // Optional GDN state & conv buffers
    ldr     x9, [x28, #M_N_REC]
    cbz     x9, 4f
    ldr     x10, [x28, #M_GDN_VH]
    mul     x11, x9, x10
    lsl     x11, x11, #16
    add     x11, x11, #1
    ldr     x0, [x28, #M_STATE]
    WRAP_BUF_RW GX_STATE, x11
    ldr     x9, [x28, #M_N_REC]
    ldr     x10, [x28, #M_GDN_CH]
    mul     x11, x9, x10
    add     x11, x11, x11, lsl #1
    lsl     x11, x11, #2
    add     x11, x11, #1
    ldr     x0, [x28, #M_CONV]
    WRAP_BUF_RW GX_CONV, x11

4:  // ---- Unified work buffer (GPU_BATCH tokens):
    //   x [embd] f32, y [embd] f32, a [width] f32, b [width] f32, c [width] f32 (if n_rec>0),
    //   h [width] f16, qh [qmax] f16, gb [2*vh] f32 (if n_rec>0), ple [ple_total] f32 (if ple>0)
    // Tracked buffer (options = 0) so split command buffers serialize properly!
    ldr     x20, [x22, #E_N_EMBD]
    lsl     x20, x20, #11                   // GPU_BATCH * 4
    ldr     x21, [x22, #E_WIDTH]
    lsl     x21, x21, #11                   // GPU_BATCH * 4
    ldr     x23, [x28, #M_QMAX]
    lsl     x23, x23, #10                   // GPU_BATCH * 2
    add     x2, x20, x20                    // x + y
    add     x2, x2, x21, lsl #1             // + a + b
    ldr     x9, [x28, #M_N_REC]
    cmp     x9, #0
    csel    x10, x21, xzr, ne               // c_bytes
    add     x2, x2, x10
    add     x2, x2, x21, lsr #1             // + h (fp16)
    add     x2, x2, x23                     // + qh (fp16)
    ldr     x11, [x28, #M_GDN_VH]
    lsl     x11, x11, #12                   // GPU_BATCH * 8 (gb)
    cmp     x9, #0
    csel    x11, x11, xzr, ne
    add     x2, x2, x11
    ldr     x12, [x28, #M_PLE_TOTAL]
    lsl     x12, x12, #11                   // GPU_BATCH * 4 (ple)
    add     x2, x2, x12
    stp     x10, x11, [sp, #16]             // save c_bytes, gb_bytes
    mov     x3, #0                          // shared, hazard-tracked
    ldr     x0, [x19, #G_DEVICE]
    MSG     S_BUFFER
    cbz     x0, 90f
    add     x9, x19, #G_BUFS
    str     x0, [x9, x25, lsl #3]
    MARK_RW x25
    add     x25, x25, #1
    mov     x26, x0
    MSG     S_ADDRESS
    mov     x27, x0
    str     x0, [x19, #G_XG]
    add     x0, x0, x20
    str     x0, [x19, #G_YG]
    add     x0, x0, x20
    str     x0, [x19, #G_AG]
    add     x0, x0, x21
    str     x0, [x19, #G_BG]
    add     x0, x0, x21
    ldp     x10, x11, [sp, #16]
    str     x0, [x19, #GX_CG]
    add     x0, x0, x10
    str     x0, [x19, #G_HG]
    add     x0, x0, x21, lsr #1
    str     x0, [x19, #G_QHG]
    add     x0, x0, x23
    str     x0, [x19, #GX_GBG]
    add     x0, x0, x11
    str     x0, [x19, #GX_PLE]
    mov     x0, x26
    MSG     S_CONTENTS
    str     x0, [x19, #G_X]
    sub     x9, x0, x27                     // cpu - gpu offset of work buffer
    ldr     x10, [x19, #G_HG]
    add     x10, x10, x9
    str     x10, [x19, #GX_H_CPU]
    ldr     x10, [x19, #GX_PLE]
    add     x10, x10, x9
    str     x10, [x19, #GX_PLE_CPU]

    // Zero-copy shared multi-token screen buffer (16 x vocab_stride floats) for batched WANT_HIDDEN verify
    ldr     x9, [x22, #E_N_VOCAB]
    add     x9, x9, #63
    and     x9, x9, #~63
    str     x9, [x19, #GX_SCR_STRIDE]
    lsl     x0, x9, #6                      // 16 * stride * 4 bytes
    str     x0, [sp, #16]
    bl      _bare_alloc
    str     x0, [x19, #GX_SCR_CPU]
    ldr     x9, [sp, #16]
    WRAP_BUF_RW GX_SCR_GPU, x9

    // ---- Weight buffers & GPU layer table: G8 arena (modes 1 & 2) vs Zero-Copy In-Place (mode 0 or .bare v2 B8!)
    ldr     x9, [x19, #GX_MODE]
    cbz     x9, init_inplace
    ldr     w9, [x28, #M_ALL_B8]
    tst     w9, #1
    b.ne    init_inplace                    // .bare v2 B8 is ALREADY G8 on disk -> ZERO-COPY mmap!

    // ==== Modes 1 & 2: Pack Q8_0 layers into G8 arena ====
    ldr     x24, [x22, #E_N_EMBD]
    ldr     x9, [x28, #M_PLE_TOTAL]
    mul     x0, x9, x24                     // PLE proj elements
    ldr     x21, [x28, #M_LAYERS]
    ldr     x23, [x22, #E_N_LAYER]
    mov     x13, #0
5:  ldp     x9, x10, [x21, #ML_HEAD]        // head, n_head
    ldp     x11, x12, [x21, #ML_N_KV]       // n_kv, ff
    add     x10, x10, x11
    mul     x10, x10, x9
    lsl     x10, x10, #1                    // q + o + k + v rows
    add     x12, x12, x12, lsl #1           // gate + up + down rows
    add     x10, x10, x12
    ldr     x11, [x28, #M_PLE]
    add     x10, x10, x11, lsl #1
    madd    x0, x10, x24, x0
    add     x13, x13, x24, lsl #5           // norms
    add     x13, x13, #4, lsl #12           // head norms + padding
    add     x21, x21, #ML_SIZE
    subs    x23, x23, #1
    b.ne    5b
    add     x0, x0, x0, lsr #4              // * 1.0625
    add     x0, x0, x13
    add     x0, x0, x24, lsl #2
    add     x0, x0, #4, lsl #12
    mov     x2, x25
    bl      _metal_new_buffer
    cbz     x0, 90f
    str     x0, [x19, #G_ARENA_G]
    add     x9, x19, #G_BUFS
    ldr     x0, [x9, x25, lsl #3]
    add     x25, x25, #1
    MSG     S_CONTENTS
    str     x0, [x19, #G_ARENA]
    mov     x26, x0                         // G8 arena cursor

    // Pack each layer into G8 + copy norms
    ldr     x20, [x19, #G_LAYERS]           // gpu layers
    ldr     x21, [x28, #M_LAYERS]           // cpu layers
    ldr     x23, [x22, #E_N_LAYER]
    ldr     x9, [x19, #GX_MODE]
    cmp     x9, #2
    cset    x27, eq                         // x27 = 1 to madvise DONTNEED on Gemma4 E2B
6:  mov     x0, x20
    mov     x1, x21
    mov     x2, #ML_SIZE
    bl      _memcpy
.macro G8_COPY field, cnt
    ldr     x0, [x21, #\field]
    mov     x1, \cnt
    bl      copy_vec_opt
    str     x0, [x20, #\field]
.endm
.macro G8_PACK field, cols, rows
    ldr     x0, [x21, #\field]
    mov     x1, \cols
    mov     x2, \rows
    mov     x3, x27
    bl      pack_g8_opt
    str     x0, [x20, #\field]
.endm
    G8_COPY ML_ATTN_NORM, x24
    G8_COPY ML_ATTN_POST, x24
    G8_COPY ML_FFN_NORM, x24
    G8_COPY ML_FFN_POST, x24
    G8_COPY ML_PLE_POST, x24
    ldr     x9, [x21, #ML_HEAD]
    str     x9, [sp, #16]
    G8_COPY ML_Q_NORM, x9
    ldr     x9, [sp, #16]
    G8_COPY ML_K_NORM, x9
    // Q, K, V packed back-to-back (required by fused qkv / project kernels!)
    ldr     x9, [sp, #16]
    ldr     x10, [x21, #ML_N_HEAD]
    mul     x10, x9, x10
    G8_PACK ML_Q, x24, x10
    ldr     w9, [x21, #ML_OWN]
    cbz     w9, 65f
    ldr     x9, [sp, #16]
    ldr     x10, [x21, #ML_N_KV]
    mul     x10, x9, x10
    G8_PACK ML_K, x24, x10
    ldr     w9, [x21, #ML_FLAGS]
    tst     w9, #MLF_K_IS_V
    b.eq    64f
    ldr     x0, [x20, #ML_K]
    str     x0, [x20, #ML_V]
    b       65f
64: ldr     x9, [sp, #16]
    ldr     x10, [x21, #ML_N_KV]
    mul     x10, x9, x10
    G8_PACK ML_V, x24, x10
65: ldr     x9, [sp, #16]
    ldr     x10, [x21, #ML_N_HEAD]
    mul     x10, x9, x10
    G8_PACK ML_O, x10, x24
    ldr     x10, [x21, #ML_FF]
    G8_PACK ML_GATE, x24, x10
    ldr     x10, [x21, #ML_FF]
    G8_PACK ML_UP, x24, x10
    ldr     x10, [x21, #ML_FF]
    G8_PACK ML_DOWN, x10, x24
    ldr     x10, [x28, #M_PLE]
    cbz     x10, 66f
    G8_PACK ML_PLE_GATE, x24, x10
    ldr     x10, [x28, #M_PLE]
    G8_PACK ML_PLE_PROJ, x10, x24
66: // Relocate KV cache and RoPE pointers to GPU addresses
    ldp     x9, x10, [x21, #ML_KC]
    ldr     x11, [x28, #M_KV]
    ldr     x12, [x19, #G_KCG]
    sub     x12, x12, x11
    add     x9, x9, x12
    add     x10, x10, x12
    stp     x9, x10, [x20, #ML_KC]
    ldr     x9, [x21, #ML_ROPE]
    ldr     x10, [x28, #M_ROPE_SWA]
    ldr     x11, [x19, #G_ROPEG]
    ldr     x12, [x19, #GX_ROPE_SWA]
    cmp     x9, x10
    csel    x11, x12, x11, eq
    str     x11, [x20, #ML_ROPE]
    add     x20, x20, #ML_SIZE
    add     x21, x21, #ML_SIZE
    subs    x23, x23, #1
    b.ne    6b

    ldr     x0, [x22, #E_OUT_NORM]
    mov     x1, x24
    bl      copy_vec_opt
    str     x0, [x19, #G_OUTNORMG]
    ldr     x0, [x28, #M_PLE_NORM]
    ldr     x1, [x28, #M_PLE]
    bl      copy_vec_opt
    str     x0, [x19, #GX_PNORM]
    ldr     x0, [x28, #M_PLE_FILE]
    cbz     x0, 7f
    mov     x1, x24
    ldr     x2, [x28, #M_PLE_TOTAL]
    bl      ple_bf16_to_q8
    str     x0, [sp, #16]
    mov     x1, x24
    ldr     x2, [x28, #M_PLE_TOTAL]
    bl      _metal_g8
    str     x0, [x19, #GX_PROJ]
    ldr     x0, [sp, #16]
    ldr     x9, [x28, #M_PLE_TOTAL]
    mul     x1, x9, x24
    add     x1, x1, x1, lsr #4
    bl      _munmap
7:  str     x25, [x19, #GX_NBUFS]
    mov     x25, #1
    b       91f

    // ==== Mode 0: Zero-Copy In-Place Q4_0 / Q8_0 (Qwen3.5, Gemma 4 12B, generic) ====
init_inplace:
    // Wrap m->arena (converted matrices + F32 norms/biases)
    ldp     x0, x9, [x28, #M_ARENA]
    str     x0, [x19, #GX_ARENA_CPU]
    cbz     x9, 10f
    WRAP_BUF GX_ARENA_GPU, x9
    b       11f
10: str     xzr, [x19, #GX_ARENA_GPU]
11: // Wrap mapped file slice [M_LO, M_HI] rounded to 16KB pages (ZERO COPY!)
    ldp     x9, x10, [x28, #M_LO]
    cbz     x10, 12f
    mov     x11, #0x3fff
    bic     x9, x9, x11
    add     x10, x10, x11
    bic     x10, x10, x11
    subs    x10, x10, x9
    b.hi    13f
12: mov     x9, #0
    mov     x10, #0
13: str     x9, [x19, #GX_FILE_BASE]
    str     x10, [x19, #GX_FILE_LEN]
    cbz     x10, 14f
    mov     x0, x9
    WRAP_BUF GX_FILE, x10
    b       15f
14: str     xzr, [x19, #GX_FILE]
15: // Optional PLE projection: Q8_0 (mode 0) or G8 (mode 2 zero-copy .bare v2 B8)
    str     xzr, [x19, #GX_PROJ]
    ldr     x0, [x28, #M_PLE_FILE]
    cbz     x0, 16f
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x2, [x28, #M_PLE_TOTAL]
    bl      ple_bf16_to_q8
    ldr     x9, [x19, #GX_MODE]
    cmp     x9, #2
    b.eq    155f
    ldr     x9, [x22, #E_N_EMBD]
    ldr     x10, [x28, #M_PLE_TOTAL]
    mul     x9, x9, x10
    add     x9, x9, x9, lsr #4
    WRAP_BUF GX_PROJ, x9
    b       16f
155:str     x0, [sp, #16]                   // tiny G8 buffer ONLY for PLE proj (~28 MB vs 5 GB full arena!)
    ldr     x9, [x22, #E_N_EMBD]
    ldr     x10, [x28, #M_PLE_TOTAL]
    mul     x0, x9, x10
    add     x0, x0, x0, lsr #4
    add     x0, x0, #4096
    mov     x2, x25
    bl      _metal_new_buffer
    cbz     x0, 90f
    str     x0, [x19, #G_ARENA_G]
    add     x9, x19, #G_BUFS
    ldr     x0, [x9, x25, lsl #3]
    add     x25, x25, #1
    MSG     S_CONTENTS
    str     x0, [x19, #G_ARENA]
    mov     x26, x0
    ldr     x0, [sp, #16]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x2, [x28, #M_PLE_TOTAL]
    bl      _metal_g8
    str     x0, [x19, #GX_PROJ]
    ldr     x0, [sp, #16]
    ldr     x9, [x22, #E_N_EMBD]
    ldr     x10, [x28, #M_PLE_TOTAL]
    mul     x1, x9, x10
    add     x1, x1, x1, lsr #4
    bl      _munmap
16: // Build GPU mlayer table by translating every CPU pointer -> GPU address!
    ldr     x20, [x19, #G_LAYERS]
    ldr     x21, [x28, #M_LAYERS]
    ldr     x23, [x22, #E_N_LAYER]
17: mov     x0, x20
    mov     x1, x21
    mov     x2, #ML_SIZE
    bl      _memcpy
    // Translate all 21 pointer fields [ML_ATTN_NORM .. ML_O_BIAS] (offsets 0, 8, ..., 160)
    mov     x24, #0
18: ldr     x0, [x21, x24]
    bl      cpu_to_gpu
    str     x0, [x20, x24]
    add     x24, x24, #8
    cmp     x24, #ML_ROPE
    b.lo    18b
    // Relocate RoPE and KV cache pointers
    ldr     x9, [x21, #ML_ROPE]
    ldr     x10, [x28, #M_ROPE_SWA]
    ldr     x11, [x19, #G_ROPEG]
    ldr     x12, [x19, #GX_ROPE_SWA]
    cmp     x9, x10
    csel    x11, x12, x11, eq
    str     x11, [x20, #ML_ROPE]
    ldr     w9, [x21, #ML_KIND]
    cbnz    w9, 19f
    ldp     x9, x10, [x21, #ML_KC]
    ldr     x11, [x28, #M_KV]
    ldr     x12, [x19, #G_KCG]
    sub     x12, x12, x11
    add     x9, x9, x12
    add     x10, x10, x12
    stp     x9, x10, [x20, #ML_KC]
19: add     x20, x20, #ML_SIZE
    add     x21, x21, #ML_SIZE
    subs    x23, x23, #1
    b.ne    17b
    ldr     x0, [x22, #E_OUT_NORM]
    bl      cpu_to_gpu
    str     x0, [x19, #G_OUTNORMG]
    ldr     x0, [x28, #M_PLE_NORM]
    bl      cpu_to_gpu
    str     x0, [x19, #GX_PNORM]
    str     x25, [x19, #GX_NBUFS]
    mov     x25, #1
    b       91f

90: mov     x25, #0
91: cbz     x25, 92f
    mov     x0, x22
    bl      _model_gpu_warm
92: ldr     x0, [sp]
    bl      _objc_autoreleasePoolPop
    mov     x0, x25
    add     sp, sp, #48
    EPILOGUE

// ---------------------------------------------------------------- encoding helpers
// Registers during encoding:
//   x19 _metal_state  x20 encoder  x21 cmdbuf  x22 engine  x23 n  x24 pos
//   x25 gpu mlayer    x26 layer_idx  x27 want  x28 model

.p2align 4
begin_enc:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x0, [x19, #G_QUEUE]
    MSG     S_CMDBUF
    mov     x21, x0
    bl      begin_sub_enc
    ldp     x29, x30, [sp], #16
    ret

begin_sub_enc:
    stp     x29, x30, [sp, #-288]!
    mov     x29, sp
    mov     x0, x21
    mov     x2, #1                          // concurrent encoder
    MSG     S_ENCODER
    mov     x20, x0
    // Declare read-only weight/table buffers as MTLResourceUsageRead (1) and mutable buffers as Read|Write (3)
    add     x9, x19, #G_BUFS
    ldr     x10, [x19, #GX_NBUFS]
    ldr     x11, [x19, #GX_RW_MASK]
    add     x12, sp, #16                    // ro[16]
    add     x13, sp, #144                   // rw[16]
    mov     x14, #0                         // ro_cnt
    mov     x15, #0                         // rw_cnt
    cbz     x10, 3f
1:  ldr     x16, [x9], #8
    tst     x11, #1
    b.ne    2f
    str     x16, [x12, x14, lsl #3]
    add     x14, x14, #1
    b       25f
2:  str     x16, [x13, x15, lsl #3]
    add     x15, x15, #1
25: lsr     x11, x11, #1
    subs    x10, x10, #1
    b.ne    1b
    str     x15, [sp, #272]
    cbz     x14, 28f
    mov     x0, x20
    add     x2, sp, #16
    mov     x3, x14
    mov     x4, #1                          // MTLResourceUsageRead
    MSG     S_USE
28: ldr     x3, [sp, #272]
    cbz     x3, 3f
    mov     x0, x20
    add     x2, sp, #144
    mov     x4, #3                          // MTLResourceUsageRead | MTLResourceUsageWrite
    MSG     S_USE
3:  mov     x0, x20
    mov     x2, #8192                       // double-buffered 2x4KB sa for mm + 4x2KB sa for multi-SG mm_few
    mov     x3, #0
    MSG     S_SETMEM
    ldp     x29, x30, [sp], #288
    ret

// End compute encoder, encode MTLSharedEvent signal/wait on x21 for value x0, restart compute encoder.
.p2align 4
hybrid_sig_enc:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x0, [sp, #16]
    mov     x0, x20
    MSG     S_END
    mov     x0, x21
    ldr     x2, [x19, #G_EVENT]
    ldr     x3, [sp, #16]
    MSG     S_SIG_EVENT
    bl      begin_sub_enc
    ldp     x29, x30, [sp], #32
    ret

.p2align 4
hybrid_wait_enc:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x0, [sp, #16]
    mov     x0, x20
    MSG     S_END
    mov     x0, x21
    ldr     x2, [x19, #G_EVENT]
    ldr     x3, [sp, #16]
    MSG     S_WAIT_EVENT
    bl      begin_sub_enc
    ldp     x29, x30, [sp], #32
    ret

// Between two layers of a prompt shared with the CPU: signals that the x26 layers before are done, then waits until the CPU has
// done this one for the tokens before these. After the last layer (x0 = 0) there is nothing to wait for, and the encoder has ended.
.p2align 4
wave_meet:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x0, [sp, #16]
    cbz     x0, 1f
    mov     x0, x20
    MSG     S_END
1:  ADDR    x9, _wave
    ldp     x2, x3, [x9, #WAVE_AHEAD]
    ldr     x10, [x22, #E_N_LAYER]
    ldr     x11, [sp, #16]
    cmp     x11, #0
    csel    x10, x26, x10, ne
    add     x3, x3, x10
    mov     x0, x21
    MSG     S_SIG_EVENT
    ldr     x0, [sp, #16]
    cbz     x0, 3f
    ADDR    x9, _wave
    ldp     x2, x3, [x9, #WAVE_BEHIND]
    cbz     x3, 2f
    add     x3, x3, x26
    add     x3, x3, #1
    mov     x0, x21
    MSG     S_WAIT_EVENT
2:  bl      begin_sub_enc
3:  ldp     x29, x30, [sp], #32
    ret

// Zero-fill GX_YG / G_YG (x23 * E_N_EMBD floats) for Split-K atomic accumulators (no fence; caller fences!).
.p2align 4
zero_yg:
    ldr     x9, [x19, #GX_YG]
    str     x9, [x19, #G_ARGS]
    ldr     x9, [x22, #E_N_EMBD]
    mul     x9, x9, x23
    lsr     x9, x9, #2                      // float4 count
    str     w9, [x19, #G_INTS]
    mov     x0, #P_ZERO
    add     x1, x9, #31
    lsr     x1, x1, #5
    mov     x2, #1
    mov     x3, #32
    b       _metal_dispatch

// out += W h for one token and tiles of 32 rows.   x0 = W, x1 = columns, x2 = h, x3 = out. The draft of --spec has G4 tiles.
.p2align 4
residual:
    ldr     x9, [x19, #GX_ACT_G4]
    cmp     x9, #0
    mov     x10, #(P_RESIDUAL + TYPE_B8)
    mov     x11, #(P_RESIDUAL + TYPE_G4)
    csel    x9, x11, x10, ne
    b       1f
residual_exact:                             // not the draft's
    mov     x9, #(P_RESIDUAL + TYPE_B8)
1:  stp     x0, x2, [x19, #G_ARGS]
    str     x3, [x19, #(G_ARGS + 16)]
    lsr     x10, x1, #5
    str     w10, [x19, #G_INTS]
    lsr     x2, x1, #8                      // 8 blocks of columns each
    mov     x0, x9
    ldr     x1, [x22, #E_N_EMBD]
    lsr     x1, x1, #5
    mov     x3, #32
    b       _metal_dispatch

// eq when the rows of a format lie one after the other, ne for tiles of 32 rows: B4 to VQ3, but for MXFP4 in their midst
.macro ROWS_APART type, tmp
    sub     \tmp, \type, #TYPE_B4
    cmp     \tmp, #(TYPE_B12 - TYPE_B4)
    ccmp    \tmp, #(TYPE_MXFP4 - TYPE_B4), #4, ls
.endm

// Helper macro: remap TYPE_BP4 -> TYPE_BP4_H3 (48) or TYPE_BP4_H2 (49) when x23 == 1 and GX_BP4_MODE != 0.
// Inputs: w5 = format, \slot = MB_* slot (register), x26 = layer idx, x22 = engine, x19 = metal_state. Clobbers x9-x11.
.macro BP4_REMAP slot
    cmp     w5, #TYPE_BP4
    b.ne    90\@f
    cmp     x23, #1
    b.ne    90\@f
    ldr     x9, [x19, #GX_BP4_MODE]
    cbz     x9, 90\@f
    cmp     x9, #1
    b.eq    91\@f
    cmp     x9, #2
    b.eq    92\@f
    // mode == 3: middle layers Q/K/V/gate/up -> H2 (2b), O/down/L0/L_{N-1} -> H3 (3b)
    // mode == 4: middle layers Q/K/V/gate/up/down -> H2 (2b), ONLY O/L0/L_{N-1} -> H3 (3b) (-40% DRAM!)
    cbz     x26, 91\@f                      // layer 0 -> H3
    ldr     x10, [x22, #E_N_LAYER]
    sub     x10, x10, #1
    cmp     x26, x10
    b.hs    91\@f                           // last layer -> H3
    cmp     \slot, #MB_O
    b.eq    91\@f                           // O -> H3
    cmp     x9, #4
    b.eq    92\@f                           // mode 4: down -> H2 too!
    cmp     \slot, #MB_DOWN
    b.eq    91\@f                           // mode 3: down -> H3
92\@:mov    w5, #TYPE_BP4_H2
    b       90\@f
91\@:mov    w5, #TYPE_BP4_H3
90\@:
.endm

// The arguments of a product move on by x9 tokens. Changes x10-x13
.macro SKIP_TOKENS
    ldp     w10, w11, [x19, #(G_INTS + 4)]  // strides of h in halves, of out in floats
    ldp     x12, x13, [x19, #(G_ARGS + 8)]
    mul     x10, x10, x9
    mul     x11, x11, x9
    add     x12, x12, x10, lsl #1
    add     x13, x13, x11, lsl #2
    stp     x12, x13, [x19, #(G_ARGS + 8)]
.endm

// A matrix of the layer times h: x0 = W, x1 = columns, x2 = rows, x3 = out, x4 = stride of out, w5 = which one (MB_*)
.p2align 4
layer_product:
    ldr     x6, [x19, #G_HG]
layer_product_of:                           // times x6 instead of h
    mov     w11, w5                         // save MB_* slot for BP4_REMAP
    ldr     x9, [x19, #GX_MODE]
    add     x10, x25, #ML_TYPES
    ldrb    w5, [x10, x5]
    mov     w10, #TYPE_B8
    cmp     x9, #0
    csel    w5, w5, w10, eq
    BP4_REMAP w11
    b       1f
// The same with w5 = format. See products.metal for the kernels: one token, 2 to 8 tokens, or tiles of 32 and 16 tokens.
product:
    ldr     x6, [x19, #G_HG]
1:  stp     x0, x6, [x19, #G_ARGS]
    str     x3, [x19, #(G_ARGS + 16)]
    lsr     x12, x1, #5
    ldr     x10, [x22, #E_WIDTH]
    stp     w12, w10, [x19, #G_INTS]
    stp     w4, w2, [x19, #(G_INTS + 8)]
    mov     w9, #1
    stp     w23, w9, [x19, #(G_INTS + 16)]
    cmp     x23, #1
    b.ne    2f
    add     x0, x5, #P_MV
    ROWS_APART w5, w9
    add     x1, x2, #3                      // 4 rows (2 SIMD groups) per threadgroup
    lsr     x1, x1, #2
    mov     x3, #64
    b.eq    1f
    add     x1, x2, #31                     // a tile per 4 (or 8 when cols >= 1024) SIMD groups
    lsr     x1, x1, #5
    cmp     x12, #32                        // x12 = cols / 32 >= 32 -> nb128 >= 8 -> all 8 SGs busy!
    mov     x3, #128
    mov     x10, #256
    csel    x3, x10, x3, hs
1:  mov     x2, #1
    b       _metal_dispatch
2:  cmp     x23, #8
    b.hi    4f
    ROWS_APART w5, w9
    b.eq    25f
    add     x0, x5, #P_FEW
    add     x1, x2, #31
    lsr     x1, x1, #5
    mov     x2, #1
    mov     x3, #128
    b       _metal_dispatch
25: cmp     x23, #4                         // n=4..8 on Q4_K/Q5_K/Q6_K: hardware simdgroup_half8x8 mm_few (+24..47%)
    b.lo    26f
    cmp     w5, #TYPE_Q4_K
    ccmp    w5, #TYPE_Q5_K, #4, ne
    ccmp    w5, #TYPE_Q6_K, #4, ne
    b.eq    255f
    cmp     x23, #6                         // n=7..8 on Q4_0/Q8_0: simdgroup_half8x8 mm_few (u5=1, no atomics)
    b.ls    26f
    cmp     w5, #TYPE_Q4_0
    ccmp    w5, #TYPE_Q8_0, #4, ne
    b.ne    26f
255:add     x0, x5, #P_FEW
    add     x1, x2, #31
    lsr     x1, x1, #5
    mov     x2, #1
    mov     x3, #32
    b       _metal_dispatch
26: add     x0, x5, #P_MVN
    add     x1, x2, #1
    lsr     x1, x1, #1
    mov     x2, #1
    mov     x3, #32
    b       _metal_dispatch
4:  // whole tiles of 64 tokens for some formats, of 32, then one of 16 if that is enough for the others
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    add     x1, x2, #63
    lsr     x1, x1, #6
    stp     x1, x5, [sp, #16]
    str     x23, [sp, #32]
    lsr     x2, x23, #6
    cbz     x2, 45f
    mov     x9, #(MM64_FORMATS & 0xffff)
    movk    x9, #(MM64_FORMATS >> 16 & 0xffff), lsl #16
    movk    x9, #(MM64_FORMATS >> 32), lsl #32
    lsr     x9, x9, x5
    tbz     x9, #0, 45f
    add     x0, x5, #P_MM64
    mov     x3, #128
    bl      _metal_dispatch
    and     x9, x23, #~63
    SKIP_TOKENS
    ands    x23, x23, #63
    b.eq    6f
    ldp     x1, x5, [sp, #16]
45: and     x9, x23, #31
    sub     x9, x9, #1
    cmp     x9, #16
    add     x2, x23, #31
    csel    x2, x23, x2, lo
    lsr     x2, x2, #5
    cbz     x2, 5f
    add     x0, x5, #P_MM
    mov     x3, #64
    bl      _metal_dispatch
    and     x9, x23, #31
    sub     x9, x9, #1
    cmp     x9, #16
    b.hs    6f
    and     x9, x23, #~31
    SKIP_TOKENS
5:  ldp     x1, x0, [sp, #16]
    add     x0, x0, #P_MM16
    mov     x2, #1
    mov     x3, #64
    bl      _metal_dispatch
6:  ldr     x23, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret

// The layers go on with the last token alone. Changes x9-x12, x23 (tokens), x24 (position).
.p2align 4
last_token:
    sub     x9, x23, #1
    add     x24, x24, x9
    mov     x23, #1
    ldr     x10, [x22, #E_N_EMBD]
    mul     x10, x10, x9
    ldr     x11, [x19, #GX_XG]
    ldr     x12, [x19, #GX_YG]
    add     x11, x11, x10, lsl #2
    add     x12, x12, x10, lsl #2
    str     x11, [x19, #GX_XG]
    str     x12, [x19, #GX_YG]
    ldr     x10, [x28, #M_PLE_TOTAL]
    mul     x10, x10, x9
    ldr     x11, [x19, #GX_PLEG]
    add     x11, x11, x10, lsl #2
    str     x11, [x19, #GX_PLEG]
    ret

// Leaves the last layer at \to when no logits are wanted: what comes next only serves them.
.macro END_IF_NONE to
    cbnz    x27, 77f
    add     x9, x26, #1
    ldr     x10, [x22, #E_N_LAYER]
    cmp     x9, x10
    b.eq    \to
77:
.endm
// Is this the MLP of the last layer, for several tokens of which only the last one matters? eq when it is
.macro ONLY_LAST_MATTERS
    add     x9, x26, #1
    ldr     x10, [x22, #E_N_LAYER]
    cmp     x9, x10
    ccmp    x27, #WANT_HIDDEN, #4, eq       // no: ne in the end
    cset    w9, ne                          // last layer and not WANT_HIDDEN
    cmp     x23, #1
    csel    w9, w9, wzr, hi
    cmp     w9, #1
.endm

// Optional bias add: x0 = dst gpu addr, x1 = bias gpu addr, x2 = stride (floats), x3 = cols
.p2align 4
opt_bias:
    cbz     x1, 1f
    stp     x0, x1, [x19, #G_ARGS]
    stp     w2, w3, [x19, #G_INTS]
    add     x1, x3, #127
    lsr     x1, x1, #7
    mov     x0, #P_ADD_BIAS
    mov     x2, x23
    mov     x3, #32
    b       _metal_dispatch
1:  ret

// Close block (Gemma / universal): x0 = post_norm or 0, w1 = scale bits, x2 = next_norm or 0,
// x3 = h_mode (0/1/2), w4 = flags (bit0: plain add_y). With fence!
.p2align 4
u_close:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x9, [x19, #GX_XG]
    ldr     x10, [x19, #GX_YG]
    stp     x9, x10, [x19, #G_ARGS]
    stp     x0, x2, [x19, #(G_ARGS + 16)]
    ldr     x9, [x19, #G_HG]
    str     x9, [x19, #(G_ARGS + 32)]
    ldr     x9, [x22, #E_N_EMBD]
    ldr     x10, [x22, #E_WIDTH]
    stp     w9, w10, [x19, #G_INTS]
    stp     w1, w3, [x19, #(G_INTS + 8)]
    ldr     w11, [x28, #M_RMS_EPS]
    stp     w4, w11, [x19, #(G_INTS + 16)]
    add     x3, x9, #127                    // up to 8 tokens: 4 values per lane, in up to 16 SIMD groups. Else one per token
    lsr     x3, x3, #7
    lsl     x3, x3, #5
    mov     x10, #512
    cmp     x3, x10
    csel    x3, x3, x10, lo
    mov     x10, #32
    cmp     x23, #8
    csel    x3, x3, x10, ls
    mov     x0, #P_CLOSE
    mov     x1, x23
    mov     x2, #1
    bl      _metal_dispatch
    ldp     x29, x30, [sp], #16
    b       _metal_fence

// Heads: x0 = in, x1 = norm_w or 0, x2 = do_rope, x3 = out, x4 = heads,
// x5 = is_cache (0=Q, 1=KV), x6 = bias or 0, w7 = flags (bit0: do_norm, bit1: interleaved, bit2: q_gated)
.p2align 4
u_split:
    stp     x0, x1, [x19, #G_ARGS]
    ldp     x9, x10, [x25, #ML_HEAD]        // head in x9
    ldr     x11, [x25, #ML_ROT]
    ldr     x12, [x25, #ML_ROPE]
    mul     x13, x11, x24
    add     x12, x12, x13, lsl #2
    cmp     x2, #0
    csel    x12, x12, xzr, ne
    stp     x12, x3, [x19, #(G_ARGS + 16)]
    str     x6, [x19, #(G_ARGS + 32)]
    ldr     x12, [x22, #E_WIDTH]
    ldr     x13, [x25, #ML_RING]
    cmp     x5, #0
    csinc   x14, x13, xzr, ne               // head stride: ring or 1
    csinc   x15, x4, xzr, eq                // token stride: heads or 1
    csel    x13, x13, xzr, ne               // ring (0 for Q)
    stp     w12, w14, [x19, #G_INTS]
    stp     w15, w24, [x19, #(G_INTS + 8)]
    orr     w10, w9, w11, lsl #16           // head_dim | (rot_dim << 16)
    stp     w13, w10, [x19, #(G_INTS + 16)]
    ldr     w11, [x28, #M_RMS_EPS]
    stp     w7, w11, [x19, #(G_INTS + 24)]
    mov     x0, #P_SPLIT
    mov     x1, x23
    mov     x2, x4
    mov     x3, #32
    b       _metal_dispatch

// Attention of the queries to the cache, into h. x4 = 0, or Q and gate of each head. With fence.
.p2align 4
u_attend:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    ldr     x9, [x19, #G_QHG]
    ldp     x10, x11, [x25, #ML_KC]
    ldr     x12, [x19, #G_HG]
    stp     x9, x10, [x19, #G_ARGS]
    stp     x11, x12, [x19, #(G_ARGS + 16)]
    ldr     x9, [x19, #G_BG]                // room for the pieces, nothing else uses it now
    stp     x4, x9, [x19, #(G_ARGS + 32)]
    ldp     x10, x9, [x25, #ML_WINDOW]      // window, ring
    stp     w9, w24, [x19, #G_INTS]
    ldr     w15, [x25, #ML_ATTN_SCALE]
    ldr     w16, [x28, #M_ATTN_CAP]
    stp     w15, w16, [x19, #(G_INTS + 24)]
    ldr     x11, [x25, #ML_HEAD]
    ldp     x2, x13, [x25, #ML_N_HEAD]      // heads, kv heads
    udiv    x12, x2, x13                    // heads per kv head
    cmp     x23, #1
    b.ne    1f
    // One token. GM of the heads that share keys may share the reading of them. Measured: 3 or more heads of up to 128 values
    // go best by 2, by 4 from 2048 keys on; others alone, by 2 from 4096 keys on, and alone always beyond 256 values.
    stp     w11, w12, [x19, #(G_INTS + 8)]
    add     x9, x24, #1
    cmp     x9, x10
    csel    x9, x9, x10, lo                 // keys
    mov     x0, #2
    mov     x1, #4
    cmp     x9, #2048
    csel    x14, x1, x0, hs
    cmp     x9, #4096
    cset    x15, hs
    cmp     x12, #2
    csel    x15, x15, xzr, hs
    cmp     x11, #256
    csel    x15, x15, xzr, ls
    add     x15, x15, #1
    mov     x0, #128
    cmp     x12, #3
    ccmp    x11, x0, #2, hs
    csel    x14, x14, x15, ls               // GM
    add     x1, x12, x14
    sub     x1, x1, #1
    udiv    x1, x1, x14                     // groups per kv head
    mul     x15, x1, x13
    mov     x17, #1                         // pieces of the cache: enough for all cores, of 128 keys or more
2:  cmp     x15, #16
    b.hs    3f
    cmp     x9, x17, lsl #8
    b.lo    3f
    lsl     x17, x17, #1
    lsl     x15, x15, #1
    cmp     x17, #16
    b.lo    2b
3:  stp     w17, w10, [x19, #(G_INTS + 16)]
    stp     x2, x17, [sp, #16]
    mul     x1, x1, x17
    mov     x2, x13
    // Scale TG size smoothly with len (avoid 512t reduction overhead on short prompts!)
    mov     x3, #512
    mov     x10, #256
    cmp     x9, #256
    csel    x3, x10, x3, ls
    mov     x10, #128
    cmp     x9, #128
    csel    x3, x10, x3, ls
    mov     x10, #64
    cmp     x9, #64
    csel    x3, x10, x3, ls
    mov     x10, #256
    cmp     x17, #1
    csel    x3, x3, x10, eq
    add     x9, x11, #127
    lsr     x9, x9, #7                      // 4-vectors per lane: 1, 2 or 4
    cmp     x9, #3
    csinc   x9, x9, x9, ne
    add     x0, x14, x9, lsl #2
    cmp     w16, #0
    mov     x9, #P_ATTEND
    mov     x10, #P_ATTEND_CAP
    csel    x9, x9, x10, eq
    add     x0, x0, x9
    bl      _metal_dispatch
    ldr     x9, [sp, #24]
    cmp     x9, #1
    b.eq    4f
    bl      _metal_fence
    ldr     x1, [sp, #16]
    mov     x0, #P_ATTEND_JOIN
    mov     x2, #1
    mov     x3, #32
    bl      _metal_dispatch
4:  ldp     x29, x30, [sp], #32
    b       _metal_fence
1:  orr     w14, w11, w2, lsl #16
    orr     w12, w12, w23, lsl #16
    stp     w14, w12, [x19, #(G_INTS + 8)]
    ldr     x15, [x22, #E_WIDTH]
    stp     w15, w10, [x19, #(G_INTS + 16)]
    lsr     x9, x11, #4                     // the kernel for heads of this size: + H / 16
    add     x0, x9, #P_ATTEND_PROMPT
    cmp     w16, #0
    cinc    x0, x0, ne
    add     x1, x23, #15                    // 16 tokens each
    lsr     x1, x1, #4
    mov     x3, #32                         // SIMD groups that share a head: 1, 2 beyond 32 values, 4 beyond 160
    mov     x9, #64
    cmp     x11, #32
    csel    x3, x3, x9, ls
    mov     x9, #128
    cmp     x11, #160
    csel    x3, x3, x9, ls
    bl      _metal_dispatch
    b       4b

// h = act(a) b, silu or gelu as the model has it: x0 = b, x1 = stride of b (floats), x2 = x to undo norm or 0, x4 = rows. With fence!
.p2align 4
u_gate:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x9, [x19, #G_AG]
    stp     x9, x0, [x19, #G_ARGS]
    ldr     x9, [x19, #G_HG]
    stp     x9, x2, [x19, #(G_ARGS + 16)]
    ldr     x9, [x22, #E_WIDTH]
    stp     w9, w1, [x19, #G_INTS]
    ldr     x9, [x22, #E_N_EMBD]
    ldr     w10, [x28, #M_ACT]
    stp     w9, w10, [x19, #(G_INTS + 8)]
    mov     x0, #P_GATE
    add     x1, x4, #127
    lsr     x1, x1, #7
    mov     x2, x23
    mov     x3, #32
    bl      _metal_dispatch
    ldp     x29, x30, [sp], #16
    b       _metal_fence

// ---------------------------------------------------------------- model_forward_gpu

// int64_t model_forward_gpu(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want)
FUNC model_forward_gpu
    PROLOGUE
    sub     sp, sp, #128
    mov     x22, x0                         // engine
    mov     x25, x1                         // tokens
    mov     x23, x2                         // n
    mov     x24, x3                         // pos
    mov     x27, x4                         // want
    ldr     x28, [x22, #E_ARCH]             // model
    ADDR    x19, _metal_state
    // Validate / reset GDN recurrent state if any
    mov     x1, x23
    mov     x2, x24
    bl      _model_seek
    bl      _objc_autoreleasePoolPush
    str     x0, [sp]
    ldp     x9, x10, [x19, #G_XG]
    str     x9, [x19, #GX_XG]
    str     x10, [x19, #GX_YG]
    ldr     x9, [x19, #GX_PLE]
    str     x9, [x19, #GX_PLEG]

    // 1. Token embeddings in NEON directly into the GPU work buffer (any GGML quant!)
    mov     x26, #0
1:  mov     x0, x22
    ldrsw   x1, [x25, x26, lsl #2]
    ldr     x21, [x22, #E_N_EMBD]
    ldr     x20, [x19, #G_X]
    mul     x9, x26, x21
    add     x20, x20, x9, lsl #2
    mov     x2, x20
    bl      _bare_embed_row
    // Optional PLE: unscaled f16 copy into h + looked-up per_layer_token_embd
    ldr     x9, [x28, #M_PLE]
    cbz     x9, 15f
    ldr     x0, [x19, #GX_H_CPU]
    ldr     x9, [x22, #E_WIDTH]
    mul     x9, x9, x26
    add     x0, x0, x9, lsl #1
    mov     x1, x20
    mov     x2, x21
    bl      _k_to_f16
    ldr     x21, [x28, #M_PLE_TOTAL]
    ldr     x0, [x28, #M_PLE_EMBD_T]
    mov     x1, x21
    bl      _bare_type_row_bytes
    ldrsw   x10, [x25, x26, lsl #2]
    ldr     x9, [x28, #M_PLE_EMBD]
    madd    x1, x10, x0, x9
    ldr     x0, [x28, #M_PLE_EMBD_T]
    mov     x2, x21
    ldr     x3, [x19, #GX_PLE_CPU]
    mul     x9, x26, x21
    add     x3, x3, x9, lsl #2
    str     x3, [sp, #8]
    bl      _bare_dequant_row
    ldr     x0, [sp, #8]
    mov     x1, x21
    ldr     s0, [x28, #M_PLE_A]
    bl      _k_scale
15: ldr     w9, [x28, #M_EMBD_SCALE]
    movz    w10, #ONE_F32, lsl #16
    cmp     w9, w10
    b.eq    16f
    mov     x0, x20
    ldr     x1, [x22, #E_N_EMBD]
    fmov    s0, w9
    bl      _k_scale
16: add     x26, x26, #1
    cmp     x26, x23
    b.lo    1b

    // Save offset of last token in work buffer (for finish)
    sub     x9, x23, #1
    ldr     x10, [x22, #E_N_EMBD]
    mul     x9, x9, x10
    lsl     x9, x9, #2
    str     x9, [sp, #16]

    // Dispatch to Fast Q8_0 (Qwen3 with lookahead) vs General / Gemma Fused encoder
    ldr     x9, [x19, #GX_MODE]
    cmp     x9, #1
    ccmp    x23, #1, #0, eq
    b.eq    run_fast_q8

    // ==== Modes 0 (in-place universal) & 2 (Gemma 4 G8 fused) ====
    str     xzr, [sp, #24]                  // submitted command buffer count
    str     xzr, [sp, #56]                  // 1 when the end of a layer has made the h that comes next
    str     xzr, [x19, #GX_HYBRID]
    ldr     x9, [x19, #GX_MODE]
    cbnz    x9, 17f
    mov     x0, x22
    mov     x1, x23
    ldr     x9, [x19, #G_X]
    ldr     x10, [x19, #G_XG]
    sub     x2, x9, x10                     // cpu_minus_gpu
    ldr     x3, [x19, #G_HG]
    ldr     x4, [x19, #G_AG]
    ldr     x5, [x19, #G_BG]
    ldr     x6, [x19, #G_YG]
    ldr     x7, [x19, #G_EVENT]
    bl      _hybrid_begin
    str     x0, [x19, #GX_HYBRID]
17: bl      begin_enc

    // Optional PLE projection (Gemma 4 E2B/E4B)
    ldr     x9, [x28, #M_PLE]
    cbz     x9, start_layers
    ldr     x9, [x19, #GX_MODE]
    cmp     x9, #2
    ccmp    x23, #1, #0, eq
    b.eq    ple_fused_1
    // Unfused PLE (works for prompt in Mode 2 AND both single/prompt in Mode 0!)
    ldr     x0, [x19, #GX_PROJ]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x2, [x28, #M_PLE_TOTAL]
    ldr     x3, [x19, #G_AG]
    ldr     x4, [x22, #E_WIDTH]
    ldr     x9, [x19, #GX_MODE]
    cmp     x9, #0
    mov     w5, #TYPE_Q8_0
    mov     w9, #TYPE_B8
    csel    w5, w5, w9, eq
    bl      product
    bl      _metal_fence
    ldr     x9, [x19, #G_AG]
    ldr     x10, [x19, #GX_PNORM]
    stp     x9, x10, [x19, #G_ARGS]
    ldr     x9, [x19, #GX_PLE]
    str     x9, [x19, #(G_ARGS + 16)]
    ldr     x9, [x22, #E_WIDTH]
    ldp     x10, x11, [x28, #M_PLE]
    stp     w9, w10, [x19, #G_INTS]
    str     w11, [x19, #(G_INTS + 8)]
    mov     x0, #P_PLE
    ldr     x1, [x22, #E_N_LAYER]
    mov     x2, x23
    mov     x3, #32
    bl      _metal_dispatch
    bl      _metal_fence
    b       start_layers

ple_fused_1:
    ldr     x9, [x19, #GX_PROJ]
    ldr     x10, [x19, #GX_PNORM]
    stp     x9, x10, [x19, #G_ARGS]
    ldr     x9, [x19, #GX_PLE]
    ldr     x10, [x19, #G_XG]
    stp     x9, x10, [x19, #(G_ARGS + 16)]
    ldr     x9, [x22, #E_N_EMBD]
    lsr     x9, x9, #5
    ldr     x3, [x28, #M_PLE]
    stp     w9, w3, [x19, #G_INTS]
    ldr     s0, [x28, #M_EMBD_SCALE]
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    str     s0, [x19, #(G_INTS + 8)]
    mov     x0, #P_PLE_ONE
    ldr     x1, [x22, #E_N_LAYER]
    mov     x2, #1
    bl      _metal_dispatch

start_layers:
    ldr     x9, [x19, #GX_MODE]             // Mode 0 overwrites y (u5==1); only Mode 2 residual atomics need zero_yg
    cbz     x9, 1f
    cmp     x27, #WANT_HIDDEN               // a prompt leaves y as it is after the last layer, and product may add to it
    ccmp    x23, #1, #4, eq
    b.eq    1f
    cmp     x23, #8
    b.hi    1f
    bl      zero_yg
    bl      _metal_fence
1:
    ldr     x25, [x19, #G_LAYERS]
    mov     x26, #0
gen_layer:
    // Shared-KV shrink at layer == M_N_OWN (Gemma 4 E2B)
    ldr     x9, [x28, #M_N_OWN]
    cmp     x26, x9
    b.ne    30f
    cbz     x27, gen_done
    cmp     x27, #WANT_HIDDEN
    b.eq    30f
    bl      last_token

30: ADDR    x9, _wave
    ldr     x0, [x9, #WAVE_ON]
    cbz     x0, 300f
    bl      wave_meet
300:// Optional per-layer full skip (plan[layer] == 2): identity residual x <- x (0 extra RAM!)
    ldr     x9, [x19, #GX_SKIP]
    cbz     x9, 301f
    ldrb    w10, [x9, x26]
    cmp     w10, #2
    b.ne    301f
    str     xzr, [sp, #56]
    add     x26, x26, #1
    add     x25, x25, #ML_SIZE
    ldr     x9, [x22, #E_N_LAYER]
    cmp     x26, x9
    b.lo    gen_layer
    b       gen_done
301:// Check Gemma 4 G8/G4 fused single-token path (Mode 2 && n == 1)
    ldr     x9, [x19, #GX_MODE]
    cmp     x9, #2
    ccmp    x23, #1, #0, eq
    b.eq    gemma_single

    // ---- Unfused Universal Layer (works for n == 1 AND n > 1, Gemma4 12B, Qwen3.5, Llama, Qwen2, ...)
    // Pre-attention norm, if the end of the previous layer has not made it
    ldr     x9, [sp, #56]
    cbnz    x9, 33f
    mov     x0, #0
    movz    w1, #ONE_F32, lsl #16
    ldr     x2, [x25, #ML_ATTN_NORM]
    mov     x3, #1
    mov     w4, #0
    bl      u_close
33:
    ldr     w9, [x25, #ML_KIND]
    cbnz    w9, gpu_gdn

    // ---- Attention (universal)
    ldr     x0, [x25, #ML_Q]
    ldr     x1, [x22, #E_N_EMBD]
    ldp     x9, x10, [x25, #ML_HEAD]
    mul     x2, x9, x10
    ldr     w11, [x25, #ML_FLAGS]
    tst     w11, #MLF_ATTN_GATE
    lsl     x12, x2, #1
    csel    x2, x12, x2, ne
    ldr     x3, [x19, #G_AG]
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_Q
    bl      layer_product
    ldr     w9, [x25, #ML_OWN]
    cbz     w9, 31f
    ldr     x0, [x25, #ML_K]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x9, [x25, #ML_HEAD]
    ldr     x10, [x25, #ML_N_KV]
    mul     x2, x9, x10
    ldr     x3, [x19, #G_BG]
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_K
    bl      layer_product
    ldr     x0, [x25, #ML_V]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x9, [x25, #ML_HEAD]
    ldr     x10, [x25, #ML_N_KV]
    mul     x2, x9, x10
    ldr     x3, [x19, #G_BG]
    add     x3, x3, x2, lsl #2
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_V
    bl      layer_product
31: bl      _metal_fence

    // Split Q, K, V heads (optional bias, optional norm, optional RoPE)
    ldr     x0, [x19, #G_AG]
    ldr     x1, [x25, #ML_Q_NORM]
    mov     x2, #1
    ldr     x3, [x19, #G_QHG]
    ldr     x4, [x25, #ML_N_HEAD]
    mov     x5, #0
    ldr     x6, [x25, #ML_Q_BIAS]
    cmp     x1, #0
    cset    w7, ne                          // bit 0: do_norm
    ldr     w9, [x28, #M_ROPE_TYPE]
    orr     w7, w7, w9, lsl #1              // bit 1: interleaved
    ldr     w9, [x25, #ML_FLAGS]
    tst     w9, #MLF_ATTN_GATE
    orr     w10, w7, #4
    csel    w7, w10, w7, ne                 // bit 2: q_gated 2x stride
    bl      u_split

    ldr     w9, [x25, #ML_OWN]
    cbz     w9, 32f
    // K heads
    ldr     x0, [x19, #G_BG]
    ldr     x1, [x25, #ML_K_NORM]
    mov     x2, #1
    ldr     x3, [x25, #ML_KC]
    ldr     x4, [x25, #ML_N_KV]
    mov     x5, #1
    ldr     x6, [x25, #ML_K_BIAS]
    cmp     x1, #0
    cset    w7, ne
    ldr     w9, [x28, #M_ROPE_TYPE]
    orr     w7, w7, w9, lsl #1
    bl      u_split
    // V heads
    ldr     x4, [x25, #ML_N_KV]
    ldr     x9, [x25, #ML_HEAD]
    mul     x9, x9, x4
    ldr     x0, [x19, #G_BG]
    add     x0, x0, x9, lsl #2
    mov     x1, #0
    mov     x2, #0
    ldr     x3, [x25, #ML_VC]
    mov     x5, #1
    ldr     x6, [x25, #ML_V_BIAS]
    ldr     w9, [x25, #ML_FLAGS]
    tst     w9, #MLF_V_NORM
    cset    w7, ne                          // unit RMSNorm on V for Gemma 4
    bl      u_split
32: bl      _metal_fence
    END_IF_NONE gen_done

    // Attend (with optional Qwen3.5 sigmoid gate in G_AG)
    cmp     x23, #1
    mov     x3, #128
    mov     x9, #512
    csel    x3, x9, x3, eq
    ldr     w9, [x25, #ML_FLAGS]
    tst     w9, #MLF_ATTN_GATE
    ldr     x4, [x19, #G_AG]
    csel    x4, x4, xzr, ne
    bl      u_attend

    // Output projection O -> GX_YG + optional O bias
    ldr     x0, [x25, #ML_O]
    ldp     x9, x10, [x25, #ML_HEAD]
    mul     x1, x9, x10
    ldr     x2, [x22, #E_N_EMBD]
    ldr     x3, [x19, #GX_YG]
    mov     x4, x2
    mov     w5, #MB_O
    bl      layer_product
    bl      _metal_fence
    ldr     x0, [x19, #GX_YG]
    ldr     x1, [x25, #ML_O_BIAS]
    ldr     x2, [x22, #E_N_EMBD]
    mov     x3, x2
    bl      opt_bias
    ldr     x9, [x25, #ML_O_BIAS]
    cbz     x9, gpu_mlp
    bl      _metal_fence
    b       gpu_mlp

    // ---- GDN layer (Qwen3.5)
gpu_gdn:
    str     xzr, [sp, #80]                  // hybrid wait_val = 0
    ldr     x9, [x19, #GX_HYBRID]
    cbz     x9, 340f
    cmp     x23, #9
    b.lo    340f
    mov     x0, x22
    mov     x1, x26
    mov     x2, x23
    add     x3, sp, #64
    bl      _hybrid_plan_gdn_qk
    cbz     x0, 340f
    ldr     x0, [sp, #80]
    bl      hybrid_sig_enc
    ldr     x2, [sp, #64]
    b       341f
340:ldr     x2, [x28, #M_GDN_CH]
341:ldr     x0, [x25, #ML_Q]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x3, [x19, #G_AG]
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_Q
    bl      layer_product
    ldr     x9, [sp, #80]
    ldr     x2, [x28, #M_GDN_INNER]
    ldr     x10, [sp, #72]
    cmp     x9, #0
    csel    x2, x10, x2, ne
    ldr     x0, [x25, #ML_K]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x3, [x19, #G_BG]
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_K
    bl      layer_product
    ldr     x9, [x28, #M_GDN_INNER]
    ldr     x10, [x19, #G_BG]
    add     x13, x10, x9, lsl #2            // alpha out
    ldr     x14, [x28, #M_GDN_VH]
    add     x14, x14, #63
    and     x14, x14, #~63
    add     x14, x13, x14, lsl #2           // beta out
    stp     x13, x14, [sp, #32]
    ldr     x0, [x25, #ML_V]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x2, [x28, #M_GDN_VH]
    mov     x3, x13
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_V
    bl      layer_product
    ldr     x0, [x25, #ML_PLE_GATE]         // ssm_beta
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x2, [x28, #M_GDN_VH]
    ldr     x3, [sp, #40]
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_PLE_GATE
    bl      layer_product
    ldr     x9, [sp, #80]
    cbz     x9, 342f
    ldr     x0, [sp, #88]
    bl      hybrid_wait_enc
    b       343f
342:bl      _metal_fence
343:

    // conv35 + gates35 (with optional zero-reforward GDN trace capture)
    ldr     x12, [x25, #ML_INDEX]
    ldr     x10, [x28, #M_GDN_CH]
    mul     x9, x12, x10
    add     x9, x9, x9, lsl #1
    lsl     x13, x9, #2                     // conv byte offset for this rec layer
    ldr     x11, [x19, #GX_CONV]
    add     x9, x11, x13
    str     x9, [sp, #48]                   // conv_gpu (do not touch [sp+56] = has_h)
    ldr     x14, [x19, #GX_GDN_TRC_ON]
    cbz     x14, 344f
    ldr     x15, [x19, #GX_GDN_TRC_B]
    mul     x15, x15, x12
    mul     x16, x15, x10
    lsl     x16, x16, #2                    // off_ch = rec_idx * max_b * gdn_ch * 4
    ldr     x17, [x28, #M_GDN_VH]
    mul     x15, x15, x17
    lsl     x15, x15, #3                    // off_gb = rec_idx * max_b * gdn_vh * 8
    stp     x16, x15, [sp, #96]
    ldr     x11, [x19, #GX_GDN_TRC_C]
    add     x11, x11, x16                   // p3 = trace_c[rec_idx]
    ldr     x15, [x19, #GX_GDN_TRC_A]
    add     x15, x15, x16                   // p4 = trace_a[rec_idx]
    b       345f
344:ldr     x11, [x19, #GX_CG]              // p3 = GX_CG
    mov     x15, #0                         // p4 = 0
345:ldr     x10, [x19, #G_AG]
    stp     x10, x9, [x19, #G_ARGS]         // p0 = G_AG, p1 = conv_gpu
    ldr     x10, [x25, #ML_Q_NORM]          // p2 = conv1d weights
    stp     x10, x11, [x19, #(G_ARGS + 16)] // p2, p3
    str     x15, [x19, #(G_ARGS + 32)]      // p4 (trace_a or 0)
    ldr     x9, [x22, #E_WIDTH]
    ldr     x10, [x28, #M_GDN_CH]
    stp     w9, w10, [x19, #G_INTS]
    ldr     x11, [x28, #M_GDN_KH]
    lsl     w11, w11, #1
    // Fuse convolve_keep in-place when n==1 and untraced (saves 24 dispatches/tok + 3 loads/ch!)
    cmp     x23, #1
    ccmp    x14, #0, #0, eq
    cset    w16, eq
    stp     w11, w16, [x19, #(G_INTS + 8)]
    mov     x0, #P_CONVOLVE
    mov     x1, x23
    lsr     x2, x10, #7
    mov     x3, #32
    bl      _metal_dispatch
    ldp     x9, x10, [sp, #32]
    stp     x9, x10, [x19, #G_ARGS]
    ldr     x9, [x25, #ML_K_NORM]           // dt_bias
    ldr     x10, [x25, #ML_PLE_POST]        // ssm_a
    stp     x9, x10, [x19, #(G_ARGS + 16)]
    ldr     x9, [x19, #GX_GBG]
    ldr     x14, [x19, #GX_GDN_TRC_ON]
    cbz     x14, 346f
    ldr     x15, [sp, #104]                 // off_gb
    ldr     x9, [x19, #GX_GDN_TRC_GB]
    add     x9, x9, x15
346:str     x9, [x19, #(G_ARGS + 32)]
    ldr     x9, [x22, #E_WIDTH]
    ldr     x10, [x28, #M_GDN_VH]
    stp     w9, w10, [x19, #G_INTS]
    mov     x0, #P_DELTA_GATES
    mov     x1, x23
    add     x2, x10, #31
    lsr     x2, x2, #5
    mov     x3, #32
    bl      _metal_dispatch
    bl      _metal_fence

    // delta35 + conv_keep
    ldr     x9, [x25, #ML_INDEX]
    ldp     x10, x11, [x28, #M_GDN_KH]      // kh, vh
    mul     x9, x9, x11
    lsl     x13, x9, #16                    // state byte offset
    ldr     x12, [x19, #GX_STATE]
    add     x15, x12, x13                   // p1 = state_in
    ldr     x14, [x19, #GX_GDN_TRC_ON]
    cbz     x14, 347f
    ldp     x16, x17, [sp, #96]             // off_ch, off_gb
    ldr     x12, [x19, #GX_GDN_TRC_C]
    add     x12, x12, x16                   // p0 = trace_c[r]
    stp     x12, x15, [x19, #G_ARGS]        // p0, p1
    ldr     x12, [x19, #GX_GDN_TRC_GB]
    add     x12, x12, x17                   // p2 = trace_gb[r]
    ldr     x16, [x19, #GX_CG]              // p3 = GX_CG (vo output)
    stp     x12, x16, [x19, #(G_ARGS + 16)]
    ldr     x12, [x19, #GX_GDN_ST_BAK]
    add     x12, x12, x13                   // p4 = state_bak[r] (leaves GX_STATE untouched!)
    str     x12, [x19, #(G_ARGS + 32)]
    ldr     x9, [x28, #M_GDN_CH]            // u0 = gdn_ch
    stp     w9, w11, [x19, #G_INTS]
    stp     w10, w23, [x19, #(G_INTS + 8)]
    ldr     x9, [x22, #E_WIDTH]             // u4 = E_WIDTH, u5 = 0
    stp     w9, wzr, [x19, #(G_INTS + 16)]
    b       348f
347:ldr     x12, [x19, #GX_CG]
    stp     x12, x15, [x19, #G_ARGS]        // p0 = GX_CG, p1 = state
    ldr     x9, [x19, #GX_GBG]
    stp     x9, xzr, [x19, #(G_ARGS + 16)]  // p2 = GX_GBG, p3 = 0
    str     xzr, [x19, #(G_ARGS + 32)]      // p4 = 0
    ldr     x9, [x22, #E_WIDTH]
    stp     w9, w11, [x19, #G_INTS]
    stp     w10, w23, [x19, #(G_INTS + 8)]
    stp     wzr, wzr, [x19, #(G_INTS + 16)] // u4 = 0, u5 = 0
348:mov     x0, #P_DELTA
    mov     x1, x11
    mov     x2, #(GDN_DIM / 4)
    mov     x3, #32
    bl      _metal_dispatch
    // Skip convolve_keep when already fused into convolve (n==1 and untraced)
    ldr     x14, [x19, #GX_GDN_TRC_ON]
    cmp     x23, #1
    ccmp    x14, #0, #0, eq
    b.eq    3495f
    ldr     x9, [x19, #G_AG]
    ldr     x10, [sp, #48]                  // conv_gpu
    stp     x9, x10, [x19, #G_ARGS]         // p0 = G_AG, p1 = conv_gpu
    mov     x11, #0
    cbz     x14, 349f
    ldr     x12, [x19, #GX_CONV]
    sub     x13, x10, x12                   // conv byte offset
    ldr     x11, [x19, #GX_GDN_CV_BAK]
    add     x11, x11, x13                   // p4 = conv_bak (leaves GX_CONV untouched!)
349:str     x11, [x19, #(G_ARGS + 32)]
    ldr     x9, [x22, #E_WIDTH]
    ldr     x10, [x28, #M_GDN_CH]
    stp     w9, w10, [x19, #G_INTS]
    str     w23, [x19, #(G_INTS + 8)]
    mov     x0, #P_CONVOLVE_KEEP
    lsr     x1, x10, #7
    mov     x2, #1
    mov     x3, #32
    bl      _metal_dispatch
3495:bl      _metal_fence

    END_IF_NONE gen_done
    // gate35 + ssm_out
    ldr     x9, [x22, #E_WIDTH]
    str     w9, [x19, #G_INTS]              // ensure u0 = E_WIDTH for delta_out
    ldp     x9, x10, [x28, #M_GDN_KH]
    ldr     x11, [x19, #GX_CG]
    add     x9, x11, x9, lsl #10
    ldr     x12, [x25, #ML_GDN_NORM]
    stp     x9, x12, [x19, #G_ARGS]
    ldr     x9, [x19, #G_BG]
    ldr     x11, [x19, #G_HG]
    stp     x9, x11, [x19, #(G_ARGS + 16)]
    mov     x0, #P_DELTA_OUT
    mov     x1, x23
    mov     x2, x10
    mov     x3, #32
    bl      _metal_dispatch
    bl      _metal_fence
    ldr     x0, [x25, #ML_O]
    ldr     x1, [x28, #M_GDN_INNER]
    ldr     x2, [x22, #E_N_EMBD]
    ldr     x3, [x19, #GX_YG]
    mov     x4, x2
    mov     w5, #MB_O
    bl      layer_product
    bl      _metal_fence

    // ---- MLP (unfused universal)
gpu_mlp:
    ONLY_LAST_MATTERS
    b.ne    1f
    bl      last_token
1:
    // Optional MLP-only skip (plan[layer] == 1): merge attention y into x with ML_ATTN_POST + ML_SCALE, skip MLP+PLE
    ldr     x9, [x19, #GX_SKIP]
    cbz     x9, 10f
    ldrb    w10, [x9, x26]
    cmp     w10, #1
    b.ne    10f
    ldr     x0, [x25, #ML_ATTN_POST]
    ldr     w1, [x25, #ML_SCALE]
    mov     x2, #0
    mov     x3, #0
    str     xzr, [sp, #56]
    cmp     x0, #0
    cset    w4, eq
    bl      u_close
    add     x26, x26, #1
    add     x25, x25, #ML_SIZE
    ldr     x9, [x22, #E_N_LAYER]
    cmp     x26, x9
    b.lo    gen_layer
    b       gen_done
10:
    ldr     x0, [x25, #ML_ATTN_POST]
    movz    w1, #ONE_F32, lsl #16
    ldr     x2, [x25, #ML_FFN_NORM]
    mov     x3, #1
    cmp     x0, #0
    cset    w4, eq                          // bit0: plain add_y if attn_post == NULL
    bl      u_close

    // MLP. One token and one format: a = act(gate h) (up h) in one go
    cmp     x23, #1
    b.ne    35f
    add     x9, x25, #ML_TYPES
    ldrb    w5, [x9, #MB_GATE]
    ldrb    w10, [x9, #MB_UP]
    ldr     x9, [x19, #GX_MODE]
    mov     w11, #TYPE_B8
    cmp     x9, #0
    csel    w5, w5, w11, eq
    csel    w10, w10, w11, eq
    cmp     w5, w10
    b.ne    35f
    mov     w11, #MB_GATE
    BP4_REMAP w11
    ldr     x9, [x25, #ML_GATE]
    ldp     x10, x11, [x19, #G_HG]          // h, a
    stp     x9, x10, [x19, #G_ARGS]
    ldr     x9, [x25, #ML_UP]
    stp     x11, x9, [x19, #(G_ARGS + 16)]
    ldr     x9, [x22, #E_N_EMBD]
    lsr     x9, x9, #5
    str     w9, [x19, #G_INTS]
    ldr     x1, [x25, #ML_FF]
    str     w1, [x19, #(G_INTS + 12)]       // u3 = ff rows (bounds check for 2-row/sg sequential feed_rows)
    ldr     w9, [x28, #M_ACT]
    cmp     w9, #ACT_GEGLU
    mov     x0, #P_SILU
    mov     x9, #P_GELU
    csel    x0, x9, x0, eq
    add     x0, x0, x5
    add     x11, x1, #3                     // row formats: 2 SIMD groups x 2 rows = 4 rows/TG (sequential gate-then-up)
    lsr     x11, x11, #2
    add     x10, x1, #31
    lsr     x10, x10, #5
    ROWS_APART w5, w9
    csel    x1, x11, x10, eq
    mov     x2, #1
    mov     x3, #64                         // 2 SIMD groups for both row & tiled sequential gate-then-up
    bl      _metal_dispatch
    bl      _metal_fence
    ldr     x6, [x19, #G_AG]
    b       36f

35: str     xzr, [sp, #80]
    ldr     x9, [x19, #GX_HYBRID]
    cbz     x9, 350f
    cmp     x23, #9
    b.lo    350f
    mov     x0, x22
    mov     x1, x26
    mov     x2, x23
    add     x3, sp, #64
    bl      _hybrid_plan_mlp_gu
    cbz     x0, 350f
    ldr     x0, [sp, #80]
    bl      hybrid_sig_enc
    ldr     x2, [sp, #64]
    b       351f
350:ldr     x2, [x25, #ML_FF]
351:ldr     x0, [x25, #ML_GATE]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x3, [x19, #G_AG]
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_GATE
    bl      layer_product
    ldr     x9, [sp, #80]
    ldr     x2, [x25, #ML_FF]
    ldr     x10, [sp, #72]
    cmp     x9, #0
    csel    x2, x10, x2, ne
    ldr     x0, [x25, #ML_UP]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x3, [x19, #G_BG]
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_UP
    bl      layer_product
    ldr     x9, [sp, #80]
    cbz     x9, 352f
    ldr     x0, [sp, #88]
    bl      hybrid_wait_enc
    b       353f
352:bl      _metal_fence
353:
    ldr     x0, [x19, #G_BG]
    ldr     x1, [x22, #E_WIDTH]
    mov     x2, #0
    ldr     x4, [x25, #ML_FF]
    bl      u_gate
    ldr     x6, [x19, #G_HG]
36: str     xzr, [sp, #80]
    ldr     x9, [x19, #GX_HYBRID]
    cbz     x9, 360f
    cmp     x23, #9
    b.lo    360f
    mov     x0, x22
    mov     x1, x26
    mov     x2, x23
    add     x3, sp, #64
    bl      _hybrid_plan_mlp_down
    ldr     x6, [x19, #G_HG]
    cbz     x0, 360f
    ldr     x0, [sp, #80]
    bl      hybrid_sig_enc
    ldr     x6, [x19, #G_HG]
    ldr     x2, [sp, #64]
    b       361f
360:ldr     x2, [x22, #E_N_EMBD]
361:ldr     x0, [x25, #ML_DOWN]
    ldr     x1, [x25, #ML_FF]
    ldr     x3, [x19, #GX_YG]
    ldr     x4, [x22, #E_N_EMBD]
    mov     w5, #MB_DOWN
    bl      layer_product_of
    ldr     x9, [sp, #80]
    cbz     x9, 362f
    ldr     x0, [sp, #88]
    bl      hybrid_wait_enc
    b       363f
362:bl      _metal_fence
363:

    // Optional PLE (Gemma 4 E2B/E4B)
    ldr     x9, [x28, #M_PLE]
    cbz     x9, close_gen_layer
    ldr     x0, [x25, #ML_FFN_POST]
    movz    w1, #ONE_F32, lsl #16
    mov     x2, #0
    mov     x3, #2                          // h = norm(x) without weight
    mov     w4, #0
    bl      u_close
    ldr     x0, [x25, #ML_PLE_GATE]
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x2, [x28, #M_PLE]
    ldr     x3, [x19, #G_AG]
    ldr     x4, [x22, #E_WIDTH]
    mov     w5, #MB_PLE_GATE
    bl      layer_product
    bl      _metal_fence
    ldp     x4, x1, [x28, #M_PLE]
    ldr     x0, [x19, #GX_PLEG]
    mul     x9, x4, x26
    add     x0, x0, x9, lsl #2
    ldr     x2, [x19, #GX_XG]
    bl      u_gate
    ldr     x0, [x25, #ML_PLE_PROJ]
    ldr     x1, [x28, #M_PLE]
    ldr     x2, [x22, #E_N_EMBD]
    ldr     x3, [x19, #GX_YG]
    mov     x4, x2
    mov     w5, #MB_PLE_PROJ
    bl      layer_product
    bl      _metal_fence
    b       close_gen_layer

    // ==== Mode 2: one token (Gemma 4 E2B) ====
gemma_single:
    ldr     x9, [x25, #ML_Q]
    ldr     x10, [x19, #GX_XG]
    stp     x9, x10, [x19, #G_ARGS]
    ldr     x9, [x25, #ML_ATTN_NORM]
    ldp     x10, x11, [x25, #ML_Q_NORM]
    stp     x9, x10, [x19, #(G_ARGS + 16)]
    ldr     x3, [x25, #ML_HEAD]
    ldr     x10, [x25, #ML_ROPE]
    mul     x9, x24, x3
    add     x10, x10, x9, lsl #2
    stp     x11, x10, [x19, #(G_ARGS + 32)]
    ldr     x12, [x25, #ML_RING]
    udiv    x9, x24, x12
    msub    x9, x9, x12, x24
    mul     x9, x9, x3
    ldp     x10, x11, [x25, #ML_KC]
    add     x10, x10, x9, lsl #1
    add     x11, x11, x9, lsl #1
    ldr     x9, [x19, #G_QHG]
    stp     x9, x10, [x19, #(G_ARGS + 48)]
    str     x11, [x19, #(G_ARGS + 64)]
    ldr     x9, [x22, #E_N_EMBD]
    lsr     x9, x9, #5
    ldp     x1, x10, [x25, #ML_N_HEAD]
    stp     w9, w1, [x19, #G_INTS]
    stp     w10, w12, [x19, #(G_INTS + 8)]
    ldr     w9, [x25, #ML_FLAGS]
    tst     w9, #MLF_K_IS_V
    cset    w9, ne
    str     w9, [x19, #(G_INTS + 16)]
    ldr     w9, [x25, #ML_OWN]
    mul     x10, x10, x9
    add     x1, x1, x10, lsl #1
    mov     x2, #1
    lsr     x0, x3, #9                      // 256 or 512 values per head
    lsl     x0, x0, #6
    ldr     x9, [x19, #GX_ACT_G4]
    cmp     x9, #0
    mov     x9, #(P_PROJECT2 + TYPE_B8)
    mov     x10, #(P_PROJECT2 + TYPE_G4)
    csel    x9, x10, x9, ne
    add     x0, x0, x9
    mov     x3, #512
    bl      _metal_dispatch
    bl      _metal_fence
    mov     x3, #512
    mov     x4, #0
    bl      u_attend
    ldr     x0, [x25, #ML_O]
    ldp     x9, x10, [x25, #ML_HEAD]
    mul     x1, x9, x10
    ldr     x2, [x19, #G_HG]
    ldr     x3, [x19, #GX_YG]
    bl      residual
    bl      _metal_fence
    ldr     x0, [x25, #ML_ATTN_POST]
    movz    w1, #ONE_F32, lsl #16
    ldr     x2, [x25, #ML_FFN_NORM]
    mov     x3, #1                          // fuse G_HG = norm(x) * ffn_norm at zero extra dispatch cost!
    mov     w4, #0
    bl      u_close
    ldr     x9, [x25, #ML_GATE]
    ldr     x10, [x19, #G_HG]
    stp     x9, x10, [x19, #G_ARGS]
    ldr     x9, [x19, #G_AG]
    ldr     x10, [x25, #ML_UP]
    stp     x9, x10, [x19, #(G_ARGS + 16)]
    ldr     x9, [x22, #E_N_EMBD]
    lsr     x10, x9, #5
    str     w10, [x19, #G_INTS]
    mov     x0, #(P_GELU + TYPE_B8)
    ldr     x9, [x19, #GX_ACT_G4]
    cmp     x9, #0
    mov     x10, #(P_GELU + TYPE_G4)
    csel    x0, x10, x0, ne
    ldr     x1, [x25, #ML_FF]
    lsr     x1, x1, #5
    mov     x2, #1
    mov     x3, #32
    bl      _metal_dispatch
    bl      _metal_fence
    ldr     x0, [x25, #ML_DOWN]
    ldr     x1, [x25, #ML_FF]
    ldr     x2, [x19, #G_AG]
    ldr     x3, [x19, #GX_YG]
    bl      residual
    bl      _metal_fence
    // Optional PLE fused
    ldr     x9, [x28, #M_PLE]
    cbz     x9, close_gen_layer
    ldr     x0, [x25, #ML_FFN_POST]
    movz    w1, #ONE_F32, lsl #16
    mov     x2, #0
    mov     x3, #0
    mov     w4, #0
    bl      u_close
    ldr     x9, [x25, #ML_PLE_GATE]
    ldr     x10, [x19, #GX_XG]
    stp     x9, x10, [x19, #G_ARGS]
    stp     xzr, xzr, [x19, #(G_ARGS + 16)]
    ldr     x9, [x19, #G_HG]
    ldr     x10, [x19, #GX_PLEG]
    ldr     x11, [x28, #M_PLE]
    mul     x12, x11, x26
    add     x10, x10, x12, lsl #2
    stp     x9, x10, [x19, #(G_ARGS + 32)]
    ldr     x9, [x22, #E_N_EMBD]
    lsr     x10, x9, #5
    str     w10, [x19, #G_INTS]
    mov     x0, #P_GATE_PLE
    lsr     x1, x11, #5
    mov     x2, #1
    lsr     x3, x9, #3
    bl      _metal_dispatch
    bl      _metal_fence
    ldr     x0, [x25, #ML_PLE_PROJ]
    ldr     x1, [x28, #M_PLE]
    ldr     x2, [x19, #G_HG]
    ldr     x3, [x19, #GX_YG]
    bl      residual_exact
    bl      _metal_fence

close_gen_layer:
    ldr     x9, [x28, #M_PLE]
    ldr     x0, [x25, #ML_FFN_POST]
    ldr     x10, [x25, #ML_PLE_POST]
    cmp     x9, #0
    csel    x0, x0, x10, eq
    ldr     w1, [x25, #ML_SCALE]
    // The norm that comes next in the same go, except where other kernels (mode 2) or fewer tokens follow
    add     x26, x26, #1
    ldr     x9, [x22, #E_N_LAYER]
    cmp     x26, x9
    b.hs    1f
    ldr     x2, [x25, #(ML_SIZE + ML_ATTN_NORM)]
    ldr     x9, [x19, #GX_MODE]
    cmp     x23, #1
    ccmp    x9, #2, #0, eq
    csel    x2, xzr, x2, eq
    ldr     x9, [x28, #M_N_OWN]
    cmp     x26, x9
    ccmp    x23, #1, #4, eq
    csel    x2, x2, xzr, eq
    b       2f
1:  ldr     x2, [x19, #G_OUTNORMG]
    cmp     x27, #WANT_DIRECT
    csel    x2, x2, xzr, eq
2:  cmp     x2, #0
    cset    x3, ne
    str     x3, [sp, #56]
    cmp     x0, #0
    cset    w4, eq                          // plain add_y if no post norm
    bl      u_close

    add     x25, x25, #ML_SIZE
    ldr     x9, [x22, #E_N_LAYER]
    cmp     x26, x9
    b.hs    gen_done
    // The GPU starts with the first layer while the others are encoded. Long prompts (n > 32): one buffer per SPLIT layers.
    // When hybrid GPU+CPU AMX is active, keep all layers in ONE command buffer so hybrid_drain runs lockstep without split pauses.
    ldr     x9, [x19, #GX_HYBRID]
    cbnz    x9, gen_layer
    cmp     x26, #1
    b.eq    1f
    cmp     x23, #32
    b.ls    gen_layer
    tst     x26, #(SPLIT - 1)
    b.ne    gen_layer
1:  mov     x0, x20
    MSG     S_END
    mov     x0, x21
    MSG     S_COMMIT
    ldr     x9, [sp, #24]
    ADDR    x10, gpu_cmds
    str     x21, [x10, x9, lsl #3]
    add     x9, x9, #1
    str     x9, [sp, #24]
    bl      begin_enc
    b       gen_layer

gen_done:
    // Last token hidden state GPU address (note: GX_XG may have shifted on shared-KV shrink!)
    ldr     x9, [x22, #E_N_EMBD]
    sub     x10, x23, #1
    mul     x9, x9, x10
    ldr     x25, [x19, #GX_XG]
    add     x25, x25, x9, lsl #2            // GPU addr of last token x
    cmp     x27, #WANT_HIDDEN
    b.ne    38f
    cmp     x23, #16
    b.hi    gen_wait
    // Batched screen2_b / screen4_b for ALL n (<= 16) verify tokens (1 or 2 dispatches of <= 8 tokens)
    ldr     x9, [x19, #G_SCREENG]
    cbz     x9, gen_wait
    ldr     x10, [x19, #GX_XG]
    stp     x9, x10, [x19, #G_ARGS]
    ldr     x9, [x19, #GX_SCR_GPU]
    ldr     x10, [x19, #G_OUTNORMG]
    stp     x9, x10, [x19, #(G_ARGS + 16)]
    ldr     x9, [x22, #E_N_EMBD]
    cmp     x23, #8
    mov     x12, #8
    csel    x12, x23, x12, ls
    stp     w9, w12, [x19, #G_INTS]
    ldr     x9, [x19, #GX_SCR_STRIDE]
    str     w9, [x19, #(G_INTS + 8)]
    ldr     w9, [x28, #M_SCREEN_BITS]
    cmp     x23, #1
    mov     x10, #P_SCREEN
    mov     x11, #P_SCREENS
    csel    x10, x10, x11, eq
    add     x0, x9, x10                     // single-token screen_2/4 or batched screens_2/4
    ldr     x1, [x22, #E_N_VOCAB]
    add     x1, x1, #31
    lsr     x1, x1, #5
    mov     x2, #1
    mov     x3, #32
    bl      _metal_dispatch
    cmp     x23, #8
    b.ls    gen_wait
    // Second chunk: tokens 8 .. x23-1
    ldr     x9, [x22, #E_N_EMBD]
    ldr     x10, [x19, #GX_XG]
    add     x10, x10, x9, lsl #5            // + 8 * embd * 4
    str     x10, [x19, #(G_ARGS + 8)]
    ldr     x9, [x19, #GX_SCR_STRIDE]
    ldr     x10, [x19, #GX_SCR_GPU]
    add     x10, x10, x9, lsl #5            // + 8 * scr_stride * 4
    str     x10, [x19, #(G_ARGS + 16)]
    sub     x12, x23, #8
    str     w12, [x19, #(G_INTS + 4)]
    ldr     w9, [x28, #M_SCREEN_BITS]
    add     x0, x9, #P_SCREENS
    ldr     x1, [x22, #E_N_VOCAB]
    add     x1, x1, #31
    lsr     x1, x1, #5
    mov     x2, #1
    mov     x3, #32
    bl      _metal_dispatch
    b       gen_wait
38: cmp     x27, #WANT_DIRECT
    b.ne    39f
    ldr     x0, [x19, #GX_OUT]              // h is norm(x) since the last layer: the output matrix is one as any other
    ldr     x1, [x22, #E_N_EMBD]
    ldr     x2, [x22, #E_N_VOCAB]
    ldr     x3, [x19, #G_LOGITSG]
    mov     x4, x2
    ldr     w5, [x22, #E_OUT_TYPE]
    bl      product                         // x23 is 1 since the last layer
    b       gen_wait
39: cmp     x27, #WANT_TOP
    b.ne    gen_wait
    ldr     x9, [x19, #G_SCREENG]
    stp     x9, x25, [x19, #G_ARGS]
    ldr     x9, [x19, #G_LOGITSG]
    ldr     x10, [x19, #G_OUTNORMG]
    stp     x9, x10, [x19, #(G_ARGS + 16)]
    ldr     x9, [x22, #E_N_EMBD]
    str     w9, [x19, #G_INTS]
    ldr     w9, [x28, #M_SCREEN_BITS]
    add     x0, x9, #P_SCREEN                 // of 2 or 4 bits
    ldr     x1, [x22, #E_N_VOCAB]
    add     x1, x1, #31
    lsr     x1, x1, #5
    mov     x2, #1
    mov     x3, #32
    bl      _metal_dispatch

gen_wait:
    mov     x0, x20
    MSG     S_END
    ADDR    x9, _wave
    ldr     x9, [x9, #WAVE_ON]
    cbz     x9, 1f
    mov     x0, #0
    bl      wave_meet
1:
    mov     x0, x21
    MSG     S_COMMIT
    ldr     x9, [x19, #GX_HYBRID]
    cbz     x9, 41f
    mov     x0, x22
    bl      _hybrid_drain                   // runs CPU AMX splits concurrently with the GPU CB via SharedEvent
41: mov     x0, x21
    MSG     S_WAIT
    ldr     x20, [sp, #24]
    ADDR    x24, gpu_cmds
    str     x21, [x24, x20, lsl #3]
    mov     x21, #0
    mov     x26, #1
40: ldr     x0, [x24, x21, lsl #3]
    MSG     S_STATUS
    cmp     x0, #4
    csel    x26, x26, xzr, eq
    ldr     x0, [x24, x21, lsl #3]
    bl      _metal_gpu_record_cb
    add     x21, x21, #1
    cmp     x21, x20
    b.ls    40b
    cbz     x26, gpu_exit
    cbz     x27, gpu_exit
    cmp     x27, #WANT_HIDDEN
    b.eq    gpu_exit
    // Exact logits of last token in NEON via _bare_finish (+ optional softcap)
    ADDR    x9, _wave
    ldr     x9, [x9, #WAVE_ON]
    cbz     x9, 1f
    bl      _wave_idle
1:  mov     x0, x22
    ldr     x1, [x19, #G_X]
    ldr     x9, [x19, #G_XG]
    sub     x9, x25, x9
    add     x1, x1, x9
    mov     x2, x27
    bl      _bare_finish
    ldr     s0, [x28, #M_CAP]
    fcmp    s0, #0.0
    b.eq    gpu_exit
    ldr     x0, [x22, #E_LOGITS]
    ldr     x1, [x22, #E_N_VOCAB]
    bl      _k_softcap
    b       gpu_exit

    // ==== Mode 1: one token (Qwen3), and the next one encoded ahead ====
run_fast_q8:
    ldr     x21, [x19, #G_AHEAD]
    str     xzr, [x19, #G_AHEAD]
    cbz     x21, 50f
    ldr     x9, [x19, #GX_ACT_G4]
    cbnz    x9, 49f
    ldr     x9, [x19, #G_AHEAD_AT]
    cmp     x9, x24
    ccmp    x23, #1, #0, eq
    ccmp    x27, #WANT_TOP, #0, eq
    b.eq    51f
49: mov     x0, x21
    bl      _objc_release
50: bl      encode_fast_q8
51: mov     x0, x21
    MSG     S_COMMIT
    str     x21, [sp, #24]
    // Lookahead encode next decode pass while GPU runs this one (skip during G4 draft!)
    ldr     x9, [x19, #GX_ACT_G4]
    cbnz    x9, 52f
    cmp     x23, #1
    ccmp    x27, #WANT_TOP, #0, eq
    b.ne    52f
    add     x24, x24, #1
    ldr     x9, [x22, #E_N_CTX]
    cmp     x24, x9
    b.hs    52f
    bl      encode_fast_q8
    str     x21, [x19, #G_AHEAD]
    str     x24, [x19, #G_AHEAD_AT]
52: ldr     x21, [sp, #24]
    mov     x0, x21
    MSG     S_WAIT
    mov     x0, x21
    MSG     S_STATUS
    cmp     x0, #4
    cset    x26, eq
    mov     x0, x21
    bl      _metal_gpu_record_cb
    mov     x0, x21
    bl      _objc_release
    cbz     x26, gpu_exit
    cbz     x27, gpu_exit
    cmp     x27, #WANT_HIDDEN
    b.eq    gpu_exit
    mov     x0, x22
    ldr     x1, [x19, #G_X]
    ldr     x9, [sp, #16]
    add     x1, x1, x9
    mov     x2, x27
    bl      _bare_finish

gpu_exit:
    ldr     x0, [sp]
    bl      _objc_autoreleasePoolPop
    mov     x0, x26
    add     sp, sp, #128
    EPILOGUE

// Encodes one Mode 1 (Qwen3 G8) pass into retained command buffer x21.
.p2align 4
encode_fast_q8:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      begin_enc
    mov     x0, x21
    bl      _objc_retain
    ldr     x25, [x19, #G_LAYERS]
    mov     x26, #0
fq_layer:
    ldr     x9, [x25, #ML_Q]
    ldr     x10, [x19, #G_XG]
    stp     x9, x10, [x19, #G_ARGS]
    ldr     x9, [x25, #ML_ATTN_NORM]
    ldr     x10, [x25, #ML_Q_NORM]
    stp     x9, x10, [x19, #(G_ARGS + 16)]
    ldr     x9, [x25, #ML_K_NORM]
    ldr     x10, [x19, #G_ROPEG]
    add     x10, x10, x24, lsl #9
    stp     x9, x10, [x19, #(G_ARGS + 32)]
    ldr     x9, [x19, #G_QHG]
    ldp     x10, x11, [x25, #ML_KC]
    add     x10, x10, x24, lsl #8
    add     x11, x11, x24, lsl #8
    stp     x9, x10, [x19, #(G_ARGS + 48)]
    str     x11, [x19, #(G_ARGS + 64)]
    ldp     x9, x10, [x22, #E_N_EMBD]
    ldr     x11, [x22, #E_N_KV]
    ldr     x12, [x22, #E_N_CTX]
    lsr     x13, x9, #5
    stp     w13, w10, [x19, #G_INTS]
    stp     w11, w12, [x19, #(G_INTS + 8)]
    mov     x0, #(P_PROJECT1 + TYPE_B8)
    ldr     x14, [x19, #GX_ACT_G4]
    cmp     x14, #0
    mov     x15, #(P_PROJECT1 + TYPE_G4)
    csel    x0, x15, x0, ne
    add     x1, x10, x11, lsl #1
    mov     x2, #1
    lsr     x3, x9, #1
    bl      _metal_dispatch
    bl      _metal_fence
    mov     x4, #0
    bl      u_attend
    ldr     x0, [x25, #ML_O]
    ldr     x1, [x22, #E_N_HEAD]
    lsl     x1, x1, #7
    ldr     x2, [x19, #G_HG]
    ldr     x3, [x19, #G_XG]
    bl      residual
    bl      _metal_fence
    // norm, gate, output
    mov     x0, #0
    movz    w1, #ONE_F32, lsl #16
    ldr     x2, [x25, #ML_FFN_NORM]
    mov     x3, #1
    mov     w4, #0
    bl      u_close
    ldr     x9, [x25, #ML_GATE]
    ldr     x10, [x19, #G_HG]
    stp     x9, x10, [x19, #G_ARGS]
    ldr     x9, [x19, #G_AG]                // not in place: groups read all of h
    ldr     x10, [x25, #ML_UP]
    stp     x9, x10, [x19, #(G_ARGS + 16)]
    ldr     x9, [x22, #E_N_EMBD]
    lsr     x10, x9, #5
    str     w10, [x19, #G_INTS]
    mov     x0, #(P_SILU + TYPE_B8)
    ldr     x14, [x19, #GX_ACT_G4]
    cmp     x14, #0
    mov     x15, #(P_SILU + TYPE_G4)
    csel    x0, x15, x0, ne
    ldr     x1, [x22, #E_N_FF]
    lsr     x1, x1, #5
    mov     x2, #1
    mov     x3, #32
    bl      _metal_dispatch
    bl      _metal_fence
    ldr     x0, [x25, #ML_DOWN]
    ldr     x1, [x22, #E_N_FF]
    ldr     x2, [x19, #G_AG]
    ldr     x3, [x19, #G_XG]
    bl      residual
    bl      _metal_fence

fq_next:
    add     x25, x25, #ML_SIZE
    add     x26, x26, #1
    ldr     x9, [x22, #E_N_LAYER]
    cmp     x26, x9
    b.lo    fq_layer

    ldr     x10, [x19, #G_SCREENG]
    ldr     x11, [x19, #G_XG]
    stp     x10, x11, [x19, #G_ARGS]
    ldr     x10, [x19, #G_LOGITSG]
    ldr     x11, [x19, #GX_SCR_GPU]
    cmp     x27, #WANT_HIDDEN
    csel    x10, x11, x10, eq
    ldr     x11, [x19, #G_OUTNORMG]
    stp     x10, x11, [x19, #(G_ARGS + 16)]
    ldr     x10, [x22, #E_N_EMBD]
    str     w10, [x19, #G_INTS]
    cmp     x27, #WANT_TOP
    ccmp    x27, #WANT_HIDDEN, #4, ne
    b.ne    fq_end
    mov     x0, #(P_SCREEN + 2)
    ldr     x1, [x22, #E_N_VOCAB]
    add     x1, x1, #31
    lsr     x1, x1, #5
    mov     x2, #1
    mov     x3, #32
    bl      _metal_dispatch
fq_end:
    mov     x0, x20
    MSG     S_END
    ldp     x29, x30, [sp], #16
    ret

// void model_gpu_wire(void): the first command buffer that uses the weights waits until all their pages are attached to
// the GPU, 120 ms for 5 GB. An empty one, sent as soon as the buffers exist, gets this done while the rest is set up.
FUNC model_gpu_wire
    PROLOGUE
    ADDR    x19, _metal_state
    bl      _objc_autoreleasePoolPush
    mov     x23, x0
    bl      begin_enc
    mov     x0, x20
    MSG     S_END
    mov     x0, x21
    MSG     S_COMMIT
    mov     x0, x23
    bl      _objc_autoreleasePoolPop
    EPILOGUE

// int64_t model_gpu_output(const uint8_t *w, int64_t bytes): the matrix that WANT_DIRECT scores with, for the GPU to
// see, or 0 when it is no longer needed: as long as it is there, its memory cannot serve for anything else.
// Returns 0 on failure. No pass may be running.
FUNC model_gpu_output
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    ADDR    x19, _metal_state
    ldr     x2, [x19, #GX_NBUFS]
    cbz     x0, 1f
    and     x9, x0, #0x3fff                 // from a page to another
    str     x9, [sp, #24]
    sub     x0, x0, x9
    add     x1, x1, x9
    bl      _metal_wrap
    cbz     x0, 2f
    ldr     x9, [sp, #24]
    add     x9, x0, x9
    ldr     x10, [x19, #GX_NBUFS]
    add     x10, x10, #1
    str     x10, [x19, #GX_NBUFS]
    b       3f
1:  ldr     x9, [x19, #GX_OUT]
    cbz     x9, 2f
    sub     x2, x2, #1
    str     x2, [x19, #GX_NBUFS]
    ldr     x10, [x19, #GX_RW_MASK]
    mov     x11, #1
    lsl     x11, x11, x2
    bic     x10, x10, x11
    str     x10, [x19, #GX_RW_MASK]
    add     x9, x19, #G_BUFS
    ldr     x0, [x9, x2, lsl #3]
    bl      _objc_release
    mov     x9, #0
3:  str     x9, [x19, #GX_OUT]
    mov     x0, #1
2:  ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// const float *model_gpu_x(void): CPU-readable pointer to the GPU residual buffer G_X
FUNC model_gpu_x
    ADDR    x9, _metal_state
    ldr     x0, [x9, #G_X]
    ret

// int64_t model_gpu_mode(void): returns GX_MODE (0=in-place, 1=fast_q8, 2=gemma_fused)
FUNC model_gpu_mode
    ADDR    x9, _metal_state
    ldr     x0, [x9, #GX_MODE]
    ret

// const float *model_gpu_screen_scores(int64_t tok_idx): returns CPU pointer to token tok_idx's batched screen scores
FUNC model_gpu_screen_scores
    ADDR    x9, _metal_state
    ldr     x10, [x9, #GX_SCR_CPU]
    cbz     x10, 1f
    ldr     x11, [x9, #GX_SCR_STRIDE]
    mul     x11, x11, x0
    add     x0, x10, x11, lsl #2
    ret
1:  mov     x0, #0
    ret

// int64_t model_gpu_attach_draft(engine *e, void *buf, size_t bytes, const mlayer *offs,
//                                int64_t ple_proj_off, int64_t scr_off, screen_fix *scr_fix)
FUNC model_gpu_attach_draft
    PROLOGUE
    sub     sp, sp, #48
    mov     x22, x0                         // engine
    mov     x23, x1                         // buf
    mov     x24, x2                         // bytes
    mov     x25, x3                         // offs (mlayer array)
    mov     x26, x4                         // ple_proj_off (-1 if none)
    stp     x5, x6, [sp, #16]               // scr_off (-1 if none), scr_fix
    ADDR    x19, _metal_state
    bl      _objc_autoreleasePoolPush
    str     x0, [sp]
    ldr     x20, [x19, #GX_NBUFS]
    cmp     x20, #16
    b.hs    90f
    mov     x0, x23
    mov     x1, x24
    mov     x2, x20
    bl      _metal_wrap
    cbz     x0, 90f
    mov     x27, x0                         // draft_gpu base address
    add     x20, x20, #1
    str     x20, [x19, #GX_NBUFS]
    cmp     x26, #0
    b.lt    1f
    add     x9, x27, x26
    str     x9, [x19, #GX_DRAFT_PROJ]
    b       2f
1:  str     xzr, [x19, #GX_DRAFT_PROJ]
2:  ldp     x9, x10, [sp, #16]
    cmp     x9, #0
    b.lt    21f
    add     x9, x27, x9
    str     x9, [x19, #GX_DRAFT_SCR]
    str     x10, [x19, #GX_DRAFT_FIX]
    b       22f
21: str     xzr, [x19, #GX_DRAFT_SCR]
    str     xzr, [x19, #GX_DRAFT_FIX]
22: ldr     x28, [x22, #E_N_LAYER]
    mov     x9, #ML_SIZE
    mul     x0, x28, x9
    str     x0, [sp, #8]
    bl      _bare_alloc
    str     x0, [x19, #GX_DRAFT_LAYERS]
    ldr     x1, [x19, #G_LAYERS]
    ldr     x2, [sp, #8]
    bl      _memcpy
    ldr     x20, [x19, #GX_DRAFT_LAYERS]
    mov     x21, x25
    mov     x24, x28
3:
.macro PATCH_MAT field
    ldr     x9, [x21, #\field]
    cbz     x9, 100\@f
    sub     x9, x9, #1
    add     x9, x27, x9
    str     x9, [x20, #\field]
100\@:
.endm
    PATCH_MAT ML_Q
    PATCH_MAT ML_K
    PATCH_MAT ML_V
    PATCH_MAT ML_O
    PATCH_MAT ML_GATE
    PATCH_MAT ML_UP
    PATCH_MAT ML_DOWN
    PATCH_MAT ML_PLE_GATE
    PATCH_MAT ML_PLE_PROJ
    ldr     w9,  [x21, #ML_TYPES]
    ldr     w10, [x21, #(ML_TYPES + 4)]
    ldr     w11, [x21, #(ML_TYPES + 8)]
    str     w9,  [x20, #ML_TYPES]
    str     w10, [x20, #(ML_TYPES + 4)]
    str     w11, [x20, #(ML_TYPES + 8)]
    add     x20, x20, #ML_SIZE
    add     x21, x21, #ML_SIZE
    subs    x24, x24, #1
    b.ne    3b
    mov     x20, #1
    b       91f
90: mov     x20, #0
91: ldr     x0, [sp]
    bl      _objc_autoreleasePoolPop
    mov     x0, x20
    add     sp, sp, #48
    EPILOGUE

// void model_gpu_set_draft_g4(int64_t on)
FUNC model_gpu_set_draft_g4
    ADDR    x9, _metal_state
    str     x0, [x9, #GX_DRAFT_G4]
    ret

// void model_gpu_set_bp4_mode(int mode): 0=exact 4-bit, 1=H3 3-bit, 2=H2 2-bit, 3=mixed H2/H3 zero-RAM draft
FUNC model_gpu_set_bp4_mode
    ADDR    x9, _metal_state
    sxtw    x0, w0
    str     x0, [x9, #GX_BP4_MODE]
    ret

// int64_t model_forward_gpu_draft(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want)
// Runs single-token self-draft pass on GPU (fused Mode 1/2 G4 when GX_DRAFT_G4 != 0, or Mode 0 quantized).
FUNC model_forward_gpu_draft
    PROLOGUE
    sub     sp, sp, #64
    mov     x20, x0                         // engine
    ldr     x21, [x20, #E_ARCH]             // model
    ADDR    x19, _metal_state
    ldr     x9, [x19, #GX_MODE]
    ldr     x10, [x19, #G_LAYERS]
    ldr     x11, [x19, #GX_PROJ]
    ldr     x12, [x19, #G_SCREENG]
    ldr     x13, [x20, #E_FIX]
    ldr     w14, [x21, #M_SCREEN_BITS]
    stp     x9, x10, [sp]
    stp     x11, x12, [sp, #16]
    stp     x13, x14, [sp, #32]
    ldr     x15, [x19, #GX_DRAFT_LAYERS]
    str     x15, [x19, #G_LAYERS]
    ldr     x15, [x19, #GX_DRAFT_G4]
    str     x15, [x19, #GX_ACT_G4]
    cbnz    x15, 1f                         // fused G4 stays in native Mode 1 / Mode 2!
    str     xzr, [x19, #GX_MODE]
    ldr     x15, [x19, #GX_DRAFT_PROJ]
    cbz     x15, 1f
    str     x15, [x19, #GX_PROJ]
1:  ldr     x15, [x19, #GX_DRAFT_SCR]
    ldr     x16, [x19, #GX_DRAFT_FIX]
    cbz     x15, 2f
    str     x15, [x19, #G_SCREENG]
    str     x16, [x20, #E_FIX]
    mov     w15, #2
    str     w15, [x21, #M_SCREEN_BITS]
2:  bl      _model_forward_gpu
    str     xzr, [x19, #GX_ACT_G4]
    ldp     x9, x10, [sp]
    ldp     x11, x12, [sp, #16]
    ldp     x13, x14, [sp, #32]
    str     x9, [x19, #GX_MODE]
    str     x10, [x19, #G_LAYERS]
    str     x11, [x19, #GX_PROJ]
    str     x12, [x19, #G_SCREENG]
    str     x13, [x20, #E_FIX]
    str     w14, [x21, #M_SCREEN_BITS]
    add     sp, sp, #64
    EPILOGUE

// ---- Zero-Re-Forward GDN Speculative Trace & Replay ----

// int64_t model_gpu_gdn_trace_init(engine *e, const gdn_trace_desc *desc)
// desc: [0] buf, [8] bytes, [16] off_st, [24] off_cv, [32] off_a, [40] off_c, [48] off_gb, [56] max_b
FUNC model_gpu_gdn_trace_init
    PROLOGUE
    sub     sp, sp, #16
    mov     x20, x1                         // desc
    ADDR    x19, _metal_state
    bl      _objc_autoreleasePoolPush
    str     x0, [sp]
    ldr     x21, [x19, #GX_NBUFS]
    cmp     x21, #16
    b.hs    90f
    ldp     x0, x1, [x20]                   // buf, bytes
    mov     x2, x21
    bl      _metal_wrap
    cbz     x0, 90f
    MARK_RW x21
    add     x21, x21, #1
    str     x21, [x19, #GX_NBUFS]
    ldp     x9, x10, [x20, #16]             // off_st, off_cv
    add     x9, x0, x9
    add     x10, x0, x10
    str     x9, [x19, #GX_GDN_ST_BAK]
    str     x10, [x19, #GX_GDN_CV_BAK]
    ldp     x9, x10, [x20, #32]             // off_a, off_c
    add     x9, x0, x9
    add     x10, x0, x10
    str     x9, [x19, #GX_GDN_TRC_A]
    str     x10, [x19, #GX_GDN_TRC_C]
    ldp     x9, x10, [x20, #48]             // off_gb, max_b
    add     x9, x0, x9
    str     x9, [x19, #GX_GDN_TRC_GB]
    str     x10, [x19, #GX_GDN_TRC_B]
    str     xzr, [x19, #GX_GDN_TRC_ON]
    mov     x20, #1
    b       91f
90: mov     x20, #0
91: ldr     x0, [sp]
    bl      _objc_autoreleasePoolPop
    mov     x0, x20
    add     sp, sp, #16
    EPILOGUE

// void model_gpu_gdn_trace_enable(int64_t on)
FUNC model_gpu_gdn_trace_enable
    ADDR    x9, _metal_state
    str     x0, [x9, #GX_GDN_TRC_ON]
    ret

// void model_gpu_gdn_commit(engine *e, int64_t kept, int64_t B, float **cpu_state_bak, float **cpu_conv_bak)
// If kept == B: zero-copy swap of (state <-> state_bak) and (conv <-> conv_bak) in O(1)!
// If kept < B:  replays ONLY the 24 GDN delta + convolve_keep kernels for `kept` tokens from trace (~1 ms vs 60 ms)!
FUNC model_gpu_gdn_commit
    PROLOGUE
    sub     sp, sp, #32
    mov     x22, x0                         // engine
    mov     x23, x1                         // kept
    mov     x24, x2                         // B
    stp     x3, x4, [sp, #16]               // cpu_state_bak, cpu_conv_bak
    ldr     x28, [x22, #E_ARCH]             // model
    ADDR    x19, _metal_state
    cmp     x23, x24
    b.ne    10f
    // Fast path: ALL B tokens accepted -> zero-copy O(1) pointer swap!
    ldr     x9, [x19, #GX_STATE]
    ldr     x10, [x19, #GX_GDN_ST_BAK]
    str     x10, [x19, #GX_STATE]
    str     x9, [x19, #GX_GDN_ST_BAK]
    ldr     x9, [x19, #GX_CONV]
    ldr     x10, [x19, #GX_GDN_CV_BAK]
    str     x10, [x19, #GX_CONV]
    str     x9, [x19, #GX_GDN_CV_BAK]
    ldp     x11, x12, [sp, #16]
    ldr     x9, [x28, #M_STATE]
    ldr     x10, [x11]
    str     x10, [x28, #M_STATE]
    str     x9, [x11]
    ldr     x9, [x28, #M_CONV]
    ldr     x10, [x12]
    str     x10, [x28, #M_CONV]
    str     x9, [x12]
    b       99f
10: // Rejected tail (kept < B): GX_STATE & GX_CONV are untouched at `pos`. Replay ONLY delta + convolve_keep for `kept`!
    cbz     x23, 99f
    bl      _objc_autoreleasePoolPush
    str     x0, [sp]
    bl      begin_enc
    mov     x26, #0                         // rec_idx = 0 .. n_rec - 1
    ldr     x27, [x28, #M_N_REC]
11: cmp     x26, x27
    b.hs    12f
    // Compute per-rec-layer offsets
    ldr     x9, [x19, #GX_GDN_TRC_B]
    mul     x9, x9, x26
    ldr     x10, [x28, #M_GDN_CH]
    mul     x11, x9, x10
    lsl     x11, x11, #2                    // off_ch
    ldp     x12, x13, [x28, #M_GDN_KH]      // kh, vh
    mul     x14, x9, x13
    lsl     x14, x14, #3                    // off_gb
    // delta replay (state-only: u5 = 1, updates GX_STATE[rec_idx] in place!)
    ldr     x15, [x19, #GX_GDN_TRC_C]
    add     x15, x15, x11                   // p0 = trace_c[r]
    mul     x16, x26, x13
    ldr     x17, [x19, #GX_STATE]
    add     x17, x17, x16, lsl #16          // p1 = state[r]
    stp     x15, x17, [x19, #G_ARGS]
    ldr     x15, [x19, #GX_GDN_TRC_GB]
    add     x15, x15, x14                   // p2 = trace_gb[r]
    stp     x15, xzr, [x19, #(G_ARGS + 16)] // p2, p3=0
    str     xzr, [x19, #(G_ARGS + 32)]      // p4=0
    stp     w10, w13, [x19, #G_INTS]        // u0=gdn_ch, u1=vh
    stp     w12, w23, [x19, #(G_INTS + 8)]  // u2=kh, u3=kept
    mov     w15, #1
    stp     wzr, w15, [x19, #(G_INTS + 16)] // u4=0, u5=1 (skip vo write)
    mov     x0, #P_DELTA
    mov     x1, x13
    mov     x2, #(GDN_DIM / 4)
    mov     x3, #32
    bl      _metal_dispatch
    // convolve_keep replay (updates GX_CONV[rec_idx] in place from trace_a[r]!)
    ldr     x9, [x19, #GX_GDN_TRC_B]
    mul     x9, x9, x26
    ldr     x10, [x28, #M_GDN_CH]
    mul     x11, x9, x10
    lsl     x11, x11, #2                    // off_ch
    ldr     x15, [x19, #GX_GDN_TRC_A]
    add     x15, x15, x11                   // p0 = trace_a[r]
    mul     x16, x26, x10
    add     x16, x16, x16, lsl #1
    ldr     x17, [x19, #GX_CONV]
    add     x17, x17, x16, lsl #2           // p1 = conv[r]
    stp     x15, x17, [x19, #G_ARGS]
    str     xzr, [x19, #(G_ARGS + 32)]      // p4 = 0 (in-place)
    stp     w10, w10, [x19, #G_INTS]        // u0=gdn_ch, u1=gdn_ch
    str     w23, [x19, #(G_INTS + 8)]       // u2=kept
    mov     x0, #P_CONVOLVE_KEEP
    lsr     x1, x10, #7
    mov     x2, #1
    mov     x3, #32
    bl      _metal_dispatch
    add     x26, x26, #1
    b       11b
12: mov     x0, x20
    MSG     S_END
    mov     x0, x21
    MSG     S_COMMIT
    mov     x0, x21
    MSG     S_WAIT
    mov     x0, x21
    bl      _metal_gpu_record_cb
    ldr     x0, [sp]
    bl      _objc_autoreleasePoolPop
99: add     sp, sp, #32
    EPILOGUE

// void model_gpu_set_skip(const uint8_t *plan)
FUNC model_gpu_set_skip
    ADDR    x9, _metal_state
    str     x0, [x9, #GX_SKIP]
    ret
