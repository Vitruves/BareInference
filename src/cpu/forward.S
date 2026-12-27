// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Unified ARM64 NEON forward pass for all model architectures (Qwen3, Qwen3.5, Gemma 4,
// Llama, Qwen2, Mistral, Gemma 2/3, Phi-3, ...) and all GGML quantizations.
//
// Persistent registers throughout model_pass:
//   x19 engine   x20 mlayer   x21 layer index   x22 stage counter
//   x23 n tokens x24 thread scratch             x25-x28 stage locals
#include "model.h"
#include "stage.h"
#include "gguf.h"
#include "wave.h"
.zerofill __DATA,__bss,_bare_skip_plan,8,3
.text

// void bare_set_skip(const uint8_t *plan)
FUNC bare_set_skip
    ADDR    x9, _bare_skip_plan
    str     x0, [x9]
    ret

// Pass local stack frame (64 bytes, 16-byte aligned)
#define F_WANT   0
#define F_MODE   8
#define F_POS    16
#define F_POST   24
#define F_SCALE  32
#define F_HAS_Y  40
#define F_MODEL  48
#define F_SIZE   64

// dst = [x19 + base] + token * width floats
.macro WIDE dst, base, token
    ldr     \dst, [x19, #\base]
    ldr     x9, [x19, #E_WIDTH]
    mul     x9, x9, \token
    add     \dst, \dst, x9, lsl #2
.endm
// dst = [m + base] + token * width floats
.macro MWIDE dst, mreg, base, token
    ldr     \dst, [\mreg, #\base]
    ldr     x9, [x19, #E_WIDTH]
    mul     x9, x9, \token
    add     \dst, \dst, x9, lsl #2
.endm

// Unified matmul dispatcher: x0 = mlayer matrix pointer, x1 = cols, x2 = rows,
// x3 = dst, x4 = dst stride (floats), w5 = MB_* slot index, x6 = F_MODE.
// Dispatches zero-copy native NEON kernels for all 23 GGML types:
//   Q8_0 -> _stage_matmul (SDOT/SMMLA/R4/W4/AMX + P+E helpers)
//   Q4_0 -> _stage_matmul_q4 (1-pass SDOT / 4x8 SMMLA + P+E helpers)
//   Q4_1 -> _stage_matmul_q4_1 (1-pass SDOT / 2x8 SMMLA + P+E helpers)
//   Q5_K -> _stage_matmul_q5_k (1-pass SDOT / 2x8 SMMLA + P+E helpers)
//   Q4_K -> _stage_matmul_q4_k (1-pass SDOT / 2x8 SMMLA + P+E helpers)
//   Q2_K, Q3_K, Q5_0, Q5_1, Q6_K, IQ4_NL, IQ4_XS, IQ3_*, IQ2_*, MXFP4, BF16 -> one token: _stage_matmul_*_1 (SDOT + P+E helpers)
//   from AMX_FP_MIN tokens on, and from AMX_FP_MIN_ANY for the types without SMMLA -> _stage_matmul_amx
//   the rest -> _stage_matmul_any (bit-exact NEON dequant + FP32 FMLA!), one token: with P+E helpers
.p2align 4
.globl _u_matmul
_u_matmul:
u_matmul:
    add     x9, x20, #ML_TYPES
    ldrb    w9, [x9, x5]
    // .bare v2 Apple M3 native hardware tiles (all 13 precisions: B2..B16, BP4, VQ2, VQ3): 32-row ldnp+sdot/tbl & AMX FP16!
    cmp     w9, #TYPE_B4
    b.lo    109f
    cmp     w9, #TYPE_MXFP4
    b.eq    109f
    cmp     w9, #TYPE_B12
    b.hi    109f
    // Route ALL .bare tiles (B2..B16, BP4, VQ2, VQ3) at n >= AMX_FP_MIN through Apple AMX FP16!
    cmp     x23, #AMX_FP_MIN
    b.lo    100f
    ldr     x10, [x19, #E_AMX_LAYERS]
    cbnz    x10, 100f
    ldr     x10, [x19, #E_AMX_FP]
    cbz     x10, 100f
    mov     x5, x23
    mov     x6, x9
    b       _stage_matmul_amx
100:mov     w11, w5                         // preserve MB_* slot before overwriting x5 = n
    mov     x5, x23
    cmp     w9, #TYPE_BP4
    b.ne    1004f
    // Resolve per-layer/slot adaptive BP4 mode (mirrors Metal BP4_REMAP in metal_pass.S!)
    ADDR    x10, _bp4_cpu_mode
    ldr     w10, [x10]
    cmp     w10, #2
    b.ls    1002f                           // 0, 1, 2 -> direct
    mov     w12, #1                         // H3 for layer 0, last layer, MB_O, (and MB_DOWN if mode==3)
    cbz     x21, 1001f
    ldr     x13, [x19, #E_N_LAYER]
    sub     x13, x13, #1
    cmp     x21, x13
    b.hs    1001f
    cmp     w11, #MB_O
    b.eq    1001f
    cmp     w10, #4
    b.eq    1000f
    cmp     w11, #MB_DOWN
    b.eq    1001f
1000:mov    w12, #2                         // H2 (2.5 bpw) for middle layers Q/K/V/gate/up (+down in mode 4)
1001:mov    w10, w12
1002:ADDR   x12, _bp4_eff_mode
    str     w10, [x12]
    b       _stage_matmul_bp4
1004:cmp    w9, #TYPE_VQ2
    b.ne    10045f
    b       _stage_matmul_vq2
10045:cmp   w9, #TYPE_VQ3
    b.ne    10046f
    b       _stage_matmul_vq3
10046:cmp   w9, #TYPE_B4S
    b.ne    10047f
    b       _stage_matmul_b4s
10047:cmp   w9, #TYPE_B4AS
    b.ne    10048f
    b       _stage_matmul_b4as
10048:cmp   w9, #TYPE_VQ2S
    b.ne    10049f
    b       _stage_matmul_vq2s
10049:cmp   w9, #TYPE_VQ3S
    b.ne    10050f
    b       _stage_matmul_vq3s
10050:cmp   w9, #TYPE_B12
    b.ne    1005f
    b       _stage_matmul_b12
1005:cmp    w9, #TYPE_B4
    b.ne    101f
    b       _stage_matmul_b4
101:cmp     w9, #TYPE_B8
    b.ne    102f
    b       _stage_matmul_b8
102:cmp     w9, #TYPE_B4A
    b.ne    103f
    b       _stage_matmul_b4a
103:cmp     w9, #TYPE_B2
    b.ne    104f
    b       _stage_matmul_b2
104:cmp     w9, #TYPE_B3
    b.ne    105f
    b       _stage_matmul_b3
105:cmp     w9, #TYPE_B4I
    b.ne    106f
    b       _stage_matmul_b4i
106:cmp     w9, #TYPE_B4M
    b.ne    107f
    b       _stage_matmul_b4m
107:cmp     w9, #TYPE_B5
    b.ne    108f
    b       _stage_matmul_b5
108:cmp     w9, #TYPE_B6
    b.ne    110f
    b       _stage_matmul_b6
110:b       _stage_matmul_b16
109:
    // Universal zero-copy Apple AMX FP/GEMM engine (all 20 GGML quantizations, any row count!)
    cmp     x23, #AMX_FP_MIN
    b.lo    0f
    ldr     x10, [x19, #E_AMX_LAYERS]
    cbnz    x10, 0f
    ldr     x10, [x19, #E_AMX_FP]
    cbz     x10, 0f
    mov     x5, x23
    mov     x6, x9
    b       _stage_matmul_amx
0:  tst     x2, #3                          // fast NEON matmuls require rows % 4 == 0
    b.ne    5f
    cmp     w9, #TYPE_Q8_0
    b.ne    1f
    mov     x5, x6
    b       _stage_matmul
1:  cmp     w9, #TYPE_Q4_0
    b.ne    2f
    mov     x5, x23
    b       _stage_matmul_q4
2:  cmp     w9, #TYPE_Q4_1
    b.ne    3f
    mov     x5, x23
    b       _stage_matmul_q4_1
3:  cmp     w9, #TYPE_Q5_K
    b.ne    4f
    mov     x5, x23
    b       _stage_matmul_q5_k
4:  cmp     w9, #TYPE_Q4_K
    b.ne    45f
    mov     x5, x23
    b       _stage_matmul_q4_k
45: cmp     x23, #1                         // native n=1 sdot + P+E core share_rows
    b.ne    5f
.macro ONE_TOKEN type, stage
    cmp     w9, #\type
    b.ne    Lnot\@
    b       \stage
Lnot\@:
.endm
    ONE_TOKEN TYPE_Q6_K,    _stage_matmul_q6_k_1
    ONE_TOKEN TYPE_Q3_K,    _stage_matmul_q3_k_1
    ONE_TOKEN TYPE_Q2_K,    _stage_matmul_q2_k_1
    ONE_TOKEN TYPE_Q5_0,    _stage_matmul_q5_0_1
    ONE_TOKEN TYPE_Q5_1,    _stage_matmul_q5_1_1
    ONE_TOKEN TYPE_IQ4_XS,  _stage_matmul_iq4_xs_1
    ONE_TOKEN TYPE_IQ4_NL,  _stage_matmul_iq4_nl_1
    ONE_TOKEN TYPE_IQ3_XXS, _stage_matmul_iq3_xxs_1
    ONE_TOKEN TYPE_IQ3_S,   _stage_matmul_iq3_s_1
    ONE_TOKEN TYPE_IQ2_XXS, _stage_matmul_iq2_xxs_1
    ONE_TOKEN TYPE_IQ2_XS,  _stage_matmul_iq2_xs_1
    ONE_TOKEN TYPE_IQ2_S,   _stage_matmul_iq2_s_1
    ONE_TOKEN TYPE_MXFP4,   _stage_matmul_mxfp4_1
    ONE_TOKEN TYPE_BF16,    _stage_matmul_bf16_exact_1
5:  mov     x5, x23
    mov     x6, x9
    // Selective AMX for non-Q8/Q4 types (Q6_K, IQ4, F16, BF16, F32, ...) starting at n >= 4!
    cmp     x23, #AMX_FP_MIN_ANY
    b.lo    55f
    ldr     x10, [x19, #E_AMX_LAYERS]
    cbnz    x10, 55f
    ldr     x10, [x19, #E_AMX_FP]
    cbz     x10, 55f
    ldr     x10, [x19, #E_ARCH]
    cbz     x10, 55f
    ldr     x10, [x10, #424]                // M_XACT (guarantees AMX FP panels were packed at 4<=n<8)
    cbz     x10, 55f
    b       _stage_matmul_amx
55: b       _stage_matmul_any

.macro UMAT field, bit, cols, rows, dst, stride
    ldr     x0, [x20, #\field]
    mov     x1, \cols
    mov     x2, \rows
    mov     x3, \dst
    mov     x4, \stride
    mov     w5, #\bit
    ldr     x6, [sp, #F_MODE]
    bl      u_matmul
.endm

// The end of a stage of products: the matrix of this layer that comes next is fetched by the threads that have to wait.
.macro NEXT_MATRIX field
    ldr     x0, [x20, #\field]
    bl      _stage_ahead
    BARRIER
.endm
// The same after the last product of a layer: the next layer, or the output.
.macro NEXT_LAYER
    ldr     x0, [x19, #E_OUTPUT]
    ldr     x10, [x19, #E_SCREEN]
    ldr     x9, [sp, #F_WANT]
    cmp     x9, #WANT_TOP
    csel    x0, x10, x0, eq
    ldr     x9, [x19, #E_N_LAYER]
    sub     x9, x9, #1
    cmp     x21, x9
    b.hs    Llast\@
    ldr     x0, [x20, #(ML_SIZE + ML_Q)]
Llast\@:
    bl      _stage_ahead
    BARRIER
.endm

// Cache slot address: dst = [x20 + field] + (head * ring + slot) * head_dim * 2
.macro CACHE_SLOT dst, field, head, slot
    ldr     x9, [x20, #ML_RING]
    madd    x9, \head, x9, \slot
    ldr     x10, [x20, #ML_HEAD]
    mul     x9, x9, x10
    ldr     \dst, [x20, #\field]
    add     \dst, \dst, x9, lsl #1
.endm

// ---------------------------------------------------------------- public entry points

// void model_seek(engine *e, int64_t n, int64_t pos): validates/resets GDN recurrent state
FUNC model_seek
    ADDR    x9, _wave                       // model_forward_both did it for all parts of a prompt
    ldr     x9, [x9, #WAVE_ON]
    cbz     x9, 1f
    ret
1:  ldr     x9, [x0, #E_ARCH]
    ldr     x9, [x9, #M_EXT]
    cbz     x9, 1f
    b       _arch_seek                      // src/arch/core.c
1:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    ldr     x20, [x0, #E_ARCH]
    ldr     x9, [x20, #M_N_REC]
    cbz     x9, 2f
    ldr     x9, [x20, #M_NEXT]
    add     x10, x1, x2
    str     x10, [x20, #M_NEXT]
    cbz     x2, 1f
    cmp     x2, x9
    mov     x1, x2
    mov     x2, x9
    FAIL_IF ne, "position %lld does not follow the recurrent state, which is at %lld"
    b       2f
1:  ldr     x0, [x20, #M_STATE]
    ldr     x1, [x20, #M_N_REC]
    ldr     x9, [x20, #M_GDN_VH]
    mul     x1, x1, x9
    lsl     x1, x1, #16
    bl      _bzero
    ldr     x0, [x20, #M_CONV]
    ldr     x1, [x20, #M_N_REC]
    ldr     x9, [x20, #M_GDN_CH]
    mul     x1, x1, x9
    add     x1, x1, x1, lsl #1
    lsl     x1, x1, #2
    bl      _bzero
2:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// void model_forward(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want)
FUNC model_forward
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x0, x1, [sp, #16]
    stp     x2, x3, [sp, #32]
    str     x4, [sp, #48]
    mov     x1, x2
    mov     x2, x3
    bl      _model_seek
    ldp     x0, x1, [sp, #16]
    ldp     x2, x3, [sp, #32]
    ldr     x4, [sp, #48]
    bl      _bare_forward
    ldr     x0, [sp, #16]
    ldr     x4, [sp, #48]
    cbz     x4, 1f
    ldr     x9, [x0, #E_ARCH]
    ldr     s0, [x9, #M_CAP]
    fcmp    s0, #0.0
    b.eq    1f
    ldr     x1, [x0, #E_N_VOCAB]
    cmp     x4, #WANT_TOP
    b.eq    2f
    ldr     x0, [x0, #E_LOGITS]
    bl      _k_softcap
1:  ldp     x29, x30, [sp], #96
    ret
2:  stp     x19, x20, [sp, #64]             // only the blocks of 64 rows that rescore computed; the others are -inf
    stp     x21, x22, [sp, #80]
    mov     x19, x0
    ldr     x20, [x0, #E_LOGITS]
    ldr     x21, [x0, #E_BLOCKMAX]
    add     x22, x1, #63
    lsr     x22, x22, #6
3:  ldr     s1, [x21], #4
    ldr     s2, [x19, #E_THRESH]
    fcmp    s1, s2
    b.lt    4f                              // or not a number, as in rescore
    ldr     x9, [x19, #E_ARCH]
    ldr     s0, [x9, #M_CAP]
    mov     x0, x20
    mov     x1, #64
    bl      _k_softcap
4:  add     x20, x20, #256
    subs    x22, x22, #1
    b.ne    3b
    ldp     x19, x20, [sp, #64]
    ldp     x21, x22, [sp, #80]
    b       1b

// ---------------------------------------------------------------- helper stages

// Stage: if x0 (has_y) != 0, merge y into x (with optional post_norm x1 & scale s0);
// then if x2 (next_norm) != 0, quantize rmsnorm(x, next_norm, eps), else quantize x directly.
// Ends with barrier + _stage_columns(n_embd).
.p2align 4
residual_norm_stage:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x25, x26, [sp, #16]
    stp     x27, x28, [sp, #32]
    stp     x0, x1, [sp, #48]               // has_y, post_norm
    mov     x27, x2                         // next_norm
    fmov    w28, s0                         // scale bits
1:  NEXT_JOB x25
    cmp     x25, x23
    b.hs    5f
    ROW     x26, E_X, E_N_EMBD, x25
    ldp     x9, x10, [sp, #48]
    cbz     x9, 3f
    cbz     x10, 2f
    // Post-norm residual: x = (x + norm(y) * post_norm) * scale
    mov     x0, x26
    ROW     x1, E_Y, E_N_EMBD, x25
    mov     x2, x10
    ldr     x3, [x19, #E_N_EMBD]
    fmov    s0, w28
    bl      _k_add_norm
    b       3f
2:  // Standard residual: x += y (and optional scale)
    mov     x0, x26
    ROW     x1, E_Y, E_N_EMBD, x25
    ldr     x2, [x19, #E_N_EMBD]
    bl      _k_add
    movz    w9, #0x3f80, lsl #16            // 1.0f
    cmp     w28, w9
    b.eq    3f
    mov     x0, x26
    ldr     x1, [x19, #E_N_EMBD]
    fmov    s0, w28
    bl      _k_scale
3:  mov     x1, x26
    cbz     x27, 4f
    mov     x0, x24
    mov     x2, x27
    ldr     x3, [x19, #E_N_EMBD]
    ldr     x9, [x19, #E_ARCH]
    ldr     s0, [x9, #M_RMS_EPS]
    bl      _k_rmsnorm_eps
    mov     x1, x24
4:  mov     x0, x25
    ldr     x2, [x19, #E_N_EMBD]
    lsr     x2, x2, #5
    bl      _stage_quant
    b       1b
5:  END_STAGE
    BARRIER
    ldr     x0, [x19, #E_N_EMBD]
    bl      _stage_columns
    ldp     x25, x26, [sp, #16]
    ldp     x27, x28, [sp, #32]
    ldp     x29, x30, [sp], #64
    ret

// x11 = row x10 (0..2) of GDN layer's conv state (m in x9). Uses x9, x12.
.p2align 4
gdn_conv_row:
    ldr     x9, [x20, #ML_INDEX]
    add     x9, x9, x9, lsl #1
    add     x9, x9, x10
    ldr     x12, [x19, #E_ARCH]
    ldr     x11, [x12, #M_GDN_CH]
    mul     x9, x9, x11
    ldr     x11, [x12, #M_CONV]
    add     x11, x11, x9, lsl #2
    ret

// ---------------------------------------------------------------- unified forward pass

// void model_pass(engine *e, int64_t tid)
FUNC model_pass
    PROLOGUE
    sub     sp, sp, #F_SIZE
    mov     x19, x0
    ldr     x22, [x19, #E_COUNTERS]
    ldr     x9, [x19, #E_N_THREADS]
    ldr     x10, [x19, #E_CLOSED]
    cmp     x1, x9                          // E-core helpers use closed counters (only share_rows)
    csel    x10, x10, xzr, hs
    add     x22, x22, x10
    ldr     x23, [x19, #E_N]
    ldp     x24, x9, [x19, #E_SCRATCH]
    madd    x24, x9, x1, x24
    ldr     x27, [x19, #E_ARCH]             // model *m
    str     x27, [sp, #F_MODEL]
    ldp     x9, x10, [x19, #E_POS]          // pos, want
    str     x10, [sp, #F_WANT]
    str     x9, [sp, #F_POS]
    str     xzr, [sp, #F_POST]
    movz    w9, #0x3f80, lsl #16            // 1.0f
    str     w9, [sp, #F_SCALE]
    str     xzr, [sp, #F_HAS_Y]

    // Select active layer array & matmul mode (W4 / R4 / AMX / standard)
    ldr     x20, [x27, #M_LAYERS]
    mov     x10, x23
    ldr     w9, [x27, #M_FAST_Q8]
    cbz     w9, 0f
    cmp     x23, #1
    b.ne    01f
    ldr     x9, [x19, #E_LAYERS4]
    cbz     x9, 02f
    mov     x20, x9
    mov     x10, #0                         // W4
    b       0f
02: ldr     x9, [x19, #E_LAYERS_R4]
    cbz     x9, 0f
    mov     x20, x9
    mov     x10, #-2                        // R4
    b       0f
01: ldr     x9, [x19, #E_AMX_LAYERS]
    cbnz    x9, 03f
    cmp     x23, #AMX_FP_MIN
    b.lo    04f
    ldr     x9, [x19, #E_AMX_FP]
    cbnz    x9, 0f                          // AMX FP reads native M_LAYERS directly (not R4!)
04: ldr     x9, [x19, #E_LAYERS_R4]         // NEON takes the same matrices as for one token
    cmp     x9, #0
    csel    x20, x20, x9, eq
    b       0f
03: mov     x20, x9
    mov     x10, #-1                        // legacy repacked AMX
0:  str     x10, [sp, #F_MODE]
    mov     x21, #0
    ldr     x0, [x20, #ML_Q]
    ldr     x9, [x27, #M_PLE_FILE]
    cmp     x9, #0
    csel    x0, x0, x9, eq
    bl      _stage_ahead

    // ---- 1. Token embeddings (any GGML quant via _bare_embed_row, optional embd_scale)
1:  NEXT_JOB x25
    cmp     x25, x23
    b.hs    2f
    ldr     x9, [x19, #E_TOKENS]
    ldrsw   x1, [x9, x25, lsl #2]
    ROW     x26, E_X, E_N_EMBD, x25
    mov     x0, x19
    mov     x2, x26
    bl      _bare_embed_row
    ldr     x27, [sp, #F_MODEL]
    ldr     w9, [x27, #M_EMBD_SCALE]
    movz    w10, #0x3f80, lsl #16           // 1.0f
    cmp     w9, w10
    b.eq    1b
    mov     x0, x26
    ldr     x1, [x19, #E_N_EMBD]
    fmov    s0, w9
    bl      _k_scale
    b       1b
2:  END_STAGE
    BARRIER

    // ---- 2. Optional Gemma 4 per-layer inputs (PLE)
    ldr     x27, [sp, #F_MODEL]
    ldr     x9, [x27, #M_PLE_TOTAL]
    cbz     x9, layer_loop
    // 2a. BF16 projection of unscaled embedding -> h (AMX when n >= AMX_FP_MIN, else NEON)
    cmp     x23, #AMX_FP_MIN
    b.lo    31f
    ldr     x9, [x19, #E_AMX_LAYERS]
    cbnz    x9, 31f
    ldr     x9, [x19, #E_AMX_FP]
    cbz     x9, 31f
30: NEXT_JOB x25
    cmp     x25, x23
    b.hs    305f
    ROW     x1, E_X, E_N_EMBD, x25
    mov     x0, x24
    ldr     x2, [x19, #E_N_EMBD]
    lsl     x2, x2, #2
    bl      _memcpy
    ldr     x27, [sp, #F_MODEL]
    fmov    s0, #1.0
    ldr     s1, [x27, #M_EMBD_SCALE]
    fdiv    s0, s0, s1
    mov     x0, x24
    ldr     x1, [x19, #E_N_EMBD]
    bl      _k_scale
    mov     x0, x24
    ldr     x1, [x19, #E_N_EMBD]
    mov     x2, x25
    ldr     x3, [x19, #E_AMX_FP]
    bl      _k_amx_fp_quant
    b       30b
305:END_STAGE
    BARRIER
    ldr     x0, [x19, #E_N_EMBD]
    bl      _stage_columns
    ldr     x27, [sp, #F_MODEL]
    ldr     x0, [x27, #M_PLE_FILE]
    ldr     x1, [x19, #E_N_EMBD]
    ldr     x2, [x27, #M_PLE_TOTAL]
    ldr     x3, [x19, #E_H]
    ldr     x4, [x19, #E_WIDTH]
    mov     x5, x23
    mov     x6, #TYPE_BF16
    bl      _stage_matmul_amx
    BARRIER
    b       35f
31: cmp     x23, #1
    b.ne    311f
    ldr     x0, [x27, #M_PLE_FILE]          // one token: the efficiency cores help
    ldr     x1, [x19, #E_N_EMBD]
    ldr     x2, [x27, #M_PLE_TOTAL]
    ldr     x3, [x19, #E_H]
    bl      _stage_matmul_bf16_1
    b       341f
311:NEXT_JOB x26
    lsl     x26, x26, #5
    ldr     x9, [x27, #M_PLE_TOTAL]
    cmp     x26, x9
    b.hs    34f
    mov     x25, #0
32: mov     x28, #0
33: ldr     x3, [x19, #E_N_EMBD]
    lsl     x1, x3, #1
    add     x21, x26, x28
    ldr     x0, [x27, #M_PLE_FILE]
    madd    x0, x21, x1, x0
    ROW     x2, E_X, E_N_EMBD, x25
    ROW     x4, E_H, E_WIDTH, x25
    add     x4, x4, x21, lsl #2
    fmov    s0, #1.0
    ldr     s1, [x27, #M_EMBD_SCALE]
    fdiv    s0, s0, s1
    bl      _k_bf16_dot4
    add     x28, x28, #4
    cmp     x28, #32
    b.lo    33b
    add     x25, x25, #1
    cmp     x25, x23
    b.lo    32b
    b       311b
34: END_STAGE
341:NEXT_MATRIX ML_Q
    // 2b. Look up ple_embd row (any GGML quant) + mix with norm(projection)
35: NEXT_JOB x25
    cmp     x25, x23
    b.hs    37f
    ldr     x26, [x27, #M_PLE_TOTAL]
    ldr     x0, [x27, #M_PLE_EMBD_T]
    mov     x1, x26
    bl      _bare_type_row_bytes
    ldr     x9, [x19, #E_TOKENS]
    ldrsw   x10, [x9, x25, lsl #2]
    ldr     x9, [x27, #M_PLE_EMBD]
    madd    x1, x10, x0, x9                 // src row
    ldr     x0, [x27, #M_PLE_EMBD_T]
    mov     x2, x26
    ldr     x3, [x27, #M_PLE_BUF]
    mul     x9, x25, x26
    add     x26, x3, x9, lsl #2
    mov     x3, x26
    bl      _bare_dequant_row
    ROW     x28, E_H, E_WIDTH, x25
    ldr     x21, [x19, #E_N_LAYER]
36: mov     x0, x24
    mov     x1, x28
    ldr     x2, [x27, #M_PLE_NORM]
    ldr     x3, [x27, #M_PLE]
    add     x28, x28, x3, lsl #2
    ldr     s0, [x27, #M_RMS_EPS]
    bl      _k_rmsnorm_eps
    mov     x0, x26
    mov     x1, x24
    ldr     x2, [x27, #M_PLE]
    add     x26, x26, x2, lsl #2
    ldr     s0, [x27, #M_PLE_A]
    ldr     s1, [x27, #M_PLE_B]
    bl      _k_mix
    subs    x21, x21, #1
    b.ne    36b
    b       35b
37: mov     x21, #0
    END_STAGE
    BARRIER

    // ---- 3. Layer loop
layer_loop:
    ADDR    x9, _wave                       // the GPU computes the tokens before these: it has to be done with this layer
    ldr     x9, [x9, #WAVE_ON]
    cbz     x9, 1f
    IS_HELPER                               // these may be late
    b.hs    1f
    mov     x0, x21
    bl      _wave_layer
1:  // Shared-KV early shrink (Gemma 4 E2B): layers >= n_own don't write KV cache
    ldr     x27, [sp, #F_MODEL]
    ldr     x9, [x27, #M_N_OWN]
    cmp     x21, x9
    b.ne    40f
    ldr     x9, [sp, #F_WANT]
    cbz     x9, finished
    cmp     x9, #WANT_HIDDEN
    b.eq    40f
    cmp     x23, #1
    b.eq    40f
    sub     x26, x23, #1
    NEXT_JOB x25
    cbnz    x25, 39f
    ldr     x0, [x19, #E_X]
    ROW     x1, E_X, E_N_EMBD, x26
    ldr     x2, [x19, #E_N_EMBD]
    lsl     x2, x2, #2
    bl      _memcpy
    ldr     x0, [x19, #E_Y]
    ROW     x1, E_Y, E_N_EMBD, x26
    ldr     x2, [x19, #E_N_EMBD]
    lsl     x2, x2, #2
    bl      _memcpy
    ldr     x2, [x27, #M_PLE_TOTAL]
    cbz     x2, 39f
    lsl     x2, x2, #2
    ldr     x0, [x27, #M_PLE_BUF]
    madd    x1, x2, x26, x0
    bl      _memcpy
39: END_STAGE
    BARRIER
    ldr     x9, [sp, #F_POS]
    add     x9, x9, x26
    str     x9, [sp, #F_POS]
    mov     x23, #1
    str     x23, [sp, #F_MODE]

    // Pre-attention residual merge (from previous layer) + attn_norm + quant
40: // Optional per-layer full skip (plan[layer] == 2): preserve deferred residual y from previous executed layer!
    ADDR    x9, _bare_skip_plan
    ldr     x9, [x9]
    cbz     x9, 401f
    ldrb    w10, [x9, x21]
    cmp     w10, #2
    b.ne    401f
    add     x20, x20, #ML_SIZE
    add     x21, x21, #1
    ldr     x9, [x19, #E_N_LAYER]
    cmp     x21, x9
    b.lo    layer_loop
    b       layer_done
401:ldr     x0, [sp, #F_HAS_Y]
    ldr     x1, [sp, #F_POST]
    ldr     x2, [x20, #ML_ATTN_NORM]
    ldr     s0, [sp, #F_SCALE]
    bl      residual_norm_stage

    // Dispatch GDN vs Attention
    ldr     w9, [x20, #ML_KIND]
    cbnz    w9, layer_gdn

    // ==== 3A. Attention Layer ====
    ldr     x25, [x19, #E_N_EMBD]
    ldp     x9, x10, [x20, #ML_HEAD]        // head, n_head
    mul     x26, x9, x10                    // qd
    ldr     w11, [x20, #ML_FLAGS]
    tst     w11, #MLF_ATTN_GATE
    lsl     x12, x26, #1
    csel    x26, x12, x26, ne               // q_rows = 2*qd if gated else qd
    ldr     x9, [x19, #E_H]
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_Q, MB_Q, x25, x26, x9, x10
    ldr     w9, [x20, #ML_OWN]
    cbz     w9, 41f
    ldr     x9, [x20, #ML_HEAD]
    ldr     x10, [x20, #ML_N_KV]
    mul     x27, x9, x10                    // kvd
    ldr     x9, [x19, #E_H2]
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_K, MB_K, x25, x27, x9, x10
    ldr     x9, [x19, #E_H2]
    add     x9, x9, x27, lsl #2
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_V, MB_V, x25, x27, x9, x10
41: NEXT_MATRIX ML_O

    // Per token: optional Q/K/V biases, optional Q/K/V norm, RoPE, fp16 store into QH / KC / VC
42: NEXT_JOB x25
    cmp     x25, x23
    b.hs    48f
    ldr     x28, [sp, #F_POS]
    add     x28, x28, x25                   // abs position
    // Optional Q bias
    ldr     x1, [x20, #ML_Q_BIAS]
    cbz     x1, 421f
    WIDE    x0, E_H, x25
    ldp     x9, x10, [x20, #ML_HEAD]
    mul     x2, x9, x10
    ldr     w11, [x20, #ML_FLAGS]
    tst     w11, #MLF_ATTN_GATE
    lsl     x12, x2, #1
    csel    x2, x12, x2, ne
    bl      _k_add
421:// Q heads
    mov     x26, #0
43: WIDE    x27, E_H, x25
    ldr     x3, [x20, #ML_HEAD]
    ldr     w9, [x20, #ML_FLAGS]
    tst     w9, #MLF_ATTN_GATE
    lsl     x10, x3, #1
    csel    x10, x10, x3, ne                // stride per Q head in h (2*head if gated)
    mul     x9, x26, x10
    add     x27, x27, x9, lsl #2            // src Q head
    ldr     x2, [x20, #ML_Q_NORM]
    cbz     x2, 431f
    mov     x0, x24
    mov     x1, x27
    ldr     x9, [sp, #F_MODEL]
    ldr     s0, [x9, #M_RMS_EPS]
    bl      _k_rmsnorm_eps
    mov     x27, x24
    b       432f
431:// Copy to x24 so RoPE doesn't mutate h if needed (safe & fast)
    mov     x0, x24
    mov     x1, x27
    lsl     x2, x3, #2
    bl      _memcpy
    mov     x27, x24
432:mov     x0, x27
    ldr     x2, [x20, #ML_ROT]
    mul     x9, x28, x2
    ldr     x1, [x20, #ML_ROPE]
    add     x1, x1, x9, lsl #2
    ldr     x9, [sp, #F_MODEL]
    ldr     w9, [x9, #M_ROPE_TYPE]
    cbnz    w9, 433f
    bl      _k_rope_any
    b       434f
433:bl      _k_rope_interleaved
434:ldp     x2, x9, [x20, #ML_HEAD]         // head, n_head
    madd    x9, x25, x9, x26
    mul     x9, x9, x2
    ldr     x0, [x19, #E_QH]
    add     x0, x0, x9, lsl #1
    mov     x1, x27
    bl      _k_to_f16
    add     x26, x26, #1
    ldr     x9, [x20, #ML_N_HEAD]
    cmp     x26, x9
    b.lo    43b

    // K and V heads (only if layer owns its KV cache)
    ldr     w9, [x20, #ML_OWN]
    cbz     w9, 42b
    // Optional K / V biases
    ldr     x9, [x20, #ML_HEAD]
    ldr     x10, [x20, #ML_N_KV]
    mul     x11, x9, x10                    // kvd
    ldr     x1, [x20, #ML_K_BIAS]
    cbz     x1, 441f
    WIDE    x0, E_H2, x25
    mov     x2, x11
    str     x11, [sp, #-16]!
    bl      _k_add
    ldr     x11, [sp], #16
441:ldr     x1, [x20, #ML_V_BIAS]
    cbz     x1, 442f
    WIDE    x0, E_H2, x25
    add     x0, x0, x11, lsl #2
    mov     x2, x11
    bl      _k_add
442:mov     x26, #0
45: WIDE    x27, E_H2, x25
    ldr     x3, [x20, #ML_HEAD]
    mul     x9, x26, x3
    add     x27, x27, x9, lsl #2            // K head src
    ldr     x2, [x20, #ML_K_NORM]
    cbz     x2, 451f
    mov     x0, x24
    mov     x1, x27
    ldr     x9, [sp, #F_MODEL]
    ldr     s0, [x9, #M_RMS_EPS]
    bl      _k_rmsnorm_eps
    b       452f
451:mov     x0, x24
    mov     x1, x27
    lsl     x2, x3, #2
    bl      _memcpy
452:mov     x0, x24
    ldr     x2, [x20, #ML_ROT]
    mul     x9, x28, x2
    ldr     x1, [x20, #ML_ROPE]
    add     x1, x1, x9, lsl #2
    ldr     x9, [sp, #F_MODEL]
    ldr     w9, [x9, #M_ROPE_TYPE]
    cbnz    w9, 453f
    bl      _k_rope_any
    b       454f
453:bl      _k_rope_interleaved
454:ldr     x10, [x20, #ML_RING]
    udiv    x9, x28, x10
    msub    x11, x9, x10, x28               // slot = pos % ring
    CACHE_SLOT x0, ML_KC, x26, x11
    mov     x1, x24
    ldr     x2, [x20, #ML_HEAD]
    bl      _k_to_f16
    // V head
    ldr     x3, [x20, #ML_HEAD]
    ldr     x9, [x20, #ML_N_KV]
    mul     x9, x9, x3
    add     x1, x27, x9, lsl #2             // V head src
    ldr     w9, [x20, #ML_FLAGS]
    tst     w9, #MLF_V_NORM
    b.eq    455f
    mov     x0, x24
    mov     x2, #0                          // unit RMSNorm
    ldr     x9, [sp, #F_MODEL]
    ldr     s0, [x9, #M_RMS_EPS]
    bl      _k_rmsnorm_eps
    mov     x1, x24
455:ldr     x10, [x20, #ML_RING]
    udiv    x9, x28, x10
    msub    x11, x9, x10, x28
    CACHE_SLOT x0, ML_VC, x26, x11
    ldr     x2, [x20, #ML_HEAD]
    bl      _k_to_f16
    add     x26, x26, #1
    ldr     x9, [x20, #ML_N_KV]
    cmp     x26, x9
    b.lo    45b
    b       42b
48: END_STAGE
    BARRIER

    // Universal AMX/SME Batched FlashAttention-2 for prefill (n >= 16, head_dim multiple of 32 <= 512)
    cmp     x23, #16
    b.lo    480f
    ldr     x9, [x19, #E_AMX_FP]
    cbz     x9, 480f
    ldr     x10, [x20, #ML_HEAD]
    cmp     x10, #512
    b.hi    480f
    tst     x10, #31
    b.ne    480f

    // Batched prefill: a job is 32 tokens and the heads that share K and V, as many as have 512 values together.
    // Frame (144 bytes): [sp+0..111] struct amx_fa_args, [sp+112]=n_head, [sp+120]=G, [sp+128]=total_jobs, [sp+136]=use_sme
    IS_HELPER
    b.hs    504f
    sub     sp, sp, #144
    ldr     x11, [x9, #AF_BACKEND]
    str     x11, [sp, #136]                 // use_sme
    ldp     x9, x10, [x20, #ML_N_HEAD]      // x9 = n_head, x10 = n_kv
    udiv    x11, x9, x10                    // G = n_head / n_kv
    add     x12, x23, #31
    lsr     x12, x12, #5                    // n_qtiles
    ldr     x13, [x20, #ML_HEAD]
    mov     x14, #512
    udiv    x14, x14, x13
    cmp     x14, x11
    csel    x14, x14, x11, lo               // heads of a job: a divisor of G
0:  udiv    x15, x11, x14
    msub    x15, x15, x14, x11
    cbz     x15, 0f
    sub     x14, x14, #1
    b       0b
0:  stp     xzr, x14, [sp, #96]             // args.sink, has_sink, heads
    udiv    x13, x9, x14
    mul     x13, x13, x12                   // total_jobs = n_head / heads * n_qtiles
    stp     x9, x11, [sp, #112]
    str     x13, [sp, #128]
485:NEXT_JOB x25
    ldr     x13, [sp, #128]
    cmp     x25, x13
    b.hs    489f
    ldp     x9, x11, [sp, #112]             // n_head, G
    ldr     x10, [sp, #104]
    mul     x27, x25, x10                   // heads before this job, in all tiles
    udiv    x26, x27, x9                    // q_tile
    msub    x27, x26, x9, x27               // q_head, the first
    udiv    x28, x27, x11                   // kv_head = q_head / G
    lsl     x10, x26, #5                    // t0 = q_tile * 32
    sub     x11, x23, x10
    mov     x12, #32
    cmp     x11, x12
    csel    x11, x11, x12, lo               // br = min(32, n - t0)
    ldr     x12, [x20, #ML_HEAD]            // head_dim
    // Q = E_QH + (t0 * n_head + q_head) * head_dim * 2
    madd    x13, x10, x9, x27
    mul     x13, x13, x12
    ldr     x14, [x19, #E_QH]
    add     x14, x14, x13, lsl #1
    str     x14, [sp, #0]                   // args.q
    // q_stride_bytes = n_head * head_dim * 2, o_stride_bytes = E_WIDTH * 4
    mul     x13, x9, x12
    lsl     x13, x13, #1
    ldr     x14, [x19, #E_WIDTH]
    lsl     x14, x14, #2
    stp     x13, x14, [sp, #32]             // q_stride_bytes, o_stride_bytes
    stp     x12, x11, [sp, #48]             // head_dim, br
    ldr     x13, [sp, #(144 + F_POS)]
    add     x13, x13, x10                   // pos0 = pos + t0
    ldp     x14, x15, [x20, #ML_WINDOW]     // window, ring
    str     x13, [sp, #64]
    stp     x14, x15, [sp, #72]
    ldr     w13, [x20, #ML_ATTN_SCALE]
    ldr     x14, [sp, #(144 + F_MODEL)]
    ldr     w14, [x14, #M_ATTN_CAP]
    stp     w13, w14, [sp, #88]             // scale, cap
    // Out = (MLF_ATTN_GATE ? M_A : E_H) + (t0 * E_WIDTH + q_head * head_dim) * 4 (WIDE/MWIDE clobber x9)
    ldr     w14, [x20, #ML_FLAGS]
    tst     w14, #MLF_ATTN_GATE
    b.ne    486f
    WIDE    x14, E_H, x10
    b       487f
486:ldr     x15, [sp, #(144 + F_MODEL)]
    MWIDE   x14, x15, M_A, x10
487:mul     x13, x27, x12
    add     x14, x14, x13, lsl #2
    str     x14, [sp, #24]                  // args.out
    // K, V ring bases for kv_head (CACHE_SLOT clobbers x9, x10 — keep last!)
    CACHE_SLOT x14, ML_KC, x28, xzr
    CACHE_SLOT x15, ML_VC, x28, xzr
    stp     x14, x15, [sp, #8]              // args.k, args.v
    mov     x0, sp
    ldr     x1, [sp, #136]                  // use_sme
    bl      _k_amx_flash_attn_prefill
    b       485b
489:add     sp, sp, #144
504:END_STAGE
    BARRIER
    b       51f

    // FlashAttention-2 GQA (n < 16 or non-AMX/SME): share K/V loads across G = n_head/n_kv heads
480:ldp     x9, x10, [x20, #ML_N_HEAD]      // x9 = n_head, x10 = n_kv
    udiv    x11, x9, x10                    // G = n_head / n_kv
    mul     x12, x23, x10                   // n_tok * n_kv
    ldr     x13, [x19, #E_N_THREADS]
    mov     x14, #1                         // n_sub = 1
    cmp     x12, x13
    b.hs    490f
    cmp     x11, #1
    b.le    490f
    tst     x11, #3
    b.ne    488f
    lsl     x15, x12, #2
    cmp     x15, x13
    b.hi    488f
    mov     x14, #4
    b       490f
488:tst     x11, #1
    b.ne    490f
    mov     x14, #2
490:udiv    x15, x11, x14                   // g_sub = G / n_sub
    mul     x10, x10, x14                   // total_groups = n_kv * n_sub
    sub     sp, sp, #32
    stp     x11, x14, [sp]                  // [sp]=G, [sp+8]=n_sub
    stp     x15, x10, [sp, #16]             // [sp+16]=g_sub, [sp+24]=total_groups
49: NEXT_JOB x25
    udiv    x26, x25, x23                   // grp
    ldr     x10, [sp, #24]
    cmp     x26, x10
    b.hs    50f
    msub    x25, x26, x23, x25              // tok
    ldp     x11, x14, [sp]                  // G, n_sub
    ldr     x28, [sp, #16]                  // g_sub
    udiv    x27, x26, x14                   // kv_head = grp / n_sub
    msub    x9, x27, x14, x26               // sub_idx = grp % n_sub
    mul     x26, x27, x11
    madd    x26, x9, x28, x26               // q_head0 = kv_head * G + sub_idx * g_sub
    bl      u_attend
    b       49b
50: add     sp, sp, #32
    END_STAGE
    BARRIER

    // Optional sigmoid output gate (Qwen3.5 full attn) + quantize attention output
51: NEXT_JOB x25
    cmp     x25, x23
    b.hs    54f
    ldr     w9, [x20, #ML_FLAGS]
    tst     w9, #MLF_ATTN_GATE
    b.eq    53f
    ldr     x9, [sp, #F_MODEL]
    MWIDE   x27, x9, M_A, x25
    WIDE    x28, E_H, x25
    ldr     x9, [x20, #ML_HEAD]
    add     x28, x28, x9, lsl #2            // gate of head 0
    ldr     x26, [x20, #ML_N_HEAD]
    mov     x0, x27
52: mov     x1, x28
    ldr     x2, [x20, #ML_HEAD]
    bl      _k_sigmoid_mul                  // advances x0 by head floats
    ldr     x9, [x20, #ML_HEAD]
    add     x28, x28, x9, lsl #3            // skip 2 * head floats
    subs    x26, x26, #1
    b.ne    52b
    mov     x1, x27
    b       535f
53: WIDE    x1, E_H, x25
535:mov     x0, x25
    ldp     x9, x10, [x20, #ML_HEAD]
    mul     x2, x9, x10
    lsr     x2, x2, #5
    bl      _stage_quant
    b       51b
54: END_STAGE
    BARRIER
    ldp     x9, x10, [x20, #ML_HEAD]
    mul     x26, x9, x10                    // qd
    mov     x0, x26
    bl      _stage_columns
    ldr     x25, [x19, #E_N_EMBD]
    ldr     x9, [x19, #E_Y]
    UMAT    ML_O, MB_O, x26, x25, x9, x25
    NEXT_MATRIX ML_GATE
    // Optional O bias
    ldr     x9, [x20, #ML_O_BIAS]
    cbz     x9, mlp_block
55: NEXT_JOB x25
    cmp     x25, x23
    b.hs    56f
    ROW     x0, E_Y, E_N_EMBD, x25
    ldr     x1, [x20, #ML_O_BIAS]
    ldr     x2, [x19, #E_N_EMBD]
    bl      _k_add
    b       55b
56: END_STAGE
    BARRIER
    b       mlp_block

    // ==== 3B. Gated Delta Net Layer (Qwen3.5) ====
layer_gdn:
    ldr     x28, [sp, #F_MODEL]
    ldr     x25, [x19, #E_N_EMBD]
    ldp     x26, x27, [x28, #M_GDN_CH]      // channels, inner
    ldr     x9, [x19, #E_H]
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_Q, MB_Q, x25, x26, x9, x10
    ldr     x9, [x19, #E_H2]
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_K, MB_K, x25, x27, x9, x10
    ldr     x26, [x28, #M_GDN_VH]
    ldr     x9, [x19, #E_H2]
    add     x9, x9, x27, lsl #2
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_V, MB_V, x25, x26, x9, x10
    add     x27, x27, x26
    ldr     x9, [x19, #E_H2]
    add     x9, x9, x27, lsl #2
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_PLE_GATE, MB_PLE_GATE, x25, x26, x9, x10
    NEXT_MATRIX ML_O

    // Per token: conv4, SiLU, L2 norm of Q and K, decay & beta gates (parallelized by 1024-ch chunks at n == 1!)
    cmp     x23, #1
    b.ne    60f
    ldr     x28, [sp, #F_MODEL]
    ldr     x27, [x28, #M_GDN_CH]
    cmp     x27, #1024
    b.ls    60f
    add     x26, x27, #1023
    lsr     x26, x26, #10                   // n_chunks = ceil(gdn_ch / 1024)
601:NEXT_JOB x25
    cmp     x25, x26
    b.hi    66f
    b.eq    605f
    lsl     x25, x25, #10                   // off_ch = job * 1024
    sub     x27, x27, x25
    mov     x9, #1024
    cmp     x27, x9
    csel    x27, x27, x9, lo                // cnt_ch = min(1024, gdn_ch - off_ch)
    mov     x10, #0
    bl      gdn_conv_row
    add     x0, x11, x25, lsl #2
    mov     x10, #1
    bl      gdn_conv_row
    add     x1, x11, x25, lsl #2
    mov     x10, #2
    bl      gdn_conv_row
    add     x2, x11, x25, lsl #2
    ldr     x3, [x19, #E_H]
    add     x3, x3, x25, lsl #2
    ldr     x4, [x20, #ML_Q_NORM]
    add     x4, x4, x25, lsl #4             // w_conv + off_ch * 16
    mov     x5, x27                         // cnt_ch
    ldr     x6, [x28, #M_A]
    add     x6, x6, x25, lsl #2             // dst + off_ch * 4
    bl      _k_conv4
    ldr     x0, [x28, #M_A]
    add     x0, x0, x25, lsl #2
    ldr     x1, [x28, #M_ONES]
    mov     x2, x27
    bl      _k_swiglu
    // L2 norm for any Q/K heads in [off_ch, off_ch + cnt_ch)
    ldr     x9, [x28, #M_GDN_KH]
    lsl     x9, x9, #8                      // 2 * gdn_kh * 128
    cmp     x25, x9
    b.hs    604f
    add     x10, x25, x27
    cmp     x10, x9
    csel    x10, x10, x9, lo
    sub     x27, x10, x25
    lsr     x27, x27, #7                    // n_qk_heads in this chunk
    ldr     x10, [x28, #M_A]
    add     x25, x10, x25, lsl #2
603:mov     x0, x25
    bl      _k_l2norm
    add     x25, x25, #(GDN_DIM * 4)
    subs    x27, x27, #1
    b.ne    603b
604:ldr     x27, [x28, #M_GDN_CH]
    b       601b
605:ldr     x0, [x19, #E_H2]
    ldr     x9, [x28, #M_GDN_INNER]
    add     x0, x0, x9, lsl #2              // alpha then beta
    ldr     x1, [x28, #M_GB]
    ldr     x2, [x28, #M_GDN_VH]
    ldr     x3, [x20, #ML_K_NORM]           // dt_bias
    ldr     x4, [x20, #ML_PLE_POST]         // ssm_a
    bl      _qwen35_gates
    b       601b
60: NEXT_JOB x25
    cmp     x25, x23
    b.hs    66f
    mov     x26, #0
61: sub     x10, x25, #3
    adds    x10, x10, x26
    b.mi    62f
    WIDE    x11, E_H, x10
    b       63f
62: add     x10, x10, #3
    bl      gdn_conv_row
63: sub     sp, sp, #16
    str     x11, [sp]
    add     x26, x26, #1
    cmp     x26, #4
    b.lo    61b
    ldr     x0, [sp, #48]
    ldr     x1, [sp, #32]
    ldr     x2, [sp, #16]
    ldr     x3, [sp], #64
    ldr     x28, [sp, #F_MODEL]
    ldr     x4, [x20, #ML_Q_NORM]           // conv1d weights
    ldr     x5, [x28, #M_GDN_CH]
    MWIDE   x27, x28, M_A, x25
    mov     x6, x27
    bl      _k_conv4
    mov     x0, x27
    ldr     x1, [x28, #M_ONES]
    ldr     x2, [x28, #M_GDN_CH]
    bl      _k_swiglu                       // silu
    ldr     x26, [x28, #M_GDN_KH]
    lsl     x26, x26, #1
64: mov     x0, x27
    bl      _k_l2norm
    add     x27, x27, #(GDN_DIM * 4)
    subs    x26, x26, #1
    b.ne    64b
    WIDE    x26, E_H2, x25
    ldr     x9, [x28, #M_GDN_INNER]
    add     x26, x26, x9, lsl #2            // alpha then beta
    ldr     x27, [x28, #M_GB]
    ldr     x9, [x28, #M_GDN_VH]
    mul     x10, x9, x25
    add     x27, x27, x10, lsl #3
    mov     x0, x26
    mov     x1, x27
    mov     x2, x9
    ldr     x3, [x20, #ML_K_NORM]           // dt_bias
    ldr     x4, [x20, #ML_PLE_POST]         // ssm_a
    bl      _qwen35_gates
    b       60b
66: END_STAGE
    BARRIER

    // Per head: delta recurrence over all tokens + save last 3 conv rows
67: NEXT_JOB x25
    ldr     x28, [sp, #F_MODEL]
    ldr     x9, [x28, #M_GDN_VH]
    cmp     x25, x9
    b.hi    72f
    b.eq    70f
    ldr     x27, [x20, #ML_INDEX]
    madd    x27, x27, x9, x25
    ldr     x10, [x28, #M_STATE]
    add     x27, x10, x27, lsl #16          // head state ptr
    ldr     x10, [x28, #M_GDN_KH]
    udiv    x11, x25, x10
    msub    x13, x11, x10, x25              // key head = v_head % kh
    ldr     x12, [x28, #M_A]
    mov     x0, x27
    add     x1, x12, x13, lsl #9            // q, k and v of the first token
    add     x2, x1, x10, lsl #9
    add     x3, x12, x10, lsl #10
    add     x3, x3, x25, lsl #9
    ldr     x4, [x28, #M_GB]
    add     x4, x4, x25, lsl #2
    ldr     x5, [x28, #M_GDN_VH]
    ldr     x6, [x19, #E_WIDTH]
    mov     x7, x23
    bl      _k_delta
    b       67b
70: mov     x26, #0
71: mov     x10, x26
    bl      gdn_conv_row
    mov     x0, x11
    sub     x10, x23, #3
    adds    x10, x10, x26
    b.mi    711f
    WIDE    x1, E_H, x10
    b       712f
711:add     x10, x23, x26
    bl      gdn_conv_row
    mov     x1, x11
712:ldr     x28, [sp, #F_MODEL]
    ldr     x2, [x28, #M_GDN_CH]
    lsl     x2, x2, #2
    bl      _memcpy
    add     x26, x26, #1
    cmp     x26, #3
    b.lo    71b
    b       67b
72: END_STAGE
    BARRIER

    // Per token: head RMSNorm + SiLU gate + quant (parallelized by 8-head / 1024-float chunks at n == 1!)
    cmp     x23, #1
    b.ne    73f
    ldr     x28, [sp, #F_MODEL]
    ldr     x27, [x28, #M_GDN_VH]
    cmp     x27, #8
    b.ls    73f
    add     x26, x27, #7
    lsr     x26, x26, #3                    // n_chunks = ceil(gdn_vh / 8)
731:NEXT_JOB x25
    cmp     x25, x26
    b.hs    75f
    lsl     x25, x25, #3                    // off_h = job * 8
    sub     x9, x27, x25
    mov     x10, #8
    cmp     x9, x10
    csel    x9, x9, x10, lo                 // cnt_h = min(8, gdn_vh - off_h)
    stp     x25, x9, [sp, #-16]!
    ldr     x10, [x28, #M_A]
    ldr     x11, [x28, #M_GDN_KH]
    add     x10, x10, x11, lsl #10          // a_v base
    add     x25, x10, x25, lsl #9           // a_v + off_h * 512
    mov     x27, x24                        // per-thread scratch (<= 4 KB)
    stp     x9, x26, [sp, #-16]!
732:mov     x0, x27
    mov     x1, x25
    ldr     x2, [x20, #ML_GDN_NORM]
    mov     x3, #GDN_DIM
    ldr     s0, [x28, #M_RMS_EPS]
    bl      _k_rmsnorm_eps
    add     x25, x25, #(GDN_DIM * 4)
    add     x27, x27, #(GDN_DIM * 4)
    ldr     x9, [sp]
    subs    x9, x9, #1
    str     x9, [sp]
    b.ne    732b
    ldp     x9, x26, [sp], #16
    ldp     x25, x9, [sp], #16              // restore off_h, cnt_h
    lsl     x25, x25, #7                    // off_floats = off_h * 128 (mult of 1024!)
    lsl     x27, x9, #7                     // cnt_floats = cnt_h * 128
    ldr     x0, [x19, #E_H2]
    add     x0, x0, x25, lsl #2
    mov     x1, x24
    mov     x2, x27
    bl      _k_swiglu
    ldr     x0, [x19, #E_H2]
    add     x0, x0, x25, lsl #2
    mov     x1, x25                         // off_floats
    lsr     x2, x27, #5                     // nb_chunk
    bl      _stage_quant_chunk
    ldr     x27, [x28, #M_GDN_VH]
    b       731b
73: NEXT_JOB x25
    cmp     x25, x23
    b.hs    75f
    ldr     x28, [sp, #F_MODEL]
    MWIDE   x26, x28, M_A, x25
    ldr     x9, [x28, #M_GDN_KH]
    add     x26, x26, x9, lsl #10
    ldr     x27, [x28, #M_GDN_VH]
    str     x27, [sp, #-16]!
    mov     x27, x24
74: mov     x0, x27
    mov     x1, x26
    ldr     x2, [x20, #ML_GDN_NORM]
    mov     x3, #GDN_DIM
    ldr     s0, [x28, #M_RMS_EPS]
    bl      _k_rmsnorm_eps
    add     x26, x26, #(GDN_DIM * 4)
    add     x27, x27, #(GDN_DIM * 4)
    ldr     x9, [sp]
    subs    x9, x9, #1
    str     x9, [sp]
    b.ne    74b
    add     sp, sp, #16
    WIDE    x26, E_H2, x25
    mov     x0, x26
    mov     x1, x24
    ldr     x2, [x28, #M_GDN_INNER]
    bl      _k_swiglu
    mov     x0, x25
    mov     x1, x26
    ldr     x2, [x28, #M_GDN_INNER]
    lsr     x2, x2, #5
    bl      _stage_quant
    b       73b
75: END_STAGE
    BARRIER
    ldr     x28, [sp, #F_MODEL]
    ldr     x26, [x28, #M_GDN_INNER]
    mov     x0, x26
    bl      _stage_columns
    ldr     x25, [x19, #E_N_EMBD]
    ldr     x9, [x19, #E_Y]
    UMAT    ML_O, MB_O, x26, x25, x9, x25
    NEXT_MATRIX ML_GATE

    // ==== 3C. MLP Block (shared by Attention and GDN layers) ====
mlp_block:
    // Optional MLP-only skip (plan[layer] == 1): defer attention residual merge via ML_ATTN_POST + ML_SCALE!
    ADDR    x9, _bare_skip_plan
    ldr     x9, [x9]
    cbz     x9, 76f
    ldrb    w10, [x9, x21]
    cmp     w10, #1
    b.ne    76f
    ldr     x0, [x20, #ML_ATTN_POST]
    b       layer_next
76: mov     x0, #1
    ldr     x1, [x20, #ML_ATTN_POST]
    ldr     x2, [x20, #ML_FFN_NORM]
    fmov    s0, #1.0
    bl      residual_norm_stage

    ldr     x25, [x19, #E_N_EMBD]
    ldr     x26, [x20, #ML_FF]
    ldr     x9, [x19, #E_H]
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_GATE, MB_GATE, x25, x26, x9, x10
    ldr     x9, [x19, #E_H2]
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_UP, MB_UP, x25, x26, x9, x10
    NEXT_MATRIX ML_DOWN

    // SwiGLU or GeGLU + quant (parallelized by 2048-float chunks across P-cores at n == 1!)
    cmp     x23, #1
    b.ne    80f
    ldr     x27, [x20, #ML_FF]
    cmp     x27, #2048
    b.ls    80f
    add     x28, x27, #2047
    lsr     x28, x28, #11                   // n_chunks = ceil(ff / 2048)
801:NEXT_JOB x25
    cmp     x25, x28
    b.hs    82f
    lsl     x25, x25, #11                   // off_floats = job * 2048
    sub     x26, x27, x25
    mov     x9, #2048
    cmp     x26, x9
    csel    x26, x26, x9, lo                // cnt_floats = min(2048, ff - off)
    ldr     x0, [x19, #E_H]
    ldr     x1, [x19, #E_H2]
    add     x0, x0, x25, lsl #2
    add     x1, x1, x25, lsl #2
    mov     x2, x26
    ldr     x9, [sp, #F_MODEL]
    ldr     w9, [x9, #M_ACT]
    cbnz    w9, 802f
    bl      _k_swiglu
    b       803f
802:bl      _k_geglu
803:ldr     x0, [x19, #E_H]
    add     x0, x0, x25, lsl #2
    mov     x1, x25                         // off_floats
    lsr     x2, x26, #5                     // nb_chunk
    bl      _stage_quant_chunk
    b       801b
80: NEXT_JOB x25
    cmp     x25, x23
    b.hs    82f
    WIDE    x26, E_H, x25
    mov     x0, x26
    WIDE    x1, E_H2, x25
    ldr     x2, [x20, #ML_FF]
    ldr     x9, [sp, #F_MODEL]
    ldr     w9, [x9, #M_ACT]
    cbnz    w9, 81f
    bl      _k_swiglu
    b       815f
81: bl      _k_geglu
815:mov     x0, x25
    mov     x1, x26
    ldr     x2, [x20, #ML_FF]
    lsr     x2, x2, #5
    bl      _stage_quant
    b       80b
82: END_STAGE
    BARRIER
    ldr     x0, [x20, #ML_FF]
    bl      _stage_columns
    ldr     x25, [x20, #ML_FF]
    ldr     x26, [x19, #E_N_EMBD]
    ldr     x9, [x19, #E_Y]
    UMAT    ML_DOWN, MB_DOWN, x25, x26, x9, x26
    ldr     x9, [sp, #F_MODEL]
    ldr     x9, [x9, #M_PLE]
    cbnz    x9, 825f
    NEXT_LAYER
    b       826f
825:NEXT_MATRIX ML_PLE_GATE
826:

    // ==== 3D. Optional Per-Layer Embedding Block (Gemma 4 E2B/E4B) ====
    ldr     x0, [x20, #ML_FFN_POST]
    ldr     x27, [sp, #F_MODEL]
    ldr     x26, [x27, #M_PLE]
    cbz     x26, layer_next
    mov     x1, x0
    mov     x0, #1
    mov     x2, #0                          // quantize unnormalized x
    fmov    s0, #1.0
    bl      residual_norm_stage
    ldr     x25, [x19, #E_N_EMBD]
    ldr     x9, [x19, #E_H]
    ldr     x10, [x19, #E_WIDTH]
    UMAT    ML_PLE_GATE, MB_PLE_GATE, x25, x26, x9, x10
    NEXT_MATRIX ML_PLE_PROJ
83: NEXT_JOB x25
    cmp     x25, x23
    b.hs    84f
    WIDE    x28, E_H, x25
    mov     x0, x28
    ldr     x9, [x27, #M_PLE_TOTAL]
    mul     x9, x9, x25
    madd    x9, x26, x21, x9
    ldr     x1, [x27, #M_PLE_BUF]
    add     x1, x1, x9, lsl #2
    mov     x2, x26
    bl      _k_geglu
    mov     x0, x25
    mov     x1, x28
    lsr     x2, x26, #5
    bl      _stage_quant
    b       83b
84: END_STAGE
    BARRIER
    mov     x0, x26
    bl      _stage_columns
    ldr     x25, [x19, #E_N_EMBD]
    ldr     x9, [x19, #E_Y]
    UMAT    ML_PLE_PROJ, MB_PLE_PROJ, x26, x25, x9, x25
    NEXT_LAYER
    ldr     x0, [x20, #ML_PLE_POST]

layer_next:
    str     x0, [sp, #F_POST]
    ldr     w9, [x20, #ML_SCALE]
    str     w9, [sp, #F_SCALE]
    mov     x9, #1
    str     x9, [sp, #F_HAS_Y]
    add     x20, x20, #ML_SIZE
    add     x21, x21, #1
    ldr     x9, [x19, #E_N_LAYER]
    cmp     x21, x9
    b.lo    layer_loop

layer_done:
    // ---- 4. Final Output / Logits
    ldr     x28, [sp, #F_WANT]
    cbz     x28, finished
    cmp     x28, #WANT_HIDDEN
    b.eq    900f
    NEXT_JOB x25
    cbnz    x25, 92f
    sub     x25, x23, #1
    ROW     x26, E_X, E_N_EMBD, x25
    ldr     x10, [sp, #F_POST]
    ldr     w27, [sp, #F_SCALE]
    cbz     x10, 90f
    mov     x0, x26
    ROW     x1, E_Y, E_N_EMBD, x25
    mov     x2, x10
    ldr     x3, [x19, #E_N_EMBD]
    fmov    s0, w27
    bl      _k_add_norm
    b       91f
90: mov     x0, x26
    ROW     x1, E_Y, E_N_EMBD, x25
    ldr     x2, [x19, #E_N_EMBD]
    bl      _k_add
    movz    w9, #0x3f80, lsl #16
    cmp     w27, w9
    b.eq    91f
    mov     x0, x26
    ldr     x1, [x19, #E_N_EMBD]
    fmov    s0, w27
    bl      _k_scale
91: ldr     x0, [x19, #E_SCRATCH]           // bare_rows4 reads normalized hidden state from E_SCRATCH!
    mov     x1, x26
    ldr     x2, [x19, #E_OUT_NORM]
    ldr     x3, [x19, #E_N_EMBD]
    ldr     x9, [sp, #F_MODEL]
    ldr     s0, [x9, #M_RMS_EPS]
    bl      _k_rmsnorm_eps
    ldr     x1, [x19, #E_SCRATCH]
    ldr     x2, [x19, #E_N_EMBD]
    lsr     x2, x2, #5
    bl      _stage_quant_single
    cmp     x28, #WANT_TOP
    b.ne    92f
    ldr     x9, [sp, #F_MODEL]
    ldr     w9, [x9, #M_SCREEN_BITS]
    fmov    s1, #1.0                        // the 4-bit scores are logits
    cmp     w9, #2
    b.ne    91f
    ldr     x0, [x19, #E_SCRATCH]
    ldr     x1, [x19, #E_N_EMBD]
    ldr     x2, [x19, #E_PACK]
    ldr     x9, [x19, #E_WIDTH]
    add     x2, x2, x9, lsl #1
    bl      _k_quant_flat
    str     s0, [x19, #E_BIAS]
91: fmov    s0, s1
    mov     x0, x19
    ldr     x1, [x19, #E_SCRATCH]
    bl      _screen_prepare
92: END_STAGE
    BARRIER
    ldr     x27, [sp, #F_MODEL]
    add     sp, sp, #F_SIZE                 // the frame of PROLOGUE again, which _stage_screen and _stage_shortlist expect
.globl _pass_output
_pass_output:                               // arch_logits enters here: x19, x22-x24 as always, x27 model, x28 want
    cmp     x28, #WANT_TOP
    b.eq    95f
    // WANT_ALL: fast Q8_0 matmul if E_ROWS4 == NULL, else parallel E_ROWS4 (any GGML quant!)
    ldr     x9, [x19, #E_ROWS4]
    cbnz    x9, 93f
    ldr     x0, [x19, #E_OUTPUT]
    ldr     x1, [x19, #E_N_EMBD]
    ldr     x2, [x19, #E_N_VOCAB]
    ldr     x3, [x19, #E_LOGITS]
    mov     x4, #0
    mov     x5, #1
    bl      _stage_matmul
    BARRIER
    EPILOGUE
93: NEXT_JOB x25                            // 512 rows per job
    lsl     x25, x25, #9
    ldr     x26, [x19, #E_N_VOCAB]
    cmp     x25, x26
    b.hs    94f
    add     x27, x25, #512
    cmp     x27, x26
    csel    x27, x27, x26, lo
935:mov     x0, x19
    mov     x1, x25
    ldr     x2, [x19, #E_LOGITS]
    add     x2, x2, x25, lsl #2
    ldr     x9, [x19, #E_ROWS4]
    blr     x9
    add     x25, x25, #4
    cmp     x25, x27
    b.lo    935b
    b       93b
94: BARRIER
    EPILOGUE

    // WANT_TOP: 2-bit W2 screen (_stage_screen) or 4-bit W4 screen (_stage_screen_w4) -> _stage_shortlist
95: ldr     w9, [x27, #M_SCREEN_BITS]
    cmp     w9, #2
    b.ne    955f
    b       _stage_screen
955:b       _stage_screen_w4

900:// WANT_HIDDEN: finalize residual x[0..n-1] for every token in parallel, skip lm_head
    NEXT_JOB x25
    cmp     x25, x23
    b.hs    905f
    ROW     x26, E_X, E_N_EMBD, x25
    ldr     x10, [sp, #F_POST]
    ldr     w27, [sp, #F_SCALE]
    cbz     x10, 901f
    mov     x0, x26
    ROW     x1, E_Y, E_N_EMBD, x25
    mov     x2, x10
    ldr     x3, [x19, #E_N_EMBD]
    fmov    s0, w27
    bl      _k_add_norm
    b       900b
901:mov     x0, x26
    ROW     x1, E_Y, E_N_EMBD, x25
    ldr     x2, [x19, #E_N_EMBD]
    bl      _k_add
    movz    w9, #0x3f80, lsl #16
    cmp     w27, w9
    b.eq    900b
    mov     x0, x26
    ldr     x1, [x19, #E_N_EMBD]
    fmov    s0, w27
    bl      _k_scale
    b       900b
905:END_STAGE
    BARRIER

finished:
    add     sp, sp, #F_SIZE
    EPILOGUE

// ---------------------------------------------------------------- unified FlashAttention-2 GQA subroutine

// FlashAttention-2 GQA for token x25, starting Q-head x26, KV-head x27, group size x28 (g_sub).
// Caller pushed 32 bytes above model_pass's frame; we push 16 bytes -> model_pass frame is at [sp + 48].
.p2align 4
u_attend:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x9, [sp, #(48 + F_POS)]
    add     x9, x9, x25                     // abs_pos
    add     x6, x9, #1                      // visible positions
    ldp     x10, x11, [x20, #ML_WINDOW]     // x10 = window, x11 = ring
    cmp     x6, x10
    csel    x6, x6, x10, lo                 // len = min(abs_pos + 1, window)
    sub     x9, x9, x6
    add     x9, x9, #1                      // first_pos
    udiv    x12, x9, x11
    msub    x7, x12, x11, x9                // first_slot = first_pos % ring
    orr     x7, x7, x11, lsl #32            // ring_start = first_slot | (ring << 32)
    // Q pointer: E_QH + (tok * n_head + q_head0) * head_dim * 2
    ldp     x5, x9, [x20, #ML_HEAD]         // x5 = head_dim, x9 = n_head
    madd    x9, x25, x9, x26
    mul     x9, x9, x5
    ldr     x0, [x19, #E_QH]
    add     x0, x0, x9, lsl #1
    // K and V ring base pointers for kv_head x27
    CACHE_SLOT x1, ML_KC, x27, xzr
    CACHE_SLOT x2, ML_VC, x27, xzr
    // Output pointer: M_A[tok][q_head0] if MLF_ATTN_GATE, else E_H[tok][q_head0]
    ldr     w9, [x20, #ML_FLAGS]
    tst     w9, #MLF_ATTN_GATE
    b.ne    1f
    WIDE    x3, E_H, x25
    b       2f
1:  ldr     x9, [sp, #(48 + F_MODEL)]
    MWIDE   x3, x9, M_A, x25
2:  mul     x9, x26, x5
    add     x3, x3, x9, lsl #2
    mov     x4, x28                         // G = g_sub
    ldr     s0, [x20, #ML_ATTN_SCALE]
    ldr     x9, [sp, #(48 + F_MODEL)]
    ldr     s1, [x9, #M_ATTN_CAP]
    bl      _k_flash_attn_gqa
    ldp     x29, x30, [sp], #16
    ret
