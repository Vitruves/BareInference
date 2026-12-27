// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Pure ARM64 + Apple AMX BLAS/GEMM engine tailored for CPU LLM inference.
// Zero external frameworks (replaces Accelerate cblas_sgemm / BNNS in hand-written assembly),
// zero weight repacking (streams all 20 GGML quantizations directly from mmap into L1 tiles).
//
// Two precision/performance tiers built on Apple AMX (M2 / M3):
//   1. FMA16 64x32 chunked (KC=256) with per-chunk activation block-floating-point scaling
//      and FP32 outer accumulation: ~2.5-3.0 TFLOPS on M3, < 0.1% L2 error even at K=15360
//      with 500x outliers (5x more accurate than NEON INT8 smmla, 3-20x faster).
//      Dedicated fused NEON dequant+transpose tile packers for Q4_0, Q8_0, Q4_1, F16, BF16,
//      plus universal zero-copy fallback via bare_dequant_row for all remaining GGML types.
//   2. FMA32 32x32 and 64x16 (exact IEEE-754 FP32 x FP32 -> FP32, ~1.5 TFLOPS on M3):
//      used for TYPE_F32 weights and the standalone drop-in bare_amx_sgemm API.
//
// AMX instruction encodings: https://github.com/corsix/amx
#include "stage.h"
#include "gguf.h"
#include "iq3.h"
#include "hybrid.h"

.macro AMX op, reg
    .inst   0x00201000 | (\op) << 5 | (\reg)
.endm
.macro LDX reg
    AMX     0, \reg
    LOAD_FOUR 0, \reg
.endm
.macro LDY reg
    AMX     1, \reg
    LOAD_FOUR 1, \reg
.endm
.macro STZ reg
    AMX     5, \reg
.endm
.macro FMA32 reg
    AMX     12, \reg
.endm
.macro FMA16 reg
    AMX     15, \reg
.endm
.macro AMX_ON
    nop
    nop
    nop
    AMX     17, 0
.endm
.macro AMX_OFF
    nop
    nop
    nop
    AMX     17, 1
.endm

#define FOUR_REGS (1 << 62 | 1 << 60)       // LDX/LDY: 256 bytes (4 regs), aligned
#define TWO_REGS  (1 << 62)                 // STZ: 128 bytes (2 Z rows), aligned
#define FIRST     (1 << 27)                 // FMA16/FMA32: Z = X * Y (zeroes accumulator)

#define KC          256                     // K-chunk size (matches all K-quant super-blocks, L1-resident)
#define AF_THREAD_SZ 81920                  // per-thread L1/L2 workspace (256B aligned)
#define AT_W0       0                       // [256][32] fp16 (16 KB) or [128][32] fp32
#define AT_W1       16384                   // [256][32] fp16 (16 KB) or [128][32] fp32
#define AT_CACC     32768                   // [128][64] fp32 (32 KB)
#define AT_DQ       65536                   // [8][256] fp32 (8 KB) for universal dequant
#define AT_STZ      73728                   // [32][64] fp16 / [32][32] fp32 (4 KB)
#define AT_X32      77824                   // [64][16] or [32][32] fp32 (4 KB) for FMA32 X chunk; FMA16: a second AT_STZ, for odd panels

// struct amx_fp_ctx (at E_AMX_FP)
#define AF_SCALES   0                       // float *scales: [W_CHUNKS][128]
#define AF_PANELS   8                       // __fp16 *panels: [W_CHUNKS][4][256][32]
#define AF_ROWS     16                      // __fp16 *rows: [128][W_ROUND]
#define AF_TILES    24                      // uint8_t *tiles: [n_threads][AF_THREAD_SZ]
#define AF_W_ROUND  32                      // int64_t width rounded up to 256
#define AF_HDR_SZ   256

// 8-row NEON transpose butterfly (v0-v7 -> v16-v23)
.macro SHUFFLE count, size, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7
    zip1    \b0\().\count\size, \a0\().\count\size, \a4\().\count\size
    zip2    \b1\().\count\size, \a0\().\count\size, \a4\().\count\size
    zip1    \b2\().\count\size, \a1\().\count\size, \a5\().\count\size
    zip2    \b3\().\count\size, \a1\().\count\size, \a5\().\count\size
    zip1    \b4\().\count\size, \a2\().\count\size, \a6\().\count\size
    zip2    \b5\().\count\size, \a2\().\count\size, \a6\().\count\size
    zip1    \b6\().\count\size, \a3\().\count\size, \a7\().\count\size
    zip2    \b7\().\count\size, \a3\().\count\size, \a7\().\count\size
.endm
.macro TRANSPOSE count, size
    SHUFFLE \count, \size, v0, v1, v2, v3, v4, v5, v6, v7, v16, v17, v18, v19, v20, v21, v22, v23
    SHUFFLE \count, \size, v16, v17, v18, v19, v20, v21, v22, v23, v0, v1, v2, v3, v4, v5, v6, v7
    SHUFFLE \count, \size, v0, v1, v2, v3, v4, v5, v6, v7, v16, v17, v18, v19, v20, v21, v22, v23
.endm

// Note: SAVE_D8_D15 / LOAD_D8_D15 are defined in asm.h

.macro MOV_THREAD_SZ reg                    // AF_THREAD_SZ = 81920 = 5 << 14
    mov     \reg, #5
    lsl     \reg, \reg, #14
.endm

.section __TEXT,__const
.p2align 6
zero_block:
    .zero   1024
.p2align 4
q4_0_high:                                  // high byte of fp16(q - 8): the low one is 0 for these 16 numbers
    .byte   0xc8, 0xc7, 0xc6, 0xc5, 0xc4, 0xc2, 0xc0, 0xbc, 0x00, 0x3c, 0x40, 0x42, 0x44, 0x45, 0x46, 0x47

.text

// ---------------------------------------------------------------- detection & allocation

// int64_t amx_fp_available(void): 1 on Apple M1 (only if built for it), M2 and M3 chips (AMX2+/AMX3 with FOUR_REGS, FMA32, FMA16)
FUNC amx_fp_available
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    mov     x9, #4
    stp     xzr, x9, [sp, #16]
    STR     x0, "hw.cpufamily"
    add     x1, sp, #16
    add     x2, sp, #24
    mov     x3, #0
    mov     x4, #0
    bl      _sysctlbyname
    ldr     w9, [sp, #16]
    mov     x0, #0
.macro FPFAM high, low
    movz    w10, #\high, lsl #16
    movk    w10, #\low
    cmp     w9, w10
    cinc    x0, x0, eq
.endm
#ifdef BARE_M1
    FPFAM   0x1b58, 0x8bb3                  // M1 / M1 Pro / M1 Max / M1 Ultra (FIRESTORM_ICESTORM)
#endif
    FPFAM   0xda33, 0xd83d                  // M2 / M2 Pro / M2 Max / M2 Ultra (BLIZZARD_AVALANCHE)
    FPFAM   0xfa33, 0x415e                  // M3 (IBIZA)
    FPFAM   0x5f4d, 0xea93                  // M3 Pro (LOBOS)
    FPFAM   0x7201, 0x5832                  // M3 Max (PALMA)
    ldp     x29, x30, [sp], #32
    ret

// void *bare_amx_fp_init(int64_t width, int64_t n_threads)
FUNC bare_amx_fp_init
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0                         // width
    mov     x20, x1                         // n_threads
    bl      _amx_fp_available
    mov     x24, #0                         // backend = 0 (AMX)
    cbnz    x0, 1f
    bl      _sme_available
    cbz     x0, 9f
    mov     x24, #1                         // backend = 1 (ARMv9 SME on M4/M5)
1:  add     x21, x19, #255
    and     x21, x21, #~255                 // w_round
    lsr     x22, x21, #8                    // n_chunks
    // Total size: AF_HDR_SZ + n_chunks*512 + n_chunks*65536 + w_round*256 + n_threads*AF_THREAD_SZ
    mov     x23, #AF_HDR_SZ
    lsl     x9, x22, #9                     // scales_bytes
    add     x23, x23, x9
    lsl     x9, x22, #16                    // panels_bytes
    add     x23, x23, x9
    lsl     x9, x21, #8                     // rows_bytes (128 * w_round * 2)
    add     x23, x23, x9
    MOV_THREAD_SZ x9
    madd    x23, x20, x9, x23
    mov     x0, x23
    bl      _bare_alloc
    // Fill struct amx_fp_ctx
    add     x9, x0, #AF_HDR_SZ              // scales
    str     x9, [x0, #AF_SCALES]
    add     x9, x9, x22, lsl #9             // panels
    str     x9, [x0, #AF_PANELS]
    add     x9, x9, x22, lsl #16            // rows
    str     x9, [x0, #AF_ROWS]
    add     x9, x9, x21, lsl #8             // tiles
    str     x9, [x0, #AF_TILES]
    str     x21, [x0, #AF_W_ROUND]
    str     x24, [x0, #AF_BACKEND]
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret

// ---------------------------------------------------------------- activation quantization & panel packing

// void k_amx_fp_quant(const float *x, size_t cols, size_t tok, void *ctx)
// Scales each 256-col chunk of token `tok` to max|x_h| = 2.0 (so 256*2*|w| never overflows fp16
// even for |w|=127!), stores scale = max_abs * 0.5 into AF_SCALES[kb*128 + tok], and fp16 into AF_ROWS.
// cols is a multiple of 32 (handled in steps of 16 floats).
FUNC k_amx_fp_quant
    ldr     x9, [x3, #AF_W_ROUND]
    ldr     x4, [x3, #AF_ROWS]
    mul     x9, x9, x2
    add     x4, x4, x9, lsl #1              // dst_row = rows + tok * w_round * 2
    ldr     x5, [x3, #AF_SCALES]
    add     x5, x5, x2, lsl #2              // scale_ptr = scales + tok * 4 (stride 512 per chunk)
    movz    w14, #0x0d80, lsl #16           // ~7.88e-31f (subnormal guard)
    fmov    s16, w14
    fmov    s17, #2.0
    fmov    s18, #0.5
1:  mov     x6, #KC
    cmp     x1, x6
    csel    x6, x1, x6, lo                  // kc = min(256, rem_cols)
    // Pass 1: find max_abs over kc floats (multiple of 16)
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    mov     x7, x0
    mov     x8, x6
2:  ldp     q4, q5, [x7], #32
    ldp     q6, q7, [x7], #32
    fabs    v4.4s, v4.4s
    fabs    v5.4s, v5.4s
    fabs    v6.4s, v6.4s
    fabs    v7.4s, v7.4s
    fmax    v0.4s, v0.4s, v4.4s
    fmax    v1.4s, v1.4s, v5.4s
    fmax    v2.4s, v2.4s, v6.4s
    fmax    v3.4s, v3.4s, v7.4s
    subs    x8, x8, #16
    b.ne    2b
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v0.4s, v0.4s, v2.4s
    fmaxv   s0, v0.4s
    fcmp    s0, s16
    b.le    4f                              // all zeros / tiny
    fdiv    s1, s17, s0                     // inv = 2.0 / max_abs
    fmul    s2, s0, s18                     // scale = max_abs * 0.5
    str     s2, [x5]
    add     x5, x5, #512
    dup     v19.4s, v1.s[0]
    mov     x8, x6
3:  ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x0], #32
    fmul    v4.4s, v4.4s, v19.4s
    fmul    v5.4s, v5.4s, v19.4s
    fmul    v6.4s, v6.4s, v19.4s
    fmul    v7.4s, v7.4s, v19.4s
    fcvtn   v4.4h, v4.4s
    fcvtn2  v4.8h, v5.4s
    fcvtn   v6.4h, v6.4s
    fcvtn2  v6.8h, v7.4s
    stp     q4, q6, [x4], #32
    subs    x8, x8, #16
    b.ne    3b
    b       6f
4:  str     wzr, [x5]
    add     x5, x5, #512
    movi    v4.2d, #0
    add     x0, x0, x6, lsl #2
    mov     x8, x6
5:  stp     q4, q4, [x4], #32
    subs    x8, x8, #16
    b.ne    5b
6:  subs    x1, x1, x6
    b.ne    1b
    ret

// k_amx_fp_quant_f16 is implemented in C NEON SIMD in src/cpu/simd.c (+35% via native FP16 max_abs pass, bit-exact).

// void bare_hybrid_amx_pass(engine *e, int64_t tid)
// Runs all queued hybrid_jobs on the P-core AMX spin-pool in lockstep with Metal via MTLSharedEvent.
FUNC bare_hybrid_amx_pass
    PROLOGUE
    mov     x19, x0                         // engine
    mov     x20, x1                         // tid
    ldr     x22, [x19, #E_COUNTERS]
    ldp     x9, x10, [x19, #E_SCRATCH]
    madd    x24, x10, x20, x9               // thread scratch (used by _stage_matmul_amx to recover tid)
    ADDR    x21, _hybrid_run
    ldr     x28, [x21, #HR_JOBS]
    ldr     x27, [x21, #HR_N_JOBS]
    mov     x26, #0
1:  cmp     x26, x27
    b.hs    9f
    cbnz    x20, 3f
    mov     w25, #4096
2:  ldr     x0, [x21, #HR_EVENT]
    bl      _metal_event_get
    ldr     x9, [x28, #HJ_WAIT]
    cmp     x0, x9
    b.hs    3f
    yield
    subs    w25, w25, #1
    b.ne    2b
    bl      _sched_yield
    mov     w25, #4096
    b       2b
3:  BARRIER
    ldr     x23, [x28, #HJ_N]
4:  NEXT_JOB x25
    cmp     x25, x23
    b.hs    5f
    ldr     x0, [x28, #HJ_H_CPU]
    ldr     x9, [x28, #HJ_H_STRIDE]
    mul     x9, x9, x25
    add     x0, x0, x9, lsl #1              // h_cpu + tok * h_stride * 2
    ldr     x1, [x28, #HJ_COLS]
    mov     x2, x25
    ldr     x3, [x19, #E_AMX_FP]
    bl      _k_amx_fp_quant_f16
    b       4b
5:  END_STAGE
    BARRIER
    ldr     x0, [x28, #HJ_COLS]
    bl      _stage_columns
    ldr     x0, [x28, #HJ_W0]
    ldr     x1, [x28, #HJ_COLS]
    ldr     x2, [x28, #HJ_ROWS0]
    ldr     x3, [x28, #HJ_DST0]
    ldr     x4, [x28, #HJ_STRIDE0]
    mov     x5, x23
    ldr     x6, [x28, #HJ_TYPE0]
    bl      _stage_matmul_amx
    ldr     x9, [x28, #HJ_N_MATS]
    cmp     x9, #2
    b.ne    6f
    ldr     x0, [x28, #HJ_W1]
    ldr     x1, [x28, #HJ_COLS]
    ldr     x2, [x28, #HJ_ROWS1]
    ldr     x3, [x28, #HJ_DST1]
    ldr     x4, [x28, #HJ_STRIDE1]
    mov     x5, x23
    ldr     x6, [x28, #HJ_TYPE1]
    bl      _stage_matmul_amx
6:  BARRIER
    cbnz    x20, 7f
    dmb     ishst
    ldr     x0, [x21, #HR_EVENT]
    ldr     x1, [x28, #HJ_SIG]
    bl      _metal_event_set
7:  add     x28, x28, #HJ_SIZE
    add     x26, x26, #1
    b       1b
9:  EPILOGUE

// void k_amx_fp_columns(void *ctx, size_t cols, size_t n, size_t job)
// Transposes one (panel p, chunk kb) from AF_ROWS into AF_PANELS[kb][p][kc][32]: 8 tokens at a time over all columns, so
// that no more than 8 rows, which are a large power of two apart, share the L1 cache.
FUNC k_amx_fp_columns
    add     x9, x1, #255
    lsr     x9, x9, #8                      // n_chunks
    udiv    x10, x3, x9                     // p = job / n_chunks
    msub    x11, x10, x9, x3                // kb = job % n_chunks
    lsl     x12, x11, #8                    // k0 = kb * 256
    sub     x13, x1, x12
    mov     x14, #KC
    cmp     x13, x14
    csel    x13, x13, x14, lo               // kc = min(256, cols - k0), multiple of 8
    ldr     x14, [x0, #AF_W_ROUND]
    lsl     x15, x14, #1                    // row_stride_bytes = w_round * 2
    ldr     x4, [x0, #AF_ROWS]
    lsl     x5, x10, #5                     // tok0 = p * 32
    madd    x4, x5, x15, x4
    add     x4, x4, x12, lsl #1             // src = rows + tok0 * row_stride + k0 * 2
    ldr     x6, [x0, #AF_PANELS]
    add     x6, x6, x11, lsl #16            // + kb * 65536
    add     x6, x6, x10, lsl #14            // + p * 16384
    sub     x7, x2, x5                      // rem_tok = n - tok0 (1..32+)
    ADDR    x14, zero_block                 // stands for missing tokens; at least kc * 2 bytes
    mov     x5, #0                          // token of the panel
1:  cmp     x5, x7
    b.hs    3f                              // lanes without a token: whatever they hold, nobody stores their results
    mov     x12, x4
    .irp    r, x0, x1, x2, x3, x8, x9, x10, x11
    cmp     x5, x7
    csel    \r, x12, x14, lo
    add     x12, x12, x15
    add     x5, x5, #1
    .endr
    mov     x16, x6
    mov     x17, x13                        // kc
2:  ldr     q0, [x0], #16
    ldr     q1, [x1], #16
    ldr     q2, [x2], #16
    ldr     q3, [x3], #16
    ldr     q4, [x8], #16
    ldr     q5, [x9], #16
    ldr     q6, [x10], #16
    ldr     q7, [x11], #16
    TRANSPOSE 8, h
    str     q16, [x16]
    str     q17, [x16, #64]
    str     q18, [x16, #128]
    str     q19, [x16, #192]
    str     q20, [x16, #256]
    str     q21, [x16, #320]
    str     q22, [x16, #384]
    str     q23, [x16, #448]
    add     x16, x16, #512
    subs    x17, x17, #8
    b.ne    2b
    add     x4, x4, x15, lsl #3             // the next 8 tokens
    add     x6, x6, #16
    cmp     x5, #32
    b.ne    1b
3:  ret

// ---------------------------------------------------------------- fused NEON weight tile packers
// Common contract for all pack_tile_* helpers:
//   x0 = W (at row r0, col k0), x1 = row_bytes, x2 = rem_rows (1..32), x3 = kc (mult of 32), x4 = dst ([kc][32] fp16)
//   (pack_tile_any also takes x5 = ggml_type, x6 = tmp_f32 [8][256] floats)

// Helper macro: set up 8 row pointers x8..x15 for group g (x5 = g*8), clamping >= rem_rows to zero_block (x7)
.macro SETUP_ONE_ROW dst, off
    add     x16, x5, #\off
    madd    x17, x16, x1, x0
    cmp     x16, x2
    csel    \dst, x17, x7, lo
.endm
.macro SETUP_8ROWS
    SETUP_ONE_ROW x8,  0
    SETUP_ONE_ROW x9,  1
    SETUP_ONE_ROW x10, 2
    SETUP_ONE_ROW x11, 3
    SETUP_ONE_ROW x12, 4
    SETUP_ONE_ROW x13, 5
    SETUP_ONE_ROW x14, 6
    SETUP_ONE_ROW x15, 7
.endm
.macro SETUP_4ROWS
    SETUP_ONE_ROW x8,  0
    SETUP_ONE_ROW x9,  1
    SETUP_ONE_ROW x10, 2
    SETUP_ONE_ROW x11, 3
.endm

// Asks for the same 8 rows of the next chunk of 256 columns: rows are far apart and each chunk reads only 1 to 4 cache
// lines of a row, too few for the hardware to see a stream. The offsets are the new lines of the next chunk. Past the last
// chunk they fall in the following rows, or after the file: a prefetch never faults.
.macro PREFETCH_NEXT offsets:vararg
    .irp    at, \offsets
    .irp    r, x8, x9, x10, x11, x12, x13, x14, x15
    prfm    pldl1keep, [\r, #\at]
    .endr
    .endr
.endm

// 8 fp16 scales, one at the start of a block of each row -> v28.8h, put together in general registers: these units have nothing
// else to do. The row pointers go to the next block, step bytes further. Changes x7 and x17.
.macro SCALES_4 a, b, c, d, step
    ldrh    w17, [\a], #\step
    ldrh    w7, [\b], #\step
    bfi     x17, x7, #16, #16
    ldrh    w7, [\c], #\step
    bfi     x17, x7, #32, #16
    ldrh    w7, [\d], #\step
    bfi     x17, x7, #48, #16
.endm
.macro SCALES_8 step
    SCALES_4 x8, x9, x10, x11, \step
    fmov    d28, x17
    SCALES_4 x12, x13, x14, x15, \step
    mov     v28.d[1], x17
.endm
.macro D_M_PAIR a, b, step                  // the same for the two scales of Q4_1, 2 rows -> x17
    ldr     w17, [\a], #\step
    ldr     w7, [\b], #\step
    bfi     x17, x7, #32, #32
.endm
.macro CODES_8 back                         // 16 bytes of each row -> v0..v7
    ldur    q0, [x8, #-\back]
    ldur    q1, [x9, #-\back]
    ldur    q2, [x10, #-\back]
    ldur    q3, [x11, #-\back]
    ldur    q4, [x12, #-\back]
    ldur    q5, [x13, #-\back]
    ldur    q6, [x14, #-\back]
    ldur    q7, [x15, #-\back]
.endm

// One vector of transposed Q4_0 bytes, columns 2j and 2j + 1 of 8 rows -> 4 columns of fp16 at x6 + at: the low nibbles are
// columns 2j and 2j + 1, the high ones 16 more. v26 = 15, v27 = q4_0_high, v28 = scales.
.macro EMIT_4COLS_Q4_0 r, at
    and     v0.16b, \r\().16b, v26.16b
    ushr    v1.16b, \r\().16b, #4
    tbl     v0.16b, {v27.16b}, v0.16b
    tbl     v1.16b, {v27.16b}, v1.16b
    shll    v2.8h, v0.8b, #8
    shll2   v3.8h, v0.16b, #8
    shll    v4.8h, v1.8b, #8
    shll2   v5.8h, v1.16b, #8
    fmul    v2.8h, v2.8h, v28.8h
    fmul    v3.8h, v3.8h, v28.8h
    fmul    v4.8h, v4.8h, v28.8h
    fmul    v5.8h, v5.8h, v28.8h
    str     q2, [x6, #\at]
    str     q3, [x6, #(\at + 64)]
    str     q4, [x6, #(\at + 1024)]
    str     q5, [x6, #(\at + 1024 + 64)]
.endm

// The unsigned formats keep both bytes of a row in one 16-bit lane, so that a mask and a conversion with fraction bits give a
// column, without widening. NIBBLES: v0-v3 = columns lo(2j), lo(2j + 1), hi(2j), hi(2j + 1) of the bytes in r.
// v24 = 0x000f, v25 = 0x0f00, v26 = 0x00f0.
.macro NIBBLES r
    and     v0.16b, \r\().16b, v24.16b
    and     v1.16b, \r\().16b, v25.16b
    and     v2.16b, \r\().16b, v26.16b
    ushr    v3.8h, \r\().8h, #12
    ucvtf   v0.8h, v0.8h
    ucvtf   v1.8h, v1.8h, #8
    ucvtf   v2.8h, v2.8h, #4
    ucvtf   v3.8h, v3.8h
.endm
.macro NIBBLE_MASKS
    movi    v24.8h, #0x0f
    movi    v25.8h, #0x0f, lsl #8
    movi    v26.8h, #0xf0
.endm
// v0-v3 -> [x6 + at], [x6 + at + 64], [x6 + at + far], [x6 + at + far + 64]: v0, v1 with scales d0 and offsets m0, v2, v3 with d1, m1
.macro EMIT_4COLS_AFFINE at, far, d0, m0, d1, m1
    mov     v4.16b, \m0\().16b
    mov     v5.16b, \m0\().16b
    mov     v6.16b, \m1\().16b
    mov     v7.16b, \m1\().16b
    fmla    v4.8h, v0.8h, \d0\().8h
    fmla    v5.8h, v1.8h, \d0\().8h
    fmla    v6.8h, v2.8h, \d1\().8h
    fmla    v7.8h, v3.8h, \d1\().8h
    str     q4, [x6, #\at]
    str     q5, [x6, #(\at + 64)]
    str     q6, [x6, #(\at + \far)]
    str     q7, [x6, #(\at + \far + 64)]
.endm

.macro Q4_1_COLS r, at
    NIBBLES \r
    EMIT_4COLS_AFFINE \at, 1024, v28, v29, v28, v29
.endm
.macro Q4_K_COLS r, at                      // the high nibbles are the next 32 columns, with their own scales
    NIBBLES \r
    EMIT_4COLS_AFFINE \at, 2048, v28, v29, v30, v31
.endm
// The same with the fifth bits, transposed alike, 128 bytes at x17: bit 2p of a byte goes with the low nibble, bit 2p + 1 with
// the high one. v24 = 0x001f, v25 = 0x1f00, v26 = -2p in every byte.
.macro Q5_K_COLS r, at
    ldr     q27, [x17, #(\at / 8)]
    ushl    v27.16b, v27.16b, v26.16b
    shl     v2.16b, v27.16b, #3
    sri     v2.16b, \r\().16b, #4
    sli     \r\().16b, v27.16b, #4
    and     v3.16b, v2.16b, v25.16b
    and     v2.16b, v2.16b, v24.16b
    and     v0.16b, \r\().16b, v24.16b
    and     v1.16b, \r\().16b, v25.16b
    ucvtf   v0.8h, v0.8h
    ucvtf   v1.8h, v1.8h, #8
    ucvtf   v2.8h, v2.8h
    ucvtf   v3.8h, v3.8h, #8
    EMIT_4COLS_AFFINE \at, 2048, v28, v29, v30, v31
.endm
.macro EACH_8 what                          // the 8 vectors of a transposition, with the offset of their first column
    \what  v16, 0
    \what  v17, 128
    \what  v18, 256
    \what  v19, 384
    \what  v20, 512
    \what  v21, 640
    \what  v22, 768
    \what  v23, 896
.endm

// Helper macro: convert 16 transposed signed int8 columns in v16..v23 -> fp16 * v28.8h -> [out], stride 64
.macro EMIT_2COLS_S8 r, out
    sxtl    v24.8h, \r\().8b
    sxtl2   v25.8h, \r\().16b
    scvtf   v24.8h, v24.8h
    scvtf   v25.8h, v25.8h
    fmul    v24.8h, v24.8h, v28.8h
    fmul    v25.8h, v25.8h, v28.8h
    str     q24, [\out], #64
    str     q25, [\out], #64
.endm
.macro EMIT_16COLS_S8 out
    EMIT_2COLS_S8 v16, \out
    EMIT_2COLS_S8 v17, \out
    EMIT_2COLS_S8 v18, \out
    EMIT_2COLS_S8 v19, \out
    EMIT_2COLS_S8 v20, \out
    EMIT_2COLS_S8 v21, \out
    EMIT_2COLS_S8 v22, \out
    EMIT_2COLS_S8 v23, \out
.endm

// 1. Q4_0: {f16 d, u8 qs[16]} = 18 bytes/32 cols. The packed bytes are transposed once, for 32 columns; a table turns the
//    nibbles into fp16(q - 8).
.p2align 4
pack_tile_q4_0:
    ADDR    x16, q4_0_high
    ldr     q27, [x16]
    movi    v26.16b, #15
    mov     x5, #0                          // r_base = 0, 8, 16, 24
1:  cmp     x5, x2
    b.hs    4f
    ADDR    x7, zero_block
    SETUP_8ROWS
    PREFETCH_NEXT 264, 280
    add     x6, x4, x5, lsl #1              // out = dst + r_base * 2
    lsr     x16, x3, #5                     // nb = kc / 32
2:  SCALES_8 18
    CODES_8 16
    TRANSPOSE 16, b
    EACH_8  EMIT_4COLS_Q4_0
    add     x6, x6, #2048
    subs    x16, x16, #1
    b.ne    2b
    b       6f
4:  movi    v0.2d, #0
    add     x6, x4, x5, lsl #1
    mov     x16, x3
5:  str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    5b
6:  add     x5, x5, #8
    cmp     x5, #32
    b.ne    1b
    ret

// 2. Q8_0: {f16 d, int8 qs[32]} = 34 bytes/32 cols. Fused 8x16 int8 transpose + post-transpose fp16 scale!
.p2align 4
pack_tile_q8_0:
    mov     x5, #0
1:  cmp     x5, x2
    b.hs    4f
    ADDR    x7, zero_block
    SETUP_8ROWS
    PREFETCH_NEXT 392, 520, 536
    add     x6, x4, x5, lsl #1
    lsr     x16, x3, #5
2:  SCALES_8 34
    CODES_8 32                              // cols 0..15
    TRANSPOSE 16, b
    EMIT_16COLS_S8 x6
    CODES_8 16                              // cols 16..31
    TRANSPOSE 16, b
    EMIT_16COLS_S8 x6
    subs    x16, x16, #1
    b.ne    2b
    b       6f
4:  movi    v0.2d, #0
    add     x6, x4, x5, lsl #1
    mov     x16, x3
5:  str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    5b
6:  add     x5, x5, #8
    cmp     x5, #32
    b.ne    1b
    ret

// 3. Q4_1: {f16 d, f16 m, u8 qs[16]} = 20 bytes/32 cols: d * q + m
.p2align 4
pack_tile_q4_1:
    NIBBLE_MASKS
    mov     x5, #0
1:  cmp     x5, x2
    b.hs    4f
    ADDR    x7, zero_block
    SETUP_8ROWS
    PREFETCH_NEXT 280, 312
    add     x6, x4, x5, lsl #1
    lsr     x16, x3, #5
2:  D_M_PAIR x8,  x9,  20                   // d, m of rows 0 to 3 -> v30, of rows 4 to 7 -> v31
    fmov    d30, x17
    D_M_PAIR x10, x11, 20
    mov     v30.d[1], x17
    D_M_PAIR x12, x13, 20
    fmov    d31, x17
    D_M_PAIR x14, x15, 20
    mov     v31.d[1], x17
    CODES_8 16
    uzp1    v28.8h, v30.8h, v31.8h          // d
    uzp2    v29.8h, v30.8h, v31.8h          // m
    TRANSPOSE 8, h
    EACH_8  Q4_1_COLS
    add     x6, x6, #2048
    subs    x16, x16, #1
    b.ne    2b
    b       6f
4:  movi    v0.2d, #0
    add     x6, x4, x5, lsl #1
    mov     x16, x3
5:  str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    5b
6:  add     x5, x5, #8
    cmp     x5, #32
    b.ne    1b
    ret

// 4. F16: direct 8x8 fp16 load + transpose (zero math!)
.p2align 4
pack_tile_f16:
    ADDR    x7, zero_block
    mov     x5, #0
1:  cmp     x5, x2
    b.hs    4f
    SETUP_8ROWS
    PREFETCH_NEXT 632, 760, 888, 1016
    add     x6, x4, x5, lsl #1
    lsr     x16, x3, #3                     // kc / 8
2:  ldr     q0, [x8],  #16
    ldr     q1, [x9],  #16
    ldr     q2, [x10], #16
    ldr     q3, [x11], #16
    ldr     q4, [x12], #16
    ldr     q5, [x13], #16
    ldr     q6, [x14], #16
    ldr     q7, [x15], #16
    TRANSPOSE 8, h
    str     q16, [x6]
    str     q17, [x6, #64]
    str     q18, [x6, #128]
    str     q19, [x6, #192]
    str     q20, [x6, #256]
    str     q21, [x6, #320]
    str     q22, [x6, #384]
    str     q23, [x6, #448]
    add     x6, x6, #512
    subs    x16, x16, #1
    b.ne    2b
    b       6f
4:  movi    v0.2d, #0
    add     x6, x4, x5, lsl #1
    mov     x16, x3
5:  str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    5b
6:  add     x5, x5, #8
    cmp     x5, #32
    b.ne    1b
    ret

// 5. BF16: 8x8 raw 16-bit transpose + BF16->FP32->FP16
.p2align 4
pack_tile_bf16:
    ADDR    x7, zero_block
    mov     x5, #0
1:  cmp     x5, x2
    b.hs    4f
    SETUP_8ROWS
    PREFETCH_NEXT 632, 760, 888, 1016
    add     x6, x4, x5, lsl #1
    lsr     x16, x3, #3
2:  ldr     q0, [x8],  #16
    ldr     q1, [x9],  #16
    ldr     q2, [x10], #16
    ldr     q3, [x11], #16
    ldr     q4, [x12], #16
    ldr     q5, [x13], #16
    ldr     q6, [x14], #16
    ldr     q7, [x15], #16
    TRANSPOSE 8, h
    .irp r, v16, v17, v18, v19, v20, v21, v22, v23
    shll    v24.4s, \r\().4h, #16
    shll2   v25.4s, \r\().8h, #16
    fcvtn   v24.4h, v24.4s
    fcvtn2  v24.8h, v25.4s
    str     q24, [x6], #64
    .endr
    subs    x16, x16, #1
    b.ne    2b
    b       6f
4:  movi    v0.2d, #0
    add     x6, x4, x5, lsl #1
    mov     x16, x3
5:  str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    5b
6:  add     x5, x5, #8
    cmp     x5, #32
    b.ne    1b
    ret

// IQ2_S, IQ3_XXS and IQ3_S: the signed grid entry times (2s + 1) is at most
// 62 * 31, exactly representable in half, including the division by 4 or 8.
// Multiplying by d last rounds just once, as in the FP32 packer below.
.macro IQ_HALF codes, scale, shift
    smull   v0.8h, \codes\().8b, \scale\().8b
    smull2  v1.8h, \codes\().16b, \scale\().16b
.if \shift
    scvtf   v0.8h, v0.8h, #\shift
    scvtf   v1.8h, v1.8h, #\shift
.else
    scvtf   v0.8h, v0.8h
    scvtf   v1.8h, v1.8h
.endif
    fmul    v0.8h, v0.8h, v4.h[0]
    fmul    v1.8h, v1.8h, v4.h[0]
    stp     q0, q1, [x7], #32
.endm
.macro IQ2_PAIR dst, at
    ubfx    x9, x13, #\at, #10
    ubfx    x16, x13, #(\at + 16), #10
    ldr     d\dst, [x15, x9, lsl #3]
    ldr     d24, [x15, x16, lsl #3]
    zip1    v\dst\().2d, v\dst\().2d, v24.2d
.endm
.macro IQ_TILE kind, shift, ahead
.ifc \kind, IQ2
    IQ_SIGN_CONST
    adrp    x15, _iq2_s_grid@GOTPAGE
    ldr     x15, [x15, _iq2_s_grid@GOTPAGEOFF]
    movz    w9, #0xfe00
    movk    w9, #0xfafc, lsl #16
    fmov    s31, w9                         // 0, -2, -4, -6
.endif
    mov     x5, #0
1:  mov     x7, x6                          // AT_DQ: 8 rows of 256 halves
    mov     w8, #8
2:  prfm    pldl1keep, [x0, #\ahead]
.ifc \kind, IQ2
    ldr     h4, [x0]
    add     x10, x0, #2
    ldur    q8, [x0, #34]
    ldur    q9, [x0, #50]
    ldur    d15, [x0, #66]
    ldur    d10, [x0, #74]
    ushr    v11.8b, v10.8b, #4
    zip1    v10.16b, v10.16b, v11.16b
    movi    v11.16b, #15
    and     v10.16b, v10.16b, v11.16b
    movi    v11.16b, #1
    sli     v11.16b, v10.16b, #1
    mov     v10.16b, v11.16b
.else
    IQ3_HEAD \kind, 1
.endif
    mov     w11, #8
3:  dup     v5.16b, v10.b[0]
.ifc \kind, IQ2
    dup     v6.16b, v10.b[1]
    ext     v10.16b, v10.16b, v10.16b, #2
    ldr     s24, [x10], #4
    dup     v25.8b, v15.b[0]
    ext     v15.8b, v15.8b, v15.8b, #1
    ushl    v25.8b, v25.8b, v31.8b
    zip1    v24.8b, v24.8b, v25.8b
    fmov    x13, d24
    IQ2_PAIR 2, 0
    IQ2_PAIR 3, 32
    IQ_SIGNS 2, 3
    IQ_HALF v2, v5, \shift
    IQ_HALF v3, v6, \shift
.else
    ext     v10.8b, v10.8b, v10.8b, #1
    IQ3_32  \kind, 2, 3
    IQ_HALF v2, v5, \shift
    IQ_HALF v3, v5, \shift
.endif
    subs    w11, w11, #1
    b.ne    3b
    add     x0, x0, x1
    subs    w8, w8, #1
    b.ne    2b
    mov     x7, x6
    add     x8, x4, x5
    mov     w11, #32
4:  .irp    i, 0, 1, 2, 3, 4, 5, 6, 7
    ldr     q\i, [x7, #(\i * 512)]
    .endr
    TRANSPOSE 8, h
    .irp    i, 16, 17, 18, 19, 20, 21, 22, 23
    str     q\i, [x8, #((\i - 16) * 64)]
    .endr
    add     x7, x7, #16
    add     x8, x8, #512
    subs    w11, w11, #1
    b.ne    4b
    add     x5, x5, #16
    cmp     x5, #64
    b.ne    1b
    LOAD_D8_D15
    ret
.endm
.p2align 4
pack_tile_iq:
    cmp     x2, #32                         // leave partial tiles to the zero-padding path
    b.lo    pack_tile_any
    cmp     x3, #256
    b.ne    pack_tile_any
    SAVE_D8_D15
    cmp     x5, #TYPE_IQ3_S
    b.eq    5f
    cmp     x5, #TYPE_IQ2_S
    b.eq    6f
    IQ3_CONST XXS
    IQ_TILE XXS, 2, 192
5:  IQ3_CONST S
    IQ_TILE S, 0, 216
6:  IQ_TILE IQ2, 3, 160

// 6. Universal zero-copy packer for remaining GGML types (Q3_K, Q2_K,
//    Q5_0, Q5_1, IQ4_NL, IQ4_XS, MXFP4, TQ1_0, TQ2_0).
//    x0=W, x1=rb, x2=rem_rows, x3=kc, x4=dst, x5=type, x6=tmp_f32 ([8][256] floats)
.p2align 4
pack_tile_any:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0                         // W
    mov     x20, x1                         // rb
    mov     x21, x2                         // rem_rows
    mov     x22, x3                         // kc
    mov     x23, x4                         // dst
    mov     x24, x5                         // type
    mov     x25, x6                         // tmp_f32
    mov     x26, #0                         // r_base = 0, 8, 16, 24
1:  cmp     x26, x21
    b.hs    5f
    // Dequantize up to 8 rows into tmp_f32[0..7][0..kc-1] (stride 1024 bytes per row)
    mov     x27, #0                         // i = 0..7
2:  add     x28, x26, x27
    add     x3, x25, x27, lsl #10           // dst row in tmp_f32
    cmp     x28, x21
    b.hs    3f
    mov     x0, x24                         // type
    madd    x1, x28, x20, x19               // W + (r_base + i) * rb
    mov     x2, x22                         // kc
    bl      _bare_dequant_row
    b       35f
3:  mov     x0, x3
    lsl     x1, x22, #2
    bl      _bzero
35: add     x27, x27, #1
    cmp     x27, #8
    b.ne    2b
    // Convert 8 rows x kc FP32 -> FP16 + 8x8 transpose -> dst
    add     x6, x23, x26, lsl #1            // out = dst + r_base * 2
    mov     x8, x25
    lsr     x16, x22, #3                    // kc / 8
4:  mov     x9, x8
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
    ldp     q24, q25, [x9]
    fcvtn   v\idx\().4h, v24.4s
    fcvtn2  v\idx\().8h, v25.4s
    add     x9, x9, #1024
    .endr
    TRANSPOSE 8, h
    str     q16, [x6]
    str     q17, [x6, #64]
    str     q18, [x6, #128]
    str     q19, [x6, #192]
    str     q20, [x6, #256]
    str     q21, [x6, #320]
    str     q22, [x6, #384]
    str     q23, [x6, #448]
    add     x8, x8, #32
    add     x6, x6, #512
    subs    x16, x16, #1
    b.ne    4b
    b       7f
5:  movi    v0.2d, #0
    add     x6, x23, x26, lsl #1
    mov     x16, x22
6:  str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    6b
7:  add     x26, x26, #8
    cmp     x26, #32
    b.ne    1b
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret

// 2b. R4 (4-row interleaved Q8_0 in .bare packed files): bit-identical FP16 tiles to pack_tile_q8_0!
//     x0 = W + r0*rb + kb*(4*cbytes), x1 = rb (bytes per single Q8_0 row), x2 = rem_rows (mult of 4), x3 = kc (mult of 64), x4 = dst
#define TYPE_R4_INTERNAL 64
.p2align 4
pack_tile_r4:
    mov     x5, #0                          // r_base = 0, 8, 16, 24
1:  cmp     x5, x2
    b.hs    4f
    madd    x8, x5, x1, x0                  // rows r_base + 0..3
    add     x9, x8, x1, lsl #2              // rows r_base + 4..7
    add     x6, x4, x5, lsl #1              // dst + r_base * 2
    lsr     x16, x3, #6                     // pairs of 32-col blocks (kc / 64)
2:  // Block 0 (offset +0 scales, +16 codes) and Block 1 (offset +8 scales, +144 codes)
    mov     x10, #0
3:  add     x11, x8, x10, lsl #3
    add     x12, x9, x10, lsl #3
    ldr     d28, [x11]
    ldr     d24, [x12]
    ins     v28.d[1], v24.d[0]              // 8 fp16 scales [d0..d7]
    add     x11, x8, #16
    add     x11, x11, x10, lsl #7
    add     x12, x9, #16
    add     x12, x12, x10, lsl #7
    // Cols 0..15
    ldp     q16, q17, [x11]
    ldp     q18, q19, [x11, #32]
    zip1    v0.2d, v16.2d, v18.2d
    zip2    v1.2d, v16.2d, v18.2d
    zip1    v2.2d, v17.2d, v19.2d
    zip2    v3.2d, v17.2d, v19.2d
    ldp     q16, q17, [x12]
    ldp     q18, q19, [x12, #32]
    zip1    v4.2d, v16.2d, v18.2d
    zip2    v5.2d, v16.2d, v18.2d
    zip1    v6.2d, v17.2d, v19.2d
    zip2    v7.2d, v17.2d, v19.2d
    TRANSPOSE 16, b
    EMIT_16COLS_S8 x6
    // Cols 16..31
    ldp     q16, q17, [x11, #64]
    ldp     q18, q19, [x11, #96]
    zip1    v0.2d, v16.2d, v18.2d
    zip2    v1.2d, v16.2d, v18.2d
    zip1    v2.2d, v17.2d, v19.2d
    zip2    v3.2d, v17.2d, v19.2d
    ldp     q16, q17, [x12, #64]
    ldp     q18, q19, [x12, #96]
    zip1    v4.2d, v16.2d, v18.2d
    zip2    v5.2d, v16.2d, v18.2d
    zip1    v6.2d, v17.2d, v19.2d
    zip2    v7.2d, v17.2d, v19.2d
    TRANSPOSE 16, b
    EMIT_16COLS_S8 x6
    add     x10, x10, #1
    cmp     x10, #2
    b.ne    3b
    add     x8, x8, #272
    add     x9, x9, #272
    subs    x16, x16, #1
    b.ne    2b
    b       6f
4:  movi    v0.2d, #0
    add     x6, x4, x5, lsl #1
    mov     x16, x3
5:  str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    5b
6:  add     x5, x5, #8
    cmp     x5, #32
    b.ne    1b
    ret

// 6a. Shared 8-row Q4_K/Q5_K scale+min unpacker into transposed FP16 [8 sub-blocks][8 rows]:
//     [sp+0..127] = d_eff (8 sb x 8 rows fp16), [sp+128..255] = -m_eff (8 sb x 8 rows fp16)
//     [sp+256..319] = 8 super-block pointers (pre-filled by caller). Clobbers x8-x17, v0-v7, v16-v29.
.p2align 4
unpack_8rows_q45k_scales:
    movz    w12, #0x3f3f
    movk    w12, #0x3f3f, lsl #16
    movz    w13, #0x0f0f
    movk    w13, #0x0f0f, lsl #16
    movz    w14, #0x3030
    movk    w14, #0x3030, lsl #16
    add     x8, sp, #256
    mov     x9, #0                          // row i = 0..7
1:  ldr     x10, [x8, x9, lsl #3]           // super-block ptr
    ldr     s4, [x10]                       // h4[0] = d, h4[1] = dmin
    ldp     w11, w15, [x10, #4]             // sc0..3, m0..3
    ldr     w16, [x10, #12]                 // low/high nibbles of sc4..7 & m4..7
    and     w17, w11, w12                   // sc0..3
    and     w10, w16, w13
    lsr     w11, w11, #2
    and     w11, w11, w14
    orr     w10, w10, w11                   // sc4..7
    bfi     x17, x10, #32, #32
    fmov    d28, x17
    ushll   v28.8h, v28.8b, #0
    ucvtf   v28.8h, v28.8h
    fmul    v28.8h, v28.8h, v4.h[0]         // d * sc[0..7] in fp16
    and     w17, w15, w12                   // m0..3
    lsr     w10, w16, #4
    and     w10, w10, w13
    lsr     w15, w15, #2
    and     w15, w15, w14
    orr     w10, w10, w15                   // m4..7
    bfi     x17, x10, #32, #32
    fmov    d29, x17
    ushll   v29.8h, v29.8b, #0
    ucvtf   v29.8h, v29.8h
    fmul    v29.8h, v29.8h, v4.h[1]
    fneg    v29.8h, v29.8h                  // -dmin * m[0..7] in fp16
    add     x10, sp, x9, lsl #4
    str     q28, [x10]
    str     q29, [x10, #128]
    add     x9, x9, #1
    cmp     x9, #8
    b.ne    1b
    // Transpose 8x8 fp16 scales -> [sp+0..127]
    ldp     q0, q1, [sp]
    ldp     q2, q3, [sp, #32]
    ldp     q4, q5, [sp, #64]
    ldp     q6, q7, [sp, #96]
    TRANSPOSE 8, h
    stp     q16, q17, [sp]
    stp     q18, q19, [sp, #32]
    stp     q20, q21, [sp, #64]
    stp     q22, q23, [sp, #96]
    // Transpose 8x8 fp16 neg_mins -> [sp+128..255]
    ldp     q0, q1, [sp, #128]
    ldp     q2, q3, [sp, #160]
    ldp     q4, q5, [sp, #192]
    ldp     q6, q7, [sp, #224]
    TRANSPOSE 8, h
    stp     q16, q17, [sp, #128]
    stp     q18, q19, [sp, #160]
    stp     q20, q21, [sp, #192]
    stp     q22, q23, [sp, #224]
    ret

// 6b. Q4_K fused NEON->FP16 tile packer: {f16 d, f16 dmin, u8 scales[12], u8 qs[128]} = 144 B / 256 cols
//     x0=W, x1=rb, x2=rem_rows (1..32), x3=kc (256), x4=dst ([256][32] fp16)
.macro K_PROLOGUE frame                     // x19 = W, x20 = rb, x21 = rem_rows, x22 = kc, x23 = dst, x24 = zero_block, x25 = r_base
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    sub     sp, sp, #\frame
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    ADDR    x24, zero_block
    mov     x25, #0
.endm
.macro K_EPILOGUE frame
    add     sp, sp, #\frame
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x29, x30, [sp], #80
    ret
.endm
// Super-block pointers of rows x25 to x25 + 7 -> [sp + 256..319]
.macro K_POINTERS
    add     x12, sp, #256
    mov     x9, #0
22: add     x10, x25, x9
    madd    x11, x10, x20, x19
    cmp     x10, x21
    csel    x11, x11, x24, lo
    str     x11, [x12, x9, lsl #3]
    add     x9, x9, #1
    cmp     x9, #8
    b.ne    22b
.endm
.macro K_ROWS skip                          // x8..x15 = these pointers + skip
    ldp     x8,  x9,  [sp, #256]
    ldp     x10, x11, [sp, #272]
    ldp     x12, x13, [sp, #288]
    ldp     x14, x15, [sp, #304]
.if \skip
    .irp    r, x8, x9, x10, x11, x12, x13, x14, x15
    add     \r, \r, #\skip
    .endr
.endif
.endm
.macro LOAD_8ROWS
    ldr     q0, [x8],  #16
    ldr     q1, [x9],  #16
    ldr     q2, [x10], #16
    ldr     q3, [x11], #16
    ldr     q4, [x12], #16
    ldr     q5, [x13], #16
    ldr     q6, [x14], #16
    ldr     q7, [x15], #16
.endm
.p2align 4
pack_tile_q4_k:
    K_PROLOGUE 320
1:  cmp     x25, x21
    b.hs    8f
    K_POINTERS
    bl      unpack_8rows_q45k_scales
    K_ROWS  16
    PREFETCH_NEXT 248, 264
    NIBBLE_MASKS
    add     x6, x23, x25, lsl #1            // out = dst + r_base * 2
    mov     x7, sp                          // scales and offsets of 2 sub-blocks
    mov     x5, #4                          // pairs of sub-blocks (each pair = 64 cols = 4096 B in dst)
3:  ldp     q28, q30, [x7]
    ldp     q29, q31, [x7, #128]
    add     x7, x7, #32
    mov     x16, #2                         // cols 0..15 & 32..47, then 16..31 & 48..63
4:  LOAD_8ROWS
    TRANSPOSE 8, h
    EACH_8  Q4_K_COLS
    add     x6, x6, #1024
    subs    x16, x16, #1
    b.ne    4b
    add     x6, x6, #2048
    subs    x5, x5, #1
    b.ne    3b
    b       9f
8:  movi    v0.2d, #0
    add     x6, x23, x25, lsl #1
    mov     x16, x22
81: str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    81b
9:  add     x25, x25, #8
    cmp     x25, #32
    b.ne    1b
    K_EPILOGUE 320

// 6c. Q5_K fused NEON->FP16 tile packer: {f16 d, f16 dmin, u8 scales[12], u8 qh[32], u8 qs[128]} = 176 B / 256 cols
//     Byte i of qh holds the fifth bits of columns i, i + 32, ..., i + 224: transposed once, it serves the 4 pairs of sub-blocks.
.p2align 4
pack_tile_q5_k:
    K_PROLOGUE 576
1:  cmp     x25, x21
    b.hs    8f
    K_POINTERS
    bl      unpack_8rows_q45k_scales
    K_ROWS  16
    PREFETCH_NEXT 280, 328
    add     x17, sp, #320
    mov     x16, #2
2:  LOAD_8ROWS
    TRANSPOSE 8, h
    stp     q16, q17, [x17], #32
    stp     q18, q19, [x17], #32
    stp     q20, q21, [x17], #32
    stp     q22, q23, [x17], #32
    subs    x16, x16, #1
    b.ne    2b
    movi    v24.8h, #0x1f
    movi    v25.8h, #0x1f, lsl #8
    movi    v26.2d, #0                      // -2 p
    add     x6, x23, x25, lsl #1
    mov     x7, sp
    mov     x5, #4                          // pairs of sub-blocks
3:  ldp     q28, q30, [x7]
    ldp     q29, q31, [x7, #128]
    add     x7, x7, #32
    add     x17, sp, #320
    mov     x16, #2
4:  LOAD_8ROWS
    TRANSPOSE 8, h
    EACH_8  Q5_K_COLS
    add     x17, x17, #128
    add     x6, x6, #1024
    subs    x16, x16, #1
    b.ne    4b
    movi    v0.16b, #2
    sub     v26.16b, v26.16b, v0.16b
    add     x6, x6, #2048
    subs    x5, x5, #1
    b.ne    3b
    b       9f
8:  movi    v0.2d, #0
    add     x6, x23, x25, lsl #1
    mov     x16, x22
81: str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    81b
9:  add     x25, x25, #8
    cmp     x25, #32
    b.ne    1b
    K_EPILOGUE 576

// 6d. Q6_K fused NEON->FP16 tile packer: {u8 ql[128], u8 qh[64], i8 scales[16], f16 d} = 210 B / 256 cols
.p2align 4
pack_tile_q6_k:
    K_PROLOGUE 320
    movi    v27.16b, #63
    movi    v29.16b, #32
1:  cmp     x25, x21
    b.hs    8f
    // Store 8 super-block ptrs + unpack 16 int8 scales * f16 d -> [sp+0..127] (sb 0..7) & [sp+128..255] (sb 8..15)
    mov     x9, #0
2:  add     x10, x25, x9
    madd    x11, x10, x20, x19
    cmp     x10, x21
    csel    x11, x11, x24, lo
    add     x12, sp, #256
    str     x11, [x12, x9, lsl #3]
    ldr     h4, [x11, #208]                 // d (fp16)
    ldr     q5, [x11, #192]                 // 16 int8 scales
    sxtl    v6.8h, v5.8b
    sxtl2   v7.8h, v5.16b
    scvtf   v6.8h, v6.8h
    scvtf   v7.8h, v7.8h
    fmul    v6.8h, v6.8h, v4.h[0]           // sb 0..7
    fmul    v7.8h, v7.8h, v4.h[0]           // sb 8..15
    add     x12, sp, x9, lsl #4
    str     q6, [x12]
    str     q7, [x12, #128]
    add     x9, x9, #1
    cmp     x9, #8
    b.ne    2b
    // Transpose 8x8 fp16 scales for sb 0..7 and sb 8..15
    ldp     q0, q1, [sp]
    ldp     q2, q3, [sp, #32]
    ldp     q4, q5, [sp, #64]
    ldp     q6, q7, [sp, #96]
    TRANSPOSE 8, h
    stp     q16, q17, [sp]
    stp     q18, q19, [sp, #32]
    stp     q20, q21, [sp, #64]
    stp     q22, q23, [sp, #96]
    ldp     q0, q1, [sp, #128]
    ldp     q2, q3, [sp, #160]
    ldp     q4, q5, [sp, #192]
    ldp     q6, q7, [sp, #224]
    TRANSPOSE 8, h
    stp     q16, q17, [sp, #128]
    stp     q18, q19, [sp, #160]
    stp     q20, q21, [sp, #192]
    stp     q22, q23, [sp, #224]

    add     x26, x23, x25, lsl #1           // out cursor (advances 16*64 = 1024 B per sub-block!)
    K_ROWS  0
    PREFETCH_NEXT 328, 408
    mov     x5, #0                          // half = 0, 1 (128 cols each)
3:  lsl     x7, x5, #7
    add     x7, sp, x7                      // scale base = sp + half * 128
// Bits qhshr and qhshr + 1 of a byte of qh go above the low (qlhi = 0, qhshr = 0 or 2) or the high nibble (1, 4 or 6) of ql
.macro Q6K_ROW vr, rptr, qloff, qhoff, qlhi, qhshr
.if \qlhi
    ldr     q24, [\rptr, #(\qloff)]
    ldr     q\vr, [\rptr, #(\qhoff)]
.if \qhshr == 6
    ushr    v\vr\().16b, v\vr\().16b, #2
.endif
    sri     v\vr\().16b, v24.16b, #4
.else
    ldr     q\vr, [\rptr, #(\qloff)]
    ldr     q25, [\rptr, #(\qhoff)]
.if \qhshr
    ushr    v25.16b, v25.16b, #\qhshr
.endif
    sli     v\vr\().16b, v25.16b, #4
.endif
    and     v\vr\().16b, v\vr\().16b, v27.16b
    sub     v\vr\().16b, v\vr\().16b, v29.16b
.endm
.macro Q6K_SB qloff, qhoff, qlhi, qhshr, sbidx
    Q6K_ROW 0, x8,  \qloff, \qhoff, \qlhi, \qhshr
    Q6K_ROW 1, x9,  \qloff, \qhoff, \qlhi, \qhshr
    Q6K_ROW 2, x10, \qloff, \qhoff, \qlhi, \qhshr
    Q6K_ROW 3, x11, \qloff, \qhoff, \qlhi, \qhshr
    Q6K_ROW 4, x12, \qloff, \qhoff, \qlhi, \qhshr
    Q6K_ROW 5, x13, \qloff, \qhoff, \qlhi, \qhshr
    Q6K_ROW 6, x14, \qloff, \qhoff, \qlhi, \qhshr
    Q6K_ROW 7, x15, \qloff, \qhoff, \qlhi, \qhshr
    TRANSPOSE 16, b
    ldr     q28, [x7, #(\sbidx * 16)]
    EMIT_16COLS_S8 x26
.endm
    // Half 0 uses ql+0..63, qh+128..159; Half 1 uses ql+64..127, qh+160..191!
    cbnz    x5, 35f
    Q6K_SB   0, 128, 0, 0, 0
    Q6K_SB  16, 144, 0, 0, 1
    Q6K_SB  32, 128, 0, 2, 2
    Q6K_SB  48, 144, 0, 2, 3
    Q6K_SB   0, 128, 1, 4, 4
    Q6K_SB  16, 144, 1, 4, 5
    Q6K_SB  32, 128, 1, 6, 6
    Q6K_SB  48, 144, 1, 6, 7
    b       36f
35: Q6K_SB  64, 160, 0, 0, 0
    Q6K_SB  80, 176, 0, 0, 1
    Q6K_SB  96, 160, 0, 2, 2
    Q6K_SB 112, 176, 0, 2, 3
    Q6K_SB  64, 160, 1, 4, 4
    Q6K_SB  80, 176, 1, 4, 5
    Q6K_SB  96, 160, 1, 6, 6
    Q6K_SB 112, 176, 1, 6, 7
36: add     x5, x5, #1
    cmp     x5, #2
    b.ne    3b
    b       9f
8:  movi    v0.2d, #0
    add     x6, x23, x25, lsl #1
    mov     x16, x22
81: str     q0, [x6], #64
    subs    x16, x16, #1
    b.ne    81b
9:  add     x25, x25, #8
    cmp     x25, #32
    b.ne    1b
    K_EPILOGUE 320

// 6e. B4 (.bare v2 32x32 symmetric 4-bit SoA tile, 576B/block): 100% sequential load + 4-insn uzp transpose!
//     x0 = tile ptr at chunk kb (nb consecutive B4_BLOCKs), x2 = rem_rows (1..32), x3 = kc (mult of 32), x4 = dst ([kc][32] fp16)
.p2align 4
pack_tile_b4:
    ADDR    x16, q4_0_high
    ldr     q27, [x16]
    movi    v26.16b, #15
    lsr     x16, x3, #5                     // nb = kc / 32
1:  prfm    pldl1keep, [x0, #576]
    prfm    pldl1keep, [x0, #704]
    prfm    pldl1keep, [x0, #832]
    prfm    pldl1keep, [x0, #960]
    prfm    pldl1keep, [x0, #1088]
    mov     x5, #0                          // r_byte = 0, 16, 32, 48 (8 rows = 16B fp16 each)
2:  lsr     x9, x5, #1                      // r_base = 0, 8, 16, 24
    cmp     x9, x2
    b.hs    3f
    ldr     q28, [x0, x5]                   // 8 fp16 scales for rows r_base..r_base+7
    add     x6, x4, x5                      // dst + r_base * 2
    add     x8, x0, #64
    add     x8, x8, x5, lsl #1              // x0 + 64 + r_base * 4 (group 0)
    .irp    g, 0, 1, 2, 3
    ldp     q0, q1, [x8, #(\g * 128)]
    uzp1    v2.16b, v0.16b, v1.16b
    uzp2    v3.16b, v0.16b, v1.16b
    uzp1    v16.16b, v2.16b, v3.16b
    uzp2    v17.16b, v2.16b, v3.16b
    EMIT_4COLS_Q4_0 v16, (\g * 256)
    EMIT_4COLS_Q4_0 v17, (\g * 256 + 128)
    .endr
    b       4f
3:  movi    v0.2d, #0
    add     x6, x4, x5
    mov     x17, #32
31: str     q0, [x6], #64
    subs    x17, x17, #1
    b.ne    31b
4:  add     x5, x5, #16
    cmp     x5, #64
    b.ne    2b
    add     x0, x0, #B4_BLOCK
    add     x4, x4, #2048
    subs    x16, x16, #1
    b.ne    1b
    ret

// 6f. B8 (.bare v2 32x32 8-bit SoA tile, 1088B/block): 100% sequential load + 4-insn uzp transpose!
.p2align 4
pack_tile_b8:
    lsr     x16, x3, #5                     // nb = kc / 32
1:  prfm    pldl1keep, [x0, #1088]
    prfm    pldl1keep, [x0, #1216]
    prfm    pldl1keep, [x0, #1344]
    prfm    pldl1keep, [x0, #1472]
    mov     x5, #0
2:  lsr     x9, x5, #1
    cmp     x9, x2
    b.hs    3f
    ldr     q28, [x0, x5]                   // 8 fp16 scales
    add     x6, x4, x5
    add     x8, x0, #64
    add     x8, x8, x5, lsl #1
    .irp    g, 0, 1, 2, 3, 4, 5, 6, 7
    ldp     q0, q1, [x8, #(\g * 128)]
    uzp1    v2.16b, v0.16b, v1.16b
    uzp2    v3.16b, v0.16b, v1.16b
    uzp1    v16.16b, v2.16b, v3.16b
    uzp2    v17.16b, v2.16b, v3.16b
    EMIT_2COLS_S8 v16, x6
    EMIT_2COLS_S8 v17, x6
    .endr
    b       4f
3:  movi    v0.2d, #0
    add     x6, x4, x5
    mov     x17, #32
31: str     q0, [x6], #64
    subs    x17, x17, #1
    b.ne    31b
4:  add     x5, x5, #16
    cmp     x5, #64
    b.ne    2b
    add     x0, x0, #B8_BLOCK
    add     x4, x4, #2048
    subs    x16, x16, #1
    b.ne    1b
    ret

// 6g. BP4 (.bare v2 3-plane split-bitplane tile): zero-transpose column-major FP16 unpacker (generated by bkc.py!)
//     x0 = tile_base (SM_CBYTES == 0), x1 = rb (= nb_total * 18), x2 = rem_rows, x3 = kc, x4 = dst, x27 = kb (KC=256 -> 8 blocks)
.p2align 4
pack_tile_bp4:
    mov     x9, #18
    udiv    x1, x1, x9                      // nb_total = rb / 18
    mov     x5, x4                          // dst
    lsr     x4, x3, #5                      // kc_blk = kc / 32
    mov     x3, x2                          // rem_rows
    lsl     x2, x27, #3                     // kb_blk = kb * 8
    b       _k_bp4_unpack_f16

// 6h. Universal .bare 32-row tile FP16 unpacker (B4A, B16, B2, B3, B4I, B4M, B5, B6, VQ2, VQ3)
//     x0 = tile_ptr, x2 = rem_rows, x3 = kc, x4 = dst, x5 = type
.p2align 4
pack_tile_bare_any:
    mov     x1, x0                          // tile
    mov     x0, x5                          // type
    b       _k_bare_unpack_f16

// Dispatch weight tile packer by ggml_type:
//   x0=W, x1=rb, x2=rem_rows, x3=kc, x4=dst, x5=type, x6=tmp_f32
.p2align 4
pack_tile_dispatch:
    cmp     x5, #TYPE_BP4
    b.eq    pack_tile_bp4
    cmp     x5, #TYPE_B4
    b.eq    pack_tile_b4
    cmp     x5, #TYPE_B8
    b.eq    pack_tile_b8
    // All other .bare 32-row tiles (B4A, B2..B6, B16, VQ2, VQ3; exclude MXFP4=39)
    cmp     x5, #TYPE_B4
    b.lo    10f
    cmp     x5, #TYPE_MXFP4
    b.eq    10f
    cmp     x5, #TYPE_B12
    b.ls    pack_tile_bare_any
10: cmp     x5, #TYPE_Q4_0
    b.eq    pack_tile_q4_0
    cmp     x5, #TYPE_Q8_0
    b.eq    pack_tile_q8_0
    cmp     x5, #TYPE_R4_INTERNAL
    b.eq    pack_tile_r4
    cmp     x5, #TYPE_Q4_K
    b.eq    pack_tile_q4_k
    cmp     x5, #TYPE_Q5_K
    b.eq    pack_tile_q5_k
    cmp     x5, #TYPE_Q6_K
    b.eq    pack_tile_q6_k
    cmp     x5, #TYPE_IQ2_S
    b.eq    pack_tile_iq
    cmp     x5, #TYPE_IQ3_XXS
    b.eq    pack_tile_iq
    cmp     x5, #TYPE_IQ3_S
    b.eq    pack_tile_iq
    cmp     x5, #TYPE_Q4_1
    b.eq    pack_tile_q4_1
    cmp     x5, #TYPE_F16
    b.eq    pack_tile_f16
    cmp     x5, #TYPE_BF16
    b.eq    pack_tile_bf16
    b       pack_tile_any

// ---------------------------------------------------------------- core AMX microkernels (AMX already ON)

// amx_fma16_64x32: 64 rows x 32 tokens over kc columns, left as fp16 in stz_buf
//   x0 = W0 ([kc][32] fp16, 256B aligned)
//   x1 = W1 ([kc][32] fp16, 256B aligned)
//   x2 = X_panel ([kc][32] fp16, 256B aligned)
//   x3 = kc (multiple of 4, >= 4)
//   x6 = n_tok_panel (1..32)
//   x7 = stz_buf (4096B, 256B aligned)
// Leaves x4-x8 alone: they are the arguments of accumulate_64.
.p2align 4
amx_fma16_64x32:
    // z0: x0..x3 (0..192), y0..y3 (0..192), z_row = 0 -> rows 0..31
    // z1: x4..x7 (256..448), y0..y3 (0..192), z_row = 1 -> rows 32..63
    mov     x9, #0
    mov     x13, #(1 << 20)
    add     x13, x13, #(256 << 10)
    mov     x17, #(64 << 10)
    add     x17, x17, #64
    add     x10, x9,  x17
    add     x11, x10, x17
    add     x12, x11, x17
    add     x14, x13, x17
    add     x15, x14, x17
    add     x16, x15, x17

    mov     x17, #FOUR_REGS
    orr     x0, x0, x17
    orr     x2, x2, x17
    orr     x1, x1, x17
    mov     x17, #(4 << 56)
    orr     x1, x1, x17

    LDX     0
    LDX     1
    LDY     2
    orr     x17, x9, #FIRST
    FMA16   17
    orr     x17, x13, #FIRST
    FMA16   17
    b       2f
1:  LDX     0
    LDX     1
    LDY     2
    FMA16   9
    FMA16   13
2:  FMA16   10
    FMA16   14
    FMA16   11
    FMA16   15
    FMA16   12
    FMA16   16
    add     x0, x0, #256
    add     x1, x1, #256
    add     x2, x2, #256
    subs    x3, x3, #4
    b.ne    1b

    // STZ TWO_REGS: Z[2*t + 0..1] -> contiguous 64 fp16 per token into stz_buf
    mov     x17, #TWO_REGS
    orr     x10, x7, x17
    mov     x17, #(2 << 56)
    add     x17, x17, #128
    mov     x11, x6
3:  STZ     10
    add     x10, x10, x17
    subs    x11, x11, #1
    b.ne    3b
    ret

// accumulate_64: what amx_fma16_64x32 left in stz_buf, times the scales of the tokens, to the fp32 sums
//   x4 = C_acc ([n_tok_panel][64] fp32, contiguous stride 256 bytes!)
//   x5 = scales ([32] fp32 for this chunk & panel)
//   x6 = n_tok_panel (1..32)
//   x7 = stz_buf
//   w8 = first_chunk (1 = write, 0 = accumulate)
.p2align 4
accumulate_64:
    mov     x10, x7
    mov     x11, x6
    cbnz    w8, 5f                          // first_chunk: overwrite C_acc (no load!)

    // Accumulate: C_acc[t][0..63] += fp32(stz_buf[t][0..63]) * scales[t]
4:  ld1r    {v24.4s}, [x5], #4
    ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    add     x10, x10, #128
    ldp     q16, q17, [x4]
    ldp     q18, q19, [x4, #32]
    ldp     q20, q21, [x4, #64]
    ldp     q22, q23, [x4, #96]
    fcvtl   v25.4s, v0.4h
    fcvtl2  v26.4s, v0.8h
    fcvtl   v27.4s, v1.4h
    fcvtl2  v28.4s, v1.8h
    fmla    v16.4s, v25.4s, v24.4s
    fmla    v17.4s, v26.4s, v24.4s
    fmla    v18.4s, v27.4s, v24.4s
    fmla    v19.4s, v28.4s, v24.4s
    fcvtl   v25.4s, v2.4h
    fcvtl2  v26.4s, v2.8h
    fcvtl   v27.4s, v3.4h
    fcvtl2  v28.4s, v3.8h
    fmla    v20.4s, v25.4s, v24.4s
    fmla    v21.4s, v26.4s, v24.4s
    fmla    v22.4s, v27.4s, v24.4s
    fmla    v23.4s, v28.4s, v24.4s
    stp     q16, q17, [x4]
    stp     q18, q19, [x4, #32]
    stp     q20, q21, [x4, #64]
    stp     q22, q23, [x4, #96]
    ldp     q16, q17, [x4, #128]
    ldp     q18, q19, [x4, #160]
    ldp     q20, q21, [x4, #192]
    ldp     q22, q23, [x4, #224]
    fcvtl   v25.4s, v4.4h
    fcvtl2  v26.4s, v4.8h
    fcvtl   v27.4s, v5.4h
    fcvtl2  v28.4s, v5.8h
    fmla    v16.4s, v25.4s, v24.4s
    fmla    v17.4s, v26.4s, v24.4s
    fmla    v18.4s, v27.4s, v24.4s
    fmla    v19.4s, v28.4s, v24.4s
    fcvtl   v25.4s, v6.4h
    fcvtl2  v26.4s, v6.8h
    fcvtl   v27.4s, v7.4h
    fcvtl2  v28.4s, v7.8h
    fmla    v20.4s, v25.4s, v24.4s
    fmla    v21.4s, v26.4s, v24.4s
    fmla    v22.4s, v27.4s, v24.4s
    fmla    v23.4s, v28.4s, v24.4s
    stp     q16, q17, [x4, #128]
    stp     q18, q19, [x4, #160]
    stp     q20, q21, [x4, #192]
    stp     q22, q23, [x4, #224]
    add     x4, x4, #256
    subs    x11, x11, #1
    b.ne    4b
    ret

    // First chunk: C_acc[t][0..63] = fp32(stz_buf[t][0..63]) * scales[t]
5:  ld1r    {v24.4s}, [x5], #4
    ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    add     x10, x10, #128
    fcvtl   v16.4s, v0.4h
    fcvtl2  v17.4s, v0.8h
    fcvtl   v18.4s, v1.4h
    fcvtl2  v19.4s, v1.8h
    fcvtl   v20.4s, v2.4h
    fcvtl2  v21.4s, v2.8h
    fcvtl   v22.4s, v3.4h
    fcvtl2  v23.4s, v3.8h
    .irp r, v16, v17, v18, v19, v20, v21, v22, v23
    fmul    \r\().4s, \r\().4s, v24.4s
    .endr
    stp     q16, q17, [x4]
    stp     q18, q19, [x4, #32]
    stp     q20, q21, [x4, #64]
    stp     q22, q23, [x4, #96]
    fcvtl   v16.4s, v4.4h
    fcvtl2  v17.4s, v4.8h
    fcvtl   v18.4s, v5.4h
    fcvtl2  v19.4s, v5.8h
    fcvtl   v20.4s, v6.4h
    fcvtl2  v21.4s, v6.8h
    fcvtl   v22.4s, v7.4h
    fcvtl2  v23.4s, v7.8h
    .irp r, v16, v17, v18, v19, v20, v21, v22, v23
    fmul    \r\().4s, \r\().4s, v24.4s
    .endr
    stp     q16, q17, [x4, #128]
    stp     q18, q19, [x4, #160]
    stp     q20, q21, [x4, #192]
    stp     q22, q23, [x4, #224]
    add     x4, x4, #256
    subs    x11, x11, #1
    b.ne    5b
    ret

// Copy C_acc[n_tok][64] (stride 256B) -> dst[n_tok][rem_rows] (stride dst_stride_bytes)
// x0 = C_acc, x1 = dst, x2 = dst_stride_bytes, x3 = n_tok, x4 = rem_rows (1..64)
.p2align 4
store_cacc_64:
    cmp     x4, #64
    b.ne    2f
1:  ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    stp     q0, q1, [x1]
    stp     q2, q3, [x1, #32]
    stp     q4, q5, [x1, #64]
    stp     q6, q7, [x1, #96]
    ldp     q0, q1, [x0, #128]
    ldp     q2, q3, [x0, #160]
    ldp     q4, q5, [x0, #192]
    ldp     q6, q7, [x0, #224]
    stp     q0, q1, [x1, #128]
    stp     q2, q3, [x1, #160]
    stp     q4, q5, [x1, #192]
    stp     q6, q7, [x1, #224]
    add     x0, x0, #256
    add     x1, x1, x2
    subs    x3, x3, #1
    b.ne    1b
    ret
2:  // Partial rem_rows < 64
    mov     x5, x0
    mov     x6, x1
    mov     x7, x4
3:  cmp     x7, #4
    b.lo    4f
    ldr     q0, [x5], #16
    str     q0, [x6], #16
    sub     x7, x7, #4
    b       3b
4:  cbz     x7, 5f
    ldr     w9, [x5], #4
    str     w9, [x6], #4
    subs    x7, x7, #1
    b.ne    4b
5:  add     x0, x0, #256
    add     x1, x1, x2
    subs    x3, x3, #1
    b.ne    2b
    ret

// ---------------------------------------------------------------- FMA32 helpers (exact IEEE FP32)

// Pack `rem_rows` (1..32) x `kc` FP32 rows (stride rb bytes) -> `[kc_pad][32]` FP32 column-major (256B aligned)
// x0 = src, x1 = rb_bytes, x2 = rem_rows (1..32), x3 = kc (>= 1), x4 = dst ([kc_pad][32] fp32, stride 128B/col)
// Zero-pads rows >= rem_rows and cols kc..((kc+3)&~3)-1.
.p2align 4
pack_f32_32:
    ADDR    x7, zero_block
    add     x15, x3, #3
    and     x15, x15, #~3                   // kc_pad (multiple of 4)
    mov     x5, #0                          // r_base = 0, 4, 8, ..., 28
1:  cmp     x5, x2
    b.hs    5f
    SETUP_4ROWS
    add     x6, x4, x5, lsl #2              // out = dst + r_base * 4
    lsr     x12, x3, #2                     // full groups of 4 cols
    cbz     x12, 3f
2:  ldr     q0, [x8], #16
    ldr     q1, [x9], #16
    ldr     q2, [x10], #16
    ldr     q3, [x11], #16
    trn1    v16.4s, v0.4s, v1.4s
    trn2    v17.4s, v0.4s, v1.4s
    trn1    v18.4s, v2.4s, v3.4s
    trn2    v19.4s, v2.4s, v3.4s
    zip1    v20.2d, v16.2d, v18.2d
    zip1    v21.2d, v17.2d, v19.2d
    zip2    v22.2d, v16.2d, v18.2d
    zip2    v23.2d, v17.2d, v19.2d
    str     q20, [x6]
    str     q21, [x6, #128]
    str     q22, [x6, #256]
    str     q23, [x6, #384]
    add     x6, x6, #512
    subs    x12, x12, #1
    b.ne    2b
3:  and     x13, x3, #3                     // tail cols (0..3)
    cbz     x13, 7f
    mov     x14, #4
31: cbz     x13, 32f
    ld1     {v20.s}[0], [x8], #4
    ld1     {v20.s}[1], [x9], #4
    ld1     {v20.s}[2], [x10], #4
    ld1     {v20.s}[3], [x11], #4
    str     q20, [x6], #128
    sub     x13, x13, #1
    b       33f
32: movi    v20.2d, #0
    str     q20, [x6], #128
33: subs    x14, x14, #1
    b.ne    31b
    b       7f
5:  movi    v0.2d, #0
    add     x6, x4, x5, lsl #2
    mov     x12, x15
6:  str     q0, [x6], #128
    subs    x12, x12, #1
    b.ne    6b
7:  add     x5, x5, #4
    cmp     x5, #32
    b.ne    1b
    ret

// Pack `rem_rows` (1..16) x `kc` FP32 rows -> `[kc_pad][16]` FP32 column-major (stride 64B/col)
// x0 = src, x1 = rb_bytes, x2 = rem_rows (1..16), x3 = kc (>= 1), x4 = dst
.p2align 4
pack_f32_16:
    ADDR    x7, zero_block
    add     x15, x3, #3
    and     x15, x15, #~3
    mov     x5, #0
1:  cmp     x5, x2
    b.hs    5f
    SETUP_4ROWS
    add     x6, x4, x5, lsl #2
    lsr     x12, x3, #2
    cbz     x12, 3f
2:  ldr     q0, [x8], #16
    ldr     q1, [x9], #16
    ldr     q2, [x10], #16
    ldr     q3, [x11], #16
    trn1    v16.4s, v0.4s, v1.4s
    trn2    v17.4s, v0.4s, v1.4s
    trn1    v18.4s, v2.4s, v3.4s
    trn2    v19.4s, v2.4s, v3.4s
    zip1    v20.2d, v16.2d, v18.2d
    zip1    v21.2d, v17.2d, v19.2d
    zip2    v22.2d, v16.2d, v18.2d
    zip2    v23.2d, v17.2d, v19.2d
    str     q20, [x6]
    str     q21, [x6, #64]
    str     q22, [x6, #128]
    str     q23, [x6, #192]
    add     x6, x6, #256
    subs    x12, x12, #1
    b.ne    2b
3:  and     x13, x3, #3
    cbz     x13, 7f
    mov     x14, #4
31: cbz     x13, 32f
    ld1     {v20.s}[0], [x8], #4
    ld1     {v20.s}[1], [x9], #4
    ld1     {v20.s}[2], [x10], #4
    ld1     {v20.s}[3], [x11], #4
    str     q20, [x6], #64
    sub     x13, x13, #1
    b       33f
32: movi    v20.2d, #0
    str     q20, [x6], #64
33: subs    x14, x14, #1
    b.ne    31b
    b       7f
5:  movi    v0.2d, #0
    add     x6, x4, x5, lsl #2
    mov     x12, x15
6:  str     q0, [x6], #64
    subs    x12, x12, #1
    b.ne    6b
7:  add     x5, x5, #4
    cmp     x5, #16
    b.ne    1b
    ret

// amx_fma32_32x32_chunk (AMX already ON):
//   x0 = W_f32 ([kc][32] fp32, 256B aligned)
//   x1 = X_f32 ([kc][32] fp32, 256B aligned)
//   x2 = kc (multiple of 4, >= 4)
//   x3 = C_acc ([32][32] fp32, stride 128 bytes)
//   x4 = n_tok (1..32)
//   x5 = stz_buf (4096B, 256B aligned)
//   w6 = first_chunk (1 = write, 0 = add)
.p2align 4
amx_fma32_32x32_chunk:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    mov     x7, #0                          // (x0, y0, z0)
    mov     x8, #(64 << 10)
    orr     x8, x8, #(1 << 20)              // (x1, y0, z1)
    mov     x9, #64
    orr     x9, x9, #(2 << 20)              // (x0, y1, z2)
    mov     x10, #(64 << 10)
    add     x10, x10, #64
    orr     x10, x10, #(3 << 20)            // (x1, y1, z3)

    mov     x17, #(128 << 10)
    add     x17, x17, #128                  // +2 X regs, +2 Y regs
    add     x11, x7,  x17                   // K+1
    add     x12, x8,  x17
    add     x13, x9,  x17
    add     x14, x10, x17
    add     x19, x11, x17                   // K+2
    add     x20, x12, x17
    add     x21, x13, x17
    add     x22, x14, x17
    add     x23, x19, x17                   // K+3 z0, z1
    add     x24, x20, x17

    mov     x15, #FOUR_REGS
    orr     x0, x0, x15
    orr     x1, x1, x15
    mov     x16, #(4 << 56)
    add     x15, x0, x16
    add     x15, x15, #256
    add     x16, x1, x16
    add     x16, x16, #256

    LDX     0
    LDY     1
    orr     x17, x7,  #FIRST
    FMA32   17
    orr     x17, x8,  #FIRST
    FMA32   17
    orr     x17, x9,  #FIRST
    FMA32   17
    orr     x17, x10, #FIRST
    FMA32   17
    mov     x17, #(128 << 10)
    add     x17, x17, #128
    b       2f
1:  LDX     0
    LDY     1
    FMA32   7
    FMA32   8
    FMA32   9
    FMA32   10
2:  FMA32   11
    FMA32   12
    FMA32   13
    FMA32   14
    LDX     15
    LDY     16
    FMA32   19
    FMA32   20
    FMA32   21
    FMA32   22
    FMA32   23
    FMA32   24
    add     x23, x21, x17                   // K+3 z2, z3
    add     x24, x22, x17
    FMA32   23
    FMA32   24
    add     x23, x19, x17                   // restore K+3 z0, z1
    add     x24, x20, x17
    add     x0, x0, #512
    add     x1, x1, #512
    add     x15, x15, #512
    add     x16, x16, #512
    subs    x2, x2, #4
    b.ne    1b

    // STZ TWO_REGS -> stz_buf (Z[4u+0..1] = tok u, Z[4u+2..3] = tok u+16)
    mov     x17, #TWO_REGS
    orr     x10, x5, x17
    mov     x17, #(2 << 56)
    add     x11, x10, x17
    add     x11, x11, #2048
    mov     x12, #(4 << 56)
    add     x12, x12, #128
    mov     x13, #16
3:  STZ     10
    STZ     11
    add     x10, x10, x12
    add     x11, x11, x12
    subs    x13, x13, #1
    b.ne    3b

    mov     x10, x5
    mov     x11, x4
    cbnz    w6, 5f
4:  ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    add     x10, x10, #128
    ldp     q16, q17, [x3]
    ldp     q18, q19, [x3, #32]
    ldp     q20, q21, [x3, #64]
    ldp     q22, q23, [x3, #96]
    fadd    v16.4s, v16.4s, v0.4s
    fadd    v17.4s, v17.4s, v1.4s
    fadd    v18.4s, v18.4s, v2.4s
    fadd    v19.4s, v19.4s, v3.4s
    fadd    v20.4s, v20.4s, v4.4s
    fadd    v21.4s, v21.4s, v5.4s
    fadd    v22.4s, v22.4s, v6.4s
    fadd    v23.4s, v23.4s, v7.4s
    stp     q16, q17, [x3]
    stp     q18, q19, [x3, #32]
    stp     q20, q21, [x3, #64]
    stp     q22, q23, [x3, #96]
    add     x3, x3, #128
    subs    x11, x11, #1
    b.ne    4b
    b       6f
5:  ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    add     x10, x10, #128
    stp     q0, q1, [x3]
    stp     q2, q3, [x3, #32]
    stp     q4, q5, [x3, #64]
    stp     q6, q7, [x3, #96]
    add     x3, x3, #128
    subs    x11, x11, #1
    b.ne    5b
6:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret

// amx_fma32_64x16_chunk (AMX already ON): 64 rows x 16 tokens in 4 FMA32/K-step (2x faster for M <= 16!)
//   x0 = W0 ([kc][32] fp32, rows 0..31)
//   x1 = W1 ([kc][32] fp32, rows 32..63)
//   x2 = X_f32 ([kc][16] fp32, 16 tokens!)
//   x3 = kc (multiple of 4, >= 4)
//   x4 = C_acc ([16][64] fp32, stride 256 bytes!)
//   x5 = n_tok (1..16)
//   x6 = stz_buf (4096B, 256B aligned)
//   w7 = first_chunk (1 = write, 0 = add)
.p2align 4
amx_fma32_64x16_chunk:
    // Each K-step: W0 has 2 regs (x0,x1 = rows 0..31), W1 has 2 regs (x4,x5 = rows 32..63), X has 1 reg (y0..y3)
    // Better: load 4 regs from W0 (k, k+1 -> x0..x3), 4 regs from W1 (k, k+1 -> x4..x7), 4 regs from X (k..k+3 -> y0..y3)!
    // For k+0: (x0,y0,z0), (x1,y0,z1), (x4,y0,z2), (x5,y0,z3)
    // For k+1: (x2,y1,z0), (x3,y1,z1), (x6,y1,z2), (x7,y1,z3)
    // Then reload W0(k+2,k+3 -> x0..x3) and W1(k+2,k+3 -> x4..x7), use y2, y3!
    mov     x8,  #0                         // (x0, y0, z0)
    mov     x9,  #(64 << 10)
    orr     x9,  x9,  #(1 << 20)            // (x1, y0, z1)
    mov     x10, #(256 << 10)
    orr     x10, x10, #(2 << 20)            // (x4, y0, z2)
    mov     x11, #(320 << 10)
    orr     x11, x11, #(3 << 20)            // (x5, y0, z3)

    mov     x17, #(128 << 10)
    add     x17, x17, #64                   // +2 X regs, +1 Y reg
    add     x12, x8,  x17                   // (x2, y1, z0)
    add     x13, x9,  x17                   // (x3, y1, z1)
    add     x14, x10, x17                   // (x6, y1, z2)
    add     x15, x11, x17                   // (x7, y1, z3)

    mov     x17, #FOUR_REGS
    orr     x0, x0, x17                     // W0 -> x0..x3
    orr     x2, x2, x17                     // X  -> y0..y3
    orr     x1, x1, x17
    mov     x17, #(4 << 56)
    orr     x1, x1, x17                     // W1 -> x4..x7

    LDY     2
    LDX     0
    LDX     1
    orr     x16, x8,  #FIRST
    FMA32   16
    orr     x16, x9,  #FIRST
    FMA32   16
    orr     x16, x10, #FIRST
    FMA32   16
    orr     x16, x11, #FIRST
    FMA32   16
    b       2f
1:  LDY     2
    LDX     0
    LDX     1
    FMA32   8
    FMA32   9
    FMA32   10
    FMA32   11
2:  FMA32   12
    FMA32   13
    FMA32   14
    FMA32   15
    add     x0, x0, #256
    add     x1, x1, #256
    LDX     0
    LDX     1
    // k+2 uses y2 (+128), k+3 uses y3 (+128)
    add     x16, x8,  #128
    FMA32   16
    add     x16, x9,  #128
    FMA32   16
    add     x16, x10, #128
    FMA32   16
    add     x16, x11, #128
    FMA32   16
    add     x16, x12, #128
    FMA32   16
    add     x16, x13, #128
    FMA32   16
    add     x16, x14, #128
    FMA32   16
    add     x16, x15, #128
    FMA32   16
    add     x0, x0, #256
    add     x1, x1, #256
    add     x2, x2, #256
    subs    x3, x3, #4
    b.ne    1b

    // STZ TWO_REGS: Z[4t+0..1] = rows 0..31, Z[4t+2..3] = rows 32..63 -> contiguous 64 floats per token!
    mov     x17, #TWO_REGS
    orr     x10, x6, x17
    mov     x17, #(2 << 56)
    add     x17, x17, #128
    lsl     x11, x5, #1                     // 2 STZ TWO_REGS per token
3:  STZ     10
    add     x10, x10, x17
    subs    x11, x11, #1
    b.ne    3b

    mov     x10, x6
    mov     x11, x5
    cbnz    w7, 5f
4:  ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    ldp     q16, q17, [x4]
    ldp     q18, q19, [x4, #32]
    ldp     q20, q21, [x4, #64]
    ldp     q22, q23, [x4, #96]
    fadd    v16.4s, v16.4s, v0.4s
    fadd    v17.4s, v17.4s, v1.4s
    fadd    v18.4s, v18.4s, v2.4s
    fadd    v19.4s, v19.4s, v3.4s
    fadd    v20.4s, v20.4s, v4.4s
    fadd    v21.4s, v21.4s, v5.4s
    fadd    v22.4s, v22.4s, v6.4s
    fadd    v23.4s, v23.4s, v7.4s
    stp     q16, q17, [x4]
    stp     q18, q19, [x4, #32]
    stp     q20, q21, [x4, #64]
    stp     q22, q23, [x4, #96]
    ldp     q0, q1, [x10, #128]
    ldp     q2, q3, [x10, #160]
    ldp     q4, q5, [x10, #192]
    ldp     q6, q7, [x10, #224]
    ldp     q16, q17, [x4, #128]
    ldp     q18, q19, [x4, #160]
    ldp     q20, q21, [x4, #192]
    ldp     q22, q23, [x4, #224]
    fadd    v16.4s, v16.4s, v0.4s
    fadd    v17.4s, v17.4s, v1.4s
    fadd    v18.4s, v18.4s, v2.4s
    fadd    v19.4s, v19.4s, v3.4s
    fadd    v20.4s, v20.4s, v4.4s
    fadd    v21.4s, v21.4s, v5.4s
    fadd    v22.4s, v22.4s, v6.4s
    fadd    v23.4s, v23.4s, v7.4s
    stp     q16, q17, [x4, #128]
    stp     q18, q19, [x4, #160]
    stp     q20, q21, [x4, #192]
    stp     q22, q23, [x4, #224]
    add     x10, x10, #256
    add     x4, x4, #256
    subs    x11, x11, #1
    b.ne    4b
    ret
5:  ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    stp     q0, q1, [x4]
    stp     q2, q3, [x4, #32]
    stp     q4, q5, [x4, #64]
    stp     q6, q7, [x4, #96]
    ldp     q0, q1, [x10, #128]
    ldp     q2, q3, [x10, #160]
    ldp     q4, q5, [x10, #192]
    ldp     q6, q7, [x10, #224]
    stp     q0, q1, [x4, #128]
    stp     q2, q3, [x4, #160]
    stp     q4, q5, [x4, #192]
    stp     q6, q7, [x4, #224]
    add     x10, x10, #256
    add     x4, x4, #256
    subs    x11, x11, #1
    b.ne    5b
    ret

// ---------------------------------------------------------------- engine stage: _stage_matmul_amx
// Stage: dst = W * X for ANY of the 20 GGML quantizations and ANY row count >= 1 (zero-copy!).
// Same ABI as _stage_matmul_any:
//   x0 = W, x1 = cols, x2 = rows, x3 = dst, x4 = dst_stride (floats), x5 = n_tok, x6 = ggml_type
//   x19 = engine, x22 = stage counter, x24 = caller thread scratch
// Stack frame (128 bytes):
#define SM_W        0
#define SM_COLS     8
#define SM_ROWS     16
#define SM_DST      24
#define SM_STRIDE   32                      // dst_stride_bytes
#define SM_N        40                      // n_tok
#define SM_TYPE     48                      // ggml_type
#define SM_RB       56                      // row_bytes
#define SM_CBYTES   64                      // bytes per KC=256 columns of W
#define SM_TBUF     72                      // thread's AF_THREAD_SZ buffer
#define SM_CTX      80                      // engine's amx_fp_ctx
#define SM_NPANELS  88                      // (n_tok + 31) >> 5
#define SM_XACT     96                      // M_XACT (for TYPE_F32 exact path)
#define SM_XSTRIDE  104                     // x_stride_bytes (for TYPE_F32 exact path)
#define SM_SME      112                     // 0 = AMX (M2/M3), 1 = ARMv9 SME (M4/M5)
#define SM_SIZE     128

.p2align 4
.globl _stage_matmul_amx
_stage_matmul_amx:
    PROLOGUE
    sub     sp, sp, #SM_SIZE
    IS_HELPER
    b.hs    99f
    stp     x0, x1, [sp, #SM_W]             // W, cols
    stp     x2, x3, [sp, #SM_ROWS]          // rows, dst
    lsl     x4, x4, #2
    stp     x4, x5, [sp, #SM_STRIDE]        // dst_stride_bytes, n_tok
    str     x6, [sp, #SM_TYPE]
    add     x9, x5, #31
    lsr     x9, x9, #5
    str     x9, [sp, #SM_NPANELS]

    // Thread's private AMX buffer = ctx->tiles + tid * AF_THREAD_SZ
    ldp     x9, x10, [x19, #E_SCRATCH]
    ldr     x11, [sp, #(SM_SIZE + 56)]      // caller's x24 scratch
    sub     x11, x11, x9
    udiv    x11, x11, x10                   // tid
    ldr     x12, [x19, #E_AMX_FP]
    str     x12, [sp, #SM_CTX]
    ldr     x9, [x12, #AF_BACKEND]
    str     x9, [sp, #SM_SME]
    ldr     x9, [x12, #AF_TILES]
    MOV_THREAD_SZ x10
    madd    x9, x11, x10, x9
    str     x9, [sp, #SM_TBUF]

    // Compute row_bytes and bytes per KC=256 columns
    mov     x0, x6
    ldr     x1, [sp, #SM_COLS]
    bl      _bare_type_row_bytes
    str     x0, [sp, #SM_RB]
    ldr     x0, [sp, #SM_TYPE]
    mov     x1, #KC
    bl      _bare_type_row_bytes
    str     x0, [sp, #SM_CBYTES]

    // For ALL 32-row .bare tiles (B4, B8, B4A, B2..B6, B16, VQ2, VQ3), kb advances by 32 * cbytes; for BP4, CBYTES = 0.
    ldr     x9, [sp, #SM_TYPE]
    cmp     x9, #TYPE_BP4
    b.ne    001f
    str     xzr, [sp, #SM_CBYTES]
    b       0f
001:cmp     x9, #TYPE_B4
    b.lo    00f
    cmp     x9, #TYPE_MXFP4
    b.eq    00f
    cmp     x9, #TYPE_B12
    b.hi    00f
    lsl     x0, x0, #5                      // 32 * cbytes per KC=256 chunk of any 32-row .bare tile
    str     x0, [sp, #SM_CBYTES]
    b       0f
00: cmp     x9, #TYPE_Q8_0
    b.ne    0f
    ldr     x10, [x19, #E_LAYERS_R4]
    ldr     x11, [x19, #E_LAYERS]
    cmp     x10, x11
    ccmp    x10, #0, #4, eq
    b.eq    0f
    mov     x9, #TYPE_R4_INTERNAL
    str     x9, [sp, #SM_TYPE]
    lsl     x0, x0, #2                      // 4 * cbytes per 4-row R4 group
    str     x0, [sp, #SM_CBYTES]
0:  ldr     x9, [sp, #SM_SME]
    cbnz    x9, 05f
    AMX_ON
05: // Route TYPE_F32 to exact IEEE-754 FMA32 path if M_XACT is available
    ldr     x9, [sp, #SM_TYPE]
    cmp     x9, #TYPE_F32
    b.ne    fp16_loop
    ldr     x9, [x19, #E_ARCH]
    cbz     x9, fp16_loop
    ldr     x9, [x9, #424]                  // M_XACT
    cbz     x9, fp16_loop
    ldr     x10, [x19, #E_WIDTH]
    lsl     x10, x10, #2
    stp     x9, x10, [sp, #SM_XACT]
    b       f32_loop

    // ==== FMA16 64x32 chunked FP32-accumulating path (all 17 quantized/fp16/bf16 types) ====
fp16_loop:
1:  NEXT_JOB x25
    lsl     x25, x25, #6                    // r0 = job * 64
    ldr     x9, [sp, #SM_ROWS]
    cmp     x25, x9
    b.hs    98f
    sub     x26, x9, x25
    mov     x10, #64
    cmp     x26, x10
    csel    x26, x26, x10, lo               // rem_rows = min(64, rows - r0)

    ldr     x9, [sp, #SM_W]                 // the first columns of these rows; the packers ask for the others, a chunk ahead
    ldr     x10, [sp, #SM_RB]
    madd    x9, x25, x10, x9
    mov     x11, x26
15: prfm    pldl1keep, [x9]
    prfm    pldl1keep, [x9, #128]
    add     x9, x9, x10
    subs    x11, x11, #1
    b.ne    15b

    mov     x27, #0                         // kb = 0, 1, ... (k0 = kb * 256)
2:  lsl     x28, x27, #8                    // k0
    ldr     x9, [sp, #SM_COLS]
    cmp     x28, x9
    b.hs    5f
    sub     x20, x9, x28
    mov     x10, #KC
    cmp     x20, x10
    csel    x20, x20, x10, lo               // kc = min(256, cols - k0)

    // Pack W0 (rows r0 .. r0 + min(32, rem_rows) - 1)
    ldr     x0, [sp, #SM_W]
    ldr     x1, [sp, #SM_RB]
    ldr     x9, [sp, #SM_CBYTES]
    madd    x0, x25, x1, x0
    madd    x0, x27, x9, x0                 // W + r0*rb + kb*cbytes
    mov     x10, #32
    cmp     x26, x10
    csel    x2, x26, x10, lo                // min(32, rem_rows)
    mov     x3, x20                         // kc
    ldr     x21, [sp, #SM_TBUF]
    add     x4, x21, #AT_W0
    ldr     x5, [sp, #SM_TYPE]
    add     x6, x21, #AT_DQ
    bl      pack_tile_dispatch

    // Pack W1 if rem_rows > 32
    cmp     x26, #32
    b.ls    3f
    ldr     x0, [sp, #SM_W]
    ldr     x1, [sp, #SM_RB]
    ldr     x9, [sp, #SM_CBYTES]
    add     x10, x25, #32
    madd    x0, x10, x1, x0
    madd    x0, x27, x9, x0
    sub     x2, x26, #32                    // rem_rows - 32
    mov     x3, x20
    add     x4, x21, #AT_W1
    ldr     x5, [sp, #SM_TYPE]
    add     x6, x21, #AT_DQ
    bl      pack_tile_dispatch

3:  // Multiply (W0, W1) against every 32-token panel p = 0 .. n_panels - 1. The sums of a panel are added up once the next
    // product is on its way: the AMX unit always has work, and this core does not wait for results it asked for just now.
    // In SME mode, hoist smstart/smstop outside the entire panel loop (saves d8..d15 in unused AT_STZ scratch)!
    ldr     x9, [sp, #SM_SME]
    cbz     x9, 39f
    add     x10, x21, #AT_STZ
    stp     d8, d9, [x10, #0]
    stp     d10, d11, [x10, #16]
    stp     d12, d13, [x10, #32]
    stp     d14, d15, [x10, #48]
    .inst   0xd503477f                      // smstart (hoisted across all panels)
39: mov     x23, #0                         // panel p
4:  ldr     x9, [sp, #SM_NPANELS]
    cmp     x23, x9
    b.hs    45f
    add     x0, x21, #AT_W0
    add     x1, x21, #AT_W1
    cmp     x26, #32
    csel    x1, x0, x1, ls                  // if rem_rows <= 32, reuse W0 as W1
    ldr     x9, [sp, #SM_CTX]
    ldr     x2, [x9, #AF_PANELS]
    add     x2, x2, x27, lsl #16            // + kb * 65536
    add     x2, x2, x23, lsl #14            // + p * 16384
    mov     x3, x20                         // kc
    mov     x9, x23
    bl      panel_sums
    ldr     x9, [sp, #SM_SME]
    cbnz    x9, 41f
    bl      amx_fma16_64x32
    cbz     x23, 43f
    sub     x9, x23, #1
    bl      panel_sums
    bl      accumulate_64
    b       43f
41: // ARMv9 SME 2-way FP16->FP32 path: W0 -> cols 0..31, W1 -> cols 32..63 (already in Streaming SVE!)
    mov     x1, x2                          // X_panel
    mov     x2, x3                          // kc
    mov     x3, x4                          // C_acc (cols 0..31)
    mov     x4, x6                          // n_tok_panel
    // x5 is already scales!
    mov     x6, #256                        // c_stride_bytes (64 floats)
    mov     w7, w8                          // first_chunk
    bl      _sme_fmopa_f16_32x32_inner
    cmp     x26, #32
    b.ls    43f
    add     x0, x21, #AT_W1
    ldr     x9, [sp, #SM_CTX]
    ldr     x1, [x9, #AF_PANELS]
    add     x1, x1, x27, lsl #16
    add     x1, x1, x23, lsl #14
    mov     x2, x20                         // kc
    add     x3, x21, #AT_CACC
    add     x3, x3, x23, lsl #13
    add     x3, x3, #128                    // cols 32..63
    ldr     x4, [sp, #SM_N]
    sub     x4, x4, x23, lsl #5
    mov     x10, #32
    cmp     x4, x10
    csel    x4, x4, x10, lo
    ldr     x5, [x9, #AF_SCALES]
    add     x5, x5, x27, lsl #9
    add     x5, x5, x23, lsl #7
    mov     x6, #256
    cmp     x27, #0
    cset    w7, eq
    bl      _sme_fmopa_f16_32x32_inner
43: add     x23, x23, #1
    b       4b
45: ldr     x9, [sp, #SM_SME]
    cbnz    x9, 455f
    sub     x9, x23, #1                     // the last panel
    bl      panel_sums
    bl      accumulate_64
    b       46f
455:.inst   0xd503467f                      // smstop (once per kb!)
    add     x10, x21, #AT_STZ
    ldp     d8, d9, [x10, #0]
    ldp     d10, d11, [x10, #16]
    ldp     d12, d13, [x10, #32]
    ldp     d14, d15, [x10, #48]
46: add     x27, x27, #1
    b       2b

5:  // Store C_acc[n_tok][rem_rows] -> dst
    ldr     x21, [sp, #SM_TBUF]
    add     x0, x21, #AT_CACC
    ldr     x1, [sp, #SM_DST]
    add     x1, x1, x25, lsl #2             // dst + r0 * 4
    ldr     x2, [sp, #SM_STRIDE]
    ldr     x3, [sp, #SM_N]
    mov     x4, x26                         // rem_rows
    bl      store_cacc_64
    b       1b

    // ==== Exact IEEE-754 FMA32 path for TYPE_F32 weights (reads exact FP32 M_XACT) ====
    // Uses 64x16 (128-col chunks) when n <= 16, or 32x32 (128-col chunks) when n > 16
f32_loop:
    ldr     x9, [sp, #SM_SME]
    cbnz    x9, f32_32x32_loop
    ldr     x9, [sp, #SM_N]
    cmp     x9, #16
    b.hi    f32_32x32_loop
    // 64 rows x <=16 tokens, kc_f32 = 128 cols (W0=16KB, W1=16KB, X=8KB -> use kc=64 so X=4KB fits AT_X32!)
50: NEXT_JOB x25
    lsl     x25, x25, #6                    // r0 = job * 64
    ldr     x9, [sp, #SM_ROWS]
    cmp     x25, x9
    b.hs    98f
    sub     x26, x9, x25
    mov     x10, #64
    cmp     x26, x10
    csel    x26, x26, x10, lo               // rem_rows
    ldr     x21, [sp, #SM_TBUF]
    mov     x27, #0                         // k0 = 0, 64, 128, ...
51: ldr     x9, [sp, #SM_COLS]
    cmp     x27, x9
    b.hs    54f
    sub     x20, x9, x27
    mov     x10, #64
    cmp     x20, x10
    csel    x20, x20, x10, lo               // kc = min(64, cols - k0)
    // Pack X (n tokens x kc -> AT_X32 [kc_pad][16])
    ldp     x0, x1, [sp, #SM_XACT]
    add     x0, x0, x27, lsl #2
    ldr     x2, [sp, #SM_N]
    mov     x3, x20
    add     x4, x21, #AT_X32
    bl      pack_f32_16
    // Pack W0 (rows r0..r0+31)
    ldr     x0, [sp, #SM_W]
    ldr     x1, [sp, #SM_RB]
    madd    x0, x25, x1, x0
    add     x0, x0, x27, lsl #2
    mov     x10, #32
    cmp     x26, x10
    csel    x2, x26, x10, lo
    mov     x3, x20
    add     x4, x21, #AT_W0
    bl      pack_f32_32
    cmp     x26, #32
    b.ls    52f
    ldr     x0, [sp, #SM_W]
    ldr     x1, [sp, #SM_RB]
    add     x10, x25, #32
    madd    x0, x10, x1, x0
    add     x0, x0, x27, lsl #2
    sub     x2, x26, #32
    mov     x3, x20
    add     x4, x21, #AT_W1
    bl      pack_f32_32
52: add     x0, x21, #AT_W0
    add     x1, x21, #AT_W1
    cmp     x26, #32
    csel    x1, x0, x1, ls
    add     x2, x21, #AT_X32
    add     x3, x20, #3
    and     x3, x3, #~3                     // kc_pad
    add     x4, x21, #AT_CACC
    ldr     x5, [sp, #SM_N]
    add     x6, x21, #AT_STZ
    cmp     x27, #0
    cset    w7, eq
    bl      amx_fma32_64x16_chunk
    add     x27, x27, x20
    b       51b
54: add     x0, x21, #AT_CACC
    ldr     x1, [sp, #SM_DST]
    add     x1, x1, x25, lsl #2
    ldr     x2, [sp, #SM_STRIDE]
    ldr     x3, [sp, #SM_N]
    mov     x4, x26
    bl      store_cacc_64
    b       50b

f32_32x32_loop:
    // 32 rows x all n tokens in 32-token panels, kc = 32 (W0=4KB, X=4KB -> fits AT_X32!)
    // Actually AT_W0 is 16KB and AT_W1 is 16KB -> we can use kc = 128 (W=16KB, X=16KB in AT_W1!)
60: NEXT_JOB x25
    lsl     x25, x25, #5                    // r0 = job * 32
    ldr     x9, [sp, #SM_ROWS]
    cmp     x25, x9
    b.hs    98f
    sub     x26, x9, x25
    mov     x10, #32
    cmp     x26, x10
    csel    x26, x26, x10, lo               // rem_rows (1..32)
    ldr     x21, [sp, #SM_TBUF]
    mov     x27, #0                         // k0 = 0, 128, ...
61: ldr     x9, [sp, #SM_COLS]
    cmp     x27, x9
    b.hs    64f
    sub     x20, x9, x27
    mov     x10, #128
    cmp     x20, x10
    csel    x20, x20, x10, lo               // kc = min(128, cols - k0)
    // Pack W (rem_rows x kc -> AT_W0 [kc_pad][32])
    ldr     x0, [sp, #SM_W]
    ldr     x1, [sp, #SM_RB]
    madd    x0, x25, x1, x0
    add     x0, x0, x27, lsl #2
    mov     x2, x26
    mov     x3, x20
    add     x4, x21, #AT_W0
    bl      pack_f32_32
    // Loop over 32-token panels p = 0 .. n_panels - 1
    mov     x23, #0
62: ldr     x9, [sp, #SM_NPANELS]
    cmp     x23, x9
    b.hs    63f
    ldp     x0, x1, [sp, #SM_XACT]
    lsl     x9, x23, #5                     // tok0 = p * 32
    madd    x0, x9, x1, x0
    add     x0, x0, x27, lsl #2
    ldr     x2, [sp, #SM_N]
    sub     x2, x2, x9
    mov     x10, #32
    cmp     x2, x10
    csel    x2, x2, x10, lo                 // n_tok_panel
    mov     x28, x2
    mov     x3, x20
    add     x4, x21, #AT_W1                 // X panel in AT_W1 (16KB)
    bl      pack_f32_32
    add     x0, x21, #AT_W0
    add     x1, x21, #AT_W1
    add     x2, x20, #3
    and     x2, x2, #~3
    add     x3, x21, #AT_CACC
    add     x3, x3, x23, lsl #12            // + p * 32 * 128 = p * 4096
    mov     x4, x28
    add     x5, x21, #AT_STZ
    cmp     x27, #0
    cset    w6, eq
    ldr     x9, [sp, #SM_SME]
    cbnz    x9, 621f
    bl      amx_fma32_32x32_chunk
    b       622f
621:bl      _sme_fmopa_32x32_chunk
622:add     x23, x23, #1
    b       62b
63: add     x27, x27, x20
    b       61b
64: // Store C_acc[n_tok][rem_rows] (stride 128B in C_acc) -> dst
    add     x0, x21, #AT_CACC
    ldr     x1, [sp, #SM_DST]
    add     x1, x1, x25, lsl #2
    ldr     x2, [sp, #SM_STRIDE]
    ldr     x3, [sp, #SM_N]
    cmp     x26, #32
    b.ne    66f
65: ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    stp     q0, q1, [x1]
    stp     q2, q3, [x1, #32]
    stp     q4, q5, [x1, #64]
    stp     q6, q7, [x1, #96]
    add     x0, x0, #128
    add     x1, x1, x2
    subs    x3, x3, #1
    b.ne    65b
    b       60b
66: mov     x5, x0
    mov     x6, x1
    mov     x7, x26
67: cmp     x7, #4
    b.lo    68f
    ldr     q0, [x5], #16
    str     q0, [x6], #16
    sub     x7, x7, #4
    b       67b
68: cbz     x7, 69f
    ldr     w9, [x5], #4
    str     w9, [x6], #4
    subs    x7, x7, #1
    b.ne    68b
69: add     x0, x0, #128
    add     x1, x1, x2
    subs    x3, x3, #1
    b.ne    66b
    b       60b

98: ldr     x9, [sp, #SM_SME]
    cbnz    x9, 99f
    AMX_OFF
99: add     sp, sp, #SM_SIZE
    ldp     x19, x20, [sp, #16]
    ldr     x21, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    END_STAGE
    ret

// Local to _stage_matmul_amx, whose frame and registers it reads: the arguments x4 to x8 of accumulate_64 for panel x9 of
// chunk x27. Panels take turns with two buffers. Changes x10 too, keeps the rest.
.p2align 4
panel_sums:
    add     x4, x21, #AT_CACC
    add     x4, x4, x9, lsl #13             // + p * 32 * 256 = p * 8192
    ldr     x5, [sp, #SM_CTX]
    ldr     x5, [x5, #AF_SCALES]
    add     x5, x5, x27, lsl #9             // + kb * 512
    add     x5, x5, x9, lsl #7              // + p * 32 * 4 = p * 128
    ldr     x6, [sp, #SM_N]
    sub     x6, x6, x9, lsl #5              // n - p * 32
    mov     x10, #32
    cmp     x6, x10
    csel    x6, x6, x10, lo                 // n_tok_panel = min(32, n - p*32)
    add     x7, x21, #AT_STZ
    ubfiz   x10, x9, #12, #1
    add     x7, x7, x10                     // AT_X32 for odd panels
    cmp     x27, #0
    cset    w8, eq                          // first_chunk
    ret

// ---------------------------------------------------------------- standalone Accelerate-equivalent APIs

// Request struct for bare_amx_sgemm (on stack, 96 bytes)
#define SG_M        0                       // strip M (1..128)
#define SG_N        8
#define SG_K        16
#define SG_A        24                      // A + m_base * lda_bytes
#define SG_LDA      32                      // bytes
#define SG_B        40
#define SG_LDB      48                      // bytes
#define SG_C        56                      // C + m_base * ldc_bytes
#define SG_LDC      64                      // bytes
#define SG_APACK    72                      // pre-packed A panels (256B aligned)
#define SG_NEXT     80                      // atomic row cursor
#define SG_NPANELS  88                      // (m_strip + 31) >> 5
#define SG_SME      96                      // 0 = AMX (M2/M3), 1 = ARMv9 SME (M4/M5)

.section __DATA,__bss
.p2align 4
sgemm_a_ptr:        .quad 0
sgemm_a_cap:        .quad 0

.text
// void bare_amx_sgemm(int64_t M, int64_t N, int64_t K,
//                     const float *A, int64_t lda,
//                     const float *B, int64_t ldb,
//                     float *C, int64_t ldc)
// Exact drop-in equivalent of cblas_sgemm(RowMajor, NoTrans, Trans, M, N, K, 1.0, A, lda, B, ldb, 0.0, C, ldc).
// Pre-packs A once per 128-row strip into cache-friendly AMX FMA32 panels, accumulates C in L1, writes C once.
// Note: 9th arg (ldc) is on stack at [sp, #0] at entry!
FUNC bare_amx_sgemm
    ldr     x8, [sp]                        // 9th arg: ldc (floats)
    stp     x29, x30, [sp, #-192]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    cbz     x0, 9f
    cbz     x1, 9f
    cbz     x2, 9f
    lsl     x4, x4, #2                      // lda_bytes
    lsl     x6, x6, #2                      // ldb_bytes
    lsl     x8, x8, #2                      // ldc_bytes
    add     x19, sp, #64                    // struct sg_req at [sp + 64] (96 bytes)
    stp     x0, x1, [x19, #SG_M]            // M, N
    stp     x2, x3, [x19, #SG_K]            // K, A
    stp     x4, x5, [x19, #SG_LDA]          // lda_b, B
    stp     x6, x7, [x19, #SG_LDB]          // ldb_b, C
    str     x8, [x19, #SG_LDC]
    mov     x24, x0                         // remaining M

    bl      _amx_fp_available
    mov     x9, #0
    cbnz    x0, 00f
    bl      _sme_available
    cbz     x0, sgemm_neon_fallback
    mov     x9, #1
00: str     x9, [x19, #SG_SME]

    // Ensure cached A-panel buffer holds n_chunks * 65536 bytes (covers up to 128 rows x K fp32)
    ldr     x9, [x19, #SG_K]
    add     x9, x9, #127
    lsr     x9, x9, #7                      // n_chunks
    lsl     x22, x9, #16                    // need = n_chunks * 65536
    ADDR    x20, sgemm_a_ptr
    ADDR    x21, sgemm_a_cap
    ldr     x10, [x20]
    ldr     x11, [x21]
    cmp     x10, #0
    ccmp    x11, x22, #0, ne
    b.hs    0f
    mov     x0, x22
    bl      _bare_alloc
    mov     x10, x0
    str     x10, [x20]
    str     x22, [x21]
0:  str     x10, [x19, #SG_APACK]

    // Process M in strips of up to 128 rows
1:  mov     x9, #128
    cmp     x24, x9
    csel    x23, x24, x9, lo                // m_strip = min(128, rem_M)
    str     x23, [x19, #SG_M]
    add     x9, x23, #31
    lsr     x9, x9, #5
    str     x9, [x19, #SG_NPANELS]
    str     xzr, [x19, #SG_NEXT]

    // Decide single-thread vs 4-thread GCD based on FLOPs
    ldr     x10, [x19, #SG_N]
    ldr     x11, [x19, #SG_K]
    cmp     x10, #128
    b.lo    2f
    mul     x12, x23, x10
    mul     x12, x12, x11
    cmp     x12, #(1 << 18)
    b.lo    2f

    // Multi-threaded: pre-pack A strip in parallel, then run 4 AMX/SME workers
    add     x9, x11, #127
    lsr     x9, x9, #7                      // n_chunks
    ldr     x10, [x19, #SG_SME]
    cbnz    x10, 15f
    cmp     x23, #16
    b.hi    15f
    mov     x0, x9                          // jobs = n_chunks (pack_f32_16)
    mov     x1, #0
    mov     x2, x19
    ADDR    x3, sg_pack_a16_job
    bl      _dispatch_apply_f
    b       16f
15: ldr     x10, [x19, #SG_NPANELS]
    mul     x0, x9, x10                     // jobs = n_chunks * n_panels (pack_f32_32)
    mov     x1, #0
    mov     x2, x19
    ADDR    x3, sg_pack_a32_job
    bl      _dispatch_apply_f
16: mov     x0, #4
    mov     x1, #0
    mov     x2, x19
    ADDR    x3, sgemm_worker
    bl      _dispatch_apply_f
    b       4f

2:  // Single-threaded: pre-pack A strip inline, then run 1 worker (zero dispatch overhead!)
    add     x20, x11, #127
    lsr     x20, x20, #7                    // n_chunks
    ldr     x9, [x19, #SG_SME]
    cbnz    x9, 25f
    cmp     x23, #16
    b.hi    25f
    mov     x21, #0
21: mov     x0, x19
    mov     x1, x21
    bl      sg_pack_a16_job
    add     x21, x21, #1
    cmp     x21, x20
    b.lo    21b
    b       28f
25: ldr     x9, [x19, #SG_NPANELS]
    mul     x20, x20, x9
    mov     x21, #0
26: mov     x0, x19
    mov     x1, x21
    bl      sg_pack_a32_job
    add     x21, x21, #1
    cmp     x21, x20
    b.lo    26b
28: mov     x0, x19
    mov     x1, #0
    bl      sgemm_worker

4:  subs    x24, x24, x23
    b.eq    9f
    ldr     x9, [x19, #SG_LDA]
    ldr     x10, [x19, #SG_A]
    madd    x10, x23, x9, x10
    str     x10, [x19, #SG_A]
    ldr     x9, [x19, #SG_LDC]
    ldr     x10, [x19, #SG_C]
    madd    x10, x23, x9, x10
    str     x10, [x19, #SG_C]
    b       1b

9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #192
    ret

// Pack A chunk kb (<=16 rows x <=128 cols) -> A_pack + (kb << 13)
.p2align 4
sg_pack_a16_job:                            // x0 = sg_req, x1 = kb
    mov     x9, x1
    lsl     x10, x9, #7                     // k0 = kb * 128
    ldr     x11, [x0, #SG_K]
    sub     x3, x11, x10
    mov     x12, #128
    cmp     x3, x12
    csel    x3, x3, x12, lo                 // kc = min(128, K - k0)
    ldr     x4, [x0, #SG_APACK]
    add     x4, x4, x9, lsl #13             // dst = A_pack + kb * 8192
    ldr     x1, [x0, #SG_LDA]
    ldr     x2, [x0, #SG_M]
    ldr     x0, [x0, #SG_A]
    add     x0, x0, x10, lsl #2
    b       pack_f32_16

// Pack A (panel p, chunk kb) (<=32 rows x <=128 cols) -> A_pack + (kb << 16) + (p << 14)
.p2align 4
sg_pack_a32_job:                            // x0 = sg_req, x1 = job
    ldr     x11, [x0, #SG_K]
    add     x12, x11, #127
    lsr     x12, x12, #7                    // n_chunks
    udiv    x13, x1, x12                    // p = job / n_chunks
    msub    x14, x13, x12, x1               // kb = job % n_chunks
    lsl     x10, x14, #7                    // k0 = kb * 128
    sub     x3, x11, x10
    mov     x15, #128
    cmp     x3, x15
    csel    x3, x3, x15, lo                 // kc = min(128, K - k0)
    ldr     x4, [x0, #SG_APACK]
    add     x4, x4, x14, lsl #16            // + kb * 65536
    add     x4, x4, x13, lsl #14            // + p * 16384
    ldr     x2, [x0, #SG_M]
    lsl     x15, x13, #5                    // m0 = p * 32
    sub     x2, x2, x15
    mov     x12, #32
    cmp     x2, x12
    csel    x2, x2, x12, lo                 // m_cnt = min(32, m_strip - p*32)
    ldr     x1, [x0, #SG_LDA]
    ldr     x0, [x0, #SG_A]
    madd    x0, x15, x1, x0
    add     x0, x0, x10, lsl #2
    b       pack_f32_32

// NEON fallback if AMX FP is unavailable (e.g., M4+): exact FP32 C[m][n] = dot(A[m], B[n])
sgemm_neon_fallback:
    ldp     x9, x10, [x19, #SG_M]           // M, N
    ldr     x11, [x19, #SG_K]               // K
    mov     x12, #0                         // m
1:  ldr     x13, [x19, #SG_LDA]
    ldr     x14, [x19, #SG_A]
    madd    x14, x12, x13, x14              // A_m
    ldr     x15, [x19, #SG_LDC]
    ldr     x16, [x19, #SG_C]
    madd    x16, x12, x15, x16              // C_m
    mov     x17, #0                         // n
2:  ldr     x0, [x19, #SG_LDB]
    ldr     x1, [x19, #SG_B]
    madd    x1, x17, x0, x1                 // B_n
    mov     x2, x14
    mov     x3, x11
    movi    v0.4s, #0
    movi    v1.4s, #0
3:  cmp     x3, #8
    b.lo    4f
    ldp     q2, q3, [x1], #32
    ldp     q4, q5, [x2], #32
    fmla    v0.4s, v2.4s, v4.4s
    fmla    v1.4s, v3.4s, v5.4s
    sub     x3, x3, #8
    b       3b
4:  fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
5:  cbz     x3, 6f
    ldr     s2, [x1], #4
    ldr     s3, [x2], #4
    fmadd   s0, s2, s3, s0
    subs    x3, x3, #1
    b.ne    5b
6:  str     s0, [x16, x17, lsl #2]
    add     x17, x17, #1
    cmp     x17, x10
    b.lo    2b
    add     x12, x12, #1
    cmp     x12, x9
    b.lo    1b
    b       9b

// Worker for bare_amx_sgemm: x0 = sg_req, x1 = tid
// Allocates 40 KB on stack (256B aligned):
//   sg_64x16 (m_strip <= 16): sp+0=B0 (16KB), sp+16384=B1 (16KB), sp+32768=stz (4KB), sp+36864=C_acc (4KB)
//   sg_32x32 (m_strip > 16):  sp+0=B0 (16KB), sp+16384=C_acc (16KB: [128][32]), sp+32768=stz (4KB)
.p2align 4
sgemm_worker:
    PROLOGUE
    sub     x9, sp, #10, lsl #12            // 40960
    sub     x9, x9, #256                    // 41216
    and     sp, x9, #-256
    mov     x19, x0                         // sg_req
    ldr     x22, [x19, #SG_SME]
    cbnz    x22, sg_32x32
    AMX_ON
    ldr     x9, [x19, #SG_M]
    cmp     x9, #16
    b.hi    sg_32x32

    // ==== m_strip <= 16: 64 rows x 16 tokens FMA32 (kc = 128, pre-packed A!) ====
sg_64x16:
1:  add     x9, x19, #SG_NEXT
    mov     x10, #64
    ldadd   x10, x25, [x9]                  // r0 = first N row
    ldr     x9, [x19, #SG_N]
    cmp     x25, x9
    b.hs    99f
    sub     x26, x9, x25
    mov     x10, #64
    cmp     x26, x10
    csel    x26, x26, x10, lo               // rem_rows (1..64)
    mov     x27, #0                         // kb = 0, 1, ... (k0 = kb * 128)
2:  lsl     x28, x27, #7                    // k0
    ldr     x9, [x19, #SG_K]
    cmp     x28, x9
    b.hs    4f
    sub     x20, x9, x28
    mov     x10, #128
    cmp     x20, x10
    csel    x20, x20, x10, lo               // kc = min(128, K - k0)
    // Pack B0[r0..r0+31] -> sp + 0
    ldr     x0, [x19, #SG_B]
    ldr     x1, [x19, #SG_LDB]
    madd    x0, x25, x1, x0
    add     x0, x0, x28, lsl #2
    mov     x10, #32
    cmp     x26, x10
    csel    x2, x26, x10, lo
    mov     x3, x20
    mov     x4, sp
    bl      pack_f32_32
    cmp     x26, #32
    b.ls    3f
    ldr     x0, [x19, #SG_B]
    ldr     x1, [x19, #SG_LDB]
    add     x10, x25, #32
    madd    x0, x10, x1, x0
    add     x0, x0, x28, lsl #2
    sub     x2, x26, #32
    mov     x3, x20
    add     x4, sp, #16384
    bl      pack_f32_32
3:  mov     x0, sp
    add     x1, sp, #16384
    cmp     x26, #32
    csel    x1, x0, x1, ls
    ldr     x2, [x19, #SG_APACK]
    add     x2, x2, x27, lsl #13            // pre-packed A chunk kb!
    add     x3, x20, #3
    and     x3, x3, #~3
    add     x4, sp, #36864                  // C_acc [16][64] = 4 KB
    ldr     x5, [x19, #SG_M]
    add     x6, sp, #32768                  // stz_buf
    cmp     x27, #0
    cset    w7, eq
    bl      amx_fma32_64x16_chunk
    add     x27, x27, #1
    b       2b
4:  add     x0, sp, #36864
    ldr     x1, [x19, #SG_C]
    add     x1, x1, x25, lsl #2
    ldr     x2, [x19, #SG_LDC]
    ldr     x3, [x19, #SG_M]
    mov     x4, x26
    bl      store_cacc_64
    b       1b

    // ==== m_strip > 16: 32 rows x all m_strip tokens FMA32 (kc = 128, pre-packed A, single write to C!) ====
sg_32x32:
10: add     x9, x19, #SG_NEXT
    mov     x10, #32
    ldadd   x10, x25, [x9]                  // r0 = first N row
    ldr     x9, [x19, #SG_N]
    cmp     x25, x9
    b.hs    99f
    sub     x26, x9, x25
    mov     x10, #32
    cmp     x26, x10
    csel    x26, x26, x10, lo               // rem_rows (1..32)
    mov     x27, #0                         // kb = 0, 1, ...
11: lsl     x28, x27, #7                    // k0 = kb * 128
    ldr     x9, [x19, #SG_K]
    cmp     x28, x9
    b.hs    14f
    sub     x20, x9, x28
    mov     x10, #128
    cmp     x20, x10
    csel    x20, x20, x10, lo               // kc = min(128, K - k0)
    // Pack B[r0..r0+rem_rows-1][k0..k0+kc-1] -> sp + 0 (ONCE for all panels!)
    ldr     x0, [x19, #SG_B]
    ldr     x1, [x19, #SG_LDB]
    madd    x0, x25, x1, x0
    add     x0, x0, x28, lsl #2
    mov     x2, x26
    mov     x3, x20
    mov     x4, sp
    bl      pack_f32_32

    // Multiply B against all pre-packed A panels p = 0 .. n_panels - 1, accumulating in L1 C_acc!
    mov     x23, #0                         // panel p
12: ldr     x9, [x19, #SG_NPANELS]
    cmp     x23, x9
    b.hs    13f
    mov     x0, sp
    ldr     x1, [x19, #SG_APACK]
    add     x1, x1, x27, lsl #16            // + kb * 65536
    add     x1, x1, x23, lsl #14            // + p * 16384
    add     x2, x20, #3
    and     x2, x2, #~3
    add     x3, sp, #16384                  // C_acc
    add     x3, x3, x23, lsl #12            // + p * 32 * 128 = p * 4096
    ldr     x4, [x19, #SG_M]
    sub     x4, x4, x23, lsl #5
    mov     x10, #32
    cmp     x4, x10
    csel    x4, x4, x10, lo                 // m_cnt = min(32, m_strip - p*32)
    add     x5, sp, #32768                  // stz_buf
    cmp     x27, #0
    cset    w6, eq                          // first_chunk
    cbnz    x22, 121f
    bl      amx_fma32_32x32_chunk
    b       122f
121:bl      _sme_fmopa_32x32_chunk
122:add     x23, x23, #1
    b       12b
13: add     x27, x27, #1
    b       11b

14: // Store L1 C_acc[0..m_strip-1][0..rem_rows-1] to C ONCE!
    add     x0, sp, #16384
    ldr     x1, [x19, #SG_C]
    add     x1, x1, x25, lsl #2
    ldr     x2, [x19, #SG_LDC]
    ldr     x3, [x19, #SG_M]
    cmp     x26, #32
    b.ne    16f
15: ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    stp     q0, q1, [x1]
    stp     q2, q3, [x1, #32]
    stp     q4, q5, [x1, #64]
    stp     q6, q7, [x1, #96]
    add     x0, x0, #128
    add     x1, x1, x2
    subs    x3, x3, #1
    b.ne    15b
    b       10b
16: mov     x5, x0
    mov     x6, x1
    mov     x7, x26
161:cmp     x7, #4
    b.lo    162f
    ldr     q0, [x5], #16
    str     q0, [x6], #16
    sub     x7, x7, #4
    b       161b
162:cbz     x7, 163f
    ldr     w9, [x5], #4
    str     w9, [x6], #4
    subs    x7, x7, #1
    b.ne    162b
163:add     x0, x0, #128
    add     x1, x1, x2
    subs    x3, x3, #1
    b.ne    16b
    b       10b

99: cbnz    x22, 991f
    AMX_OFF
991:mov     sp, x29
    EPILOGUE

// ---------------------------------------------------------------- standalone bare_amx_qgemm
// void bare_amx_qgemm(int64_t type, const uint8_t *W, int64_t rows, int64_t cols,
//                     const float *X, int64_t x_stride, int64_t n,
//                     float *C, int64_t c_stride)
// Standalone zero-copy quantized GEMM for all 20 GGML types, C[t][r] = dot(W[r], X[t]).
// Handles any rows >= 1, cols multiple of 32 (or block size), any n >= 1 (chunks n by 128).
// Uses a thread-safe lazily allocated static ctx? Even cleaner: per-call stack/mmap-free?
// No, allocate/reuse a grow-only static ctx via a tiny helper or stack/malloc so zero leaks!
#define QG_TYPE     0
#define QG_W        8
#define QG_ROWS     16
#define QG_COLS     24
#define QG_X        32
#define QG_XSTRIDE  40                      // floats
#define QG_N        48                      // batch <= 128
#define QG_C        56
#define QG_CSTRIDE  64                      // bytes
#define QG_RB       72
#define QG_CBYTES   80
#define QG_CTX      88
#define QG_NEXT     96
#define QG_SIZE     112

.section __DATA,__bss
.p2align 4
qgemm_ctx_ptr:      .quad 0
qgemm_ctx_width:    .quad 0

.text
FUNC bare_amx_qgemm
    ldr     x8, [sp]                        // 9th arg: c_stride (floats)
    stp     x29, x30, [sp, #-192]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    cbz     x2, 99f
    cbz     x3, 99f
    cbz     x6, 99f

    // TYPE_F32 -> direct bare_amx_sgemm(n, rows, cols, X, x_stride, W, cols, C, c_stride)!
    cmp     x0, #TYPE_F32
    b.ne    1f
    sub     sp, sp, #16
    str     x8, [sp]                        // 9th arg ldc
    mov     x9, x1                          // W -> B
    mov     x10, x2                         // rows -> N
    mov     x11, x3                         // cols -> K
    mov     x12, x4                         // X -> A
    mov     x13, x5                         // x_stride -> lda
    mov     x0, x6                          // n -> M
    mov     x1, x10                         // N
    mov     x2, x11                         // K
    mov     x3, x12                         // A
    mov     x4, x13                         // lda
    mov     x5, x9                          // B
    mov     x6, x11                         // ldb = cols
    // x7 is already C!
    bl      _bare_amx_sgemm
    add     sp, sp, #16
    b       99f

1:  add     x19, sp, #64                    // struct qg_req at [sp + 64]
    stp     x0, x1, [x19, #QG_TYPE]
    stp     x2, x3, [x19, #QG_ROWS]
    stp     x4, x5, [x19, #QG_X]
    stp     x6, x7, [x19, #QG_N]
    lsl     x8, x8, #2
    str     x8, [x19, #QG_CSTRIDE]

    // Ensure cached amx_fp_ctx has width >= cols
    ADDR    x20, qgemm_ctx_ptr
    ADDR    x21, qgemm_ctx_width
    ldr     x22, [x20]
    ldr     x23, [x21]
    cmp     x22, #0
    ccmp    x23, x3, #0, ne                 // if ptr != 0 && width >= cols (C=0 when ptr==0!)
    b.hs    2f
    mov     x0, x3
    mov     x1, #4
    bl      _bare_amx_fp_init
    cbz     x0, qgemm_neon_fallback
    mov     x22, x0
    str     x22, [x20]
    ldr     x23, [x22, #AF_W_ROUND]
    str     x23, [x21]
2:  str     x22, [x19, #QG_CTX]

    ldr     x0, [x19, #QG_TYPE]
    ldr     x1, [x19, #QG_COLS]
    bl      _bare_type_row_bytes
    str     x0, [x19, #QG_RB]
    ldr     x0, [x19, #QG_TYPE]
    mov     x1, #KC
    bl      _bare_type_row_bytes
    ldr     x9, [x19, #QG_TYPE]
    cmp     x9, #TYPE_BP4
    b.ne    24f
    mov     x0, #0
    b       25f
24: cmp     x9, #TYPE_B4
    b.lo    25f
    cmp     x9, #TYPE_MXFP4
    b.eq    25f
    cmp     x9, #TYPE_B12
    b.hi    25f
    lsl     x0, x0, #5
25: str     x0, [x19, #QG_CBYTES]

    // Process n in batches of up to 128 tokens
    ldr     x24, [x19, #QG_N]               // total remaining n
3:  mov     x9, #128
    cmp     x24, x9
    csel    x23, x24, x9, lo                // batch = min(128, rem_n)
    str     x23, [x19, #QG_N]
    str     xzr, [x19, #QG_NEXT]

    // 1. Quantize batch activations
    mov     x0, x23
    mov     x1, #0
    mov     x2, x19
    ADDR    x3, qg_quant_job
    bl      _dispatch_apply_f
    // 2. Transpose into 32-token AMX panels
    ldr     x9, [x19, #QG_COLS]
    add     x9, x9, #255
    lsr     x9, x9, #8                      // n_chunks
    add     x10, x23, #31
    lsr     x10, x10, #5                    // n_panels
    mul     x0, x9, x10
    mov     x1, #0
    mov     x2, x19
    ADDR    x3, qg_cols_job
    bl      _dispatch_apply_f
    // 3. Run 4 P-core AMX workers
    mov     x0, #4
    mov     x1, #0
    mov     x2, x19
    ADDR    x3, qg_work_job
    bl      _dispatch_apply_f

    subs    x24, x24, x23
    b.eq    99f
    // Advance X and C by batch
    ldr     x9, [x19, #QG_XSTRIDE]
    mul     x9, x9, x23
    ldr     x10, [x19, #QG_X]
    add     x10, x10, x9, lsl #2
    str     x10, [x19, #QG_X]
    ldr     x9, [x19, #QG_CSTRIDE]
    ldr     x10, [x19, #QG_C]
    madd    x10, x23, x9, x10
    str     x10, [x19, #QG_C]
    b       3b

99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #192
    ret

// Portable NEON fallback for bare_amx_qgemm on non-AMX hardware (e.g. M4+)
qgemm_neon_fallback:
    ldr     x0, [x19, #QG_TYPE]
    ldr     x1, [x19, #QG_COLS]
    bl      _bare_type_row_bytes
    str     x0, [x19, #QG_RB]
    ldr     x0, [x19, #QG_COLS]
    lsl     x0, x0, #2
    bl      _malloc
    cbz     x0, 99b
    mov     x20, x0                         // tmp_row [cols] floats
    mov     x21, #0                         // r = 0..rows-1
1:  ldr     x9, [x19, #QG_ROWS]
    cmp     x21, x9
    b.hs    5f
    ldr     x0, [x19, #QG_TYPE]
    ldr     x1, [x19, #QG_W]
    ldr     x9, [x19, #QG_RB]
    madd    x1, x21, x9, x1
    ldr     x2, [x19, #QG_COLS]
    mov     x3, x20
    bl      _bare_dequant_row
    mov     x22, #0                         // tok = 0..n-1
2:  ldr     x9, [x19, #QG_N]
    cmp     x22, x9
    b.hs    4f
    ldr     x0, [x19, #QG_X]
    ldr     x9, [x19, #QG_XSTRIDE]
    mul     x9, x9, x22
    add     x0, x0, x9, lsl #2
    mov     x1, x20
    ldr     x2, [x19, #QG_COLS]
    movi    v0.4s, #0
    movi    v1.4s, #0
3:  cmp     x2, #8
    b.lo    35f
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x1], #32
    fmla    v0.4s, v2.4s, v4.4s
    fmla    v1.4s, v3.4s, v5.4s
    sub     x2, x2, #8
    b       3b
35: fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
36: cbz     x2, 37f
    ldr     s2, [x0], #4
    ldr     s3, [x1], #4
    fmadd   s0, s2, s3, s0
    subs    x2, x2, #1
    b.ne    36b
37: ldr     x9, [x19, #QG_C]
    ldr     x10, [x19, #QG_CSTRIDE]
    madd    x9, x22, x10, x9
    str     s0, [x9, x21, lsl #2]
    add     x22, x22, #1
    b       2b
4:  add     x21, x21, #1
    b       1b
5:  mov     x0, x20
    bl      _free
    b       99b

.p2align 4
qg_quant_job:                               // x0 = qg_req, x1 = tok
    mov     x2, x1
    ldr     x9, [x0, #QG_XSTRIDE]
    mul     x9, x9, x2
    ldr     x10, [x0, #QG_X]
    add     x9, x10, x9, lsl #2
    ldr     x1, [x0, #QG_COLS]
    ldr     x3, [x0, #QG_CTX]
    mov     x0, x9
    b       _k_amx_fp_quant

.p2align 4
qg_cols_job:                                // x0 = qg_req, x1 = job
    mov     x3, x1
    ldr     x1, [x0, #QG_COLS]
    ldr     x2, [x0, #QG_N]
    ldr     x0, [x0, #QG_CTX]
    b       _k_amx_fp_columns

.p2align 4
qg_work_job:                                // x0 = qg_req, x1 = tid (0..3)
    PROLOGUE
    mov     x19, x0
    ldr     x9, [x19, #QG_CTX]
    ldr     x22, [x9, #AF_BACKEND]          // 0 = AMX, 1 = SME
    ldr     x21, [x9, #AF_TILES]
    MOV_THREAD_SZ x10
    madd    x21, x1, x10, x21               // thread buffer
    cbnz    x22, 1f
    AMX_ON
1:  add     x9, x19, #QG_NEXT
    mov     x10, #64
    ldadd   x10, x25, [x9]
    ldr     x9, [x19, #QG_ROWS]
    cmp     x25, x9
    b.hs    9f
    sub     x26, x9, x25
    mov     x10, #64
    cmp     x26, x10
    csel    x26, x26, x10, lo
    mov     x27, #0                         // kb
2:  lsl     x28, x27, #8
    ldr     x9, [x19, #QG_COLS]
    cmp     x28, x9
    b.hs    5f
    sub     x20, x9, x28
    mov     x10, #KC
    cmp     x20, x10
    csel    x20, x20, x10, lo
    // Pack W0
    ldr     x0, [x19, #QG_W]
    ldr     x1, [x19, #QG_RB]
    ldr     x9, [x19, #QG_CBYTES]
    madd    x0, x25, x1, x0
    madd    x0, x27, x9, x0
    mov     x10, #32
    cmp     x26, x10
    csel    x2, x26, x10, lo
    mov     x3, x20
    add     x4, x21, #AT_W0
    ldr     x5, [x19, #QG_TYPE]
    add     x6, x21, #AT_DQ
    bl      pack_tile_dispatch
    cmp     x26, #32
    b.ls    3f
    ldr     x0, [x19, #QG_W]
    ldr     x1, [x19, #QG_RB]
    ldr     x9, [x19, #QG_CBYTES]
    add     x10, x25, #32
    madd    x0, x10, x1, x0
    madd    x0, x27, x9, x0
    sub     x2, x26, #32
    mov     x3, x20
    add     x4, x21, #AT_W1
    ldr     x5, [x19, #QG_TYPE]
    add     x6, x21, #AT_DQ
    bl      pack_tile_dispatch
3:  ldr     x9, [x19, #QG_N]
    add     x24, x9, #31
    lsr     x24, x24, #5                    // n_panels
    cbz     x22, 39f
    add     x10, x21, #AT_STZ
    stp     d8, d9, [x10, #0]
    stp     d10, d11, [x10, #16]
    stp     d12, d13, [x10, #32]
    stp     d14, d15, [x10, #48]
    .inst   0xd503477f                      // smstart (hoisted across all panels)
39: mov     x23, #0
4:  cmp     x23, x24
    b.hs    45f
    add     x0, x21, #AT_W0
    add     x1, x21, #AT_W1
    cmp     x26, #32
    csel    x1, x0, x1, ls
    ldr     x9, [x19, #QG_CTX]
    ldr     x2, [x9, #AF_PANELS]
    add     x2, x2, x27, lsl #16
    add     x2, x2, x23, lsl #14
    mov     x3, x20
    add     x4, x21, #AT_CACC
    add     x4, x4, x23, lsl #13
    ldr     x5, [x9, #AF_SCALES]
    add     x5, x5, x27, lsl #9
    add     x5, x5, x23, lsl #7
    ldr     x6, [x19, #QG_N]
    sub     x6, x6, x23, lsl #5
    mov     x10, #32
    cmp     x6, x10
    csel    x6, x6, x10, lo
    add     x7, x21, #AT_STZ
    cmp     x27, #0
    cset    w8, eq
    cbnz    x22, 41f
    bl      amx_fma16_64x32
    bl      accumulate_64
    b       43f
41: mov     x1, x2
    mov     x2, x3
    mov     x3, x4
    mov     x4, x6
    mov     x6, #256
    mov     w7, w8
    bl      _sme_fmopa_f16_32x32_inner
    cmp     x26, #32
    b.ls    43f
    add     x0, x21, #AT_W1
    ldr     x9, [x19, #QG_CTX]
    ldr     x1, [x9, #AF_PANELS]
    add     x1, x1, x27, lsl #16
    add     x1, x1, x23, lsl #14
    mov     x2, x20
    add     x3, x21, #AT_CACC
    add     x3, x3, x23, lsl #13
    add     x3, x3, #128
    ldr     x4, [x19, #QG_N]
    sub     x4, x4, x23, lsl #5
    mov     x10, #32
    cmp     x4, x10
    csel    x4, x4, x10, lo
    ldr     x5, [x9, #AF_SCALES]
    add     x5, x5, x27, lsl #9
    add     x5, x5, x23, lsl #7
    mov     x6, #256
    cmp     x27, #0
    cset    w7, eq
    bl      _sme_fmopa_f16_32x32_inner
43: add     x23, x23, #1
    b       4b
45: cbz     x22, 46f
    .inst   0xd503467f                      // smstop
    add     x10, x21, #AT_STZ
    ldp     d8, d9, [x10, #0]
    ldp     d10, d11, [x10, #16]
    ldp     d12, d13, [x10, #32]
    ldp     d14, d15, [x10, #48]
46: add     x27, x27, #1
    b       2b
5:  add     x0, x21, #AT_CACC
    ldr     x1, [x19, #QG_C]
    add     x1, x1, x25, lsl #2
    ldr     x2, [x19, #QG_CSTRIDE]
    ldr     x3, [x19, #QG_N]
    mov     x4, x26
    bl      store_cacc_64
    b       1b
9:  cbnz    x22, 91f
    AMX_OFF
91: EPILOGUE

// ---------------------------------------------------------------- the state of a delta net, 32 tokens at once: delta_group in src/arch/recur.c

.macro LDZ reg
    AMX     4, \reg
.endm
// Registers 2 i of x and y, 128 bytes each at x15 and x17 + i rows, and their products into 4 tiles: z row = 4 (y mod 16) + 2 (y / 16) + x / 16
.macro DELTA_TILES i, load, step, first=0
    add     x16, x15, \load
    LDX     16
    add     x16, x17, \load
    LDY     16
    .irp    tile, x4, x5, x6, x7
    .if     \first
    orr     x16, \tile, #FIRST
    .else
    add     x16, \tile, \step
    .endif
    FMA32   16
    .endr
.endm
.macro DELTA_4 bytes, first=0               // 4 rows of x and y, \bytes apart
    DELTA_TILES 0, x8, xzr, \first
    DELTA_TILES 1, x9, x12
    DELTA_TILES 2, x10, x13
    DELTA_TILES 3, x11, x14
    add     x15, x15, #(4 * \bytes)
    add     x17, x17, #(4 * \bytes)
.endm
.macro DELTA_CONST bytes
    mov     x4, #0                          // the tiles: x offset << 10, y offset, z row << 20
    mov     x5, #0x110000
    movz    x6, #0x40
    movk    x6, #0x20, lsl #16
    movz    x7, #0x40
    movk    x7, #0x31, lsl #16
    movz    x8, #0x4000, lsl #48            // TWO_REGS, register, row
    movz    x9, #\bytes
    movk    x9, #0x4200, lsl #48
    movz    x10, #(2 * \bytes)
    movk    x10, #0x4400, lsl #48
    movz    x11, #(3 * \bytes)
    movk    x11, #0x4600, lsl #48
    movz    x12, #0x80                      // the same tiles in the next pairs of registers
    movk    x12, #0x2, lsl #16
    movz    x13, #0x100
    movk    x13, #0x4, lsl #16
    movz    x14, #0x180
    movk    x14, #0x6, lsl #16
.endm
.macro DELTA_Z op, at, bytes                // 32 rows of 32 floats at \at, \bytes apart. Changes x16, x17
    movz    x17, #\bytes
    movk    x17, #0x400, lsl #48
    add     x16, \at, x8
    .rept   16
    \op     16
    add     x16, x16, x17
    .endr
    movz    x16, #(16 * \bytes)
    movk    x16, #0x4200, lsl #48
    add     x16, x16, \at
    .rept   16
    \op     16
    add     x16, x16, x17
    .endr
.endm

// void k_amx_delta_products(const float in[128][192], float out[2][32][160]): out[i][t][r] = sum over c of in[c][128 + 32 i + t] in[c][r]
FUNC k_amx_delta_products
    stp     x19, x20, [sp, #-16]!
    AMX_ON
    DELTA_CONST 768
    mov     x2, #0                          // i
1:  mov     x3, #0                          // r / 32
2:  add     x15, x0, x3, lsl #7
    add     x17, x0, x2, lsl #7
    add     x17, x17, #512
    mov     w19, #31
    DELTA_4 768, 1
3:  DELTA_4 768
    subs    w19, w19, #1
    b.ne    3b
    add     x20, x1, x3, lsl #7
    mov     w19, #(32 * 640)
    madd    x20, x2, x19, x20
    DELTA_Z STZ, x20, 640
    add     x3, x3, #1
    cmp     x3, #5
    b.lo    2b
    add     x2, x2, #1
    cmp     x2, #2
    b.lo    1b
    AMX_OFF
    ldp     x19, x20, [sp], #16
    ret

// void k_amx_delta_update(float s[128][128], const float k[32][128], const float e[32][128]): s[r][c] += sum over t of e[t][r] k[t][c]
FUNC k_amx_delta_update
    stp     x19, x20, [sp, #-16]!
    AMX_ON
    DELTA_CONST 512
    mov     x3, #0                          // r / 32 << 2 | c / 32
1:  lsr     x19, x3, #2
    and     x20, x3, #3
    add     x15, x1, x20, lsl #7
    add     x20, x0, x20, lsl #7
    add     x20, x20, x19, lsl #14
    DELTA_Z LDZ, x20, 512
    add     x17, x2, x19, lsl #7
    .rept   8
    DELTA_4 512
    .endr
    DELTA_Z STZ, x20, 512
    add     x3, x3, #1
    cmp     x3, #16
    b.lo    1b
    AMX_OFF
    ldp     x19, x20, [sp], #16
    ret
