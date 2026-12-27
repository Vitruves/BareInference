// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Layouts shared by the assembly engine and the C host. The offsets are checked against the C structs below.
#ifndef BARE_H
#define BARE_H

#define HEAD_DIM      128     // the attention kernels are unrolled for it
#define MAX_BATCH     128     // tokens per forward pass, a multiple of 8
#define GPU_BATCH     512     // same, for the GPU path
#define CACHE_SPARE   2048    // bytes after the caches: the GPU reads blocks of 8 positions
#define PACK_BLOCK    576     // 8 tokens x 32: high halves (256 bytes), 4 x [s0 s1 s0 s1] float scales, low halves
#define PACK_LO       320
#define ROTATED_BLOCK 36      // one token x 32 as VQ2S and VQ3S want it (k_quant_rotated): codes, after all of them the float scales. Of a single token
                              // at 6 and 7 E_WIDTH of E_PACK; of several, one after the other, behind the PACK_BLOCKs of MAX_BATCH tokens
#define PACK_BYTES(width) ((MAX_BATCH / 8) * ((width) / 32) * (PACK_BLOCK + 8 * ROTATED_BLOCK) + (width) * 4)
#define AMX_MANY      32      // from this many tokens on, k_amx_columns has to follow k_amx_quant
#ifndef __ARM_FEATURE_MATMUL_INT8
#define BARE_M1       1       // built for the M1 (and all later chips): see m1.h
#define AMX_FP_MIN    2       // without SMMLA the matrix unit is faster for any number of tokens but one
#define AMX_FP_MIN_ANY 2
#else
#define AMX_FP_MIN    8       // minimum batch tokens for universal zero-copy AMX FP/GEMM engine (Q8/Q4)
#define AMX_FP_MIN_ANY 4      // minimum batch tokens for non-Q8/Q4 types (Q6_K, IQ4, F16, BF16, etc.)
#endif
#define AMX_BLOCK     8704    // 256 rows x 32 columns: codes by column, then 256 fp16 scales (see amx.S)
#define AMX_CODES     1024    // bytes before the codes in the activations of k_amx_quant
#define W4_BLOCK      144     // 8 rows x 32 columns: 8 fp16 scales + 128 bytes (see quant.S)
#define R4_BLOCK      136     // 4 rows x 32 columns: the bytes of Q8_0 in another order (see kernels.S)
#define B4_BLOCK      576     // .bare v2: 32x32 symmetric 4-bit SoA tile (64B f16 sc + 512B u4)          [4.50 bpw: Q4_0]
#define B8_BLOCK      1088    // .bare v2: 32x32 8-bit SoA tile (= G8: 64B f16 sc + 1024B i8)              [8.50 bpw: Q8_0]
#define B4A_BLOCK     640     // .bare v2: 32x32 affine 4-bit SoA tile (64B sc + 64B mn + 512B u4)         [5.00 bpw: Q4_1/Q4_K]
#define B2_BLOCK      384     // .bare v2: 32x32 affine 2-bit SoA tile (64B sc + 64B mn + 256B u2)         [3.00 bpw: Q2_K/TQ1/TQ2]
#define B3_BLOCK      448     // .bare v2: 32x32 symmetric 3-bit SoA tile (64B sc + 256B lo2 + 128B hi1)   [3.50 bpw: Q3_K]
#define B4I_BLOCK     576     // .bare v2: 32x32 IQ4_NL LUT 4-bit SoA tile (64B sc + 512B idx4)            [4.50 bpw: IQ4_NL/IQ4_XS]
#define B4M_BLOCK     576     // .bare v2: 32x32 MXFP4 E2M1 LUT 4-bit SoA tile (64B sc + 512B idx4)        [4.50 bpw: MXFP4]
#define B5_BLOCK      768     // .bare v2: 32x32 affine 5-bit SoA tile (64B sc + 64B mn + 512B lo4 + 128B hi1) [6.00 bpw: Q5_0/Q5_1/Q5_K]
#define B6_BLOCK      832     // .bare v2: 32x32 sym 6-bit SoA tile (64B sc + 512B lo4 + 256B hi2)         [6.50 bpw: Q6_K]
#define B12_BLOCK     1600    // .bare: 32x32, power of two for 32 weights + sign, 4-bit exponent, 7-bit mantissa: b12.c  [12.5 bpw: BF16]
#define B16_BLOCK     2048    // .bare v2: 32x32 lossless FP16 SoA tile (8 x 256B fp16 [c4][r][k])         [16.0 bpw: F16/BF16/F32]
#define BP4_BLOCK     576     // .bare v2: 32x32 3-plane split-bitplane 4-bit tile (H2:320B + M1:128B + L1:128B) [4.50 bpw]
#define VQ2_BLOCK     320     // .bare v2: 32x32 2D Gaussian 16-centroid VQ LUT tile (64B f16 sc + 256B u4 pairs) [2.50 bpw]
#define VQ3_BLOCK     448     // .bare v2: 32x32 2D Gaussian 64-centroid VQ LUT tile (64B f16 sc + 384B u6 pairs) [3.50 bpw]
#define B4S_BLOCK     2112    // .bare v3: 32x128 pre-signed 4-bit superblock tile (64B f16 sc + 2048B s4) [4.125 bpw]
#define B4AS_BLOCK    2176    // .bare v3: 32x128 affine 4-bit superblock tile (64B sc + 64B mn + 2048B u4) [4.250 bpw]
#define VQ2S_BLOCK    1088    // .bare v3: 32x128 Hadamard 16-centroid 2D VQ superblock (64B sc + 1024B) [2.125 bpw]
#define VQ3S_BLOCK    1600    // .bare v3: 32x128 Hadamard 64-centroid 2D VQ superblock (64B sc + 1536B) [3.125 bpw]
#define COUNTER_SIZE  128     // one work counter per stage, each on its own cache line
#define STAGES_PER_LAYER 28   // upper bound on the counters one layer consumes

// struct engine
#define E_N_LAYER     0
#define E_N_EMBD      8
#define E_N_HEAD      16
#define E_N_KV        24
#define E_N_FF        32
#define E_N_VOCAB     40
#define E_N_CTX       48
#define E_N_THREADS   56
#define E_EMBD        64
#define E_OUT_NORM    72
#define E_OUTPUT      80
#define E_LAYERS      88
#define E_ROPE        96
#define E_KCACHE      104
#define E_VCACHE      112
#define E_X           120
#define E_H           128
#define E_H2          136
#define E_Y           144
#define E_PACK        152
#define E_QH          160
#define E_LOGITS      168
#define E_SCRATCH     176
#define E_SCRATCH_SZ  184
#define E_ZEROS       192
#define E_WIDTH       200
#define E_COUNTERS    208
#define E_SEM         216
#define E_TOKENS      224
#define E_N           232
#define E_POS         240
#define E_WANT        248
#define E_ARRIVED     256
#define E_GEN         384
#define E_GEN_WAIT    392     // parked waiters on E_GEN (same cache line as E_GEN)
#define E_LAYERS4     512
#define E_SCREEN      520
#define E_BLOCKMAX    528
#define E_BIAS        536
#define E_THRESH      540
#define E_AMX_LAYERS  544
#define E_AMX_WORK    552
#define E_AMX_TILES   560
#define E_PASS        568
#define E_HELPERS     576
#define E_SEM2        584
#define E_CLOSED      592
#define E_GEN0        600     // E_GEN when the pass began, which identifies it
#define E_TIMES       608     // average duration of a single token without helpers, then with them
#define E_TURNS       624     // single tokens so far
#define HELPER_TRIALS 10      // two passes to warm up, four pairs with and without helpers

// what bare_forward leaves in logits
#define WANT_NONE     0
#define WANT_ALL      1       // every logit of the last token
#define WANT_TOP      2       // exact logits of the most likely tokens, -inf elsewhere
#define WANT_DIRECT   4       // the same as WANT_TOP, scored by the GPU with the output matrix itself instead of the screen
#define WANT_HIDDEN   3       // finalize all n tokens' hidden states in x, skip logits
#define TOP_K_MAX     256     // most tokens the sampler can keep, a multiple of 8
#define SCREEN_SIGMAS 5.0     // margin of the output screen, in standard errors of its scores

#define E_LAYERS_R4   632     // Q8_0 matrices in the order of k_r4_dot1, for single tokens
#define E_BUSY        640     // jobs that helpers hold; a cache line of its own
#define E_BUSY_WAIT   648     // parked waiter on E_BUSY (same cache line as E_BUSY)
#define E_ARCH        768     // architecture-private state (on next cache line, no false sharing with busy)
#define E_GEMMA       E_ARCH
#define E_ROWS4       776     // optional: exact logits of 4 rows of output (e, row, out)
#define E_EMBD_TYPE   784     // ggml type of embd (defaults to TYPE_Q8_0 when 0? no, explicit ggml type)
#define E_OUT_TYPE    792     // ggml type of output
#define E_FIX         800     // what the output screen loses
#define E_AMX_FP      808     // universal zero-copy AMX/SME FP/GEMM workspace (amx_blas.S), or NULL
#define E_FEW         816     // engines that only differ in the activations: those of token 1, 2, ... of a few, or NULL (see rows_few)
#define E_BRIEF       824     // the next pass says nothing about how long a single token takes
#define E_WAITED      832     // ticks that passes have waited for the disk since the start: no measure of the processor
#define FEW_TOKENS           2       // so many tokens are computed as if each were alone, with the kernels for one
#define AF_BACKEND    40      // offset in amx_fp_ctx: 0 = Apple AMX (M2/M3), 1 = ARMv9 SME (M4/M5)
#define SCREEN_COLS   16      // columns of the output matrix that the screen puts back exactly
#define FIX_COLS      0       // struct screen_fix
#define FIX_LOSS      8
#define FIX_AT        16
#define FIX_Y         80
#define FIX_MARGIN    112
#define FIX_RANK      116
#define FIX_SCALE     120

#define E_AHEAD       896     // weights to fetch next while waiting at a barrier, 0 when unknown; a cache line of its own
#define E_AHEAD_OF    904     // where the matrix begins that it was set for, see _stage_ahead
#define E_STAGES      912     // counters of one pass
#define E_SIZE        1024

// struct tokenizer
#define T_TOKENS      0
#define T_TYPES       8
#define T_N_TOKENS    16
#define T_N_MERGES    24
#define T_MERGES      32
#define T_VOCAB       40
#define T_VOCAB_MASK  48
#define T_PAIRS       56
#define T_PAIRS_MASK  64
#define T_BYTES       72
#define T_EOS         1096
#define T_MARKS       1100    // how text is cut into words: 0 = Qwen2, 1 = Qwen3.5 (combining marks count as letters), else a rule of split.c
#define T_BOS         1104    // beginning-of-sequence token id, or 0
#define T_WHOLE       1108    // non-zero: a word that is a token as it is does not go through the merges
#define T_BYTE_SETUP  1112    // hook: fills byte_token (x19 = tokenizer), or NULL
#define T_TOKENIZE    1120    // hook: replaces tokenize, or NULL
#define T_DETOKENIZE  1128    // hook: replaces detokenize, or NULL
#define T_SCORES      1136    // optional float *scores (SentencePiece without merges)
#define T_ADD_SPACE   1144    // non-zero: SentencePiece add_space_prefix
#define T_SIZE        1160

#ifndef __ASSEMBLER__
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct screen_fix {
    __fp16 *cols;              // what the screen loses in the columns put back: for 64 rows, column after column
    float *loss;               // mean square of what it loses in each other column
    int32_t at[SCREEN_COLS];   // the columns put back
    __fp16 y[SCREEN_COLS];     // the state in these columns
    float margin;              // how far below the rank-th best score a token is still computed exactly
    int32_t rank;              // most tokens the sampler looks at
    float scale;               // the scores of this pass are logits times this
} screen_fix;

typedef struct engine {
    int64_t n_layer, n_embd, n_head, n_kv, n_ff, n_vocab, n_ctx, n_threads;
    const uint8_t *embd;       // Q8_0 rows, mmapped
    const float *out_norm;
    const uint8_t *output;     // Q8_0 rows; same as embd when tied
    const struct layer *layers;   // each model defines its own struct layer
    float *rope;               // [ctx][cos x 64, sin x 64]
    __fp16 *kcache, *vcache;   // [layer][kv head][ctx][HEAD_DIM]
    float *x;                  // [batch][embd] residual stream
    float *h, *h2;             // [batch][width] projections
    float *y;                  // [batch][embd] block output
    uint8_t *pack;             // quantized activations of the current matmul
    __fp16 *qh;                // [batch][head][HEAD_DIM] rotated queries
    float *logits;
    uint8_t *scratch;          // [thread][scratch_sz]
    int64_t scratch_sz;        // bytes
    const float *zeros;        // [width]
    int64_t width;             // widest projection, in floats
    int64_t *counters;
    void *sem;                 // dispatch_semaphore_t the workers sleep on
    const int32_t *tokens;
    int64_t n, pos, want;
    int64_t arrived __attribute__((aligned(128)));
    int64_t gen __attribute__((aligned(128)));
    int64_t gen_wait;
    const struct layer *layers4 __attribute__((aligned(128)));   // W4 matrices for single tokens, or NULL
    const uint8_t *screen;     // W2 output matrix
    float *blockmax;           // best screen score of each 64 rows
    float bias, thresh;
    const struct layer *amx_layers;   // matrices for the AMX unit, or NULL
    uint8_t *amx_work;         // activations for AMX
    uint8_t *amx_tiles;        // [thread][width * 64]
    void (*pass)(void);        // the model's forward pass, in assembly: x0 engine, x1 thread index
    int64_t n_helpers;         // threads for the efficiency cores, numbered after the others
    void *sem2;                // the semaphore they sleep on
    int64_t closed, gen0, times[2], turns;  // bytes from the counters to those of the helpers, which never have a job
    const struct layer *layers_r4;   // or NULL
    int64_t busy __attribute__((aligned(128)));
    int64_t busy_wait;
    void *arch __attribute__((aligned(128)));
    void (*rows4)(const void *e, int64_t row, float *out);
    int64_t embd_type, out_type;
    struct screen_fix *fix;
    void *amx_fp;
    struct engine *few;
    int64_t brief;
    uint64_t waited;
    int64_t ahead __attribute__((aligned(128)));
    const void *ahead_of;
    int64_t stages;            // counters of one pass
} engine;

typedef struct {
    const struct { const char *s; uint64_t len; } *tokens;     // text inside the mapped file
    const int32_t *types;
    int64_t n_tokens, n_merges;
    const uint8_t *merges;                     // GGUF strings, back to back
    int32_t *vocab; uint64_t vocab_mask;       // hash table: token text -> id
    struct { int32_t a, b, rank, id; } *pairs; uint64_t pairs_mask;    // hash table: merges
    int32_t byte_token[256];
    int32_t eos, marks, bos, whole;
    void (*byte_setup)(void);
    int64_t (*tokenize_fn)(const void *t, const char *text, size_t len, int32_t *out);
    size_t (*detokenize_fn)(const void *t, int32_t id, char *out, size_t cap);
    const float *scores;
    int32_t add_space, _tpad;
    const void *added;                         // tokens that leave the text before it is cut into words, or NULL: split.c
} tokenizer;
void split_added(tokenizer *t);                // finds them; after split_rule or tokenizer_use_sp

typedef struct {
    float temp, top_p;         // temp 0 = always the most likely token
    int32_t top_k;             // 1 to TOP_K_MAX
    float presence;            // subtracted from the logits of the tokens already generated
    float min_p;               // discard tokens with prob < min_p * p_max (0 = disabled)
    float repeat_penalty;      // multiplicative penalty on recent tokens (<= 0 or 1.0 = disabled)
    float freq_penalty;        // subtracted per occurrence in recent window (0 = disabled)
    int32_t repeat_last_n;     // window for repeat/freq penalties (0 = disabled, -1 = all)
} sampling;

#define SAME(t, f, o) _Static_assert(offsetof(t, f) == (o), #f)
SAME(engine, n_threads, E_N_THREADS); SAME(engine, layers, E_LAYERS); SAME(engine, vcache, E_VCACHE);
SAME(engine, y, E_Y); SAME(engine, logits, E_LOGITS); SAME(engine, width, E_WIDTH); SAME(engine, sem, E_SEM);
SAME(engine, want, E_WANT); SAME(engine, arrived, E_ARRIVED); SAME(engine, gen, E_GEN); SAME(engine, gen_wait, E_GEN_WAIT);
SAME(engine, layers4, E_LAYERS4); SAME(engine, bias, E_BIAS); SAME(engine, thresh, E_THRESH);
SAME(engine, amx_layers, E_AMX_LAYERS); SAME(engine, amx_tiles, E_AMX_TILES); SAME(engine, pass, E_PASS); SAME(engine, closed, E_CLOSED); SAME(engine, busy, E_BUSY); SAME(engine, busy_wait, E_BUSY_WAIT); SAME(engine, turns, E_TURNS); SAME(engine, layers_r4, E_LAYERS_R4); SAME(engine, gen0, E_GEN0);
SAME(engine, arch, E_ARCH); SAME(engine, rows4, E_ROWS4); SAME(engine, embd_type, E_EMBD_TYPE); SAME(engine, out_type, E_OUT_TYPE); SAME(engine, ahead, E_AHEAD); SAME(engine, ahead_of, E_AHEAD_OF); SAME(engine, stages, E_STAGES); SAME(engine, fix, E_FIX); SAME(engine, amx_fp, E_AMX_FP); SAME(engine, few, E_FEW); SAME(engine, brief, E_BRIEF); SAME(engine, waited, E_WAITED);
SAME(screen_fix, loss, FIX_LOSS); SAME(screen_fix, at, FIX_AT); SAME(screen_fix, y, FIX_Y); SAME(screen_fix, margin, FIX_MARGIN); SAME(screen_fix, rank, FIX_RANK); SAME(screen_fix, scale, FIX_SCALE);
SAME(tokenizer, merges, T_MERGES); SAME(tokenizer, vocab_mask, T_VOCAB_MASK); SAME(tokenizer, pairs, T_PAIRS);
SAME(tokenizer, byte_token, T_BYTES); SAME(tokenizer, eos, T_EOS); SAME(tokenizer, marks, T_MARKS); SAME(tokenizer, bos, T_BOS); SAME(tokenizer, whole, T_WHOLE);
SAME(tokenizer, byte_setup, T_BYTE_SETUP); SAME(tokenizer, tokenize_fn, T_TOKENIZE); SAME(tokenizer, detokenize_fn, T_DETOKENIZE); SAME(tokenizer, scores, T_SCORES); SAME(tokenizer, add_space, T_ADD_SPACE);
_Static_assert(sizeof(engine) == E_SIZE && sizeof(tokenizer) == T_SIZE, "size");
#undef SAME

// CLI diagnostics (options.c): "bare: " with non-bold red (error), orange (warning), green (success)
enum { BARE_ERR = 0, BARE_WARN = 1, BARE_OK = 2 };
int  bare_tty_color(FILE *to);
const char *bare_ansi_red(FILE *to);
const char *bare_ansi_orange(FILE *to);
const char *bare_ansi_green(FILE *to);
const char *bare_ansi_cyan(FILE *to);
const char *bare_ansi_dim(FILE *to);
const char *bare_ansi_reset(FILE *to);
void bare_msg(FILE *to, int level, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
void bare_err(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void bare_warn(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void bare_ok(FILE *to, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
int  bare_verbose(void);                                            // 0 = default, 1 = -v, 2 = -vv, 3 = -vvv
void bare_log(int level, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
_Noreturn void bare_die(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
_Noreturn void bare_fail(const char *fmt, int64_t a, int64_t b);   // ABI-compatible with ARM64 asm callers

// gguf.S
int64_t gguf_arch(const char *path, char *out, size_t cap);         // reads general.architecture; 1 on success
void *bare_alloc(size_t bytes);                                     // page-aligned anonymous mmap
void bare_fetch(int fd, const void *base, size_t bytes);            // starts threads that read a mapped file into memory; takes fd over
void bare_fetch_range(int fd, const void *base, size_t off, size_t bytes); // selective range read-ahead [off, off+bytes); takes fd over
void bare_fetch_progress(uint64_t *done, uint64_t *total);          // lock-free bytes read vs total fetch bytes
void bare_fetch_wait(void);                                         // returns when they are done

// dequant.S: universal NEON dequantization, conversion, and output scoring for all GGML types
int64_t bare_type_row_bytes(int64_t type, int64_t n_cols);          // -1 if unsupported or indivisible
void bare_dequant_row(int64_t type, const uint8_t *src, int64_t n_cols, float *dst);
void k_quant_q8_row(const float *src, int64_t n_cols, uint8_t *dst);
void k_quant_q4_row(const float *src, int64_t n_cols, uint8_t *dst);
const float *bare_to_f32(const uint8_t *src, int64_t type, int64_t n_elems);
const uint8_t *bare_to_q8(const uint8_t *src, int64_t type, int64_t cols, int64_t rows);
uint8_t *bare_to_q8_into(const uint8_t *src, int64_t type, int64_t cols, int64_t rows, uint8_t *dst);
uint8_t *bare_to_q4_into(const uint8_t *src, int64_t type, int64_t cols, int64_t rows, uint8_t *dst);
uint8_t *bare_pack_screen(const uint8_t *src, int64_t type, int64_t cols, int64_t rows, int64_t bits);
uint8_t *bare_pack_screen_at(const uint8_t *src, int64_t type, int64_t cols, int64_t rows, int64_t bits, uint8_t *out);
void bare_embed_row(const engine *e, int64_t token, float *out);
void bare_rows4(const void *e, int64_t row, float *out);
void k_row_q4_0(const uint8_t *w, size_t n, float *dst);
void k_row_q4_1(const uint8_t *w, size_t n, float *dst);
void k_row_q5_k(const uint8_t *w, size_t n, float *dst);
void k_row_q6_k(const uint8_t *w, size_t n, float *dst);
void k_row_q8_0(const uint8_t *w, size_t n, float *dst);
void k_convert_q8(const uint8_t *w, size_t n, uint8_t *out, void (*row)(const uint8_t *, size_t, float *), size_t bytes);

// tokenizer.S
void tokenizer_init(tokenizer *t);
void tokenizer_use_sp(tokenizer *t, int32_t add_space);             // installs SentencePiece BPE hooks
int32_t token_id(const tokenizer *t, const char *s, size_t len);                    // -1 when absent
int32_t split_rule(const char *pre, int32_t *whole, int *bos);                      // of tokenizer.ggml.pre: split.c
int64_t tokenize(const tokenizer *t, const char *text, size_t len, int32_t *out);   // out holds len ids
size_t detokenize(const tokenizer *t, int32_t id, char *out, size_t cap);           // raw bytes, may split UTF-8

// sample.S
void bare_penalties(engine *e, const sampling *s, const int32_t *hist, int64_t n_hist, uint32_t *mark, uint32_t stamp);
int32_t bare_sample(engine *e, const sampling *s, const int32_t *seen, int64_t n_seen, float random);

// engine.S
void bare_forward(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want);
void bare_thread(engine *e, int64_t tid);   // worker loop, never returns

void bare_finish(engine *e, const float *x, int64_t want);

// amx.S
struct amx_product {                        // a matrix product, as seen by one thread
    const uint8_t *w;                       // from k_amx_pack
    int64_t rows, cols, n;                  // rows and cols are multiples of 256
    float *out;                             // [n][stride]
    int64_t stride;
    uint8_t *work;                          // from k_amx_quant
    int64_t *next;                          // counter of rows shared by the threads
    uint8_t *tile;                          // 64 * cols bytes of this thread
};
int64_t amx_available(void);
void amx_work(const struct amx_product *p);
void k_amx_quant(const float *x, size_t cols, size_t t, size_t n, uint8_t *work);
void k_amx_columns(uint8_t *work, size_t cols, size_t job);              // after it, for 32 tokens or more
void k_amx_pack(const uint8_t *q8, size_t rb, size_t nb, uint8_t *out);  // 256 rows -> nb * AMX_BLOCK bytes

// amx_blas.S: pure-assembly Apple AMX Accelerate equivalent (zero-copy, all 20 GGML quantizations + FP32 SGEMM)
int64_t amx_fp_available(void);
void *bare_amx_fp_init(int64_t width, int64_t n_threads);
void k_amx_fp_quant(const float *x, size_t cols, size_t tok, void *ctx);
void k_amx_fp_quant_f16(const __fp16 *h, size_t cols, size_t tok, void *ctx);
void k_amx_fp_columns(void *ctx, size_t cols, size_t n, size_t job);
void bare_amx_sgemm(int64_t M, int64_t N, int64_t K, const float *A, int64_t lda,
                    const float *B, int64_t ldb, float *C, int64_t ldc);
void bare_amx_qgemm(int64_t type, const uint8_t *W, int64_t rows, int64_t cols,
                    const float *X, int64_t x_stride, int64_t n, float *C, int64_t c_stride);

// amx_ops.S: universal AMX/SME Batched FlashAttention-2 + Apple M4/M5 ARMv9 SME backend
struct amx_fa_args {
    const __fp16 *q;        // &QH[(t0 * n_head + q_head) * head_dim]
    const __fp16 *k;        // KC ring base for kv_head
    const __fp16 *v;        // VC ring base for kv_head
    float        *out;      // &OUT[t0][q_head * head_dim]
    int64_t q_stride_bytes; // n_head * head_dim * 2
    int64_t o_stride_bytes; // E_WIDTH * 4
    int64_t head_dim;       // multiple of 32, <= 768
    int64_t br;             // query tokens in tile (1..32)
    int64_t pos0;           // absolute position of token 0 in tile
    int64_t window;         // sliding window size (>= 1)
    int64_t ring;           // KV ring capacity (>= 1)
    float   scale;          // attention scale
    float   cap;            // logit softcap (0.0 = disabled)
    float   sink;           // attention sink logit (used when has_sink != 0)
    int32_t has_sink;       // 1 = initialize m=sink, l=1.0 (virtual zero-value key)
    int64_t heads;          // query heads on these k and v, each after the last in q and out; 0 = 1. heads * head_dim <= 512, or 2 heads of up to 576
};
void k_amx_flash_attn_prefill(const struct amx_fa_args *args, int64_t use_sme);
int64_t sme_available(void);
void sme_fmopa_32x32_chunk(const float *W, const float *X, int64_t kc,
                           float *C_acc, int64_t n_tok, void *unused, int32_t first_chunk);
void sme_fmopa_f16_32x32_chunk(const __fp16 *W, const __fp16 *X, int64_t kc,
                               float *C_dst, int64_t n_tok, const float *scales,
                               int64_t c_stride_bytes, int32_t first_chunk);

// kernels.S. nb = number of 32-value Q8_0 blocks, rb = bytes per weight row (34 * nb).
void k_dot_4x1(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo);
void k_r4_unpack(const uint8_t *r4, size_t rb, size_t nb, uint8_t *out);
void k_r4_mm(const uint8_t *w, size_t pair, const uint8_t *pack, size_t nb, float *out, size_t stride);
void k_r4_pack(const uint8_t *q8, size_t rb, size_t nb, uint8_t *out);   // 4 rows -> nb * R4_BLOCK bytes, nb even
void k_r4_dot1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo);
void k_mm_2x8(const uint8_t *w, size_t rb, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes);
void k_quant_row(const float *src, size_t nb, int8_t *qs, float *scales);
void k_quant_wide(const float *src, size_t nb, int8_t *hi, float *scales, int8_t *lo);
void k_quant_rotated(const float *src, size_t nb, int8_t *hi, float *scales);       // of the Walsh-Hadamard transform of every 32 values
extern int32_t bare_rotated;                                                        // a matrix of these types was loaded
void k_quant_wide_sums(const float *src, size_t nb, int8_t *hi, float *scales, int8_t *lo, float *act_sum, int32_t *sum16);
void k_quant_q8_sums(const float *src, size_t nb, int8_t *hi, float *scales, float *act_sum, int32_t *sum16);
void k_quant_pack(const float *src, size_t nb, uint8_t *codes, float *scales);
void k_dequant_row(const uint8_t *w, size_t nb, float *dst);
void k_rmsnorm(float *dst, const float *src, const float *w, size_t n);
void k_rope(float *x, const float *cos_sin);
void k_to_f16(__fp16 *dst, const float *src, size_t n);
void k_attn_scores(const __fp16 *q, const __fp16 *k, size_t n, float *out);
void k_softmax(float *x, size_t n, float scale);
void k_attn_mix(const float *a, const __fp16 *v, size_t n, float *out);
void k_swiglu(float *gate, const float *up, size_t n);
void k_sigmoid_mul(float *x, const float *g, size_t n);             // x[i] *= sigmoid(g[i]); n multiple of 8
// both leave 1 / rms in s0
void k_rmsnorm_eps(float *dst, const float *src, const float *w, size_t n, float eps);
void k_rope_interleaved(float *x, const float *cos_sin, size_t rot_dim);
void k_rope_any(float *x, const float *cos_sin, size_t rot_dim);
void k_attn_scores_any(const __fp16 *q, const __fp16 *k, size_t n, float *out, size_t head_dim);
void k_attn_mix_any(const float *a, const __fp16 *v, size_t n, float *out, size_t head_dim);
void k_add(float *x, const float *y, size_t n);
int64_t k_argmax(const float *x, size_t n);
// GDN & Gemma/universal NEON kernels (in kernels.S)
void k_conv4(const float *p0, const float *p1, const float *p2, const float *p3, const float *w, size_t n, float *out);
void k_l2norm(float *x);
void k_amx_delta_products(const float (*in)[192], float (*out)[32][160]);
void k_amx_delta_update(float *state, const float (*k)[128], const float (*e)[128]);
void k_delta(float *state, const float *q, const float *k, float *v, const float *gates, int64_t vh, int64_t s, int64_t n);
void k_rope64(float *x, const float *cos_sin);
void k_scale(float *x, size_t n, float s);
void k_mix(float *x, const float *y, size_t n, float a, float b);
void k_bf16_row(const uint16_t *src, size_t n, float *dst);
void k_bf16_dot4(const uint16_t *w, size_t rb, const float *x, size_t n, float *out, float scale);
void k_add_norm(float *x, const float *y, const float *w, size_t n, float scale);
void k_geglu(float *gate, const float *up, size_t n);
void k_softcap(float *x, size_t n, float cap);
void k_ropeh(float *x, const float *cos_sin, size_t h);
void k_attn_scoresh(const __fp16 *q, const __fp16 *k, size_t n, float *out, size_t h);
void k_attn_addh(const float *a, const __fp16 *v, size_t n, float *out, size_t h);
void k_flash_attn_gqa(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out,
                      int64_t G, int64_t head_dim, int64_t len, uint64_t ring_start,
                      float scale, float cap);
void qwen35_gates(const float *ab, float *out, int64_t heads, const float *dt, const float *a);

// quant.S
void k_q4_dot_4x1(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo);
void k_q4_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out);
void k_q4_mm_2x8(const uint8_t *w, size_t rb, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes);
void k_q4_mm_2x8_q8(const uint8_t *w, size_t rb, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes);
void k_q4_mm_4x8_q8(const uint8_t *w, size_t rb, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes);
void k_q4_1_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out);
void k_q4_1_dot_4x1_q8_pre(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, const float *act_sum);
void k_q4_1_mm_2x8_q8(const uint8_t *w, size_t rb, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes);
void k_q5_k_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out);
void k_q5_k_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows);
void k_q5_k_dot_rows_q8_pre(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows, const float *act_sum);
void k_q5_k_mm_2x8_q8(const uint8_t *w, size_t rb, const uint8_t *pack, size_t nb256, float *out, size_t stride_bytes);
void k_q4_k_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out);
void k_q4_k_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows);
void k_q4_k_dot_rows_q8_pre(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows, const float *act_sum);
void k_q4_k_mm_2x8_q8(const uint8_t *w, size_t rb, const uint8_t *pack, size_t nb256, float *out, size_t stride_bytes);
void k_q6_k_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out);
void k_q6_k_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows);
void k_q6_k_dot_rows_q8_pre(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows, const int32_t *sum16);
void k_q6_k_dot_4x1(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, const int8_t *lo);
void k_q2_k_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows);
void k_q2_k_dot_rows_q8_pre(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows, const int32_t *sum16);
void k_q3_k_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows);
void k_q3_k_dot_rows_q8_pre(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out, size_t nrows, const int32_t *sum16);
void k_q5_0_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_q5_0_dot_rows_q8_pre(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows, const float *act_sum);
void k_q5_1_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_q5_1_dot_rows_q8_pre(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows, const float *act_sum);
void k_iq4_nl_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb32, float *out);
void k_iq4_xs_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out);
void k_iq3_xxs_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows);
void k_iq3_s_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows);
void k_iq2_xxs_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows);
void k_iq2_xs_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows);
void k_iq2_s_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows);
void k_mxfp4_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb32, float *out);
void k_w4_pack(const uint8_t *q8, size_t rb, size_t nb, uint8_t *out);   // 8 rows -> nb * W4_BLOCK bytes
void k_w4_dot8(const uint8_t *w, const int8_t *qs, const float *scales, size_t nb, float *out);
void k_w2_pack(const uint8_t *q8, size_t rb, size_t nb, uint8_t *out);   // 16 rows -> 64 + nb * 128 bytes
screen_fix *screen_measure(const engine *e, int bits);
screen_fix *screen_direct(const engine *e);                 // for WANT_DIRECT, where only the rounding to fp16 is lost
screen_fix *screen_alloc(const engine *e);                  // the two halves of screen_measure: the second may run in a thread
void screen_fill(const engine *e, screen_fix *f, int bits);
// For the normalized state x, before scores that are logits times scale: what k_screen_fix needs, and the margin.
void screen_prepare(engine *e, const float *x, float scale);
void k_screen_fix(float *scores, const __fp16 *cols, const __fp16 *y, float scale);     // 64 scores
float k_quant_flat(const float *src, size_t n, int8_t *codes);
void k_w2_dot16(const uint8_t *w, size_t n, const int8_t *codes, float bias, float *out);
// Shared W2 weights, two independent inputs. rows is a multiple of 16.
void k_w2_pair(const uint8_t *w, size_t n, const int8_t *x, const int8_t *y, float bias_x, float bias_y, float *out_x, float *out_y, size_t rows);
float k_max64(const float *x);
float k_threshold(const float *x, size_t n, size_t k);

// olr.S: Online Linear Operator Recycling (OLR-W2 v2) NEON kernels
struct olr_p_desc {
    const int8_t  *P16_i8;     // [k_cap][16] int8 basis image for a 16-row group
    const float   *alpha_eff;  // [k_act] pre-scaled alpha[j] * p_scales[j] (compacted when idx != NULL)
    const int32_t *idx;        // optional [k_act] active basis indices (NULL = contiguous 0..k_act-1)
    int64_t        k_act;
};
float k_olr_project(const float *Q, int64_t k, int64_t n, const float *x, float *alpha, float *r);
void  k_olr_project_fast(const float *Q, int64_t k, int64_t n, const float *x, float *alpha, float *r);
void  k_olr_quant_r128(const float *r, int64_t nb128, int8_t *rq, float *rmeta);
void  k_olr_w2_dot16_v2(const uint8_t *w2_g128, const int8_t *rq, const float *rmeta, int64_t nb128,
                        const struct olr_p_desc *pdesc, float *out);
void  k_w4_dot8_nt(const uint8_t *w, const int8_t *qs, const float *scales, size_t nb, float *out);
void  k_w2_dot16_nt(const uint8_t *w, size_t n, const int8_t *codes, float bias, float *out);

// bare.S: .bare Apple M3 native hardware tile (all 10 precisions: B2..B16) NEON kernels
void k_b8_pack_q8(const uint8_t *q8, size_t rb, size_t nb, size_t nrows, uint8_t *out);
void k_b4_pack_q4(const uint8_t *q4, size_t rb, size_t nb, size_t nrows, uint8_t *out);
void k_b4a_pack_q4_1(const uint8_t *q41, size_t rb, size_t nb, size_t nrows, uint8_t *out);
void k_b4a_pack_q4_k(const uint8_t *q4k, size_t rb, size_t nb32, size_t nrows, uint8_t *out);
void k_quant_q4_1_row(const float *src, int64_t n_cols, uint8_t *dst);

void k_b8_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo, size_t nrows);
void k_b4_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_b4a_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_b2_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_b3_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_b4i_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_b4m_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_b5_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_b6_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void k_b16_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo, size_t nrows);

// b12.c
void k_b12_pack_row(const float *frow, int64_t nb, int r, uint8_t *tile);
void k_b12_unpack_row(const uint8_t *tile, int64_t nb, int r, float *out);
void k_b12_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo, size_t nrows);
void k_b12_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b12_unpack_f16(const uint8_t *tile, size_t rem_rows, size_t kc, __fp16 *dst);
void k_b8_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b4_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b4a_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b2_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b3_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b4i_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b4m_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b5_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b6_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void k_b16_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);

// build/gen/bk_neon.S (auto-generated by src/dsl/bkc.py from src/dsl/kernels.bk):
// Pure NEON `tbl` LUT-SIMD (zero multiplication) & progressive Split-Bitplane BP4 kernels
void  k_bp4_pack_q4(const uint8_t *q4, size_t rb, size_t nb, size_t nrows, uint8_t *out);
void  k_bp4_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void  k_bp4_h3_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void  k_bp4_h2_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void  k_bp4_unpack_f16(const uint8_t *tile, size_t nb_total, size_t kb_blk, size_t rem_rows, size_t kc_blk, __fp16 *dst);
void  k_bp4_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void  k_b2_lut_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
float k_tq2_lut_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nsb);

// simd.c & bare.S: 2D Gaussian VQ2 (2.50 bpw, 16-centroid) & VQ3 (3.50 bpw, 64-centroid) + Hardware Crypto SIMD
extern const int8_t bare_vq2_cb0[16];
extern const int8_t bare_vq2_cb1[16];
extern const int8_t bare_vq3_cb0[64];
extern const int8_t bare_vq3_cb1[64];
void     k_vq2_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void     k_vq2_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void     k_vq2_pack_row(const float *frow, int64_t nb, int r, uint8_t *tile);
void     k_vq3_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows);
void     k_vq3_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride_bytes, size_t nrows);
void     k_vq3_pack_row(const float *frow, int64_t nb, int r, uint8_t *tile);
// .bare v3 32x128 superblock tiles (B4S pre-signed, B4AS affine, VQ2S/VQ3S Hadamard-rotated 2D Gaussian VQ)
void     k_b4s_pack_row(const float *frow, int64_t nb32, int r, uint8_t *tile);
void     k_b4s_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t nrows);
void     k_b4s_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb32, float *out, size_t stride_bytes, size_t nrows);
void     k_b4as_pack_row(const float *frow, int64_t nb32, int r, uint8_t *tile);
void     k_b4as_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t nrows);
void     k_b4as_dot_32x1_pre(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t nrows, const float *act_sum);
void     k_b4as_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb32, float *out, size_t stride_bytes, size_t nrows);
void     k_vq2s_pack_row(const float *frow, int64_t nb32, int r, uint8_t *tile);
void     k_vq2s_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t nrows);       // hi, scales: k_quant_rotated
void     k_vq2s_mm_32x8(const uint8_t *w, const uint8_t *rotated, size_t nb32, float *out, size_t stride_bytes, size_t nrows);   // [8][nb32 * ROTATED_BLOCK]
void     k_vq3s_pack_row(const float *frow, int64_t nb32, int r, uint8_t *tile);
void     k_vq3s_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t nrows);
void     k_vq3s_mm_32x8(const uint8_t *w, const uint8_t *rotated, size_t nb32, float *out, size_t stride_bytes, size_t nrows);
void     k_bare_unpack_f16(int64_t type, const uint8_t *tile, size_t rem_rows, size_t kc, __fp16 *dst);
void     k_wht32(float *x, size_t n);
void     k_sha256_hw(const uint8_t *data, size_t len, uint8_t out[32]);
void     k_sha512_hw(const uint8_t *data, size_t len, uint8_t out[64]);
void     k_aes_fill(uint8_t *out, size_t bytes, uint64_t seed);
void     k_pmull_hash(const uint8_t *data, size_t len, uint64_t out[2]);
#endif
#endif
