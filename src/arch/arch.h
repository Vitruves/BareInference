// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Architectures beyond the fast path of forward.S: each one is a load function and a pass written with the stages below.
// Every thread runs the whole pass. What is outside a_for and the products must be pure control flow, the same in all
// threads: helpers on the efficiency cores run it too, never get a job from a_for, and only compute rows of products.
#pragma once
#include "model.h"
#include "gfile.h"
#include "gguf.h"
#include "mtp.h"
#include <stddef.h>

typedef struct { const uint8_t *w; int64_t type, cols, rows, rb; } mat;     // in place in the file; w NULL: absent
typedef struct { const char *key; uint64_t len; uint32_t type; const uint8_t *at; } ameta;
typedef struct arch arch;

typedef struct actx {                       // one per thread
    engine *e;
    arch *a;
    int64_t tid, n, pos;                    // thread, tokens of this pass, position of the first
    int64_t want;                           // WANT_*. Not e->want: past the last barrier, that may be the next pass's already
    int64_t *stage;                         // counter of the current stage
    float *scratch;                         // of this thread: a->scratch floats
} actx;

typedef struct archdef {
    const char *names;                      // " llama mistral3 ": general.architecture, with spaces around each
    void (*load)(arch *a);                  // reads metadata and tensors, sets a->priv
    void (*pass)(actx *c);                  // a->x holds the embeddings; ends with a_output
    void (*reset)(arch *a);                 // clears recurrent state before position 0, or NULL when there is none
} archdef;

struct arch {
    engine *e; model *m; tokenizer *t; const gfile *f;
    const archdef *def;
    void *priv;
    const char *name;
    ameta *meta; int64_t n_meta;
    uint8_t *seen;                          // [tensors of the file]: a_tensor, a_mat or a_vec found it
    int64_t n_layer, n_embd, n_vocab, n_ctx, n_head, n_kv, head, n_ff, rot;    // defaults from the metadata
    float eps, embd_scale, logit_scale;     // logit_scale multiplies the last hidden state
    int64_t width;                          // widest side of any product: raised by a_mat and a_widen
    int64_t scratch;                        // floats per thread: raise in load when more is needed
    int64_t stages;                         // stages of one pass, an upper bound: raise in load (default 64 per layer)
    int64_t min_window;                     // the smallest of a_kv, 0: none
    int64_t recurrent, next;                // recurrent: positions must follow each other
    const float *out_norm, *out_norm_b;     // RMSNorm unless out_ln; out_norm NULL: no norm
    int32_t out_ln;
    int64_t out_groups;                     // of n_embd / out_groups values with an RMS each: 1, or a divisor that leaves a multiple of 16
    const float *out_b;                     // [n_vocab] added to the logits, or NULL. m->cap: their soft cap, 0 for none
    float squash[3];                        // logits s0 * sigmoid((logit + s1) / s2) unless s0 is 0
    float *x;                               // [batch][n_embd]
    int64_t batch;                          // most tokens of a pass: MAX_BATCH, or a multiple when load says so and the pass cuts them itself
    amtp mtp;                               // a head that guesses the token after the next one: mtp.h
};
_Static_assert(offsetof(arch, n_ctx) == A_N_CTX && offsetof(arch, next) == A_NEXT && offsetof(arch, mtp) == A_MTP, "mtp.h");
_Static_assert(offsetof(amtp, guess) == MT_GUESS && offsetof(amtp, row) == MT_ROW && offsetof(amtp, done) == MT_DONE && offsetof(amtp, n) == MT_N
               && offsetof(amtp, text) == MT_TEXT && offsetof(amtp, spent) == MT_SPENT && offsetof(amtp, left) == MT_LEFT
               && offsetof(amtp, sure) == MT_SURE && offsetof(amtp, idea) == MT_IDEA && offsetof(amtp, pair) == MT_PAIR && offsetof(amtp, pass) == MT_PASS
               && offsetof(amtp, asked) == MT_ASKED && offsetof(amtp, held) == MT_HELD && offsetof(amtp, rate) == MT_RATE, "mtp.h");

void a_meta(arch *a);                                                       // reads the metadata of a->f: arch_load has done it

// ---- loading. Names are formats with the layer number: a_vec(a, il, "blk.%lld.attn_norm.weight", n, 1)
int64_t a_int(const arch *a, const char *key, int64_t otherwise);           // key without "<arch>." in front
float   a_float(const arch *a, const char *key, float otherwise);
int64_t a_int_at(const arch *a, const char *key, int64_t i, int64_t otherwise);     // arrays; a scalar holds for all i
float   a_float_at(const arch *a, const char *key, int64_t i, float otherwise);
const char *a_str(const arch *a, const char *key, uint64_t *len);           // NULL when absent
const ameta *a_find(const arch *a, const char *key);
const gtensor *a_tensor(const arch *a, int64_t il, const char *fmt);
mat     a_mat(arch *a, int64_t il, const char *fmt, int64_t cols, int64_t rows, int need);
mat     a_slice(const mat *w, int64_t first_row, int64_t rows);             // of a matrix in rows (not of .bare tiles)
const float *a_vec(arch *a, int64_t il, const char *fmt, int64_t n, int need);      // as floats
void    a_check(const arch *a);                                             // refuses a file with tensors that load did not ask for
void   *a_alloc(size_t bytes);                                              // zeroed, page aligned, lives as long as the model
void    a_widen(arch *a, int64_t floats);
float  *a_batch(arch *a, int64_t floats);                                   // [MAX_BATCH][floats rounded up to 32]; stride: A_STRIDE
float  *a_wide(arch *a, int64_t floats);                                    // the same for a->batch tokens
#define A_STRIDE(floats) (((floats) + 31) & ~(int64_t)31)

// ---- stages
typedef void (*ajob)(actx *c, int64_t job, void *arg);
void a_for(actx *c, int64_t jobs, ajob fn, void *arg);                      // jobs shared by the threads, then a barrier
void a_for_nowait(actx *c, int64_t jobs, ajob fn, void *arg);
void a_barrier(actx *c);
// Work in many parts: two sets of counters by turns, one is cleared while the other is in use. Each part ends with a barrier.
typedef struct { int64_t *set[2], each, turn; } aturns;
void a_turns(actx *c, aturns *t, int64_t each);                             // the first part, with that many counters at most
void a_turn(actx *c, aturns *t);                                            // the next part
void a_turns_end(actx *c, const aturns *t);
void a_prep(actx *c, const float *src, int64_t stride, int64_t cols);       // packs the n rows of src for products; barrier
void a_prep_n(actx *c, int64_t n, const float *src, int64_t stride, int64_t cols);
void a_prep_after(actx *c, ajob first, void *arg, const float *src, int64_t stride, int64_t cols);
                                                                            // first(c, t, arg) makes row t: one stage for both
void a_mulp(actx *c, const mat *w, float *dst, int64_t stride);             // dst[t] = W * packed[t]. NO barrier
void a_mulp_n(actx *c, int64_t n, const mat *w, float *dst, int64_t stride);
void a_mulp_of(actx *c, int64_t t, const mat *w, float *dst);               // dst = W * packed[t], of FEW_TOKENS at most. NO barrier
static inline const engine *a_engine(const actx *c, int64_t t) { return t ? c->e->few + t - 1 : c->e; }     // where packed[t] of a few is
void a_mul(actx *c, const mat *w, const float *src, int64_t s, float *dst, int64_t d);      // prep + product + barrier
void a_ahead(actx *c, const mat *w);                                        // next matrix: fetched by waiting threads
void a_output(actx *c);                                                     // last norm, logits or screen, from a->x
void arch_hidden(const engine *e, const float *x, float *out);              // the last norm of a row that WANT_HIDDEN left, any model
void a_norm(actx *c, const float *src, int64_t s, float *dst, int64_t d, const float *w, int64_t n, float eps);     // RMSNorm rows

// ---- attention with a cache of fp16 keys and values
typedef struct { __fp16 *k, *v; int64_t hk, hv, n_kv, window, ring, chunk; } kvc;   // [n_kv][ring][h]. chunk: tokens only see those
                                                                                    // of their own block of that many, 0: no blocks
typedef struct { int32_t at, n; } arun;                                     // slots at to at + n - 1 of a cache
void a_kv(arch *a, kvc *c, int64_t hk, int64_t hv, int64_t n_kv, int64_t window);   // window 0: the whole context
typedef struct {
    const kvc *kv;
    int64_t n_head;
    const float *q; int64_t qs;             // [n][n_head * hk], stride qs. Changed in place by RoPE
    float *k, *v; int64_t ks, vs;           // [n][n_kv * h]; k NULL: the cache is already filled (shared caches)
    const float *rope; int64_t rot;         // table of a_rope, or NULL: no RoPE
    int32_t interleaved;                    // ROPE_NORM pairs instead of ROPE_NEOX
    float scale, cap;                       // of the scores; 0: 1 / sqrt(hk), no cap
    float *out; int64_t os;                 // [n][n_head * hv]
    int32_t all;                            // not causal: every token sees all n tokens (pos has to be 0)
    const float *sink;                      // [n_head]: a score for each head of queries whose value is zero, or NULL
    const float *fall;                      // [n_head][ring]: added to the scores of the last ring positions, the newest last, or NULL
    ajob first; void *arg;                  // first(c, t, arg) finishes row t of q, k, v before RoPE, in the same stage; or NULL
    const arun *run; const int32_t *runs; int64_t rs;       // [n][rs], [n]: the slots that each token reads, or NULL: all before it
    int32_t run_heads;                      // [n][n_kv][rs], [n][n_kv]: each head of keys has a choice of its own
} aattn;                                    // q NULL: only stores the keys and values
void a_attend(actx *c, const aattn *t);
typedef struct { int32_t type; float factor; int64_t orig_ctx; float beta_fast, beta_slow, log_mult, attn_factor; } rope_scale;
rope_scale a_rope_scale(const arch *a);
float *a_rope(const arch *a, int64_t rot, float base, const float *freqs, const rope_scale *s);     // [n_ctx][rot]

// ---- activations and small kernels that several architectures share: ops.c, vec.S
enum { A_SILU, A_GELU, A_GELU_ERF, A_RELU, A_RELU2, A_SIGMOID, A_TANH, A_SOFTPLUS };
void a_act(int32_t act, float *x, size_t n);
void k_silu(float *x, size_t n); void k_gelu(float *x, size_t n); void k_gelu_erf(float *x, size_t n); void k_relu(float *x, size_t n);
void k_relu2(float *x, size_t n); void k_sigmoid(float *x, size_t n); void k_tanh(float *x, size_t n); void k_softplus(float *x, size_t n);
void k_silu_mul(float *u, const float *g, size_t n);                       // u *= silu(g), whole vectors: rows end at a multiple of 4
void k_gelu_mul(float *u, const float *g, size_t n);
void k_relu_mul(float *u, const float *g, size_t n);
void k_silu_mul_clamped(float *u, const float *g, size_t n, const float p[5]);             // gates.S: limits before and after, and of u
void k_at_most(float *x, size_t n, float most);
void k_lerp(float *y, const float *a, const float *x, const float *f, size_t n);           // y = x + (a - x) f
void k_layernorm(float *dst, const float *src, const float *w, const float *b, size_t n, float eps);
float k_dotf(const float *a, const float *b, size_t n);
void k_axpy(float *y, const float *x, size_t n, float s);
void k_mulv(float *x, const float *y, size_t n);
// n a multiple of 16 from here on. The first three return the sum of squares of what they write.
float k_axpy_squares(float *y, const float *x, size_t n, float s);         // y += s x
float k_mulv_squares(float *x, const float *y, size_t n);                  // x *= y
float k_blend_squares(float *x, const float *y, size_t n, const float *a, const float *b, float s);    // x = a x + b s y
void k_mul_scale(float *dst, const float *x, const float *y, size_t n, float s);                       // dst = s x y
void k_mix_rows(float *out, const float *x, int64_t stride, const float *w, int64_t rows, int64_t n);  // sum of w[r] x[r], rows stride floats apart
void k_attend(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out, int64_t share, int64_t hk, int64_t hv, int64_t len,
              int64_t first, int64_t ring, float scale, float cap, const float *sink);
void k_scores(float *x, const __fp16 *q, const __fp16 *k, int64_t n, int64_t h, int64_t ahead);       // attend.S: the parts of it
float k_weights(__fp16 *w, const float *x, int64_t n, float *state, float scale);
void k_mix_tile(float *o, const __fp16 *v, const __fp16 *w, int64_t n, int64_t h, float keep);
void k_attend_run(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out, int64_t share, int64_t hk, int64_t hv, int64_t n, float scale,
                  const float *sink);       // one run, without a cap or anything to add
void k_rows(const mat *w, const float *x, float *y, float *tmp);            // y = W x within a job, for small matrices; tmp: 3 * cols + 64 floats
void k_attend_runs(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out, int64_t share, int64_t hk, int64_t hv,
                   const arun *run, int64_t runs, float scale, float cap, const float *sink, const float *near, int64_t ns, int64_t extent);
                                                                            // near [share][extent], ns apart: added to the scores of the last extent slots
void k_situ(float *u, const float *g, size_t n, float beta, float linear);  // u = beta tanh(g / beta) sigmoid(g) linear tanh(u / linear)

// ---- core
const archdef *arch_find(const char *name, int moe);     // with experts, "name+moe" comes first
// The pass for a file, or NULL for the fast path of forward.S. "name+rest" takes the files of an architecture that path knows
// but would compute wrongly: with biases it ignores, or with heads of a size it has no kernels for.
const archdef *arch_choose(const char *name, int moe, const gfile *f, int64_t n_ctx);
void arch_load(engine *e, tokenizer *t, const gfile *f, const archdef *d, int64_t n_ctx, int64_t n_threads);
double arch_step_bytes(const arch *a);
void arch_seek(engine *e, int64_t n, int64_t pos);
// The logits after one token, like model_forward for a single token with WANT_TOP, in any loop that generates text. With a head that
// guesses, a pass also computes the token that is most likely to come next; when the next call asks for that one, only its output is
// missing. The logits are the same to the last bit, whatever was guessed.
void arch_step(engine *e, int32_t token, int64_t pos);
void arch_guesses(const engine *e, const char *dim, const char *reset);     // a line about them on stderr, for -vv
extern const archdef arch_dense, arch_moe, arch_hybrid, arch_rwkv, arch_zaya, arch_raon, arch_mla, arch_hyper, arch_decide;
