// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// What the recurrent layers share. A kind of layer is a load function, the products of the packed input (*_in, no barrier
// after them), and what follows the barrier (*_out), which leaves [n][n_embd] in y and ends with a barrier.
#pragma once
#include "arch.h"
#include "vexp.h"
#include <math.h>

typedef struct { float *in, *mid, *aux; int64_t is, ms, as; } rbuf;     // of all layers: [MAX_BATCH][stride]
void rbuf_need(rbuf *b, int64_t in, int64_t mid, int64_t aux);          // while loading: the widest rows
void rbuf_alloc(rbuf *b);

// ---- a causal convolution over tokens for every channel, in place
typedef struct { const float *w, *b; float *hist; int64_t taps, ch; float *late; } tconv;     // w [taps][ch], oldest token first; hist [taps - 1][ch]
                                                                        // late: the same after the last token, when that was a guess; or NULL
void tconv_load(arch *a, tconv *v, int64_t il, const char *w, const char *b, int64_t taps, int64_t ch);
void tconv_run(const tconv *v, int64_t c0, int64_t d, float *x, int64_t stride, int64_t n, int silu);     // channels c0 to c0 + d; x is that of c0
typedef struct { const float *w, *b; float *hist, *x; int64_t cs, xs, n, taps, d, silu; const float *more; int64_t ms; float scale; } conv_run;
                                                                        // cs, xs, ms: bytes between taps, between tokens, of more
void tconv_step(const tconv *v, int64_t c0, int64_t d, float *x, int64_t stride, int64_t n, int silu, int take, int leave);
                                                                        // take: v->late counts. leave: the last token only goes into v->late
void k_conv(const conv_run *g);                                         // conv.S
void k_token_conv(const conv_run *g);                                   // taps w + scale more [n][taps], the newest first; no b, no silu

// ---- gates.S: decays and gates
void k_decays(float *o, const float *x, const float *b, const float *a, size_t n);         // o = exp(a softplus(x + b))
void k_steps(float *o, const float *x, const float *b, const float *a, size_t n);          // pairs: that, softplus(x + b)
void k_decay_softplus(float *x, const float *b, size_t n, float a);     // for a column each, n a multiple of 4: exp(a softplus(x + b)),
void k_decay_unit(float *x, const float *b, size_t n, float a);         // exp(-softplus(a (x + b))),
void k_decay_above(float *x, const float *b, size_t n, float a, float low);                // exp(low sigmoid(a (x + b)))
void k_add_silu(float *y, const float *x, const float *z, int64_t d, int64_t n, int64_t ys, int64_t xs, float skip);        // y = (y + skip x) silu(z)

// ---- kernels of recur.c: all n tokens of one head
typedef struct {                            // S = decay S + dt x B', y = S C
    float *s, *y;                           // [rows][cols], multiples of 4; [rows]
    int64_t rows, cols;
    const float *x, *B, *C, *decay, *dt;    // [rows], [cols], [cols], [1], [1] or NULL
    int64_t xs, bs, ds, ys;                 // floats between the tokens: of x; B and C; decay and dt; y
} scan;
void k_scan(const scan *g, int64_t n);
typedef struct { float *s; const float *a, *ends, *dt_b, *d; float *x; const float *z, *B, *C; int64_t as, xs, zs, st, n; } m1_run;     // as, xs, zs: bytes
void k_mamba1(const m1_run *g);                                          // mamba.S: 8 channels, n tokens; s and a [st][8]
typedef struct {                            // S = S decay, S += beta (v - S k) k', y = scale S q
    float *state, *y;                       // [d][d], d a multiple of 8, up to 256
    int64_t d;
    const float *q, *k, *v, *beta;
    int64_t s, bs, ys;                      // floats between the tokens: of q, k and v; beta; y
    float scale;
    const float *w, *end;                   // of recur.c
} delta;
void k_delta_one(const delta *g, const float *decay, int64_t ds, int64_t n);               // one decay for each token; y may be v
void k_delta_columns(const delta *g, float *q, float *k, float *decay, int64_t n);          // one for each column; all three are used up

// What the last token of a pass adds to a state of 128 x 128, when that token is a guess: the state itself has to wait until it is known to
// be right. So a wrong guess leaves nothing behind that would have to be undone.
typedef struct { float decay, pad[15], k[128], e[128]; } delta_late;
void k_delta_late(const delta *g, const float *decay, int64_t ds, int64_t n, delta_late *l, int take, int leave);        // take, leave: as for tconv_step; n may be 0

typedef struct { mat all, qkv, z, ba, b, a, out; tconv conv; const float *dt, *decay, *norm; float *s; int64_t d, kh, vh, legacy, near, a_at, b_at, sigmoid; float eps; delta_late *late; } gdn;
                                                                        // late: [vh], or NULL when no token is ever a guess
                                                                        // sigmoid: the result is gated by sigmoid(z), not silu(z) (Qwen4)
void gdn_load(arch *a, gdn *g, int64_t il, rbuf *b);
void gdn_in(actx *c, const gdn *g, const rbuf *b);
void gdn_out(actx *c, const gdn *g, const rbuf *b, float *y);
void gdn_reset(const gdn *g);
void gdn_guesses(gdn *g);                                               // while loading: the last token of a pass may be a guess (arch.mtp)

// Kimi Delta Attention: a decay for each column of the state
typedef struct { mat q, k, v, qkv, beta, fa, fb, ga, gb, more, out; tconv conv[3]; const float *dt, *a, *norm; float *s, lower, unit_eps; int32_t minus; int64_t h, d, inner; } kda;
                                                                        // more: Raon writes with sigmoid(beta + more) what it erases with sigmoid(beta)
                                                                        // lower: decay exp(lower sigmoid(+-x a)), minus for -; unit_eps: of |q|, |k|
void kda_load(arch *a, kda *g, int64_t il, rbuf *b, int64_t heads);
void kda_in(actx *c, const kda *g, const rbuf *b);
void kda_out(actx *c, const kda *g, const rbuf *b, float *y);
void kda_reset(const kda *g);

// Lightning attention of MiniMax-01: S = f S + v k', out = S q, with f fixed for each head and layer
typedef struct { mat qkv, z, out; const float *norm; float *s, *keep; int64_t h, d; } lightning;
void lightning_load(arch *a, lightning *g, int64_t il, rbuf *b);
void lightning_in(actx *c, const lightning *g, const rbuf *b);
void lightning_out(actx *c, const lightning *g, const rbuf *b, float *y);
void lightning_reset(const lightning *g);

typedef struct { mat in, out; tconv conv; const float *dt_b, *a, *d, *norm; float *s, norm_eps; int64_t inner, state, heads, groups; } mamba2;
void mamba2_load(arch *a, mamba2 *m, int64_t il, rbuf *b, int64_t at);
void mamba2_in(actx *c, const mamba2 *m, const rbuf *b, int64_t at);    // at: where its columns begin in b->in
void mamba2_out(actx *c, const mamba2 *m, const rbuf *b, int64_t at, float *y);
void mamba2_reset(const mamba2 *m);

typedef struct { mat in, x, dt, out; tconv conv; const float *dt_b, *a, *d, *dt_n, *b_n, *c_n; float *s; int64_t inner, state, rank, heads, rms; } mamba1;
void mamba1_load(arch *a, mamba1 *m, int64_t il, rbuf *b);              // heads: that of PLaMo-2, which scans as Mamba-2 does
void mamba1_in(actx *c, const mamba1 *m, const rbuf *b);
void mamba1_out(actx *c, const mamba1 *m, const rbuf *b, float *y);
void mamba1_reset(const mamba1 *m);

typedef struct { mat in, out; tconv conv; } sconv;                      // LFM2
void sconv_load(arch *a, sconv *s, int64_t il, rbuf *b);
void sconv_in(actx *c, const sconv *s, const rbuf *b);
void sconv_out(actx *c, const sconv *s, const rbuf *b, float *y);

static inline float32x4_t v_silu(float32x4_t x) { return vmulq_f32(x, v_sigmoid(x)); }
static inline float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
