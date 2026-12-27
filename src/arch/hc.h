// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Hyper-connections: the residual stream is hc streams of n_embd floats, one after the other for each token. Every block
// reads one mix of them and adds its result to each with a weight of its own. hc.c
#pragma once
#include "arch.h"

typedef struct {
    int64_t hc, xs;                 // streams; hc * n_embd: floats of a token
    float *x;                       // [a->batch][xs]. A part of a long pass takes a copy of this struct with x, ss and g moved
    float *ss;                      // [a->batch] x.x of a token: who changes x outside of this file sets it again
    float *g, *up, *v;              // [a->batch][gs] of the current gate; [MAX_BATCH][xs] of the low rank kind
    int64_t gs;
    float *late;                    // [MAX_BATCH][hc], or NULL. DeepSeek 4.1: what a gate computes for reading serves the next block,
                                    // the first block reads stream 0 and the head (without a gate) uses the weights of the last one
    float eps;                      // of the RMSNorms, here and in front of the blocks
    float read_eps, write_eps, magnitude;                   // read = sigmoid + read_eps, write = magnitude * sigmoid + write_eps
    float clamp, soft_eps, sum_eps; int64_t steps, dst_first;   // Sinkhorn: k_hc_sinkhorn. dst_first: g is [src][dst]
} hcs;

// The streams start as copies of a->x. rows: the most that a gate computes (0: weights of the file only).
void a_hc_init(arch *a, hcs *h, int64_t hc, int64_t rows);
void a_hc_open(actx *c, hcs *h);

// Weights from the state itself: g = scale * fn (x / rms(x)) + base, in groups: read [hc], write [hc] and, for the manifold
// kind (DeepSeek 4, GLM 5, Xing 4), the mix of the streams [hc][hc], made doubly stochastic by Sinkhorn steps.
typedef struct { mat fn; const float *scale, *base; } hcgate;
hcgate a_hc_gate(arch *a, const hcs *h, int64_t il, const char *part, int64_t rows);    // "blk.%lld.hc_attn", "output_hc"
void a_hc_pre(actx *c, hcs *h, const hcgate *g, const float *norm, float *out);         // out = RMSNorm(sum of read[s] x[s]) * norm, or no norm
void a_hc_post(actx *c, hcs *h, const hcgate *g, const float *y);       // x[d] = write[d] y + sum of mix[d][s] x[s]
void a_hc_head(actx *c, hcs *h, const hcgate *g);                       // the last mix, to a->x. g NULL: the mean
// The same with weights of the file (Nemochonk, Metis): read [hc], write [hc], mix [hc][hc] or NULL
void a_hc_read(actx *c, hcs *h, const float *read, const float *norm, float *out);
void a_hc_write(actx *c, hcs *h, const float *write, const float *mix, const float *y);

// Low rank (Qwen4): the streams are normalized one by one, v = gamma x / rms, and the mix is gated for each channel:
//   out = mean over s of v[s] sigmoid(up silu(down v / hc))[s], then x[s] += 2 sigmoid(inject v / hc)[s] y.
typedef struct { const float *gamma; mat down, inject, up; int64_t rank; } hclow;       // inject absent: last rows of down, or none
hclow a_hcl_gate(arch *a, hcs *h, int64_t il, const char *part, int64_t rank);  // a_hc_init with rows = rank + 2 hc
void a_hcl_norm(actx *c, hcs *h, const hclow *g);                       // before the first a_hcl_pre, and when x was changed
void a_hcl_pre(actx *c, hcs *h, const hclow *g, float *out);
void a_hcl_post(actx *c, hcs *h, const float *y, const hclow *next);    // with a_hcl_norm of next in the same pass over x, or NULL

// Kernels: n is a multiple of 16
void  k_hc_read(float *out, const float *x, const float *w, int64_t hc, int64_t n);                 // sum of w[s] x[s]
float k_hc_write(float *x, const float *y, const float *w, const float *mix, int64_t hc, int64_t n);    // returns x.x after it
void  k_hc_gated(float *out, const float *v, const float *up, int64_t hc, int64_t s, int64_t n);    // mean of v[s] sigmoid(up[s]), s floats apart
void  k_hc_norm(float *v, float *x, const float *y, float w, const float *gamma, int64_t n, float eps);    // x += w y; v = gamma x / rms(x)
float k_hc_mix4(float *x, const float *y, const float *w, const float *mix, size_t n);               // k_hc_write for 4 streams with a mix
void  k_hc_sinkhorn(float *m, int64_t steps, float soft_eps, float sum_eps);                        // 4 x 4 logits, in place
