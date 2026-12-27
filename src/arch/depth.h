// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Attention over the depth: a block reads a mix of the states that earlier blocks left behind and of the current one. The
// weights come from a query that was learned: softmax of query . (x / rms(x)). Inkling 2, Kimi K3. depth.c
#pragma once
#include "arch.h"

typedef struct {
    int64_t max;                    // states that are kept; how many there are is known to the caller, it depends on the layer only
    float *x, *r;                   // [MAX_BATCH][max + 1][n_embd], 1 / rms of each; the last one in use is the current state
    float eps, scale;               // of the norm; of the scores
    int32_t raw;                    // the mix is made of the states themselves, not of the normalized ones
} depth;
void a_depth_init(arch *a, depth *d, int64_t max);
void a_depth_push(actx *c, const depth *d, int64_t at, const float *x);     // x [n][n_embd] becomes state number at
void a_depth_copy(actx *c, const depth *to, const depth *from, int64_t n);  // the first n states
// Mixes of states first to first + n - 1 and of cur, one for each of the nq queries q [nq][n_embd]: out[j] [n][n_embd], then
// RMSNorm(out[j]) * norm[j] where norm and norm[j] are not NULL (with the eps of the architecture).
void a_depth_mix(actx *c, const depth *d, int64_t first, int64_t n, const float *cur, const float *q, int64_t nq, const float *const *norm, float *const *out);
