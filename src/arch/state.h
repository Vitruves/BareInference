// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The matrices that recurrent layers learn, many tokens at once on the matrix unit: state.c. For a few tokens the loops of recur.c,
// kda.c and rwkv.c are as fast.
#pragma once
#include "kda.h"

int k_state_unit(int64_t rows, int64_t cols, int64_t writes);           // is there such a unit, and is it worth it for so many writes?
void k_scan_many(const scan *g, int64_t n);                             // what k_scan does
void k_delta_many(float *s, const dnet *d, int64_t n);                  // what k_delta_net does
typedef struct { float *s, *y; const float *w, *k, *v, *r, *a, *b; int64_t S, stride; } rwkv_state;     // a and b: [n][S], the others [n][stride]
void k_rwkv(const rwkv_state *g, int64_t n);                            // S = S w + v k' - (S a) b', y = S r. rwkv.c
void k_rwkv_many(const rwkv_state *g, int64_t n);

// state.amx.S
struct amx_tn { float *out; const float *y, *x; int64_t os, ys, xs, k, m, n, keep; };
void k_amx_tn(const struct amx_tn *p);                                  // out[i][j] = sum of y[k][i] x[k][j], or += with keep
void k_turn(float *dst, int64_t ds, const float *src, int64_t ss, int64_t rows, int64_t cols, const float *by);    // dst[c][r] = src[r][c] by[r]
