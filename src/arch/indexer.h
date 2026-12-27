// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The choice of sparse attention: a token reads only those blocks of earlier tokens whose keys fit its small queries best,
// and the tokens of the block that is not complete yet. indexer.c
#pragma once
#include "arch.h"

typedef struct {
    int64_t heads, dim;                     // of the queries; one key per block
    int64_t pool, top;                      // tokens of a block; blocks that a token reads
    int32_t no_tail;                        // the tokens after the last whole block are not read
    int32_t late;                           // a token never chooses its own block, not even as the last of it: it is read up to the token
    __fp16 *key;                            // [n_ctx / pool][dim], written by the architecture when a block is complete
    void (*edit)(const actx *c, int64_t t, float *score, int64_t blocks, void *arg); void *arg;    // sees and may change the scores of
                                            // token t before the choice, or NULL. A block that must not be chosen gets PICK_NEVER
} indexer;
#define PICK_NEVER -1e30f
typedef struct { arun *run; int32_t *runs; int64_t rs; float *score; } picks;      // for aattn: [MAX_BATCH][rs], shared by the layers
void a_picks(arch *a, const indexer *x, picks *p);          // while loading: room for the choice of this indexer
// score = scale * sum over the heads of w max(q . key, 0); w [n][heads] or NULL. The keys of all blocks that end in this pass
// have to be there. Returns 0 when every token reads everything before it: nothing was scored, attention is dense.
int a_pick(actx *c, const indexer *x, picks *p, const float *q, int64_t qs, const float *w, int64_t ws, float scale);
static inline int a_pick_all(const actx *c, const indexer *x) { return !x->no_tail && (c->pos + c->n - (x->late != 0)) / x->pool <= x->top; }

void  k_index_score(float *out, const float *q, const float *w, int64_t heads, const __fp16 *key, int64_t dim, int64_t blocks);    // dim: multiple of 16
void  k_pool(float *out, const float *const *v, const float *const *s, int64_t rows, int64_t n);   // sum over the rows of softmax(s) v, for each column
void  k_hadamard(float *x, int64_t n);   // orthonormal Walsh-Hadamard transform, in blocks of the largest power of two that divides n
float k_kth(const float *x, int64_t n, int64_t k, float *room);     // the k-th largest value, 1 <= k <= n; room for n floats
