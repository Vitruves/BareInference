// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Sparse attention of MiniMax M3: each head of keys has a small query of its own that scores the small keys of all earlier tokens.
// Tokens lie in blocks; the best score of a block stands for it, and the head reads only the best blocks. msa.c
#pragma once
#include "arch.h"

typedef struct {
    mat q, k;                               // the small queries of all heads, and the one small key; q.w NULL: attention reads everything
    const float *qn, *kn;                   // [dim]
    int64_t heads, dim, block, top, local;  // tokens of a block; blocks that a head reads, among them always its last `local` ones
    __fp16 *key;                            // [n_ctx][dim]
} amsa;
void a_msa_load(arch *a, amsa *m, int64_t il);
// After the packing of what queries and keys are made of: the two products. No barrier.
void a_msa_mulp(actx *c, const amsa *m);
// Stores the small keys and chooses: sets run, runs, rs and run_heads of g, unless every token reads everything.
void a_msa_choose(actx *c, const amsa *m, aattn *g);
void k_best_of_blocks(float *best, int64_t bs, const float *q, int64_t heads, const __fp16 *key, int64_t dim, int64_t block, int64_t n);   // msa.c
