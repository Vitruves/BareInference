// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Latent attention (MLA) for all architectures of this folder: mla.c. Keys and values of a position are one short row, the
// latent, which every head expands with its own matrices. With an indexer (DSA) a token reads only some of the positions.
#pragma once
#include "indexer.h"

typedef struct {
    indexer x;                              // a key per token (pool 1), or per block of tokens:
    mat value, gate;                        // what a token gives to the key of its block, and scores, softmax over the block for each column.
    const float *ape, *pool_norm;           // value absent: the token gives its own key, and gate reads x; else both read its key
    __fp16 *raw;                            // ape [pool][dim]: added to the scores. RMSNorm of the sum, or NULL. raw [n_ctx][2 dim]
    mat qb, k, proj;                        // small queries, from what qa made or from the normalized x; keys; weights of the heads
    const float *q_norm, *q_norm_b;         // LayerNorm of x before qb, or NULL: qb reads what qa made
    const float *k_norm, *k_norm_b;         // LayerNorm of the keys. Without k_norm_b: RMSNorm
    float eps;
    const float *rope; int64_t rot;         // the first rot values of queries and keys are rotated
    int32_t interleaved;
    int32_t last;                           // the last rot values are rotated instead
    const float *grow, *grow_b;             // [heads]: queries times grow * ln(1 + pos) + grow_b, or NULL
    int32_t as_is;                          // keys are rounded to fp16 without k_hadamard before, as the reference does for Kimi
} dsa;
typedef struct {
    int64_t n_head, lora, nope, rot, hv;    // latent size; a head of queries: nope values for the latent, then rot rotated ones; its result
    mat qa, qb, kva, o;                     // queries from qa, a norm and qb, or from qb alone. kva absent: reads the cache of another layer
    mat kb, vb;                             // [lora x nope] and [hv x lora] for each head, one after the other
    mat kvb;                                // or both in one, as old files have it: keys and values are expanded then, and cached
    mat gate;                               // results times sigmoid(gate x): a row per head or one per value, or absent
    const float *qa_norm, *kva_norm, *k_norm;           // k_norm: of the rotated part of the keys, or NULL
    const float *rope;                      // table of a_rope, or NULL: nothing is rotated (Kimi)
    int32_t halves;                         // RoPE turns x[i] with x[i + rot / 2] (ROPE_NEOX), not neighbours
    float scale;                            // of the scores
    float eps;                              // of the RMSNorms, 0: that of the model
    float temp; int64_t temp_len;           // queries times 1 + temp * ln(1 + pos / temp_len) when temp is not 0
    const float *grow, *grow_b;             // [n_head], as in the indexer, or NULL
    const float *sink;                      // [n_head], as in aattn, or NULL
    int64_t row, ring, window;              // the cache: [ring][row], the latent and the rotated part, rounded up to 32
    __fp16 *cache;
    kvc full;                               // cache for kvb
    int64_t top;                            // positions that a token reads, 0: all
    dsa *own;                               // chooses them; NULL with top: the choice of the layer before holds
    const indexer *by;                      // which was this one: needed when it chooses blocks. a_mla_load sets top from own or by
} mla;
// Sizes, scale, temp and top are set by the caller, also nope = 0 or rot = 0; this reads the matrices of layer il and makes the
// cache, unless from has one to share.
void a_mla_load(arch *a, mla *l, int64_t il, int64_t q_lora, int64_t window, const mla *from);
// The indexer of layer il; rope, rot, interleaved and eps are set by the caller afterwards.
dsa *a_dsa_load(arch *a, int64_t il, int64_t q_lora);
// The table of cosines, and what multiplies the scores besides 1 / sqrt(head). log_mult as in the file, divided by unit.
const float *a_mla_rope(const arch *a, int64_t rot, float base, const float *freqs, float unit, float *scale);
// y[t] = attention of x[t]; x and y [n][n_embd], x is normalized. Ends with a barrier.
void a_mla(actx *c, const mla *l, const float *x, float *y);
