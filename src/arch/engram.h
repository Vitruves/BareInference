// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// N-gram memory: the last tokens are hashed to rows of a big table in the file, which are added to the streams of
// hyper-connections (Qwen4 per-layer embeddings; the engram of DeepSeek 4.1 and Hunyuan 4). engram.c
#pragma once
#include "hc.h"

// How the tokens in front of a token go into the hash when the text begins there or something interrupts it
enum { ENGRAM_EOS, ENGRAM_BLOCK, ENGRAM_PAD };      // the first end of text replaces all older ones; the same with the pad token; only pads
typedef struct {
    int64_t grams, per_gram, heads, dim;            // 2..grams tokens, per_gram hashes for each: heads = (grams - 1) * per_gram rows
    int64_t modules, layer[16];                     // module i belongs to the layer layer[i] and has hash constants of its own
    int32_t kind;
    uint64_t *mult, *prime, *first;                 // [modules][grams], [modules][heads]: rows first + hash % prime
    int32_t *map; int64_t n_map, stop;              // token -> id in the hash, or NULL; the token that replaces
    mat table; float scale;
    int32_t *text;                                  // [n_ctx] the tokens by position
    int64_t *row;                                   // [a->batch][modules * heads]
    float *rows;                                    // [MAX_BATCH][A_STRIDE(heads * dim)] of the current module
} engram;
int     a_engram_init(arch *a, engram *g, int32_t kind);        // 0: the model has none
int64_t a_engram_module(const engram *g, int64_t il);           // of a layer, or -1
void    a_engram_open(actx *c, engram *g);                      // first in the pass: hashes, and asks the disk for the rows
void    a_engram_rows(actx *c, engram *g, int64_t module, const float *norm);   // to g->rows; norm: RMSNorm of each row, times norm [heads][dim]

// DeepSeek 4.1 and Hunyuan 4: rows -> a key for each stream and one value; x[s] += value * sigmoid(root(x[s] . key[s]))
typedef struct {
    mat kv; const float *gate, *kv_b;               // [hc][n_embd]; bias or NULL
    const float *row_norm, *gamma, *add;            // Hunyuan: x[s] += rms(value) gamma (sigmoid + add[s]); or NULL
    float eps; float *buf;
} engramix;
void a_engram_mix_load(arch *a, const engram *g, engramix *m, const hcs *h, int64_t il);
void a_engram_mix(actx *c, engram *g, int64_t module, const engramix *m, hcs *h);
float engram_gate(float dot);                       // sigmoid(sign(dot) sqrt(max(|dot|, 1e-6)))
