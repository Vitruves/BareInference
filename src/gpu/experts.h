// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Experts of a mixture on the GPU, for the passes of src/arch: many experts, each for the tokens that chose it, in one command buffer.
// A pair is a token and one of the experts it chose. A round is a run of pairs whose experts are in memory. experts.c
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { GX_PAIRS = 8192, GX_ROUNDS = 4 };    // most pairs of a round; rounds on their way at the same time

typedef struct {                            // a layer. The arrays are within gx_share
    int64_t cols, ff, used;                 // floats of a token, rows of gate and up, experts of a token
    int32_t type, down_type;                // formats: gate and up have the same
    const float *x; float *y;               // [token][cols]; y becomes the weighted sum over the experts
    const uint32_t *token, *pair;           // [pair] its token; [token][used] its pairs
    const float *weight; int64_t ws;        // [token][used], ws floats from one token to the next
    const float *pair_weight;               // [pair] router weight applied before SiLU (weigh_first), or NULL
    int64_t tokens;
    int add;                                // y is not empty: add to it
    const void *pool[3]; size_t pool_bytes[3];              // the memory of its experts, besides what gx_share was told to keep, or NULL
    size_t bytes[2];                        // of gate and up of an expert, of its down
} gx_layer;

const char *gpu_archive_path(char *path, size_t size);       // gpu.c, shared with the BP4 kernels
int  gx_open(void);                                         // 0: no Metal
int  gx_can(int64_t type, int64_t down_type);               // are there kernels for these formats
int  gx_share(const void *at, size_t bytes, int always);    // shows the pages of this memory to the GPU. always: every round uses it
int  gx_known(const void *p, size_t bytes);
void gx_size(int64_t cols, int64_t ff);                     // before the first layer: the largest there will be
void gx_begin(const gx_layer *l);                           // l must stay until the last gx_go of the layer
int  gx_room(int64_t pairs);                                // does an expert with so many pairs fit into the current round
void gx_add(const uint8_t *const w[3], int64_t pairs);      // an expert for the next pairs: gate, up, down
int64_t gx_go(void);                                        // starts the round, returns its number: 1, 2, ... or 0 if it is empty
int64_t gx_done(void);                                      // the last round that is over
void gx_wait(void);                                         // for all rounds
double gx_busy(void);                                       // seconds that the GPU worked
int64_t gx_working_set_max(void);                           // Metal recommendedMaxWorkingSetSize, or 0

// Exact quantized products for a few tokens, between prompt rounds. The codes and
// scales are copied before return. The weights must stay live until the wait.
enum { GX_DECODE = 16 };
typedef struct { const void *at; size_t bytes; } gx_span;
typedef struct { const uint8_t *gate, *up; int token; } gx_gate;
typedef struct { const uint8_t *hi; const float *scales; } gx_codes;
void gx_decode_size(int64_t cols, int64_t ff);  // decode without the long prompt workspace
int gx_decode_open(int64_t type);
int gx_decode_has(int64_t type);
int gx_decode_any(int64_t type);                // its rows may have any number of blocks of 32 columns, not only whole 256
int gx_matmul_add(int64_t type, const uint8_t *w, int64_t cols, int64_t rows,
                  float *dst, int64_t stride, int64_t tokens, const gx_codes *x);
void gx_matmul_flush(void);
float *gx_decode(int64_t type, gx_span pool, gx_span staging, int64_t cols, int64_t ff, int64_t count,
                 const gx_gate *gates, int64_t tokens, const gx_codes *x);  // [pair][2][ff], NULL if not submitted
void gx_decode_wait(void);

// An expert batch with the same gate/up format and width, plus an
// optional second batch for the shared expert. Output is [pair][cols].
// unit: what makes the activation of gate and up. bias: of the gate and of up, [ff] floats within gx_share, both or neither, and
// the same choice for all pairs of a batch.
enum { GX_SILU, GX_OAI, GX_UNITS };             // gate up / (1 + exp(-gate)); that of gpt-oss, MOE_OAI in moe.h
typedef struct {
    int64_t type, down, ff, count;
    int wide, unit;
    struct { const uint8_t *w[3]; int token; float weight; const float *bias[2]; } pair[GX_DECODE];
} gx_experts;
int gx_pack_open(int unit);
float *gx_project(int64_t cols, int64_t tokens, const gx_codes *x, const gx_experts *batches, int n);

// W2 scores for two inputs, before the column correction. Whole 64-row
// groups, stride in floats. A successful submission requires gx_decode_wait.
int gx_screen_pair(const uint8_t *w, int64_t cols, int64_t rows, const int8_t *x0, const int8_t *x1,
                   float bias0, float bias1, float *scores, int64_t stride);
int gx_screen_one(const uint8_t *w, int64_t cols, int64_t rows, const int8_t *x0,
                  float bias0, float *scores);
