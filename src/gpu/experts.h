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
    int64_t tokens;
    int add;                                // y is not empty: add to it
    const void *pool[3]; size_t pool_bytes[3];              // the memory of its experts, besides what gx_share was told to keep, or NULL
    size_t bytes[2];                        // of gate and up of an expert, of its down
} gx_layer;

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
