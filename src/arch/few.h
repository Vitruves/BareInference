// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The experts of one token, or of a few: what moe.c prepares and moe.S computes.
#pragma once
#define FR_RUN     0                        // mrows
#define FR_BLOCKS  8
#define FR_RB      16
#define FR_BOTH    24
#define FR_SUMS    32
#define FR_SIZE    40
#define FP_W       0                        // mpair
#define FP_IN      24
#define FP_MID     32
#define FP_G       40
#define FP_U       48
#define FP_WEIGHT  56
#define FP_E       60
#define FP_SIZE    64
#define FP_LOG     6
#define MF_ROWS    0                        // mfew
#define MF_FF      120
#define MF_W       128
#define MF_USED    136
#define MF_PAIRS   144
#define MF_HERE    152
#define MF_G       160
#define MF_U       168
#define MF_Y       176
#define MF_M       184
#define MF_PAIR    192
#define MF_TURN    200
#define MF_GLU     208
#define MF_SAME    216
#define MF_BIAS    232
#define MF_TWIN    240
#define MF_GPU     304
#define MF_PART    312
#define MF_DONE    320
#define DOWN_RANKS 8                        // at most this many rows of 64 floats saved on the stack

#define FEW_GATED  1                        // flags of moe_few: there is a gate,
#define FEW_LIVE   2                        // some experts may still be on their way from the disk
#define FEW_SAME   4                        // two tokens that chose the same expert have it at once
#define FEW_DOWN   8                        // same rows of down for both, accumulated in each token's own order
#define FEW_PIPE   16                       // finish resident projections while the next experts are being read
#ifndef __ASSEMBLER__
#include "arch.h"
#include <stddef.h>
typedef struct { void (*run)(void); int64_t blocks, rb; void (*both)(void); int64_t sums; } mrows;   // how share_rows computes rows of a matrix for one token; the kernel for two, or NULL: kernel_both
typedef struct {                            // an expert that a token has chosen
    const uint8_t *w[3];                    // its gate, up, down
    const engine *in; engine *mid;          // the engines with the activations of its token, and with those of its hidden values
    float *g, *u;                           // [ff]
    float weight; int32_t e;
} mpair;
typedef struct {
    mrows r[3];
    int64_t ff, w, used, pairs, here;       // chosen per token; of all tokens; the first of those in turn are in memory
    float *g, *u, *y;                       // [pairs][ff] in the order of turn; [tokens][w]
    const struct amoe *m;
    mpair *pair, **turn;                    // by token and rank; in the order of the work
    void (*glu)(const struct amoe *m, mpair *p);        // NULL: u *= silu(g)
    // Experts that both tokens chose come last in turn: all of them for token 0, then in the same order for token 1. So many of those in memory,
    // and of the others
    int64_t same[2];
    const float *bias;                      // [experts][w], added to the rows of down, or NULL
    int32_t down_rank[2 * DOWN_RANKS];      // rank in token 1 for shared downs, -1 otherwise. Only with FEW_DOWN
    int64_t gpu;                            // first gpu pairs of turn are singletons whose gates and ups run on Metal
    float *part;                            // [pairs][w] resident downs in turn order, NULL when no reads are pending
    float *done[2 * DOWN_RANKS];            // by token and rank, points into part or NULL for a down still to compute
} mfew;
_Static_assert(offsetof(mfew, gpu) == MF_GPU && offsetof(mfew, part) == MF_PART && offsetof(mfew, done) == MF_DONE, "few.h");
_Static_assert(sizeof(mrows) == FR_SIZE && sizeof(mpair) == FP_SIZE && offsetof(mpair, in) == FP_IN && offsetof(mpair, weight) == FP_WEIGHT && offsetof(mpair, e) == FP_E, "few.h");
_Static_assert(offsetof(mfew, ff) == MF_FF && offsetof(mfew, here) == MF_HERE && offsetof(mfew, y) == MF_Y && offsetof(mfew, glu) == MF_GLU
               && offsetof(mrows, both) == FR_BOTH && offsetof(mfew, same) == MF_SAME && offsetof(mfew, bias) == MF_BIAS && offsetof(mfew, down_rank) == MF_TWIN, "few.h");
void arch_rows_of(engine *e, int64_t type, int64_t cols, mrows *r);         // r->run stays NULL when the format has no kernel for one token
int64_t *moe_few(engine *e, int64_t *stage, float *scratch, const mfew *f, int64_t flags);     // y = the weighted sums. Ends with a barrier
#endif
