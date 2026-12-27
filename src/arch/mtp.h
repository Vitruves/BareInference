// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// A head that guesses tokens (MTP, multi-token prediction): its state in struct arch. arch_step in mtp.S works with it.
#pragma once
#define A_N_CTX    104                      // struct arch
#define A_NEXT     208
#define A_MTP      288
#define MT_HAS     0                        // amtp
#define MT_ON      4
#define MT_NOW     8
#define MT_LATE    12
#define MT_GUESS   20
#define MT_UNSURE  24
#define MT_ROW     32
#define MT_DONE    48
#define MT_FROM    64
#define MT_N       72
#define MT_TRIES   80
#define MT_HITS    88
#define MT_TEXT    96
#define MT_COST    104
#define MT_RIGHT   112
#define MT_SPENT   116
#define MT_WAY     120
#define MT_BEST    124
#define MT_LEFT    128
#define MT_SURE    132
#define MT_IDEA    136
#define MT_PAIR    140
#define MT_PASS    144
#define MT_ASKED   152
#define MT_HELD    160
#define MT_RATE    168
#define MT_LEVELS  8                        // how sure the head is, in so many steps

#define MTP_HEAD   1                        // passes of another kind: the head alone, with its output
#define MTP_OUTPUT 2                        // the output of a row that the last pass has computed
#define MTP_LAG    8                        // entries that the head may be behind when a pass begins
#ifndef __ASSEMBLER__
#include <stdint.h>
enum { SCREEN_SPLITS = 5 };                // CPU alone, then Metal takes 1/16, 1/8, 1/4 or 1/2
typedef struct {
    int32_t has, on, now;                   // it is loaded; it is in use; MTP_* while a pass of another kind runs
    int32_t late, take;                     // the recurrent layers have not written the last token yet, it was a guess; this pass has to
    int32_t guess;                          // the last one, -1 after it was right
    int64_t unsure;                         // 1: the last token of the next pass is a guess
    int64_t row;                            // of x: which token the output is for
    int64_t base, done, lag, from, n;       // position of the last model pass; entries of the head so far; those the model is ahead; of this pass
    int64_t tries, hits;
    int32_t *text;                          // [n_ctx + 1] the tokens by position
    // What pays depends on the text and on the machine: arch_step measures both ways and takes the better one
    float cost[2];                          // ticks of a token without guesses; of a step that asked the head, with all its tokens
    float right, spent;                     // the part of these steps that gave a second token, lately; ticks of the last one so far
    int32_t way, best, left;                // 1: with guesses. Now; what is faster; steps until it compares again
    // A guess is only computed when it is right often enough for what it costs. How often it is right when the head is that sure is
    // learned from all of them, also from those that were not computed.
    int32_t sure, idea;                     // of the last guess: the level, the token
    float pair;                             // ticks of its two tokens so far
    float pass[2];                          // ticks of a token, and of two at once, without the head
    int64_t asked, held;                    // the position of the last guess until it is known whether it was right, or 0; how many were not computed
    float rate[MT_LEVELS];                  // the part that was right at each level
    int64_t screened, gpu_rows;             // position + 1 of a pending second W2 screen, rows submitted to Metal
    int64_t screen_trials;                  // pairs tried, -1 if Metal could not take the table
    int32_t screen_split;                   // index of the current CPU/Metal split
    uint64_t screen_start, screen_cost[SCREEN_SPLITS];  // ticks including submission and wait
} amtp;
#endif
