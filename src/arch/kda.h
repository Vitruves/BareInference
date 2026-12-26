// Linear attention that learns: a matrix S per head, one row for each value and one column for each key,
//   S *= decay, S += beta (v - S k) k', out = S q.
// Kimi Delta Attention has a decay for every column, Nemochonk three (k, v, beta) per token before the query. kda.c
#pragma once
#include "recur.h"

typedef struct {
    int64_t rows, cols, steps;              // multiples of 4 and of 8; 1 or 3 updates per token
    const float *q, *k, *v, *beta, *decay;  // of the first token: [cols], steps times [cols], [rows] and [1], [cols]
    float *out;                             // [rows]
    int64_t ks, vs, bs;                     // floats between the steps
    int64_t s, ds, bt, os;                  // floats between the tokens: of q, k and v; decay; beta; out
    float scale;                            // of the result
} dnet;
void k_delta_net(float *s, const dnet *d, int64_t n);       // n tokens
