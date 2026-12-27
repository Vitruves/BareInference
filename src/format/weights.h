// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The tensors of safetensors files and of PyTorch checkpoints: weights.c.
#pragma once
#include "json.h"

#define TYPE_CODES  -2      // packed integers: the weights of MLX
#define TYPE_OTHER  -1

typedef struct {
    const char *name;
    int64_t type;           // TYPE_F32, TYPE_F16, TYPE_BF16, or one of the above
    int nd;
    int64_t shape[4], count;        // count: of numbers
    const uint8_t *data;    // in the mapped file
} weight;

typedef struct { weight *w; int64_t n, room; } weights;

void weights_read(weights *all, const char *folder);        // every tensor of the model in this folder, sorted by name; exits when there is none
const weight *weights_find(const weights *all, const char *name);
