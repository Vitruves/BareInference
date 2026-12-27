// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// A folder with config.json, tokenizer.json and weights, as PyTorch and MLX models come: hub.c.
#pragma once
#include "gfile.h"

typedef struct source {             // where the rows of a tensor come from, instead of the file
    const uint8_t *data;
    int64_t type, cols, rows, row;  // row: its bytes
    int64_t heads;                  // not 0: the two halves of each head are to be interleaved, as GGUF has them for Llama
    int64_t keys, values, size;     // keys not 0: the value heads, each of size rows, stand together by key head and are to go round the key heads, as
    int64_t first;                  // GGUF has them for Qwen3.5. first: the rows before them; -1 when the heads are columns
    float plus;                     // added to every number
    int bits, group;                // not 0: codes of MLX, one scale and bias for each group of columns
    const uint8_t *scales, *biases;
    int64_t side;                   // their type
} source;

void hub_open(gfile *f, const char *folder, int64_t mode);              // f as if it were a GGUF file; f->from has the sources
void source_row(const source *s, int64_t r, int64_t type, uint8_t *out);        // row r as this ggml type
