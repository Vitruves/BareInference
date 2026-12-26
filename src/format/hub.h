// A folder with config.json, tokenizer.json and weights, as PyTorch and MLX models come: hub.c.
#pragma once
#include "gfile.h"

typedef struct source {             // where the rows of a tensor come from, instead of the file
    const uint8_t *data;
    int64_t type, cols, rows, row;  // row: its bytes
    int64_t heads;                  // not 0: the two halves of each head are to be interleaved, as GGUF has them for Llama
    float plus;                     // added to every number
    int bits, group;                // not 0: codes of MLX, one scale and bias for each group of columns
    const uint8_t *scales, *biases;
    int64_t side;                   // their type
} source;

void hub_open(gfile *f, const char *folder, int64_t mode);              // f as if it were a GGUF file; f->from has the sources
void source_row(const source *s, int64_t r, int64_t type, uint8_t *out);        // row r as this ggml type
