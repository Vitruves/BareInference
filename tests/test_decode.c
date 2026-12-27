// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The quantized projections for generation must match the one-token CPU kernels
// exactly, including with a different token in each pair and small FP16 scales.
#include "bare.h"
#include "arch.h"
#include "experts.h"
#include "gguf.h"
#include <stdio.h>
#include <string.h>

static uint32_t seed = 41;
static uint32_t next(void) { seed = seed * 1664525u + 1013904223u; return seed >> 8; }
typedef void rows_fn(const uint8_t *, size_t, const int8_t *, const float *, size_t, float *, size_t);
enum { COLS = 2048, FF = 512, BLOCKS = COLS / 256, PAIRS = GX_DECODE };

// Submit a suffix like the one Metal shares with the CPU on large vocabularies.
static int screen_pair(uint8_t *pool, const int8_t *x, const int8_t *y) {
    enum { ROWS = 256, STRIDE = 320, FIRST = STRIDE - ROWS, RB = COLS / 4 + 4 };
    const float bx = 1.5f, by = -25.5f;
    float ref[2 * STRIDE] = {0}, cpu[2 * STRIDE] = {0};
    float *out = bare_alloc(sizeof ref);
    uint8_t *w = pool + FIRST * RB;
    for (int i = 0; i < ROWS; i += 16) {
        uint8_t *tile = w + i * RB;
        for (int j = 0; j < 16; j++) {
            float scale = (1 + next() % 8192) * 1.23e-6f;
            memcpy(tile + j * 4, &scale, 4);
        }
        for (int j = 64; j < 16 * RB; j++) tile[j] = (uint8_t)next();
        k_w2_dot16_nt(tile, COLS, x, bx, ref + FIRST + i);
        k_w2_dot16_nt(tile, COLS, y, by, ref + STRIDE + FIRST + i);
    }
    // Alternate suffix sizes using the original registration. CPU and
    // Metal write disjoint rows of both scores, just as in a_output.
    const int suffix[] = {ROWS, ROWS / 4, ROWS / 2, ROWS};
    k_w2_pair(w, COLS, x, y, bx, by, cpu + FIRST, cpu + STRIDE + FIRST, ROWS);
    for (size_t t = 0; t < sizeof suffix / sizeof *suffix; t++) {
        int n = suffix[t], first = STRIDE - n;
        memset(out, 0, sizeof ref);
        if (!gx_screen_pair(pool + first * RB, COLS, n, x, y, bx, by, out + first, STRIDE)) {
            fprintf(stderr, "no Metal dispatch for W2 pair\n");
            return 1;
        }
        if (n < ROWS) k_w2_pair(w, COLS, x, y, bx, by, out + FIRST, out + STRIDE + FIRST, ROWS - n);
        gx_decode_wait();
        for (int i = 0; i < 2 * STRIDE; i++) {
            if (memcmp(ref + i, cpu + i, 4) || memcmp(ref + i, out + i, 4)) {
                fprintf(stderr, "W2 suffix %d score %d: single %a pair %a hybrid %a\n", n, i, ref[i], cpu[i], out[i]);
                return 1;
            }
        }
    }
    printf("W2 pairs identical\n");
    return 0;
}

static void q4_rows(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows) {
    for (size_t r = 0; r < rows; r += 4) {
        if (rb == nb * 144) k_q4_dot_4x1_q8(w + r * rb, rb, hi, scales, nb * 8, out + r);
        else k_q4_1_dot_4x1_q8(w + r * rb, rb, hi, scales, nb * 8, out + r);
    }
}

static void mx_rows(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t rows) {
    for (size_t r = 0; r < rows; r += 4) k_mxfp4_dot_4x1_q8(w + r * rb, rb, hi, scales, nb32, out + r);
}
// MXFP4 has blocks of 32 columns, so its rows end anywhere: every number of blocks past the last 256 columns, of the input and
// of the hidden values, with the biases and the unit of gpt-oss, pairs of both tokens on the same expert, and a router weight.
static int mxfp4(uint8_t *pool, const gx_codes *x) {
    if (!gx_decode_open(TYPE_MXFP4) || !gx_pack_open(GX_OAI)) { fprintf(stderr, "no GPU pipeline for MXFP4\n"); return 1; }
    float *bias = bare_alloc(2 * PAIRS * FF * 4);
    if (!gx_share(bias, 2 * PAIRS * FF * 4, 0)) return 1;
    for (int i = 0; i < 2 * PAIRS * FF; i++) bias[i] = ((int)(next() % 4001) - 2000) * 1e-3f;
    for (int tail = 0; tail < 8; tail++) {
        int cols = 1024 + 32 * tail, ff = 256 + 32 * (tail * 3 % 8), rb = cols / 32 * 17, db = ff / 32 * 17;
        size_t in = (size_t)ff * rb, each = 2 * in + (size_t)cols * db;
        for (size_t i = 0; i < PAIRS * each; i++) pool[i] = i % 17 ? (uint8_t)next() : (uint8_t)(121 + next() % 6);
        for (int n = 1; n <= PAIRS; n *= 2) for (int unit = GX_SILU; unit < GX_UNITS; unit++) {
            gx_experts batch = {.type = TYPE_MXFP4, .down = TYPE_MXFP4, .ff = ff, .count = n, .unit = unit};
            int tokens = n == 1 ? 1 : 2;
            for (int i = 0; i < n; i++) {
                const uint8_t *w = pool + (i & 2 ? i & ~1 : i) * each;      // every other two pairs: one expert for both tokens
                batch.pair[i].token = i & (tokens - 1);
                batch.pair[i].weight = i & 4 ? 0.4375f : 1.f;
                batch.pair[i].w[0] = w; batch.pair[i].w[1] = w + in; batch.pair[i].w[2] = w + 2 * in;
                if (unit == GX_OAI || tail & 1) { batch.pair[i].bias[0] = bias + 2 * i * FF; batch.pair[i].bias[1] = bias + (2 * i + 1) * FF; }
            }
            float *out = gx_project(cols, tokens, x, &batch, 1);
            if (!out) { fprintf(stderr, "no projection for MXFP4, %d columns, %d rows\n", cols, ff); return 1; }
            gx_decode_wait();
            for (int i = 0; i < n; i++) {
                float gate[FF], up[FF], ref[COLS], d[FF / 32], sum[FF / 32];
                int8_t q[FF];
                int32_t sums[FF / 16];
                int t = batch.pair[i].token;
                mx_rows(batch.pair[i].w[0], (size_t)rb, (const int8_t *)x[t].hi, x[t].scales, (size_t)cols / 32, gate, (size_t)ff);
                mx_rows(batch.pair[i].w[1], (size_t)rb, (const int8_t *)x[t].hi, x[t].scales, (size_t)cols / 32, up, (size_t)ff);
                if (batch.pair[i].bias[0]) { k_axpy(gate, batch.pair[i].bias[0], (size_t)ff, 1.0f); k_axpy(up, batch.pair[i].bias[1], (size_t)ff, 1.0f); }
                for (int r = 0; r < ff; r++) { gate[r] *= batch.pair[i].weight; up[r] *= batch.pair[i].weight; }
                if (unit == GX_OAI) k_silu_mul_clamped(up, gate, (size_t)ff, (float[5]){7.0f, 1.702f, __builtin_inff(), 7.0f, 1.0f});
                else k_silu_mul(up, gate, (size_t)ff);
                k_quant_q8_sums(up, (size_t)ff / 32, q, d, sum, sums);
                mx_rows(batch.pair[i].w[2], (size_t)db, q, d, (size_t)ff / 32, ref, (size_t)cols);
                for (int j = 0; j < cols; j++) if (memcmp(ref + j, out + i * cols + j, 4)) {
                    fprintf(stderr, "MXFP4 %d columns, %d rows, unit %d, %d pairs, projection %d row %d: CPU %a GPU %a\n", cols, ff, unit, n, i, j, ref[j], out[i * cols + j]);
                    return 1;
                }
            }
        }
        printf("type %d, %4d columns, %3d rows identical\n", TYPE_MXFP4, cols, ff);
    }
    return 0;
}

int main(void) {
    const struct { int type, bytes; rows_fn *rows; } formats[] = {
        {TYPE_Q4_0, 144, q4_rows}, {TYPE_Q4_1, 160, q4_rows},
        {TYPE_Q4_K, 144, k_q4_k_dot_rows_q8}, {TYPE_Q5_K, 176, k_q5_k_dot_rows_q8}, {TYPE_Q6_K, 210, k_q6_k_dot_rows_q8},
        {TYPE_IQ2_S, 82, k_iq2_s_dot_rows_q8}, {TYPE_IQ3_XXS, 98, k_iq3_xxs_dot_rows_q8}, {TYPE_IQ3_S, 110, k_iq3_s_dot_rows_q8}};
    if (!gx_pack_open(GX_SILU)) { fprintf(stderr, "Metal unavailable\n"); return 1; }
    size_t bytes = 2 * PAIRS * FF * BLOCKS * 210;
    uint8_t *pool = bare_alloc(bytes);
    uint8_t *staging = bare_alloc(bytes);
    if (!gx_share(pool, bytes, 0) || !gx_share(staging, bytes, 0)) return 1;
    gx_size(COLS, FF);
    gx_gate g[PAIRS];
    uint8_t hi[2][COLS];
    float scale[2][COLS / 32];
    gx_codes x[2] = {{hi[0], scale[0]}, {hi[1], scale[1]}};
    for (int t = 0; t < 2; t++) {
        for (int i = 0; i < COLS; i++) hi[t][i] = (uint8_t)(next() % 255 - 127);
        for (int i = 0; i < COLS / 32; i++) scale[t][i] = (next() % 10000 + 1) * 1.13e-6f;
    }
    for (int k = 0; k < (int)(sizeof formats / sizeof *formats); k++) {
        int type = formats[k].type, block = formats[k].bytes, rb = BLOCKS * block;
        if (!gx_decode_open(type)) { fprintf(stderr, "no GPU pipeline for type %d\n", type); return 1; }
        for (int i = 0; i < 2 * PAIRS * FF * BLOCKS; i++) {
            uint8_t *p = pool + i * block;
            __fp16 d = (__fp16)((1 + next() % 8192) * 0x1p-24f);
            for (int j = 0; j < block; j++) p[j] = (uint8_t)next();
            int parts = type == TYPE_Q4_0 || type == TYPE_Q4_1 ? 8 : 1;
            for (int j = 0; j < parts; j++, p += block / parts) {
                memcpy(type == TYPE_Q6_K ? p + 208 : p, &d, 2);
                if (type == TYPE_Q4_1 || type == TYPE_Q4_K || type == TYPE_Q5_K) {
                    __fp16 m = (__fp16)(-(int)(1 + next() % 8192) * 0x1p-24f);
                    memcpy(p + 2, &m, 2);
                }
            }
        }
        for (int n = 1; n <= PAIRS; n *= 2) {
            for (int i = 0; i < n; i++) {
                uint8_t *w = pool + i * 2 * rb * FF;
                if (i & 1) {
                    uint8_t *copy = staging + (PAIRS - i) * 2 * rb * FF;
                    memcpy(copy, w, 2 * rb * FF);
                    w = copy;
                }
                g[i] = (gx_gate){w, w + rb * FF, i & 1};
            }
            float *out = gx_decode(type, (gx_span){pool, bytes}, (gx_span){staging, bytes}, COLS, FF, n, g, n == 1 ? 1 : 2, x);
            if (!out) { fprintf(stderr, "no dispatch for type %d\n", type); return 1; }
            gx_decode_wait();
            for (int i = 0; i < 2 * n; i++) {
                float ref[FF];
                int t = g[i / 2].token;
                formats[k].rows(pool + i * rb * FF, rb, (const int8_t *)hi[t], scale[t], BLOCKS, ref, FF);
                if (memcmp(ref, out + i * FF, sizeof ref)) for (int j = 0; j < FF; j++)
                    if (memcmp(ref + j, out + i * FF + j, 4)) {
                        fprintf(stderr, "type %d product %d row %d: CPU %a GPU %a\n", type, i, j, ref[j], out[i * FF + j]);
                        return 1;
                    }
            }
            // Exercise the complete command, including both quantizers
            // and the router weight applied before SiLU on top-1 models.
            gx_experts batch[2] = {0};
            for (int j = 0; j < 2; j++) {
                gx_experts *b = batch + j;
                b->type = b->down = type;
                b->ff = FF; b->count = n; b->wide = j;
                for (int i = 0; i < n; i++) {
                    b->pair[i].token = g[i].token;
                    b->pair[i].weight = j ? 1.f : 0.4375f;
                    b->pair[i].w[0] = g[i].gate;
                    b->pair[i].w[1] = g[i].up;
                    b->pair[i].w[2] = g[i].gate;  // same bytes, COLS rows of FF columns
                }
            }
            out = gx_project(COLS, n == 1 ? 1 : 2, x, batch, 2);
            if (!out) { fprintf(stderr, "no complete projection for type %d\n", type); return 1; }
            gx_decode_wait();
            for (int i = 0; i < n; i++) for (int j = 0; j < 2; j++) {
                float gate[FF], up[FF], ref[COLS], d[FF / 32], sum[FF / 32];
                int8_t q[FF], lo[FF];
                int32_t sums[FF / 16];
                int t = g[i].token;
                formats[k].rows(g[i].gate, rb, (const int8_t *)hi[t], scale[t], BLOCKS, gate, FF);
                formats[k].rows(g[i].up, rb, (const int8_t *)hi[t], scale[t], BLOCKS, up, FF);
                if (!j) for (int r = 0; r < FF; r++) { gate[r] *= 0.4375f; up[r] *= 0.4375f; }
                k_silu_mul(up, gate, FF);
                if (j) k_quant_wide(up, FF / 32, q, d, lo);
                else k_quant_q8_sums(up, FF / 32, q, d, sum, sums);
                formats[k].rows(g[i].gate, block * (FF / 256), q, d, FF / 256, ref, COLS);
                if (memcmp(ref, out + (j * n + i) * COLS, sizeof ref)) {
                    fprintf(stderr, "type %d, projection %d, wide %d differs\n", type, i, j);
                    return 1;
                }
            }
            printf("type %d, %2d pairs identical\n", type, n);
        }
    }
    if (mxfp4(pool, x)) return 1;
    return screen_pair(pool, (const int8_t *)hi[0], (const int8_t *)hi[1]);
}
