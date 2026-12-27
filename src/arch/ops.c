// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Small kernels that several architectures share.
#include "arch.h"
#include "vexp.h"
#include <math.h>

void a_act(int32_t act, float *x, size_t n) {
    static void (*const f[])(float *, size_t) = {[A_SILU] = k_silu, [A_GELU] = k_gelu, [A_GELU_ERF] = k_gelu_erf, [A_RELU] = k_relu, [A_RELU2] = k_relu2,
                                                 [A_SIGMOID] = k_sigmoid, [A_TANH] = k_tanh, [A_SOFTPLUS] = k_softplus};
    f[act](x, n);
}

// ---------------------------------------------------------------- attention for any size of heads

// The heads of queries q[share][hk] that read the same keys and values, positions first to first + len - 1 of a ring, in tiles with a
// running softmax: the highest score so far, and the sum of exp(score - highest). A sink is a score whose value is zero: the
// softmax starts from it instead of from nothing. k_flash_attn_gqa does the same for heads of one size in multiples of 32 without
// sinks. The runs are for sparse attention: a tile is filled from as many of them as it takes.
void k_attend_runs(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out, int64_t share, int64_t hk, int64_t hv,
                   const arun *run, int64_t runs, float scale, float cap, const float *sink, const float *near, int64_t ns, int64_t extent) {
    enum { TILE = 32 };
    while (runs > 1 && !run[runs - 1].n) runs--;            // a ring that has not come round yet
    if (runs == 1 && run->n > 0 && !(cap > 0) && !near && !(hv & 7)) {
        k_attend_run(q, k + run->at * hk, v + run->at * hv, out, share, hk, hv, run->n, scale, sink);
        return;
    }
    float state[share][2], x[TILE + 4];
    int64_t before = -extent, ahead = hk == hv ? (const char *)v - (const char *)k : 0;     // slots until those with something to add: 0 or less from there on
    for (int64_t r = 0; r < runs; r++) before += run[r].n;
    __fp16 w[TILE];
    arun part[TILE];
    for (int64_t s = 0; s < share; s++) { state[s][0] = sink ? sink[s] : -INFINITY; state[s][1] = sink ? 1.0f : 0.0f; }
    memset(out, 0, (size_t)(share * hv) * 4);
    for (int64_t r = 0, used = 0; r < runs;) {
        int64_t n = 0, parts = 0;
        while (n < TILE && r < runs) {
            int64_t m = run[r].n - used < TILE - n ? run[r].n - used : TILE - n;
            if (m) part[parts++] = (arun){run[r].at + (int32_t)used, (int32_t)m};
            n += m; used += m;
            if (used == run[r].n) { r++; used = 0; }
        }
        if (!n) break;
        int64_t up = (n + 15) & ~(int64_t)15;
        for (int64_t s = 0; s < share; s++) {           // the tile stays in the first cache for all of the heads
            int64_t t = 0;
            float f = scale;
            for (int64_t i = 0; i < parts; t += part[i++].n) k_scores(x + t, q + s * hk, k + part[i].at * hk, part[i].n, hk, ahead);
            for (; t < up; t++) x[t] = -INFINITY;
            if (cap > 0) {
                for (t = 0; t < up; t += 4) {
                    float32x4_t y = vld1q_f32(x + t);
                    vst1q_f32(x + t, vbslq_f32(vceqq_f32(y, VF(-INFINITY)), y, vmulq_n_f32(v_tanh(vmulq_n_f32(y, f / cap)), cap)));
                }
                f = 1;
            }
            if (near && before < n) {
                for (t = 0; t < n; t++) x[t] = x[t] * f + (t >= before ? near[s * ns + t - before] : 0);
                f = 1;
            }
            float keep = k_weights(w, x, up, state[s], f);
            t = 0;
            for (int64_t i = 0; i < parts; t += part[i++].n, keep = 1) k_mix_tile(out + s * hv, v + part[i].at * hv, w + t, part[i].n, hv, keep);
        }
        before -= n;
    }
    for (int64_t s = 0; s < share; s++) { float f = 1.0f / state[s][1]; for (int64_t i = 0; i < hv; i++) out[s * hv + i] *= f; }
}

// The product of a small matrix by one thread, inside a job: as part of a longer job it costs no barrier.
void k_rows(const mat *w, const float *x, float *y, float *tmp) {
    size_t c = (size_t)w->cols, rb = (size_t)w->rb, nb = c / 32, k = c / 256, nr = (size_t)w->rows;
    int64_t j = 0, fast = w->rows & ~(int64_t)3;
    const uint8_t *p = w->w;
    float *scales = tmp + c;
    int8_t *hi = (int8_t *)tmp, *lo = hi + 2 * c;
    if (!(c & 31)) {
        if (w->type == TYPE_Q8_0) {
            k_quant_wide(x, nb, hi, scales, lo);
            for (; j < fast; j += 4) k_dot_4x1(p + (size_t)j * rb, rb, hi, scales, nb, y + j, lo);
        } else if (w->type == TYPE_BF16) {
            for (; j < fast; j += 4) k_bf16_dot4((const uint16_t *)(const void *)(p + (size_t)j * rb), rb, x, c, y + j, 1.0f);
        } else if (w->type == TYPE_Q4_0 || w->type == TYPE_Q4_1 || w->type == TYPE_Q5_0 || w->type == TYPE_Q5_1 ||
                   w->type == TYPE_IQ4_NL || w->type == TYPE_MXFP4 ||
                   (!(c & 255) && (w->type == TYPE_Q4_K || w->type == TYPE_Q5_K || w->type == TYPE_Q6_K ||
                                   w->type == TYPE_Q2_K || w->type == TYPE_Q3_K || w->type == TYPE_IQ2_XXS ||
                                   w->type == TYPE_IQ2_XS || w->type == TYPE_IQ2_S || w->type == TYPE_IQ3_XXS ||
                                   w->type == TYPE_IQ3_S || w->type == TYPE_IQ4_XS))) {
            k_quant_row(x, nb, hi, scales);
            if (w->type == TYPE_Q4_0) { for (; j < fast; j += 4) k_q4_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, nb, y + j); }
            else if (w->type == TYPE_Q4_1) { for (; j < fast; j += 4) k_q4_1_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, nb, y + j); }
            else if (w->type == TYPE_Q5_0) { k_q5_0_dot_rows_q8(p, rb, hi, scales, nb, y, nr); j = w->rows; }
            else if (w->type == TYPE_Q5_1) { k_q5_1_dot_rows_q8(p, rb, hi, scales, nb, y, nr); j = w->rows; }
            else if (w->type == TYPE_Q4_K) { k_q4_k_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_Q5_K) { k_q5_k_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_Q6_K) { k_q6_k_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_Q2_K) { k_q2_k_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_Q3_K) { k_q3_k_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_IQ2_XXS) { k_iq2_xxs_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_IQ2_XS) { k_iq2_xs_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_IQ2_S) { k_iq2_s_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_IQ4_NL) { for (; j < fast; j += 4) k_iq4_nl_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, nb, y + j); }
            else if (w->type == TYPE_IQ4_XS) { for (; j < fast; j += 4) k_iq4_xs_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, k, y + j); }
            else if (w->type == TYPE_IQ3_XXS) { k_iq3_xxs_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_IQ3_S) { k_iq3_s_dot_rows_q8(p, rb, hi, scales, k, y, nr); j = w->rows; }
            else if (w->type == TYPE_MXFP4) { for (; j < fast; j += 4) k_mxfp4_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, nb, y + j); }
        }
    }
    for (; j < w->rows; j++) {
        if (w->type == TYPE_F32) { y[j] = k_dotf((const float *)(const void *)(p + (size_t)j * rb), x, c); continue; }
        bare_dequant_row(w->type, p + (size_t)j * rb, (int64_t)c, tmp);
        y[j] = k_dotf(tmp, x, c);
    }
}
void k_attend(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out, int64_t share, int64_t hk, int64_t hv, int64_t len,
              int64_t first, int64_t ring, float scale, float cap, const float *sink) {
    int64_t n = len < ring - first ? len : ring - first;
    k_attend_runs(q, k, v, out, share, hk, hv, (arun[2]){{(int32_t)first, (int32_t)n}, {0, (int32_t)(len - n)}}, 2, scale, cap, sink, NULL, 0, 0);
}
