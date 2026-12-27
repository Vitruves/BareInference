// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The choice of sparse attention: indexer.h
#include "indexer.h"
#include <arm_neon.h>
#include "vexp.h"
#include <math.h>

// out[i] = sum over the rows of softmax(s[.][i]) v[.][i]. Column by column, so that sums stay in registers.
void k_pool(float *out, const float *const *v, const float *const *s, int64_t rows, int64_t n) {
    for (int64_t i = 0; i < n; i += 16) {
        float32x4x4_t m = vld1q_f32_x4(s[0] + i);
        for (int64_t r = 1; r < rows; r++) { float32x4x4_t x = vld1q_f32_x4(s[r] + i); for (int k = 0; k < 4; k++) m.val[k] = vmaxq_f32(m.val[k], x.val[k]); }
        float32x4_t all[4] = {VF(0), VF(0), VF(0), VF(0)}, sum[4] = {all[0], all[0], all[0], all[0]};
        for (int64_t r = 0; r < rows; r++) {
            float32x4x4_t x = vld1q_f32_x4(s[r] + i), y = vld1q_f32_x4(v[r] + i);
            for (int k = 0; k < 4; k++) { float32x4_t e = v_exp(vsubq_f32(x.val[k], m.val[k])); all[k] = vaddq_f32(all[k], e); sum[k] = vfmaq_f32(sum[k], e, y.val[k]); }
        }
        for (int k = 0; k < 4; k++) vst1q_f32(out + i + 4 * k, vdivq_f32(sum[k], all[k]));
    }
}

// The keys are widened once for up to 4 heads. Queries stay floats: the choice should not depend on their rounding.
static inline __attribute__((always_inline)) void score_heads(float *out, const float *q, const float *w, int h, const __fp16 *key, int64_t dim, int64_t blocks) {
    float32x4_t vw = {w[0], h > 1 ? w[1] : 0, h > 2 ? w[2] : 0, h > 3 ? w[3] : 0}, zero = vdupq_n_f32(0);
    for (int64_t b = 0; b < blocks; b++, key += dim) {
        float32x4_t s[4][4];
        for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) s[j][k] = zero;
        for (int64_t i = 0; i < dim; i += 16) {
            float16x8_t a = vld1q_f16(key + i), c = vld1q_f16(key + i + 8);
            float32x4_t k0 = vcvt_f32_f16(vget_low_f16(a)), k1 = vcvt_high_f32_f16(a), k2 = vcvt_f32_f16(vget_low_f16(c)), k3 = vcvt_high_f32_f16(c);
            for (int j = 0; j < h; j++) {
                const float *p = q + j * dim + i;
                s[j][0] = vfmaq_f32(s[j][0], k0, vld1q_f32(p)); s[j][1] = vfmaq_f32(s[j][1], k1, vld1q_f32(p + 4));
                s[j][2] = vfmaq_f32(s[j][2], k2, vld1q_f32(p + 8)); s[j][3] = vfmaq_f32(s[j][3], k3, vld1q_f32(p + 12));
            }
        }
        for (int j = 0; j < 4; j++) s[j][0] = vaddq_f32(vaddq_f32(s[j][0], s[j][1]), vaddq_f32(s[j][2], s[j][3]));
        float32x4_t d = vpaddq_f32(vpaddq_f32(s[0][0], s[1][0]), vpaddq_f32(s[2][0], s[3][0]));
        out[b] += vaddvq_f32(vmulq_f32(vmaxq_f32(d, zero), vw));
    }
}
void k_index_score(float *out, const float *q, const float *w, int64_t heads, const __fp16 *key, int64_t dim, int64_t blocks) {
    memset(out, 0, (size_t)blocks * 4);
    for (int64_t h = 0; h < heads; h += 4) {
        if (heads - h >= 4) score_heads(out, q + h * dim, w + h, 4, key, dim, blocks);
        else if (heads - h == 3) score_heads(out, q + h * dim, w + h, 3, key, dim, blocks);
        else if (heads - h == 2) score_heads(out, q + h * dim, w + h, 2, key, dim, blocks);
        else score_heads(out, q + h * dim, w + h, 1, key, dim, blocks);
    }
}

// It changes no product of a query and a key, but the rounding of the key to 16 bits: llama.cpp stores its keys like this, and
// with it the choice is the same to the last block.
void k_hadamard(float *x, int64_t n) {
    int64_t size = n & -n;
    for (int64_t s = 1; s < size; s *= 2) for (int64_t i = 0; i < n; i += 2 * s) for (int64_t j = i; j < i + s; j++) {
        float a = x[j], d = x[j + s];
        x[j] = a + d; x[j + s] = a - d;
    }
    k_scale(x, (size_t)n, 1.0f / sqrtf((float)size));
}

// Values are counted in 1024 steps between the smallest and the largest; those of the step that holds the k-th are sorted out.
float k_kth(const float *x, int64_t n, int64_t k, float *room) {
    float lo = INFINITY, hi = -INFINITY;
    for (int64_t i = 0; i < n; i++) { lo = fminf(lo, x[i]); hi = fmaxf(hi, x[i]); }
    while (n > 32 && hi > lo) {
        int32_t count[1024] = {0};
        float s = 1023.0f / (hi - lo);
        if (!(s < INFINITY)) break;
        for (int64_t i = 0; i < n; i++) count[(int32_t)((x[i] - lo) * s)]++;
        int32_t b = 1023;
        while (k > count[b]) k -= count[b--];
        int64_t m = 0;
        float nlo = INFINITY, nhi = -INFINITY;
        for (int64_t i = 0; i < n; i++) if ((int32_t)((x[i] - lo) * s) == b) { nlo = fminf(nlo, x[i]); nhi = fmaxf(nhi, x[i]); room[m++] = x[i]; }
        n = m; x = room; lo = nlo; hi = nhi;
    }
    if (hi == lo) return lo;
    if (x != room) memmove(room, x, (size_t)n * 4);
    for (int64_t i = 0;; i++) {
        int64_t best = i;
        for (int64_t j = i + 1; j < n; j++) if (room[j] > room[best]) best = j;
        float v = room[best];
        room[best] = room[i]; room[i] = v;
        if (i == k - 1) return v;
    }
}

void a_picks(arch *a, const indexer *x, picks *p) {
    int64_t blocks = a->n_ctx / x->pool + 1, rs = (x->top < blocks ? x->top : blocks) + 1;
    if (x->heads < 1 || x->pool < 1 || x->top < 1 || (x->dim & 15)) bare_fail("unsupported indexer: %lld heads of %lld", x->heads, x->dim);
    if (rs > p->rs) {
        p->rs = rs; p->run = a_alloc((size_t)(MAX_BATCH * rs) * sizeof *p->run);
        if (!p->runs) p->runs = a_alloc(MAX_BATCH * 4);
    }
    if (!p->score) p->score = a_alloc((size_t)(4 * A_STRIDE(a->n_ctx)) * 4);
    if (2 * blocks + x->heads > a->scratch) a->scratch = 2 * blocks + x->heads;
}

typedef struct { const indexer *x; picks *p; const float *q; int64_t qs; const float *w; int64_t ws; float scale; int64_t cut; } pick_arg;
static void score(const actx *c, const pick_arg *g, int64_t t, int64_t first, int64_t n, float *out) {
    const indexer *x = g->x;
    float w[x->heads];
    for (int64_t h = 0; h < x->heads; h++) w[h] = g->scale * (g->w ? g->w[t * g->ws + h] : 1.0f);
    (void)c;
    k_index_score(out, g->q + t * g->qs, w, x->heads, x->key + first * x->dim, x->dim, n);
}
static int64_t blocks_of(const indexer *x, int64_t at) { return (at + !x->late) / x->pool; }       // that a token can choose from
#define PIECE 2048
static void score_job(actx *c, int64_t j, void *p) {        // few tokens: the blocks are shared by the threads
    const pick_arg *g = p;
    int64_t t = j / g->cut, first = j % g->cut * PIECE, n = blocks_of(g->x, c->pos + t) - first;
    if (n > 0) score(c, g, t, first, n < PIECE ? n : PIECE, g->p->score + t * A_STRIDE(c->a->n_ctx) + first);
}
static void choose_job(actx *c, int64_t t, void *p) {
    const pick_arg *g = p;
    const indexer *x = g->x;
    int64_t at = c->pos + t, blocks = blocks_of(x, at), runs = 0, left = x->top;
    arun *r = g->p->run + t * g->p->rs;
    if (blocks <= x->top) { if (blocks) r[runs++] = (arun){0, (int32_t)(blocks * x->pool)}; }
    else {
        float *s = g->p->score + t * A_STRIDE(c->a->n_ctx), least;
        if (!g->cut) { s = c->scratch; score(c, g, t, 0, blocks, s); }
        if (x->edit) x->edit(c, t, s, blocks, x->arg);
        least = k_kth(s, blocks, x->top, c->scratch + (g->cut ? 0 : blocks));
        for (int64_t b = 0; b < blocks; b++) left -= s[b] > least;      // the rest are equal to the least: the first ones
        for (int64_t b = 0; b < blocks; b++) {
            if (s[b] < least || (s[b] == least && left-- <= 0)) continue;
            int32_t first = (int32_t)(b * x->pool);
            if (runs && r[runs - 1].at + r[runs - 1].n == first) r[runs - 1].n += (int32_t)x->pool;
            else r[runs++] = (arun){first, (int32_t)x->pool};
        }
    }
    int32_t first = (int32_t)(blocks * x->pool), rest = (int32_t)(at + 1) - first;
    if (rest && !x->no_tail) {
        if (runs && r[runs - 1].at + r[runs - 1].n == first) r[runs - 1].n += rest;
        else r[runs++] = (arun){first, rest};
    }
    g->p->runs[t] = (int32_t)runs;
}
int a_pick(actx *c, const indexer *x, picks *p, const float *q, int64_t qs, const float *w, int64_t ws, float scale) {
    if (a_pick_all(c, x)) return 0;
    pick_arg g = {x, p, q, qs, w, ws, scale, c->n <= 4 ? ((c->pos + c->n) / x->pool + PIECE - 1) / PIECE : 0};
    if (g.cut) a_for(c, c->n * g.cut, score_job, &g);
    a_for(c, c->n, choose_job, &g);
    return 1;
}
