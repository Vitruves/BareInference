// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The choice of MiniMax M3's sparse attention: msa.h
#include "msa.h"
#include "indexer.h"
#include <arm_neon.h>
#include <math.h>

// best[h * bs + b] = the largest q[h] . key[t] of the tokens t of block b, for up to 4 heads per reading of the keys.
static inline __attribute__((always_inline)) void best4(float *best, int64_t bs, const float *q, int h, const __fp16 *key, int64_t dim, int64_t block, int64_t n) {
    for (int64_t b = 0; b * block < n; b++) {
        float32x4_t most = vdupq_n_f32(-INFINITY);
        for (int64_t t = b * block; t < n && t < (b + 1) * block; t++) {
            const __fp16 *k = key + t * dim;
            float32x4_t s[4][4];
            for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) s[j][i] = vdupq_n_f32(0);
            for (int64_t i = 0; i < dim; i += 16) {
                float16x8_t lo = vld1q_f16(k + i), hi = vld1q_f16(k + i + 8);
                float32x4_t k0 = vcvt_f32_f16(vget_low_f16(lo)), k1 = vcvt_high_f32_f16(lo), k2 = vcvt_f32_f16(vget_low_f16(hi)), k3 = vcvt_high_f32_f16(hi);
                for (int j = 0; j < h; j++) {
                    const float *p = q + j * dim + i;
                    s[j][0] = vfmaq_f32(s[j][0], k0, vld1q_f32(p)); s[j][1] = vfmaq_f32(s[j][1], k1, vld1q_f32(p + 4));
                    s[j][2] = vfmaq_f32(s[j][2], k2, vld1q_f32(p + 8)); s[j][3] = vfmaq_f32(s[j][3], k3, vld1q_f32(p + 12));
                }
            }
            for (int j = 0; j < 4; j++) s[j][0] = vaddq_f32(vaddq_f32(s[j][0], s[j][1]), vaddq_f32(s[j][2], s[j][3]));
            most = vmaxq_f32(most, vpaddq_f32(vpaddq_f32(s[0][0], s[1][0]), vpaddq_f32(s[2][0], s[3][0])));
        }
        float x[4];
        vst1q_f32(x, most);
        for (int j = 0; j < h; j++) best[j * bs + b] = x[j];
    }
}
void k_best_of_blocks(float *best, int64_t bs, const float *q, int64_t heads, const __fp16 *key, int64_t dim, int64_t block, int64_t n) {
    for (; heads >= 4; heads -= 4, best += 4 * bs, q += 4 * dim) best4(best, bs, q, 4, key, dim, block, n);
    if (heads >= 2) { best4(best, bs, q, 2, key, dim, block, n); heads -= 2; best += 2 * bs; q += 2 * dim; }
    if (heads) best4(best, bs, q, 1, key, dim, block, n);
}

static struct { float *q, *k, *best; arun *run; int32_t *runs; int64_t rs, bs; } room;       // shared by the layers
void a_msa_load(arch *a, amsa *m, int64_t il) {
    m->heads = a_int(a, "attention.indexer.head_count", 0); m->dim = a_int(a, "attention.indexer.key_length", 0);
    m->block = a_int(a, "attention.indexer.block_size", 0); m->top = a_int(a, "attention.indexer.top_k", 0);
    m->local = a_int(a, "attention.indexer.local_blocks", 0);
    if (m->heads != a->n_kv || m->dim < 16 || (m->dim & 15) || a->rot > m->dim || m->block < 1 || m->local < 0 || m->top < 1 || m->top < m->local)
        bare_fail("unsupported indexer: %lld heads of %lld", m->heads, m->dim);
    m->q = a_mat(a, il, "blk.%lld.indexer.q_proj.weight", a->n_embd, m->heads * m->dim, 1);
    m->k = a_mat(a, il, "blk.%lld.indexer.k_proj.weight", a->n_embd, m->dim, 1);
    m->qn = a_vec(a, il, "blk.%lld.indexer.q_norm.weight", m->dim, 1);
    m->kn = a_vec(a, il, "blk.%lld.indexer.k_norm.weight", m->dim, 1);
    m->key = a_alloc((size_t)(a->n_ctx * m->dim) * 2);
    if (room.q) return;
    int64_t blocks = (a->n_ctx + m->block - 1) / m->block;
    room.q = a_batch(a, m->heads * m->dim); room.k = a_batch(a, m->dim);
    room.bs = A_STRIDE(blocks); room.rs = m->top < blocks ? m->top : blocks;
    room.best = a_alloc((size_t)(MAX_BATCH * m->heads * room.bs) * 4);
    room.run = a_alloc((size_t)(MAX_BATCH * m->heads * room.rs) * sizeof(arun)); room.runs = a_alloc((size_t)(MAX_BATCH * m->heads) * 4);
}
void a_msa_mulp(actx *c, const amsa *m) {
    a_mulp(c, &m->q, room.q, A_STRIDE(m->q.rows));
    a_mulp(c, &m->k, room.k, A_STRIDE(m->dim));
}

typedef struct { const amsa *m; const aattn *g; int64_t piece; } marg;
static void key_job(actx *c, int64_t t, void *p) {
    const amsa *m = ((marg *)p)->m; const aattn *g = ((marg *)p)->g;
    const float *at = g->rope ? g->rope + (c->pos + t) * g->rot : NULL;
    void (*turn)(float *, const float *, size_t) = g->interleaved ? k_rope_interleaved : k_rope_any;
    float *q = room.q + t * A_STRIDE(m->q.rows), *k = room.k + t * A_STRIDE(m->dim);
    for (int64_t h = 0; h < m->heads; h++, q += m->dim) {
        k_rmsnorm_eps(q, q, m->qn, (size_t)m->dim, c->a->eps);
        if (at) turn(q, at, (size_t)g->rot);
    }
    k_rmsnorm_eps(k, k, m->kn, (size_t)m->dim, c->a->eps);
    if (at) turn(k, at, (size_t)g->rot);
    k_to_f16(m->key + (c->pos + t) * m->dim, k, (size_t)m->dim);
}
static void best_job(actx *c, int64_t j, void *p) {         // all tokens of the pass read a piece of the keys while it is in the cache
    const marg *g = p; const amsa *m = g->m;
    int64_t t = j % c->n, first = j / c->n * g->piece, n = c->pos + t + 1 - first;
    if (n > 0) k_best_of_blocks(room.best + t * m->heads * room.bs + first / m->block, room.bs, room.q + t * A_STRIDE(m->q.rows), m->heads,
                                m->key + first * m->dim, m->dim, m->block, n < g->piece ? n : g->piece);
}
static void choose_job(actx *c, int64_t j, void *p) {
    const amsa *m = ((marg *)p)->m;
    int64_t end = c->pos + j / m->heads + 1, blocks = (end + m->block - 1) / m->block, runs = 0, left = m->top;
    arun *r = room.run + j * room.rs;
    if (blocks <= m->top) { *r = (arun){0, (int32_t)end}; room.runs[j] = 1; return; }
    float *s = room.best + j * room.bs;
    for (int64_t b = blocks - m->local; b < blocks; b++) s[b] = INFINITY;
    float least = k_kth(s, blocks, m->top, c->scratch);
    for (int64_t b = 0; b < blocks; b++) left -= s[b] > least;      // the rest are equal to the least: the first ones
    for (int64_t b = 0; b < blocks; b++) {
        if (s[b] < least || (s[b] == least && left-- <= 0)) continue;
        int64_t first = b * m->block, n = end - first < m->block ? end - first : m->block;
        if (runs && r[runs - 1].at + r[runs - 1].n == first) r[runs - 1].n += (int32_t)n;
        else r[runs++] = (arun){(int32_t)first, (int32_t)n};
    }
    room.runs[j] = (int32_t)runs;
}
void a_msa_choose(actx *c, const amsa *m, aattn *g) {
    marg x = {m, g, (2047 / m->block + 1) * m->block};
    a_for(c, c->n, key_job, &x);
    if ((c->pos + c->n + m->block - 1) / m->block <= m->top) return;
    a_for(c, (c->pos + c->n + x.piece - 1) / x.piece * c->n, best_job, &x);
    a_for(c, c->n * m->heads, choose_job, &x);
    g->run = room.run; g->runs = room.runs; g->rs = room.rs; g->run_heads = 1;
}
