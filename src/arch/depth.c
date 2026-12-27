// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Attention over the depth: depth.h
#include "depth.h"
#include "hc.h"
#include <math.h>

void a_depth_init(arch *a, depth *d, int64_t max) {
    d->max = max;
    d->x = a_alloc((size_t)(MAX_BATCH * (max + 1) * a->n_embd) * 4); d->r = a_alloc((size_t)(MAX_BATCH * (max + 1)) * 4);
    if (d->scale == 0) d->scale = 1.0f;
}

typedef struct { const depth *d, *from; int64_t first, n, nq; const float *x, *q; const float *const *norm; float *const *out; } darg;
static void put(const depth *d, int64_t t, int64_t at, const float *x, int64_t w) {
    float *s = d->x + (t * (d->max + 1) + at) * w;
    memcpy(s, x, (size_t)w * 4);
    d->r[t * (d->max + 1) + at] = 1.0f / sqrtf(k_dotf(x, x, (size_t)w) / (float)w + d->eps);
}
static void push_job(actx *c, int64_t t, void *p) { const darg *g = p; put(g->d, t, g->n, g->x + t * c->a->n_embd, c->a->n_embd); }
void a_depth_push(actx *c, const depth *d, int64_t at, const float *x) {
    if (at >= d->max) bare_fail("more than %lld states to mix", d->max, 0);
    a_for(c, c->n, push_job, &(darg){.d = d, .n = at, .x = x});
}
static void copy_job(actx *c, int64_t t, void *p) {
    const darg *g = p;
    int64_t at = t * (g->d->max + 1), w = c->a->n_embd;
    memcpy(g->d->x + at * w, g->from->x + at * w, (size_t)(g->n * w) * 4);
    memcpy(g->d->r + at, g->from->r + at, (size_t)g->n * 4);
}
void a_depth_copy(actx *c, const depth *to, const depth *from, int64_t n) { a_for(c, c->n, copy_job, &(darg){.d = to, .from = from, .n = n}); }

static void mix_job(actx *c, int64_t t, void *p) {
    const darg *g = p;
    const depth *d = g->d;
    int64_t w = c->a->n_embd, at = t * (d->max + 1) + g->first, n = g->n + 1;
    const float *x = d->x + at * w, *r = d->r + at;
    float p_[n];
    put(d, t, g->first + g->n, g->x + t * w, w);
    for (int64_t j = 0; j < g->nq; j++) {
        float *out = g->out[j] + t * w;
        for (int64_t s = 0; s < n; s++) p_[s] = k_dotf(x + s * w, g->q + j * w, (size_t)w) * r[s] * d->scale;
        k_softmax(p_, (size_t)n, 1.0f);
        if (!d->raw) for (int64_t s = 0; s < n; s++) p_[s] *= r[s];
        k_hc_read(out, x, p_, n, w);
        if (g->norm && g->norm[j]) k_rmsnorm_eps(out, out, g->norm[j], (size_t)w, c->a->eps);
    }
}
void a_depth_mix(actx *c, const depth *d, int64_t first, int64_t n, const float *cur, const float *q, int64_t nq, const float *const *norm, float *const *out) {
    a_for(c, c->n, mix_job, &(darg){.d = d, .first = first, .n = n, .x = cur, .q = q, .nq = nq, .norm = norm, .out = out});
}
