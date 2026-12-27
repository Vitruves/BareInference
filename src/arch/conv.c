// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Short causal convolutions over tokens, and the convolution layers of LFM2 and LFM3.
#include "recur.h"

void rbuf_need(rbuf *b, int64_t in, int64_t mid, int64_t aux) {
    if (in > b->is) b->is = in;
    if (mid > b->ms) b->ms = mid;
    if (aux > b->as) b->as = aux;
}
// An odd number of 128 byte lines per row: rows a multiple of 16 KB apart would share one set of the first cache.
static float *rows(int64_t *stride) { *stride = A_STRIDE(*stride) | 32; return a_alloc((size_t)(MAX_BATCH * *stride) * 4); }
void rbuf_alloc(rbuf *b) { b->in = rows(&b->is); b->mid = rows(&b->ms); b->aux = rows(&b->as); }

void tconv_load(arch *a, tconv *v, int64_t il, const char *w, const char *b, int64_t taps, int64_t ch) {
    if (taps < 2 || taps > 16 || (ch & 3)) bare_fail("unsupported convolution: %lld tokens, %lld channels", taps, ch);
    const float *f = a_vec(a, il, w, taps * ch, 1);
    float *t = a_alloc((size_t)(taps * ch) * 4);
    for (int64_t i = 0; i < ch; i++) for (int64_t k = 0; k < taps; k++) t[k * ch + i] = f[i * taps + k];
    *v = (tconv){.w = t, .b = b ? a_vec(a, il, b, ch, 0) : NULL, .hist = a_alloc((size_t)((taps - 1) * ch) * 4), .taps = taps, .ch = ch};
}

void tconv_run(const tconv *v, int64_t c0, int64_t d, float *x, int64_t stride, int64_t n, int silu) {
    k_conv(&(conv_run){.w = v->w + c0, .b = v->b ? v->b + c0 : NULL, .hist = v->hist + c0, .x = x, .cs = v->ch * 4, .xs = stride * 4, .n = n, .taps = v->taps, .d = d, .silu = silu});
}

void tconv_step(const tconv *v, int64_t c0, int64_t d, float *x, int64_t stride, int64_t n, int silu, int take, int leave) {
    int64_t rows = v->taps - 1;
    tconv l = *v;
    if (take) for (int64_t i = 0; i < rows; i++) memcpy(v->hist + i * v->ch + c0, v->late + i * v->ch + c0, (size_t)d * 4);
    n -= leave;
    if (n) tconv_run(v, c0, d, x, stride, n, silu);
    if (!leave) return;
    for (int64_t i = 0; i < rows; i++) memcpy(v->late + i * v->ch + c0, v->hist + i * v->ch + c0, (size_t)d * 4);
    l.hist = v->late;
    tconv_run(&l, c0, d, x + n * stride, stride, 1, silu);
}

// ---------------------------------------------------------------- LFM2: out(c * conv(b * x)), with b, c, x = in(input)

void sconv_load(arch *a, sconv *s, int64_t il, rbuf *b) {
    int64_t w = a->n_embd;
    s->in = a_mat(a, il, "blk.%lld.shortconv.in_proj.weight", w, 3 * w, 1);
    s->out = a_mat(a, il, "blk.%lld.shortconv.out_proj.weight", w, w, 1);
    tconv_load(a, &s->conv, il, "blk.%lld.shortconv.conv.weight", NULL, a_int(a, "shortconv.l_cache", 3), w);
    rbuf_need(b, 3 * w, w, 0);
}
void sconv_in(actx *c, const sconv *s, const rbuf *b) { a_mulp(c, &s->in, b->in, b->is); }

typedef struct { const sconv *s; const rbuf *b; } sconv_arg;
static void sconv_job(actx *c, int64_t j, void *p) {                    // 128 channels of all tokens
    const sconv_arg *g = p;
    int64_t w = c->a->n_embd, c0 = j * 128, d = w - c0 < 128 ? w - c0 : 128;
    float *in = g->b->in + c0;
    for (int64_t t = 0; t < c->n; t++) k_mulv(in + t * g->b->is, in + t * g->b->is + 2 * w, (size_t)d);
    tconv_run(&g->s->conv, c0, d, in, g->b->is, c->n, 0);
    for (int64_t t = 0; t < c->n; t++) k_mulv(in + t * g->b->is, in + t * g->b->is + w, (size_t)d);
}
void sconv_out(actx *c, const sconv *s, const rbuf *b, float *y) {
    int64_t w = c->a->n_embd;
    a_for(c, (w + 127) / 128, sconv_job, &(sconv_arg){s, b});
    a_mul(c, &s->out, b->in, b->is, y, w);
}
