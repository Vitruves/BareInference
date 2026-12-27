// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// RWKV-7: no attention. Each head has a matrix S of 64 x 64: S = S w + v k' + (S a) b', out = S r, with w the decays of its columns;
// the other parts of a layer are mixes of the normalized input with that of the token before.
#include "state.h"

typedef struct {
    const float *n1, *n1b, *n2, *n2b, *lerp, *lerp_ff, *w0, *a0, *v0, *kk, *ka, *rk, *ln, *lnb;
    mat w1, w2, a1, a2, v1, v2, g1, g2, r, k, v, o, key, val;
    float *s, *before, *before2;                                        // state; what the mixes of the first token of a pass read
} layer;
typedef struct {
    layer *l;
    const float *tn, *tnb;
    int64_t head, heads, ff;
    float *h, *y, *mix[6], *r, *w, *k, *v, *a, *g, *vr, *first, *low, *out, *fk;
} model_t;
enum { R, W, K, V, AA, G };                                             // order of the weights of the mixes

static void load(arch *a) {
    model_t *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, n = a->n_layer, S = d->head = a_int(a, "wkv.head_size", 64), ff = d->ff = a->n_ff;
    int64_t lw = a_int(a, "attention.decay_lora_rank", 0), la = a_int(a, "attention.iclr_lora_rank", 0);
    int64_t lv = a_int(a, "attention.value_residual_mix_lora_rank", 0), lg = a_int(a, "attention.gate_lora_rank", 0);
    if (S < 16 || (S & 15) || S > 256 || w % S || ff < 1) bare_fail("unsupported RWKV: heads of %lld, %lld columns", S, w);
    if (a_int(a, "token_shift_count", 2) != 2) bare_fail("unsupported RWKV: %lld states of tokens before", a_int(a, "token_shift_count", 2), 0);
    d->heads = w / S;
    d->l = a_alloc((size_t)n * sizeof *d->l);
    a->eps = a_float(a, "attention.layer_norm_epsilon", 1e-5f);
    a->out_ln = 1;
    a->recurrent = 1;
    d->tn = a_vec(a, 0, "token_embd_norm.weight", w, 1); d->tnb = a_vec(a, 0, "token_embd_norm.bias", w, 1);
    for (int64_t i = 0; i < n; i++) {
        layer *l = &d->l[i];
        #define VEC(f, name, len) l->f = a_vec(a, i, "blk.%lld." name, len, 1)
        #define MAT(f, name, cols, rows) l->f = a_mat(a, i, "blk.%lld." name ".weight", cols, rows, 1)
        VEC(n1, "attn_norm.weight", w); VEC(n1b, "attn_norm.bias", w); VEC(n2, "attn_norm_2.weight", w); VEC(n2b, "attn_norm_2.bias", w);
        VEC(lerp, "time_mix_lerp_fused.weight", 6 * w); VEC(lerp_ff, "channel_mix_lerp_k.weight", w);
        VEC(w0, "time_mix_w0.weight", w); MAT(w1, "time_mix_w1", w, lw); MAT(w2, "time_mix_w2", lw, w);
        VEC(a0, "time_mix_a0.weight", w); MAT(a1, "time_mix_a1", w, la); MAT(a2, "time_mix_a2", la, w);
        if (i) { VEC(v0, "time_mix_v0.weight", w); MAT(v1, "time_mix_v1", w, lv); MAT(v2, "time_mix_v2", lv, w); }
        MAT(g1, "time_mix_g1", w, lg); MAT(g2, "time_mix_g2", lg, w);
        VEC(kk, "time_mix_k_k.weight", w); VEC(ka, "time_mix_k_a.weight", w); VEC(rk, "time_mix_r_k.weight", w);
        VEC(ln, "time_mix_ln.weight", w); VEC(lnb, "time_mix_ln.bias", w);
        MAT(r, "time_mix_receptance", w, w); MAT(k, "time_mix_key", w, w); MAT(v, "time_mix_value", w, w); MAT(o, "time_mix_output", w, w);
        MAT(key, "channel_mix_key", w, ff); MAT(val, "channel_mix_value", ff, w);
        l->s = a_alloc((size_t)(w * S) * 4); l->before = a_alloc((size_t)w * 4); l->before2 = a_alloc((size_t)w * 4);
    }
    float **rows[] = {&d->h, &d->y, &d->mix[0], &d->mix[1], &d->mix[2], &d->mix[3], &d->mix[4], &d->mix[5],
                      &d->r, &d->w, &d->k, &d->v, &d->a, &d->g, &d->vr, &d->first, &d->out};
    for (size_t i = 0; i < sizeof rows / sizeof *rows; i++) *rows[i] = a_batch(a, w);
    int64_t low = lw > la ? lw : la;
    if (lv > low) low = lv;
    if (lg > low) low = lg;
    d->low = a_batch(a, low); d->fk = a_batch(a, ff);
    if (a->scratch < 2 * MAX_BATCH * S) a->scratch = 2 * MAX_BATCH * S;
}
static void reset(arch *a) {
    model_t *d = a->priv;
    size_t w = (size_t)a->n_embd;
    for (int64_t i = 0; i < a->n_layer; i++) {
        memset(d->l[i].s, 0, w * (size_t)d->head * 4);
        memset(d->l[i].before, 0, w * 4); memset(d->l[i].before2, 0, w * 4);
    }
}

typedef struct { const layer *l; int32_t second, add, act; float *x; int64_t n; } rarg;
static void tok_job(actx *c, int64_t t, void *p) {
    const model_t *d = p;
    size_t w = (size_t)c->a->n_embd;
    k_layernorm(c->a->x + (size_t)t * w, c->a->x + (size_t)t * w, d->tn, d->tnb, w, c->a->eps);
}
static void norm_job(actx *c, int64_t t, void *p) {                     // x += y, h = norm(x)
    const rarg *g = p;
    const model_t *d = c->a->priv;
    size_t w = (size_t)c->a->n_embd, at = (size_t)t * w;
    if (g->add) k_add(c->a->x + at, d->y + at, w);
    if (g->l) k_layernorm(d->h + at, c->a->x + at, g->second ? g->l->n2 : g->l->n1, g->second ? g->l->n2b : g->l->n1b, w, c->a->eps);
}
static void mix_job(actx *c, int64_t t, void *p) {                      // all mixes with the token before
    const rarg *g = p;
    const model_t *d = c->a->priv;
    int64_t w = c->a->n_embd;
    const float *x = d->h + t * w, *last = t ? x - w : g->second ? g->l->before2 : g->l->before;
    for (int m = 0; m < (g->second ? 1 : 6); m++) {
        const float *f = g->second ? g->l->lerp_ff : g->l->lerp + m * w;
        float *y = d->mix[m] + t * w;
        k_lerp(y, last, x, f, (size_t)w);
    }
}
static void keep_job(actx *c, int64_t t, void *p) {                     // the first mix is made: its row can go
    const rarg *g = p;
    const model_t *d = c->a->priv;
    size_t w = (size_t)c->a->n_embd;
    if (!t) memcpy(g->second ? g->l->before2 : g->l->before, d->h + (size_t)(c->n - 1) * w, w * 4);
    if (g->second) { a_act(A_RELU2, d->fk + t * A_STRIDE(d->ff), (size_t)d->ff); }
}
static void act_job(actx *c, int64_t t, void *p) { const rarg *g = p; (void)c; if (g->act >= 0) a_act(g->act, g->x + t * A_STRIDE(g->n), (size_t)g->n); }

// S = S w + v k' - (S a) b', y = S r
void k_rwkv_run(const rwkv_state *g, int64_t n);                          // recur.S
void k_rwkv(const rwkv_state *g, int64_t n) {
    if (n >= 24 && g->S >= 32 && k_state_unit(g->S, g->S, n)) { k_rwkv_many(g, n); return; }
    k_rwkv_run(g, n);
}
// gates.S, n a multiple of 4
void k_rwkv_gates(float *w, const float *w0, float *a, const float *a0, size_t n);         // w = exp(-exp(-0.5) sigmoid(w + w0)), a = sigmoid(a + a0)
void k_rwkv_first(float *v, const float *first, const float *r, const float *r0, size_t n);                // v += (first - v) sigmoid(r + r0)
float k_rwkv_keys(float *kn, float *b, float *k, const float *a, const float *r, const float *kk, const float *ka, const float *rk, size_t n);
                                                                        // kn = k kk / |k kk|, b = kn a, k += (a - 1) k ka; the sum of k r rk
void k_rwkv_end(float *y, const float *v, const float *g, size_t n, float rk);             // y = (y + rk v) g
static void head_job(actx *c, int64_t h, void *p) {
    const layer *l = ((const rarg *)p)->l;
    const model_t *d = c->a->priv;
    int64_t S = d->head, w = c->a->n_embd, at = h * S;
    float *kn0 = c->scratch, *b0 = kn0 + c->n * S, rk[MAX_BATCH];
    for (int64_t t = 0; t < c->n; t++) {
        int64_t o = t * w + at;
        float *v = d->v + o, *a = d->a + o;
        k_rwkv_gates(d->w + o, l->w0 + at, a, l->a0 + at, (size_t)S);
        if (l->v0) k_rwkv_first(v, d->first + o, d->vr + o, l->v0 + at, (size_t)S);
        else memcpy(d->first + o, v, (size_t)S * 4);
        rk[t] = k_rwkv_keys(kn0 + t * S, b0 + t * S, d->k + o, a, d->r + o, l->kk + at, l->ka + at, l->rk + at, (size_t)S);
    }
    k_rwkv(&(rwkv_state){l->s + at * S, d->out + at, d->w + at, d->k + at, d->v + at, d->r + at, kn0, b0, S, w}, c->n);
    for (int64_t t = 0; t < c->n; t++) {
        int64_t o = t * w + at;
        float *y = d->out + o;
        k_layernorm(y, y, l->ln + at, l->lnb + at, (size_t)S, 64e-5f);
        k_rwkv_end(y, d->v + o, d->g + o, (size_t)S, rk[t]);
    }
}

static void through(actx *c, const mat *m1, const mat *m2, const float *x, float *y, int32_t act) {      // y = m2 act(m1 x)
    model_t *d = c->a->priv;
    int64_t w = c->a->n_embd, s = A_STRIDE(m1->rows);
    a_mul(c, m1, x, w, d->low, s);
    a_prep_after(c, act_job, &(rarg){.act = act, .x = d->low, .n = m1->rows}, d->low, s, m1->rows);
    a_mulp(c, m2, y, w);
    a_barrier(c);
}
static void pass(actx *c) {
    arch *a = c->a;
    model_t *d = a->priv;
    int64_t w = a->n_embd, fs = A_STRIDE(d->ff);
    a_for(c, c->n, tok_job, d);
    for (int64_t i = 0; i < a->n_layer; i++) {
        const layer *l = &d->l[i];
        rarg g = {.l = l, .add = i > 0};
        a_for(c, c->n, norm_job, &g);
        a_prep_after(c, mix_job, &g, d->mix[R], w, w);
        a_mulp(c, &l->r, d->r, w);
        a_barrier(c);
        a_prep_after(c, keep_job, &g, d->mix[K], w, w);
        a_mulp(c, &l->k, d->k, w);
        a_barrier(c);
        a_mul(c, &l->v, d->mix[V], w, d->v, w);
        through(c, &l->w1, &l->w2, d->mix[W], d->w, A_TANH);
        through(c, &l->a1, &l->a2, d->mix[AA], d->a, -1);
        through(c, &l->g1, &l->g2, d->mix[G], d->g, A_SIGMOID);
        if (i) through(c, &l->v1, &l->v2, d->mix[V], d->vr, -1);
        a_for(c, d->heads, head_job, &g);
        a_mul(c, &l->o, d->out, w, d->y, w);
        g.second = g.add = 1;
        a_for(c, c->n, norm_job, &g);
        a_prep_after(c, mix_job, &g, d->mix[0], w, w);
        a_mulp(c, &l->key, d->fk, fs);
        a_barrier(c);
        a_prep_after(c, keep_job, &g, d->fk, fs, d->ff);
        a_mulp(c, &l->val, d->y, w);
        a_barrier(c);
    }
    a_for(c, c->n, norm_job, &(rarg){.add = 1});
    a_output(c);
}
const archdef arch_rwkv = {" rwkv7 ", load, pass, reset};
