// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// ZAYA1: attention whose queries and keys pass two short convolutions over the tokens, a router with layers of its own that
// remembers what it said in the layer below, one expert per token or none, and learned scales on both sides of each addition.
#include "moe.h"
#include <math.h>

typedef struct {
    const float *n1, *n2, *b[3], *tap, *tap_b, *conv_b, *temp, *new1, *old1, *old1_b, *new2, *old2, *old2_b;
    const float *in_b, *eda, *rn, *f1b, *f2b;
    mat q, k, v, o, conv, in, f1, f2;
    amoe moe;
    kvc kv;
    float *last, *v_last;                                               // the two raw q | k before this pass, newer second; v
} layer;
typedef struct {
    layer *l;
    const float *scale, *scale_b, *rope;
    int64_t nq, nk, nr, share;                                          // floats of q and of k, of the router; queries per key head
    float *h, *y, *raw, *q, *k, *v, *said, *r1, *r2;                    // said: by the router one layer below
} model_t;
#define RAW(d) A_STRIDE((d)->nq + (d)->nk)

static void load(arch *a) {
    model_t *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, hd = a->head, nq = d->nq = a->n_head * hd, nk = d->nk = a->n_kv * hd, all = nq + nk, nr = d->nr = a_int(a, "router_hidden_size", 0);
    int64_t ne = a_int(a, "expert_count", 0);
    if (a->n_kv != 2 || a_int(a, "attention.value_length", hd) != hd || a->n_head % 2) bare_fail("unsupported ZAYA1: %lld heads of keys for %lld", a->n_kv, a->n_head);
    if ((hd & 15) || hd > 256 || a_int(a, "ssm.conv_kernel", 0) != 2) bare_fail("unsupported ZAYA1: heads of %lld, convolution of %lld", hd, a_int(a, "ssm.conv_kernel", 0));
    if (a_int(a, "expert_used_count", 0) != 1 || ne < 1 || nr < 1 || nr > w) bare_fail("unsupported ZAYA1: %lld experts, router of %lld", ne, nr);
    d->share = a->n_head / 2;
    d->l = a_alloc((size_t)a->n_layer * sizeof *d->l);
    a->recurrent = 1;
    rope_scale s = a_rope_scale(a);
    d->rope = a_rope(a, a->rot, a_float(a, "rope.freq_base", 10000), NULL, &s);
    d->scale = a_vec(a, 0, "res_scale_in.weight", w, 1); d->scale_b = a_vec(a, 0, "res_scale_in.bias", w, 1);
    for (int64_t i = 0; i < a->n_layer; i++) {
        layer *l = &d->l[i];
        #define VEC(f, name, len) l->f = a_vec(a, i, "blk.%lld." name, len, 1)
        #define MAT(f, name, cols, rows) l->f = a_mat(a, i, "blk.%lld." name ".weight", cols, rows, 1)
        VEC(n1, "attn_norm.weight", w); VEC(n2, "ffn_norm.weight", w);
        MAT(q, "attn_q", w, nq); MAT(k, "attn_k", w, nk); MAT(v, "attn_v", w, nk); MAT(o, "attn_output", nq, w);
        l->b[0] = a_vec(a, i, "blk.%lld.attn_q.bias", nq, 0); l->b[1] = a_vec(a, i, "blk.%lld.attn_k.bias", nk, 0); l->b[2] = a_vec(a, i, "blk.%lld.attn_v.bias", nk, 0);
        VEC(tap, "ssm_conv1d.weight", 2 * all); VEC(tap_b, "ssm_conv1d.bias", all);
        MAT(conv, "cca_conv_grp", hd, 2 * all); VEC(conv_b, "cca_conv_grp.bias", all); VEC(temp, "cca_temp.weight", 2);
        VEC(new1, "attn_res_scale_hs.weight", w); VEC(old1, "attn_resid_scale.weight", w); VEC(old1_b, "attn_resid_scale.bias", w);
        VEC(new2, "ffn_res_scale_hs.weight", w); VEC(old2, "ffn_resid_scale.weight", w); VEC(old2_b, "ffn_resid_scale.bias", w);
        MAT(in, "ffn_gate_inp", w, nr); VEC(in_b, "ffn_gate_inp.bias", nr); VEC(rn, "ffn_router_norm.weight", nr);
        l->eda = a_vec(a, i, "blk.%lld.ffn_router_eda.weight", nr, i > 0);
        MAT(f1, "ffn_router_fc1", nr, nr); VEC(f1b, "ffn_router_fc1.bias", nr); MAT(f2, "ffn_router_fc2", nr, nr); VEC(f2b, "ffn_router_fc2.bias", nr);
        const gtensor *up = a_tensor(a, i, "blk.%lld.ffn_gate_up_exps.weight");
        int64_t ff = up ? (int64_t)up->dims[1] / 2 : 1;
        amoe *m = &l->moe;
        *m = (amoe){.act = A_SILU, .gating = MOE_SOFTMAX, .n_exp = ne + 1, .none = 1, .used = 1, .ff = ff, .step = 2 * ff};
        m->inp = a_mat(a, i, "blk.%lld.ffn_router_out.weight", nr, ne + 1, 1);
        m->probs_b = a_vec(a, i, "blk.%lld.exp_probs_b.bias", ne + 1, 1);
        m->gate = a_mat(a, i, "blk.%lld.ffn_gate_up_exps.weight", w, 2 * ff * ne, 1);
        m->up = a_slice(&m->gate, ff, 2 * ff * ne - ff);
        m->down = a_mat(a, i, "blk.%lld.ffn_down_exps.weight", ff, w * ne, 1);
        a_moe_room(a, m);
        a_kv(a, &l->kv, hd, hd, 2, 0);
        l->last = a_alloc((size_t)(2 * all) * 4); l->v_last = a_alloc((size_t)hd * 4);
    }
    d->h = a_batch(a, w); d->y = a_batch(a, w); d->raw = a_batch(a, all); d->q = a_batch(a, nq); d->k = a_batch(a, nk); d->v = a_batch(a, nk);
    d->said = a_batch(a, nr); d->r1 = a_batch(a, w); d->r2 = a_batch(a, w);
    int64_t room = (MAX_BATCH + 1) * hd + 5 * hd + 64;
    if (room > a->scratch) a->scratch = room;
}
static void reset(arch *a) {
    model_t *d = a->priv;
    for (int64_t i = 0; i < a->n_layer; i++) {
        memset(d->l[i].last, 0, (size_t)(2 * (d->nq + d->nk)) * 4);
        memset(d->l[i].v_last, 0, (size_t)a->head * 4);
    }
}

typedef struct { const layer *l; const float *add, *old, *old_b, *norm; } zarg;
static void first_job(actx *c, int64_t t, void *p) {
    const model_t *d = p;
    int64_t w = c->a->n_embd;
    float *x = c->a->x + t * w;
    for (int64_t i = 0; i < w; i++) x[i] = (x[i] + d->scale_b[i]) * d->scale[i];
}
static void step_job(actx *c, int64_t t, void *p) {                     // x = x old + y new + b; h = norm(x)
    const zarg *g = p;
    const model_t *d = c->a->priv;
    int64_t w = c->a->n_embd;
    float *x = c->a->x + t * w, *y = d->y + t * w;
    if (g->add) for (int64_t i = 0; i < w; i++) x[i] = y[i] * g->add[i] + (x[i] * g->old[i] + g->old_b[i]);
    if (g->norm) k_rmsnorm_eps(d->h + t * w, x, g->norm, (size_t)w, c->a->eps);
}
static void bias_job(actx *c, int64_t g, void *p) {                     // before group_job, which reads two groups
    const layer *l = ((const zarg *)p)->l;
    const model_t *d = c->a->priv;
    int64_t hd = c->a->head, nh = c->a->n_head;
    const float *b = g < nh ? l->b[0] : l->b[1];
    if (b) for (int64_t t = 0; t < c->n; t++) k_axpy(d->raw + t * RAW(d) + g * hd, b + (g < nh ? g : g - nh) * hd, (size_t)hd, 1.0f);
}
static void group_job(actx *c, int64_t g, void *p) {                    // one head of the queries, or of the keys after them
    const layer *l = ((const zarg *)p)->l;
    const model_t *d = c->a->priv;
    int64_t hd = c->a->head, nh = c->a->n_head, s = RAW(d), at = g * hd, all = nh + 2, kh = g < nh ? g / d->share : g - nh;
    float *last = l->last + at, *z = c->scratch, *old = z + (c->n + 1) * hd, *tmp = old + hd;
    const float *f = l->tap + 2 * at;
    int64_t row = all * hd;
    for (int64_t t = -1; t < c->n; t++) {                               // two taps per column
        const float *x1 = t < 0 ? last + row : d->raw + t * s + at, *x0 = t < 0 ? last : t ? x1 - s : last + row;
        float *y = z + (t + 1) * hd;
        for (int64_t i = 0; i < hd; i++) y[i] = f[2 * i] * x0[i] + f[2 * i + 1] * x1[i] + l->tap_b[at + i];
    }
    mat m0 = a_slice(&l->conv, at, hd), m1 = a_slice(&l->conv, row + at, hd);
    for (int64_t t = 0; t < c->n; t++) {                                // two taps of a matrix per head
        float *y = g < nh ? d->q + t * A_STRIDE(d->nq) + at : d->k + t * A_STRIDE(d->nk) + kh * hd;
        const float *x = d->raw + t * s, *key = x + (nh + kh) * hd;
        k_rows(&m0, z + t * hd, old, tmp);
        k_rows(&m1, z + (t + 1) * hd, y, tmp);
        for (int64_t i = 0; i < hd; i++) y[i] += old[i] + l->conv_b[at + i];
        for (int64_t i = 0; i < hd; i++) y[i] += 0.5f * key[i];
        if (g < nh) k_axpy(y, x + at, (size_t)hd, 0.5f);
        else for (int64_t r = 0; r < d->share; r++) k_axpy(y, x + (kh * d->share + r) * hd, (size_t)hd, 0.5f / (float)d->share);
        k_scale(y, (size_t)hd, sqrtf((float)hd) / fmaxf(sqrtf(k_dotf(y, y, (size_t)hd)), 1e-6f) * (g < nh ? 1.0f : l->temp[kh]));
    }
}
static void keep_job(actx *c, int64_t j, void *p) {                     // after all groups. The second half of v comes a token late
    const layer *l = ((const zarg *)p)->l;
    const model_t *d = c->a->priv;
    int64_t n = c->n, hd = c->a->head, s = RAW(d), row = d->nq + d->nk, vs = A_STRIDE(d->nk);
    float carry[256];
    (void)j;
    if (n > 1) memcpy(l->last, d->raw + (n - 2) * s, (size_t)row * 4);
    else memcpy(l->last, l->last + row, (size_t)row * 4);
    memcpy(l->last + row, d->raw + (n - 1) * s, (size_t)row * 4);
    if (l->b[2]) for (int64_t t = 0; t < n; t++) k_axpy(d->v + t * vs, l->b[2], (size_t)d->nk, 1.0f);
    memcpy(carry, d->v + (n - 1) * vs + hd, (size_t)hd * 4);
    for (int64_t t = n - 1; t > 0; t--) memcpy(d->v + t * vs + hd, d->v + (t - 1) * vs + hd, (size_t)hd * 4);
    memcpy(d->v + hd, l->v_last, (size_t)hd * 4);
    memcpy(l->v_last, carry, (size_t)hd * 4);
}
static void router1_job(actx *c, int64_t t, void *p) {
    const layer *l = ((const zarg *)p)->l;
    const model_t *d = c->a->priv;
    int64_t nr = d->nr;
    float *r = d->r1 + t * c->a->n_embd, *said = d->said + t * A_STRIDE(nr);
    k_axpy(r, l->in_b, (size_t)nr, 1.0f);
    if (l != d->l) for (int64_t i = 0; i < nr; i++) r[i] += said[i] * l->eda[i];
    memcpy(said, r, (size_t)nr * 4);
    k_rmsnorm_eps(r, r, l->rn, (size_t)nr, c->a->eps);
}
static void router2_job(actx *c, int64_t t, void *p) {
    const model_t *d = c->a->priv;
    float *r = d->r2 + t * c->a->n_embd;
    k_axpy(r, ((const zarg *)p)->l->f1b, (size_t)d->nr, 1.0f);
    a_act(A_GELU_ERF, r, (size_t)d->nr);
}
static void router3_job(actx *c, int64_t t, void *p) {
    const model_t *d = c->a->priv;
    float *r = d->r1 + t * c->a->n_embd;
    k_axpy(r, ((const zarg *)p)->l->f2b, (size_t)d->nr, 1.0f);
    a_act(A_GELU_ERF, r, (size_t)d->nr);
}

static void pass(actx *c) {
    arch *a = c->a;
    model_t *d = a->priv;
    int64_t w = a->n_embd, qs = A_STRIDE(d->nq), ks = A_STRIDE(d->nk);
    a_for(c, c->n, first_job, d);
    for (int64_t i = 0; i < a->n_layer; i++) {
        const layer *l = &d->l[i], *under = i ? l - 1 : NULL;
        zarg g = {.l = l, .add = i ? under->new2 : NULL, .old = i ? under->old2 : NULL, .old_b = i ? under->old2_b : NULL, .norm = l->n1};
        a_prep_after(c, step_job, &g, d->h, w, w);
        a_mulp(c, &l->q, d->raw, RAW(d));
        a_mulp(c, &l->k, d->raw + d->nq, RAW(d));
        a_mulp(c, &l->v, d->v, ks);
        a_barrier(c);
        if (l->b[0] || l->b[1]) a_for(c, a->n_head + 2, bias_job, &g);
        a_for(c, a->n_head + 2, group_job, &g);
        a_for(c, 1, keep_job, &g);
        aattn t = {.kv = &l->kv, .n_head = a->n_head, .q = d->q, .qs = qs, .k = d->k, .v = d->v, .ks = ks, .vs = ks, .rope = d->rope, .rot = a->rot, .out = d->q, .os = qs};
        a_attend(c, &t);
        a_mul(c, &l->o, d->q, qs, d->y, w);
        zarg f = {.l = l, .add = l->new1, .old = l->old1, .old_b = l->old1_b, .norm = l->n2};
        a_prep_after(c, step_job, &f, d->h, w, w);
        a_mulp(c, &l->in, d->r1, w);
        a_barrier(c);
        a_prep_after(c, router1_job, &g, d->r1, w, d->nr);
        a_mulp(c, &l->f1, d->r2, w);
        a_barrier(c);
        a_prep_after(c, router2_job, &g, d->r2, w, d->nr);
        a_mulp(c, &l->f2, d->r1, w);
        a_barrier(c);
        a_for(c, c->n, router3_job, &g);
        amoe m = l->moe;
        m.route = d->r1; m.route_s = w;
        a_moe(c, &m, d->h, d->y);
    }
    const layer *top = &d->l[a->n_layer - 1];
    a_for(c, c->n, step_job, &(zarg){.add = top->new2, .old = top->old2, .old_b = top->old2_b});
    a_output(c);
}
const archdef arch_zaya = {" zaya1 ", load, pass, reset};
