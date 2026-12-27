// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Kimi K3 and K3.1. Most layers are delta attention (gdn.c), every few layers latent attention where nothing is rotated (mla.c);
// in K3.1 it reads only the positions that an indexer picks. Every block of layers starts a new sum of what its layers add, and
// each layer reads a mix of the sums of the blocks before and of the current one (depth.c). Experts work on a narrower row than
// the model, the shared expert does not.
#include "depth.h"
#include "mla.h"
#include "moe.h"
#include "recur.h"

typedef struct {
    int32_t latent;                         // attention: mla or kda
    const float *attn_norm, *ffn_norm, *attn_res, *ffn_res;     // norms after the mix; what the mix looks for
    mla at; kda kd;
    amoe ex;                                // in the first layers only its shared expert: a plain GLU
    mat down, up; const float *up_norm;     // to the row of the experts and back, or absent
} layer;
typedef struct { layer *l; rbuf b; depth states; int64_t block; const float *out_res; float *h, *y, *y2, *in, *out, *g, *u; } kimi;

// ---------------------------------------------------------------- loading

static void load_latent(arch *a, layer *l, int64_t i, int sparse) {
    int64_t w = a->n_embd, hk = a_int(a, "attention.key_length_mla", 0), hv = a_int(a, "attention.value_length_mla", 0);
    int64_t q_lora = a_tensor(a, i, "blk.%lld.attn_q_a.weight") ? a_int(a, "attention.q_lora_rank", 0) : 0;
    if (!a_tensor(a, i, "blk.%lld.attn_k_b.weight")) bare_fail("%s: layer %lld has no attn_k_b, convert it again", (int64_t)a->name, i);
    mla *m = &l->at;
    *m = (mla){.n_head = a->n_head, .lora = a_int(a, "attention.kv_lora_rank", 0), .nope = hk - a->rot, .rot = a->rot, .hv = hv, .scale = 1.0f / sqrtf((float)hk)};
    m->gate = a_mat(a, i, "blk.%lld.attn_gate.weight", w, a->n_head * hv, 0);
    if (sparse) {
        m->top = a_int(a, "attention.indexer.top_k", 0);
        if (m->top < 1 || !q_lora) bare_fail("%s: no indexer for layer %lld", (int64_t)a->name, i);
        if (a_int_at(a, "attention.indexer.types", i, 1)) {
            m->own = a_dsa_load(a, i, q_lora);
            m->own->eps = a_float(a, "attention.layer_norm_epsilon", 1e-5f); m->own->as_is = 1;
        }
    }
    a_mla_load(a, m, i, q_lora, 0, NULL);
}

static void load_delta(arch *a, kimi *d, layer *l, int64_t i) {
    kda *k = &l->kd;
    kda_load(a, k, i, &d->b, a->n_head);
    static const char *const unused[3] = {"blk.%lld.attn_q.bias", "blk.%lld.attn_k.bias", "blk.%lld.attn_v.bias"};
    for (int j = 0; j < 3; j++) a_tensor(a, i, unused[j]);      // the reference reads them and does not use them
    float lower = a_float(a, "kda.gate_lower_bound", -INFINITY);
    if (lower == -INFINITY) return;
    if (!(lower < 0)) bare_fail("%s: the decays need a lower bound under 0", (int64_t)a->name, 0);
    float *turned = a_alloc((size_t)a->n_head * 4);             // the file has -exp(A), as without a bound
    for (int64_t h = 0; h < a->n_head; h++) turned[h] = -k->a[h];
    k->a = turned; k->lower = lower;
}

static void load_ffn(arch *a, kimi *d, layer *l, int64_t i, int64_t dense) {
    int64_t w = a->n_embd, ff = a->n_ff;
    amoe *m = &l->ex;
    if (i >= dense) a_moe_load(a, m, i);
    else *m = (amoe){.sh_ff = ff, .sh_gate = a_mat(a, i, "blk.%lld.ffn_gate.weight", w, ff, 1), .sh_up = a_mat(a, i, "blk.%lld.ffn_up.weight", w, ff, 1),
                     .sh_down = a_mat(a, i, "blk.%lld.ffn_down.weight", ff, w, 1)};
    m->situ = a_float(a, "activation.situ_beta", 0); m->situ_linear = a_float(a, "activation.situ_linear_beta", 0);
    if (m->situ <= 0 || m->situ_linear <= 0) bare_fail("%s without the sizes of its activation", (int64_t)a->name, 0);
    a_moe_room(a, m);
    if (!m->dim) return;
    l->down = a_mat(a, i, "blk.%lld.ffn_routed_down.weight", w, m->dim, 1); l->up = a_mat(a, i, "blk.%lld.ffn_routed_up.weight", m->dim, w, 1);
    l->up_norm = a_vec(a, i, "blk.%lld.ffn_routed_norm.weight", m->dim, 0);
    if (m->dim & 31) bare_fail("experts of %lld columns", m->dim, 0);
    m->route = d->h;
    if (!d->in) { d->in = a_batch(a, m->dim); d->out = a_batch(a, m->dim); }
    if (m->sh_up.w && !d->g) { d->g = a_batch(a, m->sh_ff); d->u = a_batch(a, m->sh_ff); d->y2 = a_batch(a, w); }
}

static void load(arch *a) {
    kimi *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, n = a->n_layer, dense = a_int(a, "leading_dense_block_count", 0), sparse = !strcmp(a->name, "kimi-k31"), chosen = 0;
    d->l = a_alloc((size_t)n * sizeof *d->l);
    d->h = a_batch(a, w); d->y = a_batch(a, w);
    d->block = a_int(a, "attn_res.block_size", 0);
    if (d->block > 0) {
        d->states = (depth){.eps = a->eps, .raw = 1};
        a_depth_init(a, &d->states, (n + d->block - 1) / d->block);
        d->out_res = a_vec(a, 0, "output_res_score.weight", w, 1);
    }
    for (int64_t i = 0; i < n; i++) {
        layer *l = &d->l[i];
        l->attn_norm = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1); l->ffn_norm = a_vec(a, i, "blk.%lld.ffn_norm.weight", w, 1);
        if (d->block > 0) { l->attn_res = a_vec(a, i, "blk.%lld.attn_res_score.weight", w, 1); l->ffn_res = a_vec(a, i, "blk.%lld.ffn_res_score.weight", w, 1); }
        l->latent = a_int_at(a, "attention.head_count_kv", i, 0) != 0;
        if (l->latent) {
            load_latent(a, l, i, (int)sparse);
            if (l->at.own) chosen = 1;
            if (sparse && !chosen) bare_fail("layer %lld reads what no indexer has chosen", i, 0);
        } else load_delta(a, d, l, i);
        load_ffn(a, d, l, i, dense);
    }
    rbuf_alloc(&d->b);
    a->stages += n * 64;
    a->recurrent = 1;
}
static void reset(arch *a) {
    const kimi *d = a->priv;
    for (int64_t i = 0; i < a->n_layer; i++) if (!d->l[i].latent) kda_reset(&d->l[i].kd);
}

// ---------------------------------------------------------------- the pass

typedef struct { const kimi *d; const layer *l; int first, two; } karg;
static void sum_job(actx *c, int64_t t, void *p) {          // x += y (+ y2), or a new sum begins with y
    const karg *g = p;
    size_t w = (size_t)c->a->n_embd;
    float *x = c->a->x + t * c->a->n_embd, *y = g->d->y + t * c->a->n_embd;
    if (g->first) memcpy(x, y, w * 4); else k_add(x, y, w);
    if (g->two) k_add(x, g->d->y2 + t * c->a->n_embd, w);
}
static void norm_job(actx *c, int64_t t, void *p) {
    const karg *g = p;
    int64_t dim = g->l->ex.dim;
    if (g->l->up_norm) k_rmsnorm_eps(g->d->out + t * dim, g->d->out + t * dim, g->l->up_norm, (size_t)dim, c->a->eps);
}
static void situ_job(actx *c, int64_t t, void *p) {
    const karg *g = p;
    const amoe *m = &g->l->ex;
    int64_t s = A_STRIDE(m->sh_ff);
    (void)c;
    k_situ(g->d->u + t * s, g->d->g + t * s, (size_t)m->sh_ff, m->situ, m->situ_linear);
}

// What a layer reads: norm(mix of the first n states and x). The mix leaves x behind as state number n.
static void look_back(actx *c, const kimi *d, int64_t n, const float *query, const float *norm) {
    int64_t w = c->a->n_embd;
    if (query) a_depth_mix(c, &d->states, 0, n, c->a->x, query, 1, &norm, (float *const *)&d->h);
    else a_norm(c, c->a->x, w, d->h, w, norm, w, c->a->eps);
}

static void feed_forward(actx *c, const kimi *d, const layer *l) {      // h to y, and y2 with experts on a narrower row
    const amoe *m = &l->ex;
    int64_t w = c->a->n_embd, s = A_STRIDE(m->sh_ff);
    karg g = {.d = d, .l = l};
    if (!m->dim) { a_moe(c, m, d->h, d->y); return; }
    a_prep(c, d->h, w, w);
    a_mulp(c, &l->down, d->in, m->dim);
    if (m->sh_up.w) { a_mulp(c, &m->sh_gate, d->g, s); a_mulp(c, &m->sh_up, d->u, s); }
    a_barrier(c);
    a_moe(c, m, d->in, d->out);
    a_prep_after(c, norm_job, &g, d->out, m->dim, m->dim);
    a_mulp(c, &l->up, d->y, w);
    a_barrier(c);
    if (!m->sh_up.w) return;
    a_prep_after(c, situ_job, &g, d->u, s, m->sh_ff);
    a_mulp(c, &m->sh_down, d->y2, w);
    a_barrier(c);
}

static void pass(actx *c) {
    arch *a = c->a;
    const kimi *d = a->priv;
    int64_t w = a->n_embd, states = 0;
    for (int64_t i = 0; i < a->n_layer; i++) {
        const layer *l = &d->l[i];
        int first = d->block > 0 && i % d->block == 0;
        look_back(c, d, states, l->attn_res, l->attn_norm);
        states += first;
        if (l->latent) a_mla(c, &l->at, d->h, d->y);
        else {
            a_prep(c, d->h, w, w);
            kda_in(c, &l->kd, &d->b);
            a_barrier(c);
            kda_out(c, &l->kd, &d->b, d->y);
        }
        a_for(c, c->n, sum_job, &(karg){.d = d, .first = first});
        look_back(c, d, states, l->ffn_res, l->ffn_norm);
        feed_forward(c, d, l);
        a_for(c, c->n, sum_job, &(karg){.d = d, .two = l->ex.dim && l->ex.sh_up.w});
    }
    if (d->out_res) a_depth_mix(c, &d->states, 0, states, a->x, d->out_res, 1, NULL, &a->x);
    a_output(c);
}
const archdef arch_kimi = {" kimi-k3 kimi-k31 ", load, pass, reset};
