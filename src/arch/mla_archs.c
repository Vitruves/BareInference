// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// DeepSeek and the models built like it: latent attention, then a feed-forward network or experts.
#include "mla.h"
#include "moe.h"
#include <math.h>

typedef struct { mat q, k, v, o; const float *qb, *kb, *vb, *ob; kvc kv; } plain;       // attention as in Llama, for the first DeepSeek
typedef struct { const float *attn_norm, *ffn_norm; mla at; plain pl; mat gate, up, down; amoe ex; } layer;
typedef struct { layer *l; const float *rope; float *q, *k, *v, *h, *y, *g, *u; } deep;

static int is(const arch *a, const char *name) { return !strcmp(a->name, name); }

static void load_ffn(arch *a, layer *l, int64_t i, int64_t dense) {
    if (i >= dense) { a_moe_load(a, &l->ex, i); return; }
    l->gate = a_mat(a, i, "blk.%lld.ffn_gate.weight", a->n_embd, a->n_ff, 1);
    l->up = a_mat(a, i, "blk.%lld.ffn_up.weight", a->n_embd, a->n_ff, 1);
    l->down = a_mat(a, i, "blk.%lld.ffn_down.weight", a->n_ff, a->n_embd, 1);
}

static void load_plain(arch *a, layer *l, int64_t i) {
    int64_t w = a->n_embd, qd = a->n_head * a->head, kd = a->n_kv * a->head;
    l->pl.q = a_mat(a, i, "blk.%lld.attn_q.weight", w, qd, 1); l->pl.qb = a_vec(a, i, "blk.%lld.attn_q.bias", qd, 0);
    l->pl.k = a_mat(a, i, "blk.%lld.attn_k.weight", w, kd, 1); l->pl.kb = a_vec(a, i, "blk.%lld.attn_k.bias", kd, 0);
    l->pl.v = a_mat(a, i, "blk.%lld.attn_v.weight", w, kd, 1); l->pl.vb = a_vec(a, i, "blk.%lld.attn_v.bias", kd, 0);
    l->pl.o = a_mat(a, i, "blk.%lld.attn_output.weight", qd, w, 1); l->pl.ob = a_vec(a, i, "blk.%lld.attn_output.bias", w, 0);
    a_kv(a, &l->pl.kv, a->head, a->head, a->n_kv, 0);
}

// What the sparse layers of GLM-5.2 are when the file does not say: 1 has an indexer, 0 reads what the last indexer chose
static int64_t glm_indexer(const arch *a, int64_t i) { return a_int(a, "context_length", 0) < 1048576 || i < 2 || i % 4 == 2; }

static void load_sparse(arch *a, mla *m, int64_t i, int64_t q_lora, const float *rope, int64_t rot, float eps, int interleaved) {
    m->top = a_int(a, "attention.indexer.top_k", 0);
    if (m->top < 1) bare_fail("sparse attention that reads nothing", 0, 0);
    if (!is(a, "deepseek32") && !a_int_at(a, "attention.indexer.types", i, is(a, "glm-dsa") ? glm_indexer(a, i) : 1)) {
        if (!i) bare_fail("the first layer has no indexer", 0, 0);
        return;
    }
    m->own = a_dsa_load(a, i, q_lora);
    m->own->rope = rope; m->own->rot = rot; m->own->eps = eps; m->own->interleaved = interleaved;
    if (rot > m->own->x.dim || (rot & 15)) bare_fail("an indexer that rotates %lld of %lld values", rot, m->own->x.dim);
}

static void load(arch *a) {
    deep *d = a->priv = a_alloc(sizeof *d);
    d->l = a_alloc((size_t)a->n_layer * sizeof *d->l);
    int first = is(a, "deepseek"), large = is(a, "mistral-large4"), dots = is(a, "dots3note"), glm = is(a, "glm-dsa"), sparse = large || dots || glm || is(a, "deepseek32");
    int64_t w = a->n_embd, dense = a_int(a, "leading_dense_block_count", 0);
    int64_t lora = a_int(a, "attention.kv_lora_rank", 0), q_lora = a_int(a, "attention.q_lora_rank", 0);
    int64_t hk = a_int(a, "attention.key_length_mla", 0), hv = a_int(a, "attention.value_length_mla", 0);
    if (hk <= 0) { hk = a->head; hv = a_int(a, "attention.value_length", hk); }
    if (a_tensor(a, 0, "blk.%lld.attn_q.weight")) q_lora = 0;
    float scale = 1.0f, base = a_float(a, "rope.freq_base", 10000.0f), eps = glm ? 0 : large ? a_float(a, "attention.layer_norm_epsilon", 1e-5f) : 1e-6f;
    const float *freqs = a_vec(a, 0, "rope_freqs.weight", a->rot / 2, 0), *near = NULL;
    d->rope = a_mla_rope(a, a->rot, base, freqs, large ? 1.0f : 0.1f, first || large || dots ? NULL : &scale);
    if (dots) near = a_mla_rope(a, a->rot, a_float(a, "rope.freq_base_swa", base), freqs, 0.1f, NULL);
    for (int64_t i = 0; i < a->n_layer; i++) {
        layer *l = &d->l[i];
        l->attn_norm = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1);
        l->ffn_norm = a_vec(a, i, "blk.%lld.ffn_norm.weight", w, 1);
        if (first) load_plain(a, l, i);
        else {
            mla *m = &l->at;
            int64_t window = dots && a_int_at(a, "attention.sliding_window_pattern", i, 0) ? a_int(a, "attention.sliding_window", 0) : 0;
            int64_t rot = large && !a_int_at(a, "attention.rope_pattern", i, 1) ? 0 : a->rot, from = large ? a_int_at(a, "attention.kv_source_map", i, i) : i;
            *m = (mla){.n_head = a_int_at(a, "attention.head_count", i, a->n_head), .lora = lora, .rot = rot, .hv = hv, .rope = d->rope,
                       .temp = a_float(a, "attention.temperature_scale", 0), .temp_len = a_int(a, "attention.temperature_length", 0)};
            int64_t head = hk;
            if (window) {
                m->rope = near; m->lora = a_int(a, "attention.kv_lora_rank_swa", 0); m->hv = a_int(a, "attention.value_length_mla_swa", 0);
                head = a_int(a, "attention.key_length_mla_swa", 0);
            }
            m->nope = head - rot; m->scale = scale / sqrtf((float)head);
            if (large || dots) m->temp = 0;
            if (m->temp != 0 && m->temp_len < 1) bare_fail("attention with a temperature needs its length", 0, 0);
            if (large) { m->grow = a_vec(a, i, "blk.%lld.attn_ssmax.weight", m->n_head, 1); m->grow_b = a_vec(a, i, "blk.%lld.attn_ssmax.bias", m->n_head, 1); }
            if (dots) { m->gate = a_mat(a, i, "blk.%lld.attn_gate.weight", w, m->n_head, 1); m->k_norm = a_vec(a, i, "blk.%lld.attn_k_norm.weight", rot, 1); }
            if (sparse && !window) load_sparse(a, m, i, q_lora, d->rope, rot, eps, glm || large);
            if (from < 0 || from > i || (from < i && d->l[from].at.rot != rot)) bare_fail("layer %lld cannot share the cache of layer %lld", i, from);
            a_mla_load(a, m, i, q_lora, window, from < i ? &d->l[from].at : NULL);
        }
        load_ffn(a, l, i, dense);
        if (!l->ex.used) continue;
        if (first) { l->ex.gating = MOE_SOFTMAX; l->ex.norm = 0; }
        if (!a_int(a, "expert_gating_func", 0) && (glm || ((a->n_layer == 47 || a->n_layer == 48) && a->n_vocab == 154880))) l->ex.gating = MOE_SIGMOID;
        if (large) l->ex.probs_b = NULL;
    }
    if (large) a->m->cap = a_float(a, "final_logit_softcapping", 0);
    if (first) { d->q = a_batch(a, a->n_head * a->head); d->k = a_batch(a, a->n_kv * a->head); d->v = a_batch(a, a->n_kv * a->head); }
    d->h = a_wide(a, w); d->y = a_wide(a, w);
    d->g = a_batch(a, a->n_ff); d->u = a_batch(a, a->n_ff);
}

static void add_job(actx *c, int64_t t, void *p) { k_add(c->a->x + t * c->a->n_embd, (float *)p + t * c->a->n_embd, (size_t)c->a->n_embd); }
static void add_at_job(actx *c, int64_t t, void *p) { t += *(const int64_t *)p; add_job(c, t, ((deep *)c->a->priv)->y); }
static void glu_job(actx *c, int64_t t, void *p) {
    deep *d = p;
    int64_t s = A_STRIDE(c->a->n_ff);
    k_swiglu(d->g + t * s, d->u + t * s, (size_t)c->a->n_ff);
}
typedef struct { float *x; int64_t s; const float *b; int64_t n; } bias_arg;
static void bias_job(actx *c, int64_t t, void *p) { (void)c; const bias_arg *g = p; k_axpy(g->x + t * g->s, g->b, (size_t)g->n, 1.0f); }
static void bias(actx *c, float *x, int64_t s, const float *b, int64_t n) { if (b) a_for(c, c->n, bias_job, &(bias_arg){x, s, b, n}); }

static void attend_plain(actx *c, const deep *d, const plain *l, const float *x, float *y) {
    arch *a = c->a;
    int64_t w = a->n_embd, qd = a->n_head * a->head, kd = a->n_kv * a->head, qs = A_STRIDE(qd), ks = A_STRIDE(kd);
    a_prep(c, x, w, w);
    a_mulp(c, &l->q, d->q, qs); a_mulp(c, &l->k, d->k, ks); a_mulp(c, &l->v, d->v, ks);
    a_barrier(c);
    bias(c, d->q, qs, l->qb, qd); bias(c, d->k, ks, l->kb, kd); bias(c, d->v, ks, l->vb, kd);
    a_attend(c, &(aattn){.kv = &l->kv, .n_head = a->n_head, .q = d->q, .qs = qs, .k = d->k, .v = d->v, .ks = ks, .vs = ks,
                         .rope = d->rope, .rot = a->rot, .interleaved = 1, .out = d->q, .os = qs});
    a_mul(c, &l->o, d->q, qs, y, w);
    bias(c, y, w, l->ob, w);
}

static void part(actx *c, int64_t i, int64_t from) {
    arch *a = c->a;
    deep *d = a->priv;
    int64_t w = a->n_embd, fs = A_STRIDE(a->n_ff);
    float *x = a->x + from * w, *h = d->h + from * w, *y = d->y + from * w;
    if (i) a_for(c, c->n, add_at_job, &from);
    if (i == a->n_layer) return;
    layer *l = &d->l[i];
    a_norm(c, x, w, h, w, l->attn_norm, w, a->eps);
    if (l->pl.q.w) attend_plain(c, d, &l->pl, h, y); else a_mla(c, &l->at, h, y);
    a_for(c, c->n, add_at_job, &from);
    a_norm(c, x, w, h, w, l->ffn_norm, w, a->eps);
    if (l->ex.used) return;                 // a_long goes on
    a_prep(c, h, w, w);
    a_mulp(c, &l->gate, d->g, fs); a_mulp(c, &l->up, d->u, fs);
    a_barrier(c);
    a_for(c, c->n, glu_job, d);
    a_mul(c, &l->down, d->g, fs, y, w);
}
static const amoe *moe_of(const arch *a, int64_t i) { const layer *l = &((const deep *)a->priv)->l[i]; return l->ex.used ? &l->ex : NULL; }
static along long_of(const deep *d) { return (along){part, moe_of, d->h, d->y}; }
static void pass(actx *c) {
    along g = long_of(c->a->priv);
    a_long(c, &g);
    a_output(c);
}
static void load_all(arch *a) {
    a_long_load(a);
    load(a);
    const deep *d = a->priv;
    along g = long_of(d);
    int cut = 0, sparse = 0;                // what an indexer chose is used by the layers after it, for the tokens of one part
    for (int64_t i = 0; i < a->n_layer; i++) { cut |= d->l[i].ex.used != 0; sparse |= d->l[i].at.own != NULL; }
    a_long_open(a, cut && !sparse, &g);
}
const archdef arch_mla = {" deepseek2 deepseek mistral4 deepseek32 glm-dsa mistral-large4 dots3note ", load_all, pass, NULL};
