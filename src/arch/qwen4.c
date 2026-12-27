// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Qwen4: four residual streams, each block reads a mix that is gated for every channel. Delta nets, every few layers attention
// that reads the best blocks of 4 tokens, experts, and in one layer a memory of the last three tokens.
#include <stdlib.h>
#include "hc.h"
#include "engram.h"
#include "indexer.h"
#include "moe.h"
#include "recur.h"
#include "../gpu/experts.h"

typedef struct {
    hclow attn_hc, ffn_hc;
    int64_t linear, ratio, module;
    gdn g;
    mat q, k, v, o, iq, ik;
    const float *qb, *kb, *vb, *q_norm, *k_norm, *iq_norm, *ik_norm;
    kvc kv;
    indexer x;
    __fp16 *raw;                            // [n_ctx][dim] keys of the indexer before the mean of a block
    amoe moe;
    mat gate, up, down;                     // without experts
} layer;
typedef struct {
    layer *l;
    hcs h;
    hclow head;
    rbuf r;
    engram e;
    mat key, value;                         // of the memory; norms and convolution [hc][n_embd]
    const float *key_norm, *query_norm, *conv_norm, *conv;
    int64_t taps, ring;
    float *ring_x, *key_buf, *value_buf;    // [ring][xs]: what the convolution over tokens reads
    picks p;
    layer next; hclow next_head; mat eh;    // the head that guesses a token more, if the file has one
    const float *e_norm, *h_norm; float *eh_in, *eh_out, *rows;     // [MAX_BATCH][2 n_embd], [MAX_BATCH][n_embd]; [MTP_LAG + a->batch + MTP_LAG][xs]: h.x is in there
    float *rope, *cur, *y;                  // cur, y [a->batch][n_embd]
    float *q, *q2, *k, *v, *iq, *ik, *g, *u;
    int64_t idx_heads, idx_dim, max_used;
} qwen4;

enum { LONG = 2048, PART = 640 };           // tokens of a pass; counters of a part of it

static void load_layer(arch *a, qwen4 *d, layer *l, int64_t i, int64_t rank, int memory) {
    int64_t w = a->n_embd, hd = a->head, qd = a->n_head * hd, kd = a->n_kv * hd;
    l->attn_hc = a_hcl_gate(a, &d->h, i, "blk.%lld.hc_attn", rank);
    l->ffn_hc = a_hcl_gate(a, &d->h, i, "blk.%lld.hc_ffn", rank);
    l->linear = a_int_at(a, "attention.recurrent_layers", i, 0);
    l->module = memory ? a_engram_module(&d->e, i) : -1;
    if (l->linear) { gdn_load(a, &l->g, i, &d->r); l->g.sigmoid = 1; }
    else {
        l->q = a_mat(a, i, "blk.%lld.attn_q.weight", w, 2 * qd, 1);
        l->k = a_mat(a, i, "blk.%lld.attn_k.weight", w, kd, 1);
        l->v = a_mat(a, i, "blk.%lld.attn_v.weight", w, kd, 1);
        l->o = a_mat(a, i, "blk.%lld.attn_output.weight", qd, w, 1);
        l->qb = a_vec(a, i, "blk.%lld.attn_q.bias", 2 * qd, 0); l->kb = a_vec(a, i, "blk.%lld.attn_k.bias", kd, 0);
        l->vb = a_vec(a, i, "blk.%lld.attn_v.bias", kd, 0);
        l->q_norm = a_vec(a, i, "blk.%lld.attn_q_norm.weight", hd, 1); l->k_norm = a_vec(a, i, "blk.%lld.attn_k_norm.weight", hd, 1);
        a_kv(a, &l->kv, hd, hd, a->n_kv, 0);
        l->ratio = a_int_at(a, "attention.compress_ratios", i, 0);
        if (l->ratio > 0) {
            l->x = (indexer){.heads = d->idx_heads, .dim = d->idx_dim, .pool = l->ratio, .top = a_int(a, "attention.indexer.top_k", 0) / l->ratio};
            a_picks(a, &l->x, &d->p);
            l->iq = a_mat(a, i, "blk.%lld.indexer.q_proj.weight", w, d->idx_heads * d->idx_dim, 1);
            l->ik = a_mat(a, i, "blk.%lld.indexer.k_proj.weight", w, d->idx_dim, 1);
            l->iq_norm = a_vec(a, i, "blk.%lld.indexer.q_norm.weight", d->idx_dim, 1);
            l->ik_norm = a_vec(a, i, "blk.%lld.indexer.k_norm.weight", d->idx_dim, 1);
            l->raw = a_alloc((size_t)(a->n_ctx * d->idx_dim) * 2);
            l->x.key = a_alloc((size_t)((a->n_ctx / l->ratio + 1) * d->idx_dim) * 2);
        }
    }
    if (a_tensor(a, i, "blk.%lld.ffn_gate_inp.weight")) {
        a_moe_load(a, &l->moe, i);
        l->moe.gating = MOE_SOFTMAX; l->moe.norm = 1;
    } else {
        l->gate = a_mat(a, i, "blk.%lld.ffn_gate.weight", w, a->n_ff, 1);
        l->up = a_mat(a, i, "blk.%lld.ffn_up.weight", w, a->n_ff, 1);
        l->down = a_mat(a, i, "blk.%lld.ffn_down.weight", a->n_ff, w, 1);
    }
    if (l->module >= 0) {
        d->key = a_mat(a, i, "blk.%lld.ple_key.weight", d->e.heads * d->e.dim, d->h.xs, 1);
        d->value = a_mat(a, i, "blk.%lld.ple_value.weight", d->e.heads * d->e.dim, w, 1);
        d->key_norm = a_vec(a, i, "blk.%lld.ple_norm_key.weight", d->h.xs, 1);
        d->query_norm = a_vec(a, i, "blk.%lld.ple_norm_query.weight", d->h.xs, 1);
        d->conv_norm = a_vec(a, i, "blk.%lld.ple_norm_conv.weight", d->h.xs, 1);
        d->taps = a_int(a, "ple.conv_kernel", 0);
        const float *c = a_vec(a, i, "blk.%lld.ple_conv1d.weight", d->taps * d->h.xs, 1);
        float *t = a_alloc((size_t)(d->taps * d->h.xs) * 4);
        for (int64_t j = 0; j < d->h.xs; j++) for (int64_t k = 0; k < d->taps; k++) t[k * d->h.xs + j] = c[j * d->taps + k];
        d->conv = t;
        d->ring = (d->taps - 1) * d->e.grams + MAX_BATCH;
        d->ring_x = a_alloc((size_t)(d->ring * d->h.xs) * 4);
        d->key_buf = a_batch(a, d->h.xs); d->value_buf = a_batch(a, w);
    }
}
static void load_mtp(arch *a, qwen4 *d, int64_t rank) {
    int64_t i = a->n_layer, w = a->n_embd, xs = d->h.xs;
    if (!a_tensor(a, i, "blk.%lld.nextn.eh_proj.weight") || a_int_at(a, "attention.recurrent_layers", i, 0)) return;
    load_layer(a, d, &d->next, i, rank, 0);
    d->next.moe.decode_only = 1;
    d->next_head = a_hcl_gate(a, &d->h, i, "blk.%lld.nextn.hc_head", rank);
    d->eh = a_mat(a, i, "blk.%lld.nextn.eh_proj.weight", 2 * w, w, 1);
    d->e_norm = a_vec(a, i, "blk.%lld.nextn.enorm.weight", w, 1); d->h_norm = a_vec(a, i, "blk.%lld.nextn.hnorm.weight", xs, 1);
    d->eh_in = a_batch(a, 2 * w); d->eh_out = a_batch(a, w);
    d->rows = a_alloc((size_t)((a->batch + 2 * MTP_LAG) * xs) * 4);
    d->h.x = d->rows + MTP_LAG * xs;
    a->mtp.text = a_alloc((size_t)(a->n_ctx + 1) * 4);
    a->mtp.has = a->mtp.way = a->mtp.best = 1;
    a->mtp.right = 0.7f; a->mtp.left = 16;   // the first guesses, before arch_step compares
    for (int i = 0; i < MT_LEVELS; i++) a->mtp.rate[i] = ((float)i + 0.5f) / MT_LEVELS;
}

static void load(arch *a) {
    qwen4 *d = a->priv = a_alloc(sizeof *d);
    a->batch = a->n_ctx < LONG ? (a->n_ctx + MAX_BATCH - 1) / MAX_BATCH * MAX_BATCH : LONG;
    int64_t w = a->n_embd, hd = a->head, qd = a->n_head * hd, kd = a->n_kv * hd, rank = a_int(a, "hyper_connection.low_rank", 0);
    d->l = a_alloc((size_t)a->n_layer * sizeof *d->l);
    a_hc_init(a, &d->h, a_int(a, "hyper_connection.count", 0), rank + 2 * a_int(a, "hyper_connection.count", 0));
    d->head = a_hcl_gate(a, &d->h, -1, "output_hc", rank);
    a->out_norm = NULL;
    d->idx_heads = a_int(a, "attention.indexer.head_count", 0); d->idx_dim = a_int(a, "attention.indexer.key_length", 0);
    int memory = a_engram_init(a, &d->e, ENGRAM_EOS), any = 0;
    if (memory && d->e.modules != 1) bare_fail("%lld layers with n-gram memory: only one is supported", d->e.modules, 0);
    for (int64_t i = 0; i < a->n_layer; i++) {
        load_layer(a, d, &d->l[i], i, rank, memory);
        if (d->l[i].moe.used > d->max_used) d->max_used = d->l[i].moe.used;
        any |= !d->l[i].linear;
    }
    if (model_mtp) load_mtp(a, d, rank);
    if (a->mtp.has) for (int64_t i = 0; i < a->n_layer; i++) if (d->l[i].linear) gdn_guesses(&d->l[i].g);
    if (d->e.table.w && !d->key.w) bare_fail("the layer of the n-gram memory is outside of the model", 0, 0);
    rbuf_alloc(&d->r);
    rope_scale s = a_rope_scale(a);
    d->rope = a_rope(a, a->rot, a_float(a, "rope.freq_base", 10000.0f), NULL, &s);
    d->cur = a_wide(a, w); d->y = a_wide(a, w);
    a_moe_show(d->cur, a->batch * w); a_moe_show(d->y, a->batch * w);
    if (any) {
        if (a->rot > hd || a->rot > d->idx_dim) bare_fail("RoPE of %lld values does not fit the heads", a->rot, 0);
        d->q = a_batch(a, 2 * qd); d->q2 = a_batch(a, qd); d->k = a_batch(a, kd); d->v = a_batch(a, kd);
        if (d->idx_heads) { d->iq = a_batch(a, d->idx_heads * d->idx_dim); d->ik = a_batch(a, d->idx_dim); }
    }
    if (a->n_ff) { d->g = a_batch(a, a->n_ff); d->u = a_batch(a, a->n_ff); }
    a->recurrent = 1;
    if (a->stages < a->n_layer * 128 + 256 + 2 * PART) a->stages = a->n_layer * 128 + 256 + 2 * PART;     // a few layers need the two sets of a long pass as well
}
static void reset(arch *a) {
    qwen4 *d = a->priv;
    for (int64_t i = 0; i < a->n_layer; i++) if (d->l[i].linear) gdn_reset(&d->l[i].g);
}

typedef struct { qwen4 *d; const layer *l; hcs *h; } arg;

// ---- attention. A head of attn_q is the query and then the gate of its result.
static void split_job(actx *c, int64_t t, void *p) {
    qwen4 *d = ((arg *)p)->d;
    const layer *l = ((arg *)p)->l;
    arch *a = c->a;
    int64_t hd = a->head;
    float *q = d->q + t * A_STRIDE(2 * a->n_head * hd), *k = d->k + t * A_STRIDE(a->n_kv * hd);
    if (l->qb) k_add(q, l->qb, (size_t)(2 * a->n_head * hd));
    if (l->kb) k_add(k, l->kb, (size_t)(a->n_kv * hd));
    if (l->vb) k_add(d->v + t * A_STRIDE(a->n_kv * hd), l->vb, (size_t)(a->n_kv * hd));
    for (int64_t h = 0; h < a->n_head; h++) k_rmsnorm_eps(d->q2 + t * A_STRIDE(a->n_head * hd) + h * hd, q + 2 * h * hd, l->q_norm, (size_t)hd, a->eps);
    for (int64_t h = 0; h < a->n_kv; h++) k_rmsnorm_eps(k + h * hd, k + h * hd, l->k_norm, (size_t)hd, a->eps);
}
static void gate_job(actx *c, int64_t t, void *p) {
    qwen4 *d = ((arg *)p)->d;
    int64_t hd = c->a->head, n = c->a->n_head;
    for (int64_t h = 0; h < n; h++) k_sigmoid_mul(d->q2 + t * A_STRIDE(n * hd) + h * hd, d->q + t * A_STRIDE(2 * n * hd) + (2 * h + 1) * hd, (size_t)hd);
}
static void raw_job(actx *c, int64_t t, void *p) {          // the queries are only needed when there is a choice
    qwen4 *d = ((arg *)p)->d;
    const layer *l = ((arg *)p)->l;
    int64_t n = d->idx_dim, at = c->pos + t;
    k_to_f16(l->raw + at * n, d->ik + t * A_STRIDE(n), (size_t)n);
    if (a_pick_all(c, &l->x)) return;
    float *q = d->iq + t * A_STRIDE(d->idx_heads * n);
    for (int64_t h = 0; h < d->idx_heads; h++) {
        k_rmsnorm_eps(q + h * n, q + h * n, l->iq_norm, (size_t)n, c->a->eps);
        k_rope_any(q + h * n, d->rope + at * c->a->rot, (size_t)c->a->rot);
    }
}
static void block_job(actx *c, int64_t j, void *p) {        // the key of a block: the mean of its tokens, at the position of the first
    qwen4 *d = ((arg *)p)->d;
    const layer *l = ((arg *)p)->l;
    int64_t n = d->idx_dim, b = c->pos / l->ratio + j;
    float *s = c->scratch;
    memset(s, 0, (size_t)n * 4);
    for (int64_t i = 0; i < l->ratio; i++) for (int64_t k = 0; k < n; k++) s[k] += (float)l->raw[(b * l->ratio + i) * n + k];
    k_scale(s, (size_t)n, 1.0f / (float)l->ratio);
    k_rmsnorm_eps(s, s, l->ik_norm, (size_t)n, c->a->eps);
    k_rope_any(s, d->rope + b * l->ratio * c->a->rot, (size_t)c->a->rot);
    k_to_f16(l->x.key + b * n, s, (size_t)n);
}
static void attention(actx *c, qwen4 *d, const layer *l, const float *x, float *y) {
    arch *a = c->a;
    int64_t w = a->n_embd, qs = A_STRIDE(2 * a->n_head * a->head), os = A_STRIDE(a->n_head * a->head), ks = A_STRIDE(a->n_kv * a->head), picked = 0;
    int64_t is = A_STRIDE(d->idx_heads * d->idx_dim);
    arg g = {d, l, NULL};
    a_prep(c, x, w, w);
    a_mulp(c, &l->q, d->q, qs); a_mulp(c, &l->k, d->k, ks); a_mulp(c, &l->v, d->v, ks);
    if (l->ratio) {
        a_mulp(c, &l->ik, d->ik, A_STRIDE(d->idx_dim));
        if (!a_pick_all(c, &l->x)) a_mulp(c, &l->iq, d->iq, is);
    }
    a_barrier(c);
    if (l->ratio) {
        int64_t blocks = (c->pos + c->n) / l->ratio - c->pos / l->ratio;
        a_for(c, c->n, raw_job, &g);
        if (blocks) a_for(c, blocks, block_job, &g);
        picked = a_pick(c, &l->x, &d->p, d->iq, is, NULL, 0, 1.0f / sqrtf((float)d->idx_dim));
    }
    a_ahead(c, &l->o);
    a_attend(c, &(aattn){.kv = &l->kv, .n_head = a->n_head, .q = d->q2, .qs = os, .k = d->k, .v = d->v, .ks = ks, .vs = ks, .rope = d->rope, .rot = a->rot,
                         .out = d->q2, .os = os, .first = split_job, .arg = &g,
                         .run = picked ? d->p.run : NULL, .runs = d->p.runs, .rs = d->p.rs});
    a_prep_after(c, gate_job, &g, d->q2, os, a->n_head * a->head);
    a_mulp(c, &l->o, y, w);
    a_barrier(c);
}

// ---- the memory: x[s] += value sigmoid(root(key[s] . x[s])), and the same through a convolution over every third token
static void memory_job(actx *c, int64_t j, void *p) {
    qwen4 *d = ((arg *)p)->d;
    const hcs *h = ((arg *)p)->h;
    int64_t w = c->a->n_embd, t = j / h->hc, s = j % h->hc;
    float *x = h->x + t * h->xs + s * w, *key = d->key_buf + t * h->xs + s * w, *q = c->scratch;
    float *slot = d->ring_x + (c->pos + t) % d->ring * h->xs + s * w;
    k_rmsnorm_eps(key, key, d->key_norm + s * w, (size_t)w, c->a->eps);
    k_rmsnorm_eps(q, x, d->query_norm + s * w, (size_t)w, c->a->eps);
    float dot = k_dotf(key, q, (size_t)w) / sqrtf((float)w), open = dot == 0 ? 0.5f : engram_gate(dot);
    const float *v = d->value_buf + t * w;
    for (int64_t i = 0; i < w; i++) q[i] = v[i] * open;
    k_add(x, q, (size_t)w);
    k_rmsnorm_eps(slot, q, d->conv_norm + s * w, (size_t)w, c->a->eps);
}
static void conv_job(actx *c, int64_t j, void *p) {
    qwen4 *d = ((arg *)p)->d;
    const hcs *h = ((arg *)p)->h;
    int64_t w = c->a->n_embd, t = j / h->hc, s = j % h->hc;
    float *o = c->scratch;
    memset(o, 0, (size_t)w * 4);
    for (int64_t k = 0; k < d->taps; k++) {
        int64_t at = c->pos + t - (d->taps - 1 - k) * d->e.grams;
        if (at < 0) continue;
        const float *v = d->ring_x + at % d->ring * h->xs + s * w, *f = d->conv + k * h->xs + s * w;
        for (int64_t i = 0; i < w; i++) o[i] += v[i] * f[i];
    }
    a_act(A_SILU, o, (size_t)w);
    k_add(h->x + t * h->xs + s * w, o, (size_t)w);
}
static void memory(actx *c, qwen4 *d, const layer *l, hcs *h) {
    arg g = {d, l, h};
    a_engram_rows(c, &d->e, l->module, NULL);
    a_prep(c, d->e.rows, A_STRIDE(d->e.heads * d->e.dim), d->e.heads * d->e.dim);
    a_mulp(c, &d->key, d->key_buf, h->xs);
    a_mulp(c, &d->value, d->value_buf, c->a->n_embd);
    a_barrier(c);
    a_for(c, c->n * h->hc, memory_job, &g);
    a_for(c, c->n * h->hc, conv_job, &g);
}

static void glu_job(actx *c, int64_t t, void *p) {
    qwen4 *d = p;
    int64_t s = A_STRIDE(c->a->n_ff);
    k_swiglu(d->g + t * s, d->u + t * s, (size_t)c->a->n_ff);
}

// The experts take all tokens of a pass at once: each one is read and unpacked for all that chose it. What comes before them takes
// MAX_BATCH at a time, which is what the matrix unit and its buffers are made for.
static uint64_t prof_hc, prof_gdn, prof_attn, prof_moe, prof_out, prof_head, prof_steps;
__attribute__((destructor)) static void dump_q4_prof(void) {
    if (!prof_steps || !getenv("BARE_PROF")) return;
    double tick = (double)__builtin_arm_rsr64("cntfrq_el0") * 1e-3 * (double)prof_steps;
    fprintf(stderr, "[q4prof | steps=%llu | hc=%.2f ms | gdn=%.2f ms | attn=%.2f ms | moe=%.2f ms | out=%.2f ms | head=%.2f ms]\n",
            (unsigned long long)prof_steps, prof_hc / tick, prof_gdn / tick, prof_attn / tick, prof_moe / tick, prof_out / tick, prof_head / tick);
}

static void before_experts(actx *c, qwen4 *d, int64_t i, hcs *h, float *cur, float *y) {
    arch *a = c->a;
    layer *l = &d->l[i];
    int64_t w = a->n_embd;
    uint64_t t0 = !c->tid && c->n <= 2 ? __builtin_arm_rsr64("cntvct_el0") : 0, t1;
    if (i) a_hcl_post(c, h, y, l->module >= 0 ? NULL : &l->attn_hc);    // the end of the layer before
    else if (l->module < 0) a_hcl_norm(c, h, &l->attn_hc);
    if (l->module >= 0) { memory(c, d, l, h); a_hcl_norm(c, h, &l->attn_hc); }
    a_hcl_pre(c, h, &l->attn_hc, cur);
    if (t0) { t1 = __builtin_arm_rsr64("cntvct_el0"); prof_hc += t1 - t0; t0 = t1; }
    if (l->linear) {
        a_prep(c, cur, w, w);
        gdn_in(c, &l->g, &d->r);
        a_barrier(c);
        gdn_out(c, &l->g, &d->r, y);
        if (t0) { t1 = __builtin_arm_rsr64("cntvct_el0"); prof_gdn += t1 - t0; t0 = t1; }
    } else {
        attention(c, d, l, cur, y);
        if (t0) { t1 = __builtin_arm_rsr64("cntvct_el0"); prof_attn += t1 - t0; t0 = t1; }
    }
    a_hcl_post(c, h, y, &l->ffn_hc);
    a_hcl_pre(c, h, &l->ffn_hc, cur);
    if (t0) prof_hc += __builtin_arm_rsr64("cntvct_el0") - t0;
    if (l->moe.n_exp) return;
    int64_t fs = A_STRIDE(a->n_ff);
    a_prep(c, cur, w, w);
    a_mulp(c, &l->gate, d->g, fs); a_mulp(c, &l->up, d->u, fs);
    a_barrier(c);
    a_prep_after(c, glu_job, d, d->g, fs, a->n_ff);
    a_mulp(c, &l->down, y, w);
    a_barrier(c);
}
// ---- the head that guesses. Its entry t takes the streams after token t and token t + 1, and guesses token t + 2: a layer like the
// others with keys and values of its own. Only the last entry needs more than those.
static void text_job(actx *c, int64_t j, void *p) {
    arch *a = c->a;
    (void)j; (void)p;
    memcpy(a->mtp.text + c->pos, c->e->tokens, (size_t)c->n * 4);
}
static void lag_job(actx *c, int64_t j, void *p) {          // what the head has not read goes in front of the rows of this pass
    const qwen4 *d = p;
    arch *a = c->a;
    int64_t xs = d->h.xs;
    (void)j;
    memmove(d->rows + (MTP_LAG - a->mtp.lag) * xs, d->rows + (MTP_LAG + a->mtp.from - a->mtp.base) * xs, (size_t)(a->mtp.lag * xs) * 4);
    a->mtp.base = c->pos;
}
static void eh_job(actx *c, int64_t t, void *p) {
    const qwen4 *d = ((arg *)p)->d;
    const hcs *h = ((arg *)p)->h;
    int64_t w = c->a->n_embd;
    float *in = d->eh_in + t * h->hc * 2 * w, *x = h->x + t * h->xs;
    bare_embed_row(c->e, c->a->mtp.text[c->pos + t + 1], in);
    k_rmsnorm_eps(in, in, d->e_norm, (size_t)w, c->a->eps);
    k_rmsnorm_eps(x, x, d->h_norm, (size_t)h->xs, c->a->eps);
    for (int64_t s = 0; s < h->hc; s++) { if (s) memcpy(in + 2 * s * w, in, (size_t)w * 4); memcpy(in + (2 * s + 1) * w, x + s * w, (size_t)w * 4); }
}
static void keys_job(actx *c, int64_t t, void *p) {
    qwen4 *d = ((arg *)p)->d;
    const layer *l = ((arg *)p)->l;
    arch *a = c->a;
    float *k = d->k + t * A_STRIDE(a->n_kv * a->head);
    if (l->kb) k_add(k, l->kb, (size_t)(a->n_kv * a->head));
    if (l->vb) k_add(d->v + t * A_STRIDE(a->n_kv * a->head), l->vb, (size_t)(a->n_kv * a->head));
    for (int64_t h = 0; h < a->n_kv; h++) k_rmsnorm_eps(k + h * a->head, k + h * a->head, l->k_norm, (size_t)a->head, a->eps);
    if (l->ratio) k_to_f16(l->raw + (c->pos + t) * d->idx_dim, d->ik + t * A_STRIDE(d->idx_dim), (size_t)d->idx_dim);
}
static void only_keys(actx *c, qwen4 *d, const layer *l, const float *x) {
    int64_t w = c->a->n_embd, ks = A_STRIDE(c->a->n_kv * c->a->head);
    arg g = {d, l, NULL};
    a_prep(c, x, w, w);
    a_mulp(c, &l->k, d->k, ks); a_mulp(c, &l->v, d->v, ks);
    if (l->ratio) a_mulp(c, &l->ik, d->ik, A_STRIDE(d->idx_dim));
    a_barrier(c);
    a_attend(c, &(aattn){.kv = &l->kv, .n_head = c->a->n_head, .k = d->k, .v = d->v, .ks = ks, .vs = ks, .rope = d->rope, .rot = c->a->rot, .first = keys_job, .arg = &g});
    int64_t blocks = l->ratio ? (c->pos + c->n) / l->ratio - c->pos / l->ratio : 0;
    if (blocks) a_for(c, blocks, block_job, &g);
}
static void entries(actx *c, qwen4 *d, int64_t base, int64_t from, int64_t n, int64_t last, aturns *turns) {     // last: this many of them in full, 0 or 1
    const layer *l = &d->next;
    int64_t w = c->a->n_embd, xs = d->h.xs, most = MAX_BATCH / d->h.hc;
    actx was = *c;
    // After an accepted 2-token pass, MTP_HEAD has n == 2 && last == 1: batch both entries
    // through eh (8 streams on AMX in 1 weight pass!) and paired attn_hc before splitting.
    if (!turns && n == 2 && last == 1 && c->e->few) {
        hcs h = d->h;
        c->pos = from;
        c->n = 2;
        h.x = d->rows + (MTP_LAG + from - base) * xs;
        a_for(c, 2, eh_job, &(arg){d, l, &h});
        a_prep_n(c, 2 * h.hc, d->eh_in, 2 * w, 2 * w);
        h.x = d->eh_out;
        a_mulp_n(c, 2 * h.hc, &d->eh, h.x, w);
        a_barrier(c);
        a_hcl_norm(c, &h, &l->attn_hc);
        a_hcl_pre(c, &h, &l->attn_hc, d->cur);
        c->n = 1;
        only_keys(c, d, l, d->cur);
        c->pos = from + 1;
        h.x = d->eh_out + xs;
        h.g = d->h.g + h.gs;
        attention(c, d, l, d->cur + w, d->y);
        a_hcl_post(c, &h, d->y, &l->ffn_hc);
        a_hcl_pre(c, &h, &l->ffn_hc, d->cur);
        a_moe(c, &l->moe, d->cur, d->y);
        a_hcl_post(c, &h, d->y, &d->next_head);
        a_hcl_pre(c, &h, &d->next_head, c->a->x);
        c->pos = was.pos; c->n = was.n;
        return;
    }
    for (int64_t at = 0; at < n; at += c->n) {
        int full = last && at == n - 1;
        hcs h = d->h;
        c->pos = from + at;
        c->n = full ? 1 : n - last - at < most ? n - last - at : most;
        h.x = d->rows + (MTP_LAG + c->pos - base) * xs;
        if (turns) a_turn(c, turns);
        a_for(c, c->n, eh_job, &(arg){d, l, &h});
        a_prep_n(c, c->n * h.hc, d->eh_in, 2 * w, 2 * w);
        h.x = d->eh_out;                    // its own streams: the kernels write 8 rows at a time
        a_mulp_n(c, c->n * h.hc, &d->eh, h.x, w);
        a_barrier(c);
        a_hcl_norm(c, &h, &l->attn_hc);
        a_hcl_pre(c, &h, &l->attn_hc, d->cur);
        if (!full) { only_keys(c, d, l, d->cur); continue; }
        attention(c, d, l, d->cur, d->y);
        a_hcl_post(c, &h, d->y, &l->ffn_hc);
        a_hcl_pre(c, &h, &l->ffn_hc, d->cur);
        a_moe(c, &l->moe, d->cur, d->y);
        a_hcl_post(c, &h, d->y, &d->next_head);
        a_hcl_pre(c, &h, &d->next_head, c->a->x);
    }
    c->pos = was.pos; c->n = was.n;
}

static void pass(actx *c) {
    arch *a = c->a;
    qwen4 *d = a->priv;
    int64_t w = a->n_embd, n = c->n, pos = c->pos, step = MAX_BATCH;
    while (n > 1 && n % step == 1) step -= 8;               // a part of one token would be computed like the next token of an answer
    aturns turns;
    int64_t mine = a->mtp.has ? a->mtp.n : 0, base = a->mtp.base, from = a->mtp.from;
    if (a->mtp.now) {
        uint64_t th = !c->tid ? __builtin_arm_rsr64("cntvct_el0") : 0;
        entries(c, d, base, from, mine, c->want != WANT_NONE, NULL);
        c->n = 1;
        a_output(c);
        if (th) prof_head += __builtin_arm_rsr64("cntvct_el0") - th;
        return;
    }
    if (n > step) a_turns(c, &turns, PART);
    if (a->mtp.has) { a_for(c, 1, text_job, NULL); a_for(c, 1, lag_job, d); }
    if (d->e.table.w) a_engram_open(c, &d->e);
    a_hc_open(c, &d->h);
    // With the GPU: it has the experts of one half while the CPU is before the experts of the other
    int halves = n > step && d->l[0].moe.gpu;
    // A small tail cannot hide the cost of reading an entire layer ahead.
    // Send both parts together once every choice is known, still summing in rank order.
    if (halves && d->l[0].moe.live && step == MAX_BATCH && n <= 2 * step && n * d->max_used <= GX_PAIRS) halves = 0;
    int64_t half = halves ? (n / step + 1) / 2 * step : n;
    for (int64_t i = 0; i <= a->n_layer; i++) for (int64_t begin = 0; begin < n; begin += half) {
        int64_t end = n - begin < half ? n : begin + half, from = begin;
        if (halves && i) { a_turn(c, &turns); a_moe_take(c); }
        if (i == a->n_layer && c->want == WANT_NONE) continue;
        if (i == a->n_layer && c->want != WANT_HIDDEN && from < (n - 1) / step * step) from = (n - 1) / step * step;        // the output only needs the last part
        for (int64_t at = from; at < end; at += step) {
            hcs h = d->h;
            h.x += at * h.xs; h.ss += at; h.g += at * h.gs;
            c->pos = pos + at; c->n = n - at < step ? n - at : step;
            if (n > step) a_turn(c, &turns);
            if (i < a->n_layer) { before_experts(c, d, i, &h, d->cur + at * w, d->y + at * w); continue; }
            a_hcl_post(c, &h, d->y + at * w, &d->head);
            a_hcl_pre(c, &h, &d->head, a->x + at * w);
        }
        c->pos = pos; c->n = end - begin;
        if (i < a->n_layer && d->l[i].moe.n_exp) {
            if (n > step) a_turn(c, &turns);
            uint64_t tm = !c->tid && n <= 2 ? __builtin_arm_rsr64("cntvct_el0") : 0;
            if (halves) a_moe_send(c, &d->l[i].moe, begin, end == n, d->cur, d->y); else a_moe(c, &d->l[i].moe, d->cur, d->y);
            if (tm) prof_moe += __builtin_arm_rsr64("cntvct_el0") - tm;
        }
        c->n = n;
    }
    if (mine) entries(c, d, pos, from, mine, 0, n > step ? &turns : NULL);
    uint64_t to = !c->tid && n <= 2 ? __builtin_arm_rsr64("cntvct_el0") : 0;
    a_output(c);
    if (to) { prof_out += __builtin_arm_rsr64("cntvct_el0") - to; prof_steps++; }
}
const archdef arch_qwen4 = {" qwen4exp ", load, pass, reset};
