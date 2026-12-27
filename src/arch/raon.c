// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Raon-1: four residual streams that every block mixes anew (hyper-connections), delta attention or latent attention, and experts
// with a bounded activation (k_situ). The mix of the streams keeps their sum: it is given in coordinates of the matrices whose
// rows and columns add up to 0, and scaled down until no weight is negative.
#include "hc.h"
#include "moe.h"
#include "mla.h"
#include "recur.h"

typedef struct { mat fn; const float *scale, *base; } gate;             // rows: read [hc], write [hc], mix [hc - 1][hc - 1]
typedef struct { gate at[2]; const float *n1, *n2; kda kd; mla la; amoe moe; int32_t delta; } layer;
typedef struct { layer *l; rbuf b; hcs h; float *cur, *y, frame[8][8]; } model_t;

static gate gate_load(arch *a, const hcs *h, int64_t il, const char *fn, const char *scale, const char *base) {
    int64_t rows = 2 * h->hc + (h->hc - 1) * (h->hc - 1);
    return (gate){a_mat(a, il, fn, h->xs, rows, 1), a_vec(a, il, scale, 4, 1), a_vec(a, il, base, rows, 1)};
}
static void load(arch *a) {
    model_t *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, n = a->n_layer, hc = a_int(a, "hyper_connection.count", 0), hk = a_int(a, "attention.key_length_mla", 0);
    float beta = a_float(a, "activation.situ_beta", 0), linear = a_float(a, "activation.situ_linear_beta", 0);
    if (hc < 2 || (w & 15) || beta <= 0 || linear <= 0) bare_fail("unsupported Raon: %lld streams of %lld", hc, w);
    a_hc_init(a, &d->h, hc, 2 * hc + hc * hc);
    d->h.eps = a_float(a, "hyper_connection.epsilon", 1e-5f);
    d->h.magnitude = a_float(a, "hyper_connection.magnitude", 1);
    for (int i = 0; i < hc; i++) for (int j = 0; j < hc - 1; j++)       // columns: orthogonal, each one adds up to 0
        d->frame[i][j] = (i <= j ? 1.0f : i == j + 1 ? -(float)(j + 1) : 0.0f) / sqrtf((float)((j + 1) * (j + 2)));
    d->l = a_alloc((size_t)n * sizeof *d->l);
    a->recurrent = 1;
    for (int64_t i = 0; i < n; i++) {
        layer *l = &d->l[i];
        l->n1 = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1); l->n2 = a_vec(a, i, "blk.%lld.ffn_norm.weight", w, 1);
        l->at[0] = gate_load(a, &d->h, i, "blk.%lld.hc_attn_fn.weight", "blk.%lld.hc_attn_scale.weight", "blk.%lld.hc_attn_base.weight");
        l->at[1] = gate_load(a, &d->h, i, "blk.%lld.hc_ffn_fn.weight", "blk.%lld.hc_ffn_scale.weight", "blk.%lld.hc_ffn_base.weight");
        l->delta = a_int_at(a, "attention.head_count_kv", i, 1) == 0;
        if (l->delta) {
            kda_load(a, &l->kd, i, &d->b, a->n_head);
            l->kd.lower = a_float(a, "kda.gate_lower_bound", 0);
            if (l->kd.lower < -1e30f) l->kd.lower = 0;
            int64_t inner = l->kd.inner;                                // biases that the reference reads and does not use
            a_vec(a, i, "blk.%lld.attn_q.bias", inner, 0); a_vec(a, i, "blk.%lld.attn_k.bias", inner, 0); a_vec(a, i, "blk.%lld.attn_v.bias", inner, 0);
        } else {
            l->la = (mla){.n_head = a->n_head, .lora = a_int(a, "attention.kv_lora_rank", 0), .nope = hk - a->rot, .rot = a->rot,
                          .hv = a_int(a, "attention.value_length_mla", 0), .scale = 1.0f / sqrtf((float)hk),
                          .eps = a_float(a, "attention.latent_norm_rms_epsilon", 1e-6f)};
            l->la.gate = a_mat(a, i, "blk.%lld.attn_gate.weight", w, a->n_head * l->la.hv, 1);
            a_mla_load(a, &l->la, i, a_int(a, "attention.q_lora_rank", 0), 0, NULL);
        }
        amoe *m = &l->moe;
        if (i < a_int(a, "leading_dense_block_count", 0)) {
            *m = (amoe){.sh_ff = a_int_at(a, "feed_forward_length", i, 0)};
            m->sh_gate = a_mat(a, i, "blk.%lld.ffn_gate.weight", w, m->sh_ff, 1);
            m->sh_up = a_mat(a, i, "blk.%lld.ffn_up.weight", w, m->sh_ff, 1);
            m->sh_down = a_mat(a, i, "blk.%lld.ffn_down.weight", m->sh_ff, w, 1);
        } else a_moe_load(a, m, i);
        m->norm_eps = 1e-20f; m->situ = beta; m->situ_linear = linear;
        a_moe_room(a, m);
    }
    rbuf_alloc(&d->b);
    d->cur = a_batch(a, w); d->y = a_batch(a, w);
}
static void reset(arch *a) {
    model_t *d = a->priv;
    for (int64_t i = 0; i < a->n_layer; i++) if (d->l[i].delta) kda_reset(&d->l[i].kd);
}

typedef struct { const gate *g; const float *norm; } garg;
static void read_job(actx *c, int64_t t, void *p) {                     // the weights of this block, then cur = norm(what it reads)
    const garg *g = p;
    model_t *d = c->a->priv;
    hcs *h = &d->h;
    int64_t hc = h->hc, m = hc - 1, w = c->a->n_embd;
    float *x = h->g + t * h->gs, *mix = x + 2 * hc, r = 1.0f / sqrtf(h->ss[t] / (float)h->xs + h->eps), half[8][8], e[8][8], most = 0;
    const float *base = g->g->base, *scale = g->g->scale;
    for (int64_t i = 0; i < g->g->fn.rows; i++) x[i] = x[i] * r * scale[i < hc ? 0 : i < 2 * hc ? 1 : 2] + base[i];
    for (int64_t i = 0; i < 2 * hc; i++) x[i] = (i < hc ? 1.0f : h->magnitude) / (1.0f + expf(-x[i]));
    for (int i = 0; i < hc; i++) for (int j = 0; j < m; j++) {
        half[i][j] = 0;
        for (int k = 0; k < m; k++) half[i][j] += d->frame[i][k] * mix[j * m + k];
    }
    for (int i = 0; i < hc; i++) for (int j = 0; j < hc; j++) {         // from stream i to stream j
        e[j][i] = 0;
        for (int k = 0; k < m; k++) e[j][i] += half[i][k] * d->frame[j][k];
        most = fmaxf(most, -e[j][i] / ((i == j ? 0.5f : 0.0f) + 0.5f / (float)hc));
    }
    float eta = 1.0f / (1.0f + expf(-scale[3]));
    for (int i = 0; i < hc; i++) for (int j = 0; j < hc; j++) {
        float one = i == j ? 1.0f : 0.0f;
        mix[j * hc + i] = (e[j][i] / (1.0f + most) + 0.5f * one + 0.5f / (float)hc - one) * eta + one;
    }
    k_hc_read(d->cur + t * w, h->x + t * h->xs, x, hc, w);
    k_rmsnorm_eps(d->cur + t * w, d->cur + t * w, g->norm, (size_t)w, c->a->eps);
}
static void write_job(actx *c, int64_t t, void *p) {
    model_t *d = p;
    hcs *h = &d->h;
    const float *x = h->g + t * h->gs + h->hc;
    h->ss[t] = k_hc_write(h->x + t * h->xs, d->y + t * c->a->n_embd, x, x + h->hc, h->hc, c->a->n_embd);
}
static void pass(actx *c) {
    arch *a = c->a;
    model_t *d = a->priv;
    int64_t w = a->n_embd;
    a_hc_open(c, &d->h);
    for (int64_t i = 0; i < a->n_layer; i++) {
        const layer *l = &d->l[i];
        a_mul(c, &l->at[0].fn, d->h.x, d->h.xs, d->h.g, d->h.gs);
        garg g = {&l->at[0], l->n1};
        if (l->delta) {
            a_prep_after(c, read_job, &g, d->cur, w, w);
            kda_in(c, &l->kd, &d->b);
            a_barrier(c);
            kda_out(c, &l->kd, &d->b, d->y);
        } else {
            a_for(c, c->n, read_job, &g);
            a_mla(c, &l->la, d->cur, d->y);
        }
        a_for(c, c->n, write_job, d);
        a_mul(c, &l->at[1].fn, d->h.x, d->h.xs, d->h.g, d->h.gs);
        a_for(c, c->n, read_job, &(garg){&l->at[1], l->n2});
        a_moe(c, &l->moe, d->cur, d->y);
        a_for(c, c->n, write_job, d);
    }
    a_hc_head(c, &d->h, NULL);
    a_output(c);
}
const archdef arch_raon = {" raon1 ", load, pass, reset};
