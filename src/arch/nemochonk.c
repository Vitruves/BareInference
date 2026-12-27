// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Nemochonk: three residual streams with fixed weights. Delta nets that learn three pairs per token, attention with one head of
// keys that reads the best tokens, experts in a latent space whose router looks at the streams before the attention.
#include "hc.h"
#include "indexer.h"
#include "kda.h"
#include "moe.h"

#define CLAMP 16.0f                         // of every squared ReLU: a constant of the model, not in the file
enum { STEPS = 3, KEY = 128, VALUE = 64 };
typedef struct {
    const float *attn_norm, *ffn_norm, *pre_norm, *read[3], *write[2], *mix[2];     // of the attention and the block after it; read[2]: router
    int64_t linear, ff;
    mat q, k, v, o, gate, alpha, beta;
    tconv conv;
    const float *a, *dt, *head_norm;
    float *s;                               // [heads][VALUE][KEY]
    mat iq, ik, iw;
    const float *iq_norm, *iq_b, *ik_norm, *ik_b;
    kvc kv;
    indexer x;
    amoe moe;
    mat up, down, lat_down, lat_up;         // up and down: of the shared expert when there are others
    const float *lat_norm;
} layer;
typedef struct {
    layer *l;
    hcs h;
    const float *head_read, *out_norm;
    rbuf r;
    picks p;
    int64_t heads, idx_heads, idx_dim, lat;
    float ln_eps, decay_min;
    float *cur, *y, *route, *low, *low2, *u, *q, *k, *v, *iq, *ik, *iw;
} nemo;

static void load(arch *a) {
    nemo *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, hc = a_int(a, "hyper_connection.count", 0), g = d->heads = a_int(a, "ssm.group_count", 0), qd = a->n_head * a->head;
    uint64_t len = 0;
    const char *space = a_str(a, "router_bias_space", &len);
    int logit = space && len == 5 && !memcmp(space, "logit", 5);
    if (!logit && !(space && len == 5 && !memcmp(space, "score", 5))) bare_fail("unknown space of the router bias", 0, 0);
    if (a_int(a, "ssm.state_size", 0) != KEY || a_int(a, "ssm.time_step_rank", 0) != g || a_int(a, "ssm.inner_size", 0) != VALUE * g || hc != 3)
        bare_fail("unsupported delta net: %lld heads, %lld streams", g, hc);
    d->l = a_alloc((size_t)a->n_layer * sizeof *d->l);
    a_hc_init(a, &d->h, hc, 0);
    d->head_read = a_vec(a, -1, "hc_head_read.weight", hc, 1);
    d->out_norm = a->out_norm; a->out_norm = NULL;
    if (!d->out_norm) bare_fail("the last norm is missing", 0, 0);
    d->ln_eps = a_float(a, "attention.layer_norm_epsilon", 1e-5f); d->decay_min = a_float(a, "ssm.decay_min", 0);
    d->idx_heads = a_int(a, "attention.indexer.head_count", 0); d->idx_dim = a_int(a, "attention.indexer.key_length", 0);
    d->lat = a_int(a, "moe_latent_size", 0);
    int64_t ff = 0, attn = 0;
    for (int64_t i = 0; i < a->n_layer; i++) {
        layer *l = &d->l[i];
        l->attn_norm = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1);
        l->read[0] = a_vec(a, i, "blk.%lld.hc_attn_read.weight", hc, 1);
        l->write[0] = a_vec(a, i, "blk.%lld.hc_attn_write.weight", hc, 1);
        l->mix[0] = a_vec(a, i, "blk.%lld.hc_attn_mix.weight", hc * hc, 1);
        l->linear = !a_int_at(a, "attention.head_count_kv", i, 0);
        if (l->linear) {
            int64_t ch = g * (KEY + STEPS * (KEY + VALUE));
            a->recurrent = 1;
            if (a->scratch < MAX_BATCH * (KEY + STEPS)) a->scratch = MAX_BATCH * (KEY + STEPS);
            l->q = a_mat(a, i, "blk.%lld.attn_q.weight", w, g * KEY, 1);
            l->k = a_mat(a, i, "blk.%lld.attn_k.weight", w, STEPS * g * KEY, 1);
            l->v = a_mat(a, i, "blk.%lld.attn_v.weight", w, STEPS * g * VALUE, 1);
            l->gate = a_mat(a, i, "blk.%lld.attn_gate.weight", w, g * VALUE, 1);
            l->alpha = a_mat(a, i, "blk.%lld.ssm_alpha.weight", w, g, 1); l->beta = a_mat(a, i, "blk.%lld.ssm_beta.weight", w, STEPS * g, 1);
            l->o = a_mat(a, i, "blk.%lld.attn_output.weight", g * VALUE, w, 1);
            tconv_load(a, &l->conv, i, "blk.%lld.ssm_conv1d.weight", NULL, a_int(a, "ssm.conv_kernel", 0), ch);
            l->a = a_vec(a, i, "blk.%lld.ssm_a.weight", g, 1); l->dt = a_vec(a, i, "blk.%lld.ssm_dt.bias", g, 1);
            l->head_norm = a_vec(a, i, "blk.%lld.ssm_norm.weight", g * VALUE, 1);
            l->s = a_alloc((size_t)(g * VALUE * KEY) * 4);
            rbuf_need(&d->r, ch + g * VALUE + A_STRIDE(g) + STEPS * g, g * VALUE, 0);
        } else {
            attn = 1;
            if (a_int_at(a, "attention.head_count_kv", i, 0) != 1) bare_fail("layer %lld: one head of keys is expected", i, 0);
            l->q = a_mat(a, i, "blk.%lld.attn_q.weight", w, qd, 1);
            l->k = a_mat(a, i, "blk.%lld.attn_k.weight", w, a->head, 1); l->v = a_mat(a, i, "blk.%lld.attn_v.weight", w, a->head, 1);
            l->o = a_mat(a, i, "blk.%lld.attn_output.weight", qd, w, 1);
            a_kv(a, &l->kv, a->head, a->head, 1, 0);
            l->iq = a_mat(a, i, "blk.%lld.indexer.attn_q_b.weight", w, d->idx_heads * d->idx_dim, 1);
            l->ik = a_mat(a, i, "blk.%lld.indexer.attn_k.weight", w, d->idx_dim, 1);
            l->iw = a_mat(a, i, "blk.%lld.indexer.proj.weight", w, d->idx_heads, 1);
            l->iq_norm = a_vec(a, i, "blk.%lld.indexer.q_norm.weight", w, 1); l->iq_b = a_vec(a, i, "blk.%lld.indexer.q_norm.bias", w, 1);
            l->ik_norm = a_vec(a, i, "blk.%lld.indexer.k_norm.weight", d->idx_dim, 1); l->ik_b = a_vec(a, i, "blk.%lld.indexer.k_norm.bias", d->idx_dim, 1);
            l->x = (indexer){.heads = d->idx_heads, .dim = d->idx_dim, .pool = 1, .top = a_int(a, "attention.indexer.top_k", 0)};
            l->x.key = a_alloc((size_t)(a->n_ctx * d->idx_dim) * 2);
            a_picks(a, &l->x, &d->p);
        }
        int experts = a_tensor(a, i, "blk.%lld.ffn_gate_inp.weight") != NULL;
        if (!experts && !a_tensor(a, i, "blk.%lld.ffn_up.weight")) continue;
        l->ffn_norm = a_vec(a, i, "blk.%lld.ffn_norm.weight", w, 1);
        l->read[1] = a_vec(a, i, "blk.%lld.hc_ffn_read.weight", hc, 1);
        l->write[1] = a_vec(a, i, "blk.%lld.hc_ffn_write.weight", hc, 1);
        l->mix[1] = a_vec(a, i, "blk.%lld.hc_ffn_mix.weight", hc * hc, 1);
        if (experts) {
            amoe *m = &l->moe;
            a_moe_load(a, m, i);
            if (m->gating != MOE_SIGMOID || m->dim != d->lat || m->gate.w || m->sh_gate.w || !m->sh_up.w || a_int(a, "expert_shared_count", 0) != 1)
                bare_fail("unsupported experts in layer %lld", i, 0);
            m->act = A_RELU2; m->clamp = CLAMP; m->bias_on_logits = logit; m->groups = 0;
            l->read[2] = a_vec(a, i, "blk.%lld.hc_moe_read.weight", hc, 1);
            l->pre_norm = a_vec(a, i, "blk.%lld.ffn_pre_exp_norm.weight", w, 1);
            l->lat_down = a_mat(a, i, "blk.%lld.ffn_latent_down.weight", w, d->lat, 1); l->lat_up = a_mat(a, i, "blk.%lld.ffn_latent_up.weight", d->lat, w, 1);
            l->lat_norm = a_vec(a, i, "blk.%lld.ffn_routed_norm.weight", d->lat, 1);
            l->up = m->sh_up; l->down = m->sh_down; l->ff = m->sh_ff;
            if (!d->route) { d->route = a_batch(a, w); d->low = a_batch(a, d->lat); d->low2 = a_batch(a, d->lat); }
            m->route = d->route;
        } else {
            l->ff = (int64_t)a_tensor(a, i, "blk.%lld.ffn_up.weight")->dims[1];
            l->up = a_mat(a, i, "blk.%lld.ffn_up.weight", w, l->ff, 1); l->down = a_mat(a, i, "blk.%lld.ffn_down.weight", l->ff, w, 1);
        }
        if (l->ff > ff) ff = l->ff;
    }
    rbuf_alloc(&d->r);
    d->cur = a_batch(a, w); d->y = a_batch(a, w); d->u = a_batch(a, ff ? ff : 32);
    if (attn) {
        d->q = a_batch(a, qd); d->k = a_batch(a, a->head); d->v = a_batch(a, a->head);
        d->iq = a_batch(a, d->idx_heads * d->idx_dim > w ? d->idx_heads * d->idx_dim : w); d->ik = a_batch(a, d->idx_dim); d->iw = a_batch(a, d->idx_heads);
    }
}
static void reset(arch *a) {
    nemo *d = a->priv;
    for (int64_t i = 0; i < a->n_layer; i++) if (d->l[i].linear) {
        memset(d->l[i].s, 0, (size_t)(d->heads * VALUE * KEY) * 4);
        memset(d->l[i].conv.hist, 0, (size_t)((d->l[i].conv.taps - 1) * d->l[i].conv.ch) * 4);
    }
}

typedef struct { nemo *d; const layer *l; } arg;

// ---- delta net: a row of the buffer is q, k and v of all steps (the channels of the convolution), gate, alpha, beta
static void channels(const arg *g, actx *c, int64_t c0, int64_t n, int unit) {
    const rbuf *b = &g->d->r;
    float *x = b->in + c0;
    tconv_run(&g->l->conv, c0, n, x, b->is, c->n, 1);
    if (unit) for (int64_t t = 0; t < c->n; t++) k_scale(x + t * b->is, (size_t)n, 1.0f / sqrtf(k_dotf(x + t * b->is, x + t * b->is, (size_t)n) + 1e-6f));
}
static void head_job(actx *c, int64_t h, void *p) {
    const arg *g = p;
    const nemo *d = g->d;
    const layer *l = g->l;
    const rbuf *b = &d->r;
    int64_t H = d->heads, s = b->is, ch = l->conv.ch;
    float *decay = c->scratch, *beta = decay + c->n * KEY;
    channels(g, c, h * KEY, KEY, 1);
    for (int64_t j = 0; j < STEPS; j++) {
        channels(g, c, (H + j * H + h) * KEY, KEY, 1);
        channels(g, c, (1 + STEPS) * H * KEY + (j * H + h) * VALUE, VALUE, 0);
    }
    for (int64_t t = 0; t < c->n; t++) {
        const float *f = b->in + t * s + ch + H * VALUE;
        float v = softplusf(f[h] + l->dt[h]) * l->a[h];
        if (d->decay_min < 0) v = fminf(fmaxf(v, d->decay_min), 0.0f);
        v = expf(v);
        for (int64_t i = 0; i < KEY; i++) decay[t * KEY + i] = v;
        for (int64_t j = 0; j < STEPS; j++) beta[t * STEPS + j] = 1.0f / (1.0f + expf(-f[A_STRIDE(H) + j * H + h]));
    }
    float *q = b->in + h * KEY, *out = b->mid + h * VALUE, *z = b->in + ch + h * VALUE;
    k_delta_net(l->s + h * VALUE * KEY, &(dnet){.rows = VALUE, .cols = KEY, .steps = STEPS, .q = q, .k = q + H * KEY, .v = b->in + (1 + STEPS) * H * KEY + h * VALUE,
                .beta = beta, .decay = decay, .out = out, .ks = H * KEY, .vs = H * VALUE, .bs = 1, .s = s, .ds = KEY, .bt = STEPS, .os = b->ms,
                .scale = 0.08838834764f}, c->n);        // 1 / sqrt(KEY)
    for (int64_t t = 0; t < c->n; t++) {
        a_act(A_SILU, z + t * s, VALUE);
        k_mulv(out + t * b->ms, z + t * s, VALUE);
        k_rmsnorm_eps(out + t * b->ms, out + t * b->ms, l->head_norm + h * VALUE, VALUE, c->a->eps);
    }
}
static void linear(actx *c, nemo *d, const layer *l, const float *x, float *y) {
    const rbuf *b = &d->r;
    int64_t w = c->a->n_embd, H = d->heads, ch = l->conv.ch;
    a_prep(c, x, w, w);
    a_mulp(c, &l->q, b->in, b->is); a_mulp(c, &l->k, b->in + H * KEY, b->is); a_mulp(c, &l->v, b->in + (1 + STEPS) * H * KEY, b->is);
    a_mulp(c, &l->gate, b->in + ch, b->is); a_mulp(c, &l->alpha, b->in + ch + H * VALUE, b->is); a_mulp(c, &l->beta, b->in + ch + H * VALUE + A_STRIDE(H), b->is);
    a_barrier(c);
    a_for(c, H, head_job, &(arg){d, l});
    a_mul(c, &l->o, b->mid, b->ms, y, w);
}

// ---- attention
static void key_job(actx *c, int64_t t, void *p) {          // and the input of the queries of the indexer, when there is a choice
    const arg *g = p;
    const nemo *d = g->d;
    int64_t n = d->idx_dim, w = c->a->n_embd;
    float *k = d->ik + t * A_STRIDE(n);
    k_layernorm(k, k, g->l->ik_norm, g->l->ik_b, (size_t)n, d->ln_eps);
    k_to_f16(g->l->x.key + (c->pos + t) * n, k, (size_t)n);
    if (!a_pick_all(c, &g->l->x)) k_layernorm(d->y + t * w, d->cur + t * w, g->l->iq_norm, g->l->iq_b, (size_t)w, d->ln_eps);
}
static void attention(actx *c, nemo *d, const layer *l, const float *x, float *y) {
    arch *a = c->a;
    int64_t w = a->n_embd, qs = A_STRIDE(a->n_head * a->head), ks = A_STRIDE(a->head), is = A_STRIDE(d->idx_heads * d->idx_dim), choose = !a_pick_all(c, &l->x);
    a_prep(c, x, w, w);
    a_mulp(c, &l->q, d->q, qs); a_mulp(c, &l->k, d->k, ks); a_mulp(c, &l->v, d->v, ks);
    a_mulp(c, &l->ik, d->ik, A_STRIDE(d->idx_dim));
    if (choose) a_mulp(c, &l->iw, d->iw, A_STRIDE(d->idx_heads));
    a_barrier(c);
    a_for(c, c->n, key_job, &(arg){d, l});
    if (choose) {
        a_mul(c, &l->iq, y, w, d->iq, is);
        a_pick(c, &l->x, &d->p, d->iq, is, d->iw, A_STRIDE(d->idx_heads), 1.0f / sqrtf((float)(d->idx_dim * d->idx_heads)));
    }
    a_attend(c, &(aattn){.kv = &l->kv, .n_head = a->n_head, .q = d->q, .qs = qs, .k = d->k, .v = d->v, .ks = ks, .vs = ks, .out = d->q, .os = qs,
                         .run = choose ? d->p.run : NULL, .runs = d->p.runs, .rs = d->p.rs});
    a_mul(c, &l->o, d->q, qs, y, w);
}

// ---- squared ReLU, alone or next to the experts
static void relu_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    float *u = g->d->u + t * A_STRIDE(g->l->ff);
    (void)c;
    for (int64_t i = 0; i < g->l->ff; i++) { float v = fminf(fmaxf(u[i], 0.0f), CLAMP); u[i] = v * v; }
}
static void latent_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    float *x = g->d->low2 + t * g->d->lat;
    k_rmsnorm_eps(x, x, g->l->lat_norm, (size_t)g->d->lat, c->a->eps);
}
static void add_job(actx *c, int64_t t, void *p) {
    const nemo *d = p;
    k_add(d->y + t * c->a->n_embd, d->cur + t * c->a->n_embd, (size_t)c->a->n_embd);
}
static void feed_forward(actx *c, nemo *d, const layer *l) {        // d->cur -> d->y
    int64_t w = c->a->n_embd, fs = A_STRIDE(l->ff);
    arg g = {d, l};
    a_mul(c, &l->up, d->cur, w, d->u, fs);
    a_prep_after(c, relu_job, &g, d->u, fs, l->ff);
    a_mulp(c, &l->down, l->moe.n_exp ? d->cur : d->y, w);
    a_barrier(c);
    if (!l->moe.n_exp) return;
    a_mul(c, &l->lat_down, d->route, w, d->low, d->lat);
    a_moe(c, &l->moe, d->low, d->low2);
    a_prep_after(c, latent_job, &g, d->low2, d->lat, d->lat);
    a_mulp(c, &l->lat_up, d->y, w);
    a_barrier(c);
    a_for(c, c->n, add_job, d);
}

static void pass(actx *c) {
    arch *a = c->a;
    nemo *d = a->priv;
    a_hc_open(c, &d->h);
    for (int64_t i = 0; i < a->n_layer; i++) {
        const layer *l = &d->l[i];
        a_hc_read(c, &d->h, l->read[0], l->attn_norm, d->cur);
        if (l->read[2]) a_hc_read(c, &d->h, l->read[2], l->pre_norm, d->route);
        if (l->linear) linear(c, d, l, d->cur, d->y); else attention(c, d, l, d->cur, d->y);
        a_hc_write(c, &d->h, l->write[0], l->mix[0], d->y);
        if (!l->ffn_norm) continue;
        a_hc_read(c, &d->h, l->read[1], l->ffn_norm, d->cur);
        feed_forward(c, d, l);
        a_hc_write(c, &d->h, l->write[1], l->mix[1], d->y);
    }
    a_hc_read(c, &d->h, d->head_read, d->out_norm, a->x);
    a_output(c);
}
const archdef arch_nemochonk = {" nemochonk ", load, pass, reset};
