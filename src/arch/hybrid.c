// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Models whose layers mix attention with recurrent layers (gdn.c, mamba.c, conv.c): what differs is a table filled by load.
#include "recur.h"
#include "moe.h"
#include "mla.h"

enum { ATTN = 1, GDN = 2, MAMBA1 = 4, MAMBA2 = 8, CONV = 16, KDA = 32, LATENT = 64, LIGHT = 128 };          // of a layer; Falcon-H1 has two side by side
enum { NO_FFN, GLU, RELU2, FUSED, EXPERTS };                             // FUSED: gate and up in one matrix

typedef struct {
    mat qkv, q, k, v, o, gate;
    const float *qb, *kb, *vb, *qkvb, *ob, *qn, *kn, *rope;
    kvc kv;
    int64_t n_head, qw, kw, vw, qg;         // widths of q, k, v; qg: that of the gates between the heads of q (Qwen3-Next)
    int32_t each;                           // qn, kn: weights for each head
    float scale;
} attn;
typedef struct {
    int32_t mix, ffn;
    const float *n1, *n2, *p1, *p2;         // norms before and after the mixer and the feed-forward block
    attn at; gdn g; mamba1 m1; mamba2 m2; sconv sc; kda kd; lightning li; mla la;
    mat gate, up, down; const float *gate_b, *up_b, *down_b;
    mat lat_down, lat_up;                   // Nemotron 3 Super: the experts are narrower than the model
    int64_t ff; float clamp;                // of the GLU, as in amoe
    amoe moe;
} layer;
typedef struct { layer *l; rbuf b; float *h, *y, *y2, *lat, *lat2; float residual, keep; int32_t inter; int64_t at_w; } model_t;
                                                                        // keep: of h, which replaces x in the sum x = y + h (MiniMax-01); 0: x += y

// ---------------------------------------------------------------- attention

static void attn_load(arch *a, model_t *d, attn *t, int64_t il, const float *rope, int64_t window, int gated) {
    int64_t w = a->n_embd, nh = t->n_head = a_int_at(a, "attention.head_count", il, 0), kv = a_int_at(a, "attention.head_count_kv", il, nh);
    if (nh < 1 || kv < 1 || nh % kv) bare_fail("unsupported attention: %lld heads, %lld of keys", nh, kv);
    int64_t hk = a_int(a, "attention.key_length", w / nh), hv = a_int(a, "attention.value_length", w / nh);
    t->qw = nh * hk; t->kw = kv * hk; t->vw = kv * hv; t->qg = gated ? t->qw : 0;
    if (gated && hk != hv) bare_fail("gated attention with keys of %lld and values of %lld", hk, hv);
    t->qkv = a_mat(a, il, "blk.%lld.attn_qkv.weight", w, t->qw + t->qg + t->kw + t->vw, 0);
    if (!t->qkv.w) {
        t->q = a_mat(a, il, "blk.%lld.attn_q.weight", w, t->qw + t->qg, 1);
        t->k = a_mat(a, il, "blk.%lld.attn_k.weight", w, t->kw, 1);
        t->v = a_mat(a, il, "blk.%lld.attn_v.weight", w, t->vw, 1);
    }
    t->qkvb = a_vec(a, il, "blk.%lld.attn_qkv.bias", t->qw + t->qg + t->kw + t->vw, 0);
    t->qb = a_vec(a, il, "blk.%lld.attn_q.bias", t->qw + t->qg, 0);
    t->kb = a_vec(a, il, "blk.%lld.attn_k.bias", t->kw, 0);
    t->vb = a_vec(a, il, "blk.%lld.attn_v.bias", t->vw, 0);
    t->o = a_mat(a, il, "blk.%lld.attn_output.weight", nh * hv, w, 1);
    t->ob = a_vec(a, il, "blk.%lld.attn_output.bias", w, 0);
    const gtensor *qn = a_tensor(a, il, "blk.%lld.attn_q_norm.weight");
    t->each = qn && qn->dims[1] > 1;
    if (qn) {
        t->qn = a_vec(a, il, "blk.%lld.attn_q_norm.weight", t->each ? t->qw : hk, 1);
        t->kn = a_vec(a, il, "blk.%lld.attn_k_norm.weight", t->each ? t->kw : hk, 1);
        if (hk & 15) bare_fail("unsupported size of attention heads: %lld", hk, 0);
    }
    t->rope = rope;
    a_kv(a, &t->kv, hk, hv, kv, window);
    int64_t all = t->qw + t->qg + t->kw + t->vw;
    if (all > d->at_w) d->at_w = A_STRIDE(all + nh);
    rbuf_need(&d->b, d->at_w, nh * hv, t->qg ? t->qg : nh);
}

static void attn_in(actx *c, const attn *t, const rbuf *b) {
    int64_t k = t->qw + t->qg, v = k + t->kw;
    if (t->qkv.w) a_mulp(c, &t->qkv, b->in, b->is);
    else { a_mulp(c, &t->q, b->in, b->is); a_mulp(c, &t->k, b->in + k, b->is); a_mulp(c, &t->v, b->in + v, b->is); }
    if (t->gate.w) a_mulp(c, &t->gate, b->aux, b->as);
}
typedef struct { const attn *t; const rbuf *b; } attn_arg;
static void qkv_job(actx *c, int64_t i, void *p) {                      // biases, gates taken from between the queries, norms
    const attn_arg *g = p;
    const attn *t = g->t;
    int64_t hk = t->kv.hk, at = t->qw + t->qg;
    float *q = g->b->in + i * g->b->is, *k = q + at;
    if (t->qkvb) k_axpy(q, t->qkvb, (size_t)(at + t->kw + t->vw), 1.0f);
    if (t->qb) k_axpy(q, t->qb, (size_t)at, 1.0f);
    if (t->kb) k_axpy(k, t->kb, (size_t)t->kw, 1.0f);
    if (t->vb) k_axpy(k + t->kw, t->vb, (size_t)t->vw, 1.0f);
    if (t->qg) for (int64_t h = 0; h < t->n_head; h++) {
        memcpy(g->b->aux + i * g->b->as + h * hk, q + (2 * h + 1) * hk, (size_t)hk * 4);
        memmove(q + h * hk, q + 2 * h * hk, (size_t)hk * 4);
    }
    if (!t->qn) return;
    for (int64_t h = 0; h < t->n_head; h++) k_rmsnorm_eps(q + h * hk, q + h * hk, t->qn + (t->each ? h * hk : 0), (size_t)hk, c->a->eps);
    for (int64_t h = 0; h < t->kv.n_kv; h++) k_rmsnorm_eps(k + h * hk, k + h * hk, t->kn + (t->each ? h * hk : 0), (size_t)hk, c->a->eps);
}
static void gate_job(actx *c, int64_t i, void *p) {
    (void)c;
    const attn_arg *g = p;
    const attn *t = g->t;
    int64_t hv = t->kv.hv;
    float *y = g->b->mid + i * g->b->ms, *s = g->b->aux + i * g->b->as;
    if (t->qg) { a_act(A_SIGMOID, s, (size_t)t->qg); k_mulv(y, s, (size_t)t->qg); }
    if (t->gate.w) for (int64_t h = 0; h < t->n_head; h++) k_scale(y + h * hv, (size_t)hv, 1.0f / (1.0f + expf(-s[h])));
}
static void attn_out(actx *c, const attn *t, const rbuf *b, float *y) {
    arch *a = c->a;
    attn_arg g = {t, b};
    float *k = b->in + t->qw + t->qg;
    a_ahead(c, &t->o);
    a_attend(c, &(aattn){.kv = &t->kv, .n_head = t->n_head, .q = b->in, .qs = b->is, .k = k, .v = k + t->kw, .ks = b->is, .vs = b->is, .rope = t->rope,
                         .rot = a->rot, .interleaved = ((model_t *)a->priv)->inter, .scale = t->scale, .out = b->mid, .os = b->ms, .first = qkv_job, .arg = &g});
    a_prep_after(c, gate_job, &g, b->mid, b->ms, t->o.cols);
    a_mulp(c, &t->o, y, a->n_embd);
    a_barrier(c);
}

// ---------------------------------------------------------------- loading

static int is(const arch *a, const char *name) { return !strcmp(a->name, name); }

static void ffn_load(arch *a, model_t *d, layer *l, int64_t il) {
    int64_t w = a->n_embd, ff = l->ff = a_int_at(a, "feed_forward_length", il, 0);
    if (a_tensor(a, il, "blk.%lld.ffn_gate_inp.weight")) {
        l->ffn = EXPERTS;
        a_moe_load(a, &l->moe, il);
        amoe *m = &l->moe;
        if (is(a, "nemotron_h_moe")) { m->gating = MOE_SIGMOID; m->act = A_RELU2; m->gate = m->sh_gate = (mat){0}; }
        else if (!is(a, "bailingmoe3")) m->norm = !is(a, "jamba");
        if (is(a, "jamba")) m->scale = 0;
        if (is(a, "bailingmoe3")) { m->clamp = a_float_at(a, "swiglu_clamp_exp", il, 0); m->sh_clamp = a_float_at(a, "swiglu_clamp_shexp", il, 0); }
        if (is(a, "qwen35moe") || is(a, "qwen3next") || is(a, "clover_moe") || is(a, "jamba") || is(a, "granitehybrid") || is(a, "minimax-01")) m->gating = MOE_SOFTMAX;
        if (!m->dim) return;
        l->lat_down = a_mat(a, il, "blk.%lld.ffn_latent_down.weight", w, m->dim, 1);
        l->lat_up = a_mat(a, il, "blk.%lld.ffn_latent_up.weight", m->dim, w, 1);
        if (!m->sh_up.w || (m->sh_ff & 7) || (m->dim & 31)) bare_fail("unsupported experts: %lld columns, shared expert of %lld", m->dim, m->sh_ff);
        l->up = m->sh_up; l->down = m->sh_down; l->ff = m->sh_ff;
        rbuf_need(&d->b, l->ff, 0, 0);
        if (!d->lat) { d->lat = a_batch(a, m->dim); d->lat2 = a_batch(a, m->dim); }
        return;
    }
    if (ff < 8 || (ff & 7)) bare_fail("unsupported feed-forward size %lld", ff, 0);
    l->ffn = is(a, "nemotron_h") || is(a, "nemotron_h_moe") ? RELU2 : is(a, "plamo2") ? FUSED : GLU;
    l->up = a_mat(a, il, "blk.%lld.ffn_up.weight", w, l->ffn == FUSED ? 2 * ff : ff, 1);
    if (l->ffn == GLU) l->gate = a_mat(a, il, "blk.%lld.ffn_gate.weight", w, ff, 1);
    l->down = a_mat(a, il, "blk.%lld.ffn_down.weight", ff, w, 1);
    l->gate_b = a_vec(a, il, "blk.%lld.ffn_gate.bias", ff, 0);
    l->up_b = a_vec(a, il, "blk.%lld.ffn_up.bias", ff, 0);
    l->down_b = a_vec(a, il, "blk.%lld.ffn_down.bias", w, 0);
    if (is(a, "bailingmoe3")) l->clamp = a_float_at(a, "swiglu_clamp_shexp", il, 0);
    rbuf_need(&d->b, 2 * ff, 0, 0);
}

static void latent_load(arch *a, layer *l, int64_t il, const float *rope) {        // MLA of the models with delta attention
    int64_t hk = a_int(a, "attention.key_length_mla", 0);
    if (!a_tensor(a, il, "blk.%lld.attn_k_b.weight")) bare_fail("old file: layer %lld has no attn_k_b", il, 0);
    l->la = (mla){.n_head = a->n_head, .lora = a_int(a, "attention.kv_lora_rank", 0), .nope = hk - a->rot, .rot = a->rot,
                  .hv = a_int(a, "attention.value_length_mla", 0), .rope = rope, .scale = 1.0f / sqrtf((float)hk),
                  .halves = a_int_at(a, "rope.dimension_sections", 0, 0) > 0 && a_int_at(a, "rope.dimension_sections", 1, 0) > 0};
    if (rope) l->la.gate = a_mat(a, il, "blk.%lld.attn_gate.weight", a->n_embd, a->n_head, 1);
    a_mla_load(a, &l->la, il, a_tensor(a, il, "blk.%lld.attn_q_a.weight") ? a_int(a, "attention.q_lora_rank", 0) : 0, 0, NULL);
}

static void load(arch *a) {
    model_t *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, n = a->n_layer;
    d->l = a_alloc((size_t)n * sizeof *d->l);
    d->residual = 1.0f;
    if (is(a, "zonos3")) bare_fail("zonos3 speaks: its audio heads are in another file, and it has no output for text", 0, 0);
    int nemotron = is(a, "nemotron_h") || is(a, "nemotron_h_moe"), granite = is(a, "granitehybrid") || is(a, "granitemoe"), plamo = is(a, "plamo2"), falcon = is(a, "falcon-h1");
    int qwen = is(a, "qwen35") || is(a, "qwen35moe") || is(a, "qwen3next") || is(a, "clover_moe"), lfm2 = is(a, "lfm2") || is(a, "lfm2moe"), lfm3 = is(a, "lfm3");
    int ling = is(a, "bailingmoe3"), kimi = is(a, "kimi-linear"), minimax = is(a, "minimax-01");
    if (a_int(a, "attention.causal", 1) == 0 || a_int(a, "decision.block_count", 0)) bare_fail("%s: only models that generate text are supported", (int64_t)a->name, 0);
    if (granite) {
        d->inter = 1;
        a->embd_scale = a_float(a, "embedding_scale", 0) != 0 ? a_float(a, "embedding_scale", 0) : 1.0f;
        a->logit_scale = a_float(a, "logit_scale", 0) != 0 ? 1.0f / a_float(a, "logit_scale", 0) : 1.0f;
        if (a_float(a, "residual_scale", 0) != 0) d->residual = a_float(a, "residual_scale", 0);
    }
    if (minimax) d->keep = a_float(a, "residual_scale", 1);
    if (qwen) { a_tensor(a, 0, "cls.output.weight"); a_tensor(a, 0, "cls.output.bias"); }                  // for embeddings, not for text
    if (lfm2) a->out_norm = a_vec(a, 0, "token_embd_norm.weight", w, 1);
    float *rope = NULL, *rope_swa = NULL;
    if (qwen || lfm2 || lfm3 || plamo || falcon || ling || minimax || is(a, "granitemoe") || (granite && a_int(a, "rope.scaling.finetuned", 1))) {
        rope_scale s = a_rope_scale(a);
        const float *f = lfm3 || granite ? a_vec(a, 0, "rope_freqs.weight", a->rot / 2, lfm3) : NULL;
        rope = a_rope(a, a->rot, a_float(a, "rope.freq_base", 10000.0f), f, &s);
        if (lfm3) rope_swa = a_rope(a, a->rot, a_float(a, "rope.freq_base_swa", a_float(a, "rope.freq_base", 10000.0f)), NULL, &s);
    }
    int64_t window = a_int(a, "attention.sliding_window", 0), every = a_int(a, "full_attention_interval", minimax ? 8 : 4);
    int listed = a_find(a, "attention.recurrent_layers") != NULL;
    for (int64_t i = 0; i < n; i++) {
        layer *l = &d->l[i];
        int64_t kv = a_int_at(a, "attention.head_count_kv", i, a_int_at(a, "attention.head_count", i, 0));
        if (qwen || minimax) l->mix = (listed ? a_int_at(a, "attention.recurrent_layers", i, 0) != 0 : (i + 1) % every != 0) ? minimax ? LIGHT : GDN : ATTN;
        else if (is(a, "mamba")) l->mix = MAMBA1;
        else if (is(a, "mamba2")) l->mix = MAMBA2;
        else if (falcon) l->mix = ATTN | MAMBA2;
        else if (kimi || ling) l->mix = kv ? LATENT : KDA;
        else if (nemotron) l->mix = a_int_at(a, "feed_forward_length", i, 0) ? 0 : kv ? ATTN : MAMBA2;
        else l->mix = kv ? ATTN : lfm2 || lfm3 ? CONV : granite ? MAMBA2 : MAMBA1;
        if (l->mix & ~(ATTN | LATENT)) a->recurrent = 1;
        if (l->mix) l->n1 = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1);
        if (l->mix & ATTN) {
            int64_t swa = lfm2 || (lfm3 && a_int_at(a, "attention.sliding_window_pattern", i, 0)) ? window : 0;
            attn_load(a, d, &l->at, i, lfm3 && swa ? rope_swa : rope, swa, qwen);
            l->at.scale = granite || qwen ? a_float(a, "attention.scale", 0) : plamo ? 1.0f / sqrtf((float)l->at.kv.hv) : 0;
            if (lfm3) l->at.gate = a_mat(a, i, "blk.%lld.attn_gate.weight", w, l->at.n_head, 1);
            if (falcon) l->at.ob = NULL;                                // the reference reads it and does not use it
        }
        if (l->mix & LATENT) latent_load(a, l, i, rope);
        if (l->mix & KDA) {
            kda_load(a, &l->kd, i, &d->b, a->n_head);
            if (ling) l->kd.lower = a_float(a, "kda.gate_lower_bound", 0);
            if (ling && (!(l->kd.lower < 0) || !a_int(a, "kda.safe_gate", 1))) bare_fail("bailingmoe3 without a lower bound of the gates", 0, 0);
        }
        if (l->mix & GDN) gdn_load(a, &l->g, i, &d->b);
        if (l->mix & LIGHT) lightning_load(a, &l->li, i, &d->b);
        if (l->mix & MAMBA1) mamba1_load(a, &l->m1, i, &d->b);
        if (l->mix & CONV) sconv_load(a, &l->sc, i, &d->b);
        if (l->mix & MAMBA2) mamba2_load(a, &l->m2, i, &d->b, l->mix & ATTN ? d->at_w : 0);
        if (plamo || lfm3) {
            l->p1 = a_vec(a, i, plamo ? "blk.%lld.post_attention_norm" : "blk.%lld.post_attention_norm.weight", w, plamo);
            l->p2 = a_vec(a, i, plamo ? "blk.%lld.post_ffw_norm" : "blk.%lld.post_ffw_norm.weight", w, plamo);
        }
        if (is(a, "mamba") || is(a, "mamba2") || (nemotron && l->mix)) continue;
        l->n2 = a_vec(a, i, nemotron ? "blk.%lld.attn_norm.weight" : falcon ? "blk.%lld.ffn_norm" : qwen ? "blk.%lld.post_attention_norm.weight"
                          : "blk.%lld.ffn_norm.weight", w, 1);
        ffn_load(a, d, l, i);
    }
    rbuf_alloc(&d->b);
    d->h = a_wide(a, w); d->y = a_wide(a, w); d->y2 = falcon || d->lat ? a_batch(a, w) : NULL;
    for (int64_t i = 0; i < n; i++) if (d->l[i].moe.dim) d->l[i].moe.route = d->h;
}
static void reset(arch *a) {
    model_t *d = a->priv;
    for (int64_t i = 0; i < a->n_layer; i++) {
        layer *l = &d->l[i];
        if (l->mix & GDN) gdn_reset(&l->g);
        if (l->mix & KDA) kda_reset(&l->kd);
        if (l->mix & LIGHT) lightning_reset(&l->li);
        if (l->mix & MAMBA1) mamba1_reset(&l->m1);
        if (l->mix & MAMBA2) mamba2_reset(&l->m2);
        if (l->mix & CONV) memset(l->sc.conv.hist, 0, (size_t)((l->sc.conv.taps - 1) * l->sc.conv.ch) * 4);
    }
}

// ---------------------------------------------------------------- the pass

typedef struct { int32_t outs; const float *post, *bias; } pending;     // y (and y2) still to be added to x
typedef struct { pending p; const float *norm; int64_t at; } step_arg;    // at: of the first token in x, h and y, which have the whole pass
static void step_job(actx *c, int64_t t, void *p) {                     // x += y, h = norm(x)
    const step_arg *g = p;
    arch *a = c->a;
    model_t *d = a->priv;
    int64_t w = a->n_embd;
    t += g->at;
    float *x = a->x + t * w, *y = d->y + t * w;
    if (g->p.outs) {
        if (g->p.bias) k_axpy(y, g->p.bias, (size_t)w, 1.0f);
        if (g->p.outs > 1) k_add(y, d->y2 + (t - g->at) * w, (size_t)w);
        if (g->p.post) k_rmsnorm_eps(y, y, g->p.post, (size_t)w, a->eps);
        if (d->residual != 1.0f) k_scale(y, (size_t)w, d->residual);
        if (d->keep != 0) { k_scale(d->h + t * w, (size_t)w, d->keep); memcpy(x, d->h + t * w, (size_t)w * 4); }
        k_add(x, y, (size_t)w);
    }
    if (g->norm) k_rmsnorm_eps(d->h + t * w, x, g->norm, (size_t)w, a->eps);
}
typedef struct { const layer *l; const rbuf *b; } ffn_arg;
static void ffn_job(actx *c, int64_t t, void *p) {
    (void)c;
    const ffn_arg *g = p;
    const layer *l = g->l;
    size_t ff = (size_t)l->ff;
    float *u = g->b->in + t * g->b->is, *up = u + (l->ffn == GLU || l->ffn == FUSED ? ff : 0);
    if (l->gate_b) k_axpy(u, l->gate_b, ff, 1.0f);
    if (l->up_b) k_axpy(up, l->up_b, ff, 1.0f);
    if (l->ffn == RELU2 || l->ffn == EXPERTS) a_act(A_RELU2, u, ff);
    else if (l->clamp > 0) {
        a_act(A_SILU, u, ff);
        for (size_t i = 0; i < ff; i++) u[i] = fminf(u[i], l->clamp) * fmaxf(fminf(up[i], l->clamp), -l->clamp);
    }
    else k_swiglu(u, up, ff);
}

static pending left(const layer *l) {                                   // what layer l has not added to x at its end
    if (l->lat_down.w) return (pending){2, NULL, NULL};
    if (l->ffn == EXPERTS) return (pending){1, l->p2, NULL};
    if (l->ffn) return (pending){1, l->p2, l->down_b};
    if (l->mix == LATENT) return (pending){1, NULL, NULL};
    return l->mix ? (pending){l->mix == (ATTN | MAMBA2) ? 2 : 1, l->p1, l->mix & ATTN ? l->at.ob : NULL} : (pending){0};
}
static void part(actx *c, int64_t i, int64_t from) {
    arch *a = c->a;
    model_t *d = a->priv;
    const rbuf *b = &d->b;
    int64_t w = a->n_embd;
    float *h = d->h + from * w, *y = d->y + from * w;
    pending p = i ? left(&d->l[i - 1]) : (pending){0};
    if (i == a->n_layer) { a_for(c, c->n, step_job, &(step_arg){p, NULL, from}); return; }
    const layer *l = &d->l[i];
    if (l->mix == LATENT) {
        a_for(c, c->n, step_job, &(step_arg){p, l->n1, from});
        a_mla(c, &l->la, h, y);
        p = (pending){1, NULL, NULL};
    } else if (l->mix) {
        int64_t at = l->mix & ATTN ? d->at_w : 0;
        a_prep_after(c, step_job, &(step_arg){p, l->n1, from}, h, w, w);
        if (l->mix & ATTN) attn_in(c, &l->at, b);
        if (l->mix & GDN) gdn_in(c, &l->g, b);
        if (l->mix & KDA) kda_in(c, &l->kd, b);
        if (l->mix & LIGHT) lightning_in(c, &l->li, b);
        if (l->mix & MAMBA1) mamba1_in(c, &l->m1, b);
        if (l->mix & MAMBA2) mamba2_in(c, &l->m2, b, at);
        if (l->mix & CONV) sconv_in(c, &l->sc, b);
        a_barrier(c);
        if (l->mix & ATTN) attn_out(c, &l->at, b, y);
        if (l->mix & GDN) gdn_out(c, &l->g, b, y);
        if (l->mix & KDA) kda_out(c, &l->kd, b, y);
        if (l->mix & LIGHT) lightning_out(c, &l->li, b, y);
        if (l->mix & MAMBA1) mamba1_out(c, &l->m1, b, y);
        if (l->mix & MAMBA2) mamba2_out(c, &l->m2, b, at, l->mix & ATTN ? d->y2 : y);
        if (l->mix & CONV) sconv_out(c, &l->sc, b, y);
        p = (pending){l->mix == (ATTN | MAMBA2) ? 2 : 1, l->p1, l->mix & ATTN ? l->at.ob : NULL};
    }
    if (l->lat_down.w) {
        a_prep_after(c, step_job, &(step_arg){p, l->n2, from}, h, w, w);
        a_mulp(c, &l->lat_down, d->lat, l->moe.dim);
        a_mulp(c, &l->up, b->in, b->is);
        a_barrier(c);
        a_moe(c, &l->moe, d->lat, d->lat2);
        a_mul(c, &l->lat_up, d->lat2, l->moe.dim, y, w);
        a_prep_after(c, ffn_job, &(ffn_arg){l, b}, b->in, b->is, l->ff);
        a_mulp(c, &l->down, d->y2, w);
        a_barrier(c);
    } else if (l->ffn == EXPERTS) a_for(c, c->n, step_job, &(step_arg){p, l->n2, from});        // a_long goes on
    else if (l->ffn) {
        a_prep_after(c, step_job, &(step_arg){p, l->n2, from}, h, w, w);
        if (l->ffn == GLU) a_mulp(c, &l->gate, b->in, b->is);
        a_mulp(c, &l->up, b->in + (l->ffn == GLU ? l->ff : 0), b->is);
        a_ahead(c, &l->down);
        a_barrier(c);
        a_prep_after(c, ffn_job, &(ffn_arg){l, b}, b->in, b->is, l->ff);
        a_mulp(c, &l->down, y, w);
        a_barrier(c);
    }
}
static const amoe *moe_of(const arch *a, int64_t i) {
    const layer *l = &((const model_t *)a->priv)->l[i];
    return l->ffn == EXPERTS && !l->lat_down.w ? &l->moe : NULL;
}
static along long_of(const model_t *d) { return (along){part, moe_of, d->h, d->y}; }
static void pass(actx *c) {
    along g = long_of(c->a->priv);
    a_long(c, &g);
    a_output(c);
}
static void load_all(arch *a) {
    a_long_load(a);
    load(a);
    const model_t *d = a->priv;
    along g = long_of(d);
    int experts = 0;
    for (int64_t i = 0; i < a->n_layer; i++) experts |= moe_of(a, i) != NULL;
    a_long_open(a, experts && !d->y2, &g);              // y2 has the rows of one part
}
const archdef arch_hybrid = {" qwen35+rest granitemoe minimax-01 zonos3 qwen35moe qwen3next clover_moe lfm2 lfm2moe lfm3 nemotron_h nemotron_h_moe granitehybrid falcon-h1 jamba mamba mamba2 plamo2 kimi-linear bailingmoe3 ", load_all, pass, reset};
