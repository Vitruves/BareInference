// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Latent attention and experts between hyper-connections whose weights come from the state itself: Hunyuan 4 and its flash
// variant (read and write weights), Xing 4 and GLM 5 Next (and a doubly stochastic mix of the streams, by Sinkhorn steps).
#include "engram.h"
#include "mla.h"
#include "moe.h"
#include "recur.h"

typedef struct {
    hcgate at_hc, ff_hc;
    const float *attn_norm, *ffn_norm, *attn_post, *ffn_post;   // the last two only in Hunyuan 4 Flash
    int32_t linear;                         // GLM: Kimi delta attention instead of the latent one
    kda k; mla at;
    amoe ex, side;                          // side: the shared expert, when the others work in a narrower space than the model
    mat down, up;                           // to it and back
    int64_t module; engramix mem;           // -1: no n-gram memory in front of this layer
} layer;
typedef struct { layer *l; hcs h; hcgate head; engram e; rbuf r; float *x, *y, *z, *low, *low2; } mani;

static int is(const arch *a, const char *name) { return !strcmp(a->name, name); }

static void load_ffn(arch *a, mani *d, layer *l, int64_t i, int dense, int glm) {
    int64_t w = a->n_embd;
    amoe *m = &l->ex;
    float most = glm ? a_float_at(a, "swiglu_clamp_shexp", i, a_float_at(a, "swiglu_clamp_exp", i, 0)) : 0;
    if (dense) {
        *m = (amoe){.act = A_SILU, .sh_ff = a->n_ff, .eps = a->eps};
        m->sh_gate = a_mat(a, i, "blk.%lld.ffn_gate.weight", w, a->n_ff, 1); m->sh_up = a_mat(a, i, "blk.%lld.ffn_up.weight", w, a->n_ff, 1);
        m->sh_down = a_mat(a, i, "blk.%lld.ffn_down.weight", a->n_ff, w, 1);
        a_moe_room(a, m);
    } else {
        a_moe_load(a, m, i);
        m->groups = 0;
        if (glm && !a_int(a, "expert_gating_func", 0)) m->gating = MOE_SIGMOID;
        if (!is(a, "xing4_0")) m->clamp = a_float_at(a, "swiglu_clamp_exp", i, 0);
        if (!m->sh_up.w) bare_fail("layer %lld has no shared expert", i, 0);
    }
    m->sh_clamp = most; m->clamp_first = 1;
    if (!m->dim) return;
    l->down = a_mat(a, i, "blk.%lld.ffn_routed_down.weight", w, m->dim, 1); l->up = a_mat(a, i, "blk.%lld.ffn_routed_up.weight", m->dim, w, 1);
    l->side = (amoe){.act = A_SILU, .sh_gate = m->sh_gate, .sh_up = m->sh_up, .sh_down = m->sh_down, .sh_ff = m->sh_ff, .eps = a->eps};
    m->route = d->x;
    if (!d->low) { d->low = a_batch(a, m->dim); d->low2 = a_batch(a, m->dim); d->z = a_batch(a, w); }
}

static void load_linear(arch *a, mani *d, layer *l, int64_t i) {
    l->linear = 1; a->recurrent = 1;
    kda_load(a, &l->k, i, &d->r, a->n_head);
    float low = a_float(a, "kda.gate_lower_bound", -INFINITY);
    if (low > -INFINITY && low >= 0) bare_fail("the lower bound of the decay is not negative", 0, 0);
    l->k.lower = low > -INFINITY ? low : 0; l->k.minus = low > -INFINITY; l->k.unit_eps = 1e-6f;
    // llama.cpp accepts these and never uses them
    a_tensor(a, i, "blk.%lld.attn_q.bias"); a_tensor(a, i, "blk.%lld.attn_k.bias"); a_tensor(a, i, "blk.%lld.attn_v.bias");
}

static void load(arch *a) {
    mani *d = a->priv = a_alloc(sizeof *d);
    d->l = a_alloc((size_t)a->n_layer * sizeof *d->l);
    int flash = is(a, "hy_v4_flash"), hy = flash || is(a, "hy_v4"), glm = is(a, "glm5-next");
    int64_t w = a->n_embd, hc = a_int(a, "hyper_connection.count", 0), rows = hy ? 2 * hc : hc * (hc + 2), rot = glm ? 0 : a->rot;
    int64_t lora = a_int(a, "attention.kv_lora_rank", 0), q_lora = a_int(a, "attention.q_lora_rank", 0), dense = a_int(a, "leading_dense_block_count", 0);
    int64_t hk = a_int(a, "attention.key_length_mla", 0), hv = a_int(a, "attention.value_length_mla", 0), top = hy || glm ? a_int(a, "attention.indexer.top_k", 0) : 0;
    if (q_lora < 1 || hk < 1 || hv < 1 || (!hy && hc != 4)) bare_fail("%s: unsupported sizes of attention or hyper-connections", (int64_t)a->name, 0);
    if (glm && a->rot && a_find(a, "rope.dimension_count")) bare_fail("glm5-next with RoPE", 0, 0);
    if (flash && ((a_int(a, "attention.key_length_mla_swa", hk) && a_int(a, "attention.key_length_mla_swa", hk) != hk)
                  || (a_int(a, "attention.value_length_mla_swa", hv) && a_int(a, "attention.value_length_mla_swa", hv) != hv))) bare_fail("other sizes of heads in the layers with a window", 0, 0);
    hcs *h = &d->h;
    a_hc_init(a, h, hc, rows);
    float eps = a_float(a, "hyper_connection.epsilon", 0), scale = 1.0f, base = a_float(a, "rope.freq_base", 10000.0f);
    h->magnitude = hy ? a_float(a, "hyper_connection.magnitude", 0) : 2.0f;
    if (hy) h->read_eps = h->write_eps = eps;
    else {
        h->steps = a_int(a, "hyper_connection.sinkhorn_iterations", 0); h->sum_eps = eps;
        if (h->steps < 1) bare_fail("hyper-connections without Sinkhorn steps", 0, 0);
        if (glm) { h->read_eps = h->soft_eps = eps; h->dst_first = 1; } else h->clamp = 30.0f;
    }
    if (hy) d->head = a_hc_gate(a, h, -1, "output_hc", hc);
    int memory = flash && a_engram_init(a, &d->e, ENGRAM_PAD);
    const float *rope = NULL, *near = NULL;
    if (is(a, "xing4_0")) rope = a_mla_rope(a, rot, base, NULL, 0.1f, &scale);
    else if (hy) {
        rope_scale s = a_rope_scale(a);
        rope = a_rope(a, rot, base, NULL, &s);
        if (flash) near = a_rope(a, rot, a_float(a, "rope.freq_base_swa", base), NULL, &s);
    }
    d->x = a_batch(a, w); d->y = a_batch(a, w);
    const dsa *last = NULL;
    for (int64_t i = 0; i < a->n_layer; i++) {
        layer *l = &d->l[i];
        l->at_hc = a_hc_gate(a, h, i, "blk.%lld.hc_attn", rows); l->ff_hc = a_hc_gate(a, h, i, "blk.%lld.hc_ffn", rows);
        l->attn_norm = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1); l->ffn_norm = a_vec(a, i, "blk.%lld.ffn_norm.weight", w, 1);
        if (flash) { l->attn_post = a_vec(a, i, "blk.%lld.post_attention_norm.weight", w, 1); l->ffn_post = a_vec(a, i, "blk.%lld.post_ffw_norm.weight", w, 1); }
        l->module = memory ? a_engram_module(&d->e, i) : -1;
        if (l->module >= 0) a_engram_mix_load(a, &d->e, &l->mem, h, i);
        load_ffn(a, d, l, i, i < dense, glm);
        if (glm && !a_int_at(a, "attention.head_count_kv", i, 1)) { load_linear(a, d, l, i); continue; }
        mla *m = &l->at;
        int64_t window = flash && a_int_at(a, "attention.sliding_window_pattern", i, 0) ? a_int(a, "attention.sliding_window", 0) : 0;
        *m = (mla){.n_head = a_int_at(a, "attention.head_count", i, a->n_head), .lora = lora, .nope = hk - rot, .rot = rot, .hv = hv,
                   .rope = window ? near : rope, .scale = scale / sqrtf((float)hk)};
        if (hy) {
            m->sink = a_vec(a, i, "blk.%lld.attn_sinks.weight", m->n_head, 1);
            m->gate = a_mat(a, i, "blk.%lld.attn_gate.weight", w, m->n_head * hv, 1);
        }
        if (top > 0 && !window) {
            if (a_int_at(a, "attention.indexer.types", i, glm)) {
                dsa *x = m->own = a_dsa_load(a, i, q_lora);
                x->as_is = 1; x->rope = rope; x->rot = rot; x->last = 1; x->interleaved = 1;
                x->eps = glm ? a_float(a, "attention.layer_norm_epsilon", 0) : a->eps;
                // without the tail the first tokens read nothing: llama.cpp cannot run such files either
                if (rot >= x->x.dim || x->x.no_tail || (x->x.pool > 1) == (!glm && !flash)) bare_fail("unsupported indexer in layer %lld", i, 0);
                if (flash) { x->x.late = 1; x->x.top--; }
                if (x->x.top < 1) bare_fail("sparse attention that reads nothing", 0, 0);
                last = x;
            }
            if (!last) bare_fail("the first layer has no indexer", 0, 0);
            m->by = &last->x;
        }
        a_mla_load(a, m, i, q_lora, window, NULL);
    }
    rbuf_alloc(&d->r);
    a->stages += a->n_layer * 32;
}
static void reset(arch *a) {
    mani *d = a->priv;
    for (int64_t i = 0; i < a->n_layer; i++) if (d->l[i].linear) kda_reset(&d->l[i].k);
}

typedef struct { const mani *d; const float *norm, *more; } arg;
static void post_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    int64_t w = c->a->n_embd;
    float *y = g->d->y + t * w;
    if (g->more) k_add(y, g->more + t * w, (size_t)w);
    if (g->norm) k_rmsnorm_eps(y, y, g->norm, (size_t)w, c->a->eps);
}
static void feed_forward(actx *c, const mani *d, const layer *l) {
    int64_t w = c->a->n_embd, n = l->ex.dim;
    if (n) {
        a_mul(c, &l->down, d->x, w, d->low, n);
        a_moe(c, &l->ex, d->low, d->low2);
        a_mul(c, &l->up, d->low2, n, d->z, w);
        a_moe(c, &l->side, d->x, d->y);
    } else a_moe(c, &l->ex, d->x, d->y);
    if (n || l->ffn_post) a_for(c, c->n, post_job, &(arg){d, l->ffn_post, n ? d->z : NULL});
}

static void pass(actx *c) {
    arch *a = c->a;
    mani *d = a->priv;
    hcs *h = &d->h;
    if (d->e.table.w) a_engram_open(c, &d->e);
    a_hc_open(c, h);
    for (int64_t i = 0; i < a->n_layer; i++) {
        const layer *l = &d->l[i];
        if (l->module >= 0) a_engram_mix(c, &d->e, l->module, &l->mem, h);
        a_hc_pre(c, h, &l->at_hc, l->attn_norm, d->x);
        if (l->linear) { a_prep(c, d->x, a->n_embd, a->n_embd); kda_in(c, &l->k, &d->r); a_barrier(c); kda_out(c, &l->k, &d->r, d->y); }
        else a_mla(c, &l->at, d->x, d->y);
        if (l->attn_post) a_for(c, c->n, post_job, &(arg){d, l->attn_post, NULL});
        a_hc_post(c, h, &l->at_hc, d->y);
        a_hc_pre(c, h, &l->ff_hc, l->ffn_norm, d->x);
        feed_forward(c, d, l);
        a_hc_post(c, h, &l->ff_hc, d->y);
    }
    a_hc_head(c, h, d->head.fn.w ? &d->head : NULL);
    a_output(c);
}
const archdef arch_manifold = {" hy_v4 hy_v4_flash xing4_0 glm5-next ", load, pass, reset};
