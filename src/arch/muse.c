// Muse Spark: gated attention, with RoPE and a window in some layers only, and experts in a narrower space. Each block is
// normalized and blended into the residual stream with two gains per channel, x = alpha x + beta y / rms(y).
#include "moe.h"
#include "vexp.h"
#include <math.h>

typedef struct {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *q_b, *k_b, *v_b, *alpha[2], *beta[2], *post, *in_norm;
    mat q, k, v, gate, out, down, up;
    kvc kv;
    amoe moe;
    int32_t local;                          // with a window and RoPE
} layer;
typedef struct {
    layer *l;
    int64_t lat;
    const float *ones, *rope;
    float post_eps;
    float *cur, *y, *q, *k, *v, *z, *low, *low2;
} muse;

static void load(arch *a) {
    muse *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, hd = a->head, n = a->n_head * hd, nk = a->n_kv * hd, window = a_int(a, "attention.sliding_window", 0);
    if ((hd & 15) || a_int(a, "attention.value_length", hd) != hd) bare_fail("unsupported heads of %lld", hd, 0);
    d->l = a_alloc((size_t)a->n_layer * sizeof *d->l);
    d->lat = a_int(a, "moe_latent_size", 0); d->post_eps = a_float(a, "post_norm_epsilon", a->eps);
    float *ones = a_alloc((size_t)(w > hd ? w : hd) * 4);
    for (int64_t i = 0; i < (w > hd ? w : hd); i++) ones[i] = 1.0f;
    d->ones = ones;
    d->rope = a_rope(a, a->rot, a_float(a, "rope.freq_base_swa", a_float(a, "rope.freq_base", 10000.0f)), NULL, NULL);
    for (int64_t i = 0; i < a->n_layer; i++) {
        layer *l = &d->l[i];
        l->attn_norm = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1); l->ffn_norm = a_vec(a, i, "blk.%lld.ffn_norm.weight", w, 1);
        l->q_norm = a_vec(a, i, "blk.%lld.attn_q_norm.weight", hd, 1); l->k_norm = a_vec(a, i, "blk.%lld.attn_k_norm.weight", hd, 1);
        mat all = a_mat(a, i, "blk.%lld.attn_qkv.weight", w, n + 2 * nk, 0);
        const float *all_b = all.w ? a_vec(a, i, "blk.%lld.attn_qkv.bias", n + 2 * nk, 0) : NULL;
        if (all.w) { l->q = a_slice(&all, 0, n); l->k = a_slice(&all, n, nk); l->v = a_slice(&all, n + nk, nk); }
        else { l->q = a_mat(a, i, "blk.%lld.attn_q.weight", w, n, 1); l->k = a_mat(a, i, "blk.%lld.attn_k.weight", w, nk, 1); l->v = a_mat(a, i, "blk.%lld.attn_v.weight", w, nk, 1); }
        if (all_b) { l->q_b = all_b; l->k_b = all_b + n; l->v_b = all_b + n + nk; }
        else { l->q_b = a_vec(a, i, "blk.%lld.attn_q.bias", n, 0); l->k_b = a_vec(a, i, "blk.%lld.attn_k.bias", nk, 0); l->v_b = a_vec(a, i, "blk.%lld.attn_v.bias", nk, 0); }
        l->gate = a_mat(a, i, "blk.%lld.attn_gate.weight", w, n, 1); l->out = a_mat(a, i, "blk.%lld.attn_output.weight", n, w, 1);
        l->alpha[0] = a_vec(a, i, "blk.%lld.attn_resid_alpha.weight", w, 1); l->beta[0] = a_vec(a, i, "blk.%lld.attn_resid_beta.weight", w, 1);
        l->alpha[1] = a_vec(a, i, "blk.%lld.ffn_resid_alpha.weight", w, 1); l->beta[1] = a_vec(a, i, "blk.%lld.ffn_resid_beta.weight", w, 1);
        l->post = a_vec(a, i, "blk.%lld.post_ffw_norm.weight", w, 1); l->in_norm = a_vec(a, i, "blk.%lld.ffn_pre_exp_norm.weight", d->lat, 1);
        l->down = a_mat(a, i, "blk.%lld.ffn_latent_down.weight", w, d->lat, 1); l->up = a_mat(a, i, "blk.%lld.ffn_latent_up.weight", d->lat, w, 1);
        l->local = a_int_at(a, "attention.sliding_window_pattern", i, 0) != 0;
        if (l->local && window < 1) bare_fail("layer %lld needs a window", i, 0);
        a_kv(a, &l->kv, hd, hd, a->n_kv, l->local ? window : 0);
        a_moe_load(a, &l->moe, i);
        amoe *m = &l->moe;
        if (m->dim != d->lat || !m->gate.w || m->sh_up.w || !m->probs_b) bare_fail("unsupported experts in layer %lld", i, 0);
        m->exp_scale = a_vec(a, i, "blk.%lld.ffn_post_exp_norm.weight", d->lat, 1); m->eps = d->post_eps; m->groups = 0;
    }
    d->cur = a_batch(a, w); d->y = a_batch(a, w); d->q = a_batch(a, n); d->z = a_batch(a, n); d->k = a_batch(a, nk); d->v = a_batch(a, nk);
    d->low = a_batch(a, d->lat); d->low2 = a_batch(a, d->lat);
    a->logit_scale = a_float(a, "logit_scale", 1.0f); a->m->cap = a_float(a, "final_logit_softcapping", 0);
}

typedef struct { muse *d; const layer *l; int64_t part; const float *next; } arg;

static void open_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    int64_t w = c->a->n_embd;
    float *x = c->a->x + t * w;
    k_rmsnorm_eps(x, x, g->d->ones, (size_t)w, c->a->eps);
    k_rmsnorm_eps(g->d->cur + t * w, x, g->next, (size_t)w, c->a->eps);
}
static void heads_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    const layer *l = g->l;
    int64_t hd = c->a->head, n = c->a->n_head * hd, nk = c->a->n_kv * hd;
    float *q = g->d->q + t * A_STRIDE(n), *k = g->d->k + t * A_STRIDE(nk);
    if (l->q_b) k_axpy(q, l->q_b, (size_t)n, 1.0f);
    if (l->k_b) k_axpy(k, l->k_b, (size_t)nk, 1.0f);
    if (l->v_b) k_axpy(g->d->v + t * A_STRIDE(nk), l->v_b, (size_t)nk, 1.0f);
    for (int64_t i = 0; i < n; i += hd) k_rmsnorm_eps(q + i, q + i, l->q_norm, (size_t)hd, c->a->eps);
    for (int64_t i = 0; i < nk; i += hd) k_rmsnorm_eps(k + i, k + i, l->k_norm, (size_t)hd, c->a->eps);
}
static void gate_job(actx *c, int64_t t, void *p) {
    const muse *d = p;
    int64_t hd = c->a->head, n = c->a->n_head * hd;
    float *y = d->q + t * A_STRIDE(n);
    for (int64_t i = 0; i < n; i += hd) k_rmsnorm_eps(y + i, y + i, d->ones, (size_t)hd, c->a->eps);
    k_sigmoid_mul(y, d->z + t * A_STRIDE(n), (size_t)n);
}
static void in_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    float *x = g->d->low + t * g->d->lat;
    k_rmsnorm_eps(x, x, g->l->in_norm, (size_t)g->d->lat, c->a->eps);
}

// y / rms(y) blended into x, then the norm for the next block, in three passes. n: multiple of 16
#define FOUR(k) for (int k = 0; k < 4; k++)
static float inverse_rms(const float32x4_t *s, int64_t n, float eps) { return 1.0f / sqrtf(vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3]))) / (float)n + eps); }
static void blend(float *x, float *y, const float *scale, const float *alpha, const float *beta, const float *norm, float *out, int64_t n, float post_eps, float eps) {
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)}, u[4] = {s[0], s[0], s[0], s[0]};
    for (int64_t i = 0; i < n; i += 16) {
        float32x4x4_t v = vld1q_f32_x4(y + i);
        if (scale) { float32x4x4_t m = vld1q_f32_x4(scale + i); FOUR(k) v.val[k] = vmulq_f32(v.val[k], m.val[k]); vst1q_f32_x4(y + i, v); }
        FOUR(k) s[k] = vfmaq_f32(s[k], v.val[k], v.val[k]);
    }
    float r = inverse_rms(s, n, post_eps);
    for (int64_t i = 0; i < n; i += 16) {
        float32x4x4_t v = vld1q_f32_x4(x + i), a = vld1q_f32_x4(alpha + i), b = vld1q_f32_x4(beta + i), z = vld1q_f32_x4(y + i);
        FOUR(k) { v.val[k] = vfmaq_f32(vmulq_f32(v.val[k], a.val[k]), vmulq_n_f32(z.val[k], r), b.val[k]); u[k] = vfmaq_f32(u[k], v.val[k], v.val[k]); }
        vst1q_f32_x4(x + i, v);
    }
    if (!norm) return;
    r = inverse_rms(u, n, eps);
    for (int64_t i = 0; i < n; i += 16) {
        float32x4x4_t v = vld1q_f32_x4(x + i), m = vld1q_f32_x4(norm + i);
        FOUR(k) v.val[k] = vmulq_f32(vmulq_n_f32(v.val[k], r), m.val[k]);
        vst1q_f32_x4(out + i, v);
    }
}
static void blend_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    const layer *l = g->l;
    int64_t w = c->a->n_embd, k = g->part;
    blend(c->a->x + t * w, g->d->y + t * w, k ? l->post : NULL, l->alpha[k], l->beta[k], g->next, g->d->cur + t * w, w, g->d->post_eps, c->a->eps);
}

static void pass(actx *c) {
    arch *a = c->a;
    muse *d = a->priv;
    int64_t w = a->n_embd, qs = A_STRIDE(a->n_head * a->head), ks = A_STRIDE(a->n_kv * a->head);
    a_for(c, c->n, open_job, &(arg){.d = d, .next = d->l[0].attn_norm});
    for (int64_t i = 0; i < a->n_layer; i++) {
        const layer *l = &d->l[i];
        arg g = {d, l, 0, l->ffn_norm}, h = {d, l, 1, i + 1 < a->n_layer ? l[1].attn_norm : NULL};
        a_prep(c, d->cur, w, w);
        a_mulp(c, &l->q, d->q, qs); a_mulp(c, &l->k, d->k, ks); a_mulp(c, &l->v, d->v, ks); a_mulp(c, &l->gate, d->z, qs);
        a_barrier(c);
        a_attend(c, &(aattn){.kv = &l->kv, .n_head = a->n_head, .q = d->q, .qs = qs, .k = d->k, .v = d->v, .ks = ks, .vs = ks, .rope = l->local ? d->rope : NULL,
                             .rot = a->rot, .interleaved = 1, .out = d->q, .os = qs, .first = heads_job, .arg = &g});
        a_prep_after(c, gate_job, d, d->q, qs, l->out.cols);
        a_mulp(c, &l->out, d->y, w);
        a_barrier(c);
        a_for(c, c->n, blend_job, &g);
        a_mul(c, &l->down, d->cur, w, d->low, d->lat);
        a_for(c, c->n, in_job, &g);
        amoe m = l->moe;
        m.route = d->cur;
        a_moe(c, &m, d->low, d->low2);
        a_mul(c, &l->up, d->low2, d->lat, d->y, w);
        a_for(c, c->n, blend_job, &h);
    }
    a_output(c);
}
const archdef arch_muse = {" muse-spark ", load, pass, NULL};
