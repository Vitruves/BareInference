// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Gated Delta Net, the linear attention of Qwen3-Next and Qwen3.5: a matrix S of 128 x 128 per head that learns v for k,
// S = g S, S += b (v - S k) k', out = S q.
#include "recur.h"

void gdn_load(arch *a, gdn *g, int64_t il, rbuf *b) {
    int64_t w = a->n_embd, d = g->d = a_int(a, "ssm.state_size", 0), kh = g->kh = a_int(a, "ssm.group_count", 0), vh = g->vh = a_int(a, "ssm.time_step_rank", 0);
    if (d != 128 || kh < 1 || vh < 1 || vh % kh || a_int(a, "ssm.inner_size", vh * d) != vh * d) bare_fail("unsupported delta net: heads of %lld, %lld of them", d, vh);
    int64_t inner = vh * d, ch = 2 * kh * d + inner;
    g->all = a_mat(a, il, "blk.%lld.attn_qkv_gate.weight", w, ch + inner, 0);
    if (!g->all.w) g->qkv = a_mat(a, il, "blk.%lld.attn_qkv.weight", w, ch, 0);
    if (g->qkv.w) g->z = a_mat(a, il, "blk.%lld.attn_gate.weight", w, inner, 1);
    if (!g->all.w && !g->qkv.w) {                                       // first files of Qwen3-Next: q, k, v, z of each head of keys
        g->all = a_mat(a, il, "blk.%lld.ssm_in.weight", w, ch + inner, 1);
        g->legacy = 1;
    }
    g->eps = !strcmp(a->name, "clover_moe") ? 1e-6f : a->eps;            // of the length of queries and keys
    g->near = !strcmp(a->name, "qwen3next");                            // which heads of v share one of keys: neighbours, or every kh-th
    g->b_at = ch + inner; g->a_at = ch + inner + vh;
    g->ba = a_mat(a, il, "blk.%lld.ssm_beta_alpha.weight", w, 2 * vh, 0);
    if (!g->ba.w && a_tensor(a, il, "blk.%lld.ssm_ba.weight")) {
        g->ba = a_mat(a, il, "blk.%lld.ssm_ba.weight", w, 2 * vh, 1);
        g->legacy |= 2;                                                 // b and a of each head of keys
    }
    if (!g->ba.w) {
        g->b = a_mat(a, il, "blk.%lld.ssm_beta.weight", w, vh, 1);
        g->a = a_mat(a, il, "blk.%lld.ssm_alpha.weight", w, vh, 1);
    }
    g->out = a_mat(a, il, "blk.%lld.ssm_out.weight", inner, w, 1);
    tconv_load(a, &g->conv, il, "blk.%lld.ssm_conv1d.weight", NULL, a_int(a, "ssm.conv_kernel", 4), ch);
    g->dt = a_vec(a, il, "blk.%lld.ssm_dt.bias", vh, 1);
    g->decay = a_vec(a, il, "blk.%lld.ssm_a", vh, 1);
    g->norm = a_vec(a, il, "blk.%lld.ssm_norm.weight", d, 1);
    g->s = a_alloc((size_t)(vh * d * d) * 4);
    rbuf_need(b, ch + inner + 2 * vh, inner, 2 * vh);
}
void gdn_reset(const gdn *g) {
    memset(g->s, 0, (size_t)(g->vh * g->d * g->d) * 4);
    memset(g->conv.hist, 0, (size_t)((g->conv.taps - 1) * g->conv.ch) * 4);
}

void gdn_guesses(gdn *g) {
    g->late = a_alloc((size_t)g->vh * sizeof *g->late);
    g->conv.late = a_alloc((size_t)((g->conv.taps - 1) * g->conv.ch) * 4);
}

void gdn_in(actx *c, const gdn *g, const rbuf *b) {
    if (g->all.w) a_mulp(c, &g->all, b->in, b->is);
    else { a_mulp(c, &g->qkv, b->in, b->is); a_mulp(c, &g->z, b->in + g->conv.ch, b->is); }
    if (g->ba.w) a_mulp(c, &g->ba, b->in + g->b_at, b->is);
    else { a_mulp(c, &g->b, b->in + g->b_at, b->is); a_mulp(c, &g->a, b->in + g->a_at, b->is); }
}

typedef struct { const gdn *g; const rbuf *b; } gdn_arg;
static int64_t per(const gdn *g) { return g->vh / g->kh; }
static int64_t q_at(const gdn *g, int64_t h) { return g->legacy & 1 ? h * 2 * (1 + per(g)) * g->d : h * g->d; }
static int64_t k_at(const gdn *g, int64_t h) { return g->legacy & 1 ? q_at(g, h) + g->d : (g->kh + h) * g->d; }
static int64_t v_at(const gdn *g, int64_t h) { return g->legacy & 1 ? q_at(g, h / per(g)) + (2 + h % per(g)) * g->d : (2 * g->kh + h) * g->d; }
static int64_t z_at(const gdn *g, int64_t h) { return g->legacy & 1 ? v_at(g, h) + per(g) * g->d : g->conv.ch + h * g->d; }

#define TAKE(c)  ((c)->a->mtp.take && (c)->pos == (c)->e->pos)           // the token before this pass was a guess, and right: its part of a state comes first
#define LEAVE(c) ((c)->a->mtp.unsure != 0)                              // the last one of this pass is a guess
static void keys_job(actx *c, int64_t j, void *p) {                     // a head of queries and keys, or the gates
    const gdn_arg *a = p;
    const gdn *g = a->g;
    float *in = a->b->in;
    int64_t s = a->b->is, vh = g->vh, r = per(g);
    if (j == g->kh) {
        for (int64_t t = 0; t < c->n; t++) {
            const float *f = in + t * s + g->b_at;
            float *o = a->b->aux + t * a->b->as, mix[2 * vh];
            if (g->legacy & 2) {                                        // b and a of a head of keys side by side
                for (int64_t h = 0; h < vh; h++) { mix[h] = f[h / r * 2 * r + h % r]; mix[vh + h] = f[h / r * 2 * r + r + h % r]; }
                f = mix;
            }
            k_decays(o, f + vh, g->dt, g->decay, (size_t)vh);
            memcpy(o + vh, f, (size_t)vh * 4);
            k_sigmoid(o + vh, (size_t)vh);
        }
        return;
    }
    for (int i = 0; i < 2; i++) {
        float *x = in + (i ? k_at(g, j) : q_at(g, j));
        tconv_step(&g->conv, ((i ? g->kh : 0) + j) * g->d, g->d, x, s, c->n, 1, TAKE(c), LEAVE(c));
        for (int64_t t = 0; t < c->n; t++) k_scale(x + t * s, (size_t)g->d, 1.0f / sqrtf(k_dotf(x + t * s, x + t * s, (size_t)g->d) + g->eps));
    }
}
static void head_job(actx *c, int64_t h, void *p) {
    const gdn_arg *a = p;
    const gdn *g = a->g;
    int64_t s = a->b->is, d = g->d;
    float *in = a->b->in, *v = in + v_at(g, h), *z = in + z_at(g, h), *out = a->b->mid + h * d;
    int64_t kh = g->near ? h / per(g) : h % g->kh;
    const float *f = a->b->aux + h;
    tconv_step(&g->conv, (2 * g->kh + h) * d, d, v, s, c->n, 1, TAKE(c), LEAVE(c));
    delta one = {.state = g->s + h * d * d, .y = out, .d = d, .q = in + q_at(g, kh), .k = in + k_at(g, kh), .v = v, .beta = f + g->vh,
                 .s = s, .bs = a->b->as, .ys = a->b->ms, .scale = 1.0f / sqrtf((float)d)};
    int few = g->late && c->n <= FEW_TOKENS;                            // also without a guess: then the bits do not depend on the passes
    if (few || TAKE(c)) k_delta_late(&one, f, a->b->as, few ? c->n : 0, &g->late[h], TAKE(c), LEAVE(c));
    if (!few) k_delta_one(&one, f, a->b->as, c->n);
    for (int64_t t = 0; t < c->n; t++) {
        float *y = out + t * a->b->ms;
        k_rmsnorm_eps(y, y, g->norm, (size_t)d, c->a->eps);
        if (g->sigmoid) { k_sigmoid_mul(y, z + t * s, (size_t)d); continue; }
        k_swiglu(z + t * s, y, (size_t)d);
        memcpy(y, z + t * s, (size_t)d * 4);
    }
}
void gdn_out(actx *c, const gdn *g, const rbuf *b, float *y) {
    gdn_arg a = {g, b};
    a_ahead(c, &g->out);
    a_for(c, g->kh + 1, keys_job, &a);
    a_for(c, g->vh, head_job, &a);
    a_mul(c, &g->out, b->mid, b->ms, y, c->a->n_embd);
}

// ---------------------------------------------------------------- Kimi Delta Attention

void kda_load(arch *a, kda *g, int64_t il, rbuf *b, int64_t heads) {
    int64_t w = a->n_embd, d = g->d = a_int(a, "kda.head_dim", 0), n = g->inner = heads * d, taps = a_int(a, "ssm.conv_kernel", 4);
    if (d < 16 || (d & 15) || d > 256 || heads < 1) bare_fail("unsupported delta attention: %lld heads of %lld", heads, d);
    int raon = a_tensor(a, il, "blk.%lld.ssm_rda.weight") != NULL;
    g->h = heads; g->unit_eps = a->eps;
    g->qkv = a_mat(a, il, "blk.%lld.attn_qkv.weight", w, 3 * n, 0);
    if (!g->qkv.w) {
        g->q = a_mat(a, il, "blk.%lld.attn_q.weight", w, n, 1);
        g->k = a_mat(a, il, "blk.%lld.attn_k.weight", w, n, 1);
        g->v = a_mat(a, il, "blk.%lld.attn_v.weight", w, n, 1);
    }
    g->beta = a_mat(a, il, "blk.%lld.ssm_beta.weight", w, heads, 1);
    int low = a_tensor(a, il, "blk.%lld.ssm_f_b.weight") != NULL;       // decays and gates through fewer columns
    int64_t rank = raon ? a_int(a, "ssm.time_step_rank", 0) : d;
    g->fa = a_mat(a, il, "blk.%lld.ssm_f_a.weight", w, low ? rank : n, 1);
    if (low) g->fb = a_mat(a, il, "blk.%lld.ssm_f_b.weight", rank, n, 1);
    if (raon) g->more = a_mat(a, il, "blk.%lld.ssm_rda.weight", w, heads, 1);
    g->ga = a_mat(a, il, "blk.%lld.ssm_g.weight", w, n, raon);          // RAON and Kimi K3: the gates come from one matrix
    if (!g->ga.w) {
        g->ga = a_mat(a, il, "blk.%lld.ssm_g_a.weight", w, low ? d : n, 1);
        if (low) g->gb = a_mat(a, il, "blk.%lld.ssm_g_b.weight", d, n, 1);
    }
    g->out = a_mat(a, il, "blk.%lld.attn_output.weight", n, w, 1);
    tconv_load(a, &g->conv[0], il, "blk.%lld.ssm_conv1d_q.weight", NULL, taps, n);
    tconv_load(a, &g->conv[1], il, "blk.%lld.ssm_conv1d_k.weight", NULL, taps, n);
    tconv_load(a, &g->conv[2], il, "blk.%lld.ssm_conv1d_v.weight", NULL, taps, n);
    g->dt = a_vec(a, il, "blk.%lld.ssm_dt.bias", n, 1);
    g->a = a_vec(a, il, "blk.%lld.ssm_a", heads, 1);
    g->norm = a_vec(a, il, "blk.%lld.ssm_norm.weight", d, 1);
    g->s = a_alloc((size_t)(heads * d * d) * 4);
    rbuf_need(b, 5 * n + 2 * A_STRIDE(heads), n, d + (rank > d ? rank : d));
}
void kda_reset(const kda *g) {
    memset(g->s, 0, (size_t)(g->h * g->d * g->d) * 4);
    for (int i = 0; i < 3; i++) memset(g->conv[i].hist, 0, (size_t)((g->conv[i].taps - 1) * g->inner) * 4);
}
void kda_in(actx *c, const kda *g, const rbuf *b) {                     // rows of in: q, k, v, output gates, decays, betas
    int64_t n = g->inner;
    if (g->qkv.w) a_mulp(c, &g->qkv, b->in, b->is);
    else { a_mulp(c, &g->q, b->in, b->is); a_mulp(c, &g->k, b->in + n, b->is); a_mulp(c, &g->v, b->in + 2 * n, b->is); }
    a_mulp(c, &g->ga, g->gb.w ? b->aux : b->in + 3 * n, g->gb.w ? b->as : b->is);
    a_mulp(c, &g->fa, g->fb.w ? b->aux + g->d : b->in + 4 * n, g->fb.w ? b->as : b->is);
    a_mulp(c, &g->beta, b->in + 5 * n, b->is);
    if (g->more.w) a_mulp(c, &g->more, b->in + 5 * n + A_STRIDE(g->h), b->is);
}

typedef struct { const kda *g; const rbuf *b; } kda_arg;
static void kda_job(actx *c, int64_t h, void *p) {
    const kda_arg *a = p;
    const kda *g = a->g;
    int64_t s = a->b->is, n = g->inner, d = g->d, at = h * d;
    int raon = g->more.w != NULL;
    float *q0 = a->b->in + at, *beta0 = a->b->in + 5 * n + h, *y0 = a->b->mid + at, eps = c->a->eps;
    float A = raon || g->minus ? -g->a[h] : g->a[h];                    // Raon keeps -exp in the file
    for (int i = 0; i < 3; i++) tconv_run(&g->conv[i], at, d, q0 + i * n, s, c->n, 1);
    for (int64_t t = 0; t < c->n; t++) {
        float *q = q0 + t * s, *k = q + n, *v = k + n, *f = v + 2 * n, *beta = beta0 + t * s;
        float qq = k_dotf(q, q, (size_t)d), kk = k_dotf(k, k, (size_t)d);
        k_scale(q, (size_t)d, 1.0f / (raon ? fmaxf(sqrtf(qq), 1e-6f) : sqrtf(qq + g->unit_eps)));
        k_scale(k, (size_t)d, 1.0f / (raon ? fmaxf(sqrtf(kk), 1e-6f) : sqrtf(kk + g->unit_eps)));
        if (g->lower < 0) k_decay_above(f, g->dt + at, (size_t)d, A, g->lower);
        else if (raon) k_decay_unit(f, g->dt + at, (size_t)d, A);
        else k_decay_softplus(f, g->dt + at, (size_t)d, A);
        if (raon) k_scale(v, (size_t)d, (1.0f + expf(-*beta)) / (1.0f + expf(-*beta - beta[A_STRIDE(g->h)])));
        *beta = 1.0f / (1.0f + expf(-*beta));
    }
    k_delta_columns(&(delta){.state = g->s + at * d, .y = y0, .d = d, .v = q0 + 2 * n, .beta = beta0, .s = s, .bs = s, .ys = a->b->ms, .scale = 1.0f / sqrtf((float)d)},
                    q0, q0 + n, q0 + 4 * n, c->n);
    for (int64_t t = 0; t < c->n; t++) {
        float *y = y0 + t * a->b->ms;
        k_rmsnorm_eps(y, y, g->norm, (size_t)d, eps);
        k_sigmoid_mul(y, q0 + t * s + 3 * n, (size_t)d);
    }
}
void kda_out(actx *c, const kda *g, const rbuf *b, float *y) {
    if (g->gb.w) a_mul(c, &g->gb, b->aux, b->as, b->in + 3 * g->inner, b->is);
    if (g->fb.w) a_mul(c, &g->fb, b->aux + g->d, b->as, b->in + 4 * g->inner, b->is);
    a_for(c, g->h, kda_job, &(kda_arg){g, b});
    a_mul(c, &g->out, b->mid, b->ms, y, c->a->n_embd);
}

// ---------------------------------------------------------------- Lightning attention

void lightning_load(arch *a, lightning *g, int64_t il, rbuf *b) {
    int64_t w = a->n_embd, d = g->d = a->head, n = a->n_head * d, last = a->n_layer - 1;
    g->h = a->n_head;
    if (d < 16 || (d & 15) || d > 256 || last < 1) bare_fail("unsupported lightning attention: heads of %lld, %lld layers", d, last + 1);
    g->qkv = a_mat(a, il, "blk.%lld.attn_qkv.weight", w, 3 * n, 1);
    g->z = a_mat(a, il, "blk.%lld.attn_gate.weight", w, n, 1);
    g->out = a_mat(a, il, "blk.%lld.attn_output.weight", n, w, 1);
    g->norm = a_vec(a, il, "blk.%lld.attn_norm_2.weight", n, 1);
    g->s = a_alloc((size_t)(n * d) * 4);
    g->keep = a_alloc((size_t)g->h * 4);
    float first = powf(2, -powf(2, -(log2f((float)g->h) - 3))), depth = (float)(1.0 - 1.0 * (double)il / (double)last + 1e-5);
    for (int64_t h = 0; h < g->h; h++) g->keep[h] = expf(-first * powf(first, (float)h) * depth);
    rbuf_need(b, 4 * n, n, 0);
}
void lightning_reset(const lightning *g) { memset(g->s, 0, (size_t)(g->h * g->d * g->d) * 4); }
void lightning_in(actx *c, const lightning *g, const rbuf *b) {
    a_mulp(c, &g->qkv, b->in, b->is);
    a_mulp(c, &g->z, b->in + 3 * g->h * g->d, b->is);
}
typedef struct { const lightning *g; const rbuf *b; } light_arg;
static void light_job(actx *c, int64_t h, void *p) {
    const light_arg *a = p;
    const lightning *g = a->g;
    int64_t s = a->b->is, d = g->d;
    float *q = a->b->in + 3 * h * d;
    for (int64_t t = 0; t < c->n; t++) a_act(A_SILU, q + t * s, (size_t)(3 * d));
    k_scan(&(scan){.s = g->s + h * d * d, .y = a->b->mid + h * d, .rows = d, .cols = d, .x = q + 2 * d, .B = q + d, .C = q, .decay = &g->keep[h],
                   .xs = s, .bs = s, .ys = a->b->ms}, c->n);
}
static void light_gate_job(actx *c, int64_t t, void *p) {
    const light_arg *a = p;
    size_t n = (size_t)(a->g->h * a->g->d);
    float *y = a->b->mid + t * a->b->ms;
    k_rmsnorm_eps(y, y, a->g->norm, n, c->a->eps);
    k_sigmoid_mul(y, a->b->in + t * a->b->is + 3 * n, n);
}
void lightning_out(actx *c, const lightning *g, const rbuf *b, float *y) {
    light_arg a = {g, b};
    a_for(c, g->h, light_job, &a);
    a_prep_after(c, light_gate_job, &a, b->mid, b->ms, g->h * g->d);
    a_mulp(c, &g->out, y, c->a->n_embd);
    a_barrier(c);
}
