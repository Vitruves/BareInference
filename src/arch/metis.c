// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Metis 1.6: the layers of the file run several times, over a few residual streams mixed with fixed weights for each pass.
// A small memory over the depth goes along with every token: attention layers and the ends of the passes write an entry,
// each layer first reads all of them into the streams. The routers see a summary of the state and of the experts chosen so far.
#include "hc.h"
#include "moe.h"
#include "recur.h"

typedef struct {
    const float *norm[2], *read[2], *write[2], *mix[2];     // mixer and experts; weights of the streams for all passes
    int64_t n_head, n_kv;                   // n_kv 0: Mamba-2
    mat qkv, out, lora_down, lora_up;
    const float *gate;                      // [passes] of the low rank part of qkv
    mat down, up;
    amoe moe;
    const float *names;                     // [n_exp][route]: what a choice adds to the summary
} layer;
typedef struct { kvc kv; mamba2 m; } state;
typedef struct {
    layer *l; state *s;                     // [layers of the file]; [n_layer]: of each pass
    int64_t passes, layers, mem, route, lat, entries, ks, rs;
    hcs h;
    rbuf b;
    const float *stream;                    // [streams][n_embd] added to the embedding
    mat m_state, m_meta, m_q, m_k, m_v, m_out;              // the memory
    const float *m_entry, *q_b, *v_b, *out_b, *open, *open_b;       // open: gates of the streams
    mat r_state, r_read, r_diff, r_hist;    const float *r_b;       // features for the routers
    mat c_state, c_read, c_diff, c_route, c_out; const float *c_b, *c_out_b; float limit;     // would another pass help
    float mean[8];
    float *cur, *y, *q, *more, *low, *low2, *in;
    float *k, *v;                           // [MAX_BATCH][entries][ks]
    float *mq, *back;                       // [MAX_BATCH * streams]: queries, then what they found [ks]; that as a change of the streams [n_embd]
    float *now, *before, *found, *feats, *hist, *meta, *entry;      // rows of tokens. meta: summary, entropy, confidence, need of a pass
} metis;

static void load(arch *a) {
    metis *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, attn = 0, qkv = 0, rank = a_int(a, "attention.pass_lora_rank", 0), hc = a_int(a, "hyper_connection.count", 0);
    int64_t P = d->passes = a_int(a, "metis.pass_count", 0), M = d->mem = a_int(a, "metis.memory_length", 0), R = d->route = a_int(a, "metis.route_length", 0);
    if (P < 1 || a->n_layer % P || M < 1 || R < 1) bare_fail("metis16: %lld layers in %lld passes", a->n_layer, P);
    int64_t L = d->layers = a->n_layer / P;
    d->lat = a_int(a, "moe_latent_size", 0); d->limit = a_float(a, "metis.continuation_logit_limit", 0);
    d->l = a_alloc((size_t)L * sizeof *d->l); d->s = a_alloc((size_t)a->n_layer * sizeof *d->s);
    a_hc_init(a, &d->h, hc, 0);
    for (int64_t s = 0; s < hc; s++) d->mean[s] = 1.0f / (float)hc;
    d->cur = a_batch(a, w); d->y = a_batch(a, w); d->low = a_batch(a, d->lat); d->low2 = a_batch(a, d->lat);
    d->rs = A_STRIDE(d->lat + R); d->in = a_batch(a, d->rs);
    d->now = a_batch(a, w); d->before = a_batch(a, w); d->found = a_batch(a, w);
    d->feats = a_batch(a, R); d->hist = a_batch(a, R); d->meta = a_batch(a, R + 3); d->entry = a_batch(a, M);
    static const char *const part[2][4] = {
        {"blk.%lld.attn_norm.weight", "blk.%lld.hc_attn_read.weight", "blk.%lld.hc_attn_write.weight", "blk.%lld.hc_attn_mix.weight"},
        {"blk.%lld.ffn_norm.weight", "blk.%lld.hc_ffn_read.weight", "blk.%lld.hc_ffn_write.weight", "blk.%lld.hc_ffn_mix.weight"}};
    for (int64_t i = 0; i < L; i++) {
        layer *l = &d->l[i];
        for (int k = 0; k < 2; k++) {
            l->norm[k] = a_vec(a, i, part[k][0], w, 1); l->read[k] = a_vec(a, i, part[k][1], hc * P, 1);
            l->write[k] = a_vec(a, i, part[k][2], hc * P, 1); l->mix[k] = a_vec(a, i, part[k][3], hc * hc * P, 1);
        }
        l->n_head = a_int_at(a, "attention.head_count", i, 0); l->n_kv = a_int_at(a, "attention.head_count_kv", i, 0);
        for (int64_t p = 0; p < P; p++) {
            state *s = &d->s[p * L + i];
            if (a_int_at(a, "attention.head_count_kv", p * L + i, 0) != l->n_kv) bare_fail("metis16: layer %lld is not like layer %lld", p * L + i, i);
            if (l->n_kv) a_kv(a, &s->kv, a->head, a->head, l->n_kv, 0);
            else { mamba2_load(a, &s->m, i, &d->b, 0); a->recurrent = 1; }
        }
        if (l->n_kv) {
            int64_t n = a->head * (l->n_head + 2 * l->n_kv);
            l->qkv = a_mat(a, i, "blk.%lld.attn_qkv.weight", w, n, 1); l->out = a_mat(a, i, "blk.%lld.attn_output.weight", a->head * l->n_head, w, 1);
            l->lora_down = a_mat(a, i, "blk.%lld.attn_pass_lora_down.weight", w, rank, 1); l->lora_up = a_mat(a, i, "blk.%lld.attn_pass_lora_up.weight", rank, n, 1);
            l->gate = a_vec(a, i, "blk.%lld.attn_pass_gate.weight", P, 1);
            attn++; if (n > qkv) qkv = n;
        }
        l->down = a_mat(a, i, "blk.%lld.ffn_latent_down.weight", w, d->lat, 1); l->up = a_mat(a, i, "blk.%lld.ffn_latent_up.weight", d->lat, w, 1);
        a_moe_load(a, &l->moe, i);
        amoe *m = &l->moe;
        if (m->inp.cols != d->lat + R || m->dim != d->lat || !m->probs_b || !m->sh_gate.w || m->sh_up.cols != d->lat) bare_fail("unsupported experts in layer %lld", i, 0);
        m->gating = MOE_SOFTMAX_CHOSEN; m->norm = 0; m->scale = 0; m->groups = 0; m->bias_on_logits = 1; m->sh_inside = 1;
        m->route = d->in; m->route_s = d->rs;
        l->names = a_vec(a, i, "blk.%lld.ffn_exp_embd.weight", R * m->n_exp, 1);
        if (a->scratch < m->n_exp) a->scratch = m->n_exp;
    }
    if (!attn) bare_fail("metis16 without an attention layer", 0, 0);
    rbuf_alloc(&d->b);
    d->q = a_batch(a, qkv); d->more = a_batch(a, qkv);
    d->entries = P * (attn + 1); d->ks = A_STRIDE(M);
    d->k = a_alloc((size_t)(MAX_BATCH * d->entries * d->ks) * 4); d->v = a_alloc((size_t)(MAX_BATCH * d->entries * d->ks) * 4);
    d->mq = a_alloc((size_t)(MAX_BATCH * hc * d->ks) * 4); d->back = a_alloc((size_t)(MAX_BATCH * hc * w) * 4);
    const float *e = a_vec(a, 0, "stream_embd.weight", hc * w, 1);              // [n_embd][streams] in the file
    float *turned = a_alloc((size_t)(hc * w) * 4);
    for (int64_t i = 0; i < w; i++) for (int64_t s = 0; s < hc; s++) turned[s * w + i] = e[i * hc + s];
    d->stream = turned;
    d->m_state = a_mat(a, 0, "depth_mem_state_write.weight", w, M, 1); d->m_meta = a_mat(a, 0, "depth_mem_meta_write.weight", R + 3, M, 1);
    d->m_entry = a_vec(a, 0, "depth_mem_entry_bias.weight", M * d->entries, 1);
    d->m_q = a_mat(a, 0, "depth_mem_query.weight", w, M, 1); d->q_b = a_vec(a, 0, "depth_mem_query.bias", M, 1);
    d->m_k = a_mat(a, 0, "depth_mem_key.weight", M, M, 1); a_vec(a, 0, "depth_mem_key.bias", M, 1);     // the same for all entries: softmax drops it
    d->m_v = a_mat(a, 0, "depth_mem_value.weight", M, M, 1); d->v_b = a_vec(a, 0, "depth_mem_value.bias", M, 1);
    d->m_out = a_mat(a, 0, "depth_mem_out.weight", M, w, 1); d->out_b = a_vec(a, 0, "depth_mem_out.bias", w, 1);
    d->open = a_vec(a, 0, "depth_mem_stream_gate.weight", hc * w, 1); d->open_b = a_vec(a, 0, "depth_mem_stream_gate.bias", hc, 1);
    d->r_state = a_mat(a, 0, "depth_mem_route_state.weight", w, R, 1); d->r_read = a_mat(a, 0, "depth_mem_route_retr.weight", w, R, 1);
    d->r_diff = a_mat(a, 0, "depth_mem_route_diff.weight", w, R, 1); d->r_hist = a_mat(a, 0, "depth_mem_route_hist.weight", R, R, 1);
    d->r_b = a_vec(a, 0, "depth_mem_route.bias", R, 1);
    d->c_state = a_mat(a, 0, "cont_hidden_state.weight", w, R, 1); d->c_read = a_mat(a, 0, "cont_hidden_retr.weight", w, R, 1);
    d->c_diff = a_mat(a, 0, "cont_hidden_diff.weight", w, R, 1); d->c_route = a_mat(a, 0, "cont_hidden_route.weight", R, R, 1);
    d->c_b = a_vec(a, 0, "cont_hidden.bias", R, 1);
    d->c_out = a_mat(a, 0, "cont_output.weight", R, 1, 1); d->c_out_b = a_vec(a, 0, "cont_output.bias", 1, 1);
    int64_t tmp = 4 * w + 2 * A_STRIDE(R) + A_STRIDE(M) + 128;
    if (a->scratch < tmp) a->scratch = tmp;
    a->stages += (a->n_layer + P) * (32 + 16 * hc);
}
static void reset(arch *a) {
    metis *d = a->priv;
    for (int64_t i = 0; i < a->n_layer; i++) if (!d->l[i % d->layers].n_kv) mamba2_reset(&d->s[i].m);
}

typedef struct { metis *d; const layer *l; int64_t p, n; int end; } arg;      // pass; entries of the memory; end of a pass

static void open_job(actx *c, int64_t t, void *p) {
    metis *d = p;
    int64_t w = c->a->n_embd;
    float *x = d->h.x + t * d->h.xs;
    k_add(x, d->stream, (size_t)d->h.xs);
    k_hc_read(d->before + t * w, x, d->mean, d->h.hc, w);
    memset(d->hist + t * A_STRIDE(d->route), 0, (size_t)d->route * 4);
    d->meta[t * A_STRIDE(d->route + 3) + d->route + 2] = 0;
}

// ---- the memory
static void find_job(actx *c, int64_t j, void *p) {         // one stream of one token: softmax over the entries
    const arg *g = p;
    metis *d = g->d;
    float *q = d->mq + j * d->ks, *s = c->scratch;
    const float *k = d->k + j / d->h.hc * d->entries * d->ks, *v = d->v + j / d->h.hc * d->entries * d->ks;
    k_axpy(q, d->q_b, (size_t)d->mem, 1.0f);
    for (int64_t i = 0; i < g->n; i++) s[i] = k_dotf(q, k + i * d->ks, (size_t)d->mem);
    k_softmax(s, (size_t)g->n, 1.0f / sqrtf((float)d->mem));
    memcpy(q, d->v_b, (size_t)d->mem * 4);
    for (int64_t i = 0; i < g->n; i++) k_axpy(q, v + i * d->ks, (size_t)d->mem, s[i]);
}
static void plus_rows(float *y, const mat *m, const float *x, int64_t n, float *tmp) {     // y += M x; tmp: y, then that of k_rows
    k_rows(m, x, tmp, tmp + A_STRIDE(n));
    k_axpy(y, tmp, (size_t)n, 1.0f);
}
static void state_job(actx *c, int64_t t, void *p) {        // adds what was found to the streams; then the features
    const arg *g = p;
    metis *d = g->d;
    int64_t w = c->a->n_embd, hc = d->h.hc, R = d->route;
    float *x = d->h.x + t * d->h.xs, *now = d->now + t * w, *found = d->found + t * w, *before = d->before + t * w;
    float *f = d->feats + t * A_STRIDE(R), *hist = d->hist + t * A_STRIDE(R), *tmp = c->scratch;
    if (g->n) {
        memset(found, 0, (size_t)w * 4);
        for (int64_t s = 0; s < hc; s++) {
            float *b = d->back + (t * hc + s) * w, open = k_dotf(x + s * w, d->open + s * w, (size_t)w) + d->open_b[s];
            k_axpy(b, d->out_b, (size_t)w, 1.0f);
            k_axpy(x + s * w, b, (size_t)w, 1.0f / (1.0f + expf(-open)));
            k_axpy(found, b, (size_t)w, d->mean[s]);
        }
    }
    if (g->end && g->p == d->passes - 1) return;
    k_hc_read(now, x, d->mean, hc, w);
    memcpy(f, d->r_b, (size_t)R * 4);
    plus_rows(f, &d->r_state, now, R, tmp);
    if (g->n) plus_rows(f, &d->r_read, found, R, tmp);
    plus_rows(f, &d->r_hist, hist, R, tmp);
    if (g->end) for (int64_t i = 0; i < w; i++) before[i] = now[i] - before[i];
    if (g->end) plus_rows(f, &d->r_diff, before, R, tmp);
    a_act(A_TANH, f, (size_t)R);
    if (!g->end) return;
    float *h = tmp + 4 * w + A_STRIDE(R) + 64, need;
    memcpy(h, d->c_b, (size_t)R * 4);
    plus_rows(h, &d->c_state, now, R, tmp); plus_rows(h, &d->c_read, found, R, tmp);
    plus_rows(h, &d->c_diff, before, R, tmp); plus_rows(h, &d->c_route, f, R, tmp);
    a_act(A_SILU, h, (size_t)R);
    k_rows(&d->c_out, h, &need, tmp);
    float size = fmaxf(sqrtf(k_dotf(now, now, (size_t)w) / (float)w), 1e-6f), change = sqrtf(k_dotf(before, before, (size_t)w) / (float)w);
    need += d->c_out_b[0] + tanhf(change / size) - 0.5f;
    d->meta[t * A_STRIDE(R + 3) + R + 2] = 1.0f / (1.0f + expf(-fminf(fmaxf(need, -d->limit), d->limit)));
    memcpy(before, now, (size_t)w * 4);
}
static void recall(actx *c, const arg *g) {
    metis *d = g->d;
    int64_t w = c->a->n_embd, all = c->n * d->h.hc;
    for (int64_t r = 0; g->n && r < all; r += MAX_BATCH) {
        int64_t n = all - r < MAX_BATCH ? all - r : MAX_BATCH;
        a_prep_n(c, n, d->h.x + r * w, w, w);
        a_mulp_n(c, n, &d->m_q, d->mq + r * d->ks, d->ks);
        a_barrier(c);
    }
    if (g->n) a_for(c, all, find_job, (void *)g);
    for (int64_t r = 0; g->n && r < all; r += MAX_BATCH) {
        int64_t n = all - r < MAX_BATCH ? all - r : MAX_BATCH;
        a_prep_n(c, n, d->mq + r * d->ks, d->ks, d->mem);
        a_mulp_n(c, n, &d->m_out, d->back + r * w, w);
        a_barrier(c);
    }
    a_for(c, c->n, state_job, (void *)g);
}
static void mean_job(actx *c, int64_t t, void *p) { const metis *d = p; k_hc_read(d->now + t * c->a->n_embd, d->h.x + t * d->h.xs, d->mean, d->h.hc, c->a->n_embd); }
static void entry_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    metis *d = g->d;
    float *e = d->entry + t * d->ks;
    k_axpy(e, d->m_entry + g->n * d->mem, (size_t)d->mem, 1.0f);
    plus_rows(e, &d->m_meta, d->meta + t * A_STRIDE(d->route + 3), d->mem, c->scratch);
}
static void remember(actx *c, const arg *g) {               // as entry n
    metis *d = g->d;
    int64_t w = c->a->n_embd, s = d->entries * d->ks;
    if (g->end) a_prep(c, d->now, w, w); else a_prep_after(c, mean_job, d, d->now, w, w);
    a_mulp(c, &d->m_state, d->entry, d->ks);
    a_barrier(c);
    a_prep_after(c, entry_job, (void *)g, d->entry, d->ks, d->mem);
    a_mulp(c, &d->m_k, d->k + g->n * d->ks, s); a_mulp(c, &d->m_v, d->v + g->n * d->ks, s);
    a_barrier(c);
}

// ---- the layers
static void lora_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    int64_t s = A_STRIDE(g->l->qkv.rows);
    (void)c;
    k_axpy(g->d->q + t * s, g->d->more + t * s, (size_t)g->l->qkv.rows, g->l->gate[g->p]);
}
static void attention(actx *c, arg *g, const kvc *kv) {
    metis *d = g->d;
    const layer *l = g->l;
    int64_t w = c->a->n_embd, s = A_STRIDE(l->qkv.rows), hd = c->a->head, rs = A_STRIDE(l->lora_down.rows);
    float *low = d->back;                   // free between two readings of the memory
    a_prep(c, d->cur, w, w);
    a_mulp(c, &l->qkv, d->q, s); a_mulp(c, &l->lora_down, low, rs);
    a_barrier(c);
    a_mul(c, &l->lora_up, low, rs, d->more, s);
    a_attend(c, &(aattn){.kv = kv, .n_head = l->n_head, .q = d->q, .qs = s, .k = d->q + l->n_head * hd, .v = d->q + (l->n_head + l->n_kv) * hd,
                         .ks = s, .vs = s, .out = d->q, .os = s, .first = lora_job, .arg = g});
    a_mul(c, &l->out, d->q, s, d->y, w);
}
static void route_job(actx *c, int64_t t, void *p) {
    const metis *d = p;
    (void)c;
    memcpy(d->in + t * d->rs, d->low + t * d->lat, (size_t)d->lat * 4);
    memcpy(d->in + t * d->rs + d->lat, d->feats + t * A_STRIDE(d->route), (size_t)d->route * 4);
}
static void told(actx *c, int64_t t, float *s, const int32_t *id, const float *w, void *p) {     // s: the logits
    const arg *g = p;
    metis *d = g->d;
    const amoe *m = &g->l->moe;
    int64_t R = d->route, n = m->n_exp;
    float *sum = d->meta + t * A_STRIDE(R + 3), *hist = d->hist + t * A_STRIDE(R), *logit = c->scratch, top = -INFINITY, entropy = 0;
    memset(sum, 0, (size_t)R * 4);
    for (int64_t j = 0; j < m->used; j++) k_axpy(sum, g->l->names + id[j] * R, (size_t)R, w[j]);
    for (int64_t i = 0; i < R; i++) hist[i] = 0.5f * (hist[i] + sum[i]);
    memcpy(logit, s, (size_t)n * 4);
    k_softmax(s, (size_t)n, 1.0f);
    for (int64_t i = 0; i < n; i++) top = fmaxf(top, logit[i]);
    float best = 0;
    for (int64_t i = 0; i < n; i++) best = fmaxf(best, s[i]);
    float all = top - logf(best);           // ln p = logit - all
    for (int64_t i = 0; i < n; i++) entropy -= s[i] * fmaxf(logit[i] - all, -20.72326584f);     // ln 1e-9
    sum[R] = entropy; sum[R + 1] = best;
}

static void pass(actx *c) {
    arch *a = c->a;
    metis *d = a->priv;
    hcs *h = &d->h;
    int64_t hc = h->hc, w = a->n_embd;
    arg g = {.d = d};
    a_hc_open(c, h);
    a_for(c, c->n, open_job, d);
    for (g.p = 0; g.p < d->passes; g.p++) {
        for (int64_t i = 0; i < d->layers; i++) {
            const layer *l = g.l = &d->l[i];
            const state *s = &d->s[g.p * d->layers + i];
            recall(c, &g);
            a_hc_read(c, h, l->read[0] + g.p * hc, l->norm[0], d->cur);
            if (l->n_kv) attention(c, &g, &s->kv);
            else { a_prep(c, d->cur, w, w); mamba2_in(c, &s->m, &d->b, 0); a_barrier(c); mamba2_out(c, &s->m, &d->b, 0, d->y); }
            a_hc_write(c, h, l->write[0] + g.p * hc, l->mix[0] + g.p * hc * hc, d->y);
            a_hc_read(c, h, l->read[1] + g.p * hc, l->norm[1], d->cur);
            a_mul(c, &l->down, d->cur, w, d->low, d->lat);
            a_for(c, c->n, route_job, d);
            amoe m = l->moe;
            m.told = told; m.arg = &g;
            a_moe(c, &m, d->low, d->low2);
            a_mul(c, &l->up, d->low2, d->lat, d->y, w);
            a_hc_write(c, h, l->write[1] + g.p * hc, l->mix[1] + g.p * hc * hc, d->y);
            if (l->n_kv) { remember(c, &g); g.n++; }
        }
        g.end = 1;
        recall(c, &g);
        if (g.p < d->passes - 1) { remember(c, &g); g.n++; }
        g.end = 0;
    }
    a_hc_head(c, h, NULL);
    a_output(c);
}
const archdef arch_metis = {" metis16 ", load, pass, reset};
