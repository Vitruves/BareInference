// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Latent attention. The cache holds the latent, not the keys and values of each head: 1.1 KB instead of 20 KB (20 heads) or
// 82 KB (128 heads) for a position of a layer. Scores need no keys either: q . (K_b c) = (K_b' q) . c, so a head brings its
// query into the latent space once (kb is stored transposed for that), then all heads read the same rows, which stay in the
// L2 cache. The mix of latents becomes the result of the head through vb, once again.
#include "mla.h"
#include <math.h>
#include <stdlib.h>

// Shared by all layers, which run one after the other.
static struct {
    int64_t q, row, out, qa, kv, gate, iq, ik, iw, vg, near, lat;
    float *qs, *lats, *abs, *mix, *outs, *qas, *kvs, *ks, *vs, *gates, *iqs, *iks, *iws, *vgs;
    __fp16 *nears;                          // [threads][top * row]: the chosen rows of a token, one after the other
    picks p;
} b;

static void room(arch *a, const mla *l) {
    int64_t H = l->n_head, hd = l->nope + l->rot, kv = l->kvb.w ? l->kvb.rows : 0, top = l->top < a->n_ctx ? l->top : a->n_ctx;
    #define GROW(have, need, ...) if ((need) > b.have) { b.have = need; __VA_ARGS__; }
    GROW(q, H * hd, b.qs = a_batch(a, b.q); if (kv) b.ks = a_batch(a, b.q))
    GROW(lat, l->row, b.lats = a_batch(a, l->row))
    GROW(row, kv ? 0 : H * l->row, b.abs = a_batch(a, b.row); b.mix = a_batch(a, b.row))
    GROW(out, H * l->hv, b.outs = a_batch(a, b.out); if (kv) b.vs = a_batch(a, b.out))
    GROW(qa, l->qa.rows, b.qas = a_batch(a, b.qa))
    GROW(kv, kv, b.kvs = a_batch(a, b.kv))
    GROW(gate, l->gate.rows, b.gates = a_batch(a, b.gate))
    GROW(near, top * l->row, b.nears = a_alloc((size_t)(a->e->n_threads * b.near) * 2))
    if (l->own) {
        const dsa *d = l->own;
        GROW(iq, d->qb.rows, b.iqs = a_batch(a, b.iq))
        GROW(ik, d->k.rows, b.iks = a_batch(a, b.ik))
        GROW(iw, d->proj.rows, b.iws = a_batch(a, b.iw))
        if (d->q_norm) GROW(qa, a->n_embd, b.qas = a_batch(a, b.qa))
        if (d->ape) {
            GROW(vg, 2 * A_STRIDE(d->x.dim), b.vgs = a_batch(a, b.vg))
            if ((2 * d->x.pool + 1) * d->x.dim > a->scratch) a->scratch = (2 * d->x.pool + 1) * d->x.dim;
        }
        a_picks(a, &d->x, &b.p);
    }
    #undef GROW
    int64_t floats = 8 * l->row + 8 * (l->nope + l->lora) + 1024;
    if (floats > a->scratch) a->scratch = floats;
}

void a_mla_load(arch *a, mla *l, int64_t il, int64_t q_lora, int64_t window, const mla *from) {
    int64_t w = a->n_embd, H = l->n_head, hd = l->nope + l->rot;
    const indexer *x = l->own ? &l->own->x : l->by;
    if (x) l->top = (x->top + (x->pool > 1)) * x->pool;
    if (H < 1 || l->lora < 32 || (l->lora & 31) || (l->rot & 15) || l->nope < 0 || l->hv < 1) bare_fail("latent attention with %lld heads, latents of %lld", H, l->lora);
    if (q_lora > 0) {
        l->qa = a_mat(a, il, "blk.%lld.attn_q_a.weight", w, q_lora, 1);
        l->qa_norm = a_vec(a, il, "blk.%lld.attn_q_a_norm.weight", q_lora, 1);
        l->qb = a_mat(a, il, "blk.%lld.attn_q_b.weight", q_lora, H * hd, 1);
    } else l->qb = a_mat(a, il, "blk.%lld.attn_q.weight", w, H * hd, 1);
    l->o = a_mat(a, il, "blk.%lld.attn_output.weight", H * l->hv, w, 1);
    l->row = A_STRIDE(l->lora + l->rot);
    if (!from) {
        l->kva = a_mat(a, il, "blk.%lld.attn_kv_a_mqa.weight", w, l->lora + l->rot, 1);
        l->kva_norm = a_vec(a, il, "blk.%lld.attn_kv_a_norm.weight", l->lora, 1);
        l->kvb = a_mat(a, il, "blk.%lld.attn_kv_b.weight", l->lora, H * (l->nope + l->hv), 0);
    }
    if (l->kvb.w) {
        if (l->gate.w || l->top || l->grow || l->k_norm || l->sink) bare_fail("attn_kv_b in one matrix is not supported for %s", (int64_t)a->name, 0);
        a_kv(a, &l->full, hd, l->hv, H, window);
    } else {
        if (!l->nope) bare_fail("latent attention without a query for the latent", 0, 0);
        l->kb = a_mat(a, il, "blk.%lld.attn_k_b.weight", l->nope, l->lora * H, 1);
        l->vb = a_mat(a, il, "blk.%lld.attn_v_b.weight", l->lora, l->hv * H, 1);
        l->window = window > 0 ? window : a->n_ctx;
        l->ring = window > 0 && window + MAX_BATCH < a->n_ctx ? window + MAX_BATCH : a->n_ctx;
        if (from && (from->row != l->row || from->ring != l->ring)) bare_fail("layer %lld shares the latents of a layer of another kind", il, 0);
        l->cache = from ? from->cache : a_alloc((size_t)(l->ring * l->row) * 2 + CACHE_SPARE);
    }
    room(a, l);
    a->stages += 32 + 12 * H;
}

dsa *a_dsa_load(arch *a, int64_t il, int64_t q_lora) {
    dsa *d = a_alloc(sizeof *d);
    int64_t H = a_int(a, "attention.indexer.head_count", 0), dim = a_int(a, "attention.indexer.key_length", 0), w = a->n_embd;
    int64_t pool = a_tensor(a, il, "blk.%lld.indexer_compressor_ape.weight") ? a_int(a, "attention.indexer.kpool", 0) : 1;
    if (pool < 1 || pool > 64) bare_fail("an indexer with blocks of %lld tokens", pool, 0);
    d->x = (indexer){.heads = H, .dim = dim, .pool = pool, .top = a_int(a, "attention.indexer.top_k", 0) / pool, .key = a_alloc((size_t)((a->n_ctx / pool + 1) * dim) * 2)};
    if (pool > 1) {
        d->x.no_tail = !a_int(a, "attention.indexer.kpool_select_tail", 0);
        d->value = a_mat(a, il, "blk.%lld.indexer_compressor_value.weight", dim, dim, 0);
        d->gate = a_mat(a, il, "blk.%lld.indexer_compressor_gate.weight", d->value.w ? dim : w, dim, 1);
        d->ape = a_vec(a, il, "blk.%lld.indexer_compressor_ape.weight", pool * dim, 1);
        d->pool_norm = a_vec(a, il, "blk.%lld.indexer_compressor_norm.weight", dim, 0);
        d->raw = a_alloc((size_t)(a->n_ctx * 2 * dim) * 2);
    }
    d->qb = a_mat(a, il, "blk.%lld.indexer.attn_q_b.weight", q_lora > 0 ? q_lora : w, H * dim, 1);
    d->k = a_mat(a, il, "blk.%lld.indexer.attn_k.weight", w, dim, 1);
    d->proj = a_mat(a, il, "blk.%lld.indexer.proj.weight", w, H, 1);
    d->k_norm = a_vec(a, il, "blk.%lld.indexer.k_norm.weight", dim, 1); d->k_norm_b = a_vec(a, il, "blk.%lld.indexer.k_norm.bias", dim, !d->value.w);
    if (q_lora <= 0) { d->q_norm = a_vec(a, il, "blk.%lld.indexer.q_norm.weight", w, 1); d->q_norm_b = a_vec(a, il, "blk.%lld.indexer.q_norm.bias", w, 1); }
    d->grow = a_vec(a, il, "blk.%lld.indexer.ssmax.weight", H, 0); d->grow_b = a_vec(a, il, "blk.%lld.indexer.ssmax.bias", H, d->grow != NULL);
    return d;
}

const float *a_mla_rope(const arch *a, int64_t rot, float base, const float *freqs, float unit, float *scale) {
    rope_scale s = a_rope_scale(a);
    if (s.factor <= 0) s.type = 0;
    float ln = s.type ? 0.1f * logf(s.factor) : 0, all = s.log_mult / unit, given = s.attn_factor > 0 ? s.attn_factor : 1.0f, size = given;
    // Known only for deepseek2: a file with a multiplier wants no other magnitude of the cosines
    int plain = !strcmp(a->name, "deepseek2") && all != 0 && all != 1.0f;
    if (s.type == 2) size *= plain ? 1.0f : (1.0f + ln) / (1.0f + all * ln);
    float m = (s.type == 2 ? size : given * (1.0f + ln)) * (1.0f + all * ln);
    if (scale) *scale = m * m;
    s.log_mult = 1.0f; s.attn_factor = 1.0f;
    float *r = a_rope(a, rot, base, freqs, &s);
    if (size != 1.0f) k_scale(r, (size_t)(a->n_ctx * rot), size);
    return r;
}

typedef struct { const mla *l; const float *x; int64_t t; const __fp16 *near; int64_t len; } marg;     // near: chosen rows of token t, or NULL

static void turn(const mla *l, float *x, int64_t pos) {                 // the last l->rot values of a query or key, at x
    if (l->rope) (l->halves ? k_rope_any : k_rope_interleaved)(x, l->rope + pos * l->rot, (size_t)l->rot);
}
static float growth(const float *s, const float *add, int64_t h, int64_t pos) { return s ? s[h] * logf((float)(pos + 1)) + add[h] : 1.0f; }
static float temperature(const mla *l, int64_t h, int64_t pos) {
    return (l->temp != 0 ? 1.0f + l->temp * logf((float)(pos / l->temp_len + 1)) : 1.0f) * growth(l->grow, l->grow_b, h, pos);
}

static void turn_index(const dsa *d, float *x, int64_t pos) {          // a query or key of the indexer
    if (d->rot) (d->interleaved ? k_rope_interleaved : k_rope_any)(d->last ? x + d->x.dim - d->rot : x, d->rope + pos * d->rot, (size_t)d->rot);
}

static void latent_job(actx *c, int64_t t, void *p) {       // norms, rotation, caches
    const mla *l = ((marg *)p)->l;
    const dsa *d = l->own;
    int64_t at = c->pos + t;
    if (l->qa.w) { float *q = b.qas + t * A_STRIDE(l->qa.rows); k_rmsnorm_eps(q, q, l->qa_norm, (size_t)l->qa.rows, l->eps > 0 ? l->eps : c->a->eps); }
    if (l->kva.w) {
        float *k = b.lats + t * l->row;
        k_rmsnorm_eps(k, k, l->kva_norm, (size_t)l->lora, l->eps > 0 ? l->eps : c->a->eps);
        if (l->k_norm) k_rmsnorm_eps(k + l->lora, k + l->lora, l->k_norm, (size_t)l->rot, l->eps > 0 ? l->eps : c->a->eps);
        turn(l, k + l->lora, at);
        if (l->cache) k_to_f16(l->cache + at % l->ring * l->row, k, (size_t)l->row);
    }
    if (d) {
        float *k = b.iks + t * A_STRIDE(d->k.rows);
        if (d->k_norm_b) k_layernorm(k, k, d->k_norm, d->k_norm_b, (size_t)d->k.rows, d->eps);
        else k_rmsnorm_eps(k, k, d->k_norm, (size_t)d->k.rows, c->a->eps);
        if (d->ape) return;                 // a block has a key, not a token: block_job
        turn_index(d, k, at);
        if (!d->as_is) k_hadamard(k, d->x.dim);
        k_to_f16(d->x.key + at * d->x.dim, k, (size_t)d->x.dim);
    }
}

static void raw_job(actx *c, int64_t t, void *p) {          // the values and scores of a token
    const dsa *d = ((marg *)p)->l->own;
    int64_t n = d->x.dim, s = A_STRIDE(n);
    __fp16 *raw = d->raw + (c->pos + t) * 2 * n;
    k_to_f16(raw, d->value.w ? b.vgs + t * 2 * s : b.iks + t * s, (size_t)n);
    k_to_f16(raw + n, b.vgs + t * 2 * s + s, (size_t)n);
}
static void block_job(actx *c, int64_t j, void *p) {        // the key of a block that is complete now, at the position of its first token
    const dsa *d = ((marg *)p)->l->own;
    int64_t n = d->x.dim, pool = d->x.pool, k = c->pos / pool + j;
    const __fp16 *raw = d->raw + k * pool * 2 * n;
    float *x = c->scratch, *out = x + 2 * pool * n;
    const float *v[64], *s[64];
    for (int64_t i = 0; i < 2 * pool * n; i++) x[i] = (float)raw[i];
    for (int64_t i = 0; i < pool; i++) { v[i] = x + 2 * i * n; s[i] = v[i] + n; k_add(x + (2 * i + 1) * n, d->ape + i * n, (size_t)n); }
    k_pool(out, v, s, pool, n);
    if (d->pool_norm) k_rmsnorm_eps(out, out, d->pool_norm, (size_t)n, c->a->eps);
    turn_index(d, out, k * pool);
    if (!d->as_is) k_hadamard(out, n);
    k_to_f16(d->x.key + k * n, out, (size_t)n);
}
static void make_blocks(actx *c, marg *g) {
    const dsa *d = g->l->own;
    int64_t n = d->x.dim, s = A_STRIDE(n);
    if (d->value.w) { a_prep(c, b.iks, s, n); a_mulp(c, &d->value, b.vgs, 2 * s); a_mulp(c, &d->gate, b.vgs + s, 2 * s); a_barrier(c); }
    a_for(c, c->n, raw_job, g);
    a_for(c, (c->pos + c->n) / d->x.pool - c->pos / d->x.pool, block_job, g);
}

static void turn_query(actx *c, const mla *l, int64_t t, int64_t h, const float *q, float *into) {     // the part that the latent has no share in
    memset(into + l->lora, 0, (size_t)(l->row - l->lora) * 4);
    if (l->rot) {
        memcpy(into + l->lora, q + l->nope, (size_t)l->rot * 4);
        turn(l, into + l->lora, c->pos + t);
    }
    float s = temperature(l, h, c->pos + t);
    if (s != 1.0f) k_scale(into, (size_t)l->row, s);
}

static void look(actx *c, const marg *g, int64_t t, const __fp16 *q, int64_t h, int64_t heads, float *mix) {     // heads from h on
    const mla *l = g->l;
    const __fp16 *k = g->near ? g->near : l->cache;
    int64_t end = c->pos + t + 1, len = g->near ? g->len : end < l->window ? end : l->window, ring = g->near ? len : l->ring;
    if (l->sink) k_attend(q, k, k, mix, heads, l->row, l->row, len, g->near ? 0 : (end - len) % ring, ring, l->scale, 0, l->sink + h);
    else k_flash_attn_gqa(q, k, k, mix, heads, l->row, len, g->near ? (uint64_t)ring << 32 : (uint64_t)((end - len) % ring) | (uint64_t)ring << 32, l->scale, 0);
}

static void shut(const mla *l, int64_t t, int64_t h, float *out) {      // the gate
    const float *g = b.gates + t * A_STRIDE(l->gate.rows);
    if (l->gate.rows == l->n_head) k_scale(out, (size_t)l->hv, 1.0f / (1.0f + expf(-g[h])));
    else k_sigmoid_mul(out, g + h * l->hv, (size_t)l->hv);
}

static void head_job(actx *c, int64_t j, void *p) {         // a head for a token from its query to its result: no barrier in between
    const marg *g = p;
    const mla *l = g->l;
    int64_t t = g->near ? g->t : j / l->n_head, h = j % l->n_head, hd = l->nope + l->rot;
    const float *q = b.qs + t * A_STRIDE(l->n_head * hd) + h * hd;
    float *in = c->scratch, *mix = in + l->row, *tmp = mix + 2 * l->row, *out = b.outs + t * A_STRIDE(l->n_head * l->hv) + h * l->hv;
    __fp16 *qh = (__fp16 *)(mix + l->row);
    mat kb = a_slice(&l->kb, h * l->lora, l->lora), vb = a_slice(&l->vb, h * l->hv, l->hv);
    k_rows(&kb, q, in, tmp);
    turn_query(c, l, t, h, q, in);
    k_to_f16(qh, in, (size_t)l->row);
    look(c, g, t, qh, h, 1, mix);
    k_rows(&vb, mix, out, tmp);
    if (l->gate.w) shut(l, t, h, out);
}

static void heads_of(actx *c, const marg *g, int64_t t, int64_t h) {    // up to 4 heads for a token of a prompt, whose queries are latents already
    const mla *l = g->l;
    int64_t hd = l->nope + l->rot, n = l->n_head - h < 4 ? l->n_head - h : 4;
    const float *q = b.qs + t * A_STRIDE(l->n_head * hd);
    float *in = b.abs + (t * l->n_head + h) * l->row;
    __fp16 *qh = (__fp16 *)c->scratch;
    for (int64_t i = 0; i < n; i++) {
        turn_query(c, l, t, h + i, q + (h + i) * hd, in + i * l->row);
        k_to_f16(qh + i * l->row, in + i * l->row, (size_t)l->row);
    }
    look(c, g, t, qh, h, n, b.mix + (t * l->n_head + h) * l->row);
}
static void heads_job(actx *c, int64_t j, void *p) { heads_of(c, p, j % c->n, j / c->n * 4); }

// The same on the matrix unit: 32 tokens at a time, and two heads, which read the same rows
static int64_t together(const mla *l) { return l->sink || l->row > 576 || l->n_head & 1 ? 1 : 2; }
static void tile_job(actx *c, int64_t j, void *p) {
    const mla *l = ((const marg *)p)->l;
    int64_t n = together(l), tiles = (c->n + 31) / 32, t0 = j % tiles * 32, h = j / tiles * n, hd = l->nope + l->rot, br = c->n - t0 < 32 ? c->n - t0 : 32;
    int64_t from = t0 * l->n_head + h;
    for (int64_t t = t0; t < t0 + br; t++) for (int64_t i = 0; i < n; i++) {
        float *in = b.abs + (t * l->n_head + h + i) * l->row;
        turn_query(c, l, t, h + i, b.qs + t * A_STRIDE(l->n_head * hd) + (h + i) * hd, in);
        k_to_f16((__fp16 *)(b.abs + (t * l->n_head + h) * l->row) + i * l->row, in, (size_t)l->row);     // in place, never past what is read
    }
    k_amx_flash_attn_prefill(&(struct amx_fa_args){
        .q = (const __fp16 *)(b.abs + from * l->row), .k = l->cache, .v = l->cache, .out = b.mix + from * l->row,
        .q_stride_bytes = l->n_head * l->row * 4, .o_stride_bytes = l->n_head * l->row * 4, .head_dim = l->row, .br = br, .pos0 = c->pos + t0,
        .window = l->window, .ring = l->ring, .scale = l->scale, .sink = l->sink ? l->sink[h] : 0.0f, .has_sink = l->sink != NULL, .heads = n,
    }, *(const int64_t *)((const uint8_t *)c->e->amx_fp + AF_BACKEND));
}

// ---------------------------------------------------------------- sparse attention

static int64_t chosen(int64_t t) { int64_t n = 0; for (int64_t i = 0; i < b.p.runs[t]; i++) n += b.p.run[t * b.p.rs + i].n; return n; }
static void gather(const mla *l, int64_t t, int64_t from, int64_t to, __fp16 *near) {  // rows from to to - 1 of those that token t reads
    const arun *r = b.p.run + t * b.p.rs;
    for (int64_t at = 0; at < to; at += r++->n) {
        int64_t i = from > at ? from - at : 0, n = to - at < r->n ? to - at : r->n;
        if (n > i) memcpy(near + (at + i) * l->row, l->cache + (r->at + i) * l->row, (size_t)((n - i) * l->row) * 2);
    }
}
static void gather_job(actx *c, int64_t j, void *p) {
    const marg *g = p;
    (void)c;
    gather(g->l, g->t, j * 64, j * 64 + 64 < g->len ? j * 64 + 64 : g->len, b.nears);
}
static void sparse_job(actx *c, int64_t t, void *p) {       // all heads of a token: its rows are gathered once
    marg g = *(const marg *)p;
    g.len = chosen(t);
    if (b.p.runs[t] > 1) { __fp16 *near = b.nears + c->tid * b.near; gather(g.l, t, 0, g.len, near); g.near = near; }
    else g.near = g.l->cache + b.p.run[t * b.p.rs].at * g.l->row;
    for (int64_t h = 0; h < g.l->n_head; h += 4) heads_of(c, &g, t, h);
}
static void index_query_job(actx *c, int64_t t, void *p) {
    const dsa *d = ((marg *)p)->l->own;
    float *q = b.iqs + t * A_STRIDE(d->qb.rows);
    int64_t at = c->pos + t;
    for (int64_t h = 0; h < d->x.heads; h++, q += d->x.dim) {
        turn_index(d, q, at);
        if (d->grow) k_scale(q, (size_t)d->x.dim, growth(d->grow, d->grow_b, h, at));
        if (!d->as_is) k_hadamard(q, d->x.dim);
    }
}
static void index_norm_job(actx *c, int64_t t, void *p) {
    const marg *g = p;
    const dsa *d = g->l->own;
    int64_t w = c->a->n_embd;
    k_layernorm(b.qas + t * w, g->x + t * w, d->q_norm, d->q_norm_b, (size_t)w, d->eps);
}

// ---------------------------------------------------------------- keys and values of all heads, for old files

static void expand_job(actx *c, int64_t t, void *p) {       // from [nope | hv] for each head
    const mla *l = ((marg *)p)->l;
    int64_t H = l->n_head, hd = l->nope + l->rot;
    float *q = b.qs + t * A_STRIDE(H * hd), *k = b.ks + t * A_STRIDE(H * hd), *v = b.vs + t * A_STRIDE(H * l->hv), s = temperature(l, 0, c->pos + t);
    const float *kv = b.kvs + t * A_STRIDE(l->kvb.rows);
    for (int64_t h = 0; h < H; h++, kv += l->nope + l->hv, k += hd, v += l->hv, q += hd) {
        memcpy(k, kv, (size_t)l->nope * 4); memcpy(k + l->nope, b.lats + t * l->row + l->lora, (size_t)l->rot * 4);
        memcpy(v, kv + l->nope, (size_t)l->hv * 4);
        turn(l, q + l->nope, c->pos + t);
        if (s != 1.0f) k_scale(q, (size_t)hd, s);
    }
}

static void gate_job(actx *c, int64_t t, void *p) {
    const mla *l = ((marg *)p)->l;
    (void)c;
    for (int64_t h = 0; h < l->n_head; h++) shut(l, t, h, b.outs + t * A_STRIDE(l->n_head * l->hv) + h * l->hv);
}

void a_mla(actx *c, const mla *l, const float *x, float *y) {
    int64_t w = c->a->n_embd, H = l->n_head, hd = l->nope + l->rot, qs = A_STRIDE(H * hd), as = H * l->row, os = A_STRIDE(H * l->hv);
    const dsa *d = l->own;
    const indexer *by = d ? &d->x : l->by;
    int some = l->top && (by ? !a_pick_all(c, by) : c->pos + c->n > l->top), choose = some && d;       // else every token reads all before it
    marg g = {.l = l, .x = x};
    a_prep(c, x, w, w);
    if (l->qa.w) a_mulp(c, &l->qa, b.qas, A_STRIDE(l->qa.rows)); else a_mulp(c, &l->qb, b.qs, qs);
    if (l->kva.w) a_mulp(c, &l->kva, b.lats, l->row);
    if (l->gate.w) a_mulp(c, &l->gate, b.gates, A_STRIDE(l->gate.rows));
    if (d) a_mulp(c, &d->k, b.iks, A_STRIDE(d->k.rows));
    if (d && d->ape && !d->value.w) a_mulp(c, &d->gate, b.vgs + A_STRIDE(d->x.dim), 2 * A_STRIDE(d->x.dim));
    if (choose) a_mulp(c, &d->proj, b.iws, A_STRIDE(d->proj.rows));
    a_barrier(c);
    if (l->qa.w) {
        a_prep_after(c, latent_job, &g, b.qas, A_STRIDE(l->qa.rows), l->qa.rows);
        a_mulp(c, &l->qb, b.qs, qs);
        if (choose) a_mulp(c, &d->qb, b.iqs, A_STRIDE(d->qb.rows));
        a_barrier(c);
    } else {
        a_for(c, c->n, latent_job, &g);
        if (choose) { a_prep_after(c, index_norm_job, &g, b.qas, w, w); a_mulp(c, &d->qb, b.iqs, A_STRIDE(d->qb.rows)); a_barrier(c); }
    }
    if (d && d->ape) make_blocks(c, &g);
    if (choose) {
        a_for(c, c->n, index_query_job, &g);
        a_pick(c, &d->x, &b.p, b.iqs, A_STRIDE(d->qb.rows), b.iws, A_STRIDE(d->proj.rows), 1.0f / sqrtf((float)(d->x.heads * d->x.dim)));
    }
    if (l->kvb.w) {
        a_mul(c, &l->kvb, b.lats, l->row, b.kvs, A_STRIDE(l->kvb.rows));
        a_attend(c, &(aattn){.kv = &l->full, .n_head = H, .q = b.qs, .qs = qs, .k = b.ks, .v = b.vs, .ks = qs, .vs = os, .first = expand_job, .arg = &g,
                             .scale = l->scale, .out = b.outs, .os = os});
    } else if (c->n < 8 && !some) a_for(c, c->n * H, head_job, &g);
    else if (c->n < 8) for (g.t = 0; g.t < c->n; g.t++) {
        g.len = chosen(g.t); g.near = b.nears;
        a_for(c, (g.len + 63) / 64, gather_job, &g);
        a_for(c, H, head_job, &g);
    } else {
        for (int64_t h = 0; h < H; h++) {
            mat kb = a_slice(&l->kb, h * l->lora, l->lora);
            a_mul(c, &kb, b.qs + h * hd, qs, b.abs + h * l->row, as);
        }
        if (some) a_for(c, c->n, sparse_job, &g);
        else if (c->n >= 16 && c->e->amx_fp && l->row <= 768) a_for(c, H / together(l) * ((c->n + 31) / 32), tile_job, &g);
        else a_for(c, (H + 3) / 4 * c->n, heads_job, &g);
        for (int64_t h = 0; h < H; h++) {
            mat vb = a_slice(&l->vb, h * l->hv, l->hv);
            a_mul(c, &vb, b.mix + h * l->row, as, b.outs + h * l->hv, os);
        }
        if (l->gate.w) a_for(c, c->n, gate_job, &g);
    }
    a_mul(c, &l->o, b.outs, os, y, w);
}
