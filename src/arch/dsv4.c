// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// DeepSeek V4 and V4.1. All heads of queries share one head of keys, which are the values too, and which the result turns back.
// A layer reads the last window tokens as they are, and everything before in compressed rows: 4 or 128 tokens (V4.1: 2 or 1)
// pooled to one row by a softmax over the tokens, for each column of its own. Of the many rows of the fine kinds an indexer picks
// the best for each token. In V4.1 a few layers compress and pick for the layers after them. Around that: hyper-connections (hc.c),
// experts (moe.c) and, in V4.1, an n-gram memory (engram.c).
#include "engram.h"
#include "indexer.h"
#include "moe.h"
#include "vexp.h"
#include <math.h>
#include <stdio.h>

typedef struct {                            // tokens to rows
    mat v, gate; const float *ape, *norm;   // values and scores of a token; scores by place in the row [ratio][cols]
    int64_t dim, cols, keep;                // cols = 2 dim: the second half belongs to the row of the token, the first to the row after it
    float *kv, *ks;                         // [keep][cols] of the last tokens before this pass: position p at p % keep
    float *nv, *ns; int64_t s;              // [MAX_BATCH][s] of this pass, shared by the layers
} pooled;
typedef struct {
    int64_t ratio, raw, comp;               // tokens in a row, 0: only the window; first rows of the window and of the compressed part
    int64_t source;                         // the layer that writes the compressed rows
    int32_t indexed, picks;                 // reads only chosen rows; chooses them, else the choice of the layer before holds
    mat qa, qb, kv, oa, ob; const float *qa_norm, *kv_norm, *sink, *rope;
    pooled c, i;                            // attention; keys of the indexer (V4)
    mat ik; const float *ik_norm;           // the same from the compressed row (V4.1)
    indexer x; mat iqb, proj;
    hcgate at, ff; const float *attn_norm, *ffn_norm; amoe ex;
    int64_t module; engramix mem;
} layer;
typedef struct {
    layer *l;
    int64_t H, hd, rot, groups, rank, window, ring, lora, idim, iheads, v41;
    int64_t cand, cand_n, cand_size;        // V4.1: the rows that layer cand picks from are cut in blocks; the best blocks bound the layers after it
    uint8_t *cand_in; int64_t cand_s, cand_room;    // [MAX_BATCH][cand_s]; floats of scratch in front of the room for it
    __fp16 *rows;                           // [all rows][hd]: window rings and compressed rows of all layers
    float *h, *y, *qr, *q, *k, *out, *oas, *iq, *iw;
    picks p;
    hcs s; hcgate head; engram e; int memory;
} dsv4;

// ---------------------------------------------------------------- loading

static int is(const arch *a, const char *name) { return !strcmp(a->name, name); }

static pooled pool_load(arch *a, int64_t il, const char *part, int64_t dim, int64_t ratio, int64_t v41) {
    char b[4][96];
    static const char *const ends[4] = {"kv", "gate", "ape", "norm"};
    for (int i = 0; i < 4; i++) snprintf(b[i], sizeof b[i], "%s_compressor_%s.weight", part, ends[i]);
    int64_t wide = !v41 && ratio == 4 ? 2 : 1;
    pooled p = {.dim = dim, .cols = wide * dim, .keep = wide * ratio};
    p.v = a_mat(a, il, b[0], a->n_embd, p.cols, 1);
    if (ratio > 1) p.gate = a_mat(a, il, b[1], a->n_embd, p.cols, 1);
    if (!v41) p.ape = a_vec(a, il, b[2], p.cols * ratio, 1);
    p.norm = a_vec(a, il, b[3], dim, 1);
    p.kv = a_alloc((size_t)(p.keep * p.cols) * 4); p.ks = a_alloc((size_t)(p.keep * p.cols) * 4);
    p.s = A_STRIDE(p.cols);
    return p;
}
static int listed(const arch *a, const char *key, int64_t il) {
    for (int64_t i = 0, v; i < a->n_layer && (v = a_int_at(a, key, i, -1)) >= 0; i++) if (v == il) return 1;
    return 0;
}
static void mark_blocks(const actx *c, int64_t t, float *score, int64_t rows, void *arg), within_blocks(const actx *c, int64_t t, float *score, int64_t rows, void *arg);

static void load_experts(arch *a, layer *l, int64_t i, int64_t v41) {
    amoe *m = &l->ex;
    a_moe_load(a, m, i);
    if (m->gating != MOE_SQRT_SOFTPLUS || !m->sh_up.w) bare_fail("%s: experts with gating function %lld", (int64_t)a->name, m->gating);
    m->clamp = a_float_at(a, "swiglu_clamp_exp", i, 0); m->sh_clamp = a_float_at(a, "swiglu_clamp_shexp", i, m->clamp);
    m->clamp_first = 1;
    if (v41) { m->norm_eps = 1e-20f; if (m->used == 1) m->norm = 0; }
    a_tensor(a, i, "blk.%lld.exp_probs_b_vl.bias");         // for pictures
    if (i >= a_int(a, "hash_layer_count", 0)) return;
    const gtensor *t = a_tensor(a, i, "blk.%lld.ffn_gate_tid2eid.weight");
    if (!t || t->type != 26 || (int64_t)t->dims[0] != m->used || (int64_t)t->dims[1] < a->n_vocab || (uint64_t)(a->f->end - a->f->data) < t->off + (uint64_t)(m->used * a->n_vocab) * 4)
        bare_fail("layer %lld has no table of the experts of each token", i, 0);
    m->fixed = (const int32_t *)(const void *)(a->f->data + t->off);
    for (int64_t j = 0; j < m->used * a->n_vocab; j++) if (m->fixed[j] < 0 || m->fixed[j] >= m->n_exp) bare_fail("a token of layer %lld goes to expert %lld", i, m->fixed[j]);
    m->probs_b = NULL;
}

static void load(arch *a) {
    dsv4 *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, n = a->n_layer, H = d->H = a->n_head, hd = d->hd = a->head, v41 = d->v41 = is(a, "deepseek41"), all = 0;
    d->l = a_alloc((size_t)n * sizeof *d->l);
    d->rot = a->rot; d->lora = a_int(a, "attention.q_lora_rank", 0);
    d->groups = a_int(a, "attention.output_group_count", 0); d->rank = a_int(a, "attention.output_lora_rank", 0);
    d->window = a_int(a, "attention.sliding_window", 0);
    d->iheads = a_int(a, "attention.indexer.head_count", 0); d->idim = a_int(a, "attention.indexer.key_length", 0);
    int64_t top = a_int(a, "attention.indexer.top_k", 0);
    if (d->groups < 1 || H % d->groups || (hd & 31) || hd < 32 || (d->rot & 15) || d->rot > hd || d->rot > d->idim || a->n_kv != 1 || d->window < 1 || top < 1 || (d->idim & 15))
        bare_fail("%s with %lld heads", (int64_t)a->name, H);
    d->ring = d->window + MAX_BATCH < a->n_ctx ? d->window + MAX_BATCH : a->n_ctx;
    rope_scale s = a_rope_scale(a);
    s.log_mult = 1.0f; s.attn_factor = 1.0f;                // the cosines keep their size
    const float *near = a_rope(a, d->rot, a_float(a, "rope.freq_base", 10000.0f), NULL, NULL);
    const float *far = a_rope(a, d->rot, a_float(a, "attention.compress_rope_freq_base", 10000.0f), NULL, &s);

    a_hc_init(a, &d->s, a_int(a, "hyper_connection.count", 0), 24);
    if (d->s.hc != 4) bare_fail("%s with %lld residual streams", (int64_t)a->name, d->s.hc);
    d->s.read_eps = d->s.soft_eps = d->s.sum_eps = a_float(a, "hyper_connection.epsilon", 0); d->s.magnitude = 2.0f;
    d->s.steps = a_int(a, "hyper_connection.sinkhorn_iterations", 1); d->s.dst_first = 1;
    if (v41) d->s.late = a_alloc((size_t)(MAX_BATCH * d->s.hc) * 4); else d->head = a_hc_gate(a, &d->s, 0, "output_hc", d->s.hc);
    d->memory = v41 && a_engram_init(a, &d->e, ENGRAM_BLOCK);
    d->cand = v41 ? a_int(a, "attention.indexer.candidate_source_layer", -1) : -1;
    d->cand_n = a_int(a, "attention.indexer.candidate_top_k_blocks", 0); d->cand_size = a_int(a, "attention.indexer.candidate_block_size", 0);

    float *nv = a_batch(a, 2 * hd), *ns = a_batch(a, 2 * hd), *iv = v41 ? NULL : a_batch(a, 2 * d->idim), *is_ = v41 ? NULL : a_batch(a, 2 * d->idim);
    int64_t source = -1, chooser = -1;
    for (int64_t i = 0; i < n; i++) {
        layer *l = &d->l[i];
        l->ratio = a_int_at(a, "attention.compress_ratios", i, -1);
        if (l->ratio < 0 || (l->ratio && (v41 ? l->ratio > 2 : l->ratio != 4 && l->ratio != 128))) bare_fail("layer %lld compresses %lld tokens to one", i, l->ratio);
        l->attn_norm = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1); l->ffn_norm = a_vec(a, i, "blk.%lld.ffn_norm.weight", w, 1);
        l->qa = a_mat(a, i, "blk.%lld.attn_q_a.weight", w, d->lora, 1); l->qa_norm = a_vec(a, i, "blk.%lld.attn_q_a_norm.weight", d->lora, 1);
        l->qb = a_mat(a, i, "blk.%lld.attn_q_b.weight", d->lora, H * hd, 1);
        l->kv = a_mat(a, i, "blk.%lld.attn_kv.weight", w, hd, 1); l->kv_norm = a_vec(a, i, "blk.%lld.attn_kv_a_norm.weight", hd, 1);
        l->oa = a_mat(a, i, "blk.%lld.attn_output_a.weight", H * hd / d->groups, d->rank * d->groups, 1);
        l->ob = a_mat(a, i, "blk.%lld.attn_output_b.weight", d->rank * d->groups, w, 1);
        l->sink = a_vec(a, i, "blk.%lld.attn_sinks.weight", H, 1);
        l->rope = l->ratio ? far : near;
        l->raw = all; all += d->ring;
        l->source = i;
        if (l->ratio) {
            int64_t rows = a->n_ctx / l->ratio + 1;
            if (!v41 || listed(a, "attention.kv_source_layers", i)) source = i;
            if (!v41 || listed(a, "attention.indexer.source_layers", i)) chooser = i;
            if (chooser < source || source < 0 || d->l[source].ratio != l->ratio || d->l[chooser].ratio != l->ratio) bare_fail("layer %lld has no source for its compressed rows", i, 0);
            l->source = source;
            if (source == i) {
                l->c = pool_load(a, i, "blk.%lld.attn", hd, l->ratio, v41);
                l->c.nv = nv; l->c.ns = ns; l->comp = all; all += rows;
            } else l->comp = d->l[source].comp;
            l->indexed = v41 || l->ratio == 4; l->picks = l->indexed && chooser == i;
            if (l->picks) {
                l->x = (indexer){.heads = d->iheads, .dim = d->idim, .pool = l->ratio, .top = top, .no_tail = 1,
                                 .key = source == i ? a_alloc((size_t)(rows * d->idim) * 2) : d->l[source].x.key};
                l->iqb = a_mat(a, i, "blk.%lld.indexer.attn_q_b.weight", d->lora, d->iheads * d->idim, 1);
                l->proj = a_mat(a, i, "blk.%lld.indexer.proj.weight", w, d->iheads, 1);
                if (!v41) { l->i = pool_load(a, i, "blk.%lld.indexer", d->idim, l->ratio, 0); l->i.nv = iv; l->i.ns = is_; }
                a_picks(a, &l->x, &d->p);
            }
            if (v41 && source == i) {
                l->ik = a_mat(a, i, "blk.%lld.indexer.attn_k.weight", hd, d->idim, 1);
                l->ik_norm = a_vec(a, i, "blk.%lld.indexer.k_norm.weight", d->idim, 1);
            }
            if (d->cand >= 0 && i >= d->cand && l->picks) { l->x.edit = i == d->cand ? mark_blocks : within_blocks; l->x.arg = d; }
        }
        l->at = a_hc_gate(a, &d->s, i, "blk.%lld.hc_attn", 24); l->ff = a_hc_gate(a, &d->s, i, "blk.%lld.hc_ffn", 24);
        load_experts(a, l, i, v41);
        l->module = d->memory ? a_engram_module(&d->e, i) : -1;
        if (l->module >= 0) a_engram_mix_load(a, &d->e, &l->mem, &d->s, i);
    }
    if (d->cand >= 0) {
        // with fewer rows in the chosen blocks than a token reads, the reference reads rows of blocks that were not chosen
        if (d->cand >= n || !d->l[d->cand].picks || d->cand_size < 1) bare_fail("%s: layer %lld cannot choose blocks for the indexers", (int64_t)a->name, d->cand);
        int64_t rows = a->n_ctx / d->l[d->cand].ratio + 1;
        if ((d->cand_n - 1) * d->cand_size < (top < rows ? top : rows)) bare_fail("the indexers choose %lld rows from %lld blocks", top, d->cand_n);
        for (int64_t i = d->cand + 1; i < n; i++) if (d->l[i].picks && d->l[i].ratio != d->l[d->cand].ratio) bare_fail("layer %lld compresses in another way than the one that chooses its blocks", i, 0);
        d->cand_s = rows / d->cand_size + 1; d->cand_in = a_alloc((size_t)(MAX_BATCH * d->cand_s)); d->cand_room = 2 * (rows + 1);
        if (d->cand_room + 2 * d->cand_s > a->scratch) a->scratch = d->cand_room + 2 * d->cand_s;
    }
    if (all > INT32_MAX) bare_fail("a context of %lld tokens is too long", a->n_ctx, 0);
    d->rows = a_alloc((size_t)(all * hd) * 2 + CACHE_SPARE);
    d->h = a_batch(a, w); d->y = a_batch(a, w); d->qr = a_batch(a, d->lora); d->q = a_batch(a, H * hd); d->k = a_batch(a, hd);
    d->out = a_batch(a, H * hd); d->oas = a_batch(a, d->rank * d->groups);
    d->iq = a_batch(a, d->iheads * d->idim); d->iw = a_batch(a, d->iheads);
    int64_t part = H / d->groups * hd, floats = part + 2 * (d->p.rs + 4) + 3 * (part + hd) + 2 * hd + 256;     // of attend_job and pool_job
    if (floats > a->scratch) a->scratch = floats;
    a->stages += n * (64 + 8 * d->groups);
    a->recurrent = 1;                       // the tokens of rows that are not complete are not kept for longer
}
static void reset(arch *a) { (void)a; }     // rows are only read when they were written, and tokens before the first are left out

// ---------------------------------------------------------------- attention

typedef struct { const dsv4 *d; const layer *l; int64_t sparse; } varg;

static void turn_tail(const dsv4 *d, const layer *l, float *x, int64_t dim, int64_t pos) { k_rope_interleaved(x + dim - d->rot, l->rope + pos * d->rot, (size_t)d->rot); }

static void token_job(actx *c, int64_t t, void *p) {        // norms, the window, scores by place
    const varg *g = p;
    const dsv4 *d = g->d;
    const layer *l = g->l;
    int64_t at = c->pos + t;
    float *q = d->qr + t * A_STRIDE(d->lora), *k = d->k + t * A_STRIDE(d->hd);
    k_rmsnorm_eps(q, q, l->qa_norm, (size_t)d->lora, c->a->eps);
    k_rmsnorm_eps(k, k, l->kv_norm, (size_t)d->hd, c->a->eps);
    turn_tail(d, l, k, d->hd, at);
    k_to_f16(d->rows + (l->raw + at % d->ring) * d->hd, k, (size_t)d->hd);
    for (const pooled *o = &l->c; o; o = o == &l->c ? &l->i : NULL)
        if (o->ape) k_add(o->ns + t * o->s, o->ape + at % l->ratio * o->cols, (size_t)o->cols);
}
static void pool_row(const actx *c, const pooled *o, int64_t first, int64_t ratio, float *out) {   // of the tokens first .. first + ratio - 1
    const float *v[256], *s[256];
    int64_t n = 0;
    for (int64_t at = o->cols > o->dim ? first - ratio : first; at < first + ratio; at++) {
        if (at < 0) continue;
        int64_t now = at - c->pos, half = o->cols > o->dim && at >= first ? o->dim : 0;
        v[n] = (now >= 0 ? o->nv + now * o->s : o->kv + at % o->keep * o->cols) + half;
        s[n++] = (now >= 0 ? o->ns + now * o->s : o->ks + at % o->keep * o->cols) + half;
    }
    if (o->gate.w) k_pool(out, v, s, n, o->dim); else memcpy(out, v[0], (size_t)o->dim * 4);
}
static void pool_job(actx *c, int64_t j, void *p) {         // a compressed row that is complete now, and its key for the indexer
    const varg *g = p;
    const dsv4 *d = g->d;
    const layer *l = g->l;
    int64_t row = c->pos / l->ratio + j, first = row * l->ratio;
    float *x = c->scratch, *k = x + d->hd, *tmp = k + d->idim;
    pool_row(c, &l->c, first, l->ratio, x);
    k_rmsnorm_eps(x, x, l->c.norm, (size_t)d->hd, c->a->eps);
    if (l->ik.w) { k_rows(&l->ik, x, k, tmp); k_rmsnorm_eps(k, k, l->ik_norm, (size_t)d->idim, c->a->eps); }
    if (l->i.v.w) { pool_row(c, &l->i, first, l->ratio, k); k_rmsnorm_eps(k, k, l->i.norm, (size_t)d->idim, c->a->eps); }
    turn_tail(d, l, x, d->hd, first);
    k_to_f16(d->rows + (l->comp + row) * d->hd, x, (size_t)d->hd);
    if (!l->x.key) return;
    turn_tail(d, l, k, d->idim, first);
    if (!d->v41) k_hadamard(k, d->idim);
    k_to_f16(l->x.key + row * d->idim, k, (size_t)d->idim);
}
static void keep_job(actx *c, int64_t j, void *p) {         // the last tokens stay for the next pass
    const layer *l = ((const varg *)p)->l;
    const pooled *o = j & 1 ? &l->i : &l->c;
    int64_t t = c->n - 1 - j / 2, to = (c->pos + t) % (o->keep ? o->keep : 1) * o->cols;
    if (t < 0 || j / 2 >= o->keep || !o->gate.w) return;
    memcpy(o->kv + to, o->nv + t * o->s, (size_t)o->cols * 4); memcpy(o->ks + to, o->ns + t * o->s, (size_t)o->cols * 4);
}
static void index_query_job(actx *c, int64_t t, void *p) {
    const varg *g = p;
    const dsv4 *d = g->d;
    float *q = d->iq + t * A_STRIDE(d->iheads * d->idim);
    for (int64_t h = 0; h < d->iheads; h++, q += d->idim) { turn_tail(d, g->l, q, d->idim, c->pos + t); if (!d->v41) k_hadamard(q, d->idim); }
}
// Two levels: the layer cand marks the blocks that hold the best rows, and always the newest one; the layers after it stay within them
static void mark_blocks(const actx *c, int64_t t, float *score, int64_t rows, void *arg) {
    const dsv4 *d = arg;
    int64_t size = d->cand_size, n = (rows + size - 1) / size, left = d->cand_n;
    float *best = c->scratch + d->cand_room, least = -INFINITY;
    for (int64_t b = 0; b < n; b++) {
        best[b] = PICK_NEVER;
        for (int64_t i = b * size; i < (b + 1) * size && i < rows; i++) best[b] = fmaxf(best[b], score[i]);
    }
    best[n - 1] = -PICK_NEVER;
    if (n > left) least = k_kth(best, n, left, best + n);
    for (int64_t b = 0; b < n; b++) left -= best[b] > least;
    for (int64_t b = 0; b < n; b++) d->cand_in[t * d->cand_s + b] = best[b] > least || (best[b] == least && left-- > 0);
}
static void within_blocks(const actx *c, int64_t t, float *score, int64_t rows, void *arg) {
    const dsv4 *d = arg;
    (void)c;
    for (int64_t i = 0; i < rows; i++) if (!d->cand_in[t * d->cand_s + i / d->cand_size]) score[i] = PICK_NEVER;
}

static void attend_job(actx *c, int64_t j, void *p) {       // a group of heads of a token, from the query to the result, with few tokens
    const varg *g = p;                                      // also through the matrix of the group: no barrier in between
    const dsv4 *d = g->d;
    const layer *l = g->l;
    int64_t t = j / d->groups, k = j % d->groups, n = d->H / d->groups, hd = d->hd, at = c->pos + t, runs = 0;
    float *q = d->q + t * A_STRIDE(d->H * hd) + k * n * hd, *out = d->out + t * A_STRIDE(d->H * hd) + k * n * hd, back[d->rot];
    __fp16 *qh = (__fp16 *)(void *)c->scratch;
    arun *r = (arun *)(void *)(c->scratch + n * hd);
    for (int64_t h = 0; h < n; h++) {
        float *x = q + h * hd;
        if (!d->v41) k_scale(x, (size_t)hd, 1.0f / sqrtf(k_dotf(x, x, (size_t)hd) / (float)hd + c->a->eps));
        turn_tail(d, l, x, hd, at);
    }
    k_to_f16(qh, q, (size_t)(n * hd));
    int64_t len = at + 1 < d->window ? at + 1 : d->window, from = (at + 1 - len) % d->ring, one = len < d->ring - from ? len : d->ring - from;
    r[runs++] = (arun){(int32_t)(l->raw + from), (int32_t)one};
    if (one < len) r[runs++] = (arun){(int32_t)l->raw, (int32_t)(len - one)};
    if (g->sparse) for (int64_t i = 0; i < d->p.runs[t]; i++) {
        arun x = d->p.run[t * d->p.rs + i];
        r[runs++] = (arun){(int32_t)(l->comp + x.at / l->ratio), (int32_t)(x.n / l->ratio)};
    } else if (l->ratio && (at + 1) / l->ratio) r[runs++] = (arun){(int32_t)l->comp, (int32_t)((at + 1) / l->ratio)};
    k_attend_runs(qh, d->rows, d->rows, out, n, hd, hd, r, runs, 1.0f / sqrtf((float)hd), 0, l->sink + k * n, NULL, 0, 0);
    const float *turn = l->rope + at * d->rot;
    for (int64_t i = 0; i < d->rot / 2; i++) { back[i] = turn[i]; back[i + d->rot / 2] = -turn[i + d->rot / 2]; }
    for (int64_t h = 0; h < n; h++) k_rope_interleaved(out + (h + 1) * hd - d->rot, back, (size_t)d->rot);
    if (c->n >= 8) return;
    mat oa = a_slice(&l->oa, k * d->rank, d->rank);
    k_rows(&oa, out, d->oas + t * A_STRIDE(d->rank * d->groups) + k * d->rank, c->scratch);
}

static void attention(actx *c, const dsv4 *d, const layer *l) {     // d->h to d->y
    int64_t w = c->a->n_embd, qs = A_STRIDE(d->H * d->hd), os = A_STRIDE(d->rank * d->groups), part = d->H / d->groups * d->hd, end = c->pos + c->n;
    varg g = {d, l, l->indexed && end / l->ratio > d->l[l->source].x.top};
    int choose = g.sparse && l->picks;
    a_prep(c, d->h, w, w);
    a_mulp(c, &l->qa, d->qr, A_STRIDE(d->lora));
    a_mulp(c, &l->kv, d->k, A_STRIDE(d->hd));
    for (const pooled *o = &l->c; o; o = o == &l->c ? &l->i : NULL) {
        if (o->v.w) a_mulp(c, &o->v, o->nv, o->s);
        if (o->gate.w) a_mulp(c, &o->gate, o->ns, o->s);
    }
    if (choose) a_mulp(c, &l->proj, d->iw, A_STRIDE(d->iheads));
    a_barrier(c);
    a_prep_after(c, token_job, &g, d->qr, A_STRIDE(d->lora), d->lora);
    a_mulp(c, &l->qb, d->q, qs);
    if (choose) a_mulp(c, &l->iqb, d->iq, A_STRIDE(d->iheads * d->idim));
    if (l->c.v.w) a_for_nowait(c, end / l->ratio - c->pos / l->ratio, pool_job, &g);
    a_barrier(c);
    if (choose) {
        a_for(c, c->n, index_query_job, &g);
        a_pick(c, &l->x, (picks *)&d->p, d->iq, A_STRIDE(d->iheads * d->idim), d->iw, A_STRIDE(d->iheads), 1.0f / sqrtf((float)(d->iheads * d->idim)));
    }
    if (l->c.gate.w) a_for_nowait(c, 2 * (c->n < l->c.keep ? c->n : l->c.keep), keep_job, &g);
    a_for(c, c->n * d->groups, attend_job, &g);
    if (c->n >= 8) for (int64_t k = 0; k < d->groups; k++) {
        mat oa = a_slice(&l->oa, k * d->rank, d->rank);
        a_mul(c, &oa, d->out + k * part, qs, d->oas + k * d->rank, os);
    }
    a_mul(c, &l->ob, d->oas, os, d->y, w);
}

static void pass(actx *c) {
    arch *a = c->a;
    dsv4 *d = a->priv;
    a_hc_open(c, &d->s);
    if (d->memory) a_engram_open(c, &d->e);
    for (int64_t i = 0; i < a->n_layer; i++) {
        const layer *l = &d->l[i];
        if (l->module >= 0) a_engram_mix(c, &d->e, l->module, &l->mem, &d->s);
        a_hc_pre(c, &d->s, &l->at, l->attn_norm, d->h);
        attention(c, d, l);
        a_hc_post(c, &d->s, &l->at, d->y);
        a_hc_pre(c, &d->s, &l->ff, l->ffn_norm, d->h);
        a_moe(c, &l->ex, d->h, d->y);
        a_hc_post(c, &d->s, &l->ff, d->y);
    }
    a_hc_head(c, &d->s, d->v41 ? NULL : &d->head);
    a_output(c);
}
const archdef arch_dsv4 = {" deepseek4 deepseek41 ", load, pass, reset};
