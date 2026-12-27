// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// N-gram memory: engram.h
#include "engram.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

// 64 bit integers of the metadata, exactly: a_int goes through a double
static uint64_t *integers(const arch *a, const char *key, int64_t n) {
    const ameta *k = a_find(a, key);
    uint32_t et; uint64_t len;
    if (!k || k->type != GGUF_ARRAY) bare_fail("missing metadata: %s", (int64_t)key, 0);
    memcpy(&et, k->at, 4); memcpy(&len, k->at + 4, 8);
    if (len < (uint64_t)n) bare_fail("%s has %lld values: too few", (int64_t)key, (int64_t)len);
    uint64_t *v = a_alloc((size_t)n * 8);
    for (int64_t i = 0; i < n; i++) if (et == 10 || et == 11) memcpy(&v[i], k->at + 12 + i * 8, 8); else v[i] = (uint64_t)a_int_at(a, key, i, 0);
    return v;
}

// The table of Qwen4 is published as a file of its own: the last part of a split GGUF.
static const gtensor *find_table(const arch *a, const gfile **f) {
    static const char name[] = "per_layer_token_embd.weight";
    const gtensor *t = find_tensor(*f, name);
    int64_t parts = a_int(a, "split.count", 1);
    size_t len = strlen(a->f->path);
    for (int64_t i = 1; !t && i <= parts && len > 20 && len < 4000; i++) {      // ...-00001-of-00002.gguf
        char path[4096], end[32];
        snprintf(end, sizeof end, "-%05lld-of-%05lld.gguf", i, parts);
        snprintf(path, sizeof path, "%.*s%s", (int)(len - 20), a->f->path, end);
        if (!strcmp(path, a->f->path)) continue;
        if (access(path, R_OK)) bare_fail("the n-gram table is in another part of this model: %s is missing", (int64_t)path, 0);
        gfile *g = malloc(sizeof *g);
        if (!g) bare_fail("out of memory", 0, 0);
        gfile_open(g, strdup(path));
        if ((t = find_tensor(g, name))) *f = g; else { gfile_close(g); free(g); }
    }
    if (!t) bare_fail("missing tensor %s", (int64_t)name, 0);
    return t;
}

int a_engram_init(arch *a, engram *g, int32_t kind) {
    if (!a_find(a, "ple.layers")) return 0;
    *g = (engram){.kind = kind, .grams = a_int(a, "ple.ngram_size", 0), .per_gram = a_int(a, "ple.heads_per_ngram", 0),
                  .dim = a_int(a, "embedding_length_per_layer_input", 0), .scale = 1.0f};
    while (g->modules < 16 && (g->layer[g->modules] = a_int_at(a, "ple.layers", g->modules, -1)) >= 0) g->modules++;
    if (!g->modules) return 0;
    if (g->grams < 2 || g->grams > 8 || g->per_gram < 1 || g->per_gram > 64 || g->dim < 1 || a_int_at(a, "ple.layers", 16, -1) >= 0)
        bare_fail("n-gram memory of %lld tokens and %lld hashes is not supported", g->grams, g->per_gram);
    g->heads = (g->grams - 1) * g->per_gram;
    int64_t all = g->modules * g->heads, rows = 0;
    g->mult = integers(a, "ple.layer_multipliers", g->modules * g->grams);
    g->first = integers(a, "ple.head_offsets", all);
    g->prime = integers(a, "ple.head_vocab_sizes", all);
    const gfile *f = a->f;
    const gtensor *t = find_table(a, &f);
    rows = (int64_t)(t->dims[1] * t->dims[2] * t->dims[3]);
    if ((int64_t)t->dims[0] != g->dim || gfile_bytes(f, t) < 0) bare_fail("the n-gram table does not fit the metadata: %lld columns, not %lld", (int64_t)t->dims[0], g->dim);
    for (int64_t i = 0; i < all; i++)
        if (!g->prime[i] || g->prime[i] > (uint64_t)rows || g->first[i] > (uint64_t)rows - g->prime[i]) bare_fail("the n-gram table has %lld rows: too few", rows, 0);
    g->table = (mat){.w = f->data + t->off, .type = t->type, .cols = g->dim, .rows = rows, .rb = bare_type_row_bytes(t->type, g->dim)};
    if (g->table.rb < 0) bare_fail("unsupported tensor type %lld", t->type, 0);
    if (a_tensor(a, 0, "per_layer_token_embd.scale")) g->scale = *a_vec(a, 0, "per_layer_token_embd.scale", 1, 1);
    if (kind == ENGRAM_EOS) g->stop = a_int(a, "ple.eos_token_id", 0);
    else {
        const ameta *k = a_find(a, "engram.token_map");
        uint64_t n = 0;
        if (k && k->type == GGUF_ARRAY) memcpy(&n, k->at + 4, 8);
        g->n_map = (int64_t)n;
        uint64_t *v = integers(a, "engram.token_map", g->n_map);
        g->map = a_alloc((size_t)n * 4);
        for (int64_t i = 0; i < g->n_map; i++) g->map[i] = (int32_t)v[i];
        int64_t pad = a_int(a, "engram.pad_token_id", 0);
        if (pad < 0 || pad >= g->n_map) bare_fail("the pad token %lld of the n-gram memory is outside of its map", pad, 0);
        g->stop = g->map[pad];
    }
    g->text = a_alloc((size_t)a->n_ctx * 4);
    g->row = a_alloc((size_t)(a->batch * all) * 8);
    g->rows = a_batch(a, g->heads * g->dim);
    a_widen(a, g->heads * g->dim);
    return 1;
}
int64_t a_engram_module(const engram *g, int64_t il) {
    for (int64_t i = 0; i < g->modules; i++) if (g->layer[i] == il) return i;
    return -1;
}

static void text_job(actx *c, int64_t j, void *p) { (void)j; memcpy(((engram *)p)->text + c->pos, c->e->tokens, (size_t)c->n * 4); }
static void hash_job(actx *c, int64_t t, void *p) {
    engram *g = p;
    uint64_t id[8];
    int64_t at = c->pos + t, all = g->modules * g->heads, *row = g->row + t * all;
    int cut = 0;
    for (int64_t s = 0; s < g->grams; s++) {
        int64_t v = at >= s ? g->text[at - s] : -1;
        if (g->map) v = v >= 0 && v < g->n_map ? g->map[v] : -1;
        int gone = v < 0 || (g->kind == ENGRAM_EOS && s && v == g->stop);
        if (g->kind != ENGRAM_PAD) gone = cut |= gone;
        id[s] = (uint64_t)(gone ? g->stop : v);
    }
    for (int64_t m = 0; m < g->modules; m++) {
        const uint64_t *mult = g->mult + m * g->grams, *prime = g->prime + m * g->heads, *first = g->first + m * g->heads;
        uint64_t h = id[0] * mult[0];
        for (int64_t s = 1; s < g->grams; s++) {
            h ^= id[s] * mult[s];
            for (int64_t i = (s - 1) * g->per_gram; i < s * g->per_gram; i++) row[m * g->heads + i] = (int64_t)(h % prime[i] + first[i]);
        }
    }
    uintptr_t page = (uintptr_t)getpagesize() - 1;
    for (int64_t i = 0; i < all; i++) {
        uintptr_t w = (uintptr_t)(g->table.w + row[i] * g->table.rb);
        madvise((void *)(w & ~page), (w & page) + (size_t)g->table.rb, MADV_WILLNEED);
    }
}
void a_engram_open(actx *c, engram *g) {
    a_for(c, 1, text_job, g);
    a_for(c, c->n, hash_job, g);
}

static float inv_rms(const float *x, int64_t n, float eps) { return 1.0f / sqrtf(k_dotf(x, x, (size_t)n) / (float)n + eps); }
#define ROW_EPS 1.1920929e-07f                      // the norms of the reference have no eps of their own: that of a float
typedef struct { engram *g; int64_t module; const float *norm; const engramix *m; hcs *h; } earg;
static void row_job(actx *c, int64_t j, void *p) {  // one row each: a page that is not here yet stops only one thread
    const earg *a = p;
    const engram *g = a->g;
    int64_t t = j / g->heads, i = j % g->heads, at = c->pos - c->e->pos + t;    // of the pass; t: of this part
    float *d = g->rows + t * A_STRIDE(g->heads * g->dim) + i * g->dim, s = g->scale;
    bare_dequant_row(g->table.type, g->table.w + g->row[(at * g->modules + a->module) * g->heads + i] * g->table.rb, g->dim, d);
    if (a->norm) { s = inv_rms(d, g->dim, ROW_EPS); k_mulv(d, a->norm + i * g->dim, (size_t)g->dim); }
    if (s != 1.0f) for (int64_t k = 0; k < g->dim; k++) d[k] *= s;
}
void a_engram_rows(actx *c, engram *g, int64_t module, const float *norm) { a_for(c, c->n * g->heads, row_job, &(earg){.g = g, .module = module, .norm = norm}); }

float engram_gate(float dot) { return 1.0f / (1.0f + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot))); }

void a_engram_mix_load(arch *a, const engram *g, engramix *m, const hcs *h, int64_t il) {
    int64_t w = a->n_embd, rows = w * (h->hc + 1);
    *m = (engramix){.kv = a_mat(a, il, "blk.%lld.engram_kv.weight", g->heads * g->dim, rows, 1), .kv_b = a_vec(a, il, "blk.%lld.engram_kv_b.weight", rows, 0),
                    .gate = a_vec(a, il, "blk.%lld.engram_gate.weight", h->xs, 1), .eps = a->eps, .buf = a_batch(a, rows)};
    if ((m->row_norm = a_vec(a, il, "blk.%lld.engram_lookup_norm.weight", g->heads * g->dim, 0))) {
        m->gamma = a_vec(a, il, "blk.%lld.engram_pre_gamma.weight", w, 1);
        m->add = a_vec(a, il, "blk.%lld.engram_hc_scale.weight", h->xs, 1);
        m->eps = ROW_EPS;
    }
}
static void mix_job(actx *c, int64_t j, void *p) {
    const earg *a = p;
    const engramix *m = a->m;
    int64_t w = c->a->n_embd, hc = a->h->hc, t = j / hc, s = j % hc;
    float *x = a->h->x + t * a->h->xs + s * w, *k = m->buf + t * A_STRIDE(w * (hc + 1)) + s * w, dot = 0, one = 1.0f, v2 = 0;
    const float *v = k + (hc - s) * w, *vb = m->kv_b ? m->kv_b + hc * w : NULL, *g = m->gate + s * w;
    if (m->kv_b) k_add(k, m->kv_b + s * w, (size_t)w);
    for (int64_t i = 0; i < w; i++) dot += x[i] * k[i] * g[i];
    float open = engram_gate(dot * inv_rms(x, w, m->eps) * inv_rms(k, w, m->eps) / sqrtf((float)w));
    if (!m->gamma) { k_axpy(x, v, (size_t)w, open); return; }
    if (vb) for (int64_t i = 0; i < w; i++) { float u = v[i] + vb[i]; v2 += u * u; } else v2 = k_dotf(v, v, (size_t)w);
    one = 1.0f / sqrtf(v2 / (float)w + m->eps);
    const float *add = m->add + s * w, *gamma = m->gamma;
    for (int64_t i = 0; i < w; i++) x[i] += (v[i] + (vb ? vb[i] : 0)) * one * gamma[i] * (open + add[i]);
}
static void sum_job(actx *c, int64_t t, void *p) { (void)c; hcs *h = p; h->ss[t] = k_dotf(h->x + t * h->xs, h->x + t * h->xs, (size_t)h->xs); }
void a_engram_mix(actx *c, engram *g, int64_t module, const engramix *m, hcs *h) {
    int64_t s = A_STRIDE(g->heads * g->dim);
    a_engram_rows(c, g, module, m->row_norm);
    a_mul(c, &m->kv, g->rows, s, m->buf, A_STRIDE(c->a->n_embd * (h->hc + 1)));
    a_for(c, c->n * h->hc, mix_job, &(earg){.g = g, .m = m, .h = h});
    a_for(c, c->n, sum_job, h);
}
