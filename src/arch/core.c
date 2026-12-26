// Loader, stages and pass that the architectures of this folder share. See arch.h.
#include "arch.h"
#include "stream.h"
#include <arm_neon.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// bridge.S
int64_t *arch_matmul(engine *e, int64_t *stage, float *scratch, int64_t n, const uint8_t *w, int64_t cols, int64_t rows,
                     float *dst, int64_t stride, int64_t type);
void     arch_quant(engine *e, int64_t *stage, float *scratch, int64_t n, const float *src, int64_t blocks, int64_t token);
int64_t *arch_columns(engine *e, int64_t *stage, float *scratch, int64_t n, int64_t cols);
int64_t *arch_barrier(engine *e, int64_t *stage, float *scratch, int64_t n);
void     arch_ahead(engine *e, int64_t *stage, float *scratch, int64_t n, const uint8_t *w);
void     arch_last(engine *e, int64_t *stage, float *scratch, int64_t want);
void     arch_logits(engine *e, int64_t *stage, float *scratch, int64_t n, int64_t want);

static const archdef *const defs[] = { &arch_dense, &arch_moe, &arch_hybrid, &arch_rwkv, &arch_zaya, &arch_raon, &arch_mla, &arch_hyper, &arch_decide };

const archdef *arch_find(const char *name, int moe) {
    char key[80];
    for (; moe >= 0; moe--) {
        snprintf(key, sizeof key, moe ? " %s+moe " : " %s ", name);
        for (size_t i = 0; i < sizeof defs / sizeof *defs; i++) if (strstr(defs[i]->names, key)) return defs[i];
    }
    return NULL;
}

// ---------------------------------------------------------------- metadata

static const uint8_t *skip_value(const uint8_t *p, uint32_t t) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    uint64_t n;
    if (t == GGUF_STRING) { memcpy(&n, p, 8); return p + 8 + n; }
    if (t != GGUF_ARRAY) return p + size[t];        // the types were checked by model_load, which read them before
    uint32_t et; memcpy(&et, p, 4); memcpy(&n, p + 4, 8); p += 12;
    if (et != GGUF_STRING && et != GGUF_ARRAY) return p + n * size[et];
    while (n--) p = skip_value(p, et);
    return p;
}

void a_meta(arch *a) {
    const gfile *f = a->f;
    const uint8_t *p = f->base + 24;
    a->meta = malloc((size_t)f->n_kv * sizeof *a->meta);
    if (!a->meta) bare_fail("out of memory", 0, 0);
    for (uint64_t i = 0; i < f->n_kv; i++) {
        ameta *k = &a->meta[a->n_meta++];
        memcpy(&k->len, p, 8); k->key = (const char *)p + 8; p += 8 + k->len;
        memcpy(&k->type, p, 4); k->at = p + 4;
        p = skip_value(k->at, k->type);
    }
}

const ameta *a_find(const arch *a, const char *key) {
    size_t al = strlen(a->name), kl = strlen(key);
    for (int64_t i = 0; i < a->n_meta; i++) {
        const ameta *k = &a->meta[i];
        if (k->len == al + 1 + kl && !memcmp(k->key, a->name, al) && k->key[al] == '.' && !memcmp(k->key + al + 1, key, kl)) return k;
        if (k->len == kl && !memcmp(k->key, key, kl)) return k;
    }
    return NULL;
}

const archdef *arch_choose(const char *name, int moe, const gfile *f, int64_t n_ctx) {
    static const char *const ignored[] = {"blk.0.ffn_up.bias", "blk.0.ffn_down.bias", "blk.0.ffn_gate.bias", "output.bias"};
    const archdef *d = arch_find(name, moe), *rest;
    char key[80];
    snprintf(key, sizeof key, "%s+rest", name);
    if (!strcmp(name, "glm4") && !model_cpu) {                     // the fast path has it on the GPU, but is less exact on the CPU
        arch g = {.f = f, .name = name};
        a_meta(&g);
        if (!a_find(&g, "rope.dimension_sections")) d = NULL;
        free(g.meta);
    }
    if (d || !(rest = arch_find(key, 0))) return d;
    for (int i = 0; i < 4; i++) if (find_tensor(f, ignored[i])) return rest;
    arch a = {.f = f, .name = name};
    a_meta(&a);
    // Queries that grow with the position, but only beyond the context the model was first trained with
    if (a_float(&a, "attention.temperature_scale", 0) != 0 && n_ctx > a_int(&a, "rope.scaling.original_context_length", 0)) d = rest;
    int64_t heads = a_int(&a, "attention.head_count", 1), head = a_int(&a, "attention.key_length", a_int(&a, "embedding_length", 0) / (heads > 0 ? heads : 1));
    if (head & 31 || a_int(&a, "attention.value_length", head) != head || a_int(&a, "feed_forward_length", 0) & 31) d = rest;
    float log_mult = a_float(&a, "rope.scaling.yarn_log_multiplier", 0);
    if (log_mult != 0 && log_mult != 1.0f) d = rest;            // bare_build_rope reads it another way than llama.cpp
    if (!strcmp(name, "qwen35")) {                                 // the fast path takes every layer without ssm_a for one of these
        int64_t every = a_int(&a, "full_attention_interval", 4), n = a_int(&a, "block_count", 0) - a_int(&a, "nextn_predict_layers", 0);
        static const char *const other[] = {"blk.%lld.attn_q.bias", "blk.%lld.attn_qkv_gate.weight", "blk.%lld.ssm_beta_alpha.weight"};
        for (int64_t i = 0; i < n; i++) {
            if ((i + 1) % every && !a_int_at(&a, "attention.recurrent_layers", i, 1)) d = rest;
            for (int k = 0; k < 3; k++) { snprintf(key, sizeof key, other[k], i); if (find_tensor(f, key)) d = rest; }
        }
        if (a_int(&a, "ssm.conv_kernel", 4) != 4) d = rest;
    }
    free(a.meta);
    return d;
}

static double number(const uint8_t *p, uint32_t t) {
    switch (t) {
    case 0: case 7: return *p;
    case 1: return *(const int8_t *)p;
    case 2: { uint16_t v; memcpy(&v, p, 2); return v; }
    case 3: { int16_t v; memcpy(&v, p, 2); return v; }
    case 4: { uint32_t v; memcpy(&v, p, 4); return v; }
    case 5: { int32_t v; memcpy(&v, p, 4); return v; }
    case 6: { float v; memcpy(&v, p, 4); return v; }
    case 10: { uint64_t v; memcpy(&v, p, 8); return (double)v; }
    case 11: { int64_t v; memcpy(&v, p, 8); return (double)v; }
    case 12: { double v; memcpy(&v, p, 8); return v; }
    }
    bare_fail("expected a number in the metadata, got type %lld", t, 0);
}

static double value_at(const arch *a, const char *key, int64_t i, double otherwise) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    const ameta *k = a_find(a, key);
    if (!k) return otherwise;
    if (k->type != GGUF_ARRAY) return number(k->at, k->type);
    uint32_t et; uint64_t n;
    memcpy(&et, k->at, 4); memcpy(&n, k->at + 4, 8);
    if (i < 0 || (uint64_t)i >= n || et > 12) return otherwise;
    return number(k->at + 12 + (uint64_t)i * size[et], et);
}
int64_t a_int_at(const arch *a, const char *key, int64_t i, int64_t otherwise) { return (int64_t)value_at(a, key, i, (double)otherwise); }
float a_float_at(const arch *a, const char *key, int64_t i, float otherwise) { return (float)value_at(a, key, i, otherwise); }
int64_t a_int(const arch *a, const char *key, int64_t otherwise) { return a_int_at(a, key, 0, otherwise); }
float a_float(const arch *a, const char *key, float otherwise) { return a_float_at(a, key, 0, otherwise); }
const char *a_str(const arch *a, const char *key, uint64_t *len) {
    const ameta *k = a_find(a, key);
    if (!k || k->type != GGUF_STRING) return NULL;
    memcpy(len, k->at, 8);
    return (const char *)k->at + 8;
}

// ---------------------------------------------------------------- tensors

const gtensor *a_tensor(const arch *a, int64_t il, const char *fmt) {
    char name[128];
    #pragma clang diagnostic push
    #pragma clang diagnostic ignored "-Wformat-nonliteral"
    snprintf(name, sizeof name, fmt, il);
    #pragma clang diagnostic pop
    const gtensor *t = find_tensor(a->f, name);
    if (t) a->seen[t - a->f->tensors] = 1;
    return t;
}
void a_check(const arch *a) {
    for (uint64_t i = 0; i < a->f->n_tensors; i++) {
        const gtensor *t = &a->f->tensors[i];
        int64_t il = -1;
        if (a->seen[i] || memmem(t->name, t->len, "_scale", 6)) continue;     // of the caches of llama.cpp, for formats we do not have
        if (t->len > 4 && !memcmp(t->name, "blk.", 4)) il = strtoll(t->name + 4, NULL, 10);
        if (il >= a->n_layer) continue;                                     // draft heads
        bare_die("%s with tensor %.*s is not supported", a->name, (int)t->len, t->name);
    }
}

static const uint8_t *tensor_at(const arch *a, const gtensor *t, int64_t cols, int64_t rows) {
    if ((int64_t)t->dims[0] != cols || (int64_t)(t->dims[1] * t->dims[2] * t->dims[3]) != rows) {
        bare_die("%.*s has shape %llu x %llu, expected %lld x %lld", (int)t->len, t->name, t->dims[0],
                 t->dims[1] * t->dims[2] * t->dims[3], cols, rows);
    }
    if (gfile_bytes(a->f, t) < 0) bare_fail("a tensor is outside the file or has an unknown type", 0, 0);
    return a->f->data + t->off;
}

static const gtensor *need_tensor(const arch *a, int64_t il, const char *fmt, int need) {
    const gtensor *t = a_tensor(a, il, fmt);
    if (!t && need) {
        char name[128];
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Wformat-nonliteral"
        snprintf(name, sizeof name, fmt, il);
        #pragma clang diagnostic pop
        bare_die("missing tensor %s (%s)", name, a->name);
    }
    return t;
}

mat a_mat(arch *a, int64_t il, const char *fmt, int64_t cols, int64_t rows, int need) {
    const gtensor *t = need_tensor(a, il, fmt, need);
    if (!t) return (mat){0};
    mat w = {.w = tensor_at(a, t, cols, rows), .type = t->type, .cols = cols, .rows = rows, .rb = bare_type_row_bytes(t->type, cols)};
    if (w.rb < 0) bare_fail("unsupported tensor type %lld", t->type, 0);
    if (t->type == TYPE_F32) a->m->has_f32 = 1;
    a_widen(a, cols);
    if (t->dims[2] == 1) a_widen(a, rows);
    return w;
}
mat a_slice(const mat *w, int64_t first, int64_t rows) {
    mat s = *w;
    if (!w->w) return s;
    if (is_bare_tile(w->type) && ((first | rows) & 31)) bare_fail("a part of a .bare matrix has to begin at a multiple of 32 rows", 0, 0);
    s.w += first * w->rb;
    s.rows = rows;
    return s;
}
const float *a_vec(arch *a, int64_t il, const char *fmt, int64_t n, int need) {
    const gtensor *t = need_tensor(a, il, fmt, need);
    if (!t) return NULL;
    int64_t all = (int64_t)(t->dims[0] * t->dims[1] * t->dims[2] * t->dims[3]);
    if (all != n) tensor_at(a, t, n, 1);            // says what is wrong
    float *v = a_alloc((size_t)A_STRIDE(n) * 4);
    bare_dequant_row(t->type, tensor_at(a, t, (int64_t)t->dims[0], all / (int64_t)t->dims[0]), n, v);
    return v;
}

void *a_alloc(size_t bytes) {                       // small ones share pages
    static uint8_t *page; static size_t left;
    bytes = (bytes + 127) & ~(size_t)127;
    if (bytes > 65536) return bare_alloc(bytes);
    if (bytes > left) { left = 1 << 20; page = bare_alloc(left); }
    uint8_t *p = page;
    page += bytes; left -= bytes;
    return p;
}
void a_widen(arch *a, int64_t floats) { if (floats > a->width) a->width = floats; }
float *a_batch(arch *a, int64_t floats) { (void)a; return a_alloc((size_t)MAX_BATCH * (size_t)A_STRIDE(floats) * 4); }
float *a_wide(arch *a, int64_t floats) { return a_alloc((size_t)a->batch * (size_t)A_STRIDE(floats) * 4); }

// ---------------------------------------------------------------- stages

void a_for_nowait(actx *c, int64_t jobs, ajob fn, void *arg) {
    for (;;) {
        int64_t j = __atomic_fetch_add(c->stage, 1, __ATOMIC_RELAXED) & 0xffffffff;
        if (j >= jobs) break;
        fn(c, j, arg);
    }
    c->stage += COUNTER_SIZE / 8;
}
void a_barrier(actx *c) { c->stage = arch_barrier(c->e, c->stage, c->scratch, c->n); }
void a_for(actx *c, int64_t jobs, ajob fn, void *arg) { a_for_nowait(c, jobs, fn, arg); a_barrier(c); }

static void clear_job(actx *c, int64_t j, void *p) {        // the number of the pass is above the 32 bits that count
    (void)c; (void)j;
    const aturns *t = p;
    int64_t *s = t->set[t->turn ^ 1];
    for (int64_t i = 0; i < t->each; i++) s[i * (COUNTER_SIZE / 8)] &= ~(int64_t)0xffffffff;
}
void a_turns(actx *c, aturns *t, int64_t each) { *t = (aturns){{c->stage, c->stage + each * (COUNTER_SIZE / 8)}, each, 0}; }
void a_turn(actx *c, aturns *t) {                           // nobody is left in the other set: the last part ended with a barrier
    if (c->stage > t->set[t->turn] + t->each * (COUNTER_SIZE / 8)) bare_fail("too many counters for a part of the work", 0, 0);
    t->turn ^= 1;
    c->stage = t->set[t->turn];
    a_for_nowait(c, 1, clear_job, t);
}
void a_turns_end(actx *c, const aturns *t) { c->stage = t->set[0] + 2 * t->each * (COUNTER_SIZE / 8); }
void a_ahead(actx *c, const mat *w) { if (w->w) arch_ahead(c->e, c->stage, c->scratch, c->n, w->w); }

typedef struct { int64_t n; const float *src; int64_t s, cols; ajob first; void *arg; } prep_arg;
static void prep_job(actx *c, int64_t t, void *p) {
    const prep_arg *g = p;
    if (g->first) g->first(c, t, g->arg);
    arch_quant(c->e, c->stage, c->scratch, g->n, g->src + t * g->s, g->cols / 32, t);
}
// What was packed last, for matrices that the kernels in blocks of 32 columns cannot take. The same in all threads.
static _Thread_local prep_arg packed;

static void prep(actx *c, prep_arg g) {
    packed = g;
    if (!(g.cols & 31)) {
        a_for(c, g.n, prep_job, &packed);
        c->stage = arch_columns(c->e, c->stage, c->scratch, g.n, g.cols);
    } else if (g.first) a_for(c, g.n, g.first, g.arg);
}
void a_prep_n(actx *c, int64_t n, const float *src, int64_t stride, int64_t cols) { prep(c, (prep_arg){n, src, stride, cols, NULL, NULL}); }
void a_prep_after(actx *c, ajob first, void *arg, const float *src, int64_t stride, int64_t cols) {
    prep(c, (prep_arg){c->n, src, stride, cols, first, arg});
}
void a_prep(actx *c, const float *src, int64_t stride, int64_t cols) { a_prep_n(c, c->n, src, stride, cols); }

typedef struct { const mat *w; float *dst; int64_t d; } odd_arg;
static void odd_job(actx *c, int64_t j, void *p) {  // any number of columns: a row in floats, then its products
    const odd_arg *g = p;
    const mat *w = g->w;
    for (int64_t r = j * 32; r < w->rows && r < j * 32 + 32; r++) {
        const float *row = (const float *)(w->w + r * w->rb);
        if (w->type != TYPE_F32) { bare_dequant_row(w->type, w->w + r * w->rb, w->cols, c->scratch); row = c->scratch; }
        for (int64_t t = 0; t < packed.n; t++) g->dst[t * g->d + r] = k_dotf(row, packed.src + t * packed.s, (size_t)w->cols);
    }
}
void a_mulp_n(actx *c, int64_t n, const mat *w, float *dst, int64_t stride) {
    if (w->cols & 31) {
        odd_arg g = {w, dst, stride};
        a_for_nowait(c, (w->rows + 31) / 32, odd_job, &g);
        return;
    }
    c->stage = arch_matmul(c->e, c->stage, c->scratch, n, w->w, w->cols, w->rows, dst, stride, w->type);
}
void a_mulp(actx *c, const mat *w, float *dst, int64_t stride) { a_mulp_n(c, c->n, w, dst, stride); }
void a_mul(actx *c, const mat *w, const float *src, int64_t s, float *dst, int64_t d) {
    a_prep(c, src, s, w->cols);
    a_mulp(c, w, dst, d);
    a_barrier(c);
}

typedef struct { const float *src; int64_t s; float *dst; int64_t d; const float *w; int64_t n; float eps; } norm_arg;
static void norm_job(actx *c, int64_t t, void *p) {
    (void)c;
    const norm_arg *g = p;
    k_rmsnorm_eps(g->dst + t * g->d, g->src + t * g->s, g->w, (size_t)g->n, g->eps);
}
void a_norm(actx *c, const float *src, int64_t s, float *dst, int64_t d, const float *w, int64_t n, float eps) {
    norm_arg g = {src, s, dst, d, w, n, eps};
    a_for(c, c->n, norm_job, &g);
}

// ---------------------------------------------------------------- attention

float *bare_build_rope(int64_t n_ctx, int64_t rot_dim, float base, const float *freqs, const rope_scale *sc);     // load.c

rope_scale a_rope_scale(const arch *a) {
    rope_scale s = {0};
    uint64_t n;
    const char *type = a_str(a, "rope.scaling.type", &n);
    if (type && n == 6 && !memcmp(type, "linear", 6)) s.type = 1;
    if (type && n == 4 && !memcmp(type, "yarn", 4)) s.type = 2;
    s.factor = a_float(a, "rope.scaling.factor", 0);
    s.orig_ctx = a_int(a, "rope.scaling.original_context_length", 0);
    if (s.orig_ctx <= 0) s.orig_ctx = a_int(a, "context_length", 4096);
    s.beta_fast = a_float(a, "rope.scaling.yarn_beta_fast", 0);
    s.beta_slow = a_float(a, "rope.scaling.yarn_beta_slow", 0);
    s.log_mult = a_float(a, "rope.scaling.yarn_log_multiplier", 0);
    s.attn_factor = a_float(a, "rope.scaling.attn_factor", 0);
    return s;
}
float *a_rope(const arch *a, int64_t rot, float base, const float *freqs, const rope_scale *s) { return bare_build_rope(a->n_ctx, rot, base, freqs, s); }

void a_kv(arch *a, kvc *c, int64_t hk, int64_t hv, int64_t n_kv, int64_t window) {
    c->hk = hk; c->hv = hv; c->n_kv = n_kv;
    c->window = window > 0 ? window : a->n_ctx;
    if (window > 0 && (!a->min_window || window < a->min_window)) a->min_window = window;
    c->ring = window > 0 && window + MAX_BATCH < a->n_ctx ? window + MAX_BATCH : a->n_ctx;
    c->k = a_alloc((size_t)(n_kv * c->ring * hk) * 2 + CACHE_SPARE);
    c->v = a_alloc((size_t)(n_kv * c->ring * hv) * 2 + CACHE_SPARE);
}

static void to_f16(__fp16 *d, const float *s, int64_t n) {
    if (!(n & 15)) { k_to_f16(d, s, (size_t)n); return; }
    for (int64_t i = 0; i < n; i++) d[i] = (__fp16)s[i];
}

static void turn_halves(float *x, const float *cs, size_t n) {
    if (!(n & 15)) { k_rope_any(x, cs, n); return; }
    for (size_t i = 0, h = n / 2; i < h; i++) {
        float a = x[i], b = x[i + h];
        x[i] = a * cs[i] - b * cs[i + h]; x[i + h] = a * cs[i + h] + b * cs[i];
    }
}
static void turn_pairs(float *x, const float *cs, size_t n) {
    if (!(n & 7)) { k_rope_interleaved(x, cs, n); return; }
    for (size_t i = 0, h = n / 2; i < h; i++) {
        float a = x[2 * i], b = x[2 * i + 1];
        x[2 * i] = a * cs[i] - b * cs[i + h]; x[2 * i + 1] = a * cs[i + h] + b * cs[i];
    }
}

static void project_job(actx *c, int64_t t, void *p) {
    const aattn *g = p;
    const kvc *kv = g->kv;
    int64_t at = c->pos + t, slot = at % kv->ring, hk = kv->hk;
    void (*turn)(float *, const float *, size_t) = g->interleaved ? turn_pairs : turn_halves;
    if (g->first) g->first(c, t, g->arg);
    float *q = (float *)g->q + t * g->qs;
    if (g->q) for (int64_t h = 0; h < g->n_head; h++) {
        if (g->rope) turn(q + h * hk, g->rope + at * g->rot, (size_t)g->rot);
        to_f16((__fp16 *)c->e->qh + (t * g->n_head + h) * hk, q + h * hk, hk);
    }
    if (g->k) for (int64_t h = 0; h < kv->n_kv; h++) {
        float *k = g->k + t * g->ks + h * hk;
        if (g->rope) turn(k, g->rope + at * g->rot, (size_t)g->rot);
        to_f16(kv->k + (h * kv->ring + slot) * hk, k, hk);
        to_f16(kv->v + (h * kv->ring + slot) * kv->hv, g->v + t * g->vs + h * kv->hv, kv->hv);
    }
}

static void attend_job(actx *c, int64_t j, void *p) {       // a head of keys and the heads of queries that share it, for a token
    const aattn *g = p;
    const kvc *kv = g->kv;
    int64_t h = j / c->n, t = j % c->n, share = g->n_head / kv->n_kv, hk = kv->hk, hv = kv->hv;
    int64_t len = g->all ? c->n : c->pos + t + 1;
    if (len > kv->window) len = kv->window;
    if (kv->chunk) len = (c->pos + t) % kv->chunk + 1;
    int64_t first = (g->all ? 0 : c->pos + t + 1 - len) % kv->ring;
    float scale = g->scale != 0 ? g->scale : 1.0f / sqrtf((float)hk);
    const __fp16 *q = (const __fp16 *)c->e->qh + (t * g->n_head + h * share) * hk, *k = kv->k + h * kv->ring * hk, *v = kv->v + h * kv->ring * hv;
    float *out = g->out + t * g->os + h * share * hv;
    int64_t of = g->run_heads ? t * kv->n_kv + h : t;
    if (g->fall) {                                          // the ring is the whole context here: positions without RoPE have no window
        k_attend_runs(q, k, v, out, share, hk, hv, &(arun){(int32_t)first, (int32_t)len}, 1, scale, g->cap, g->sink ? g->sink + h * share : NULL,
                      g->fall + h * share * kv->ring + kv->ring - len, kv->ring, len);
    } else if (g->run) k_attend_runs(q, k, v, out, share, hk, hv, g->run + of * g->rs, g->runs[of], scale, g->cap, g->sink ? g->sink + h * share : NULL, NULL, 0, 0);
    else if (hk == hv && !(hk & 31) && !g->sink)
        k_flash_attn_gqa(q, k, v, out, share, hk, len, (uint64_t)first | (uint64_t)kv->ring << 32, scale, g->cap);
    else k_attend(q, k, v, out, share, hk, hv, len, first, kv->ring, scale, g->cap, g->sink ? g->sink + h * share : NULL);
}

static void prompt_job(actx *c, int64_t j, void *p) {       // 32 tokens of a head of queries, on the matrix unit
    const aattn *g = p;
    const kvc *kv = g->kv;
    int64_t tile = j / g->n_head, h = j % g->n_head, t0 = tile * 32, share = g->n_head / kv->n_kv, hk = kv->hk;
    struct amx_fa_args x = {
        .q = (const __fp16 *)c->e->qh + (t0 * g->n_head + h) * hk,
        .k = kv->k + h / share * kv->ring * hk, .v = kv->v + h / share * kv->ring * hk,
        .out = g->out + t0 * g->os + h * hk,
        .q_stride_bytes = g->n_head * hk * 2, .o_stride_bytes = g->os * 4, .head_dim = hk,
        .br = c->n - t0 < 32 ? c->n - t0 : 32, .pos0 = c->pos + t0, .window = kv->window, .ring = kv->ring,
        .scale = g->scale != 0 ? g->scale : 1.0f / sqrtf((float)hk), .cap = g->cap,
    };
    k_amx_flash_attn_prefill(&x, *(const int64_t *)((const uint8_t *)c->e->amx_fp + AF_BACKEND));
}

void a_attend(actx *c, const aattn *g) {
    const kvc *kv = g->kv;
    if (g->all && (c->pos || c->n > kv->ring)) bare_fail("a model that is not causal reads its whole input in one pass", 0, 0);
    a_for(c, c->n, project_job, (void *)g);
    if (!g->q) return;
    if (c->n >= 16 && c->e->amx_fp && !g->all && !g->sink && !g->run && !g->fall && kv->hk == kv->hv && !(kv->hk & 31) && kv->hk <= 512
        && (!kv->chunk || c->pos + c->n <= kv->chunk))
        a_for(c, g->n_head * ((c->n + 31) / 32), prompt_job, (void *)g);
    else a_for(c, kv->n_kv * c->n, attend_job, (void *)g);
}

// ---------------------------------------------------------------- the pass

static void embed_job(actx *c, int64_t t, void *p) {
    (void)p;
    float *x = c->a->x + t * c->a->n_embd;
    bare_embed_row(c->e, c->e->tokens[t], x);
    if (c->a->embd_scale != 1.0f) k_scale(x, (size_t)c->a->n_embd, c->a->embd_scale);
}
static void last_norm(const arch *a, const float *x, float *d) {
    if (a->out_ln) k_layernorm(d, x, a->out_norm, a->out_norm_b, (size_t)a->n_embd, a->eps);
    else if (a->out_norm) {
        int64_t n = a->n_embd / a->out_groups;
        for (int64_t i = 0; i < a->n_embd; i += n) k_rmsnorm_eps(d + i, x + i, a->out_norm + i, (size_t)n, a->eps);
        if (a->out_norm_b) k_axpy(d, a->out_norm_b, (size_t)a->n_embd, 1.0f);
    } else memcpy(d, x, (size_t)a->n_embd * 4);
    if (a->logit_scale != 1.0f) k_scale(d, (size_t)a->n_embd, a->logit_scale);
}
static void last_job(actx *c, int64_t j, void *p) {
    (void)j;
    last_norm(c->a, c->a->x + (c->n - 1) * c->a->n_embd, (float *)c->e->scratch);
    arch_last(c->e, c->stage, c->scratch, *(const int64_t *)p);
}
static void rows4_more(const void *e, int64_t row, float *out) {
    const arch *a = ((const model *)((const engine *)e)->arch)->ext;
    const float *b = a->out_b, *s = a->squash;
    bare_rows4(e, row, out);
    if (b) for (int i = 0; i < 4; i++) out[i] += b[row + i];
    if (s[0] != 0) for (int i = 0; i < 4; i++) out[i] = s[0] / (1.0f + expf(-(out[i] + s[1]) / s[2]));
}
void arch_hidden(const engine *e, const float *x, float *out) {
    const model *m = e->arch;
    const arch *a = m->ext;
    if (!a) k_rmsnorm_eps(out, x, e->out_norm, (size_t)e->n_embd, m->rms_eps);
    else last_norm(a, x, out);
}
void a_output(actx *c) {
    int64_t want = c->e->want;
    if (want == WANT_NONE || want == WANT_HIDDEN) return;
    if (c->a->out_b || c->a->squash[0] != 0) want = WANT_ALL;               // the screen knows nothing of these
    a_for(c, 1, last_job, &want);
    arch_logits(c->e, c->stage, c->scratch, c->n < MAX_BATCH ? c->n : MAX_BATCH, want);
}

static void pass(engine *e, int64_t tid) {
    arch *a = ((model *)e->arch)->ext;
    actx c = {.e = e, .a = a, .tid = tid, .n = e->n, .pos = e->pos, .stage = e->counters + (tid >= e->n_threads ? e->closed / 8 : 0),
              .scratch = (float *)(e->scratch + tid * e->scratch_sz)};
    // A helper called for one token may only wake up in the next pass. It must stay out of a prompt: which products there are can
    // depend on the tokens (experts), and it would write rows of another matrix than the others when one of them has a single token.
    if (tid >= e->n_threads && c.n != 1) return;
    a_for(&c, c.n, embed_job, NULL);
    a->def->pass(&c);
}

void arch_seek(engine *e, int64_t n, int64_t pos) {
    arch *a = ((model *)e->arch)->ext;
    if (a->recurrent && pos && pos != a->next) bare_fail("position %lld does not follow the recurrent state, which is at %lld", pos, a->next);
    if (!pos && a->def->reset) a->def->reset(a);
    a->next = pos + n;
}

// ---------------------------------------------------------------- loading

// Tokens of the next pass of a prompt on the CPU, when so many are left. Passes of about the same size: a short one at the end would
// read as many experts from the disk as a long one.
int64_t model_batch(const engine *e, int64_t left) {
    const arch *a = ((const model *)e->arch)->ext;
    int64_t most = a ? a->batch : MAX_BATCH;
    if (left <= most) return left;
    int64_t passes = (left + most - 1) / most;
    return (left / passes + MAX_BATCH - 1) / MAX_BATCH * MAX_BATCH;
}

double arch_step_bytes(const arch *a) {                      // weights that one token reads, for --stats
    double sum = 0, share = (double)a_int(a, "expert_used_count", 0) / (double)a_int(a, "expert_count", 1);
    for (uint64_t i = 0; i < a->f->n_tensors; i++) {
        const gtensor *g = &a->f->tensors[i];
        if (!a->seen[i] || (g->len == 17 && !memcmp(g->name, "token_embd.weight", 17) && a->e->output != a->e->embd)) continue;
        sum += (double)gfile_bytes(a->f, g) * (memmem(g->name, g->len, "_exps.", 6) ? share : 1.0);
    }
    return sum;
}

void arch_load(engine *e, tokenizer *t, const gfile *f, const archdef *d, int64_t n_ctx, int64_t n_threads) {
    model *m = e->arch;
    arch *a = calloc(1, sizeof *a);
    if (!a) bare_fail("out of memory", 0, 0);
    m->ext = a;
    a->e = e; a->m = m; a->t = t; a->f = f; a->def = d; a->name = m->arch_name;
    a_meta(a);
    a->seen = a_alloc((size_t)f->n_tensors);
    a->n_layer = a_int(a, "block_count", 0) - a_int(a, "nextn_predict_layers", 0);
    a->n_embd = a_int(a, "embedding_length", 0);
    a->n_ctx = n_ctx;
    if (a->n_layer < 1 || a->n_layer > 1024) bare_fail("unsupported layer count %lld", a->n_layer, 0);
    if (a->n_embd < 64 || a->n_embd > 65536 || (a->n_embd & 31)) bare_fail("unsupported embedding size %lld", a->n_embd, 0);
    const gtensor *embd = a_tensor(a, 0, "token_embd.weight"), *out = a_tensor(a, 0, "output.weight");
    if (!embd) embd = need_tensor(a, 0, "output.weight", 1);                // codeshell has only that
    a->n_vocab = (int64_t)embd->dims[1];
    if (t->tokens && t->n_tokens < a->n_vocab) a->n_vocab = t->n_tokens;        // rows that only fill up
    e->embd = tensor_at(a, embd, a->n_embd, (int64_t)embd->dims[1]); e->embd_type = embd->type;
    e->output = e->embd; e->out_type = e->embd_type;
    if (out) { e->output = tensor_at(a, out, a->n_embd, (int64_t)out->dims[1]); e->out_type = out->type; }

    a->n_head = a_int(a, "attention.head_count", 0);
    a->n_kv = a_int(a, "attention.head_count_kv", a->n_head);
    a->head = a_int(a, "attention.key_length", a->n_head > 0 ? a->n_embd / a->n_head : 0);
    a->rot = a_int(a, "rope.dimension_count", a->head);
    a->n_ff = a_int(a, "feed_forward_length", 0);
    a->eps = a_float(a, "attention.layer_norm_rms_epsilon", 0);
    if (a->eps <= 0) a->eps = a_float(a, "attention.layer_norm_epsilon", 1e-5f);
    a->embd_scale = a->logit_scale = 1.0f; a->out_groups = 1;
    a->stages = a->n_layer * 64 + 64;
    a_widen(a, a->n_embd);

    e->n_layer = a->n_layer; e->n_embd = a->n_embd; e->n_vocab = a->n_vocab; e->n_ctx = n_ctx; e->n_threads = n_threads;
    e->n_head = a->n_head; e->n_kv = a->n_kv; e->n_ff = a->n_ff;
    m->rms_eps = a->eps; m->embd_scale = 1.0f; m->screen_bits = 2;
    if (e->out_type != TYPE_Q8_0 || (e->n_vocab & 3)) e->rows4 = bare_rows4;
    a->batch = MAX_BATCH;
    a->out_norm = a_vec(a, 0, "output_norm.weight", a->n_embd, 0);
    a->out_norm_b = a_vec(a, 0, "output_norm.bias", a->n_embd, 0);
    d->load(a);
    e->x = bare_alloc((size_t)a->batch * (size_t)a->n_embd * 4);
    a->x = e->x;
    a_stream_open(a);
    if (!model_cpu) { int64_t n; amoe *const *l = a_stream_layers(&n); a_moe_gpu(a, l, n); }
    // The commands read the format and the windows of the layers there
    m->layers = calloc((size_t)a->n_layer, sizeof *m->layers);
    int64_t of[64] = {0}, most = 0;
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        const gtensor *g = &f->tensors[i];
        if (a->seen[i] && g->dims[1] > 1 && g->type >= 0 && g->type < 64 && (of[g->type] += (int64_t)(g->dims[0] * g->dims[1] * g->dims[2])) > of[most]) most = g->type;
    }
    if (!m->layers) bare_fail("out of memory", 0, 0);
    for (int64_t i = 0; i < a->n_layer; i++) {
        m->layers[i].window = a->min_window ? a->min_window : n_ctx;
        memset(m->layers[i].types, (int)most, sizeof m->layers[i].types);
    }
    if (a->out_b || a->squash[0] != 0) e->rows4 = rows4_more;

    e->width = (a->width + 127) & ~(int64_t)127;
    size_t wide = (size_t)MAX_BATCH * (size_t)e->width;
    e->blockmax = bare_alloc((size_t)((e->n_vocab + 63) / 64) * 4);
    e->logits = bare_alloc((size_t)((e->n_vocab + 63) & ~63) * 4);
    e->y = bare_alloc((size_t)MAX_BATCH * (size_t)a->n_embd * 4);
    e->h = bare_alloc(wide * 4); e->h2 = bare_alloc(wide * 4); e->qh = bare_alloc(wide * 2);
    e->pack = bare_alloc((size_t)(MAX_BATCH / 8) * (size_t)(e->width / 32) * PACK_BLOCK + (size_t)e->width * 4);
    e->zeros = bare_alloc((size_t)e->width * 4);
    float *ones = bare_alloc((size_t)e->width * 4);
    for (int64_t i = 0; i < e->width; i++) ones[i] = 1.0f;
    m->ones = ones;
    m->xact = bare_alloc(wide * 4);
    int64_t floats = (n_ctx + 16) * 2;
    if (e->width > floats) floats = e->width;
    if (a->scratch > floats) floats = a->scratch;
    a->scratch = floats;
    e->scratch_sz = ((floats + 512) * 4 + 16383) & ~(int64_t)16383;
    e->stages = a->stages;
    e->amx_fp = bare_amx_fp_init(e->width, n_threads);
    e->pass = (void (*)(void))pass;
}
