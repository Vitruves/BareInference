// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Universal GGUF v2/v3 loader: parses any Transformer / Gated-Delta-Net / Gemma-4 architecture
// and any GGML quantization format, delegating all tensor conversion, repacking, and thread setup
// to the hand-written ARM64 NEON assembly routines in dequant.S, quant.S, kernels.S, amx.S, and gguf.S.
#include "model.h"
#include "gguf.h"
#include "gfile.h"
#include "hub.h"
#include "arch.h"
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

// Assembly helpers in gguf.S
extern void bare_start_c(engine *e);
extern const char *cli_type(int64_t type);
int model_no_fetch, model_cpu, model_gpu_only;

static const uint8_t *gtake(gfile *f, uint64_t n) {
    if (n > (uint64_t)(f->end - f->cur)) bare_fail("truncated GGUF file", 0, 0);
    const uint8_t *p = f->cur;
    f->cur += n;
    return p;
}
static uint32_t gu32(gfile *f) { uint32_t v; memcpy(&v, gtake(f, 4), 4); return v; }
static uint64_t gu64(gfile *f) { uint64_t v; memcpy(&v, gtake(f, 8), 8); return v; }
static float gf32(gfile *f) { float v; memcpy(&v, gtake(f, 4), 4); return v; }
static const char *gstr(gfile *f, uint64_t *len) { *len = gu64(f); return (const char *)gtake(f, *len); }

static size_t gscalar_size(uint32_t t) {
    static const uint8_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12 || !sz[t]) bare_fail("unsupported GGUF value type %lld", (int64_t)t, 0);
    return sz[t];
}

static void gskip(gfile *f, uint32_t t) {
    if (t == GGUF_STRING) { uint64_t n; gstr(f, &n); return; }
    if (t == GGUF_ARRAY) {
        uint32_t et = gu32(f);
        uint64_t n = gu64(f);
        if (et == GGUF_STRING || et == GGUF_ARRAY) {
            for (uint64_t i = 0; i < n; i++) gskip(f, et);
        } else {
            size_t es = gscalar_size(et);
            if (n > (uint64_t)(f->end - f->cur) / es) bare_fail("corrupt GGUF array", 0, 0);
            gtake(f, n * es);
        }
        return;
    }
    gtake(f, gscalar_size(t));
}

static int64_t gread_int(gfile *f, uint32_t t) {
    const uint8_t *p = gtake(f, gscalar_size(t));
    switch (t) {
    case 0: return *(const uint8_t *)p;
    case 1: return *(const int8_t *)p;
    case 2: { uint16_t v; memcpy(&v, p, 2); return v; }
    case 3: { int16_t v; memcpy(&v, p, 2); return v; }
    case 4: { uint32_t v; memcpy(&v, p, 4); return v; }
    case 5: { int32_t v; memcpy(&v, p, 4); return v; }
    case 7: return *(const uint8_t *)p != 0;
    case 10: { uint64_t v; memcpy(&v, p, 8); return (int64_t)v; }
    case 11: { int64_t v; memcpy(&v, p, 8); return v; }
    default: bare_fail("expected integer GGUF value, got type %lld", (int64_t)t, 0);
    }
}

static float gread_float(gfile *f, uint32_t t) {
    if (t == GGUF_F32) return gf32(f);
    if (t == 12) { double d; memcpy(&d, gtake(f, 8), 8); return (float)d; }
    return (float)gread_int(f, t);
}

static int key_eq(const char *k, uint64_t kl, const char *s) {
    size_t sl = strlen(s);
    return kl == sl && memcmp(k, s, sl) == 0;
}

static int key_arch_eq(const char *k, uint64_t kl, const char *arch, const char *suffix) {
    size_t al = strlen(arch), sl = strlen(suffix);
    return kl == al + 1 + sl && k[al] == '.' && memcmp(k, arch, al) == 0 && memcmp(k + al + 1, suffix, sl) == 0;
}

const gtensor *find_tensor(const gfile *f, const char *name) {
    size_t nl = strlen(name);
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        if (f->tensors[i].len == nl && memcmp(f->tensors[i].name, name, nl) == 0)
            return &f->tensors[i];
    }
    return NULL;
}

static const uint8_t *tensor_raw(const gfile *f, const gtensor *gt, int64_t cols, int64_t rows, int64_t *out_type) {
    if ((int64_t)gt->dims[0] != cols || (int64_t)gt->dims[1] != rows || gt->dims[2] != 1 || gt->dims[3] != 1)
        bare_fail("%.*s has an unexpected shape", (int64_t)gt->len, (int64_t)gt->name);
    int64_t rb = bare_type_row_bytes(gt->type, cols);
    if (rb < 0) bare_fail("unsupported ggml tensor type %lld", gt->type, 0);
    uint64_t phys_rows = is_bare_tile(gt->type) ? (((uint64_t)rows + 31) & ~(uint64_t)31) : (uint64_t)rows;
    uint64_t bytes = (uint64_t)rb * phys_rows;
    uint64_t avail = (uint64_t)(f->end - f->data);
    if (gt->off > avail || bytes > avail - gt->off) bare_fail("tensor lies outside the file", 0, 0);
    if (out_type) *out_type = gt->type;
    return f->data + gt->off;
}

static const uint8_t *find_raw(const gfile *f, const char *name, int64_t cols, int64_t rows, int req, int64_t *out_type) {
    const gtensor *gt = find_tensor(f, name);
    if (!gt) {
        if (req) bare_fail("tensor %s is missing", (int64_t)name, 0);
        if (out_type) *out_type = 0;
        return NULL;
    }
    return tensor_raw(f, gt, cols, rows, out_type);
}

// Double-precision iterative RoPE table: [n_ctx][rot_dim] (cos[0..rot/2-1], sin[0..rot/2-1]).
// Supports standard RoPE, linear scaling, and YaRN (corr_dims ramp + optional mscale).

static double yarn_corr_dim(int64_t n_dims, int64_t orig_ctx, double n_rot, double base) {
    return (double)n_dims * log((double)orig_ctx / (n_rot * 2.0 * M_PI)) / (2.0 * log(base));
}

float *bare_build_rope(int64_t n_ctx, int64_t rot_dim, float base, const float *freqs, const rope_scale *sc) {
    int64_t half = rot_dim / 2;
    float *tab = bare_alloc((size_t)n_ctx * (size_t)rot_dim * 4);
    double *c = malloc((size_t)half * 8), *s = malloc((size_t)half * 8);
    double *cr = malloc((size_t)half * 8), *sr = malloc((size_t)half * 8);
    if (!c || !s || !cr || !sr) bare_fail("out of memory", 0, 0);
    double mscale = 1.0;
    double low = 0.0, high = 0.0;
    int is_yarn = sc && sc->type == 2 && sc->factor > 1.0f && sc->orig_ctx > 0;
    int is_lin  = sc && sc->type == 1 && sc->factor > 1.0f;
    if (is_yarn) {
        double bf = sc->beta_fast > 0.0f ? (double)sc->beta_fast : 32.0;
        double bs = sc->beta_slow > 0.0f ? (double)sc->beta_slow : 1.0;
        low  = fmax(0.0, floor(yarn_corr_dim(rot_dim, sc->orig_ctx, bf, (double)base)));
        high = fmin((double)(rot_dim - 1), ceil(yarn_corr_dim(rot_dim, sc->orig_ctx, bs, (double)base)));
        if (high - low < 0.001) high = low + 0.001;
        double af = sc->attn_factor > 0.0f ? (double)sc->attn_factor : 1.0;
        // Note: Mistral3 / models with mscale == mscale_all_dim == 1.0 (yarn_log_multiplier == 1.0) have net mscale = 1.0!
        mscale = (sc->log_mult == 1.0f) ? af : af * (1.0 + (sc->log_mult > 0.0f ? (double)sc->log_mult : 0.1) * log((double)sc->factor));
    }
    for (int64_t i = 0; i < half; i++) {
        double w = pow((double)base, -(double)i / (double)half);
        if (freqs) w /= (double)freqs[i];
        if (is_lin) {
            w /= (double)sc->factor;
        } else if (is_yarn) {
            double y = ((double)i - low) / (high - low);
            if (y < 0.0) y = 0.0;
            if (y > 1.0) y = 1.0;
            double extrap = 1.0 - y;
            w = (w / (double)sc->factor) * (1.0 - extrap) + w * extrap;
        }
        c[i] = mscale; s[i] = 0.0;
        cr[i] = cos(w); sr[i] = sin(w);
    }
    for (int64_t p = 0; p < n_ctx; p++) {
        float *row = tab + p * rot_dim;
        for (int64_t i = 0; i < half; i++) {
            row[i] = (float)c[i];
            row[half + i] = (float)s[i];
            double nc = c[i] * cr[i] - s[i] * sr[i];
            double ns = s[i] * cr[i] + c[i] * sr[i];
            c[i] = nc; s[i] = ns;
        }
    }
    free(c); free(s); free(cr); free(sr);
    return tab;
}

typedef struct { const uint8_t *data; uint64_t n; uint32_t et; } garr;

static int64_t per_layer_i64(const garr *a, int64_t fallback, int64_t layer, int64_t n_layer) {
    if (!a->data) return fallback;
    if ((int64_t)a->n != n_layer) bare_fail("corrupt per-layer dimensions", 0, 0);
    if (a->et == 4) { uint32_t v; memcpy(&v, a->data + layer * 4, 4); return v; }
    if (a->et == 5) { int32_t v; memcpy(&v, a->data + layer * 4, 4); return v; }
    if (a->et == 7 || a->et == 0) return a->data[layer] != 0;
    bare_fail("unsupported per-layer array type %lld", a->et, 0);
}
// Whether layer l sees only the window. Without a list, all but every "every"th do; every < 0: the file does not say, all do.
static int has_window(const garr *list, int64_t every, int64_t window, int64_t l, int64_t n_layer) {
    if (list->data) return per_layer_i64(list, 0, l, n_layer) != 0;
    return window > 0 && (every <= 0 || l % every < every - 1);
}

// Arena bump allocator (256-byte aligned)
typedef struct { uint8_t *base, *cur; size_t cap, halves; } arena;      // halves: how much of cap is left for halve_f32
static uint8_t *arena_take(arena *a, size_t n) {
    size_t aligned = (n + 255) & ~(size_t)255;
    if ((size_t)(a->cur - a->base) + aligned > a->cap) bare_fail("internal arena overflow", 0, 0);
    uint8_t *p = a->cur;
    a->cur += aligned;
    return p;
}

// Copy or convert any vector to F32 inside the arena (so Metal always has it in one buffer)
static const float *load_vec(const gfile *f, arena *a, const char *name, int64_t cols, int64_t rows, int req) {
    int64_t t = 0;
    const uint8_t *raw = find_raw(f, name, cols, rows, req, &t);
    if (!raw) return NULL;
    int64_t total = cols * rows;
    float *dst = (float *)arena_take(a, (size_t)total * 4);
    bare_dequant_row(t, raw, total, dst);
    return dst;
}

// F32 matrices made from BF16 weights, as the per-layer ones of Gemma 4: when every lower half is 0 the upper halves say it all, and
// each token reads half the bytes. NULL when a weight needs its 32 bits, or without room in the arena.
static const uint8_t *halve_f32(arena *a, const uint8_t *raw, int64_t n) {
    if ((size_t)n * 2 + 256 > a->halves) return NULL;
    const uint16_t *src = (const uint16_t *)raw;
    uint16_t *dst = (uint16_t *)a->cur;
    for (int64_t from = 0; from < n; from += 4096) {
        int64_t to = from + 4096 < n ? from + 4096 : n;
        uint16_t low = 0;
        for (int64_t i = from; i < to; i++) { low |= src[2 * i]; dst[i] = src[2 * i + 1]; }
        if (low) return NULL;
    }
    a->halves -= (size_t)n * 2 + 256;
    return arena_take(a, (size_t)n * 2);
}

// Load a 2D matrix: 100% ZERO-COPY directly from the mapped GGUF file in ANY of the 20 GGML formats (but see halve_f32).
// Never re-quantizes, never degrades quality, never bloats RAM.
static const uint8_t *load_mat(const gfile *f, arena *a, model *m, const char *name,
                               int64_t cols, int64_t rows, int req, uint8_t *out_type, int *has_other) {
    int64_t t = 0;
    const uint8_t *raw = find_raw(f, name, cols, rows, req, &t);
    if (!raw) { *out_type = TYPE_Q8_0; return NULL; }
    const uint8_t *half = t == TYPE_F32 ? halve_f32(a, raw, cols * rows) : NULL;
    if (half) t = TYPE_BF16;
    int bt = is_bare_tile(t);
    int64_t phys_rows = bt ? ((rows + 31) & ~31) : rows;
    int64_t bytes = bare_type_row_bytes(t, cols) * phys_rows;
    if (!half && raw < m->lo) m->lo = raw;
    if (!half && raw + bytes > m->hi) m->hi = raw + bytes;
    *out_type = (uint8_t)t;
    if (t != TYPE_Q8_0) m->all_q8 = 0;
    if (t != TYPE_B8) m->all_b8 = 0;
    if (t == TYPE_F32) m->has_f32 = 1;
    if (t == TYPE_VQ2S || t == TYPE_VQ3S) bare_rotated = 1;
    if (t == TYPE_Q8_0 || t == TYPE_B8 || t == TYPE_B16 || t == TYPE_B12) m->no_lo = 0;
    if (!bt && ((rows & 3) || (t != TYPE_Q8_0 && t != TYPE_Q4_0 && t != TYPE_Q4_1 && t != TYPE_Q5_K && t != TYPE_Q4_K)))
        *has_other = 1;
    return half ? half : raw;
}

// Repack the 7 Q8_0 matrices of each layer (for W4 --fast, R4 CPU, or AMX)
extern uint8_t *bare_repack_c(const uint8_t *src, int64_t cols, int64_t rows,
                              void (*fn)(const uint8_t *, size_t, size_t, uint8_t *),
                              int64_t grp_rows, int64_t grp_bytes, int64_t from_r4) __asm__("_bare_repack");

static mlayer *repack_layers(const engine *e, void (*fn)(const uint8_t *, size_t, size_t, uint8_t *),
                             int64_t grp_rows, int64_t blk_bytes) {
    const model *m = (const model *)e->arch;
    mlayer *dst = calloc((size_t)e->n_layer, sizeof(mlayer));
    if (!dst) bare_fail("out of memory", 0, 0);
    int64_t embd = e->n_embd, qd = e->n_head * HEAD_DIM, kvd = e->n_kv * HEAD_DIM, ff = e->n_ff;
    int64_t r4 = e->layers_r4 == e->layers;         // a .bare file
    for (int64_t l = 0; l < e->n_layer; l++) {
        dst[l] = m->layers[l];
        dst[l].q    = bare_repack_c(m->layers[l].q,    embd, qd,   fn, grp_rows, (embd / 32) * blk_bytes, r4);
        dst[l].k    = bare_repack_c(m->layers[l].k,    embd, kvd,  fn, grp_rows, (embd / 32) * blk_bytes, r4);
        dst[l].v    = bare_repack_c(m->layers[l].v,    embd, kvd,  fn, grp_rows, (embd / 32) * blk_bytes, r4);
        dst[l].o    = bare_repack_c(m->layers[l].o,    qd,   embd, fn, grp_rows, (qd   / 32) * blk_bytes, r4);
        dst[l].gate = bare_repack_c(m->layers[l].gate, embd, ff,   fn, grp_rows, (embd / 32) * blk_bytes, r4);
        dst[l].up   = bare_repack_c(m->layers[l].up,   embd, ff,   fn, grp_rows, (embd / 32) * blk_bytes, r4);
        dst[l].down = bare_repack_c(m->layers[l].down, ff,   embd, fn, grp_rows, (ff   / 32) * blk_bytes, r4);
    }
    return dst;
}

static void start_threads(engine *e) {
    if (!e->stages) e->stages = (e->n_layer + 1) * STAGES_PER_LAYER;
    int64_t cbytes = e->stages * COUNTER_SIZE;
    e->closed = cbytes;
    e->counters = bare_alloc((size_t)cbytes * 2);
    int64_t *hc = (int64_t *)((uint8_t *)e->counters + cbytes);
    for (int64_t i = 0; i < cbytes / COUNTER_SIZE; i++) hc[i * (COUNTER_SIZE / 8)] = (int64_t)1 << 30;
    bare_start_c(e);
}

static void detect_helpers(engine *e) {
    int32_t ec = 0, ncpu = 0; size_t sz = sizeof ec;
    if (sysctlbyname("hw.perflevel1.physicalcpu", &ec, &sz, NULL, 0) != 0 || ec <= 0) return;
    sz = sizeof ncpu;
    if (sysctlbyname("hw.physicalcpu", &ncpu, &sz, NULL, 0) == 0 && ncpu > 0) {
        int64_t avail = (int64_t)ncpu - e->n_threads;
        if (avail <= 0) return;
        if (ec > avail) ec = (int32_t)avail;
    }
    e->n_helpers = ec;
}

int model_unread, model_fetch_fd = -1;              // selective fetch state (skips token_embd/unused weights)

typedef struct {
    const uint8_t *src;
    uint16_t *dst;
    int64_t type, n_embd, rb, total_rows, chunk;
} ple_bf16_ctx;

static void ple_bf16_job(void *arg, size_t ci) {
    const ple_bf16_ctx *c = (const ple_bf16_ctx *)arg;
    int64_t r0 = (int64_t)ci * c->chunk;
    int64_t r1 = r0 + c->chunk;
    if (r1 > c->total_rows) r1 = c->total_rows;
    float *tmp = malloc((size_t)c->n_embd * sizeof(float));
    if (!tmp) bare_fail("out of memory", 0, 0);
    for (int64_t r = r0; r < r1; r++) {
        bare_dequant_row(c->type, c->src + r * c->rb, c->n_embd, tmp);
        uint16_t *d = c->dst + r * c->n_embd;
        for (int64_t col = 0; col < c->n_embd; col++) {
            uint32_t u; memcpy(&u, &tmp[col], 4);
            d[col] = (uint16_t)(u >> 16);
        }
    }
    free(tmp);
}

void model_load(engine *e, tokenizer *t, const char *path, int64_t n_ctx, int64_t n_threads, int64_t fast) {
    memset(e, 0, sizeof *e);
    memset(t, 0, sizeof *t);
    t->eos = -1;

    int fd;
    size_t fsz;
    const uint8_t *base = gfile_map(path, &fsz, &fd);
    uint64_t ram = 0; size_t ram_sz = sizeof ram;
    if (sysctlbyname("hw.memsize", &ram, &ram_sz, NULL, 0)) ram = 0;
    model_unread = !model_no_fetch;
    // Defer selective read-ahead until the GGUF tensor directory is parsed (~1-2 ms) so we only
    // fetch actual layer weights [m->lo, m->hi), skipping 0.5-1.2 GB of unused token_embd pages.

    gfile gf = {.base = base, .cur = base, .end = base + fsz, .path = path};
    uint32_t magic = gu32(&gf), ver = gu32(&gf);
    int bare = magic == BARE_MAGIC;                 // unified .bare format (see bare.S)
    if (!bare && magic != GGUF_MAGIC) bare_fail("%s is not a GGUF or .bare/.br file, or was not finished", (int64_t)path, 0);
    if (ver != 2 && ver != 3)
        bare_fail("version %lld of this format is not supported", ver, 0);
    gf.n_tensors = gu64(&gf);
    gf.n_kv = gu64(&gf);
    const uint8_t *kv_start = gf.cur;

    model *m = calloc(1, sizeof *m);
    if (!m) bare_fail("out of memory", 0, 0);
    e->arch = m;
    m->file = base;
    m->file_sz = (int64_t)fsz;
    m->lo = (const uint8_t *)(uintptr_t)-1;
    m->hi = NULL;

    // Pass 1: find general.architecture
    for (uint64_t i = 0; i < gf.n_kv; i++) {
        uint64_t kl; const char *k = gstr(&gf, &kl);
        uint32_t vt = gu32(&gf);
        if (vt == GGUF_STRING && key_eq(k, kl, "general.architecture")) {
            uint64_t vl; const char *v = gstr(&gf, &vl);
            size_t cp = vl < sizeof(m->arch_name) - 1 ? (size_t)vl : sizeof(m->arch_name) - 1;
            memcpy(m->arch_name, v, cp);
            m->arch_name[cp] = 0;
            break;
        }
        gskip(&gf, vt);
    }
    if (!m->arch_name[0]) bare_fail("missing general.architecture in %s", (int64_t)path, 0);

    // Pass 2: read all metadata for <arch>.* and tokenizer.*
    gf.cur = kv_start;
    int64_t align = 32, n_layer = 0, nextn = 0, ctx_max = 0, n_embd = 0, n_ff = 0;
    int64_t n_head = 0, n_kv = 0, key_len = 0, val_len = 0, key_swa = 0, val_swa = 0;
    int64_t rot_dim = 0, rot_swa = 0, window = 0, swa_every = -1, shared_kv = 0, ple = 0, experts = 0;
    int64_t ssm_conv = 0, ssm_state = 0, ssm_groups = 0, ssm_rank = 0, ssm_inner = 0, full_every = 4;
    float rms_eps = -1.0f, rope_base = 10000.0f, rope_swa = 10000.0f;
    rope_scale rsc = {0};
    float cap = 0.0f, attn_cap = 0.0f, embd_scale_meta = 0.0f;
    garr arr_heads = {0}, arr_kvs = {0}, arr_ffs = {0}, arr_swa = {0};
    char tok_model[32] = {0}, tok_pre[32] = {0};
    const char *chat_tpl = NULL; size_t chat_tpl_len = 0;
    int add_space = -1, add_bos = -1;
    int64_t n_types = 0;

    for (uint64_t i = 0; i < gf.n_kv; i++) {
        uint64_t kl; const char *k = gstr(&gf, &kl);
        uint32_t vt = gu32(&gf);
        const char *ar = m->arch_name;

        if (key_eq(k, kl, "general.alignment")) align = gread_int(&gf, vt);
        else if (key_eq(k, kl, "general.sampling.temp")) m->temp = gread_float(&gf, vt);
        else if (key_eq(k, kl, "general.sampling.top_p")) m->top_p = gread_float(&gf, vt);
        else if (key_eq(k, kl, "general.sampling.top_k")) m->top_k = (int32_t)gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "block_count")) n_layer = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "nextn_predict_layers")) nextn = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "context_length")) ctx_max = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "embedding_length")) n_embd = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "embedding_length_scale")) embd_scale_meta = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "feed_forward_length")) {
            if (vt == GGUF_ARRAY) { uint32_t et = gu32(&gf); uint64_t n = gu64(&gf); arr_ffs = (garr){gtake(&gf, n * gscalar_size(et)), n, et}; }
            else n_ff = gread_int(&gf, vt);
        }
        else if (key_arch_eq(k, kl, ar, "attention.head_count")) {
            if (vt == GGUF_ARRAY) { uint32_t et = gu32(&gf); uint64_t n = gu64(&gf); arr_heads = (garr){gtake(&gf, n * gscalar_size(et)), n, et}; }
            else n_head = gread_int(&gf, vt);
        }
        else if (key_arch_eq(k, kl, ar, "attention.head_count_kv")) {
            if (vt == GGUF_ARRAY) { uint32_t et = gu32(&gf); uint64_t n = gu64(&gf); arr_kvs = (garr){gtake(&gf, n * gscalar_size(et)), n, et}; }
            else n_kv = gread_int(&gf, vt);
        }
        else if (key_arch_eq(k, kl, ar, "attention.key_length")) key_len = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "attention.value_length")) val_len = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "attention.key_length_swa")) key_swa = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "attention.value_length_swa")) val_swa = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "attention.layer_norm_rms_epsilon")) rms_eps = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.freq_base")) rope_base = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.freq_base_swa")) rope_swa = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.dimension_count")) rot_dim = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.dimension_count_swa")) rot_swa = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.scaling.type") && vt == GGUF_STRING) {
            uint64_t vl; const char *v = gstr(&gf, &vl);
            if (vl == 6 && !memcmp(v, "linear", 6)) rsc.type = 1;
            else if (vl == 4 && !memcmp(v, "yarn", 4)) rsc.type = 2;
        }
        else if (key_arch_eq(k, kl, ar, "rope.scaling.factor")) rsc.factor = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.scaling.original_context_length")) rsc.orig_ctx = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.scaling.yarn_beta_fast")) rsc.beta_fast = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.scaling.yarn_beta_slow")) rsc.beta_slow = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.scaling.yarn_log_multiplier")) rsc.log_mult = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "rope.scaling.attn_factor")) rsc.attn_factor = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "attention.sliding_window")) window = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "attention.sliding_window_pattern") && vt == GGUF_ARRAY) {
            uint32_t et = gu32(&gf); uint64_t n = gu64(&gf);
            arr_swa = (garr){gtake(&gf, n * gscalar_size(et)), n, et};
        }
        else if (key_arch_eq(k, kl, ar, "attention.sliding_window_pattern")) swa_every = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "attention.shared_kv_layers")) shared_kv = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "embedding_length_per_layer_input")) ple = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "final_logit_softcapping")) cap = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "attn_logit_softcapping")) attn_cap = gread_float(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "expert_count")) experts = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "ssm.conv_kernel")) ssm_conv = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "ssm.state_size")) ssm_state = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "ssm.group_count")) ssm_groups = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "ssm.time_step_rank")) ssm_rank = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "ssm.inner_size")) ssm_inner = gread_int(&gf, vt);
        else if (key_arch_eq(k, kl, ar, "full_attention_interval")) full_every = gread_int(&gf, vt);
        else if (key_eq(k, kl, "tokenizer.ggml.model") && vt == GGUF_STRING) {
            uint64_t vl; const char *v = gstr(&gf, &vl);
            size_t cp = vl < sizeof(tok_model) - 1 ? (size_t)vl : sizeof(tok_model) - 1;
            memcpy(tok_model, v, cp); tok_model[cp] = 0;
        }
        else if (key_eq(k, kl, "tokenizer.ggml.pre") && vt == GGUF_STRING) {
            uint64_t vl; const char *v = gstr(&gf, &vl);
            size_t cp = vl < sizeof(tok_pre) - 1 ? (size_t)vl : sizeof(tok_pre) - 1;
            memcpy(tok_pre, v, cp); tok_pre[cp] = 0;
        }
        else if (key_eq(k, kl, "tokenizer.chat_template") && vt == GGUF_STRING) {
            uint64_t vl; chat_tpl = gstr(&gf, &vl); chat_tpl_len = (size_t)vl;
        }
        else if (key_eq(k, kl, "tokenizer.ggml.eos_token_id")) t->eos = (int32_t)gread_int(&gf, vt);
        else if (key_eq(k, kl, "tokenizer.ggml.bos_token_id")) t->bos = (int32_t)gread_int(&gf, vt);
        else if (key_eq(k, kl, "tokenizer.ggml.eot_token_id")) m->end_ids[0] = (int32_t)gread_int(&gf, vt);
        else if (key_eq(k, kl, "tokenizer.ggml.eom_token_id")) m->end_ids[1] = (int32_t)gread_int(&gf, vt);
        else if (key_eq(k, kl, "tokenizer.ggml.add_bos_token")) add_bos = (int)gread_int(&gf, vt);
        else if (key_eq(k, kl, "tokenizer.ggml.add_space_prefix")) add_space = (int)gread_int(&gf, vt);
        else if (key_eq(k, kl, "tokenizer.ggml.tokens") && vt == GGUF_ARRAY) {
            uint32_t et = gu32(&gf); uint64_t n = gu64(&gf);
            if (et != GGUF_STRING) bare_fail("corrupt vocabulary", 0, 0);
            struct { const char *s; uint64_t len; } *toks = malloc((size_t)n * sizeof *toks);
            if (!toks) bare_fail("out of memory", 0, 0);
            for (uint64_t j = 0; j < n; j++) toks[j].s = gstr(&gf, &toks[j].len);
            t->tokens = (const void *)toks;
            t->n_tokens = (int64_t)n;
        }
        else if (key_eq(k, kl, "tokenizer.ggml.merges") && vt == GGUF_ARRAY) {
            uint32_t et = gu32(&gf); uint64_t n = gu64(&gf);
            if (et != GGUF_STRING) bare_fail("corrupt merges", 0, 0);
            t->n_merges = (int64_t)n;
            t->merges = gf.cur;
            for (uint64_t j = 0; j < n; j++) { uint64_t sl; gstr(&gf, &sl); }
        }
        else if (key_eq(k, kl, "tokenizer.ggml.token_type") && vt == GGUF_ARRAY) {
            uint32_t et = gu32(&gf); uint64_t n = gu64(&gf);
            if (et != GGUF_I32) { gtake(&gf, n * gscalar_size(et)); }
            else { t->types = (const int32_t *)gtake(&gf, n * 4); n_types = (int64_t)n; }
        }
        else if (key_eq(k, kl, "tokenizer.ggml.scores") && vt == GGUF_ARRAY) {
            uint32_t et = gu32(&gf); uint64_t n = gu64(&gf);
            if (et == GGUF_F32) t->scores = (const float *)gtake(&gf, n * 4);
            else gtake(&gf, n * gscalar_size(et));
        }
        else gskip(&gf, vt);
    }

    // Read tensor directory
    if (gf.n_tensors > (uint64_t)(gf.end - gf.cur) / 24) bare_fail("truncated GGUF file", 0, 0);
    gf.tensors = malloc((size_t)gf.n_tensors * sizeof(gtensor));
    if (!gf.tensors) bare_fail("out of memory", 0, 0);
    for (uint64_t i = 0; i < gf.n_tensors; i++) {
        gf.tensors[i].name = gstr(&gf, &gf.tensors[i].len);
        uint32_t nd = gu32(&gf);
        if (nd > 4) bare_fail("corrupt tensor directory", 0, 0);
        for (int d = 0; d < 4; d++) gf.tensors[i].dims[d] = 1;
        for (uint32_t d = 0; d < nd; d++) gf.tensors[i].dims[d] = gu64(&gf);
        gf.tensors[i].type = gu32(&gf);
        gf.tensors[i].off = gu64(&gf);
    }
    if (align < 8 || (align & 7)) bare_fail("corrupt GGUF alignment", 0, 0);
    uint64_t data_off = ((uint64_t)(gf.cur - gf.base) + (uint64_t)align - 1) / (uint64_t)align * (uint64_t)align;
    if (data_off > (uint64_t)(gf.end - gf.base)) bare_fail("truncated GGUF file", 0, 0);
    gf.data = gf.base + data_off;

    // Validate core dimensions
    const archdef *own = arch_choose(m->arch_name, experts > 0, &gf, n_ctx);     // it has its own pass, in src/arch
    if (experts > 0 && !own) bare_fail("mixture-of-experts models (%s) are not supported yet", (int64_t)m->arch_name, 0);
    if (!own && (!t->tokens || t->n_tokens < 64)) bare_fail("unsupported or missing tokenizer", 0, 0);
    if (n_types && n_types != t->n_tokens) bare_fail("corrupt tokenizer token_type array", 0, 0);
    n_layer -= nextn;
    if (n_layer < 1 || n_layer > 1024) bare_fail("unsupported layer count %lld", n_layer, 0);
    if (n_embd < 64 || n_embd > 65536 || (n_embd & 31)) bare_fail("unsupported embedding size %lld", n_embd, 0);
    if (ctx_max <= 0) ctx_max = 4096;
    if (n_ctx < 1 || n_ctx > ctx_max) bare_fail("the context must be between 1 and %lld", ctx_max, 0);

    // Tokenizer configuration
    int is_sp = !strcmp(tok_model, "gemma4") || !strcmp(tok_model, "llama");
    int with_bos = is_sp;
    if (own && !t->tokens) {}                       // the small models of the tests have no vocabulary
    else if (is_sp) {
        if (add_space < 0) add_space = strcmp(tok_model, "gemma4") != 0 ? 1 : 0;
        tokenizer_use_sp(t, add_space);
    } else {
        if (!t->merges) bare_fail("missing BPE merges in tokenizer", 0, 0);
        t->marks = split_rule(tok_pre, &t->whole, &with_bos);
    }
    if (t->tokens) split_added(t);
    m->add_bos = add_bos >= 0 ? add_bos : with_bos;

    if (own) {
        m->dir = malloc(sizeof gf);
        if (!m->dir) bare_fail("out of memory", 0, 0);
        memcpy(m->dir, &gf, sizeof gf);
        if (screen_fetch_fd >= 0) { close(screen_fetch_fd); screen_fetch_fd = -1; }
        if (t->tokens && fd >= 0) screen_fetch_fd = dup(fd);
        model_fetch_fd = (!model_no_fetch && ram) ? fd : -1;
        if (fd >= 0 && model_fetch_fd < 0) close(fd);
        arch_load(e, t, m->dir, own, n_ctx, n_threads);
        if (model_fetch_fd >= 0) { close(model_fetch_fd); model_fetch_fd = -1; }
        detect_helpers(e);
        e->scratch = bare_alloc((size_t)e->scratch_sz * (size_t)(n_threads + e->n_helpers));
        start_threads(e);
        m->chat_tpl = chat_tpl; m->chat_tpl_len = chat_tpl_len;
        if (t->tokens) model_screen_start(e);
        if (screen_fetch_fd >= 0) { close(screen_fetch_fd); screen_fetch_fd = -1; }
        if (!model_background) bare_fetch_wait();
        return;
    }

    // Architecture conventions
    int is_gemma4 = !strcmp(m->arch_name, "gemma4");
    int is_gemma  = !strncmp(m->arch_name, "gemma", 5);
    int is_qwen35 = !strcmp(m->arch_name, "qwen35");
    if (rms_eps <= 0.0f) rms_eps = (is_gemma || !strncmp(m->arch_name, "qwen", 4)) ? 1e-6f : 1e-5f;
    m->rms_eps = rms_eps;
    // Most files of Gemma 2 and 3 do not say which layers see everything: every second and every sixth one
    int is_gemma2 = !strcmp(m->arch_name, "gemma2"), is_gemma3 = !strcmp(m->arch_name, "gemma3");
    if (is_gemma2 && window <= 0) window = 4096;
    if (swa_every < 0 && (is_gemma2 || is_gemma3)) swa_every = is_gemma2 ? 2 : 6;
    int wide_scale = (is_gemma2 && n_layer == 46) || (is_gemma3 && n_layer == 62);       // the 27B models scale by n_embd / n_head
    m->act = is_gemma ? ACT_GEGLU : ACT_SWIGLU;
    m->embd_scale = embd_scale_meta > 0.0f ? embd_scale_meta : (is_gemma ? sqrtf((float)n_embd) : 1.0f);
    m->cap = cap;
    m->attn_cap = attn_cap;
    m->screen_bits = (is_gemma4 || cap > 0.0f) ? 4 : 2;
    m->rope_type = ROPE_NEOX;
    static const char *const pairs[] = {"llama", "mistral", "mistral3", "internlm2", "baichuan", "xverse", "chatglm", "smollm3", "moshi", "maincoder", "glm4"};
    for (size_t i = 0; i < sizeof pairs / sizeof *pairs; i++) if (!strcmp(m->arch_name, pairs[i])) m->rope_type = ROPE_NORM;
    if (!strcmp(m->arch_name, "gemma3n"))
        bare_fail("gemma3n is not supported: its layers work on four streams at once (AltUp) and have a second branch beside attention (LAuReL)", 0, 0);
    if (!strcmp(m->arch_name, "baichuan") && n_layer != 32)
        bare_fail("baichuan with %lld layers has no RoPE (13B: ALiBi); only the 7B model with 32 layers is supported", n_layer, 0);
    int still = !strcmp(m->arch_name, "smollm3") ? 4 : 0;          // one layer in four does not turn its queries and keys

    // GDN metadata (Qwen3.5)
    int has_gdn = is_qwen35 || ssm_state > 0;
    if (has_gdn && !is_qwen35) bare_fail("%s models are not supported yet: they have state-space (Mamba) layers", (int64_t)m->arch_name, 0);
    if (has_gdn) {
        if (ssm_conv && ssm_conv != 4) bare_fail("unsupported convolution size %lld", ssm_conv, 0);
        if (ssm_state && ssm_state != GDN_DIM) bare_fail("unsupported state size %lld", ssm_state, 0);
        if (ssm_groups < 1 || ssm_rank < 1 || ssm_rank % ssm_groups) bare_fail("unsupported GDN head counts", 0, 0);
        if (ssm_inner && ssm_inner != ssm_rank * GDN_DIM) bare_fail("unsupported GDN inner size", 0, 0);
        m->gdn_kh = ssm_groups;
        m->gdn_vh = ssm_rank;
        m->gdn_ch = (2 * ssm_groups + ssm_rank) * GDN_DIM;
        m->gdn_inner = ssm_rank * GDN_DIM;
        if (full_every < 2) full_every = 4;
    }

    // Per-layer embeddings (Gemma 4 E2B / E4B)
    m->ple = ple;
    m->ple_total = ple * n_layer;
    if (ple > 0) {
        m->ple_a = sqrtf((float)ple * 0.5f);
        m->ple_b = sqrtf(0.5f);
    }
    if (shared_kv >= n_layer) bare_fail("invalid shared_kv_layers", 0, 0);
    m->n_own = n_layer - shared_kv;

    // Default head sizes
    int64_t def_head = key_len > 0 ? key_len : (n_head > 0 ? n_embd / n_head : 128);
    if (val_len > 0 && val_len != def_head) bare_fail("unsupported asymmetric key/value head size", 0, 0);
    int64_t def_rot = rot_dim > 0 ? rot_dim : def_head;
    int64_t swa_head = key_swa > 0 ? key_swa : def_head;
    if (val_swa > 0 && val_swa != swa_head) bare_fail("unsupported asymmetric SWA key/value head size", 0, 0);
    int64_t swa_rot = rot_swa > 0 ? rot_swa : swa_head;

    // Engine core fields
    e->n_layer = n_layer;
    e->n_embd = n_embd;
    e->n_vocab = t->n_tokens;
    e->n_ctx = n_ctx;
    e->n_threads = n_threads;

    // Build layer specs (dimensions & kinds) before loading tensors
    m->layers = calloc((size_t)n_layer, sizeof(mlayer));
    if (!m->layers) bare_fail("out of memory", 0, 0);
    e->layers = (const struct layer *)m->layers;

    int64_t max_w = n_embd;
    if (m->ple_total > max_w) max_w = m->ple_total;
    int any_swa = 0;

    for (int64_t l = 0; l < n_layer; l++) {
        mlayer *ml = &m->layers[l];
        char nm[64];
        snprintf(nm, sizeof nm, "blk.%lld.ssm_a", l);
        int is_rec = has_gdn && (find_tensor(&gf, nm) != NULL || ((l + 1) % full_every != 0));
        ml->kind = is_rec ? LAYER_GDN : LAYER_ATTN;
        if (is_rec) { ml->index = m->n_rec++; }
        ml->own = (l < m->n_own) ? 1 : 0;

        int is_swa = has_window(&arr_swa, swa_every, window, l, n_layer) && (arr_swa.data || !is_rec);
        if (is_swa) any_swa = 1;
        ml->head = is_swa ? swa_head : def_head;
        ml->rot  = is_swa ? swa_rot  : def_rot;
        if (!is_rec && (ml->head < 32 || (ml->head & 31))) bare_fail("unsupported head size %lld", ml->head, 0);
        ml->n_head = per_layer_i64(&arr_heads, n_head, l, n_layer);
        ml->n_kv   = per_layer_i64(&arr_kvs, n_kv > 0 ? n_kv : ml->n_head, l, n_layer);
        ml->ff     = per_layer_i64(&arr_ffs, n_ff, l, n_layer);
        if (ml->n_head < 1 || ml->n_kv < 1 || ml->n_head % ml->n_kv) bare_fail("unsupported head counts", 0, 0);
        if (ml->ff < 64 || (ml->ff & 31)) bare_fail("unsupported FFN width %lld", ml->ff, 0);
        if (l == 0) { e->n_head = ml->n_head; e->n_kv = ml->n_kv; e->n_ff = ml->ff; }

        if (is_swa && window > 0) {
            ml->window = window;
            ml->ring = window + GPU_BATCH < n_ctx ? window + GPU_BATCH : n_ctx;
        } else {
            ml->window = n_ctx;
            ml->ring = n_ctx;
        }
        ml->scale = 1.0f;
        ml->attn_scale = is_gemma4 ? 1.0f : (1.0f / sqrtf((float)(wide_scale ? n_embd / ml->n_head : ml->head)));

        int64_t qd = ml->n_head * ml->head, kvd = ml->n_kv * ml->head;
        if (!is_rec) {
            snprintf(nm, sizeof nm, "blk.%lld.attn_q.weight", l);
            const gtensor *qt = find_tensor(&gf, nm);
            if (qt && (int64_t)qt->dims[1] == 2 * qd) ml->flags |= MLF_ATTN_GATE;
            if (is_gemma4) ml->flags |= MLF_V_NORM;
            if (qd > m->qmax) m->qmax = qd;
            if ((ml->flags & MLF_ATTN_GATE) && 2 * qd > max_w) max_w = 2 * qd;
            if (qd > max_w) max_w = qd;
            if (2 * kvd > max_w) max_w = 2 * kvd;
        } else {
            int64_t gdn_b = m->gdn_inner + ((m->gdn_vh + 63) & ~63) * 2;
            if (m->gdn_ch > max_w) max_w = m->gdn_ch;
            if (gdn_b > max_w) max_w = gdn_b;
        }
        if (ml->ff > max_w) max_w = ml->ff;
    }
    max_w = (max_w + 127) & ~127;
    e->width = max_w;

    // Arena only holds F32 norm/bias vectors (tiny: ~1-2 MB even for a 12B model!) and the matrices of halve_f32
    // Every other 2D weight matrix stays 100% ZERO-COPY inside the mapped GGUF file in its native GGML format!
    // Simultaneously find the byte range [blk_lo, blk_hi) of all blk.* tensors so we can launch selective
    // parallel read-ahead BEFORE load_vec() touches scattered norm pages across a cold file.
    size_t halves = 0;
    size_t vec_bytes = (size_t)n_embd * 4 + (size_t)ple * 4 + 65536;
    const uint8_t *blk_lo = (const uint8_t *)(uintptr_t)-1, *blk_hi = NULL;
    for (uint64_t i = 0; i < gf.n_tensors; i++) {
        const gtensor *gt = &gf.tensors[i];
        if (gt->len < 4 || memcmp(gt->name, "blk.", 4) != 0) continue;
        if (gt->dims[1] == 1 || (gt->dims[0] == 4 && strstr(gt->name, "conv1d")))
            vec_bytes += (size_t)gt->dims[0] * (size_t)gt->dims[1] * 4 + 256;
        else if (gt->type == TYPE_F32)
            halves += (size_t)gt->dims[0] * (size_t)gt->dims[1] * 2 + 256;
        int64_t rb = bare_type_row_bytes(gt->type, (int64_t)gt->dims[0]);
        if (rb > 0) {
            uint64_t phys_rows = is_bare_tile(gt->type) ? (((uint64_t)gt->dims[1] + 31) & ~(uint64_t)31) : (uint64_t)gt->dims[1];
            const uint8_t *t0 = gf.data + gt->off, *t1 = t0 + (uint64_t)rb * phys_rows;
            if (t1 <= gf.end) {
                if (t0 < blk_lo) blk_lo = t0;
                if (t1 > blk_hi) blk_hi = t1;
            }
        }
    }
    if (screen_fetch_fd >= 0) { close(screen_fetch_fd); screen_fetch_fd = -1; }
    if (fd >= 0) screen_fetch_fd = dup(fd);
    if (!model_no_fetch && blk_hi && blk_lo < blk_hi) {
        size_t lo_off = (size_t)(blk_lo - base);
        size_t span = (size_t)(blk_hi - blk_lo);
        if (fd >= 0 && ram && span <= ram / 4 * 3) {
            bare_fetch_range(fd, base, lo_off, span);
            fd = -1;
            model_unread = 0;
        } else {
            if (fd >= 0) { close(fd); fd = -1; }
            uintptr_t p0 = (uintptr_t)blk_lo & ~(uintptr_t)16383u;
            uintptr_t p1 = ((uintptr_t)blk_hi + 16383u) & ~(uintptr_t)16383u;
            if (p1 > p0) madvise((void *)p0, p1 - p0, MADV_WILLNEED);
        }
    } else if (fd >= 0) {
        close(fd);
        fd = -1;
    }
    if (halves > ram / 4) halves = 0;
    vec_bytes += halves;                            // pages that are not used take no memory
    size_t arena_cap = ((vec_bytes + (4 << 20)) + 16383) & ~(size_t)16383;
    arena ar = {.base = bare_alloc(arena_cap), .cap = arena_cap, .halves = halves};
    ar.cur = ar.base;
    m->arena = ar.base;
    m->all_q8 = 1;
    m->all_b8 = 1;
    m->no_lo = 1;
    m->is_bare = bare;
    int has_other = 0;

    // Load all layer tensors (zero-copy native quant for every 2D matrix!)
    for (int64_t l = 0; l < n_layer; l++) {
        mlayer *ml = &m->layers[l];
        char nm[64];

        snprintf(nm, sizeof nm, "blk.%lld.attn_norm.weight", l);
        ml->attn_norm = load_vec(&gf, &ar, nm, n_embd, 1, 1);

        // Distinguish Gemma-style (ffn_norm + post_attention_norm) vs Qwen3.5-style (post_attention_norm IS ffn_norm)
        snprintf(nm, sizeof nm, "blk.%lld.ffn_norm.weight", l);
        if (find_tensor(&gf, nm)) {
            ml->ffn_norm = load_vec(&gf, &ar, nm, n_embd, 1, 1);
            snprintf(nm, sizeof nm, "blk.%lld.post_attention_norm.weight", l);
            ml->attn_post = load_vec(&gf, &ar, nm, n_embd, 1, 0);
            snprintf(nm, sizeof nm, "blk.%lld.post_ffw_norm.weight", l);
            ml->ffn_post = load_vec(&gf, &ar, nm, n_embd, 1, 0);
            if (ml->attn_post || ml->ffn_post) ml->flags |= MLF_HAS_POST;
        } else {
            snprintf(nm, sizeof nm, "blk.%lld.post_attention_norm.weight", l);
            ml->ffn_norm = load_vec(&gf, &ar, nm, n_embd, 1, 1);
        }

        // MLP matrices (separate gate + up, or fused ffn_gate_up)
        snprintf(nm, sizeof nm, "blk.%lld.ffn_gate.weight", l);
        if (find_tensor(&gf, nm)) {
            ml->gate = load_mat(&gf, &ar, m, nm, n_embd, ml->ff, 1, &ml->types[MB_GATE], &has_other);
            snprintf(nm, sizeof nm, "blk.%lld.ffn_up.weight", l);
            ml->up = load_mat(&gf, &ar, m, nm, n_embd, ml->ff, 1, &ml->types[MB_UP], &has_other);
        } else {
            snprintf(nm, sizeof nm, "blk.%lld.ffn_up.weight", l);
            const gtensor *gu = find_tensor(&gf, nm);
            if (!gu) { snprintf(nm, sizeof nm, "blk.%lld.ffn_gate_up.weight", l); gu = find_tensor(&gf, nm); }
            if (!gu) bare_fail("missing FFN gate/up weights at layer %lld", l, 0);
            uint8_t gt_t = 0;
            const uint8_t *both = load_mat(&gf, &ar, m, nm, n_embd, 2 * ml->ff, 1, &gt_t, &has_other);
            int64_t rb = bare_type_row_bytes(gt_t, n_embd);
            ml->gate = both;
            ml->up = both + ml->ff * rb;
            ml->types[MB_GATE] = ml->types[MB_UP] = gt_t;
        }
        snprintf(nm, sizeof nm, "blk.%lld.ffn_down.weight", l);
        ml->down = load_mat(&gf, &ar, m, nm, ml->ff, n_embd, 1, &ml->types[MB_DOWN], &has_other);

        if (ml->kind == LAYER_GDN) {
            snprintf(nm, sizeof nm, "blk.%lld.attn_qkv.weight", l);
            ml->q = load_mat(&gf, &ar, m, nm, n_embd, m->gdn_ch, 1, &ml->types[MB_Q], &has_other);
            snprintf(nm, sizeof nm, "blk.%lld.attn_gate.weight", l);
            ml->k = load_mat(&gf, &ar, m, nm, n_embd, m->gdn_inner, 1, &ml->types[MB_K], &has_other);
            snprintf(nm, sizeof nm, "blk.%lld.ssm_alpha.weight", l);
            ml->v = load_mat(&gf, &ar, m, nm, n_embd, m->gdn_vh, 1, &ml->types[MB_V], &has_other);
            snprintf(nm, sizeof nm, "blk.%lld.ssm_beta.weight", l);
            ml->ple_gate = load_mat(&gf, &ar, m, nm, n_embd, m->gdn_vh, 1, &ml->types[MB_PLE_GATE], &has_other);
            snprintf(nm, sizeof nm, "blk.%lld.ssm_out.weight", l);
            ml->o = load_mat(&gf, &ar, m, nm, m->gdn_inner, n_embd, 1, &ml->types[MB_O], &has_other);
            snprintf(nm, sizeof nm, "blk.%lld.ssm_conv1d.weight", l);
            ml->q_norm = load_vec(&gf, &ar, nm, 4, m->gdn_ch, 1);
            snprintf(nm, sizeof nm, "blk.%lld.ssm_dt.bias", l);
            ml->k_norm = load_vec(&gf, &ar, nm, m->gdn_vh, 1, 1);
            snprintf(nm, sizeof nm, "blk.%lld.ssm_a", l);
            ml->ple_post = load_vec(&gf, &ar, nm, m->gdn_vh, 1, 1);
            snprintf(nm, sizeof nm, "blk.%lld.ssm_norm.weight", l);
            ml->gdn_norm = load_vec(&gf, &ar, nm, GDN_DIM, 1, 1);
        } else {
            int64_t qd = ml->n_head * ml->head, kvd = ml->n_kv * ml->head;
            int64_t q_rows = (ml->flags & MLF_ATTN_GATE) ? 2 * qd : qd;
            snprintf(nm, sizeof nm, "blk.%lld.attn_q.weight", l);
            if (find_tensor(&gf, nm)) {
                ml->q = load_mat(&gf, &ar, m, nm, n_embd, q_rows, 1, &ml->types[MB_Q], &has_other);
                if (ml->own) {
                    snprintf(nm, sizeof nm, "blk.%lld.attn_k.weight", l);
                    ml->k = load_mat(&gf, &ar, m, nm, n_embd, kvd, 1, &ml->types[MB_K], &has_other);
                    snprintf(nm, sizeof nm, "blk.%lld.attn_v.weight", l);
                    ml->v = load_mat(&gf, &ar, m, nm, n_embd, kvd, 0, &ml->types[MB_V], &has_other);
                    if (!ml->v) { ml->v = ml->k; ml->flags |= MLF_K_IS_V; ml->types[MB_V] = ml->types[MB_K]; }
                }
            } else {
                // Fused QKV (e.g. Phi-3 / InternLM2)
                snprintf(nm, sizeof nm, "blk.%lld.attn_qkv.weight", l);
                uint8_t qt_t = 0;
                const uint8_t *qkv = load_mat(&gf, &ar, m, nm, n_embd, qd + 2 * kvd, 1, &qt_t, &has_other);
                int64_t rb = bare_type_row_bytes(qt_t, n_embd);
                ml->q = qkv; ml->k = qkv + qd * rb; ml->v = ml->k + kvd * rb;
                ml->types[MB_Q] = ml->types[MB_K] = ml->types[MB_V] = qt_t;
            }
            snprintf(nm, sizeof nm, "blk.%lld.attn_output.weight", l);
            ml->o = load_mat(&gf, &ar, m, nm, qd, n_embd, 1, &ml->types[MB_O], &has_other);

            snprintf(nm, sizeof nm, "blk.%lld.attn_q_norm.weight", l);
            ml->q_norm = load_vec(&gf, &ar, nm, ml->head, 1, 0);
            if (ml->own) {
                snprintf(nm, sizeof nm, "blk.%lld.attn_k_norm.weight", l);
                ml->k_norm = load_vec(&gf, &ar, nm, ml->head, 1, 0);
            }
            // Optional biases (Qwen2 / Qwen2.5 / Phi)
            snprintf(nm, sizeof nm, "blk.%lld.attn_q.bias", l); ml->q_bias = load_vec(&gf, &ar, nm, q_rows, 1, 0);
            snprintf(nm, sizeof nm, "blk.%lld.attn_k.bias", l); ml->k_bias = load_vec(&gf, &ar, nm, kvd, 1, 0);
            snprintf(nm, sizeof nm, "blk.%lld.attn_v.bias", l); ml->v_bias = load_vec(&gf, &ar, nm, kvd, 1, 0);
            snprintf(nm, sizeof nm, "blk.%lld.attn_output.bias", l); ml->o_bias = load_vec(&gf, &ar, nm, n_embd, 1, 0);
        }

        // Optional PLE per-layer weights (Gemma 4 E2B/E4B)
        if (ple > 0) {
            snprintf(nm, sizeof nm, "blk.%lld.inp_gate.weight", l);
            ml->ple_gate = load_mat(&gf, &ar, m, nm, n_embd, ple, 1, &ml->types[MB_PLE_GATE], &has_other);
            snprintf(nm, sizeof nm, "blk.%lld.proj.weight", l);
            ml->ple_proj = load_mat(&gf, &ar, m, nm, ple, n_embd, 1, &ml->types[MB_PLE_PROJ], &has_other);
            snprintf(nm, sizeof nm, "blk.%lld.post_norm.weight", l);
            ml->ple_post = load_vec(&gf, &ar, nm, n_embd, 1, 1);
        }
        snprintf(nm, sizeof nm, "blk.%lld.layer_output_scale.weight", l);
        const float *sc = load_vec(&gf, &ar, nm, 1, 1, 0);
        if (sc) ml->scale = sc[0];
    }

    if (!m->hi) m->lo = NULL;
    if (fd >= 0) { close(fd); fd = -1; }

    // Global tensors (embeddings & output stay in place in ANY GGML quant format!)
    e->out_norm = load_vec(&gf, &ar, "output_norm.weight", n_embd, 1, 1);
    e->embd = find_raw(&gf, "token_embd.weight", n_embd, e->n_vocab, 1, &e->embd_type);
    e->output = find_raw(&gf, "output.weight", n_embd, e->n_vocab, 0, &e->out_type);
    if (!e->output) { e->output = e->embd; e->out_type = e->embd_type; }
    if (e->out_type != TYPE_Q8_0 || (e->n_vocab & 3)) e->rows4 = bare_rows4;

    const float *rope_freqs = load_vec(&gf, &ar, "rope_freqs.weight", def_rot / 2, 1, 0);
    if (ple > 0) {
        m->ple_embd = find_raw(&gf, "per_layer_token_embd.weight", m->ple_total, e->n_vocab, 1, &m->ple_embd_t);
        m->ple_file = find_raw(&gf, "per_layer_model_proj.weight", n_embd, m->ple_total, 1, &m->ple_file_t);
        if (m->ple_file_t != TYPE_BF16) {
            uint16_t *bf = bare_alloc((size_t)m->ple_total * (size_t)n_embd * 2);
            int64_t rb = bare_type_row_bytes(m->ple_file_t, n_embd);
            int64_t chunk = (m->ple_total + 31) / 32;
            if (chunk < 64) chunk = 64;
            size_t n_chunks = (size_t)((m->ple_total + chunk - 1) / chunk);
            ple_bf16_ctx pc = {m->ple_file, bf, m->ple_file_t, n_embd, rb, m->ple_total, chunk};
            dispatch_apply_f(n_chunks, DISPATCH_APPLY_AUTO, &pc, ple_bf16_job);
            m->ple_file = (const uint8_t *)bf;
            m->ple_file_t = TYPE_BF16;
        }
        m->ple_norm = load_vec(&gf, &ar, "per_layer_proj_norm.weight", ple, 1, 1);
    }
    m->arena_sz = (int64_t)(ar.cur - ar.base);

    // RoPE tables
    if (rsc.orig_ctx <= 0) rsc.orig_ctx = ctx_max;
    if (!rope_freqs)                                                // phi3: one table for short contexts, one for long ones
        rope_freqs = load_vec(&gf, &ar, n_ctx > rsc.orig_ctx ? "rope_factors_long.weight" : "rope_factors_short.weight", def_rot / 2, 1, 0);
    m->rope_main = bare_build_rope(n_ctx, def_rot, rope_base, rope_freqs, &rsc);
    m->rope_main_sz = n_ctx * def_rot * 4;
    if (rsc.type != 2 && rsc.attn_factor > 0) for (int64_t i = 0; i < n_ctx * def_rot; i++) m->rope_main[i] *= rsc.attn_factor;
    e->rope = m->rope_main;
    if (any_swa && (swa_rot != def_rot || swa_head != def_head || rope_swa != rope_base || rope_freqs != NULL || rsc.type != 0)) {
        m->rope_swa = bare_build_rope(n_ctx, swa_rot, rope_swa, NULL, NULL);
        m->rope_swa_sz = n_ctx * swa_rot * 4;
    }
    if (still) {                                                    // the second table with angles of zero
        float *never = malloc((size_t)def_rot * 2);
        if (!never) bare_fail("out of memory", 0, 0);
        for (int64_t i = 0; i < def_rot / 2; i++) never[i] = INFINITY;
        m->rope_swa = bare_build_rope(n_ctx, def_rot, rope_base, never, NULL);
        m->rope_swa_sz = n_ctx * def_rot * 4;
        free(never);
    }

    // Unified KV cache pool
    int64_t kv_off = 0;
    for (int64_t l = 0; l < n_layer; l++) {
        mlayer *ml = &m->layers[l];
        if (ml->kind != LAYER_ATTN) continue;
        int is_swa = has_window(&arr_swa, swa_every, window, l, n_layer);
        ml->rope = still ? (l + 1) % still ? m->rope_main : m->rope_swa : (is_swa && m->rope_swa) ? m->rope_swa : m->rope_main;
        if (ml->own) {
            int64_t one = ml->n_kv * ml->ring * ml->head * 2;
            ml->kc = (__fp16 *)(uintptr_t)kv_off; kv_off += one;
            ml->vc = (__fp16 *)(uintptr_t)kv_off; kv_off += one;
        } else {
            // Borrow from the last owning layer of the same SWA/global kind
            int64_t src_l = -1;
            for (int64_t p = m->n_own - 1; p >= 0; p--) {
                int p_swa = has_window(&arr_swa, swa_every, window, p, n_layer);
                if (m->layers[p].kind == LAYER_ATTN && p_swa == is_swa) { src_l = p; break; }
            }
            if (src_l < 0 || m->layers[src_l].n_kv != ml->n_kv || m->layers[src_l].head != ml->head)
                bare_fail("unsupported shared KV cache layout", 0, 0);
            ml->kc = m->layers[src_l].kc;
            ml->vc = m->layers[src_l].vc;
        }
    }
    m->kv_bytes = kv_off + CACHE_SPARE;
    m->kv = bare_alloc((size_t)m->kv_bytes);
    e->kcache = m->kv;
    for (int64_t l = 0; l < n_layer; l++) {
        mlayer *ml = &m->layers[l];
        if (ml->kind != LAYER_ATTN) continue;
        ml->kc = (__fp16 *)((uint8_t *)m->kv + (uintptr_t)ml->kc);
        ml->vc = (__fp16 *)((uint8_t *)m->kv + (uintptr_t)ml->vc);
    }

    // Work areas
    e->blockmax = bare_alloc((size_t)((e->n_vocab + 63) / 64) * 4);
    e->logits = bare_alloc((size_t)((e->n_vocab + 63) & ~63) * 4);
    e->x = bare_alloc((size_t)MAX_BATCH * (size_t)n_embd * 4);
    e->y = bare_alloc((size_t)MAX_BATCH * (size_t)n_embd * 4);
    e->h = bare_alloc((size_t)MAX_BATCH * (size_t)e->width * 4);
    e->h2 = bare_alloc((size_t)MAX_BATCH * (size_t)e->width * 4);
    if (m->qmax > 0) e->qh = bare_alloc((size_t)MAX_BATCH * (size_t)m->qmax * 2);
    e->pack = bare_alloc((size_t)PACK_BYTES(e->width));
    e->zeros = bare_alloc((size_t)e->width * 4);
    float *ones = bare_alloc((size_t)e->width * 4);
    for (int64_t i = 0; i < e->width; i++) ones[i] = 1.0f;
    m->ones = ones;
    if (m->n_rec > 0) {
        m->state = bare_alloc((size_t)m->n_rec * (size_t)m->gdn_vh * GDN_STATE + 1);
        m->conv  = bare_alloc((size_t)m->n_rec * 3 * (size_t)m->gdn_ch * 4 + 1);
        m->gb    = bare_alloc((size_t)MAX_BATCH * 2 * (size_t)m->gdn_vh * 4 + 64);
    }
    int any_gate = 0;
    for (int64_t l = 0; l < n_layer; l++) if (m->layers[l].flags & MLF_ATTN_GATE) any_gate = 1;
    if (m->n_rec > 0 || any_gate) m->a = bare_alloc((size_t)MAX_BATCH * (size_t)e->width * 4);
    if (m->ple_total > 0) m->ple_buf = bare_alloc((size_t)MAX_BATCH * (size_t)m->ple_total * 4);
    if (has_other) m->xact = bare_alloc((size_t)MAX_BATCH * (size_t)e->width * 4);

    // Detect fast paths: uniform Q8_0 / B8 standard Transformer (Qwen3) & Gemma 4 (E2B)
    int qwen3_geom = (m->n_rec == 0 && m->ple == 0 && m->n_own == n_layer && m->act == ACT_SWIGLU
                      && m->rope_type == ROPE_NEOX && m->embd_scale == 1.0f && m->cap == 0.0f && m->attn_cap == 0.0f
                      && fabsf(m->rms_eps - 1e-6f) < 1e-9f && (n_embd % 256) == 0 && n_embd <= 2048 && (e->n_ff % 256) == 0);
    for (int64_t l = 0; qwen3_geom && l < n_layer; l++) {
        mlayer *ml = &m->layers[l];
        if (ml->head != 128 || ml->rot != 128 || ml->window != n_ctx || ml->n_head != e->n_head || ml->n_kv != e->n_kv
            || ml->ff != e->n_ff || !ml->q_norm || !ml->k_norm || ml->attn_post || ml->ffn_post
            || ml->q_bias || ml->k_bias || ml->v_bias || ml->o_bias || ml->flags != 0 || ml->scale != 1.0f)
            qwen3_geom = 0;
        if (m->all_b8) {
            int64_t qb = bare_type_row_bytes(TYPE_B8, n_embd) * (ml->n_head * ml->head);
            int64_t kb = bare_type_row_bytes(TYPE_B8, n_embd) * (ml->n_kv * ml->head);
            if (ml->k != ml->q + qb || ml->v != ml->k + kb) qwen3_geom = 0;
        }
    }
    int fq8 = m->all_q8 && qwen3_geom;
    m->fast_q8 = fq8;
    if (m->all_b8 && qwen3_geom) m->all_b8 |= 2;    // zero-copy GPU Mode 1 fused Qwen3 on .bare B8!
    m->dir = malloc(sizeof gf);
    if (!m->dir) bare_fail("out of memory", 0, 0);
    memcpy(m->dir, &gf, sizeof gf);

    int gfused = (is_gemma4 && (m->all_q8 || (m->all_b8 & 1)) && m->n_rec == 0 && (n_embd % 256) == 0);
    for (int64_t l = 0; gfused && l < n_layer; l++) {
        mlayer *ml = &m->layers[l];
        if ((ml->head != 256 && ml->head != 512) || (ml->ff % 256) != 0) gfused = 0;
        if ((m->all_b8 & 1) && ml->own) {
            int64_t qb = bare_type_row_bytes(TYPE_B8, n_embd) * (ml->n_head * ml->head);
            int64_t kb = bare_type_row_bytes(TYPE_B8, n_embd) * (ml->n_kv * ml->head);
            if (ml->k != ml->q + qb) gfused = 0;
            if (!(ml->flags & MLF_K_IS_V) && ml->v != ml->k + kb) gfused = 0;
        }
    }
    m->gemma_fused = gfused;

    // E-core helpers on all models (non-blocking steal + auto-tuned by ask_helpers), plus --fast W4 on fast_q8
    detect_helpers(e);
    if (m->fast_q8 && fast) {
        m->layers4 = repack_layers(e, k_w4_pack, 8, W4_BLOCK);
        e->layers4 = (const struct layer *)m->layers4;
    }

    // Per-thread scratch: a row of floats, after 1 KB that a helper keeps its job in (see engine.S)
    int64_t sc_floats = (n_ctx + 16) * 2;
    if (e->width + 256 > sc_floats) sc_floats = e->width + 256;
    e->scratch_sz = ((sc_floats * 4) + 16383) & ~16383;
    e->scratch = bare_alloc((size_t)e->scratch_sz * (size_t)(n_threads + e->n_helpers));
    e->amx_fp = bare_amx_fp_init(e->width, n_threads);

    e->pass = model_pass;
    start_threads(e);

    // Chat template & sampling defaults (after tokenizer hash table isn't built yet -> defer vocab check to model_setup_chat
    // OR initialize tokenizer right here? Keep tokenizer_init() explicit for existing tests: save chat_tpl pointer!)
    // Store chat_tpl check for Gemma4 empty_thought right now; main.c calls model_setup_chat after tokenizer_init!
    m->chat_tpl = chat_tpl;
    m->chat_tpl_len = chat_tpl_len;
    if (chat_tpl && chat_tpl_len >= 29 && memmem(chat_tpl, chat_tpl_len, "<|channel>thought\\n<channel|>", 29))
        m->empty_thought = 1;
    model_screen_start(e);
    if (screen_fetch_fd >= 0) { close(screen_fetch_fd); screen_fetch_fd = -1; }
    if (!model_background) bare_fetch_wait();       // every pass reads every weight
}

void model_cpu_init(engine *e) {
    model *m = (model *)e->arch;
    if (!m->fast_q8 || e->layers4 || e->layers_r4) return;
    m->layers_r4 = repack_layers(e, k_r4_pack, 4, R4_BLOCK);
    e->layers_r4 = (const struct layer *)m->layers_r4;
}

int64_t model_amx_init(engine *e) {
    model *m = (model *)e->arch;
    if (!m->fast_q8 || !amx_available()) return 0;
    if ((e->n_embd | e->n_ff | (e->n_head * HEAD_DIM) | (e->n_kv * HEAD_DIM)) & 255) return 0;
    if (e->amx_layers) return 1;
    m->layers_amx = repack_layers(e, k_amx_pack, 256, AMX_BLOCK);
    e->amx_work = bare_alloc((size_t)e->width * 512 + AMX_CODES);
    e->amx_tiles = bare_alloc((size_t)e->width * (size_t)e->n_threads * 64);
    e->amx_layers = (const struct layer *)m->layers_amx;
    return 1;
}

static int64_t round_up(int64_t n, int64_t to) { return (n + to - 1) / to * to; }

typedef struct {
    const uint8_t *src;
    int64_t at, bytes, cols, rows, src_type, dst_type;
    const source *from;                             // instead of src
} v2_part;

typedef struct {
    const v2_part *parts;
    int64_t count, head, at, slab_sz, max_unit, n_slabs;
    const uint8_t *h, *in_base;
    int64_t in_size;
    int in_fd, out_fd;
    uint8_t *first_page;
    dispatch_semaphore_t read_sem, write_sem;
    int64_t next_slab;
    int io_err;
} v2_stream;

static int pread_all_at(int fd, uint8_t *buf, size_t len, int64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, buf + done, len - done, (off_t)(off + (int64_t)done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) { errno = EIO; return -1; }
        done += (size_t)n;
    }
    return 0;
}

static int write_all_at(int fd, const uint8_t *buf, size_t len, int64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, buf + done, len - done, (off_t)(off + (int64_t)done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) { errno = EIO; return -1; }
        done += (size_t)n;
    }
    return 0;
}

static void v2_record_err(int *err_out) {
    int zero = 0, e = errno ? errno : EIO;
    __atomic_compare_exchange_n(err_out, &zero, e, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
}

// 4 KiB-aligned F_NOCACHE pread into reusable worker buffer; returns pointer to requested byte offset.
static const uint8_t *v2_read_slice(v2_stream *st, uint8_t **in_buf, size_t *in_cap,
                                    int64_t file_off, int64_t len) {
    int64_t a = file_off & ~4095LL;
    int64_t b = (file_off + len + 4095LL) & ~4095LL;
    if (b > st->in_size) b = st->in_size;
    size_t need = (size_t)(b - a);
    if (need > *in_cap) {
        free(*in_buf);
        size_t alloc_sz = (need + 16383u) & ~(size_t)16383u;
        if (posix_memalign((void **)in_buf, 16384, alloc_sz) != 0) bare_fail("out of memory", 0, 0);
        *in_cap = alloc_sz;
    }
    dispatch_semaphore_wait(st->read_sem, DISPATCH_TIME_FOREVER);
    int rc = pread_all_at(st->in_fd, *in_buf, need, a);
    dispatch_semaphore_signal(st->read_sem);
    if (rc < 0) { v2_record_err(&st->io_err); return NULL; }
    return *in_buf + (file_off - a);
}

static void put_lo4(uint8_t *dst_lo4, int r, const uint8_t q[32]) {
    for (int p = 0; p < 4; p++) for (int k = 0; k < 4; k++)
        dst_lo4[p * 128 + 4 * r + k] = (uint8_t)((q[4 * p + k] & 15u) | ((q[16 + 4 * p + k] & 15u) << 4));
}
static void put_lo2(uint8_t *dst_lo2, int r, const uint8_t q[32]) {
    for (int p = 0; p < 2; p++) for (int k = 0; k < 4; k++)
        dst_lo2[p * 128 + 4 * r + k] = (uint8_t)((q[4 * p + k] & 3u) | ((q[8 + 4 * p + k] & 3u) << 2)
                                                | ((q[16 + 4 * p + k] & 3u) << 4) | ((q[24 + 4 * p + k] & 3u) << 6));
}
static void put_hi1(uint8_t *dst_hi1, int r, const uint8_t hb[32]) {
    for (int k = 0; k < 4; k++) {
        uint8_t byte = 0;
        for (int g = 0; g < 8; g++) byte |= (uint8_t)((hb[4 * g + k] & 1u) << g);
        dst_hi1[4 * r + k] = byte;
    }
}
static void put_f16(uint8_t *dst, float v) { __fp16 h = (__fp16)v; memcpy(dst, &h, 2); }

static void pack_b_row_f32(int64_t dst_type, const float *frow, int64_t nb, int r, uint8_t *tile) {
    if (dst_type == TYPE_VQ2)  { k_vq2_pack_row(frow, nb, r, tile); return; }
    if (dst_type == TYPE_VQ3)  { k_vq3_pack_row(frow, nb, r, tile); return; }
    if (dst_type == TYPE_B12)  { k_b12_pack_row(frow, nb, r, tile); return; }
    if (dst_type == TYPE_B4S)  { k_b4s_pack_row(frow, nb, r, tile); return; }
    if (dst_type == TYPE_B4AS) { k_b4as_pack_row(frow, nb, r, tile); return; }
    if (dst_type == TYPE_VQ2S) { k_vq2s_pack_row(frow, nb, r, tile); return; }
    if (dst_type == TYPE_VQ3S) { k_vq3s_pack_row(frow, nb, r, tile); return; }
    for (int64_t b = 0; b < nb; b++) {
        const float *x = frow + b * 32;
        if (dst_type == TYPE_B16) {
            uint8_t *bp = tile + b * B16_BLOCK;
            for (int c4 = 0; c4 < 8; c4++) for (int k = 0; k < 4; k++)
                put_f16(bp + c4 * 256 + r * 8 + k * 2, x[4 * c4 + k]);
        } else if (dst_type == TYPE_B2) {
            uint8_t *bp = tile + b * B2_BLOCK;
            float mn = x[0], mx = x[0];
            for (int i = 1; i < 32; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
            float d = (mx - mn) / 3.0f, id = d > 0 ? 1.0f / d : 0.0f;
            __fp16 hm = (__fp16)mn; float mf = (float)hm;
            put_f16(bp + 2 * r, d); memcpy(bp + 64 + 2 * r, &hm, 2);
            uint8_t q[32];
            for (int i = 0; i < 32; i++) { int v = (int)lrintf((x[i] - mf) * id); q[i] = (uint8_t)(v < 0 ? 0 : (v > 3 ? 3 : v)); }
            put_lo2(bp + 128, r, q);
        } else if (dst_type == TYPE_B3) {
            uint8_t *bp = tile + b * B3_BLOCK;
            float amax = 0, vmax = 0;
            for (int i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) { amax = a; vmax = x[i]; } }
            float d = vmax / -4.0f, id = d != 0 ? 1.0f / d : 0.0f;
            put_f16(bp + 2 * r, d);
            uint8_t lo2[32], hi1[32];
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(x[i] * id + 4.0f);
                if (v < 0) v = 0; if (v > 7) v = 7;
                lo2[i] = (uint8_t)(v & 3); hi1[i] = (uint8_t)((v >> 2) & 1);
            }
            put_lo2(bp + 64, r, lo2);
            put_hi1(bp + 320, r, hi1);
        } else if (dst_type == TYPE_B5) {
            uint8_t *bp = tile + b * B5_BLOCK;
            float mn = x[0], mx = x[0];
            for (int i = 1; i < 32; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
            float d = (mx - mn) / 31.0f, id = d > 0 ? 1.0f / d : 0.0f;
            __fp16 hm = (__fp16)mn; float mf = (float)hm;
            put_f16(bp + 2 * r, d); memcpy(bp + 64 + 2 * r, &hm, 2);
            uint8_t lo4[32], hi1[32];
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf((x[i] - mf) * id);
                if (v < 0) v = 0; if (v > 31) v = 31;
                lo4[i] = (uint8_t)(v & 15); hi1[i] = (uint8_t)((v >> 4) & 1);
            }
            put_lo4(bp + 128, r, lo4);
            put_hi1(bp + 640, r, hi1);
        } else if (dst_type == TYPE_B6) {
            uint8_t *bp = tile + b * B6_BLOCK;
            float amax = 0, vmax = 0;
            for (int i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) { amax = a; vmax = x[i]; } }
            float d = vmax / -32.0f, id = d != 0 ? 1.0f / d : 0.0f;
            put_f16(bp + 2 * r, d);
            uint8_t lo4[32], hi2[32];
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(x[i] * id + 32.0f);
                if (v < 0) v = 0; if (v > 63) v = 63;
                lo4[i] = (uint8_t)(v & 15); hi2[i] = (uint8_t)((v >> 4) & 3);
            }
            put_lo4(bp + 64, r, lo4);
            put_lo2(bp + 576, r, hi2);
        }
    }
}

static void get_lo4(const uint8_t *lo4, int r, uint8_t q[32]) {
    for (int p = 0; p < 4; p++) for (int k = 0; k < 4; k++) {
        uint8_t v = lo4[p * 128 + 4 * r + k];
        q[4 * p + k] = v & 15; q[16 + 4 * p + k] = v >> 4;
    }
}
static void get_lo2(const uint8_t *lo2, int r, uint8_t q[32]) {
    for (int p = 0; p < 2; p++) for (int k = 0; k < 4; k++) for (int g = 0; g < 4; g++)
        q[8 * g + 4 * p + k] = lo2[p * 128 + 4 * r + k] >> 2 * g & 3;
}
static void get_hi1(const uint8_t *hi1, int r, uint8_t q[32]) {
    for (int k = 0; k < 4; k++) for (int g = 0; g < 8; g++) q[4 * g + k] = hi1[4 * r + k] >> g & 1;
}

void bare_untile(int64_t type, const uint8_t *tile, int64_t cols, int64_t rows, float *out) {
    static const float nonlinear[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    static const float minifloat[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    if (type == TYPE_BP4) {
        int64_t nb = cols / 32;
        const uint8_t *pM1_base = tile + nb * 320;
        const uint8_t *pL1_base = tile + nb * 448;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *h2 = tile + b * 320;
            const uint8_t *m1 = pM1_base + b * 128;
            const uint8_t *l1 = pL1_base + b * 128;
            for (int r = 0; r < (int)rows; r++) {
                __fp16 half; memcpy(&half, h2 + 2 * r, 2);
                float d = half;
                float *x = out + r * cols + b * 32;
                uint8_t qh[32], qm[32], ql[32];
                get_lo2(h2 + 64, r, qh);
                get_hi1(m1, r, qm);
                get_hi1(l1, r, ql);
                for (int i = 0; i < 32; i++)
                    x[i] = d * (float)(((int)qh[i] << 2 | (int)qm[i] << 1 | (int)ql[i]) - 8);
            }
        }
        return;
    }
    if (type == TYPE_B12) {
        for (int r = 0; r < (int)rows; r++) k_b12_unpack_row(tile, cols / 32, r, out + r * cols);
        return;
    }
    if (is_bare_v3_tile(type)) {
        int64_t block = bare_type_row_bytes(type, 128) * 32;
        int64_t nb128 = cols >> 7;
        for (int64_t sb = 0; sb < nb128; sb++) {
            const uint8_t *w = tile + sb * block;
            for (int r = 0; r < (int)rows; r++) {
                __fp16 hd, hm;
                memcpy(&hd, w + 2 * r, 2);
                float d = hd, m = 0.0f;
                if (type == TYPE_B4AS) { memcpy(&hm, w + 64 + 2 * r, 2); m = hm; }
                float *xr = out + r * cols + sb * 128;
                for (int j = 0; j < 4; j++) {
                    float *x = xr + j * 32;
                    uint8_t q[32];
                    if (type == TYPE_B4S) {
                        get_lo4(w + 64 + j * 512, r, q);
                        for (int i = 0; i < 32; i++) {
                            int v = (int)q[i]; if (v >= 8) v -= 16;
                            x[i] = d * (float)v;
                        }
                    } else if (type == TYPE_B4AS) {
                        get_lo4(w + 128 + j * 512, r, q);
                        for (int i = 0; i < 32; i++) x[i] = d * (float)q[i] + m;
                    } else if (type == TYPE_VQ2S) {
                        const uint8_t *q0 = w + 64 + j * 256 + 4 * r, *q1 = q0 + 128;
                        for (int k = 0; k < 4; k++) {
                            uint8_t a = q0[k] & 15u, b_ = q0[k] >> 4, c = q1[k] & 15u, e_ = q1[k] >> 4;
                            x[ 0 + 2 * k] = d * (float)bare_vq2_cb0[a];  x[ 1 + 2 * k] = d * (float)bare_vq2_cb1[a];
                            x[ 8 + 2 * k] = d * (float)bare_vq2_cb0[c];  x[ 9 + 2 * k] = d * (float)bare_vq2_cb1[c];
                            x[16 + 2 * k] = d * (float)bare_vq2_cb0[b_]; x[17 + 2 * k] = d * (float)bare_vq2_cb1[b_];
                            x[24 + 2 * k] = d * (float)bare_vq2_cb0[e_]; x[25 + 2 * k] = d * (float)bare_vq2_cb1[e_];
                        }
                    } else { // TYPE_VQ3S
                        const uint8_t *q0 = w + 64 + j * 384 + 4 * r, *q1 = q0 + 128, *qh = q0 + 256;
                        for (int k = 0; k < 4; k++) {
                            uint8_t a  = (uint8_t)((q0[k] & 15u) | ((qh[k] & 3u) << 4));
                            uint8_t b_ = (uint8_t)((q0[k] >> 4)  | (((qh[k] >> 2) & 3u) << 4));
                            uint8_t c  = (uint8_t)((q1[k] & 15u) | (((qh[k] >> 4) & 3u) << 4));
                            uint8_t e_ = (uint8_t)((q1[k] >> 4)  | ((qh[k] >> 6) << 4));
                            x[ 0 + 2 * k] = d * (float)bare_vq3_cb0[a];  x[ 1 + 2 * k] = d * (float)bare_vq3_cb1[a];
                            x[ 8 + 2 * k] = d * (float)bare_vq3_cb0[c];  x[ 9 + 2 * k] = d * (float)bare_vq3_cb1[c];
                            x[16 + 2 * k] = d * (float)bare_vq3_cb0[b_]; x[17 + 2 * k] = d * (float)bare_vq3_cb1[b_];
                            x[24 + 2 * k] = d * (float)bare_vq3_cb0[e_]; x[25 + 2 * k] = d * (float)bare_vq3_cb1[e_];
                        }
                    }
                }
                if (type == TYPE_VQ2S || type == TYPE_VQ3S) k_wht32(xr, 128);
            }
        }
        return;
    }
    int64_t block = bare_type_row_bytes(type, 32) * 32;
    for (int64_t b = 0; b < cols / 32; b++) for (int r = 0; r < (int)rows; r++) {
        const uint8_t *w = tile + b * block;
        float *x = out + r * cols + b * 32;
        if (type == TYPE_B16) {
            for (int c = 0; c < 8; c++) { __fp16 h[4]; memcpy(h, w + c * 256 + r * 8, 8); for (int k = 0; k < 4; k++) x[4 * c + k] = h[k]; }
            continue;
        }
        __fp16 half; memcpy(&half, w + 2 * r, 2);
        float d = half, m;
        if (type == TYPE_B8) {
            for (int c = 0; c < 8; c++) for (int k = 0; k < 4; k++) x[4 * c + k] = d * (float)(int8_t)w[64 + c * 128 + 4 * r + k];
            continue;
        }
        memcpy(&half, w + 64 + 2 * r, 2);                       // the minimum, in the formats that have one
        m = half;
        uint8_t q[32], high[32];
        switch (type) {
        case TYPE_B2:  get_lo2(w + 128, r, q); for (int i = 0; i < 32; i++) x[i] = d * q[i] + m; break;
        case TYPE_B3:  get_lo2(w + 64, r, q); get_hi1(w + 320, r, high); for (int i = 0; i < 32; i++) x[i] = d * (float)((q[i] | high[i] << 2) - 4); break;
        case TYPE_B4:  get_lo4(w + 64, r, q); for (int i = 0; i < 32; i++) x[i] = d * (float)(q[i] - 8); break;
        case TYPE_B4A: get_lo4(w + 128, r, q); for (int i = 0; i < 32; i++) x[i] = d * q[i] + m; break;
        case TYPE_B4I: get_lo4(w + 64, r, q); for (int i = 0; i < 32; i++) x[i] = d * nonlinear[q[i]]; break;
        case TYPE_B4M: get_lo4(w + 64, r, q); for (int i = 0; i < 32; i++) x[i] = d * minifloat[q[i]]; break;
        case TYPE_B5:  get_lo4(w + 128, r, q); get_hi1(w + 640, r, high); for (int i = 0; i < 32; i++) x[i] = d * (float)(q[i] | high[i] << 4) + m; break;
        case TYPE_B6:  get_lo4(w + 64, r, q); get_lo2(w + 576, r, high); for (int i = 0; i < 32; i++) x[i] = d * (float)((q[i] | high[i] << 4) - 32); break;
        case TYPE_VQ2: {
            const uint8_t *q0 = w + 64 + 4 * r, *q1 = w + 192 + 4 * r;
            for (int k = 0; k < 4; k++) {
                uint8_t a = q0[k] & 15u, b_ = q0[k] >> 4, c = q1[k] & 15u, e_ = q1[k] >> 4;
                x[ 0 + 2 * k] = d * (float)bare_vq2_cb0[a];  x[ 1 + 2 * k] = d * (float)bare_vq2_cb1[a];
                x[ 8 + 2 * k] = d * (float)bare_vq2_cb0[c];  x[ 9 + 2 * k] = d * (float)bare_vq2_cb1[c];
                x[16 + 2 * k] = d * (float)bare_vq2_cb0[b_]; x[17 + 2 * k] = d * (float)bare_vq2_cb1[b_];
                x[24 + 2 * k] = d * (float)bare_vq2_cb0[e_]; x[25 + 2 * k] = d * (float)bare_vq2_cb1[e_];
            }
            break;
        }
        case TYPE_VQ3: {
            const uint8_t *q0 = w + 64 + 4 * r, *q1 = w + 192 + 4 * r, *qh = w + 320 + 4 * r;
            for (int k = 0; k < 4; k++) {
                uint8_t a  = (uint8_t)((q0[k] & 15u) | ((qh[k] & 3u) << 4));
                uint8_t b_ = (uint8_t)((q0[k] >> 4)  | (((qh[k] >> 2) & 3u) << 4));
                uint8_t c  = (uint8_t)((q1[k] & 15u) | (((qh[k] >> 4) & 3u) << 4));
                uint8_t e_ = (uint8_t)((q1[k] >> 4)  | ((qh[k] >> 6) << 4));
                x[ 0 + 2 * k] = d * (float)bare_vq3_cb0[a];  x[ 1 + 2 * k] = d * (float)bare_vq3_cb1[a];
                x[ 8 + 2 * k] = d * (float)bare_vq3_cb0[c];  x[ 9 + 2 * k] = d * (float)bare_vq3_cb1[c];
                x[16 + 2 * k] = d * (float)bare_vq3_cb0[b_]; x[17 + 2 * k] = d * (float)bare_vq3_cb1[b_];
                x[24 + 2 * k] = d * (float)bare_vq3_cb0[e_]; x[25 + 2 * k] = d * (float)bare_vq3_cb1[e_];
            }
            break;
        }
        default: bare_fail("type %lld is not a tile", type, 0);
        }
    }
}

typedef struct {
    float *frow;
    size_t frow_cap;
    uint8_t *qtmp, *made;
    size_t qtmp_cap, made_cap;
} v2_scratch;

static void v2_ensure_buf(void **ptr, size_t *cap, size_t need) {
    if (need > *cap) {
        free(*ptr);
        *ptr = malloc(need);
        if (!*ptr) bare_fail("out of memory", 0, 0);
        *cap = need;
    }
}

// Pack a single 32-row tile (nr <= 32 rows starting at row r0) from sptr into out.
// sptr points to row r0 (when !p->from) or is ignored (when p->from, filled via source_row).
static void v2_pack_one_tile(const v2_part *p, int64_t r0, int64_t nr, const uint8_t *sptr,
                             uint8_t *out, v2_scratch *sc) {
    int64_t cols = p->cols, nb = cols >> 5;
    int64_t src_rb = bare_type_row_bytes(p->src_type, cols);
    int64_t tile_bytes = bare_type_row_bytes(p->dst_type, cols) * 32;
    int direct_neon = (p->dst_type == TYPE_B8  && p->src_type == TYPE_Q8_0)
                   || (p->dst_type == TYPE_B4  && p->src_type == TYPE_Q4_0)
                   || (p->dst_type == TYPE_BP4 && p->src_type == TYPE_Q4_0)
                   || (p->dst_type == TYPE_B4I && p->src_type == TYPE_IQ4_NL)
                   || (p->dst_type == TYPE_B4A && p->src_type == TYPE_Q4_1)
                   || (p->dst_type == TYPE_B4A && p->src_type == TYPE_Q4_K);
    int direct_bitexact = (p->dst_type == TYPE_BP4 && p->src_type == TYPE_B4)
                       || (p->dst_type == TYPE_B4I && p->src_type == TYPE_IQ4_XS)
                       || (p->dst_type == TYPE_B4M && p->src_type == TYPE_MXFP4)
                       || (p->dst_type == TYPE_B4A && (p->src_type == TYPE_IQ3_XXS || p->src_type == TYPE_IQ3_S))
                       || (p->dst_type == TYPE_B5  && (p->src_type == TYPE_Q5_0 || p->src_type == TYPE_Q5_1 || p->src_type == TYPE_Q5_K));
    int tiles = is_bare_tile(p->src_type);
    int needs_qtmp = !direct_neon && !direct_bitexact && (p->dst_type == TYPE_B8 || p->dst_type == TYPE_B4 || p->dst_type == TYPE_BP4 || p->dst_type == TYPE_B4A);
    int64_t qrb = (p->dst_type == TYPE_B8) ? (nb * 34) : (p->dst_type == TYPE_B4A ? (nb * 20) : (nb * 18));

    if (p->from) {
        v2_ensure_buf((void **)&sc->made, &sc->made_cap, (size_t)src_rb * 32);
        for (int64_t r = 0; r < nr; r++) source_row(p->from, r0 + r, p->src_type, sc->made + r * src_rb);
        sptr = sc->made;
    }
    if (!direct_neon && !direct_bitexact) {
        v2_ensure_buf((void **)&sc->frow, &sc->frow_cap, (size_t)cols * (tiles ? 128 : 4));
        if (needs_qtmp) v2_ensure_buf((void **)&sc->qtmp, &sc->qtmp_cap, (size_t)(32 * qrb));
    } else if (p->dst_type == TYPE_BP4 && p->src_type == TYPE_B4) {
        v2_ensure_buf((void **)&sc->qtmp, &sc->qtmp_cap, (size_t)(32 * nb * 18));
    }

    if (tiles && !direct_bitexact) bare_untile(p->src_type, sptr, cols, nr, sc->frow);
    if (direct_neon) {
        if (p->dst_type == TYPE_B8) k_b8_pack_q8(sptr, (size_t)src_rb, (size_t)nb, (size_t)nr, out);
        else if (p->dst_type == TYPE_BP4) k_bp4_pack_q4(sptr, (size_t)src_rb, (size_t)nb, (size_t)nr, out);
        else if (p->dst_type == TYPE_B4 || p->dst_type == TYPE_B4I) k_b4_pack_q4(sptr, (size_t)src_rb, (size_t)nb, (size_t)nr, out);
        else if (p->src_type == TYPE_Q4_1) k_b4a_pack_q4_1(sptr, (size_t)src_rb, (size_t)nb, (size_t)nr, out);
        else k_b4a_pack_q4_k(sptr, (size_t)src_rb, (size_t)nb, (size_t)nr, out);
    } else if (direct_bitexact && p->dst_type == TYPE_BP4 && p->src_type == TYPE_B4) {
        // 100% bit-exact lossless transpose B4 -> Q4_0 -> BP4 (zero re-quantization!)
        size_t row18 = (size_t)nb * 18;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *blk = sptr + b * B4_BLOCK;
            for (int r = 0; r < (int)nr; r++) {
                uint8_t *qr = sc->qtmp + (size_t)r * row18 + (size_t)b * 18;
                memcpy(qr, blk + 2 * r, 2);
                for (int g = 0; g < 4; g++) memcpy(qr + 2 + 4 * g, blk + 64 + g * 128 + 4 * r, 4);
            }
        }
        k_bp4_pack_q4(sc->qtmp, row18, (size_t)nb, (size_t)nr, out);
    } else if (direct_bitexact) {
        memset(out, 0, (size_t)tile_bytes);
        for (int r = 0; r < (int)nr; r++) {
            const uint8_t *row = sptr + (int64_t)r * src_rb;
            if (p->src_type == TYPE_MXFP4) {
                for (int64_t b = 0; b < nb; b++) {
                    const uint8_t *sb = row + b * 17;
                    uint8_t e = sb[0];
                    uint32_t fu = (e < 2) ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
                    float sf; memcpy(&sf, &fu, 4);
                    uint8_t *bp = out + b * B4M_BLOCK;
                    put_f16(bp + 2 * r, sf);
                    for (int k = 0; k < 4; k++) memcpy(bp + 64 + k * 128 + 4 * r, sb + 1 + 4 * k, 4);
                }
            } else if (p->src_type == TYPE_IQ4_XS) {
                for (int64_t sb = 0; sb < nb / 8; sb++) {
                    const uint8_t *sp = row + sb * 136;
                    __fp16 hd; memcpy(&hd, sp, 2); float d = (float)hd;
                    uint16_t sh; memcpy(&sh, sp + 2, 2);
                    uint32_t sl; memcpy(&sl, sp + 4, 4);
                    for (int s = 0; s < 8; s++) {
                        int ls = (int)((sl >> (4 * s)) & 15u) | (int)(((sh >> (2 * s)) & 3u) << 4);
                        uint8_t *bp = out + (sb * 8 + s) * B4I_BLOCK;
                        put_f16(bp + 2 * r, d * (float)(ls - 32));
                        const uint8_t *qs = sp + 8 + s * 16;
                        for (int k = 0; k < 4; k++) memcpy(bp + 64 + k * 128 + 4 * r, qs + 4 * k, 4);
                    }
                }
            } else if (p->src_type == TYPE_IQ3_XXS || p->src_type == TYPE_IQ3_S) {
                // The codes are +-1, 3, ... 15 times a scale (but 15.5 for 15 in IQ3_XXS), so 2 q - 15
                int is_s = p->src_type == TYPE_IQ3_S;
                float x[256];
                for (int64_t sb = 0; sb < nb / 8; sb++) {
                    const uint8_t *sp = row + sb * (is_s ? 110 : 98);
                    __fp16 hd; memcpy(&hd, sp, 2);
                    bare_dequant_row(p->src_type, sp, 256, x);
                    for (int s = 0; s < 8; s++) {
                        int ls = is_s ? sp[106 + s / 2] >> s % 2 * 4 & 15 : sp[69 + 4 * s] >> 4;
                        float d = 2.0f * (float)hd * (float)(2 * ls + 1);
                        uint8_t *bp = out + (sb * 8 + s) * B4A_BLOCK, q[32];
                        put_f16(bp + 2 * r, d); put_f16(bp + 64 + 2 * r, -7.5f * d);
                        for (int i = 0; i < 32; i++) q[i] = d != 0 ? (uint8_t)lrintf(x[s * 32 + i] / d + 7.5f) : 0;
                        put_lo4(bp + 128, r, q);
                    }
                }
            } else if (p->src_type == TYPE_Q5_0 || p->src_type == TYPE_Q5_1) {
                int is51 = (p->src_type == TYPE_Q5_1);
                int bsz = is51 ? 24 : 22;
                for (int64_t b = 0; b < nb; b++) {
                    const uint8_t *sb = row + b * bsz;
                    __fp16 hd, hm; memcpy(&hd, sb, 2);
                    if (is51) memcpy(&hm, sb + 2, 2); else hm = (__fp16)(-16.0f * (float)hd);
                    uint32_t qh; memcpy(&qh, sb + (is51 ? 4 : 2), 4);
                    const uint8_t *qs = sb + (is51 ? 8 : 6);
                    uint8_t *bp = out + b * B5_BLOCK;
                    memcpy(bp + 2 * r, &hd, 2);
                    memcpy(bp + 64 + 2 * r, &hm, 2);
                    for (int k = 0; k < 4; k++) memcpy(bp + 128 + k * 128 + 4 * r, qs + 4 * k, 4);
                    uint8_t hb[32];
                    for (int i = 0; i < 32; i++) hb[i] = (uint8_t)((qh >> i) & 1u);
                    put_hi1(bp + 640, r, hb);
                }
            } else { // Q5_K (176B per 256)
                for (int64_t sb = 0; sb < nb / 8; sb++) {
                    const uint8_t *sp = row + sb * 176;
                    __fp16 hd, hdm; memcpy(&hd, sp, 2); memcpy(&hdm, sp + 2, 2);
                    float d = (float)hd, dm = (float)hdm;
                    const uint8_t *sc_p = sp + 4, *qh = sp + 16, *qs = sp + 48;
                    for (int s = 0; s < 8; s++) {
                        uint8_t scv = (s < 4) ? (sc_p[s] & 63u) : (uint8_t)((sc_p[s + 4] & 15u) | ((sc_p[s - 4] >> 6) << 4));
                        uint8_t mv  = (s < 4) ? (sc_p[s + 4] & 63u) : (uint8_t)((sc_p[s + 4] >> 4) | ((sc_p[s] >> 6) << 4));
                        uint8_t *bp = out + (sb * 8 + s) * B5_BLOCK;
                        put_f16(bp + 2 * r, d * (float)scv);
                        put_f16(bp + 64 + 2 * r, -dm * (float)mv);
                        const uint8_t *qsp = qs + (s >> 1) * 32;
                        uint8_t lo4[32], hb[32];
                        int hi_nib = s & 1;
                        for (int i = 0; i < 32; i++) {
                            lo4[i] = hi_nib ? (uint8_t)(qsp[i] >> 4) : (uint8_t)(qsp[i] & 15u);
                            hb[i]  = (uint8_t)((qh[i] >> s) & 1u);
                        }
                        put_lo4(bp + 128, r, lo4);
                        put_hi1(bp + 640, r, hb);
                    }
                }
            }
        }
    } else if (needs_qtmp) {
        for (int64_t r = 0; r < nr; r++) {
            float *row = tiles ? sc->frow + r * cols : sc->frow;
            if (!tiles) bare_dequant_row(p->src_type, sptr + r * src_rb, cols, row);
            uint8_t *qr = sc->qtmp + r * qrb;
            if (p->dst_type == TYPE_B8) k_quant_q8_row(row, cols, qr);
            else if (p->dst_type == TYPE_B4 || p->dst_type == TYPE_BP4) k_quant_q4_row(row, cols, qr);
            else k_quant_q4_1_row(row, cols, qr);
        }
        if (p->dst_type == TYPE_B8) k_b8_pack_q8(sc->qtmp, (size_t)qrb, (size_t)nb, (size_t)nr, out);
        else if (p->dst_type == TYPE_BP4) k_bp4_pack_q4(sc->qtmp, (size_t)qrb, (size_t)nb, (size_t)nr, out);
        else if (p->dst_type == TYPE_B4) k_b4_pack_q4(sc->qtmp, (size_t)qrb, (size_t)nb, (size_t)nr, out);
        else k_b4a_pack_q4_1(sc->qtmp, (size_t)qrb, (size_t)nb, (size_t)nr, out);
    } else {
        memset(out, 0, (size_t)tile_bytes);
        for (int r = 0; r < (int)nr; r++) {
            float *row = tiles ? sc->frow + r * cols : sc->frow;
            if (!tiles) bare_dequant_row(p->src_type, sptr + (int64_t)r * src_rb, cols, row);
            pack_b_row_f32(p->dst_type, row, nb, r, out);
        }
    }
}

// Each independent worker pulls 4 MiB output slabs via atomic counter, reads input via F_NOCACHE pread
// (zero mmap page faults, zero TLB shootdowns, < 70 MiB total RSS), packs with NEON, and writes via F_NOCACHE pwrite.
static uint64_t pack_done_bytes, pack_total_bytes;

void bare_pack_progress(uint64_t *done, uint64_t *total) {
    uint64_t t = __atomic_load_n(&pack_total_bytes, __ATOMIC_ACQUIRE);
    uint64_t d = __atomic_load_n(&pack_done_bytes, __ATOMIC_ACQUIRE);
    if (d > t) d = t;
    if (done) *done = d;
    if (total) *total = t;
}

static void v2_stream_worker(void *arg, size_t wid) {
    (void)wid;
    v2_stream *st = (v2_stream *)arg;
    uint8_t *out_buf = NULL, *in_buf = NULL, *tile_tmp = NULL;
    size_t in_cap = 0;
    if (posix_memalign((void **)&out_buf, 16384, (size_t)st->slab_sz) != 0
     || !(tile_tmp = malloc((size_t)st->max_unit))) bare_fail("out of memory", 0, 0);
    v2_scratch sc = {0};

    for (;;) {
        if (__atomic_load_n(&st->io_err, __ATOMIC_RELAXED)) break;
        int64_t k = __atomic_fetch_add(&st->next_slab, 1, __ATOMIC_RELAXED);
        if (k >= st->n_slabs) break;
        int64_t s0 = k * st->slab_sz;
        int64_t s1 = s0 + st->slab_sz < st->at ? s0 + st->slab_sz : st->at;
        int64_t covered = s0;

        if (s0 < st->head) {
            int64_t hi = s1 < st->head ? s1 : st->head;
            memcpy(out_buf, st->h + s0, (size_t)(hi - s0));
            covered = hi;
        }

        // Binary search first part with part->at + part->bytes > s0
        int64_t lo_p = 0, hi_p = st->count;
        while (lo_p < hi_p) {
            int64_t mid = lo_p + ((hi_p - lo_p) >> 1);
            if (st->parts[mid].at + st->parts[mid].bytes <= s0) lo_p = mid + 1;
            else hi_p = mid;
        }

        int failed = 0;
        for (int64_t p = lo_p; p < st->count && st->parts[p].at < s1 && !failed; p++) {
            const v2_part *part = &st->parts[p];
            if (part->at > covered) {
                memset(out_buf + (covered - s0), 0, (size_t)(part->at - covered));
                covered = part->at;
            }
            int64_t part_end = part->at + part->bytes;
            int64_t seg_end = s1 < part_end ? s1 : part_end;
            if (seg_end <= covered) continue;

            if (part->dst_type == part->src_type && !part->from) {
                int64_t len = seg_end - covered;
                int64_t p_off = covered - part->at;
                if (st->in_fd >= 0) {
                    const uint8_t *src = v2_read_slice(st, &in_buf, &in_cap,
                                                       (int64_t)(part->src - st->in_base) + p_off, len);
                    if (!src) { failed = 1; break; }
                    memcpy(out_buf + (covered - s0), src, (size_t)len);
                } else {
                    memcpy(out_buf + (covered - s0), part->src + p_off, (size_t)len);
                }
                covered = seg_end;
            } else if (part->dst_type == part->src_type) {
                int64_t src_rb = bare_type_row_bytes(part->src_type, part->cols);
                int64_t r0 = (covered - part->at) / src_rb;
                int64_t r1 = (seg_end - part->at + src_rb - 1) / src_rb;
                if (r1 > part->rows) r1 = part->rows;
                for (int64_t r = r0; r < r1; r++) {
                    int64_t row_off = part->at + r * src_rb;
                    int64_t row_end = row_off + src_rb;
                    if (row_off >= s0 && row_end <= s1) {
                        source_row(part->from, r, part->src_type, out_buf + (row_off - s0));
                    } else {
                        source_row(part->from, r, part->src_type, tile_tmp);
                        int64_t ov0 = row_off > s0 ? row_off : s0;
                        int64_t ov1 = row_end < s1 ? row_end : s1;
                        memcpy(out_buf + (ov0 - s0), tile_tmp + (ov0 - row_off), (size_t)(ov1 - ov0));
                    }
                }
                covered = seg_end;
            } else if (part->dst_type == TYPE_Q8_0 && !part->from) {     // small_words
                int64_t rb = bare_type_row_bytes(TYPE_Q8_0, part->cols), src_rb = bare_type_row_bytes(part->src_type, part->cols);
                int64_t r0 = (covered - part->at) / rb, r1 = (seg_end - part->at + rb - 1) / rb;
                const uint8_t *src = part->src + r0 * src_rb;
                if (st->in_fd >= 0) src = v2_read_slice(st, &in_buf, &in_cap, (int64_t)(part->src - st->in_base) + r0 * src_rb, (r1 - r0) * src_rb);
                float *x = malloc((size_t)part->cols * 4);
                if (!x) bare_fail("out of memory", 0, 0);
                if (!src) { free(x); failed = 1; break; }
                for (int64_t r = r0; r < r1; r++, src += src_rb) {
                    int64_t a = part->at + r * rb, b = a + rb, from = a > s0 ? a : s0, to = b < s1 ? b : s1;
                    bare_dequant_row(part->src_type, src, part->cols, x);
                    k_quant_q8_row(x, part->cols, tile_tmp);
                    memcpy(out_buf + (from - s0), tile_tmp + (from - a), (size_t)(to - from));
                }
                free(x);
                covered = seg_end;
            } else {
                int64_t tile_bytes = bare_type_row_bytes(part->dst_type, part->cols) * 32;
                int64_t src_rb = bare_type_row_bytes(part->src_type, part->cols);
                int64_t src_tile_bytes = src_rb * 32;
                int64_t ntiles = (part->rows + 31) >> 5;
                int64_t t0 = (covered - part->at) / tile_bytes;
                int64_t t1 = (seg_end - part->at + tile_bytes - 1) / tile_bytes;
                if (t1 > ntiles) t1 = ntiles;
                int src_is_tile = is_bare_tile(part->src_type);
                int64_t batch = (st->in_fd >= 0 && !part->from && src_tile_bytes > 0)
                              ? ((8LL << 20) / src_tile_bytes) : (t1 - t0);
                if (batch < 1) batch = 1;

                for (int64_t tb = t0; tb < t1 && !failed; tb += batch) {
                    int64_t te = tb + batch < t1 ? tb + batch : t1;
                    const uint8_t *base_src = NULL;
                    if (!part->from) {
                        int64_t r_lo = tb * 32;
                        int64_t r_hi = te * 32;
                        if (!src_is_tile && r_hi > part->rows) r_hi = part->rows;
                        if (st->in_fd >= 0) {
                            base_src = v2_read_slice(st, &in_buf, &in_cap,
                                                     (int64_t)(part->src - st->in_base) + r_lo * src_rb,
                                                     (r_hi - r_lo) * src_rb);
                            if (!base_src) { failed = 1; break; }
                        } else {
                            base_src = part->src + r_lo * src_rb;
                        }
                    }
                    for (int64_t t = tb; t < te; t++) {
                        int64_t tile_off = part->at + t * tile_bytes;
                        int64_t tile_end = tile_off + tile_bytes;
                        int64_t r0 = t * 32;
                        int64_t nr = part->rows - r0 < 32 ? part->rows - r0 : 32;
                        const uint8_t *sptr = base_src ? base_src + (t - tb) * src_tile_bytes : NULL;
                        if (tile_off >= s0 && tile_end <= s1) {
                            v2_pack_one_tile(part, r0, nr, sptr, out_buf + (tile_off - s0), &sc);
                        } else {
                            v2_pack_one_tile(part, r0, nr, sptr, tile_tmp, &sc);
                            int64_t ov0 = tile_off > s0 ? tile_off : s0;
                            int64_t ov1 = tile_end < s1 ? tile_end : s1;
                            memcpy(out_buf + (ov0 - s0), tile_tmp + (ov0 - tile_off), (size_t)(ov1 - ov0));
                        }
                    }
                }
                covered = seg_end;
            }
        }
        if (failed) break;
        if (covered < s1) memset(out_buf + (covered - s0), 0, (size_t)(s1 - covered));
        if (s0 == 0) memcpy(st->first_page, out_buf, 16384);

        dispatch_semaphore_wait(st->write_sem, DISPATCH_TIME_FOREVER);
        int rc = write_all_at(st->out_fd, out_buf, (size_t)(s1 - s0), s0);
        dispatch_semaphore_signal(st->write_sem);
        if (rc < 0) { v2_record_err(&st->io_err); break; }
        __atomic_add_fetch(&pack_done_bytes, (uint64_t)(s1 - s0), __ATOMIC_RELAXED);
    }

    free(sc.frow); free(sc.qtmp); free(sc.made);
    free(out_buf); free(in_buf); free(tile_tmp);
}

// F16 and F32 files are often made from BF16: then their numbers have 8 bits of precision too, and B12 holds them. One row in 64 tells
static int short_floats;
static void look_for_short_floats(const gfile *f) {
    int64_t seen = 0;
    short_floats = 0;
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        const gtensor *t = &f->tensors[i];
        const source *s = f->from ? f->from + i : NULL;
        int64_t type = s ? s->type : t->type, cols = (int64_t)t->dims[0], rows = (int64_t)t->dims[1];
        if (t->len < 5 || memcmp(t->name, "blk.", 4) || rows < 2 || cols % 32 || (type != TYPE_F16 && type != TYPE_F32) || (s && (s->bits || s->plus != 0))) continue;
        const uint8_t *data = s ? s->data : f->data + t->off;
        for (int64_t r = 0; r < rows; r += 64) {
            const uint8_t *p = data + r * bare_type_row_bytes(type, cols);
            uint32_t more = 0;                              // any bit beyond the 8
            if (type == TYPE_F32) for (int64_t c = 0; c < cols; c++) { uint32_t u; memcpy(&u, p + 4 * c, 4); more |= u & 0xffff; }
            else for (int64_t c = 0; c < cols; c++) { uint16_t u; memcpy(&u, p + 2 * c, 2); if (u & 0x7c00) more |= u & 7; }
            if (more) return;
        }
        seen++;
    }
    short_floats = seen > 0;
}

static int64_t choose_bare_type(int64_t src_t, int64_t mode, int64_t cols) {
    int ok128 = !(cols & 127);
    switch (mode) {
    case PACK_B2:   return TYPE_B2;
    case PACK_B3:   return TYPE_B3;
    case PACK_B4:   return TYPE_B4;
    case PACK_BP4:  return TYPE_BP4;
    case PACK_B4A:  return TYPE_B4A;
    case PACK_B5:   return TYPE_B5;
    case PACK_B6:   return TYPE_B6;
    case PACK_B8:   return TYPE_B8;
    case PACK_B16:  return TYPE_B16;
    case PACK_B12:  return TYPE_B12;
    case PACK_VQ2:  return TYPE_VQ2;
    case PACK_VQ3:  return TYPE_VQ3;
    case PACK_B4S:  return ok128 ? TYPE_B4S  : TYPE_B4;
    case PACK_B4AS: return ok128 ? TYPE_B4AS : TYPE_B4A;
    case PACK_VQ2S: return ok128 ? TYPE_VQ2S : TYPE_VQ2;
    case PACK_VQ3S: return ok128 ? TYPE_VQ3S : TYPE_VQ3;
    default: break;
    }
    // PACK_AUTO loses nothing: the tile that holds the same codes, or the matrix as it is when there is none (scales for 16
    // weights: Q2_K, Q3_K, Q6_K; the tables of IQ2 and IQ3). Q4_K, Q5_K and IQ4_XS: their scales become one 16-bit number, which moves a weight by 0.02 %
    switch (src_t) {
    case TYPE_Q4_0:                                   return TYPE_B4;
    case TYPE_Q4_1: case TYPE_Q4_K:                   return TYPE_B4A;
    case TYPE_IQ4_NL: case TYPE_IQ4_XS:               return TYPE_B4I;
    case TYPE_MXFP4:                                  return TYPE_B4M;
    case TYPE_Q5_0: case TYPE_Q5_1: case TYPE_Q5_K:   return TYPE_B5;
    case TYPE_Q8_0:                                   return TYPE_B8;
    case TYPE_BF16:                                   return TYPE_B12;
    case TYPE_F16: case TYPE_F32:                     return short_floats ? TYPE_B12 : TYPE_B16;
    default:                                          return src_t;
    }
}

static int64_t choose_bare_type_for(const gtensor *t, int64_t n_layer, int64_t mode) {
    int ok128 = !((int64_t)t->dims[0] & 127);
    if (mode == PACK_VQ2M) {
        // Smart sensitivity-aware Hadamard-rotated mixed VQ2S (~2.65 bpw on .bare v3!):
        //   - First & last layer + residual output projections (attn_output, ssm_out): B4S (4.125 bpw)
        //   - Middle-layer FFN expansions (ffn_gate, ffn_up, ffn_gate_up): VQ2S (2.125 bpw, Hadamard-rotated!)
        //   - Remaining middle-layer projections (ffn_down, attn_q/k/v/qkv/gate, ssm_alpha/beta): VQ3S (3.125 bpw)
        int64_t layer = -1;
        if (t->len > 4 && memcmp(t->name, "blk.", 4) == 0) layer = strtoll(t->name + 4, NULL, 10);
        if (layer <= 0 || layer >= n_layer - 1) return ok128 ? TYPE_B4S : TYPE_B4;
        if (memmem(t->name, (size_t)t->len, ".attn_output.", 13) || memmem(t->name, (size_t)t->len, ".ssm_out.", 9))
            return ok128 ? TYPE_B4S : TYPE_B4;
        if (memmem(t->name, (size_t)t->len, ".ffn_gate.", 10) || memmem(t->name, (size_t)t->len, ".ffn_up.", 8)
         || memmem(t->name, (size_t)t->len, ".ffn_gate_up.", 13))
            return ok128 ? TYPE_VQ2S : TYPE_VQ2;
        return ok128 ? TYPE_VQ3S : TYPE_B3;
    }
    return choose_bare_type(t->type, mode, (int64_t)t->dims[0]);
}

static int is_packable_layer_mat(const gtensor *t, int64_t mode) {
    if (t->len < 12 || memcmp(t->name, "blk.", 4) != 0) return 0;
    if (memcmp(t->name + t->len - 7, ".weight", 7) != 0) return 0;
    if (t->dims[2] != 1 || t->dims[3] != 1 || t->dims[1] <= 1) return 0;
    if ((t->dims[0] & 31) != 0) return 0;
    if (is_bare_tile(t->type) && mode == PACK_AUTO) return 0;
    return 1;
}

// 16-bit word embeddings would be most of a small model whose layers have few bits: they get 8, as from a folder (hub.c)
static int small_words(const gtensor *t, int64_t mode) {
    if (mode == PACK_AUTO || mode == PACK_B16 || (t->type != TYPE_F16 && t->type != TYPE_BF16 && t->type != TYPE_F32) || t->dims[0] % 32) return 0;
    return (t->len == 17 && !memcmp(t->name, "token_embd.weight", 17)) || (t->len == 13 && !memcmp(t->name, "output.weight", 13));
}

static int64_t pack_bare_dir(const gfile *f, int64_t n_layer, const char *path, int64_t mode, int in_fd) {
    static const char *const order[] = {
        "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output",
        "ssm_out", "ssm_alpha", "ssm_beta",
        "ffn_gate", "ffn_up", "ffn_gate_up", "ffn_down",
        "inp_gate", "proj"
    };
    enum { MATS = sizeof order / sizeof *order };
    int64_t n = (int64_t)f->n_tensors, head = f->data - f->base, at = round_up(head, 64), count = 0;
    uint8_t *h = malloc((size_t)head);
    uint8_t *is_mat = calloc((size_t)n, 1), *placed = calloc((size_t)n, 1);
    v2_part *parts = calloc((size_t)n, sizeof *parts);
    int64_t *part_tidx = calloc((size_t)n, sizeof *part_tidx);
    if (!h || !is_mat || !placed || !parts || !part_tidx) bare_fail("out of memory", 0, 0);
    memcpy(h, f->base, (size_t)head);
    memcpy(h, (uint32_t[]){BARE_MAGIC, BARE_VERSION}, 8);

    // 1. Identify all packable 2D layer matrices
    int64_t n_changed = 0;
    for (int64_t i = 0; i < n; i++) {
        if (is_packable_layer_mat(&f->tensors[i], mode)) {
            is_mat[i] = 1;
            n_changed += mode == PACK_AUTO || f->tensors[i].type != choose_bare_type_for(&f->tensors[i], n_layer, mode);    // auto: at least in the order they are read
        }
    }
    if (!n_changed) { free(h); free(is_mat); free(placed); free(parts); free(part_tidx); return 0; }
    bare_log(1, "packing %s (%s, %lld layers, %lld tensors) -> %s",
             f->path ? f->path : "?", f->arch[0] ? f->arch : "?", n_layer, n, path);

    // 2. Place all non-matrix tensors first (vectors, embeddings, output, ple, conv1d), 64-byte aligned
    for (int64_t i = 0; i < n; i++) if (!is_mat[i]) {
        const gtensor *t = &f->tensors[i];
        int64_t rows = (int64_t)(t->dims[1] * t->dims[2] * t->dims[3]), to = small_words(t, mode) ? TYPE_Q8_0 : t->type;
        int64_t rb = bare_type_row_bytes(to, (int64_t)t->dims[0]);
        int64_t bytes = rb * rows;
        at = round_up(at, 64);
        parts[count] = (v2_part){f->data + t->off, at, bytes, (int64_t)t->dims[0], rows, t->type, to, f->from ? f->from + i : NULL};
        part_tidx[count] = i;
        count++;
        placed[i] = 1;
        at += bytes;
    }

    // 3. Place layer matrices in forward-pass execution order, 16KB page aligned (with Q+K+V contiguous back-to-back!)
    for (int64_t l = 0; l < n_layer; l++) {
        for (int64_t k = 0; k < MATS; k++) {
            char name[64];
            snprintf(name, sizeof name, "blk.%lld.%s.weight", l, order[k]);
            const gtensor *t = find_tensor(f, name);
            if (!t) continue;
            int64_t ti = t - f->tensors;
            if (!is_mat[ti] || placed[ti]) continue;
            if (k != 1 && k != 2) at = round_up(at, 16384);
            int64_t cols = (int64_t)t->dims[0], rows = (int64_t)t->dims[1];
            int64_t dst_t = choose_bare_type_for(t, n_layer, mode);
            int64_t phys_rows = is_bare_tile(dst_t) ? (rows + 31) & ~31 : rows;
            int64_t bytes = bare_type_row_bytes(dst_t, cols) * phys_rows;
            parts[count] = (v2_part){f->data + t->off, at, bytes, cols, rows, t->type, dst_t, f->from ? f->from + ti : NULL};
            part_tidx[count] = ti;
            count++;
            placed[ti] = 1;
            at += bytes;
        }
    }
    for (int64_t i = 0; i < n; i++) if (is_mat[i] && !placed[i]) {
        const gtensor *t = &f->tensors[i];
        at = round_up(at, 16384);
        int64_t cols = (int64_t)t->dims[0], rows = (int64_t)t->dims[1];
        int64_t dst_t = choose_bare_type_for(t, n_layer, mode);
        int64_t phys_rows = is_bare_tile(dst_t) ? (rows + 31) & ~31 : rows;
        int64_t bytes = bare_type_row_bytes(dst_t, cols) * phys_rows;
        parts[count] = (v2_part){f->data + t->off, at, bytes, cols, rows, t->type, dst_t, f->from ? f->from + i : NULL};
        part_tidx[count] = i;
        count++;
        placed[i] = 1;
        at += bytes;
    }
    at = round_up(at, 16384);

    // 4. Patch tensor directory (new hardware tile type + new offset relative to head)
    for (int64_t p = 0; p < count; p++) {
        int64_t ti = part_tidx[p];
        const uint8_t *q = (const uint8_t *)f->tensors[ti].name + f->tensors[ti].len;
        uint32_t dims; memcpy(&dims, q, 4);
        uint32_t dt = (uint32_t)parts[p].dst_type;
        uint64_t off = (uint64_t)(parts[p].at - head);
        memcpy(h + (q - f->base) + 4 + 8 * dims, &dt, 4);
        memcpy(h + (q - f->base) + 4 + 8 * dims + 4, &off, 8);
    }

    // 5. Atomic file creation + preallocate + F_NOCACHE concurrent 4 MiB slab streaming pack + magic commit
    int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0644);
    if (fd < 0) { free(h); free(is_mat); free(placed); free(parts); free(part_tidx); return -1; }
    fstore_t fst = {F_ALLOCATEALL, F_PEOFPOSMODE, 0, at, 0};
    if (fcntl(fd, F_PREALLOCATE, &fst) < 0 || ftruncate(fd, at) < 0) {
        int err = errno; close(fd); unlink(path); errno = err;
        free(h); free(is_mat); free(placed); free(parts); free(part_tidx); return -1;
    }
    (void)fcntl(fd, F_NOCACHE, 1);

    uint32_t saved_magic; memcpy(&saved_magic, h, 4);
    memset(h, 0, 4);                                // not valid until completely flushed!

    int64_t max_unit = 16384;
    for (int64_t p = 0; p < count; p++) {
        int64_t u = (parts[p].dst_type != parts[p].src_type)
            ? bare_type_row_bytes(parts[p].dst_type, parts[p].cols) * 32
            : (parts[p].from ? bare_type_row_bytes(parts[p].src_type, parts[p].cols) : 0);
        if (u > max_unit) max_unit = u;
    }
    int64_t slab_sz = (at >= (32LL << 20)) ? (4LL << 20) : (1LL << 20);
    if (slab_sz < max_unit) slab_sz = round_up(max_unit, 16384);
    int64_t n_slabs = (at + slab_sz - 1) / slab_sz;

    uint8_t *first_page = NULL;
    if (posix_memalign((void **)&first_page, 16384, 16384) != 0) {
        close(fd); unlink(path);
        free(h); free(is_mat); free(placed); free(parts); free(part_tidx);
        errno = ENOMEM; return -1;
    }

    int32_t ncpu = 8;
    size_t ncpu_sz = sizeof ncpu;
    if (sysctlbyname("hw.ncpu", &ncpu, &ncpu_sz, NULL, 0) != 0 || ncpu < 1) ncpu = 8;
    if (ncpu > 16) ncpu = 16;
    size_t n_workers = (size_t)ncpu;
    if ((int64_t)n_workers > n_slabs) n_workers = (size_t)n_slabs;
    bare_log(2, "layout: %lld converted matrices, %lld total parts, %.1f MiB output (%lld MiB slabs x %lld, %zu workers)",
             n_changed, count, (double)at / 1048576.0, slab_sz >> 20, n_slabs, n_workers);
    if (bare_verbose() >= 3) {
        for (int64_t p = 0; p < count; p++) {
            if (parts[p].dst_type == parts[p].src_type) continue;
            const gtensor *gt = &f->tensors[part_tidx[p]];
            bare_log(3, "  %.*s [%lldx%lld] %s -> %s @ +0x%llx (%.1f KiB)",
                     (int)gt->len, gt->name, parts[p].cols, parts[p].rows,
                     cli_type(parts[p].src_type), cli_type(parts[p].dst_type),
                     (unsigned long long)parts[p].at, (double)parts[p].bytes / 1024.0);
        }
    }

    v2_stream st = {
        .parts = parts, .count = count, .head = head, .at = at, .slab_sz = slab_sz,
        .max_unit = max_unit, .n_slabs = n_slabs, .h = h,
        .in_base = f->base, .in_size = (int64_t)(f->end - f->base),
        .in_fd = in_fd, .out_fd = fd, .first_page = first_page,
        .read_sem = dispatch_semaphore_create(4),   // independent QD=4 read + QD=4 write NVMe pipelines
        .write_sem = dispatch_semaphore_create(4),
        .next_slab = 0, .io_err = 0,
    };
    __atomic_store_n(&pack_done_bytes, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&pack_total_bytes, (uint64_t)at, __ATOMIC_RELEASE);
    if (n_workers <= 1) v2_stream_worker(&st, 0);
    else dispatch_apply_f(n_workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &st, v2_stream_worker);
    dispatch_release(st.read_sem);
    dispatch_release(st.write_sem);

    int ok = (st.io_err == 0);
    if (ok) ok = (fsync(fd) == 0);
    if (ok) {
        memcpy(first_page, &saved_magic, 4);
        ok = (write_all_at(fd, first_page, 16384, 0) == 0);
    }
    if (ok) ok = (fsync(fd) == 0);
    int err = ok ? 0 : (st.io_err ? st.io_err : errno);
    close(fd);
    if (!ok) { unlink(path); errno = err; }
    free(first_page);
    free(h); free(is_mat); free(placed); free(parts); free(part_tidx);
    return ok ? at : -1;
}

// The directory alone, without model_load: < 10 MB of memory even for 30B
void gfile_open(gfile *f, const char *path) {
    int fd;
    size_t size;
    const uint8_t *base = gfile_map(path, &size, &fd);
    if (fd >= 0) close(fd);
    gfile_parse(f, base, size, path);
}

void gfile_parse(gfile *f, const uint8_t *base, size_t size, const char *path) {
    *f = (gfile){.base = base, .cur = base, .end = base + size, .path = path, .align = 32};
    f->magic = gu32(f); f->version = gu32(f);
    if (!f->magic) bare_fail("%s was not finished: make it again", (int64_t)path, 0);
    if (f->magic != BARE_MAGIC && f->magic != GGUF_MAGIC) bare_fail("%s is not a GGUF or .bare/.br file", (int64_t)path, 0);
    if (f->version != 2 && f->version != 3)
        bare_fail("version %lld of this format is not supported", f->version, 0);
    f->n_tensors = gu64(f);
    f->n_kv = gu64(f);
    const uint8_t *kv_start = f->cur;

    for (uint64_t i = 0; i < f->n_kv; i++) {
        uint64_t kl; const char *k = gstr(f, &kl);
        uint32_t vt = gu32(f);
        if (vt == GGUF_STRING && key_eq(k, kl, "general.architecture")) {
            uint64_t vl; const char *v = gstr(f, &vl);
            size_t cp = vl < sizeof(f->arch) - 1 ? (size_t)vl : sizeof(f->arch) - 1;
            memcpy(f->arch, v, cp);
            break;
        }
        gskip(f, vt);
    }
    f->cur = kv_start;
    for (uint64_t i = 0; i < f->n_kv; i++) {
        uint64_t kl; const char *k = gstr(f, &kl);
        uint32_t vt = gu32(f);
        if (key_eq(k, kl, "general.alignment")) f->align = gread_int(f, vt);
        else if (f->arch[0] && key_arch_eq(k, kl, f->arch, "block_count")) f->n_layer = gread_int(f, vt);
        else if (f->arch[0] && key_arch_eq(k, kl, f->arch, "nextn_predict_layers")) f->n_extra = gread_int(f, vt);
        else {
            if (vt == GGUF_ARRAY && key_eq(k, kl, "tokenizer.ggml.tokens") && f->end - f->cur >= 12) memcpy(&f->n_tokens, f->cur + 4, 8);
            gskip(f, vt);
        }
    }
    if (f->align < 8 || (f->align & 7)) bare_fail("corrupt GGUF alignment", 0, 0);
    if (f->n_tensors > (uint64_t)(f->end - f->cur) / 24) bare_fail("truncated GGUF file", 0, 0);
    f->tensors = malloc((size_t)f->n_tensors * sizeof(gtensor) + 1);
    if (!f->tensors) bare_fail("out of memory", 0, 0);
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        gtensor *t = &f->tensors[i];
        t->name = gstr(f, &t->len);
        uint32_t nd = gu32(f);
        if (nd > 4) bare_fail("corrupt tensor directory", 0, 0);
        for (uint32_t d = 0; d < 4; d++) t->dims[d] = d < nd ? gu64(f) : 1;
        t->type = gu32(f);
        t->off = gu64(f);
    }
    uint64_t data_off = ((uint64_t)(f->cur - f->base) + (uint64_t)f->align - 1) / (uint64_t)f->align * (uint64_t)f->align;
    if (data_off > (uint64_t)(f->end - f->base)) bare_fail("truncated GGUF file", 0, 0);
    f->data = f->base + data_off;
}

int64_t gfile_bytes(const gfile *f, const gtensor *t) {
    int64_t rows = 1, bytes, end;
    for (int d = 0; d < 4; d++) {
        if (t->dims[d] < 1 || t->dims[d] >> 40) return -1;
        if (d && __builtin_mul_overflow(rows, (int64_t)t->dims[d], &rows)) return -1;
    }
    if (is_bare_tile(t->type)) rows = (rows + 31) & ~31ll;
    int64_t row = bare_type_row_bytes(t->type, (int64_t)t->dims[0]);
    if (row < 0 || __builtin_mul_overflow(row, rows, &bytes)) return -1;
    return t->off >> 62 || __builtin_add_overflow((int64_t)t->off, bytes, &end) || end > f->end - f->data ? -2 : bytes;
}

void gfile_close(gfile *f) {
    int err = errno;
    free(f->tensors);
    munmap((void *)f->base, (size_t)(f->end - f->base));
    errno = err;
}

static int ends_ci(const char *s, const char *end) {
    size_t n = strlen(s), e = strlen(end);
    return n >= e && strncasecmp(s + n - e, end, e) == 0;
}

static void pack_describe(const gfile *f, int64_t n_layer, int64_t mode,
                          char *suffix, size_t suf_cap, char *label, size_t lbl_cap) {
    static const struct { const char *suf, *lbl; } by_mode[] = {
        [PACK_AUTO] = {"", ""},          [PACK_B2]   = {"-b2", "B2"},
        [PACK_B3]   = {"-b3", "B3"},     [PACK_B4]   = {"-b4", "B4"},
        [PACK_B4A]  = {"-b4a", "B4A"},   [PACK_B5]   = {"-b5", "B5"},
        [PACK_B6]   = {"-b6", "B6"},     [PACK_B8]   = {"-b8", "B8"},
        [PACK_B16]  = {"-b16", "B16"},   [PACK_BP4]  = {"-bp4", "BP4"},
        [PACK_VQ2]  = {"-vq2", "VQ2"},   [PACK_VQ2M] = {"-vq2m", "VQ2M"},
        [PACK_VQ3]  = {"-vq3", "VQ3"},   [PACK_B4S]  = {"-b4s", "B4S"},
        [PACK_B4AS] = {"-b4as", "B4AS"}, [PACK_VQ2S] = {"-vq2s", "VQ2S"},
        [PACK_VQ3S] = {"-vq3s", "VQ3S"}, [PACK_B12] = {"-b12", "B12"},
    };
    if (mode > PACK_AUTO && mode < (int64_t)(sizeof by_mode / sizeof *by_mode)) {
        snprintf(suffix, suf_cap, "%s", by_mode[mode].suf);
        snprintf(label, lbl_cap, "%s", by_mode[mode].lbl);
        return;
    }
    struct { int64_t type; const char *suf, *lbl; int64_t bytes; } tally[] = {
        {TYPE_B2, "-b2", "B2", 0},       {TYPE_B3, "-b3", "B3", 0},
        {TYPE_B4, "-b4", "B4", 0},       {TYPE_B4A, "-b4a", "B4A", 0},
        {TYPE_B4I, "-b4i", "B4I", 0},    {TYPE_B4M, "-b4m", "B4M", 0},
        {TYPE_B5, "-b5", "B5", 0},       {TYPE_B6, "-b6", "B6", 0},
        {TYPE_B8, "-b8", "B8", 0},       {TYPE_B16, "-b16", "B16", 0},
        {TYPE_BP4, "-bp4", "BP4", 0},    {TYPE_VQ2, "-vq2", "VQ2", 0},
        {TYPE_VQ3, "-vq3", "VQ3", 0},    {TYPE_B4S, "-b4s", "B4S", 0},
        {TYPE_B4AS, "-b4as", "B4AS", 0}, {TYPE_VQ2S, "-vq2s", "VQ2S", 0},
        {TYPE_VQ3S, "-vq3s", "VQ3S", 0}, {TYPE_B12, "-b12", "B12", 0},
    };
    enum { NT = sizeof tally / sizeof *tally };
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        const gtensor *t = &f->tensors[i];
        if (!is_packable_layer_mat(t, mode)) continue;
        int64_t dst_t = choose_bare_type_for(t, n_layer, mode);
        int64_t cols = (int64_t)t->dims[0], rows = ((int64_t)t->dims[1] + 31) & ~31ll;
        int64_t rb = bare_type_row_bytes(dst_t, cols);
        if (rb <= 0) continue;
        for (int k = 0; k < NT; k++) {
            if (tally[k].type == dst_t) { tally[k].bytes += rb * rows; break; }
        }
    }
    for (int i = 0; i < NT; i++) {
        for (int j = i + 1; j < NT; j++) {
            if (tally[j].bytes > tally[i].bytes) {
                __typeof__(tally[0]) tmp = tally[i];
                tally[i] = tally[j];
                tally[j] = tmp;
            }
        }
    }
    if (tally[0].bytes <= 0) {
        if (suf_cap) suffix[0] = 0;
        if (lbl_cap) label[0] = 0;
        return;
    }
    snprintf(suffix, suf_cap, "%s", tally[0].suf);
    size_t pos = 0;
    for (int i = 0; i < NT && tally[i].bytes > 0; i++) {
        int n = snprintf(label + pos, pos < lbl_cap ? lbl_cap - pos : 0, "%s%s", i ? "+" : "", tally[i].lbl);
        if (n > 0) pos += (size_t)n;
        if (pos >= lbl_cap) break;
    }
}

static int resolve_pack_out(const char *out_path, const char *default_stem, const char *default_ext,
                            const char *suffix, char *out_buf, size_t out_cap) {
    if (!out_path) {
        const char *use_suf = (*suffix && ends_ci(default_stem, suffix)) ? "" : suffix;
        int n = snprintf(out_buf, out_cap, "%s%s%s", default_stem, use_suf, default_ext);
        return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
    }
    struct stat ost;
    if (!stat(out_path, &ost) && S_ISDIR(ost.st_mode)) {
        size_t dlen = strlen(out_path);
        while (dlen > 1 && out_path[dlen - 1] == '/') dlen--;
        const char *base = strrchr(default_stem, '/');
        base = base ? base + 1 : default_stem;
        const char *use_suf = (*suffix && ends_ci(base, suffix)) ? "" : suffix;
        int n = snprintf(out_buf, out_cap, "%.*s%s%s%s%s",
                         (int)dlen, out_path, (dlen == 1 && out_path[0] == '/') ? "" : "/",
                         base, use_suf, default_ext);
        return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
    }
    int n = snprintf(out_buf, out_cap, "%s", out_path);
    return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
}

// GGUF, or a folder with a PyTorch or MLX model -> .bare; .bare -> another weight format.
// Resolves default output path with quantization suffix when out_path is NULL (or a directory).
// Returns the size, 0 when there is nothing to change, -1 with errno.
int64_t bare_pack_file_ex(const char *in_path, const char *out_path, int64_t mode,
                          const char *default_stem, const char *default_ext,
                          char *resolved_out, size_t resolved_cap,
                          char *resolved_label, size_t label_cap) {
    __atomic_store_n(&pack_done_bytes, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&pack_total_bytes, 0, __ATOMIC_RELEASE);
    gfile f;
    struct stat st;
    char suffix[16] = "", label[64] = "", out_buf[4096];
    const char *stem = default_stem ? default_stem : in_path;
    const char *ext = default_ext ? default_ext : ".bare";

    if (!stat(in_path, &st) && S_ISDIR(st.st_mode)) {
        hub_open(&f, in_path, mode);
        look_for_short_floats(&f);
        pack_describe(&f, f.n_layer, mode, suffix, sizeof suffix, label, sizeof label);
        if (resolve_pack_out(out_path, stem, ext, suffix, out_buf, sizeof out_buf) != 0) {
            free(f.tensors); free((void *)f.base); errno = ENAMETOOLONG; return -1;
        }
        if (resolved_out && resolved_cap) snprintf(resolved_out, resolved_cap, "%s", out_buf);
        if (resolved_label && label_cap) snprintf(resolved_label, label_cap, "%s", label);
        int64_t size = pack_bare_dir(&f, f.n_layer, out_buf, mode, -1);
        int err = errno;
        free(f.tensors);
        free((void *)f.base);
        errno = err;
        return size;
    }
    gfile_open(&f, in_path);
    for (uint64_t i = 0; i < f.n_tensors; i++) {
        int64_t bytes = gfile_bytes(&f, &f.tensors[i]);
        if (bytes == -1) bare_fail("%.*s has an unsupported type or shape", (int64_t)f.tensors[i].len, (int64_t)f.tensors[i].name);
        if (bytes < 0) bare_fail("%.*s lies outside the file, which is truncated", (int64_t)f.tensors[i].len, (int64_t)f.tensors[i].name);
    }
    if (f.magic == GGUF_MAGIC) look_for_short_floats(&f);
    pack_describe(&f, f.n_layer, mode, suffix, sizeof suffix, label, sizeof label);
    if (resolve_pack_out(out_path, stem, ext, suffix, out_buf, sizeof out_buf) != 0) {
        gfile_close(&f); errno = ENAMETOOLONG; return -1;
    }
    if (resolved_out && resolved_cap) snprintf(resolved_out, resolved_cap, "%s", out_buf);
    if (resolved_label && label_cap) snprintf(resolved_label, label_cap, "%s", label);
    int in_fd = gfile_parts(in_path) > 1 ? -1 : open(in_path, O_RDONLY);
    if (in_fd >= 0) (void)fcntl(in_fd, F_NOCACHE, 1);
    int64_t size = f.magic == BARE_MAGIC && mode == PACK_AUTO ? 0 : pack_bare_dir(&f, f.n_layer, out_buf, mode, in_fd);
    int err = errno;
    if (in_fd >= 0) close(in_fd);
    gfile_close(&f);
    errno = err;
    return size;
}

int64_t bare_pack_file(const char *in_path, const char *out_path, int64_t mode) {
    return bare_pack_file_ex(in_path, out_path, mode, NULL, NULL, NULL, 0, NULL, 0);
}

int64_t model_pack_ex(engine *e, const char *path, int64_t mode) {
    const model *m = (const model *)e->arch;
    if (m->is_bare) return 0;
    return pack_bare_dir(m->dir, e->n_layer, path, mode, -1);
}

int64_t model_pack(engine *e, const char *path) {
    return model_pack_ex(e, path, PACK_AUTO);
}
