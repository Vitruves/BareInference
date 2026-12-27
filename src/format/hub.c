// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// PyTorch and MLX models -> the directory of a GGUF file in memory, whose tensors are read from the original files.
// Supported: Llama, Mistral, Qwen2, Qwen3, Qwen3.5 (text), Gemma 1 to 3 (text) and Phi-3, whole or quantized by MLX.
// MLX has w = scale * code + bias for groups of 32, 64 or 128 columns. Q4_1 and Q5_1 have the same for 32 columns, so that codes
// of 2 to 5 bits are taken over as they are; those of 6 and 8 bits are rounded to Q8_0.
#include "hub.h"
#include "bare.h"
#include "gguf.h"
#include "model.h"
#include "weights.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// ---------------------------------------------------------------- rows

static int64_t from_head(const source *s, int64_t i) {                  // i counts from the first head
    int64_t h = i / s->size;
    return (h % s->keys * (s->values / s->keys) + h / s->keys) * s->size + i % s->size;
}
static int64_t from_col(const source *s, int64_t c) { return s->keys && s->first < 0 ? from_head(s, c) : c; }

static int64_t from_row(const source *s, int64_t r) {
    if (s->keys && s->first >= 0 && r >= s->first) return s->first + from_head(s, r - s->first);
    if (!s->heads) return r;
    int64_t head = s->rows / s->heads, at = r % head;
    return r - at + at % 2 * (head / 2) + at / 2;
}

static void codes(const source *s, const uint8_t *row, int64_t c, uint8_t q[32]) {          // 32 of them from column c: a stream of bits
    const uint8_t *p = row + c * s->bits / 8;
    uint64_t hold = 0;
    for (int i = 0, have = 0; i < 32; i++, have -= s->bits, hold >>= s->bits) {
        while (have < s->bits) hold |= (uint64_t)*p++ << have, have += 8;
        q[i] = (uint8_t)(hold & ((1u << s->bits) - 1));
    }
}

static void floats(const source *s, int64_t r, float *x) {
    if (!s->bits) {
        int turn = s->keys && s->first < 0;
        float *y = turn ? x + s->cols : x;                                                  // the caller has room
        bare_dequant_row(s->type, s->data + r * s->row, s->cols, y);
        for (int64_t c = 0; turn && c < s->cols; c += s->size) memcpy(x + c, y + from_col(s, c), (size_t)s->size * 4);
        if (s->plus != 0) for (int64_t c = 0; c < s->cols; c++) x[c] += s->plus;
        return;
    }
    int64_t groups = s->cols / s->group, each = bare_type_row_bytes(s->side, groups);
    float *d = x + s->cols, *m = d + groups;                                                // the caller has room
    bare_dequant_row(s->side, s->scales + r * each, groups, d);
    bare_dequant_row(s->side, s->biases + r * each, groups, m);
    for (int64_t c = 0; c < s->cols; c += 32) {
        uint8_t q[32];
        int64_t at = from_col(s, c);
        codes(s, s->data + r * s->row, at, q);
        for (int i = 0; i < 32; i++) x[c + i] = d[at / s->group] * q[i] + m[at / s->group];
    }
}

static void half(uint8_t *p, float v) { __fp16 h = (__fp16)v; memcpy(p, &h, 2); }

void source_row(const source *s, int64_t r, int64_t type, uint8_t *out) {
    r = from_row(s, r);
    if (!s->bits && type == s->type && s->plus == 0) {
        int64_t step = s->keys && s->first < 0 ? s->size : s->cols, each = s->row / s->cols;    // F32, F16 or BF16
        for (int64_t c = 0; c < s->cols; c += step) memcpy(out + c * each, s->data + r * s->row + from_col(s, c) * each, (size_t)(step * each));
        return;
    }
    float *x = malloc((size_t)s->cols * 12);
    if (!x) bare_fail("out of memory", 0, 0);
    floats(s, r, x);
    if (type == TYPE_F32) memcpy(out, x, (size_t)s->cols * 4);
    else if (type == TYPE_Q8_0) k_quant_q8_row(x, s->cols, out);
    else if (!s->bits || s->bits > (type == TYPE_Q4_1 ? 4 : 5) || (type != TYPE_Q4_1 && type != TYPE_Q5_1)) bare_fail("internal: no rows of type %lld", type, 0);
    else for (int64_t c = 0; c < s->cols; c += 32) {                                        // the codes as they are
        int64_t at = from_col(s, c);
        float d = x[s->cols + at / s->group], m = x[s->cols + s->cols / s->group + at / s->group];
        uint8_t q[32], *o = out + c / 32 * bare_type_row_bytes(type, 32);
        codes(s, s->data + r * s->row, at, q);
        half(o, d); half(o + 2, m);
        uint8_t *low = o + 4;
        if (type == TYPE_Q5_1) {
            uint32_t high = 0;
            for (int i = 0; i < 32; i++) high |= (uint32_t)(q[i] >> 4 & 1) << i;
            memcpy(o + 4, &high, 4);
            low = o + 8;
        }
        for (int i = 0; i < 16; i++) low[i] = (uint8_t)((q[i] & 15) | (q[16 + i] & 15) << 4);
    }
    free(x);
}

// ---------------------------------------------------------------- writing a GGUF directory

typedef struct { uint8_t *p; size_t n, room; uint64_t entries; } buffer;

static void put(buffer *b, const void *p, size_t n) {
    if (b->n + n > b->room) { b->room = (b->n + n) * 2; if (!(b->p = realloc(b->p, b->room))) bare_fail("out of memory", 0, 0); }
    memcpy(b->p + b->n, p, n);
    b->n += n;
}
static void put32(buffer *b, uint32_t v) { put(b, &v, 4); }
static void put64(buffer *b, uint64_t v) { put(b, &v, 8); }
static void puts_(buffer *b, const char *s, size_t n) { put64(b, n); put(b, s, n); }

static const char *arch;
static void key(buffer *b, const char *k, uint32_t type) {              // "%" stands for the architecture
    char name[96];
    int n = *k == '%' ? snprintf(name, sizeof name, "%s%s", arch, k + 1) : snprintf(name, sizeof name, "%s", k);
    puts_(b, name, (size_t)n);
    put32(b, type);
    b->entries++;
}
static void key_int(buffer *b, const char *k, int64_t v) { key(b, k, GGUF_U32); put32(b, (uint32_t)v); }
static void key_float(buffer *b, const char *k, double v) { float f = (float)v; key(b, k, GGUF_F32); put(b, &f, 4); }
static void key_true(buffer *b, const char *k, int v) { uint8_t t = v != 0; key(b, k, GGUF_BOOL); put(b, &t, 1); }
static void key_text(buffer *b, const char *k, const char *s, size_t n) { key(b, k, GGUF_STRING); puts_(b, s, n); }
static void key_array(buffer *b, const char *k, uint32_t type, uint64_t n) { key(b, k, GGUF_ARRAY); put32(b, type); put64(b, n); }

// ---------------------------------------------------------------- config.json

enum { NORMS_LESS_ONE = 1, POST_NORMS = 2, SWAP_HALVES = 4, GATED_DELTA = 8 };          // how Gemma stores norms; more of them; see source.heads; the recurrent layers of Qwen3.5
static const struct { const char *type, *arch; int flags; } kinds[] = {
    {"llama", "llama", SWAP_HALVES}, {"mistral", "llama", SWAP_HALVES}, {"qwen2", "qwen2", 0}, {"qwen3", "qwen3", 0}, {"phi3", "phi3", 0},
    {"gemma", "gemma", NORMS_LESS_ONE}, {"gemma2", "gemma2", NORMS_LESS_ONE | POST_NORMS},
    {"gemma3_text", "gemma3", NORMS_LESS_ONE | POST_NORMS}, {"gemma3", "gemma3", NORMS_LESS_ONE | POST_NORMS},
    {"qwen3_5_text", "qwen35", NORMS_LESS_ONE | GATED_DELTA}, {"qwen3_5", "qwen35", NORMS_LESS_ONE | GATED_DELTA}};

typedef struct { int flags; int64_t layers, heads, kv, head, turned, keys, values, size; float *stretch; } shape;  // keys, values, size: heads of the recurrent layers; stretch: for turned / 2 rope wavelengths, or NULL

static void read_rope(buffer *b, const json *c, shape *s) {
    const json *rope = json_get(c, "rope_parameters"), *local = json_get(rope, "sliding_attention"), *scaling;
    if (json_get(rope, "full_attention")) rope = json_get(rope, "full_attention");
    int gemma3 = !strcmp(arch, "gemma3");
    double base = json_number(rope, "rope_theta", json_number(c, "rope_theta", gemma3 ? 1e6 : 1e4)), part = json_number(rope, "partial_rotary_factor", json_number(c, "partial_rotary_factor", 1));
    key_float(b, "%.rope.freq_base", base);
    if (gemma3) key_float(b, "%.rope.freq_base_swa", json_number(local, "rope_theta", json_number(c, "rope_local_base_freq", 1e4)));
    int64_t turned = s->turned = (int64_t)((double)s->head * part) & ~1ll;
    key_int(b, "%.rope.dimension_count", turned);
    scaling = rope ? rope : json_get(c, "rope_scaling");
    const char *type = json_text(scaling, "rope_type") ? json_text(scaling, "rope_type") : json_text(scaling, "type");
    if (!type || !strcmp(type, "default")) return;
    double factor = json_number(scaling, "factor", 1);
    int llama3 = !strcmp(type, "llama3");
    if ((!llama3 && strcmp(type, "linear")) || !(factor >= 1)) bare_fail("rope scaling of type %s is not supported", (int64_t)type, 0);
    double low = json_number(scaling, "low_freq_factor", 1), high = json_number(scaling, "high_freq_factor", 4), context = json_number(scaling, "original_max_position_embeddings", 8192);
    if (!(s->stretch = malloc((size_t)turned * 2 + 4))) bare_fail("out of memory", 0, 0);
    for (int64_t i = 0; i < turned / 2; i++) {
        double wave = 2 * M_PI * pow(base, 2 * (double)i / (double)turned), f = factor;
        if (llama3 && wave < context / high) f = 1;
        else if (llama3 && wave <= context / low) { double t = (context / wave - low) / (high - low); f = 1 / ((1 - t) / factor + t); }
        s->stretch[i] = (float)f;
    }
}

static shape read_config(buffer *b, const json *c, const char *folder) {
    const char *type = json_text(c, "model_type");
    size_t k = 0, n = sizeof kinds / sizeof *kinds;
    while (k < n && !(type && !strcmp(type, kinds[k].type))) k++;
    if (k == n) bare_fail("%s: models of type %s are not supported here (llama, mistral, qwen2, qwen3, qwen3_5, gemma, gemma2, gemma3, phi3); a GGUF file may be", (int64_t)folder, (int64_t)(type ? type : "?"));
    if ((!strcmp(type, "gemma3") || !strcmp(type, "qwen3_5")) && json_get(c, "text_config")) c = json_get(c, "text_config");
    arch = kinds[k].arch;
    shape s = {.flags = kinds[k].flags};
    int64_t gemma3 = !strcmp(arch, "gemma3"), width = json_int(c, "hidden_size", 0);
    s.layers = json_int(c, "num_hidden_layers", 0);
    s.heads = json_int(c, "num_attention_heads", gemma3 ? 8 : 0);       // Gemma 3 leaves out what is usual
    s.kv = json_int(c, "num_key_value_heads", gemma3 ? 4 : s.heads);
    if (s.layers < 1 || s.heads < 1 || s.kv < 1 || width < 1) bare_fail("%s/config.json does not say how large the model is", (int64_t)folder, 0);
    s.head = json_int(c, "head_dim", gemma3 || !strcmp(arch, "gemma") || !strcmp(arch, "gemma2") ? 256 : width / s.heads);
    if (s.head < 2) bare_fail("%s/config.json does not say how large the model is", (int64_t)folder, 0);
    if (s.flags & POST_NORMS && json_int(c, "query_pre_attn_scalar", 256) != s.head) bare_fail("%s: this engine scales attention by the head size, the model does not", (int64_t)folder, 0);
    const char *act = json_text(c, "hidden_activation") ? json_text(c, "hidden_activation") : json_text(c, "hidden_act");
    if (act && strcmp(act, "silu") && strncmp(act, "gelu", 4)) bare_fail("%s: activation %s is not supported", (int64_t)folder, (int64_t)act);

    key_text(b, "general.architecture", arch, strlen(arch));
    const char *name = strrchr(folder, '/') ? strrchr(folder, '/') + 1 : folder;
    key_text(b, "general.name", name, strlen(name));
    key_int(b, "%.block_count", s.layers);
    key_int(b, "%.context_length", json_int(c, "max_position_embeddings", gemma3 ? 131072 : 4096));
    key_int(b, "%.embedding_length", width);
    key_int(b, "%.feed_forward_length", json_int(c, "intermediate_size", 0));
    key_int(b, "%.attention.head_count", s.heads);
    key_int(b, "%.attention.head_count_kv", s.kv);
    key_int(b, "%.attention.key_length", s.head);
    key_int(b, "%.attention.value_length", s.head);
    key_float(b, "%.attention.layer_norm_rms_epsilon", json_number(c, "rms_norm_eps", 1e-6));
    if (!strcmp(arch, "gemma2")) {
        key_float(b, "%.attn_logit_softcapping", json_number(c, "attn_logit_softcapping", 50));
        key_float(b, "%.final_logit_softcapping", json_number(c, "final_logit_softcapping", 30));
    }
    int64_t window = json_int(c, "sliding_window", gemma3 ? 4096 : 0), every = json_int(c, "sliding_window_pattern", json_int(c, "_sliding_window_pattern", 6));
    if (json_true(c, "use_sliding_window", 1) && window > 0) {
        const json *types = json_get(c, "layer_types");
        const json *t = types ? types->child : NULL;
        key_int(b, "%.attention.sliding_window", window);
        key_array(b, "%.attention.sliding_window_pattern", GGUF_BOOL, (uint64_t)s.layers);
        for (int64_t l = 0; l < s.layers; l++, t = t ? t->next : NULL) {
            uint8_t near = gemma3 ? every < 1 || (l + 1) % every != 0 : !strcmp(arch, "gemma2") ? l % 2 == 0 : 1;
            if (types) near = t && t->kind == J_STRING && !strcmp(t->s, "sliding_attention");
            put(b, &near, 1);
        }
    }
    if (s.flags & GATED_DELTA) {
        int64_t keys = json_int(c, "linear_num_key_heads", 0), values = json_int(c, "linear_num_value_heads", 0), size = json_int(c, "linear_key_head_dim", 0);
        if (keys < 1 || size < 1 || values < keys || values % keys || size != json_int(c, "linear_value_head_dim", 0))
            bare_fail("%s: recurrent layers with these key and value heads are not supported", (int64_t)folder, 0);
        s.keys = keys; s.values = values; s.size = size;
        key_int(b, "%.ssm.conv_kernel", json_int(c, "linear_conv_kernel_dim", 4));
        key_int(b, "%.ssm.state_size", size);
        key_int(b, "%.ssm.group_count", keys);
        key_int(b, "%.ssm.time_step_rank", values);
        key_int(b, "%.ssm.inner_size", values * size);
        key_int(b, "%.full_attention_interval", json_int(c, "full_attention_interval", 4));
    }
    read_rope(b, c, &s);
    const json *g = json_file(folder, "generation_config.json");
    if (json_true(g, "do_sample", 0)) {
        if (json_number(g, "temperature", 0) > 0) key_float(b, "general.sampling.temp", json_number(g, "temperature", 0));
        if (json_number(g, "top_p", 0) > 0) key_float(b, "general.sampling.top_p", json_number(g, "top_p", 0));
        if (json_int(g, "top_k", 0) > 0) key_int(b, "general.sampling.top_k", json_int(g, "top_k", 0) > TOP_K_MAX ? TOP_K_MAX : json_int(g, "top_k", 0));
    }
    return s;
}

// ---------------------------------------------------------------- tokenizer.json

static const json *find_kind(const json *o, const char *type) {         // a processing step, also inside a Sequence
    if (!o) return NULL;
    if (json_text(o, "type") && !strcmp(json_text(o, "type"), type)) return o;
    static const char *const lists[] = {"normalizers", "pretokenizers", "processors"};
    for (int i = 0; i < 3; i++) {
        const json *list = json_get(o, lists[i]);
        for (const json *m = list ? list->child : NULL; m; m = m->next) { const json *f = find_kind(m, type); if (f) return f; }
    }
    return NULL;
}

typedef struct { const char *s; size_t len; int32_t type; } word;       // types of GGUF: 1 normal, 2 unknown, 3 control, 4 added, 5 unused, 6 byte

static int64_t word_id(const word *w, int64_t n, const json *set, const char *k) {         // of a string or {"content": string}
    const char *s = json_text(set, k) ? json_text(set, k) : json_text(json_get(set, k), "content");
    for (int64_t i = 0; s && i < n; i++) if (w[i].type != 5 && w[i].len == strlen(s) && !memcmp(w[i].s, s, w[i].len)) return i;
    return -1;
}

static void read_tokenizer(buffer *b, const json *config, const char *folder, int64_t n) {
    const json *t = json_file(folder, "tokenizer.json"), *set = json_file(folder, "tokenizer_config.json"), *m = json_get(t, "model"), *vocab = json_get(m, "vocab"), *merges = json_get(m, "merges");
    if (!t) bare_fail("%s has no tokenizer.json", (int64_t)folder, 0);
    if (!vocab || vocab->kind != J_OBJECT || !merges || !merges->len) bare_fail("%s/tokenizer.json is not a BPE tokenizer", (int64_t)folder, 0);
    const json *steps = json_get(t, "pre_tokenizer"), *spaces = find_kind(steps, "Metaspace"), *split = find_kind(steps, "Split");
    int bytes = find_kind(steps, "ByteLevel") != NULL;                  // GPT-2 letters for bytes; else SentencePiece

    word *w = calloc((size_t)n, sizeof *w);
    if (!w) bare_fail("out of memory", 0, 0);
    for (int64_t i = 0; i < n; i++) w[i].type = 5;
    for (const json *v = vocab->child; v; v = v->next) if (v->number >= 0 && v->number < (double)n) {
        int byte = !bytes && v->key_len == 6 && !memcmp(v->key, "<0x", 3) && v->key[5] == '>';
        w[(int64_t)v->number] = (word){v->key, v->key_len, byte ? 6 : 1};
    }
    const json *added = json_get(t, "added_tokens");
    for (const json *v = added ? added->child : NULL; v; v = v->next) {
        const json *s = json_get(v, "content");
        int64_t id = json_int(v, "id", -1);
        if (s && s->kind == J_STRING && id >= 0 && id < n) w[id] = (word){s->s, s->len, json_true(v, "special", 0) ? 3 : 4};
    }
    int64_t unknown = word_id(w, n, m, "unk_token"), bos = word_id(w, n, set, "bos_token"), eos = word_id(w, n, set, "eos_token");
    if (unknown >= 0) w[unknown].type = 2;
    if (bos < 0) bos = json_int(config, "bos_token_id", -1);
    if (eos < 0) { const json *e = json_get(config, "eos_token_id"); eos = e && e->kind == J_ARRAY && e->child ? (int64_t)e->child->number : json_int(config, "eos_token_id", -1); }

    key_text(b, "tokenizer.ggml.model", bytes ? "gpt2" : "llama", bytes ? 4 : 5);
    const char *regex = json_text(json_get(split, "pattern"), "Regex");
    const char *pre = regex && strstr(regex, "\\p{M}") ? "qwen35" : regex && strstr(regex, "\\p{N}{1,3}") ? "llama-bpe" : "qwen2";
    if (bytes) key_text(b, "tokenizer.ggml.pre", pre, strlen(pre));
    static const char qwen[] = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    if (bytes && strcmp(pre, "qwen35") && !(regex && !strcmp(regex, qwen)))
        bare_warn("word splitter differs slightly from Qwen2: some numbers and line breaks may tokenize differently");
    key_array(b, "tokenizer.ggml.tokens", GGUF_STRING, (uint64_t)n);
    for (int64_t i = 0; i < n; i++) {
        char none[32];
        if (w[i].type == 5) puts_(b, none, (size_t)snprintf(none, sizeof none, "[PAD%lld]", i));
        else puts_(b, w[i].s, w[i].len);
    }
    key_array(b, "tokenizer.ggml.token_type", GGUF_I32, (uint64_t)n);
    for (int64_t i = 0; i < n; i++) put32(b, (uint32_t)w[i].type);
    key_array(b, "tokenizer.ggml.merges", GGUF_STRING, merges->len);
    for (const json *p = merges->child; p; p = p->next) {               // "a b" or ["a", "b"]
        if (p->kind == J_STRING) { puts_(b, p->s, p->len); continue; }
        if (p->kind != J_ARRAY || p->len != 2 || p->child->kind != J_STRING || p->child->next->kind != J_STRING) bare_fail("%s/tokenizer.json has a broken merge", (int64_t)folder, 0);
        const json *l = p->child, *r = l->next;
        put64(b, l->len + 1 + r->len); put(b, l->s, l->len); put(b, " ", 1); put(b, r->s, r->len);
    }
    if (bos >= 0 && bos < n) key_int(b, "tokenizer.ggml.bos_token_id", bos);
    if (eos >= 0 && eos < n) key_int(b, "tokenizer.ggml.eos_token_id", eos);
    const json *post = json_get(find_kind(json_get(t, "post_processor"), "TemplateProcessing"), "single");
    int first = post && post->child && json_get(post->child, "SpecialToken") != NULL;    // counts more than add_bos_token: Gemma 2 has both, and they differ
    key_true(b, "tokenizer.ggml.add_bos_token", bos >= 0 && (first || json_true(set, "add_bos_token", 0)));
    if (!bytes) {
        const char *scheme = json_text(spaces, "prepend_scheme");
        key_true(b, "tokenizer.ggml.add_space_prefix", find_kind(json_get(t, "normalizer"), "Prepend") || (spaces && !(scheme && !strcmp(scheme, "never")) && json_true(spaces, "add_prefix_space", 1)));
    }

    const json *chat = json_get(set, "chat_template");
    if (chat && chat->kind == J_ARRAY) {                                // several, by name
        const json *pick = chat->child;
        for (const json *c = pick; c; c = c->next) if (json_text(c, "name") && !strcmp(json_text(c, "name"), "default")) pick = c;
        chat = json_get(pick, "template");
    }
    if (chat && chat->kind == J_STRING) key_text(b, "tokenizer.chat_template", chat->s, chat->len);
    else {
        char *path = NULL, *text = NULL;
        size_t got = 0;
        FILE *in = asprintf(&path, "%s/chat_template.jinja", folder) > 0 ? fopen(path, "rb") : NULL;
        if (in && (text = malloc(1 << 20)) && (got = fread(text, 1, 1 << 20, in))) key_text(b, "tokenizer.chat_template", text, got);
        if (in) fclose(in);
        free(text); free(path);
    }
    free(w);
}

// ---------------------------------------------------------------- tensors

// The name in GGUF. 1, 0 for what a text model does not need, -1 when unknown.
static int rename_tensor(const char *in, char out[80], int flags) {
    static const struct { const char *from, *to; } parts[] = {
        {"self_attn.q_proj", "attn_q"}, {"self_attn.k_proj", "attn_k"}, {"self_attn.v_proj", "attn_v"}, {"self_attn.o_proj", "attn_output"}, {"self_attn.qkv_proj", "attn_qkv"},
        {"self_attn.q_norm", "attn_q_norm"}, {"self_attn.k_norm", "attn_k_norm"}, {"mlp.gate_proj", "ffn_gate"}, {"mlp.up_proj", "ffn_up"}, {"mlp.down_proj", "ffn_down"},
        {"linear_attn.in_proj_qkv", "attn_qkv"}, {"linear_attn.in_proj_z", "attn_gate"}, {"linear_attn.in_proj_a", "ssm_alpha"}, {"linear_attn.in_proj_b", "ssm_beta"},
        {"linear_attn.out_proj", "ssm_out"}, {"linear_attn.conv1d", "ssm_conv1d"}, {"linear_attn.norm", "ssm_norm"}, {"mlp.gate_up_proj", "ffn_up"}, {"input_layernorm", "attn_norm"}, {"pre_feedforward_layernorm", "ffn_norm"}, {"post_feedforward_layernorm", "post_ffw_norm"}};
    static const char *const skipped[] = {"vision_", "visual.", "multi_modal_projector.", "audio_", "rotary_emb.", "embed_vision."};
    for (size_t i = 0; i < sizeof skipped / sizeof *skipped; i++) if (strstr(in, skipped[i])) return 0;
    if (!strncmp(in, "language_model.", 15)) in += 15;
    if (!strncmp(in, "model.", 6)) in += 6;
    if (!strncmp(in, "language_model.", 15)) in += 15;
    if (strstr(in, ".rotary_emb.") || !strncmp(in, "mtp.", 4)) return 0;          // mtp: predicts further tokens
    if (!strcmp(in, "embed_tokens.weight")) return strcpy(out, "token_embd.weight"), 1;
    if (!strcmp(in, "norm.weight")) return strcpy(out, "output_norm.weight"), 1;
    if (!strcmp(in, "lm_head.weight")) return strcpy(out, "output.weight"), 1;
    char *rest;
    if (strncmp(in, "layers.", 7)) return -1;
    long l = strtol(in + 7, &rest, 10);
    if (rest == in + 7 || *rest != '.' || l < 0 || l > 9999) return -1;
    const char *dot = strrchr(++rest, '.');
    if (!strcmp(rest, "linear_attn.A_log")) return snprintf(out, 80, "blk.%ld.ssm_a", l), 1;
    if (!strcmp(rest, "linear_attn.dt_bias")) return snprintf(out, 80, "blk.%ld.ssm_dt.bias", l), 1;
    if (!dot || (strcmp(dot, ".weight") && strcmp(dot, ".bias"))) return -1;
    size_t n = (size_t)(dot - rest);
    const char *to = n == 24 && !memcmp(rest, "post_attention_layernorm", n) ? (flags & POST_NORMS ? "post_attention_norm" : "ffn_norm") : NULL;
    for (size_t i = 0; !to && i < sizeof parts / sizeof *parts; i++) if (strlen(parts[i].from) == n && !memcmp(rest, parts[i].from, n)) to = parts[i].to;
    if (!to) return -1;
    snprintf(out, 80, "blk.%ld.%s%s", l, to, dot);
    return 1;
}

// With more value heads than key heads, those that share a key head stand together in PyTorch; in GGUF, the engine's order, they go round the key heads
static void turn_heads(source *o, const char *name, const shape *s, int vector) {
    if (s->values == s->keys) return;
    if (strstr(name, ".attn_qkv.") || strstr(name, ".ssm_conv1d.")) o->first = 2 * s->keys * s->size, o->size = s->size;
    else if (strstr(name, ".attn_gate.")) o->size = s->size;
    else if (strstr(name, ".ssm_out.")) o->first = -1, o->size = s->size;
    else if (strstr(name, ".ssm_alpha.") || strstr(name, ".ssm_beta.")) o->size = 1;
    else if (vector && (strstr(name, ".ssm_a") || strstr(name, ".ssm_dt."))) o->first = -1, o->size = 1;
    else return;
    o->keys = s->keys; o->values = s->values;
    if ((o->first < 0 ? o->cols : o->rows - o->first) != o->values * o->size || (vector && o->first >= 0) || (o->bits && o->first < 0 && o->size % o->group))
        bare_fail("%s does not match the number of heads", (int64_t)name, 0);
}

static const weight *beside(const weights *all, const char *name, const char *end) {       // x.weight -> x.scales
    char s[512];
    size_t n = strlen(name);
    if (n < 7 || n > 500 || strcmp(name + n - 7, ".weight")) return NULL;
    snprintf(s, sizeof s, "%.*s%s", (int)n - 7, name, end);
    return weights_find(all, s);
}

static source quantized(const weights *all, const weight *w, const json *config) {
    const json *q = json_get(config, "quantization") ? json_get(config, "quantization") : json_get(config, "quantization_config");
    const weight *d = beside(all, w->name, ".scales"), *m = beside(all, w->name, ".biases");
    char module[512];
    snprintf(module, sizeof module, "%.*s", (int)strlen(w->name) - 7, w->name);
    const json *own = json_get(q, module);                              // some layers have their own size
    int64_t group = json_int(own, "group_size", json_int(q, "group_size", 64));
    const char *mode = json_text(own, "mode") ? json_text(own, "mode") : json_text(q, "mode");
    if (mode && strcmp(mode, "affine")) bare_fail("%s: MLX weights in mode %s are not supported", (int64_t)w->name, (int64_t)mode);
    if (!d || !m || w->nd != 2 || d->nd != 2 || m->nd != 2 || d->type < 0 || m->type != d->type || d->shape[0] != w->shape[0] || m->shape[0] != w->shape[0] || m->shape[1] != d->shape[1])
        bare_fail("%s: packed weights without scales and biases like those of MLX", (int64_t)w->name, 0);
    if (group < 32 || group > 4096 || group % 32) bare_fail("%s: groups of %lld weights are not supported", (int64_t)w->name, group);
    int64_t cols = d->shape[1] * group, bits = cols ? w->shape[1] * 32 / cols : 0;
    if (bits < 2 || bits > 8 || bits == 7 || bits * cols != w->shape[1] * 32) bare_fail("%s: codes of an unknown size", (int64_t)w->name, 0);
    return (source){.data = w->data, .type = TYPE_CODES, .cols = cols, .rows = w->shape[0], .row = w->shape[1] * 4,
                    .bits = (int)bits, .group = (int)group, .scales = d->data, .biases = m->data, .side = d->type};
}

void hub_open(gfile *f, const char *folder, int64_t mode) {
    const json *config = json_file(folder, "config.json");
    if (!config) bare_fail("%s has no config.json", (int64_t)folder, 0);
    buffer b = {0}, dir = {0};
    put32(&b, GGUF_MAGIC); put32(&b, 3); put64(&b, 0); put64(&b, 0);    // the counts come last
    shape s = read_config(&b, config, folder);
    weights all = {0};
    weights_read(&all, folder);

    source *from = calloc((size_t)all.n + 1, sizeof *from);
    if (!from) bare_fail("out of memory", 0, 0);
    int64_t n = 0, words = 0;
    const json *text = json_get(config, "text_config") ? json_get(config, "text_config") : config;
    int tied = json_true(text, "tie_word_embeddings", json_true(config, "tie_word_embeddings", !strncmp(arch, "gemma", 5)));
    for (int64_t i = 0; i < all.n; i++) {
        const weight *w = &all.w[i];
        size_t len = strlen(w->name);
        char name[80];
        if (len > 7 && (!strcmp(w->name + len - 7, ".scales") || !strcmp(w->name + len - 7, ".biases"))) continue;     // with their codes
        int known = rename_tensor(w->name, name, s.flags);
        if (!known || (tied && known > 0 && !strcmp(name, "output.weight"))) continue;
        if (known < 0) bare_fail("%s: this engine has no place for it", (int64_t)w->name, 0);
        source *o = &from[n];
        if (w->type == TYPE_CODES) *o = quantized(&all, w, config);
        else if (w->type >= 0 && w->nd == 3 && w->shape[1] == 1) *o = (source){.data = w->data, .type = w->type, .cols = w->shape[2], .rows = w->shape[0]};      // one filter per channel
        else if (w->type < 0 || w->nd < 1 || w->nd > 2) bare_fail("%s is not a plain matrix or vector of F32, F16 or BF16", (int64_t)w->name, 0);
        else *o = (source){.data = w->data, .type = w->type, .cols = w->shape[w->nd - 1], .rows = w->nd > 1 ? w->shape[0] : 1};
        if (o->cols < 1 || o->rows < 1) bare_fail("%s is empty", (int64_t)w->name, 0);
        if (!o->bits) o->row = bare_type_row_bytes(o->type, o->cols);
        int vector = w->nd == 1, layer = !strncmp(name, "blk.", 4);
        if (vector && s.flags & NORMS_LESS_ONE && strstr(name, "norm") && !strstr(name, "ssm_norm")) o->plus = 1;
        if (s.flags & GATED_DELTA) turn_heads(o, name, &s, vector);
        if (strstr(name, ".ssm_a") && vector) {                         // from its logarithm
            float *a = malloc((size_t)o->cols * 4);
            if (!a) bare_fail("out of memory", 0, 0);
            source_row(o, 0, TYPE_F32, (uint8_t *)a);
            for (int64_t k = 0; k < o->cols; k++) a[k] = -expf(a[k]);
            *o = (source){.data = (const uint8_t *)a, .type = TYPE_F32, .cols = o->cols, .rows = 1, .row = o->cols * 4};
        }
        if (s.flags & SWAP_HALVES && (strstr(name, ".attn_q.") || strstr(name, ".attn_k."))) {
            o->heads = strstr(name, ".attn_q.") ? s.heads : s.kv;
            if (vector) bare_fail("%s: biases of attention are not supported in Llama models", (int64_t)w->name, 0);
            if (o->rows % o->heads || o->rows / o->heads % 2) bare_fail("%s does not match the number of heads", (int64_t)w->name, 0);
        }
        // The ggml type it is handed on as. For codes, the closest one, unless they will be rounded to another format anyway
        int64_t type = o->type;
        if (o->bits) {
            int64_t keeps = o->bits < 5 ? TYPE_Q4_1 : o->bits == 5 ? TYPE_Q5_1 : TYPE_Q8_0;
            int same = mode == PACK_AUTO || mode == (o->bits < 5 ? PACK_B4A : o->bits == 5 ? PACK_B5 : PACK_B8);
            type = same || !layer ? keeps : TYPE_F32;
        } else if (vector || w->nd == 3) type = TYPE_F32;
        else if (!layer && mode != PACK_AUTO && mode != PACK_B16 && o->cols % 32 == 0) type = TYPE_Q8_0;   // embeddings with small layers
        if (!strcmp(name, "token_embd.weight")) words = o->rows;
        puts_(&dir, name, strlen(name));
        put32(&dir, vector ? 1 : 2);
        put64(&dir, (uint64_t)o->cols);
        if (!vector) put64(&dir, (uint64_t)o->rows);
        put32(&dir, (uint32_t)type);
        put64(&dir, 0);
        n++;
    }
    if (words < 64) bare_fail("%s has no word embeddings", (int64_t)folder, 0);
    if (s.stretch) {
        from[n++] = (source){.data = (const uint8_t *)s.stretch, .type = TYPE_F32, .cols = s.turned / 2, .rows = 1, .row = s.turned * 2};
        puts_(&dir, "rope_freqs.weight", 17);
        put32(&dir, 1); put64(&dir, (uint64_t)s.turned / 2); put32(&dir, TYPE_F32); put64(&dir, 0);
    }
    read_tokenizer(&b, text, folder, words);
    memcpy(b.p + 8, &n, 8);
    memcpy(b.p + 16, &b.entries, 8);
    put(&b, dir.p, dir.n);
    while (b.n % 64) put(&b, "", 1);
    free(dir.p);
    gfile_parse(f, b.p, b.n, folder);
    f->from = from;
}
