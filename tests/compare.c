// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Universal comparison of BareInference vs llama.cpp on ANY GGUF model (Qwen3, Qwen3.5, Gemma 4, Llama, ...):
// token ids (texts + random fuzz + detokenize), then CPU & Metal logits, shortlist, and AGX3 machine code.
#include "model.h"
#include <Accelerate/Accelerate.h>
#include <llama.h>
#include <math.h>
#include <stdarg.h>
#include <errno.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Noreturn void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); fputc('\n', stderr); exit(1);
}
static void quiet(enum ggml_log_level l, const char *s, void *u) { (void)u; if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }

static const char *texts[] = {
    "Hello, world! It's 2024; we've 12345 apples... don't you'LL see?\n\n  Indented\tline  \n",
    "L'été dernier, j'ai mangé à Besançon : c'était « délicieux », n'est-ce pas ?  Œuvre, naïve, ÇA.",
    "深圳是一座城市。今天天气很好,我们去公园吧!日本語のテキスト、カタカナ。 한국어 문장입니다.",
    "Привет, мир! Ελληνικά, עברית, العربية ١٢٣, हिन्दी में नमस्ते, ไทย, x² ½ Ⅷ ①",
    "int main(void) {\n    for (int i = 0; i < 10; i++) {\r\n\t\tprintf(\"%d\\n\", i);\n    }\n}\n",
    "👩‍👩‍👧‍👦 emoji 🎉🎉  \u00a0\u2003 spaces   \n \n\n   end   ", " ", "\n", "'", "a", "   'S 'ſ <|im_end|>",
};
static const char *article =
    "The history of computing hardware covers the developments from early simple devices to aid calculation to modern day "
    "computers. The first aids to computation were purely mechanical devices which required the operator to set up the initial "
    "values of an elementary arithmetic operation, then manipulate the device to obtain the result. Later, computers represented "
    "numbers in a continuous form, for instance distance along a scale, rotation of a shaft, or a voltage. Numbers could also be "
    "represented in the form of digits, automatically manipulated by a mechanism.\n\nLa photosynthèse est le processus par lequel "
    "les plantes, les algues et certaines bactéries convertissent l'énergie lumineuse en énergie chimique. Elle consomme du "
    "dioxyde de carbone et de l'eau, et produit du dioxygène et des glucides.\n\ndef fibonacci(n):\n    a, b = 0, 1\n    "
    "while a < n:\n        print(a, end=' ')\n        a, b = b, a + b\n\n北京是中华人民共和国的首都,是全国的政治中心、文化中心。";

static int check_tokens(const tokenizer *t, const struct llama_vocab *v, const char *s) {
    int len = (int)strlen(s);
    int32_t *a = malloc((size_t)(len + 8) * 4), *b = malloc((size_t)(len + 8) * 4);
    int na = (int)tokenize(t, s, (size_t)len, a), nb = llama_tokenize(v, s, len, b, len + 8, false, false);
    int same = na == nb && !memcmp(a, b, (size_t)na * 4);
    if (!same) {
        int i = 0; while (i < na && i < nb && a[i] == b[i]) i++;
        printf("  tokens differ at %d (%d vs %d ids) in: %.80s\n", i, na, nb, s);
    }
    free(a); free(b);
    return same;
}

static uint32_t random_char(void) {
    static const uint32_t range[][2] = {{32, 126}, {32, 126}, {97, 122}, {97, 122}, {9, 13}, {32, 33}, {0xa0, 0x24f}, {0x300, 0x5ff},
        {0x900, 0xdff}, {0x2000, 0x2bff}, {0x3000, 0x30ff}, {0x4e00, 0x9fff}, {0xac00, 0xd7a3}, {0x1f300, 0x1f6ff}, {48, 57}, {39, 39}};
    for (;;) {
        const uint32_t *r = range[arc4random_uniform(16)], c = r[0] + arc4random_uniform(r[1] - r[0] + 1);
        if (c != 0x0c5c && c != 0x0cdc) return c;
    }
}
static size_t put_utf8(char *o, uint32_t c) {
    if (c < 0x80) { o[0] = (char)c; return 1; }
    if (c < 0x800) { o[0] = (char)(0xc0 | c >> 6); o[1] = (char)(0x80 | (c & 63)); return 2; }
    if (c < 0x10000) { o[0] = (char)(0xe0 | c >> 12); o[1] = (char)(0x80 | (c >> 6 & 63)); o[2] = (char)(0x80 | (c & 63)); return 3; }
    o[0] = (char)(0xf0 | c >> 18); o[1] = (char)(0x80 | (c >> 12 & 63)); o[2] = (char)(0x80 | (c >> 6 & 63)); o[3] = (char)(0x80 | (c & 63)); return 4;
}

static float *llama_all(const char *path, int gpu, const int32_t *tok, int n, int vocab) {
    struct llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t none[] = {NULL};
    if (gpu) mp.n_gpu_layers = 99; else { mp.n_gpu_layers = 0; mp.devices = none; mp.use_extra_bufts = false; }
    struct llama_model *m = llama_model_load_from_file(path, mp);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4;
    struct llama_context *c = m ? llama_init_from_model(m, cp) : NULL;
    if (!c) die("llama.cpp cannot load %s", path);
    struct llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; i++) { b.token[i] = tok[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    if (llama_decode(c, b)) die("llama_decode failed");
    float *out = malloc((size_t)n * (size_t)vocab * 4);
    for (int i = 0; i < n; i++) memcpy(out + (size_t)i * (size_t)vocab, llama_get_logits_ith(c, i), (size_t)vocab * 4);
    llama_batch_free(b); llama_free(c); llama_model_free(m);
    return out;
}

typedef struct { double rms, kl, kl_max; int top1, n; } stats;
static void compare(stats *s, const float *p, const float *q, int vocab) {
    static float a[1 << 19], b[1 << 19];
    int64_t ap = k_argmax(p, (size_t)vocab), aq = k_argmax(q, (size_t)vocab);
    double zp = 0, zq = 0, d2 = 0, kl = 0;
    for (int i = 0; i < vocab; i++) { a[i] = p[i] - p[ap]; b[i] = q[i] - q[aq]; }
    vvexpf(a, a, &vocab); vvexpf(b, b, &vocab);
    for (int i = 0; i < vocab; i++) { zp += (double)a[i]; zq += (double)b[i]; d2 += (double)(p[i] - q[i]) * (p[i] - q[i]); }
    double shift = q[aq] + log(zq) - p[ap] - log(zp);
    for (int i = 0; i < vocab; i++) kl += a[i] / zp * (p[i] - q[i] + shift);
    s->rms += sqrt(d2 / vocab); s->kl += kl; s->kl_max = fmax(s->kl_max, kl); s->top1 += ap == aq; s->n++;
}
static void report(const char *name, stats s) {
    printf("%-34s top-1 %d/%d   rms diff %.4f   KL mean %.2e max %.2e\n", name, s.top1, s.n, s.rms / s.n, s.kl / s.n, s.kl_max);
}

// The output screen against the full logits, on conversations: these hold the special tokens (<think>, <|im_end|>...),
// whose rows are unlike all others. The 20 best tokens of the full logits must come out of the screen, to the last bit.
static int check_screen(const char *path, size_t asked) {
    static const char *const ask[] = {"Explique la bataille de Midway en 200 mots", "What is 2+2?", "Say yes.", "Write a Python function that reverses a list.", "用一句话介绍北京。",
        "You have a tool get_weather(city). Call it for Paris with <tool_call> tags in JSON.", "ما هي عاصمة مصر؟", "Bonjour !"};
    enum { TOP = 20, MAKE = 40, ROOM = 256 };
    engine e; tokenizer t;
    model_load(&e, &t, path, 512, 4, 0);
    model *m = (model *)e.arch;
    model_cpu_init(&e); tokenizer_init(&t); model_setup_chat(m, &t, NULL, 0);
    e.fix->rank = m->top_k > TOP ? m->top_k : TOP;           // as in main.c
    size_t vocab = (size_t)e.n_vocab;
    uint8_t *stop = calloc(vocab, 1); model_stops(m, &t, stop);
    int failed = 0;
    for (int gpu = 0; gpu < 3; gpu++) {                       // 2: the GPU scores with the output matrix itself
        if (gpu == 1 && !model_gpu_init(&e)) { puts("no Metal"); break; }
        if (gpu == 2 && (model_gpu_mode() != 0 || e.n_vocab % 64 || !model_gpu_output(e.output, bare_type_row_bytes(e.out_type, e.n_embd) * e.n_vocab))) break;
        int n = 0, first = 0, any = 0, bits = 0, special = 0, ends = 0; long kept = 0;
        for (size_t a = 0; a < asked * 2 && a < sizeof ask / sizeof *ask * 2; a++) {
            static int32_t tok[ROOM + MAKE], id[ROOM + MAKE][TOP]; static float val[ROOM + MAKE][TOP];
            int64_t len = model_chat(m, &t, ask[a / 2], strlen(ask[a / 2]), a & 1, tok), end = len + MAKE;
            #define PASS(want) do { if (gpu) { if (!(gpu == 2 && want == WANT_TOP ? model_forward_gpu_direct(&e, tok + i, 1, i) : model_forward_gpu(&e, tok + i, 1, i, want))) die("GPU error"); } else model_forward(&e, tok + i, 1, i, want); } while (0)
            for (int64_t i = 0; i < end; i++) {
                PASS(WANT_ALL);
                for (int k = 0; k < TOP; k++) { int64_t b = k_argmax(e.logits, vocab); id[i][k] = (int32_t)b; val[i][k] = e.logits[b]; e.logits[b] = -INFINITY; }
                if (i >= len - 1) { tok[i + 1] = id[i][0]; if (stop[id[i][0]]) { ends++; end = i + 1; } }
            }
            for (int64_t i = 0; i < end; i++, n++) {
                PASS(WANT_TOP);
                special += t.types[id[i][0]] == 3 || t.types[id[i][0]] == 4;
                for (int k = 0; k < TOP; k++) { float v = e.logits[id[i][k]]; if (v == -INFINITY) { any++; first += !k; } else bits += v != val[i][k]; }
                for (size_t j = 0; j < vocab; j++) kept += e.logits[j] != -INFINITY;
            }
        }
        printf("%s screen, %d positions (best token special %d times, %d ends): best token missed %d, top-%d tokens missed %d, inexact %d; %.1f %% of the rows computed\n",
               gpu == 2 ? "Metal without" : gpu ? "Metal" : "CPU  ", n, special, ends, first, TOP, any, bits, 100.0 * (double)kept / n / (double)vocab);
        failed |= first || any || (!gpu && bits);         // Metal computes the full logits itself, in 16-bit floats
    }
    puts(failed ? "FAIL" : "PASS");
    return failed;
}

// The unified .bare form of any model against the GGUF it was made from (CPU NEON + GPU AGX3, decode & prefill).
static int check_packed(const char *path) {
    char file[] = "/tmp/bare-test-XXXXXX";
    int fd = mkstemp(file);
    if (fd < 0) die("cannot write in /tmp");
    close(fd);
    if (bare_pack_file(path, file, PACK_AUTO) != -1 || errno != EEXIST) die("FAIL: wrote over a file");
    unlink(file);
    int64_t size = bare_pack_file(path, file, PACK_AUTO);
    if (size < 0) die("cannot write in /tmp");
    if (!size) { puts("skipped: this model is already .bare"); return 0; }

    enum { N = 16 };
    int32_t tok[N];
    for (int i = 0; i < N; i++) tok[i] = 1000 + i * 77;
    engine *ea = calloc(1, sizeof *ea), *eb = calloc(1, sizeof *eb);
    tokenizer ta, tb;
    model_load(ea, &ta, path, 256, 4, 0); model_cpu_init(ea);
    model_load(eb, &tb, file, 256, 4, 0); model_cpu_init(eb);
    size_t v = (size_t)ea->n_vocab;
    float *ra = malloc(v * 4 * (N + 1)), *rb = malloc(v * 4 * (N + 1));

    // 1. CPU NEON decode (N tokens) + batched prefill
    for (int i = 0; i < N; i++) {
        model_forward(ea, tok + i, 1, i, WANT_ALL); memcpy(ra + v * (size_t)i, ea->logits, v * 4);
        model_forward(eb, tok + i, 1, i, WANT_ALL); memcpy(rb + v * (size_t)i, eb->logits, v * 4);
    }
    model_forward(ea, tok, N, 0, WANT_ALL); memcpy(ra + v * N, ea->logits, v * 4);
    model_forward(eb, tok, N, 0, WANT_ALL); memcpy(rb + v * N, eb->logits, v * 4);
    stats cd = {0}, cp = {0};
    for (int i = 0; i < N; i++) compare(&cd, ra + v * (size_t)i, rb + v * (size_t)i, (int)v);
    compare(&cp, ra + v * N, rb + v * N, (int)v);
    report(".bare vs GGUF CPU decode",  cd);
    report(".bare vs GGUF CPU prefill", cp);
    int bad = (cd.top1 < N || cd.kl_max > 1e-3 || cp.top1 < 1 || cp.kl_max > 1e-3);

    // 2. GPU AGX3 decode + batched prefill (sequential: single global Metal state)
    if (model_gpu_init(ea)) {
        for (int i = 0; i < N; i++) {
            if (!model_forward_gpu(ea, tok + i, 1, i, WANT_ALL)) die("GPU error (GGUF)");
            memcpy(ra + v * (size_t)i, ea->logits, v * 4);
        }
        if (!model_forward_gpu(ea, tok, N, 0, WANT_ALL)) die("GPU prefill error (GGUF)");
        memcpy(ra + v * N, ea->logits, v * 4);
        if (model_gpu_init(eb)) {
            for (int i = 0; i < N; i++) {
                if (!model_forward_gpu(eb, tok + i, 1, i, WANT_ALL)) die("GPU error (.bare)");
                memcpy(rb + v * (size_t)i, eb->logits, v * 4);
            }
            if (!model_forward_gpu(eb, tok, N, 0, WANT_ALL)) die("GPU prefill error (.bare)");
            memcpy(rb + v * N, eb->logits, v * 4);
            stats gd = {0}, gp = {0};
            for (int i = 0; i < N; i++) compare(&gd, ra + v * (size_t)i, rb + v * (size_t)i, (int)v);
            compare(&gp, ra + v * N, rb + v * N, (int)v);
            report(".bare vs GGUF GPU decode",  gd);
            report(".bare vs GGUF GPU prefill", gp);
            bad |= (gd.top1 < N || gd.kl_max > 5e-3 || gp.top1 < 1 || gp.kl_max > 5e-3);
        }
    }
    free(ra); free(rb);
    unlink(file);
    puts(bad ? "FAIL" : "PASS");
    return bad;
}

int main(int argc, char **argv) {
    if (argc < 3) die("usage: compare tokens|logits|amx|screen|packed model.gguf [max_positions, or questions for screen]");
    if (!strcmp(argv[1], "screen")) return check_screen(argv[2], argc > 3 ? strtoul(argv[3], NULL, 10) : 8);
    if (!strcmp(argv[1], "packed")) return check_packed(argv[2]);
    int only_tokens = !strcmp(argv[1], "tokens"), only_amx = !strcmp(argv[1], "amx");
    const char *path = argv[2];
    int limit = argc > 3 ? atoi(argv[3]) : 0;
    llama_log_set(quiet, NULL);
    ggml_backend_load_all();

    // Tokenize first via llama.cpp vocabulary when comparing logits, so llama.cpp frees RAM before our load (critical for 12B on 16GB!)
    if (!only_tokens && !only_amx && limit > 0) {
        // Large model path: load reference BEFORE BareInference to keep peak RAM < 16 GB!
        struct llama_model_params vp = llama_model_default_params(); vp.vocab_only = true;
        struct llama_model *vm = llama_model_load_from_file(path, vp);
        if (!vm) die("llama.cpp cannot load %s", path);
        const struct llama_vocab *v = llama_model_get_vocab(vm);
        int32_t tok[1024]; int n = 0;
        int vocab = llama_vocab_n_tokens(v);
        if (llama_vocab_get_add_bos(v)) tok[n++] = llama_vocab_bos(v);
        n += llama_tokenize(v, article, (int)strlen(article), tok + n, 1024 - n, false, false);
        llama_model_free(vm);
        if (limit < n) n = limit;
        float *ref = llama_all(path, 0, tok, n, vocab);
        float *ref_gpu = llama_all(path, 1, tok, n, vocab);
        stats noise = {0}, dec = {0}, pre = {0}, gdec = {0}, gpre = {0};
        for (int i = 0; i < n; i++) compare(&noise, ref + (size_t)i * vocab, ref_gpu + (size_t)i * vocab, vocab);
        int use_gpu_ref = (noise.kl / noise.n > 0.005);
        float *truth = use_gpu_ref ? ref_gpu : ref;
        free(use_gpu_ref ? ref : ref_gpu);
        printf("logits over %d positions, reference = llama.cpp %s\n", n, use_gpu_ref ? "Metal (CPU/Metal diverged)" : "CPU");
        report("  llama.cpp CPU vs Metal", noise);

        static engine e; static tokenizer t;
        model_load(&e, &t, path, 1024, 4, 0);
        model_cpu_init(&e);
        for (int i = 0; i < n; i++) {
            model_forward(&e, tok + i, 1, i, WANT_ALL);
            compare(&dec, truth + (size_t)i * vocab, e.logits, vocab);
        }
        report("  NEON, token by token", dec);
        model_forward(&e, tok, n, 0, WANT_ALL);
        compare(&pre, truth + (size_t)(n - 1) * vocab, e.logits, vocab);
        report("  NEON, batched prefill", pre);
        if (!model_gpu_init(&e)) die("Metal unavailable");
        for (int i = 0; i < n; i++) {
            if (!model_forward_gpu(&e, tok + i, 1, i, WANT_ALL)) die("GPU error");
            compare(&gdec, truth + (size_t)i * vocab, e.logits, vocab);
        }
        report("  Metal, token by token", gdec);
        if (!model_forward_gpu(&e, tok, n, 0, WANT_ALL)) die("GPU error");
        compare(&gpre, truth + (size_t)(n - 1) * vocab, e.logits, vocab);
        report("  Metal, batched prefill", gpre);
        double neon_tol = fmax(0.02, 2.0 * noise.kl_max);
        int bad = dec.kl / dec.n > neon_tol || pre.kl / pre.n > neon_tol || gdec.kl / gdec.n > 0.02 || gpre.kl / gpre.n > 0.02;
        puts(bad ? "FAIL" : "PASS");
        free(truth);
        return bad;
    }

    static engine e; static tokenizer t;
    model_load(&e, &t, path, only_tokens ? 4096 : 1024, 4, !only_tokens && !only_amx);
    model *m = (model *)e.arch;
    const struct layer *layers4 = e.layers4;
    e.layers4 = NULL;
    model_cpu_init(&e);
    tokenizer_init(&t);

    if (only_tokens) {
        struct llama_model_params vp = llama_model_default_params();
        vp.vocab_only = true;
        struct llama_model *vm = llama_model_load_from_file(path, vp);
        if (!vm) die("llama.cpp cannot load the vocabulary");
        const struct llama_vocab *v = llama_model_get_vocab(vm);
        int ok = 0, n_texts = sizeof texts / sizeof *texts;
        for (int i = 0; i < n_texts; i++) ok += check_tokens(&t, v, texts[i]);
        printf("tokenizer: texts %d/%d\n", ok, n_texts);
        int fuzz_ok = 0, fuzz = 3000, shown = 0;
        for (int i = 0; i < fuzz; i++) {
            char s[256]; size_t n = 0;
            for (uint32_t k = 1 + arc4random_uniform(40); k; k--) n += put_utf8(s + n, random_char());
            s[n] = 0;
            int same = check_tokens(&t, v, s);
            shown += !same; fuzz_ok += same;
            if (shown >= 8) { fuzz = i + 1; break; }
        }
        printf("tokenizer: random strings %d/%d\n", fuzz_ok, fuzz);
        int bad = ok != n_texts || fuzz_ok != fuzz;
        puts(bad ? "FAIL" : "PASS");
        return bad;
    }

    int vocab = (int)e.n_vocab;
    int32_t tok[1024]; int n = 0;
    if (m->add_bos && t.bos > 0) tok[n++] = t.bos;
    n += (int)tokenize(&t, article, strlen(article), tok + n);

    if (only_amx) {
        if (!model_amx_init(&e)) { puts("skipped: no AMX for this model/CPU"); return 0; }
        float *ref = llama_all(path, 0, tok, n, vocab), *first = malloc((size_t)vocab * 4);
        stats one = {0}, many = {0};
        int races = 0;
        for (int i = 0; i < n; i++) { model_forward(&e, tok + i, 1, i, WANT_ALL); compare(&one, ref + (size_t)i * vocab, e.logits, vocab); }
        for (int len = 2; len <= n; len += len < 34 ? 1 : 23) {
            for (int i = 0; i < len; i += MAX_BATCH) { int b = len - i < MAX_BATCH ? len - i : MAX_BATCH; model_forward(&e, tok + i, b, i, i + b == len); }
            compare(&many, ref + (size_t)(len - 1) * vocab, e.logits, vocab);
        }
        for (int r = 0; r < 100; r++) {
            model_forward(&e, tok, 1, 0, 0); model_forward(&e, tok + 1, 3, 1, 0); model_forward(&e, tok + 4, 2, 4, 1);
            if (!r) memcpy(first, e.logits, (size_t)vocab * 4);
            races += memcmp(first, e.logits, (size_t)vocab * 4) != 0;
        }
        report("  AMX, token by token", one);
        report("  AMX, batched prefill", many);
        printf("repeated passes that differ: %d/100\n", races);
        int bad = races || one.kl / one.n > 0.01 || many.kl / many.n > 0.01;
        puts(bad ? "FAIL" : "PASS");
        return bad;
    }

    float *cpu = llama_all(path, 0, tok, n, vocab), *gpu = llama_all(path, 1, tok, n, vocab);
    stats noise = {0}, dec = {0}, pre = {0}, fast = {0};
    int missed = 0, wrong = 0, missed20 = 0;
    float *full = malloc((size_t)vocab * 4);
    for (int i = 0; i < n; i++) {
        model_forward(&e, tok + i, 1, i, WANT_ALL);
        compare(&dec, cpu + (size_t)i * vocab, e.logits, vocab);
        if (m->n_rec == 0) {
            memcpy(full, e.logits, (size_t)vocab * 4);
            int64_t best = k_argmax(full, (size_t)vocab);
            model_forward(&e, tok + i, 1, i, WANT_TOP);
            missed += k_argmax(e.logits, (size_t)vocab) != best;
            for (int j = 0; j < vocab; j++) wrong += e.logits[j] != -INFINITY && e.logits[j] != full[j];
            for (int k = 0; k < 20; k++) {
                int64_t b = k_argmax(full, (size_t)vocab);
                missed20 += e.logits[b] == -INFINITY;
                full[b] = -INFINITY;
            }
        }
        compare(&noise, cpu + (size_t)i * vocab, gpu + (size_t)i * vocab, vocab);
    }
    if (layers4) {
        e.layers4 = layers4;
        for (int i = 0; i < n; i++) { model_forward(&e, tok + i, 1, i, WANT_ALL); compare(&fast, cpu + (size_t)i * vocab, e.logits, vocab); }
        e.layers4 = NULL;
    }
    for (int len = 2; len <= n; len += len < 20 ? 1 : 23) {
        for (int i = 0; i < len; i += MAX_BATCH) { int b = len - i < MAX_BATCH ? len - i : MAX_BATCH; model_forward(&e, tok + i, b, i, i + b == len); }
        compare(&pre, cpu + (size_t)(len - 1) * vocab, e.logits, vocab);
    }
    int races = 0;
    float *first = malloc((size_t)vocab * 4);
    for (int r = 0; r < 100; r++) {
        model_forward(&e, tok, 2, 0, 0); model_forward(&e, tok + 2, 2, 2, 0); model_forward(&e, tok + 4, 2, 4, 1);
        if (!r) memcpy(first, e.logits, (size_t)vocab * 4);
        races += memcmp(first, e.logits, (size_t)vocab * 4) != 0;
    }
    printf("repeated passes that differ: %d/100\n", races);
    printf("logits over %d positions, reference = llama.cpp CPU (%s)\n", n, m->arch_name);
    report("  llama.cpp Metal (noise scale)", noise);
    report("  this engine, token by token", dec);
    report("  this engine, batched prefill", pre);
    if (fast.n) report("  this engine, 4-bit --fast", fast);

    stats gdec = {0}, gpre = {0}, mix = {0};
    int gpu_top = 0, gn = 0;
    if (!model_gpu_init(&e)) die("Metal is not available");
    for (int i = 0; i < n; i++) {
        if (!model_forward_gpu(&e, tok + i, 1, i, WANT_ALL)) die("GPU error");
        compare(&gdec, cpu + (size_t)i * vocab, e.logits, vocab);
        if (m->n_rec == 0 && i % 4 == 0) {
            int64_t best = k_argmax(e.logits, (size_t)vocab);
            memcpy(full, e.logits, (size_t)vocab * 4);
            model_forward_gpu(&e, tok + i, 1, i, WANT_TOP);
            gpu_top += e.logits[best] != -INFINITY && full[k_argmax(e.logits, (size_t)vocab)] > full[best] - 0.15f;
            gn++;
        }
    }
    for (int len = 2; len < n; len += len < 20 ? 1 : 23) {
        if (!model_forward_gpu(&e, tok, len, 0, WANT_ALL)) die("GPU error");
        compare(&gpre, cpu + (size_t)(len - 1) * vocab, e.logits, vocab);
        model_forward(&e, tok + len, 1, len, WANT_ALL);
        compare(&mix, cpu + (size_t)len * vocab, e.logits, vocab);
    }
    report("  Metal, token by token", gdec);
    report("  Metal, batched prefill", gpre);
    report("  NEON after a Metal prefill", mix);
    if (gn) printf("Metal screen agrees with the full logits %d/%d\n", gpu_top, gn);
    if (m->n_rec == 0) printf("output screen: best token missed %d/%d, top-20 tokens missed %d/%d, inexact logits %d\n", missed, n, missed20, 20 * n, wrong);
    int bad = missed || missed20 || wrong || races || gpu_top != gn || gdec.kl / gdec.n > 0.02 || gpre.kl / gpre.n > 0.02 || dec.kl / dec.n > 0.02 || pre.kl / pre.n > 0.02;
    puts(bad ? "FAIL" : "PASS");
    return bad;
}
