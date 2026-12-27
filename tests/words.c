// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The tokenizer against llama.cpp: build/words VOCAB.gguf... [rounds=N]. Needs files with a BPE or SentencePiece vocabulary; weights are not read.
// Every text of FILE.inp (as in llama.cpp/models) and random mixes of awkward pieces must give the same ids.
#include "bare.h"
#include "../ggml/include/gguf.h"               // the one of llama.cpp
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *s; uint64_t len; } text;          // as the tokenizer struct has them

static const char *meta(struct gguf_context *g, const char *key) {
    int64_t k = gguf_find_key(g, key);
    return k < 0 ? "" : gguf_get_val_str(g, k);
}

static int64_t strings(struct gguf_context *g, const char *key, text **out) {
    int64_t k = gguf_find_key(g, key);
    if (k < 0) return 0;
    int64_t n = (int64_t)gguf_get_arr_n(g, k);
    *out = malloc((size_t)n * sizeof **out);
    for (int64_t i = 0; i < n; i++) { (*out)[i].s = gguf_get_arr_str(g, k, (size_t)i); (*out)[i].len = strlen((*out)[i].s); }
    return n;
}

static int check(const tokenizer *t, const struct llama_vocab *v, const char *s, size_t n, int show) {
    static int32_t mine[1 << 16], want[1 << 16];
    int64_t a = n ? tokenize(t, s, n, mine) : 0;
    int32_t b = llama_tokenize(v, s, (int32_t)n, want, 1 << 16, false, false);
    if (a == b && !memcmp(mine, want, (size_t)a * 4)) return 0;
    if (show) {
        printf("  differs on \"%.*s\"\n    mine", (int)n, s);
        for (int64_t i = 0; i < a && i < 24; i++) printf(" %d", mine[i]);
        printf("\n    want");
        for (int32_t i = 0; i < b && i < 24; i++) printf(" %d", want[i]);
        puts("");
    }
    return 1;
}

static void quiet(enum ggml_log_level l, const char *s, void *u) { (void)l; (void)s; (void)u; }

int main(int argc, char **argv) {
    static const char *const bits[] = {"a", "the", " the", "Hello", " World", "É", "é", "ß", "'s", "'S", "'ll", "'re", "'", "1", "2", "12", "123", "4567", " 2024", "٣", "½", " ", "  ", "   ",
        "\n", "\r\n", "\n\n", "\t", "\u00a0", "\u3000", ".", ",", "!?", "...", "/", "//", "_", "-", "$", "+", "<", "|", "~", "[", "](", ")", "{", "}", "\\", "\"", "#", "你", "好", "世界", "の", "カタ",
        "ー", "한글", "สวัสดี", "\u0301", "\u200d", "🦙", "👨‍👩‍👧", "न", "म", "्", "مرحبا", "。", "！", "“", "—", "…", "«", "𐐀", "𠀀", "SHOUT", "camelCase", "int main() {\n", "    return 0;\n", "©", "€", "\t\t\t", "        ", "\n\n\n\n\n", "<table>", "</h1>", "<think>", "<tool_call>", "[INST]"};
    int rounds = 2000, bad = 0;
    llama_backend_init();
    llama_log_set(quiet, NULL);
    for (int f = 1; f < argc; f++) if (sscanf(argv[f], "rounds=%d", &rounds) != 1) {
        struct gguf_context *g = gguf_init_from_file(argv[f], (struct gguf_init_params){.no_alloc = true});
        struct llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        struct llama_model *lm = llama_model_load_from_file(argv[f], mp);
        if (!g || !lm) { printf("%s: cannot be read\n", argv[f]); bad++; continue; }
        const struct llama_vocab *v = llama_model_get_vocab(lm);
        const char *model = meta(g, "tokenizer.ggml.model"), *pre = meta(g, "tokenizer.ggml.pre");
        tokenizer *t = calloc(1, sizeof *t);
        text *tokens = NULL, *merges = NULL;
        t->n_tokens = strings(g, "tokenizer.ggml.tokens", &tokens);
        t->tokens = (void *)tokens;
        t->n_merges = strings(g, "tokenizer.ggml.merges", &merges);
        size_t size = 0, at = 0;
        for (int64_t i = 0; i < t->n_merges; i++) size += 8 + merges[i].len;
        uint8_t *m = malloc(size + 8);
        for (int64_t i = 0; i < t->n_merges; i++) { memcpy(m + at, &merges[i].len, 8); memcpy(m + at + 8, merges[i].s, merges[i].len); at += 8 + merges[i].len; }
        t->merges = m;
        int64_t k = gguf_find_key(g, "tokenizer.ggml.token_type");
        if (k >= 0) t->types = gguf_get_arr_data(g, k);
        k = gguf_find_key(g, "tokenizer.ggml.scores");
        if (k >= 0) t->scores = gguf_get_arr_data(g, k);
        int is_sp = !strcmp(model, "gemma4") || !strcmp(model, "llama"), bos = is_sp;
        if (is_sp) {
            k = gguf_find_key(g, "tokenizer.ggml.add_space_prefix");
            tokenizer_use_sp(t, k >= 0 ? gguf_get_val_bool(g, k) : strcmp(model, "gemma4") != 0);
        } else if (strcmp(model, "gpt2") || !t->n_merges) { printf("%-40s %s: not a vocabulary this engine reads\n", strrchr(argv[f], '/') + 1, model); continue; }
        else t->marks = split_rule(pre, &t->whole, &bos);
        split_added(t);
        tokenizer_init(t);

        int wrong = 0, n = 0;
        char path[1024];
        snprintf(path, sizeof path, "%s.inp", argv[f]);
        FILE *in = fopen(path, "rb");
        if (in) {
            static char all[1 << 20];
            size_t len = fread(all, 1, sizeof all - 1, in);
            fclose(in);
            all[len] = 0;
            for (char *s = all, *e; s; s = e ? e + 21 : NULL, n++) {
                e = strstr(s, "\n__ggml_vocab_test__\n");
                wrong += check(t, v, s, e ? (size_t)(e - s) : strlen(s), wrong < 3);
            }
        }
        srand(7);
        for (int r = 0; r < rounds; r++, n++) {
            char s[1024] = "";
            for (int i = 1 + rand() % 16; i; i--) strcat(s, bits[(size_t)rand() % (sizeof bits / sizeof *bits)]);
            wrong += check(t, v, s, strlen(s), wrong < 3);
        }
        printf("%-40s %-10s %-16s %d texts, %d differ\n", strrchr(argv[f], '/') ? strrchr(argv[f], '/') + 1 : argv[f], model, pre, n, wrong);
        bad += wrong != 0;
        llama_model_free(lm);
    }
    return bad != 0;
}
