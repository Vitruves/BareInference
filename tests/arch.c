// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The passes of src/arch against llama.cpp, on small random models: build/arch FILE.gguf... Each file runs in its own process.
// llama.cpp rounds the input of products with quantized weights to 8 bits, which alone gives an NMSE of 1e-3 to 1e-2. FILE=REFERENCE lets
// it read another file instead, the same weights as F32 (llama-quantize --allow-requantize FILE REFERENCE f32): then only our errors count.
// TEXT=1 uses the tokens of a real text instead of random ones, for real models.
// STREAM=1 reads the experts from the disk as they are needed, as for models larger than the memory.
#include "model.h"
#include "stream.h"
#include "ggml.h"
struct gguf_context;
#include "llama.h"
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static void quiet(enum ggml_log_level l, const char *s, void *p) { (void)p; if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }

static int one(char *path) {
    char *ref = strchr(path, '=');
    if (ref) *ref++ = 0; else ref = path;
    static const int steps[] = {40, 1, 1, 1, 1, 5, 1, 3, 20, 1, 1, 2, 9, 1, 1, 1};     // tokens per pass
    const char *name = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *lm = llama_model_load_from_file(ref, mp);
    if (!lm) { printf("%-28s llama.cpp cannot load it\n", name); return 2; }
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = 4; cp.n_threads_batch = 4;
    // EXACT=1: a reference that rounds less, with 32 bits in the cache and in the sums of attention. By default both have 16.
    if (getenv("EXACT")) { cp.type_k = cp.type_v = GGML_TYPE_F32; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; }
    struct llama_context *lc = llama_init_from_model(lm, cp);
    if (!lc) { printf("%-28s llama.cpp cannot run it\n", name); return 2; }
    int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(lm));

    static engine e; static tokenizer t;
    if (getenv("STREAM")) model_memory = 1;                 // the least room for experts: nearly all of them are read again and again
    model_load(&e, &t, path, 256, 4, 0);
    if (e.n_vocab < n_vocab) n_vocab = (int)e.n_vocab;
    int32_t tokens[256];
    srand(7);
    int32_t range = n_vocab < 128 ? n_vocab : 128;
    for (int i = 0; i < 256; i++) tokens[i] = rand() % range;
    if (getenv("TEXT")) {                                   // for real models: random tokens are nothing they know
        const char *text = "The harbour was quiet that morning. Two fishermen were mending their nets while a dog slept in the sun, and the old lighthouse, "
            "which had been closed since 1987, threw its long shadow over the water. \"Will it rain?\" asked the younger one. The other looked at the sky for a "
            "while before he answered:\n\n1. The wind comes from the west.\n2. The swallows fly low.\n\nint main(void) {\n    return 0;\n}\n\nEn résumé, il pleuvra "
            "avant midi, et la mer sera forte. They packed up their things and walked back to the village, where the baker had just opened his shop.";
        int k = llama_tokenize(llama_model_get_vocab(lm), text, (int32_t)strlen(text), tokens, 256, true, false);
        if (k < 90) { printf("%-28s no text for it\n", name); return 2; }
    }
    double worst = 0, first = 0; int pos = 0, same = 0, all = 0; int worst_n = 0, worst_pos = 0;
    int verbose = getenv("V") != NULL;
    for (size_t s = 0; s < sizeof steps / sizeof *steps; s++) {
        int n = steps[s];
        struct llama_batch b = llama_batch_get_one(tokens + pos, n);
        // The graph of cogvlm makes a row of logits for every token, asked for or not, and llama_decode would hand out the first
        int8_t ask[256];
        memset(ask, 1, sizeof ask);
        if (strstr(name, "cogvlm")) b.logits = ask;
        if (llama_decode(lc, b)) { printf("%-28s llama_decode failed\n", name); return 2; }
        const float *want = llama_get_logits_ith(lc, -1);
        model_forward(&e, tokens + pos, n, pos, WANT_ALL);
        double d = 0, q = 0; int wi = 0, gi = 0;
        for (int i = 0; i < n_vocab; i++) {
            double x = want[i], y = e.logits[i];
            d += (x - y) * (x - y); q += x * x;
            if (want[i] > want[wi]) wi = i;
            if (e.logits[i] > e.logits[gi]) gi = i;
        }
        double r = q > 0 ? d / q : d;
        if (!(r == r)) r = 1e9;
        if (verbose) printf("  pass %2zu: %2d tokens at %3d  nmse %.2e  best %d %d\n", s, n, pos, r, wi, gi);
        if (s == 0) first = r;
        if (r > worst) { worst = r; worst_n = n; worst_pos = pos; }
        same += wi == gi; all++;
        pos += n;
    }
    if (getenv("STREAM")) { double share; int64_t bytes; a_stream_stats(&share, &bytes); printf("[%.0f %% here, %.1f MB read] ", share * 100, (double)bytes * 1e-6); }
    double limit = getenv("LIMIT") ? atof(getenv("LIMIT")) : 1e-4;
    printf("%-28s %s  first pass %.1e  worst %.1e (%d tokens at %d)  same best token %d/%d\n", name, worst < limit ? "ok  " : "BAD ", first, worst, worst_n, worst_pos, same, all);
    return worst < limit ? 0 : 1;
}

int main(int argc, char **argv) {
    int bad = 0;
    for (int i = 1; i < argc; i++) {
        fflush(stdout);
        if (getenv("NOFORK")) return one(argv[i]);          // for a debugger
        pid_t p = fork();
        if (!p) { alarm(getenv("TEXT") ? 600 : 60); int r = one(argv[i]); fflush(stdout); _exit(r); }
        int st = 0;
        waitpid(p, &st, 0);
        if (WIFSIGNALED(st)) printf("%-28s died of signal %d\n", argv[i], WTERMSIG(st));
        else if (WEXITSTATUS(st) == 1) {}
        bad += st != 0;
    }
    printf("%d of %d pass\n", argc - 1 - bad, argc - 1);
    return bad != 0;
}
