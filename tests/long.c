// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Passes of many tokens for models with experts: the logits have to be those of passes of MAX_BATCH.
//   python3 tests/moe.py FOLDER && build/long FOLDER/*.gguf
// --short: one full batch and two more tokens. Qwen4 from disk joins them for the GPU, resident Qwen4 splits them.
// They differ a little: products of few tokens round the activations to 8 bits, those of many tokens and of the GPU do not. Near 1e-2 a token
// chose another expert, whose score was nearly the same; logits of other tokens would be at 1 or more.
#include "model.h"
#include "arch.h"
#include "moe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
extern int64_t model_memory;
enum { N = 1000, MORE = 3, VOCAB = 2048 };  // tokens of the prompt, tokens after it: those read all that the prompt left
static void run(const char *path, int gpu, int stream, int64_t most, int64_t length, float (*out)[VOCAB], int32_t *how) {
    static engine e; static tokenizer t;
    static int32_t tok[N + MORE];
    model_cpu = !gpu;
    if (stream) model_memory = 1;
    model_load(&e, &t, path, 2048, 4, 0);
    model_screen_wait(&e);
    uint32_t s = 7;
    for (int i = 0; i < N + MORE; i++) { s = s * 1664525u + 1013904223u; tok[i] = (int32_t)((s >> 16) % 1000) + 3; }
    how[0] = a_moe_with_gpu; how[1] = 0;
    for (int64_t pos = 0; pos < length;) {
        int64_t n = length - pos < most ? length - pos : most, all = model_batch(&e, n);
        if (all > how[1]) how[1] = (int32_t)all;
        model_forward(&e, tok + pos, all, pos, pos + all == length ? WANT_ALL : WANT_NONE);
        pos += all;
    }
    for (int i = 0;; i++) {
        memcpy(out[i], e.logits, sizeof out[i]);
        if (i == MORE) return;
        model_forward(&e, tok + length + i, 1, length + i, WANT_ALL);
    }
}
int main(int argc, char **argv) {
    static const struct { const char *name; int gpu, stream; int64_t most; double limit; } way[] = {
        {"passes of 128", 0, 0, MAX_BATCH, 0}, {"long", 0, 0, N, 0.3}, {"long, from the disk", 0, 1, N, 0.3}, {"long, GPU", 1, 0, N, 0.3}, {"long, GPU, from the disk", 1, 1, N, 0.3}};
    enum { WAYS = sizeof way / sizeof *way };
    struct shared { float x[WAYS][MORE + 1][VOCAB]; int32_t how[WAYS][2]; } *s = mmap(NULL, sizeof *s, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    int bad = 0;
    int short_prompt = argc > 1 && !strcmp(argv[1], "--short");
    for (int i = 1 + short_prompt; i < argc; i++) {
        printf("%s\n", strrchr(argv[i], '/') ? strrchr(argv[i], '/') + 1 : argv[i]);
        int resident_gpu = -1;
        for (int k = 0; k < WAYS; k++) {
            fflush(stdout);
            int st = 0;
            pid_t p = fork();
            if (!p) { alarm(60); run(argv[i], way[k].gpu, way[k].stream, way[k].most, short_prompt ? MAX_BATCH + 2 : N, s->x[k], s->how[k]); _exit(0); }
            waitpid(p, &st, 0);
            if (st) { printf("   %-26s %s %d\n", way[k].name, WIFSIGNALED(st) ? "signal" : "exit", WIFSIGNALED(st) ? WTERMSIG(st) : WEXITSTATUS(st)); bad++; if (!k) break; continue; }
            printf("   %-26s%s passes of %4d:", way[k].name, s->how[k][0] ? " with the GPU," : "", s->how[k][1]);
            double worst = 0;
            for (int j = 0; j <= MORE; j++) {
                double all = 0, off = 0;
                for (int v = 0; v < VOCAB; v++) { double a = s->x[0][j][v], b = s->x[k][j][v] - a; all += a * a; off += b * b; }
                double r = sqrt(off / all);
                if (r > worst || !(r < 1e30)) worst = r < 1e30 ? r : 1e30;
                printf(" %.1e", r);
            }
            int wrong = !(worst <= way[k].limit);
            // These fixtures choose four experts per token. All downs fit in
            // one buffer, so disk timing must not change the order of the sum.
            if (s->how[k][0] && !way[k].stream) resident_gpu = k;
            if (s->how[k][0] && way[k].stream && resident_gpu >= 0) {
                if (memcmp(s->x[k], s->x[resident_gpu], sizeof s->x[k])) { printf("  GPU logits differ"); wrong = 1; }
                else printf("  identical GPU logits");
            }
            printf("%s\n", wrong ? "  <<< too far" : ""); bad += wrong;
        }
    }
    printf("%s\n", bad ? "FAILED" : "all pass");
    return bad != 0;
}
