// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The IQ2_S fixture from mtp.py has eight primary slots per layer at
// both budgets. The second leaves spare pages for evicted experts.
// Compare all logits, including after the prompt takes those pages back.
#include "stream.h"
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

enum { ROUNDS = 3, STEPS = 32, VOCAB = 2048 };
typedef struct {
    float logits[ROUNDS][STEPS + 1][VOCAB];
    int64_t bytes;
    int gpu;
} result;

static int run(const char *path, int gpu, int extra, result *r) {
    static engine e;
    static tokenizer t;
    model_cpu = !gpu;
    model_mtp = 1;
    model_memory = extra ? 22000000 : 1;
    model_load(&e, &t, path, 1024, 4, 0);
    model_screen_wait(&e);
    int64_t layers;
    amoe *const *list = a_stream_layers(&layers);
    if (!layers || e.n_vocab != VOCAB || !list[0]->live) return 1;
    stream *s = list[0]->live;
    r->gpu = a_moe_with_gpu;
    int32_t tokens[1024];
    uint32_t seed = 41;
    for (int i = 0; i < 1024; i++) {
        seed = seed * 1664525u + 1013904223u;
        tokens[i] = 3 + (seed >> 16) % 1000;
    }
    int pos = 0;
    for (int i = 0; i < ROUNDS; i++) {
        for (int j = 0; j <= STEPS; j++) {
            // The middle prompt is split across GPU rounds and reads ahead.
            int n = j ? 2 : i == 1 ? 384 : 130;
            model_forward(&e, tokens + pos, n, pos, WANT_ALL);
            memcpy(r->logits[i][j], e.logits, sizeof r->logits[i][j]);
            if ((s->capacity > s->slots) != (extra && j > 0)) return 2;
            pos += n;
        }
    }
    double share;
    a_stream_stats(&share, &r->bytes);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    result *r = mmap(NULL, 2 * sizeof *r, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    if (r == MAP_FAILED) return 1;
    for (int gpu = 0; gpu <= 1; gpu++) {
        for (int extra = 0; extra <= 1; extra++) {
            pid_t pid = fork();
            if (!pid) { alarm(60); _exit(run(argv[1], gpu, extra, r + extra)); }
            int status;
            if (pid < 0 || waitpid(pid, &status, 0) != pid || status) return 1;
        }
        if (r[0].gpu != r[1].gpu || memcmp(r[0].logits, r[1].logits, sizeof r[0].logits)) {
            fprintf(stderr, "different output with reused expert pages\n");
            return 1;
        }
        printf("%s: identical logits, %lld vs %lld bytes read\n", r[1].gpu ? "Metal" : "CPU", r[0].bytes, r[1].bytes);
        if (r[1].bytes >= r[0].bytes) return 1;
    }
    return 0;
}
