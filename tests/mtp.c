// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Generation with a head that guesses tokens: every logit has to be the same, to the last bit, as with one token at a time.
//   python3 tests/mtp.py FOLDER && build/mtp FOLDER/*
// Right guesses, wrong ones, single tokens and pieces of a prompt follow each other at random, for several numbers of threads.
// STREAM=1 compares streaming against a resident CPU reference, without
// prompt pieces (their sum order depends on residency). Use STREAM=metal
// for adaptive sharing or STREAM=gpu for all expert projections on Metal.
#include "model.h"
#include "arch.h"
#include "moe.h"
#include "experts.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
extern int64_t model_memory;
enum { N = 160, ROUNDS = 2 };
static uint64_t hash(const engine *e) {
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = 0; i < e->n_vocab; i++) { uint32_t u; memcpy(&u, e->logits + i, 4); h = (h ^ u) * 1099511628211ull; }
    return h;
}
static uint32_t state;
static uint32_t next(uint32_t n) { state = state * 1664525u + 1013904223u; return (state >> 16) % n; }

// guess 0: one token at a time. Pieces of a prompt are the same in both, their products are not those of single tokens
static int run(const char *path, int64_t threads, int guess, uint64_t (*h)[N], char (*what)[N], int64_t *right) {
    static engine e; static tokenizer t;
    const char *stream = getenv("STREAM");
    model_gpu_only = guess && stream && !strcmp(stream, "gpu");
    int gpu = model_gpu_only || (guess && stream && !strcmp(stream, "metal"));
    model_cpu = !gpu; model_mtp = guess;
    if (guess && stream) model_memory = 1;
    model_load(&e, &t, path, 256, threads, 0);
    model_screen_wait(&e);
    e.fix->rank = 8;
    arch *a = ((model *)e.arch)->ext;
    if (guess && (!a || !a->mtp.has)) { printf("no head: "); return 3; }
    int32_t tok[N + 1];
    static uint8_t piece[N];
    for (int r = 0; r < ROUNDS; r++) {
        state = 77 + (uint32_t)r;
        for (int i = 0; i <= N; i++) tok[i] = (int32_t)next(1000) + 3;
        memset(piece, 0, sizeof piece);
        int whole = !stream;
        piece[0] = r && whole ? 40 : 1;
        if (whole) for (int i = 41; i < N - 12; i += 12) if (next(3) == 0) { int at = i + (int)next(4); piece[at] = (uint8_t)(2 + next(7)); }
        state = 5 + (uint32_t)(threads + r);
        for (int64_t pos = 0; pos < N;) {
            int64_t n = piece[pos] ? piece[pos] : 1;
            int64_t free = 0;                               // tokens until the next piece
            while (pos + free < N && !piece[pos + free]) free++;
            uint32_t how = guess && !piece[pos] ? next(4) : 0;
            if (how == 1 && free > 1) {                     // what arch_step does, with the right token as the guess
                int64_t from = a->mtp.done;
                a->mtp.on = 1; a->mtp.text[pos] = tok[pos];
                a->mtp.from = from; a->mtp.n = pos - from; a->mtp.row = 0;
                a->mtp.now = MTP_HEAD; model_forward(&e, a->mtp.text + from + 1, pos - from, from, WANT_TOP); a->mtp.now = 0;
                a->mtp.done = pos; a->mtp.guess = tok[pos + 1]; a->mtp.unsure = 1;
                model_forward(&e, tok + pos, 2, pos, WANT_TOP);
                if (a->m->screen_bits == 2 && a->mtp.screened != pos + 2) {
                    fprintf(stderr, "missing scores for the prediction at %lld\n", pos + 1);
                    return 5;
                }
                a->mtp.unsure = 0;
                what[r][pos] = 'a'; h[r][pos++] = hash(&e);
                arch_step(&e, tok[pos], pos);
                what[r][pos] = 'b'; h[r][pos++] = hash(&e);
                ++*right;
                continue;
            }
            if (how >= 2) {                                 // a guess, nearly always wrong; computed with the token, or not
                a->mtp.way = a->mtp.best = 1; a->mtp.left = 9; a->mtp.pass[0] = a->mtp.pass[1] = 1;
                float sure = (float)next(2);
                for (int i = 0; i < MT_LEVELS; i++) a->mtp.rate[i] = sure;
                arch_step(&e, tok[pos], pos);
            }
            else model_forward(&e, tok + pos, n, pos, WANT_TOP);
            what[r][pos + n - 1] = how >= 2 ? 'w' : (char)('0' + (n < 10 ? n : 10)); h[r][pos + n - 1] = hash(&e);
            pos += n;
        }
    }
    if (model_gpu_only && !a_moe_gpu_full) { fprintf(stderr, "missing Metal projections\n"); return 4; }
    if (gpu && gx_busy() <= 0) { fprintf(stderr, "no Metal decode work\n"); return 4; }
    return 0;
}
int main(int argc, char **argv) {
    static const int64_t threads[] = {4, 1, 3, 8, 12};
    int bad = 0;
    struct shared { uint64_t h[2][ROUNDS][N]; char what[ROUNDS][N]; int64_t right; } *s = mmap(NULL, sizeof *s, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    for (int i = 1; i < argc; i++) {
        const char *name = strrchr(argv[i], '/') ? strrchr(argv[i], '/') + 1 : argv[i];
        int wrong = 0, st = 0;
        for (size_t k = 0; k < sizeof threads / sizeof *threads && !wrong; k++) for (int guess = k > 0; guess < 2 && !wrong; guess++) {
            fflush(stdout);
            memset(s->h[guess], 0, sizeof s->h[guess]); s->right = 0;
            pid_t p = fork();
            if (!p) { alarm(60); int r = run(argv[i], threads[k], guess, s->h[guess], s->what, &s->right); fflush(stdout); _exit(r); }
            waitpid(p, &st, 0);
            if (st) { printf("%-24s %lld threads, %s: %s %d\n", name, threads[k], guess ? "guesses" : "one at a time", WIFSIGNALED(st) ? "signal" : "exit", WIFSIGNALED(st) ? WTERMSIG(st) : WEXITSTATUS(st)); wrong = 1; }
            else if (guess) for (int r = 0; r < ROUNDS && !wrong; r++) for (int j = 0; j < N; j++) if (s->h[0][r][j] != s->h[1][r][j]) {
                // the passes that led there: a and b, a guess that was right; w, any other; a number, so many tokens
                printf("%-24s %lld threads: other logits in round %d at %d, passes %.*s\n", name, threads[k], r, j, j < 12 ? j + 1 : 12, s->what[r] + (j < 12 ? 0 : j - 11)); wrong = 1; break;
            }
        }
        if (!wrong) printf("%-24s ok, %lld right guesses\n", name, s->right);
        bad += wrong;
    }
    printf("%d of %d pass\n", argc - 1 - bad, argc - 1);
    return bad != 0;
}
