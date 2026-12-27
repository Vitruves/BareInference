// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Single tokens again and again, with the efficiency cores helping: every bit of the logits must be the same as with the
// weights in the order of the file, also when more threads than cores make the helpers late.
#include "model.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static volatile int busy = 1;
static void *spin(void *u) { while (busy) {} return u; }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    enum { N = 6, ROUNDS = 300, LOADED = 10 };
    engine e; tokenizer t;
    model_load(&e, &t, argv[1], 64, 4, argc > 2);          // a second argument: the 4-bit weights
    model_cpu_init(&e);
    const struct layer *r4 = e.layers_r4;
    size_t size = (size_t)e.n_vocab * 4;
    float *first = malloc(size * N * 2);
    int differ = 0, passes = 0;
    pthread_t noise[6];
    for (int r = 0; r < ROUNDS; r++) {
        e.layers_r4 = r < 2 ? NULL : r4;                   // the reference: weights in the order of the file
        if (r == ROUNDS - LOADED) for (int i = 0; i < 6; i++) pthread_create(noise + i, NULL, spin, NULL);
        for (int i = 0; i < N; i++, passes++) {
            int all = (r + i) & 1;                         // both ends of a pass
            e.turns = 64; e.times[0] = INT64_MAX; e.times[1] = r & 2 ? 1 : INT64_MAX;   // two rounds without helpers, two with
            bare_forward(&e, (int32_t[]){1000 + i * 777}, 1, i, all ? WANT_ALL : WANT_TOP);
            float *f = first + (size_t)(i * 2 + all) * (size_t)e.n_vocab;
            if (r < 2) memcpy(f, e.logits, size); else differ += memcmp(f, e.logits, size) != 0;
        }
    }
    busy = 0;
    printf("%lld helpers: %d of %d single passes differ\n%s\n", e.n_helpers, differ, passes, differ ? "FAIL" : "PASS");
    return differ != 0;
}
