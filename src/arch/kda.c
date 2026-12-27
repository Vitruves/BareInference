// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Delta nets with more to them than the one of gdn.c: kda.h
#include "state.h"

void k_delta_net_run(float *s, const dnet *d, int64_t n, const float (*kk)[4]);        // recur.S
void k_delta_net(float *s, const dnet *d, int64_t n) {
    if (d->cols >= 32 && k_state_unit(d->rows, d->cols, n * d->steps)) { k_delta_many(s, d, n); return; }
    float kk[MAX_BATCH * 4][4];             // of a token: [i][j] k_i . k_j, [i][3] k_i . q
    for (int64_t t = 0; t < n; t++) for (int64_t i = 0; i < d->steps; i++) {
        const float *k = d->k + t * d->s;
        for (int64_t j = i + 1; j < d->steps; j++) kk[4 * t + i][j] = k_dotf(k + i * d->ks, k + j * d->ks, (size_t)d->cols);
        kk[4 * t + i][3] = k_dotf(k + i * d->ks, d->q + t * d->s, (size_t)d->cols);
    }
    k_delta_net_run(s, d, n, kk);
}
