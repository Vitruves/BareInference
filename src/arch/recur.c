// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Kernels of the recurrent layers. The rows of a state do not depend on each other: a few of them go through all tokens before
// the next ones, so that a prompt works in the first cache. And a decay need not touch the state at every token: with S = M G for
// a running factor G only M changes by what is added, divided by G, and the products take G back in. The last token leaves S.
#include "state.h"
#include <string.h>

#define SUMS(a) vpaddq_f32(vpaddq_f32((a)[0], (a)[1]), vpaddq_f32((a)[2], (a)[3]))
#define TINY 1e-18f                                                     // a factor below this goes into the state before the end
#define INLINE static inline __attribute__((always_inline))

// ---------------------------------------------------------------- S = decay S + x B', y = S C

void k_scan_run(const scan *g, const float (*f)[4], int64_t n);            // recur.S; f: what multiplies x, the sums, the state before the token
void k_scan(const scan *g, int64_t n) {
    if (n >= 24 && g->cols >= 64 && k_state_unit(g->rows, g->cols, n)) { k_scan_many(g, n); return; }
    float f[MAX_BATCH][4];
    float G = 1;
    for (int64_t t = 0; t < n; t++) {
        float next = G * g->decay[t * g->ds];
        int into = t == n - 1 || next < TINY;
        G = into ? 1 : next;
        f[t][0] = (g->dt ? g->dt[t * g->ds] : 1) / G; f[t][1] = G; f[t][2] = into ? next : 1;
    }
    k_scan_run(g, f, n);
}

// ---------------------------------------------------------------- S = S decay, S += beta (v - S k) k', y = S q

void k_delta_run(const delta *g, const float (*f)[4], int64_t n);          // recur.S; f: k . q, the factor a token reads with, that of what it adds
static delta delta_from(delta g, int64_t t) { g.q += t * g.s; g.k += t * g.s; g.w += t * g.s; g.v += t * g.s; g.beta += t * g.bs; g.y += t * g.ys; return g; }

// ---- 32 tokens at once on the matrix unit. All they need of the state before them is S k and S q; what they add for each other
// follows from k . k and k . q; and the state gets it all at the end, as one product of matrices
enum { GROUP = 32, FEWEST = 12 };                                      // for fewer tokens the loops above are as fast
typedef struct { float in[GDN_DIM][GDN_DIM + 2 * GROUP], out[2][GROUP][GDN_DIM + GROUP], k[GROUP][GDN_DIM], e[GROUP][GDN_DIM]; } group;
static int matrix_unit;
__attribute__((constructor)) static void look(void) { matrix_unit = amx_fp_available() != 0; }

INLINE void turn(const float32x4_t *a, float *to) {                     // 4 rows -> 4 columns of group.in
    enum { W = GDN_DIM + 2 * GROUP };
    float64x2_t p = vreinterpretq_f64_f32(vtrn1q_f32(a[0], a[1])), q = vreinterpretq_f64_f32(vtrn2q_f32(a[0], a[1]));
    float64x2_t r = vreinterpretq_f64_f32(vtrn1q_f32(a[2], a[3])), s = vreinterpretq_f64_f32(vtrn2q_f32(a[2], a[3]));
    vst1q_f32(to, vreinterpretq_f32_f64(vtrn1q_f64(p, r))); vst1q_f32(to + W, vreinterpretq_f32_f64(vtrn1q_f64(q, s)));
    vst1q_f32(to + 2 * W, vreinterpretq_f32_f64(vtrn2q_f64(p, r))); vst1q_f32(to + 3 * W, vreinterpretq_f32_f64(vtrn2q_f64(q, s)));
}
static void delta_group(const delta *g, const float *decay, int64_t ds, int64_t n) {
    enum { D = GDN_DIM };
    static const float none[D];
    group w __attribute__((aligned(256)));
    float before[GROUP], after[GROUP], f = 1;                           // the product of the decays up to a token, of those after it
    float32x4_t a[8], b[8];
    for (int64_t t = 0; t < n; t++) before[t] = f *= decay[t * ds];
    f = 1;
    for (int64_t t = n - 1; t >= 0; t--) { after[t] = f; f *= decay[t * ds]; }
    for (int R = 0; R < D; R += 16) for (int c = 0; c < D; c += 4) for (int r = R; r < R + 16; r += 4) {
        float *s = g->state + r * D + c;
        for (int i = 0; i < 4; i++) { a[i] = vld1q_f32(s + i * D); vst1q_f32(s + i * D, vmulq_n_f32(a[i], f)); }
        turn(a, w.in[c] + r);
    }
    for (int64_t t = 0; t < GROUP; t += 4) {
        const float *k[4], *q[4];
        for (int i = 0; i < 4; i++) { k[i] = t + i < n ? g->k + (t + i) * g->s : none; q[i] = t + i < n ? g->q + (t + i) * g->s : none; }
        for (int c = 0; c < D; c += 4) {
            for (int i = 0; i < 4; i++) { a[i] = vld1q_f32(k[i] + c); b[i] = vld1q_f32(q[i] + c); vst1q_f32(w.k[t + i] + c, vmulq_n_f32(a[i], t + i < n ? after[t + i] : 0)); }
            turn(a, w.in[c] + D + t); turn(b, w.in[c] + D + GROUP + t);
        }
    }
    k_amx_delta_products(w.in, w.out);
    for (int64_t t = 0; t < n; t++) {
        const float *sk = w.out[0][t], *sq = w.out[1][t], *v = g->v + t * g->s;
        float *y = g->y + t * g->ys, ck[GROUP], cq[GROUP], kq = sq[D + t], beta = g->beta[t * g->bs];
        f = decay[t * ds];
        for (int64_t s = t - 1; s >= 0; s--) { ck[s] = f * sk[D + s]; cq[s] = f * sq[D + s]; f *= decay[s * ds]; }
        for (int r = 0; r < D; r += 32) {
            for (int i = 0; i < 8; i++) { a[i] = vmulq_n_f32(vld1q_f32(sk + r + 4 * i), before[t]); b[i] = vmulq_n_f32(vld1q_f32(sq + r + 4 * i), before[t]); }
            for (int64_t s = 0; s < t; s++) for (int i = 0; i < 8; i++) {
                float32x4_t e = vld1q_f32(w.e[s] + r + 4 * i);
                a[i] = vfmaq_n_f32(a[i], e, ck[s]); b[i] = vfmaq_n_f32(b[i], e, cq[s]);
            }
            for (int i = 0; i < 8; i++) {
                float32x4_t e = vmulq_n_f32(vsubq_f32(vld1q_f32(v + r + 4 * i), a[i]), beta);
                vst1q_f32(w.e[t] + r + 4 * i, e);
                vst1q_f32(y + r + 4 * i, vmulq_n_f32(vfmaq_n_f32(b[i], e, kq), g->scale));
            }
        }
    }
    if (n < GROUP) memset(w.e[n], 0, (size_t)(GROUP - n) * sizeof w.e[0]);
    k_amx_delta_update(g->state, w.k, w.e);
}

void k_delta_one(const delta *p, const float *decay, int64_t ds, int64_t n) {
    float f[MAX_BATCH][4], G = 1;                                       // k . q; the factor when a token reads; that of what it adds
    int64_t from = 0;
    delta g = *p;
    g.w = g.k; g.end = NULL;
    if (matrix_unit && g.d == GDN_DIM && !((uintptr_t)g.state & 127)) for (int64_t m; n >= FEWEST; n -= m) {
        m = n < GROUP ? n : GROUP;
        delta_group(&g, decay, ds, m);
        g = delta_from(g, m); decay += m * ds;
    }
    for (int64_t t = 0; t < n; t++) {
        float next = G * decay[t * ds];
        int last = t == n - 1 || next < TINY;
        f[t][0] = k_dotf(g.k + t * g.s, g.q + t * g.s, (size_t)g.d); f[t][1] = next; f[t][2] = last ? 1 : 1 / next;
        G = last ? 1 : next;
        if (last) { delta e = delta_from(g, from); k_delta_run(&e, f + from, t + 1 - from); from = t + 1; }
    }
}
void k_delta_late_run(const delta *g, const float (*f)[4], int64_t n, delta_late *l, int64_t take, int64_t leave);     // recur.S
_Static_assert(offsetof(delta_late, k) == 64 && offsetof(delta_late, e) == 576, "recur.S");
void k_delta_late(const delta *g, const float *decay, int64_t ds, int64_t n, delta_late *l, int take, int leave) {
    float f[FEW_TOKENS][4];
    for (int64_t t = 0; t < n; t++) { f[t][0] = k_dotf(g->k + t * g->s, g->q + t * g->s, (size_t)g->d); f[t][1] = decay[t * ds]; f[t][2] = 1; }
    k_delta_late_run(g, f, n, l, take, leave);
    if (!leave) return;
    memcpy(l->k, g->k + (n - 1) * g->s, sizeof l->k);
    l->decay = decay[(n - 1) * ds];
}
// A head of Qwen3.5 for forward.S and spec.c: the result replaces v. gates: [n][decay of vh heads, beta of vh heads], from this head on;
// s: floats between the tokens of q, k and v
void k_delta(float *state, const float *q, const float *k, float *v, const float *gates, int64_t vh, int64_t s, int64_t n) {
    k_delta_one(&(delta){.state = state, .y = v, .d = GDN_DIM, .q = q, .k = k, .v = v, .beta = gates + vh, .s = s, .bs = 2 * vh, .ys = s,
                         .scale = 0.08838834764f}, gates, 2 * vh, n);
}
void k_delta_columns(const delta *p, float *q, float *k, float *decay, int64_t n) {
    if (p->d >= 32 && k_state_unit(p->d, p->d, n)) {
        k_delta_many(p->state, &(dnet){.rows = p->d, .cols = p->d, .steps = 1, .q = q, .k = k, .v = p->v, .beta = p->beta, .decay = decay, .out = p->y,
                                       .s = p->s, .ds = p->s, .bt = p->bs, .os = p->ys, .scale = p->scale}, n);
        return;
    }
    float f[MAX_BATCH][4], G[256] __attribute__((aligned(64)));
    int64_t from = 0, d = p->d;
    delta g = *p;
    g.q = q; g.k = k; g.w = decay; g.end = G;
    for (int64_t i = 0; i < d; i++) G[i] = 1;
    for (int64_t t = 0; t < n; t++) {
        float *kt = k + t * g.s, *qt = q + t * g.s, *e = decay + t * g.s;
        float32x4_t least = vdupq_n_f32(1);
        f[t][0] = k_dotf(kt, qt, (size_t)d); f[t][1] = f[t][2] = 1;
        for (int64_t i = 0; i < d; i += 4) { float32x4_t x = vmulq_f32(vld1q_f32(G + i), vld1q_f32(e + i)); vst1q_f32(G + i, x); least = vminq_f32(least, x); }
        int last = t == n - 1 || vminvq_f32(least) < TINY;
        for (int64_t i = 0; i < d; i += 4) {
            float32x4_t x = vld1q_f32(G + i), y = vld1q_f32(kt + i);
            vst1q_f32(e + i, last ? y : vdivq_f32(y, x));
            vst1q_f32(kt + i, vmulq_f32(y, x)); vst1q_f32(qt + i, vmulq_f32(vld1q_f32(qt + i), x));
        }
        if (!last) continue;
        delta o = delta_from(g, from);
        k_delta_run(&o, f + from, t + 1 - from);
        from = t + 1;
        for (int64_t i = 0; i < d; i++) G[i] = 1;
    }
}
