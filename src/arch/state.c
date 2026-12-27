// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Recurrent matrices, up to 32 updates at once. A decay does not touch the state at every token: with S = M G for a running factor G of
// each column only M changes, by what is added divided by G, and whatever reads S takes G back in. Then a token t reads
//   S g = M0 (G_t g) + the sum over the updates s before it of e_s (k_s / G_s . G_t g),
// so all that the tokens need are the products of M0 and of the k by all that is read, three products of matrices. An e that depends
// on what its token read follows from those before it: a triangular system of 32 x 32, solved once for all rows of the state. In the
// end M gets all updates as one more product. M is turned meanwhile, [column][row], the order in which the unit takes it.
#include "state.h"
#include <stdlib.h>
#include <string.h>

enum { GROUP = 32, WIDEST = 256 };                                      // updates at once; rows and columns of the largest state
#define TINY 1e-18f                                                     // a factor below this goes into M first
#define UP32(x) (((x) + 31) & ~(int64_t)31)
#define EACH(i, n) for (int64_t i = 0; i < (n); i += 4)

static int unit;
__attribute__((constructor)) static void look(void) { unit = amx_fp_available() != 0; }
int k_state_unit(int64_t rows, int64_t cols, int64_t writes) { return unit && writes >= 12 && rows <= WIDEST && cols <= WIDEST && rows >= 16; }

typedef struct {
    int64_t R, C, RP, CP;                                               // rows, columns, and both as multiples of 32
    float *m, *rows, *reads, *writes, *got, *gram, *add, *w, *rhs, *inv, *G;
} room;     // m [C][RP]; rows [64][CP] and reads [C][64]: what is read; w [64][CP] and writes [C][64]: the k; got [64][RP]: M0 times
            // the reads; gram [64][64]: writes by reads; add [64][RP]: the e; rhs [32][RP]; inv [32][32]; G [C]

static room enter(const float *s, int64_t R, int64_t C) {
    static _Thread_local float *all;                                    // kept: a thread does this for every layer
    if (!all) all = bare_alloc((WIDEST * (WIDEST + 7 * 64) + 3 * 64 * 64) * sizeof(float));
    room r = {.R = R, .C = C, .RP = UP32(R), .CP = UP32(C)};
    float *p = all;
    #define TAKE(name, n) r.name = p; p += (n)
    TAKE(m, C * r.RP); TAKE(rows, 64 * r.CP); TAKE(reads, C * 64); TAKE(writes, C * 64); TAKE(got, 64 * r.RP);
    TAKE(gram, 64 * 64); TAKE(add, 64 * r.RP); TAKE(w, 64 * r.CP); TAKE(rhs, GROUP * r.RP); TAKE(inv, GROUP * GROUP); TAKE(G, WIDEST);
    #undef TAKE
    for (int i = 0; i < WIDEST; i++) r.G[i] = 1;
    memset(r.add, 0, (size_t)(64 * r.RP) * 4);
    k_turn(r.m, r.RP, s, C, R, C, r.G);
    return r;
}
static void leave(const room *r, float *s) { k_turn(s, r->C, r->m, r->RP, r->C, r->R, r->G); }

// The factor after one more decay (a vector, or one number for all columns). 0 when it gets too small: what is prepared goes first
static int decay_by(const room *r, const float *decay, int one, float *next) {
    float32x4_t least = VF(1), all = VF(*decay), floor = VF(TINY);
    EACH(c, r->C) {
        float32x4_t x = vmulq_f32(vld1q_f32(r->G + c), vmaxq_f32(one ? all : vld1q_f32(decay + c), floor));
        vst1q_f32(next + c, x); least = vminq_f32(least, x);
    }
    return vminvq_f32(least) >= TINY;
}
static void settle(const room *r) {                                     // M = M G, G = 1
    for (int64_t c = 0; c < r->C; c++) { k_scale(r->m + c * r->RP, (size_t)r->RP, r->G[c]); r->G[c] = 1; }
}
static void times(float *to, const float *x, const float *g, int64_t n) { EACH(i, n) vst1q_f32(to + i, vmulq_f32(vld1q_f32(x + i), vld1q_f32(g + i))); }
static void over(float *to, const float *x, const float *g, int64_t n) { EACH(i, n) vst1q_f32(to + i, vdivq_f32(vld1q_f32(x + i), vld1q_f32(g + i))); }
static void none(float *rows, int64_t from, int64_t to, int64_t width) { if (from < to) memset(rows + from * width, 0, (size_t)((to - from) * width) * 4); }
static void tn(float *out, int64_t os, const float *y, int64_t ys, const float *x, int64_t xs, int64_t k, int64_t m, int64_t n, int64_t keep) {
    k_amx_tn(&(struct amx_tn){out, y, x, os, ys, xs, k, m, n, keep});
}
// got and gram for reads from row `first` of 64 on and writes up to row `last`: 0 or 32, 32 or 64
static void products(const room *r, int64_t first, int64_t last) {
    float one[64];
    for (int i = 0; i < 64; i++) one[i] = 1;
    k_turn(r->reads + first, 64, r->rows + first * r->CP, r->CP, 64 - first, r->C, one);
    k_turn(r->writes, 64, r->w, r->CP, last, r->C, one);
    tn(r->got + first * r->RP, r->RP, r->reads + first, 64, r->m, r->RP, r->C, 64 - first, r->RP, 0);
    tn(r->gram + first, 64, r->writes, 64, r->reads + first, 64, r->C, last, 64 - first, 0);
}
// inv = sign (I + U)^-1 for the triangle above the diagonal of u [n][64], from the last row up. Two sums side by side
static void invert(float *inv, const float *u, int64_t n, float sign) {
    memset(inv, 0, GROUP * GROUP * sizeof(float));
    for (int64_t s = n - 1; s >= 0; s--) {
        float32x4_t a[8], b[8];
        for (int i = 0; i < 8; i++) a[i] = b[i] = VF(0);
        for (int64_t t = s + 1; t < n; t += 2) for (int i = 0; i < 8; i++) {
            a[i] = vfmsq_n_f32(a[i], vld1q_f32(inv + t * GROUP + 4 * i), u[s * 64 + t]);
            if (t + 1 < n) b[i] = vfmsq_n_f32(b[i], vld1q_f32(inv + (t + 1) * GROUP + 4 * i), u[s * 64 + t + 1]);
        }
        for (int i = 0; i < 8; i++) vst1q_f32(inv + s * GROUP + 4 * i, vaddq_f32(a[i], b[i]));
        inv[s * GROUP + s] = sign;
    }
}
static void update(const room *r, int64_t k) { tn(r->m, r->RP, r->w, r->CP, r->add, r->RP, (k + 3) & ~(int64_t)3, r->C, r->RP, 1); }
static void hand_out(const room *r, float *y, int64_t ys, int64_t n, const float *by, float scale) {
    for (int64_t t = 0; t < n; t++, y += ys) {
        float32x4_t f = VF(by ? by[t] * scale : scale);
        EACH(i, r->R) vst1q_f32(y + i, vmulq_f32(vld1q_f32(r->got + (32 + t) * r->RP + i), f));
    }
}

// ---------------------------------------------------------------- S = decay S + dt x B', y = S C: one factor for all columns

void k_scan_many(const scan *g, int64_t n) {
    room r = enter(g->s, g->rows, g->cols);
    float G = 1, by[GROUP];
    for (int64_t t = 0, m; t < n; t += m) {
        for (m = 0; m < GROUP && t + m < n; m++) {
            float next = G * fmaxf(g->decay[(t + m) * g->ds], TINY);
            if (next < TINY) {
                if (m) break;
                for (int64_t c = 0; c < r.C; c++) r.G[c] = G;
                settle(&r);
                next /= G;
            }
            G = by[m] = next;
            float32x4_t in = VF((g->dt ? g->dt[(t + m) * g->ds] : 1) / G);
            memcpy(r.rows + (32 + m) * r.CP, g->C + (t + m) * g->bs, (size_t)r.C * 4);
            memcpy(r.w + m * r.CP, g->B + (t + m) * g->bs, (size_t)r.C * 4);
            EACH(i, r.R) vst1q_f32(r.add + m * r.RP + i, vmulq_f32(vld1q_f32(g->x + (t + m) * g->xs + i), in));
        }
        none(r.rows + 32 * r.CP, m, GROUP, r.CP); none(r.w, m, GROUP, r.CP); none(r.add, m, GROUP, r.RP);
        products(&r, 32, 32);
        for (int64_t s = 1; s < m; s++) memset(r.gram + s * 64 + 32, 0, (size_t)s * 4);         // a token reads what it has written itself
        tn(r.got + 32 * r.RP, r.RP, r.gram + 32, 64, r.add, r.RP, GROUP, GROUP, r.RP, 1);
        hand_out(&r, g->y + t * g->ys, g->ys, m, by, 1);
        update(&r, m);
    }
    for (int64_t c = 0; c < r.C; c++) r.G[c] = G;
    leave(&r, g->s);
}

// ---------------------------------------------------------------- S = S decay, S += beta (v - S k) k' for each step, y = scale S q

void k_delta_many(float *state, const dnet *d, int64_t n) {
    room r = enter(state, d->rows, d->cols);
    int64_t J = d->steps, most = GROUP / J;
    float next[WIDEST], beta[GROUP];
    for (int64_t t = 0, m; t < n; t += m) {
        for (m = 0; m < most && t + m < n; m++) {
            const float *decay = d->decay + (t + m) * d->ds, *k = d->k + (t + m) * d->s;
            if (!decay_by(&r, decay, d->one, next)) {
                if (m) break;
                settle(&r);
                decay_by(&r, decay, d->one, next);
            }
            memcpy(r.G, next, (size_t)r.C * 4);
            for (int64_t j = 0; j < J; j++, k += d->ks) {
                times(r.rows + (m * J + j) * r.CP, k, r.G, r.C); over(r.w + (m * J + j) * r.CP, k, r.G, r.C);
                beta[m * J + j] = d->beta[(t + m) * d->bt + j * d->bs];
            }
            times(r.rows + (32 + m) * r.CP, d->q + (t + m) * d->s, r.G, r.C);
        }
        int64_t w = m * J;
        none(r.rows, w, GROUP, r.CP); none(r.rows + 32 * r.CP, m, GROUP, r.CP); none(r.w, w, GROUP, r.CP); none(r.rhs, w, GROUP, r.RP);
        products(&r, 0, 32);
        for (int64_t s = 0; s < w; s++) {
            const float *v = d->v + (t + s / J) * d->s + s % J * d->vs, *got = r.got + s * r.RP;
            EACH(i, r.R) vst1q_f32(r.rhs + s * r.RP + i, vmulq_n_f32(vsubq_f32(vld1q_f32(v + i), vld1q_f32(got + i)), beta[s]));
            for (int64_t i = s + 1; i < w; i++) r.gram[s * 64 + i] *= beta[i];
            memset(r.gram + s * 64 + 32, 0, (size_t)(s / J) * 4);                                // the tokens before this update
        }
        invert(r.inv, r.gram, w, 1);
        none(r.gram, w, GROUP, 64);
        tn(r.add, r.RP, r.inv, GROUP, r.rhs, r.RP, GROUP, GROUP, r.RP, 0);
        tn(r.got + 32 * r.RP, r.RP, r.gram + 32, 64, r.add, r.RP, GROUP, GROUP, r.RP, 1);
        hand_out(&r, d->out + t * d->os, d->os, m, NULL, d->scale);
        update(&r, w);
    }
    leave(&r, state);
}

// ---------------------------------------------------------------- S = S w + v k' - (S a) b', y = S r: S a is read before the decay

void k_rwkv_many(const rwkv_state *g, int64_t n) {
    room r = enter(g->s, g->S, g->S);
    float next[WIDEST];
    for (int64_t t = 0, m; t < n; t += m) {
        for (m = 0; m < GROUP && t + m < n; m++) {
            int64_t o = (t + m) * g->stride;
            if (!decay_by(&r, g->w + o, 0, next)) {
                if (m) break;
                settle(&r);
                decay_by(&r, g->w + o, 0, next);
            }
            times(r.rows + m * r.CP, g->a + (t + m) * g->S, r.G, r.C);
            memcpy(r.G, next, (size_t)r.C * 4);
            times(r.rows + (32 + m) * r.CP, g->r + o, r.G, r.C);
            over(r.w + m * r.CP, g->k + o, r.G, r.C); over(r.w + (32 + m) * r.CP, g->b + (t + m) * g->S, r.G, r.C);
            memcpy(r.add + m * r.RP, g->v + o, (size_t)r.R * 4);
        }
        none(r.rows, m, GROUP, r.CP); none(r.rows + 32 * r.CP, m, GROUP, r.CP); none(r.w, m, GROUP, r.CP); none(r.w + 32 * r.CP, m, GROUP, r.CP); none(r.add, m, GROUP, r.RP);
        products(&r, 0, 64);
        for (int64_t s = 0; s < 64; s++) {
            memset(r.gram + s * 64, 0, (size_t)(s % 32 + 1) * 4); memset(r.gram + s * 64 + 32, 0, (size_t)(s % 32) * 4);
        }
        tn(r.got, r.RP, r.gram, 64, r.add, r.RP, GROUP, GROUP, r.RP, 1);                        // what S a owes to the v
        invert(r.inv, r.gram + 32 * 64, GROUP, -1);
        tn(r.add + 32 * r.RP, r.RP, r.inv, GROUP, r.got, r.RP, GROUP, GROUP, r.RP, 0);           // - S a
        tn(r.got + 32 * r.RP, r.RP, r.gram + 32, 64, r.add, r.RP, 64, GROUP, r.RP, 1);
        hand_out(&r, g->y + t * g->stride, g->stride, m, NULL, 1);
        update(&r, 64);
    }
    leave(&r, g->s);
}
