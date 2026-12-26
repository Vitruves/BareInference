// Kernels of the recurrent layers. The rows of a state do not depend on each other: a few of them go through all tokens before
// the next ones, so that a prompt works in the first cache. And a decay need not touch the state at every token: with S = M G for
// a running factor G only M changes by what is added, divided by G, and the products take G back in. The last token leaves S.
#include "recur.h"
#include <string.h>

#define SUMS(a) vpaddq_f32(vpaddq_f32((a)[0], (a)[1]), vpaddq_f32((a)[2], (a)[3]))
#define TINY 1e-18f                                                     // a factor below this goes into the state before the end
#define INLINE static inline __attribute__((always_inline))

// ---------------------------------------------------------------- S = decay S + x B', y = S C

typedef struct { float in, out, mul; } factor;                          // of x, of the sums, of the state before the token
// R rows take T tokens with one load and one store of the state: 8 sums, enough for the latency of the additions
INLINE void scan_rows(const scan *g, const factor *f, int64_t r, int64_t t, int R, int T, int mul) {
    int64_t w = g->cols;
    float32x4_t a[2][8], u[2][2], m[2];
    const float *B[2], *C[2];
    float *s = g->s + r * w;
    for (int i = 0; i < T; i++) {
        m[i] = vdupq_n_f32(f[t + i].mul);
        B[i] = g->B + (t + i) * g->bs; C[i] = g->C + (t + i) * g->bs;
        for (int j = 0; j < R; j += 4) u[i][j / 4] = vmulq_n_f32(vld1q_f32(g->x + (t + i) * g->xs + r + j), f[t + i].in);
        for (int j = 0; j < R; j++) a[i][j] = vdupq_n_f32(0);
    }
    for (int64_t k = 0; k < w; k += 4) for (int j = 0; j < R; j += 4) {
        float *p = s + j * w + k;
        float32x4_t x[4] = {vld1q_f32(p), vld1q_f32(p + w), vld1q_f32(p + 2 * w), vld1q_f32(p + 3 * w)};
        for (int i = 0; i < T; i++) {
            float32x4_t b = vld1q_f32(B[i] + k), c = vld1q_f32(C[i] + k), v = u[i][j / 4];
            if (mul) for (int l = 0; l < 4; l++) x[l] = vmulq_f32(x[l], m[i]);
            x[0] = vfmaq_laneq_f32(x[0], b, v, 0); x[1] = vfmaq_laneq_f32(x[1], b, v, 1);
            x[2] = vfmaq_laneq_f32(x[2], b, v, 2); x[3] = vfmaq_laneq_f32(x[3], b, v, 3);
            for (int l = 0; l < 4; l++) a[i][j + l] = vfmaq_f32(a[i][j + l], x[l], c);
        }
        for (int l = 0; l < 4; l++) vst1q_f32(p + l * w, x[l]);
    }
    for (int i = 0; i < T; i++) for (int j = 0; j < R; j += 4) vst1q_f32(g->y + (t + i) * g->ys + r + j, vmulq_n_f32(SUMS(a[i] + j), f[t + i].out));
}
void k_scan(const scan *g, int64_t n) {
    factor f[MAX_BATCH];
    float G = 1;
    for (int64_t t = 0; t < n; t++) {
        float next = G * g->decay[t * g->ds];
        int into = t == n - 1 || next < TINY;
        G = into ? 1 : next;
        f[t] = (factor){(g->dt ? g->dt[t * g->ds] : 1) / G, G, into ? next : 1};
    }
    int64_t odd = n & 1, r = 0;
    if (odd) {
        for (; r + 8 <= g->rows; r += 8) scan_rows(g, f, r, 0, 8, 1, 1);
        for (; r < g->rows; r += 4) scan_rows(g, f, r, 0, 4, 1, 1);
    }
    for (r = 0; r < g->rows; r += 4) for (int64_t t = odd; t < n; t += 2) {
        if (f[t].mul == 1 && f[t + 1].mul == 1) scan_rows(g, f, r, t, 4, 2, 0); else scan_rows(g, f, r, t, 4, 2, 1);
    }
}

// ---------------------------------------------------------------- S = S decay, S += beta (v - S k) k', y = S q

// 8 rows: the update of a token goes with the products of the next one, so each token loads and stores the state once
INLINE void delta_rows(const delta *g, const float (*f)[4], int64_t r, int64_t t, int read, int write, int last, float32x4_t *u) {
    int64_t d = g->d;
    const float *q = g->q + t * g->s, *k = g->k + t * g->s, *w = g->w + (t - 1) * g->s, *end = g->end;
    float *S = g->state + r * d;
    float32x4_t a[8], b[8], all = vdupq_n_f32(last ? f[t - 1][1] : 1);
    for (int i = 0; i < 8; i++) a[i] = b[i] = vdupq_n_f32(0);
    for (int64_t j = 0; j < d; j += 4) {
        float32x4_t kj, qj, wj, e;
        if (read) { kj = vld1q_f32(k + j); qj = vld1q_f32(q + j); }
        if (write) wj = vld1q_f32(w + j);
        if (last) e = end ? vld1q_f32(end + j) : all;
        #define ROW(i) { \
            float32x4_t x = vld1q_f32(S + i * d + j); \
            if (last) x = vmulq_f32(x, e); \
            if (write) { x = vfmaq_laneq_f32(x, wj, u[i / 4], i & 3); vst1q_f32(S + i * d + j, x); } \
            if (read) { a[i] = vfmaq_f32(a[i], x, kj); b[i] = vfmaq_f32(b[i], x, qj); } }
        ROW(0) ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7)
        #undef ROW
    }
    if (read) for (int i = 0; i < 2; i++) {
        float32x4_t sk = vmulq_n_f32(SUMS(a + 4 * i), f[t][1]), sq = vmulq_n_f32(SUMS(b + 4 * i), f[t][1]);
        float32x4_t e = vmulq_n_f32(vsubq_f32(vld1q_f32(g->v + t * g->s + r + 4 * i), sk), g->beta[t * g->bs]);
        vst1q_f32(g->y + t * g->ys + r + 4 * i, vmulq_n_f32(vfmaq_n_f32(sq, e, f[t][0]), g->scale));
        u[i] = vmulq_n_f32(e, f[t][2]);
    }
}
static void delta_run(const delta *g, const float (*f)[4], int64_t n) {
    for (int64_t r = 0; r < g->d; r += 8) {
        float32x4_t u[2];
        delta_rows(g, f, r, 0, 1, 0, 0, u);
        for (int64_t t = 1; t < n; t++) delta_rows(g, f, r, t, 1, 1, 0, u);
        delta_rows(g, f, r, n, 0, 1, 1, u);
    }
}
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
        if (last) { delta e = delta_from(g, from); delta_run(&e, f + from, t + 1 - from); from = t + 1; }
    }
}
// A head of Qwen3.5 for forward.S and spec.c: the result replaces v. gates: [n][decay of vh heads, beta of vh heads], from this head on;
// s: floats between the tokens of q, k and v
void k_delta(float *state, const float *q, const float *k, float *v, const float *gates, int64_t vh, int64_t s, int64_t n) {
    k_delta_one(&(delta){.state = state, .y = v, .d = GDN_DIM, .q = q, .k = k, .v = v, .beta = gates + vh, .s = s, .bs = 2 * vh, .ys = s,
                         .scale = 0.08838834764f}, gates, 2 * vh, n);
}
void k_delta_columns(const delta *p, float *q, float *k, float *decay, int64_t n) {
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
        delta_run(&o, f + from, t + 1 - from);
        from = t + 1;
        for (int64_t i = 0; i < d; i++) G[i] = 1;
    }
}
