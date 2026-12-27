// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Checks the assembly kernels of src/arch against plain loops in 64 bits: make build/test_arch && build/test_arch
#include "../src/arch/state.h"
#include "../src/arch/recur.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t seed = 88172645463325252ull;
static float rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (float)((double)(seed >> 11) / 9007199254740992.0 * 2 - 1); }
static void *room(size_t bytes) { return aligned_alloc(16384, (bytes + 16383) & ~(size_t)16383); }
static float *some(int64_t n, float scale) { float *x = room((size_t)(n + 64) * 4); for (int64_t i = 0; i < n + 64; i++) x[i] = rnd() * scale; return x; }
static __fp16 *some16(int64_t n) { __fp16 *x = room((size_t)n * 2); for (int64_t i = 0; i < n; i++) x[i] = (__fp16)rnd(); return x; }

static int failed;
static struct { double worst, size; } now;
static void see(double got, double want) { double e = fabs(got - want); if (!(e <= now.worst)) now.worst = e; if (fabs(want) > now.size) now.size = fabs(want); }
static void done(const char *what, double limit) {      // the largest error next to the largest value
    double e = now.worst / (now.size > 0 ? now.size : 1);
    int ok = e < limit;
    printf("%-34s %s  %.1e\n", what, ok ? "ok  " : "FAIL", e);
    failed += !ok; now.worst = now.size = 0;
}

// ---- activations and products of vectors, all lengths up to 70
static double silu(double x) { return x / (1 + exp(-x)); }
static double sigmoid(double x) { return 1 / (1 + exp(-x)); }
static double gelu(double x) { return x * 0.5 * (1 + tanh(0.79788456080286535588 * (x + 0.044715 * x * x * x))); }
static double gelu_erf(double x) { return x * 0.5 * erfc(-x * 0.70710678118654752440); }
static double softplus(double x) { return x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)); }
static double relu(double x) { return x > 0 ? x : 0; }
static double relu2(double x) { return x > 0 ? x * x : 0; }
static void vectors(void) {
    static const struct { const char *name; int32_t act; double (*f)(double); } acts[] = {
        {"silu", A_SILU, silu}, {"gelu", A_GELU, gelu}, {"gelu_erf", A_GELU_ERF, gelu_erf}, {"relu", A_RELU, relu},
        {"relu2", A_RELU2, relu2}, {"sigmoid", A_SIGMOID, sigmoid}, {"tanh", A_TANH, tanh}, {"softplus", A_SOFTPLUS, softplus}};
    for (size_t a = 0; a < sizeof acts / sizeof *acts; a++) {
        for (int64_t n = 0; n <= 70; n++) {
            float *x = some(n, 12), *y = some(n, 1);
            memcpy(y, x, (size_t)(n + 64) * 4);
            a_act(acts[a].act, y, (size_t)n);
            for (int64_t i = 0; i < n + 64; i++) see(y[i], i < n ? acts[a].f(x[i]) : (double)x[i]);
            free(x); free(y);
        }
        done(acts[a].name, 1e-6);
    }
    for (int64_t n = 1; n <= 70; n++) {
        float *x = some(n, 1), *y = some(n, 1), *z = some(n, 1);
        double dot = 0;
        for (int64_t i = 0; i < n; i++) dot += (double)x[i] * y[i];
        see(k_dotf(x, y, (size_t)n), dot);
        memcpy(z, y, (size_t)(n + 64) * 4);
        k_axpy(z, x, (size_t)n, 0.3f);
        for (int64_t i = 0; i < n + 64; i++) see(z[i], i < n ? (double)y[i] + (double)0.3f * x[i] : (double)y[i]);
        free(x); free(y); free(z);
    }
    done("dotf, axpy", 1e-6);
}

// ---- attention: heads of any size, several runs of positions, sinks, a cap, scores to add
static void attention(void) {
    __fp16 *k = some16(1 << 17), *v = some16(1 << 17), *q = some16(1024);
    float *near = some(1024, 2), sink[4] = {0, 0.1f, -0.3f, 0.2f};
    static double score[1024];
    for (int trial = 0; trial < 300; trial++) {
        int64_t hk = trial % 3 ? 8 + trial * 7 % 120 : 16 * (1 + trial % 8), hv = trial & 1 ? hk : 8 + trial * 11 % 120, share = 1 + trial % 4, runs = 1 + trial / 7 % 5, n = 0;
        int64_t extent = trial % 5 ? 0 : 1 + trial % 60;
        arun run[5];
        for (int64_t i = 0; i < runs; i++) { run[i] = (arun){(int32_t)(trial * 37 % 700 + 60 * i), 1 + (trial * 13 + (int32_t)i * 29) % 60}; n += run[i].n; }
        float *out = some(share * hv, 1), scale = 1 / sqrtf((float)hk), cap = trial % 6 ? 0 : 3;
        const float *s = trial % 4 ? NULL : sink;
        k_attend_runs(q, k, v, out, share, hk, hv, run, runs, scale, cap, s, extent ? near : NULL, 64, extent);
        for (int64_t h = 0; h < share; h++) {
            double all = s ? exp(s[h]) : 0;
            int64_t t = 0;
            for (int64_t i = 0; i < runs; i++) for (int64_t j = 0; j < run[i].n; j++, t++) {
                double d = 0;
                for (int64_t c = 0; c < hk; c++) d += (double)q[h * hk + c] * k[(run[i].at + j) * hk + c];
                d *= scale;
                if (cap > 0) d = cap * tanh(d / cap);
                if (extent && t >= n - extent) d += near[h * 64 + t - (n - extent)];
                all += score[t] = exp(d);
            }
            for (int64_t c = 0; c < hv; c++) {
                double o = 0;
                t = 0;
                for (int64_t i = 0; i < runs; i++) for (int64_t j = 0; j < run[i].n; j++, t++) o += score[t] * v[(run[i].at + j) * hv + c];
                see(out[h * hv + c], o / all);
            }
        }
        free(out);
    }
    done("attention", 5e-4);                                             // the weights have 16 bits
    free(k); free(v); free(q); free(near);
}

// ---- recurrent states: few tokens go through the loops, many through the matrix unit; some decays are 0 or tiny
enum { STRIDE = 288 };
static float *decays(int64_t n, int hard) {
    float *w = some(n, 1);
    for (int64_t i = 0; i < n; i++) w[i] = hard && i % 5 == 0 ? (i % 3 ? 1e-9f * fabsf(w[i]) : 0) : 0.8f + 0.2f * fabsf(w[i]);
    return w;
}
static void states(void) {
    static const int64_t sizes[] = {32, 48, 64, 128}, counts[] = {1, 7, 12, 31, 32, 33, 100, 128};
    static double D[128 * 128];
    enum { SCAN, COLUMNS, NET, RWKV, KINDS };
    static const char *const names[] = {"S = f S + x B'", "delta, a decay for each column", "delta, three steps", "RWKV-7"};
    for (int kind = 0; kind < KINDS; kind++) {
        for (int z = 0; z < 4 * 8 * 2; z++) {
            int64_t d = sizes[z % 4], n = counts[z / 4 % 8], steps = kind == NET ? 3 : 1, all = n * STRIDE;
            if (steps * d > STRIDE) d = 64;
            float *s = some(d * d, 1), *q = some(all, 1), *k = some(all, 1), *v = some(all, 1), *w = decays(all, z >= 32), *y = some(all, 1), *b = some(n * 3, 1), *a = some(n * d, 1), *e = some(n * d, 1);
            for (int64_t i = 0; i < n * 3; i++) b[i] = fabsf(b[i]);
            for (int64_t t = 0; t < n; t++) {
                for (int64_t j = 0; j < steps; j++) k_scale(k + t * STRIDE + j * d, (size_t)d, 1 / sqrtf(k_dotf(k + t * STRIDE + j * d, k + t * STRIDE + j * d, (size_t)d)));
                if (kind == NET) for (int64_t c = 1; c < d; c++) w[t * STRIDE + c] = w[t * STRIDE];
                for (int64_t c = 0; c < d; c++) { a[t * d + c] = k[t * STRIDE + c]; e[t * d + c] = a[t * d + c] * fabsf(e[t * d + c]); }
            }
            for (int64_t i = 0; i < d * d; i++) D[i] = s[i];
            double *want = room((size_t)(n * d) * 8);
            for (int64_t t = 0; t < n; t++) for (int64_t r = 0; r < d; r++) {
                const float *wt = w + t * STRIDE, *kt = k + t * STRIDE, *qt = q + t * STRIDE, *vt = v + t * STRIDE + r;
                double *S = D + r * d, o = 0, sa = 0;
                if (kind == RWKV) for (int64_t c = 0; c < d; c++) sa += S[c] * a[t * d + c];
                for (int64_t c = 0; c < d; c++) S[c] *= kind == SCAN ? wt[0] : wt[c];
                if (kind == SCAN) for (int64_t c = 0; c < d; c++) S[c] += (double)b[t] * *vt * kt[c];
                else if (kind == RWKV) for (int64_t c = 0; c < d; c++) S[c] += (double)*vt * kt[c] - sa * e[t * d + c];
                else for (int64_t j = 0; j < steps; j++) {
                    double g = vt[j * d];
                    for (int64_t c = 0; c < d; c++) g -= S[c] * kt[j * d + c];
                    for (int64_t c = 0; c < d; c++) S[c] += b[t * steps + j] * g * kt[j * d + c];
                }
                for (int64_t c = 0; c < d; c++) o += S[c] * qt[c];
                want[t * d + r] = o;
            }
            const dnet net = {.rows = d, .cols = d, .steps = steps, .q = q, .k = k, .v = v, .beta = b, .decay = w, .out = y, .ks = d, .vs = d, .bs = 1,
                              .s = STRIDE, .ds = STRIDE, .bt = steps, .os = STRIDE, .scale = 1};
            const rwkv_state st = {s, y, w, k, v, q, a, e, d, STRIDE};
            if (kind == SCAN) {
                float *f = some(2 * n, 1);
                for (int64_t t = 0; t < n; t++) { f[2 * t] = w[t * STRIDE]; f[2 * t + 1] = b[t]; }
                k_scan(&(scan){.s = s, .y = y, .rows = d, .cols = d, .x = v, .B = k, .C = q, .decay = f, .dt = f + 1, .xs = STRIDE, .bs = STRIDE, .ds = 2, .ys = STRIDE}, n);
                free(f);
            } else if (kind == NET) k_delta_net(s, &net, n);
            else if (kind == RWKV) k_rwkv(&st, n);
            else k_delta_columns(&(delta){.state = s, .y = y, .d = d, .v = v, .beta = b, .s = STRIDE, .bs = 1, .ys = STRIDE, .scale = 1}, q, k, w, n);
            for (int64_t i = 0; i < d * d; i++) see(s[i], D[i]);
            for (int64_t t = 0; t < n; t++) for (int64_t r = 0; r < d; r++) see(y[t * STRIDE + r], want[t * d + r]);
            free(s); free(q); free(k); free(v); free(w); free(y); free(b); free(a); free(e); free(want);
        }
        done(names[kind], 3e-6);
    }
    for (int64_t st = 1; st <= 33; st++) {                              // Mamba-1: 8 channels, 5 tokens, B and C behind ends
        enum { N = 5, S = 80 };
        float *s = some(8 * st, 1), *a = some(8 * st, 16), *f = some(N * S, 1), *x = some(N * S, 1), *z = some(N * S, 6), *b = some(8, 3), *d = some(8, 1);
        double want[N * S];
        for (int64_t i = 0; i < 8 * st; i++) { a[i] = -fabsf(a[i]); D[i] = s[i]; }
        for (int64_t i = 0; i < N * S; i++) want[i] = x[i];
        for (int64_t t = 0; t < N; t++) for (int i = 0; i < 8; i++) {
            const float *r = f + t * S;
            double dt = softplus((double)r[i] + b[i]), v = x[t * S + i], y = v * d[i];
            for (int64_t k = 0; k < st; k++) { double *p = &D[8 * k + i]; *p = *p * exp(a[8 * k + i] * dt) + v * dt * r[8 + k]; y += *p * r[42 + k]; }
            want[t * S + i] = y * silu(z[t * S + i]);
        }
        k_mamba1(&(m1_run){.s = s, .a = a, .ends = f, .dt_b = b, .d = d, .x = x, .z = z, .B = f + 8, .C = f + 42, .as = S * 4, .xs = S * 4, .zs = S * 4, .st = st, .n = N});
        for (int64_t i = 0; i < 8 * st; i++) see(s[i], D[i]);
        for (int64_t i = 0; i < N * S; i++) see(x[i], want[i]);
        free(s); free(a); free(f); free(x); free(z); free(b); free(d);
    }
    done("Mamba-1", 2e-6);
}

// ---- convolutions over tokens, in place: the history goes in front of the tokens and is the last ones after them
static void convolutions(void) {
    enum { S = 24, T = 40 };                                            // channels from row to row
    for (int own = 0; own < 2; own++) {                                 // the taps of the channels alone, or with those of the token
        for (int taps = 2; taps <= 9; taps++) for (int d = 4; d <= 20; d += 4) for (int n = 1; n <= T; n += 1 + n / 4) for (int m = 0; m < (own ? 1 : 4); m++) {
            float *w = some(taps * S, 1), *b = some(S, 1), *h = some(taps * S, 1), *x = some(n * S, 1), *more = some(n * taps, 1);
            double *in = malloc((size_t)((taps - 1 + n) * S) * 8), *out = malloc((size_t)(n * S) * 8);
            for (int i = 0; i < (taps - 1 + n) * S; i++) in[i] = i < (taps - 1) * S ? h[i] : x[i - (taps - 1) * S];
            for (int t = 0; t < n; t++) for (int c = 0; c < S; c++) {
                double y = !own && m & 1 ? b[c] : 0;
                for (int k = 0; k < taps; k++) y += in[(t + k) * S + c] * ((double)w[k * S + c] + (own ? (double)0.3f * more[t * taps + taps - 1 - k] : 0));
                out[t * S + c] = c >= d ? (double)x[t * S + c] : !own && m & 2 ? silu(y) : y;
            }
            conv_run g = {.w = w, .b = !own && m & 1 ? b : NULL, .hist = h, .x = x, .cs = S * 4, .xs = S * 4, .n = n, .taps = taps, .d = d, .silu = m >> 1, .more = more, .ms = taps * 4, .scale = 0.3f};
            if (own) k_token_conv(&g); else k_conv(&g);
            for (int i = 0; i < n * S; i++) see(x[i], out[i]);
            for (int i = 0; i < (taps - 1) * S; i++) if (i % S < d) see(h[i], in[n * S + i]);
            free(w); free(b); free(h); free(x); free(more); free(in); free(out);
        }
        done(own ? "convolution, taps of the token" : "convolution", 1e-6);
    }
}

static void gates(void) {
    for (int64_t n = 1; n <= 70; n++) {
        float *x = some(n, 3), *b = some(n, 1), *a = some(n, 1), *o = some(2 * n, 1), *y = some(n, 1);
        for (int64_t i = 0; i < n; i++) a[i] = -0.2f - fabsf(a[i]);
        k_decays(o, x, b, a, (size_t)n);
        for (int64_t i = 0; i < n; i++) see(o[i], exp(a[i] * softplus((double)x[i] + b[i])));
        k_steps(o, x, b, a, (size_t)n);
        for (int64_t i = 0; i < n; i++) { double s = softplus((double)x[i] + b[i]); see(o[2 * i], exp(a[i] * s)); see(o[2 * i + 1], s); }
        k_lerp(o, a, x, b, (size_t)n);
        for (int64_t i = 0; i < n; i++) see(o[i], x[i] + ((double)a[i] - x[i]) * b[i]);
        if (!(n & 3)) {
            memcpy(o, x, (size_t)n * 4); k_decay_softplus(o, b, (size_t)n, -0.7f);
            for (int64_t i = 0; i < n; i++) see(o[i], exp((double)-0.7f * softplus((double)x[i] + b[i])));
            memcpy(o, x, (size_t)n * 4); k_decay_unit(o, b, (size_t)n, 1.7f);
            for (int64_t i = 0; i < n; i++) see(o[i], exp(-softplus((double)1.7f * ((double)x[i] + b[i]))));
            memcpy(o, x, (size_t)n * 4); k_decay_above(o, b, (size_t)n, 1.7f, -3);
            for (int64_t i = 0; i < n; i++) see(o[i], exp(-3 * sigmoid((double)1.7f * ((double)x[i] + b[i]))));
            memcpy(o, y, (size_t)n * 4); k_relu_mul(o, x, (size_t)n);
            for (int64_t i = 0; i < n; i++) see(o[i], y[i] * relu(x[i]));
            memcpy(o, x, (size_t)n * 4); k_at_most(o, (size_t)n, 0.3f);
            for (int64_t i = 0; i < n; i++) see(o[i], fmin(x[i], 0.3f));
        }
        free(x); free(b); free(a); free(o); free(y);
    }
    done("decays, gates", 1e-6);
}

int main(void) {
    vectors();
    attention();
    states();
    convolutions();
    gates();
    if (failed) printf("%d FAILED\n", failed);
    return failed != 0;
}
