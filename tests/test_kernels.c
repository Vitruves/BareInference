// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Each kernel against a plain scalar C version, on random data.
#include "model.h"
#include "gfile.h"
#include "gguf.h"
#include "iq3.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
static float rnd(float a) { return a * (2.0f * (float)arc4random_uniform(1 << 24) / (1 << 24) - 1.0f); }

static void check(const char *name, const float *got, const float *want, size_t n, float rel, float abs_tol) {
    float worst = 0; size_t at = 0;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(got[i] - want[i]) - rel * fabsf(want[i]);
        if (!(d <= worst)) { worst = d; at = i; if (d != d) break; }
    }
    int bad = !(worst <= abs_tol);
    failures += bad;
    printf("%-16s %s  (worst at %zu: %.8g vs %.8g)\n", name, bad ? "FAIL" : "ok", at, got[at], want[at]);
}

static void quant_ref(const float *s, int8_t *q, float *scale) {
    float m = 0;
    for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(s[i]));
    *scale = m / 127.0f;
    for (int i = 0; i < 32; i++) q[i] = m ? (int8_t)lrintf(s[i] * (127.0f / m)) : 0;
}

// Top-k, min-p, then top-p, by sorting everything. random picks a point in the kept mass.
static int32_t sample_ref(const float *logits, int n, int k, double p_kept, double min_p, double temp, double random) {
    static int32_t id[4096];
    for (int i = 0; i < n; i++) id[i] = i;
    for (int i = 0; i < k; i++) for (int j = i + 1; j < n; j++) if (logits[id[j]] > logits[id[i]]) { int32_t t = id[i]; id[i] = id[j]; id[j] = t; }
    double p[TOP_K_MAX], sum = 0, kept = 0;
    int m = 0;
    for (int i = 0; i < k; i++) sum += p[i] = exp((logits[id[i]] - logits[id[0]]) / temp);
    double floor_p = min_p * p[0];
    while (m < k && (m == 0 || (p[m] >= floor_p && kept < p_kept * sum))) kept += p[m++];
    double r = random * kept;
    for (int i = 0; i < m; i++) if ((r -= p[i]) < 0) return id[i];
    return id[0];
}

static void test_sample(void) {
    enum { VOCAB = 1024, DRAWS = 2000 };
    static float logits[VOCAB], raw[VOCAB];
    int32_t seen[8];
    engine e = {.logits = logits, .n_vocab = VOCAB};
    int same = 0, greedy = 0;
    for (int d = 0; d < DRAWS; d++) {
        for (int i = 0; i < VOCAB; i++) raw[i] = d % 2 && i % 40 ? -INFINITY : rnd(20);   // half as the screen leaves them
        float temp = 0.1f + fabsf(rnd(3)), r = (float)(arc4random() >> 8) * 0x1p-24f;
        float mp = (d % 3 == 0) ? 0.0f : fabsf(rnd(0.25f));
        sampling s = {.temp = temp, .top_p = 0.5f + 0.49f * fabsf(rnd(1)),
                      .top_k = 1 + (int)arc4random_uniform(TOP_K_MAX), .presence = fabsf(rnd(2)),
                      .min_p = mp, .repeat_penalty = 1.0f, .freq_penalty = 0.0f, .repeat_last_n = 64};
        float low[VOCAB];
        memcpy(low, raw, sizeof low);
        for (int i = 0; i < 8; i++) low[seen[i] = i * 120 + (int)arc4random_uniform(120)] -= s.presence;
        memcpy(logits, raw, sizeof raw);
        same += bare_sample(&e, &s, seen, 8, r) == sample_ref(low, VOCAB, s.top_k, s.top_p, s.min_p, temp, r);
        s.temp = 0;
        memcpy(logits, raw, sizeof raw);
        greedy += bare_sample(&e, &s, seen, 8, r) == k_argmax(low, VOCAB);
    }
    int ok = same >= DRAWS - 2 && greedy == DRAWS;          // a draw may fall within rounding of a boundary
    failures += !ok;
    printf("sample           %s  (%d/%d draws, %d/%d greedy)\n", ok ? "ok" : "FAIL", same, DRAWS, greedy, DRAWS);
}

// Matrix products on AMX for every form, with results apart and guards between them.
static void test_amx(void) {
    if (!amx_available()) { puts("amx              skipped, not an M3"); return; }
    enum { R = 512, C = 512, NB = C / 32, RB = NB * 34, STRIDE = R + 16, MAXN = 128 };
    static uint8_t w[R * RB]; static float x[MAXN][C], out[MAXN][STRIDE], want[MAXN][STRIDE], row[C];
    static _Alignas(256) uint8_t packed[R / 256 * NB * AMX_BLOCK], work[1024 + 512 * C], tile[64 * C];
    arc4random_buf(w, sizeof w);
    for (int i = 0; i < R * NB; i++) { __fp16 d = 0.0001f + fabsf(rnd(0.002f)); memcpy(w + i * 34, &d, 2); }
    for (int g = 0; g < R / 256; g++) k_amx_pack(w + g * 256 * RB, RB, NB, packed + g * NB * AMX_BLOCK);
    for (int t = 0; t < MAXN; t++) for (int i = 0; i < C; i++) x[t][i] = rnd((float)(1 << t % 18));
    for (int r = 0; r < R; r++) {
        k_dequant_row(w + r * RB, NB, row);
        for (int t = 0; t < MAXN; t++) { double v = 0; for (int i = 0; i < C; i++) v += (double)row[i] * x[t][i]; want[t][r] = (float)v; }
    }
    for (int t = 0; t < MAXN; t++) for (int r = R; r < STRIDE; r++) want[t][r] = 12345;
    static const int sizes[] = {1, 2, 5, 8, 9, 16, 31, 32, 45, 70, 128};
    for (int s = 0; s < 11; s++) {
        int n = sizes[s]; int64_t next = 0; char name[32]; float worst = 0;
        for (int t = 0; t < MAXN; t++) for (int r = 0; r < STRIDE; r++) out[t][r] = 12345;
        for (int t = 0; t < n; t++) k_amx_quant(x[t], C, (size_t)t, (size_t)n, work);
        if (n >= AMX_MANY) for (int j = 0; j < (n + 31) / 32 * (C / 256); j++) k_amx_columns(work, C, (size_t)j);
        struct amx_product p = {packed, R, C, n, out[0], STRIDE, work, &next, tile};
        amx_work(&p);
        for (int t = 0; t < MAXN; t++) {
            float top = 0;
            for (int r = 0; r < R; r++) top = fmaxf(top, fabsf(want[t][r]));
            for (int r = 0; r < STRIDE; r++) {
                float d = t < n && r < R ? fabsf(out[t][r] - want[t][r]) / top : out[t][r] == 12345 ? 0 : INFINITY;
                if (!(d <= worst)) worst = d;
            }
        }
        snprintf(name, sizeof name, "amx %d tokens", n);
        int bad = !(worst <= (n < 32 ? 3e-5f : 2e-2f));
        failures += bad;
        printf("%-16s %s  (worst error %.1e of the largest result)\n", name, bad ? "FAIL" : "ok", worst);
    }
}

// Rows of the formats of kquant.S times one vector, against the rows as floats: 1, 2 and 9 blocks of 256, 7 rows
static void test_rows(void) {
    static const struct { const char *name; int32_t type; size_t bytes, scale; int more, f; } all[] = {
        {"q4_k rows", TYPE_Q4_K, 144, 0, 1, 1}, {"q5_k rows", TYPE_Q5_K, 176, 0, 1, 1}, {"q6_k rows", TYPE_Q6_K, 210, 208, 0, 2}, {"q2_k rows", TYPE_Q2_K, 84, 80, 1, 2},
        {"q3_k rows", TYPE_Q3_K, 110, 108, 0, 2}, {"q5_0 rows", TYPE_Q5_0, 22, 0, 0, 1}, {"q5_1 rows", TYPE_Q5_1, 24, 0, 1, 1}, {"iq2_xxs rows", TYPE_IQ2_XXS, 66, 0, 0, 0},
        {"iq2_xs rows", TYPE_IQ2_XS, 74, 0, 0, 0}, {"iq2_s rows", TYPE_IQ2_S, 82, 0, 0, 0}, {"iq3_xxs rows", TYPE_IQ3_XXS, 98, 0, 0, 0}, {"iq3_s rows", TYPE_IQ3_S, 110, 0, 0, 0}};
    typedef void rows_f(const uint8_t *, size_t, const int8_t *, const float *, size_t, float *, size_t, const void *);
    static void *const fn[] = {k_q4_k_dot_rows_q8_pre, k_q5_k_dot_rows_q8_pre, k_q6_k_dot_rows_q8_pre, k_q2_k_dot_rows_q8_pre, k_q3_k_dot_rows_q8_pre, k_q5_0_dot_rows_q8_pre,
        k_q5_1_dot_rows_q8_pre, k_iq2_xxs_dot_rows_q8, k_iq2_xs_dot_rows_q8, k_iq2_s_dot_rows_q8, k_iq3_xxs_dot_rows_q8, k_iq3_s_dot_rows_q8};
    enum { R = 7, MOST = 9 * 256 };
    static uint8_t w[R * MOST];
    static float x[MOST], row[MOST], scales[MOST / 32], sums[MOST / 32], got[3 * R + 1], want[3 * R + 1];
    static int8_t hi[MOST];
    static int32_t sum16[MOST / 16];
    for (size_t f = 0; f < sizeof all / sizeof *all; f++) {
        size_t block = all[f].type == TYPE_Q5_0 || all[f].type == TYPE_Q5_1 ? 32 : 256;
        for (int s = 0; s < 3; s++) {
            size_t n = (size_t[]){1, 2, 9}[s] * 256 - (block == 32 ? 96 : 0), nb = n / block, rb = nb * all[f].bytes;
            for (size_t i = 0; i < n; i++) x[i] = rnd(1);
            k_quant_q8_sums(x, n / 32, hi, scales, sums, sum16);
            arc4random_buf(w, sizeof w);
            for (size_t i = 0; i < R * nb; i++) for (int j = 0; j <= all[f].more; j++) { __fp16 d = (__fp16)rnd(0.01f); memcpy(w + i * all[f].bytes + all[f].scale + 2 * (size_t)j, &d, 2); }
            for (size_t r = 0; r < R; r++) {
                bare_dequant_row(all[f].type, w + r * rb, (int64_t)n, row);
                double t = 0;
                for (size_t i = 0; i < n; i++) t += (double)row[i] * hi[i] * scales[i / 32];
                want[(size_t)s * R + r] = (float)t;
            }
            got[(size_t)s * R + R] = want[(size_t)s * R + R] = 7;            // no row more than asked for
            ((rows_f *)fn[f])(w, rb, hi, scales, nb, got + s * R, R, all[f].f == 1 ? (const void *)sums : sum16);
        }
        check(all[f].name, got, want, 3 * R + 1, 1e-5f, 2e-4f);
    }
}

// Full IQ tiles, followed by a partial one. The fused packer must give exactly
// the same products as decoding to floats and rounding each weight to half.
static void test_iq_tiles(void) {
    if (!amx_fp_available() && !sme_available()) return;
    enum { ROWS = 71, COLS = 512, N = 17 };
    static const struct { int type; const char *name; } types[] = {
        {TYPE_IQ2_S, "amx IQ2_S"}, {TYPE_IQ3_XXS, "amx IQ3_XXS"}, {TYPE_IQ3_S, "amx IQ3_S"}};
    static float x[N * COLS], got[N * ROWS], want[N * ROWS], row[COLS];
    static __fp16 half[ROWS * COLS];
    static uint8_t w[ROWS * 2 * 110];
    for (int i = 0; i < N * COLS; i++) x[i] = rnd(1);
    for (size_t t = 0; t < sizeof types / sizeof *types; t++) {
        int type = types[t].type;
        size_t rb = bare_type_row_bytes(type, COLS);
        arc4random_buf(w, sizeof w);
        for (size_t i = 0; i < ROWS * rb; i += rb / 2) {
            __fp16 d = (__fp16)rnd(0.001f);
            memcpy(w + i, &d, 2);
        }
        for (int r = 0; r < ROWS; r++) {
            bare_dequant_row(type, w + r * rb, COLS, row);
            for (int i = 0; i < COLS; i++) half[r * COLS + i] = (__fp16)row[i];
        }
        bare_amx_qgemm(TYPE_F16, (const uint8_t *)half, ROWS, COLS, x, COLS, N, want, ROWS);
        bare_amx_qgemm(type, w, ROWS, COLS, x, COLS, N, got, ROWS);
        check(types[t].name, got, want, N * ROWS, 0, 0);
    }
}

// engine.S passes the second pack's offset and output in x8 and x9.
__asm__(".text\n.p2align 2\n.globl _test_q8_pair\n_test_q8_pair:\n"
        "ldp x8, x9, [sp]\nb _k_q8_dot2_rows\n");
void test_q8_pair(const uint8_t *, size_t, const int8_t *, const float *, size_t, float *, size_t, const int8_t *, size_t, float *);

static void test_q8_rows(void) {
    enum { BLOCKS = 256, WIDTH = 32 * BLOCKS, ROWS = 8 };
    static struct { int8_t hi[WIDTH], lo[WIDTH]; float scale[BLOCKS]; } x[2];
    static uint8_t w[ROWS * BLOCKS * 34];
    static float input[WIDTH];
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < WIDTH; j++) input[j] = rnd(2);
        k_quant_wide(input, BLOCKS, x[i].hi, x[i].scale, x[i].lo);
    }
    arc4random_buf(w, sizeof w);
    for (int i = 0; i < ROWS * BLOCKS; i++) {
        __fp16 scale = rnd(0.01f);
        memcpy(w + i * 34, &scale, 2);
    }
    for (int nb = BLOCKS - 1; nb <= BLOCKS; nb++) {
        float ref[2][ROWS], out[2][ROWS];
        for (int i = 0; i < 2; i++) for (int j = 0; j < ROWS; j += 4)
            k_dot_4x1(w + j * nb * 34, nb * 34, x[i].hi, x[i].scale, nb, ref[i] + j, x[i].lo);
        for (int n = 1; n <= ROWS; n++) {
            memset(out, 0, sizeof out);
            test_q8_pair(w, nb * 34, x[0].hi, x[0].scale, nb, out[0], n, x[0].lo, sizeof x[0], out[1]);
            for (int i = 0; i < 2; i++) if (memcmp(ref[i], out[i], n * sizeof(float))) {
                fprintf(stderr, "Q8 pair differs for token %d with %d blocks and %d rows\n", i, nb, n);
                failures++;
            }
        }
    }
}

int main(void) {
    test_q8_rows();
    test_rows();
    test_iq_tiles();
    test_sample();
    test_amx();
    enum { NB = 32, N = NB * 32, RB = NB * 34, ROWS = 4, COLS = 8 };
    uint8_t w[ROWS * RB];
    for (int i = 0; i < ROWS * NB; i++) {
        __fp16 d = 0.001f + fabsf(rnd(0.01f));
        memcpy(w + i * 34, &d, 2);
        for (int j = 0; j < 32; j++) w[i * 34 + 2 + j] = (uint8_t)(int8_t)(arc4random_uniform(256) - 128);
    }
    float src[COLS][N]; int8_t q[COLS][N]; float s[COLS][NB];
    for (int c = 0; c < COLS; c++) for (int i = 0; i < N; i++) src[c][i] = i / 32 == 3 ? 0 : rnd(5);
    for (int c = 0; c < COLS; c++) for (int b = 0; b < NB; b++) quant_ref(src[c] + b * 32, q[c] + b * 32, s[c] + b);

    int8_t kq[N]; float ks[NB], fq[N], fr[N];
    k_quant_row(src[0], NB, kq, ks);
    for (int i = 0; i < N; i++) { fq[i] = kq[i]; fr[i] = q[0][i]; }
    check("quant codes", fq, fr, N, 0, 0);
    check("quant scales", ks, s[0], NB, 1e-6f, 0);

    // Activations of 16 bits, in halves: a = 128 hi + lo, the largest of each block is 16319
    static int8_t hi[N], lo[N]; float wide[NB], wq[N], wr[N], whole[COLS][NB];
    static int32_t a16[COLS][N];
    for (int c = 0; c < COLS; c++) for (int b = 0; b < NB; b++) {
        float top = 0;
        for (int i = 0; i < 32; i++) top = fmaxf(top, fabsf(src[c][b * 32 + i]));
        // The kernel rounds the quotient to FP32 before multiplying. Keep
        // -fassociative-math from turning this into (x * 16319) * (1 / top).
        volatile float inv = top ? 16319.0f / top : 0;
        for (int i = 0; i < 32; i++) a16[c][b * 32 + i] = (int32_t)rintf(src[c][b * 32 + i] * inv);
        whole[c][b] = top / 16319;
    }
    k_quant_wide(src[0], NB, hi, wide, lo);
    int outside = 0;
    for (int i = 0; i < N; i++) { wq[i] = (float)(hi[i] * 128 + lo[i]); wr[i] = (float)a16[0][i]; outside += hi[i] == -128 || lo[i] < -64 || lo[i] > 63; }
    check("wide codes", wq, wr, N, 0, 0);
    for (int b = 0; b < NB; b++) wr[b] = whole[0][b] * 128;
    check("wide scales", wide, wr, NB, 1e-6f, 0);
    if (outside) { printf("wide halves out of range %d times\n", outside); return 1; }

    float want[COLS][ROWS], got[COLS][ROWS], out[4];
    for (int c = 0; c < COLS; c++) for (int r = 0; r < ROWS; r++) {
        double t = 0;
        for (int b = 0; b < NB; b++) {
            const uint8_t *p = w + r * RB + b * 34; __fp16 d; memcpy(&d, p, 2);
            int sum = 0;
            for (int j = 0; j < 32; j++) sum += (int8_t)p[2 + j] * a16[c][b * 32 + j];
            t += (double)sum * d * whole[c][b];
        }
        want[c][r] = (float)t;
    }
    k_dot_4x1(w, RB, hi, wide, NB, out, lo);
    check("dot 4x1", out, want[0], 4, 1e-5f, 1e-3f);
    static uint8_t pack[NB * PACK_BLOCK] __attribute__((aligned(16)));
    for (int c = 0; c < COLS; c++)
        k_quant_pack(src[c], NB, pack + c / 2 * 64 + c % 2 * 8, (float *)(pack + 256 + c / 2 * 16 + c % 2 * 4));
    {
        static uint8_t r4[4 * RB];
        float same[4];
        k_r4_pack(w, RB, NB, r4);
        k_r4_dot1(r4, hi, wide, NB, same, lo);
        check("r4 dot", same, out, 4, 0, 0);               // to the last bit
    }
    for (int r = 0; r < ROWS; r += 2) k_mm_2x8(w + r * RB, RB, pack, NB, got[0] + r, sizeof got[0]);
    check("mm 2x8", got[0], want[0], COLS * ROWS, 1e-5f, 1e-3f);

    float dq[N], dr[N];
    k_dequant_row(w, NB, dq);
    for (int i = 0; i < N; i++) { __fp16 d; memcpy(&d, w + i / 32 * 34, 2); dr[i] = d * (int8_t)w[i / 32 * 34 + 2 + i % 32]; }
    check("dequant", dq, dr, N, 1e-6f, 0);

    float a[N], b[N], g[N], r[N];
    double ss = 0;
    for (int i = 0; i < N; i++) { a[i] = rnd(3); b[i] = rnd(2); ss += (double)a[i] * a[i]; }
    k_rmsnorm(g, a, b, N);
    for (int i = 0; i < N; i++) r[i] = (float)(a[i] * b[i] / sqrt(ss / N + 1e-6));
    check("rmsnorm", g, r, N, 1e-5f, 0);
    memcpy(g, a, sizeof g); k_add(g, b, N);
    for (int i = 0; i < N; i++) r[i] = a[i] + b[i];
    check("add", g, r, N, 0, 0);

    for (int i = 0; i < N; i++) a[i] = (i - N / 2) * 0.25f;       // from -128 to 128
    memcpy(g, a, sizeof g); k_swiglu(g, b, N);
    for (int i = 0; i < N; i++) r[i] = (float)(a[i] / (1 + exp(-(double)a[i])) * b[i]);
    check("swiglu", g, r, N, 1e-6f, 1e-6f);

    float cs[128], x[128], y[128];
    for (int i = 0; i < 64; i++) { cs[i] = cosf(i); cs[64 + i] = sinf(i); }
    for (int i = 0; i < 128; i++) x[i] = y[i] = rnd(2);
    k_rope(x, cs);
    float yr[128];
    for (int i = 0; i < 64; i++) { yr[i] = y[i] * cs[i] - y[i + 64] * cs[i + 64]; yr[i + 64] = y[i + 64] * cs[i] + y[i] * cs[i + 64]; }
    check("rope", x, yr, 128, 1e-6f, 1e-6f);

    enum { P = 37 };                                             // not a multiple of 4
    __fp16 qh[128], kv[P][128]; float sc[P + 3], sr[P], mix[128], mr[128];
    for (int i = 0; i < 128; i++) a[i] = rnd(2);
    k_to_f16(qh, a, 128);
    for (int p = 0; p < P; p++) { for (int i = 0; i < 128; i++) a[i] = rnd(2); k_to_f16(kv[p], a, 128); }
    k_attn_scores(qh, kv[0], P, sc);
    double mx = -1e9, z = 0;
    for (int p = 0; p < P; p++) { double t = 0; for (int i = 0; i < 128; i++) t += (double)qh[i] * kv[p][i]; sr[p] = (float)t; mx = fmax(mx, t); }
    check("attn scores", sc, sr, P, 1e-3f, 2e-2f);               // 16-bit sums
    for (int p = 0; p < P; p++) sc[p] = sr[p];
    k_softmax(sc, P, 0.25f);
    for (int p = 0; p < P; p++) z += exp((sr[p] - mx) * 0.25);
    for (int p = 0; p < P; p++) sr[p] = (float)(exp((sr[p] - mx) * 0.25) / z);
    check("softmax", sc, sr, P, 1e-4f, 1e-7f);
    k_attn_mix(sc, kv[0], P, mix);
    // Each group of 32 half FMAs is added to the result in single precision.
    for (int i = 0; i < 128; i++) {
        mr[i] = 0;
        for (int b = 0; b < P; b += 32) {
            __fp16 sum = 0;
            for (int p = b; p < P && p < b + 32; p++) sum = (__fp16)((double)sum + (double)(__fp16)sc[p] * kv[p][i]);
            mr[i] += sum;
        }
    }
    check("attn mix", mix, mr, 128, 0, 0);

    int64_t best = 0;
    for (int i = 0; i < N; i++) { b[i] = rnd(1); if (b[i] > b[best]) best = i; }
    if (k_argmax(b, N) != best) { failures++; puts("argmax FAIL"); } else puts("argmax           ok");

    // W4: codes against the same search in C, product against the dequantized matrix
    enum { R16 = 16 };
    static uint8_t w16[R16 * RB], w4[NB * W4_BLOCK], w2[64 + NB * 128];
    for (int i = 0; i < R16 * NB; i++) {
        __fp16 d = 0.001f + fabsf(rnd(0.01f)); memcpy(w16 + i * 34, &d, 2);
        for (int j = 0; j < 32; j++) w16[i * 34 + 2 + j] = i == 5 ? 0 : (uint8_t)(int8_t)(rnd(6) * rnd(6) * rnd(3.5f));
    }
    k_w4_pack(w16, RB, NB, w4);
    float dw[N * 8], dref[N * 8], out8[8], ref8[8];
    for (int row = 0; row < 8; row++) for (int k = 0; k < NB; k++) {
        const uint8_t *g = w4 + k * W4_BLOCK; __fp16 sc4, d8; memcpy(&sc4, g + row * 2, 2);
        const uint8_t *p8 = w16 + row * RB + k * 34; memcpy(&d8, p8, 2);
        const int8_t *q8 = (const int8_t *)p8 + 2;
        float m = 0, bestf = 0, step = 0;
        for (int j = 0; j < 32; j++) if (abs(q8[j]) > fabsf(m) || (abs(q8[j]) == fabsf(m) && q8[j] < 0)) m = q8[j];
        float iv = m ? -8 / m : 0;
        for (int tr = 0; m && tr < 10; tr++, iv *= 1.046875f) {
            float cx = 0, cc = 0;
            for (int j = 0; j < 32; j++) { float c = fmaxf(-8, fminf(7, rintf(q8[j] * iv))); cx += c * q8[j]; cc += c * c; }
            if (cx * cx / cc > bestf) { bestf = cx * cx / cc; step = iv; }
        }
        float cx = 0, cc = 0;
        for (int j = 0; j < 32; j++) { float c = fmaxf(-8, fminf(7, rintf(q8[j] * step))); cx += c * q8[j]; cc += c * c; }
        for (int j = 0; j < 32; j++) {
            uint8_t byte = g[16 + j / 4 * 16 + row % 4 * 4 + j % 4];
            int code = row < 4 ? (int8_t)(byte << 4) >> 4 : (int8_t)byte >> 4;
            dw[row * N + k * 32 + j] = code * (float)sc4;
            dref[row * N + k * 32 + j] = m ? fmaxf(-8, fminf(7, rintf(q8[j] * step))) * (float)(__fp16)(cx / cc * d8) : 0;
        }
    }
    check("w4 pack", dw, dref, N * 8, 2e-3f, 0);
    k_w4_dot8(w4, kq, ks, NB, out8);
    for (int row = 0; row < 8; row++) { double t = 0; for (int i = 0; i < N; i++) t += (double)dw[row * N + i] * kq[i] * ks[i / 32]; ref8[row] = (float)t; }
    check("w4 dot", out8, ref8, 8, 1e-5f, 1e-4f);

    // W2
    k_w2_pack(w16, RB, NB, w2);
    int8_t flat[N]; float o16[16], r16[16], fl[N], flr[N], amax = 0;
    float bias = k_quant_flat(src[1], N, flat);
    for (int i = 0; i < N; i++) amax = fmaxf(amax, fabsf(src[1][i]));
    for (int i = 0; i < N; i++) { fl[i] = flat[i]; flr[i] = rintf(src[1][i] * (127 / amax)); }
    check("quant flat", fl, flr, N, 0, 0);
    for (int row = 0; row < 16; row++) {
        double sq = 0, t2 = 0;
        for (int i = 0; i < N; i++) { __fp16 d; memcpy(&d, w16 + row * RB + i / 32 * 34, 2); double x1 = d * (double)(int8_t)w16[row * RB + i / 32 * 34 + 2 + i % 32]; sq += x1 * x1; }
        double st = sqrt(sq / N);
        for (int i = 0; i < N; i++) {
            __fp16 d; memcpy(&d, w16 + row * RB + i / 32 * 34, 2);
            float x1 = (float)(int8_t)w16[row * RB + i / 32 * 34 + 2 + i % 32] * ((float)d / *(float *)(w2 + row * 4));
            t2 += (fmin(1, fmax(-2, floor(x1))) + 0.5) * flat[i];
        }
        r16[row] = (float)(t2 * st);
    }
    k_w2_dot16(w2, N, flat, bias, o16);
    check("w2 dot", o16, r16, 16, 1e-4f, 1e-2f);

    float th = k_threshold(b, N, 100); int reach = 0;
    for (int i = 0; i < N; i++) reach += b[i] >= th;
    printf("threshold        %s  (%d values reach it, 100 asked)\n", reach >= 100 && reach < 104 ? "ok" : (failures++, "FAIL"), reach);
    float mx64 = b[0]; for (int i = 0; i < 64; i++) mx64 = fmaxf(mx64, b[i]);
    if (k_max64(b) != mx64) { failures++; puts("max64 FAIL"); } else puts("max64            ok");

    // Universal NEON kernels: Q4_0 dot/mm, f32_dot_1xN, GeGLU, softcap, add_norm, rope_interleaved, GDN
    extern void k_f32_dot_1xN(const float *w, const float *x, int64_t xs, int64_t cols, int64_t n, float *dst, int64_t ds);
    uint8_t wq4[ROWS * NB * 18];
    for (int i = 0; i < ROWS * NB; i++) {
        __fp16 d = 0.002f + fabsf(rnd(0.02f)); memcpy(wq4 + i * 18, &d, 2);
        arc4random_buf(wq4 + i * 18 + 2, 16);
    }
    float wq4_f[ROWS][N], q4_ref[COLS][ROWS], q4_got[COLS][ROWS], q4_o[4];
    for (int r = 0; r < ROWS; r++) {
        bare_dequant_row(2, wq4 + r * NB * 18, N, wq4_f[r]);
        for (int c = 0; c < COLS; c++) {
            double t = 0;
            for (int b = 0; b < NB; b++) {
                const uint8_t *p = wq4 + r * NB * 18 + b * 18; __fp16 d; memcpy(&d, p, 2);
                int sum = 0;
                for (int j = 0; j < 16; j++) sum += ((p[2 + j] & 15) - 8) * a16[c][b * 32 + j] + ((p[2 + j] >> 4) - 8) * a16[c][b * 32 + 16 + j];
                t += (double)sum * d * whole[c][b];
            }
            q4_ref[c][r] = (float)t;
        }
    }
    k_q4_dot_4x1(wq4, NB * 18, hi, wide, NB, q4_o, lo);
    check("q4 dot 4x1", q4_o, q4_ref[0], 4, 1e-5f, 1e-3f);
    for (int r = 0; r < ROWS; r += 2) k_q4_mm_2x8(wq4 + r * NB * 18, NB * 18, pack, NB, q4_got[0] + r, sizeof q4_got[0]);
    check("q4 mm 2x8", q4_got[0], q4_ref[0], COLS * ROWS, 1e-5f, 1e-3f);

    // 1-pass 8-bit NEON sdot/smmla kernels: Q4_0, Q4_1, Q5_K, Q4_K (exact against hi * wide reference!)
    {
        float q4_8ref[COLS][ROWS], q4_8got[COLS][ROWS], o4[4];
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                double t = 0;
                for (int b = 0; b < NB; b++) {
                    int8_t h_c[32]; float s_c;
                    k_quant_wide(src[c] + b * 32, 1, h_c, &s_c, (int8_t[32]){0});
                    for (int j = 0; j < 32; j++) t += (double)wq4_f[r][b * 32 + j] * h_c[j] * s_c;
                }
                q4_8ref[c][r] = (float)t;
            }
        }
        k_q4_dot_4x1_q8(wq4, NB * 18, hi, wide, NB, o4);
        check("q4 dot 4x1 q8", o4, q4_8ref[0], 4, 1e-5f, 1e-3f);
        for (int r = 0; r < ROWS; r += 2) k_q4_mm_2x8_q8(wq4 + r * NB * 18, NB * 18, pack, NB, q4_8got[0] + r, sizeof q4_8got[0]);
        check("q4 mm 2x8 q8", q4_8got[0], q4_8ref[0], COLS * ROWS, 1e-5f, 1e-3f);
        memset(q4_8got, 0, sizeof q4_8got);
        for (int r = 0; r < ROWS; r += 4) k_q4_mm_4x8_q8(wq4 + r * NB * 18, NB * 18, pack, NB, q4_8got[0] + r, sizeof q4_8got[0]);
        check("q4 mm 4x8 q8", q4_8got[0], q4_8ref[0], COLS * ROWS, 1e-5f, 1e-3f);

        // Q4_1 (20 B/block)
        uint8_t wq41[ROWS * NB * 20]; float wf[ROWS][N];
        for (int i = 0; i < ROWS * NB; i++) {
            __fp16 dm[2] = {0.002f + fabsf(rnd(0.02f)), rnd(0.1f)};
            memcpy(wq41 + i * 20, dm, 4); arc4random_buf(wq41 + i * 20 + 4, 16);
        }
        for (int r = 0; r < ROWS; r++) {
            bare_dequant_row(3, wq41 + r * NB * 20, N, wf[r]);
            for (int c = 0; c < COLS; c++) {
                double t = 0;
                for (int b = 0; b < NB; b++) {
                    int8_t h_c[32]; float s_c;
                    k_quant_wide(src[c] + b * 32, 1, h_c, &s_c, (int8_t[32]){0});
                    for (int j = 0; j < 32; j++) t += (double)wf[r][b * 32 + j] * h_c[j] * s_c;
                }
                q4_8ref[c][r] = (float)t;
            }
        }
        k_q4_1_dot_4x1_q8(wq41, NB * 20, hi, wide, NB, o4);
        check("q4_1 dot q8", o4, q4_8ref[0], 4, 1e-5f, 1e-3f);
        for (int r = 0; r < ROWS; r += 2) k_q4_1_mm_2x8_q8(wq41 + r * NB * 20, NB * 20, pack, NB, q4_8got[0] + r, sizeof q4_8got[0]);
        check("q4_1 mm q8", q4_8got[0], q4_8ref[0], COLS * ROWS, 1e-5f, 1e-3f);

        // Q5_K (176 B / 256) and Q4_K (144 B / 256), N=256 => nb256 = 1
        enum { NB256 = N / 256 };
        uint8_t wq5k[ROWS * NB256 * 176], wq4k[ROWS * NB256 * 144];
        for (int i = 0; i < ROWS * NB256; i++) {
            __fp16 dm[2] = {0.001f + fabsf(rnd(0.01f)), 0.001f + fabsf(rnd(0.01f))};
            memcpy(wq5k + i * 176, dm, 4); arc4random_buf(wq5k + i * 176 + 4, 172);
            memcpy(wq4k + i * 144, dm, 4); arc4random_buf(wq4k + i * 144 + 4, 140);
        }
        for (int r = 0; r < ROWS; r++) {
            bare_dequant_row(13, wq5k + r * NB256 * 176, N, wf[r]);
            for (int c = 0; c < COLS; c++) {
                double t = 0;
                for (int b = 0; b < NB; b++) {
                    int8_t h_c[32]; float s_c;
                    k_quant_wide(src[c] + b * 32, 1, h_c, &s_c, (int8_t[32]){0});
                    for (int j = 0; j < 32; j++) t += (double)wf[r][b * 32 + j] * h_c[j] * s_c;
                }
                q4_8ref[c][r] = (float)t;
            }
        }
        k_q5_k_dot_4x1_q8(wq5k, NB256 * 176, hi, wide, NB256, o4);
        check("q5_k dot q8", o4, q4_8ref[0], 4, 2e-4f, 5e-3f);
        for (int r = 0; r < ROWS; r += 2) k_q5_k_mm_2x8_q8(wq5k + r * NB256 * 176, NB256 * 176, pack, NB256, q4_8got[0] + r, sizeof q4_8got[0]);
        check("q5_k mm q8", q4_8got[0], q4_8ref[0], COLS * ROWS, 2e-4f, 5e-3f);

        for (int r = 0; r < ROWS; r++) {
            bare_dequant_row(12, wq4k + r * NB256 * 144, N, wf[r]);
            for (int c = 0; c < COLS; c++) {
                double t = 0;
                for (int b = 0; b < NB; b++) {
                    int8_t h_c[32]; float s_c;
                    k_quant_wide(src[c] + b * 32, 1, h_c, &s_c, (int8_t[32]){0});
                    for (int j = 0; j < 32; j++) t += (double)wf[r][b * 32 + j] * h_c[j] * s_c;
                }
                q4_8ref[c][r] = (float)t;
            }
        }
        k_q4_k_dot_4x1_q8(wq4k, NB256 * 144, hi, wide, NB256, o4);
        check("q4_k dot q8", o4, q4_8ref[0], 4, 2e-4f, 5e-3f);
        for (int r = 0; r < ROWS; r += 2) k_q4_k_mm_2x8_q8(wq4k + r * NB256 * 144, NB256 * 144, pack, NB256, q4_8got[0] + r, sizeof q4_8got[0]);
        check("q4_k mm q8", q4_8got[0], q4_8ref[0], COLS * ROWS, 2e-4f, 5e-3f);

        // The formats of one token: rows from bare_dequant_row, then the product; the ones in blocks of 32 also without the last block
        static const struct { const char *name; int type, bytes, cols, d, m; void (*fn)(const uint8_t *, size_t, const int8_t *, const float *, size_t, float *, size_t); } one[] = {
            {"q2_k dot q8", 10, 84, 256, 80, 82, k_q2_k_dot_rows_q8}, {"q3_k dot q8", 11, 110, 256, 108, 108, k_q3_k_dot_rows_q8},
            {"q5_0 dot q8", 6, 22, 32, 0, 0, k_q5_0_dot_rows_q8}, {"q5_1 dot q8", 7, 24, 32, 0, 2, k_q5_1_dot_rows_q8},
            {"iq2_xxs dot q8", 16, 66, 256, 0, 0, k_iq2_xxs_dot_rows_q8}, {"iq2_xs dot q8", 17, 74, 256, 0, 0, k_iq2_xs_dot_rows_q8},
            {"iq2_s dot q8", 22, 82, 256, 0, 0, k_iq2_s_dot_rows_q8}};
        for (size_t f = 0; f < sizeof one / sizeof *one; f++) for (int left = 0; left < (one[f].cols == 32 ? 2 : 1); left++) {
            size_t blocks = (size_t)(N / one[f].cols - left), rb = (size_t)(N / one[f].cols) * (size_t)one[f].bytes;
            uint8_t *w1 = malloc(ROWS * rb); float o8[ROWS], want[ROWS];
            arc4random_buf(w1, ROWS * rb);
            for (size_t at = 0; at < ROWS * rb; at += (size_t)one[f].bytes) {
                __fp16 d = 0.001f + fabsf(rnd(0.01f)), m = one[f].type == 7 ? rnd(0.1f) : 0.001f + fabsf(rnd(0.01f));
                memcpy(w1 + at + one[f].m, &m, 2); memcpy(w1 + at + one[f].d, &d, 2);
            }
            for (int r = 0; r < ROWS; r++) {
                bare_dequant_row(one[f].type, w1 + (size_t)r * rb, N, wf[r]);
                double t = 0;
                for (int i = 0; i < (int)blocks * one[f].cols; i++) t += (double)wf[r][i] * hi[i] * wide[i / 32];
                want[r] = (float)t;
            }
            one[f].fn(w1, rb, hi, wide, blocks, o8, ROWS);
            check(one[f].name, o8, want, ROWS, 1e-5f, 1e-3f);
            free(w1);
        }

        // IQ3_XXS and IQ3_S: the rows bit by bit as iq3.h describes them, then the product
        static const uint32_t grid[] = {IQ3_XXS_GRID, IQ3_S_GRID};
        for (int is_s = 0; is_s < 2; is_s++) {
            size_t bytes = is_s ? 110 : 98, rb = NB256 * bytes;
            uint8_t w3[ROWS * NB256 * 110];
            arc4random_buf(w3, sizeof w3);
            for (int i = 0; i < ROWS * NB256; i++) { __fp16 d = 0.001f + fabsf(rnd(0.01f)); memcpy(w3 + (size_t)i * bytes, &d, 2); }
            for (int r = 0; r < ROWS; r++) {
                bare_dequant_row(is_s ? 21 : 18, w3 + (size_t)r * rb, N, wf[r]);
                double t = 0;
                for (int i = 0; i < N; i++) {
                    const uint8_t *p = w3 + (size_t)r * rb + (size_t)(i / 256) * bytes;
                    int j = i % 256, b = j / 32, place = p[2 + j / 4], s, minus;
                    if (is_s) {
                        place += 256 + (p[66 + b] >> j / 4 % 8 & 1) * 256;
                        minus = p[74 + j / 8] >> j % 8 & 1;
                        s = p[106 + b / 2] >> b % 2 * 4 & 15;
                    } else {
                        uint32_t v; memcpy(&v, p + 66 + b * 4, 4);
                        uint32_t seven = v >> j / 8 % 4 * 7 & 127;
                        minus = j % 8 < 7 ? seven >> j % 8 & 1 : __builtin_parity(seven);
                        s = v >> 28;
                    }
                    __fp16 d; memcpy(&d, p, 2);
                    float want = (float)d * (float)(2 * s + 1) * (float)(grid[place] >> j % 4 * 8 & 255) * (is_s ? 1.0f : 0.25f) * (minus ? -1.0f : 1.0f);
                    if (wf[r][i] != want) { failures++; printf("iq3 row          FAIL: weight %d is %g, not %g\n", i, wf[r][i], want); break; }
                    t += (double)want * hi[i] * wide[i / 32];
                }
                q4_8ref[0][r] = (float)t;
            }
            (is_s ? k_iq3_s_dot_rows_q8 : k_iq3_xxs_dot_rows_q8)(w3, rb, hi, wide, NB256, o4, 4);
            check(is_s ? "iq3_s dot q8" : "iq3_xxs dot q8", o4, q4_8ref[0], 4, 1e-5f, 1e-3f);
        }
    }
    float f32_got[COLS][ROWS], f32_ref[COLS][ROWS];
    for (int r = 0; r < ROWS; r++) {
        k_f32_dot_1xN(wq4_f[r], src[0], N * 4, N, COLS, &f32_got[0][r], ROWS * 4);
        for (int c = 0; c < COLS; c++) { double t = 0; for (int i = 0; i < N; i++) t += (double)wq4_f[r][i] * src[c][i]; f32_ref[c][r] = (float)t; }
    }
    check("f32 dot 1xN", f32_got[0], f32_ref[0], COLS * ROWS, 1e-5f, 1e-4f);

    // A head of the delta net: 5 tokens in NEON, 77 in groups on the matrix unit (32, 32, 13), one of them with a decay of 0
    for (int n = 5; n <= 77; n += 72) {
        enum { D = 128, S = 3 * D, VH = 3 };
        static _Alignas(128) float s[D * D]; static float x[77 * S], y[77 * D], yr[77 * D], gates[77 * 2 * VH]; static double sr[D * D];
        for (int i = 0; i < D * D; i++) sr[i] = s[i] = rnd(0.1f);
        for (int i = 0; i < 77 * S; i++) x[i] = rnd(0.15f);
        for (int t = 0; t < 77; t++) for (int h = 0; h < VH; h++) { gates[t * 2 * VH + h] = t == 40 ? 0 : 0.8f + fabsf(rnd(0.2f)); gates[(t * 2 + 1) * VH + h] = fabsf(rnd(1)); }
        for (int t = 0; t < n; t++) for (int r = 0; r < D; r++) {
            const float *q = x + t * S, *k = q + D, *v = k + D;
            double sk = 0, sq = 0, *row = sr + r * D;
            for (int c = 0; c < D; c++) sk += (row[c] *= gates[t * 2 * VH + 1]) * k[c];
            for (int c = 0; c < D; c++) sq += (row[c] += gates[(t * 2 + 1) * VH + 1] * (v[r] - sk) * k[c]) * q[c];
            yr[t * D + r] = (float)(sq / sqrt(D));
        }
        k_delta(s, x, x + D, x + 2 * D, gates + 1, VH, S, n);
        for (int t = 0; t < n; t++) memcpy(y + t * D, x + t * S + 2 * D, D * 4);
        check(n == 5 ? "delta y, 5" : "delta y, 77", y, yr, (size_t)n * D, 1e-4f, 1e-5f);
        static float sf[D * D]; for (int i = 0; i < D * D; i++) sf[i] = (float)sr[i];
        check(n == 5 ? "delta state, 5" : "delta state, 77", s, sf, D * D, 1e-4f, 1e-5f);
    }

    for (int i = 0; i < N; i++) { a[i] = rnd(4); b[i] = rnd(2); }
    memcpy(g, a, sizeof g); k_geglu(g, b, N);
    for (int i = 0; i < N; i++) r[i] = (float)(a[i] / (1 + exp(-1.5957691216 * a[i] * (1 + 0.044715 * a[i] * a[i]))) * b[i]);
    check("geglu", g, r, N, 2e-5f, 2e-5f);

    for (int i = 0; i < N; i++) g[i] = (i % 7 == 0) ? -INFINITY : rnd(60);
    for (int i = 0; i < N; i++) r[i] = isinf(g[i]) ? -INFINITY : (float)(30.0 * tanh((double)g[i] / 30.0));
    k_softcap(g, N, 30.0f);
    for (int i = 0; i < N; i++) if (isinf(r[i]) && g[i] == -INFINITY) g[i] = r[i] = 0;
    check("softcap", g, r, N, 2e-5f, 2e-5f);

    float x_an[N], y_an[N], w_an[N], r_an[N]; double ssy = 0;
    for (int i = 0; i < N; i++) { x_an[i] = rnd(3); y_an[i] = rnd(2); w_an[i] = rnd(2); ssy += (double)y_an[i] * y_an[i]; }
    memcpy(r_an, x_an, sizeof r_an);
    k_add_norm(x_an, y_an, w_an, N, 0.75f);
    for (int i = 0; i < N; i++) r_an[i] = (float)((r_an[i] + y_an[i] * w_an[i] / sqrt(ssy / N + 1e-6)) * 0.75);
    check("add_norm", x_an, r_an, N, 1e-5f, 1e-5f);

    for (int i = 0; i < 128; i++) x[i] = y[i] = rnd(2);
    k_rope_interleaved(x, cs, 128);
    for (int i = 0; i < 64; i++) { yr[2 * i] = y[2 * i] * cs[i] - y[2 * i + 1] * cs[64 + i]; yr[2 * i + 1] = y[2 * i + 1] * cs[i] + y[2 * i] * cs[64 + i]; }
    check("rope interlv", x, yr, 128, 1e-6f, 1e-6f);

    // Sampler & repetition/frequency penalties (TOP_K_MAX = 256, min_p, bare_penalties)
    {
        enum { NV = 512 };
        float slog[NV], sref[NV];
        uint32_t mark[NV] = {0};
        for (int i = 0; i < NV; i++) slog[i] = sref[i] = (i == 7) ? -INFINITY : rnd(5);
        int32_t hist[] = {10, 20, 7, 30, 20, 40, 20};      // repeat_last_n = 5 -> {7, 30, 20, 40, 20}
        sampling sp = {.temp = 1.0f, .top_p = 1.0f, .top_k = 200, .presence = 0.0f,
                       .min_p = 0.0f, .repeat_penalty = 1.5f, .freq_penalty = 0.25f, .repeat_last_n = 5};
        engine se = {.n_vocab = NV, .logits = slog};
        bare_penalties(&se, &sp, hist, 7, mark, 1);
        int seen_w[NV] = {0};
        for (int i = 2; i < 7; i++) {
            int id = hist[i];
            if (!seen_w[id]) { seen_w[id] = 1; if (!isinf(sref[id])) sref[id] = sref[id] > 0 ? sref[id] / 1.5f : sref[id] * 1.5f; }
            sref[id] -= 0.25f;
        }
        int inf_ok = isinf(slog[7]) && slog[7] < 0;
        slog[7] = sref[7] = 0;
        check("penalties", slog, sref, NV, 1e-6f, 1e-6f);
        if (!inf_ok) { failures++; puts("penalties -inf   FAIL"); }

        // min_p = 0.2: token 3 (logit 10 -> p_max) and token 11 (logit 9 -> p ~ 0.368*p_max) survive; token 99 (logit 5 -> p ~ 0.0067*p_max) is pruned
        for (int i = 0; i < NV; i++) slog[i] = -100.0f;
        slog[3] = 10.0f; slog[11] = 9.0f; slog[99] = 5.0f;
        sampling sm = {.temp = 1.0f, .top_p = 1.0f, .top_k = 256, .presence = 0.0f, .min_p = 0.2f};
        int bad_mp = 0;
        for (int k = 0; k < 20; k++) {
            int32_t pick = bare_sample(&se, &sm, NULL, 0, (float)k / 20.0f);
            if (pick != 3 && pick != 11) bad_mp++;
        }
        // top_k = 200 picks a rank-150 token when all logits 0..199 are equal
        for (int i = 0; i < NV; i++) slog[i] = (i < 200) ? 1.0f : -100.0f;
        sm.min_p = 0.0f; sm.top_k = 200;
        int32_t p150 = bare_sample(&se, &sm, NULL, 0, 0.751f);
        if (bad_mp || p150 < 140 || p150 >= 200) {
            failures++;
            printf("sample min_p/k   FAIL (bad_mp=%d p150=%d)\n", bad_mp, p150);
        } else {
            puts("sample min_p/k   ok");
        }
    }

    // OLR-W2 v2 NEON assembly kernels (k_olr_project, k_olr_quant_r128, k_olr_w2_dot16_v2 contiguous & indexed)
    {
        enum { ROWS = 32, COLS = 256, K = 16, NB128 = COLS / 128 };
        float Q[K * COLS], W[ROWS * COLS], xv[COLS], alpha[K], aeff[K], rv[COLS], rmeta[NB128 * 2];
        int8_t rq[COLS], P16[(ROWS / 16) * K * 16];
        uint8_t w2[(ROWS / 16) * NB128 * 544];
        float psc[K], y_cont[ROWS], y_idx[ROWS], y_ref[ROWS];
        memset(w2, 0, sizeof w2);

        for (int i = 0; i < K * COLS; i++) Q[i] = rnd(1.0f);
        for (int j = 0; j < K; j++) {
            for (int p = 0; p < j; p++) {
                double d = 0; for (int i = 0; i < COLS; i++) d += (double)Q[j * COLS + i] * Q[p * COLS + i];
                for (int i = 0; i < COLS; i++) Q[j * COLS + i] -= (float)(d * Q[p * COLS + i]);
            }
            double n2 = 0; for (int i = 0; i < COLS; i++) n2 += (double)Q[j * COLS + i] * Q[j * COLS + i];
            float inv = (float)(1.0 / sqrt(n2));
            for (int i = 0; i < COLS; i++) Q[j * COLS + i] *= inv;
        }
        for (int i = 0; i < ROWS * COLS; i++) W[i] = rnd(0.2f);
        for (int i = 0; i < COLS; i++) xv[i] = rnd(0.5f);
        for (int j = 0; j < K; j++) { float c = rnd(2.0f); for (int i = 0; i < COLS; i++) xv[i] += c * Q[j * COLS + i]; }

        for (int j = 0; j < K; j++) {
            float pf[ROWS], am = 0;
            for (int r = 0; r < ROWS; r++) {
                double s = 0; for (int i = 0; i < COLS; i++) s += (double)W[r * COLS + i] * Q[j * COLS + i];
                pf[r] = (float)s; if (fabsf(pf[r]) > am) am = fabsf(pf[r]);
            }
            psc[j] = am > 0 ? am / 127.0f : 1.0f;
            for (int r = 0; r < ROWS; r++) {
                int q = (int)lrintf(pf[r] / psc[j]);
                if (q < -127) q = -127; if (q > 127) q = 127;
                P16[((r / 16) * K + j) * 16 + (r & 15)] = (int8_t)q;
            }
        }
        for (int r = 0; r < ROWS; r++) {
            for (int b = 0; b < NB128; b++) {
                const float *wb = W + r * COLS + b * 128;
                float ss = 0; for (int j = 0; j < 128; j++) ss += wb[j] * wb[j];
                float step = sqrtf(ss / 128.0f) * 0.9957f, num = 0, den = 0;
                uint8_t q[128] = {0};
                if (step > 0) for (int j = 0; j < 128; j++) {
                    float u = wb[j] / step;
                    uint8_t c = u >= 1.0f ? 3 : (u >= 0.0f ? 2 : (u >= -1.0f ? 1 : 0));
                    q[j] = c; float lv = (float)c - 1.5f; num += wb[j] * lv; den += lv * lv;
                }
                uint8_t *blk = w2 + ((r / 16) * NB128 + b) * 544;
                int lr = r & 15, sh = (lr >> 2) * 2, rslot = lr & 3;
                __fp16 dh = (__fp16)(den > 0 ? num / den : 0.0f);
                memcpy(blk + lr * 2, &dh, 2);
                for (int j = 0; j < 128; j++) blk[32 + (j >> 2) * 16 + rslot * 4 + (j & 3)] |= (uint8_t)(q[j] << sh);
            }
        }

        double aref[K], rref[COLS];
        for (int i = 0; i < COLS; i++) rref[i] = xv[i];
        for (int j = 0; j < K; j++) {
            double d = 0; for (int i = 0; i < COLS; i++) d += (double)Q[j * COLS + i] * rref[i];
            aref[j] = d; for (int i = 0; i < COLS; i++) rref[i] -= d * Q[j * COLS + i];
        }
        float rho = k_olr_project(Q, K, COLS, xv, alpha, rv);
        k_olr_quant_r128(rv, NB128, rq, rmeta);
        for (int j = 0; j < K; j++) aeff[j] = alpha[j] * psc[j];
        int32_t idx[K]; for (int j = 0; j < K; j++) idx[j] = j;
        for (int rg = 0; rg < ROWS / 16; rg++) {
            struct olr_p_desc d1 = {P16 + rg * K * 16, aeff, NULL, K};
            struct olr_p_desc d2 = {P16 + rg * K * 16, aeff, idx, K};
            k_olr_w2_dot16_v2(w2 + rg * NB128 * 544, rq, rmeta, NB128, &d1, y_cont + rg * 16);
            k_olr_w2_dot16_v2(w2 + rg * NB128 * 544, rq, rmeta, NB128, &d2, y_idx + rg * 16);
        }
        for (int r = 0; r < ROWS; r++) {
            double acc = 0;
            for (int j = 0; j < K; j++) acc += (double)P16[((r / 16) * K + j) * 16 + (r & 15)] * psc[j] * aref[j];
            for (int b = 0; b < NB128; b++) {
                const uint8_t *blk = w2 + ((r / 16) * NB128 + b) * 544;
                int lr = r & 15, sh = (lr >> 2) * 2, rslot = lr & 3;
                __fp16 dh; memcpy(&dh, blk + lr * 2, 2);
                for (int j = 0; j < 128; j++) {
                    int c = (blk[32 + (j >> 2) * 16 + rslot * 4 + (j & 3)] >> sh) & 3;
                    acc += ((double)c - 1.5) * (double)dh * rref[b * 128 + j];
                }
            }
            y_ref[r] = (float)acc;
        }
        check("olr w2 cont", y_cont, y_ref, ROWS, 5e-2f, 2e-2f);
        check("olr w2 idx ", y_idx, y_cont, ROWS, 1e-5f, 1e-5f);
        if (!(rho >= 0.0f && rho <= 1.001f)) { failures++; printf("olr rho          FAIL (%g)\n", rho); }
    }

    // FlashAttention-2 GQA NEON assembly (k_flash_attn_gqa: G=1/2/3/4/8, H=64/96/128/256/512, ring wrap, softcap)
    {
        static const struct { int G, H, ring, start, len; float cap; const char *name; } cases[] = {
            {1, 128, 128,  0,  73,  0.0f, "flash g1 h128"},
            {2, 128,  64, 45,  53,  0.0f, "flash g2 wrap"},
            {3,  96,  64, 50,  40,  0.0f, "flash g3 h96 "},
            {4, 256, 128, 90, 113,  0.0f, "flash g4 h256"},
            {4, 512,  64, 30,  64, 50.0f, "flash g4 cap "},
            {8, 128, 128,  0,   1,  0.0f, "flash g8 len1"},
            {8, 256,  96, 70,  85,  0.0f, "flash g8 h256"},
        };
        static __fp16 fq[8 * 512], fk[128 * 512], fv[128 * 512];
        static float fo[8 * 512], fr[8 * 512];
        for (size_t c = 0; c < sizeof cases / sizeof *cases; c++) {
            int G = cases[c].G, H = cases[c].H, ring = cases[c].ring, start = cases[c].start, len = cases[c].len;
            float scale = 1.0f / sqrtf((float)H), cap = cases[c].cap;
            for (int i = 0; i < G * H; i++) fq[i] = (__fp16)rnd(2.0f);
            for (int i = 0; i < ring * H; i++) { fk[i] = (__fp16)rnd(2.0f); fv[i] = (__fp16)rnd(2.0f); }
            uint64_t rs = (uint64_t)(uint32_t)start | ((uint64_t)(uint32_t)ring << 32);
            k_flash_attn_gqa(fq, fk, fv, fo, G, H, len, rs, scale, cap);
            for (int g = 0; g < G; g++) {
                double sc[128], mx = -1e30, sum = 0;
                for (int j = 0; j < len; j++) {
                    int sl = (start + j) % ring;
                    double d = 0;
                    for (int i = 0; i < H; i++) d += (double)fq[g * H + i] * (double)fk[sl * H + i];
                    d *= scale;
                    if (cap > 0.0f) d = (double)cap * tanh(d / (double)cap);
                    sc[j] = d;
                    if (d > mx) mx = d;
                }
                for (int j = 0; j < len; j++) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
                for (int i = 0; i < H; i++) {
                    double acc = 0;
                    for (int j = 0; j < len; j++) acc += sc[j] * (double)fv[((start + j) % ring) * H + i];
                    fr[g * H + i] = (float)(acc / sum);
                }
            }
            check(cases[c].name, fo, fr, G * H, 2e-3f, 2e-3f);
        }
    }

    // Pure-assembly Apple AMX BLAS/GEMM (amx_blas.S): bare_amx_sgemm (FMA32) & bare_amx_qgemm (Q4_0/Q8_0/F16/BF16/F32)
    {
        static const struct { int M, N, K; const char *name; } sg[] = {
            {13, 67, 131, "amx sgemm 64x16"},
            {37, 97, 260, "amx sgemm 32x32"},
        };
        for (size_t c = 0; c < sizeof sg / sizeof *sg; c++) {
            int M = sg[c].M, N = sg[c].N, K = sg[c].K;
            int lda = K + 5, ldb = K + 7, ldc = N + 3;
            float *A = calloc((size_t)(M * lda), 4), *B = calloc((size_t)(N * ldb), 4);
            float *C = calloc((size_t)(M * ldc), 4), *R = calloc((size_t)(M * N), 4), *G = calloc((size_t)(M * N), 4);
            for (int m = 0; m < M; m++) for (int k = 0; k < K; k++) A[m * lda + k] = rnd(1.0f);
            for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) B[n * ldb + k] = rnd(1.0f);
            bare_amx_sgemm(M, N, K, A, lda, B, ldb, C, ldc);
            for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
                double s = 0;
                for (int k = 0; k < K; k++) s += (double)A[m * lda + k] * (double)B[n * ldb + k];
                R[m * N + n] = (float)s;
                G[m * N + n] = C[m * ldc + n];
            }
            check(sg[c].name, G, R, (size_t)(M * N), 1e-4f, 1e-4f);
            free(A); free(B); free(C); free(R); free(G);
        }
        // Quantized AMX QGEMM: Q4_0, Q8_0, F16, BF16, F32 with odd rows=49, cols=384, n=37
        enum { QM = 37, QN = 49, QK = 384 };
        float *Wf = malloc(QN * QK * 4), *Wdq = malloc(QN * QK * 4);
        float *Xq = malloc(QM * QK * 4), *Cq = malloc(QM * QN * 4), *Cr = malloc(QM * QN * 4);
        for (int i = 0; i < QN * QK; i++) Wf[i] = rnd(0.25f);
        for (int i = 0; i < QM * QK; i++) Xq[i] = rnd(1.0f);
        static const struct { int type; const char *name; } qt[] = {
            {0, "amx qgemm F32 "}, {1, "amx qgemm F16 "}, {30, "amx qgemm BF16"},
            {2, "amx qgemm Q4_0"}, {8, "amx qgemm Q8_0"},
        };
        for (size_t ti = 0; ti < sizeof qt / sizeof *qt; ti++) {
            int t = qt[ti].type;
            int64_t rb = bare_type_row_bytes(t, QK);
            uint8_t *Wq = calloc((size_t)(QN * rb), 1);
            for (int r = 0; r < QN; r++) {
                if (t == 0) memcpy(Wq + r * rb, Wf + r * QK, QK * 4);
                else if (t == 1) for (int k = 0; k < QK; k++) ((__fp16 *)(Wq + r * rb))[k] = (__fp16)Wf[r * QK + k];
                else if (t == 30) for (int k = 0; k < QK; k++) { uint32_t u; memcpy(&u, &Wf[r * QK + k], 4); ((uint16_t *)(Wq + r * rb))[k] = (uint16_t)(u >> 16); }
                else if (t == 2) k_quant_q4_row(Wf + r * QK, QK, Wq + r * rb);
                else if (t == 8) k_quant_q8_row(Wf + r * QK, QK, Wq + r * rb);
                bare_dequant_row(t, Wq + r * rb, QK, Wdq + r * QK);
            }
            bare_amx_qgemm(t, Wq, QN, QK, Xq, QK, QM, Cq, QN);
            for (int m = 0; m < QM; m++) for (int n = 0; n < QN; n++) {
                double s = 0;
                for (int k = 0; k < QK; k++) s += (double)Wdq[n * QK + k] * (double)Xq[m * QK + k];
                Cr[m * QN + n] = (float)s;
            }
            float rel = (t == 0) ? 1e-4f : 1e-2f, abst = (t == 0) ? 1e-4f : 3e-2f;
            check(qt[ti].name, Cq, Cr, QM * QN, rel, abst);
            free(Wq);
        }
        free(Wf); free(Wdq); free(Xq); free(Cq); free(Cr);
    }

    // Universal AMX/SME Batched FlashAttention-2 (amx_ops.S): causal, SWA ring-wrap, softcap, H=128/256/512
    {
        int64_t has_amx = amx_fp_available(), has_sme = sme_available();
        if (has_amx || has_sme) {
            static const struct { int H, br, pos0, win, ring, has_sink; float cap, sink; const char *name; } fa[] = {
                {128, 32,  0, 4096, 4096, 0,  0.0f, 0.0f, "amx fa2 h128 c"},
                {256, 25, 64,   32,   48, 0, 50.0f, 0.0f, "amx fa2 h256 sw"},
                {512, 19, 40,   48,   64, 0, 30.0f, 0.0f, "amx fa2 h512 sc"},
                { 64, 24, 32,   64,  128, 1,  0.0f, 2.5f, "amx fa2 h64 snk"},
                {576, 32, 90, 4096, 4096, 0,  0.0f, 0.0f, "amx fa2 h576 c"},
                {768, 21, 40,   48,   64, 0,  0.0f, 0.0f, "amx fa2 h768 sw"},
            };
            for (size_t c = 0; c < sizeof fa / sizeof *fa; c++) {
                int H = fa[c].H, br = fa[c].br, pos0 = fa[c].pos0, win = fa[c].win, ring = fa[c].ring;
                float cap = fa[c].cap, scale = 1.0f / sqrtf((float)H);
                __fp16 *fq = calloc((size_t)(br * 2 * H), 2);
                __fp16 *fk = calloc((size_t)(ring * H), 2);
                __fp16 *fv = calloc((size_t)(ring * H), 2);
                float *fo = calloc((size_t)(br * (2 * H + 16)), 4);
                float *fr = calloc((size_t)(br * H), 4);
                float *fg = calloc((size_t)(br * H), 4);
                for (int i = 0; i < br * 2 * H; i++) fq[i] = (__fp16)rnd(0.5f);
                for (int i = 0; i < ring * H; i++) { fk[i] = (__fp16)rnd(0.5f); fv[i] = (__fp16)rnd(0.5f); }
                struct amx_fa_args a = {
                    .q = fq + H, .k = fk, .v = fv, .out = fo + H,
                    .q_stride_bytes = 2 * H * 2, .o_stride_bytes = (2 * H + 16) * 4,
                    .head_dim = H, .br = br, .pos0 = pos0, .window = win, .ring = ring,
                    .scale = scale, .cap = cap, .sink = fa[c].sink, .has_sink = fa[c].has_sink,
                };
                k_amx_flash_attn_prefill(&a, has_amx ? 0 : 1);
                for (int t = 0; t < br; t++) {
                    int pq = pos0 + t, first = pq + 1 - win;
                    if (first < 0) first = 0;
                    int len = pq - first + 1;
                    double *sc = malloc((size_t)len * 8), mx = fa[c].has_sink ? (double)fa[c].sink : -1e30, sum = 0;
                    for (int j = 0; j < len; j++) {
                        int sl = (first + j) % ring;
                        double d = 0;
                        for (int i = 0; i < H; i++) d += (double)fq[(t * 2 + 1) * H + i] * (double)fk[sl * H + i];
                        d *= scale;
                        if (cap > 0.0f) d = (double)cap * tanh(d / (double)cap);
                        sc[j] = d;
                        if (d > mx) mx = d;
                    }
                    if (fa[c].has_sink) sum = exp((double)fa[c].sink - mx);
                    for (int j = 0; j < len; j++) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
                    for (int i = 0; i < H; i++) {
                        double acc = 0;
                        for (int j = 0; j < len; j++) acc += sc[j] * (double)fv[((first + j) % ring) * H + i];
                        fr[t * H + i] = (float)(acc / sum);
                        fg[t * H + i] = fo[t * (2 * H + 16) + H + i];
                    }
                    free(sc);
                }
                check(fa[c].name, fg, fr, (size_t)(br * H), 2e-3f, 2e-3f);
                free(fq); free(fk); free(fv); free(fo); free(fr); free(fg);
            }
        }
    }

    // .bare v2 Apple M3 hardware tiles (bare_v2.S): B8, B4, B4A pack + ldnp sdot + smmla mm (including odd nrows=29 tail!)
    {
        enum { COLS = 512, NB = COLS / 32, R32 = 32, R29 = 29, T8 = 8 };
        static float xf[T8 * COLS], wref[R32 * COLS];
        static int8_t hi[COLS], lo[COLS];
        static float xsc[NB];
        static uint8_t pack8[NB * PACK_BLOCK];
        for (int i = 0; i < T8 * COLS; i++) xf[i] = rnd(2.0f);
        k_quant_wide(xf, NB, hi, xsc, lo);
        {
            static uint8_t q8[R32 * NB * 34], b8[NB * B8_BLOCK];
            static uint8_t q4[R32 * NB * 18], b4[NB * B4_BLOCK];
            static uint8_t q41[R32 * NB * 20], b4a[NB * B4A_BLOCK];
            static uint8_t q4k[R32 * (COLS / 256) * 144], b4k[NB * B4A_BLOCK];
            for (int r = 0; r < R32; r++) {
                for (int i = 0; i < COLS; i++) wref[r * COLS + i] = rnd(2.0f);
                k_quant_q8_row(wref + r * COLS, COLS, q8 + r * NB * 34);
                k_quant_q4_row(wref + r * COLS, COLS, q4 + r * NB * 18);
                k_quant_q4_1_row(wref + r * COLS, COLS, q41 + r * NB * 20);
                // Random valid Q4_K super-blocks
                for (int sb = 0; sb < COLS / 256; sb++) {
                    uint8_t *p = q4k + (r * (COLS / 256) + sb) * 144;
                    __fp16 d = (__fp16)(0.01f + fabsf(rnd(0.03f))), dm = (__fp16)(0.01f + fabsf(rnd(0.03f)));
                    memcpy(p, &d, 2); memcpy(p + 2, &dm, 2);
                    for (int k = 4; k < 144; k++) p[k] = (uint8_t)arc4random();
                }
            }
            for (int t = 0; t < T8; t++)
                k_quant_pack(xf + t * COLS, NB, pack8 + (t / 2) * 64 + (t % 2) * 8,
                             (float *)(pack8 + 256 + (t / 2) * 16 + (t % 2) * 4));

            // Compare each product with the activations it actually consumes.
            static float xq8[T8 * COLS], xq15[T8 * COLS];
            for (int t = 0; t < T8; t++) for (int b = 0; b < NB; b++) {
                int8_t h_c[32], l_c[32]; float s_c;
                k_quant_wide(xf + t * COLS + b * 32, 1, h_c, &s_c, l_c);
                for (int j = 0; j < 32; j++) {
                    xq8[t * COLS + b * 32 + j] = (float)h_c[j] * s_c;
                    xq15[t * COLS + b * 32 + j] = (128 * h_c[j] + l_c[j]) * (s_c / 128);
                }
            }

            float got[T8 * R32], ref[T8 * R32];
            // 1. B8 (32 rows & 29 rows): 15-bit exact dot & mm vs exact dequantized Q8_0
            k_b8_pack_q8(q8, NB * 34, NB, R32, b8);
            k_b8_dot_32x1(b8, hi, xsc, NB, got, lo, R32);
            for (int r = 0; r < R32; r++) {
                float wr[COLS]; bare_dequant_row(TYPE_Q8_0, q8 + r * NB * 34, COLS, wr);
                double s = 0; for (int i = 0; i < COLS; i++) s += (double)wr[i] * (double)xq15[i];
                ref[r] = (float)s;
            }
            check("b8 dot 32x1 ", got, ref, R32, 1e-5f, 2e-4f);
            k_b8_mm_32x8(b8, pack8, NB, got, R32 * 4, R32);
            for (int t = 0; t < T8; t++) for (int r = 0; r < R32; r++) {
                float wr[COLS]; bare_dequant_row(TYPE_Q8_0, q8 + r * NB * 34, COLS, wr);
                double s = 0; for (int i = 0; i < COLS; i++) s += (double)wr[i] * (double)xq15[t * COLS + i];
                ref[t * R32 + r] = (float)s;
            }
            check("b8 mm 32x8  ", got, ref, T8 * R32, 1e-5f, 2e-4f);

            // 2. B4 (Q4_0 bit-exact, 29-row odd tail!): dot & mm
            k_b4_pack_q4(q4, NB * 18, NB, R29, b4);
            memset(got, 0, sizeof got);
            k_b4_dot_32x1(b4, hi, xsc, NB, got, R29);
            for (int r = 0; r < R29; r++) {
                float wr[COLS]; bare_dequant_row(TYPE_Q4_0, q4 + r * NB * 18, COLS, wr);
                double s = 0; for (int i = 0; i < COLS; i++) s += (double)wr[i] * (double)xq8[i];
                ref[r] = (float)s;
            }
            check("b4 dot 29x1 ", got, ref, R29, 2e-4f, 2e-3f);
            k_b4_mm_32x8(b4, pack8, NB, got, R29 * 4, R29);
            for (int t = 0; t < T8; t++) for (int r = 0; r < R29; r++) {
                float wr[COLS]; bare_dequant_row(TYPE_Q4_0, q4 + r * NB * 18, COLS, wr);
                double s = 0; for (int i = 0; i < COLS; i++) s += (double)wr[i] * (double)xq8[t * COLS + i];
                ref[t * R29 + r] = (float)s;
            }
            check("b4 mm 29x8  ", got, ref, T8 * R29, 2e-4f, 2e-3f);

            // 3. B4A from Q4_1 (quantized from F32) + direct Q4_K -> B4A (32 rows & 29 rows): dot & mm
            k_b4a_pack_q4_1(q41, NB * 20, NB, R32, b4a);
            k_b4a_dot_32x1(b4a, hi, xsc, NB, got, R32);
            for (int r = 0; r < R32; r++) {
                float wr[COLS]; bare_dequant_row(TYPE_Q4_1, q41 + r * NB * 20, COLS, wr);
                double s = 0; for (int i = 0; i < COLS; i++) s += (double)wr[i] * (double)xq8[i];
                ref[r] = (float)s;
            }
            check("b4a q41 dot ", got, ref, R32, 2e-4f, 2e-3f);
            k_b4a_mm_32x8(b4a, pack8, NB, got, R32 * 4, R32);
            for (int t = 0; t < T8; t++) for (int r = 0; r < R32; r++) {
                float wr[COLS]; bare_dequant_row(TYPE_Q4_1, q41 + r * NB * 20, COLS, wr);
                double s = 0; for (int i = 0; i < COLS; i++) s += (double)wr[i] * (double)xq8[t * COLS + i];
                ref[t * R32 + r] = (float)s;
            }
            check("b4a q41 mm  ", got, ref, T8 * R32, 2e-4f, 2e-3f);

            k_b4a_pack_q4_k(q4k, (COLS / 256) * 144, NB, R29, b4k);
            float got_d[R29];
            k_b4a_dot_32x1(b4k, hi, xsc, NB, got_d, R29);
            for (int r = 0; r < R29; r++) {
                float wr[COLS]; bare_dequant_row(TYPE_Q4_K, q4k + r * (COLS / 256) * 144, COLS, wr);
                double s = 0; for (int i = 0; i < COLS; i++) s += (double)wr[i] * (double)xq8[i];
                ref[r] = (float)s;
            }
            check("b4a q4k dot ", got_d, ref, R29, 2e-3f, 2.5e-1f);
            k_b4a_mm_32x8(b4k, pack8, NB, got, R29 * 4, R29);
            check("b4a q4k d=m ", got, got_d, R29, 1e-5f, 1e-4f);
            for (int t = 0; t < T8; t++) for (int r = 0; r < R29; r++) {
                float wr[COLS]; bare_dequant_row(TYPE_Q4_K, q4k + r * (COLS / 256) * 144, COLS, wr);
                double s = 0; for (int i = 0; i < COLS; i++) s += (double)wr[i] * (double)xq8[t * COLS + i];
                ref[t * R29 + r] = (float)s;
            }
            check("b4a q4k mm  ", got, ref, T8 * R29, 2e-3f, 2.5e-1f);

            // 4. Extended .bare v2 tiles: B2, B3, B4I, B4M, B5, B6, B16 (dot_32x1 + mm_32x8, odd nrows=29!)
            {
                static uint8_t b2[NB * B2_BLOCK], b3[NB * B3_BLOCK], b4i[NB * B4I_BLOCK], b4m[NB * B4M_BLOCK];
                static uint8_t b5[NB * B5_BLOCK], b6[NB * B6_BLOCK], b16[NB * B16_BLOCK];
                static const int8_t iq_lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113};
                static const int8_t mx_lut[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
                double w_b2[R29][COLS], w_b3[R29][COLS], w_b4i[R29][COLS], w_b4m[R29][COLS], w_b5[R29][COLS], w_b6[R29][COLS], w_b16[R29][COLS];
                memset(b2, 0, sizeof b2); memset(b3, 0, sizeof b3); memset(b4i, 0, sizeof b4i); memset(b4m, 0, sizeof b4m);
                memset(b5, 0, sizeof b5); memset(b6, 0, sizeof b6); memset(b16, 0, sizeof b16);
                for (int r = 0; r < R29; r++) for (int b = 0; b < NB; b++) {
                    __fp16 sc = (__fp16)(0.01f + fabsf(rnd(0.05f))), mn = (__fp16)rnd(0.5f);
                    __fp16 sci = (__fp16)(0.002f + fabsf(rnd(0.008f)));
                    uint8_t q2[32], q3[32], h3[32], q4i[32], q4m[32], q5l[32], h5[32], q6l[32], h6[32];
                    for (int i = 0; i < 32; i++) {
                        q2[i] = arc4random_uniform(4);
                        int v3 = (int)arc4random_uniform(8); q3[i] = (uint8_t)(v3 & 3); h3[i] = (uint8_t)(v3 >> 2);
                        q4i[i] = (uint8_t)arc4random_uniform(16); q4m[i] = (uint8_t)arc4random_uniform(16);
                        int v5 = (int)arc4random_uniform(32); q5l[i] = (uint8_t)(v5 & 15); h5[i] = (uint8_t)(v5 >> 4);
                        int v6 = (int)arc4random_uniform(64); q6l[i] = (uint8_t)(v6 & 15); h6[i] = (uint8_t)(v6 >> 4);
                        __fp16 w16 = (__fp16)rnd(2.0f);
                        memcpy(b16 + b * B16_BLOCK + (i / 4) * 256 + r * 8 + (i % 4) * 2, &w16, 2);
                        w_b2[r][b * 32 + i]  = (double)sc * q2[i] + (double)mn;
                        w_b3[r][b * 32 + i]  = (double)sc * (v3 - 4);
                        w_b4i[r][b * 32 + i] = (double)sci * iq_lut[q4i[i]];
                        w_b4m[r][b * 32 + i] = (double)sc * mx_lut[q4m[i]];
                        w_b5[r][b * 32 + i]  = (double)sc * v5 + (double)mn;
                        w_b6[r][b * 32 + i]  = (double)sci * (v6 - 32);
                        w_b16[r][b * 32 + i] = (double)w16;
                    }
                    // Write B2, B3, B4I, B4M, B5, B6 tiles
                    memcpy(b2  + b * B2_BLOCK  + 2 * r, &sc, 2); memcpy(b2 + b * B2_BLOCK + 64 + 2 * r, &mn, 2);
                    memcpy(b3  + b * B3_BLOCK  + 2 * r, &sc, 2);
                    memcpy(b4i + b * B4I_BLOCK + 2 * r, &sci, 2);
                    memcpy(b4m + b * B4M_BLOCK + 2 * r, &sc, 2);
                    memcpy(b5  + b * B5_BLOCK  + 2 * r, &sc, 2); memcpy(b5 + b * B5_BLOCK + 64 + 2 * r, &mn, 2);
                    memcpy(b6  + b * B6_BLOCK  + 2 * r, &sci, 2);
                    for (int p = 0; p < 2; p++) for (int k = 0; k < 4; k++) {
                        b2[b * B2_BLOCK + 128 + p * 128 + 4 * r + k] = (uint8_t)(q2[4*p+k] | (q2[8+4*p+k]<<2) | (q2[16+4*p+k]<<4) | (q2[24+4*p+k]<<6));
                        b3[b * B3_BLOCK +  64 + p * 128 + 4 * r + k] = (uint8_t)(q3[4*p+k] | (q3[8+4*p+k]<<2) | (q3[16+4*p+k]<<4) | (q3[24+4*p+k]<<6));
                        b6[b * B6_BLOCK + 576 + p * 128 + 4 * r + k] = (uint8_t)(h6[4*p+k] | (h6[8+4*p+k]<<2) | (h6[16+4*p+k]<<4) | (h6[24+4*p+k]<<6));
                    }
                    for (int p = 0; p < 4; p++) for (int k = 0; k < 4; k++) {
                        b4i[b * B4I_BLOCK +  64 + p * 128 + 4 * r + k] = (uint8_t)(q4i[4*p+k] | (q4i[16+4*p+k]<<4));
                        b4m[b * B4M_BLOCK +  64 + p * 128 + 4 * r + k] = (uint8_t)(q4m[4*p+k] | (q4m[16+4*p+k]<<4));
                        b5 [b * B5_BLOCK  + 128 + p * 128 + 4 * r + k] = (uint8_t)(q5l[4*p+k] | (q5l[16+4*p+k]<<4));
                        b6 [b * B6_BLOCK  +  64 + p * 128 + 4 * r + k] = (uint8_t)(q6l[4*p+k] | (q6l[16+4*p+k]<<4));
                    }
                    for (int k = 0; k < 4; k++) {
                        uint8_t byte3 = 0, byte5 = 0;
                        for (int g = 0; g < 8; g++) { byte3 |= (uint8_t)(h3[4*g+k] << g); byte5 |= (uint8_t)(h5[4*g+k] << g); }
                        b3[b * B3_BLOCK + 320 + 4 * r + k] = byte3;
                        b5[b * B5_BLOCK + 640 + 4 * r + k] = byte5;
                    }
                }
                #define CHECK_BEXT(NAME, WBUF, WREF, DOTFN, MMFN, XARR) do { \
                    for (int t = 0; t < T8; t++) for (int r = 0; r < R29; r++) { \
                        double s = 0; for (int i = 0; i < COLS; i++) s += WREF[r][i] * (double)XARR[t * COLS + i]; \
                        ref[t * R29 + r] = (float)s; \
                    } \
                    DOTFN; check(NAME " dot", got, ref, R29, 2e-4f, 3e-3f); \
                    MMFN;  check(NAME " mm ", got, ref, T8 * R29, 2e-4f, 3e-3f); \
                } while (0)
                CHECK_BEXT("b2 ", b2,  w_b2,  k_b2_dot_32x1(b2, hi, xsc, NB, got, R29),     k_b2_mm_32x8(b2, pack8, NB, got, R29*4, R29),  xq8);
                // Generated bkc.py pure `tbl` LUT-SIMD (zero mul!) on the EXACT same B2 tile
                k_b2_lut_32x1(b2, hi, xsc, NB, got, R29);
                for (int r = 0; r < R29; r++) {
                    double s = 0; for (int i = 0; i < COLS; i++) s += w_b2[r][i] * (double)xq8[i];
                    ref[r] = (float)s;
                }
                check("b2  lut (tbl)", got, ref, R29, 2e-4f, 3e-3f);
                CHECK_BEXT("b3 ", b3,  w_b3,  k_b3_dot_32x1(b3, hi, xsc, NB, got, R29),     k_b3_mm_32x8(b3, pack8, NB, got, R29*4, R29),  xq8);
                CHECK_BEXT("b4i", b4i, w_b4i, k_b4i_dot_32x1(b4i, hi, xsc, NB, got, R29),   k_b4i_mm_32x8(b4i, pack8, NB, got, R29*4, R29), xq8);
                CHECK_BEXT("b4m", b4m, w_b4m, k_b4m_dot_32x1(b4m, hi, xsc, NB, got, R29),   k_b4m_mm_32x8(b4m, pack8, NB, got, R29*4, R29), xq8);
                CHECK_BEXT("b5 ", b5,  w_b5,  k_b5_dot_32x1(b5, hi, xsc, NB, got, R29),     k_b5_mm_32x8(b5, pack8, NB, got, R29*4, R29),  xq8);
                CHECK_BEXT("b6 ", b6,  w_b6,  k_b6_dot_32x1(b6, hi, xsc, NB, got, R29),     k_b6_mm_32x8(b6, pack8, NB, got, R29*4, R29),  xq8);
                CHECK_BEXT("b16", b16, w_b16, k_b16_dot_32x1(b16, hi, xsc, NB, got, lo, R29), k_b16_mm_32x8(b16, pack8, NB, got, R29*4, R29), xf);

                // Generated bkc.py Split-Bitplane BP4 (exact 4-bit, progressive H3 3-bit, H2 2-bit, mm_32x8, unpack_f16)
                static uint8_t q4_raw[R29 * NB * 18], bp4[NB * BP4_BLOCK];
                static double w_bp4[R29][COLS], w_bp4_h3[R29][COLS], w_bp4_h2[R29][COLS];
                for (int r = 0; r < R29; r++) for (int b = 0; b < NB; b++) {
                    uint8_t *blk = q4_raw + (r * NB + b) * 18;
                    __fp16 sc = (__fp16)(0.01f + fabsf(rnd(0.05f)));
                    memcpy(blk, &sc, 2);
                    for (int i = 0; i < 16; i++) {
                        uint8_t qlo = (uint8_t)arc4random_uniform(16), qhi = (uint8_t)arc4random_uniform(16);
                        blk[2 + i] = (uint8_t)(qlo | (qhi << 4));
                        w_bp4[r][b * 32 + i]      = (double)sc * (double)((int)qlo - 8);
                        w_bp4[r][b * 32 + 16 + i] = (double)sc * (double)((int)qhi - 8);
                        w_bp4_h3[r][b * 32 + i]      = (double)sc * (2.0 * (double)(qlo >> 1) - 7.5);
                        w_bp4_h3[r][b * 32 + 16 + i] = (double)sc * (2.0 * (double)(qhi >> 1) - 7.5);
                        w_bp4_h2[r][b * 32 + i]      = (double)sc * (4.0 * (double)(qlo >> 2) - 6.5);
                        w_bp4_h2[r][b * 32 + 16 + i] = (double)sc * (4.0 * (double)(qhi >> 2) - 6.5);
                    }
                }
                k_bp4_pack_q4(q4_raw, NB * 18, NB, R29, bp4);
                // 1. Exact BP4 (pure tbl LUT-SIMD, zero mul!)
                for (int r = 0; r < R29; r++) {
                    double s = 0; for (int i = 0; i < COLS; i++) s += w_bp4[r][i] * (double)xq8[i];
                    ref[r] = (float)s;
                }
                k_bp4_dot_32x1(bp4, hi, xsc, NB, got, R29);
                check("bp4 dot (tbl)", got, ref, R29, 2e-4f, 3e-3f);
                // 2. Progressive H3 3-bit (skips Plane L1)
                for (int r = 0; r < R29; r++) {
                    double s = 0; for (int i = 0; i < COLS; i++) s += w_bp4_h3[r][i] * (double)xq8[i];
                    ref[r] = (float)s;
                }
                k_bp4_h3_dot_32x1(bp4, hi, xsc, NB, got, R29);
                check("bp4 h3  (tbl)", got, ref, R29, 2e-4f, 3e-3f);
                // 3. Progressive H2 2-bit (skips Planes M1 + L1)
                for (int r = 0; r < R29; r++) {
                    double s = 0; for (int i = 0; i < COLS; i++) s += w_bp4_h2[r][i] * (double)xq8[i];
                    ref[r] = (float)s;
                }
                k_bp4_h2_dot_32x1(bp4, hi, xsc, NB, got, R29);
                check("bp4 h2  (tbl)", got, ref, R29, 2e-4f, 3e-3f);
                // 4. Batched 8-token smmla mm_32x8 (exact 8-bit xq8 parity with bp4_dot & b4_mm!)
                for (int t = 0; t < T8; t++) for (int r = 0; r < R29; r++) {
                    double s = 0; for (int i = 0; i < COLS; i++) s += w_bp4[r][i] * (double)xq8[t * COLS + i];
                    ref[t * R29 + r] = (float)s;
                }
                k_bp4_mm_32x8(bp4, pack8, NB, got, R29 * 4, R29);
                check("bp4 mm  32x8 ", got, ref, T8 * R29, 2e-4f, 3e-3f);
                // 5. Generated bkc.py zero-multiplication ternary TQ2_0 kernel
                static uint8_t tq2[2 * 66];
                static float tq2_f[512];
                for (int sb = 0; sb < 2; sb++) {
                    for (int j = 0; j < 64; j++) {
                        uint8_t byte = 0;
                        for (int s = 0; s < 4; s++) byte |= (uint8_t)(arc4random_uniform(3) << (2 * s));
                        tq2[sb * 66 + j] = byte;
                    }
                    __fp16 sc = (__fp16)(0.05f + fabsf(rnd(0.2f)));
                    memcpy(tq2 + sb * 66 + 64, &sc, 2);
                }
                bare_dequant_row(TYPE_TQ2_0, tq2, 512, tq2_f);
                double tq_ref = 0;
                for (int i = 0; i < 512; i++) tq_ref += (double)tq2_f[i] * (double)xq8[i];
                float tq_got = k_tq2_lut_32x1(tq2, hi, xsc, 2);
                float tq_ref_f = (float)tq_ref;
                check("tq2 lut (0-mul)", &tq_got, &tq_ref_f, 1, 2e-4f, 3e-3f);
                // 6. VQ2 (2D Gaussian 16-centroid LUT, 2.50 bpw): pack + dot_32x1 + mm_32x8
                static uint8_t vq2[NB * VQ2_BLOCK];
                static float w_vq2[R29][COLS];
                memset(vq2, 0, sizeof vq2);
                for (int r = 0; r < R29; r++) {
                    float frow[COLS];
                    for (int i = 0; i < COLS; i++) frow[i] = rnd(0.2f);
                    k_vq2_pack_row(frow, NB, r, vq2);
                }
                bare_untile(TYPE_VQ2, vq2, COLS, R29, &w_vq2[0][0]);
                for (int r = 0; r < R29; r++) {
                    double s = 0; for (int i = 0; i < COLS; i++) s += (double)w_vq2[r][i] * (double)xq8[i];
                    ref[r] = (float)s;
                }
                k_vq2_dot_32x1(vq2, hi, xsc, NB, got, R29);
                check("vq2 dot (tbl)", got, ref, R29, 2e-4f, 3e-3f);
                for (int t = 0; t < T8; t++) for (int r = 0; r < R29; r++) {
                    double s = 0; for (int i = 0; i < COLS; i++) s += (double)w_vq2[r][i] * (double)xq8[t * COLS + i];
                    ref[t * R29 + r] = (float)s;
                }
                k_vq2_mm_32x8(vq2, pack8, NB, got, R29 * 4, R29);
                check("vq2 mm  32x8 ", got, ref, T8 * R29, 2e-4f, 3e-3f);
                // 7. VQ3 (2D Gaussian 64-centroid LUT, 3.50 bpw): pack + ASM tbl4 dot_32x1 + smmla mm_32x8 + WHT-32
                static uint8_t vq3[NB * VQ3_BLOCK];
                static float w_vq3[R29][COLS];
                memset(vq3, 0, sizeof vq3);
                for (int r = 0; r < R29; r++) {
                    float frow[COLS];
                    for (int i = 0; i < COLS; i++) frow[i] = rnd(0.2f);
                    k_vq3_pack_row(frow, NB, r, vq3);
                }
                bare_untile(TYPE_VQ3, vq3, COLS, R29, &w_vq3[0][0]);
                for (int r = 0; r < R29; r++) {
                    double s = 0; for (int i = 0; i < COLS; i++) s += (double)w_vq3[r][i] * (double)xq8[i];
                    ref[r] = (float)s;
                }
                k_vq3_dot_32x1(vq3, hi, xsc, NB, got, R29);
                check("vq3 dot (tbl4)", got, ref, R29, 2e-4f, 3e-3f);
                for (int t = 0; t < T8; t++) for (int r = 0; r < R29; r++) {
                    double s = 0; for (int i = 0; i < COLS; i++) s += (double)w_vq3[r][i] * (double)xq8[t * COLS + i];
                    ref[t * R29 + r] = (float)s;
                }
                k_vq3_mm_32x8(vq3, pack8, NB, got, R29 * 4, R29);
                check("vq3 mm  32x8  ", got, ref, T8 * R29, 2e-4f, 3e-3f);
                float wh[128], wh0[128];
                for (int i = 0; i < 128; i++) wh[i] = wh0[i] = rnd(2.0f);
                k_wht32(wh, 128); k_wht32(wh, 128); // orthonormal involution: H * H = I
                check("wht32 involut.", wh, wh0, 128, 1e-5f, 1e-5f);

                // 8. Pure NEON qwen35_gates (zero libm, odd head count = 19, wide range [-30, 30])
                {
                    enum { NH = 19 };
                    float ab[2 * NH], dt[NH], ssm_a[NH], gb_got[2 * NH], gb_ref[2 * NH];
                    for (int h = 0; h < NH; h++) {
                        ab[h] = rnd(25.0f);
                        ab[NH + h] = rnd(25.0f);
                        dt[h] = rnd(5.0f);
                        ssm_a[h] = -0.05f - fabsf(rnd(2.0f));
                        double z = (double)ab[h] + (double)dt[h];
                        double sp = z > 0.0 ? z + log1p(exp(-z)) : log1p(exp(z));
                        gb_ref[h] = (float)exp((double)ssm_a[h] * sp);
                        gb_ref[NH + h] = (float)(1.0 / (1.0 + exp(-(double)ab[NH + h])));
                    }
                    qwen35_gates(ab, gb_got, NH, dt, ssm_a);
                    check("qwen35_gates ", gb_got, gb_ref, 2 * NH, 3e-6f, 3e-6f);
                }

                // 9. Native FEAT_BF16 k_bf16_dot4 (exact BF16 rounding parity + FP32 bound)
                {
                    uint16_t wb[4 * COLS];
                    float ref_bf[4], ref_f32[4], got_bf[4];
                    for (int r = 0; r < 4; r++) {
                        double s_bf = 0, s_f32 = 0;
                        for (int i = 0; i < COLS; i++) {
                            float vf = rnd(2.0f);
                            uint32_t u; memcpy(&u, &vf, 4);
                            wb[r * COLS + i] = (uint16_t)(u >> 16);
                            u &= 0xffff0000u; memcpy(&vf, &u, 4);
                            uint32_t ux; memcpy(&ux, &xf[i], 4);
                            uint32_t rne = (ux + 0x7fffu + ((ux >> 16) & 1u)) & 0xffff0000u;
                            float xb; memcpy(&xb, &rne, 4);
                            s_bf += (double)vf * (double)xb;
                            s_f32 += (double)vf * (double)xf[i];
                        }
                        ref_bf[r] = (float)s_bf;
                        ref_f32[r] = (float)s_f32;
                    }
                    k_bf16_dot4(wb, COLS * 2, xf, COLS, got_bf, 1.0f);
                    check("bf16 dot4 bf ", got_bf, ref_bf, 4, 1e-5f, 1e-4f);
                    check("bf16 dot4 f32", got_bf, ref_f32, 4, 2e-2f, 2.5e-1f);
                }

                // 10. k_quant_wide_sums & k_quant_q8_sums + precomputed *_pre parity
                {
                    int8_t hi_w[COLS], lo_w[COLS], hi_q[COLS];
                    float sc_w[NB], sc_q[NB], as_w[NB], as_q[NB], as_wref[NB], as_qref[NB];
                    int32_t s16_w[2 * NB], s16_q[2 * NB], s16_wref[2 * NB], s16_qref[2 * NB];
                    k_quant_wide_sums(xf, NB, hi_w, sc_w, lo_w, as_w, s16_w);
                    k_quant_q8_sums(xf, NB, hi_q, sc_q, as_q, s16_q);
                    for (int b = 0; b < NB; b++) {
                        int sw0 = 0, sw1 = 0, sq0 = 0, sq1 = 0;
                        for (int i = 0; i < 16; i++) {
                            sw0 += hi_w[b * 32 + i]; sw1 += hi_w[b * 32 + 16 + i];
                            sq0 += hi_q[b * 32 + i]; sq1 += hi_q[b * 32 + 16 + i];
                        }
                        s16_wref[2 * b + 0] = sw0; s16_wref[2 * b + 1] = sw1;
                        s16_qref[2 * b + 0] = sq0; s16_qref[2 * b + 1] = sq1;
                        as_wref[b] = (float)(sw0 + sw1) * sc_w[b];
                        as_qref[b] = (float)(sq0 + sq1) * sc_q[b];
                    }
                    check("quant_w act_s", as_w, as_wref, NB, 1e-6f, 1e-6f);
                    check("quant_q act_s", as_q, as_qref, NB, 1e-6f, 1e-6f);
                    int s16_err = 0;
                    for (int i = 0; i < 2 * NB; i++) if (s16_w[i] != s16_wref[i] || s16_q[i] != s16_qref[i]) s16_err++;
                    if (s16_err) { printf("FAIL quant sum16 mismatch: %d\n", s16_err); failures++; }
                    else printf("quant sum16      ok  (%d exact)\n", 2 * NB);
                    // Verify Q4_K_pre matches Q4_K bit-for-bit
                    float out_orig[R29], out_pre[R29];
                    k_q4_k_dot_rows_q8(q4k, (COLS / 256) * 144, hi_q, sc_q, COLS / 256, out_orig, R29);
                    k_q4_k_dot_rows_q8_pre(q4k, (COLS / 256) * 144, hi_q, sc_q, COLS / 256, out_pre, R29, as_q);
                    check("q4_k_pre eq  ", out_pre, out_orig, R29, 1e-6f, 1e-6f);
                }

                // 11. Universal AMX FP16 prefill on ALL .bare tiles (direct unpack exactness + bare_amx_qgemm on B4A, B3, B16, VQ3, odd nrows=29, n=16!)
                {
                    // B12: weights of 8 bits come back bit for bit, small ones to 1 part in 2^22 of the largest of their 32
                    static uint8_t b12[NB * B12_BLOCK];
                    static float w_b12[R29 * COLS], back[R29 * COLS];
                    for (int r = 0; r < R29; r++) for (int i = 0; i < COLS; i++) {
                        uint32_t u; float v = i % 32 ? rnd(1.0f) * ldexpf(1, -(int)arc4random_uniform(20)) * 0.01f : 0.01f;
                        memcpy(&u, &v, 4); u &= 0xffff0000u; memcpy(&w_b12[r * COLS + i], &u, 4);
                    }
                    for (int r = 0; r < R29; r++) k_b12_pack_row(w_b12 + r * COLS, NB, r, b12);
                    bare_untile(TYPE_B12, b12, COLS, R29, back);
                    int bad12 = 0;
                    for (int i = 0; i < R29 * COLS; i++) {
                        double d = fabs((double)back[i] - w_b12[i]);
                        if (fabsf(w_b12[i]) >= 0.0078125f / 8192 ? d != 0 : d > 0.0078125 / 4194304) bad12++;
                    }
                    if (bad12) { printf("b12 round trip FAILED: %d weights\n", bad12); failures++; } else printf("b12 round trip ok\n");
                    const float (*w12)[COLS] = (const float (*)[COLS])back;
                    CHECK_BEXT("b12", b12, w12, k_b12_dot_32x1(b12, hi, xsc, NB, got, lo, R29), k_b12_mm_32x8(b12, pack8, NB, got, R29*4, R29), xf);
                    #undef CHECK_BEXT
                    // Direct k_bare_unpack_f16 vs bare_untile exactness check (first 256 cols, odd nrows=29!)
                    static __fp16 u16[256 * 32];
                    static float uf_got[256 * 32], uf_ref[256 * 32], w_u[32 * COLS];
                    const struct { int64_t type; const uint8_t *tile; const char *name; } uchecks[] = {
                        {TYPE_B4A, b4k, "unpack b4a   "}, {TYPE_B16, b16, "unpack b16   "},
                        {TYPE_B3,  b3,  "unpack b3    "}, {TYPE_VQ3, vq3, "unpack vq3   "}, {TYPE_B12, b12, "unpack b12   "},
                        {TYPE_B2,  b2,  "unpack b2    "}, {TYPE_B4I, b4i, "unpack b4i   "}, {TYPE_B4M, b4m, "unpack b4m   "}, {TYPE_B5, b5, "unpack b5    "},
                        {TYPE_B6,  b6,  "unpack b6    "}, {TYPE_VQ2, vq2, "unpack vq2   "},
                    };
                    for (size_t ui = 0; ui < sizeof uchecks / sizeof *uchecks; ui++) {
                        k_bare_unpack_f16(uchecks[ui].type, uchecks[ui].tile, R29, 256, u16);
                        bare_untile(uchecks[ui].type, uchecks[ui].tile, COLS, R29, w_u);
                        for (int k = 0; k < 256; k++) for (int r = 0; r < 32; r++) {
                            uf_got[k * 32 + r] = (float)u16[k * 32 + r];
                            uf_ref[k * 32 + r] = r < R29 ? (float)(__fp16)w_u[r * COLS + k] : 0.0f;
                        }
                        check(uchecks[ui].name, uf_got, uf_ref, 256 * 32, 2e-3f, 2e-3f);
                    }
                    enum { T16 = 16 };
                    static float x16[T16 * COLS], out16[T16 * R29], ref16[T16 * R29], w_b4a[R29 * COLS];
                    for (int i = 0; i < T16 * COLS; i++) x16[i] = rnd(0.25f);
                    bare_untile(TYPE_B4A, b4a, COLS, R29, w_b4a);
                    for (int t = 0; t < T16; t++) for (int r = 0; r < R29; r++) {
                        double s = 0; for (int i = 0; i < COLS; i++) s += (double)w_b4a[r * COLS + i] * (double)x16[t * COLS + i];
                        ref16[t * R29 + r] = (float)s;
                    }
                    bare_amx_qgemm(TYPE_B4A, b4a, R29, COLS, x16, COLS, T16, out16, R29);
                    check("amx b4a tile ", out16, ref16, T16 * R29, 1e-2f, 5e-2f);
                    // B3
                    for (int t = 0; t < T16; t++) for (int r = 0; r < R29; r++) {
                        double s = 0; for (int i = 0; i < COLS; i++) s += w_b3[r][i] * (double)x16[t * COLS + i];
                        ref16[t * R29 + r] = (float)s;
                    }
                    bare_amx_qgemm(TYPE_B3, b3, R29, COLS, x16, COLS, T16, out16, R29);
                    check("amx b3  tile ", out16, ref16, T16 * R29, 1e-2f, 5e-2f);
                    // B16
                    for (int t = 0; t < T16; t++) for (int r = 0; r < R29; r++) {
                        double s = 0; for (int i = 0; i < COLS; i++) s += w_b16[r][i] * (double)x16[t * COLS + i];
                        ref16[t * R29 + r] = (float)s;
                    }
                    bare_amx_qgemm(TYPE_B16, b16, R29, COLS, x16, COLS, T16, out16, R29);
                    check("amx b16 tile ", out16, ref16, T16 * R29, 1e-2f, 5e-2f);
                    // VQ3
                    for (int t = 0; t < T16; t++) for (int r = 0; r < R29; r++) {
                        double s = 0; for (int i = 0; i < COLS; i++) s += (double)w_vq3[r][i] * (double)x16[t * COLS + i];
                        ref16[t * R29 + r] = (float)s;
                    }
                    bare_amx_qgemm(TYPE_VQ3, vq3, R29, COLS, x16, COLS, T16, out16, R29);
                    check("amx vq3 tile ", out16, ref16, T16 * R29, 1e-2f, 5e-2f);

                    // 12. .bare v3 32x128 superblock tiles (B4S, B4AS, VQ2S, VQ3S): pack + untile + dot + mm + AMX FP16!
                    static uint8_t b4s[(COLS / 128) * B4S_BLOCK], b4as[(COLS / 128) * B4AS_BLOCK];
                    static uint8_t vq2s[(COLS / 128) * VQ2S_BLOCK], vq3s[(COLS / 128) * VQ3S_BLOCK];
                    static float w_v3[R29 * COLS];
                    memset(b4s, 0, sizeof b4s); memset(b4as, 0, sizeof b4as);
                    memset(vq2s, 0, sizeof vq2s); memset(vq3s, 0, sizeof vq3s);
                    for (int r = 0; r < R29; r++) {
                        float frow[COLS];
                        for (int i = 0; i < COLS; i++) frow[i] = rnd(0.25f);
                        k_b4s_pack_row(frow, NB, r, b4s);
                        k_b4as_pack_row(frow, NB, r, b4as);
                        k_vq2s_pack_row(frow, NB, r, vq2s);
                        k_vq3s_pack_row(frow, NB, r, vq3s);
                    }
                    static uint8_t rot[T8][NB * ROTATED_BLOCK] __attribute__((aligned(16)));    // what VQ2S and VQ3S read instead, and the 8-bit activations it stands for
                    static float xrot[T8 * COLS];
                    for (int t = 0; t < T8; t++) {
                        const int8_t *code = (const int8_t *)rot[t]; float *size = (float *)(rot[t] + COLS);
                        k_quant_rotated(xf + t * COLS, NB, (int8_t *)rot[t], size);
                        for (int i = 0; i < COLS; i++) xrot[t * COLS + i] = (float)code[i] * size[i / 32];
                        k_wht32(xrot + t * COLS, COLS);
                    }
                    const int8_t *hr = (const int8_t *)rot[0]; const float *sr = (const float *)(rot[0] + COLS);
                    #define CHECK_V3(NAME, TYPE, BUF, SEEN, DOTFN, MMFN) do { \
                        bare_untile(TYPE, BUF, COLS, R29, w_v3); \
                        for (int t = 0; t < T8; t++) for (int r = 0; r < R29; r++) { \
                            double s = 0; for (int i = 0; i < COLS; i++) s += (double)w_v3[r * COLS + i] * (double)SEEN[t * COLS + i]; \
                            ref[t * R29 + r] = (float)s; \
                        } \
                        DOTFN; check(NAME " dot", got, ref, R29, 5e-3f, 5e-3f); \
                        MMFN;  check(NAME " mm ", got, ref, T8 * R29, 5e-3f, 5e-3f); \
                        for (int t = 0; t < T16; t++) for (int r = 0; r < R29; r++) { \
                            double s = 0; for (int i = 0; i < COLS; i++) s += (double)w_v3[r * COLS + i] * (double)x16[t * COLS + i]; \
                            ref16[t * R29 + r] = (float)s; \
                        } \
                        bare_amx_qgemm(TYPE, BUF, R29, COLS, x16, COLS, T16, out16, R29); \
                        check(NAME " amx", out16, ref16, T16 * R29, 1e-2f, 5e-2f); \
                    } while (0)
                    CHECK_V3("b4s ", TYPE_B4S,  b4s,  xq8,  k_b4s_dot_32x1(b4s, hi, xsc, NB, got, R29),   k_b4s_mm_32x8(b4s, pack8, NB, got, R29 * 4, R29));
                    CHECK_V3("b4as", TYPE_B4AS, b4as, xq8,  k_b4as_dot_32x1(b4as, hi, xsc, NB, got, R29), k_b4as_mm_32x8(b4as, pack8, NB, got, R29 * 4, R29));
                    CHECK_V3("vq2s", TYPE_VQ2S, vq2s, xrot, k_vq2s_dot_32x1(vq2s, hr, sr, NB, got, R29), k_vq2s_mm_32x8(vq2s, rot[0], NB, got, R29 * 4, R29));
                    CHECK_V3("vq3s", TYPE_VQ3S, vq3s, xrot, k_vq3s_dot_32x1(vq3s, hr, sr, NB, got, R29), k_vq3s_mm_32x8(vq3s, rot[0], NB, got, R29 * 4, R29));
                    #undef CHECK_V3
                }
            }
        }
    }

    return failures != 0;
}
