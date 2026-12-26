// Delta nets with more to them than the one of gdn.c: kda.h
#include "kda.h"
#include <arm_neon.h>

// The rows of S do not depend on each other: a few of them go through all tokens before the next ones. For a token one pass
// takes the products with all k and with q before any update; what the updates change in them follows from the products of the
// k. R rows and steps + 1 products make 16 sums: enough for the latency of the additions.
static inline __attribute__((always_inline)) void delta_rows(float *S, const dnet *d, int64_t n, const float (*kk)[4], int64_t r, int R, int steps) {
    int64_t cols = d->cols;
    float *s = S + r * cols;
    for (int64_t t = 0; t < n; t++, kk += 4) {
        const float *q = d->q + t * d->s, *k[3] = {d->k + t * d->s, d->k + t * d->s + d->ks, d->k + t * d->s + 2 * d->ks}, *decay = d->decay + t * d->ds;
        float32x4_t a[8][4], u[2][3];
        for (int i = 0; i < R; i++) for (int j = 0; j <= steps; j++) a[i][j] = vdupq_n_f32(0);
        for (int64_t c = 0; c < cols; c += 4) {
            float32x4_t g = vld1q_f32(decay + c), p[4];
            for (int j = 0; j < steps; j++) p[j] = vmulq_f32(vld1q_f32(k[j] + c), g);
            p[steps] = vmulq_f32(vld1q_f32(q + c), g);
            for (int i = 0; i < R; i++) {
                float32x4_t x = vld1q_f32(s + i * cols + c);
                for (int j = 0; j <= steps; j++) a[i][j] = vfmaq_f32(a[i][j], x, p[j]);
            }
        }
        for (int h = 0; h < R / 4; h++) {
            float32x4_t sums[4], *b = u[h];
            for (int j = 0; j <= steps; j++) sums[j] = vpaddq_f32(vpaddq_f32(a[4 * h][j], a[4 * h + 1][j]), vpaddq_f32(a[4 * h + 2][j], a[4 * h + 3][j]));
            for (int j = 0; j < steps; j++) {
                for (int i = 0; i < j; i++) sums[j] = vfmaq_n_f32(sums[j], b[i], kk[i][j]);
                b[j] = vmulq_n_f32(vsubq_f32(vld1q_f32(d->v + t * d->s + j * d->vs + r + 4 * h), sums[j]), d->beta[t * d->bt + j * d->bs]);
            }
            for (int i = 0; i < steps; i++) sums[steps] = vfmaq_n_f32(sums[steps], b[i], kk[i][3]);
            vst1q_f32(d->out + t * d->os + r + 4 * h, vmulq_n_f32(sums[steps], d->scale));
        }
        for (int64_t c = 0; c < cols; c += 4) {
            float32x4_t g = vld1q_f32(decay + c), p[3];
            for (int j = 0; j < steps; j++) p[j] = vld1q_f32(k[j] + c);
            for (int h = 0; h < R / 4; h++) {
                float *z = s + 4 * h * cols + c;
                float32x4_t x0 = vmulq_f32(vld1q_f32(z), g), x1 = vmulq_f32(vld1q_f32(z + cols), g);
                float32x4_t x2 = vmulq_f32(vld1q_f32(z + 2 * cols), g), x3 = vmulq_f32(vld1q_f32(z + 3 * cols), g);
                for (int j = 0; j < steps; j++) {
                    x0 = vfmaq_laneq_f32(x0, p[j], u[h][j], 0); x1 = vfmaq_laneq_f32(x1, p[j], u[h][j], 1);
                    x2 = vfmaq_laneq_f32(x2, p[j], u[h][j], 2); x3 = vfmaq_laneq_f32(x3, p[j], u[h][j], 3);
                }
                vst1q_f32(z, x0); vst1q_f32(z + cols, x1); vst1q_f32(z + 2 * cols, x2); vst1q_f32(z + 3 * cols, x3);
            }
        }
    }
}
void k_delta_net(float *s, const dnet *d, int64_t n) {
    float kk[MAX_BATCH * 4][4];             // of a token: [i][j] k_i . k_j, [i][3] k_i . q
    for (int64_t t = 0; t < n; t++) for (int64_t i = 0; i < d->steps; i++) {
        const float *k = d->k + t * d->s;
        for (int64_t j = i + 1; j < d->steps; j++) kk[4 * t + i][j] = k_dotf(k + i * d->ks, k + j * d->ks, (size_t)d->cols);
        kk[4 * t + i][3] = k_dotf(k + i * d->ks, d->q + t * d->s, (size_t)d->cols);
    }
    int64_t r = 0;
    if (d->steps == 3) for (; r < d->rows; r += 4) delta_rows(s, d, n, kk, r, 4, 3);
    else {
        for (; r + 8 <= d->rows; r += 8) delta_rows(s, d, n, kk, r, 8, 1);
        if (r < d->rows) delta_rows(s, d, n, kk, r, 4, 1);
    }
}
