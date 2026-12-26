// Small kernels that several architectures share.
#include "arch.h"
#include "vexp.h"
#include <math.h>

float k_dotf(const float *a, const float *b, size_t n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
void k_axpy(float *y, const float *x, size_t n, float s) { for (size_t i = 0; i < n; i++) y[i] += s * x[i]; }
void k_mulv(float *x, const float *y, size_t n) { for (size_t i = 0; i < n; i++) x[i] *= y[i]; }

// (x - mean) / sqrt(variance + eps) * w + b. One pass for sum and squares, around a first guess of the mean, which keeps the
// difference of the two exact enough in 32 bits; one for the result.
void k_layernorm(float *dst, const float *src, const float *w, const float *b, size_t n, float eps) {
    float32x4_t a[8], q[8];
    for (int j = 0; j < 8; j++) a[j] = q[j] = VF(0);
    float guess = 0;
    for (size_t j = 0; j < n && j < 16; j++) guess += src[j] * 0.0625f;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) for (int j = 0; j < 8; j++) {
        float32x4_t x = vsubq_f32(vld1q_f32(src + i + 4 * j), VF(guess));
        a[j] = vaddq_f32(a[j], x); q[j] = vfmaq_f32(q[j], x, x);
    }
    double sum = 0, sq = 0;
    for (int j = 0; j < 8; j++) { sum += (double)vaddvq_f32(a[j]); sq += (double)vaddvq_f32(q[j]); }
    for (; i < n; i++) { double x = (double)(src[i] - guess); sum += x; sq += x * x; }
    sum /= (double)n;
    float mean = (float)((double)guess + sum), s = 1.0f / sqrtf((float)(sq / (double)n - sum * sum) + eps);
    if (w && b) for (i = 0; i < n; i++) dst[i] = (src[i] - mean) * s * w[i] + b[i];
    else if (w) for (i = 0; i < n; i++) dst[i] = (src[i] - mean) * s * w[i];
    else for (i = 0; i < n; i++) dst[i] = (src[i] - mean) * s;
    if (b && !w) k_axpy(dst, b, n, 1.0f);
}

void a_act(int32_t act, float *x, size_t n) {
    switch (act) {
    case A_SILU: V_EACH(x, n, vmulq_f32(v, v_sigmoid(v))); break;
    case A_GELU: V_EACH(x, n, v_gelu(v)); break;
    case A_GELU_ERF: V_EACH(x, n, v_gelu_erf(v)); break;
    case A_RELU: V_EACH(x, n, vmaxq_f32(v, VF(0))); break;
    case A_RELU2: V_EACH(x, n, vmulq_f32(vmaxq_f32(v, VF(0)), vmaxq_f32(v, VF(0)))); break;
    case A_SIGMOID: V_EACH(x, n, v_sigmoid(v)); break;
    case A_TANH: V_EACH(x, n, v_tanh(v)); break;
    case A_SOFTPLUS: V_EACH(x, n, v_softplus(v)); break;
    }
}


// ---------------------------------------------------------------- attention for any size of heads

typedef float32x4_t v4; typedef float16x8_t h8;
static inline v4 dots4(const __fp16 *q, const __fp16 *k, int64_t h) {      // q . 4 keys in a row, in 16 chains of sums
    v4 a[4], b[4], c[4], d[4];
    for (int j = 0; j < 4; j++) a[j] = b[j] = c[j] = d[j] = VF(0);
    int64_t i = 0;
    for (; i + 16 <= h; i += 16) {
        h8 x = vld1q_f16(q + i), y = vld1q_f16(q + i + 8);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
            h8 u = vld1q_f16(k + j * h + i), w = vld1q_f16(k + j * h + i + 8);
            a[j] = vfmlalq_low_f16(a[j], x, u); b[j] = vfmlalq_high_f16(b[j], x, u);
            c[j] = vfmlalq_low_f16(c[j], y, w); d[j] = vfmlalq_high_f16(d[j], y, w);
        }
    }
    for (; i + 8 <= h; i += 8) for (int j = 0; j < 4; j++) {
        h8 x = vld1q_f16(q + i), u = vld1q_f16(k + j * h + i);
        a[j] = vfmlalq_low_f16(a[j], x, u); b[j] = vfmlalq_high_f16(b[j], x, u);
    }
    for (int j = 0; j < 4; j++) a[j] = vaddq_f32(vaddq_f32(a[j], b[j]), vaddq_f32(c[j], d[j]));
    float s[4];
    vst1q_f32(s, vpaddq_f32(vpaddq_f32(a[0], a[1]), vpaddq_f32(a[2], a[3])));
    for (; i < h; i++) for (int j = 0; j < 4; j++) s[j] += (float)q[i] * (float)k[j * h + i];
    return vld1q_f32(s);
}
static inline float dot1(const __fp16 *q, const __fp16 *k, int64_t h) {
    v4 a = VF(0), b = a;
    int64_t i = 0;
    for (; i + 8 <= h; i += 8) {
        h8 x = vld1q_f16(q + i), y = vld1q_f16(k + i);
        a = vfmlalq_low_f16(a, x, y); b = vfmlalq_high_f16(b, x, y);
    }
    float s = vaddvq_f32(vaddq_f32(a, b));
    for (; i < h; i++) s += (float)q[i] * (float)k[i];
    return s;
}

// o = o * keep + the sum of w[t] * v[t]: 8 W columns through all the rows, then the next ones
#define MIX(W) \
    for (; i + 8 * (W) <= h; i += 8 * (W)) { \
        v4 l[W], u[W]; \
        const __fp16 *p = v + i; \
        for (int j = 0; j < (W); j++) { \
            l[j] = vmulq_n_f32(vld1q_f32(o + i + 8 * j), keep); \
            u[j] = vmulq_n_f32(vld1q_f32(o + i + 8 * j + 4), keep); \
        } \
        for (int64_t t = 0; t < n; t++, p += h) { \
            float16x4_t a = vld1_dup_f16(w + t); \
            _Pragma("clang loop unroll(full)") \
            for (int j = 0; j < (W); j++) { \
                h8 x = vld1q_f16(p + 8 * j); \
                l[j] = vfmlalq_lane_low_f16(l[j], x, a, 0); u[j] = vfmlalq_lane_high_f16(u[j], x, a, 0); \
            } \
        } \
        for (int j = 0; j < (W); j++) { vst1q_f32(o + i + 8 * j, l[j]); vst1q_f32(o + i + 8 * j + 4, u[j]); } \
    }
static void mix(float *o, const __fp16 *v, const __fp16 *w, int64_t n, int64_t h, float keep) {
    int64_t i = 0;
    MIX(8) MIX(4) MIX(1)
    for (; i < h; i++) { o[i] *= keep; for (int64_t t = 0; t < n; t++) o[i] += (float)w[t] * (float)v[t * h + i]; }
}

// The heads of queries q[share][hk] that read the same keys and values, positions first to first + len - 1 of a ring, in tiles
// of 32 with a running softmax: top is the highest score so far, sum that of exp(score - top). A sink is a score whose value is
// zero: the softmax starts from it instead of from nothing. k_flash_attn_gqa does the same in assembly, for equal heads in
// multiples of 32 without sinks: 10 % slower than this for one head of queries, 15 % faster for four.
// The runs are for sparse attention: a tile is filled from as many of them as it takes.
void k_attend_runs(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out, int64_t share, int64_t hk, int64_t hv,
                   const arun *run, int64_t runs, float scale, float cap, const float *sink, const float *near, int64_t ns, int64_t extent) {
    float top[share], sum[share], x[32], add[32];
    int64_t before = -extent;                           // slots until those with something to add: 0 or less from there on
    for (int64_t r = 0; r < runs; r++) before += run[r].n;
    __fp16 w[32];
    arun part[32];
    for (int64_t s = 0; s < share; s++) { top[s] = sink ? sink[s] : -INFINITY; sum[s] = sink ? 1.0f : 0.0f; }
    memset(out, 0, (size_t)(share * hv) * 4);
    for (int64_t r = 0, used = 0; r < runs;) {
        int64_t n = 0, parts = 0;
        while (n < 32 && r < runs) {
            int64_t m = run[r].n - used < 32 - n ? run[r].n - used : 32 - n;
            if (m) part[parts++] = (arun){run[r].at + (int32_t)used, (int32_t)m};
            n += m; used += m;
            if (used == run[r].n) { r++; used = 0; }
        }
        for (int64_t s = 0; s < share; s++) {           // the tile stays in the first cache for all of the heads
            int64_t t = 0;
            for (int64_t i = 0; i < parts; i++) {
                const __fp16 *kt = k + part[i].at * hk;
                int64_t j = 0;
                for (; j + 4 <= part[i].n; j += 4, t += 4) vst1q_f32(x + t, dots4(q + s * hk, kt + j * hk, hk));
                for (; j < part[i].n; j++) x[t++] = dot1(q + s * hk, kt + j * hk, hk);
            }
            for (; t < 32; t++) x[t] = -INFINITY;
            int some = near && before < 32;
            if (some) for (t = 0; t < 32; t++) add[t] = t >= before && t < n ? near[s * ns + t - before] : 0;
            v4 m = VF(-INFINITY), all = VF(0);
            for (t = 0; t < 32; t += 4) {
                v4 y = vmulq_n_f32(vld1q_f32(x + t), scale);
                if (cap > 0) y = vbslq_f32(vceqq_f32(y, VF(-INFINITY)), y, vmulq_n_f32(v_tanh(vmulq_n_f32(y, 1.0f / cap)), cap));
                if (some) y = vaddq_f32(y, vld1q_f32(add + t));
                vst1q_f32(x + t, y);
                m = vmaxq_f32(m, y);
            }
            float high = fmaxf(top[s], vmaxvq_f32(m)), keep = 0;
            if (top[s] == high) keep = 1; else if (top[s] > -INFINITY) keep = vgetq_lane_f32(v_exp(VF(top[s] - high)), 0);
            for (t = 0; t < 32; t += 4) {
                v4 y = v_exp(vsubq_f32(vld1q_f32(x + t), VF(high)));
                all = vaddq_f32(all, y);
                vst1_f16(w + t, vcvt_f16_f32(y));
            }
            top[s] = high; sum[s] = sum[s] * keep + vaddvq_f32(all);
            t = 0;
            for (int64_t i = 0; i < parts; t += part[i++].n, keep = 1) mix(out + s * hv, v + part[i].at * hv, w + t, part[i].n, hv, keep);
        }
        before -= n;
    }
    for (int64_t s = 0; s < share; s++) { float r = 1.0f / sum[s]; for (int64_t i = 0; i < hv; i++) out[s * hv + i] *= r; }
}

// tanh(z) = m / (m + 2) with m = expm1(2z), sigmoid(x) = e / (1 + e) with e = exp(x), which is (m + 1)^2 for beta = 4, the value of
// all models so far: one division for all three. Beyond the limits the functions are 1, and no product overflows within them.
static inline __attribute__((always_inline)) void situ(float *u, const float *g, size_t n, float beta, float linear, int four) {
    for (size_t i = 0; i < n; i += 4) {                 // rows end at a multiple of 4
        v4 x = vmaxq_f32(vminq_f32(vld1q_f32(g + i), VF(40)), VF(-80)), y = vld1q_f32(u + i);
        v4 m = v_expm1(four ? vmulq_n_f32(x, 0.5f) : vmaxq_f32(vminq_f32(vmulq_n_f32(x, 2 / beta), VF(20)), VF(-20)));
        v4 e = four ? vmulq_f32(vaddq_f32(m, VF(1)), vaddq_f32(m, VF(1))) : v_exp(x);
        v4 over = vmulq_f32(vmulq_n_f32(m, beta), e), under = vmulq_f32(vaddq_f32(m, VF(2)), vaddq_f32(e, VF(1)));
        if (linear > 0) {
            y = v_expm1(vmaxq_f32(vminq_f32(vmulq_n_f32(y, 2 / linear), VF(20)), VF(-20)));
            under = vmulq_f32(under, vaddq_f32(y, VF(2)));
            y = vmulq_n_f32(y, linear);
        }
        vst1q_f32(u + i, vdivq_f32(vmulq_f32(over, y), under));
    }
}
void k_situ(float *u, const float *g, size_t n, float beta, float linear) {
    if (beta == 4.0f) situ(u, g, n, beta, linear, 1); else situ(u, g, n, beta, linear, 0);
}

// The product of a small matrix by one thread, inside a job: as part of a longer job it costs no barrier.
void k_rows(const mat *w, const float *x, float *y, float *tmp) {
    size_t c = (size_t)w->cols, rb = (size_t)w->rb, nb = c / 32, k = c / 256;
    int64_t j = 0, fast = w->rows & ~(int64_t)3;
    const uint8_t *p = w->w;
    float *scales = tmp + c;
    int8_t *hi = (int8_t *)tmp, *lo = hi + 2 * c;
    if (w->type == TYPE_Q8_0) {
        k_quant_wide(x, nb, hi, scales, lo);
        for (; j < fast; j += 4) k_dot_4x1(p + (size_t)j * rb, rb, hi, scales, nb, y + j, lo);
    } else if (w->type == TYPE_Q4_0 || w->type == TYPE_Q4_1 || (!(c & 255) && (w->type == TYPE_Q4_K || w->type == TYPE_Q5_K || w->type == TYPE_Q6_K))) {
        k_quant_row(x, nb, hi, scales);
        if (w->type == TYPE_Q4_0) for (; j < fast; j += 4) k_q4_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, nb, y + j);
        else if (w->type == TYPE_Q4_1) for (; j < fast; j += 4) k_q4_1_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, nb, y + j);
        else if (w->type == TYPE_Q4_K) for (; j < fast; j += 4) k_q4_k_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, k, y + j);
        else if (w->type == TYPE_Q5_K) for (; j < fast; j += 4) k_q5_k_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, k, y + j);
        else for (; j < fast; j += 4) k_q6_k_dot_4x1_q8(p + (size_t)j * rb, rb, hi, scales, k, y + j);
    }
    for (; j < w->rows; j++) {
        if (w->type == TYPE_F32) { y[j] = k_dotf((const float *)(const void *)(p + (size_t)j * rb), x, c); continue; }
        bare_dequant_row(w->type, p + (size_t)j * rb, (int64_t)c, tmp);
        y[j] = k_dotf(tmp, x, c);
    }
}
void k_attend(const __fp16 *q, const __fp16 *k, const __fp16 *v, float *out, int64_t share, int64_t hk, int64_t hv, int64_t len,
              int64_t first, int64_t ring, float scale, float cap, const float *sink) {
    int64_t n = len < ring - first ? len : ring - first;
    k_attend_runs(q, k, v, out, share, hk, hv, (arun[2]){{(int32_t)first, (int32_t)n}, {0, (int32_t)(len - n)}}, 2, scale, cap, sink, NULL, 0, 0);
}
