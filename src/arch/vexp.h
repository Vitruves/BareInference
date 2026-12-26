// exp and what is built on it, four floats at a time: the polynomial of src/cpu/exp.h with intrinsics. For kernels in C.
#pragma once
#include <arm_neon.h>
#define VF vdupq_n_f32

// exp(r) = 1 + r p(r) with x = k ln2 + r, |r| <= ln2 / 2. Returns p, leaves r in x and k in k
static inline float32x4_t v_exp_parts(float32x4_t *x, float32x4_t *k) {
    float32x4_t r = vmaxq_f32(vminq_f32(*x, VF(88.0f)), VF(-87.0f));
    *k = vrndnq_f32(vmulq_f32(r, VF(1.44269504f)));
    r = vfmsq_f32(vfmsq_f32(r, *k, VF(0.693359375f)), *k, VF(-2.12194440e-4f));
    float32x4_t p = vfmaq_f32(VF(0.00833333333f), r, VF(0.00138888889f));
    p = vfmaq_f32(VF(0.0416666667f), p, r);
    p = vfmaq_f32(VF(0.166666667f), p, r);
    p = vfmaq_f32(VF(0.5f), p, r);
    *x = r;
    return vfmaq_f32(VF(1.0f), p, r);
}
static inline float32x4_t v_exp(float32x4_t x) {
    float32x4_t k, p = v_exp_parts(&x, &k);
    p = vfmaq_f32(VF(1.0f), p, x);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtnq_s32_f32(k), 23)));
}
static inline float32x4_t v_expm1(float32x4_t x) {      // exact near 0 as well: 2^k r p(r) + (2^k - 1)
    float32x4_t k, p = v_exp_parts(&x, &k);
    float32x4_t two = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(k), vdupq_n_s32(127)), 23));
    return vfmaq_f32(vsubq_f32(two, VF(1.0f)), vmulq_f32(p, x), two);
}
static inline float32x4_t v_sigmoid(float32x4_t x) { return vdivq_f32(VF(1.0f), vaddq_f32(VF(1.0f), v_exp(vnegq_f32(x)))); }
static inline float32x4_t v_tanh(float32x4_t x) {       // 1 - 2 / (exp(2x) + 1) = m / (m + 2) with m = expm1(2x)
    float32x4_t m = v_expm1(vaddq_f32(x, x));
    return vdivq_f32(m, vaddq_f32(m, VF(2.0f)));
}
static inline float32x4_t v_softplus(float32x4_t x) {   // log(1 + exp(x)) = max(x, 0) + log1p(u), u = exp(-|x|), log1p a polynomial
    float32x4_t u = v_exp(vnegq_f32(vabsq_f32(x)));
    float32x4_t p = vfmaq_f32(VF(-3.011093798e-02f), u, VF(5.384055135e-03f));
    p = vfmaq_f32(VF(7.921069641e-02f), p, u); p = vfmaq_f32(VF(-1.374661850e-01f), p, u);
    p = vfmaq_f32(VF(1.914511472e-01f), p, u); p = vfmaq_f32(VF(-2.485294533e-01f), p, u);
    p = vfmaq_f32(VF(3.332034350e-01f), p, u); p = vfmaq_f32(VF(-4.999955259e-01f), p, u);
    p = vfmaq_f32(VF(9.999999745e-01f), p, u);
    return vfmaq_f32(vmaxq_f32(x, VF(0.0f)), p, u);
}
static inline float32x4_t v_gelu(float32x4_t x) {       // x (1 + tanh(z)) / 2 = x / (1 + exp(-2z)), z = sqrt(2 / pi) (x + 0.044715 x^3)
    float32x4_t z = vmulq_f32(vmulq_f32(VF(-1.59576912161f), x), vfmaq_f32(VF(1.0f), vmulq_f32(x, x), VF(0.044715f)));
    return vdivq_f32(x, vaddq_f32(VF(1.0f), v_exp(z)));
}
// max(x, 0) - |x| erfc(t) / 2 with t = |x| / sqrt(2) and erfc(t) = exp(-t q(t)): q fitted on 0..4, where erfc is off by 1.6e-8
static inline float32x4_t v_gelu_erf(float32x4_t x) {
    float32x4_t m = vabsq_f32(x), t = vminq_f32(vmulq_f32(m, VF(0.70710678118654752f)), VF(9.0f));
    float32x4_t q = vfmaq_f32(VF(-3.088023706e-04f), t, VF(3.144018417e-05f));
    q = vfmaq_f32(VF(1.032402291e-03f), q, t); q = vfmaq_f32(VF(5.369322930e-04f), q, t);
    q = vfmaq_f32(VF(-1.958395929e-02f), q, t); q = vfmaq_f32(VF(1.029196128e-01f), q, t);
    q = vfmaq_f32(VF(6.365977336e-01f), q, t); q = vfmaq_f32(VF(1.128380251e+00f), q, t);
    return vfmsq_f32(vmaxq_f32(x, VF(0.0f)), vmulq_f32(m, VF(0.5f)), v_exp(vnegq_f32(vmulq_f32(q, t))));
}
// x[i] = F of x[i], for any n: the last few go through a vector of their own
#define V_EACH(x, n, F) do { \
        size_t i_ = 0; \
        for (; i_ + 4 <= (n); i_ += 4) { float32x4_t v = vld1q_f32((x) + i_); vst1q_f32((x) + i_, F); } \
        if (i_ < (n)) { \
            float last_[4] = {0}; \
            for (size_t j_ = i_; j_ < (n); j_++) last_[j_ - i_] = (x)[j_]; \
            { float32x4_t v = vld1q_f32(last_); vst1q_f32(last_, F); } \
            for (size_t j_ = i_; j_ < (n); j_++) (x)[j_] = last_[j_ - i_]; \
        } \
    } while (0)
