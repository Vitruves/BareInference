// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// exp and what is built on it, four floats at a time: EXPT of src/cpu/exp.h with intrinsics. For kernels in C.
#pragma once
#include <arm_neon.h>
#define VF vdupq_n_f32

// exp(x) = k + k p with k = 2^n. n comes out of the low bits of a sum with a large number, which holds the bias of the exponent as
// well. x - n ln2 in one step: n is exact, and so is the difference but for ln2 itself. The sum has to stay as it is written.
static inline float32x4_t v_exp_parts(float32x4_t x, float32x4_t *k) {
    #pragma clang fp reassociate(off)
    float32x4_t r = vmaxq_f32(vminq_f32(x, VF(88.0f)), VF(-87.0f)), large = VF(12583039.0f), n = vfmaq_f32(large, r, VF(1.44269502f));
    *k = vreinterpretq_f32_s32(vshlq_n_s32(vreinterpretq_s32_f32(n), 23));
    return vfmsq_f32(r, vsubq_f32(n, large), VF(0.693147182f));
}
static inline float32x4_t v_exp(float32x4_t x) {
    float32x4_t k, r = v_exp_parts(x, &k), p = vfmaq_f32(VF(0.0418981612f), r, VF(0.00829027221f));
    p = vfmaq_f32(VF(0.166676387f), p, r); p = vfmaq_f32(VF(0.499991477f), p, r); p = vfmaq_f32(VF(0.999999702f), p, r);
    return vfmaq_f32(k, k, vmulq_f32(p, r));
}
static inline float32x4_t v_expm1(float32x4_t x) {      // exact near 0 as well
    float32x4_t k, r = v_exp_parts(x, &k), p = vfmaq_f32(VF(0.00836654752f), r, VF(0.00138825167f));
    p = vfmaq_f32(VF(0.0416672006f), p, r); p = vfmaq_f32(VF(0.166665435f), p, r); p = vfmaq_f32(VF(0.49999997f), p, r);
    p = vfmaq_f32(VF(1.0f), p, r);
    return vfmaq_f32(vsubq_f32(k, VF(1.0f)), k, vmulq_f32(p, r));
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
