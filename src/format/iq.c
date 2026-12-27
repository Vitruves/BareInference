// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Parts of this file come from another project and keep their own terms: see THIRD_PARTY.md.
// The formats of 2 bits of ggml whose codes are indices into a grid of vectors (IQ2_XXS, IQ2_XS, IQ2_S): rows to floats, for every
// path that reads any format, and rows times one vector. Those of 3 bits are in iq3.h.
#include "bare.h"
#include "iq2.h"
#include <arm_neon.h>
#include <string.h>

static const uint16_t packed_iq2_xxs[256] = {IQ2_XXS_GRID}, packed_iq2_xs[512] = {IQ2_XS_GRID}, packed_iq2_s[1024] = {IQ2_S_GRID};      // iq2.h
uint64_t iq2_xxs_grid[256], iq2_xs_grid[512], iq2_s_grid[1024];         // also for kquant.S
static uint64_t sign8[256], sign7[128];                 // a bit for each of 8 values -> bytes 1 or -1; sign7: the 8th makes the count even

static void unpack(const uint16_t *s, int n, uint64_t *out) {
    static const uint8_t two[] = {8, 25, 43, 0};
    for (int i = 0; i < n; i++) for (int j = 0; j < 8; j++) out[i] |= (uint64_t)two[s[i] >> 2 * j & 3] << 8 * j;
}
__attribute__((constructor)) static void grids(void) {
    unpack(packed_iq2_xxs, 256, iq2_xxs_grid);
    unpack(packed_iq2_xs, 512, iq2_xs_grid);
    unpack(packed_iq2_s, 1024, iq2_s_grid);
    for (int i = 0; i < 256; i++) for (int j = 0; j < 8; j++) sign8[i] |= (i >> j & 1 ? 0xffull : 1ull) << (8 * j);
    for (int i = 0; i < 128; i++) sign7[i] = sign8[i | (__builtin_popcount((unsigned)i) & 1) << 7];
}

static inline float half(const uint8_t *p) { __fp16 h; memcpy(&h, p, 2); return h; }
static inline uint32_t word(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline int8x16_t pair(const uint64_t *a, const uint64_t *b) {
    return vreinterpretq_s8_u64(vcombine_u64(vld1_u64(a), vld1_u64(b)));
}
// 16 values: two places in a grid and the signs of both
static inline int8x16_t values(const uint64_t *a, const uint64_t *b, const uint64_t *sa, const uint64_t *sb) { return vmulq_s8(pair(a, b), pair(sa, sb)); }

// The next 16 values of a block, i = 0 to 15, without their scale. The layouts are at the decoders
static inline int8x16_t xxs16(const uint8_t *w, int i) {
    const uint8_t *q = w + 2 + 8 * (i / 2) + 2 * (i & 1);
    uint32_t s = word(w + 6 + 8 * (i / 2)) >> 14 * (i & 1);
    return values(iq2_xxs_grid + q[0], iq2_xxs_grid + q[1], sign7 + (s & 127), sign7 + (s >> 7 & 127));
}
static inline int8x16_t xs16(const uint8_t *w, int i) {
    uint32_t q = word(w + 2 + 4 * i);
    return values(iq2_xs_grid + (q & 511), iq2_xs_grid + (q >> 16 & 511), sign7 + (q >> 9 & 127), sign7 + (q >> 25));
}
static inline int8x16_t s16(const uint8_t *w, int i) {
    const uint8_t *q = w + 2 + 2 * i;
    uint32_t h = (uint32_t)w[66 + i / 2] >> 4 * (i & 1);
    return values(iq2_s_grid + (q[0] | (h & 3) << 8), iq2_s_grid + (q[1] | (h >> 2 & 3) << 8), sign8 + q[32], sign8 + q[33]);
}
static inline float *put16(float *y, int8x16_t c, float d) {
    int16x8_t lo = vmovl_s8(vget_low_s8(c)), hi = vmovl_high_s8(c);
    vst1q_f32(y, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), d));
    vst1q_f32(y + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(lo)), d));
    vst1q_f32(y + 8, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), d));
    vst1q_f32(y + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(hi)), d));
    return y + 16;
}

// Blocks of 256 values. {f16 d; 8 x {u8 q[4]; 4 x 7 signs, 4 bits of scale}}
void k_dequant_iq2_xxs(const uint8_t *w, size_t nb, float *y) {
    for (; nb--; w += 66) for (int i = 0; i < 16; i++)
        y = put16(y, xxs16(w, i), half(w) * (0.5f + (float)(w[9 + 8 * (i / 2)] >> 4)) * 0.25f);
}
// {f16 d; u16 q[32]: 9 bits and 7 signs; u8 scales[8]: 4 bits for 16 values}
void k_dequant_iq2_xs(const uint8_t *w, size_t nb, float *y) {
    for (; nb--; w += 74) for (int i = 0; i < 16; i++)
        y = put16(y, xs16(w, i), half(w) * (0.5f + (float)(w[66 + i / 2] >> 4 * (i & 1) & 15)) * 0.25f);
}
// {f16 d; u8 q[32]; u8 signs[32]; u8 qh[8]: 2 bits for each index; u8 scales[8]}
void k_dequant_iq2_s(const uint8_t *w, size_t nb, float *y) {
    for (; nb--; w += 82) for (int i = 0; i < 16; i++)
        y = put16(y, s16(w, i), half(w) * (0.5f + (float)(w[74 + i / 2] >> 4 * (i & 1) & 15)) * 0.25f);
}
