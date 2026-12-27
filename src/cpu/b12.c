// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// .bare tiles B12: 16-bit weights in 12 bits. A BF16 number has 8 bits of precision; the rest is an exponent that neighbours nearly
// share. A tile keeps a power of two for each 32 weights (the exponent of the largest) and for every weight its sign, 4 bits of
// exponent below that one and the 7 bits of mantissa: exact for all but the few BF16 weights 16000 times smaller than the largest
// of their group, which lose their last bits as in any floating-point format (0.006 % of the weights of Qwen3.5-0.8B; FP16: 0.04 %).
//
// 32 rows x 32 columns, 1600 bytes: 32 scales (fp16), then 6 x 32 rows x 4 fp16 numbers below 2, as in B16: columns 0 to 23. Such a
// number leaves 4 bits free: 14 (always 0) and 2 to 0 (8 bits of precision, not 11). Those of columns c, c + 4 and c + 8 hold column
// 24 + c, for c = 0 to 3, and those of c + 12, c + 16 and c + 20 column 28 + c. So 3 weights in 4 take one instruction to decode.
#include "bare.h"
#include "gguf.h"
#include <arm_neon.h>
#include <math.h>
#include <string.h>

enum { USED = 0xbff8 };                 // sign, the last 4 bits of the exponent, the first 7 of the mantissa

// The column whose bits 5 to 3 and 15, 8 to 6 and 13, 11 to 9 and 12 are in the free bits 2 to 0 and 14 of a, b, c
static inline uint32_t gather(uint32_t a, uint32_t b, uint32_t c) {
    return (a & 7) << 3 | (b & 7) << 6 | (c & 7) << 9 | (a & 0x4000) << 1 | (b & 0x4000) >> 1 | (c & 0x4000) >> 2;
}
static inline __attribute__((always_inline)) float16x8_t used(uint16x8_t a) { return vreinterpretq_f16_u16(vandq_u16(a, vdupq_n_u16(USED))); }
static inline __attribute__((always_inline)) float16x8_t gathered(uint16x8_t a, uint16x8_t b, uint16x8_t c) {
    uint16x8_t low = vsliq_n_u16(vsliq_n_u16(vshlq_n_u16(a, 3), b, 6), c, 9);
    uint16x8_t top = vsriq_n_u16(vshlq_n_u16(a, 1), c, 2);           // bits 15 and 12
    return used(vbslq_u16(vdupq_n_u16(0x2000), vshrq_n_u16(b, 1), vbslq_u16(vdupq_n_u16(0x0fff), low, top)));
}
// Rows r and r + 1 of a block, all 32 columns: columns 4 g to 4 g + 3 of both in w[g]
static inline __attribute__((always_inline)) void two_rows(const uint8_t *block, size_t r, float16x8_t w[8]) {
    uint16x8_t u[6];
#pragma clang loop unroll(full)
    for (size_t g = 0; g < 6; g++) { u[g] = vld1q_u16((const uint16_t *)(const void *)(block + 64 + g * 256 + r * 8)); w[g] = used(u[g]); }
    w[6] = gathered(u[0], u[1], u[2]);
    w[7] = gathered(u[3], u[4], u[5]);
}

void k_b12_pack_row(const float *frow, int64_t nb, int r, uint8_t *tile) {
    for (int64_t b = 0; b < nb; b++) {
        const float *x = frow + b * 32;
        uint8_t *t = tile + b * B12_BLOCK;
        uint32_t u[32], top = 0;
        for (int i = 0; i < 32; i++) {                      // to 8 bits of precision, to even: BF16 stays as it is
            uint32_t v;
            memcpy(&v, x + i, 4);
            v = (v + 0x7fff + (v >> 16 & 1)) >> 16;
            u[i] = v;
            if ((v & 0x7fff) > top) top = v & 0x7fff;
        }
        int e = (int)(top >> 7);                            // of the largest, + 127
        if (e < 127 - 24) e = 127 - 24;                     // the smallest scale fp16 has
        if (e > 127 + 15) e = 127 + 15;
        __fp16 scale = (__fp16)ldexpf(1, e - 127);
        memcpy(t + 2 * r, &scale, 2);
        uint16_t *to = (uint16_t *)(void *)(t + 64);
        #define AT(g, k) to[(g) * 128 + r * 4 + (k)]
        for (int i = 0; i < 32; i++) {
            int below = e - (int)(u[i] >> 7 & 255);
            uint32_t m = u[i] & 127, code;
            if (below < 0) code = 0x7ff;
            else if (below < 15) code = (uint32_t)(15 - below) << 7 | m;
            else {                                          // subnormal, to the nearest, to even
                int cut = below - 14;
                m |= 128;
                code = cut > 9 ? 0 : (m + (1u << (cut - 1)) - 1 + (m >> cut & 1)) >> cut;
            }
            code = code << 3 | (u[i] >> 15) << 15;
            if (i < 24) AT(i / 4, i % 4) = (uint16_t)code;
            else for (int j = 0; j < 3; j++) AT((i - 24) / 4 * 3 + j, i % 4) |= (uint16_t)((code >> (3 + 3 * j) & 7) | (code >> (j ? 14 - j : 15) & 1) << 14);
        }
        #undef AT
    }
}

void k_b12_unpack_row(const uint8_t *tile, int64_t nb, int r, float *out) {
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *t = tile + b * B12_BLOCK;
        const uint16_t *from = (const uint16_t *)(const void *)(t + 64) + r * 4;
        __fp16 scale;
        memcpy(&scale, t + 2 * r, 2);
        for (int i = 0; i < 32; i++) {
            const uint16_t *a = from + (i - 24) / 4 * 384 + i % 4;
            uint16_t bits = (uint16_t)(i < 24 ? from[i / 4 * 128 + i % 4] & USED : gather(a[0], a[128], a[256]));
            __fp16 v;
            memcpy(&v, &bits, 2);
            out[b * 32 + i] = (float)v * (float)scale;
        }
    }
}

// One token. x = (128 hi + lo) / 128 * scales, as for B8 and B16. The sums are exact to 32 bits: fmlal
void k_b12_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo, size_t nrows) {
    float32x4_t sum[8];
    for (int i = 0; i < 8; i++) sum[i] = vdupq_n_f32(0);
    for (size_t b = 0; b < nb; b++, w += B12_BLOCK, hi += 32, lo += 32) {
        float16x8_t x[8];                                   // 4 columns, twice
        for (int i = 0; i < 4; i++) {
            float16x8_t v = vcvtq_n_f16_s16(vaddw_s8(vshlq_n_s16(vmovl_s8(vld1_s8(hi + 8 * i)), 7), vld1_s8(lo + 8 * i)), 7);
            x[2 * i] = vreinterpretq_f16_u64(vdupq_laneq_u64(vreinterpretq_u64_f16(v), 0));
            x[2 * i + 1] = vreinterpretq_f16_u64(vdupq_laneq_u64(vreinterpretq_u64_f16(v), 1));
        }
        for (size_t r = 0; r < 32; r += 8) {
            float32x4_t s[8];                               // a row each
#pragma clang loop unroll(full)
            for (size_t p = 0; p < 4; p++) {
                float16x8_t v[8];
                two_rows(w, r + 2 * p, v);
                float32x4_t s0 = vfmlalq_low_f16(vdupq_n_f32(0), v[0], x[0]), s1 = vfmlalq_high_f16(vdupq_n_f32(0), v[0], x[0]);
                float32x4_t t0 = vfmlalq_low_f16(vdupq_n_f32(0), v[1], x[1]), t1 = vfmlalq_high_f16(vdupq_n_f32(0), v[1], x[1]);
                for (int g = 2; g < 8; g += 2) {
                    s0 = vfmlalq_low_f16(s0, v[g], x[g]); s1 = vfmlalq_high_f16(s1, v[g], x[g]);
                    t0 = vfmlalq_low_f16(t0, v[g + 1], x[g + 1]); t1 = vfmlalq_high_f16(t1, v[g + 1], x[g + 1]);
                }
                s[2 * p] = vaddq_f32(s0, t0); s[2 * p + 1] = vaddq_f32(s1, t1);
            }
            float16x8_t scale = vld1q_f16((const __fp16 *)(const void *)w + r);
            float32x4_t r0 = vpaddq_f32(vpaddq_f32(s[0], s[1]), vpaddq_f32(s[2], s[3])), r1 = vpaddq_f32(vpaddq_f32(s[4], s[5]), vpaddq_f32(s[6], s[7]));
            sum[r / 4] = vfmaq_f32(sum[r / 4], r0, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(scale)), scales[b]));
            sum[r / 4 + 1] = vfmaq_f32(sum[r / 4 + 1], r1, vmulq_n_f32(vcvt_high_f32_f16(scale), scales[b]));
        }
    }
    float all[32];
    for (int i = 0; i < 8; i++) vst1q_f32(all + 4 * i, sum[i]);
    memcpy(out, all, nrows * 4);
}

// Up to 8 tokens: each block as a B16 one without its scales, which multiply the sums
void k_b12_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride, size_t nrows) {
    __fp16 tile[1024] __attribute__((aligned(64)));
    float sum[8][32] = {{0}}, part[8][32];
    for (size_t b = 0; b < nb; b++, w += B12_BLOCK, pack += PACK_BLOCK) {
        for (size_t r = 0; r < 32; r += 2) {
            float16x8_t v[8];
            two_rows(w, r, v);
            for (size_t g = 0; g < 8; g++) vst1q_f16(tile + g * 128 + r * 4, v[g]);
        }
        k_b16_mm_32x8((const uint8_t *)tile, pack, 1, part[0], 128, 32);
        for (int r = 0; r < 32; r += 4) {
            float32x4_t scale = vcvt_f32_f16(vld1_f16((const __fp16 *)(const void *)w + r));
            for (int t = 0; t < 8; t++) vst1q_f32(sum[t] + r, vfmaq_f32(vld1q_f32(sum[t] + r), vld1q_f32(part[t] + r), scale));
        }
    }
    for (int t = 0; t < 8; t++) memcpy((uint8_t *)out + (size_t)t * stride, sum[t], nrows * 4);
}

// For the matrix unit: fp16 numbers, for each column those of 32 rows; rows that are not there are 0
void k_b12_unpack_f16(const uint8_t *tile, size_t rem_rows, size_t kc, __fp16 *dst) {
    for (size_t b = 0; b < kc / 32; b++, tile += B12_BLOCK, dst += 1024) {
        __fp16 scales[32];
        memcpy(scales, tile, 64);
        for (size_t r = rem_rows; r < 32; r++) scales[r] = 0;
        for (size_t r = 0; r < 32; r += 8) {
            float16x8_t v[4][8], scale = vld1q_f16(scales + r);
            for (size_t p = 0; p < 4; p++) two_rows(tile, r + 2 * p, v[p]);
            for (size_t g = 0; g < 8; g++) {                // 8 rows x 4 columns, turned
                float16x8_t a = (vuzp1q_f16(v[0][g], v[1][g])), c = (vuzp1q_f16(v[2][g], v[3][g]));
                float16x8_t d = (vuzp2q_f16(v[0][g], v[1][g])), f = (vuzp2q_f16(v[2][g], v[3][g]));
                __fp16 *o = dst + g * 128 + r;              // a: columns 0 2 of row 0, 0 2 of row 1 ...
                vst1q_f16(o, vmulq_f16(vuzp1q_f16((a), (c)), scale));
                vst1q_f16(o + 32, vmulq_f16(vuzp1q_f16((d), (f)), scale));
                vst1q_f16(o + 64, vmulq_f16(vuzp2q_f16((a), (c)), scale));
                vst1q_f16(o + 96, vmulq_f16(vuzp2q_f16((d), (f)), scale));
            }
        }
    }
}
