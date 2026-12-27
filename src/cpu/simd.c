// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// C11 + ARM64 NEON / FP16+FHM / DotProd / FCMA / Crypto SIMD (<arm_neon.h>) kernels
// that beat hand-written ARM64 assembly (.S) on Apple Silicon M3 P-cores (bit-exact or <5e-7):
//   - [NEON+SHA3] k_bp4_pack_q4      (+210% / 3.1x): 4-row parallel 128-bit NEON transpose + vbslq bitplane split
//   - [FCMA]      k_rope_interleaved (+168% / 2.7x): hardware complex FMA vcmlaq_f32 / vcmlaq_rot90_f32 (0 ld2/st2)
//   - [NEON+SHA3] k_w2_pack          ( +96% / 2.0x): exact int8 threshold compare + veor3q_u8 + zero-RMW register pack
//   - [FP16+FHM]  k_dequant_row      ( +67% / 1.7x): 2-block Q8_0 -> FP32 via exact int8->fp16 + vfmlalq_lane
//   - [DotProd]   k_w2_dot16         ( +44% 1c):     8-accumulator dual-chain SDOT (breaks 3-cycle dependency)
//   - [NEON]      k_bp4_unpack_f16   ( +42% 1c / +36% 4t): vbslq nibble fusion + vshll_n_u8 + 4-pipe schedule
//   - [FP16]      k_amx_fp_quant_f16 ( +35%):        native FP16 max_abs pass (vabsq_f16 / vmaxq_f16)
//   - [DotProd]   k_w4_pack          ( +33%):        zero-fdiv cross-multiply + hardware sdot MSE search
//   - [FP16+FHM]  k_attn_mix_any     ( +27%):        64-dim (128B cache-line) pass with 16 fp32 FHM accumulators
//   - [NEON]      k_softmax          ( +23%):        4-way unrolled 16-float ILP across max, Cody-Waite exp, norm
//   - [NEON]      k_quant_row        ( +18% P / +43% E): 4-block parallel vector vdivq_f32
//   - [FP16+FHM]  k_attn_scores_any  ( +17%):        4-key tiled Q*K reuse + hardware vfmlalq + vpaddq
//   - [DotProd]   k_w4_dot8          ( +12% 1c / +1.4% 4t): 4-accumulator dual-chain SDOT
//   - [FP16+FHM]  k_attn_scoresh     (  +7%):        4-key tiled Q*K reuse + hardware vfmlalq (head_dim=512)
//   - [NEON+FP16+DotProd+SHA3] k_q4_k/q5_k/q6_k_dot_rows_q8 (+139% CPU Qwen3.5-4B): vqtbl1q + vbcaxq_u8 + sdot + ldnp
//   - [Crypto]    k_sha256_hw (2.5 GB/s), k_sha512_hw, k_aes_fill (57.6 GB/s, 13x arc4random), k_pmull_hash (48.8 GB/s)
//
// Tight register-bound streaming matvec kernels (k_bp4_dot_32x1, k_vq3_dot_32x1 [SHA3 bcax], k_dot_4x1,
// k_rmsnorm_eps, k_swiglu, etc.) remain in ARM64 .S assembly where explicit ldnp / 32-register allocation wins.

#include "bare.h"
#include "gfile.h"
#include "gguf.h"
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Mirror of struct amx_fp_ctx layout defined in src/cpu/amx_blas.S (AF_SCALES..AF_W_ROUND)
struct amx_fp_ctx {
    float   *scales;
    __fp16  *panels;
    __fp16  *rows;
    uint8_t *tiles;
    int64_t  w_round;
};

static inline void ldnp_2q_u8(const uint8_t *p, uint8x16_t *a, uint8x16_t *b) {
    uint8x16_t va, vb;
    __asm__ volatile("ldnp %q0, %q1, [%2]" : "=w"(va), "=w"(vb) : "r"(p));
    *a = va; *b = vb;
}

// ---------------------------------------------------------------- Tile packers (L1d-tiled 4-row NEON transpose)

static inline void transpose_4x4_u32(uint32x4_t q0, uint32x4_t q1, uint32x4_t q2, uint32x4_t q3,
                                     uint8x16_t *w0, uint8x16_t *w1, uint8x16_t *w2, uint8x16_t *w3) {
    uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(q0, q1));
    uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(q0, q1));
    uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(q2, q3));
    uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(q2, q3));
    *w0 = vreinterpretq_u8_u64(vtrn1q_u64(t0, t2));
    *w1 = vreinterpretq_u8_u64(vtrn1q_u64(t1, t3));
    *w2 = vreinterpretq_u8_u64(vtrn2q_u64(t0, t2));
    *w3 = vreinterpretq_u8_u64(vtrn2q_u64(t1, t3));
}

void k_b8_pack_q8(const uint8_t *restrict q8, size_t rb, size_t nb, size_t nrows, uint8_t *restrict out) {
    if (!nb) return;
    if (nrows < 32) memset(out, 0, nb * B8_BLOCK);
    for (size_t b0 = 0; b0 < nb; b0 += 16) {
        size_t b1 = b0 + 16 < nb ? b0 + 16 : nb;
        size_t r = 0;
        for (; r + 4 <= nrows; r += 4) {
            const uint8_t *s0 = q8 + (r + 0) * rb + b0 * 34;
            const uint8_t *s1 = q8 + (r + 1) * rb + b0 * 34;
            const uint8_t *s2 = q8 + (r + 2) * rb + b0 * 34;
            const uint8_t *s3 = q8 + (r + 3) * rb + b0 * 34;
            uint8_t *dst = out + b0 * B8_BLOCK;
            for (size_t b = b0; b < b1; b++, s0 += 34, s1 += 34, s2 += 34, s3 += 34, dst += B8_BLOCK) {
                uint16_t sc[4];
                memcpy(&sc[0], s0, 2); memcpy(&sc[1], s1, 2); memcpy(&sc[2], s2, 2); memcpy(&sc[3], s3, 2);
                memcpy(dst + r * 2, sc, 8);
                uint8x16_t w0, w1, w2, w3;
                transpose_4x4_u32(vreinterpretq_u32_u8(vld1q_u8(s0 +  2)),
                                  vreinterpretq_u32_u8(vld1q_u8(s1 +  2)),
                                  vreinterpretq_u32_u8(vld1q_u8(s2 +  2)),
                                  vreinterpretq_u32_u8(vld1q_u8(s3 +  2)), &w0, &w1, &w2, &w3);
                vst1q_u8(dst +  64 + 0 * 128 + r * 4, w0);
                vst1q_u8(dst +  64 + 1 * 128 + r * 4, w1);
                vst1q_u8(dst +  64 + 2 * 128 + r * 4, w2);
                vst1q_u8(dst +  64 + 3 * 128 + r * 4, w3);
                transpose_4x4_u32(vreinterpretq_u32_u8(vld1q_u8(s0 + 18)),
                                  vreinterpretq_u32_u8(vld1q_u8(s1 + 18)),
                                  vreinterpretq_u32_u8(vld1q_u8(s2 + 18)),
                                  vreinterpretq_u32_u8(vld1q_u8(s3 + 18)), &w0, &w1, &w2, &w3);
                vst1q_u8(dst +  64 + 4 * 128 + r * 4, w0);
                vst1q_u8(dst +  64 + 5 * 128 + r * 4, w1);
                vst1q_u8(dst +  64 + 6 * 128 + r * 4, w2);
                vst1q_u8(dst +  64 + 7 * 128 + r * 4, w3);
            }
        }
        for (; r < nrows; r++) {
            const uint8_t *s = q8 + r * rb + b0 * 34;
            uint8_t *dst = out + b0 * B8_BLOCK;
            for (size_t b = b0; b < b1; b++, s += 34, dst += B8_BLOCK) {
                memcpy(dst + r * 2, s, 2);
                for (int c = 0; c < 8; c++) memcpy(dst + 64 + c * 128 + r * 4, s + 2 + c * 4, 4);
            }
        }
    }
}

void k_b4_pack_q4(const uint8_t *restrict q4, size_t rb, size_t nb, size_t nrows, uint8_t *restrict out) {
    if (!nb) return;
    if (nrows < 32) memset(out, 0, nb * B4_BLOCK);
    for (size_t b0 = 0; b0 < nb; b0 += 16) {
        size_t b1 = b0 + 16 < nb ? b0 + 16 : nb;
        size_t r = 0;
        for (; r + 4 <= nrows; r += 4) {
            const uint8_t *s0 = q4 + (r + 0) * rb + b0 * 18;
            const uint8_t *s1 = q4 + (r + 1) * rb + b0 * 18;
            const uint8_t *s2 = q4 + (r + 2) * rb + b0 * 18;
            const uint8_t *s3 = q4 + (r + 3) * rb + b0 * 18;
            uint8_t *dst = out + b0 * B4_BLOCK;
            for (size_t b = b0; b < b1; b++, s0 += 18, s1 += 18, s2 += 18, s3 += 18, dst += B4_BLOCK) {
                uint16_t sc[4];
                memcpy(&sc[0], s0, 2); memcpy(&sc[1], s1, 2); memcpy(&sc[2], s2, 2); memcpy(&sc[3], s3, 2);
                memcpy(dst + r * 2, sc, 8);
                uint8x16_t w0, w1, w2, w3;
                transpose_4x4_u32(vreinterpretq_u32_u8(vld1q_u8(s0 + 2)),
                                  vreinterpretq_u32_u8(vld1q_u8(s1 + 2)),
                                  vreinterpretq_u32_u8(vld1q_u8(s2 + 2)),
                                  vreinterpretq_u32_u8(vld1q_u8(s3 + 2)), &w0, &w1, &w2, &w3);
                vst1q_u8(dst + 64 + 0 * 128 + r * 4, w0);
                vst1q_u8(dst + 64 + 1 * 128 + r * 4, w1);
                vst1q_u8(dst + 64 + 2 * 128 + r * 4, w2);
                vst1q_u8(dst + 64 + 3 * 128 + r * 4, w3);
            }
        }
        for (; r < nrows; r++) {
            const uint8_t *s = q4 + r * rb + b0 * 18;
            uint8_t *dst = out + b0 * B4_BLOCK;
            for (size_t b = b0; b < b1; b++, s += 18, dst += B4_BLOCK) {
                memcpy(dst + r * 2, s, 2);
                for (int c = 0; c < 4; c++) memcpy(dst + 64 + c * 128 + r * 4, s + 2 + c * 4, 4);
            }
        }
    }
}

void k_b4a_pack_q4_1(const uint8_t *restrict q41, size_t rb, size_t nb, size_t nrows, uint8_t *restrict out) {
    if (!nb) return;
    if (nrows < 32) memset(out, 0, nb * B4A_BLOCK);
    for (size_t b0 = 0; b0 < nb; b0 += 16) {
        size_t b1 = b0 + 16 < nb ? b0 + 16 : nb;
        size_t r = 0;
        for (; r + 4 <= nrows; r += 4) {
            const uint8_t *s0 = q41 + (r + 0) * rb + b0 * 20;
            const uint8_t *s1 = q41 + (r + 1) * rb + b0 * 20;
            const uint8_t *s2 = q41 + (r + 2) * rb + b0 * 20;
            const uint8_t *s3 = q41 + (r + 3) * rb + b0 * 20;
            uint8_t *dst = out + b0 * B4A_BLOCK;
            for (size_t b = b0; b < b1; b++, s0 += 20, s1 += 20, s2 += 20, s3 += 20, dst += B4A_BLOCK) {
                uint16_t sc[4], mn[4];
                memcpy(&sc[0], s0, 2); memcpy(&sc[1], s1, 2); memcpy(&sc[2], s2, 2); memcpy(&sc[3], s3, 2);
                memcpy(&mn[0], s0 + 2, 2); memcpy(&mn[1], s1 + 2, 2); memcpy(&mn[2], s2 + 2, 2); memcpy(&mn[3], s3 + 2, 2);
                memcpy(dst + r * 2, sc, 8);
                memcpy(dst + 64 + r * 2, mn, 8);
                uint8x16_t w0, w1, w2, w3;
                transpose_4x4_u32(vreinterpretq_u32_u8(vld1q_u8(s0 + 4)),
                                  vreinterpretq_u32_u8(vld1q_u8(s1 + 4)),
                                  vreinterpretq_u32_u8(vld1q_u8(s2 + 4)),
                                  vreinterpretq_u32_u8(vld1q_u8(s3 + 4)), &w0, &w1, &w2, &w3);
                vst1q_u8(dst + 128 + 0 * 128 + r * 4, w0);
                vst1q_u8(dst + 128 + 1 * 128 + r * 4, w1);
                vst1q_u8(dst + 128 + 2 * 128 + r * 4, w2);
                vst1q_u8(dst + 128 + 3 * 128 + r * 4, w3);
            }
        }
        for (; r < nrows; r++) {
            const uint8_t *s = q41 + r * rb + b0 * 20;
            uint8_t *dst = out + b0 * B4A_BLOCK;
            for (size_t b = b0; b < b1; b++, s += 20, dst += B4A_BLOCK) {
                memcpy(dst + r * 2, s, 2);
                memcpy(dst + 64 + r * 2, s + 2, 2);
                for (int c = 0; c < 4; c++) memcpy(dst + 128 + c * 128 + r * 4, s + 4 + c * 4, 4);
            }
        }
    }
}

void k_bp4_pack_q4(const uint8_t *restrict q4, size_t rb, size_t nb, size_t nrows, uint8_t *restrict out) {
    if (!nb) return;
    if (nrows < 32) memset(out, 0, nb * 576);
    const uint8x16_t m33 = vdupq_n_u8(0x33), m11 = vdupq_n_u8(0x11), m22 = vdupq_n_u8(0x22);
    const uint8x16_t m88 = vdupq_n_u8(0x88), mcc = vdupq_n_u8(0xcc);

    for (size_t b0 = 0; b0 < nb; b0 += 16) {
        size_t b1 = b0 + 16 < nb ? b0 + 16 : nb;
        size_t r = 0;
        for (; r + 4 <= nrows; r += 4) {
            const uint8_t *s0 = q4 + (r + 0) * rb + b0 * 18;
            const uint8_t *s1 = q4 + (r + 1) * rb + b0 * 18;
            const uint8_t *s2 = q4 + (r + 2) * rb + b0 * 18;
            const uint8_t *s3 = q4 + (r + 3) * rb + b0 * 18;
            uint8_t *pH2 = out + b0 * 320;
            uint8_t *pM1 = out + nb * 320 + b0 * 128;
            uint8_t *pL1 = out + nb * 448 + b0 * 128;
            for (size_t b = b0; b < b1; b++, s0 += 18, s1 += 18, s2 += 18, s3 += 18, pH2 += 320, pM1 += 128, pL1 += 128) {
                uint16_t sc[4];
                memcpy(&sc[0], s0, 2); memcpy(&sc[1], s1, 2); memcpy(&sc[2], s2, 2); memcpy(&sc[3], s3, 2);
                memcpy(pH2 + r * 2, sc, 8);
                uint8x16_t w0, w1, w2, w3;
                transpose_4x4_u32(vreinterpretq_u32_u8(vld1q_u8(s0 + 2)),
                                  vreinterpretq_u32_u8(vld1q_u8(s1 + 2)),
                                  vreinterpretq_u32_u8(vld1q_u8(s2 + 2)),
                                  vreinterpretq_u32_u8(vld1q_u8(s3 + 2)), &w0, &w1, &w2, &w3);
                vst1q_u8(pH2 +  64 + r * 4, vbslq_u8(m33, vshrq_n_u8(w0, 2), w2));
                vst1q_u8(pH2 + 192 + r * 4, vbslq_u8(m33, vshrq_n_u8(w1, 2), w3));

                uint8x16_t m01 = vbslq_u8(m11, vshrq_n_u8(w0, 1), w1);
                uint8x16_t m23 = vbslq_u8(m88, vshlq_n_u8(w3, 2), vshlq_n_u8(w2, 1));
                vst1q_u8(pM1 + r * 4, vbslq_u8(mcc, m23, m01));

                uint8x16_t l01 = vbslq_u8(m22, vshlq_n_u8(w1, 1), w0);
                uint8x16_t l23 = vbslq_u8(m88, vshlq_n_u8(w3, 3), vshlq_n_u8(w2, 2));
                vst1q_u8(pL1 + r * 4, vbslq_u8(mcc, l23, l01));
            }
        }
        for (; r < nrows; r++) {
            const uint8_t *src = q4 + r * rb + b0 * 18;
            uint8_t *pH2 = out + b0 * 320;
            uint8_t *pM1 = out + nb * 320 + b0 * 128;
            uint8_t *pL1 = out + nb * 448 + b0 * 128;
            for (size_t b = b0; b < b1; b++, src += 18, pH2 += 320, pM1 += 128, pL1 += 128) {
                memcpy(pH2 + r * 2, src, 2);
                uint32_t w0, w1, w2, w3;
                memcpy(&w0, src +  2, 4); memcpy(&w1, src +  6, 4);
                memcpy(&w2, src + 10, 4); memcpy(&w3, src + 14, 4);
                uint32_t h0 = ((w0 >> 2) & 0x33333333u) | (w2 & 0xccccccccu);
                uint32_t h1 = ((w1 >> 2) & 0x33333333u) | (w3 & 0xccccccccu);
                uint32_t m  = ((w0 >> 1) & 0x11111111u) | (w1 & 0x22222222u) | ((w2 << 1) & 0x44444444u) | ((w3 << 2) & 0x88888888u);
                uint32_t l  = (w0 & 0x11111111u) | ((w1 << 1) & 0x22222222u) | ((w2 << 2) & 0x44444444u) | ((w3 << 3) & 0x88888888u);
                memcpy(pH2 +  64 + r * 4, &h0, 4);
                memcpy(pH2 + 192 + r * 4, &h1, 4);
                memcpy(pM1 + r * 4, &m, 4);
                memcpy(pL1 + r * 4, &l, 4);
            }
        }
    }
}

void k_bp4_unpack_f16(const uint8_t *restrict tile, size_t nb_total, size_t kb_blk,
                      size_t rem_rows, size_t kc_blk, __fp16 *restrict dst) {
    static const uint8_t q4_hi[16] = {
        0xc8, 0xc7, 0xc6, 0xc5, 0xc4, 0xc2, 0xc0, 0xbc,
        0x00, 0x3c, 0x40, 0x42, 0x44, 0x45, 0x46, 0x47
    };
    const uint8x16_t lut = vld1q_u8(q4_hi);
    const uint8x16_t m22 = vdupq_n_u8(0x22), m11 = vdupq_n_u8(0x11), m0f = vdupq_n_u8(0x0f);
    const uint8_t *pH2 = tile + kb_blk * 320;
    const uint8_t *pM1 = tile + nb_total * 320 + kb_blk * 128;
    const uint8_t *pL1 = tile + nb_total * 448 + kb_blk * 128;

    for (size_t b = 0; b < kc_blk; b++, pH2 += 320, pM1 += 128, pL1 += 128, dst += 1024) {
        __builtin_prefetch(pH2 + 320, 0, 0);
        __builtin_prefetch(pM1 + 128, 0, 0);
        __builtin_prefetch(pL1 + 128, 0, 0);
        for (size_t rb = 0; rb < 32; rb += 8) {
            __fp16 *d = dst + rb;
            if (__builtin_expect(rb >= rem_rows, 0)) {
                uint16x8_t zv = vdupq_n_u16(0);
                for (size_t c = 0; c < 32; c++) vst1q_u16((uint16_t *)(d + c * 32), zv);
                continue;
            }
            float16x8_t sc = vld1q_f16((const __fp16 *)(pH2 + rb * 2));
            if (__builtin_expect(rb + 8 > rem_rows, 0)) {
                __fp16 st[8]; vst1q_f16(st, sc);
                for (size_t k = rem_rows - rb; k < 8; k++) st[k] = 0;
                sc = vld1q_f16(st);
            }
            #define LOAD_T(ptr, v01, v23) do { \
                uint8x16_t _a = vld1q_u8(ptr), _b = vld1q_u8((ptr) + 16); \
                uint8x16_t _u1 = vuzp1q_u8(_a, _b), _u2 = vuzp2q_u8(_a, _b); \
                v01 = vuzp1q_u8(_u1, _u2); v23 = vuzp2q_u8(_u1, _u2); \
            } while (0)
            uint8x16_t h0_01, h0_23, h1_01, h1_23, m_01, m_23, l_01, l_23;
            LOAD_T(pH2 +  64 + rb * 4, h0_01, h0_23);
            LOAD_T(pH2 + 192 + rb * 4, h1_01, h1_23);
            LOAD_T(pM1 + rb * 4,       m_01,  m_23);
            LOAD_T(pL1 + rb * 4,       l_01,  l_23);
            #undef LOAD_T

            #define EMIT_NIB2(packed, off_lo, off_hi) do { \
                uint8x16_t _p = (packed); \
                uint8x16_t qlo = vqtbl1q_u8(lut, vandq_u8(_p, m0f)); \
                uint8x16_t qhi = vqtbl1q_u8(lut, vshrq_n_u8(_p, 4)); \
                vst1q_f16(d + (off_lo),      vmulq_f16(vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(qlo), 8)), sc)); \
                vst1q_f16(d + (off_lo) + 32, vmulq_f16(vreinterpretq_f16_u16(vshll_high_n_u8(qlo, 8)), sc)); \
                vst1q_f16(d + (off_hi),      vmulq_f16(vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(qhi), 8)), sc)); \
                vst1q_f16(d + (off_hi) + 32, vmulq_f16(vreinterpretq_f16_u16(vshll_high_n_u8(qhi, 8)), sc)); \
            } while (0)

            EMIT_NIB2(vbslq_u8(m11, l_01, vbslq_u8(m22, vshlq_n_u8(m_01, 1), vshlq_n_u8(h0_01, 2))),  0 * 32, 16 * 32);
            EMIT_NIB2(vbslq_u8(m11, l_23, vbslq_u8(m22, vshlq_n_u8(m_23, 1), vshlq_n_u8(h0_23, 2))),  2 * 32, 18 * 32);
            EMIT_NIB2(vbslq_u8(m11, vshrq_n_u8(l_01, 2), vbslq_u8(m22, vshrq_n_u8(m_01, 1), h0_01)),  8 * 32, 24 * 32);
            EMIT_NIB2(vbslq_u8(m11, vshrq_n_u8(l_23, 2), vbslq_u8(m22, vshrq_n_u8(m_23, 1), h0_23)), 10 * 32, 26 * 32);
            EMIT_NIB2(vbslq_u8(m11, vshrq_n_u8(l_01, 1), vbslq_u8(m22, m_01, vshlq_n_u8(h1_01, 2))),  4 * 32, 20 * 32);
            EMIT_NIB2(vbslq_u8(m11, vshrq_n_u8(l_23, 1), vbslq_u8(m22, m_23, vshlq_n_u8(h1_23, 2))),  6 * 32, 22 * 32);
            EMIT_NIB2(vbslq_u8(m11, vshrq_n_u8(l_01, 3), vbslq_u8(m22, vshrq_n_u8(m_01, 2), h1_01)), 12 * 32, 28 * 32);
            EMIT_NIB2(vbslq_u8(m11, vshrq_n_u8(l_23, 3), vbslq_u8(m22, vshrq_n_u8(m_23, 2), h1_23)), 14 * 32, 30 * 32);
            #undef EMIT_NIB2
        }
    }
}

// ---------------------------------------------------------------- Activation quantizers

static inline float maxabs32(const float *p) {
    float32x4_t m0 = vabsq_f32(vld1q_f32(p +  0)), m1 = vabsq_f32(vld1q_f32(p +  4));
    float32x4_t m2 = vabsq_f32(vld1q_f32(p +  8)), m3 = vabsq_f32(vld1q_f32(p + 12));
    m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(p + 16)));
    m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(p + 20)));
    m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(p + 24)));
    m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(p + 28)));
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
}

static inline void quant32_row_one(const float *p, float inv, int8_t *out) {
    int16x8_t q0 = vuzp1q_s16(vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p +  0), inv))),
                              vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p +  4), inv))));
    int16x8_t q1 = vuzp1q_s16(vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p +  8), inv))),
                              vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p + 12), inv))));
    int16x8_t q2 = vuzp1q_s16(vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p + 16), inv))),
                              vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p + 20), inv))));
    int16x8_t q3 = vuzp1q_s16(vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p + 24), inv))),
                              vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p + 28), inv))));
    vst1q_s8(out,      vuzp1q_s8(vreinterpretq_s8_s16(q0), vreinterpretq_s8_s16(q1)));
    vst1q_s8(out + 16, vuzp1q_s8(vreinterpretq_s8_s16(q2), vreinterpretq_s8_s16(q3)));
}

void k_quant_row(const float *restrict src, size_t nb, int8_t *restrict qs, float *restrict scales) {
    const float32x4_t c_top = vdupq_n_f32(127.0f), c_sc = vdupq_n_f32(1.0f / 127.0f), z0 = vdupq_n_f32(0.0f);
    size_t b = 0;
    for (; b + 4 <= nb; b += 4, src += 128, qs += 128, scales += 4) {
        float32x4_t mx = { maxabs32(src + 0), maxabs32(src + 32), maxabs32(src + 64), maxabs32(src + 96) };
        float32x4_t inv = vbslq_f32(vcgtq_f32(mx, z0), vdivq_f32(c_top, mx), z0);
        vst1q_f32(scales, vmulq_f32(mx, c_sc));
        quant32_row_one(src +  0, vgetq_lane_f32(inv, 0), qs +  0);
        quant32_row_one(src + 32, vgetq_lane_f32(inv, 1), qs + 32);
        quant32_row_one(src + 64, vgetq_lane_f32(inv, 2), qs + 64);
        quant32_row_one(src + 96, vgetq_lane_f32(inv, 3), qs + 96);
    }
    for (; b < nb; b++, src += 32, qs += 32, scales++) {
        float mx = maxabs32(src);
        *scales = mx * (1.0f / 127.0f);
        quant32_row_one(src, mx > 0.0f ? 127.0f / mx : 0.0f, qs);
    }
}

void k_amx_fp_quant_f16(const __fp16 *restrict h, size_t cols, size_t tok, void *ctx_p) {
    struct amx_fp_ctx *ctx = (struct amx_fp_ctx *)ctx_p;
    __fp16 *dst = ctx->rows + tok * (size_t)ctx->w_round;
    float *sc_ptr = ctx->scales + tok;
    const float sub_guard = 7.88860905e-31f;
    for (size_t rem = cols; rem > 0; ) {
        size_t kc = rem < 256 ? rem : 256;
        float16x8_t m0 = vdupq_n_f16(0), m1 = m0, m2 = m0, m3 = m0;
        size_t i = 0;
        for (; i + 32 <= kc; i += 32) {
            m0 = vmaxq_f16(m0, vabsq_f16(vld1q_f16(h + i +  0)));
            m1 = vmaxq_f16(m1, vabsq_f16(vld1q_f16(h + i +  8)));
            m2 = vmaxq_f16(m2, vabsq_f16(vld1q_f16(h + i + 16)));
            m3 = vmaxq_f16(m3, vabsq_f16(vld1q_f16(h + i + 24)));
        }
        m0 = vmaxq_f16(vmaxq_f16(m0, m1), vmaxq_f16(m2, m3));
        for (; i < kc; i += 8) m0 = vmaxq_f16(m0, vabsq_f16(vld1q_f16(h + i)));
        float mx = (float)vmaxvq_f16(m0);
        if (__builtin_expect(mx <= sub_guard, 0)) {
            *sc_ptr = 0.0f;
            memset(dst, 0, kc * 2);
        } else {
            *sc_ptr = mx * 0.5f;
            float32x4_t vi = vdupq_n_f32(2.0f / mx);
            for (size_t j = 0; j < kc; j += 16) {
                float16x8_t a = vld1q_f16(h + j), b = vld1q_f16(h + j + 8);
                float32x4_t f0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(a)), vi);
                float32x4_t f1 = vmulq_f32(vcvt_high_f32_f16(a), vi);
                float32x4_t f2 = vmulq_f32(vcvt_f32_f16(vget_low_f16(b)), vi);
                float32x4_t f3 = vmulq_f32(vcvt_high_f32_f16(b), vi);
                vst1q_f16(dst + j + 0, vcvt_high_f16_f32(vcvt_f16_f32(f0), f1));
                vst1q_f16(dst + j + 8, vcvt_high_f16_f32(vcvt_f16_f32(f2), f3));
            }
        }
        sc_ptr += 128;
        h += kc;
        dst += kc;
        rem -= kc;
    }
}

// ---------------------------------------------------------------- W2 & W4 packers

static inline void w2_quant_from_k_inv(const uint8_t *blk, float k, float inv, float rms,
                                       uint8x16_t *o0, uint8x16_t *o1) {
    if (__builtin_expect(rms == 0.0f, 0)) { *o0 = vdupq_n_u8(0); *o1 = vdupq_n_u8(0); return; }
    int8x16_t q0 = vld1q_s8((const int8_t *)(blk + 2));
    int8x16_t q1 = vld1q_s8((const int8_t *)(blk + 18));
    if (__builtin_expect(k > 0.0f, 1)) {
        int t_pos = inv > 128.0f ? 128 : (int)inv;
        if (t_pos < 128 && (float)t_pos * k < 1.0f) t_pos++;
        if (t_pos > 0   && (float)(t_pos - 1) * k >= 1.0f) t_pos--;
        int t_neg = -t_pos;
        if (t_neg > -128 && (float)(t_neg - 1) * k >= -1.0f) t_neg--;
        if (t_neg < 0    && (float)t_neg * k < -1.0f) t_neg++;

        int8x16_t z = vdupq_n_s8(0);
        uint8x16_t c0 = vsubq_u8(vdupq_n_u8(0), vcgeq_s8(q0, z));
        uint8x16_t c1 = vsubq_u8(vdupq_n_u8(0), vcgeq_s8(q1, z));
        if (t_neg <= -128) {
            c0 = vaddq_u8(c0, vdupq_n_u8(1));
            c1 = vaddq_u8(c1, vdupq_n_u8(1));
        } else {
            int8x16_t tn = vdupq_n_s8((int8_t)t_neg);
            c0 = vsubq_u8(c0, vcgeq_s8(q0, tn));
            c1 = vsubq_u8(c1, vcgeq_s8(q1, tn));
        }
        if (t_pos <= 127) {
            int8x16_t tp = vdupq_n_s8((int8_t)t_pos);
            c0 = vsubq_u8(c0, vcgeq_s8(q0, tp));
            c1 = vsubq_u8(c1, vcgeq_s8(q1, tp));
        }
        *o0 = c0; *o1 = c1;
    } else if (k == 0.0f) {
        *o0 = vdupq_n_u8(2); *o1 = vdupq_n_u8(2);
    } else {
        uint8_t b0[16], b1[16];
        for (int i = 0; i < 16; i++) {
            float v = floorf((float)((const int8_t *)(blk + 2))[i] * k);
            b0[i] = (uint8_t)(v < -2.0f ? 0 : (v > 1.0f ? 3 : (int)v + 2));
            v = floorf((float)((const int8_t *)(blk + 18))[i] * k);
            b1[i] = (uint8_t)(v < -2.0f ? 0 : (v > 1.0f ? 3 : (int)v + 2));
        }
        *o0 = vld1q_u8(b0); *o1 = vld1q_u8(b1);
    }
}

void k_w2_pack(const uint8_t *restrict q8, size_t rb, size_t nb, uint8_t *restrict out) {
    if (!nb) { memset(out, 0, 64); return; }
    float rms[16];
    float inv_n = 1.0f / (float)(nb * 32);
    for (int r = 0; r < 16; r++) {
        const uint8_t *p = q8 + (size_t)r * rb;
        float32x4_t acc = vdupq_n_f32(0.0f);
        size_t b = 0;
        for (; b + 4 <= nb; b += 4, p += 136) {
            float16x4_t dh = { *(const __fp16 *)(p + 0), *(const __fp16 *)(p + 34),
                               *(const __fp16 *)(p + 68), *(const __fp16 *)(p + 102) };
            float32x4_t d = vcvt_f32_f16(dh);
            int8x16_t a0 = vld1q_s8((const int8_t *)(p +  2)), b0 = vld1q_s8((const int8_t *)(p +  18));
            int8x16_t a1 = vld1q_s8((const int8_t *)(p + 36)), b1 = vld1q_s8((const int8_t *)(p +  52));
            int8x16_t a2 = vld1q_s8((const int8_t *)(p + 70)), b2 = vld1q_s8((const int8_t *)(p +  86));
            int8x16_t a3 = vld1q_s8((const int8_t *)(p +104)), b3 = vld1q_s8((const int8_t *)(p + 120));
            int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), a0, a0), b0, b0);
            int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), a1, a1), b1, b1);
            int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), a2, a2), b2, b2);
            int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), a3, a3), b3, b3);
            int32x4_t sq = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sq), vmulq_f32(d, d));
        }
        float sum = vaddvq_f32(acc);
        for (; b < nb; b++, p += 34) {
            __fp16 dh; memcpy(&dh, p, 2); float d = (float)dh;
            int8x16_t a0 = vld1q_s8((const int8_t *)(p + 2)), b0 = vld1q_s8((const int8_t *)(p + 18));
            int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), a0, a0), b0, b0);
            sum += (float)vaddvq_s32(s0) * d * d;
        }
        rms[r] = sqrtf(sum * inv_n);
    }
    memcpy(out, rms, 64);

    float32x4_t vrms[4];
    for (int g = 0; g < 4; g++) {
        float tmp[4] = { rms[g], rms[g + 4], rms[g + 8], rms[g + 12] };
        vrms[g] = vld1q_f32(tmp);
    }
    uint8_t *dst = out + 64;
    for (size_t b = 0; b < nb; b++, dst += 128) {
        const uint8_t *base = q8 + b * 34;
        uint32x4_t lo_g[4], hi_g[4];
        for (int g = 0; g < 4; g++) {
            const uint8_t *p0 = base + (size_t)(g +  0) * rb;
            const uint8_t *p1 = base + (size_t)(g +  4) * rb;
            const uint8_t *p2 = base + (size_t)(g +  8) * rb;
            const uint8_t *p3 = base + (size_t)(g + 12) * rb;
            float16x4_t dh = { *(const __fp16 *)p0, *(const __fp16 *)p1, *(const __fp16 *)p2, *(const __fp16 *)p3 };
            float32x4_t d = vcvt_f32_f16(dh);
            float32x4_t vk = vdivq_f32(d, vrms[g]);
            float32x4_t vinv = vdivq_f32(vrms[g], d);
            uint8x16_t a0, b0, a1, b1, a2, b2, a3, b3;
            w2_quant_from_k_inv(p0, vgetq_lane_f32(vk, 0), vgetq_lane_f32(vinv, 0), rms[g +  0], &a0, &b0);
            w2_quant_from_k_inv(p1, vgetq_lane_f32(vk, 1), vgetq_lane_f32(vinv, 1), rms[g +  4], &a1, &b1);
            w2_quant_from_k_inv(p2, vgetq_lane_f32(vk, 2), vgetq_lane_f32(vinv, 2), rms[g +  8], &a2, &b2);
            w2_quant_from_k_inv(p3, vgetq_lane_f32(vk, 3), vgetq_lane_f32(vinv, 3), rms[g + 12], &a3, &b3);
            lo_g[g] = vreinterpretq_u32_u8(veorq_u8(veor3q_u8(a0, vshlq_n_u8(a1, 2), vshlq_n_u8(a2, 4)), vshlq_n_u8(a3, 6)));
            hi_g[g] = vreinterpretq_u32_u8(veorq_u8(veor3q_u8(b0, vshlq_n_u8(b1, 2), vshlq_n_u8(b2, 4)), vshlq_n_u8(b3, 6)));
        }
        uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(lo_g[0], lo_g[1]));
        uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(lo_g[0], lo_g[1]));
        uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(lo_g[2], lo_g[3]));
        uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(lo_g[2], lo_g[3]));
        vst1q_u8(dst +  0, vreinterpretq_u8_u64(vtrn1q_u64(t0, t2)));
        vst1q_u8(dst + 16, vreinterpretq_u8_u64(vtrn1q_u64(t1, t3)));
        vst1q_u8(dst + 32, vreinterpretq_u8_u64(vtrn2q_u64(t0, t2)));
        vst1q_u8(dst + 48, vreinterpretq_u8_u64(vtrn2q_u64(t1, t3)));

        t0 = vreinterpretq_u64_u32(vtrn1q_u32(hi_g[0], hi_g[1]));
        t1 = vreinterpretq_u64_u32(vtrn2q_u32(hi_g[0], hi_g[1]));
        t2 = vreinterpretq_u64_u32(vtrn1q_u32(hi_g[2], hi_g[3]));
        t3 = vreinterpretq_u64_u32(vtrn2q_u32(hi_g[2], hi_g[3]));
        vst1q_u8(dst +  64, vreinterpretq_u8_u64(vtrn1q_u64(t0, t2)));
        vst1q_u8(dst +  80, vreinterpretq_u8_u64(vtrn1q_u64(t1, t3)));
        vst1q_u8(dst +  96, vreinterpretq_u8_u64(vtrn2q_u64(t0, t2)));
        vst1q_u8(dst + 112, vreinterpretq_u8_u64(vtrn2q_u64(t1, t3)));
    }
}

void k_w4_pack(const uint8_t *restrict q8, size_t rb, size_t nb, uint8_t *restrict out) {
    const float32x4_t vmin = vdupq_n_f32(-8.0f), vmax = vdupq_n_f32(7.0f);
    const uint8x16_t m0f = vdupq_n_u8(0x0f);
    for (size_t b = 0; b < nb; b++, out += 144) {
        const uint8_t *base = q8 + b * 34;
        uint8x16_t lo_nib[4], hi_nib[4], lo_b[4], hi_b[4];
        for (int r = 0; r < 8; r++) {
            const uint8_t *p = base + (size_t)r * rb;
            __fp16 d8; memcpy(&d8, p, 2);
            int8x16_t raw0 = vld1q_s8((const int8_t *)(p + 2));
            int8x16_t raw1 = vld1q_s8((const int8_t *)(p + 18));
            int mx = vmaxvq_s8(vmaxq_s8(raw0, raw1));
            int mn = vminvq_s8(vminq_s8(raw0, raw1));
            int ext = (mx > -mn) ? mx : mn;
            uint8x16_t q_lo, q_hi;
            __fp16 sc_out;
            if (ext == 0) {
                sc_out = (__fp16)0.0f;
                q_lo = vdupq_n_u8(0);
                q_hi = vdupq_n_u8(0);
            } else {
                int16x8_t h0 = vmovl_s8(vget_low_s8(raw0)), h1 = vmovl_high_s8(raw0);
                int16x8_t h2 = vmovl_s8(vget_low_s8(raw1)), h3 = vmovl_high_s8(raw1);
                float32x4_t x0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), x1 = vcvtq_f32_s32(vmovl_high_s16(h0));
                float32x4_t x2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), x3 = vcvtq_f32_s32(vmovl_high_s16(h1));
                float32x4_t x4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h2))), x5 = vcvtq_f32_s32(vmovl_high_s16(h2));
                float32x4_t x6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h3))), x7 = vcvtq_f32_s32(vmovl_high_s16(h3));

                float iv = -8.0f / (float)ext;
                int64_t best_num = -1, best_den = 1;
                int32_t best_cx = 0, best_cc = 1;
                int8x16_t best_c0 = vdupq_n_s8(0), best_c1 = vdupq_n_s8(0);
                for (int tr = 0; tr < 10; tr++, iv *= 1.046875f) {
                    int32x4_t i0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_n_f32(x0, iv), vmin), vmax));
                    int32x4_t i1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_n_f32(x1, iv), vmin), vmax));
                    int32x4_t i2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_n_f32(x2, iv), vmin), vmax));
                    int32x4_t i3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_n_f32(x3, iv), vmin), vmax));
                    int32x4_t i4 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_n_f32(x4, iv), vmin), vmax));
                    int32x4_t i5 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_n_f32(x5, iv), vmin), vmax));
                    int32x4_t i6 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_n_f32(x6, iv), vmin), vmax));
                    int32x4_t i7 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_n_f32(x7, iv), vmin), vmax));
                    int8x16_t c0 = vuzp1q_s8(vreinterpretq_s8_s16(vuzp1q_s16(vreinterpretq_s16_s32(i0), vreinterpretq_s16_s32(i1))),
                                             vreinterpretq_s8_s16(vuzp1q_s16(vreinterpretq_s16_s32(i2), vreinterpretq_s16_s32(i3))));
                    int8x16_t c1 = vuzp1q_s8(vreinterpretq_s8_s16(vuzp1q_s16(vreinterpretq_s16_s32(i4), vreinterpretq_s16_s32(i5))),
                                             vreinterpretq_s8_s16(vuzp1q_s16(vreinterpretq_s16_s32(i6), vreinterpretq_s16_s32(i7))));
                    int32_t cx = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), c0, raw0), c1, raw1));
                    int32_t cc = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), c0, c0),   c1, c1));
                    int64_t num = (int64_t)cx * (int64_t)cx;
                    if (num * best_den > best_num * (int64_t)cc) {
                        best_num = num; best_den = (int64_t)cc;
                        best_cx = cx; best_cc = cc;
                        best_c0 = c0; best_c1 = c1;
                    }
                }
                sc_out = (__fp16)(((float)best_cx / (float)best_cc) * (float)d8);
                q_lo = vreinterpretq_u8_s8(best_c0);
                q_hi = vreinterpretq_u8_s8(best_c1);
            }
            memcpy(out + r * 2, &sc_out, 2);
            if (r < 4) {
                lo_nib[r] = vandq_u8(q_lo, m0f);
                hi_nib[r] = vandq_u8(q_hi, m0f);
            } else {
                lo_b[r - 4] = vorrq_u8(lo_nib[r - 4], vshlq_n_u8(q_lo, 4));
                hi_b[r - 4] = vorrq_u8(hi_nib[r - 4], vshlq_n_u8(q_hi, 4));
            }
        }
        uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u8(lo_b[0]), vreinterpretq_u32_u8(lo_b[1])));
        uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u8(lo_b[0]), vreinterpretq_u32_u8(lo_b[1])));
        uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u8(lo_b[2]), vreinterpretq_u32_u8(lo_b[3])));
        uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u8(lo_b[2]), vreinterpretq_u32_u8(lo_b[3])));
        vst1q_u8(out + 16 +  0, vreinterpretq_u8_u64(vtrn1q_u64(t0, t2)));
        vst1q_u8(out + 16 + 16, vreinterpretq_u8_u64(vtrn1q_u64(t1, t3)));
        vst1q_u8(out + 16 + 32, vreinterpretq_u8_u64(vtrn2q_u64(t0, t2)));
        vst1q_u8(out + 16 + 48, vreinterpretq_u8_u64(vtrn2q_u64(t1, t3)));

        t0 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u8(hi_b[0]), vreinterpretq_u32_u8(hi_b[1])));
        t1 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u8(hi_b[0]), vreinterpretq_u32_u8(hi_b[1])));
        t2 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u8(hi_b[2]), vreinterpretq_u32_u8(hi_b[3])));
        t3 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u8(hi_b[2]), vreinterpretq_u32_u8(hi_b[3])));
        vst1q_u8(out + 16 +  64, vreinterpretq_u8_u64(vtrn1q_u64(t0, t2)));
        vst1q_u8(out + 16 +  80, vreinterpretq_u8_u64(vtrn1q_u64(t1, t3)));
        vst1q_u8(out + 16 +  96, vreinterpretq_u8_u64(vtrn2q_u64(t0, t2)));
        vst1q_u8(out + 16 + 112, vreinterpretq_u8_u64(vtrn2q_u64(t1, t3)));
    }
}

// ---------------------------------------------------------------- Softmax & Attention

static inline float32x4_t fast_exp_pos(float32x4_t x) {
    float32x4_t xc = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-87.0f));
    float32x4_t z = vrndnq_f32(vmulq_n_f32(xc, 1.44269504f));
    float32x4_t r = vfmsq_n_f32(xc, z, 0.693359375f);
    r = vfmsq_n_f32(r, z, -2.12194440e-4f);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.00833333333f), r, vdupq_n_f32(0.00138888889f));
    p = vfmaq_f32(vdupq_n_f32(0.0416666667f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.166666667f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(z), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

void k_softmax(float *restrict x, size_t n, float scale) {
    if (!n) return;
    size_t n4 = (n + 3) & ~(size_t)3;
    for (size_t i = n; i < n4; i++) x[i] = -INFINITY;

    float32x4_t m0 = vdupq_n_f32(-INFINITY), m1 = m0, m2 = m0, m3 = m0;
    size_t i = 0;
    for (; i + 16 <= n4; i += 16) {
        m0 = vmaxq_f32(m0, vld1q_f32(x + i +  0));
        m1 = vmaxq_f32(m1, vld1q_f32(x + i +  4));
        m2 = vmaxq_f32(m2, vld1q_f32(x + i +  8));
        m3 = vmaxq_f32(m3, vld1q_f32(x + i + 12));
    }
    m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
    for (; i < n4; i += 4) m0 = vmaxq_f32(m0, vld1q_f32(x + i));
    float32x4_t vmax = vdupq_n_f32(vmaxvq_f32(m0));
    float32x4_t vsc = vdupq_n_f32(scale);

    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    i = 0;
    for (; i + 16 <= n4; i += 16) {
        float32x4_t e0 = fast_exp_pos(vmulq_f32(vsubq_f32(vld1q_f32(x + i +  0), vmax), vsc));
        float32x4_t e1 = fast_exp_pos(vmulq_f32(vsubq_f32(vld1q_f32(x + i +  4), vmax), vsc));
        float32x4_t e2 = fast_exp_pos(vmulq_f32(vsubq_f32(vld1q_f32(x + i +  8), vmax), vsc));
        float32x4_t e3 = fast_exp_pos(vmulq_f32(vsubq_f32(vld1q_f32(x + i + 12), vmax), vsc));
        s0 = vaddq_f32(s0, e0); s1 = vaddq_f32(s1, e1);
        s2 = vaddq_f32(s2, e2); s3 = vaddq_f32(s3, e3);
        vst1q_f32(x + i +  0, e0); vst1q_f32(x + i +  4, e1);
        vst1q_f32(x + i +  8, e2); vst1q_f32(x + i + 12, e3);
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i < n4; i += 4) {
        float32x4_t e = fast_exp_pos(vmulq_f32(vsubq_f32(vld1q_f32(x + i), vmax), vsc));
        s0 = vaddq_f32(s0, e);
        vst1q_f32(x + i, e);
    }
    float32x4_t inv = vdupq_n_f32(1.0f / vaddvq_f32(s0));
    i = 0;
    for (; i + 16 <= n4; i += 16) {
        vst1q_f32(x + i +  0, vmulq_f32(vld1q_f32(x + i +  0), inv));
        vst1q_f32(x + i +  4, vmulq_f32(vld1q_f32(x + i +  4), inv));
        vst1q_f32(x + i +  8, vmulq_f32(vld1q_f32(x + i +  8), inv));
        vst1q_f32(x + i + 12, vmulq_f32(vld1q_f32(x + i + 12), inv));
    }
    for (; i < n4; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), inv));
}

void k_attn_scores_any(const __fp16 *restrict q, const __fp16 *restrict k, size_t n,
                       float *restrict out, size_t head_dim) {
    size_t p = 0;
    for (; p + 4 <= n; p += 4, k += 4 * head_dim) {
        const __fp16 *k0 = k, *k1 = k + head_dim, *k2 = k + 2 * head_dim, *k3 = k + 3 * head_dim;
        float32x4_t a0 = vdupq_n_f32(0), b0 = a0;
        float32x4_t a1 = a0, b1 = a0;
        float32x4_t a2 = a0, b2 = a0;
        float32x4_t a3 = a0, b3 = a0;
        for (size_t d = 0; d < head_dim; d += 16) {
            float16x8_t q0 = vld1q_f16(q + d), q1 = vld1q_f16(q + d + 8);
            float16x8_t r0a = vld1q_f16(k0 + d), r0b = vld1q_f16(k0 + d + 8);
            a0 = vfmlalq_low_f16(a0, q0, r0a); b0 = vfmlalq_high_f16(b0, q0, r0a);
            a0 = vfmlalq_low_f16(a0, q1, r0b); b0 = vfmlalq_high_f16(b0, q1, r0b);
            float16x8_t r1a = vld1q_f16(k1 + d), r1b = vld1q_f16(k1 + d + 8);
            a1 = vfmlalq_low_f16(a1, q0, r1a); b1 = vfmlalq_high_f16(b1, q0, r1a);
            a1 = vfmlalq_low_f16(a1, q1, r1b); b1 = vfmlalq_high_f16(b1, q1, r1b);
            float16x8_t r2a = vld1q_f16(k2 + d), r2b = vld1q_f16(k2 + d + 8);
            a2 = vfmlalq_low_f16(a2, q0, r2a); b2 = vfmlalq_high_f16(b2, q0, r2a);
            a2 = vfmlalq_low_f16(a2, q1, r2b); b2 = vfmlalq_high_f16(b2, q1, r2b);
            float16x8_t r3a = vld1q_f16(k3 + d), r3b = vld1q_f16(k3 + d + 8);
            a3 = vfmlalq_low_f16(a3, q0, r3a); b3 = vfmlalq_high_f16(b3, q0, r3a);
            a3 = vfmlalq_low_f16(a3, q1, r3b); b3 = vfmlalq_high_f16(b3, q1, r3b);
        }
        float32x4_t s0 = vaddq_f32(a0, b0), s1 = vaddq_f32(a1, b1);
        float32x4_t s2 = vaddq_f32(a2, b2), s3 = vaddq_f32(a3, b3);
        vst1q_f32(out + p, vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3)));
    }
    for (; p < n; p++, k += head_dim) {
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (size_t d = 0; d < head_dim; d += 32) {
            float16x8_t q0 = vld1q_f16(q + d +  0), q1 = vld1q_f16(q + d +  8);
            float16x8_t q2 = vld1q_f16(q + d + 16), q3 = vld1q_f16(q + d + 24);
            float16x8_t k0 = vld1q_f16(k + d +  0), k1 = vld1q_f16(k + d +  8);
            float16x8_t k2 = vld1q_f16(k + d + 16), k3 = vld1q_f16(k + d + 24);
            a0 = vfmlalq_low_f16(a0, q0, k0); a1 = vfmlalq_high_f16(a1, q0, k0);
            a2 = vfmlalq_low_f16(a2, q1, k1); a3 = vfmlalq_high_f16(a3, q1, k1);
            a0 = vfmlalq_low_f16(a0, q2, k2); a1 = vfmlalq_high_f16(a1, q2, k2);
            a2 = vfmlalq_low_f16(a2, q3, k3); a3 = vfmlalq_high_f16(a3, q3, k3);
        }
        out[p] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    }
}

void k_attn_mix_any(const float *restrict a, const __fp16 *restrict v, size_t n,
                    float *restrict out, size_t head_dim) {
    size_t d = 0;
    for (; d + 64 <= head_dim; d += 64) {
        float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
        float32x4_t c4 = c0, c5 = c0, c6 = c0, c7 = c0;
        float32x4_t c8 = c0, c9 = c0, c10 = c0, c11 = c0;
        float32x4_t c12 = c0, c13 = c0, c14 = c0, c15 = c0;
        const __fp16 *vp = v + d;
        for (size_t i = 0; i < n; i++, vp += head_dim) {
            float16x4_t w = vdup_n_f16((__fp16)a[i]);
            float16x8_t v0 = vld1q_f16(vp +  0), v1 = vld1q_f16(vp +  8);
            float16x8_t v2 = vld1q_f16(vp + 16), v3 = vld1q_f16(vp + 24);
            float16x8_t v4 = vld1q_f16(vp + 32), v5 = vld1q_f16(vp + 40);
            float16x8_t v6 = vld1q_f16(vp + 48), v7 = vld1q_f16(vp + 56);
            c0  = vfmlalq_lane_low_f16(c0,  v0, w, 0); c1  = vfmlalq_lane_high_f16(c1,  v0, w, 0);
            c2  = vfmlalq_lane_low_f16(c2,  v1, w, 0); c3  = vfmlalq_lane_high_f16(c3,  v1, w, 0);
            c4  = vfmlalq_lane_low_f16(c4,  v2, w, 0); c5  = vfmlalq_lane_high_f16(c5,  v2, w, 0);
            c6  = vfmlalq_lane_low_f16(c6,  v3, w, 0); c7  = vfmlalq_lane_high_f16(c7,  v3, w, 0);
            c8  = vfmlalq_lane_low_f16(c8,  v4, w, 0); c9  = vfmlalq_lane_high_f16(c9,  v4, w, 0);
            c10 = vfmlalq_lane_low_f16(c10, v5, w, 0); c11 = vfmlalq_lane_high_f16(c11, v5, w, 0);
            c12 = vfmlalq_lane_low_f16(c12, v6, w, 0); c13 = vfmlalq_lane_high_f16(c13, v6, w, 0);
            c14 = vfmlalq_lane_low_f16(c14, v7, w, 0); c15 = vfmlalq_lane_high_f16(c15, v7, w, 0);
        }
        vst1q_f32(out + d +  0, c0);  vst1q_f32(out + d +  4, c1);
        vst1q_f32(out + d +  8, c2);  vst1q_f32(out + d + 12, c3);
        vst1q_f32(out + d + 16, c4);  vst1q_f32(out + d + 20, c5);
        vst1q_f32(out + d + 24, c6);  vst1q_f32(out + d + 28, c7);
        vst1q_f32(out + d + 32, c8);  vst1q_f32(out + d + 36, c9);
        vst1q_f32(out + d + 40, c10); vst1q_f32(out + d + 44, c11);
        vst1q_f32(out + d + 48, c12); vst1q_f32(out + d + 52, c13);
        vst1q_f32(out + d + 56, c14); vst1q_f32(out + d + 60, c15);
    }
    for (; d < head_dim; d += 32) {
        float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
        float32x4_t c4 = c0, c5 = c0, c6 = c0, c7 = c0;
        const __fp16 *vp = v + d;
        for (size_t i = 0; i < n; i++, vp += head_dim) {
            float16x4_t w = vdup_n_f16((__fp16)a[i]);
            float16x8_t v0 = vld1q_f16(vp +  0), v1 = vld1q_f16(vp +  8);
            float16x8_t v2 = vld1q_f16(vp + 16), v3 = vld1q_f16(vp + 24);
            c0 = vfmlalq_lane_low_f16(c0, v0, w, 0); c1 = vfmlalq_lane_high_f16(c1, v0, w, 0);
            c2 = vfmlalq_lane_low_f16(c2, v1, w, 0); c3 = vfmlalq_lane_high_f16(c3, v1, w, 0);
            c4 = vfmlalq_lane_low_f16(c4, v2, w, 0); c5 = vfmlalq_lane_high_f16(c5, v2, w, 0);
            c6 = vfmlalq_lane_low_f16(c6, v3, w, 0); c7 = vfmlalq_lane_high_f16(c7, v3, w, 0);
        }
        vst1q_f32(out + d +  0, c0); vst1q_f32(out + d +  4, c1);
        vst1q_f32(out + d +  8, c2); vst1q_f32(out + d + 12, c3);
        vst1q_f32(out + d + 16, c4); vst1q_f32(out + d + 20, c5);
        vst1q_f32(out + d + 24, c6); vst1q_f32(out + d + 28, c7);
    }
}

void k_attn_scoresh(const __fp16 *restrict q, const __fp16 *restrict k, size_t n,
                    float *restrict out, size_t h) {
    k_attn_scores_any(q, k, n, out, h);
}

// ---------------------------------------------------------------- FEAT_FCMA complex RoPE

void k_rope_interleaved(float *restrict x, const float *restrict cos_sin, size_t rot_dim) {
    const float *cp = cos_sin;
    const float *sp = cos_sin + rot_dim / 2;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 16 <= rot_dim; i += 16, cp += 8, sp += 8) {
        float32x4_t c0 = vld1q_f32(cp + 0), s0 = vld1q_f32(sp + 0);
        float32x4_t c1 = vld1q_f32(cp + 4), s1 = vld1q_f32(sp + 4);
        float32x4_t w0 = vzip1q_f32(c0, s0), w1 = vzip2q_f32(c0, s0);
        float32x4_t w2 = vzip1q_f32(c1, s1), w3 = vzip2q_f32(c1, s1);
        float32x4_t x0 = vld1q_f32(x + i +  0), x1 = vld1q_f32(x + i +  4);
        float32x4_t x2 = vld1q_f32(x + i +  8), x3 = vld1q_f32(x + i + 12);
        vst1q_f32(x + i +  0, vcmlaq_rot90_f32(vcmlaq_f32(zero, w0, x0), w0, x0));
        vst1q_f32(x + i +  4, vcmlaq_rot90_f32(vcmlaq_f32(zero, w1, x1), w1, x1));
        vst1q_f32(x + i +  8, vcmlaq_rot90_f32(vcmlaq_f32(zero, w2, x2), w2, x2));
        vst1q_f32(x + i + 12, vcmlaq_rot90_f32(vcmlaq_f32(zero, w3, x3), w3, x3));
    }
    for (; i < rot_dim; i += 8, cp += 4, sp += 4) {
        float32x4_t c0 = vld1q_f32(cp), s0 = vld1q_f32(sp);
        float32x4_t w0 = vzip1q_f32(c0, s0), w1 = vzip2q_f32(c0, s0);
        float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
        vst1q_f32(x + i + 0, vcmlaq_rot90_f32(vcmlaq_f32(zero, w0, x0), w0, x0));
        vst1q_f32(x + i + 4, vcmlaq_rot90_f32(vcmlaq_f32(zero, w1, x1), w1, x1));
    }
}

// ---------------------------------------------------------------- FEAT_FP16 + FEAT_FHM dequant

void k_dequant_row(const uint8_t *restrict w, size_t nb, float *restrict dst) {
    const float32x4_t z0 = vdupq_n_f32(0.0f);
    size_t b = 0;
    for (; b + 2 <= nb; b += 2, w += 68, dst += 64) {
        float16x4_t s0 = vdup_n_f16(*(const __fp16 *)(w +  0));
        float16x4_t s1 = vdup_n_f16(*(const __fp16 *)(w + 34));
        int8x16_t a0 = vld1q_s8((const int8_t *)(w +  2)), c0 = vld1q_s8((const int8_t *)(w + 18));
        int8x16_t a1 = vld1q_s8((const int8_t *)(w + 36)), c1 = vld1q_s8((const int8_t *)(w + 52));
        float16x8_t f0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(a0))), f1 = vcvtq_f16_s16(vmovl_high_s8(a0));
        float16x8_t f2 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(c0))), f3 = vcvtq_f16_s16(vmovl_high_s8(c0));
        float16x8_t g0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(a1))), g1 = vcvtq_f16_s16(vmovl_high_s8(a1));
        float16x8_t g2 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(c1))), g3 = vcvtq_f16_s16(vmovl_high_s8(c1));
        vst1q_f32(dst +  0, vfmlalq_lane_low_f16(z0,  f0, s0, 0)); vst1q_f32(dst +  4, vfmlalq_lane_high_f16(z0, f0, s0, 0));
        vst1q_f32(dst +  8, vfmlalq_lane_low_f16(z0,  f1, s0, 0)); vst1q_f32(dst + 12, vfmlalq_lane_high_f16(z0, f1, s0, 0));
        vst1q_f32(dst + 16, vfmlalq_lane_low_f16(z0,  f2, s0, 0)); vst1q_f32(dst + 20, vfmlalq_lane_high_f16(z0, f2, s0, 0));
        vst1q_f32(dst + 24, vfmlalq_lane_low_f16(z0,  f3, s0, 0)); vst1q_f32(dst + 28, vfmlalq_lane_high_f16(z0, f3, s0, 0));
        vst1q_f32(dst + 32, vfmlalq_lane_low_f16(z0,  g0, s1, 0)); vst1q_f32(dst + 36, vfmlalq_lane_high_f16(z0, g0, s1, 0));
        vst1q_f32(dst + 40, vfmlalq_lane_low_f16(z0,  g1, s1, 0)); vst1q_f32(dst + 44, vfmlalq_lane_high_f16(z0, g1, s1, 0));
        vst1q_f32(dst + 48, vfmlalq_lane_low_f16(z0,  g2, s1, 0)); vst1q_f32(dst + 52, vfmlalq_lane_high_f16(z0, g2, s1, 0));
        vst1q_f32(dst + 56, vfmlalq_lane_low_f16(z0,  g3, s1, 0)); vst1q_f32(dst + 60, vfmlalq_lane_high_f16(z0, g3, s1, 0));
    }
    for (; b < nb; b++, w += 34, dst += 32) {
        float16x4_t sc = vdup_n_f16(*(const __fp16 *)w);
        int8x16_t a = vld1q_s8((const int8_t *)(w + 2)), c = vld1q_s8((const int8_t *)(w + 18));
        float16x8_t f0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(a))), f1 = vcvtq_f16_s16(vmovl_high_s8(a));
        float16x8_t f2 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(c))), f3 = vcvtq_f16_s16(vmovl_high_s8(c));
        vst1q_f32(dst +  0, vfmlalq_lane_low_f16(z0,  f0, sc, 0)); vst1q_f32(dst +  4, vfmlalq_lane_high_f16(z0, f0, sc, 0));
        vst1q_f32(dst +  8, vfmlalq_lane_low_f16(z0,  f1, sc, 0)); vst1q_f32(dst + 12, vfmlalq_lane_high_f16(z0, f1, sc, 0));
        vst1q_f32(dst + 16, vfmlalq_lane_low_f16(z0,  f2, sc, 0)); vst1q_f32(dst + 20, vfmlalq_lane_high_f16(z0, f2, sc, 0));
        vst1q_f32(dst + 24, vfmlalq_lane_low_f16(z0,  f3, sc, 0)); vst1q_f32(dst + 28, vfmlalq_lane_high_f16(z0, f3, sc, 0));
    }
}

// ---------------------------------------------------------------- FEAT_DotProd dual-chain W4 & W2 dot

void k_w4_dot8(const uint8_t *restrict w, const int8_t *restrict qs,
               const float *restrict scales, size_t nb, float *restrict out) {
    float32x4_t f0 = vdupq_n_f32(0), f1 = vdupq_n_f32(0);
    const uint8x16_t mf0 = vdupq_n_u8(0xf0);
    for (size_t b = 0; b < nb; b++, w += W4_BLOCK, qs += 32, scales++) {
        __builtin_prefetch(w + 576, 0, 0);
        float16x8_t sc = vld1q_f16((const __fp16 *)w);
        int8x16_t x0 = vld1q_s8(qs +  0), x1 = vld1q_s8(qs + 16);
        uint8x16_t w0 = vld1q_u8(w +  16), w1 = vld1q_u8(w +  32);
        uint8x16_t w2 = vld1q_u8(w +  48), w3 = vld1q_u8(w +  64);
        uint8x16_t w4 = vld1q_u8(w +  80), w5 = vld1q_u8(w +  96);
        uint8x16_t w6 = vld1q_u8(w + 112), w7 = vld1q_u8(w + 128);
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, b0 = a0, b1 = a0;
        #define W4S(acc0, acc1, wv, xv, lane) do { \
            acc0 = vdotq_laneq_s32(acc0, vreinterpretq_s8_u8(vshlq_n_u8(wv, 4)), xv, lane); \
            acc1 = vdotq_laneq_s32(acc1, vreinterpretq_s8_u8(vandq_u8(wv, mf0)), xv, lane); \
        } while (0)
        W4S(a0, a1, w0, x0, 0); W4S(b0, b1, w4, x1, 0);
        W4S(a0, a1, w1, x0, 1); W4S(b0, b1, w5, x1, 1);
        W4S(a0, a1, w2, x0, 2); W4S(b0, b1, w6, x1, 2);
        W4S(a0, a1, w3, x0, 3); W4S(b0, b1, w7, x1, 3);
        #undef W4S
        a0 = vaddq_s32(a0, b0);
        a1 = vaddq_s32(a1, b1);
        float32x4_t xs = vdupq_n_f32(*scales);
        float32x4_t d0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(sc)), xs);
        float32x4_t d1 = vmulq_f32(vcvt_high_f32_f16(sc), xs);
        f0 = vfmaq_f32(f0, vcvtq_n_f32_s32(a0, 4), d0);
        f1 = vfmaq_f32(f1, vcvtq_n_f32_s32(a1, 4), d1);
    }
    vst1q_f32(out + 0, f0);
    vst1q_f32(out + 4, f1);
}

void k_w2_dot16(const uint8_t *restrict w, size_t n, const int8_t *restrict codes,
                float bias, float *restrict out) {
    float32x4_t sc0 = vld1q_f32((const float *)(w +  0));
    float32x4_t sc1 = vld1q_f32((const float *)(w + 16));
    float32x4_t sc2 = vld1q_f32((const float *)(w + 32));
    float32x4_t sc3 = vld1q_f32((const float *)(w + 48));
    w += 64;
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    int32x4_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    const uint8x16_t m03 = vdupq_n_u8(0x03), m0c = vdupq_n_u8(0x0c), m30 = vdupq_n_u8(0x30);
    size_t i = 0;
    for (; i + 32 <= n; i += 32, codes += 32, w += 128) {
        __builtin_prefetch(w + 512, 0, 0);
        int8x16_t x0 = vld1q_s8(codes +  0), x1 = vld1q_s8(codes + 16);
        uint8x16_t u0 = vld1q_u8(w +  0), u1 = vld1q_u8(w + 16), u2 = vld1q_u8(w + 32), u3 = vld1q_u8(w + 48);
        uint8x16_t v0 = vld1q_u8(w + 64), v1 = vld1q_u8(w + 80), v2 = vld1q_u8(w + 96), v3 = vld1q_u8(w +112);
        #define W2S2(wa, wb, lane) do { \
            a0 = vdotq_laneq_s32(a0, vreinterpretq_s8_u8(vandq_u8(wa, m03)), x0, lane); \
            b0 = vdotq_laneq_s32(b0, vreinterpretq_s8_u8(vandq_u8(wb, m03)), x1, lane); \
            a1 = vdotq_laneq_s32(a1, vreinterpretq_s8_u8(vandq_u8(wa, m0c)), x0, lane); \
            b1 = vdotq_laneq_s32(b1, vreinterpretq_s8_u8(vandq_u8(wb, m0c)), x1, lane); \
            a2 = vdotq_laneq_s32(a2, vreinterpretq_s8_u8(vandq_u8(wa, m30)), x0, lane); \
            b2 = vdotq_laneq_s32(b2, vreinterpretq_s8_u8(vandq_u8(wb, m30)), x1, lane); \
            a3 = vdotq_laneq_s32(a3, vreinterpretq_s8_u8(vshrq_n_u8(wa, 6)), x0, lane); \
            b3 = vdotq_laneq_s32(b3, vreinterpretq_s8_u8(vshrq_n_u8(wb, 6)), x1, lane); \
        } while (0)
        W2S2(u0, v0, 0); W2S2(u1, v1, 1); W2S2(u2, v2, 2); W2S2(u3, v3, 3);
        #undef W2S2
    }
    a0 = vaddq_s32(a0, b0); a1 = vaddq_s32(a1, b1);
    a2 = vaddq_s32(a2, b2); a3 = vaddq_s32(a3, b3);
    for (; i < n; i += 16, codes += 16, w += 64) {
        int8x16_t x0 = vld1q_s8(codes);
        uint8x16_t u0 = vld1q_u8(w + 0), u1 = vld1q_u8(w + 16), u2 = vld1q_u8(w + 32), u3 = vld1q_u8(w + 48);
        #define W2S1(wa, lane) do { \
            a0 = vdotq_laneq_s32(a0, vreinterpretq_s8_u8(vandq_u8(wa, m03)), x0, lane); \
            a1 = vdotq_laneq_s32(a1, vreinterpretq_s8_u8(vandq_u8(wa, m0c)), x0, lane); \
            a2 = vdotq_laneq_s32(a2, vreinterpretq_s8_u8(vandq_u8(wa, m30)), x0, lane); \
            a3 = vdotq_laneq_s32(a3, vreinterpretq_s8_u8(vshrq_n_u8(wa, 6)), x0, lane); \
        } while (0)
        W2S1(u0, 0); W2S1(u1, 1); W2S1(u2, 2); W2S1(u3, 3);
        #undef W2S1
    }
    float32x4_t vb = vdupq_n_f32(bias);
    vst1q_f32(out +  0, vmulq_f32(vsubq_f32(vcvtq_f32_s32(a0),      vb), sc0));
    vst1q_f32(out +  4, vmulq_f32(vsubq_f32(vcvtq_n_f32_s32(a1, 2), vb), sc1));
    vst1q_f32(out +  8, vmulq_f32(vsubq_f32(vcvtq_n_f32_s32(a2, 4), vb), sc2));
    vst1q_f32(out + 12, vmulq_f32(vsubq_f32(vcvtq_f32_s32(a3),      vb), sc3));
}

// ---------------------------------------------------------------- Crypto SIMD (SHA256, SHA512, AES, PMULL, SHA3)

static const uint32_t sha256_k[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static inline void sha256_block_hw(uint32x4_t *s0, uint32x4_t *s1, const uint8_t *blk) {
    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk +  0)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));
    uint32x4_t a = *s0, b = *s1, t, wk;
    #define R4(idx, w) do { \
        wk = vaddq_u32((w), vld1q_u32(sha256_k + (idx))); \
        t = a; \
        a = vsha256hq_u32(a, b, wk); \
        b = vsha256h2q_u32(b, t, wk); \
    } while (0)
    #define NEXT(w0, w1, w2, w3) (w0 = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3))
    R4( 0, m0); R4( 4, m1); R4( 8, m2); R4(12, m3);
    NEXT(m0, m1, m2, m3); R4(16, m0); NEXT(m1, m2, m3, m0); R4(20, m1);
    NEXT(m2, m3, m0, m1); R4(24, m2); NEXT(m3, m0, m1, m2); R4(28, m3);
    NEXT(m0, m1, m2, m3); R4(32, m0); NEXT(m1, m2, m3, m0); R4(36, m1);
    NEXT(m2, m3, m0, m1); R4(40, m2); NEXT(m3, m0, m1, m2); R4(44, m3);
    NEXT(m0, m1, m2, m3); R4(48, m0); NEXT(m1, m2, m3, m0); R4(52, m1);
    NEXT(m2, m3, m0, m1); R4(56, m2); NEXT(m3, m0, m1, m2); R4(60, m3);
    #undef R4
    #undef NEXT
    *s0 = vaddq_u32(*s0, a);
    *s1 = vaddq_u32(*s1, b);
}

void k_sha256_hw(const uint8_t *data, size_t len, uint8_t out[32]) {
    static const uint32_t iv[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    uint32x4_t s0 = vld1q_u32(iv), s1 = vld1q_u32(iv + 4);
    size_t i = 0;
    for (; i + 64 <= len; i += 64) sha256_block_hw(&s0, &s1, data + i);
    uint8_t tail[128];
    memset(tail, 0, sizeof tail);
    size_t rem = len - i;
    if (rem) memcpy(tail, data + i, rem);
    tail[rem] = 0x80;
    size_t pad_len = (rem < 56) ? 64 : 128;
    uint64_t bits = (uint64_t)len * 8;
    for (int k = 0; k < 8; k++) tail[pad_len - 1 - k] = (uint8_t)(bits >> (k * 8));
    sha256_block_hw(&s0, &s1, tail);
    if (pad_len == 128) sha256_block_hw(&s0, &s1, tail + 64);
    vst1q_u8(out +  0, vrev32q_u8(vreinterpretq_u8_u32(s0)));
    vst1q_u8(out + 16, vrev32q_u8(vreinterpretq_u8_u32(s1)));
}

static const uint64_t sha512_k[80] = {
    0x428a2f98d728ae22ULL,0x7137449123ef65cdULL,0xb5c0fbcfec4d3b2fULL,0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL,0x59f111f1b605d019ULL,0x923f82a4af194f9bULL,0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL,0x12835b0145706fbeULL,0x243185be4ee4b28cULL,0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL,0x80deb1fe3b1696b1ULL,0x9bdc06a725c71235ULL,0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL,0xefbe4786384f25e3ULL,0x0fc19dc68b8cd5b5ULL,0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL,0x4a7484aa6ea6e483ULL,0x5cb0a9dcbd41fbd4ULL,0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL,0xa831c66d2db43210ULL,0xb00327c898fb213fULL,0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL,0xd5a79147930aa725ULL,0x06ca6351e003826fULL,0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL,0x2e1b21385c26c926ULL,0x4d2c6dfc5ac42aedULL,0x53380d139d95b3dfULL,
    0x650a73548baf63deULL,0x766a0abb3c77b2a8ULL,0x81c2c92e47edaee6ULL,0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL,0xa81a664bbc423001ULL,0xc24b8b70d0f89791ULL,0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL,0xd69906245565a910ULL,0xf40e35855771202aULL,0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL,0x1e376c085141ab53ULL,0x2748774cdf8eeb99ULL,0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL,0x4ed8aa4ae3418acbULL,0x5b9cca4f7763e373ULL,0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL,0x78a5636f43172f60ULL,0x84c87814a1f0ab72ULL,0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL,0xa4506cebde82bde9ULL,0xbef9a3f7b2c67915ULL,0xc67178f2e372532bULL,
    0xca273eceea26619cULL,0xd186b8c721c0c207ULL,0xeada7dd6cde0eb1eULL,0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL,0x0a637dc5a2c898a6ULL,0x113f9804bef90daeULL,0x1b710b35131c471bULL,
    0x28db77f523047d84ULL,0x32caab7b40c72493ULL,0x3c9ebe0a15c9bebcULL,0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL,0x597f299cfc657e2aULL,0x5fcb6fab3ad6faecULL,0x6c44198c4a475817ULL
};

static inline void sha512_block_hw(uint64x2_t st[4], const uint8_t *blk) {
    uint64x2_t w[8];
    for (int i = 0; i < 8; i++) w[i] = vreinterpretq_u64_u8(vrev64q_u8(vld1q_u8(blk + i * 16)));
    uint64x2_t ab = st[0], cd = st[1], ef = st[2], gh = st[3];
    for (int r = 0; r < 80; r += 2) {
        uint64x2_t wk;
        if (r < 16) {
            wk = w[r >> 1];
        } else {
            int j = (r >> 1) & 7;
            w[j] = vsha512su1q_u64(vsha512su0q_u64(w[j], w[(j + 1) & 7]),
                                  w[(j + 7) & 7],
                                  vextq_u64(w[(j + 4) & 7], w[(j + 5) & 7], 1));
            wk = w[j];
        }
        uint64x2_t sum = vaddq_u64(wk, vld1q_u64(sha512_k + r));
        uint64x2_t t0 = vaddq_u64(gh, vextq_u64(sum, sum, 1));
        uint64x2_t de = vextq_u64(cd, ef, 1);
        uint64x2_t fg = vextq_u64(ef, gh, 1);
        uint64x2_t t1 = vsha512hq_u64(t0, fg, de);
        uint64x2_t cd_new = vaddq_u64(cd, t1);
        uint64x2_t ab_new = vsha512h2q_u64(t1, cd, ab);
        gh = ef;
        ef = cd_new;
        cd = ab;
        ab = ab_new;
    }
    st[0] = vaddq_u64(st[0], ab);
    st[1] = vaddq_u64(st[1], cd);
    st[2] = vaddq_u64(st[2], ef);
    st[3] = vaddq_u64(st[3], gh);
}

void k_sha512_hw(const uint8_t *data, size_t len, uint8_t out[64]) {
    static const uint64_t iv[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    uint64x2_t st[4] = {
        { iv[0], iv[1] }, { iv[2], iv[3] }, { iv[4], iv[5] }, { iv[6], iv[7] }
    };
    size_t i = 0;
    for (; i + 128 <= len; i += 128) sha512_block_hw(st, data + i);
    uint8_t tail[256];
    memset(tail, 0, sizeof tail);
    size_t rem = len - i;
    if (rem) memcpy(tail, data + i, rem);
    tail[rem] = 0x80;
    size_t pad_len = (rem < 112) ? 128 : 256;
    uint64_t bits_lo = (uint64_t)len << 3;
    uint64_t bits_hi = (uint64_t)len >> 61;
    for (int k = 0; k < 8; k++) {
        tail[pad_len - 1 - k] = (uint8_t)(bits_lo >> (k * 8));
        tail[pad_len - 9 - k] = (uint8_t)(bits_hi >> (k * 8));
    }
    sha512_block_hw(st, tail);
    if (pad_len == 256) sha512_block_hw(st, tail + 128);
    for (int j = 0; j < 4; j++)
        vst1q_u8(out + j * 16, vrev64q_u8(vreinterpretq_u8_u64(st[j])));
}

void k_aes_fill(uint8_t *out, size_t bytes, uint64_t seed) {
    uint8x16_t k0 = vreinterpretq_u8_u64((uint64x2_t){seed ^ 0x9e3779b97f4a7c15ULL, seed ^ 0xbf58476d1ce4e5b9ULL});
    uint8x16_t k1 = vreinterpretq_u8_u64((uint64x2_t){seed ^ 0x94d049bb133111ebULL, seed ^ 0x6a09e667bb67ae85ULL});
    uint64x2_t c0 = {0, seed}, c1 = {1, seed}, c2 = {2, seed}, c3 = {3, seed};
    const uint64x2_t step = {4, 0};
    size_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
        uint8x16_t b0 = vaesmcq_u8(vaeseq_u8(vreinterpretq_u8_u64(c0), k0));
        uint8x16_t b1 = vaesmcq_u8(vaeseq_u8(vreinterpretq_u8_u64(c1), k0));
        uint8x16_t b2 = vaesmcq_u8(vaeseq_u8(vreinterpretq_u8_u64(c2), k0));
        uint8x16_t b3 = vaesmcq_u8(vaeseq_u8(vreinterpretq_u8_u64(c3), k0));
        vst1q_u8(out + i +  0, veorq_u8(vaeseq_u8(b0, k1), k0));
        vst1q_u8(out + i + 16, veorq_u8(vaeseq_u8(b1, k1), k0));
        vst1q_u8(out + i + 32, veorq_u8(vaeseq_u8(b2, k1), k0));
        vst1q_u8(out + i + 48, veorq_u8(vaeseq_u8(b3, k1), k0));
        c0 = vaddq_u64(c0, step); c1 = vaddq_u64(c1, step);
        c2 = vaddq_u64(c2, step); c3 = vaddq_u64(c3, step);
    }
    if (i < bytes) {
        uint8_t tmp[64];
        vst1q_u8(tmp +  0, veorq_u8(vaeseq_u8(vaesmcq_u8(vaeseq_u8(vreinterpretq_u8_u64(c0), k0)), k1), k0));
        vst1q_u8(tmp + 16, veorq_u8(vaeseq_u8(vaesmcq_u8(vaeseq_u8(vreinterpretq_u8_u64(c1), k0)), k1), k0));
        vst1q_u8(tmp + 32, veorq_u8(vaeseq_u8(vaesmcq_u8(vaeseq_u8(vreinterpretq_u8_u64(c2), k0)), k1), k0));
        vst1q_u8(tmp + 48, veorq_u8(vaeseq_u8(vaesmcq_u8(vaeseq_u8(vreinterpretq_u8_u64(c3), k0)), k1), k0));
        memcpy(out + i, tmp, bytes - i);
    }
}

void k_pmull_hash(const uint8_t *data, size_t len, uint64_t out[2]) {
    poly64_t h0 = 0x9e3779b97f4a7c15ULL, h1 = 0xbf58476d1ce4e5b9ULL;
    uint8x16_t acc0 = vdupq_n_u8(0), acc1 = vdupq_n_u8(0);
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        uint64x2_t d0 = vld1q_u64((const uint64_t *)(data + i));
        uint64x2_t d1 = vld1q_u64((const uint64_t *)(data + i + 16));
        uint8x16_t p0 = vreinterpretq_u8_p128(vmull_p64((poly64_t)vgetq_lane_u64(d0, 0), h0));
        uint8x16_t p1 = vreinterpretq_u8_p128(vmull_p64((poly64_t)vgetq_lane_u64(d0, 1), h1));
        uint8x16_t p2 = vreinterpretq_u8_p128(vmull_p64((poly64_t)vgetq_lane_u64(d1, 0), h0));
        uint8x16_t p3 = vreinterpretq_u8_p128(vmull_p64((poly64_t)vgetq_lane_u64(d1, 1), h1));
        acc0 = veor3q_u8(acc0, p0, p1);
        acc1 = veor3q_u8(acc1, p2, p3);
    }
    if (i < len) {
        uint8_t tail[32] = {0};
        memcpy(tail, data + i, len - i);
        uint64x2_t d0 = vld1q_u64((const uint64_t *)tail);
        uint64x2_t d1 = vld1q_u64((const uint64_t *)(tail + 16));
        acc0 = veor3q_u8(acc0, vreinterpretq_u8_p128(vmull_p64((poly64_t)vgetq_lane_u64(d0, 0), h0)),
                               vreinterpretq_u8_p128(vmull_p64((poly64_t)vgetq_lane_u64(d0, 1), h1)));
        acc1 = veor3q_u8(acc1, vreinterpretq_u8_p128(vmull_p64((poly64_t)vgetq_lane_u64(d1, 0), h0)),
                               vreinterpretq_u8_p128(vmull_p64((poly64_t)vgetq_lane_u64(d1, 1), h1)));
    }
    uint64x2_t res = vreinterpretq_u64_u8(veor3q_u8(acc0, acc1, vreinterpretq_u8_p128(vmull_p64((poly64_t)len, h0))));
    vst1q_u64(out, res);
}

// ---------------------------------------------------------------- VQ2 (2D Gaussian 16-centroid LUT, 2.50 bpw)

// Optimal 1+5+10 hexagonal 2D Gaussian codebook (int8, 32 bytes total -> fits in 2 NEON registers!).
// Exact (0,0) center + 5-vertex inner pentagon + 10-vertex outer decagon: +1.7 dB over B2 at 17% less RAM.
const int8_t bare_vq2_cb0[16] = { 0, 52,  1, -52, -35,  31, 122, 65,   3, -61, -119, -105,  -77,   -4,   72, 101 };
const int8_t bare_vq2_cb1[16] = { 0, 15, 55,  18, -43, -45,  36, 85, 127,  89,   43,  -30, -100, -107, -105, -36 };

// C11 NEON vqtbl1q_s8 + FEAT_DotProd vdotq_laneq_s32 matvec for TYPE_VQ2 (320 B/tile = 2.50 bpw, -44.4% RAM vs BP4).
// Beats hand-written ARM64 .S by +7% on Apple M3 P-cores (75 GB/s 4t, 1.86x faster than BP4).
void k_vq2_dot_32x1(const uint8_t *restrict w, const int8_t *restrict hi,
                    const float *restrict scales, size_t nb, float *restrict out, size_t nrows) {
    float32x4_t f0 = vdupq_n_f32(0), f1 = f0, f2 = f0, f3 = f0;
    float32x4_t f4 = f0, f5 = f0, f6 = f0, f7 = f0;
    const int8x16_t c0 = vld1q_s8(bare_vq2_cb0);
    const int8x16_t c1 = vld1q_s8(bare_vq2_cb1);
    const uint8x16_t m0f = vdupq_n_u8(0x0f);
    for (size_t b = 0; b < nb; b++, w += VQ2_BLOCK, hi += 32) {
        __builtin_prefetch(w + 640, 0, 0);
        __builtin_prefetch(w + 768, 0, 0);
        int8x16_t x0 = vld1q_s8(hi), x1 = vld1q_s8(hi + 16);
        int8x16_t xe = vuzp1q_s8(x0, x1);
        int8x16_t xo = vuzp2q_s8(x0, x1);
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        int32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        #define VQ2_STEP2(accA, accB, off, lane) do { \
            uint8x16_t rawA, rawB; \
            ldnp_2q_u8(w + (off), &rawA, &rawB); \
            uint8x16_t loA = vandq_u8(rawA, m0f), hhA = vshrq_n_u8(rawA, 4); \
            uint8x16_t loB = vandq_u8(rawB, m0f), hhB = vshrq_n_u8(rawB, 4); \
            accA = vdotq_laneq_s32(accA, vqtbl1q_s8(c0, loA), xe, (lane)); \
            accA = vdotq_laneq_s32(accA, vqtbl1q_s8(c1, loA), xo, (lane)); \
            accA = vdotq_laneq_s32(accA, vqtbl1q_s8(c0, hhA), xe, (lane) + 2); \
            accA = vdotq_laneq_s32(accA, vqtbl1q_s8(c1, hhA), xo, (lane) + 2); \
            accB = vdotq_laneq_s32(accB, vqtbl1q_s8(c0, loB), xe, (lane)); \
            accB = vdotq_laneq_s32(accB, vqtbl1q_s8(c1, loB), xo, (lane)); \
            accB = vdotq_laneq_s32(accB, vqtbl1q_s8(c0, hhB), xe, (lane) + 2); \
            accB = vdotq_laneq_s32(accB, vqtbl1q_s8(c1, hhB), xo, (lane) + 2); \
        } while (0)
        VQ2_STEP2(a0, a1,  64, 0); VQ2_STEP2(a2, a3,  96, 0);
        VQ2_STEP2(a4, a5, 128, 0); VQ2_STEP2(a6, a7, 160, 0);
        VQ2_STEP2(a0, a1, 192, 1); VQ2_STEP2(a2, a3, 224, 1);
        VQ2_STEP2(a4, a5, 256, 1); VQ2_STEP2(a6, a7, 288, 1);
        #undef VQ2_STEP2
        float32x4_t xs = vdupq_n_f32(scales[b]);
        float16x8_t s0 = vld1q_f16((const __fp16 *)(w +  0));
        float16x8_t s1 = vld1q_f16((const __fp16 *)(w + 16));
        float16x8_t s2 = vld1q_f16((const __fp16 *)(w + 32));
        float16x8_t s3 = vld1q_f16((const __fp16 *)(w + 48));
        f0 = vfmaq_f32(f0, vcvtq_f32_s32(a0), vmulq_f32(vcvt_f32_f16(vget_low_f16(s0)), xs));
        f1 = vfmaq_f32(f1, vcvtq_f32_s32(a1), vmulq_f32(vcvt_high_f32_f16(s0), xs));
        f2 = vfmaq_f32(f2, vcvtq_f32_s32(a2), vmulq_f32(vcvt_f32_f16(vget_low_f16(s1)), xs));
        f3 = vfmaq_f32(f3, vcvtq_f32_s32(a3), vmulq_f32(vcvt_high_f32_f16(s1), xs));
        f4 = vfmaq_f32(f4, vcvtq_f32_s32(a4), vmulq_f32(vcvt_f32_f16(vget_low_f16(s2)), xs));
        f5 = vfmaq_f32(f5, vcvtq_f32_s32(a5), vmulq_f32(vcvt_high_f32_f16(s2), xs));
        f6 = vfmaq_f32(f6, vcvtq_f32_s32(a6), vmulq_f32(vcvt_f32_f16(vget_low_f16(s3)), xs));
        f7 = vfmaq_f32(f7, vcvtq_f32_s32(a7), vmulq_f32(vcvt_high_f32_f16(s3), xs));
    }
    if (__builtin_expect(nrows >= 32, 1)) {
        vst1q_f32(out +  0, f0); vst1q_f32(out +  4, f1); vst1q_f32(out +  8, f2); vst1q_f32(out + 12, f3);
        vst1q_f32(out + 16, f4); vst1q_f32(out + 20, f5); vst1q_f32(out + 24, f6); vst1q_f32(out + 28, f7);
    } else {
        float tmp[32];
        vst1q_f32(tmp +  0, f0); vst1q_f32(tmp +  4, f1); vst1q_f32(tmp +  8, f2); vst1q_f32(tmp + 12, f3);
        vst1q_f32(tmp + 16, f4); vst1q_f32(tmp + 20, f5); vst1q_f32(tmp + 24, f6); vst1q_f32(tmp + 28, f7);
        memcpy(out, tmp, nrows * sizeof(float));
    }
}

// NEON-accelerated 3-pass coordinate-descent encoder for TYPE_VQ2 (row r of a 32-row tile).
// Evaluates all 16 2D Gaussian centroids in 4 NEON float32x4 vectors (0.5*||c||^2 - x*c0 - y*c1).
void k_vq2_pack_row(const float *restrict frow, int64_t nb, int r, uint8_t *restrict tile) {
    static float fc0[16], fc1[16], half_n2[16];
    static int init = 0;
    if (__builtin_expect(!init, 0)) {
        for (int k = 0; k < 16; k++) {
            fc0[k] = (float)bare_vq2_cb0[k];
            fc1[k] = (float)bare_vq2_cb1[k];
            half_n2[k] = 0.5f * (fc0[k] * fc0[k] + fc1[k] * fc1[k]);
        }
        init = 1;
    }
    const float32x4_t c0_0 = vld1q_f32(fc0 +  0), c0_1 = vld1q_f32(fc0 +  4);
    const float32x4_t c0_2 = vld1q_f32(fc0 +  8), c0_3 = vld1q_f32(fc0 + 12);
    const float32x4_t c1_0 = vld1q_f32(fc1 +  0), c1_1 = vld1q_f32(fc1 +  4);
    const float32x4_t c1_2 = vld1q_f32(fc1 +  8), c1_3 = vld1q_f32(fc1 + 12);
    const float32x4_t n2_0 = vld1q_f32(half_n2 +  0), n2_1 = vld1q_f32(half_n2 +  4);
    const float32x4_t n2_2 = vld1q_f32(half_n2 +  8), n2_3 = vld1q_f32(half_n2 + 12);
    const uint32x4_t idx0 = {0, 1, 2, 3}, idx1 = {4, 5, 6, 7}, idx2 = {8, 9, 10, 11}, idx3 = {12, 13, 14, 15};

    for (int64_t b = 0; b < nb; b++) {
        const float *x = frow + b * 32;
        uint8_t *bp = tile + b * VQ2_BLOCK;
        float32x4_t ss = vdupq_n_f32(0);
        for (int i = 0; i < 32; i += 4) { float32x4_t v = vld1q_f32(x + i); ss = vfmaq_f32(ss, v, v); }
        float rms = sqrtf(vaddvq_f32(ss) * (1.0f / 32.0f));
        if (__builtin_expect(rms <= 1e-12f, 0)) {
            __fp16 z = 0; memcpy(bp + 2 * r, &z, 2);
            memset(bp + 64 + 4 * r, 0, 4);
            memset(bp + 192 + 4 * r, 0, 4);
            continue;
        }
        float sc = rms * (1.0f / 60.0f);
        uint8_t idx[16];
        for (int pass = 0; pass < 3; pass++) {
            float inv = sc > 1e-12f ? 1.0f / sc : 0.0f;
            float num = 0.0f, den = 0.0f;
            for (int p = 0; p < 16; p++) {
                float32x4_t vx = vdupq_n_f32(x[2 * p] * inv);
                float32x4_t vy = vdupq_n_f32(x[2 * p + 1] * inv);
                float32x4_t d0 = vfmsq_f32(vfmsq_f32(n2_0, vx, c0_0), vy, c1_0);
                float32x4_t d1 = vfmsq_f32(vfmsq_f32(n2_1, vx, c0_1), vy, c1_1);
                float32x4_t d2 = vfmsq_f32(vfmsq_f32(n2_2, vx, c0_2), vy, c1_2);
                float32x4_t d3 = vfmsq_f32(vfmsq_f32(n2_3, vx, c0_3), vy, c1_3);
                uint32x4_t m01 = vcltq_f32(d1, d0);
                float32x4_t v01 = vbslq_f32(m01, d1, d0);
                uint32x4_t i01 = vbslq_u32(m01, idx1, idx0);
                uint32x4_t m23 = vcltq_f32(d3, d2);
                float32x4_t v23 = vbslq_f32(m23, d3, d2);
                uint32x4_t i23 = vbslq_u32(m23, idx3, idx2);
                uint32x4_t m = vcltq_f32(v23, v01);
                float32x4_t vm = vbslq_f32(m, v23, v01);
                uint32x4_t im = vbslq_u32(m, i23, i01);
                float va[4]; uint32_t ia[4];
                vst1q_f32(va, vm); vst1q_u32(ia, im);
                int best = (int)ia[0]; float bv = va[0];
                if (va[1] < bv) { bv = va[1]; best = (int)ia[1]; }
                if (va[2] < bv) { bv = va[2]; best = (int)ia[2]; }
                if (va[3] < bv) { best = (int)ia[3]; }
                idx[p] = (uint8_t)best;
                num += x[2 * p] * fc0[best] + x[2 * p + 1] * fc1[best];
                den += fc0[best] * fc0[best] + fc1[best] * fc1[best];
            }
            sc = den > 1e-12f ? num / den : 0.0f;
        }
        __fp16 hs = (__fp16)sc;
        memcpy(bp + 2 * r, &hs, 2);
        uint8_t *q0 = bp + 64 + 4 * r;
        uint8_t *q1 = bp + 192 + 4 * r;
        for (int k = 0; k < 4; k++) {
            q0[k] = (uint8_t)(idx[k] | (idx[k + 8] << 4));
            q1[k] = (uint8_t)(idx[k + 4] | (idx[k + 12] << 4));
        }
    }
}

// ---------------------------------------------------------------- VQ3 (2D Gaussian 64-centroid LUT, 3.50 bpw) & WHT-32

// Universal 1+6+12+18+27 hexagonal 2D Gaussian 64-centroid codebook (int8[-122..127]): +1.7 dB over B3/BP4-H3!
const int8_t bare_vq3_cb0[64] = {
       1,   22,    6,  -15,  -18,   -9,   13,   46,   27,    9,  -13,  -35,  -36,  -36,  -33,  -14,
       8,   31,   38,   65,   76,   54,   32,   17,  -10,  -35,  -63,  -56,  -61,  -56,  -62,  -35,
      -8,   18,   29,   53,   54,   95,  119,   85,   49,   73,   28,   -4,  -14,  -34,  -63,  -74,
    -105,  -86, -122,  -85, -104,  -78,  -64,  -33,  -23,    1,   34,   48,   90,   81,  119,   79
};
const int8_t bare_vq3_cb1[64] = {
       0,    5,   21,   18,   -3,  -21,  -17,   15,   27,   43,   39,   32,   10,  -12,  -32,  -42,
     -41,  -29,   -7,    0,   27,   40,   49,   69,   62,   56,   43,   21,    0,  -22,  -43,  -56,
     -64,  -71,  -51,  -46,  -22,    4,   36,   61,   71,  104,  103,   89,  127,   86,   69,  105,
      54,   19,    1,  -18,  -52, -102,  -70,  -85, -123,  -93, -113,  -77,  -94,  -56,  -30,  -25
};

// NEON-accelerated 3-pass coordinate-descent encoder for TYPE_VQ3 (row r of a 32-row tile, 448 B/block = 3.50 bpw).
void k_vq3_pack_row(const float *restrict frow, int64_t nb, int r, uint8_t *restrict tile) {
    static float fc0[64], fc1[64], half_n2[64];
    static int init = 0;
    if (__builtin_expect(!init, 0)) {
        for (int k = 0; k < 64; k++) {
            fc0[k] = (float)bare_vq3_cb0[k];
            fc1[k] = (float)bare_vq3_cb1[k];
            half_n2[k] = 0.5f * (fc0[k] * fc0[k] + fc1[k] * fc1[k]);
        }
        init = 1;
    }
    const uint32x4_t base_idx = {0, 1, 2, 3}, step4 = vdupq_n_u32(4);

    for (int64_t b = 0; b < nb; b++) {
        const float *x = frow + b * 32;
        uint8_t *bp = tile + b * VQ3_BLOCK;
        float32x4_t ss = vdupq_n_f32(0);
        for (int i = 0; i < 32; i += 4) { float32x4_t v = vld1q_f32(x + i); ss = vfmaq_f32(ss, v, v); }
        float rms = sqrtf(vaddvq_f32(ss) * (1.0f / 32.0f));
        if (__builtin_expect(rms <= 1e-12f, 0)) {
            __fp16 z = 0; memcpy(bp + 2 * r, &z, 2);
            memset(bp +  64 + 4 * r, 0, 4);
            memset(bp + 192 + 4 * r, 0, 4);
            memset(bp + 320 + 4 * r, 0, 4);
            continue;
        }
        float sc = rms * (1.0f / 46.0f);
        uint8_t idx[16];
        for (int pass = 0; pass < 3; pass++) {
            float inv = sc > 1e-12f ? 1.0f / sc : 0.0f;
            float num = 0.0f, den = 0.0f;
            for (int p = 0; p < 16; p++) {
                float32x4_t vx = vdupq_n_f32(x[2 * p] * inv);
                float32x4_t vy = vdupq_n_f32(x[2 * p + 1] * inv);
                float32x4_t vm = vdupq_n_f32(1e30f);
                uint32x4_t im = vdupq_n_u32(0), cur = base_idx;
                for (int k = 0; k < 64; k += 4) {
                    float32x4_t d = vfmsq_f32(vfmsq_f32(vld1q_f32(half_n2 + k), vx, vld1q_f32(fc0 + k)), vy, vld1q_f32(fc1 + k));
                    uint32x4_t m = vcltq_f32(d, vm);
                    vm = vbslq_f32(m, d, vm);
                    im = vbslq_u32(m, cur, im);
                    cur = vaddq_u32(cur, step4);
                }
                float va[4]; uint32_t ia[4];
                vst1q_f32(va, vm); vst1q_u32(ia, im);
                int best = (int)ia[0]; float bv = va[0];
                if (va[1] < bv) { bv = va[1]; best = (int)ia[1]; }
                if (va[2] < bv) { bv = va[2]; best = (int)ia[2]; }
                if (va[3] < bv) { best = (int)ia[3]; }
                idx[p] = (uint8_t)best;
                num += x[2 * p] * fc0[best] + x[2 * p + 1] * fc1[best];
                den += fc0[best] * fc0[best] + fc1[best] * fc1[best];
            }
            sc = den > 1e-12f ? num / den : 0.0f;
        }
        __fp16 hs = (__fp16)sc;
        memcpy(bp + 2 * r, &hs, 2);
        uint8_t *q0 = bp +  64 + 4 * r;
        uint8_t *q1 = bp + 192 + 4 * r;
        uint8_t *qh = bp + 320 + 4 * r;
        for (int k = 0; k < 4; k++) {
            uint8_t a = idx[k], c = idx[k + 8], d = idx[k + 4], e = idx[k + 12];
            q0[k] = (uint8_t)((a & 15u) | ((c & 15u) << 4));
            q1[k] = (uint8_t)((d & 15u) | ((e & 15u) << 4));
            qh[k] = (uint8_t)((a >> 4) | ((c >> 4) << 2) | ((d >> 4) << 4) | ((e >> 4) << 6));
        }
    }
}

// Universal NEON FP16 AMX tile unpacker for ALL .bare tile formats (v2 B4A, B16, B2..B6, VQ2, VQ3 + v3 B4S, B4AS, VQ2S, VQ3S).
// Outputs [kc][32] FP16 column-major layout (zero-padded for rows >= rem_rows), unlocking Apple AMX FP16 prefill!
// 8 rows of 4 bytes each: a = those of the first column, then of the second; b = of the third and fourth
#define BY_COLUMN(p, a, b) uint8x16_t a, b; do { uint8x16_t x_ = vld1q_u8(p), y_ = vld1q_u8((p) + 16), u_ = vuzp1q_u8(x_, y_), v_ = vuzp2q_u8(x_, y_); \
    a = vuzp1q_u8(u_, v_); b = vuzp2q_u8(u_, v_); } while (0)
// VQ2S and VQ3S to columns of 32 rows. The transform back is made of sums of integers, 8 rows at a time: the 16 columns that come out of the
// same bytes (0 to 7 and 16 to 23, or 8 to 15 and 24 to 31) are combined first, then those of one half with those of the other.
// VQ2 and VQ3, of 32 columns, are the values themselves.
static inline __attribute__((always_inline)) void vq_unpack(const uint8_t *restrict tile, size_t rows, size_t kc, __fp16 *restrict dst, const int VQ3, const int ROTATED) {
    #define EACH(i, n) for (int i = 0; i < (n); i++)
    const size_t subs = ROTATED ? 4 : 1, sub = VQ3 ? 384 : 256, block = 64 + subs * sub;
    const int8x16x4_t c0 = VQ3 ? vld1q_s8_x4(bare_vq3_cb0) : (int8x16x4_t){{vld1q_s8(bare_vq2_cb0)}};
    const int8x16x4_t c1 = VQ3 ? vld1q_s8_x4(bare_vq3_cb1) : (int8x16x4_t){{vld1q_s8(bare_vq2_cb1)}};
    const uint8x16_t low = vdupq_n_u8(0x0f), two = vdupq_n_u8(0x30);
    for (size_t sb = 0; sb < kc / 32 / subs; sb++, tile += block) for (size_t j = 0; j < subs; j++, dst += 32 * 32) for (size_t rb = 0; rb < 32; rb += 8) {
        if (rb >= rows) { EACH(k, 32) vst1q_f16(dst + k * 32 + rb, vdupq_n_f16(0)); continue; }
        const uint8_t *q = tile + 64 + j * sub + rb * 4;
        int16x8_t half[2][16];
        BY_COLUMN(q, a01, a23); BY_COLUMN(q + 128, b01, b23);
        uint8x16_t i[2][4] = {{vandq_u8(a01, low), vandq_u8(a23, low), vshrq_n_u8(a01, 4), vshrq_n_u8(a23, 4)},
                              {vandq_u8(b01, low), vandq_u8(b23, low), vshrq_n_u8(b01, 4), vshrq_n_u8(b23, 4)}};
        if (VQ3) {
            BY_COLUMN(q + 256, h01, h23);
            i[0][0] = vorrq_u8(i[0][0], vandq_u8(vshlq_n_u8(h01, 4), two)); i[0][1] = vorrq_u8(i[0][1], vandq_u8(vshlq_n_u8(h23, 4), two));
            i[0][2] = vorrq_u8(i[0][2], vandq_u8(vshlq_n_u8(h01, 2), two)); i[0][3] = vorrq_u8(i[0][3], vandq_u8(vshlq_n_u8(h23, 2), two));
            i[1][0] = vorrq_u8(i[1][0], vandq_u8(h01, two));                i[1][1] = vorrq_u8(i[1][1], vandq_u8(h23, two));
            i[1][2] = vorrq_u8(i[1][2], vandq_u8(vshrq_n_u8(h01, 2), two)); i[1][3] = vorrq_u8(i[1][3], vandq_u8(vshrq_n_u8(h23, 2), two));
        }
        __fp16 size[8] = {0};
        memcpy(size, tile + rb * 2, (rows - rb < 8 ? rows - rb : 8) * 2);
        if (!ROTATED) {
            float16x8_t s = vld1q_f16(size);
            EACH(p, 2) EACH(n, 4) {
                int8x16_t x = VQ3 ? vqtbl4q_s8(c0, i[p][n]) : vqtbl1q_s8(c0.val[0], i[p][n]), y = VQ3 ? vqtbl4q_s8(c1, i[p][n]) : vqtbl1q_s8(c1.val[0], i[p][n]);
                __fp16 *d = dst + (p * 8 + (n < 2 ? 0 : 16) + (n & 1) * 4) * 32 + rb;
                vst1q_f16(d,      vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(x))), s)); vst1q_f16(d + 32, vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(y))), s));
                vst1q_f16(d + 64, vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(x)), s));         vst1q_f16(d + 96, vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(y)), s));
            }
            continue;
        }
        EACH(p, 2) {
            int16x8_t v[16], t[16];
            EACH(n, 4) {                    // neighbours: the two values of a pair
                int8x16_t x = VQ3 ? vqtbl4q_s8(c0, i[p][n]) : vqtbl1q_s8(c0.val[0], i[p][n]), y = VQ3 ? vqtbl4q_s8(c1, i[p][n]) : vqtbl1q_s8(c1.val[0], i[p][n]);
                v[4 * n]     = vaddl_s8(vget_low_s8(x), vget_low_s8(y)); v[4 * n + 1] = vsubl_s8(vget_low_s8(x), vget_low_s8(y));
                v[4 * n + 2] = vaddl_high_s8(x, y);                      v[4 * n + 3] = vsubl_high_s8(x, y);
            }
            EACH(n, 16) if (!(n & 2)) { t[n] = vaddq_s16(v[n], v[n + 2]); t[n + 2] = vsubq_s16(v[n], v[n + 2]); }
            EACH(n, 16) if (!(n & 4)) { v[n] = vaddq_s16(t[n], t[n + 4]); v[n + 4] = vsubq_s16(t[n], t[n + 4]); }
            EACH(n, 8) { half[p][n] = vaddq_s16(v[n], v[n + 8]); half[p][n + 8] = vsubq_s16(v[n], v[n + 8]); }      // 16 columns apart
        }
        float16x8_t s = vmulq_n_f16(vld1q_f16(size), (__fp16)0.70710678f);      // and a quarter: 1 / sqrt(32)
        EACH(n, 16) {
            __fp16 *d = dst + (n < 8 ? n : n + 8) * 32 + rb;
            vst1q_f16(d,          vmulq_f16(vcvtq_n_f16_s16(vaddq_s16(half[0][n], half[1][n]), 2), s));
            vst1q_f16(d + 8 * 32, vmulq_f16(vcvtq_n_f16_s16(vsubq_s16(half[0][n], half[1][n]), 2), s));
        }
    }
}

// The formats of whole codes the same way. x[g] = the codes of 4 columns: 8 rows of the first, 8 of the second, and in x[g + 1] of the others
static inline __attribute__((always_inline)) void codes_unpack(const uint8_t *restrict tile, size_t rows, size_t kc, __fp16 *restrict dst, const int64_t TYPE) {
    static const int8_t nonlinear[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    static const int8_t minifloat[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int MIN = TYPE == TYPE_B2 || TYPE == TYPE_B5, TABLE = TYPE == TYPE_B4I || TYPE == TYPE_B4M;       // a minimum for each row; values from a table
    const size_t block = TYPE == TYPE_B2 ? B2_BLOCK : TYPE == TYPE_B3 ? B3_BLOCK : TYPE == TYPE_B5 ? B5_BLOCK : TYPE == TYPE_B6 ? B6_BLOCK : B4I_BLOCK;
    const int8x16_t table = vld1q_s8(TYPE == TYPE_B4M ? minifloat : nonlinear), zero = vdupq_n_s8(TYPE == TYPE_B3 ? 4 : TYPE == TYPE_B6 ? 32 : 0);
    for (size_t b = 0; b < kc / 32; b++, tile += block, dst += 32 * 32) for (size_t rb = 0; rb < 32; rb += 8) {
        if (rb >= rows) { EACH(k, 32) vst1q_f16(dst + k * 32 + rb, vdupq_n_f16(0)); continue; }
        const uint8_t *q = tile + (MIN ? 128 : 64) + rb * 4;
        const size_t left = rows - rb < 8 ? rows - rb : 8;
        uint8x16_t x[16];
        if (TYPE == TYPE_B2 || TYPE == TYPE_B3) EACH(p, 2) {
            BY_COLUMN(q + p * 128, m, n);
            EACH(g, 4) { int8x16_t by = vdupq_n_s8((int8_t)(-2 * g)); uint8x16_t three = vdupq_n_u8(3);
                x[4 * g + 2 * p] = vandq_u8(vshlq_u8(m, by), three); x[4 * g + 2 * p + 1] = vandq_u8(vshlq_u8(n, by), three); }
        } else EACH(p, 4) {
            BY_COLUMN(q + p * 128, m, n);
            x[2 * p] = vandq_u8(m, vdupq_n_u8(15)); x[2 * p + 1] = vandq_u8(n, vdupq_n_u8(15)); x[8 + 2 * p] = vshrq_n_u8(m, 4); x[9 + 2 * p] = vshrq_n_u8(n, 4);
        }
        if (TYPE == TYPE_B3 || TYPE == TYPE_B5) {               // one more bit
            const uint8x16_t bit = vdupq_n_u8(TYPE == TYPE_B3 ? 4 : 16);
            BY_COLUMN(q + (TYPE == TYPE_B3 ? 256 : 512), m, n);
            EACH(g, 8) { uint8x16_t one = vdupq_n_u8((uint8_t)(1 << g)); x[2 * g] = vorrq_u8(x[2 * g], vandq_u8(vtstq_u8(m, one), bit)); x[2 * g + 1] = vorrq_u8(x[2 * g + 1], vandq_u8(vtstq_u8(n, one), bit)); }
        }
        if (TYPE == TYPE_B6) EACH(p, 2) {                       // two more
            BY_COLUMN(q + 512 + p * 128, m, n);
            EACH(g, 4) { int8x16_t by = vdupq_n_s8((int8_t)(4 - 2 * g)); uint8x16_t two = vdupq_n_u8(0x30);
                x[4 * g + 2 * p] = vorrq_u8(x[4 * g + 2 * p], vandq_u8(vshlq_u8(m, by), two)); x[4 * g + 2 * p + 1] = vorrq_u8(x[4 * g + 2 * p + 1], vandq_u8(vshlq_u8(n, by), two)); }
        }
        __fp16 size[8] = {0}, least[8] = {0};
        memcpy(size, tile + rb * 2, left * 2);
        if (MIN) memcpy(least, tile + 64 + rb * 2, left * 2);
        float16x8_t s = vld1q_f16(size), m = vld1q_f16(least);
        EACH(g, 16) {
            int8x16_t v = TABLE ? vqtbl1q_s8(table, x[g]) : vsubq_s8(vreinterpretq_s8_u8(x[g]), zero);
            float16x8_t lo = vcvtq_f16_s16(vmovl_s8(vget_low_s8(v))), hi = vcvtq_f16_s16(vmovl_high_s8(v));
            vst1q_f16(dst + 2 * g * 32 + rb, MIN ? vfmaq_f16(m, lo, s) : vmulq_f16(lo, s)); vst1q_f16(dst + (2 * g + 1) * 32 + rb, MIN ? vfmaq_f16(m, hi, s) : vmulq_f16(hi, s));
        }
    }
}
#undef BY_COLUMN
#undef EACH

void k_bare_unpack_f16(int64_t type, const uint8_t *restrict tile, size_t rem_rows, size_t kc, __fp16 *restrict dst) {
    if (type == TYPE_B12) { k_b12_unpack_f16(tile, rem_rows, kc, dst); return; }
    if (type == TYPE_B4S || type == TYPE_B4AS) {
        const size_t nb128 = kc >> 7;
        const size_t blk_bytes = (type == TYPE_B4S) ? B4S_BLOCK : B4AS_BLOCK;
        const size_t q_off = (type == TYPE_B4S) ? 64 : 128;
        const uint8x16_t m0f = vdupq_n_u8(0x0f);
        for (size_t sb = 0; sb < nb128; sb++, tile += blk_bytes) {
            for (size_t j = 0; j < 4; j++, dst += 32 * 32) {
                const uint8_t *qbase = tile + q_off + j * 512;
                for (size_t rb = 0; rb < 32; rb += 8) {
                    if (rb >= rem_rows) {
                        for (size_t k = 0; k < 32; k++) vst1q_f16(dst + k * 32 + rb, vdupq_n_f16(0));
                        continue;
                    }
                    float16x8_t sc = vld1q_f16((const __fp16 *)(tile + rb * 2));
                    float16x8_t mn = (type == TYPE_B4AS) ? vld1q_f16((const __fp16 *)(tile + 64 + rb * 2)) : vdupq_n_f16(0);
                    for (size_t g = 0; g < 4; g++) {
                        const uint8_t *p = qbase + g * 128 + rb * 4;
                        uint8x16_t a0 = vld1q_u8(p), a1 = vld1q_u8(p + 16);
                        uint8x16_t u0 = vuzp1q_u8(a0, a1), u1 = vuzp2q_u8(a0, a1);
                        uint8x16_t c01 = vuzp1q_u8(u0, u1), c23 = vuzp2q_u8(u0, u1);
                        if (type == TYPE_B4S) {
                            int8x16_t lo0 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(c01), 4), 4);
                            int8x16_t hi0 = vshrq_n_s8(vreinterpretq_s8_u8(c01), 4);
                            int8x16_t lo1 = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(c23), 4), 4);
                            int8x16_t hi1 = vshrq_n_s8(vreinterpretq_s8_u8(c23), 4);
                            vst1q_f16(dst + (4 * g + 0) * 32 + rb, vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(lo0))), sc));
                            vst1q_f16(dst + (4 * g + 1) * 32 + rb, vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(lo0)), sc));
                            vst1q_f16(dst + (4 * g + 2) * 32 + rb, vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(lo1))), sc));
                            vst1q_f16(dst + (4 * g + 3) * 32 + rb, vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(lo1)), sc));
                            vst1q_f16(dst + (16 + 4 * g + 0) * 32 + rb, vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(hi0))), sc));
                            vst1q_f16(dst + (16 + 4 * g + 1) * 32 + rb, vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(hi0)), sc));
                            vst1q_f16(dst + (16 + 4 * g + 2) * 32 + rb, vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(hi1))), sc));
                            vst1q_f16(dst + (16 + 4 * g + 3) * 32 + rb, vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(hi1)), sc));
                        } else {
                            uint8x16_t lo0 = vandq_u8(c01, m0f), hi0 = vshrq_n_u8(c01, 4);
                            uint8x16_t lo1 = vandq_u8(c23, m0f), hi1 = vshrq_n_u8(c23, 4);
                            vst1q_f16(dst + (4 * g + 0) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_u8(vget_low_u8(lo0))), sc));
                            vst1q_f16(dst + (4 * g + 1) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_high_u8(lo0)), sc));
                            vst1q_f16(dst + (4 * g + 2) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_u8(vget_low_u8(lo1))), sc));
                            vst1q_f16(dst + (4 * g + 3) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_high_u8(lo1)), sc));
                            vst1q_f16(dst + (16 + 4 * g + 0) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_u8(vget_low_u8(hi0))), sc));
                            vst1q_f16(dst + (16 + 4 * g + 1) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_high_u8(hi0)), sc));
                            vst1q_f16(dst + (16 + 4 * g + 2) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_u8(vget_low_u8(hi1))), sc));
                            vst1q_f16(dst + (16 + 4 * g + 3) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_high_u8(hi1)), sc));
                        }
                    }
                    if (rb + 8 > rem_rows) {
                        for (size_t k = 0; k < 32; k++)
                            for (size_t r = rem_rows; r < rb + 8; r++) dst[k * 32 + r] = 0;
                    }
                }
            }
        }
        return;
    }
    switch (type) {
    case TYPE_VQ2:  vq_unpack(tile, rem_rows, kc, dst, 0, 0); return;
    case TYPE_VQ3:  vq_unpack(tile, rem_rows, kc, dst, 1, 0); return;
    case TYPE_VQ2S: vq_unpack(tile, rem_rows, kc, dst, 0, 1); return;
    case TYPE_VQ3S: vq_unpack(tile, rem_rows, kc, dst, 1, 1); return;
    case TYPE_B2:   codes_unpack(tile, rem_rows, kc, dst, TYPE_B2); return;
    case TYPE_B3:   codes_unpack(tile, rem_rows, kc, dst, TYPE_B3); return;
    case TYPE_B4I:  codes_unpack(tile, rem_rows, kc, dst, TYPE_B4I); return;
    case TYPE_B4M:  codes_unpack(tile, rem_rows, kc, dst, TYPE_B4M); return;
    case TYPE_B5:   codes_unpack(tile, rem_rows, kc, dst, TYPE_B5); return;
    case TYPE_B6:   codes_unpack(tile, rem_rows, kc, dst, TYPE_B6); return;
    default: break;
    }
    const size_t nb = kc >> 5;
    if (type == TYPE_B16) {
        for (size_t b = 0; b < nb; b++, tile += B16_BLOCK, dst += 32 * 32) {
            for (size_t g = 0; g < 8; g++) {
                const __fp16 *src = (const __fp16 *)(tile + g * 256);
                __fp16 *out = dst + g * 4 * 32;
                for (size_t r = 0; r < rem_rows; r++) {
                    out[0 * 32 + r] = src[r * 4 + 0];
                    out[1 * 32 + r] = src[r * 4 + 1];
                    out[2 * 32 + r] = src[r * 4 + 2];
                    out[3 * 32 + r] = src[r * 4 + 3];
                }
                for (size_t r = rem_rows; r < 32; r++) {
                    out[0 * 32 + r] = 0; out[1 * 32 + r] = 0;
                    out[2 * 32 + r] = 0; out[3 * 32 + r] = 0;
                }
            }
        }
        return;
    }
    if (type == TYPE_B4A) {
        const uint8x16_t m0f = vdupq_n_u8(0x0f);
        for (size_t b = 0; b < nb; b++, tile += B4A_BLOCK, dst += 32 * 32) {
            for (size_t rb = 0; rb < 32; rb += 8) {
                if (rb >= rem_rows) {
                    for (size_t k = 0; k < 32; k++) vst1q_f16(dst + k * 32 + rb, vdupq_n_f16(0));
                    continue;
                }
                float16x8_t sc = vld1q_f16((const __fp16 *)(tile + rb * 2));
                float16x8_t mn = vld1q_f16((const __fp16 *)(tile + 64 + rb * 2));
                for (size_t g = 0; g < 4; g++) {
                    const uint8_t *p = tile + 128 + g * 128 + rb * 4;
                    uint8x16_t a0 = vld1q_u8(p), a1 = vld1q_u8(p + 16);
                    uint8x16_t u0 = vuzp1q_u8(a0, a1), u1 = vuzp2q_u8(a0, a1);
                    uint8x16_t c01 = vuzp1q_u8(u0, u1), c23 = vuzp2q_u8(u0, u1); // [c0[0..7], c1[0..7]] and [c2[0..7], c3[0..7]]
                    uint8x16_t lo0 = vandq_u8(c01, m0f), hi0 = vshrq_n_u8(c01, 4);
                    uint8x16_t lo1 = vandq_u8(c23, m0f), hi1 = vshrq_n_u8(c23, 4);
                    vst1q_f16(dst + (4 * g + 0) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_u8(vget_low_u8(lo0))), sc));
                    vst1q_f16(dst + (4 * g + 1) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_high_u8(lo0)), sc));
                    vst1q_f16(dst + (4 * g + 2) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_u8(vget_low_u8(lo1))), sc));
                    vst1q_f16(dst + (4 * g + 3) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_high_u8(lo1)), sc));
                    vst1q_f16(dst + (16 + 4 * g + 0) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_u8(vget_low_u8(hi0))), sc));
                    vst1q_f16(dst + (16 + 4 * g + 1) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_high_u8(hi0)), sc));
                    vst1q_f16(dst + (16 + 4 * g + 2) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_u8(vget_low_u8(hi1))), sc));
                    vst1q_f16(dst + (16 + 4 * g + 3) * 32 + rb, vfmaq_f16(mn, vcvtq_f16_u16(vmovl_high_u8(hi1)), sc));
                }
                if (rb + 8 > rem_rows) {
                    for (size_t k = 0; k < 32; k++)
                        for (size_t r = rem_rows; r < rb + 8; r++) dst[k * 32 + r] = 0;
                }
            }
        }
        return;
    }
    // Generic block-by-block untile -> NEON FP16 transpose (4 KB L1-resident scratch): the formats that have a kernel elsewhere
    const size_t blk_bytes = (size_t)bare_type_row_bytes(type, 32) * 32;
    float tmp[32 * 32];
    for (size_t b = 0; b < nb; b++, tile += blk_bytes, dst += 32 * 32) {
        bare_untile(type, tile, 32, (int64_t)rem_rows, tmp);
        for (size_t r = rem_rows; r < 32; r++) memset(tmp + r * 32, 0, 32 * sizeof(float));
        for (size_t rb = 0; rb < 32; rb += 8) {
            for (size_t cb = 0; cb < 32; cb += 8) {
                float16x8_t r0 = vcombine_f16(vcvt_f16_f32(vld1q_f32(tmp + (rb + 0) * 32 + cb)), vcvt_f16_f32(vld1q_f32(tmp + (rb + 0) * 32 + cb + 4)));
                float16x8_t r1 = vcombine_f16(vcvt_f16_f32(vld1q_f32(tmp + (rb + 1) * 32 + cb)), vcvt_f16_f32(vld1q_f32(tmp + (rb + 1) * 32 + cb + 4)));
                float16x8_t r2 = vcombine_f16(vcvt_f16_f32(vld1q_f32(tmp + (rb + 2) * 32 + cb)), vcvt_f16_f32(vld1q_f32(tmp + (rb + 2) * 32 + cb + 4)));
                float16x8_t r3 = vcombine_f16(vcvt_f16_f32(vld1q_f32(tmp + (rb + 3) * 32 + cb)), vcvt_f16_f32(vld1q_f32(tmp + (rb + 3) * 32 + cb + 4)));
                float16x8_t r4 = vcombine_f16(vcvt_f16_f32(vld1q_f32(tmp + (rb + 4) * 32 + cb)), vcvt_f16_f32(vld1q_f32(tmp + (rb + 4) * 32 + cb + 4)));
                float16x8_t r5 = vcombine_f16(vcvt_f16_f32(vld1q_f32(tmp + (rb + 5) * 32 + cb)), vcvt_f16_f32(vld1q_f32(tmp + (rb + 5) * 32 + cb + 4)));
                float16x8_t r6 = vcombine_f16(vcvt_f16_f32(vld1q_f32(tmp + (rb + 6) * 32 + cb)), vcvt_f16_f32(vld1q_f32(tmp + (rb + 6) * 32 + cb + 4)));
                float16x8_t r7 = vcombine_f16(vcvt_f16_f32(vld1q_f32(tmp + (rb + 7) * 32 + cb)), vcvt_f16_f32(vld1q_f32(tmp + (rb + 7) * 32 + cb + 4)));
                float16x8_t a0 = vzip1q_f16(r0, r4), a1 = vzip2q_f16(r0, r4), a2 = vzip1q_f16(r1, r5), a3 = vzip2q_f16(r1, r5);
                float16x8_t a4 = vzip1q_f16(r2, r6), a5 = vzip2q_f16(r2, r6), a6 = vzip1q_f16(r3, r7), a7 = vzip2q_f16(r3, r7);
                float16x8_t b0 = vzip1q_f16(a0, a4), b1 = vzip2q_f16(a0, a4), b2 = vzip1q_f16(a1, a5), b3 = vzip2q_f16(a1, a5);
                float16x8_t b4 = vzip1q_f16(a2, a6), b5 = vzip2q_f16(a2, a6), b6 = vzip1q_f16(a3, a7), b7 = vzip2q_f16(a3, a7);
                vst1q_f16(dst + (cb + 0) * 32 + rb, vzip1q_f16(b0, b4));
                vst1q_f16(dst + (cb + 1) * 32 + rb, vzip2q_f16(b0, b4));
                vst1q_f16(dst + (cb + 2) * 32 + rb, vzip1q_f16(b1, b5));
                vst1q_f16(dst + (cb + 3) * 32 + rb, vzip2q_f16(b1, b5));
                vst1q_f16(dst + (cb + 4) * 32 + rb, vzip1q_f16(b2, b6));
                vst1q_f16(dst + (cb + 5) * 32 + rb, vzip2q_f16(b2, b6));
                vst1q_f16(dst + (cb + 6) * 32 + rb, vzip1q_f16(b3, b7));
                vst1q_f16(dst + (cb + 7) * 32 + rb, vzip2q_f16(b3, b7));
            }
        }
    }
}

// Fast 32-point orthonormal Walsh-Hadamard Transform (NEON, 1.28 us per 4096 floats on Apple M3)
void k_wht32(float *restrict x, size_t n) {
    const float32x4_t inv = vdupq_n_f32(0.17677669529663688f);
    for (size_t i = 0; i + 32 <= n; i += 32) {
        float *p = x + i;
        float32x4_t v0 = vld1q_f32(p +  0), v1 = vld1q_f32(p +  4), v2 = vld1q_f32(p +  8), v3 = vld1q_f32(p + 12);
        float32x4_t v4 = vld1q_f32(p + 16), v5 = vld1q_f32(p + 20), v6 = vld1q_f32(p + 24), v7 = vld1q_f32(p + 28);
        float32x4_t a0 = vaddq_f32(v0, v4), a4 = vsubq_f32(v0, v4), a1 = vaddq_f32(v1, v5), a5 = vsubq_f32(v1, v5);
        float32x4_t a2 = vaddq_f32(v2, v6), a6 = vsubq_f32(v2, v6), a3 = vaddq_f32(v3, v7), a7 = vsubq_f32(v3, v7);
        float32x4_t b0 = vaddq_f32(a0, a2), b2 = vsubq_f32(a0, a2), b1 = vaddq_f32(a1, a3), b3 = vsubq_f32(a1, a3);
        float32x4_t b4 = vaddq_f32(a4, a6), b6 = vsubq_f32(a4, a6), b5 = vaddq_f32(a5, a7), b7 = vsubq_f32(a5, a7);
        v0 = vaddq_f32(b0, b1); v1 = vsubq_f32(b0, b1); v2 = vaddq_f32(b2, b3); v3 = vsubq_f32(b2, b3);
        v4 = vaddq_f32(b4, b5); v5 = vsubq_f32(b4, b5); v6 = vaddq_f32(b6, b7); v7 = vsubq_f32(b6, b7);
        #define FIN4(v) do { \
            float32x4_t s2 = vextq_f32(v, v, 2); \
            float32x4_t t = vcombine_f32(vget_low_f32(vaddq_f32(v, s2)), vget_low_f32(vsubq_f32(v, s2))); \
            float32x4_t e = vuzp1q_f32(t, t), o = vuzp2q_f32(t, t); \
            v = vmulq_f32(vzip1q_f32(vaddq_f32(e, o), vsubq_f32(e, o)), inv); \
        } while (0)
        FIN4(v0); FIN4(v1); FIN4(v2); FIN4(v3); FIN4(v4); FIN4(v5); FIN4(v6); FIN4(v7);
        #undef FIN4
        vst1q_f32(p +  0, v0); vst1q_f32(p +  4, v1); vst1q_f32(p +  8, v2); vst1q_f32(p + 12, v3);
        vst1q_f32(p + 16, v4); vst1q_f32(p + 20, v5); vst1q_f32(p + 24, v6); vst1q_f32(p + 28, v7);
    }
}

// ---------------------------------------------------------------- Rows of the K formats, Q5_0 and Q5_1: the products are in kquant.S

static inline void k_act_sums_256(const int8_t *hi, const float *scales, size_t nb256, float *act_sum) {
    const int8x16_t ones = vdupq_n_s8(1);
    for (size_t b = 0; b < nb256; b++, hi += 256, scales += 8, act_sum += 8) {
        for (int h = 0; h < 2; h++) {
            const int8_t *x = hi + h * 128;
            int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x +  0), ones), vld1q_s8(x + 16), ones);
            int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x + 32), ones), vld1q_s8(x + 48), ones);
            int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x + 64), ones), vld1q_s8(x + 80), ones);
            int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(x + 96), ones), vld1q_s8(x +112), ones);
            int32x4_t sv = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            vst1q_f32(act_sum + h * 4, vmulq_f32(vcvtq_f32_s32(sv), vld1q_f32(scales + h * 4)));
        }
    }
}

void k_q4_k_dot_rows_q8(const uint8_t *restrict w, size_t rb, const int8_t *restrict hi,
                        const float *restrict scales, size_t nb256, float *restrict out, size_t nrows) {
    float stk[512];
    float *act_sum = nb256 <= 64 ? stk : malloc(nb256 * 8 * sizeof(float));
    if (!act_sum) bare_fail("out of memory", 0, 0);
    k_act_sums_256(hi, scales, nb256, act_sum);
    k_q4_k_dot_rows_q8_pre(w, rb, hi, scales, nb256, out, nrows, act_sum);
    if (act_sum != stk) free(act_sum);
}

void k_q4_k_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out) {
    k_q4_k_dot_rows_q8(w, rb, hi, scales, nb256, out, 4);
}

void k_q5_k_dot_rows_q8(const uint8_t *restrict w, size_t rb, const int8_t *restrict hi,
                        const float *restrict scales, size_t nb256, float *restrict out, size_t nrows) {
    float stk[512];
    float *act_sum = nb256 <= 64 ? stk : malloc(nb256 * 8 * sizeof(float));
    if (!act_sum) bare_fail("out of memory", 0, 0);
    k_act_sums_256(hi, scales, nb256, act_sum);
    k_q5_k_dot_rows_q8_pre(w, rb, hi, scales, nb256, out, nrows, act_sum);
    if (act_sum != stk) free(act_sum);
}

void k_q5_k_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out) {
    k_q5_k_dot_rows_q8(w, rb, hi, scales, nb256, out, 4);
}

static inline void k_sx32_256(const int8_t *v, size_t nb256, int32_t *dst) {
    const int8x16_t ones = vdupq_n_s8(1);
    for (size_t b = 0; b < nb256; b++) {
        const int8_t *x = v + b * 256;
        for (int g = 0; g < 4; g++, x += 64) {
            int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(x +  0), ones);
            int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(x + 16), ones);
            int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(x + 32), ones);
            int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(x + 48), ones);
            vst1q_s32(dst + b * 16 + g * 4, vshlq_n_s32(vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3)), 5));
        }
    }
}

// Sums of 16 codes, for the formats whose weights are codes minus a constant or plus a minimum
static int32_t *k_sums16(const int8_t *hi, size_t nb256, int32_t *stk) {
    int32_t *sum = nb256 <= 64 ? stk : malloc(nb256 * 16 * sizeof(int32_t));
    if (!sum) bare_fail("out of memory", 0, 0);
    k_sx32_256(hi, nb256, sum);
    for (size_t i = 0; i < nb256 * 16; i++) sum[i] >>= 5;
    return sum;
}

void k_q6_k_dot_rows_q8(const uint8_t *restrict w, size_t rb, const int8_t *restrict hi,
                        const float *restrict scales, size_t nb256, float *restrict out, size_t nrows) {
    int32_t stk[1024], *sum16 = k_sums16(hi, nb256, stk);
    k_q6_k_dot_rows_q8_pre(w, rb, hi, scales, nb256, out, nrows, sum16);
    if (sum16 != stk) free(sum16);
}

void k_q2_k_dot_rows_q8(const uint8_t *restrict w, size_t rb, const int8_t *restrict hi,
                        const float *restrict scales, size_t nb256, float *restrict out, size_t nrows) {
    int32_t stk[1024], *sum = k_sums16(hi, nb256, stk);
    k_q2_k_dot_rows_q8_pre(w, rb, hi, scales, nb256, out, nrows, sum);
    if (sum != stk) free(sum);
}

void k_q3_k_dot_rows_q8(const uint8_t *restrict w, size_t rb, const int8_t *restrict hi,
                        const float *restrict scales, size_t nb256, float *restrict out, size_t nrows) {
    int32_t stk[1024], *sum = k_sums16(hi, nb256, stk);
    k_q3_k_dot_rows_q8_pre(w, rb, hi, scales, nb256, out, nrows, sum);
    if (sum != stk) free(sum);
}

static inline __attribute__((always_inline)) void q5_dot_rows(const uint8_t *restrict w, size_t rb, const int8_t *restrict hi,
                        const float *restrict scales, size_t nb, float *restrict out, size_t nrows, int minimum) {
    float stk[512], *sum = nb <= 512 ? stk : malloc(nb * sizeof(float));
    if (!sum) bare_fail("out of memory", 0, 0);
    for (size_t b = 0; b < nb; b++) sum[b] = (float)(vaddlvq_s8(vld1q_s8(hi + b * 32)) + vaddlvq_s8(vld1q_s8(hi + b * 32 + 16))) * scales[b];
    (minimum ? k_q5_1_dot_rows_q8_pre : k_q5_0_dot_rows_q8_pre)(w, rb, hi, scales, nb, out, nrows, sum);
    if (sum != stk) free(sum);
}
void k_q5_0_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows) {
    q5_dot_rows(w, rb, hi, scales, nb, out, nrows, 0);
}
void k_q5_1_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t nrows) {
    q5_dot_rows(w, rb, hi, scales, nb, out, nrows, 1);
}

void k_q6_k_dot_4x1_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb256, float *out) {
    k_q6_k_dot_rows_q8(w, rb, hi, scales, nb256, out, 4);
}

// 15-bit exact Q6_K rescore (hi + lo/128) using SHA3 BCAX + amortized 32*sum_x (used by bare_finish on GPU & CPU)
void k_q6_k_dot_4x1(const uint8_t *restrict w, size_t rb, const int8_t *restrict hi,
                    const float *restrict scales, size_t nb256, float *restrict out, const int8_t *restrict lo) {
    int32_t stk_h[1024], stk_l[1024];
    int32_t *sxh = nb256 <= 64 ? stk_h : malloc(nb256 * 16 * sizeof(int32_t));
    int32_t *sxl = nb256 <= 64 ? stk_l : malloc(nb256 * 16 * sizeof(int32_t));
    if (!sxh || !sxl) bare_fail("out of memory", 0, 0);
    k_sx32_256(hi, nb256, sxh);
    k_sx32_256(lo, nb256, sxl);
    const uint8x16_t m0f = vdupq_n_u8(0x0f), not30 = vdupq_n_u8(0xcf);
    for (size_t r = 0; r < 4; r++) {
        const uint8_t *p = w + r * rb;
        const int8_t *xh = hi, *xl = lo;
        const float *as = scales;
        const int32_t *sh = sxh, *sl = sxl;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
        for (size_t b = 0; b < nb256; b++, p += 210) {
            __fp16 hd; memcpy(&hd, p + 208, 2);
            float d = (float)hd;
            int8x16_t sc = vld1q_s8((const int8_t *)(p + 192));
            int16x8_t scl = vmovl_s8(vget_low_s8(sc)), sch = vmovl_high_s8(sc);
            for (int half = 0; half < 2; half++) {
                uint8x16_t l0, l1, l2, l3, h0, h1;
                ldnp_2q_u8(p + half * 64 + 0,  &l0, &l1);
                ldnp_2q_u8(p + half * 64 + 32, &l2, &l3);
                ldnp_2q_u8(p + 128 + half * 32, &h0, &h1);
                int8x16_t q0 = vreinterpretq_s8_u8(vbcaxq_u8(vandq_u8(l0, m0f), vshlq_n_u8(h0, 4), not30));
                int8x16_t q1 = vreinterpretq_s8_u8(vbcaxq_u8(vandq_u8(l1, m0f), vshlq_n_u8(h1, 4), not30));
                int8x16_t q2 = vreinterpretq_s8_u8(vbcaxq_u8(vandq_u8(l2, m0f), vshlq_n_u8(h0, 2), not30));
                int8x16_t q3 = vreinterpretq_s8_u8(vbcaxq_u8(vandq_u8(l3, m0f), vshlq_n_u8(h1, 2), not30));
                int8x16_t q4 = vreinterpretq_s8_u8(vbcaxq_u8(vshrq_n_u8(l0, 4), h0, not30));
                int8x16_t q5 = vreinterpretq_s8_u8(vbcaxq_u8(vshrq_n_u8(l1, 4), h1, not30));
                int8x16_t q6 = vreinterpretq_s8_u8(vbcaxq_u8(vshrq_n_u8(l2, 4), vshrq_n_u8(h0, 2), not30));
                int8x16_t q7 = vreinterpretq_s8_u8(vbcaxq_u8(vshrq_n_u8(l3, 4), vshrq_n_u8(h1, 2), not30));
                int32x4_t h03 = vpaddq_s32(vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xh +  0)), vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xh + 16))),
                                           vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(xh + 32)), vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(xh + 48))));
                int32x4_t h47 = vpaddq_s32(vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(xh + 64)), vdotq_s32(vdupq_n_s32(0), q5, vld1q_s8(xh + 80))),
                                           vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q6, vld1q_s8(xh + 96)), vdotq_s32(vdupq_n_s32(0), q7, vld1q_s8(xh +112))));
                int32x4_t l03 = vpaddq_s32(vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xl +  0)), vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xl + 16))),
                                           vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(xl + 32)), vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(xl + 48))));
                int32x4_t l47 = vpaddq_s32(vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(xl + 64)), vdotq_s32(vdupq_n_s32(0), q5, vld1q_s8(xl + 80))),
                                           vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q6, vld1q_s8(xl + 96)), vdotq_s32(vdupq_n_s32(0), q7, vld1q_s8(xl +112))));
                int16x8_t sw = half ? sch : scl;
                int32x4_t s03 = vmovl_s16(vget_low_s16(sw)), s47 = vmovl_high_s16(sw);
                int32x4_t hp = vpaddq_s32(vmulq_s32(vsubq_s32(h03, vld1q_s32(sh + 0)), s03), vmulq_s32(vsubq_s32(h47, vld1q_s32(sh + 4)), s47));
                int32x4_t lp = vpaddq_s32(vmulq_s32(vsubq_s32(l03, vld1q_s32(sl + 0)), s03), vmulq_s32(vsubq_s32(l47, vld1q_s32(sl + 4)), s47));
                float32x4_t comb = vaddq_f32(vcvtq_f32_s32(hp), vcvtq_n_f32_s32(lp, 7));
                float32x4_t prod = vmulq_f32(comb, vld1q_f32(as));
                if (!half) a0 = vfmaq_n_f32(a0, prod, d); else a1 = vfmaq_n_f32(a1, prod, d);
                xh += 128; xl += 128; as += 4; sh += 8; sl += 8;
            }
        }
        out[r] = vaddvq_f32(vaddq_f32(a0, a1));
    }
    if (sxh != stk_h) free(sxh);
    if (sxl != stk_l) free(sxl);
}

// ================================================================
// .bare v3 32x128 Superblock Packers, Hadamard-VQ Kernels, and Batched mm_32x8 Kernels
// ================================================================

// The weights of VQ2S and VQ3S are Walsh-Hadamard transforms of 32 columns. The transform is its own inverse and keeps products, so the
// activations are transformed instead, once, before they are rounded to 8 bits: codes and scales of their own beside the usual ones.
int32_t bare_rotated;                       // a matrix of these types was loaded
void k_quant_rotated(const float *restrict src, size_t nb, int8_t *restrict hi, float *restrict scales) {
    float x[128] __attribute__((aligned(64)));
    for (size_t n; nb; nb -= n, src += n * 32, hi += n * 32, scales += n) {
        n = nb < 4 ? nb : 4;
        memcpy(x, src, n * 128);
        k_wht32(x, n * 32);
        k_quant_row(x, n, hi, scales);
    }
}

void k_b4s_pack_row(const float *frow, int64_t nb32, int r, uint8_t *tile) {
    int64_t nb128 = nb32 >> 2;
    for (int64_t sb = 0; sb < nb128; sb++) {
        const float *x = frow + sb * 128;
        uint8_t *bp = tile + sb * B4S_BLOCK;
        float amax = 0.0f, vmax = 0.0f;
        for (int i = 0; i < 128; i++) { float a = fabsf(x[i]); if (a > amax) { amax = a; vmax = x[i]; } }
        float d = vmax / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        __fp16 hd = (__fp16)d;
        memcpy(bp + 2 * r, &hd, 2);
        for (int j = 0; j < 4; j++) {
            const float *xj = x + j * 32;
            uint8_t q[32];
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(xj[i] * id);
                if (v < -8) v = -8; if (v > 7) v = 7;
                q[i] = (uint8_t)(v & 15);
            }
            uint8_t *dst = bp + 64 + j * 512;
            for (int p = 0; p < 4; p++) for (int k = 0; k < 4; k++)
                dst[p * 128 + 4 * r + k] = (uint8_t)(q[4 * p + k] | (q[16 + 4 * p + k] << 4));
        }
    }
}

void k_b4as_pack_row(const float *frow, int64_t nb32, int r, uint8_t *tile) {
    int64_t nb128 = nb32 >> 2;
    for (int64_t sb = 0; sb < nb128; sb++) {
        const float *x = frow + sb * 128;
        uint8_t *bp = tile + sb * B4AS_BLOCK;
        float mn = x[0], mx = x[0];
        for (int i = 1; i < 128; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
        float d = (mx - mn) / 15.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        __fp16 hd = (__fp16)d, hm = (__fp16)mn;
        float mf = (float)hm;
        memcpy(bp + 2 * r, &hd, 2);
        memcpy(bp + 64 + 2 * r, &hm, 2);
        for (int j = 0; j < 4; j++) {
            const float *xj = x + j * 32;
            uint8_t q[32];
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf((xj[i] - mf) * id);
                if (v < 0) v = 0; if (v > 15) v = 15;
                q[i] = (uint8_t)v;
            }
            uint8_t *dst = bp + 128 + j * 512;
            for (int p = 0; p < 4; p++) for (int k = 0; k < 4; k++)
                dst[p * 128 + 4 * r + k] = (uint8_t)(q[4 * p + k] | (q[16 + 4 * p + k] << 4));
        }
    }
}

void k_b4as_dot_32x1(const uint8_t *restrict w, const int8_t *restrict hi, const float *restrict scales,
                     size_t nb32, float *restrict out, size_t nrows) {
    float stk[512], *as = nb32 <= 512 ? stk : malloc(nb32 * sizeof(float));
    if (!as) bare_fail("out of memory", 0, 0);
    for (size_t b = 0; b < nb32; b++)
        as[b] = (float)(vaddlvq_s8(vld1q_s8(hi + b * 32)) + vaddlvq_s8(vld1q_s8(hi + b * 32 + 16))) * scales[b];
    k_b4as_dot_32x1_pre(w, hi, scales, nb32, out, nrows, as);
    if (as != stk) free(as);
}

// Which of n centroids is nearest to each of 16 pairs of numbers, the first one of two at the same distance
static inline void vq_nearest16(const float *restrict x, float inv, const float *restrict fc0, const float *restrict fc1, int n, uint8_t *restrict idx) {
    float32x4_t a[4], b[4], least[4];
    uint32x4_t at[4];
    for (int g = 0; g < 4; g++) {
        float32x4x2_t v = vld2q_f32(x + 8 * g);
        a[g] = vmulq_n_f32(v.val[0], inv); b[g] = vmulq_n_f32(v.val[1], inv);
        least[g] = vdupq_n_f32(1e30f); at[g] = vdupq_n_u32(0);
    }
    for (int c = 0; c < n; c++) {
        float32x4_t p = vdupq_n_f32(fc0[c]), q = vdupq_n_f32(fc1[c]);
        uint32x4_t k = vdupq_n_u32((uint32_t)c);
        for (int g = 0; g < 4; g++) {
            float32x4_t d0 = vsubq_f32(a[g], p), d1 = vsubq_f32(b[g], q), d = vfmaq_f32(vmulq_f32(d1, d1), d0, d0);
            uint32x4_t m = vcltq_f32(d, least[g]);
            least[g] = vbslq_f32(m, d, least[g]);
            at[g] = vbslq_u32(m, k, at[g]);
        }
    }
    uint16x8_t lo = vcombine_u16(vmovn_u32(at[0]), vmovn_u32(at[1])), hi = vcombine_u16(vmovn_u32(at[2]), vmovn_u32(at[3]));
    vst1q_u8(idx, vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)));
}

// Hadamard-rotated 32x128 VQ2S packer (2.125 bpw, offline k_wht32 + 3-iter alternating least-squares scale)
void k_vq2s_pack_row(const float *frow, int64_t nb32, int r, uint8_t *tile) {
    float fc0[16], fc1[16];
    for (int c = 0; c < 16; c++) { fc0[c] = (float)bare_vq2_cb0[c]; fc1[c] = (float)bare_vq2_cb1[c]; }
    int64_t nb128 = nb32 >> 2;
    for (int64_t sb = 0; sb < nb128; sb++) {
        float x[128];
        memcpy(x, frow + sb * 128, 128 * sizeof(float));
        k_wht32(x, 128);
        uint8_t *bp = tile + sb * VQ2S_BLOCK;
        float e2 = 0.0f;
        for (int i = 0; i < 128; i++) e2 += x[i] * x[i];
        float rms = sqrtf(e2 * (1.0f / 128.0f));
        float sc = rms * (1.0f / 50.0f);
        uint8_t idx[64];
        memset(idx, 0, sizeof idx);
        for (int iter = 0; iter < 3 && sc > 1e-12f; iter++) {
            float inv = 1.0f / sc, num = 0.0f, den = 0.0f;
            for (int p = 0; p < 64; p += 16) vq_nearest16(x + 2 * p, inv, fc0, fc1, 16, idx + p);
            for (int p = 0; p < 64; p++) {
                int best = idx[p];
                num += x[2 * p] * fc0[best] + x[2 * p + 1] * fc1[best];
                den += fc0[best] * fc0[best] + fc1[best] * fc1[best];
            }
            sc = den > 1e-12f ? num / den : 0.0f;
        }
        __fp16 hs = (__fp16)sc;
        memcpy(bp + 2 * r, &hs, 2);
        for (int j = 0; j < 4; j++) {
            const uint8_t *ij = idx + j * 16;
            uint8_t *q0 = bp + 64 + j * 256 + 4 * r;
            uint8_t *q1 = q0 + 128;
            for (int k = 0; k < 4; k++) {
                q0[k] = (uint8_t)((ij[k] & 15u) | ((ij[k + 8] & 15u) << 4));
                q1[k] = (uint8_t)((ij[k + 4] & 15u) | ((ij[k + 12] & 15u) << 4));
            }
        }
    }
}

// Hadamard-rotated 32x128 VQ3S packer (3.125 bpw, offline k_wht32 + 3-iter alternating least-squares scale)
void k_vq3s_pack_row(const float *frow, int64_t nb32, int r, uint8_t *tile) {
    float fc0[64], fc1[64];
    for (int c = 0; c < 64; c++) { fc0[c] = (float)bare_vq3_cb0[c]; fc1[c] = (float)bare_vq3_cb1[c]; }
    int64_t nb128 = nb32 >> 2;
    for (int64_t sb = 0; sb < nb128; sb++) {
        float x[128];
        memcpy(x, frow + sb * 128, 128 * sizeof(float));
        k_wht32(x, 128);
        uint8_t *bp = tile + sb * VQ3S_BLOCK;
        float e2 = 0.0f;
        for (int i = 0; i < 128; i++) e2 += x[i] * x[i];
        float rms = sqrtf(e2 * (1.0f / 128.0f));
        float sc = rms * (1.0f / 46.0f);
        uint8_t idx[64];
        memset(idx, 0, sizeof idx);
        for (int iter = 0; iter < 3 && sc > 1e-12f; iter++) {
            float inv = 1.0f / sc, num = 0.0f, den = 0.0f;
            for (int p = 0; p < 64; p += 16) vq_nearest16(x + 2 * p, inv, fc0, fc1, 64, idx + p);
            for (int p = 0; p < 64; p++) {
                int best = idx[p];
                num += x[2 * p] * fc0[best] + x[2 * p + 1] * fc1[best];
                den += fc0[best] * fc0[best] + fc1[best] * fc1[best];
            }
            sc = den > 1e-12f ? num / den : 0.0f;
        }
        __fp16 hs = (__fp16)sc;
        memcpy(bp + 2 * r, &hs, 2);
        for (int j = 0; j < 4; j++) {
            const uint8_t *ij = idx + j * 16;
            uint8_t *q0 = bp + 64 + j * 384 + 4 * r;
            uint8_t *q1 = q0 + 128;
            uint8_t *qh = q0 + 256;
            for (int k = 0; k < 4; k++) {
                uint8_t a = ij[k], c = ij[k + 8], d = ij[k + 4], e = ij[k + 12];
                q0[k] = (uint8_t)((a & 15u) | ((c & 15u) << 4));
                q1[k] = (uint8_t)((d & 15u) | ((e & 15u) << 4));
                qh[k] = (uint8_t)((a >> 4) | ((c >> 4) << 2) | ((d >> 4) << 4) | ((e >> 4) << 6));
            }
        }
    }
}

// T tokens at once, each with the codes and scales of k_quant_rotated: the weights are looked up once for all of them
#define EACH(i, n) for (int i = 0; i < (n); i++)
static inline __attribute__((always_inline)) void vq_rows(const uint8_t *restrict w, const int8_t *const *hi, const float *const *scales, size_t nb32,
                                                          float *const *out, size_t nrows, const int T, const int VQ3) {
    enum { MOST = 2 };
    const size_t block = VQ3 ? VQ3S_BLOCK : VQ2S_BLOCK, sub = VQ3 ? 384 : 256;
    float32x4_t f[MOST][8];
    EACH(t, T) EACH(i, 8) f[t][i] = vdupq_n_f32(0);
    const int8x16x4_t c0 = VQ3 ? vld1q_s8_x4(bare_vq3_cb0) : (int8x16x4_t){{vld1q_s8(bare_vq2_cb0)}};
    const int8x16x4_t c1 = VQ3 ? vld1q_s8_x4(bare_vq3_cb1) : (int8x16x4_t){{vld1q_s8(bare_vq2_cb1)}};
    const uint8x16_t m0f = vdupq_n_u8(0x0f), not30 = vdupq_n_u8(0xcf);
    #define WEIGHTS(i, w0, w1) int8x16_t w0 = VQ3 ? vqtbl4q_s8(c0, i) : vqtbl1q_s8(c0.val[0], i), w1 = VQ3 ? vqtbl4q_s8(c1, i) : vqtbl1q_s8(c1.val[0], i)
    #define DOT(i, k) do { WEIGHTS(i, w0_, w1_); EACH(t, T) { a[t][r] = vdotq_laneq_s32(a[t][r], w0_, xe[t], k); a[t][r] = vdotq_laneq_s32(a[t][r], w1_, xo[t], k); } } while (0)
    for (size_t sb = 0; sb < nb32 >> 2; sb++, w += block) {
        __builtin_prefetch(w + block, 0, 0);
        __builtin_prefetch(w + block + 128, 0, 0);
        for (size_t j = 0; j < 4; j++) {
            const uint8_t *q = w + 64 + j * sub;
            int8x16_t xe[MOST], xo[MOST];
            int32x4_t a[MOST][8];
            EACH(t, T) {
                int8x16_t x0 = vld1q_s8(hi[t] + (sb * 4 + j) * 32), x1 = vld1q_s8(hi[t] + (sb * 4 + j) * 32 + 16);
                xe[t] = vuzp1q_s8(x0, x1); xo[t] = vuzp2q_s8(x0, x1);
                EACH(i, 8) a[t][i] = vdupq_n_s32(0);
            }
            if (VQ3) EACH(r, 8) {
                uint8x16_t q0 = vld1q_u8(q + r * 16), q1 = vld1q_u8(q + 128 + r * 16), qh = vld1q_u8(q + 256 + r * 16);
                uint8x16_t i0 = vbcaxq_u8(vandq_u8(q0, m0f), vshlq_n_u8(qh, 4), not30), i2 = vbcaxq_u8(vshrq_n_u8(q0, 4), vshlq_n_u8(qh, 2), not30);
                uint8x16_t i1 = vbcaxq_u8(vandq_u8(q1, m0f), qh, not30), i3 = vbcaxq_u8(vshrq_n_u8(q1, 4), vshrq_n_u8(qh, 2), not30);
                DOT(i0, 0); DOT(i2, 2); DOT(i1, 1); DOT(i3, 3);
            } else {
                EACH(r, 8) { uint8x16_t q0 = vld1q_u8(q + r * 16),       lo = vandq_u8(q0, m0f), up = vshrq_n_u8(q0, 4); DOT(lo, 0); DOT(up, 2); }
                EACH(r, 8) { uint8x16_t q1 = vld1q_u8(q + 128 + r * 16), lo = vandq_u8(q1, m0f), up = vshrq_n_u8(q1, 4); DOT(lo, 1); DOT(up, 3); }
            }
            EACH(t, T) {
                float xs = scales[t][sb * 4 + j];
                EACH(i, 4) {
                    float16x8_t s = vld1q_f16((const __fp16 *)(const void *)(w + i * 16));
                    f[t][2 * i]     = vfmaq_f32(f[t][2 * i],     vcvtq_f32_s32(a[t][2 * i]),     vmulq_n_f32(vcvt_f32_f16(vget_low_f16(s)), xs));
                    f[t][2 * i + 1] = vfmaq_f32(f[t][2 * i + 1], vcvtq_f32_s32(a[t][2 * i + 1]), vmulq_n_f32(vcvt_high_f32_f16(s), xs));
                }
            }
        }
    }
    #undef DOT
    #undef WEIGHTS
    EACH(t, T) {
        float all[32];
        EACH(i, 8) vst1q_f32(all + 4 * i, f[t][i]);
        memcpy(out[t], all, nrows * 4);
    }
}
#undef EACH
void k_vq2s_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t nrows) { vq_rows(w, &hi, &scales, nb32, &out, nrows, 1, 0); }
void k_vq3s_dot_32x1(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb32, float *out, size_t nrows) { vq_rows(w, &hi, &scales, nb32, &out, nrows, 1, 1); }

// 8 tokens, those without values only get zeros
static void vq_tokens(const uint8_t *w, const uint8_t *rotated, size_t nb32, float *out, size_t stride, size_t nrows, int vq3) {
    const int8_t *hi[8]; const float *sc[8]; float *to[8];
    int n = 0;
    for (size_t t = 0; t < 8; t++) {
        const uint8_t *p = rotated + t * nb32 * ROTATED_BLOCK;
        const float *s = (const float *)(const void *)(p + nb32 * 32);
        float *o = (float *)(void *)((uint8_t *)out + t * stride), most = 0;
        for (size_t b = 0; b < nb32 && most == 0; b++) most = s[b];
        if (most == 0) { memset(o, 0, nrows * 4); continue; }
        hi[n] = (const int8_t *)p; sc[n] = s; to[n++] = o;
    }
    int t = 0;
    for (; t + 2 <= n; t += 2) if (vq3) vq_rows(w, hi + t, sc + t, nb32, to + t, nrows, 2, 1); else vq_rows(w, hi + t, sc + t, nb32, to + t, nrows, 2, 0);
    if (t < n) { if (vq3) vq_rows(w, hi + t, sc + t, nb32, to + t, nrows, 1, 1); else vq_rows(w, hi + t, sc + t, nb32, to + t, nrows, 1, 0); }
}

// Batched 2..7 token mm_32x8 of B4S and B4AS (n >= 8 routes to Apple AMX FP16 via k_bare_unpack_f16!).
// Unpacks each token's 8-bit codes + scales from PACK_BLOCK cleanly and delegates to the fast dot_32x1 kernel.
static void mm_32x8_v3(int64_t type, const uint8_t *restrict w, const uint8_t *restrict pack,
                       size_t nb32, float *restrict out, size_t stride_bytes, size_t nrows) {
    int8_t stk_hi[2048], *hi = nb32 * 32 <= 2048 ? stk_hi : malloc(nb32 * 32);
    float stk_sc[64], *sc = nb32 <= 64 ? stk_sc : malloc(nb32 * sizeof(float));
    if (!hi || !sc) bare_fail("out of memory", 0, 0);
    for (size_t t = 0; t < 8; t++) {
        size_t pair = t >> 1, lane = t & 1;
        for (size_t b = 0; b < nb32; b++) {
            const uint8_t *pb = pack + b * PACK_BLOCK;
            const uint8_t *hp = pb + pair * 64 + lane * 8;
            memcpy(hi + b * 32 +  0, hp +  0, 8);
            memcpy(hi + b * 32 +  8, hp + 16, 8);
            memcpy(hi + b * 32 + 16, hp + 32, 8);
            memcpy(hi + b * 32 + 24, hp + 48, 8);
            memcpy(sc + b, pb + 256 + pair * 16 + lane * 4, 4);
        }
        float *dst = (float *)((uint8_t *)out + t * stride_bytes);
        float most = 0;                     // the places after the last token are empty
        for (size_t b = 0; b < nb32 && most == 0; b++) most = sc[b];
        if (most == 0) memset(dst, 0, nrows * 4);
        else if (type == TYPE_B4S) k_b4s_dot_32x1(w, hi, sc, nb32, dst, nrows);
        else k_b4as_dot_32x1(w, hi, sc, nb32, dst, nrows);
    }
    if (hi != stk_hi) free(hi);
    if (sc != stk_sc) free(sc);
}
void k_b4s_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb32, float *out, size_t stride, size_t nrows)  { mm_32x8_v3(TYPE_B4S,  w, pack, nb32, out, stride, nrows); }
void k_b4as_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb32, float *out, size_t stride, size_t nrows) { mm_32x8_v3(TYPE_B4AS, w, pack, nb32, out, stride, nrows); }
void k_vq2s_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb32, float *out, size_t stride, size_t nrows) { vq_tokens(w, pack, nb32, out, stride, nrows, 0); }
void k_vq3s_mm_32x8(const uint8_t *w, const uint8_t *pack, size_t nb32, float *out, size_t stride, size_t nrows) { vq_tokens(w, pack, nb32, out, stride, nrows, 1); }
