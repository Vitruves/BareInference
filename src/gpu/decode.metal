// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Gates and ups of resident experts during generation. The activations are
// exactly the codes and scales of stage_quant, not the half inputs of a prompt.
#include "formats.h"

struct DecodePair {
    bytes w[2];
    device const uint2 *x0, *x1;
    device const float *s0, *s1;
    uint slot0, slot1;
};
struct Decode {
    device float *out;
    device const uint *grid;
    device const DecodePair *pairs;
    uint blocks, rows, out_stride, dual;
    uint tail;                              // blocks of 32 columns past the last 256, for the formats whose rows may end there
};

inline int dot8(uint2 q, uint2 x) {
    // All eight products and either sum of two fit in a signed short.
    short4 p = short4(as_type<char4>(q.x)) * short4(as_type<char4>(x.x))
             + short4(as_type<char4>(q.y)) * short4(as_type<char4>(x.y));
    return int(p.x) + p.y + p.z + p.w;
}

inline uint iq2_sizes(uint q) {
    q = (q | q << 6 | q << 12 | q << 18) & 0x03030303u;
    return 0x08080808u + q * 17 + (q >> 1 & 0x01010101u);
}
template <typename F> inline uint2 iq_codes(bytes w, device const uint *grid, uint l) {
    if (F::BYTES == IQ2_S::BYTES) {
        uint idx = w[2 + l] | (uint(w[66 + (l >> 2)]) >> (l & 3) * 2 & 3) << 8;
        uint pk = ((device const ushort *)grid)[idx];
        uint s = w[34 + l];
        return uint2(negate(iq2_sizes(pk & 255u), s), negate(iq2_sizes(pk >> 8), s >> 4));
    } else if (F::BYTES == IQ3_XXS::BYTES) {
        uint v = u32(w + 66 + (l & 28)), s = v >> (l & 3) * 7 & 127;
        s |= popcount(s) << 7;
        return uint2(negate(grid[512 + w[2 + l * 2]], s), negate(grid[512 + w[3 + l * 2]], s >> 4));
    } else {
        uint h = uint(w[66 + (l >> 2)]) >> (l & 3) * 2, s = w[74 + l];
        return uint2(negate(grid[768 + (w[2 + l * 2] | (h & 1) << 8)], s),
                     negate(grid[768 + (w[3 + l * 2] | (h & 2) << 7)], s >> 4));
    }
}
template <typename F> inline uint iq_scale(bytes w, uint l, uint k) {
    if (F::BYTES == IQ2_S::BYTES) return w[74 + k] >> (l & 2) * 2 & 15;
    if (F::BYTES == IQ3_XXS::BYTES) return w[69 + 4 * k] >> 4;
    return w[106 + k / 2] >> (k & 1) * 4 & 15;
}

// Two rows per SIMD group (8 rows per 128-thread threadgroup, 40B uniform preload,
// zero threadgroup barrier, compact 2-3 KB codebook resident in GPU L1 data cache,
// and twin-token weight coalescing).
template <typename F> kernel void decode(constant Decode &a [[buffer(0)]], GROUP, SIMD) {
    uint row = (t.x * nsg + sg) * 2;
    if (row >= a.rows) return;
    bool two = row + 1 < a.rows;
    uint k = l >> 2, side = t.y & a.dual;
    constexpr float unit = F::BYTES == IQ2_S::BYTES ? 0.125f : F::BYTES == IQ3_XXS::BYTES ? 0.25f : 1.f;
    device const DecodePair &p = a.pairs[t.y >> a.dual];
    bool twin = p.slot1 != 0xffffffffu;
    uint stride = a.blocks * F::BYTES;
    bytes w0 = p.w[side] + row * stride, w1 = w0 + stride;
    float a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    for (uint b = 0; b < a.blocks; b++, w0 += F::BYTES, w1 += F::BYTES) {
        uint2 xv0 = p.x0[b * 32 + l];
        float sc0 = unit * p.s0[b * 8 + k];
        uint2 xv1 = twin ? p.x1[b * 32 + l] : 0;
        float sc1 = twin ? unit * p.s1[b * 8 + k] : 0;
        {
            uint2 q = iq_codes<F>(w0, a.grid, l);
            int sw = int(2 * iq_scale<F>(w0, l, k) + 1);
            float d = float(at<half>(w0));
            float z0 = float(quad_sum(dot8(q, xv0) * sw)) * sc0;
            a00 = fma(z0, d, a00);
            a00 = fma(simd_shuffle_down(z0, 16), d, a00);
            if (twin) {
                float z1 = float(quad_sum(dot8(q, xv1) * sw)) * sc1;
                a01 = fma(z1, d, a01);
                a01 = fma(simd_shuffle_down(z1, 16), d, a01);
            }
        }
        if (two) {
            uint2 q = iq_codes<F>(w1, a.grid, l);
            int sw = int(2 * iq_scale<F>(w1, l, k) + 1);
            float d = float(at<half>(w1));
            float z0 = float(quad_sum(dot8(q, xv0) * sw)) * sc0;
            a10 = fma(z0, d, a10);
            a10 = fma(simd_shuffle_down(z0, 16), d, a10);
            if (twin) {
                float z1 = float(quad_sum(dot8(q, xv1) * sw)) * sc1;
                a11 = fma(z1, d, a11);
                a11 = fma(simd_shuffle_down(z1, 16), d, a11);
            }
        }
    }
    a00 += simd_shuffle_down(a00, 4); a00 += simd_shuffle_down(a00, 8);
    a10 += simd_shuffle_down(a10, 4); a10 += simd_shuffle_down(a10, 8);
    if (twin) {
        a01 += simd_shuffle_down(a01, 4); a01 += simd_shuffle_down(a01, 8);
        a11 += simd_shuffle_down(a11, 4); a11 += simd_shuffle_down(a11, 8);
    }
    if (!l) {
        uint base0 = ((p.slot0 << a.dual) | side) * a.out_stride + row;
        a.out[base0] = a00;
        if (two) a.out[base0 + 1] = a10;
        if (twin) {
            uint base1 = ((p.slot1 << a.dual) | side) * a.out_stride + row;
            a.out[base1] = a01;
            if (two) a.out[base1 + 1] = a11;
        }
    }
}
EXPORT("experts_decode_22", decode<IQ2_S>)
EXPORT("experts_decode_18", decode<IQ3_XXS>)
EXPORT("experts_decode_21", decode<IQ3_S>)

// Q4_0 and Q4_1: 2 rows per SIMD group + 40B uniform header + twin-token weight coalescing.
template <typename F> kernel void decode_q4(constant Decode &a [[buffer(0)]], GROUP, SIMD) {
    uint row = (t.x * nsg + sg) * 2, k = l >> 2, i = l & 3;
    if (row >= a.rows) return;
    bool two = row + 1 < a.rows;
    uint side = t.y & a.dual;
    device const DecodePair &p = a.pairs[t.y >> a.dual];
    bool twin = p.slot1 != 0xffffffffu;
    uint stride = a.blocks * F::BYTES;
    bytes w0 = p.w[side] + row * stride + k * (F::BYTES / 8), w1 = w0 + stride;
    float a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    for (uint b = 0; b < a.blocks; b++, w0 += F::BYTES, w1 += F::BYTES) {
        device const uint *xp0 = (device const uint *)p.x0 + b * 64 + k * 8 + i;
        uint2 v0 = uint2(xp0[0], xp0[4]);
        int ones0 = quad_sum(dot8(uint2(0x01010101u), v0));
        float s0 = p.s0[b * 8 + k], bias0 = float(ones0) * s0;
        float bhi0 = F::HAS_MIN ? simd_shuffle_down(bias0, 16) : 0;

        uint2 v1 = 0; int ones1 = 0; float s1 = 0, bias1 = 0, bhi1 = 0;
        if (twin) {
            device const uint *xp1 = (device const uint *)p.x1 + b * 64 + k * 8 + i;
            v1 = uint2(xp1[0], xp1[4]);
            ones1 = quad_sum(dot8(uint2(0x01010101u), v1));
            s1 = p.s1[b * 8 + k]; bias1 = float(ones1) * s1;
            bhi1 = F::HAS_MIN ? simd_shuffle_down(bias1, 16) : 0;
        }
        {
            uint q = u32(w0 + (F::HAS_MIN ? 4 : 2) + 4 * i);
            uint2 codes = uint2(q, q >> 4) & 0x0f0f0f0fu;
            float wh = float(at<half>(w0)), wm = F::HAS_MIN ? float(at<half>(w0 + 2)) : 0;
            float wm_hi = F::HAS_MIN ? simd_shuffle_down(wm, 16) : 0;
            int sum0 = quad_sum(dot8(codes, v0)) - (F::HAS_MIN ? 0 : 8 * ones0);
            float d0 = wh * s0;
            a00 = fma(float(sum0), d0, a00);
            if (F::HAS_MIN) a00 = fma(bias0, wm, a00);
            a00 = fma(float(simd_shuffle_down(sum0, 16)), simd_shuffle_down(d0, 16), a00);
            if (F::HAS_MIN) a00 = fma(bhi0, wm_hi, a00);
            if (twin) {
                int sum1 = quad_sum(dot8(codes, v1)) - (F::HAS_MIN ? 0 : 8 * ones1);
                float d1 = wh * s1;
                a01 = fma(float(sum1), d1, a01);
                if (F::HAS_MIN) a01 = fma(bias1, wm, a01);
                a01 = fma(float(simd_shuffle_down(sum1, 16)), simd_shuffle_down(d1, 16), a01);
                if (F::HAS_MIN) a01 = fma(bhi1, wm_hi, a01);
            }
        }
        if (two) {
            uint q = u32(w1 + (F::HAS_MIN ? 4 : 2) + 4 * i);
            uint2 codes = uint2(q, q >> 4) & 0x0f0f0f0fu;
            float wh = float(at<half>(w1)), wm = F::HAS_MIN ? float(at<half>(w1 + 2)) : 0;
            float wm_hi = F::HAS_MIN ? simd_shuffle_down(wm, 16) : 0;
            int sum0 = quad_sum(dot8(codes, v0)) - (F::HAS_MIN ? 0 : 8 * ones0);
            float d0 = wh * s0;
            a10 = fma(float(sum0), d0, a10);
            if (F::HAS_MIN) a10 = fma(bias0, wm, a10);
            a10 = fma(float(simd_shuffle_down(sum0, 16)), simd_shuffle_down(d0, 16), a10);
            if (F::HAS_MIN) a10 = fma(bhi0, wm_hi, a10);
            if (twin) {
                int sum1 = quad_sum(dot8(codes, v1)) - (F::HAS_MIN ? 0 : 8 * ones1);
                float d1 = wh * s1;
                a11 = fma(float(sum1), d1, a11);
                if (F::HAS_MIN) a11 = fma(bias1, wm, a11);
                a11 = fma(float(simd_shuffle_down(sum1, 16)), simd_shuffle_down(d1, 16), a11);
                if (F::HAS_MIN) a11 = fma(bhi1, wm_hi, a11);
            }
        }
    }
    a00 += simd_shuffle_down(a00, 4); a00 += simd_shuffle_down(a00, 8);
    a10 += simd_shuffle_down(a10, 4); a10 += simd_shuffle_down(a10, 8);
    if (twin) {
        a01 += simd_shuffle_down(a01, 4); a01 += simd_shuffle_down(a01, 8);
        a11 += simd_shuffle_down(a11, 4); a11 += simd_shuffle_down(a11, 8);
    }
    if (!l) {
        uint base0 = ((p.slot0 << a.dual) | side) * a.out_stride + row;
        a.out[base0] = a00;
        if (two) a.out[base0 + 1] = a10;
        if (twin) {
            uint base1 = ((p.slot1 << a.dual) | side) * a.out_stride + row;
            a.out[base1] = a01;
            if (two) a.out[base1 + 1] = a11;
        }
    }
}
EXPORT("experts_decode_2", decode_q4<Q4_0>)
EXPORT("experts_decode_3", decode_q4<Q4_1>)

// Q4_K and Q5_K: 2 rows per SIMD group + 40B uniform header + twin-token weight coalescing.
template <typename F> kernel void decode_k(constant Decode &a [[buffer(0)]], GROUP, SIMD) {
    uint row = (t.x * nsg + sg) * 2, k = l >> 2;
    if (row >= a.rows) return;
    bool two = row + 1 < a.rows;
    uint side = t.y & a.dual;
    device const DecodePair &p = a.pairs[t.y >> a.dual];
    bool twin = p.slot1 != 0xffffffffu;
    uint stride = a.blocks * F::BYTES;
    bytes w0 = p.w[side] + row * stride, w1 = w0 + stride;
    float a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    for (uint b = 0; b < a.blocks; b++, w0 += F::BYTES, w1 += F::BYTES) {
        uint2 x0 = p.x0[b * 32 + l];
        float s0 = p.s0[b * 8 + k], s0_hi = simd_shuffle_down(s0, 16);
        float bias0 = float(quad_sum(dot8(uint2(0x01010101u), x0))) * s0;
        float bhi0 = simd_shuffle_down(bias0, 16);

        uint2 x1 = 0; float s1 = 0, s1_hi = 0, bias1 = 0, bhi1 = 0;
        if (twin) {
            x1 = p.x1[b * 32 + l];
            s1 = p.s1[b * 8 + k]; s1_hi = simd_shuffle_down(s1, 16);
            bias1 = float(quad_sum(dot8(uint2(0x01010101u), x1))) * s1;
            bhi1 = simd_shuffle_down(bias1, 16);
        }
        {
            uint2 q = at<uint2>(w0 + F::BYTES - 128 + (l >> 3) * 32 + (l & 3) * 8) >> (l & 4) & 0x0f0f0f0fu;
            if (F::BYTES == Q5_K::BYTES) q |= (at<uint2>(w0 + 16 + (l & 3) * 8) >> k & 0x01010101u) << 4;
            uint3 h = uint3(at<packed_uint3>(w0 + 4)) >> (k & 3) * 8;
            uint2 sm = k < 4 ? h.xy & 63 : (uint2(h.z, h.z >> 4) & 15) | (h.xy >> 2 & 48);
            float smy = float(sm.y), smy_hi = float(simd_shuffle_down(sm.y, 16));
            float wd = float(at<half>(w0)), wm = float(at<half>(w0 + 2));
            float dot0 = float(quad_sum(dot8(q, x0)) * int(sm.x));
            float z0 = fma(simd_shuffle_down(dot0, 16), s0_hi, dot0 * s0);
            float m0 = fma(smy_hi, bhi0, smy * bias0);
            a00 = fma(z0, wd, a00);
            a00 = fma(-m0, wm, a00);
            if (twin) {
                float dot1 = float(quad_sum(dot8(q, x1)) * int(sm.x));
                float z1 = fma(simd_shuffle_down(dot1, 16), s1_hi, dot1 * s1);
                float m1 = fma(smy_hi, bhi1, smy * bias1);
                a01 = fma(z1, wd, a01);
                a01 = fma(-m1, wm, a01);
            }
        }
        if (two) {
            uint2 q = at<uint2>(w1 + F::BYTES - 128 + (l >> 3) * 32 + (l & 3) * 8) >> (l & 4) & 0x0f0f0f0fu;
            if (F::BYTES == Q5_K::BYTES) q |= (at<uint2>(w1 + 16 + (l & 3) * 8) >> k & 0x01010101u) << 4;
            uint3 h = uint3(at<packed_uint3>(w1 + 4)) >> (k & 3) * 8;
            uint2 sm = k < 4 ? h.xy & 63 : (uint2(h.z, h.z >> 4) & 15) | (h.xy >> 2 & 48);
            float smy = float(sm.y), smy_hi = float(simd_shuffle_down(sm.y, 16));
            float wd = float(at<half>(w1)), wm = float(at<half>(w1 + 2));
            float dot0 = float(quad_sum(dot8(q, x0)) * int(sm.x));
            float z0 = fma(simd_shuffle_down(dot0, 16), s0_hi, dot0 * s0);
            float m0 = fma(smy_hi, bhi0, smy * bias0);
            a10 = fma(z0, wd, a10);
            a10 = fma(-m0, wm, a10);
            if (twin) {
                float dot1 = float(quad_sum(dot8(q, x1)) * int(sm.x));
                float z1 = fma(simd_shuffle_down(dot1, 16), s1_hi, dot1 * s1);
                float m1 = fma(smy_hi, bhi1, smy * bias1);
                a11 = fma(z1, wd, a11);
                a11 = fma(-m1, wm, a11);
            }
        }
    }
    a00 += simd_shuffle_down(a00, 4); a00 += simd_shuffle_down(a00, 8);
    a10 += simd_shuffle_down(a10, 4); a10 += simd_shuffle_down(a10, 8);
    if (twin) {
        a01 += simd_shuffle_down(a01, 4); a01 += simd_shuffle_down(a01, 8);
        a11 += simd_shuffle_down(a11, 4); a11 += simd_shuffle_down(a11, 8);
    }
    if (!l) {
        uint base0 = ((p.slot0 << a.dual) | side) * a.out_stride + row;
        a.out[base0] = a00;
        if (two) a.out[base0 + 1] = a10;
        if (twin) {
            uint base1 = ((p.slot1 << a.dual) | side) * a.out_stride + row;
            a.out[base1] = a01;
            if (two) a.out[base1 + 1] = a11;
        }
    }
}
EXPORT("experts_decode_12", decode_k<Q4_K>)
EXPORT("experts_decode_13", decode_k<Q5_K>)

// Q6_K: exact bit-for-bit match with k_q6_k_dot_rows_q8_pre + twin-token weight coalescing.
inline uint2 q6_codes4(bytes w, uint l) {
    uint c = l >> 4, j = (l >> 2) & 3, o = (l & 3) * 8;
    uint2 q = ((u64(w + c * 64 + (j & 1) * 32 + o) >> ((j & 2) * 2)) & 0x0f0f0f0fu)
            | (((u64(w + 128 + c * 32 + o) >> (j * 2)) & 0x03030303u) << 4);
    return (q << 2) ^ 0x80808080u; // signed 4 * (code - 32), zero cross-byte borrow
}
template <typename F> kernel void decode_q6(constant Decode &a [[buffer(0)]], GROUP, SIMD) {
    uint row = (t.x * nsg + sg) * 2, k = l >> 2;
    if (row >= a.rows) return;
    bool two = row + 1 < a.rows;
    uint side = t.y & a.dual;
    device const DecodePair &p = a.pairs[t.y >> a.dual];
    bool twin = p.slot1 != 0xffffffffu;
    uint stride = a.blocks * F::BYTES;
    bytes w0 = p.w[side] + row * stride, w1 = w0 + stride;
    float a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    for (uint b = 0; b < a.blocks; b++, w0 += F::BYTES, w1 += F::BYTES) {
        uint2 x0 = p.x0[b * 32 + l];
        float sc0 = 0.25f * p.s0[b * 8 + k];
        uint2 x1 = twin ? p.x1[b * 32 + l] : 0;
        float sc1 = twin ? (0.25f * p.s1[b * 8 + k]) : 0;
        {
            uint2 q = q6_codes4(w0, l);
            int sw = int(as_type<char>(w0[192 + (l >> 1)]));
            float wd = float(at<half>(w0 + 208));
            int d16 = dot8(q, x0);
            d16 = (d16 + simd_shuffle_down(d16, 1)) * sw;
            float z0 = float(d16 + simd_shuffle_down(d16, 2)) * sc0;
            a00 = fma(z0, wd, a00);
            a00 = fma(simd_shuffle_down(z0, 16), wd, a00);
            if (twin) {
                int e16 = dot8(q, x1);
                e16 = (e16 + simd_shuffle_down(e16, 1)) * sw;
                float z1 = float(e16 + simd_shuffle_down(e16, 2)) * sc1;
                a01 = fma(z1, wd, a01);
                a01 = fma(simd_shuffle_down(z1, 16), wd, a01);
            }
        }
        if (two) {
            uint2 q = q6_codes4(w1, l);
            int sw = int(as_type<char>(w1[192 + (l >> 1)]));
            float wd = float(at<half>(w1 + 208));
            int d16 = dot8(q, x0);
            d16 = (d16 + simd_shuffle_down(d16, 1)) * sw;
            float z0 = float(d16 + simd_shuffle_down(d16, 2)) * sc0;
            a10 = fma(z0, wd, a10);
            a10 = fma(simd_shuffle_down(z0, 16), wd, a10);
            if (twin) {
                int e16 = dot8(q, x1);
                e16 = (e16 + simd_shuffle_down(e16, 1)) * sw;
                float z1 = float(e16 + simd_shuffle_down(e16, 2)) * sc1;
                a11 = fma(z1, wd, a11);
                a11 = fma(simd_shuffle_down(z1, 16), wd, a11);
            }
        }
    }
    a00 += simd_shuffle_down(a00, 4); a00 += simd_shuffle_down(a00, 8);
    a10 += simd_shuffle_down(a10, 4); a10 += simd_shuffle_down(a10, 8);
    if (twin) {
        a01 += simd_shuffle_down(a01, 4); a01 += simd_shuffle_down(a01, 8);
        a11 += simd_shuffle_down(a11, 4); a11 += simd_shuffle_down(a11, 8);
    }
    if (!l) {
        uint base0 = ((p.slot0 << a.dual) | side) * a.out_stride + row;
        a.out[base0] = a00;
        if (two) a.out[base0 + 1] = a10;
        if (twin) {
            uint base1 = ((p.slot1 << a.dual) | side) * a.out_stride + row;
            a.out[base1] = a01;
            if (two) a.out[base1 + 1] = a11;
        }
    }
}
EXPORT("experts_decode_14", decode_q6<Q6_K>)

// MXFP4: a byte of exponent and 16 bytes of codes for 32 columns, so a row may have any number of such blocks. The sums are those
// of k_mxfp4_dot_4x1_q8, in its order: four blocks at a time into four sums, these added in pairs, then the blocks that are left
// one after the other.
inline uint mx_values(uint q) {             // four codes -> twice their values as signed bytes: 0 1 2 3 4 6 8 12, negative with bit 3
    uint m = q & 0x07070707u, o = (q >> 3 & 0x01010101u) * 255;
    uint v = m + ((m + 0x03030303u) >> 3 & 0x01010101u) + ((m + 0x02020202u) >> 3 & 0x01010101u) + ((m + 0x01010101u) >> 3 & 0x01010101u) * 3;
    return (0x80808080u + (v & ~o) - (v & o)) ^ 0x80808080u;
}
struct MxSums { float z0, d0, z1, d1; };    // of a block, for each token: half its sum of products; its scale times that of the token
inline MxSums mx_block(bytes w, uint i, device const uint *x0, device const float *s0, device const uint *x1, device const float *s1, bool twin) {
    uint q = as_type<uint>(uchar4(at<packed_uchar4>(w + 1 + 4 * i)));
    uint2 c = uint2(mx_values(q & 0x0f0f0f0fu), mx_values(q >> 4 & 0x0f0f0f0fu));
    float unit = as_type<float>(max(uint(w[0]) << 23, 0x00400000u));
    MxSums r = {float(quad_sum(dot8(c, uint2(x0[0], x0[4])))) * 0.5f, unit * *s0, 0, 0};
    if (twin) { r.z1 = float(quad_sum(dot8(c, uint2(x1[0], x1[4])))) * 0.5f; r.d1 = unit * *s1; }
    return r;
}
kernel void experts_decode_39(constant Decode &a [[buffer(0)]], GROUP, SIMD) {
    uint row = (t.x * nsg + sg) * 2, k = l >> 2, i = l & 3;
    if (row >= a.rows) return;
    bool two = row + 1 < a.rows;
    uint side = t.y & a.dual;
    device const DecodePair &p = a.pairs[t.y >> a.dual];
    bool twin = p.slot1 != 0xffffffffu;
    uint stride = (a.blocks * 8 + a.tail) * 17;
    bytes w0 = p.w[side] + row * stride + k * 17, w1 = w0 + stride;
    device const uint *x0 = (device const uint *)p.x0 + k * 8 + i, *x1 = (device const uint *)p.x1 + k * 8 + i;
    device const float *s0 = p.s0 + k, *s1 = p.s1 + k;
    float a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    for (uint b = 0; b < a.blocks; b++, w0 += 136, w1 += 136, x0 += 64, x1 += 64, s0 += 8, s1 += 8) {
        MxSums m = mx_block(w0, i, x0, s0, x1, s1, twin);
        a00 = fma(m.z0, m.d0, a00);
        a00 = fma(simd_shuffle_down(m.z0, 16), simd_shuffle_down(m.d0, 16), a00);
        if (twin) {
            a01 = fma(m.z1, m.d1, a01);
            a01 = fma(simd_shuffle_down(m.z1, 16), simd_shuffle_down(m.d1, 16), a01);
        }
        if (two) {
            MxSums n = mx_block(w1, i, x0, s0, x1, s1, twin);
            a10 = fma(n.z0, n.d0, a10);
            a10 = fma(simd_shuffle_down(n.z0, 16), simd_shuffle_down(n.d0, 16), a10);
            if (twin) {
                a11 = fma(n.z1, n.d1, a11);
                a11 = fma(simd_shuffle_down(n.z1, 16), simd_shuffle_down(n.d1, 16), a11);
            }
        }
    }
    // The blocks past the last 256 columns: lanes beyond them read nothing and add zeros.
    MxSums m = {0, 0, 0, 0}, n = {0, 0, 0, 0};
    if (k < a.tail) {
        m = mx_block(w0, i, x0, s0, x1, s1, twin);
        if (two) n = mx_block(w1, i, x0, s0, x1, s1, twin);
    }
    if (a.tail & 4) {
        a00 = fma(m.z0, m.d0, a00); a01 = fma(m.z1, m.d1, a01);
        a10 = fma(n.z0, n.d0, a10); a11 = fma(n.z1, n.d1, a11);
    }
    a00 += simd_shuffle_down(a00, 4); a00 += simd_shuffle_down(a00, 8);
    a10 += simd_shuffle_down(a10, 4); a10 += simd_shuffle_down(a10, 8);
    if (twin) {
        a01 += simd_shuffle_down(a01, 4); a01 += simd_shuffle_down(a01, 8);
        a11 += simd_shuffle_down(a11, 4); a11 += simd_shuffle_down(a11, 8);
    }
    for (uint j = a.tail & 4; j < a.tail; j++) {            // lane 0 takes them from the lanes that have them
        MxSums f = m, g = n;
        if (j) {
            ushort from = ushort(4 * j);
            f.z0 = simd_shuffle_down(m.z0, from); f.d0 = simd_shuffle_down(m.d0, from);
            f.z1 = simd_shuffle_down(m.z1, from); f.d1 = simd_shuffle_down(m.d1, from);
            g.z0 = simd_shuffle_down(n.z0, from); g.d0 = simd_shuffle_down(n.d0, from);
            g.z1 = simd_shuffle_down(n.z1, from); g.d1 = simd_shuffle_down(n.d1, from);
        }
        a00 = fma(f.z0, f.d0, a00); a01 = fma(f.z1, f.d1, a01);
        a10 = fma(g.z0, g.d0, a10); a11 = fma(g.z1, g.d1, a11);
    }
    if (!l) {
        uint base0 = ((p.slot0 << a.dual) | side) * a.out_stride + row;
        a.out[base0] = a00;
        if (two) a.out[base0 + 1] = a10;
        if (twin) {
            uint base1 = ((p.slot1 << a.dual) | side) * a.out_stride + row;
            a.out[base1] = a01;
            if (two) a.out[base1 + 1] = a11;
        }
    }
}

// FP32 division on the GPU can differ from FDIV by an ulp. Refine the
// quotient and compare the fused residual with the midpoint to its
// neighbour. A ties-to-even decision matters at quantizer boundaries.
inline float quotient(float a, float b) {
    float q = a / b;
    float r = fma(-q, b, a);
    q = fma(r, 1.0f / b, q);
    r = fma(-q, b, a);
    float next = as_type<float>(as_type<uint>(q) + (signbit(q) == signbit(r) ? 1u : -1u));
    float diff = abs(next - q) * b;
    return (2 * abs(r) > diff || (2 * abs(r) == diff && (as_type<uint>(q) & 1))) ? next : q;
}

// One SIMD group packs the activation of 32 columns. Match GATED in
// vec.S and the distinct shared and routed quantizers in kernels.S.
// Oai is the unit of gpt-oss as k_silu_mul_clamped computes it: the gate at most 7 and 1.702 times that in the exponent, up
// within 7 of zero and one more. The biases of gate and up come before the weight of the router, as in expert_glu.
struct Pack {
    device const float *input;
    device char *output;
    uint ff, wide;
    float weight[16];
    uint biased;
    device const float *bias[32];           // [pair][gate, up]
};
struct Silu { enum { OAI = 0 }; };
struct Oai  { enum { OAI = 1 }; };
template <typename U> kernel void pack(constant Pack &a [[buffer(0)]], GROUP, SIMD) {
    uint i = t.x * nsg + sg, j = 32 * i + l;
    if (32 * i >= a.ff) return;
    device const float *p = a.input + 2 * t.y * a.ff;
    float g = p[j], u = p[j + a.ff];
    if (a.biased) { g += a.bias[2 * t.y][j]; u += a.bias[2 * t.y + 1][j]; }
    g *= a.weight[t.y]; u *= a.weight[t.y];
    if (U::OAI) { g = min(g, 7.f); u = clamp(u, -7.f, 7.f) + 1.f; }
    float x = clamp(U::OAI ? g * 1.702f : g, -88.f, 87.f);
    float n = fma(x, -1.44269502f, 12583039.f);
    x = fma(n - 12583039.f, 0.693147182f, x);
    float k = as_type<float>(as_type<uint>(n) << 23);
    float v = fma(x, -0.00829027221f, 0.0418981612f);
    v = fma(v, x, -0.166676387f);
    v = fma(v, x, 0.499991477f);
    v = fma(v, x, -0.999999702f);
    float below = fma(k, v * x, k + 1.f);
    float act = U::OAI ? quotient(g, below) * u : quotient(g * u, below);
    float peak = simd_max(abs(act));
    float factor = a.wide ? 16319.f : 127.f;
    float mul = peak == 0 ? 0 : quotient(factor, peak);
    int q = int(rint(act * mul));
    device char *out = a.output + t.y * (a.ff + a.ff / 8);
    out[j] = char(a.wide ? (q + 64) >> 7 : q);
    if (!l) ((device float *)(out + a.ff))[i] = peak * (a.wide ? 128.f / 16319.f : 1.f / 127.f);
}
EXPORT("experts_pack", pack<Silu>)
EXPORT("experts_pack_oai", pack<Oai>)

// Two W2 vocabulary screens in one pass. Each SIMD group reads one
// 16-row tile. Four rows share a word, eight lanes share the columns.
// Only integer additions are reordered. The CPU applies the column fix.
struct ScreenPair {
    device const uint *w;
    device const char4 *x;
    device float *scores;
    uint cols, stride;
    float bias0, bias1;
};
inline int w2_dot(short4 w, short4 x) {
    short4 p = w * x;
    return int(p.x + p.y + p.z + p.w);
}
kernel void experts_screen_pair(constant ScreenPair &a [[buffer(0)]], GROUP, SIMD) {
    uint group = t.x * nsg + sg, r = l & 3, c = l >> 2;
    device const uint *w = a.w + ulong(group) * (a.cols + 16);
    int4 s0 = 0, s1 = 0;
    for (uint j = c; j < a.cols / 4; j += 8) {
        uint q = w[16 + 4 * j + r];
        short4 x = short4(a.x[j]), y = short4(a.x[j + a.cols / 4]);
        UNROLL for (uint k = 0; k < 4; k++) {
            short4 b = short4(as_type<uchar4>((q >> (2 * k)) & 0x03030303u));
            s0[k] += w2_dot(b, x);
            s1[k] += w2_dot(b, y);
        }
    }
    for (uint i = 16; i >= 4; i >>= 1) {
        s0 += simd_shuffle_down(s0, i);
        s1 += simd_shuffle_down(s1, i);
    }
    if (c == 0) {
        UNROLL for (uint k = 0; k < 4; k++) {
            uint row = group * 16 + 4 * k + r;
            float scale = as_type<float>(w[4 * k + r]);
            a.scores[row] = (float(s0[k]) - a.bias0) * scale;
            a.scores[row + a.stride] = (float(s1[k]) - a.bias1) * scale;
        }
    }
}

struct ScreenOne {
    device const uint *w;
    device const char4 *x;
    device float *scores;
    uint cols;
    float bias0;
};
kernel void experts_screen_one(constant ScreenOne &a [[buffer(0)]], GROUP, SIMD) {
    uint group = t.x * nsg + sg, r = l & 3, c = l >> 2;
    device const uint *w = a.w + ulong(group) * (a.cols + 16);
    int4 s0 = 0;
    for (uint j = c; j < a.cols / 4; j += 8) {
        uint q = w[16 + 4 * j + r];
        short4 x = short4(a.x[j]);
        UNROLL for (uint k = 0; k < 4; k++) {
            short4 b = short4(as_type<uchar4>((q >> (2 * k)) & 0x03030303u));
            s0[k] += w2_dot(b, x);
        }
    }
    for (uint i = 16; i >= 4; i >>= 1) s0 += simd_shuffle_down(s0, i);
    if (c == 0) {
        UNROLL for (uint k = 0; k < 4; k++) {
            uint row = group * 16 + 4 * k + r;
            float scale = as_type<float>(w[4 * k + r]);
            a.scores[row] = (float(s0[k]) - a.bias0) * scale;
        }
    }
}
