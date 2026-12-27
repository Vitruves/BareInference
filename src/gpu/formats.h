// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Weight formats for the GPU. A format says how to read weights; the kernels in products.metal say what to do with them.
// Codes become floats through unpack_snorm4x8, one instruction for four of them, hence scales 127 times too large.
#pragma once
#include <metal_stdlib>
using namespace metal;
#include "../format/iq2.h"
#include "../format/iq3.h"

struct Args {                               // the same for all kernels, see metal.h
    device uchar *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7, *p8, *p9;
    uint u0, u1, u2, u3, u4, u5, u6, u7;
};
#define GROUP   uint2 t [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]
#define SIMD    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]
#define UNROLL  _Pragma("clang loop unroll(full)")
#define EXPORT(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;

typedef device const uchar *bytes;
template <typename T> inline T at(bytes p) { return *(device const T *)p; }
inline uint  u32(bytes p) { return as_type<uint>(ushort2(at<packed_ushort2>(p))); }        // 2-byte aligned
inline uint2 u64(bytes p) { return as_type<uint2>(ushort4(at<packed_ushort4>(p))); }
inline float4 codes(uint c) { return unpack_snorm4x8_to_float(c); }                        // 4 signed bytes / 127
inline float4 below(uint c, uint zero) { return codes((c + (0x80u - zero) * 0x01010101u) ^ 0x80808080u); }   // 4 x (byte - zero) / 127
inline half4  codes_h(uint c) { return unpack_snorm4x8_to_half(c); }
inline half4  below_h(uint c, uint zero) { return codes_h((c + (0x80u - zero) * 0x01010101u) ^ 0x80808080u); }
inline uint spread(uint bits) { return (bits & 15) * 0x00204081u & 0x01010101u; }          // 4 bits -> 4 bytes

// Four 4-bit indices (one per byte) -> four values / 127
constant float NONLINEAR[16] = {-1, -104 / 127.f, -83 / 127.f, -65 / 127.f, -49 / 127.f, -35 / 127.f, -22 / 127.f, -10 / 127.f,
                                1 / 127.f, 13 / 127.f, 25 / 127.f, 38 / 127.f, 53 / 127.f, 69 / 127.f, 89 / 127.f, 113 / 127.f};
constant float MINIFLOAT[16] = {0, 1 / 127.f, 2 / 127.f, 3 / 127.f, 4 / 127.f, 6 / 127.f, 8 / 127.f, 12 / 127.f, -0.f, -1 / 127.f, -2 / 127.f, -3 / 127.f, -4 / 127.f, -6 / 127.f, -8 / 127.f, -12 / 127.f};
// Exact power-of-2 / integer FP16 LUTs (zero mantissa rounding, zero FP16 overflow!)
constant half NONLINEAR_H[16] = {-127 / 128.0h, -104 / 128.0h, -83 / 128.0h, -65 / 128.0h, -49 / 128.0h, -35 / 128.0h, -22 / 128.0h, -10 / 128.0h,
                                   1 / 128.0h,   13 / 128.0h,  25 / 128.0h,  38 / 128.0h,  53 / 128.0h,  69 / 128.0h,  89 / 128.0h, 113 / 128.0h};
constant half MINIFLOAT_H[16] = {0, 1, 2, 3, 4, 6, 8, 12, -0.0h, -1, -2, -3, -4, -6, -8, -12};
inline half4 look_h(constant half *table, uint q) { return half4(table[q & 15], table[q >> 8 & 15], table[q >> 16 & 15], table[q >> 24 & 15]); }
// Optimal 1+5+10 hexagonal 2D Gaussian 16-centroid codebook / 127 (matches bare_vq2_cb0/1 in simd.c)
constant float2 VQ2_CB[16] = {
    {   0 / 127.f,    0 / 127.f}, {  52 / 127.f,   15 / 127.f}, {   1 / 127.f,   55 / 127.f}, { -52 / 127.f,   18 / 127.f},
    { -35 / 127.f,  -43 / 127.f}, {  31 / 127.f,  -45 / 127.f}, { 122 / 127.f,   36 / 127.f}, {  65 / 127.f,   85 / 127.f},
    {   3 / 127.f,  127 / 127.f}, { -61 / 127.f,   89 / 127.f}, {-119 / 127.f,   43 / 127.f}, {-105 / 127.f,  -30 / 127.f},
    { -77 / 127.f, -100 / 127.f}, {  -4 / 127.f, -107 / 127.f}, {  72 / 127.f, -105 / 127.f}, { 101 / 127.f,  -36 / 127.f}
};
inline float4 look(constant float *table, uint q) { return float4(table[q & 15], table[q >> 8 & 15], table[q >> 16 & 15], table[q >> 24 & 15]); }

// ---- GGUF rows. Turn = 256 columns, w = its first byte, lane l reads 8 of its weights: (a, b) * d + m.
// NIBBLES: a and b are 16 columns apart, as in the formats that put column i + 16 beside column i; otherwise they follow.
struct Eight  { float4 a, b; float d, m; };
struct EightH { half4  a, b; float d, m; };
inline uint first(bool nibbles, uint l) { return nibbles ? (l >> 2) * 8 + (l & 3) : l * 2; }     // a's column / 4
inline uint second(bool nibbles) { return nibbles ? 4 : 1; }                                     // from a to b

struct F32   { enum { BYTES = 1024, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 0 }; static Eight get(bytes w, uint l) { w += l * 32; return {at<float4>(w), at<float4>(w + 16), 1, 0}; } };
struct F16   { enum { BYTES = 512, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 0 };  static Eight get(bytes w, uint l) { w += l * 16; return {float4(at<half4>(w)), float4(at<half4>(w + 8)), 1, 0}; } };
struct BF16  { enum { BYTES = 512, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 0 };
    static Eight get(bytes w, uint l) { w += l * 16; return {as_type<float4>(uint4(at<ushort4>(w)) << 16), as_type<float4>(uint4(at<ushort4>(w + 8)) << 16), 1, 0}; } };
struct Q8_0  { enum { BYTES = 272, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) { w += (l >> 2) * 34; uint2 q = u64(w + 2 + (l & 3) * 8); return {codes(q.x), codes(q.y), at<half>(w) * 127.0f, 0}; }
    static EightH get_h(bytes w, uint l) { w += (l >> 2) * 34; uint2 q = u64(w + 2 + (l & 3) * 8); return {codes_h(q.x), codes_h(q.y), at<half>(w) * 127.0f, 0}; } };
struct Q4_0  { enum { BYTES = 144, NIBBLES = 1, HAS_MIN = 0, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        w += (l >> 2) * 18; uint q = u32(w + 2 + (l & 3) * 4);
        return {below(q & 0x0F0F0F0Fu, 8), below(q >> 4 & 0x0F0F0F0Fu, 8), at<half>(w) * 127.0f, 0};
    }
    static EightH get_h(bytes w, uint l) {
        w += (l >> 2) * 18; uint q = u32(w + 2 + (l & 3) * 4);
        return {below_h(q & 0x0F0F0F0Fu, 8), below_h(q >> 4 & 0x0F0F0F0Fu, 8), at<half>(w) * 127.0f, 0};
    } };
struct Q4_1  { enum { BYTES = 160, NIBBLES = 1, HAS_MIN = 1, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        w += (l >> 2) * 20; uint q = at<uint>(w + 4 + (l & 3) * 4); half2 dm = at<half2>(w);
        return {codes(q & 0x0F0F0F0Fu), codes(q >> 4 & 0x0F0F0F0Fu), dm.x * 127.0f, dm.y};
    }
    static EightH get_h(bytes w, uint l) {
        w += (l >> 2) * 20; uint q = at<uint>(w + 4 + (l & 3) * 4); half2 dm = at<half2>(w);
        return {codes_h(q & 0x0F0F0F0Fu), codes_h(q >> 4 & 0x0F0F0F0Fu), dm.x * 127.0f, dm.y};
    } };
struct Q5_0  { enum { BYTES = 176, NIBBLES = 1, HAS_MIN = 0, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        w += (l >> 2) * 22; uint h = u32(w + 2) >> (l & 3) * 4, q = u32(w + 6 + (l & 3) * 4);
        return {below(q & 0x0F0F0F0Fu | spread(h) << 4, 16), below(q >> 4 & 0x0F0F0F0Fu | spread(h >> 16) << 4, 16), at<half>(w) * 127.0f, 0};
    }
    static EightH get_h(bytes w, uint l) {
        w += (l >> 2) * 22; uint h = u32(w + 2) >> (l & 3) * 4, q = u32(w + 6 + (l & 3) * 4);
        return {below_h(q & 0x0F0F0F0Fu | spread(h) << 4, 16), below_h(q >> 4 & 0x0F0F0F0Fu | spread(h >> 16) << 4, 16), at<half>(w) * 127.0f, 0};
    } };
struct Q5_1  { enum { BYTES = 192, NIBBLES = 1, HAS_MIN = 1, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        w += (l >> 2) * 24; uint h = at<uint>(w + 4) >> (l & 3) * 4, q = at<uint>(w + 8 + (l & 3) * 4); half2 dm = at<half2>(w);
        return {codes(q & 0x0F0F0F0Fu | spread(h) << 4), codes(q >> 4 & 0x0F0F0F0Fu | spread(h >> 16) << 4), dm.x * 127.0f, dm.y};
    }
    static EightH get_h(bytes w, uint l) {
        w += (l >> 2) * 24; uint h = at<uint>(w + 4) >> (l & 3) * 4, q = at<uint>(w + 8 + (l & 3) * 4); half2 dm = at<half2>(w);
        return {codes_h(q & 0x0F0F0F0Fu | spread(h) << 4), codes_h(q >> 4 & 0x0F0F0F0Fu | spread(h >> 16) << 4), dm.x * 127.0f, dm.y};
    } };
struct IQ4_NL { enum { BYTES = 144, NIBBLES = 1, HAS_MIN = 0, HALF_DOT = 0 };
    static Eight get(bytes w, uint l) { w += (l >> 2) * 18; uint q = u32(w + 2 + (l & 3) * 4); return {look(NONLINEAR, q), look(NONLINEAR, q >> 4), at<half>(w) * 127.0f, 0}; } };
struct MXFP4 { enum { BYTES = 136, NIBBLES = 1, HAS_MIN = 0, HALF_DOT = 0 };
    static Eight get(bytes w, uint l) {
        w += (l >> 2) * 17; uint e = w[0], q = as_type<uint>(uchar4(at<packed_uchar4>(w + 1 + (l & 3) * 4)));
        return {look(MINIFLOAT, q), look(MINIFLOAT, q >> 4), as_type<float>(e < 2 ? 0x00200000u << e : e - 1 << 23) * 127, 0};
    } };
struct Q2_K  { enum { BYTES = 84, NIBBLES = 0, HAS_MIN = 1, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        uint2 q = at<uint2>(w + 16 + (l >> 4) * 32 + (l & 3) * 8) >> (l >> 2 & 3) * 2 & 0x03030303u; uint s = w[l >> 1]; half2 dm = at<half2>(w + 80);
        return {codes(q.x), codes(q.y), dm.x * 127.0f * (s & 15), -float(dm.y) * (s >> 4)};
    }
    static EightH get_h(bytes w, uint l) {
        uint2 q = at<uint2>(w + 16 + (l >> 4) * 32 + (l & 3) * 8) >> (l >> 2 & 3) * 2 & 0x03030303u; uint s = w[l >> 1]; half2 dm = at<half2>(w + 80);
        return {codes_h(q.x), codes_h(q.y), dm.x * 127.0f * (s & 15), -float(dm.y) * (s >> 4)};
    } };
struct Q3_K  { enum { BYTES = 110, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        uint i = l >> 1, j = l >> 2 & 3, lo = u32(w + 96 + (i & 4)) >> (i & 3) * 8 + (i & 8) / 2, hi = u32(w + 104) >> (i & 3) * 8 + (i >> 2) * 2;
        uint2 q = u64(w + 32 + (l >> 4) * 32 + (l & 3) * 8) >> j * 2 & 0x03030303u | (u64(w + (l & 3) * 8) >> (l >> 4) * 4 + j & 0x01010101u) << 2;
        return {below(q.x, 4), below(q.y, 4), at<half>(w + 108) * 127.0f * (int(lo & 15 | (hi & 3) << 4) - 32), 0};
    }
    static EightH get_h(bytes w, uint l) {
        uint i = l >> 1, j = l >> 2 & 3, lo = u32(w + 96 + (i & 4)) >> (i & 3) * 8 + (i & 8) / 2, hi = u32(w + 104) >> (i & 3) * 8 + (i >> 2) * 2;
        uint2 q = u64(w + 32 + (l >> 4) * 32 + (l & 3) * 8) >> j * 2 & 0x03030303u | (u64(w + (l & 3) * 8) >> (l >> 4) * 4 + j & 0x01010101u) << 2;
        return {below_h(q.x, 4), below_h(q.y, 4), at<half>(w + 108) * 127.0f * (int(lo & 15 | (hi & 3) << 4) - 32), 0};
    } };
inline float2 scales(bytes w, uint s) {     // of sub-block s (0..7) in Q4_K and Q5_K: 6 bits each, for scale and minimum
    uint3 b = uint3(at<packed_uint3>(w + 4)) >> (s & 3) * 8;
    uint2 v = s < 4 ? b.xy & 63 : uint2(b.z, b.z >> 4) & 15 | b.xy >> 2 & 48;
    return float2(at<half2>(w)) * float2(v) * float2(127, -1);
}
struct Q4_K  { enum { BYTES = 144, NIBBLES = 0, HAS_MIN = 1, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        uint2 q = at<uint2>(w + 16 + (l >> 3) * 32 + (l & 3) * 8) >> (l & 4) & 0x0F0F0F0Fu; float2 s = scales(w, l >> 2);
        return {codes(q.x), codes(q.y), s.x, s.y};
    }
    static EightH get_h(bytes w, uint l) {
        uint2 q = at<uint2>(w + 16 + (l >> 3) * 32 + (l & 3) * 8) >> (l & 4) & 0x0F0F0F0Fu; float2 s = scales(w, l >> 2);
        return {codes_h(q.x), codes_h(q.y), s.x, s.y};
    } };
struct Q5_K  { enum { BYTES = 176, NIBBLES = 0, HAS_MIN = 1, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        uint2 q = at<uint2>(w + 48 + (l >> 3) * 32 + (l & 3) * 8) >> (l & 4) & 0x0F0F0F0Fu | (at<uint2>(w + 16 + (l & 3) * 8) >> (l >> 2) & 0x01010101u) << 4;
        float2 s = scales(w, l >> 2);
        return {codes(q.x), codes(q.y), s.x, s.y};
    }
    static EightH get_h(bytes w, uint l) {
        uint2 q = at<uint2>(w + 48 + (l >> 3) * 32 + (l & 3) * 8) >> (l & 4) & 0x0F0F0F0Fu | (at<uint2>(w + 16 + (l & 3) * 8) >> (l >> 2) & 0x01010101u) << 4;
        float2 s = scales(w, l >> 2);
        return {codes_h(q.x), codes_h(q.y), s.x, s.y};
    } };
struct Q6_K  { enum { BYTES = 210, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        uint c = l >> 4, j = l >> 2 & 3, o = (l & 3) * 8;
        uint2 q = u64(w + c * 64 + (j & 1) * 32 + o) >> (j & 2) * 2 & 0x0F0F0F0Fu | (u64(w + 128 + c * 32 + o) >> j * 2 & 0x03030303u) << 4;
        return {below(q.x, 32), below(q.y, 32), at<half>(w + 208) * 127.0f * at<char>(w + 192 + (l >> 1)), 0};
    }
    static EightH get_h(bytes w, uint l) {
        uint c = l >> 4, j = l >> 2 & 3, o = (l & 3) * 8;
        uint2 q = u64(w + c * 64 + (j & 1) * 32 + o) >> (j & 2) * 2 & 0x0F0F0F0Fu | (u64(w + 128 + c * 32 + o) >> j * 2 & 0x03030303u) << 4;
        return {below_h(q.x, 32), below_h(q.y, 32), at<half>(w + 208) * 127.0f * at<char>(w + 192 + (l >> 1)), 0};
    } };
struct IQ4_XS { enum { BYTES = 136, NIBBLES = 1, HAS_MIN = 0, HALF_DOT = 0 };
    static Eight get(bytes w, uint l) {
        uint s = l >> 2, q = at<uint>(w + 8 + s * 16 + (l & 3) * 4), v = w[4 + s / 2] >> (s & 1) * 4 & 15 | (at<ushort>(w + 2) >> s * 2 & 3) << 4;
        return {look(NONLINEAR, q), look(NONLINEAR, q >> 4), at<half>(w) * 127.0f * (int(v) - 32), 0};
    } };
constant uint IQ3_GRID[768] = {IQ3_XXS_GRID, IQ3_S_GRID};
inline uint negate(uint sizes, uint signs) { uint o = spread(signs); return (sizes ^ o * 255) + o; }                // 4 bytes, none of them 0
struct IQ3_XXS { enum { BYTES = 98, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };       // see iq3.h
    static uint2 read(bytes w, uint l, thread float &d) {
        uint v = u32(w + 66 + (l & 28)), s = v >> (l & 3) * 7 & 127; s |= popcount(s) << 7;
        d = at<half>(w) * 31.75f * (v >> 28 << 1 | 1);
        return {negate(IQ3_GRID[w[2 + l * 2]], s), negate(IQ3_GRID[w[3 + l * 2]], s >> 4)};
    }
    static Eight  get  (bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes(q.x), codes(q.y), d, 0}; }
    static EightH get_h(bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes_h(q.x), codes_h(q.y), d, 0}; } };
struct IQ3_S { enum { BYTES = 110, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };
    static uint2 read(bytes w, uint l, thread float &d) {
        uint b = l >> 2, h = uint(w[66 + b]) >> (l & 3) * 2, s = w[74 + l];
        d = at<half>(w) * 127.0f * ((w[106 + b / 2] >> (b & 1) * 4 & 15) << 1 | 1);
        return {negate(IQ3_GRID[256 + (w[2 + l * 2] | (h & 1) << 8)], s), negate(IQ3_GRID[256 + (w[3 + l * 2] | (h & 2) << 7)], s >> 4)};
    }
    static Eight  get  (bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes(q.x), codes(q.y), d, 0}; }
    static EightH get_h(bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes_h(q.x), codes_h(q.y), d, 0}; } };
// The eight magnitudes of an IQ2_S index are constant. Expand the 2-bit
// entries at compile time so each lane loads two words ready for the signs.
struct IQ2Magnitudes {
    uint2 entries[1024];
    static constexpr uint sizes(uint q) {
        q = (q | q << 6 | q << 12 | q << 18) & 0x03030303u;
        return 0x08080808u + q * 17 + (q >> 1 & 0x01010101u);
    }
    constexpr IQ2Magnitudes() : entries{} {
        constexpr ushort packed[] = {IQ2_S_GRID};
        for (uint i = 0; i < 1024; i++) entries[i] = uint2(sizes(packed[i] & 255), sizes(packed[i] >> 8));
    }
};
constant IQ2Magnitudes IQ2_GRID = IQ2Magnitudes();
struct IQ2_S { enum { BYTES = 82, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };
    static uint2 read(bytes w, uint l, thread float &d) {
        uint2 q = IQ2_GRID.entries[w[2 + l] | (uint(w[66 + (l >> 2)]) >> (l & 3) * 2 & 3) << 8];
        uint s = w[34 + l];
        d = at<half>(w) * 15.875f * ((uint(w[74 + (l >> 2)]) >> (l & 2) * 2 & 15) << 1 | 1);
        return {negate(q.x, s), negate(q.y, s >> 4)};
    }
    static Eight  get  (bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes(q.x), codes(q.y), d, 0}; }
    static EightH get_h(bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes_h(q.x), codes_h(q.y), d, 0}; } };
constant ushort IQ2_GRID_XXS[256] = {IQ2_XXS_GRID}, IQ2_GRID_XS[512] = {IQ2_XS_GRID};
struct IQ2_XXS { enum { BYTES = 66, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };
    static uint2 read(bytes w, uint l, thread float &d) {
        uint v = u32(w + 6 + (l >> 2) * 8), s = v >> (l & 3) * 7 & 127, q = IQ2_GRID_XXS[w[2 + (l >> 2) * 8 + (l & 3)]]; s |= popcount(s) << 7;
        d = at<half>(w) * 15.875f * (v >> 28 << 1 | 1);
        return {negate(IQ2Magnitudes::sizes(q & 255), s), negate(IQ2Magnitudes::sizes(q >> 8), s >> 4)};
    }
    static Eight  get  (bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes(q.x), codes(q.y), d, 0}; }
    static EightH get_h(bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes_h(q.x), codes_h(q.y), d, 0}; } };
struct IQ2_XS { enum { BYTES = 74, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };
    static uint2 read(bytes w, uint l, thread float &d) {
        uint v = at<ushort>(w + 2 + l * 2), s = v >> 9, q = IQ2_GRID_XS[v & 511]; s |= popcount(s) << 7;
        d = at<half>(w) * 15.875f * ((uint(w[66 + (l >> 2)]) >> (l & 2) * 2 & 15) << 1 | 1);
        return {negate(IQ2Magnitudes::sizes(q & 255), s), negate(IQ2Magnitudes::sizes(q >> 8), s >> 4)};
    }
    static Eight  get  (bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes(q.x), codes(q.y), d, 0}; }
    static EightH get_h(bytes w, uint l) { float d; uint2 q = read(w, l, d); return {codes_h(q.x), codes_h(q.y), d, 0}; } };
struct TQ2_0 { enum { BYTES = 66, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };
    static Eight  get  (bytes w, uint l) {
        uint2 q = u64(w + (l >> 4) * 32 + (l & 3) * 8) >> (l >> 2 & 3) * 2 & 0x03030303u;
        return {below(q.x, 1), below(q.y, 1), at<half>(w + 64) * 127.0f, 0};
    }
    static EightH get_h(bytes w, uint l) {
        uint2 q = u64(w + (l >> 4) * 32 + (l & 3) * 8) >> (l >> 2 & 3) * 2 & 0x03030303u;
        return {below_h(q.x, 1), below_h(q.y, 1), at<half>(w + 64) * 127.0f, 0};
    } };
struct TQ1_0 { enum { BYTES = 54, NIBBLES = 0, HAS_MIN = 0, HALF_DOT = 1 };         // 5 digits of base 3 per byte
    static uint digit(uint q, uint power) { uint4 v = (uint4(q, q >> 8, q >> 16, q >> 24) & 255) * power & 255; v = v * 3 >> 8; return v.x | v.y << 8 | v.z << 16 | v.w << 24; }
    static Eight  get  (bytes w, uint l) {
        uint s = l >> 2, h = l >> 1 & 1, o = (l & 1) * 8, k = s < 5 ? s : l < 30 ? (s - 5) * 2 + h : (l & 1) * 2, from = s < 5 ? h * 16 + o : l < 30 ? 32 + o : 48;
        ulong powers = 0x511B090301ul;
        uint2 q = l < 30 ? u64(w + from) : uint2(u32(w + 48));
        return {below(digit(q.x, powers >> k * 8 & 255), 1), below(digit(q.y, powers >> (l < 30 ? k : k + 1) * 8 & 255), 1), at<half>(w + 52) * 127.0f, 0};
    }
    static EightH get_h(bytes w, uint l) {
        uint s = l >> 2, h = l >> 1 & 1, o = (l & 1) * 8, k = s < 5 ? s : l < 30 ? (s - 5) * 2 + h : (l & 1) * 2, from = s < 5 ? h * 16 + o : l < 30 ? 32 + o : 48;
        ulong powers = 0x511B090301ul;
        uint2 q = l < 30 ? u64(w + from) : uint2(u32(w + 48));
        return {below_h(digit(q.x, powers >> k * 8 & 255), 1), below_h(digit(q.y, powers >> (l < 30 ? k : k + 1) * 8 & 255), 1), at<half>(w + 52) * 127.0f, 0};
    } };

// Two rows of `blocks` x 32 columns times h, read once for both. Uses native half4 dot + skips min-sum when HAS_MIN == 0.
template <typename F, bool HD = F::HALF_DOT> struct DotRows {
    static inline float2 run(bytes w, bytes w2, device const half4 *h, uint blocks, uint l) {
        h += first(F::NIBBLES, l);
        float s = 0, s2 = 0;
        for (uint b = l >> 2, o = 0, c = 0; b < blocks; b += 8, o += F::BYTES, c += 64) {
            float4 x = float4(h[c]), y = float4(h[c + second(F::NIBBLES)]);
            Eight e = F::get(w + o, l), f = F::get(w2 + o, l);
            if (F::HAS_MIN) {
                float sum = dot(x, 1) + dot(y, 1);
                s  += (dot(e.a, x) + dot(e.b, y)) * e.d + sum * e.m;
                s2 += (dot(f.a, x) + dot(f.b, y)) * f.d + sum * f.m;
            } else {
                s  += (dot(e.a, x) + dot(e.b, y)) * e.d;
                s2 += (dot(f.a, x) + dot(f.b, y)) * f.d;
            }
        }
        return simd_sum(float2(s, s2));
    }
};
template <typename F> struct DotRows<F, true> {
    static inline float2 run(bytes w, bytes w2, device const half4 *h, uint blocks, uint l) {
        h += first(F::NIBBLES, l);
        float s = 0, s2 = 0;
        for (uint b = l >> 2, o = 0, c = 0; b < blocks; b += 8, o += F::BYTES, c += 64) {
            half4 x = h[c], y = h[c + second(F::NIBBLES)];
            EightH e = F::get_h(w + o, l), f = F::get_h(w2 + o, l);
            if (F::HAS_MIN) {
                float sum = float(dot(x, half4(1)) + dot(y, half4(1)));
                s  += float(dot(e.a, x) + dot(e.b, y)) * e.d + sum * e.m;
                s2 += float(dot(f.a, x) + dot(f.b, y)) * f.d + sum * f.m;
            } else {
                s  += float(dot(e.a, x) + dot(e.b, y)) * e.d;
                s2 += float(dot(f.a, x) + dot(f.b, y)) * f.d;
            }
        }
        return simd_sum(float2(s, s2));
    }
};
template <typename F> inline float2 dot_rows(bytes w, bytes w2, device const half4 *h, uint blocks, uint l) {
    return DotRows<F>::run(w, w2, h, blocks, l);
}

// ggml's numbers
#define ROW_FORMATS(X) X(0, F32) X(1, F16) X(2, Q4_0) X(3, Q4_1) X(6, Q5_0) X(7, Q5_1) X(8, Q8_0) X(10, Q2_K) X(11, Q3_K) X(12, Q4_K) X(13, Q5_K) \
                       X(14, Q6_K) X(16, IQ2_XXS) X(17, IQ2_XS) X(18, IQ3_XXS) X(20, IQ4_NL) X(21, IQ3_S) X(22, IQ2_S) X(23, IQ4_XS) X(30, BF16) X(34, TQ1_0) X(35, TQ2_0) X(39, MXFP4)

// ---- Tiles of 32 rows x 32 columns: 32 scales (fp16), minimums or not, then for each 4 columns the codes of the 32 rows, so
// that a SIMD group, one lane per row, reads whole cache lines. get = weights of row l in columns 4 g to 4 g + 3, / scale.
inline uint word(bytes w, uint from, uint l) { return ((device const uint *)(w + from))[l]; }
inline float2 scale(bytes w, uint l) { return float2(((device const half *)w)[l] * 127.0f, 0); }
inline float2 affine(bytes w, uint l) { return float2(((device const half *)w)[l] * 127.0f, ((device const half *)w)[32 + l]); }
inline float2 scale_h(bytes w, uint l) { return float2(((device const half *)w)[l], 0); }
inline float2 scale128_h(bytes w, uint l) { return float2(((device const half *)w)[l] * 128.0f, 0); }
inline float2 affine_h(bytes w, uint l) { return float2(((device const half *)w)[l], ((device const half *)w)[32 + l]); }

struct B8  { enum { BYTES = 1088, HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return scale(w, l); }        // also called G8
    static float4 get(bytes w, uint l, uint g) { return codes(word(w, 64 + g * 128, l)); }
    static float2 dm_h(bytes w, uint l) { return scale128_h(w, l); }
    static half4  get_h(bytes w, uint l, uint g) { return half4(as_type<char4>(word(w, 64 + g * 128, l))) * half(0.0078125h); } };
struct G4  { enum { BYTES = 576,  HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return scale(w, l); }        // neighbours share a byte
    static float4 get(bytes w, uint l, uint g) { return below(word(w, 64 + g / 2 * 128, l) >> (g & 1) * 4 & 0x0F0F0F0Fu, 8); }
    static float2 dm_h(bytes w, uint l) { return scale_h(w, l); }
    static half4  get_h(bytes w, uint l, uint g) { return half4(as_type<uchar4>(word(w, 64 + g / 2 * 128, l) >> (g & 1) * 4 & 0x0F0F0F0Fu)) - half4(8); } };
inline uint nibble(bytes w, uint from, uint l, uint g) { return word(w, from + (g & 3) * 128, l) >> (g & 4) & 0x0F0F0F0Fu; }     // columns 16 apart do
inline uint pair(bytes w, uint from, uint l, uint g) { return word(w, from + (g & 1) * 128, l) >> g / 2 * 2 & 0x03030303u; }
inline uint one(bytes w, uint from, uint l, uint g) { return word(w, from, l) >> g & 0x01010101u; }
struct B4  { enum { BYTES = 576,  HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return scale(w, l); }
    static float4 get(bytes w, uint l, uint g) { return below(nibble(w, 64, l, g), 8); }
    static float2 dm_h(bytes w, uint l) { return scale_h(w, l); }
    static half4  get_h(bytes w, uint l, uint g) { return half4(as_type<uchar4>(nibble(w, 64, l, g))) - half4(8); } };
struct B4A { enum { BYTES = 640,  HAS_MIN = 1 }; static float2 dm(bytes w, uint l) { return affine(w, l); }
    static float4 get(bytes w, uint l, uint g) { return codes(nibble(w, 128, l, g)); }
    static float2 dm_h(bytes w, uint l) { return affine_h(w, l); }
    static half4  get_h(bytes w, uint l, uint g) { return half4(as_type<uchar4>(nibble(w, 128, l, g))); } };
struct B4I { enum { BYTES = 576,  HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return scale(w, l); }
    static float4 get(bytes w, uint l, uint g) { return look(NONLINEAR, nibble(w, 64, l, g)); }
    static float2 dm_h(bytes w, uint l) { return scale128_h(w, l); }
    static half4  get_h(bytes w, uint l, uint g) { return look_h(NONLINEAR_H, nibble(w, 64, l, g)); } };
struct B4M { enum { BYTES = 576,  HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return scale(w, l); }
    static float4 get(bytes w, uint l, uint g) { return look(MINIFLOAT, nibble(w, 64, l, g)); }
    static float2 dm_h(bytes w, uint l) { return scale_h(w, l); }
    static half4  get_h(bytes w, uint l, uint g) { return look_h(MINIFLOAT_H, nibble(w, 64, l, g)); } };
struct B2  { enum { BYTES = 384,  HAS_MIN = 1 }; static float2 dm(bytes w, uint l) { return affine(w, l); }
    static float4 get(bytes w, uint l, uint g) { return codes(pair(w, 128, l, g)); }
    static float2 dm_h(bytes w, uint l) { return affine_h(w, l); }
    static half4  get_h(bytes w, uint l, uint g) { return half4(as_type<uchar4>(pair(w, 128, l, g))); } };
struct B3  { enum { BYTES = 448,  HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return scale(w, l); }
    static float4 get(bytes w, uint l, uint g) { return below(pair(w, 64, l, g) | one(w, 320, l, g) << 2, 4); }
    static float2 dm_h(bytes w, uint l) { return scale_h(w, l); }
    static half4  get_h(bytes w, uint l, uint g) { return half4(as_type<uchar4>(pair(w, 64, l, g) | one(w, 320, l, g) << 2)) - half4(4); } };
struct B5  { enum { BYTES = 768,  HAS_MIN = 1 }; static float2 dm(bytes w, uint l) { return affine(w, l); }
    static float4 get(bytes w, uint l, uint g) { return codes(nibble(w, 128, l, g) | one(w, 640, l, g) << 4); }
    static float2 dm_h(bytes w, uint l) { return affine_h(w, l); }
    static half4  get_h(bytes w, uint l, uint g) { return half4(as_type<uchar4>(nibble(w, 128, l, g) | one(w, 640, l, g) << 4)); } };
struct B6  { enum { BYTES = 832,  HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return scale(w, l); }
    static float4 get(bytes w, uint l, uint g) { return below(nibble(w, 64, l, g) | pair(w, 576, l, g) << 4, 32); }
    static float2 dm_h(bytes w, uint l) { return float2(((device const half *)w)[l] * 32.0f, 0); }
    static half4  get_h(bytes w, uint l, uint g) { return (half4(as_type<uchar4>(nibble(w, 64, l, g) | pair(w, 576, l, g) << 4)) - half4(32)) * half(0.03125h); } };
struct B16 { enum { BYTES = 2048, HAS_MIN = 0 }; static float2 dm(bytes, uint) { return float2(1, 0); }
    static float4 get(bytes w, uint l, uint g) { return float4(((device const half4 *)w)[g * 32 + l]); }
    static float2 dm_h(bytes, uint) { return float2(1, 0); }
    static half4  get_h(bytes w, uint l, uint g) { return ((device const half4 *)w)[g * 32 + l]; } };
// Columns 0 to 23 are fp16 numbers below 2, but for 4 free bits in each, where the other columns are. See b12.c
struct B12 { enum { BYTES = 1600, HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return float2(((device const half *)w)[l], 0); }
    static uint2 at(bytes w, uint l, uint g) { return ((device const uint2 *)(w + 64))[g * 32 + l]; }
    static half4 used(uint2 a) { return as_type<half4>(a & 0xbff8bff8u); }
    static half4 gathered(uint2 a, uint2 b, uint2 c) {
        uint2 low = (((c & 0x70007u) << 3 | (b & 0x70007u)) << 3 | (a & 0x70007u)) << 3;
        return as_type<half4>(low | (a & 0x40004000u) << 1 | ((c & 0x40004000u) >> 1 | (b & 0x40004000u)) >> 1); }
    static half4 get_h(bytes w, uint l, uint g) {
        return g < 6 ? used(at(w, l, g)) : gathered(at(w, l, g * 3 - 18), at(w, l, g * 3 - 17), at(w, l, g * 3 - 16)); }
    static float4 get(bytes w, uint l, uint g) { return float4(get_h(w, l, g)); }
    static float2 dm_h(bytes w, uint l) { return dm(w, l); } };
struct VQ2 { enum { BYTES = 320,  HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return scale(w, l); }
    static float4 get(bytes w, uint l, uint g) {
        uint q = word(w, 64 + ((g >> 1) & 1) * 128, l);
        uint sh = (g & 1) * 16 + (g & 4);
        return float4(VQ2_CB[(q >> sh) & 15u], VQ2_CB[(q >> (sh + 8)) & 15u]);
    } };

// Specialized fast threadgroup-LUT dot32 for VQ2: exact integer half2 TG table + native half4 dot
constant half2 VQ2_CB_H[16] = {
    {   0,    0}, {  52,   15}, {   1,   55}, { -52,   18},
    { -35,  -43}, {  31,  -45}, { 122,   36}, {  65,   85},
    {   3,  127}, { -61,   89}, {-119,   43}, {-105,  -30},
    { -77, -100}, {  -4, -107}, {  72, -105}, { 101,  -36}
};
inline float vq2_dot32_tg(bytes w, uint l, device const half4 *h, threadgroup const half2 *cb) {
    float d = float(((device const half *)w)[l]);
    uint q0 = ((device const uint *)(w +  64))[l];
    uint q1 = ((device const uint *)(w + 192))[l];
    float ps = float(dot(half4(cb[(q0 >>  0) & 15u], cb[(q0 >>  8) & 15u]), h[0]))
             + float(dot(half4(cb[(q0 >> 16) & 15u], cb[(q0 >> 24) & 15u]), h[1]))
             + float(dot(half4(cb[(q1 >>  0) & 15u], cb[(q1 >>  8) & 15u]), h[2]))
             + float(dot(half4(cb[(q1 >> 16) & 15u], cb[(q1 >> 24) & 15u]), h[3]))
             + float(dot(half4(cb[(q0 >>  4) & 15u], cb[(q0 >> 12) & 15u]), h[4]))
             + float(dot(half4(cb[(q0 >> 20) & 15u], cb[(q0 >> 28) & 15u]), h[5]))
             + float(dot(half4(cb[(q1 >>  4) & 15u], cb[(q1 >> 12) & 15u]), h[6]))
             + float(dot(half4(cb[(q1 >> 20) & 15u], cb[(q1 >> 28) & 15u]), h[7]));
    return ps * d;
}

// Universal 1+6+12+18+27 hexagonal 2D Gaussian 64-centroid codebook (exact integers in half2, matches bare_vq3_cb0/1)
constant half2 VQ3_CB_H[64] = {
    {   1,    0}, {  22,    5}, {   6,   21}, { -15,   18}, { -18,   -3}, {  -9,  -21}, {  13,  -17}, {  46,   15},
    {  27,   27}, {   9,   43}, { -13,   39}, { -35,   32}, { -36,   10}, { -36,  -12}, { -33,  -32}, { -14,  -42},
    {   8,  -41}, {  31,  -29}, {  38,   -7}, {  65,    0}, {  76,   27}, {  54,   40}, {  32,   49}, {  17,   69},
    { -10,   62}, { -35,   56}, { -63,   43}, { -56,   21}, { -61,    0}, { -56,  -22}, { -62,  -43}, { -35,  -56},
    {  -8,  -64}, {  18,  -71}, {  29,  -51}, {  53,  -46}, {  54,  -22}, {  95,    4}, { 119,   36}, {  85,   61},
    {  49,   71}, {  73,  104}, {  28,  103}, {  -4,   89}, { -14,  127}, { -34,   86}, { -63,   69}, { -74,  105},
    {-105,   54}, { -86,   19}, {-122,    1}, { -85,  -18}, {-104,  -52}, { -78, -102}, { -64,  -70}, { -33,  -85},
    { -23, -123}, {   1,  -93}, {  34, -113}, {  48,  -77}, {  90,  -94}, {  81,  -56}, { 119,  -30}, {  79,  -25}
};
struct VQ3 { enum { BYTES = 448,  HAS_MIN = 0 }; static float2 dm(bytes w, uint l) { return float2(((device const half *)w)[l], 0); }
    static float4 get(bytes w, uint l, uint g) {
        uint q = word(w, 64 + ((g >> 1) & 1) * 128, l);
        uint qh = word(w, 320, l);
        uint sh = (g & 1) * 16 + (g & 4);
        uint hsh = (g & 1) * 16 + ((g >> 1) & 1) * 4 + ((g >> 2) & 1) * 2;
        uint i0 = ((q >> sh) & 15u) | (((qh >> hsh) & 3u) << 4);
        uint i1 = ((q >> (sh + 8)) & 15u) | (((qh >> (hsh + 8)) & 3u) << 4);
        return float4(half4(VQ3_CB_H[i0], VQ3_CB_H[i1]));
    } };
// 92+ GB/s Apple M3 Metal dot32 for VQ3: 4-op vectorized uchar4 bit-unpack + 256B threadgroup half2 LUT + native half4 dot
inline float vq3_dot32_tg(bytes w, uint l, device const half4 *h, threadgroup const half2 *cb) {
    float d = float(((device const half *)w)[l]);
    uint q0 = ((device const uint *)(w +  64))[l];
    uint q1 = ((device const uint *)(w + 192))[l];
    uint qh = ((device const uint *)(w + 320))[l];
    uchar4 i0 = as_type<uchar4>((q0 & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u));
    uchar4 i2 = as_type<uchar4>(((q0 >> 4) & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u));
    uchar4 i1 = as_type<uchar4>((q1 & 0x0f0f0f0fu) | (qh & 0x30303030u));
    uchar4 i3 = as_type<uchar4>(((q1 >> 4) & 0x0f0f0f0fu) | ((qh >> 2) & 0x30303030u));
    float ps = float(dot(half4(cb[i0.x], cb[i0.y]), h[0]))
             + float(dot(half4(cb[i0.z], cb[i0.w]), h[1]))
             + float(dot(half4(cb[i1.x], cb[i1.y]), h[2]))
             + float(dot(half4(cb[i1.z], cb[i1.w]), h[3]))
             + float(dot(half4(cb[i2.x], cb[i2.y]), h[4]))
             + float(dot(half4(cb[i2.z], cb[i2.w]), h[5]))
             + float(dot(half4(cb[i3.x], cb[i3.y]), h[6]))
             + float(dot(half4(cb[i3.z], cb[i3.w]), h[7]));
    return ps * d;
}

#define TILE_FORMATS(X) X(36, B4) X(37, B8) X(38, B4A) X(40, B2) X(41, B3) X(42, B4I) X(43, B4M) X(44, B5) X(45, B6) X(46, B16) X(56, B12)

// ---- .bare v3 32x128 Superblock tiles (B4S = 52, B4AS = 53, VQ2S = 54, VQ3S = 55)
// Native half4 unpack & 5-instruction simd_shuffle_xor WHT-32 for Hadamard-rotated VQ2S/VQ3S!
struct B4S {
    enum { BYTES = 2112, HAS_MIN = 0, IS_WHT = 0 };
    static float2 dm(bytes wsb, uint l) { return float2(((device const half *)wsb)[l], 0); }
    static half4 get_h(bytes wsb, uint j, uint l, uint g) {
        return half4(as_type<uchar4>(nibble(wsb + 64 + j * 512, 0, l, g) ^ 0x08080808u)) - half4(8);
    }
    static float4 get(bytes wsb, uint j, uint l, uint g) { return float4(get_h(wsb, j, l, g)); }
};
struct B4AS {
    enum { BYTES = 2176, HAS_MIN = 1, IS_WHT = 0 };
    static float2 dm(bytes wsb, uint l) { return float2(((device const half *)wsb)[l], ((device const half *)wsb)[32 + l]); }
    static half4 get_h(bytes wsb, uint j, uint l, uint g) {
        return half4(as_type<uchar4>(nibble(wsb + 128 + j * 512, 0, l, g)));
    }
    static float4 get(bytes wsb, uint j, uint l, uint g) { return float4(get_h(wsb, j, l, g)); }
};
struct VQ2S {
    enum { BYTES = 1088, HAS_MIN = 0, IS_WHT = 1 };
    static float2 dm(bytes wsb, uint l) { return float2(((device const half *)wsb)[l], 0); }
    static float4 get(bytes wsb, uint j, uint l, uint g) {
        bytes qb = wsb + 64 + j * 256;
        uint q = word(qb, ((g >> 1) & 1) * 128, l);
        uint sh = (g & 1) * 16 + (g & 4);
        return float4(half4(VQ2_CB_H[(q >> sh) & 15u], VQ2_CB_H[(q >> (sh + 8)) & 15u]));
    }
};
struct VQ3S {
    enum { BYTES = 1600, HAS_MIN = 0, IS_WHT = 1 };
    static float2 dm(bytes wsb, uint l) { return float2(((device const half *)wsb)[l], 0); }
    static float4 get(bytes wsb, uint j, uint l, uint g) {
        bytes qb = wsb + 64 + j * 384;
        uint q = word(qb, ((g >> 1) & 1) * 128, l);
        uint qh = word(qb, 256, l);
        uint sh = (g & 1) * 16 + (g & 4);
        uint hsh = (g & 1) * 16 + ((g >> 1) & 1) * 4 + ((g >> 2) & 1) * 2;
        uint i0 = ((q >> sh) & 15u) | (((qh >> hsh) & 3u) << 4);
        uint i1 = ((q >> (sh + 8)) & 15u) | (((qh >> (hsh + 8)) & 3u) << 4);
        return float4(half4(VQ3_CB_H[i0], VQ3_CB_H[i1]));
    }
};

// Local 16-point WHT + 1-step cross-lane simd_shuffle_xor(1) -> exact orthonormal WHT-32 across (side=0, side=1)
inline void wht32_pair(thread float4 &v0, thread float4 &v1, thread float4 &v2, thread float4 &v3, uint side) {
    float4 a0 = v0 + v2, a2 = v0 - v2, a1 = v1 + v3, a3 = v1 - v3;
    float4 b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    #define WHT4(v) { float4 _c = float4((v).xy + (v).zw, (v).xy - (v).zw); (v) = float4(_c.x + _c.y, _c.x - _c.y, _c.z + _c.w, _c.z - _c.w); }
    WHT4(b0); WHT4(b1); WHT4(b2); WHT4(b3);
    #undef WHT4
    float4 o0 = simd_shuffle_xor(b0, 1), o1 = simd_shuffle_xor(b1, 1);
    float4 o2 = simd_shuffle_xor(b2, 1), o3 = simd_shuffle_xor(b3, 1);
    constexpr float inv = 0.17677669529663688f;
    v0 = (side ? (o0 - b0) : (o0 + b0)) * inv;
    v1 = (side ? (o1 - b1) : (o1 + b1)) * inv;
    v2 = (side ? (o2 - b2) : (o2 + b2)) * inv;
    v3 = (side ? (o3 - b3) : (o3 + b3)) * inv;
}

inline float vq2s_sub_dot32_tg(bytes qb, uint l, threadgroup const float4 *h, threadgroup const half2 *cb) {
    uint q0 = ((device const uint *)(qb +   0))[l];
    uint q1 = ((device const uint *)(qb + 128))[l];
    return dot(float4(half4(cb[(q0 >>  0) & 15u], cb[(q0 >>  8) & 15u])), h[0])
         + dot(float4(half4(cb[(q0 >> 16) & 15u], cb[(q0 >> 24) & 15u])), h[1])
         + dot(float4(half4(cb[(q1 >>  0) & 15u], cb[(q1 >>  8) & 15u])), h[2])
         + dot(float4(half4(cb[(q1 >> 16) & 15u], cb[(q1 >> 24) & 15u])), h[3])
         + dot(float4(half4(cb[(q0 >>  4) & 15u], cb[(q0 >> 12) & 15u])), h[4])
         + dot(float4(half4(cb[(q0 >> 20) & 15u], cb[(q0 >> 28) & 15u])), h[5])
         + dot(float4(half4(cb[(q1 >>  4) & 15u], cb[(q1 >> 12) & 15u])), h[6])
         + dot(float4(half4(cb[(q1 >> 20) & 15u], cb[(q1 >> 28) & 15u])), h[7]);
}

inline float vq3s_sub_dot32_tg(bytes qb, uint l, threadgroup const float4 *h, threadgroup const half2 *cb) {
    uint q0 = ((device const uint *)(qb +   0))[l];
    uint q1 = ((device const uint *)(qb + 128))[l];
    uint qh = ((device const uint *)(qb + 256))[l];
    uchar4 i0 = as_type<uchar4>((q0 & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u));
    uchar4 i2 = as_type<uchar4>(((q0 >> 4) & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u));
    uchar4 i1 = as_type<uchar4>((q1 & 0x0f0f0f0fu) | (qh & 0x30303030u));
    uchar4 i3 = as_type<uchar4>(((q1 >> 4) & 0x0f0f0f0fu) | ((qh >> 2) & 0x30303030u));
    return dot(float4(half4(cb[i0.x], cb[i0.y])), h[0])
         + dot(float4(half4(cb[i0.z], cb[i0.w])), h[1])
         + dot(float4(half4(cb[i1.x], cb[i1.y])), h[2])
         + dot(float4(half4(cb[i1.z], cb[i1.w])), h[3])
         + dot(float4(half4(cb[i2.x], cb[i2.y])), h[4])
         + dot(float4(half4(cb[i2.z], cb[i2.w])), h[5])
         + dot(float4(half4(cb[i3.x], cb[i3.y])), h[6])
         + dot(float4(half4(cb[i3.z], cb[i3.w])), h[7]);
}

// Row l of a tile times 32 values, x(g) = values 4 g to 4 g + 3
template <typename T, typename X> inline float dot32(bytes w, uint l, X x) {
    float s = 0, sum = 0;
    UNROLL for (uint g = 0; g < 8; g++) {
        float4 v = x(g);
        s += dot(T::get(w, l, g), v);
        if (T::HAS_MIN) sum += dot(v, 1);
    }
    float2 dm = T::dm(w, l);
    return T::HAS_MIN ? (s * dm.x + sum * dm.y) : (s * dm.x);
}
// Exact-integer half4 weight unpack + Apple M3 native f32 += f16 * f16 FMA (zero /127 rounding, full FP32 accuracy!)
template <typename T> inline float dot32_h(bytes w, uint l, device const half4 *h) {
    float s = 0, sum = 0;
    UNROLL for (uint g = 0; g < 8; g++) {
        float4 v = float4(h[g]);
        s += dot(float4(T::get_h(w, l, g)), v);
        if (T::HAS_MIN) sum += dot(v, 1);
    }
    float2 dm = T::dm_h(w, l);
    return T::HAS_MIN ? (s * dm.x + sum * dm.y) : (s * dm.x);
}
