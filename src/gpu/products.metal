// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Matrix products: out = W * h. One kernel for one token, one for a prompt, one for a few tokens, for every format.
// p0 W, p1 h (half), p2 out (float)   u0 columns / 32, u1 stride of h, u2 stride of out, u3 rows, u4 tokens, u5 pieces
#include "formats.h"

// ---- One token. Memory is the limit: each SIMD group reads 2 rows, 8 weights per lane and turn, and h once for both.
template <typename F> kernel void mv(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    uint pair = t.x * nsg + sg;
    if (pair * 2 >= a.u3) return;
    ulong row = ulong(a.u0) * F::BYTES / 8;
    bool two = pair * 2 + 1 < a.u3;
    bytes w = a.p0 + pair * 2 * row;
    float2 r = dot_rows<F>(w, two ? w + row : w, (device const half4 *)a.p1, a.u0, l);
    device float *o = (device float *)a.p2 + pair * 2;
    if (l == 0) { o[0] = r.x; if (two) o[1] = r.y; }
}
// Tiles: the SIMD groups of a threadgroup share the columns of 32 rows. One lane per row.
template <typename T> kernel void mv_tile(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float part[8 * 32];
    bytes w = a.p0 + (ulong(t.x) * a.u0 + sg) * T::BYTES;
    device const half4 *h = (device const half4 *)((device const half *)a.p1 + ulong(t.y) * a.u1) + sg * 8;
    float s = 0;
    for (uint b = sg; b < a.u0; b += nsg, w += nsg * T::BYTES, h += nsg * 8) s += dot32_h<T>(w, l, h);
    part[sg * 32 + l] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg || t.x * 32 + l >= a.u3) return;
    for (uint i = 1; i < nsg; i++) s += part[i * 32 + l];
    ((device float *)a.p2)[ulong(t.y) * a.u2 + t.x * 32 + l] = s;
}

// ---- Several tokens. Computing is the limit: 8x8 matrix products on decoded weights.
// sa holds 32 columns of H rows as 4 rows of H / 8 blocks 8x8, columns first. Rows r and r + 1 are neighbours there, so a lane decodes
// 16 columns of two rows rather than 32 of one, and stores pairs. Weights 4 g to 4 g + 3 of both rows, r even, go to:
template <uint H, typename V> inline void put(threadgroup half *sa, uint r, uint g, V v, V v2) {       // V = float4 or half4
    threadgroup half2 *d = (threadgroup half2 *)(sa + (g / 2 * (H / 8) + r / 8) * 64 + (g & 1) * 32 + (r & 7));
    d[0] = half2(v.x, v2.x); d[4] = half2(v.y, v2.y); d[8] = half2(v.z, v2.z); d[12] = half2(v.w, v2.w);
}
// row = where a row of the matrix begins. load decodes 16 columns, the first or the second (side) of block b, of w and w2 for rows r and r + 1;
// with PARTS = 4 it is 8 columns, a quarter.
template <typename F> struct Rows {
    static bytes row(constant Args &a, uint n) { return a.p0 + ulong(min(n, a.u3 - 1)) * (a.u0 * F::BYTES / 8); }
    template <uint H, uint PARTS = 2> static void load(bytes w, bytes w2, uint b, threadgroup half *sa, uint r, uint side) {
        uint o = b / 8 * F::BYTES;
        UNROLL for (uint i = 0; i < 4 / PARTS; i++) {
            uint l = side * (4 / PARTS) + i, g = F::NIBBLES ? l : l * 2;
            Eight e = F::get(w + o, (b & 7) * 4 + l), f = F::get(w2 + o, (b & 7) * 4 + l);
            put<H>(sa, r, g, e.a * e.d + e.m, f.a * f.d + f.m);
            put<H>(sa, r, F::NIBBLES ? g + 4 : g + 1, e.b * e.d + e.m, f.b * f.d + f.m);
        }
    }
};
template <typename T> struct Tiles {
    static bytes row(constant Args &a, uint n) { return a.p0 + ulong(min(n, a.u3 - 1) / 32) * (a.u0 * T::BYTES); }
    template <uint H> static void load(bytes w, bytes, uint b, threadgroup half *sa, uint r, uint side) {
        w += b * T::BYTES;
        uint l = r & 31;
        float2 d = T::dm(w, l), d2 = T::dm(w, l + 1);
        UNROLL for (uint i = 0; i < 4; i++) {
            uint g = side * 4 + i;
            put<H>(sa, r, g, T::get(w, l, g) * d.x + d.y, T::get(w, l + 1, g) * d2.x + d2.y);
        }
    }
};
// 3 pairs of words hold 16 columns: 12 as they are, 4 in their free bits. A side takes those. The scale is a power of two: exact
template <> struct Tiles<B12> {
    static bytes row(constant Args &a, uint n) { return a.p0 + ulong(min(n, a.u3 - 1) / 32) * (a.u0 * B12::BYTES); }
    template <uint H> static void load(bytes w, bytes, uint b, threadgroup half *sa, uint r, uint side) {
        w += b * B12::BYTES;
        uint l = r & 31;
        half d = ((device const half *)w)[l], d2 = ((device const half *)w)[l + 1];
        uint2 u[3], v[3];
        UNROLL for (uint i = 0; i < 3; i++) {
            u[i] = B12::at(w, l, side * 3 + i); v[i] = B12::at(w, l + 1, side * 3 + i);
            put<H>(sa, r, side * 3 + i, B12::used(u[i]) * d, B12::used(v[i]) * d2);
        }
        put<H>(sa, r, 6 + side, B12::gathered(u[0], u[1], u[2]) * d, B12::gathered(v[0], v[1], v[2]) * d2);
    }
};
// 64 rows x 32 tokens (RB = 8) or 16 (RB = 4) by two SIMD groups, each 8 RB rows x 16 tokens. A load costs about as much as a
// product, so what counts is how many products share it: 64 x 16 per group beats four groups of 32 x 16 by 12 % on an M3.
// decode(b, buf): the part of this lane in the weights of block b. x: 16 tokens of this group. s: of 8 rows (j % RB) and 8 tokens (j / RB) each.
// Double-buffered sa (8 KB = 2 x 4 KB): halves threadgroup_barriers inside the K loop!
template <uint RB, typename L> inline void blocks(L decode, uint n, device const half *x0, uint stride, threadgroup half *sa, uint sg, thread simdgroup_float8x8 *s) {
    uint row = RB == 4 ? sg * 32 : 0;
    device const half *h[] = {x0, x0 + stride * 8};
    UNROLL for (uint j = 0; j < RB * 2; j++) s[j] = simdgroup_float8x8(0);
    for (uint b = 0; b < n; b++) {
        threadgroup half *buf = sa + (b & 1) * 2048;
        decode(b, buf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint k = 0; k < 4; k++) {
            simdgroup_half8x8 w[RB], x[2];
            UNROLL for (uint j = 0; j < RB; j++) simdgroup_load(w[j], buf + (k * 8 + row / 8 + j) * 64, 8);
            UNROLL for (uint j = 0; j < 2; j++) simdgroup_load(x[j], h[j] + k * 8, stride);
            UNROLL for (uint j = 0; j < RB * 2; j++) simdgroup_multiply_accumulate(s[j], x[j / RB], w[j % RB], s[j]);
        }
        h[0] += 32; h[1] += 32;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
template <typename D, uint RB> kernel void mm(constant Args &a [[buffer(0)]], threadgroup half *sa [[threadgroup(0)]], GROUP, SIMD,
                                              uint i [[thread_index_in_threadgroup]]) {
    uint row = RB == 4 ? sg * 32 : 0, tok = t.y * 32 + (RB == 8 ? sg * 16 : 0), r = i & 62;
    bytes w1 = D::row(a, t.x * 64 + r), w2 = D::row(a, t.x * 64 + r + 1);
    simdgroup_float8x8 s[RB * 2];
    blocks<RB>([&](uint b, threadgroup half *buf) { D::template load<64>(w1, w2, b, buf, r, i & 1); }, a.u0, (device const half *)a.p1 + ulong(tok) * a.u1, a.u1, sa, sg, s);
    device float *o = (device float *)a.p2 + ulong(tok) * a.u2 + t.x * 64 + row;
    UNROLL for (uint j = 0; j < RB * 2; j++)
        if (t.x * 64 + row + j % RB * 8 < a.u3) simdgroup_store(s[j], o + j / RB * 8 * a.u2 + j % RB * 8, a.u2);
}
// 64 rows x 64 tokens by four SIMD groups: weights that take long to decode serve twice as many tokens. 1 to 6 % for the formats of
// MM64_FORMATS on an M3, nothing for the others: more groups wait for each other.
template <typename F> kernel void mm64(constant Args &a [[buffer(0)]], threadgroup half *sa [[threadgroup(0)]], GROUP, SIMD, uint i [[thread_index_in_threadgroup]]) {
    uint tok = t.y * 64 + sg * 16, r = i >> 2 << 1;
    bytes w1 = Rows<F>::row(a, t.x * 64 + r), w2 = Rows<F>::row(a, t.x * 64 + r + 1);
    simdgroup_float8x8 s[16];
    blocks<8>([&](uint b, threadgroup half *buf) { Rows<F>::template load<64, 4>(w1, w2, b, buf, r, i & 3); }, a.u0, (device const half *)a.p1 + ulong(tok) * a.u1, a.u1, sa, sg, s);
    device float *o = (device float *)a.p2 + ulong(tok) * a.u2 + t.x * 64;
    UNROLL for (uint j = 0; j < 16; j++) if (t.x * 64 + j % 8 * 8 < a.u3) simdgroup_store(s[j], o + j / 8 * 8 * a.u2 + j % 8 * 8, a.u2);
}
EXPORT("mm64_11", mm64<Q3_K>) EXPORT("mm64_12", mm64<Q4_K>) EXPORT("mm64_13", mm64<Q5_K>) EXPORT("mm64_14", mm64<Q6_K>) EXPORT("mm64_16", mm64<IQ2_XXS>)
EXPORT("mm64_17", mm64<IQ2_XS>) EXPORT("mm64_21", mm64<IQ3_S>) EXPORT("mm64_22", mm64<IQ2_S>) EXPORT("mm64_34", mm64<TQ1_0>)
// ---- Experts (experts.c). A pair is a token and an expert that it chose; the pairs of an expert are neighbours. A piece is up to 32
// (RB = 8) or 16 (RB = 4) pairs of one expert, so that a single dispatch computes pieces of many experts.
struct Piece { device const uchar *w[3]; uint first, n; };                  // gate, up, down; its pairs, counted from the first of the round
// x of each pair: p0 token of each pair, p1 x (float), p2 out   u0 columns
kernel void experts_in(constant Args &a [[buffer(0)]], GROUP) {
    device const float4 *x = (device const float4 *)((device const float *)a.p1 + ulong(((device const uint *)a.p0)[t.x]) * a.u0);
    device half4 *o = (device half4 *)((device half *)a.p2 + ulong(t.x) * a.u0);
    for (uint i = l; i < a.u0 / 4; i += 32) o[i] = half4(x[i]);
}
// M = 2: out = silu(gate x) (up x); M = 1: out = down x. 64 rows (t.x) of piece t.y.   p0 pieces, p1 x, p2 out   u0 columns / 32, u1, u2 strides
template <typename F, uint M, uint RB> kernel void experts(constant Args &a [[buffer(0)]], threadgroup half *sa [[threadgroup(0)]], GROUP, SIMD,
                                                           uint i [[thread_index_in_threadgroup]]) {
    threadgroup float part[M * RB * 4 * 64];
    device const Piece &q = ((device const Piece *)a.p0)[t.y];
    ulong bytes_row = a.u0 * F::BYTES / 8;
    uint row = RB == 4 ? sg * 32 : 0, tok = RB == 8 ? sg * 16 : 0;
    UNROLL for (uint m = 0; m < M; m++) {
        bytes w = q.w[M == 1 ? 2 : m] + (t.x * 64 + (i & 62)) * bytes_row;
        simdgroup_float8x8 s[RB * 2];
        blocks<RB>([&](uint b, threadgroup half *buf) { Rows<F>::template load<64>(w, w + bytes_row, b, buf, i & 62, i & 1); },
                   a.u0, (device const half *)a.p1 + ulong(q.first + tok) * a.u1, a.u1, sa, sg, s);
        UNROLL for (uint j = 0; j < RB * 2; j++) simdgroup_store(s[j], part + (m * RB * 4 + tok + j / RB * 8) * 64 + row + j % RB * 8, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half *o = (device half *)a.p2 + ulong(q.first) * a.u2 + t.x * 64 + i;
    for (uint k = 0; k < q.n; k++) {
        float v = part[k * 64 + i];
        if (M == 1) {
            o[k * a.u2] = half(v);
        } else {
            float u = part[(RB * 4 + k) * 64 + i];
            if (a.p3) {
                float wf = ((device const float *)a.p3)[q.first + k];
                v *= wf; u *= wf;
            }
            o[k * a.u2] = half(v / (1 + exp(-v)) * u);
        }
    }
}
#define EXPERT_KERNELS(n, F) EXPORT("glu_" #n, experts<F, 2, 8>) EXPORT("glu16_" #n, experts<F, 2, 4>) \
                             EXPORT("down_" #n, experts<F, 1, 8>) EXPORT("down16_" #n, experts<F, 1, 4>)
EXPERT_KERNELS(2, Q4_0) EXPERT_KERNELS(8, Q8_0) EXPERT_KERNELS(12, Q4_K) EXPERT_KERNELS(13, Q5_K) EXPERT_KERNELS(14, Q6_K)
EXPERT_KERNELS(18, IQ3_XXS) EXPERT_KERNELS(21, IQ3_S) EXPERT_KERNELS(22, IQ2_S) EXPERT_KERNELS(23, IQ4_XS)
EXPERT_KERNELS(3, Q4_1) EXPERT_KERNELS(6, Q5_0) EXPERT_KERNELS(7, Q5_1) EXPERT_KERNELS(10, Q2_K) EXPERT_KERNELS(11, Q3_K)
EXPERT_KERNELS(16, IQ2_XXS) EXPERT_KERNELS(17, IQ2_XS) EXPERT_KERNELS(20, IQ4_NL) EXPERT_KERNELS(39, MXFP4)
// y of token t.x = sum of weight * out over those of its pairs that are in this round, p0 [token][rank] pair, p1 [token][rank] weight, p2 y, p3 out
// u0 columns, u1 ranks, u2 stride of p1, u3 first pair of the round, u4 how many, u5 1: the first round, y begins at 0
kernel void experts_sum(constant Args &a [[buffer(0)]], GROUP) {
    device const uint *pair = (device const uint *)a.p0 + t.x * a.u1;
    device const float *w = (device const float *)a.p1 + t.x * a.u2;
    device float4 *y = (device float4 *)((device float *)a.p2 + ulong(t.x) * a.u0);
    for (uint i = l; i < a.u0 / 4; i += 32) {
        float4 s = a.u5 ? 0 : y[i];
        for (uint j = 0; j < a.u1; j++) {
            uint p = pair[j] - a.u3;
            float wj = a.p1 ? w[j] : 1.0f;
            if (p < a.u4) s += wj * float4(((device const half4 *)((device const half *)a.p3 + ulong(p) * a.u0))[i]);
        }
        y[i] = s;
    }
}

// 2 to 8 tokens, 32 rows per threadgroup using hardware simdgroup_half8x8 tensor cores.
// Supports nsg = 1..4 SIMD groups sharing K via private 2 KB sa slices (8 KB total, zero barriers in K loop) + u5 split-K.
template <typename D> kernel void mm_few(constant Args &a [[buffer(0)]], threadgroup half *sa [[threadgroup(0)]], GROUP, SIMD) {
    uint row = t.x * 32 + l, n = (a.u0 + a.u5 - 1) / a.u5, b0 = t.y * n, end = min(b0 + n, a.u0);
    bytes w1 = D::row(a, row & ~1u), w2 = D::row(a, row | 1);
    threadgroup half *my_sa = sa + sg * 1024;
    simdgroup_float8x8 s[4];
    UNROLL for (uint j = 0; j < 4; j++) s[j] = simdgroup_float8x8(0);
    for (uint b = b0 + sg; b < end; b += nsg) {
        D::template load<32>(w1, w2, b, my_sa, l & 30, l & 1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint k = 0; k < 4; k++) {
            simdgroup_half8x8 w, x;
            simdgroup_load(x, (device const half *)a.p1 + b * 32 + k * 8, a.u1);
            UNROLL for (uint j = 0; j < 4; j++) { simdgroup_load(w, my_sa + (k * 4 + j) * 64, 8); simdgroup_multiply_accumulate(s[j], x, w, s[j]); }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *my_f = (threadgroup float *)my_sa;
    UNROLL for (uint j = 0; j < 4; j++) simdgroup_store(s[j], my_f + j * 8, 32);
    if (nsg > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
    } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row >= a.u3) return;
    threadgroup float *f0 = (threadgroup float *)sa;
    for (uint i = 0; i < a.u4; i++) {
        float val = f0[i * 32 + l];
        for (uint sgi = 1; sgi < nsg; sgi++) val += f0[sgi * 512 + i * 32 + l];
        device float *o = (device float *)a.p2 + ulong(i) * a.u2 + row;
        if (a.u5 == 1) *o = val; else atomic_fetch_add_explicit((device atomic_float *)o, val, memory_order_relaxed);
    }
}

// 2 to 8 tokens on tiled formats: register-tiled with compile-time MAXN so accumulators stay in registers (no stack spill).
// Supports both nsg > 1 (4 SIMD groups sharing columns, zero atomics) and u5 > 1 (split-K atomics, e.g. test_gpu).
template <typename T, uint MAXN>
inline void few_tile_impl(constant Args &a, uint2 t, uint l, uint sg, uint nsg, threadgroup float *part) {
    uint row = t.x * 32 + l, nt = a.u4, hs4 = a.u1 / 4;
    uint n = (a.u0 + a.u5 - 1) / a.u5, b0 = t.y * n, end = min(b0 + n, a.u0);
    bytes w = a.p0 + (ulong(t.x) * a.u0 + b0 + sg) * T::BYTES;
    device const half4 *h0 = (device const half4 *)a.p1 + (b0 + sg) * 8;
    float s[MAXN];
    UNROLL for (uint tk = 0; tk < MAXN; tk++) s[tk] = 0;
    for (uint b = b0 + sg; b < end; b += nsg, w += nsg * T::BYTES, h0 += nsg * 8) {
        float2 dm = T::dm(w, l);
        float ps[MAXN], sm[MAXN];
        UNROLL for (uint tk = 0; tk < MAXN; tk++) { ps[tk] = 0; sm[tk] = 0; }
        UNROLL for (uint g = 0; g < 8; g++) {
            float4 wg = T::get(w, l, g);
            UNROLL for (uint tk = 0; tk < MAXN; tk++) {
                float4 v = float4(h0[ulong(min(tk, nt - 1)) * hs4 + g]);
                ps[tk] += dot(wg, v);
                if (T::HAS_MIN) sm[tk] += dot(v, 1);
            }
        }
        UNROLL for (uint tk = 0; tk < MAXN; tk++)
            s[tk] += T::HAS_MIN ? (ps[tk] * dm.x + sm[tk] * dm.y) : (ps[tk] * dm.x);
    }
    if (nsg > 1) {
        UNROLL for (uint tk = 0; tk < MAXN; tk++) part[(sg * MAXN + tk) * 32 + l] = s[tk];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        UNROLL for (uint tk = 0; tk < MAXN; tk++)
            for (uint i = 1; i < nsg; i++) s[tk] += part[(i * MAXN + tk) * 32 + l];
    }
    if (row >= a.u3) return;
    UNROLL for (uint tk = 0; tk < MAXN; tk++) {
        if (tk < nt) {
            device float *o = (device float *)a.p2 + ulong(tk) * a.u2 + row;
            if (a.u5 == 1) *o = s[tk];
            else atomic_fetch_add_explicit((device atomic_float *)o, s[tk], memory_order_relaxed);
        }
    }
}
template <typename T> kernel void few_tile(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float part[4 * 8 * 32];
    if (a.u4 <= 2)      few_tile_impl<T, 2>(a, t, l, sg, nsg, part);
    else if (a.u4 == 3) few_tile_impl<T, 3>(a, t, l, sg, nsg, part);
    else if (a.u4 <= 4) few_tile_impl<T, 4>(a, t, l, sg, nsg, part);
    else if (a.u4 <= 6) few_tile_impl<T, 6>(a, t, l, sg, nsg, part);
    else                few_tile_impl<T, 8>(a, t, l, sg, nsg, part);
}

// 2 to 8 tokens on GGUF row formats: 2 rows per SIMD group, FP32 inner dot for MAXN<=4 (memory-bound), FP16 for MAXN>=6 (ALU-bound).
template <typename F, uint MAXN, bool HALF_DOT>
inline void mv_rows_few_impl(constant Args &a, uint2 t, uint l) {
    ulong row = ulong(a.u0) * F::BYTES / 8;
    bool two = t.x * 2 + 1 < a.u3;
    uint nt = a.u4, hs4 = a.u1 / 4, sec = second(F::NIBBLES);
    bytes w = a.p0 + t.x * 2 * row, w2 = two ? w + row : w;
    device const half4 *h0 = (device const half4 *)a.p1 + first(F::NIBBLES, l);
    float s[MAXN], s2[MAXN];
    UNROLL for (uint tk = 0; tk < MAXN; tk++) { s[tk] = 0; s2[tk] = 0; }
    for (uint b = l >> 2, o = 0, c = 0; b < a.u0; b += 8, o += F::BYTES, c += 64) {
        Eight e = F::get(w + o, l), f = F::get(w2 + o, l);
        if (HALF_DOT) {
            half4 ea = half4(e.a), eb = half4(e.b), fa = half4(f.a), fb = half4(f.b);
            UNROLL for (uint tk = 0; tk < MAXN; tk++) {
                device const half4 *ht = h0 + ulong(min(tk, nt - 1)) * hs4 + c;
                half4 x = ht[0], y = ht[sec];
                if (F::HAS_MIN) {
                    half sum = dot(x, half4(1)) + dot(y, half4(1));
                    s[tk]  += float(dot(ea, x) + dot(eb, y)) * e.d + float(sum) * e.m;
                    s2[tk] += float(dot(fa, x) + dot(fb, y)) * f.d + float(sum) * f.m;
                } else {
                    s[tk]  += float(dot(ea, x) + dot(eb, y)) * e.d;
                    s2[tk] += float(dot(fa, x) + dot(fb, y)) * f.d;
                }
            }
        } else {
            UNROLL for (uint tk = 0; tk < MAXN; tk++) {
                device const half4 *ht = h0 + ulong(min(tk, nt - 1)) * hs4 + c;
                float4 x = float4(ht[0]), y = float4(ht[sec]);
                if (F::HAS_MIN) {
                    float sum = dot(x, 1) + dot(y, 1);
                    s[tk]  += (dot(e.a, x) + dot(e.b, y)) * e.d + sum * e.m;
                    s2[tk] += (dot(f.a, x) + dot(f.b, y)) * f.d + sum * f.m;
                } else {
                    s[tk]  += (dot(e.a, x) + dot(e.b, y)) * e.d;
                    s2[tk] += (dot(f.a, x) + dot(f.b, y)) * f.d;
                }
            }
        }
    }
    UNROLL for (uint tk = 0; tk < MAXN; tk++) {
        if (tk < nt) {
            float2 r = simd_sum(float2(s[tk], s2[tk]));
            if (l == 0) {
                device float *o = (device float *)a.p2 + ulong(tk) * a.u2 + t.x * 2;
                o[0] = r.x;
                if (two) o[1] = r.y;
            }
        }
    }
}
template <typename F> kernel void mv_rows_few(constant Args &a [[buffer(0)]], GROUP) {
    if (a.u4 <= 2)      mv_rows_few_impl<F, 2, false>(a, t, l);
    else if (a.u4 == 3) mv_rows_few_impl<F, 3, false>(a, t, l);
    else if (a.u4 <= 4) mv_rows_few_impl<F, 4, false>(a, t, l);
    else if (a.u4 <= 6) mv_rows_few_impl<F, 6, true>(a, t, l);
    else                mv_rows_few_impl<F, 8, true>(a, t, l);
}

// The names end with ggml's number of the format: see pipeline_name in metal.S.
#define ROW_KERNELS(n, F)  EXPORT("mv_" #n, mv<F>)    EXPORT("mvn_" #n, mv_rows_few<F>) EXPORT("mm_" #n, mm<Rows<F>, 8>)  EXPORT("mm16_" #n, mm<Rows<F>, 4>)
#define TILE_KERNELS(n, T) EXPORT("mv_" #n, mv_tile<T>) EXPORT("few_" #n, mm_few<Tiles<T>>) EXPORT("mm_" #n, mm<Tiles<T>, 8>) EXPORT("mm16_" #n, mm<Tiles<T>, 4>)
ROW_FORMATS(ROW_KERNELS)
TILE_FORMATS(TILE_KERNELS)
EXPORT("few_2", mm_few<Rows<Q4_0>>) EXPORT("few_8", mm_few<Rows<Q8_0>>)
EXPORT("few_12", mm_few<Rows<Q4_K>>) EXPORT("few_13", mm_few<Rows<Q5_K>>) EXPORT("few_14", mm_few<Rows<Q6_K>>)

// Fast threadgroup-LUT VQ2 1-token matvec (2 coalesced uint loads/block, 85 GB/s on Apple M3)
kernel void mv_50(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float part[8 * 32];
    threadgroup half2 tg_cb[16];
    if (sg == 0 && l < 16) tg_cb[l] = VQ2_CB_H[l];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bytes w = a.p0 + (ulong(t.x) * a.u0 + sg) * VQ2::BYTES;
    device const half4 *h = (device const half4 *)((device const half *)a.p1 + ulong(t.y) * a.u1) + sg * 8;
    float s = 0;
    for (uint b = sg; b < a.u0; b += nsg, w += nsg * VQ2::BYTES, h += nsg * 8) s += vq2_dot32_tg(w, l, h, tg_cb);
    part[sg * 32 + l] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg || t.x * 32 + l >= a.u3) return;
    for (uint i = 1; i < nsg; i++) s += part[i * 32 + l];
    ((device float *)a.p2)[ulong(t.y) * a.u2 + t.x * 32 + l] = s;
}
EXPORT("few_50", mm_few<Tiles<VQ2>>) EXPORT("mm_50", mm<Tiles<VQ2>, 8>) EXPORT("mm16_50", mm<Tiles<VQ2>, 4>)

// Fast threadgroup-LUT VQ3 1-token matvec (3 coalesced uint loads/block + 4-op uchar4 unpack, 91.8 GB/s on Apple M3!)
kernel void mv_51(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float part[8 * 32];
    threadgroup half2 tg_cb[64];
    for (uint i = sg * 32 + l; i < 64; i += nsg * 32) tg_cb[i] = VQ3_CB_H[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bytes w = a.p0 + (ulong(t.x) * a.u0 + sg) * VQ3::BYTES;
    device const half4 *h = (device const half4 *)((device const half *)a.p1 + ulong(t.y) * a.u1) + sg * 8;
    float s = 0;
    for (uint b = sg; b < a.u0; b += nsg, w += nsg * VQ3::BYTES, h += nsg * 8) s += vq3_dot32_tg(w, l, h, tg_cb);
    part[sg * 32 + l] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg || t.x * 32 + l >= a.u3) return;
    for (uint i = 1; i < nsg; i++) s += part[i * 32 + l];
    ((device float *)a.p2)[ulong(t.y) * a.u2 + t.x * 32 + l] = s;
}
EXPORT("few_51", mm_few<Tiles<VQ3>>) EXPORT("mm_51", mm<Tiles<VQ3>, 8>) EXPORT("mm16_51", mm<Tiles<VQ3>, 4>)

// ---- .bare v3 32x128 Superblock Kernels (B4S=52, B4AS=53, VQ2S=54, VQ3S=55)
// Native half4 decode + 1 scale load/128 cols + 5-insn simd_shuffle_xor WHT-32 + simdgroup_half8x8 tensor-core few/mm!
template <typename S> struct TilesS {
    static bytes row(constant Args &a, uint n) { return a.p0 + ulong(min(n, a.u3 - 1) / 32) * (ulong(a.u0 >> 2) * S::BYTES); }
    template <uint H> static void load(bytes w, bytes, uint b, threadgroup half *sa, uint r, uint side) {
        bytes wsb = w + (b >> 2) * S::BYTES;
        uint j = b & 3, l = r & 31;
        float2 d = S::dm(wsb, l), d2 = S::dm(wsb, l + 1);
        float4 a0 = S::get(wsb, j, l, side * 4 + 0), a1 = S::get(wsb, j, l, side * 4 + 1);
        float4 a2 = S::get(wsb, j, l, side * 4 + 2), a3 = S::get(wsb, j, l, side * 4 + 3);
        float4 b0 = S::get(wsb, j, l + 1, side * 4 + 0), b1 = S::get(wsb, j, l + 1, side * 4 + 1);
        float4 b2 = S::get(wsb, j, l + 1, side * 4 + 2), b3 = S::get(wsb, j, l + 1, side * 4 + 3);
        if (S::IS_WHT) { wht32_pair(a0, a1, a2, a3, side); wht32_pair(b0, b1, b2, b3, side); }
        put<H>(sa, r, side * 4 + 0, a0 * d.x + d.y, b0 * d2.x + d2.y);
        put<H>(sa, r, side * 4 + 1, a1 * d.x + d.y, b1 * d2.x + d2.y);
        put<H>(sa, r, side * 4 + 2, a2 * d.x + d.y, b2 * d2.x + d2.y);
        put<H>(sa, r, side * 4 + 3, a3 * d.x + d.y, b3 * d2.x + d2.y);
    }
};

// Native half4 1-token matvec for B4S (52) & B4AS (53): 1 scale load per 128 cols!
// Keep outer j=0..3 un-unrolled to minimize live GPRs and maximize Apple M3 SIMD-group occupancy!
template <typename S> kernel void mv_tile_s(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float part[8 * 32];
    uint nb128 = a.u0 >> 2;
    bytes w = a.p0 + (ulong(t.x) * nb128 + sg) * S::BYTES;
    device const half4 *h = (device const half4 *)((device const half *)a.p1 + ulong(t.y) * a.u1) + sg * 32;
    float s = 0;
    for (uint sb = sg; sb < nb128; sb += nsg, w += nsg * S::BYTES, h += nsg * 32) {
        float2 dm = S::dm(w, l);
        float acc = 0, sum = 0;
        #pragma clang loop unroll(disable)
        for (uint j = 0; j < 4; j++) {
            bytes sub = w + (S::HAS_MIN ? 128u : 64u) + j * 512u;
            device const half4 *hj = h + j * 8;
            uint q0 = ((device const uint *)(sub +   0))[l];
            uint q1 = ((device const uint *)(sub + 128))[l];
            uint q2 = ((device const uint *)(sub + 256))[l];
            uint q3 = ((device const uint *)(sub + 384))[l];
            auto dec = [&](uint u) -> float4 {
                if (S::HAS_MIN) return float4(half4(as_type<uchar4>(u & 0x0F0F0F0Fu)));
                return float4(half4(as_type<uchar4>((u & 0x0F0F0F0Fu) ^ 0x08080808u)) - half4(8));
            };
            float4 v0 = float4(hj[0]), v1 = float4(hj[1]), v2 = float4(hj[2]), v3 = float4(hj[3]);
            float4 v4 = float4(hj[4]), v5 = float4(hj[5]), v6 = float4(hj[6]), v7 = float4(hj[7]);
            acc += dot(dec(q0), v0) + dot(dec(q1), v1) + dot(dec(q2), v2) + dot(dec(q3), v3)
                 + dot(dec(q0 >> 4), v4) + dot(dec(q1 >> 4), v5) + dot(dec(q2 >> 4), v6) + dot(dec(q3 >> 4), v7);
            if (S::HAS_MIN) sum += dot(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7, 1);
        }
        s += S::HAS_MIN ? (acc * dm.x + sum * dm.y) : (acc * dm.x);
    }
    part[sg * 32 + l] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg || t.x * 32 + l >= a.u3) return;
    for (uint i = 1; i < nsg; i++) s += part[i * 32 + l];
    ((device float *)a.p2)[ulong(t.y) * a.u2 + t.x * 32 + l] = s;
}

// 5-instruction simd_shuffle_xor WHT-32 + TG-LUT matvec for Hadamard-rotated VQ2S (54) & VQ3S (55)
template <uint IS_VQ3> kernel void mv_vqs(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float part[8 * 32];
    threadgroup float tg_x[8 * 32];
    threadgroup half2 tg_cb[IS_VQ3 ? 64 : 16];
    constexpr uint BYTES = IS_VQ3 ? VQ3S::BYTES : VQ2S::BYTES;
    constexpr uint SUB   = IS_VQ3 ? 384 : 256;
    constexpr uint NCB   = IS_VQ3 ? 64 : 16;
    for (uint i = sg * 32 + l; i < NCB; i += nsg * 32) tg_cb[i] = IS_VQ3 ? VQ3_CB_H[i] : VQ2_CB_H[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nb128 = a.u0 >> 2;
    bytes w = a.p0 + (ulong(t.x) * nb128 + sg) * BYTES;
    device const half *h = (device const half *)a.p1 + ulong(t.y) * a.u1 + sg * 128;
    float s = 0;
    for (uint sb = sg; sb < nb128; sb += nsg, w += nsg * BYTES, h += nsg * 128) {
        float d = float(((device const half *)w)[l]);
        float acc = 0;
        #pragma clang loop unroll(disable)
        for (uint j = 0; j < 4; j++) {
            float wv = float(h[j * 32 + l]);
            UNROLL for (uint step = 1; step < 32; step <<= 1) {
                float o = simd_shuffle_xor(wv, step);
                wv = (l & step) ? (o - wv) : (o + wv);
            }
            tg_x[sg * 32 + l] = wv * 0.17677669529663688f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float4 *xh = (threadgroup const float4 *)(tg_x + sg * 32);
            acc += IS_VQ3 ? vq3s_sub_dot32_tg(w + 64 + j * SUB, l, xh, tg_cb)
                          : vq2s_sub_dot32_tg(w + 64 + j * SUB, l, xh, tg_cb);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        s += acc * d;
    }
    part[sg * 32 + l] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg || t.x * 32 + l >= a.u3) return;
    for (uint i = 1; i < nsg; i++) s += part[i * 32 + l];
    ((device float *)a.p2)[ulong(t.y) * a.u2 + t.x * 32 + l] = s;
}

EXPORT("mv_52", mv_tile_s<B4S>)  EXPORT("few_52", mm_few<TilesS<B4S>>)  EXPORT("mm_52", mm<TilesS<B4S>, 8>)  EXPORT("mm16_52", mm<TilesS<B4S>, 4>)
EXPORT("mv_53", mv_tile_s<B4AS>) EXPORT("few_53", mm_few<TilesS<B4AS>>) EXPORT("mm_53", mm<TilesS<B4AS>, 8>) EXPORT("mm16_53", mm<TilesS<B4AS>, 4>)
EXPORT("mv_54", mv_vqs<0>)       EXPORT("few_54", mm_few<TilesS<VQ2S>>) EXPORT("mm_54", mm<TilesS<VQ2S>, 8>) EXPORT("mm16_54", mm<TilesS<VQ2S>, 4>)
EXPORT("mv_55", mv_vqs<1>)       EXPORT("few_55", mm_few<TilesS<VQ3S>>) EXPORT("mm_55", mm<TilesS<VQ3S>, 8>) EXPORT("mm16_55", mm<TilesS<VQ3S>, 4>)

// Generated by src/dsl/bkc.py from src/dsl/kernels.bk (Split-Bitplane BP4 exact + progressive H3/H2)
#include "bk_metal.h"
