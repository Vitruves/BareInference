// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// What a layer needs besides products and attention: norms, gates, positions, and the products merged with them for one token.
#include "formats.h"

inline float  silu(float x)  { return x / (1 + exp(-x)); }
inline float  gelu(float x)  { return x / (1 + exp(-1.5957691216f * x * (1 + 0.044715f * x * x))); }     // close to the tanh form
inline float  epsilon(uint bits) { return bits ? as_type<float>(bits) : 1e-6f; }
inline float  length2(device const float4 *x, uint n, uint l) { float s = 0; for (uint i = l; i < n; i += 32) s += dot(x[i], x[i]); return simd_sum(s); }

// ---- Vectors

// x = (x + rmsnorm(y) p2) u2, or (x + y) u2 if p2 = 0 and u4 = 1, then y = 0. Then h = rmsnorm(x) p3 (u3 = 1) or rmsnorm(x) (u3 = 2).
// p0 x, p1 y, p2, p3 weights or 0, p4 h (half)   u0 width, u1 stride of h, u5 epsilon
// One threadgroup per token. Many tokens keep the GPU busy with one SIMD group each; a few share the width among several: nothing
// else runs meanwhile, and a lane alone would wait for its loads one after the other.
kernel void close(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float part[2][32];
    uint n = a.u0 / 4, from = sg * 32 + l, step = nsg * 32;
    device float4 *x = (device float4 *)a.p0 + t.x * n, *y = (device float4 *)a.p1 + t.x * n;
    device const float4 *post = (device const float4 *)a.p2, *next = (device const float4 *)a.p3;
    auto squares = [&](device const float4 *v) { float s = 0; for (uint i = from; i < n; i += step) s += dot(v[i], v[i]); return s; };
    auto total = [&](float s, threadgroup float *all) {
        s = simd_sum(s);
        if (nsg == 1) return s;
        all[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s = 0;
        for (uint i = 0; i < nsg; i++) s += all[i];
        return s;
    };
    float scale = as_type<float>(a.u2), s = 0;
    if (a.p2 || a.u4) {
        float r = a.p2 ? rsqrt(total(squares(y), part[0]) / a.u0 + epsilon(a.u5)) : 1;
        for (uint i = from; i < n; i += step) {
            float4 v = (x[i] + (a.p2 ? y[i] * r * post[i] : y[i])) * scale;
            x[i] = v; y[i] = 0; s += dot(v, v);
        }
    } else if (a.u3) s = squares(x);
    if (!a.u3) return;
    s = rsqrt(total(s, part[1]) / a.u0 + epsilon(a.u5));
    device half4 *h = (device half4 *)((device half *)a.p4 + t.x * a.u1);
    for (uint i = from; i < n; i += step) h[i] = half4(a.u3 == 1 ? x[i] * s * next[i] : x[i] * s);
}
// x += bias   p0 x, p1 bias   u0 stride, u1 columns
kernel void add_bias(constant Args &a [[buffer(0)]], GROUP) {
    uint i = t.x * 32 + l;
    if (i * 4 < a.u1) ((device float4 *)a.p0)[ulong(t.y) * a.u0 / 4 + i] += ((device const float4 *)a.p1)[i];
}
// h = act(a) b, 128 values per group. When p3 = x is given, a was computed from rmsnorm(x) and is wanted for x.
// p0 a, p1 b, p2 h (half), p3 x or 0   u0 stride of a and h, u1 stride of b, u2 width of x, u3 1: gelu, 0: silu
kernel void gate(constant Args &a [[buffer(0)]], GROUP) {
    uint i = t.x * 32 + l;
    float r = a.p3 ? sqrt(length2((device const float4 *)a.p3 + ulong(t.y) * a.u2 / 4, a.u2 / 4, l) / a.u2 + 1e-6f) : 1;
    float4 g = ((device const float4 *)a.p0)[ulong(t.y) * a.u0 / 4 + i] * r, b = ((device const float4 *)a.p1)[ulong(t.y) * a.u1 / 4 + i];
    g = a.u3 ? float4(gelu(g.x), gelu(g.y), gelu(g.z), gelu(g.w)) : g / (1 + exp(-g));
    ((device half4 *)a.p2)[ulong(t.y) * a.u0 / 4 + i] = half4(g * b);
}
// One head of one token: + bias, rmsnorm, rotation by the position, then to the queries or the cache.
// p0 in, p1 norm weights or 0, p2 cos and sin for the first token or 0, p3 out (half), p4 bias or 0
// u0 stride of in, u1 from a head to the next in out, u2 from a token to the next, u3 position, u4 ring or 0, u5 H | rotated << 16
// u6 1: normalize, 2: pairs are neighbours, 4: in holds twice H per head   u7 epsilon
kernel void split(constant Args &a [[buffer(0)]], GROUP) {
    threadgroup float4 v4[128];
    threadgroup float *v = (threadgroup float *)v4;
    uint H = a.u5 & 0xffff, R = a.u5 >> 17, from = t.y * (a.u6 & 4 ? 2 * H : H), to = a.u4 ? (a.u3 + t.x) % a.u4 : t.x;
    device const float4 *x = (device const float4 *)((device const float *)a.p0 + ulong(t.x) * a.u0 + from);
    device const float4 *bias = (device const float4 *)a.p4, *w = (device const float4 *)a.p1;
    float s = 0;
    for (uint i = l; i < H / 4; i += 32) { float4 y = x[i] + (bias ? bias[from / 4 + i] : 0); v4[i] = y; s += dot(y, y); }
    if (a.u6 & 1) {
        s = rsqrt(simd_sum(s) / H + epsilon(a.u7));
        for (uint i = l; i < H / 4; i += 32) v4[i] *= w ? s * w[i] : s;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (a.p2) {
        device const float *turn = (device const float *)a.p2 + ulong(t.x) * R * 2;
        for (uint i = l; i < R; i += 32) {
            uint at = a.u6 & 2 ? i * 2 : i, other = a.u6 & 2 ? at + 1 : i + R;
            float p = v[at], q = v[other], c = turn[i], d = turn[R + i];
            v[at] = p * c - q * d; v[other] = q * c + p * d;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device half4 *out = (device half4 *)((device half *)a.p3 + (ulong(t.y) * a.u1 + ulong(to) * a.u2) * H);
    for (uint i = l; i < H / 4; i += 32) out[i] = half4(v4[i]);
}
kernel void zero(constant Args &a [[buffer(0)]], GROUP) { uint i = t.x * 32 + l; if (i < a.u0) ((device float4 *)a.p0)[i] = 0; }

// ---- One token, tiles of 32 rows (T = B8, or G4 for drafts): fewer barriers when products are merged with what follows.

// out += W * h, 8 blocks of columns per group.   p0 W, p1 h (half), p2 out   u0 columns / 32
template <typename T> kernel void residual(constant Args &a [[buffer(0)]], GROUP) {
    bytes w = a.p0 + (ulong(t.x) * a.u0 + t.y * 8) * T::BYTES;
    device const half4 *h = (device const half4 *)a.p1 + t.y * 64;
    float s = 0;
    UNROLL for (uint b = 0; b < 8; b++) s += dot32_h<T>(w + b * T::BYTES, l, h + b * 8);
    atomic_fetch_add_explicit((device atomic_float *)a.p2 + t.x * 32 + l, s, memory_order_relaxed);
}
// out = act(G h) * (U h)   p0 G, p1 h (half), p2 out (half), p3 U   u0 columns / 32
// Sequential gate-then-up across nsg SIMD groups: halves live GPRs and DRAM streams (65 -> 88 GB/s on B4).
template <typename T, bool GELU> kernel void feed(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float ps_g[4 * 32], ps_u[4 * 32];
    device const half4 *h0 = (device const half4 *)a.p1 + sg * 8;
    float x = 0, y = 0;
    for (uint pass = 0; pass < 2; pass++) {
        bytes w = (pass ? a.p3 : a.p0) + (ulong(t.x) * a.u0 + sg) * T::BYTES;
        device const half4 *h = h0;
        float acc = 0;
        for (uint b = sg; b < a.u0; b += nsg, w += nsg * T::BYTES, h += nsg * 8)
            acc += dot32_h<T>(w, l, h);
        if (pass == 0) x = acc; else y = acc;
    }
    if (nsg > 1) {
        ps_g[sg * 32 + l] = x; ps_u[sg * 32 + l] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        for (uint i = 1; i < nsg; i++) { x += ps_g[i * 32 + l]; y += ps_u[i * 32 + l]; }
    }
    ((device half *)a.p2)[t.x * 32 + l] = half((GELU ? gelu(x) : silu(x)) * y);
}
// Sequential 2-row gate-then-up for GGUF row formats: eliminates dual-matrix DRAM stream contention (+21% to +67% on M3!)
template <typename F, bool GELU> kernel void feed_rows(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    uint pair = t.x * nsg + sg;
    uint r0 = pair * 2;
    if (a.u3 && r0 >= a.u3) return;
    bool two = !a.u3 || (r0 + 1 < a.u3);
    ulong row = ulong(a.u0) * F::BYTES / 8;
    ulong at = ulong(r0) * row;
    device const half4 *h = (device const half4 *)a.p1;
    float2 gv = dot_rows<F>(a.p0 + at, two ? a.p0 + at + row : a.p0 + at, h, a.u0, l);
    float2 uv = dot_rows<F>(a.p3 + at, two ? a.p3 + at + row : a.p3 + at, h, a.u0, l);
    if (l == 0) {
        device half *o = (device half *)a.p2 + r0;
        o[0] = half((GELU ? gelu(gv.x) : silu(gv.x)) * uv.x);
        if (two) o[1] = half((GELU ? gelu(gv.y) : silu(gv.y)) * uv.y);
    }
}
// out = gelu(W x) * p5   p0 W, p1 x, p4 out (half), p5   u0 columns / 32. 8 blocks of columns per SIMD group.
kernel void gate_ple(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float part[32 * 32];
    device const float4 *x = (device const float4 *)a.p1 + sg * 64;
    float s = 0;
    UNROLL for (uint b = 0; b < 8; b++) s += dot32<B8>(a.p0 + (ulong(t.x) * a.u0 + sg * 8 + b) * B8::BYTES, l, [&](uint g) { return x[b * 8 + g]; });
    part[sg * 32 + l] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    for (uint i = 1; i < nsg; i++) s += part[i * 32 + l];
    ((device half *)a.p4)[t.x * 32 + l] = half(gelu(s) * ((device const float *)a.p5)[t.x * 32 + l]);
}
// Q, K and V heads of W x 128 values from x: norm of x, product, norm of the head, rotation. Q, K and V follow each other in p0.
// p0 matrices, p1 x, p2 norm of x, p3 norm of Q, p4 of K, p5 cos and sin, p6 queries, p7 keys, p8 values (half)
// u0 columns / 32, u1 heads, u2 kv heads, u3 ring, u4 1: V is K. Heads of 128 values leave V as it is, the others normalize it.
template <typename T, uint W> [[max_total_threads_per_threadgroup(1024)]] kernel void project(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float part[32 * 32], squares[32];
    uint cols = nsg / (W * 4), n = a.u0 / cols, col = sg % cols * n, kind = (t.x >= a.u1) + (t.x >= a.u1 + a.u2);
    uint head = kind == 0 ? t.x : kind == 1 ? t.x - a.u1 : t.x - a.u1 - a.u2, matrix = W > 1 && kind == 2 && a.u4 ? t.x - a.u2 : t.x;
    bytes w = a.p0 + (ulong(matrix * W * 4 + sg / cols) * a.u0 + col) * T::BYTES;
    device const float4 *x = (device const float4 *)a.p1 + col * 8, *nw = (device const float4 *)a.p2 + col * 8;
    float s = 0, q = 0;
    for (uint b = 0; b < n; b++, w += T::BYTES, x += 8, nw += 8) {
        s += dot32<T>(w, l, [&](uint g) { return x[g] * nw[g]; });
        if (sg < cols) UNROLL for (uint g = 0; g < 8; g++) q += dot(x[g], x[g]);    // the first row of groups is enough for the norm
    }
    part[sg * 32 + l] = s;
    if (l == 0) squares[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    for (uint c = 1; c < cols; c++) q += squares[c];
    q = rsqrt(q / (a.u0 * 32) + 1e-6f);
    float4 v[W];
    s = 0;
    UNROLL for (uint j = 0; j < W; j++) {
        v[j] = 0;
        for (uint c = 0; c < cols; c++) v[j] += *(threadgroup const float4 *)(part + ((j * 4 + l / 8) * cols + c) * 32 + (l & 7) * 4);
        v[j] *= q; s += dot(v[j], v[j]);
    }
    if (W > 1 || kind < 2) {
        device const float4 *hw = (device const float4 *)(kind ? a.p4 : a.p3);
        s = rsqrt(simd_sum(s) / (W * 128) + 1e-6f);
        UNROLL for (uint j = 0; j < W; j++) v[j] *= kind < 2 ? s * hw[j * 32 + l] : s;
    }
    if (kind < 2) {
        device const float4 *turn = (device const float4 *)a.p5;
        if (W == 1) {
            float4 o = simd_shuffle(v[0], ushort(l ^ 16)), c = turn[l & 15], d = turn[16 + (l & 15)];
            v[0] = l < 16 ? v[0] * c - o * d : v[0] * c + o * d;
        } else UNROLL for (uint j = 0; j < W / 2; j++) {
            float4 c = turn[j * 32 + l], d = turn[(j + W / 2) * 32 + l], x0 = v[j], x1 = v[j + W / 2];
            v[j] = x0 * c - x1 * d; v[j + W / 2] = x1 * c + x0 * d;
        }
    }
    device half4 *out = (device half4 *)(kind == 0 ? a.p6 : kind == 1 ? a.p7 : a.p8) + ulong(head) * (kind ? a.u3 : 1) * W * 32;
    UNROLL for (uint j = 0; j < W; j++) out[j * 32 + l] = half4(v[j]);
}
#define FEED(n, T)      EXPORT("silu_" #n, feed<T, false>) EXPORT("gelu_" #n, feed<T, true>)
#define FEED_ROWS(n, F) EXPORT("silu_" #n, feed_rows<F, false>) EXPORT("gelu_" #n, feed_rows<F, true>)
#define MERGED(n, T)    EXPORT("residual_" #n, residual<T>) EXPORT("project1_" #n, project<T, 1>) EXPORT("project2_" #n, project<T, 2>) EXPORT("project4_" #n, project<T, 4>)
ROW_FORMATS(FEED_ROWS)
TILE_FORMATS(FEED)
template <bool GELU> kernel void feed_vq2(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float ps_g[4 * 32], ps_u[4 * 32];
    threadgroup half2 tg_cb[16];
    if (sg == 0 && l < 16) tg_cb[l] = VQ2_CB_H[l];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half4 *h0 = (device const half4 *)a.p1 + sg * 8;
    float x = 0, y = 0;
    for (uint pass = 0; pass < 2; pass++) {
        bytes w = (pass ? a.p3 : a.p0) + (ulong(t.x) * a.u0 + sg) * VQ2::BYTES;
        device const half4 *h = h0;
        float acc = 0;
        for (uint b = sg; b < a.u0; b += nsg, w += nsg * VQ2::BYTES, h += nsg * 8)
            acc += vq2_dot32_tg(w, l, h, tg_cb);
        if (pass == 0) x = acc; else y = acc;
    }
    if (nsg > 1) {
        ps_g[sg * 32 + l] = x; ps_u[sg * 32 + l] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        for (uint i = 1; i < nsg; i++) { x += ps_g[i * 32 + l]; y += ps_u[i * 32 + l]; }
    }
    ((device half *)a.p2)[t.x * 32 + l] = half((GELU ? gelu(x) : silu(x)) * y);
}
EXPORT("silu_50", feed_vq2<false>) EXPORT("gelu_50", feed_vq2<true>)
template <bool GELU> kernel void feed_vq3(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float ps_g[4 * 32], ps_u[4 * 32];
    threadgroup half2 tg_cb[64];
    for (uint i = sg * 32 + l; i < 64; i += nsg * 32) tg_cb[i] = VQ3_CB_H[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half4 *h0 = (device const half4 *)a.p1 + sg * 8;
    float x = 0, y = 0;
    for (uint pass = 0; pass < 2; pass++) {
        bytes w = (pass ? a.p3 : a.p0) + (ulong(t.x) * a.u0 + sg) * VQ3::BYTES;
        device const half4 *h = h0;
        float acc = 0;
        for (uint b = sg; b < a.u0; b += nsg, w += nsg * VQ3::BYTES, h += nsg * 8)
            acc += vq3_dot32_tg(w, l, h, tg_cb);
        if (pass == 0) x = acc; else y = acc;
    }
    if (nsg > 1) {
        ps_g[sg * 32 + l] = x; ps_u[sg * 32 + l] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        for (uint i = 1; i < nsg; i++) { x += ps_g[i * 32 + l]; y += ps_u[i * 32 + l]; }
    }
    ((device half *)a.p2)[t.x * 32 + l] = half((GELU ? gelu(x) : silu(x)) * y);
}
EXPORT("silu_51", feed_vq3<false>) EXPORT("gelu_51", feed_vq3<true>)

// Fused Gate+Up+Act for .bare v3 32x128 Superblock tiles (B4S=52, B4AS=53, VQ2S=54, VQ3S=55)
template <typename S, bool GELU> kernel void feed_s(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float ps_g[4 * 32], ps_u[4 * 32];
    uint nb128 = a.u0 >> 2;
    device const half4 *h0 = (device const half4 *)a.p1 + sg * 32;
    float x = 0, y = 0;
    for (uint pass = 0; pass < 2; pass++) {
        bytes w = (pass ? a.p3 : a.p0) + (ulong(t.x) * nb128 + sg) * S::BYTES;
        device const half4 *h = h0;
        float acc = 0;
        for (uint sb = sg; sb < nb128; sb += nsg, w += nsg * S::BYTES, h += nsg * 32) {
            float2 dm = S::dm(w, l);
            float p = 0, sum = 0;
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
                p += dot(dec(q0), v0) + dot(dec(q1), v1) + dot(dec(q2), v2) + dot(dec(q3), v3)
                   + dot(dec(q0 >> 4), v4) + dot(dec(q1 >> 4), v5) + dot(dec(q2 >> 4), v6) + dot(dec(q3 >> 4), v7);
                if (S::HAS_MIN) sum += dot(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7, 1);
            }
            acc += S::HAS_MIN ? (p * dm.x + sum * dm.y) : (p * dm.x);
        }
        if (pass == 0) x = acc; else y = acc;
    }
    if (nsg > 1) {
        ps_g[sg * 32 + l] = x; ps_u[sg * 32 + l] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        for (uint i = 1; i < nsg; i++) { x += ps_g[i * 32 + l]; y += ps_u[i * 32 + l]; }
    }
    ((device half *)a.p2)[t.x * 32 + l] = half((GELU ? gelu(x) : silu(x)) * y);
}
EXPORT("silu_52", feed_s<B4S,  false>) EXPORT("gelu_52", feed_s<B4S,  true>)
EXPORT("silu_53", feed_s<B4AS, false>) EXPORT("gelu_53", feed_s<B4AS, true>)

template <uint IS_VQ3, bool GELU> kernel void feed_vqs(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float ps_g[4 * 32], ps_u[4 * 32];
    threadgroup float tg_x[4 * 32];
    threadgroup half2 tg_cb[IS_VQ3 ? 64 : 16];
    constexpr uint BYTES = IS_VQ3 ? VQ3S::BYTES : VQ2S::BYTES;
    constexpr uint SUB   = IS_VQ3 ? 384 : 256;
    constexpr uint NCB   = IS_VQ3 ? 64 : 16;
    for (uint i = sg * 32 + l; i < NCB; i += nsg * 32) tg_cb[i] = IS_VQ3 ? VQ3_CB_H[i] : VQ2_CB_H[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nb128 = a.u0 >> 2;
    device const half *h0 = (device const half *)a.p1 + sg * 128;
    float x = 0, y = 0;
    for (uint pass = 0; pass < 2; pass++) {
        bytes w = (pass ? a.p3 : a.p0) + (ulong(t.x) * nb128 + sg) * BYTES;
        device const half *h = h0;
        float acc = 0;
        for (uint sb = sg; sb < nb128; sb += nsg, w += nsg * BYTES, h += nsg * 128) {
            float d = float(((device const half *)w)[l]);
            float p = 0;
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
                p += IS_VQ3 ? vq3s_sub_dot32_tg(w + 64 + j * SUB, l, xh, tg_cb)
                            : vq2s_sub_dot32_tg(w + 64 + j * SUB, l, xh, tg_cb);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            acc += p * d;
        }
        if (pass == 0) x = acc; else y = acc;
    }
    if (nsg > 1) {
        ps_g[sg * 32 + l] = x; ps_u[sg * 32 + l] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        for (uint i = 1; i < nsg; i++) { x += ps_g[i * 32 + l]; y += ps_u[i * 32 + l]; }
    }
    ((device half *)a.p2)[t.x * 32 + l] = half((GELU ? gelu(x) : silu(x)) * y);
}
EXPORT("silu_54", feed_vqs<0, false>) EXPORT("gelu_54", feed_vqs<0, true>)
EXPORT("silu_55", feed_vqs<1, false>) EXPORT("gelu_55", feed_vqs<1, true>)
FEED(4, G4)
MERGED(37, B8)
MERGED(4, G4)

// ---- Gemma's inputs per layer: out += rmsnorm(p) weights / sqrt(2), one group per layer (t.x)
// p0 p, p1 weights, p2 out   u0 stride of p, u1 values per layer, u2 stride of out
kernel void ple(constant Args &a [[buffer(0)]], GROUP) {
    device const float4 *p = (device const float4 *)((device const float *)a.p0 + ulong(t.y) * a.u0 + t.x * a.u1);
    device float4 *o = (device float4 *)((device float *)a.p2 + ulong(t.y) * a.u2 + t.x * a.u1);
    float s = rsqrt(length2(p, a.u1 / 4, l) / a.u1 + 1e-6f) * M_SQRT1_2_F;
    for (uint i = l; i < a.u1 / 4; i += 32) o[i] += p[i] * s * ((device const float4 *)a.p1)[i];
}
// The same for one token, with p = W x u2.   p0 W, p1 weights, p2 out, p3 x   u0 columns / 32, u1 values per layer
kernel void ple_one(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float squares[32];
    bytes w = a.p0 + ulong(t.x * nsg + sg) * a.u0 * B8::BYTES;
    device const float4 *x = (device const float4 *)a.p3;
    float v = 0, q = 0;
    for (uint b = 0; b < a.u0; b++, w += B8::BYTES, x += 8) v += dot32<B8>(w, l, [&](uint g) { return x[g]; });
    v *= as_type<float>(a.u2);
    squares[sg] = simd_sum(v * v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < nsg; i++) q += squares[i];
    uint r = sg * 32 + l;
    ((device float *)a.p2)[t.x * a.u1 + r] += v * rsqrt(q / a.u1 + 1e-6f) * M_SQRT1_2_F * ((device const float *)a.p1)[r];
}

// ---- Gated delta net (Qwen3.5), heads of 128 values

// Channel vector i of token n, or of one of the 3 tokens before the batch, kept in p1
inline float4 channel(constant Args &a, int n, uint i) {
    return n < 0 ? ((device const float4 *)a.p1)[uint(n + 3) * a.u1 / 4 + i] : ((device const float4 *)a.p0)[ulong(n) * a.u0 / 4 + i];
}
// Convolution over 4 tokens, silu, and unit length for the first u2 heads.  p2 weights [channel][4], p3 out  u0, u1 strides
// Optional p4: when non-null, saves raw channel(t.x) to p4 (stride u1) and writes out p3 with stride u1 (for zero-reforward GDN rollback).
// Optional u3: when non-zero (n==1, p4==0), shifts conv state p1[0..2] in-place (fuses convolve_keep, saving 24 dispatches/tok!).
kernel void convolve(constant Args &a [[buffer(0)]], GROUP) {
    uint i = t.y * 32 + l;
    float4x4 w = transpose(*(device const float4x4 *)((device const float4 *)a.p2 + i * 4));
    float4 v0 = channel(a, int(t.x) - 3, i);
    float4 v1 = channel(a, int(t.x) - 2, i);
    float4 v2 = channel(a, int(t.x) - 1, i);
    float4 v3 = channel(a, int(t.x),     i);
    float4 s = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
    if (a.p4) ((device float4 *)a.p4)[ulong(t.x) * a.u1 / 4 + i] = v3;
    else if (a.u3) {
        device float4 *dst = (device float4 *)a.p1;
        uint st4 = a.u1 / 4;
        dst[0 * st4 + i] = v1;
        dst[1 * st4 + i] = v2;
        dst[2 * st4 + i] = v3;
    }
    s /= 1 + exp(-s);
    if (t.y < a.u2) s *= rsqrt(simd_sum(dot(s, s)) + 1e-6f);
    ((device float4 *)a.p3)[ulong(t.x) * (a.p4 ? a.u1 : a.u0) / 4 + i] = s;
}
// Keeps the last 3 of u2 tokens for the next batch. Optional p4 writes to a backup buffer leaving p1 untouched.
kernel void convolve_keep(constant Args &a [[buffer(0)]], GROUP) {
    uint i = t.x * 32 + l;
    float4 v[3];
    UNROLL for (int j = 0; j < 3; j++) v[j] = channel(a, int(a.u2) + j - 3, i);
    device float4 *dst = a.p4 ? (device float4 *)a.p4 : (device float4 *)a.p1;
    UNROLL for (uint j = 0; j < 3; j++) dst[j * a.u1 / 4 + i] = v[j];
}
// [decay, step] of each head: exp(softplus(p0 + p2) p3), sigmoid(p1)   u0 stride, u1 heads
kernel void delta_gates(constant Args &a [[buffer(0)]], GROUP) {
    uint h = t.y * 32 + l;
    if (h >= a.u1) return;
    float x = ((device const float *)a.p0)[t.x * a.u0 + h] + ((device const float *)a.p2)[h], e = exp(x);
    float softplus = x > 16 ? x : x < -5 ? e * (1 - e * (0.5f - e / 3)) : log(1 + e);
    ((device float2 *)a.p4)[t.x * a.u1 + h] = float2(exp(softplus * ((device const float *)a.p3)[h]), 1 / (1 + exp(-((device const float *)a.p1)[t.x * a.u0 + h])));
}
// Four rows of a head's state S, token after token: S = S decay; S += step (v - S k) k'; v = S q / sqrt(128)
// p0 [Q, K, V] per token, p1 states_in, p2 gates, p3 optional v_out (stride u4), p4 optional states_out
// u0 stride of p0, u1 heads, u2 kv heads, u3 tokens, u4 stride of p3 (0 -> u0), u5 1: state-only replay (skip v_out write)
kernel void delta(constant Args &a [[buffer(0)]], GROUP) {
    ulong st_off = (t.x * 128 + t.y * 4) * 32 + l;
    device float4 *state_in = (device float4 *)a.p1 + st_off;
    device float4 *state_out = a.p4 ? (device float4 *)a.p4 + st_off : state_in;
    device const float4 *q = (device const float4 *)a.p0 + t.x % a.u2 * 32 + l, *k = q + a.u2 * 32;
    device float4 *v = (device float4 *)a.p0 + (a.u2 * 2 + t.x) * 32 + t.y;
    device float4 *vo = a.p3 ? (device float4 *)a.p3 + (a.u2 * 2 + t.x) * 32 + t.y : v;
    uint vo_step = (a.u4 ? a.u4 : a.u0) / 4;
    device const float2 *g = (device const float2 *)a.p2 + t.x;
    float4 s0 = state_in[0], s1 = state_in[32], s2 = state_in[64], s3 = state_in[96];
    for (uint i = 0; i < a.u3; i++, q += a.u0 / 4, k += a.u0 / 4, v += a.u0 / 4, vo += vo_step, g += a.u1) {
        float4 x = *k, y = *q;
        float2 gates = *g;
        float4 sk = simd_sum(float4(dot(s0, x), dot(s1, x), dot(s2, x), dot(s3, x))) * gates.x;
        float4 d = (*v - sk) * gates.y;
        s0 = fma(s0, gates.x, x * d.x);
        s1 = fma(s1, gates.x, x * d.y);
        s2 = fma(s2, gates.x, x * d.z);
        s3 = fma(s3, gates.x, x * d.w);
        if (!a.u5) {
            float4 o = simd_sum(float4(dot(s0, y), dot(s1, y), dot(s2, y), dot(s3, y))) * 0.08838834764f;
            if (l == 0) *vo = o;
        }
    }
    state_out[0] = s0; state_out[32] = s1; state_out[64] = s2; state_out[96] = s3;
}
// h = rmsnorm(p0) p1 silu(p2), per head   u0 stride
kernel void delta_out(constant Args &a [[buffer(0)]], GROUP) {
    ulong i = ulong(t.x) * a.u0 / 4 + t.y * 32 + l;
    float4 v = ((device const float4 *)a.p0)[i], z = ((device const float4 *)a.p2)[i];
    v *= rsqrt(simd_sum(dot(v, v)) / 128 + 1e-6f) * ((device const float4 *)a.p1)[l];
    ((device half4 *)a.p3)[i] = half4(v * z / (1 + exp(-z)));
}

// ---- Output screens: rough scores of the whole vocabulary, 32 rows per SIMD group (see screen.c). Rows come in groups of 4 SHARE:
// a word of 4 bytes holds columns 4 i to 4 i + 3 of row r (0 to 3) and of the SHARE - 1 rows 4, 8, 12 further.
// p0 screen, p1 x, p2 scores, p3 norm of x   u0 columns
struct Two {                                // 16 scales, then 2 bits: code - 1.5, here 64 times that / 127, which halves hold as 129 / 256
    enum { SHARE = 4, BLOCKS = 0 };
    static bytes rows(constant Args &a, uint group) { return a.p0 + ulong(group) * (64 + a.u0 * 4); }
    static uint word(bytes w, uint r, uint i) { return at<uint>(w + 64 + i * 16 + r * 4); }
    static float4 get(uint q, uint k) { return float4(unpack_snorm4x8_to_half((q << 6 - k * 2 & 0xC0C0C0C0u) ^ 0xA0A0A0A0u)); }
    static float scale(bytes w, uint row, uint) { return at<float>(w + row * 4) * (256 / 129.0f); }
};
struct Four {                               // for each 32 columns 8 scales, then signed 4 bits
    enum { SHARE = 2, BLOCKS = 1 };
    static bytes rows(constant Args &a, uint group) { return a.p0 + ulong(group) * (a.u0 / 32 * 144); }
    static uint word(bytes w, uint r, uint i) { return at<uint>(w + i / 8 * 144 + 16 + (i & 7) * 16 + r * 4); }
    static float4 get(uint q, uint k) { return below((q >> k * 4 & 0x0F0F0F0Fu) ^ 0x08080808u, 8); }
    static float scale(bytes w, uint row, uint i) { return at<half>(w + i / 8 * 144 + row * 2) * 127.0f; }
};
// One lane takes a whole word, so that SHARE rows share the reading of x: the 32 lanes are 4 words of 8 / SHARE groups of rows, for
// SHARE vectors of columns side by side. This is computing more than memory, and takes half the instructions of a lane per row.
template <typename S> kernel void screen(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    typedef vec<float, S::SHARE> sums;
    uint blk = t.x * nsg + sg;
    uint r = l & 3, group = l / 4 % (8 / S::SHARE), c = l / (32 / S::SHARE);
    bytes w = S::rows(a, blk * (8 / S::SHARE) + group);
    device const float4 *x = (device const float4 *)a.p1 + c, *nw = (device const float4 *)a.p3 + c;
    sums s = 0;
    for (uint i = 0; i < a.u0 / 4; i += 8) {
        sums p = S::BLOCKS ? 0 : s, d = 1;
        UNROLL for (uint j = i; j < i + 8; j += S::SHARE) {
            float4 v = x[j] * nw[j];
            uint q = S::word(w, r, j + c);
            UNROLL for (uint k = 0; k < S::SHARE; k++) p[k] += dot(S::get(q, k), v);
        }
        if (S::BLOCKS) UNROLL for (uint k = 0; k < S::SHARE; k++) d[k] = S::scale(w, r + k * 4, i);
        s = S::BLOCKS ? s + p * d : p;
    }
    for (uint d = 32 / S::SHARE; d < 32; d *= 2) s += simd_shuffle(s, ushort(l ^ d));      // the other columns, then a row per lane
    ((device float *)a.p2)[blk * 32 + group * 4 * S::SHARE + c * 4 + r] = s[c] * (S::BLOCKS ? 1 : S::scale(w, c * 4 + r, 0));
}
// The same for u1 tokens, 8 at most.   u2 stride of the scores. Compile-time MAXN keeps accumulators in registers (zero spills).
template <typename S, uint MAXN>
inline void screens_impl(constant Args &a, uint2 t, uint l) {
    typedef vec<float, S::SHARE> sums;
    uint r = l & 3, group = l / 4 % (8 / S::SHARE), c = l / (32 / S::SHARE);
    uint nt = a.u1, stride4 = a.u0 / 4;
    bytes w = S::rows(a, t.x * (8 / S::SHARE) + group);
    device const float4 *x0 = (device const float4 *)a.p1 + c, *nw = (device const float4 *)a.p3 + c;
    sums s[MAXN];
    UNROLL for (uint tk = 0; tk < MAXN; tk++) s[tk] = 0;
    for (uint i = 0; i < stride4; i += 8) {
        sums p[MAXN];
        if (S::BLOCKS) UNROLL for (uint tk = 0; tk < MAXN; tk++) p[tk] = 0;
        UNROLL for (uint j = i; j < i + 8; j += S::SHARE) {
            float4 nwv = nw[j];
            uint q = S::word(w, r, j + c);
            float4 wk[S::SHARE];
            UNROLL for (uint k = 0; k < S::SHARE; k++) wk[k] = S::get(q, k) * nwv;
            UNROLL for (uint tk = 0; tk < MAXN; tk++) {
                float4 v = x0[ulong(min(tk, nt - 1)) * stride4 + j];
                UNROLL for (uint k = 0; k < S::SHARE; k++) {
                    if (S::BLOCKS) p[tk][k] += dot(wk[k], v);
                    else           s[tk][k] += dot(wk[k], v);
                }
            }
        }
        if (S::BLOCKS) {
            sums d;
            UNROLL for (uint k = 0; k < S::SHARE; k++) d[k] = S::scale(w, r + k * 4, i);
            UNROLL for (uint tk = 0; tk < MAXN; tk++) s[tk] += p[tk] * d;
        }
    }
    float sc = S::BLOCKS ? 1 : S::scale(w, c * 4 + r, 0);
    uint out_r = t.x * 32 + group * 4 * S::SHARE + c * 4 + r;
    UNROLL for (uint tk = 0; tk < MAXN; tk++) {
        if (tk < nt) {
            sums v = s[tk];
            for (uint d = 32 / S::SHARE; d < 32; d *= 2) v += simd_shuffle(v, ushort(l ^ d));
            ((device float *)a.p2)[ulong(tk) * a.u2 + out_r] = v[c] * sc;
        }
    }
}
template <typename S> kernel void screens(constant Args &a [[buffer(0)]], GROUP) {
    if (a.u1 <= 2)      screens_impl<S, 2>(a, t, l);
    else if (a.u1 == 3) screens_impl<S, 3>(a, t, l);
    else if (a.u1 <= 4) screens_impl<S, 4>(a, t, l);
    else if (a.u1 <= 6) screens_impl<S, 6>(a, t, l);
    else                screens_impl<S, 8>(a, t, l);
}
EXPORT("screen_2", screen<Two>) EXPORT("screen_4", screen<Four>) EXPORT("screens_2", screens<Two>) EXPORT("screens_4", screens<Four>)
