// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Attention over a cache that is a ring of u0 positions per head, for heads of up to 512 values.
// p0 queries, p1 keys, p2 values [kv head][ring][H] (half), p3 out (half), p4 0 or [Q, gate] of each head (float), p5 pieces
// u0 ring, u1 position of the first token, u2 H, u3 heads per kv head, u5 window, u6 scale, u7 cap of the scores or 0 (float)
#include "formats.h"

// v = values 4 i to 4 i + 3 of the head, through the sigmoid gate if there is one
inline void emit(constant Args &a, uint head, uint i, float4 v) {
    if (i >= a.u2 / 4) return;
    if (a.p4) v /= 1 + exp(-((device const float4 *)a.p4)[(head * 2 + 1) * a.u2 / 4 + i]);
    ((device half4 *)a.p3)[head * a.u2 / 4 + i] = half4(v);
}

// ---- One token, u4 pieces. A threadgroup reads one piece of the cache of one kv head, once for GM of the heads that share
// it. Its SIMD groups take turns; each keeps, for every head, the largest score m, sum of exp(score - m), and weighted values.
// W = vectors of 4 values per lane. Threadgroups: x = pieces of the first GM heads, then of the next, y = kv heads.
template <uint W, uint GM, bool CAP> kernel void attend(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    threadgroup float2 part[16];
    threadgroup half4 mixed[16 * W * 32];
    uint V = a.u2 / 4, first = t.y * a.u3 + t.x / a.u4 * GM, heads = min(GM, (t.y + 1) * a.u3 - first), piece = t.x % a.u4;
    uint len = min(a.u1 + 1, a.u5), step = (len + a.u4 - 1) / a.u4, i = piece * step, end = min(i + step, len);
    float scale = as_type<float>(a.u6), cap = as_type<float>(a.u7), m[GM], s[GM];
    uint at[W];                             // this lane's vectors; past the end of the head, the last one with q = 0
    half4 q[GM][W];
    float4 o[GM][W];
    UNROLL for (uint j = 0; j < W; j++) at[j] = min(j * 32 + l, V - 1);
    UNROLL for (uint g = 0; g < GM; g++) {
        m[g] = -INFINITY; s[g] = 0;
        UNROLL for (uint j = 0; j < W; j++) {
            q[g][j] = j * 32 + l < V ? ((device const half4 *)a.p0)[(first + min(g, heads - 1)) * V + at[j]] : 0;
            o[g][j] = 0;
        }
    }
    // The ring in one or two stretches, so that the loop only moves pointers.
    uint slot = (a.u1 + 1 - len + i) % a.u0, n = end > i ? end - i : 0, straight = min(n, a.u0 - slot);
    ulong base = ulong(t.y) * a.u0 * V;
    for (i = sg; i < n;) {
        ulong from = base + ulong(i < straight ? slot + i : i - straight) * V;
        device const half4 *k = (device const half4 *)a.p1 + from, *v = (device const half4 *)a.p2 + from;
        for (uint stop = i < straight ? straight : n; i < stop; i += nsg, k += nsg * V, v += nsg * V) {
            float d[GM] = {}, f[GM], e[GM];
            UNROLL for (uint j = 0; j < W; j++) {
                float4 x = float4(k[at[j]]);
                UNROLL for (uint g = 0; g < GM; g++) d[g] += dot(float4(q[g][j]), x);
            }
            UNROLL for (uint g = 0; g < GM; g++) {
                float x = simd_sum(d[g]) * scale;
                if (CAP) x = cap * tanh(x / cap);
                float top = max(m[g], x);
                f[g] = fast::exp(m[g] - top); e[g] = fast::exp(x - top);
                m[g] = top; s[g] = s[g] * f[g] + e[g];
            }
            UNROLL for (uint j = 0; j < W; j++) {
                float4 x = float4(v[at[j]]);
                UNROLL for (uint g = 0; g < GM; g++) o[g][j] = o[g][j] * f[g] + x * e[g];
            }
        }
    }
    UNROLL for (uint g = 0; g < GM; g++) {
        if (g >= heads) break;
        if (l == 0) part[sg] = float2(m[g], s[g]);
        UNROLL for (uint j = 0; j < W; j++) mixed[(sg * W + j) * 32 + l] = half4(s[g] > 0 ? o[g][j] / s[g] : 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float top = -INFINITY, sum = 0;
            float4 v[W] = {};
            for (uint n = 0; n < nsg; n++) if (part[n].y > 0) top = max(top, part[n].x);
            for (uint n = 0; n < nsg; n++) {
                float w = part[n].y > 0 ? part[n].y * exp(part[n].x - top) : 0;
                sum += w;
                UNROLL for (uint j = 0; j < W; j++) v[j] += float4(mixed[(n * W + j) * 32 + l]) * w;
            }
            device float *p = (device float *)a.p5 + ((first + g) * a.u4 + piece) * (a.u2 + 4);
            if (a.u4 > 1 && l == 0) { p[0] = top; p[1] = sum; }
            UNROLL for (uint j = 0; j < W; j++) {
                float4 x = sum > 0 ? v[j] / sum : 0;
                if (a.u4 == 1) emit(a, first + g, j * 32 + l, x);
                else if (j * 32 + l < V) ((device float4 *)(p + 4))[j * 32 + l] = x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Numbered 4 W + GM
#define ATTEND(n, W, GM) EXPORT("attend_" #n, attend<W, GM, false>) EXPORT("attend_cap_" #n, attend<W, GM, true>)
ATTEND(5, 1, 1) ATTEND(6, 1, 2) ATTEND(8, 1, 4) ATTEND(9, 2, 1) ATTEND(10, 2, 2) ATTEND(12, 2, 4) ATTEND(17, 4, 1) ATTEND(18, 4, 2)

// Then, when there are several pieces: puts those of head t.x together.
kernel void attend_join(constant Args &a [[buffer(0)]], GROUP) {
    device const float *p = (device const float *)a.p5 + t.x * a.u4 * (a.u2 + 4);
    float top = -INFINITY, sum = 0;
    for (uint n = 0; n < a.u4; n++) if (p[n * (a.u2 + 4) + 1] > 0) top = max(top, p[n * (a.u2 + 4)]);
    for (uint n = 0; n < a.u4; n++) sum += p[n * (a.u2 + 4) + 1] * exp(p[n * (a.u2 + 4)] - top);
    for (uint i = l; i < a.u2 / 4; i += 32) {
        float4 v = 0;
        for (uint n = 0; n < a.u4; n++) { device const float *x = p + n * (a.u2 + 4); v += ((device const float4 *)(x + 4))[i] * x[1] * exp(x[0] - top); }
        emit(a, t.x, i, v / sum);
    }
}

// ---- A prompt: 16 tokens (t.x) of one head (t.y) against B x 8 keys at a time, with 8x8 products. G SIMD groups have 8 N of
// its H values each. u2 = H | heads << 16, u3 = heads per kv head | tokens << 16, u4 stride of out.
// What costs is the reading of blocks, so each serves two products, and none is read transposed (a third slower): the scores
// are keys x queries. Everybody adds up the scores of all and does the whole softmax: one barrier a step, and nobody waits.
// Every H has a kernel of its own: only loops of known length keep the sums in registers, which is twice as fast.
typedef simdgroup_half8x8 H8;
typedef simdgroup_float8x8 F8;
#define EACH(i, n) UNROLL for (uint i = 0; i < n; i++)
// A lane has two neighbours of a row of an 8x8 matrix: rows and columns go by quadrants of 4x4. test_gpu checks it.
inline uint lane_row(uint l) { return (l >> 1 & 3) | l >> 4 << 2; }
inline uint lane_column(uint l) { return (l & 1 | l >> 2 & 2) * 2; }
inline float2 lane(F8 m) { return (thread float2 &)m; }
inline F8 lanes(float2 x) { return (thread F8 &)x; }
inline H8 lanes(half2 x) { return (thread H8 &)x; }
inline float row_max(float x) { x = max(x, simd_shuffle_xor(x, 1)); return max(x, simd_shuffle_xor(x, 8)); }
inline float row_sum(float x) { x += simd_shuffle_xor(x, 1); return x + simd_shuffle_xor(x, 8); }

template <uint N, uint G, uint B, bool CAP> kernel void attend_prompt(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    enum { H = 8 * N * G, STEP = 8 * B };
    threadgroup half turned[H * 16];                 // the queries of each SIMD group: [value][token]
    threadgroup float parts[2][G][STEP][16];            // its part of the scores: [key][token]. Two, for this step and the next
    uint heads = a.u2 >> 16, tokens = a.u3 >> 16, tok = t.x * 16, ring = a.u0, pos = a.u1 + tok, r = lane_row(l), c = lane_column(l);
    uint from = pos + 1 > a.u5 ? pos + 1 - a.u5 : 0, end = a.u1 + min(tok + 16, tokens), slot = from % ring;
    ulong mine = sg * N * 8, base = ulong(t.y / (a.u3 % 65536)) * ring * H + mine;
    device const half *keys = (device const half *)a.p1 + base, *values = (device const half *)a.p2 + base;
    threadgroup half *q = turned + sg * N * 128;
    float cap = as_type<float>(a.u7) * M_LOG2E_F, scale = as_type<float>(a.u6) * M_LOG2E_F, m[2] = {-1e30f, -1e30f}, s[2] = {0, 0};
    F8 o[2][N];
    EACH(x, 2) {
        device const half *p = (device const half *)a.p0 + (ulong(min(tok + x * 8 + r, tokens - 1)) * heads + t.y) * H + mine + c;
        EACH(j, N) { EACH(i, 2) q[(j * 8 + c + i) * 16 + x * 8 + r] = p[j * 8 + i]; o[x][j] = F8(0); }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float *here = &parts[0][0][c][r];
    for (uint turn = 0; from < end; from += STEP, turn ^= 1) {
        // The step in one stretch of the ring? Otherwise lanes read rows, the last key again and again after the end.
        // One index a lane and constant offsets: for simdgroup_load the compiler computes the address of every block (12 % slower).
        #define WHOLE(M, x) H8 M = lanes(half2(*(device const packed_half2 *)(x##_here + b * 8 * H + j * 8)));
        #define ROWS(M, x) H8 M = lanes(half2(*(device const packed_half2 *)(x + (slot + min(b * 8 + r, end - 1 - from)) % ring * H + j * 8 + c)));
        device const half *keys_here = keys + (slot + r) * H + c, *values_here = values + (slot + r) * H + c;
        bool whole = from + STEP <= end && slot + STEP <= ring;
        F8 d[B][2];
        H8 w[2][B];
        EACH(b, B) EACH(x, 2) d[b][x] = F8(0);
        #define SCORES(READ) EACH(j, N) { H8 y[2]; EACH(x, 2) simdgroup_load(y[x], q + j * 128 + x * 8, 16); \
            EACH(b, B) { READ(k, keys) EACH(x, 2) simdgroup_multiply_accumulate(d[b][x], k, y[x], d[b][x]); } }
        if (whole) SCORES(WHOLE) else SCORES(ROWS)
        EACH(b, B) EACH(x, 2) simdgroup_store(d[b][x], &parts[turn][sg][b * 8][x * 8], 16);
        if (G == 1) simdgroup_barrier(mem_flags::mem_threadgroup); else threadgroup_barrier(mem_flags::mem_threadgroup);
        // The weights are relative to the largest score so far: when it grows, the sums so far are scaled down.
        bool all = from + STEP <= pos + 1 && from + a.u5 >= pos + 16;       // every token sees every key
        EACH(x, 2) {
            float top = m[x], sum = 0;                      // all scores are powers of 2
            float2 e[B];
            EACH(b, B) {
                e[b] = 0;
                EACH(g, G) { threadgroup const float *p = here + int(turn * G * STEP * 16); e[b] += float2(p[(g * STEP + b * 8) * 16 + x * 8], p[(g * STEP + b * 8 + 1) * 16 + x * 8]); }
                e[b] *= scale;
                if (CAP) e[b] = cap * tanh(e[b] / cap);
            }
            if (!all) EACH(b, B) {
                uint2 key = from + b * 8 + c + uint2(0, 1);
                e[b] = select(float2(-1e30f), e[b], key < end && key <= pos + x * 8 + r && key + a.u5 > pos + x * 8 + r);
            }
            EACH(b, B) top = max(top, max(e[b].x, e[b].y));
            top = row_max(top);
            EACH(b, B) { e[b] = fast::exp2(e[b] - top); w[x][b] = lanes(half2(e[b])); sum += e[b].x + e[b].y; }
            float down = fast::exp2(m[x] - top);
            if (simd_any(m[x] < top)) EACH(j, N) o[x][j] = lanes(lane(o[x][j]) * down);
            m[x] = top;
            s[x] = s[x] * down + sum;
        }
        #define MIX(READ) EACH(j, N) EACH(b, B) { READ(v, values) EACH(x, 2) simdgroup_multiply_accumulate(o[x][j], w[x][b], v, o[x][j]); }
        if (whole) MIX(WHOLE) else MIX(ROWS)
        slot += STEP; while (slot >= ring) slot -= ring;
    }
    EACH(x, 2) s[x] = row_sum(s[x]);
    EACH(x, 2) if (tok + x * 8 + r < tokens) EACH(j, N) {
        ulong row = ulong(tok + x * 8 + r) * a.u4, column = mine + j * 8 + c;
        float2 v = lane(o[x][j]) / s[x];
        if (a.p4) v /= 1 + exp(-*(device const packed_float2 *)((device const float *)a.p4 + row + (t.y * 2 + 1) * H + column));
        *(device packed_half2 *)((device half *)a.p3 + row + t.y * H + column) = half2(v);
    }
}
// Numbered H / 16 + CAP. The shapes are measured (M3): more keys at a time are better until the registers are full.
#define PROMPT(n, m, N, G, B) EXPORT("prompt_" #n, attend_prompt<N, G, B, false>) EXPORT("prompt_" #m, attend_prompt<N, G, B, true>)
PROMPT(2, 3, 4, 1, 6)    PROMPT(4, 5, 4, 2, 4)    PROMPT(6, 7, 6, 2, 4)    PROMPT(8, 9, 8, 2, 3)
PROMPT(10, 11, 10, 2, 2) PROMPT(12, 13, 6, 4, 3)  PROMPT(14, 15, 7, 4, 3)  PROMPT(16, 17, 8, 4, 3)
PROMPT(18, 19, 9, 4, 2)  PROMPT(20, 21, 10, 4, 2) PROMPT(22, 23, 11, 4, 2) PROMPT(24, 25, 12, 4, 2)
PROMPT(26, 27, 13, 4, 3) PROMPT(28, 29, 14, 4, 3) PROMPT(30, 31, 15, 4, 2) PROMPT(32, 33, 16, 4, 2)
