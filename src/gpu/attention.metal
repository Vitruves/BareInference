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

// ---- A prompt: 8 tokens (t.x) of one head (t.y) by 4 SIMD groups, each with a quarter of the values, against 16 keys at a time
// with 8x8 products. u2 = H | heads << 16, u3 = heads per kv head | tokens << 16, u4 stride of out. The weights are relative to
// the largest score so far, m: when it grows, what was summed is scaled down by the diagonal matrix in down.
// N = 8x8 blocks of values per SIMD group, H / 32, or 0 for any H up to 512. A known N keeps q and o in registers.
template <uint N, bool CAP> kernel void attend_prompt(constant Args &a [[buffer(0)]], GROUP, SIMD) {
    #define EACH(j) UNROLL for (uint j = 0; j < T; j++)
    threadgroup float scores[4 * 128], down[64];
    threadgroup half weights[128], edge[4 * 128];
    threadgroup bool grown[1];
    const uint H = N ? N * 32 : a.u2 & 0xffff, T = N ? N : H / 32;
    uint heads = a.u2 >> 16, tokens = a.u3 >> 16, mine = sg * (H / 4), tok = t.x * 8, ring = a.u0;
    uint from = a.u1 + tok + 1 > a.u5 ? a.u1 + tok + 1 - a.u5 : 0, count = a.u1 + min(tok + 8, tokens) - from, slot = from % ring;
    ulong base = ulong(t.y / (a.u3 & 0xffff)) * ring * H + mine;
    float scale = as_type<float>(a.u6), cap = as_type<float>(a.u7), m = -1e30f, s = 0;
    threadgroup half *own = edge + sg * 128;
    uint r = l >> 2, c = (l & 3) * 2;           // a lane's place in 8 rows of 8 values, two at a time
    simdgroup_half8x8 q[N ? N : 16];
    simdgroup_float8x8 o[N ? N : 16], f;
    EACH(j) {
        device const half *x = (device const half *)a.p0 + (ulong(min(tok + r, tokens - 1)) * heads + t.y) * H + mine + j * 8 + c;
        own[r * 8 + c] = x[0]; own[r * 8 + c + 1] = x[1];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(q[j], own, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        o[j] = simdgroup_float8x8(0);
    }
    for (uint i = 0; i < count; i += 16) {
        uint keys = min(16u, count - i);
        // use(j, 8 cached rows, the 8 after them) for each block of columns j of this SIMD group
        auto cached = [&](device uchar *cache, bool turn, auto use) {
            device const half *x = (device const half *)cache + base;
            simdgroup_half8x8 b, b2;
            if (keys == 16 && slot + 16 <= ring) {
                x += slot * H;
                EACH(j) {
                    simdgroup_load(b, x + j * 8, H, ulong2(0), turn);
                    simdgroup_load(b2, x + 8 * H + j * 8, H, ulong2(0), turn);
                    use(j, b, b2);
                }
            } else EACH(j) {                    // row by row, zeros after the last key
                uint k = l >> 1, at4 = (l & 1) * 4, row = slot + k < ring ? slot + k : slot + k - ring;
                *(threadgroup half4 *)(own + k * 8 + at4) = k < keys ? half4(*(device const packed_half4 *)(x + row * H + j * 8 + at4)) : 0;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(b, own, 8, ulong2(0), turn);
                simdgroup_load(b2, own + 64, 8, ulong2(0), turn);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                use(j, b, b2);
            }
        };
        simdgroup_float8x8 d = simdgroup_float8x8(0), d2 = simdgroup_float8x8(0);
        cached(a.p1, true, [&](uint j, thread simdgroup_half8x8 &k, thread simdgroup_half8x8 &k2) {
            simdgroup_multiply_accumulate(d, q[j], k, d);
            simdgroup_multiply_accumulate(d2, q[j], k2, d2);
        });
        simdgroup_store(d, scores + sg * 128, 16);
        simdgroup_store(d2, scores + sg * 128 + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {                          // softmax: 8 tokens x 16 keys, 4 keys per lane
            uint n = (l & 3) * 4, pos = a.u1 + tok + r;
            uint4 key = from + i + n + uint4(0, 1, 2, 3);
            threadgroup const float4 *x = (threadgroup const float4 *)(scores + r * 16 + n);
            float4 e = (x[0] + x[32] + x[64] + x[96]) * scale;
            if (CAP) e = cap * tanh(e / cap);
            e = select(float4(-1e30f), e, key < from + i + keys && key <= pos && key + a.u5 > pos);
            float top = max(m, quad_max(max(max(e.x, e.y), max(e.z, e.w)))), shrink = m > -1e29f ? exp(m - top) : 0;
            bool any = simd_any(m > -1e29f && top > m);
            if (l == 0) grown[0] = any;
            down[r * 8 + c] = c == r ? shrink : 0; down[r * 8 + c + 1] = c + 1 == r ? shrink : 0;
            m = top;
            e = select(exp(e - m), 0, e <= -1e29f);
            s = s * shrink + quad_sum(dot(e, 1));
            *(threadgroup half4 *)(weights + r * 16 + n) = half4(e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);        // nobody writes what the others read below before the next one
        if (grown[0]) { simdgroup_load(f, down, 8); EACH(j) simdgroup_multiply(o[j], f, o[j]); }
        simdgroup_half8x8 w, w2;
        simdgroup_load(w, weights, 16);
        simdgroup_load(w2, weights + 8, 16);
        cached(a.p2, false, [&](uint j, thread simdgroup_half8x8 &v, thread simdgroup_half8x8 &v2) {
            simdgroup_multiply_accumulate(o[j], w, v, o[j]);
            simdgroup_multiply_accumulate(o[j], w2, v2, o[j]);
        });
        slot = slot + 16 < ring ? slot + 16 : slot + 16 - ring;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && c == 0) down[r] = s > 0 ? 1 / s : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = down[r];
    threadgroup float *x = scores + sg * 128;
    EACH(j) {
        simdgroup_store(o[j], x, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tok + r < tokens) {
            uint at2 = mine + j * 8 + c;
            float2 v = float2(x[r * 8 + c], x[r * 8 + c + 1]) * inverse;
            if (a.p4) v /= 1 + exp(-*(device const packed_float2 *)((device const float *)a.p4 + ulong(tok + r) * a.u4 + (t.y * 2 + 1) * H + at2));
            *(device packed_half2 *)((device half *)a.p3 + ulong(tok + r) * a.u4 + t.y * H + at2) = half2(v);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Numbered 2 N + CAP
#define PROMPT(n, N, CAP) EXPORT("prompt_" #n, attend_prompt<N, CAP>)
PROMPT(0, 0, false) PROMPT(4, 2, false) PROMPT(8, 4, false) PROMPT(16, 8, false) PROMPT(32, 16, false)
PROMPT(1, 0, true)  PROMPT(5, 2, true)  PROMPT(9, 4, true)  PROMPT(17, 8, true)  PROMPT(33, 16, true)
