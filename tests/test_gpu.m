// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Every kernel of src/gpu against double precision: sizes that are no multiple of the tiles, caches that wrap around.
#import <Metal/Metal.h>
#include <math.h>
#include "gfile.h"
#include "gguf.h"
#include "kernels.h"
#include "model.h"

typedef struct { uint64_t p[10]; uint32_t u[8]; } Args;
static id<MTLDevice> dev; static id<MTLLibrary> lib; static id<MTLCommandQueue> queue; static id<MTLBuffer> memory;
static id<MTLBinaryArchive> archive;
static size_t used; static int failed;

static void *get(size_t bytes) { void *p = (char *)memory.contents + used; used = (used + bytes + 255) & ~(size_t)255; if (used > memory.length) { puts("memory"); exit(1); } memset(p, 0, bytes); return p; }
static uint64_t gpu(const void *p) { return p ? memory.gpuAddress + (uint64_t)((const char *)p - (const char *)memory.contents) : 0; }
static double rnd(void) { return (arc4random_uniform(20001) - 10000.0) * 1e-4; }
static float *floats(size_t n, double scale) { float *p = get(n * 4); for (size_t i = 0; i < n; i++) p[i] = (float)(rnd() * scale); return p; }
static __fp16 *halves(size_t n, double scale) { __fp16 *p = get(n * 2); for (size_t i = 0; i < n; i++) p[i] = (__fp16)(rnd() * scale); return p; }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void run(NSString *name, Args a, size_t x, size_t y, size_t threads) {
    static NSMutableDictionary *made; if (!made) made = [NSMutableDictionary new];
    id<MTLComputePipelineState> p = made[name];
    if (!p) {
        id<MTLFunction> f = [lib newFunctionWithName:name];
        NSError *err = nil;
        if (f && archive) {
            MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
            d.computeFunction = f;
            d.binaryArchives = @[archive];
            p = [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&err];
        } else if (f) p = [dev newComputePipelineStateWithFunction:f error:&err];
        if (!p) { NSLog(@"%@ is missing: %@", name, err); exit(1); }
        made[name] = p;
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e useResource:memory usage:MTLResourceUsageRead | MTLResourceUsageWrite]; [e setComputePipelineState:p]; [e setBytes:&a length:sizeof a atIndex:0]; [e setThreadgroupMemoryLength:8192 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s: %s\n", name.UTF8String, cb.error.description.UTF8String); failed++; }
}
static double worst;                        // largest error, relative to the size of what was summed
static void near(double got, double want, double size) { double d = fabs(got - want) / (size + 1e-9); if (!(d <= worst)) worst = d == d ? d : INFINITY; }
static void report(const char *what, double limit) { if (!(worst < limit)) failed++, printf("%-28s FAILED: %.1e\n", what, worst); else printf("%-28s ok  %.1e\n", what, worst); worst = 0; used = 0; }

// ---- weights
static const struct { int type; const char *name; int cols, bytes, scales[2], n; } formats[] = {
    {0, "F32", 32, 128}, {1, "F16", 32, 64}, {30, "BF16", 32, 64}, {2, "Q4_0", 32, 18, {0}, 1}, {3, "Q4_1", 32, 20, {0, 2}, 2}, {6, "Q5_0", 32, 22, {0}, 1}, {7, "Q5_1", 32, 24, {0, 2}, 2}, {8, "Q8_0", 32, 34, {0}, 1},
    {20, "IQ4_NL", 32, 18, {0}, 1}, {39, "MXFP4", 32, 17}, {10, "Q2_K", 256, 84, {80, 82}, 2}, {11, "Q3_K", 256, 110, {108}, 1}, {12, "Q4_K", 256, 144, {0, 2}, 2}, {13, "Q5_K", 256, 176, {0, 2}, 2}, {14, "Q6_K", 256, 210, {208}, 1},
    {16, "IQ2_XXS", 256, 66, {0}, 1}, {17, "IQ2_XS", 256, 74, {0}, 1}, {18, "IQ3_XXS", 256, 98, {0}, 1}, {21, "IQ3_S", 256, 110, {0}, 1}, {22, "IQ2_S", 256, 82, {0}, 1}, {23, "IQ4_XS", 256, 136, {0}, 1}, {34, "TQ1_0", 256, 54, {52}, 1}, {35, "TQ2_0", 256, 66, {64}, 1},
    {36, "B4", 0, 576, {0}, 1}, {37, "B8", 0, 1088, {0}, 1}, {38, "B4A", 0, 640, {0}, 2}, {40, "B2", 0, 384, {0}, 2}, {41, "B3", 0, 448, {0}, 1}, {42, "B4I", 0, 576, {0}, 1}, {43, "B4M", 0, 576, {0}, 1}, {44, "B5", 0, 768, {0}, 2}, {45, "B6", 0, 832, {0}, 1}, {46, "B16", 0, 2048}, {47, "BP4", 0, 576, {0}, 1}, {50, "VQ2", 0, 320, {0}, 1}, {51, "VQ3", 0, 448, {0}, 1},
    {52, "B4S", 0, 2112, {0}, 1}, {53, "B4AS", 0, 2176, {0}, 2}, {54, "VQ2S", 0, 1088, {0}, 1}, {55, "VQ3S", 0, 1600, {0}, 1}, {56, "B12", 0, 1600, {0}, 1}};

// Row r, column c of a tile, bit by bit
static double tile(int type, const uint8_t *w, int r, int c) {
    static const int nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}, fp[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const __fp16 *s = (const __fp16 *)w; double d = s[r], m = s[32 + r]; int b = r * 4 + c % 4;
    #define NIBBLE(at) (w[at + c / 4 % 4 * 128 + b] >> c / 16 * 4 & 15)
    #define PAIR(at) (w[at + c / 4 % 2 * 128 + b] >> c / 8 * 2 & 3)
    #define ONE(at) (w[at + b] >> c / 4 & 1)
    switch (type) {
    case 36: return (NIBBLE(64) - 8) * d;          case 37: return (int8_t)w[64 + c / 4 * 128 + b] * d;       case 38: return NIBBLE(128) * d + m;
    case 40: return PAIR(128) * d + m;             case 41: return (PAIR(64) + 4 * ONE(320) - 4) * d;         case 42: return nl[NIBBLE(64)] * d;
    case 43: return fp[NIBBLE(64)] * d;            case 44: return (NIBBLE(128) + 16 * ONE(640)) * d + m;     case 45: return (NIBBLE(64) + 16 * PAIR(576) - 32) * d;
    case 50: { int p = c / 2, k = p & 3, hi = p >= 8, w1 = (p & 4) != 0; uint8_t q = w[64 + w1 * 128 + r * 4 + k]; int idx = hi ? (q >> 4) : (q & 15); return ((c & 1) ? bare_vq2_cb1[idx] : bare_vq2_cb0[idx]) * d; }
    case 51: { int p = c / 2, k = p & 3, hi = p >= 8, w1 = (p & 4) != 0; uint8_t q = w[64 + w1 * 128 + r * 4 + k], qh = w[320 + r * 4 + k]; int hsh = w1 * 4 + hi * 2; int idx = (hi ? (q >> 4) : (q & 15)) | (((qh >> hsh) & 3) << 4); return ((c & 1) ? bare_vq3_cb1[idx] : bare_vq3_cb0[idx]) * d; }
    case 56: { const uint16_t *u = (const uint16_t *)(w + 64) + r * 4 + c % 4; int q = u[c / 4 % 6 * 128] >> 3 & 0x17ff;
        if (c >= 24) { u += (c - 24) / 4 * 384; q = 0; for (int j = 0; j < 3; j++) q |= (u[j * 128] & 7) << 3 * j | (u[j * 128] >> 14 & 1) << (j ? 11 - j : 12); }
        int e = q >> 7 & 15; double v = e ? ldexp(1 + (q & 127) / 128.0, e - 15) : ldexp((q & 127) / 128.0, -14); return (q >> 12 ? -v : v) * d; }
    default: return ((const __fp16 *)w)[c / 4 * 128 + b];
    }
}
static uint8_t *weights(int f, int rows, int cols, double *full) {
    int tiles = !formats[f].cols, type = formats[f].type, v3 = is_bare_v3_tile(type);
    size_t block = (size_t)formats[f].bytes;
    size_t bytes = v3 ? (size_t)(rows + 31) / 32 * (size_t)(cols / 128) * block : (tiles ? (size_t)(rows + 31) / 32 * (size_t)(cols / 32) * block : (size_t)rows * (size_t)(cols / formats[f].cols) * block);
    uint8_t *w = get(bytes); arc4random_buf(w, bytes);
    if (v3) {
        int nb128 = cols / 128, nt = (rows + 31) / 32;
        for (int t = 0; t < nt; t++) {
            uint8_t *tp = w + (size_t)t * (size_t)nb128 * block;
            for (int sb = 0; sb < nb128; sb++) for (int h = 0; h < formats[f].n; h++) for (int l = 0; l < 32; l++) {
                __fp16 v = (__fp16)(rnd() * 0.01); memcpy(tp + (size_t)sb * block + (size_t)h * 64 + (size_t)l * 2, &v, 2);
            }
            float *tmp = malloc(32 * (size_t)cols * 4);
            int nr = rows - t * 32 < 32 ? rows - t * 32 : 32;
            bare_untile(type, tp, cols, nr, tmp);
            for (int r = 0; r < nr; r++) for (int c = 0; c < cols; c++) full[(t * 32 + r) * cols + c] = tmp[r * cols + c];
            free(tmp);
        }
        return w;
    }
    if (type == 47) {
        // BP4 per-tile planes: set random fp16 scales at tile + b*320, decode exact ground truth via bare_untile!
        int nb = cols / 32, nt = (rows + 31) / 32;
        for (int t = 0; t < nt; t++) {
            uint8_t *tp = w + (size_t)t * (size_t)nb * 576;
            for (int b = 0; b < nb; b++) for (int l = 0; l < 32; l++) {
                __fp16 v = (__fp16)(rnd() * 0.01); memcpy(tp + (size_t)b * 320 + (size_t)l * 2, &v, 2);
            }
            float *tmp = malloc(32 * (size_t)cols * 4);
            int nr = rows - t * 32 < 32 ? rows - t * 32 : 32;
            bare_untile(TYPE_BP4, tp, cols, nr, tmp);
            for (int r = 0; r < nr; r++) for (int c = 0; c < cols; c++) full[(t * 32 + r) * cols + c] = tmp[r * cols + c];
            free(tmp);
        }
        return w;
    }
    if (type == 8 || type == 37) for (size_t i = 0; i < bytes; i++) if (w[i] == 0x80) w[i] = 0x7f;
    if (type == 0) for (size_t i = 0; i < bytes / 4; i++) ((float *)w)[i] = (float)rnd();
    if (type == 1 || type == 46) for (size_t i = 0; i < bytes / 2; i++) ((__fp16 *)w)[i] = (__fp16)rnd();
    if (type == 30) for (size_t i = 0; i < bytes / 2; i++) { float v = (float)rnd(); memcpy(w + 2 * i, (char *)&v + 2, 2); }
    if (type == 39) for (size_t i = 0; i < bytes; i += 17) w[i] = (uint8_t)(118 + arc4random_uniform(6));
    for (size_t b = 0; b < bytes && formats[f].n; b += block) for (int h = 0; h < formats[f].n; h++) for (int l = 0; l < (tiles ? 32 : 1); l++) { __fp16 v = (__fp16)(rnd() * 0.01); memcpy(w + b + (tiles ? h * 64 + l * 2 : formats[f].scales[h]), &v, 2); }
    float *row = malloc((size_t)cols * 4);
    for (int r = 0; r < rows; r++) {
        if (!tiles) bare_dequant_row(type, w + (size_t)r * cols / formats[f].cols * block, cols, row);
        for (int c = 0; c < cols; c++) full[r * cols + c] = tiles ? tile(type, w + ((size_t)(r / 32) * cols / 32 + c / 32) * block, r % 32, c % 32) : row[c];
    }
    free(row); return w;
}
static void check(const double *w, const __fp16 *h, const float *o, int rows, int cols, int n, int hs, int os) {
    for (int t = 0; t < n; t++) for (int r = 0; r < rows; r++) { double s = 0, z = 0; for (int c = 0; c < cols; c++) { double v = w[r * cols + c] * h[t * hs + c]; s += v; z += v * v; } near(o[t * os + r], s, sqrt(z)); }
}
static void products(void) {
    enum { ROWS = 104, N = 37 };
    for (int f = 0; f < (int)(sizeof formats / sizeof *formats); f++) {
        int type = formats[f].type, tiles = !formats[f].cols, cols = (formats[f].cols == 256 || is_bare_v3_tile(type)) ? 512 : 288, hs = cols + 32, os = ROWS + 24;
        double *full = malloc(sizeof(double) * ROWS * (size_t)cols); uint8_t *w = weights(f, ROWS, cols, full); __fp16 *h = halves((size_t)hs * 64, 1); float *o = get((size_t)os * 64 * 4);
        Args a = {{gpu(w), gpu(h), gpu(o)}, {(uint32_t)cols / 32, (uint32_t)hs, (uint32_t)os, ROWS, 1, 1}};
        run([NSString stringWithFormat:@"mv_%d", type], a, tiles ? (ROWS + 31) / 32 : ROWS / 2, 1, tiles ? 256 : 32); check(full, h, o, ROWS, cols, 1, hs, os);
        memset(o, 0, (size_t)os * 256); run([NSString stringWithFormat:@"mm_%d", type], a, (ROWS + 63) / 64, 1, 64);
        if (MM64_FORMATS >> type & 1) {
            float *o2 = get((size_t)os * 64 * 4); Args c = a; c.p[2] = gpu(o2);
            run([NSString stringWithFormat:@"mm64_%d", type], c, (ROWS + 63) / 64, 1, 128); check(full, h, o2, ROWS, cols, 64, hs, os);
        }
        Args b = a; b.p[1] += (uint64_t)hs * 64; b.p[2] += (uint64_t)os * 128; run([NSString stringWithFormat:@"mm16_%d", type], b, (ROWS + 63) / 64, 1, 64); check(full, h, o, ROWS, cols, N, hs, os);
        if (type == 2 || type == 8 || type == 12 || type == 13 || type == 14 || tiles) for (uint32_t pieces = 1; pieces <= 4; pieces += 3) {
            for (size_t thr = 32; thr <= (tiles ? 128 : 32); thr *= 4) {
                memset(o, 0, (size_t)os * 256); a.u[4] = 7; a.u[5] = pieces;
                run([NSString stringWithFormat:@"few_%d", type], a, (ROWS + 31) / 32, pieces, thr);
                check(full, h, o, ROWS, cols, 7, hs, os);
            }
        }
        free(full); report(formats[f].name, 3e-3);
    }
}

// ---- attention
static void attention(void) {
    struct { int H, heads, kv, ring, window, pos; float cap; int gate, shared, pieces; } c[24] = {{128, 4, 2, 64, 64, 40, 0, 0, 2, 1}, {128, 4, 4, 64, 64, 5, 0, 0, 1, 1}, {96, 4, 1, 40, 33, 71, 0, 0, 4, 2}, {256, 4, 1, 48, 30, 90, 50, 1, 4, 1}, {256, 6, 2, 512, 512, 300, 0, 1, 4, 2}, {512, 2, 1, 64, 64, 50, 0, 1, 2, 4}, {512, 2, 1, 64, 64, 50, 30, 0, 1, 1}, {32, 2, 2, 64, 64, 30, 0, 0, 1, 1}};
    for (int k = 8; k < 24; k++) c[k] = (typeof(*c)){(k - 7) * 32, 2, 1, 128, 70, 200, k % 3 ? 0 : 40, k & 1, 2, 1};     // every size of heads: a prompt of several tiles around the ring
    for (size_t k = 0; k < sizeof c / sizeof *c; k++) for (int prompt = 0; prompt < 2; prompt++) {
        int H = c[k].H, nh = c[k].heads, per = nh / c[k].kv, n = prompt ? k < 8 ? 13 : 45 : 1, stride = nh * H * 2, ring = c[k].ring, pos = prompt && c[k].pos + 13 > ring && c[k].window == ring ? ring - 13 : c[k].pos;
        __fp16 *q = halves((size_t)n * nh * H, 2), *K = halves((size_t)c[k].kv * ring * H, 2), *V = halves((size_t)c[k].kv * ring * H, 2), *o = get((size_t)n * stride * 2); float *g = floats((size_t)n * stride, 3), *room = get((size_t)nh * 16 * (H + 4) * 4), scale = 1 / sqrtf(H);
        Args a = {{gpu(q), gpu(K), gpu(V), gpu(o), c[k].gate ? gpu(g) : 0, gpu(room)}, {ring, pos, H, per, c[k].pieces, c[k].window, bits(scale), bits(c[k].cap)}};
        if (prompt) { a.u[2] = H | nh << 16; a.u[3] = per | n << 16; a.u[4] = stride; run([NSString stringWithFormat:@"prompt_%d", H / 16 + (c[k].cap > 0)], a, (n + 15) / 16, nh, H <= 32 ? 32 : H <= 160 ? 64 : 128); }
        else {
            int wide = H <= 128 ? 1 : H <= 256 ? 2 : 4;
            run([NSString stringWithFormat:c[k].cap > 0 ? @"attend_cap_%d" : @"attend_%d", wide * 4 + c[k].shared], a, (size_t)((per + c[k].shared - 1) / c[k].shared * c[k].pieces), c[k].kv, c[k].pieces > 1 ? 256 : 512);
            if (c[k].pieces > 1) run(@"attend_join", a, nh, 1, 32);
        }
        for (int t = 0; t < n; t++) for (int h = 0; h < nh; h++) {
            int end = pos + t + 1, from = end > c[k].window ? end - c[k].window : 0; double top = -1e30, sum = 0, s[1024], v[512] = {0};
            for (int p = from; p < end; p++) { double d = 0; for (int i = 0; i < H; i++) d += (double)q[(t * nh + h) * H + i] * K[(h / per * ring + p % ring) * H + i]; d *= scale; if (c[k].cap > 0) d = c[k].cap * tanh(d / c[k].cap); s[p - from] = d; top = fmax(top, d); }
            for (int p = from; p < end; p++) { double e = exp(s[p - from] - top); sum += e; for (int i = 0; i < H; i++) v[i] += e * V[(h / per * ring + p % ring) * H + i]; }
            for (int i = 0; i < H; i++) near(o[t * stride + h * H + i], v[i] / sum / (c[k].gate ? 1 + exp(-g[t * stride + (h * 2 + 1) * H + i]) : 1), 1);
        }
        char what[64]; snprintf(what, sizeof what, "%s, heads of %d, %d", prompt ? "prompt" : "attention", H, (int)k); report(what, 6e-3);
    }
}

// ---- the rest of a layer
static double norm(const float *x, int n, double eps) { double s = 0; for (int i = 0; i < n; i++) s += (double)x[i] * x[i]; return 1 / sqrt(s / n + eps); }
static double gelu(double x) { return x / (1 + exp(-1.5957691216 * x * (1 + 0.044715 * x * x))); }
static double silu(double x) { return x / (1 + exp(-x)); }

static void layers(void) {
    enum { N = 3, E = 480, S = 512 };
    for (int post = 0; post < 2; post++) {
        float *x = floats(N * E, 2), *y = floats(N * E, 2), *w = floats(E, 1), *v = floats(E, 1), x0[N * E], y0[N * E]; __fp16 *h = get(N * S * 2); memcpy(x0, x, sizeof x0); memcpy(y0, y, sizeof y0);
        run(@"close", (Args){{gpu(x), gpu(y), post ? gpu(w) : 0, gpu(v), gpu(h)}, {E, S, bits(0.7f), 1, !post, bits(1e-5f)}}, N, 1, 32);
        for (int t = 0; t < N; t++) { double r = post ? norm(y0 + t * E, E, 1e-5) : 1, z[E], s = 0; for (int i = 0; i < E; i++) { z[i] = (x0[t * E + i] + y0[t * E + i] * r * (post ? w[i] : 1)) * 0.7f; s += z[i] * z[i]; }
            for (int i = 0; i < E; i++) { near(x[t * E + i], z[i], 1); near(y[t * E + i], 0, 1); near(h[t * S + i], z[i] / sqrt(s / E + 1e-5) * v[i], 1); } }
        report(post ? "close, norm of y" : "close", 1e-3);
    }
    for (int k = 0; k < 3; k++) {           // silu, gelu, gelu for a normalized x
        float *a = floats(N * S, 4), *b = floats(N * E, 2), *x = floats(N * 64, 3); __fp16 *h = get(N * S * 2);
        run(@"gate", (Args){{gpu(a), gpu(b), gpu(h), k == 2 ? gpu(x) : 0}, {S, E, 64, k > 0}}, 3, N, 32);
        for (int t = 0; t < N; t++) { double r = k == 2 ? 1 / norm(x + t * 64, 64, 0) : 1; for (int i = 0; i < 384; i++) { double g = a[t * S + i] * r; near(h[t * S + i], (k ? gelu(g) : silu(g)) * b[t * E + i], 1 + fabs(g)); } }
        report(k ? k == 2 ? "gate, gelu, x as it is" : "gate, gelu" : "gate, silu", 2e-3);
    }
    for (int k = 0; k < 4; k++) {           // Q and cache, both conventions for the pairs, partial rotation, bias, gate beside Q
        int H = k == 3 ? 512 : 96 + 32 * k, R = k == 2 ? H / 2 : H, heads = 2, cache = k & 1, ring = 5, pos = 4, wide = k == 2, step = wide ? 2 * H : H;
        float *x = floats((size_t)N * S * 4, 2), *w = floats(H, 1), *turn = floats((size_t)N * R, 1), *bias = floats((size_t)heads * step, 1); __fp16 *o = get((size_t)heads * 8 * H * 2);
        run(@"split", (Args){{gpu(x), k ? gpu(w) : 0, gpu(turn), gpu(o), k == 1 ? gpu(bias) : 0}, {S * 4, cache ? ring : 1, cache ? 1 : heads, pos, cache ? ring : 0, H | R << 16, (k != 1) | (k == 1) << 1 | wide << 2, 0}}, N, heads, 32);
        for (int t = 0; t < N; t++) for (int h = 0; h < heads; h++) { float v[512]; double r[512]; for (int i = 0; i < H; i++) v[i] = x[t * S * 4 + h * step + i] + (k == 1 ? bias[h * step + i] : 0);
            double s = k != 1 ? norm(v, H, 1e-6) : 1; for (int i = 0; i < H; i++) r[i] = v[i] * s * (k && k != 1 ? w[i] : 1);
            for (int i = 0; i < R / 2; i++) { int a = k == 1 ? 2 * i : i, b = k == 1 ? a + 1 : i + R / 2; double p = r[a], q = r[b], c = turn[t * R + i], d = turn[t * R + R / 2 + i]; r[a] = p * c - q * d; r[b] = q * c + p * d; }
            for (int i = 0; i < H; i++) near(o[(cache ? h * ring + (pos + t) % ring : t * heads + h) * H + i], r[i], 1); }
        report(cache ? "split, to the cache" : "split, queries", 2e-3);
    }
    {   float *x = floats(N * S, 2), *b = floats(E, 1), x0[N * S]; memcpy(x0, x, sizeof x0); run(@"add_bias", (Args){{gpu(x), gpu(b)}, {S, E}}, (E + 127) / 128, N, 32);
        for (int t = 0; t < N; t++) for (int i = 0; i < S; i++) near(x[t * S + i], x0[t * S + i] + (i < E ? b[i] : 0), 1); report("add_bias", 1e-6);
        x = floats(400, 1); run(@"zero", (Args){{gpu(x)}, {90}}, 3, 1, 32); for (int i = 0; i < 400; i++) near(i < 360 ? x[i] : x[i] != 0, i >= 360, 1); report("zero", 1e-3); }
    {   enum { V = 256, L = 2 }; float *p = floats(N * S, 2), *w = floats(V, 1), *o = floats(N * S, 1), o0[N * S]; memcpy(o0, o, sizeof o0); run(@"ple", (Args){{gpu(p), gpu(w), gpu(o)}, {S, V, S}}, L, N, 32);
        for (int t = 0; t < N; t++) for (int l = 0; l < L; l++) { double r = norm(p + t * S + l * V, V, 1e-6) * M_SQRT1_2; for (int i = 0; i < V; i++) near(o[t * S + l * V + i], o0[t * S + l * V + i] + p[t * S + l * V + i] * r * w[i], 1); } report("ple", 1e-5); }
}

// ---- experts of a mixture: pieces of 32 and of 16 pairs, and nothing written after their pairs
static void experts(void) {
    typedef struct { uint64_t w[3]; uint32_t first, n; } piece;
    enum { C = 512, R = 128, N = 64 };
    double *W[3]; for (int k = 0; k < 3; k++) W[k] = malloc(sizeof(double) * R * C);
    for (int f = 0; f < (int)(sizeof formats / sizeof *formats); f++) {
        int type = formats[f].type; char what[32];
        if (!formats[f].cols || type < 2 || type == 30 || type == 34 || type == 35) continue;
        piece *p = get(4 * sizeof *p); __fp16 *x = halves(N * C, 0.05);
        for (int k = 0; k < 3; k++) { uint64_t w = gpu(weights(f, R, C, W[k])); for (int j = 0; j < 4; j++) p[j].w[k] = w; }
        p[0].n = 32; p[1].first = 32; p[1].n = 5; p[2].n = 16; p[3].first = 16; p[3].n = 3;
        for (int few = 0; few < 2; few++) for (int down = 0; down < 2; down++) {
            __fp16 *o = get(N * R * 2); int n = few ? 19 : 37;
            run([NSString stringWithFormat:@"%s%s_%d", down ? "down" : "glu", few ? "16" : "", type], (Args){{gpu(p + 2 * few), gpu(x), gpu(o)}, {C / 32, C, R}}, R / 64, 2, 64);
            for (int t = 0; t < N; t++) for (int r = 0; r < R; r++) {
                double s[3] = {0}, z[3] = {0}; if (t < n) for (int k = 0; k < 3; k++) { for (int c = 0; c < C; c++) { double v = W[k][r * C + c] * x[t * C + c]; s[k] += v; z[k] += v * v; } z[k] = sqrt(z[k]); }
                near(o[t * R + r], down ? s[2] : silu(s[0]) * s[1], down ? z[2] : z[0] * z[1] + z[1]);
            }
        }
        snprintf(what, sizeof what, "experts, %s", formats[f].name); report(what, 6e-3);           // the errors of two products
    }
    for (int k = 0; k < 3; k++) free(W[k]);
}

// ---- one token, merged products on B8 tiles
static void merged(void) {
    enum { C = 512, R = 256 }; int b8 = 0; while (formats[b8].type != 37) b8++;
    double *G = malloc(sizeof(double) * 4096 * C), *U = malloc(sizeof(double) * R * C);
    {   uint8_t *g = weights(b8, R, C, G); __fp16 *h = halves(C, 1); float *y = floats(R, 1), y0[R]; memcpy(y0, y, sizeof y0);
        run(@"residual_37", (Args){{gpu(g), gpu(h), gpu(y)}, {C / 32}}, R / 32, C / 256, 32);
        for (int r = 0; r < R; r++) { double s = y0[r], z = 1; for (int c = 0; c < C; c++) { s += G[r * C + c] * h[c]; z += pow(G[r * C + c] * h[c], 2); } near(y[r], s, sqrt(z)); } report("residual", 1e-3);
    }
    for (int k = 0; k < 2; k++) { uint8_t *g = weights(b8, R, C, G), *u = weights(b8, R, C, U); __fp16 *h = halves(C, 1), *o = get(R * 2);
        run(k ? @"gelu_37" : @"silu_37", (Args){{gpu(g), gpu(h), gpu(o), gpu(u)}, {C / 32}}, R / 32, 1, 32);
        for (int r = 0; r < R; r++) { double a = 0, b = 0; for (int c = 0; c < C; c++) a += G[r * C + c] * h[c], b += U[r * C + c] * h[c]; near(o[r], (k ? gelu(a) : silu(a)) * b, 1 + fabs(a * b)); } report(k ? "gelu" : "silu", 2e-3); }
    for (int vt = 52; vt <= 55; vt++) {
        int fi = 0; while (formats[fi].type != vt) fi++;
        for (int k = 0; k < 2; k++) {
            uint8_t *g = weights(fi, R, C, G), *u = weights(fi, R, C, U); __fp16 *h = halves(C, 1), *o = get(R * 2);
            run([NSString stringWithFormat:k ? @"gelu_%d" : @"silu_%d", vt], (Args){{gpu(g), gpu(h), gpu(o), gpu(u)}, {C / 32}}, R / 32, 1, 64);
            for (int r = 0; r < R; r++) { double a = 0, b = 0; for (int c = 0; c < C; c++) a += G[r * C + c] * h[c], b += U[r * C + c] * h[c]; near(o[r], (k ? gelu(a) : silu(a)) * b, 1 + fabs(a * b)); }
            char nm[32]; snprintf(nm, sizeof nm, "%s %s", k ? "gelu" : "silu", formats[fi].name); report(nm, 3e-3);
        }
    }
    {   uint8_t *g = weights(b8, R, C, G); float *x = floats(C, 1), *p = floats(R, 1); __fp16 *o = get(R * 2); run(@"gate_ple", (Args){{gpu(g), gpu(x), 0, 0, gpu(o), gpu(p)}, {C / 32}}, R / 32, 1, C / 256 * 32);
        for (int r = 0; r < R; r++) { double a = 0; for (int c = 0; c < C; c++) a += G[r * C + c] * x[c]; near(o[r], gelu(a) * p[r], 1 + fabs(a)); } report("gate_ple", 1e-3); }
    {   enum { V = 256, L = 2 }; uint8_t *g = weights(b8, V * L, C, G); float *x = floats(C, 1), *w = floats(V, 1), *o = floats(V * L, 1), o0[V * L]; memcpy(o0, o, sizeof o0); run(@"ple_one", (Args){{gpu(g), gpu(w), gpu(o), gpu(x)}, {C / 32, V, bits(0.3f)}}, L, 1, V);
        for (int l = 0; l < L; l++) { float v[V]; for (int r = 0; r < V; r++) { double a = 0; for (int c = 0; c < C; c++) a += G[(l * V + r) * C + c] * x[c]; v[r] = (float)(a * 0.3f); } double n = norm(v, V, 1e-6) * M_SQRT1_2; for (int r = 0; r < V; r++) near(o[l * V + r], o0[l * V + r] + v[r] * n * w[r], 1); } report("ple_one", 1e-4); }
    for (int wide = 1; wide <= 4; wide *= 2) {
        int H = 128 * wide, nh = 3, kv = 1, ring = 4, same = wide == 2, mats = nh + (same ? 1 : 2); uint8_t *g = weights(b8, mats * H, C, G); float *x = floats(C, 2), *nw = floats(C, 1), *qn = floats(H, 1), *kn = floats(H, 1), *turn = floats(H, 1); __fp16 *q = get(nh * H * 2), *K = get(ring * H * 2), *V = get(ring * H * 2);
        run([NSString stringWithFormat:@"project%d_37", wide], (Args){{gpu(g), gpu(x), gpu(nw), gpu(qn), gpu(kn), gpu(turn), gpu(q), gpu(K), gpu(V)}, {C / 32, nh, kv, ring, same}}, nh + 2 * kv, 1, (size_t)wide * 4 * (C / 256) * 32);
        double r = norm(x, C, 1e-6);
        for (int t = 0; t < nh + 2; t++) { int kind = t < nh ? 0 : t - nh + 1, m = kind == 2 && same ? t - 1 : t; float v[512]; double z[512]; for (int i = 0; i < H; i++) { double a = 0; for (int c = 0; c < C; c++) a += G[(m * H + i) * C + c] * x[c] * nw[c]; v[i] = (float)(a * r); }
            double s = wide > 1 || kind < 2 ? norm(v, H, 1e-6) : 1; for (int i = 0; i < H; i++) z[i] = v[i] * s * (kind == 0 ? qn[i] : kind == 1 ? kn[i] : 1);
            if (kind < 2) for (int i = 0; i < H / 2; i++) { double p = z[i], o = z[i + H / 2]; z[i] = p * turn[i] - o * turn[i + H / 2]; z[i + H / 2] = o * turn[i] + p * turn[i + H / 2]; }
            for (int i = 0; i < H; i++) near((kind == 0 ? q + t * H : kind == 1 ? K : V)[i], z[i], 1 + fabs(z[i])); }
        char what[32]; snprintf(what, sizeof what, "project, heads of %d", H); report(what, 2e-3);
    }
    free(G); free(U);
}

// ---- gated delta net
static void delta(void) {
    enum { N = 5, KH = 2, VH = 4, W = (2 * KH + VH) * 128 };
    for (int n = 1; n <= N; n += 4) {
        float *x = floats(N * W, 2), *last = floats(3 * W, 2), *w = floats(W * 4, 1), *o = get(N * W * 4), all[(3 + N) * W]; memcpy(all, last, 3 * W * 4); memcpy(all + 3 * W, x, N * W * 4);
        Args a = {{gpu(x), gpu(last), gpu(w), gpu(o)}, {W, W, 2 * KH, n == 1 ? 1u : 0u}};
        run(@"convolve", a, n, W / 128, 32);
        if (n > 1) { a.u[2] = n; run(@"convolve_keep", a, W / 128, 1, 32); }
        for (int t = 0; t < n; t++) for (int h = 0; h < W / 128; h++) { double v[128], s = 0; for (int i = 0; i < 128; i++) { int c = h * 128 + i; double y = 0; for (int j = 0; j < 4; j++) y += (double)all[(t + j) * W + c] * w[c * 4 + j]; v[i] = silu(y); s += v[i] * v[i]; } for (int i = 0; i < 128; i++) near(o[t * W + h * 128 + i], v[i] * (h < 2 * KH ? 1 / sqrt(s + 1e-6) : 1), 1); }
        for (int i = 0; i < 3 * W; i++) near(last[i], all[n * W + i], 1);
        report(n == 1 ? "convolve (fused keep)" : "convolve", 1e-5);
    }
    {   float *p = floats(N * 64, 8), *q = floats(N * 64, 3), *b = floats(40, 2), *s = floats(40, 1), *g = get(N * 40 * 8); run(@"delta_gates", (Args){{gpu(p), gpu(q), gpu(b), gpu(s), gpu(g)}, {64, 40}}, N, 2, 32);
        for (int t = 0; t < N; t++) for (int h = 0; h < 40; h++) { near(g[(t * 40 + h) * 2] / exp(log1p(exp((double)p[t * 64 + h] + b[h])) * s[h]), 1, 1); near(g[(t * 40 + h) * 2 + 1], 1 / (1 + exp(-q[t * 64 + h])), 1); } report("delta_gates", 1e-4); }
    {   float *x = floats(N * W, 1), *S = floats(VH * 128 * 128, 1), *g = get(N * VH * 8), x0[N * W]; for (int i = 0; i < N * VH; i++) g[2 * i] = (float)(0.9 + 0.1 * rnd()), g[2 * i + 1] = (float)(0.02 + 0.01 * rnd()); double *T = malloc(sizeof(double) * VH * 128 * 128); for (int i = 0; i < VH * 128 * 128; i++) T[i] = S[i]; memcpy(x0, x, sizeof x0);
        run(@"delta", (Args){{gpu(x), gpu(S), gpu(g)}, {W, VH, KH, N}}, VH, 32, 32);
        for (int t = 0; t < N; t++) for (int h = 0; h < VH; h++) { const float *q = x0 + t * W + h % KH * 128, *k = q + KH * 128, *v = x0 + t * W + (2 * KH + h) * 128; for (int r = 0; r < 128; r++) { double *s = T + (h * 128 + r) * 128, d = 0, y = 0; for (int i = 0; i < 128; i++) s[i] *= g[(t * VH + h) * 2], d += s[i] * k[i]; for (int i = 0; i < 128; i++) s[i] += (v[r] - d) * g[(t * VH + h) * 2 + 1] * k[i], y += s[i] * q[i]; near(x[t * W + (2 * KH + h) * 128 + r], y / sqrt(128), 1); } }
        for (int i = 0; i < VH * 128 * 128; i++) near(S[i], T[i], 1); free(T); report("delta", 1e-5); }
    {   float *v = floats(N * W, 2), *w = floats(128, 1), *z = floats(N * W, 3); __fp16 *h = get(N * W * 2); run(@"delta_out", (Args){{gpu(v), gpu(w), gpu(z), gpu(h)}, {W}}, N, VH, 32);
        for (int t = 0; t < N; t++) for (int d = 0; d < VH; d++) { double r = norm(v + t * W + d * 128, 128, 1e-6); for (int i = 0; i < 128; i++) near(h[t * W + d * 128 + i], v[t * W + d * 128 + i] * r * w[i] * silu(z[t * W + d * 128 + i]), 3); } report("delta_out", 1e-3); }
}

// ---- output screens
static void screens(void) {
    enum { C = 256, ROWS = 128, N = 5 };
    for (int b = 2; b <= 4; b += 2) {
        size_t bytes = b == 2 ? ROWS / 16 * (64 + C * 4) : ROWS / 8 * C / 32 * 144; uint8_t *w = get(bytes); arc4random_buf(w, bytes); float *x = floats(N * C, 1), *nw = floats(C, 1), *o = get(ROWS * 4), *o5 = get(N * 160 * 4);
        if (b == 2) for (int g = 0; g < ROWS / 16; g++) for (int r = 0; r < 16; r++) ((float *)(w + g * (64 + C * 4)))[r] = (float)rnd(); else for (size_t g = 0; g < bytes; g += 144) for (int r = 0; r < 8; r++) ((__fp16 *)(w + g))[r] = (__fp16)(rnd() * 0.1);
        run([NSString stringWithFormat:@"screen_%d", b], (Args){{gpu(w), gpu(x), gpu(o), gpu(nw)}, {C}}, ROWS / 32, 1, 32); run([NSString stringWithFormat:@"screens_%d", b], (Args){{gpu(w), gpu(x), gpu(o5), gpu(nw)}, {C, N, 160}}, ROWS / 32, 1, 32);
        for (int t = 0; t < N; t++) for (int r = 0; r < ROWS; r++) { double s = 0, z = 0; for (int c = 0; c < C; c++) { double v;
                if (b == 2) { const uint8_t *g = w + r / 16 * (64 + C * 4); v = ((g[64 + c / 4 * 16 + r % 4 * 4 + c % 4] >> r % 16 / 4 * 2 & 3) - 1.5) * ((const float *)g)[r % 16]; }
                else { const uint8_t *g = w + (r / 8 * (C / 32) + c / 32) * 144; int q = g[16 + c % 32 / 4 * 16 + r % 4 * 4 + c % 4] >> r % 8 / 4 * 4 & 15; v = (q > 7 ? q - 16 : q) * (double)((const __fp16 *)g)[r % 8]; }
                v *= (double)x[t * C + c] * nw[c]; s += v; z += v * v; } if (!t) near(o[r], s, sqrt(z)); near(o5[t * 160 + r], s, sqrt(z)); }
        report(b == 2 ? "screen, 2 bits" : "screen, 4 bits", 1e-4);
    }
}

int main(int argc, char **argv) { @autoreleasepool {
    dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue]; memory = [dev newBufferWithLength:64 << 20 options:MTLResourceStorageModeShared]; NSError *err = nil;
    lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"build/gpu.metallib"] error:&err]; if (!lib) { NSLog(@"%@", err); return 1; }
    if (argc > 1) {
        MTLBinaryArchiveDescriptor *d = [MTLBinaryArchiveDescriptor new];
        d.url = [NSURL fileURLWithPath:@(argv[1])];
        archive = [dev newBinaryArchiveWithDescriptor:d error:&err];
        if (!archive) { NSLog(@"%@", err); return 1; }
    }
    products(); attention(); layers(); experts(); merged(); delta(); screens();
    puts(failed ? "FAIL" : "PASS"); return failed != 0;
} }
