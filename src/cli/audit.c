// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// bare audit: is this program right on this computer, is this file whole.
// The program: the ten tile formats, on the CPU and on the GPU, against the same products in double precision.
// A file: its directory, then every weight, decoded. A .bare file has no checksum: a weight that was changed into another
// plausible weight does not show here, except with --run when there are many.
#include "cli.h"
#include "arch.h"
#include "gfile.h"
#include "gguf.h"
#include "kernels.h"
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <objc/message.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

enum { OK, WARN, FAIL };
static int failures, warnings;

__attribute__((format(printf, 3, 4))) static void say(int state, const char *what, const char *fmt, ...) {
    va_list a;
    const char *col = state == OK ? bare_ansi_green(stdout) : state == WARN ? bare_ansi_orange(stdout) : bare_ansi_red(stdout);
    const char *rst = bare_ansi_reset(stdout);
    const char *tag = state == OK ? "ok" : state == WARN ? "warn" : "FAIL";
    printf("  %s%-5s%s %-10s ", col, tag, rst, what);
    va_start(a, fmt);
    vprintf(fmt, a);
    va_end(a);
    putchar('\n');
    fflush(stdout);
    failures += state == FAIL;
    warnings += state == WARN;
}

// ---------------------------------------------------------------- the program

enum { ROWS = 61, COLS = 512, NB = COLS / 32, TOKENS = 32, TILES = 2 };     // 61 rows: the last tile is not full

typedef void dot_kernel(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows);
typedef void wide_kernel(const uint8_t *w, const int8_t *hi, const float *scales, size_t nb, float *out, const int8_t *lo, size_t rows);
typedef void mm_kernel(const uint8_t *w, const uint8_t *pack, size_t nb, float *out, size_t stride, size_t rows);
static const struct { int64_t type; dot_kernel *dot; wide_kernel *wide; mm_kernel *mm; int affine; } tiles[] = {
    {TYPE_B2, k_b2_dot_32x1, NULL, k_b2_mm_32x8, 1},    {TYPE_B3, k_b3_dot_32x1, NULL, k_b3_mm_32x8, 0},
    {TYPE_B4, k_b4_dot_32x1, NULL, k_b4_mm_32x8, 0},    {TYPE_B4A, k_b4a_dot_32x1, NULL, k_b4a_mm_32x8, 1},
    {TYPE_B4I, k_b4i_dot_32x1, NULL, k_b4i_mm_32x8, 0}, {TYPE_B4M, k_b4m_dot_32x1, NULL, k_b4m_mm_32x8, 0},
    {TYPE_B5, k_b5_dot_32x1, NULL, k_b5_mm_32x8, 1},    {TYPE_B6, k_b6_dot_32x1, NULL, k_b6_mm_32x8, 0},
    {TYPE_B8, NULL, k_b8_dot_32x1, k_b8_mm_32x8, 0},    {TYPE_B16, NULL, k_b16_dot_32x1, k_b16_mm_32x8, 0},
    {TYPE_BP4, k_bp4_dot_32x1, NULL, k_bp4_mm_32x8, 0}, {TYPE_VQ2, k_vq2_dot_32x1, NULL, k_vq2_mm_32x8, 0},
    {TYPE_VQ3, k_vq3_dot_32x1, NULL, k_vq3_mm_32x8, 0},
    {TYPE_B4S, k_b4s_dot_32x1, NULL, k_b4s_mm_32x8, 0}, {TYPE_B4AS, k_b4as_dot_32x1, NULL, k_b4as_mm_32x8, 1},
    {TYPE_VQ2S, k_vq2s_dot_32x1, NULL, k_vq2s_mm_32x8, 0}, {TYPE_VQ3S, k_vq3s_dot_32x1, NULL, k_vq3s_mm_32x8, 0},
    {TYPE_B12, NULL, k_b12_dot_32x1, k_b12_mm_32x8, 0}};
enum { N_TILES = sizeof tiles / sizeof *tiles };

static uint64_t audit_seed = 0x517cc1b727220a95ULL;
static double chance(void) {
    uint64_t z = (audit_seed += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (double)(int64_t)(z >> 32) * 0x1p-31;                            // -1 to 1
}

static void random_tiles(int k, uint8_t *w, float *full) {
    int64_t nblk = is_bare_v3_tile(tiles[k].type) ? (COLS / 128) : NB;
    int64_t row = bare_type_row_bytes(tiles[k].type, COLS), block = row * 32 / nblk;
    k_aes_fill(w, (size_t)(row * 32 * TILES), audit_seed += 0x10001ULL);    // FEAT_AES hardware CTR (57.6 GB/s)
    if (tiles[k].type == TYPE_BP4) {
        for (int t = 0; t < TILES; t++) {
            uint8_t *tp = w + t * row * 32;
            for (int64_t b = 0; b < NB; b++) for (int r = 0; r < 32; r++) {
                __fp16 v = (__fp16)(0.01 * chance()); memcpy(tp + b * 320 + r * 2, &v, 2);
            }
            bare_untile(TYPE_BP4, tp, COLS, 32, full + t * 32 * COLS);
        }
        return;
    }
    for (int64_t b = 0; b < nblk * TILES; b++) {
        __fp16 *h = (__fp16 *)(w + b * block);
        if (tiles[k].type == TYPE_B16) for (int i = 0; i < 1024; i++) h[i] = (__fp16)chance();
        else for (int r = 0; r < 32; r++) { h[r] = (__fp16)(0.01 * chance()); if (tiles[k].affine) h[32 + r] = (__fp16)(0.1 * chance()); }
        if (tiles[k].type == TYPE_B8) for (int i = 64; i < 1088; i++) if (w[b * block + i] == 0x80) w[b * block + i] = 0x7f;     // -128 is no code
    }
    for (int t = 0; t < TILES; t++) bare_untile(tiles[k].type, w + t * row * 32, COLS, 32, full + t * 32 * COLS);
}

// Largest error of out = full * x, relative to the size of what was summed
static double error(const float *full, const float *x, const float *out, int64_t stride, int n, int rows) {
    double worst = 0;
    for (int t = 0; t < n; t++) for (int r = 0; r < rows; r++) {
        double sum = 0, size = 0;
        for (int c = 0; c < COLS; c++) { double v = (double)full[r * COLS + c] * x[t * COLS + c]; sum += v; size += v * v; }
        double e = fabs(out[t * stride + r] - sum) / (sqrt(size) + 1e-12);
        if (!(e <= worst)) worst = e == e ? e : INFINITY;
    }
    return worst;
}

static void verdict(const char *what, const double *worst, const char *extra) {
    char good[256] = "", wrong[256] = "";
    double most = 0;
    for (int k = 0; k < N_TILES; k++) {
        const char *name = cli_type(tiles[k].type);
        if (worst[k] < 3e-3) { snprintf(good + strlen(good), sizeof good - strlen(good), " %s", name); most = fmax(most, worst[k]); }
        else snprintf(wrong + strlen(wrong), sizeof wrong - strlen(wrong), " %s (error %.1e)", name, worst[k]);
    }
    if (*wrong) say(FAIL, what, "%swrong products in%s", extra, wrong);
    else say(OK, what, "%sproducts exact to %.0e in%s", extra, most, good);
    if (opt.verbose >= 2) {
        char detail[512] = "";
        for (int k = 0; k < N_TILES; k++)
            snprintf(detail + strlen(detail), sizeof detail - strlen(detail), "%s%s=%.1e", k ? " " : "", cli_type(tiles[k].type), worst[k]);
        bare_log(2, "%s tile max errors: %s", what, detail);
    }
}

static void check_cpu(void) {
    static float x[8 * COLS], coarse[8 * COLS], back[8 * COLS], full[TILES * 32 * COLS], out[8 * TILES * 32];
    static int8_t hi[COLS], lo[COLS];
    static float scales[NB];
    static uint8_t pack[NB * PACK_BLOCK] __attribute__((aligned(16))), rotated[8][NB * ROTATED_BLOCK] __attribute__((aligned(16))), w[TILES * NB * B16_BLOCK] __attribute__((aligned(64)));
    double worst[N_TILES];
    for (int i = 0; i < 8 * COLS; i++) x[i] = (float)chance();
    for (int t = 0; t < 8; t++) {
        k_quant_pack(x + t * COLS, NB, pack + t / 2 * 64 + t % 2 * 8, (float *)(void *)(pack + 256 + t / 2 * 16 + t % 2 * 4));
        k_quant_wide(x + t * COLS, NB, hi, scales, lo);
        for (int i = 0; i < COLS; i++) coarse[t * COLS + i] = (float)hi[i] * scales[i / 32];      // the 8 bits that most formats see
        const int8_t *code = (const int8_t *)rotated[t];
        float *size = (float *)(void *)(rotated[t] + COLS);
        k_quant_rotated(x + t * COLS, NB, (int8_t *)rotated[t], size);
        for (int i = 0; i < COLS; i++) back[t * COLS + i] = (float)code[i] * size[i / 32];
        k_wht32(back + t * COLS, COLS);     // its own inverse
    }
    k_quant_wide(x, NB, hi, scales, lo);
    for (int k = 0; k < N_TILES; k++) {
        random_tiles(k, w, full);
        int turned = tiles[k].type == TYPE_VQ2S || tiles[k].type == TYPE_VQ3S;
        const float *seen = tiles[k].wide ? x : turned ? back : coarse;
        int64_t bytes = bare_type_row_bytes(tiles[k].type, COLS) * 32;
        for (int t = 0; t < TILES; t++) {
            size_t rows = t ? ROWS - 32 : 32;
            if (tiles[k].wide) tiles[k].wide(w + t * bytes, hi, scales, NB, out + t * 32, lo, rows);
            else if (turned) tiles[k].dot(w + t * bytes, (const int8_t *)rotated[0], (const float *)(const void *)(rotated[0] + COLS), NB, out + t * 32, rows);
            else tiles[k].dot(w + t * bytes, hi, scales, NB, out + t * 32, rows);
        }
        worst[k] = error(full, seen, out, 0, 1, ROWS);
        for (int t = 0; t < TILES; t++) tiles[k].mm(w + t * bytes, turned ? rotated[0] : pack, NB, out + t * 32, TILES * 32 * 4, t ? ROWS - 32 : 32);
        worst[k] = fmax(worst[k], error(full, seen, out, TILES * 32, 8, ROWS));
    }
    verdict("CPU", worst, "");
}

static void check_amx(void) {
    const char *unit = amx_fp_available() ? "AMX" : "SME";      // bare_amx_sgemm takes the one that is there
    if (!amx_fp_available() && !sme_available()) { say(WARN, "AMX", "no matrix unit this program knows (AMX of M2 and M3, SME of M4 and M5): long prompts on --cpu are slower"); return; }
    enum { M = 37, N = 97, K = 260 };
    static float a[M * K], b[N * K], c[M * N];
    for (int i = 0; i < M * K; i++) a[i] = (float)chance();
    for (int i = 0; i < N * K; i++) b[i] = (float)chance();
    bare_amx_sgemm(M, N, K, a, K, b, K, c, N);
    double worst = 0;
    for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
        double sum = 0;
        for (int k = 0; k < K; k++) sum += (double)a[m * K + k] * b[n * K + k];
        double e = fabs(c[m * N + n] - sum);
        if (!(e <= worst)) worst = e == e ? e : INFINITY;
    }
    say(worst < 1e-3 ? OK : FAIL, unit, "matrix product, largest error %.0e", worst);
}

// Metal without Objective-C. GET: a message without arguments, SEND(types): with them.
extern id MTLCreateSystemDefaultDevice(void);
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *pool);
extern const uint8_t bare_metallib[], bare_metallib_end[];
typedef struct { size_t x, y, z; } size3;
#define GET(type, to, name) ((type (*)(id, SEL))objc_msgSend)(to, sel_registerName(name))
#define SEND(type, ...) ((type (*)(id, SEL, __VA_ARGS__))objc_msgSend)

static double gpu_product(id device, id library, id queue, id memory, const char *family, int64_t type, size3 groups, size_t threads,
                          const float *full, const float *x, const float *out, int n) {
    struct { uint64_t p[10]; uint32_t u[8]; } args = {.u = {NB, COLS, TILES * 32, ROWS, 1, 1}};      // Args of formats.h
    uint64_t base = GET(uint64_t, memory, "gpuAddress");
    args.p[0] = base; args.p[1] = base + TILES * NB * B16_BLOCK; args.p[2] = args.p[1] + TOKENS * COLS * 2;
    char name[32];
    snprintf(name, sizeof name, "%s_%lld", family, type);
    id string = SEND(id, const char *)((id)objc_getClass("NSString"), sel_registerName("stringWithUTF8String:"), name), error_of = NULL;
    id function = SEND(id, id)(library, sel_registerName("newFunctionWithName:"), string);
    id pipeline = function ? SEND(id, id, id *)(device, sel_registerName("newComputePipelineStateWithFunction:error:"), function, &error_of) : NULL;
    if (!pipeline) return INFINITY;
    id commands_of = GET(id, queue, "commandBuffer"), encoder = GET(id, commands_of, "computeCommandEncoder");
    SEND(void, id, size_t)(encoder, sel_registerName("useResource:usage:"), memory, 3);
    SEND(void, id)(encoder, sel_registerName("setComputePipelineState:"), pipeline);
    SEND(void, const void *, size_t, size_t)(encoder, sel_registerName("setBytes:length:atIndex:"), &args, sizeof args, 0);
    SEND(void, size_t, size_t)(encoder, sel_registerName("setThreadgroupMemoryLength:atIndex:"), 8192, 0);
    SEND(void, size3, size3)(encoder, sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:"), groups, (size3){threads, 1, 1});
    GET(void, encoder, "endEncoding");
    GET(void, commands_of, "commit");
    GET(void, commands_of, "waitUntilCompleted");
    int done = GET(size_t, commands_of, "status") == 4;
    GET(void, pipeline, "release"); GET(void, function, "release");
    return done ? error(full, x, out, TILES * 32, n, ROWS) : INFINITY;
}

static void check_gpu(void) {
    void *pool = objc_autoreleasePoolPush();
    id device = MTLCreateSystemDefaultDevice(), why = NULL;
    if (!device) { say(WARN, "GPU", "Metal is not available: everything runs on the CPU"); return; }
    dispatch_data_t data = dispatch_data_create(bare_metallib, (size_t)(bare_metallib_end - bare_metallib), NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id library = SEND(id, id, id *)(device, sel_registerName("newLibraryWithData:error:"), (id)data, &why);
    if (!library) { say(FAIL, "GPU", "Metal refuses the kernels of this program: %s", why ? GET(const char *, GET(id, why, "localizedDescription"), "UTF8String") : "?"); return; }
    id queue = GET(id, device, "newCommandQueue");
    size_t weights = TILES * NB * B16_BLOCK, halves = TOKENS * COLS * 2;
    id memory = SEND(id, size_t, size_t)(device, sel_registerName("newBufferWithLength:options:"), weights + halves + TOKENS * TILES * 32 * 4, 0);
    if (!queue || !memory) { say(FAIL, "GPU", "no memory for a test"); return; }
    uint8_t *w = GET(void *, memory, "contents");
    __fp16 *h = (__fp16 *)(void *)(w + weights);
    float *out = (float *)(void *)(w + weights + halves);
    static float x[TOKENS * COLS], full[TILES * 32 * COLS];
    for (int i = 0; i < TOKENS * COLS; i++) x[i] = h[i] = (__fp16)chance();
    double worst[N_TILES];
    for (int k = 0; k < N_TILES; k++) {
        random_tiles(k, w, full);
        worst[k] = gpu_product(device, library, queue, memory, "mv", tiles[k].type, (size3){TILES, 1, 1}, 128, full, x, out, 1);
        worst[k] = fmax(worst[k], gpu_product(device, library, queue, memory, "mm", tiles[k].type, (size3){1, 1, 1}, 64, full, x, out, TOKENS));
    }
    char name[96];
    snprintf(name, sizeof name, "%s, ", GET(const char *, GET(id, device, "name"), "UTF8String"));
    verdict("GPU", worst, name);
    objc_autoreleasePoolPop(pool);
}

static int has_feat(const char *name) {
    int32_t v = 0; size_t sz = sizeof v;
    return sysctlbyname(name, &v, &sz, NULL, 0) == 0 && v != 0;
}

static void check_simd(void) {
    int fp16 = has_feat("hw.optional.arm.FEAT_FP16"), fhm = has_feat("hw.optional.arm.FEAT_FHM");
    int dp = has_feat("hw.optional.arm.FEAT_DotProd"), fcma = has_feat("hw.optional.arm.FEAT_FCMA");
    int aes = has_feat("hw.optional.arm.FEAT_AES"), pmull = has_feat("hw.optional.arm.FEAT_PMULL");
    int sha256 = has_feat("hw.optional.arm.FEAT_SHA256"), sha3 = has_feat("hw.optional.arm.FEAT_SHA3"), sha512 = has_feat("hw.optional.arm.FEAT_SHA512");

    // Verify FCMA (RoPE complex mul), UDOT (unsigned byte dot), AES, PMULL+SHA3, SHA-256, SHA-512 against exact vectors
    float rx[16], ref[16], cs[16];
    for (int i = 0; i < 8; i++) { cs[i] = cosf(0.3f * (float)i); cs[8 + i] = sinf(0.3f * (float)i); }
    for (int i = 0; i < 16; i++) rx[i] = ref[i] = 0.25f * (float)(i - 7);
    k_rope_interleaved(rx, cs, 16);
    float fcma_err = 0;
    for (int i = 0; i < 8; i++) {
        float r0 = ref[2*i]*cs[i] - ref[2*i+1]*cs[8+i], r1 = ref[2*i+1]*cs[i] + ref[2*i]*cs[8+i];
        fcma_err = fmaxf(fcma_err, fmaxf(fabsf(rx[2*i]-r0), fabsf(rx[2*i+1]-r1)));
    }
    uint8x16_t u1 = vdupq_n_u8(13), u2 = vdupq_n_u8(17);
    uint32_t udot_sum = vaddvq_u32(vdotq_u32(vdupq_n_u32(0), u1, u2));
    int udot_ok = (udot_sum == 16u * 13u * 17u);

    uint8_t d256[32], d512[64];
    char h256[65], h512[129];
    k_sha256_hw((const uint8_t *)"abc", 3, d256);
    k_sha512_hw((const uint8_t *)"abc", 3, d512);
    for (int i = 0; i < 32; i++) snprintf(h256 + i*2, 3, "%02x", d256[i]);
    for (int i = 0; i < 64; i++) snprintf(h512 + i*2, 3, "%02x", d512[i]);
    int sha256_ok = strcmp(h256, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0;
    int sha512_ok = strcmp(h512, "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
                                 "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f") == 0;
    uint8_t abuf[64]; k_aes_fill(abuf, sizeof abuf, 42);
    uint64_t pm[2]; k_pmull_hash(abuf, sizeof abuf, pm);
    int crypto_ok = sha256_ok && sha512_ok && (pm[0] | pm[1]) != 0;

    int ok = fcma_err < 1e-6f && udot_ok && crypto_ok;
    say(ok ? OK : FAIL, "SIMD", "NEON128 %s%s%s%s%s(FCMA %.0e, UDOT %s, SHA256/512/AES/PMULL/SHA3 %s)",
        (fp16 && fhm) ? "FP16+FHM " : "", dp ? "DotProd " : "", fcma ? "FCMA " : "",
        (aes && pmull) ? "AES+PMULL " : "", (sha256 && sha3 && sha512) ? "SHA2/3/512 " : "",
        (double)fcma_err, udot_ok ? "ok" : "FAIL", crypto_ok ? "ok" : "FAIL");
}

static void check_app(void) {
    double t0 = cli_now();
    char chip[64] = "?", os[32] = "?";
    int cpu = cli_cpu_ok();
    int64_t ram = 0;
    size_t size = sizeof chip;
    sysctlbyname("machdep.cpu.brand_string", chip, &size, NULL, 0);
    size = sizeof os; sysctlbyname("kern.osproductversion", os, &size, NULL, 0);
    size = sizeof ram; sysctlbyname("hw.memsize", &ram, &size, NULL, 0);
    printf("bare %s %s(.bare format %d)%s\n", BARE_RELEASE, bare_ansi_dim(stdout), BARE_VERSION, bare_ansi_reset(stdout));
    say(cpu ? OK : FAIL, "computer", "%s, %lld + %lld cores, %lld GB, macOS %s%s", chip, cli_cores(0), cli_cores(1), ram >> 30, os,
        cpu ? "" : ": " CPU_NOT_OK);
    if (cpu) check_simd();
    if (cpu) check_cpu();                      // else: illegal instructions
    check_amx();
    check_gpu();
    bare_log(1, "system audit finished in %.2f s", cli_now() - t0);
}

// ---------------------------------------------------------------- a file

typedef struct { const gtensor *t; int64_t bytes, bad, zero; uint32_t top; } tensor_state;      // bad: not numbers, zero: rows, top: |largest|
typedef struct { tensor_state *of; int64_t row, rows; } piece;
typedef struct { const gfile *f; piece *p; } scan;

static void scan_piece(void *arg, size_t i) {
    const scan *s = arg;
    piece p = s->p[i];
    const gtensor *t = p.of->t;
    int64_t cols = (int64_t)t->dims[0], row = bare_type_row_bytes(t->type, cols), bad = 0, zero = 0;
    const uint8_t *w = s->f->data + t->off + p.row * row;
    float *x = malloc((size_t)cols * 128);
    if (!x) bare_fail("out of memory", 0, 0);
    uint32_t top = 0;
    for (int64_t r = 0; r < p.rows; r += 32) {
        int64_t n = p.rows - r < 32 ? p.rows - r : 32;
        if (is_bare_tile(t->type)) bare_untile(t->type, w + r * row, cols, n, x);
        else for (int64_t k = 0; k < n; k++) bare_dequant_row(t->type, w + (r + k) * row, cols, x + k * cols);
        for (int64_t k = 0; k < n; k++) {
            const uint32_t *b = (const uint32_t *)(const void *)(x + k * cols);
            uint32_t m = 0;
            for (int64_t c = 0; c < cols; c++) { uint32_t v = b[c] & 0x7fffffffu; m = v > m ? v : m; }
            if (m >= 0x7f800000u) for (int64_t c = 0; c < cols; c++) bad += (b[c] & 0x7f800000u) == 0x7f800000u;
            else if (m > top) top = m;
            zero += m == 0;
        }
    }
    free(x);
    __atomic_fetch_add(&p.of->bad, bad, __ATOMIC_RELAXED);
    __atomic_fetch_add(&p.of->zero, zero, __ATOMIC_RELAXED);
    __atomic_fetch_max(&p.of->top, top, __ATOMIC_RELAXED);
}

static int by_offset(const void *a, const void *b) {
    uint64_t x = ((const tensor_state *)a)->t->off, y = ((const tensor_state *)b)->t->off;
    return (x > y) - (x < y);
}
static int by_bytes(const void *a, const void *b) { int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x < y) - (x > y); }

typedef struct { const uint8_t *base; size_t bytes; uint8_t digest[32]; double sec; } sha_job;
static void run_sha256(void *arg) {
    sha_job *j = arg;
    double ts0 = cli_now();
    k_sha256_hw(j->base, j->bytes, j->digest);
    j->sec = cli_now() - ts0;
}

static void check_file(const char *path) {
    gfile f;
    gfile_open(&f, path);
    int bare = f.magic == BARE_MAGIC;
    int64_t n = (int64_t)f.n_tensors, layers = f.n_layer - f.n_extra, end = 0, wrong = 0;
    printf("%s\n        %s %u, %s, %lld layers, %lld tokens, %.0f MB\n", path, bare ? ".bare" : "GGUF", f.version, f.arch[0] ? f.arch : "no architecture",
           layers, f.n_tokens, (double)(f.end - f.base) * 1e-6);

    // The directory
    tensor_state *s = calloc((size_t)n + 1, sizeof *s);
    int64_t (*sums)[4] = calloc(64, sizeof *sums);                              // bytes, tensors, weights, type
    if (!s || !sums) bare_fail("out of memory", 0, 0);
    for (int64_t i = 0; i < n; i++) {
        const gtensor *t = s[i].t = &f.tensors[i];
        int64_t *sum = sums[t->type < 63 ? t->type : 63];
        s[i].bytes = gfile_bytes(&f, t);
        const char *problem = s[i].bytes == -1 ? "has an unknown type or shape" : s[i].bytes < 0 ? "lies outside the file: it is truncated" :
                              (bare ? (uint64_t)(f.data - f.base) + t->off : t->off) % (uint64_t)(bare ? 64 : f.align) ? "is not aligned" : NULL;
        if (problem && wrong++ < 5) say(FAIL, "directory", "%.*s %s", (int)t->len, t->name, problem);
        if (s[i].bytes < 0) { s[i].bytes = 0; continue; }
        sum[0] += s[i].bytes; sum[1]++; sum[2] += (int64_t)(t->dims[0] * t->dims[1] * t->dims[2] * t->dims[3]); sum[3] = t->type;
    }
    qsort(s, (size_t)n, sizeof *s, by_offset);
    for (int64_t i = 0; i < n; i++) {
        if (!s[i].bytes) continue;
        if ((int64_t)s[i].t->off < end && wrong++ < 5) say(FAIL, "directory", "%.*s lies over the tensor before it", (int)s[i].t->len, s[i].t->name);
        if ((int64_t)s[i].t->off + s[i].bytes > end) end = (int64_t)s[i].t->off + s[i].bytes;
    }
    qsort(sums, 64, sizeof *sums, by_bytes);
    for (int i = 0; i < 64 && sums[i][0]; i++)
        printf("        %-6s %5lld tensors %8.0f MB  %5.2f bits per weight\n", cli_type(sums[i][3]), sums[i][1], (double)sums[i][0] * 1e-6, 8.0 * (double)sums[i][0] / (double)sums[i][2]);
    if (wrong > 5) say(FAIL, "directory", "and %lld more problems like these", wrong - 5);
    if (!n) say(FAIL, "directory", "no tensors");
    else if (!wrong) say(OK, "directory", "%lld tensors, all inside the file, aligned and apart", n);

    // What every model has
    int64_t missing = 0;
    for (int64_t l = 0; l < layers; l++) {
        char prefix[32];
        size_t len = (size_t)snprintf(prefix, sizeof prefix, "blk.%lld.", l);
        int64_t i = 0;
        while (i < n && !(f.tensors[i].len > len && !memcmp(f.tensors[i].name, prefix, len))) i++;
        if (i == n && missing++ < 5) say(FAIL, "model", "layer %lld has no tensors", l);
    }
    const gtensor *words = find_tensor(&f, "token_embd.weight");
    if (!f.arch[0] || layers < 1) missing++, say(FAIL, "model", "no architecture or no layers in the metadata");
    if (!words) missing++, say(FAIL, "model", "token_embd.weight is missing");
    else if (f.n_tokens && words->dims[1] != (uint64_t)f.n_tokens) missing++, say(FAIL, "model", "%llu embeddings for %lld tokens", words->dims[1], f.n_tokens);
    if (!find_tensor(&f, "output_norm.weight") && !arch_find(f.arch, 0) && !arch_find(f.arch, 1)) missing++, say(FAIL, "model", "output_norm.weight is missing");
    if (!missing) say(OK, "model", "every layer, embeddings and vocabulary are there");

    // Every weight
    int64_t n_pieces = 0, weights = 0, bad = 0, flat = 0;
    piece *p = NULL;
    for (int count = 1; count >= 0; count--) {                                  // first count them, then fill the list
        n_pieces = 0;
        for (int64_t i = 0; i < n; i++) {
            const gtensor *t = s[i].t;
            if (!s[i].bytes) continue;
            int64_t rows = (int64_t)(t->dims[1] * t->dims[2] * t->dims[3]), step = ((1 << 20) / (int64_t)t->dims[0] + 32) & ~31ll;
            for (int64_t r = 0; r < rows; r += step, n_pieces++) if (!count) p[n_pieces] = (piece){&s[i], r, rows - r < step ? rows - r : step};
            if (count) weights += (int64_t)t->dims[0] * rows;
        }
        if (count && !(p = malloc((size_t)n_pieces * sizeof *p + 1))) bare_fail("out of memory", 0, 0);
    }
    // Hardware FEAT_SHA256 integrity hash runs concurrently with weight scanning!
    sha_job sj = { .base = f.base, .bytes = (size_t)(f.end - f.base), .sec = 0.0 };
    dispatch_group_t sha_grp = dispatch_group_create();
    dispatch_group_async_f(sha_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &sj, run_sha256);

    scan job = {&f, p};
    double t0 = cli_now();
    dispatch_apply_f((size_t)n_pieces, DISPATCH_APPLY_AUTO, &job, scan_piece);
    double t = cli_now() - t0;
    dispatch_group_wait(sha_grp, DISPATCH_TIME_FOREVER);
    char hex[65];
    for (int i = 0; i < 32; i++) snprintf(hex + i * 2, 3, "%02x", sj.digest[i]);
    say(OK, "sha256", "%s (%.2f GB/s HW)", hex, sj.sec > 0.0 ? (double)sj.bytes / sj.sec / 1e9 : 0.0);
    float top = 0;
    const gtensor *largest = NULL;
    for (int64_t i = 0; i < n; i++) {
        const gtensor *g = s[i].t;
        if (s[i].bad && bad++ < 5) say(FAIL, "weights", "%.*s: %lld are not finite numbers", (int)g->len, g->name, s[i].bad);
        if (g->dims[1] < 2) continue;                                           // vectors have other sizes
        if (s[i].zero && !memcmp(g->name, "blk.", g->len < 4 ? g->len : 4) && flat++ < 5)
            say(WARN, "weights", "%.*s: %lld of its %llu rows are zero", (int)g->len, g->name, s[i].zero, g->dims[1] * g->dims[2] * g->dims[3]);
        float v; memcpy(&v, &s[i].top, 4);
        if (v > top) top = v, largest = g;
    }
    if (bad > 5) say(FAIL, "weights", "and so in %lld more tensors", bad - 5);
    if (flat > 5) say(WARN, "weights", "and so in %lld more tensors", flat - 5);
    if (!bad && largest) say(OK, "weights", "%.0f million read in %.1f s, all finite, largest %.3g in %.*s", (double)weights * 1e-6, t, (double)top, (int)largest->len, largest->name);
    bare_log(3, "scanned %lld pieces across %lld tensors (%lld weights, %zu bytes hashed) in %.2f s", n_pieces, n, weights, sj.bytes, t);
    free(p); free(s); free(sums);
    gfile_close(&f);
}

// -log of the probability that these logits give to a token
static double surprise(const float *l, int64_t n, int32_t token) {
    double top = l[0], sum = 0;
    for (int64_t i = 1; i < n; i++) if (l[i] > top) top = l[i];
    for (int64_t i = 0; i < n; i++) sum += exp(l[i] - top);
    return log(sum) + top - l[token];
}

static void check_run(const char *path) {
    static const char text[] = "The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is Madrid. "
                               "One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve.";
    static engine e; static tokenizer t;
    int32_t token[sizeof text + 1];
    double t0 = cli_now(), loss[2] = {0, 0};
    cli_load_start(1, 0);
    model_load(&e, &t, path, 256, cli_cores(0), 0);
    cli_load_stage(0.45);
    tokenizer_init(&t);
    cli_load_stage(0.70);
    model_cpu_init(&e);
    cli_load_stage(0.90);
    model_screen_wait(&e);
    cli_load_stop();
    const model *m = e.arch;
    int64_t n = 0, differ = 0;
    if (m->add_bos && t.bos > 0) token[n++] = t.bos;
    n += tokenize(&t, text, sizeof text - 1, token + n);
    if (n > 250) { say(FAIL, "run", "the tokenizer makes %lld tokens of %zu letters", n, sizeof text - 1); return; }
    int32_t best[256];
    for (int side = 0; side < 2; side++) {
        const char *what = side ? "run GPU" : "run CPU";
        if (side && !model_gpu_init(&e)) { say(WARN, what, "Metal is not available"); return; }
        for (int64_t i = 0; i + 1 < n; i++) {
            if (!side) model_forward(&e, token + i, 1, i, WANT_ALL);
            else if (!model_forward_gpu(&e, token + i, 1, i, WANT_ALL)) { say(FAIL, what, "the GPU reported an error"); return; }
            int32_t top = 0;
            for (int32_t k = 1; k < e.n_vocab; k++) if (e.logits[k] > e.logits[top]) top = k;
            if (side) differ += top != best[i]; else best[i] = top;
            loss[side] += surprise(e.logits, e.n_vocab, token[i + 1]) / (double)(n - 1);
        }
        double p = exp(loss[side]);
        if (!(p < 30)) say(FAIL, what, "perplexity %.3g on a simple text: this model does not work", p);
        else say(OK, what, "perplexity %.2f on a simple text", p);
    }
    double apart = fabs(loss[1] - loss[0]);
    if (!(apart < 0.05) || differ > 2) say(FAIL, "run", "CPU and GPU disagree: %lld of %lld tokens, %.2g nats", differ, n - 1, apart);
    else say(OK, "run", "CPU and GPU agree on %lld of %lld tokens (%.1f s)", n - 1 - differ, n - 1, cli_now() - t0);
}

int cmd_audit(int n, char **arg) {
    if (!n && opt.run) cli_wrong(cli_command("audit"), "--run needs a FILE");
    if (!n || opt.app) check_app();
    if (n) check_file(arg[0]);
    if (n && opt.run && !failures) check_run(arg[0]);
    fflush(stdout);
    if (failures) bare_msg(stdout, BARE_ERR, "%d problem%s found", failures, failures > 1 ? "s" : "");
    else if (warnings) bare_msg(stdout, BARE_WARN, "healthy (%d warning%s)", warnings, warnings > 1 ? "s" : "");
    else bare_msg(stdout, BARE_OK, "healthy");
    return failures != 0;
}
