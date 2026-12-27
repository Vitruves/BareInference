// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// What the output screen loses, measured once when the model is loaded. The screen scores every token with weights of 2
// or 4 bits. A few columns of the output matrix hold values far outside that range, on rows such as <think> or
// <|im_end|>, and the state is large in just these columns: there the loss is put back exactly. The loss of the other
// columns gives the standard error of a score for any state, hence the threshold under which a token cannot matter.
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include "model.h"
#include "gguf.h"

enum { BLOCK = 64, SAMPLE = 16 };              // rows handled together; one block in SAMPLE measures the loss

static const float w2_val[4] = { -1.5f, -0.5f, 0.5f, 1.5f };

typedef struct {
    const engine *e;
    screen_fix *f;
    int64_t cols, src_rb, group, group_bytes, blocks;
    int bits;
    double *loss;
    int64_t done;
    // Precomputed unique dequant blocks for the SCREEN_COLS fixup columns (eliminates redundant dequant & heap allocs)
    int64_t part, n_u;
    int64_t u_off[SCREEN_COLS];                // byte offset within a row for each unique block
    int16_t u_cols[SCREEN_COLS][SCREEN_COLS];  // k indices belonging to unique block u
    int16_t u_in[SCREEN_COLS][SCREEN_COLS];    // offset within the block (0..part-1)
    int8_t  u_cnt[SCREEN_COLS];                // number of fixup columns in unique block u
} task;

static int screen_pct = 0;

// ---- Fast zero-malloc, zero-roundtrip output screen packer (W2 and W4, all GGML types) ----

static inline uint8x16_t w2_quant16_f32(const float *p, float rms) {
    if (__builtin_expect(rms == 0.0f, 0)) return vdupq_n_u8(0);
    float32x4_t vneg = vdupq_n_f32(-rms), vz = vdupq_n_f32(0.0f), vpos = vdupq_n_f32(rms);
    uint32x4_t z0 = vdupq_n_u32(0);
    #define Q4(ptr) ({ \
        float32x4_t _x = vld1q_f32(ptr); \
        uint32x4_t _c = vsubq_u32(z0, vcgeq_f32(_x, vneg)); \
        _c = vsubq_u32(_c, vcgeq_f32(_x, vz)); \
        vsubq_u32(_c, vcgeq_f32(_x, vpos)); \
    })
    uint32x4_t c0 = Q4(p +  0), c1 = Q4(p +  4), c2 = Q4(p +  8), c3 = Q4(p + 12);
    #undef Q4
    uint16x8_t h0 = vuzp1q_u16(vreinterpretq_u16_u32(c0), vreinterpretq_u16_u32(c1));
    uint16x8_t h1 = vuzp1q_u16(vreinterpretq_u16_u32(c2), vreinterpretq_u16_u32(c3));
    return vuzp1q_u8(vreinterpretq_u8_u16(h0), vreinterpretq_u8_u16(h1));
}

// Pack 16 float rows [16][cols] directly into W2 format (64B float RMS scales + cols*4 packed 2-bit codes),
// bypassing the intermediate float -> Q8_0 quantization round-trip.
static void w2_pack_f32(const float *fbuf, const float rms[16], int64_t cols, uint8_t *out) {
    memcpy(out, rms, 64);
    uint8_t *dst = out + 64;
    for (int64_t b = 0; b < cols; b += 32, dst += 128) {
        uint32x4_t lo_g[4], hi_g[4];
        for (int g = 0; g < 4; g++) {
            const float *p0 = fbuf + (size_t)(g +  0) * (size_t)cols + b;
            const float *p1 = fbuf + (size_t)(g +  4) * (size_t)cols + b;
            const float *p2 = fbuf + (size_t)(g +  8) * (size_t)cols + b;
            const float *p3 = fbuf + (size_t)(g + 12) * (size_t)cols + b;
            uint8x16_t a0 = w2_quant16_f32(p0,      rms[g +  0]), b0 = w2_quant16_f32(p0 + 16, rms[g +  0]);
            uint8x16_t a1 = w2_quant16_f32(p1,      rms[g +  4]), b1 = w2_quant16_f32(p1 + 16, rms[g +  4]);
            uint8x16_t a2 = w2_quant16_f32(p2,      rms[g +  8]), b2 = w2_quant16_f32(p2 + 16, rms[g +  8]);
            uint8x16_t a3 = w2_quant16_f32(p3,      rms[g + 12]), b3 = w2_quant16_f32(p3 + 16, rms[g + 12]);
            lo_g[g] = vreinterpretq_u32_u8(vorrq_u8(vorrq_u8(a0, vshlq_n_u8(a1, 2)), vorrq_u8(vshlq_n_u8(a2, 4), vshlq_n_u8(a3, 6))));
            hi_g[g] = vreinterpretq_u32_u8(vorrq_u8(vorrq_u8(b0, vshlq_n_u8(b1, 2)), vorrq_u8(vshlq_n_u8(b2, 4), vshlq_n_u8(b3, 6))));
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

static inline float row_rms_f32(const float *x, int64_t cols) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int64_t j = 0;
    for (; j + 16 <= cols; j += 16) {
        float32x4_t a = vld1q_f32(x + j +  0), b = vld1q_f32(x + j +  4);
        float32x4_t c = vld1q_f32(x + j +  8), d = vld1q_f32(x + j + 12);
        s0 = vfmaq_f32(s0, a, a); s1 = vfmaq_f32(s1, b, b);
        s2 = vfmaq_f32(s2, c, c); s3 = vfmaq_f32(s3, d, d);
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; j + 4 <= cols; j += 4) { float32x4_t a = vld1q_f32(x + j); s0 = vfmaq_f32(s0, a, a); }
    return sqrtf(vaddvq_f32(s0) / (float)cols);
}

typedef struct {
    const uint8_t *src;
    uint8_t *out;
    int64_t type, cols, src_rb, group_rows, group_bytes, total_rows, n_groups, chunk_groups;
    int bits, track_pct, fd;
    size_t src_file_off;
    int64_t done_groups;
} pack_ctx;

// Check if all 16 KB pages covering [ptr, ptr+len) are already resident in RAM (<= 4 MiB = 256 pages).
static int pages_resident(const void *ptr, size_t len) {
    if (!len) return 1;
    uintptr_t p0 = (uintptr_t)ptr & ~(uintptr_t)16383u;
    uintptr_t p1 = ((uintptr_t)ptr + len + 16383u) & ~(uintptr_t)16383u;
    size_t span = p1 - p0;
    size_t np = span >> 14;
    if (np > 512) return 0;
    char vec[512];
    if (mincore((void *)p0, span, vec) != 0) return 0;
    for (size_t i = 0; i < np; i++) if (!(vec[i] & 1)) return 0;
    return 1;
}

static int pread_all(int fd, uint8_t *dst, size_t len, off_t off) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = pread(fd, dst + got, len - got, off + (off_t)got);
        if (n < 0) { if (errno == EINTR) continue; return 0; }
        if (n == 0) return 0;
        got += (size_t)n;
    }
    return 1;
}

static void pack_chunk_job(void *arg, size_t ci) {
    pack_ctx *c = (pack_ctx *)arg;
    int64_t g0 = (int64_t)ci * c->chunk_groups;
    int64_t g1 = g0 + c->chunk_groups;
    if (g1 > c->n_groups) g1 = c->n_groups;
    int64_t cols = c->cols, nb = cols >> 5, grp = c->group_rows;

    // One reusable scratch buffer per chunk (vs 1 malloc/free per 8..16 rows!)
    float *fbuf = NULL;
    uint8_t *qbuf = NULL;
    int64_t qrb = nb * 34;
    if (c->bits == 2 && c->type != TYPE_Q8_0) {
        fbuf = malloc((size_t)grp * (size_t)cols * sizeof(float));
        if (!fbuf) bare_fail("out of memory", 0, 0);
    } else if (c->bits == 4 && c->type != TYPE_Q8_0) {
        qbuf = malloc((size_t)grp * (size_t)qrb + (size_t)cols * sizeof(float));
        if (!qbuf) bare_fail("out of memory", 0, 0);
    }

    // For cold output matrices backed by an open fd, read stripes of <= 4 MiB via pread()
    // instead of triggering slow macOS mmap page faults (5-8x faster on NVMe, also warms UBC for measure/collect).
    uint8_t *raw_buf = NULL;
    int64_t stripe_groups = g1 - g0;
    if (c->fd >= 0) {
        int64_t gbytes = grp * c->src_rb;
        int64_t max_g = gbytes > 0 ? ((4 << 20) / gbytes) : 1;
        if (max_g < 1) max_g = 1;
        if (max_g < stripe_groups) stripe_groups = max_g;
        raw_buf = malloc((size_t)stripe_groups * (size_t)gbytes);
    }

    for (int64_t sg = g0; sg < g1; sg += stripe_groups) {
        int64_t sg1 = sg + stripe_groups;
        if (sg1 > g1) sg1 = g1;
        int64_t sr0 = sg * grp;
        if (sr0 >= c->total_rows) break;
        int64_t sr1 = sg1 * grp;
        if (sr1 > c->total_rows) sr1 = c->total_rows;
        size_t sbytes = (size_t)(sr1 - sr0) * (size_t)c->src_rb;
        const uint8_t *stripe_src = c->src + (size_t)sr0 * (size_t)c->src_rb;
        if (raw_buf && sbytes > 0 && !pages_resident(stripe_src, sbytes)) {
            off_t foff = (off_t)(c->src_file_off + (size_t)sr0 * (size_t)c->src_rb);
            if (pread_all(c->fd, raw_buf, sbytes, foff)) stripe_src = raw_buf;
        }

        for (int64_t g = sg; g < sg1; g++) {
            int64_t r0 = g * grp;
            int64_t nr = c->total_rows - r0;
            if (nr <= 0) break;                 // trailing padding group already zeroed by bare_alloc
            if (nr > grp) nr = grp;
            const uint8_t *sp = stripe_src + (size_t)(r0 - sr0) * (size_t)c->src_rb;
            uint8_t *dp = c->out + g * c->group_bytes;

            if (c->type == TYPE_Q8_0 && nr == grp) {
                if (c->bits == 4) k_w4_pack(sp, (size_t)c->src_rb, (size_t)nb, dp);
                else              k_w2_pack(sp, (size_t)c->src_rb, (size_t)nb, dp);
            } else if (c->bits == 2 && c->type != TYPE_Q8_0) {
                float rms[16] = {0};
                for (int64_t r = 0; r < nr; r++) {
                    float *dst_r = fbuf + r * cols;
                    bare_dequant_row(c->type, sp + r * c->src_rb, cols, dst_r);
                    rms[r] = row_rms_f32(dst_r, cols);
                }
                if (nr < grp) memset(fbuf + nr * cols, 0, (size_t)(grp - nr) * (size_t)cols * sizeof(float));
                w2_pack_f32(fbuf, rms, cols, dp);
            } else {
                // Partial trailing Q8_0 group, or W4 from non-Q8_0
                uint8_t *qb = qbuf;
                int own_qb = 0;
                if (!qb) {
                    qb = malloc((size_t)grp * (size_t)qrb + (size_t)cols * sizeof(float));
                    if (!qb) bare_fail("out of memory", 0, 0);
                    own_qb = 1;
                }
                float *ftmp = (float *)(qb + grp * qrb);
                if (nr < grp) memset(qb + nr * qrb, 0, (size_t)(grp - nr) * (size_t)qrb);
                for (int64_t r = 0; r < nr; r++) {
                    if (c->type == TYPE_Q8_0) {
                        memcpy(qb + r * qrb, sp + r * c->src_rb, (size_t)qrb);
                    } else {
                        bare_dequant_row(c->type, sp + r * c->src_rb, cols, ftmp);
                        k_quant_q8_row(ftmp, cols, qb + r * qrb);
                    }
                }
                if (c->bits == 4) k_w4_pack(qb, (size_t)qrb, (size_t)nb, dp);
                else              k_w2_pack(qb, (size_t)qrb, (size_t)nb, dp);
                if (own_qb) free(qb);
            }
        }
    }

    free(raw_buf);
    free(fbuf);
    free(qbuf);
    if (c->track_pct) {
        int64_t done = __atomic_add_fetch(&c->done_groups, g1 - g0, __ATOMIC_RELAXED);
        if (c->n_groups > 0)
            __atomic_store_n(&screen_pct, (int)(55 * done / c->n_groups), __ATOMIC_RELEASE);
    }
}

static uint8_t *pack_screen_impl(const uint8_t *src, int64_t type, int64_t cols, int64_t rows,
                                 int64_t bits, uint8_t *out, int track_pct, int fd, size_t src_file_off) {
    int64_t src_rb = bare_type_row_bytes(type, cols);
    if (src_rb < 0) bare_fail("unsupported ggml tensor type %lld", type, 0);
    int64_t grp = (bits == 4) ? 8 : 16;
    int64_t grp_bytes = (bits == 4) ? ((cols >> 5) * W4_BLOCK) : (cols * 4 + 64);
    int64_t pad_rows = (rows + 63) & ~63ll;
    int64_t n_groups = pad_rows / grp;
    if (!out) out = bare_alloc((size_t)n_groups * (size_t)grp_bytes);

    int64_t target_chunks = 64;
    int64_t chunk_groups = (n_groups + target_chunks - 1) / target_chunks;
    if (chunk_groups < 4) chunk_groups = 4;
    size_t n_chunks = (size_t)((n_groups + chunk_groups - 1) / chunk_groups);

    pack_ctx ctx = {
        .src = src, .out = out, .type = type, .cols = cols, .src_rb = src_rb,
        .group_rows = grp, .group_bytes = grp_bytes, .total_rows = rows,
        .n_groups = n_groups, .chunk_groups = chunk_groups,
        .bits = (int)bits, .track_pct = track_pct, .fd = fd, .src_file_off = src_file_off,
        .done_groups = 0,
    };
    dispatch_apply_f(n_chunks, DISPATCH_APPLY_AUTO, &ctx, pack_chunk_job);
    return out;
}

uint8_t *bare_pack_screen(const uint8_t *src, int64_t type, int64_t cols, int64_t rows, int64_t bits) {
    return pack_screen_impl(src, type, cols, rows, bits, NULL, 0, -1, 0);
}

uint8_t *bare_pack_screen_at(const uint8_t *src, int64_t type, int64_t cols, int64_t rows, int64_t bits, uint8_t *out) {
    return pack_screen_impl(src, type, cols, rows, bits, out, 0, -1, 0);
}

// ---- Bit-exact inline decoders matching k_w2_dot16 / k_w4_dot8 on a unit basis vector ----

static inline void seen_col(const task *t, int64_t row, int64_t j, float out[BLOCK]) {
    if (t->bits == 2) {
        int64_t off = 64 + (j >> 2) * 16 + (j & 3);
        for (int64_t r = 0; r < BLOCK; r += 16) {
            const uint8_t *g = t->e->screen + ((row + r) >> 4) * t->group_bytes;
            const float *sc = (const float *)g;
            const uint8_t *p = g + off;
            for (int k = 0; k < 4; k++) {
                uint8_t b = p[k * 4];
                out[r + k +  0] = w2_val[(b >> 0) & 3] * sc[k +  0];
                out[r + k +  4] = w2_val[(b >> 2) & 3] * sc[k +  4];
                out[r + k +  8] = w2_val[(b >> 4) & 3] * sc[k +  8];
                out[r + k + 12] = w2_val[(b >> 6) & 3] * sc[k + 12];
            }
        }
    } else {
        int64_t blk_off = (j >> 5) * W4_BLOCK;
        int64_t jj = j & 31;
        int64_t byte_off = 16 + (jj >> 2) * 16 + (jj & 3);
        for (int64_t r = 0; r < BLOCK; r += 8) {
            const uint8_t *blk = t->e->screen + ((row + r) >> 3) * t->group_bytes + blk_off;
            const __fp16 *sc = (const __fp16 *)blk;
            const uint8_t *p = blk + byte_off;
            for (int k = 0; k < 4; k++) {
                uint8_t b = p[k * 4];
                int lo = (int)((int8_t)(b << 4)) >> 4;
                int hi = (int)((int8_t)(b & 0xf0)) >> 4;
                out[r + k + 0] = (float)lo * (float)sc[k + 0];
                out[r + k + 4] = (float)hi * (float)sc[k + 4];
            }
        }
    }
}

static void measure(void *arg, size_t i) {
    const task *t = arg;
    int64_t row = (int64_t)i * SAMPLE * BLOCK;
    int64_t cols = t->cols;
    int64_t nrows = t->e->n_vocab - row;
    if (nrows > BLOCK) nrows = BLOCK;
    if (nrows <= 0) return;

    float *x_row = malloc((size_t)cols * sizeof(float));
    if (!x_row) bare_fail("out of memory", 0, 0);
    double *dst_loss = t->loss + (int64_t)i * cols;

    if (t->bits == 2) {
        for (int64_t r = 0; r < nrows; r++) {
            bare_dequant_row(t->e->out_type, t->e->output + (row + r) * t->src_rb, cols, x_row);
            const uint8_t *g = t->e->screen + ((row + r) >> 4) * t->group_bytes;
            int64_t rr = r & 15;
            float sc = ((const float *)g)[rr];
            int k = (int)(rr & 3);
            int shift = (int)((rr >> 2) * 2);
            const uint8_t *p = g + 64 + k * 4;
            for (int64_t j = 0; j < cols; j += 4, p += 16) {
                double d0 = (double)x_row[j + 0] - (double)(w2_val[(p[0] >> shift) & 3] * sc);
                double d1 = (double)x_row[j + 1] - (double)(w2_val[(p[1] >> shift) & 3] * sc);
                double d2 = (double)x_row[j + 2] - (double)(w2_val[(p[2] >> shift) & 3] * sc);
                double d3 = (double)x_row[j + 3] - (double)(w2_val[(p[3] >> shift) & 3] * sc);
                dst_loss[j + 0] += d0 * d0;
                dst_loss[j + 1] += d1 * d1;
                dst_loss[j + 2] += d2 * d2;
                dst_loss[j + 3] += d3 * d3;
            }
        }
    } else {
        for (int64_t r = 0; r < nrows; r++) {
            bare_dequant_row(t->e->out_type, t->e->output + (row + r) * t->src_rb, cols, x_row);
            const uint8_t *g = t->e->screen + ((row + r) >> 3) * t->group_bytes;
            int64_t rr = r & 7;
            int k = (int)(rr & 3);
            int hi = (int)(rr >> 2);
            for (int64_t b = 0; b < cols; b += 32) {
                const uint8_t *blk = g + (b >> 5) * W4_BLOCK;
                float sc = (float)((const __fp16 *)blk)[rr];
                const uint8_t *p = blk + 16 + k * 4;
                for (int c4 = 0; c4 < 8; c4++, p += 16) {
                    int64_t j = b + c4 * 4;
                    for (int cc = 0; cc < 4; cc++) {
                        uint8_t byte = p[cc];
                        int q = hi ? ((int)((int8_t)(byte & 0xf0)) >> 4) : ((int)((int8_t)(byte << 4)) >> 4);
                        double d = (double)x_row[j + cc] - (double)((float)q * sc);
                        dst_loss[j + cc] += d * d;
                    }
                }
            }
        }
    }
    free(x_row);
}

static void collect(void *arg, size_t i) {
    const task *t = arg;
    int64_t row = (int64_t)i * BLOCK;
    int64_t nrows = t->e->n_vocab - row;
    if (nrows > BLOCK) nrows = BLOCK;
    if (nrows < 0) nrows = 0;

    // 100% stack-allocated (5 KB total, zero malloc/calloc/munmap per block!)
    float tmp[256];
    float ex[SCREEN_COLS][BLOCK];
    float out[BLOCK];
    if (nrows < BLOCK) {
        for (int k = 0; k < SCREEN_COLS; k++)
            memset(ex[k] + nrows, 0, (size_t)(BLOCK - nrows) * sizeof(float));
    }

    int64_t type = t->e->out_type, src_rb = t->src_rb, part = t->part;
    const uint8_t *base = t->e->output + row * src_rb;
    for (int64_t u = 0; u < t->n_u; u++) {
        int64_t boff = t->u_off[u];
        int cnt = t->u_cnt[u];
        const int16_t *ks = t->u_cols[u];
        const int16_t *ins = t->u_in[u];
        for (int64_t r = 0; r < nrows; r++) {
            bare_dequant_row(type, base + r * src_rb + boff, part, tmp);
            for (int c = 0; c < cnt; c++) ex[ks[c]][r] = tmp[ins[c]];
        }
    }

    __fp16 *dst_base = t->f->cols + row * SCREEN_COLS;
    for (int k = 0; k < SCREEN_COLS; k++) {
        seen_col(t, row, t->f->at[k], out);
        __fp16 *dst = dst_base + k * BLOCK;
        for (int64_t r = 0; r < BLOCK; r++) dst[r] = (__fp16)(ex[k][r] - out[r]);
    }
    int64_t done = __atomic_add_fetch(&((task *)arg)->done, 1, __ATOMIC_RELAXED);
    if (t->blocks > 0 && ((done & 31) == 0 || done == t->blocks))
        __atomic_store_n(&screen_pct, 75 + (int)(25 * done / t->blocks), __ATOMIC_RELEASE);
}

static void pace(void) { if (screen_urgent) pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0); }

screen_fix *screen_alloc(const engine *e) {
    screen_fix *f = bare_alloc(sizeof *f);
    f->cols = bare_alloc((size_t)((e->n_vocab + BLOCK - 1) / BLOCK * BLOCK * SCREEN_COLS) * 2);
    f->loss = bare_alloc((size_t)e->n_embd * 4);
    f->rank = TOP_K_MAX;
    return f;
}

void screen_fill(const engine *e, screen_fix *f, int bits) {
    int64_t cols = e->n_embd, blocks = (e->n_vocab + BLOCK - 1) / BLOCK, n = (blocks + SAMPLE - 1) / SAMPLE;
    task t = {
        .e = e, .f = f, .cols = cols, .src_rb = bare_type_row_bytes(e->out_type, cols),
        .group = bits == 2 ? 16 : 8,
        .group_bytes = bits == 2 ? cols * 4 + 64 : (cols / 32) * W4_BLOCK,
        .blocks = blocks, .bits = bits, .loss = calloc((size_t)(n * cols), 8),
    };
    if (!t.loss) bare_fail("out of memory", 0, 0);
    dispatch_queue_t q = DISPATCH_APPLY_AUTO;
    pace();
    dispatch_apply_f((size_t)n, q, &t, measure);
    __atomic_store_n(&screen_pct, 75, __ATOMIC_RELEASE);
    memset(f->loss, 0, (size_t)cols * sizeof(float));
    double inv_n = 1.0 / (double)(n * BLOCK);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < cols; j++)
            f->loss[j] += (float)(t.loss[i * cols + j] * inv_n);
    free(t.loss);
    for (int k = 0; k < SCREEN_COLS; k++) {     // the worst columns are put back, hence lose nothing
        int64_t b = 0;
        for (int64_t j = 1; j < cols; j++) if (f->loss[j] > f->loss[b]) b = j;
        f->at[k] = (int32_t)b; f->loss[b] = 0;
    }

    // Group the 16 fixup columns into their unique dequant blocks (32 or 256 cols)
    t.part = bare_type_row_bytes(e->out_type, 32) > 0 ? 32 : 256;
    t.n_u = 0;
    int64_t u_base[SCREEN_COLS];
    for (int k = 0; k < SCREEN_COLS; k++) {
        int64_t blk_start = (f->at[k] / t.part) * t.part;
        int64_t u = 0;
        while (u < t.n_u && u_base[u] != blk_start) u++;
        if (u == t.n_u) {
            u_base[u] = blk_start;
            t.u_off[u] = blk_start ? bare_type_row_bytes(e->out_type, blk_start) : 0;
            t.u_cnt[u] = 0;
            t.n_u++;
        }
        int c = t.u_cnt[u]++;
        t.u_cols[u][c] = (int16_t)k;
        t.u_in[u][c] = (int16_t)(f->at[k] - blk_start);
    }

    pace();
    dispatch_apply_f((size_t)blocks, q, &t, collect);
}

// The GPU multiplies the output matrix by the state in fp16, off by 2^-11 / sqrt(3) of each value at most, in standard
// deviation: far less than any screen loses. 4 times as much covers the rows with larger values than the rows seen here.
screen_fix *screen_direct(const engine *e) {
    enum { ROWS = 64 };
    screen_fix *f = bare_alloc(sizeof *f);
    int64_t cols = e->n_embd, rb = bare_type_row_bytes(e->out_type, cols);
    float *x = malloc((size_t)cols * 4);
    if (!x) bare_fail("out of memory", 0, 0);
    f->loss = bare_alloc((size_t)cols * 4);
    for (int64_t i = 0; i < ROWS; i++) {
        bare_dequant_row(e->out_type, e->output + i * (e->n_vocab / ROWS) * rb, cols, x);
        for (int64_t j = 0; j < cols; j++) f->loss[j] += x[j] * x[j] * (16 * 0x1p-22f / 3 / ROWS);
    }
    free(x);
    return f;                                   // no columns to put back
}

screen_fix *screen_measure(const engine *e, int bits) {
    screen_fix *f = screen_alloc(e);
    screen_fill(e, f, bits);
    return f;
}

// The output screen takes ~30 to 90 ms to build. With model_background set, model_load returns while a thread builds it
// and others still read the file: the caller goes on to the GPU setup and the tokenizer, and calls bare_fetch_wait before
// the first pass. Until model_screen_ready, logits come from model_forward_gpu_direct when the GPU has the weights in
// place (model_gpu_mode 0), or after model_screen_wait.
int model_background;
int screen_urgent;                              // logits are wanted from now on
int screen_fetch_fd = -1;                       // handed from load.c for fast cold pread() of output.weight
static pthread_t screen_thread;
static int screen_started, screen_done = 1, screen_fd = -1;
static screen_fix *screen_target;               // not read from the engine: a direct pass puts its own there

static size_t screen_row_bytes(const engine *e, int bits) { return bits == 4 ? (size_t)e->n_embd / 32 * W4_BLOCK / 8 : (size_t)e->n_embd / 4 + 4; }

static void *screen_build(void *arg) {
    engine *e = arg;
    const model *m = e->arch;
    int sfd = screen_fd;
    screen_fd = -1;
    if (!e->screen) e->screen = bare_alloc((size_t)((e->n_vocab + 63) & ~63) * screen_row_bytes(e, m->screen_bits));
    pace();
    int64_t out_rb = bare_type_row_bytes(e->out_type, e->n_embd);
    int use_fd = -1;
    size_t out_off = 0;
    if (e->output && out_rb > 0) {
        size_t out_sz = (size_t)out_rb * (size_t)e->n_vocab;
        uintptr_t p0 = (uintptr_t)e->output & ~(uintptr_t)16383u;
        uintptr_t p1 = ((uintptr_t)e->output + out_sz + 16383u) & ~(uintptr_t)16383u;
        int cold = 0;
        for (int i = 0; i < 8 && !cold; i++) {
            char in = 0;
            uintptr_t probe = p0 + ((p1 - p0 - 1) / 8) * (uintptr_t)i;
            if (mincore((void *)(probe & ~(uintptr_t)16383u), 1, &in) || !(in & 1)) cold = 1;
        }
        if (cold) {
            if (sfd >= 0 && m->file && m->file_sz > 0
                && e->output >= m->file && (size_t)(e->output - m->file) + out_sz <= (size_t)m->file_sz) {
                use_fd = sfd;
                out_off = (size_t)(e->output - m->file);
            } else if (p1 > p0) {
                madvise((void *)p0, p1 - p0, MADV_WILLNEED);
            }
        }
    }
    pack_screen_impl(e->output, e->out_type, e->n_embd, e->n_vocab, m->screen_bits,
                     (uint8_t *)(uintptr_t)e->screen, 1, use_fd, out_off);
    if (sfd >= 0) close(sfd);
    screen_fill(e, screen_target, m->screen_bits);

    // On large models with an untied output.weight (e.g. 1+ GB in Q8_0), advise the OS that the full
    // output matrix pages are reclaimable so they do not evict active layer weights on 16 GB Macs
    // (bare_finish only reads the top ~16..128 candidate rows per token).
    if (e->output && e->output != e->embd && m->file && m->file_sz > 0) {
        uint64_t ram = 0; size_t rsz = sizeof ram;
        if (sysctlbyname("hw.memsize", &ram, &rsz, NULL, 0) == 0 && ram > 0 && (uint64_t)m->file_sz > (ram * 3) / 5) {
            int64_t rb = bare_type_row_bytes(e->out_type, e->n_embd);
            if (rb > 0) {
                const uint8_t *ostart = e->output;
                const uint8_t *oend = ostart + (size_t)rb * (size_t)e->n_vocab;
                // Only advise if disjoint from layer weight range [m->lo, m->hi)
                if (!m->hi || oend <= m->lo || ostart >= m->hi) {
                    uintptr_t p0 = ((uintptr_t)ostart + 16383u) & ~(uintptr_t)16383u;
                    uintptr_t p1 = (uintptr_t)oend & ~(uintptr_t)16383u;
                    if (p1 > p0) madvise((void *)p0, p1 - p0, MADV_DONTNEED);
                }
            }
        }
    }

    // Every token reads the whole screen and its columns. When memory is short, macOS compresses what a program has not used for
    // a second, and each token then waits for it to come back: wired, it stays.
    mlock((void *)(uintptr_t)e->screen, (size_t)((e->n_vocab + 63) & ~63) * screen_row_bytes(e, m->screen_bits));
    if (screen_target && screen_target->cols) mlock(screen_target->cols, (size_t)((e->n_vocab + BLOCK - 1) / BLOCK * BLOCK * SCREEN_COLS) * 2);

    __atomic_store_n(&screen_pct, 100, __ATOMIC_RELEASE);
    __atomic_store_n(&screen_done, 1, __ATOMIC_RELEASE);
    return NULL;
}

void model_screen_start(engine *e) {
    const model *m = e->arch;
    if (screen_fd >= 0) { close(screen_fd); screen_fd = -1; }
    int sfd = screen_fetch_fd;
    screen_fetch_fd = -1;
    e->fix = screen_target = screen_alloc(e);
    screen_done = 0;
    __atomic_store_n(&screen_pct, 0, __ATOMIC_RELEASE);
    // As large as the output matrix, 4 bits for 4 bits? Then the GPU may as well always read the matrix.
    if (model_background && !m->fast_q8 && !m->gemma_fused && e->n_vocab % 64 == 0
        && (size_t)bare_type_row_bytes(e->out_type, e->n_embd) <= screen_row_bytes(e, m->screen_bits)) {
        if (sfd >= 0) close(sfd);
        __atomic_store_n(&screen_pct, 100, __ATOMIC_RELEASE);
        return;
    }
    screen_fd = sfd;
    e->screen = bare_alloc((size_t)((e->n_vocab + 63) & ~63) * screen_row_bytes(e, m->screen_bits));
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
    screen_started = !pthread_create(&screen_thread, &attr, screen_build, e);
    pthread_attr_destroy(&attr);
    if (!screen_started) screen_build(e);
    if (!model_background) model_screen_wait(e);
}

int model_screen_ready(void) { return __atomic_load_n(&screen_done, __ATOMIC_ACQUIRE); }
int model_screen_progress(void) { return __atomic_load_n(&screen_pct, __ATOMIC_ACQUIRE); }

void model_screen_wait(engine *e) {
    screen_urgent = 1;
    if (screen_started) pthread_join(screen_thread, NULL);
    screen_started = 0;
    if (!model_screen_ready()) screen_build(e);
}
