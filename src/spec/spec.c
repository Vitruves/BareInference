// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Exact Self-Speculative Decoding (--spec) using Hybrid OLR-W2 v2 + Non-Temporal W4:
//   - Self-draft:
//       * Smooth RMSNorm-input projections (Q, K, V, gate, up on middle layers):
//         OLR-W2 v2: y = P_i8^T * alpha_eff + W2_g128 * r (2.125 bpw, ldnp NEON, 1-pass MGS)
//       * Outlier-sensitive output projections (O, down) & boundary layers (L0, L_{N-1}):
//         W4_nt (4.5 bpw, k_w4_dot8_nt ldnp NEON) or zero-copy native Q4_0 (k_q4_dot_4x1)
//       * Runs on P-core spin-barrier pool (single L2 cluster, <0.2 us barriers, ~90 GB/s ldnp)
//       * Fused 2-bit non-temporal draft lm_head screen (k_w2_dot16_nt) inside the same pool pass
//   - Calibration:
//       * Read-only exact FP32 Gram-Schmidt (Q_k, P_k) on the last <= 32 prompt tokens (only 2
//         subspaces per layer: attn_in & ffn_in) + one-time online refresh on generated tokens
//   - Target Verify:
//       * Exact batched target forward (D + 1 tokens, WANT_HIDDEN) using small-batch GPU kernels
//         (mv_g8_b / mv_q4_b / mv_q8_b) or CPU NEON + exact greedy / Leviathan-Chen rejection
//         sampling (KL = 0; bit-for-bit identical in greedy --temp 0)
#include "spec.h"
#include "gfile.h"
#include "gguf.h"
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>

static double now_s(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

// ---- NEON helpers

static inline float dot_f32(const float *a, const float *b, int64_t n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline float amax_f32(const float *x, int64_t n) {
    float32x4_t m0 = vdupq_n_f32(0), m1 = m0;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        m0 = vmaxnmq_f32(m0, vabsq_f32(vld1q_f32(x + i)));
        m1 = vmaxnmq_f32(m1, vabsq_f32(vld1q_f32(x + i + 4)));
    }
    float m = vmaxnmvq_f32(vmaxnmq_f32(m0, m1));
    for (; i < n; i++) if (fabsf(x[i]) > m) m = fabsf(x[i]);
    return m;
}

// The value of largest magnitude, the first one on a tie. n is a multiple of 4.
static inline float extreme_f32(const float *x, int64_t n) {
    float32x4_t lo = vld1q_f32(x), hi = lo;
    for (int64_t i = 4; i < n; i += 4) { lo = vminq_f32(lo, vld1q_f32(x + i)); hi = vmaxq_f32(hi, vld1q_f32(x + i)); }
    float l = vminvq_f32(lo), h = vmaxvq_f32(hi);
    if (-l != h) return -l > h ? l : h;
    for (int64_t i = 0; i < n; i++) if (fabsf(x[i]) == h) return x[i];
    return h;
}

static inline float max32_f32(const float *x) {
    float32x4x4_t a = vld1q_f32_x4(x), b = vld1q_f32_x4(x + 16);
    float32x4_t m0 = vmaxnmq_f32(a.val[0], a.val[1]), m1 = vmaxnmq_f32(a.val[2], a.val[3]);
    float32x4_t m2 = vmaxnmq_f32(b.val[0], b.val[1]), m3 = vmaxnmq_f32(b.val[2], b.val[3]);
    return vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m0, m1), vmaxnmq_f32(m2, m3)));
}

// The low bytes of 16 integers
static inline uint8x16_t low_bytes(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) {
    uint16x8_t ab = vuzp1q_u16(vreinterpretq_u16_s32(a), vreinterpretq_u16_s32(b));
    uint16x8_t cd = vuzp1q_u16(vreinterpretq_u16_s32(c), vreinterpretq_u16_s32(d));
    return vuzp1q_u8(vreinterpretq_u8_u16(ab), vreinterpretq_u8_u16(cd));
}

// round((x + add) * by), kept in lo..hi, less lo, of 16 floats
static inline uint8x16_t codes16(const float *x, float add, float by, int lo, int hi) {
    float32x4_t va = vdupq_n_f32(add);
    int32x4_t vl = vdupq_n_s32(lo), vh = vdupq_n_s32(hi), q[4];
    for (int i = 0; i < 4; i++) {
        int32x4_t v = vcvtnq_s32_f32(vmulq_n_f32(vaddq_f32(vld1q_f32(x + i * 4), va), by));
        q[i] = vsubq_s32(vminq_s32(vmaxq_s32(v, vl), vh), vl);
    }
    return low_bytes(q[0], q[1], q[2], q[3]);
}

// The GDN states are tens of MB, more than one core copies at the speed of the memory
typedef struct { char *dst; const char *src; size_t n; } copy_job;
enum { COPY_PIECE = 1 << 20 };
static void copy_piece(void *ctx, size_t i) {
    const copy_job *j = ctx;
    size_t at = i * COPY_PIECE;
    memcpy(j->dst + at, j->src + at, j->n - at < COPY_PIECE ? j->n - at : COPY_PIECE);
}
static void copy_state(void *dst, const void *src, size_t n) {
    copy_job j = {dst, src, n};
    if (n < 4 * COPY_PIECE) memcpy(dst, src, n);
    else dispatch_apply_f((n + COPY_PIECE - 1) / COPY_PIECE, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &j, copy_piece);
}

// ---- Matrix storage modes inside the hybrid self-draft engine

enum {
    FMT_EXACT  = 0,     // exact fallback (tiny matrices: GDN alpha/beta, Gemma 4 PLE, odd shapes)
    FMT_OLR_W2 = 1,     // OLR-W2 v2 (2.125 bpw W2_g128 + P16_i8 subspace recycling, ldnp NEON)
    FMT_W4     = 2,     // 4-bit W4 (4.5 bpw, k_w4_dot8_nt ldnp NEON)
    FMT_Q4_RAW = 3,     // native zero-copy Q4_0 (4.5 bpw, k_q4_dot_4x1, 0 extra RAM)
};

typedef struct {
    int64_t dim;
    int64_t k;          // active basis count (0 .. OLR_K_MAX)
    int64_t cursor;
    float  *Q;          // [OLR_K_MAX][dim] orthonormal rows
} olr_subspace;

typedef struct {
    const uint8_t *raw;     // original exact matrix in mlayer
    uint8_t       *w2;      // FMT_OLR_W2: [rows/16][cols/128]*544 B; FMT_W4: [rows/8][cols/32]*144 B
    int8_t        *P16;     // [rows/16][OLR_K_MAX][16] int8 basis images (FMT_OLR_W2 only)
    float         *p_scale; // [OLR_K_MAX] per-basis scale (FMT_OLR_W2 only)
    int64_t        rows, cols;
    int32_t        type;    // original GGML type
    int32_t        fmt;     // FMT_*
    int32_t        is_r4;   // 1 if raw is R4 interleaved (.bare file)
    int32_t        alias;   // 1 if sharing weights/P with another mat (MLF_K_IS_V)
} olr_mat;

typedef struct {
    olr_subspace sub[2];    // 0 = attn_in (shared by Q, K, V), 1 = ffn_in (shared by gate, up)
    olr_mat      q, k, v, o;
    olr_mat      gate, up, down;
} olr_layer;

typedef struct {
    int32_t ids[TOP_K_MAX];
    float   probs[TOP_K_MAX];
    int     n;
} token_dist;

enum {
    POOL_IDLE   = 0,
    POOL_DRAFT  = 1,        // full OLR-W2/W4 draft forward + fused 2-bit draft lm_head!
    POOL_LOGITS = 2,        // exact WANT_TOP verify logits on P-core spin-barrier pool
    POOL_EXIT   = 3,
};

struct spec_ctx {
    engine    *e;
    model     *m;
    olr_layer *layers;
    int        use_gpu;
    int        gpu_draft;       // 1: native GPU Q4_0 self-draft (for Q8_0 models in B8 tiles)
    int        bp4_self_draft;  // 1: zero-RAM progressive Split-Bitplane BP4 + spaced skip + n-gram self-draft
    uint8_t    bp4_skip_plan[3][256]; // 3 universal spaced skip tiers (0=full, 1=skip MLP, 2=skip full; 0 extra RAM)
    int        bp4_skip_cnt[3];
    int        bp4_tier_mode[3];
    int        bp4_tier;
    int        bp4_tier_steps;
    int        bp4_skip_pause;  // exact-fallback cooldown steps before re-probing BP4 self-draft
    int        draft_len;
    int        cur_draft;
    int        top_m;
    int        n_thr;       // P-cores only (single L2 cluster -> <0.2 us spin barriers, ~90.5 GB/s ldnp!)

    // Fast 2-bit draft screen for models with 4-bit verify screen (e.g. Gemma 4 E2B/12B)
    const uint8_t *draft_screen;
    screen_fix    *draft_fix;
    int            draft_screen_own;

    // Persistent P-core spin-barrier worker pool
    pthread_t           *threads;
    dispatch_semaphore_t sem_wake;
    dispatch_semaphore_t sem_done;
    // Lines of their own: a thread that waits reads bar_gen while the others still take jobs
    _Alignas(128) _Atomic int64_t stage_job;
    _Alignas(128) _Atomic int     bar_arrived;
    _Alignas(128) _Atomic int     bar_gen;
    _Atomic int                   bar_wait;
    _Alignas(128) _Atomic int     pool_cmd;
    _Atomic int                   done_cnt;

    // Active pool job inputs
    _Alignas(128) int32_t draft_tok;
    int64_t      draft_pos;
    int          draft_greedy;
    const float *logits_x;

    // Single-token draft scratch buffers
    float  *dx;                 // [n_embd]
    float  *dy;                 // [n_embd]
    float  *dh;                 // [width]
    float  *dh2;                // [width]
    float  *da;                 // [width]
    float  *dple;               // [ple_total]
    __fp16 *dqh;                // [qmax]
    float  *dgb;                // [2 * gdn_vh]
    float  *dattn_sc;           // [n_thr][dattn_stride]
    int64_t dattn_stride;
    float  *dalpha;             // [OLR_K_MAX]
    float  *dalpha_eff[3];
    int32_t didx[OLR_K_MAX];
    int64_t dk_act;
    int     duse_idx;
    float  *dr;                 // [width]
    int8_t *drq;                // [width]
    float  *drmeta;             // [(width/128) * 2]
    int8_t *dq_hi;              // [width]
    float  *dq_sc;              // [width/32]
    int8_t *dq_lo;              // [width]

    // SWA KV ring backup
    int64_t swa_min_ring;
    int64_t swa_slot_elems;
    __fp16 *swa_k_bak;
    __fp16 *swa_v_bak;

    // GDN recurrent state backup (and optional GPU zero-reforward trace)
    size_t  gdn_state_bytes;
    size_t  gdn_conv_bytes;
    float  *gdn_state_bak;
    float  *gdn_conv_bak;
    int     gpu_gdn_trace;

    // Optional external draft model (--draft-model FILE): works for any target+draft pair with same vocab
    engine    *draft_e;
    model     *draft_m;
    tokenizer *draft_t;
    char       draft_name[64];
    int64_t    draft_swa_min_ring;
    int64_t    draft_swa_slot_elems;
    __fp16    *draft_swa_k_bak;
    __fp16    *draft_swa_v_bak;
    size_t     draft_gdn_state_bytes;
    size_t     draft_gdn_conv_bytes;
    int        draft_gdn_snaps;      // post-draft-step GDN snapshots (snap[i] = state at pos + i + 1)
    float     *draft_gdn_snap_st[8];
    float     *draft_gdn_snap_cv[8];

    // Draft distributions & scratch for exact stochastic rejection sampling
    token_dist ddist[SPEC_DRAFT_MAX];
    int32_t   *d_seen;
    uint8_t   *d_used;
    int32_t   *d_hist;
    int64_t    d_hist_cap;
    uint32_t  *d_pen_mark;

    // Online refresh state & telemetry
    int     did_online_refresh;
    int64_t total_drafted;
    int64_t total_accepted;
    int64_t total_verifies;
    int64_t total_emitted;
    double  ema_accept;
    double  ema_p_num;      // unbiased geometric acceptance MLE numerator (accepted)
    double  ema_p_den;      // unbiased geometric acceptance MLE denominator (min(accepted + 1, d_actual))
    double  ema_td;         // live measured seconds per single draft token
    double  ema_tv0;        // live measured base verify seconds (normalized to B=2)
    double  t_pack_s;
    double  t_draft_s;
    double  t_verify_s;
};

// ---- Spin-barrier inside the single P-core L2 cluster (<0.2 us!)

static inline void pool_barrier(spec_ctx *sc) {
    if (sc->n_thr <= 1) {
        atomic_store_explicit(&sc->stage_job, 0, memory_order_relaxed);
        return;
    }
    int g = atomic_load_explicit(&sc->bar_gen, memory_order_relaxed);
    if (atomic_fetch_add_explicit(&sc->bar_arrived, 1, memory_order_acq_rel) + 1 == sc->n_thr) {
        atomic_store_explicit(&sc->bar_arrived, 0, memory_order_relaxed);
        atomic_store_explicit(&sc->stage_job, 0, memory_order_relaxed);
        atomic_store_explicit(&sc->bar_gen, g + 1, memory_order_seq_cst);
        if (atomic_load_explicit(&sc->bar_wait, memory_order_seq_cst) > 0)
            os_sync_wake_by_address_all(&sc->bar_gen, sizeof(int), OS_SYNC_WAKE_BY_ADDRESS_NONE);
    } else {
        if (atomic_load_explicit(&sc->bar_gen, memory_order_acquire) != g) return;
        uint64_t freq, now;
        __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
        uint64_t deadline = now + (freq >> 14); // ~61 us fast spin, then futex park
        for (;;) {
            for (int i = 0; i < 64; i++) {
                if (atomic_load_explicit(&sc->bar_gen, memory_order_acquire) != g) return;
                __asm__ volatile("yield");
            }
            __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
            if (now >= deadline) break;
        }
        atomic_fetch_add_explicit(&sc->bar_wait, 1, memory_order_seq_cst);
        while (atomic_load_explicit(&sc->bar_gen, memory_order_seq_cst) == g)
            os_sync_wait_on_address(&sc->bar_gen, (uint64_t)(uint32_t)g, sizeof(int), OS_SYNC_WAIT_ON_ADDRESS_NONE);
        atomic_fetch_sub_explicit(&sc->bar_wait, 1, memory_order_relaxed);
    }
}

// ---- Universal exact row dequantization (handles all 20 GGML types, R4, and all 10 .bare v2 tile types)

static void dequant_raw_row(int32_t type, int32_t is_r4, const uint8_t *raw, int64_t cols, int64_t r, float *dst) {
    if (is_bare_tile(type)) {
        int64_t rb = bare_type_row_bytes(type, cols);
        int64_t t0 = r & ~31ll;
        float *tmp32 = malloc(32 * (size_t)cols * sizeof(float));
        if (!tmp32) bare_fail("out of memory", 0, 0);
        bare_untile(type, raw + t0 * rb, cols, 32, tmp32);
        memcpy(dst, tmp32 + (r & 31) * cols, (size_t)cols * sizeof(float));
        free(tmp32);
    } else if (is_r4) {
        int64_t nb = cols / 32;
        uint8_t *q8_4 = malloc(4 * (size_t)nb * 34);
        if (!q8_4) bare_fail("out of memory", 0, 0);
        k_r4_unpack(raw + (r / 4) * nb * R4_BLOCK, (size_t)nb * 34, (size_t)nb, q8_4);
        bare_dequant_row(TYPE_Q8_0, q8_4 + (size_t)(r & 3) * (size_t)nb * 34, cols, dst);
        free(q8_4);
    } else {
        int64_t rb = bare_type_row_bytes(type, cols);
        bare_dequant_row(type, raw + r * rb, cols, dst);
    }
}

static void dequant_mat_row(const olr_mat *om, int64_t r, float *dst) {
    dequant_raw_row(om->type, om->is_r4, om->raw, om->cols, r, dst);
}

// ---- Parallel W2_g128 packer (2.125 bpw) AND universal parallel W4 packer (4.5 bpw)

typedef struct {
    const olr_mat *om;
} pack_job;

static void pack_w2_group_fn(void *ctx, size_t rg) {
    const olr_mat *om = ((const pack_job *)ctx)->om;
    int64_t cols = om->cols, nb128 = cols / 128;
    uint8_t *base = om->w2 + rg * (size_t)nb128 * 544;
    memset(base, 0, (size_t)nb128 * 544);

    int is_tile = is_bare_tile(om->type);
    float *tile_buf = is_tile ? malloc(32 * (size_t)cols * sizeof(float)) : NULL;
    float *row_buf = is_tile ? NULL : malloc((size_t)cols * sizeof(float));
    uint8_t *q8_4 = om->is_r4 ? malloc(4 * (size_t)(cols / 32) * 34) : NULL;
    if ((is_tile && !tile_buf) || (!is_tile && !row_buf) || (om->is_r4 && !q8_4)) bare_fail("out of memory", 0, 0);

    int64_t rb = om->is_r4 ? (cols / 32) * 34 : bare_type_row_bytes(om->type, cols);
    if (is_tile) {
        int64_t t0 = ((int64_t)rg * 16) & ~31ll;
        bare_untile(om->type, om->raw + t0 * rb, cols, 32, tile_buf);
    }
    for (int lr = 0; lr < 16; lr++) {
        int64_t r = (int64_t)rg * 16 + lr;
        const float *rptr;
        if (is_tile) {
            rptr = tile_buf + (r & 31) * cols;
        } else if (om->is_r4) {
            if ((lr & 3) == 0)
                k_r4_unpack(om->raw + (r / 4) * (cols / 32) * R4_BLOCK, (size_t)rb, (size_t)(cols / 32), q8_4);
            bare_dequant_row(TYPE_Q8_0, q8_4 + (size_t)(lr & 3) * (size_t)rb, cols, row_buf);
            rptr = row_buf;
        } else {
            bare_dequant_row(om->type, om->raw + r * rb, cols, row_buf);
            rptr = row_buf;
        }
        int sh_n = (lr >> 2) * 2, r_slot = lr & 3;
        for (int64_t b = 0; b < nb128; b++) {
            const float *wb = rptr + b * 128;
            uint8_t *blk = base + (size_t)b * 544;
            float step = sqrtf(dot_f32(wb, wb, 128) * (1.0f / 128.0f)) * 0.9957f;
            if (!(step > 0.0f)) continue;                   // the group stays zero, scale included
            float inv = 1.0f / step;
            float32x4_t num = vdupq_n_f32(0), den = num, one = vdupq_n_f32(1), half3 = vdupq_n_f32(1.5f);
            for (int j = 0; j < 128; j += 16) {
                int32x4_t q[4];
                for (int i = 0; i < 4; i++) {               // code = how many of -1, 0 and 1 are not above u
                    float32x4_t w = vld1q_f32(wb + j + i * 4), u = vmulq_n_f32(w, inv);
                    uint32x4_t n = vaddq_u32(vaddq_u32(vcgeq_f32(u, one), vcgezq_f32(u)), vcgeq_f32(u, vnegq_f32(one)));
                    q[i] = vnegq_s32(vreinterpretq_s32_u32(n));
                    float32x4_t lv = vsubq_f32(vcvtq_f32_s32(q[i]), half3);
                    num = vfmaq_f32(num, w, lv);
                    den = vfmaq_f32(den, lv, lv);
                }
                uint32_t four[4];                           // 4 columns each, 16 bytes apart
                vst1q_u8((uint8_t *)four, vshlq_u8(low_bytes(q[0], q[1], q[2], q[3]), vdupq_n_s8((int8_t)sh_n)));
                for (int i = 0; i < 4; i++) {
                    uint8_t *at = blk + 32 + (j / 4 + i) * 16 + r_slot * 4;
                    uint32_t old;
                    memcpy(&old, at, 4);
                    old |= four[i];
                    memcpy(at, &old, 4);
                }
            }
            __fp16 dh = (__fp16)(vaddvq_f32(num) / vaddvq_f32(den));    // each |level| >= 0.5: den >= 32
            memcpy(blk + lr * 2, &dh, 2);
        }
    }
    free(tile_buf);
    free(row_buf);
    free(q8_4);
}

static void pack_w4_group_fn(void *ctx, size_t rg) {
    const olr_mat *om = ((const pack_job *)ctx)->om;
    int64_t cols = om->cols, nb = cols / 32;
    size_t rb_q8 = (size_t)nb * 34;
    uint8_t *dst = om->w2 + rg * (size_t)nb * W4_BLOCK;

    if (!om->is_r4 && om->type == TYPE_Q8_0) {
        k_w4_pack(om->raw + rg * 8 * rb_q8, rb_q8, (size_t)nb, dst);
        return;
    }
    uint8_t *q8_8 = malloc(8 * rb_q8);
    if (!q8_8) bare_fail("out of memory", 0, 0);
    if (is_bare_tile(om->type)) {
        int64_t rb = bare_type_row_bytes(om->type, cols);
        int64_t r0 = (int64_t)rg * 8, t0 = r0 & ~31ll;
        float *tile_f = malloc(32 * (size_t)cols * sizeof(float));
        if (!tile_f) bare_fail("out of memory", 0, 0);
        bare_untile(om->type, om->raw + t0 * rb, cols, 32, tile_f);
        for (int lr = 0; lr < 8; lr++)
            k_quant_q8_row(tile_f + ((r0 + lr) & 31) * cols, cols, q8_8 + (size_t)lr * rb_q8);
        free(tile_f);
    } else if (om->is_r4) {
        k_r4_unpack(om->raw + (rg * 2)     * (size_t)nb * R4_BLOCK, rb_q8, (size_t)nb, q8_8);
        k_r4_unpack(om->raw + (rg * 2 + 1) * (size_t)nb * R4_BLOCK, rb_q8, (size_t)nb, q8_8 + 4 * rb_q8);
    } else {
        float *row_f = malloc((size_t)cols * sizeof(float));
        if (!row_f) bare_fail("out of memory", 0, 0);
        int64_t rb = bare_type_row_bytes(om->type, cols);
        for (int lr = 0; lr < 8; lr++) {
            bare_dequant_row(om->type, om->raw + ((int64_t)rg * 8 + lr) * rb, cols, row_f);
            k_quant_q8_row(row_f, cols, q8_8 + (size_t)lr * rb_q8);
        }
        free(row_f);
    }
    k_w4_pack(q8_8, rb_q8, (size_t)nb, dst);
    free(q8_8);
}

static void init_olr_mat(olr_mat *om, const uint8_t *raw, int64_t rows, int64_t cols,
                         int32_t type, int32_t is_r4, int want_olr_w2) {
    memset(om, 0, sizeof *om);
    om->raw = raw;
    om->rows = rows;
    om->cols = cols;
    om->type = type;
    om->is_r4 = is_r4;
    om->fmt = FMT_EXACT;
    if (!raw || rows < 32 || (cols & 31)) return;

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    if (want_olr_w2 && rows >= 64 && (rows & 15) == 0 && (cols & 127) == 0) {
        int64_t ng = rows / 16, nb128 = cols / 128;
        om->w2 = bare_alloc((size_t)ng * (size_t)nb128 * 544);
        om->P16 = bare_alloc((size_t)ng * OLR_K_MAX * 16);
        om->p_scale = bare_alloc(OLR_K_MAX * sizeof(float));
        om->fmt = FMT_OLR_W2;
        pack_job pj = {om};
        dispatch_apply_f((size_t)ng, q, &pj, pack_w2_group_fn);
        return;
    }

    // Outlier-sensitive matrix (O, down, L0, L_{N-1}): zero-copy Q4_0 if already Q4_0, else W4_nt (4.5 bpw)
    if (!is_r4 && type == TYPE_Q4_0 && (rows & 3) == 0) {
        om->fmt = FMT_Q4_RAW;
        return;
    }
    if ((rows & 7) == 0) {
        int64_t ng = rows / 8, nb = cols / 32;
        om->w2 = bare_alloc((size_t)ng * (size_t)nb * W4_BLOCK);
        om->fmt = FMT_W4;
        pack_job pj = {om};
        dispatch_apply_f((size_t)ng, q, &pj, pack_w4_group_fn);
    }
}

static void init_subspace(olr_subspace *sub, int64_t dim) {
    sub->dim = dim;
    sub->k = 0;
    sub->cursor = 0;
    sub->Q = dim > 0 ? bare_alloc((size_t)OLR_K_MAX * (size_t)dim * sizeof(float)) : NULL;
}

// ---- Exact single-token matrix-vector helper (used for tiny GDN alpha/beta and fallback)

static void exact_matvec_1(const uint8_t *raw, int32_t type, int32_t is_r4,
                           int64_t cols, int64_t rows, const float *x,
                           int8_t *hi, float *sc, int8_t *lo, float *out) {
    if (!raw || rows <= 0) return;
    int64_t nb = cols / 32;
    if (!is_r4 && (type == TYPE_Q8_0 || type == TYPE_Q4_0) && (rows & 3) == 0 && (cols & 31) == 0) {
        k_quant_wide(x, (size_t)nb, hi, sc, lo);
        int64_t rb = (type == TYPE_Q8_0 ? 34 : 18) * nb;
        for (int64_t r = 0; r < rows; r += 4) {
            if (type == TYPE_Q8_0)
                k_dot_4x1(raw + r * rb, (size_t)rb, hi, sc, (size_t)nb, out + r, lo);
            else
                k_q4_dot_4x1(raw + r * rb, (size_t)rb, hi, sc, (size_t)nb, out + r, lo);
        }
        return;
    }
    if (is_bare_tile(type)) {
        int64_t rb = bare_type_row_bytes(type, cols);
        float *tile_f = malloc(32 * (size_t)cols * sizeof(float));
        if (!tile_f) bare_fail("out of memory", 0, 0);
        for (int64_t t0 = 0; t0 < rows; t0 += 32) {
            int64_t nr = rows - t0 < 32 ? rows - t0 : 32;
            bare_untile(type, raw + t0 * rb, cols, nr, tile_f);
            for (int64_t i = 0; i < nr; i++) out[t0 + i] = dot_f32(tile_f + i * cols, x, cols);
        }
        free(tile_f);
        return;
    }
    float tmp[cols];
    int64_t rb = bare_type_row_bytes(type, cols);
    for (int64_t r = 0; r < rows; r++) {
        bare_dequant_row(type, raw + r * rb, cols, tmp);
        out[r] = dot_f32(tmp, x, cols);
    }
}

// Parallel exact Q8_0 / Q4_0 / general single-token matvec on the P-core spin pool (for Gemma 4 PLE!)
static void pool_exact_matvec(spec_ctx *sc, const uint8_t *raw, int32_t type,
                              int64_t cols, int64_t rows, const float *x, float *out) {
    int64_t nb = cols / 32;
    if ((type == TYPE_Q8_0 || type == TYPE_Q4_0) && (rows & 3) == 0 && (cols & 31) == 0) {
        int64_t rb = (type == TYPE_Q8_0 ? 34 : 18) * nb;
        for (;;) {
            int64_t r0 = atomic_fetch_add_explicit(&sc->stage_job, 16, memory_order_relaxed);
            if (r0 >= rows) break;
            int64_t r1 = r0 + 16;
            if (r1 > rows) r1 = rows;
            for (int64_t r = r0; r < r1; r += 4) {
                if (type == TYPE_Q8_0)
                    k_dot_4x1(raw + r * rb, (size_t)rb, sc->dq_hi, sc->dq_sc, (size_t)nb, out + r, sc->dq_lo);
                else
                    k_q4_dot_4x1(raw + r * rb, (size_t)rb, sc->dq_hi, sc->dq_sc, (size_t)nb, out + r, sc->dq_lo);
            }
        }
        return;
    }
    int64_t rb = bare_type_row_bytes(type, cols);
    if (is_bare_tile(type)) {
        float *tile_f = malloc(32 * (size_t)cols * sizeof(float));
        if (!tile_f) bare_fail("out of memory", 0, 0);
        for (;;) {
            int64_t t0 = atomic_fetch_add_explicit(&sc->stage_job, 32, memory_order_relaxed);
            if (t0 >= rows) break;
            int64_t nr = rows - t0 < 32 ? rows - t0 : 32;
            bare_untile(type, raw + t0 * rb, cols, nr, tile_f);
            for (int64_t i = 0; i < nr; i++) out[t0 + i] = dot_f32(tile_f + i * cols, x, cols);
        }
        free(tile_f);
        return;
    }
    float tmp[cols];
    for (;;) {
        int64_t r = atomic_fetch_add_explicit(&sc->stage_job, 1, memory_order_relaxed);
        if (r >= rows) break;
        bare_dequant_row(type, raw + r * rb, cols, tmp);
        out[r] = dot_f32(tmp, x, cols);
    }
}

// ---- Exact CPU batched matmul (for read-only OLR calibration)

typedef struct {
    const uint8_t *raw;
    int32_t        type, is_r4;
    int64_t        cols, rows, B, x_stride, y_stride;
    const float   *X;
    const int8_t  *hi;
    const float   *sc;
    const int8_t  *lo;
    float         *Y;
} cal_mm_job;

static void cal_mm_chunk_fn(void *ctx, size_t cid) {
    const cal_mm_job *j = (const cal_mm_job *)ctx;
    int64_t r0 = (int64_t)cid * 16, r1 = r0 + 16;
    if (r1 > j->rows) r1 = j->rows;
    int64_t cols = j->cols, nb = cols / 32, B = j->B;

    if (!j->is_r4 && (j->type == TYPE_Q8_0 || j->type == TYPE_Q4_0) && ((r1 - r0) & 3) == 0 && (cols & 31) == 0) {
        int64_t rb = (j->type == TYPE_Q8_0 ? 34 : 18) * nb;
        for (int64_t r = r0; r < r1; r += 4) {
            const uint8_t *wp = j->raw + r * rb;
            for (int64_t t = 0; t < B; t++) {
                float out4[4];
                if (j->type == TYPE_Q8_0)
                    k_dot_4x1(wp, (size_t)rb, j->hi + t * cols, j->sc + t * nb, (size_t)nb, out4, j->lo + t * cols);
                else
                    k_q4_dot_4x1(wp, (size_t)rb, j->hi + t * cols, j->sc + t * nb, (size_t)nb, out4, j->lo + t * cols);
                float *yt = j->Y + t * j->y_stride + r;
                yt[0] = out4[0]; yt[1] = out4[1]; yt[2] = out4[2]; yt[3] = out4[3];
            }
        }
        return;
    }

    float *row_f = malloc((size_t)cols * sizeof(float));
    if (!row_f) bare_fail("out of memory", 0, 0);
    olr_mat tmp_m;
    memset(&tmp_m, 0, sizeof tmp_m);
    tmp_m.raw = j->raw; tmp_m.cols = cols; tmp_m.rows = j->rows; tmp_m.type = j->type; tmp_m.is_r4 = j->is_r4;
    for (int64_t r = r0; r < r1; r++) {
        dequant_mat_row(&tmp_m, r, row_f);
        for (int64_t t = 0; t < B; t++) j->Y[t * j->y_stride + r] = dot_f32(row_f, j->X + t * j->x_stride, cols);
    }
    free(row_f);
}

static void cal_exact_matmul(const uint8_t *raw, int32_t type, int32_t is_r4,
                             int64_t cols, int64_t rows, int64_t B,
                             const float *X, int64_t x_stride,
                             float *Y, int64_t y_stride) {
    if (!raw || rows <= 0 || B <= 0) return;
    int64_t nb = cols / 32;
    int8_t *hi = NULL, *lo = NULL;
    float *sc = NULL;
    if (!is_r4 && (type == TYPE_Q8_0 || type == TYPE_Q4_0) && (cols & 31) == 0) {
        hi = malloc((size_t)B * (size_t)cols);
        lo = malloc((size_t)B * (size_t)cols);
        sc = malloc((size_t)B * (size_t)nb * sizeof(float));
        if (!hi || !lo || !sc) bare_fail("out of memory", 0, 0);
        for (int64_t t = 0; t < B; t++)
            k_quant_wide(X + t * x_stride, (size_t)nb, hi + t * cols, sc + t * nb, lo + t * cols);
    }
    cal_mm_job job = {raw, type, is_r4, cols, rows, B, x_stride, y_stride, X, hi, sc, lo, Y};
    dispatch_apply_f((size_t)((rows + 15) / 16),
                     dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                     &job, cal_mm_chunk_fn);
    free(hi); free(lo); free(sc);
}

// ---- Exact FP32 Gram-Schmidt subspace update (ZERO extra reads of W!)

static void olr_fit_subspace(olr_subspace *sub, olr_mat *const *mats, float *const *Ys,
                             const int64_t *y_strides, int n_mats,
                             const float *X, int64_t x_stride, int64_t B) {
    if (!sub->Q || B <= 0) return;
    int64_t dim = sub->dim;
    int any = 0;
    for (int m = 0; m < n_mats; m++)
        if (mats[m] && mats[m]->fmt == FMT_OLR_W2 && !mats[m]->alias) any = 1;
    if (!any) return;

    float *P_f32[3] = {NULL, NULL, NULL};
    int64_t max_rows = 0;
    for (int m = 0; m < n_mats; m++) {
        if (!mats[m] || mats[m]->fmt != FMT_OLR_W2 || mats[m]->alias) continue;
        if (mats[m]->rows > max_rows) max_rows = mats[m]->rows;
        P_f32[m] = calloc((size_t)OLR_K_MAX * (size_t)mats[m]->rows, sizeof(float));
        if (!P_f32[m]) bare_fail("out of memory", 0, 0);
        for (int64_t j = 0; j < sub->k; j++) {
            float sc = mats[m]->p_scale[j];
            const int8_t *q16 = mats[m]->P16 + j * 16;      // 16 rows at a time: rows is a multiple of 16
            float *pj = P_f32[m] + j * mats[m]->rows;
            for (int64_t r = 0; r < mats[m]->rows; r += 16, q16 += OLR_K_MAX * 16)
                for (int i = 0; i < 16; i++) pj[r + i] = (float)q16[i] * sc;
        }
    }

    float *r_vec = malloc((size_t)dim * sizeof(float));
    float *p_tmp = malloc((size_t)max_rows * sizeof(float));
    if (!r_vec || !p_tmp) bare_fail("out of memory", 0, 0);

    float alpha[OLR_K_MAX];
    int touched[OLR_K_MAX];
    memset(touched, 0, sizeof touched);

    for (int64_t t = 0; t < B; t++) {
        const float *xt = X + t * x_stride;
        float rho = k_olr_project(sub->Q, sub->k, dim, xt, alpha, r_vec);
        float thresh = sub->k < OLR_K_MAX ? 0.12f : 0.30f;
        if (rho < thresh) continue;
        double n2 = 0.0;
        for (int64_t c = 0; c < dim; c++) n2 += (double)r_vec[c] * (double)r_vec[c];
        if (n2 < 1e-12) continue;
        float inv_nr = (float)(1.0 / sqrt(n2));

        int64_t old_k = sub->k;
        int64_t slot = (sub->k < OLR_K_MAX) ? sub->k++ : (8 + (sub->cursor++ % (OLR_K_MAX - 8)));

        float *qdst = sub->Q + slot * dim;
        for (int64_t c = 0; c < dim; c++) qdst[c] = r_vec[c] * inv_nr;

        for (int m = 0; m < n_mats; m++) {
            if (!P_f32[m]) continue;
            int64_t rows = mats[m]->rows;
            const float *yt = Ys[m] + t * y_strides[m];
            memcpy(p_tmp, yt, (size_t)rows * sizeof(float));
            for (int64_t j = 0; j < old_k; j++) {
                float a = alpha[j];
                if (a == 0.0f) continue;
                const float *pj = P_f32[m] + j * rows;
                for (int64_t r = 0; r < rows; r++) p_tmp[r] -= a * pj[r];
            }
            float *pdst = P_f32[m] + slot * rows;
            for (int64_t r = 0; r < rows; r++) pdst[r] = p_tmp[r] * inv_nr;
        }
        touched[slot] = 1;
    }

    for (int m = 0; m < n_mats; m++) {
        if (!P_f32[m]) continue;
        olr_mat *om = mats[m];
        int64_t rows = om->rows;
        for (int64_t j = 0; j < sub->k; j++) {
            if (!touched[j]) continue;
            const float *pj = P_f32[m] + j * rows;
            float amax = amax_f32(pj, rows);
            float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
            float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            om->p_scale[j] = sc;
            int8_t *q16 = om->P16 + j * 16;
            for (int64_t r = 0; r < rows; r += 16, q16 += OLR_K_MAX * 16)
                vst1q_s8(q16, vaddq_s8(vreinterpretq_s8_u8(codes16(pj + r, 0.0f, inv, -127, 127)), vdupq_n_s8(-127)));
        }
        free(P_f32[m]);
    }
    free(r_vec);
    free(p_tmp);
}

// ---- Exact CPU attention helper for one (head, token)

static void cpu_attend_head(const model *m, const mlayer *ml, const __fp16 *q_head,
                            int64_t head, int64_t abs_pos, float *scores, float *out_head) {
    int64_t vis = abs_pos + 1;
    if (vis > ml->window) vis = ml->window;
    int64_t first_pos = abs_pos - vis + 1;
    int64_t slot0 = first_pos % ml->ring;
    int64_t run1 = ml->ring - slot0;
    if (run1 > vis) run1 = vis;
    int64_t run2 = vis - run1;

    int64_t kv_head = head / (ml->n_head / ml->n_kv);
    int64_t hd = ml->head;
    const __fp16 *kc_base = ml->kc + kv_head * ml->ring * hd;
    const __fp16 *vc_base = ml->vc + kv_head * ml->ring * hd;

    if (hd == 128) {
        k_attn_scores(q_head, kc_base + slot0 * hd, (size_t)run1, scores);
        if (run2 > 0) k_attn_scores(q_head, kc_base, (size_t)run2, scores + run1);
    } else if ((hd & 63) == 0) {
        k_attn_scoresh(q_head, kc_base + slot0 * hd, (size_t)run1, scores, (size_t)hd);
        if (run2 > 0) k_attn_scoresh(q_head, kc_base, (size_t)run2, scores + run1, (size_t)hd);
    } else {
        k_attn_scores_any(q_head, kc_base + slot0 * hd, (size_t)run1, scores, (size_t)hd);
        if (run2 > 0) k_attn_scores_any(q_head, kc_base, (size_t)run2, scores + run1, (size_t)hd);
    }

    if (m->attn_cap > 0.0f) {
        k_scale(scores, (size_t)((vis + 15) & ~15), ml->attn_scale);
        k_softcap(scores, (size_t)((vis + 3) & ~3), m->attn_cap);
        k_softmax(scores, (size_t)vis, 1.0f);
    } else {
        k_softmax(scores, (size_t)vis, ml->attn_scale);
    }

    if (hd == 128 && run2 == 0) {
        k_attn_mix(scores, vc_base + slot0 * hd, (size_t)vis, out_head);
    } else if ((hd & 63) == 0) {
        memset(out_head, 0, (size_t)hd * sizeof(float));
        k_attn_addh(scores, vc_base + slot0 * hd, (size_t)run1, out_head, (size_t)hd);
        if (run2 > 0) k_attn_addh(scores + run1, vc_base, (size_t)run2, out_head, (size_t)hd);
    } else {
        k_attn_mix_any(scores, vc_base + slot0 * hd, (size_t)run1, out_head, (size_t)hd);
        if (run2 > 0) {
            float tmp[hd];
            k_attn_mix_any(scores + run1, vc_base, (size_t)run2, tmp, (size_t)hd);
            k_add(out_head, tmp, (size_t)hd);
        }
    }
}

// ---- Spin-pool WANT_TOP logits pass (shared by fused draft lm_head AND exact verify lm_head!)
//   use_draft_scr = 1: uses 2-bit non-temporal draft screen (fast!), smaller shortlist if greedy
//   use_draft_scr = 0: uses exact e->screen & e->fix (100% bit-identical to bare_finish!)

static void pool_logits_pass(spec_ctx *sc, int tid, const float *x, int use_draft_scr) {
    engine *e = sc->e;
    model  *m = sc->m;
    int64_t n_embd = e->n_embd, nb = n_embd / 32, n_vocab = e->n_vocab;
    int64_t n_blks = (n_vocab + 63) / 64;
    const uint8_t *scr = (use_draft_scr && sc->draft_screen) ? sc->draft_screen : e->screen;
    screen_fix    *fix = (use_draft_scr && sc->draft_fix)    ? sc->draft_fix    : e->fix;
    int bits = (use_draft_scr && sc->draft_screen) ? 2 : m->screen_bits;

    int8_t *hi   = (int8_t *)e->pack;
    float  *svec = (float  *)(e->pack + e->width);
    int8_t *flat = (int8_t *)(e->pack + e->width * 2);
    int8_t *lo   = (int8_t *)(e->pack + e->width * 3);

    if (tid == 0) {
        float *nx = (float *)e->scratch;    // bare_rows4 reads normalized hidden state from e->scratch!
        k_rmsnorm_eps(nx, x, e->out_norm, (size_t)n_embd, m->rms_eps);
        k_quant_wide(nx, (size_t)nb, hi, svec, lo);
        float qscale = 1.0f;
        if (bits == 2) {
            e->bias = k_quant_flat(nx, (size_t)n_embd, flat);
            float amax = amax_f32(nx, n_embd);
            if (amax > 0.0f) qscale = 127.0f / amax;
        }
        screen_fix *saved_fix = e->fix;
        e->fix = fix;
        screen_prepare(e, nx, qscale);
        e->fix = saved_fix;
    }
    pool_barrier(sc);

    // Parallel screen scoring (non-temporal ldnp for W2/W4 -> preserves hot P16_i8 in L2!)
    for (;;) {
        int64_t b0 = atomic_fetch_add_explicit(&sc->stage_job, 16, memory_order_relaxed);
        if (b0 >= n_blks) break;
        int64_t b1 = b0 + 16;
        if (b1 > n_blks) b1 = n_blks;
        for (int64_t blk = b0; blk < b1; blk++) {
            float *out = e->logits + blk * 64;
            if (bits == 2) {
                size_t gbytes = (size_t)(64 + n_embd * 4);
                for (int g = 0; g < 4; g++) {
                    k_w2_dot16_nt(scr + ((size_t)blk * 4 + (size_t)g) * gbytes,
                                  (size_t)n_embd, flat, e->bias, out + g * 16);
                }
            } else {
                size_t gbytes = (size_t)nb * W4_BLOCK;
                for (int g = 0; g < 8; g++) {
                    k_w4_dot8_nt(scr + ((size_t)blk * 8 + (size_t)g) * gbytes,
                                 hi, svec, (size_t)nb, out + g * 8);
                }
            }
            k_screen_fix(out, fix->cols + blk * 1024, fix->y, fix->scale);
            e->blockmax[blk] = k_max64(out);
        }
    }
    pool_barrier(sc);

    if (tid == 0) {
        int32_t rank = (use_draft_scr && sc->draft_greedy) ? 4 : fix->rank;
        float margin = use_draft_scr ? fix->margin * 0.65f : fix->margin;
        e->thresh = k_threshold(e->blockmax, (size_t)n_blks, (size_t)rank) - margin;
    }
    pool_barrier(sc);

    // Parallel exact shortlist rescore
    float thresh = e->thresh;
    int64_t rb = nb * 34;
    for (;;) {
        int64_t b0 = atomic_fetch_add_explicit(&sc->stage_job, 32, memory_order_relaxed);
        if (b0 >= n_blks) break;
        int64_t b1 = b0 + 32;
        if (b1 > n_blks) b1 = n_blks;
        for (int64_t blk = b0; blk < b1; blk++) {
            float *out = e->logits + blk * 64;
            if (e->blockmax[blk] < thresh) {
                for (int i = 0; i < 64; i++) out[i] = -INFINITY;
                continue;
            }
            for (int g = 0; g < 16; g++) {
                float *p = out + g * 4;
                int64_t row = blk * 64 + g * 4;
                float m0 = p[0] > p[1] ? p[0] : p[1];
                float m1 = p[2] > p[3] ? p[2] : p[3];
                if (row >= n_vocab || (m0 > m1 ? m0 : m1) < thresh) {
                    p[0] = p[1] = p[2] = p[3] = -INFINITY;
                } else if (e->rows4) {
                    e->rows4(e, row, p);
                } else {
                    k_dot_4x1(e->output + (size_t)row * (size_t)rb,
                              (size_t)rb, hi, svec, (size_t)nb, p, lo);
                }
            }
        }
    }
    pool_barrier(sc);

    if (tid == 0 && m->cap > 0.0f) k_softcap(e->logits, (size_t)n_vocab, m->cap);
}

// Standalone exact WANT_TOP logits (runs on GCD when no spec_ctx is passed)
void spec_logits(engine *e, const float *x) {
    model *m = (model *)e->arch;
    int64_t n_embd = e->n_embd, nb = n_embd / 32, n_vocab = e->n_vocab, n_blks = (n_vocab + 63) / 64;
    float *nx = (float *)e->scratch;
    k_rmsnorm_eps(nx, x, e->out_norm, (size_t)n_embd, m->rms_eps);
    int8_t *hi   = (int8_t *)e->pack;
    float  *svec = (float  *)(e->pack + e->width);
    int8_t *flat = (int8_t *)(e->pack + e->width * 2);
    int8_t *lo   = (int8_t *)(e->pack + e->width * 3);
    k_quant_wide(nx, (size_t)nb, hi, svec, lo);
    float qscale = 1.0f;
    if (m->screen_bits == 2) {
        e->bias = k_quant_flat(nx, (size_t)n_embd, flat);
        float amax = 0.0f;
        for (int64_t i = 0; i < n_embd; i++) { float a = fabsf(nx[i]); if (a > amax) amax = a; }
        if (amax > 0.0f) qscale = 127.0f / amax;
    }
    screen_prepare(e, nx, qscale);
    for (int64_t blk = 0; blk < n_blks; blk++) {
        float *out = e->logits + blk * 64;
        if (m->screen_bits == 2) {
            size_t gb = (size_t)(64 + n_embd * 4);
            for (int g = 0; g < 4; g++) k_w2_dot16_nt(e->screen + ((size_t)blk * 4 + (size_t)g) * gb, (size_t)n_embd, flat, e->bias, out + g * 16);
        } else {
            size_t gb = (size_t)nb * W4_BLOCK;
            for (int g = 0; g < 8; g++) k_w4_dot8_nt(e->screen + ((size_t)blk * 8 + (size_t)g) * gb, hi, svec, (size_t)nb, out + g * 8);
        }
        k_screen_fix(out, e->fix->cols + blk * 1024, e->fix->y, e->fix->scale);
        e->blockmax[blk] = k_max64(out);
    }
    float thresh = k_threshold(e->blockmax, (size_t)n_blks, (size_t)e->fix->rank) - e->fix->margin;
    int64_t rb = nb * 34;
    for (int64_t blk = 0; blk < n_blks; blk++) {
        float *out = e->logits + blk * 64;
        if (e->blockmax[blk] < thresh) { for (int i = 0; i < 64; i++) out[i] = -INFINITY; continue; }
        for (int g = 0; g < 16; g++) {
            float *p = out + g * 4;
            int64_t row = blk * 64 + g * 4;
            float mx = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
            if (row >= n_vocab || mx < thresh) p[0] = p[1] = p[2] = p[3] = -INFINITY;
            else if (e->rows4) e->rows4(e, row, p);
            else k_dot_4x1(e->output + (size_t)row * (size_t)rb, (size_t)rb, hi, svec, (size_t)nb, p, lo);
        }
    }
    if (m->cap > 0.0f) k_softcap(e->logits, (size_t)n_vocab, m->cap);
}

// ---- Hybrid OLR-W2 + W4_nt + Q4_RAW activation prep & fused work-stealing execution

static void prep_hybrid_inputs(spec_ctx *sc, const olr_subspace *sub, const float *x, int64_t cols,
                               const olr_mat *m0, const olr_mat *m1, const olr_mat *m2) {
    const olr_mat *mats[3] = {m0, m1, m2};
    int need_olr = 0, need_w4 = 0, need_q4 = 0;
    for (int mi = 0; mi < 3; mi++) {
        if (!mats[mi]) continue;
        if (mats[mi]->fmt == FMT_OLR_W2) need_olr = 1;
        else if (mats[mi]->fmt == FMT_W4) need_w4 = 1;
        else if (mats[mi]->fmt == FMT_Q4_RAW) need_q4 = 1;
    }
    if (need_olr && sub && sub->Q) {
        int64_t k = sub->k;
        k_olr_project_fast(sub->Q, k, cols, x, sc->dalpha, sc->dr);
        k_olr_quant_r128(sc->dr, cols / 128, sc->drq, sc->drmeta);
        if (k <= sc->top_m) {
            sc->duse_idx = 0;
            sc->dk_act = k;
            for (int mi = 0; mi < 3; mi++) {
                if (!mats[mi] || mats[mi]->fmt != FMT_OLR_W2) continue;
                for (int64_t j = 0; j < k; j++)
                    sc->dalpha_eff[mi][j] = sc->dalpha[j] * mats[mi]->p_scale[j];
            }
        } else {
            int64_t m_act = sc->top_m;
            float best_val[OLR_K_MAX];
            int32_t best_idx[OLR_K_MAX];
            for (int64_t t = 0; t < m_act; t++) { best_val[t] = -1.0f; best_idx[t] = 0; }
            for (int64_t j = 0; j < k; j++) {
                float av = fabsf(sc->dalpha[j]);
                if (av <= best_val[m_act - 1]) continue;
                int64_t p = m_act - 1;
                while (p > 0 && av > best_val[p - 1]) {
                    best_val[p] = best_val[p - 1]; best_idx[p] = best_idx[p - 1]; p--;
                }
                best_val[p] = av; best_idx[p] = (int32_t)j;
            }
            sc->duse_idx = 1;
            sc->dk_act = m_act;
            for (int64_t t = 0; t < m_act; t++) sc->didx[t] = best_idx[t];
            for (int mi = 0; mi < 3; mi++) {
                if (!mats[mi] || mats[mi]->fmt != FMT_OLR_W2) continue;
                for (int64_t t = 0; t < m_act; t++)
                    sc->dalpha_eff[mi][t] = sc->dalpha[best_idx[t]] * mats[mi]->p_scale[best_idx[t]];
            }
        }
    }
    if (need_q4) {
        k_quant_wide(x, (size_t)(cols / 32), sc->dq_hi, sc->dq_sc, sc->dq_lo);
    } else if (need_w4) {
        k_quant_row(x, (size_t)(cols / 32), sc->dq_hi, sc->dq_sc);
    }
}

// Unified parallel work-stealing across 1, 2, or 3 matrices (handles FMT_OLR_W2, FMT_W4, FMT_Q4_RAW seamlessly!)
static void run_hybrid_fused(spec_ctx *sc,
                             const olr_mat *m0, float *out0,
                             const olr_mat *m1, float *out1,
                             const olr_mat *m2, float *out2) {
    const olr_mat *mats[3] = {m0, m1, m2};
    float *outs[3] = {out0, out1, out2};
    // Unit of work = 16 rows (1 OLR group, 2 W4 groups, or 4 Q4_0 groups)
    int64_t g_cnt[3] = {0, 0, 0};
    for (int mi = 0; mi < 3; mi++) {
        if (!mats[mi] || mats[mi]->fmt == FMT_EXACT) continue;
        g_cnt[mi] = (mats[mi]->rows + 15) / 16;
    }
    int64_t g_off[3] = {0, g_cnt[0], g_cnt[0] + g_cnt[1]};
    int64_t g_tot = g_off[2] + g_cnt[2];
    const int32_t *idx = sc->duse_idx ? sc->didx : NULL;
    int64_t k_act = sc->dk_act;

    for (;;) {
        int64_t g0 = atomic_fetch_add_explicit(&sc->stage_job, 4, memory_order_relaxed);
        if (g0 >= g_tot) break;
        int64_t g1 = g0 + 4;
        if (g1 > g_tot) g1 = g_tot;
        for (int64_t g = g0; g < g1; g++) {
            int mi = (g < g_off[1]) ? 0 : (g < g_off[2] ? 1 : 2);
            int64_t rg = g - g_off[mi];
            const olr_mat *om = mats[mi];
            int64_t r0 = rg * 16;
            int64_t r1 = r0 + 16;
            if (r1 > om->rows) r1 = om->rows;
            if (om->fmt == FMT_OLR_W2) {
                int64_t nb128 = om->cols / 128;
                struct olr_p_desc pd = {
                    om->P16 + (size_t)rg * OLR_K_MAX * 16,
                    sc->dalpha_eff[mi],
                    idx,
                    k_act
                };
                k_olr_w2_dot16_v2(om->w2 + (size_t)rg * (size_t)nb128 * 544,
                                  sc->drq, sc->drmeta, nb128, &pd, outs[mi] + r0);
            } else if (om->fmt == FMT_W4) {
                int64_t nb = om->cols / 32;
                size_t gbytes = (size_t)nb * W4_BLOCK;
                for (int64_t r = r0; r < r1; r += 8) {
                    k_w4_dot8_nt(om->w2 + (size_t)(r / 8) * gbytes,
                                 sc->dq_hi, sc->dq_sc, (size_t)nb, outs[mi] + r);
                }
            } else if (om->fmt == FMT_Q4_RAW) {
                int64_t nb = om->cols / 32;
                size_t rb = (size_t)nb * 18;
                for (int64_t r = r0; r < r1; r += 4) {
                    k_q4_dot_4x1(om->raw + (size_t)r * rb, rb,
                                 sc->dq_hi, sc->dq_sc, (size_t)nb, outs[mi] + r, sc->dq_lo);
                }
            }
        }
    }
}

// ---- Full single-token hybrid OLR-W2 + W4_nt draft forward + FUSED draft lm_head!

static void draft_worker_pass(spec_ctx *sc, int tid) {
    engine *e = sc->e;
    model  *m = sc->m;
    int64_t n_embd = e->n_embd;
    int64_t pos = sc->draft_pos;

    // 1. Token embedding + optional Gemma 4 PLE setup (its projection reads tens of MB: every thread takes rows)
    if (tid == 0) bare_embed_row(e, sc->draft_tok, sc->dx);
    if (m->ple_total > 0) {
        const uint16_t *pf = (const uint16_t *)m->ple_file;
        size_t rb = (size_t)n_embd * 2;
        pool_barrier(sc);
        for (;;) {
            int64_t r0 = atomic_fetch_add_explicit(&sc->stage_job, 64, memory_order_relaxed);
            if (r0 >= m->ple_total) break;
            int64_t r1 = r0 + 64 < m->ple_total ? r0 + 64 : m->ple_total;
            for (int64_t r = r0; r < r1; r += 4)
                k_bf16_dot4(pf + r * n_embd, rb, sc->dx, (size_t)n_embd, sc->dh + r, 1.0f);
        }
        pool_barrier(sc);
    }
    if (tid == 0) {
        if (m->ple_total > 0) {
            int64_t er = bare_type_row_bytes(m->ple_embd_t, m->ple_total);
            bare_dequant_row(m->ple_embd_t, m->ple_embd + (int64_t)sc->draft_tok * er, m->ple_total, sc->dple);
            float tmp[m->ple];
            for (int64_t l = 0; l < e->n_layer; l++) {
                k_rmsnorm_eps(tmp, sc->dh + l * m->ple, m->ple_norm, (size_t)m->ple, m->rms_eps);
                k_mix(sc->dple + l * m->ple, tmp, (size_t)m->ple, m->ple_a, m->ple_b);
            }
        }
        if (m->embd_scale != 1.0f) k_scale(sc->dx, (size_t)n_embd, m->embd_scale);
    }
    pool_barrier(sc);

    // 2. Layer loop
    for (int64_t l = 0; l < e->n_layer; l++) {
        const mlayer *ml = &m->layers[l];
        const olr_layer *ol = &sc->layers[l];

        if (tid == 0) {
            k_rmsnorm_eps(sc->dh, sc->dx, ml->attn_norm, (size_t)n_embd, m->rms_eps);
            if (ml->kind == LAYER_ATTN) {
                const olr_mat *km = ml->own ? &ol->k : NULL;
                const olr_mat *vm = (ml->own && !ol->v.alias) ? &ol->v : NULL;
                prep_hybrid_inputs(sc, &ol->sub[0], sc->dh, n_embd, &ol->q, km, vm);
            } else {
                prep_hybrid_inputs(sc, &ol->sub[0], sc->dh, n_embd, &ol->q, &ol->k, NULL);
            }
        }
        pool_barrier(sc);

        if (ml->kind == LAYER_ATTN) {
            int64_t hd = ml->head, nh = ml->n_head, nkv = ml->n_kv;
            int64_t qd = hd * nh, kvd = hd * nkv;
            int64_t q_rows = (ml->flags & MLF_ATTN_GATE) ? qd * 2 : qd;
            float *q_out = sc->dh2, *k_out = sc->da, *v_out = sc->da + kvd;
            const olr_mat *km = ml->own ? &ol->k : NULL;
            const olr_mat *vm = (ml->own && !ol->v.alias) ? &ol->v : NULL;
            run_hybrid_fused(sc, &ol->q, q_out, km, k_out, vm, v_out);
            if (tid == 0) {
                if (ol->q.fmt == FMT_EXACT)
                    exact_matvec_1(ol->q.raw, ol->q.type, ol->q.is_r4, n_embd, q_rows,
                                   sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, q_out);
                if (ml->own && ol->k.fmt == FMT_EXACT)
                    exact_matvec_1(ol->k.raw, ol->k.type, ol->k.is_r4, n_embd, kvd,
                                   sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, k_out);
                if (ml->own && !ol->v.alias && ol->v.fmt == FMT_EXACT)
                    exact_matvec_1(ol->v.raw, ol->v.type, ol->v.is_r4, n_embd, kvd,
                                   sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, v_out);
            }
            pool_barrier(sc);

            if (tid == 0) {
                if (ml->own && ol->v.alias) memcpy(v_out, k_out, (size_t)kvd * sizeof(float));
                if (ml->q_bias) k_add(q_out, ml->q_bias, (size_t)q_rows);
                int64_t q_stride = (ml->flags & MLF_ATTN_GATE) ? hd * 2 : hd;
                const float *rope_row = ml->rope + pos * ml->rot;
                float htmp[hd];
                for (int64_t h = 0; h < nh; h++) {
                    const float *src = q_out + h * q_stride;
                    if (ml->q_norm) k_rmsnorm_eps(htmp, src, ml->q_norm, (size_t)hd, m->rms_eps);
                    else memcpy(htmp, src, (size_t)hd * sizeof(float));
                    if (m->rope_type) k_rope_interleaved(htmp, rope_row, (size_t)ml->rot);
                    else k_rope_any(htmp, rope_row, (size_t)ml->rot);
                    k_to_f16(sc->dqh + h * hd, htmp, (size_t)hd);
                }
                if (ml->own) {
                    if (ml->k_bias) k_add(k_out, ml->k_bias, (size_t)kvd);
                    if (ml->v_bias) k_add(v_out, ml->v_bias, (size_t)kvd);
                    int64_t slot = pos % ml->ring;
                    for (int64_t h = 0; h < nkv; h++) {
                        const float *ks = k_out + h * hd;
                        if (ml->k_norm) k_rmsnorm_eps(htmp, ks, ml->k_norm, (size_t)hd, m->rms_eps);
                        else memcpy(htmp, ks, (size_t)hd * sizeof(float));
                        if (m->rope_type) k_rope_interleaved(htmp, rope_row, (size_t)ml->rot);
                        else k_rope_any(htmp, rope_row, (size_t)ml->rot);
                        k_to_f16(ml->kc + (h * ml->ring + slot) * hd, htmp, (size_t)hd);

                        const float *vs = v_out + h * hd;
                        if (ml->flags & MLF_V_NORM) {
                            k_rmsnorm_eps(htmp, vs, NULL, (size_t)hd, m->rms_eps);
                            k_to_f16(ml->vc + (h * ml->ring + slot) * hd, htmp, (size_t)hd);
                        } else {
                            k_to_f16(ml->vc + (h * ml->ring + slot) * hd, vs, (size_t)hd);
                        }
                    }
                }
            }
            pool_barrier(sc);

            // Parallel Attention across heads -> dh
            for (;;) {
                int64_t h = atomic_fetch_add_explicit(&sc->stage_job, 1, memory_order_relaxed);
                if (h >= nh) break;
                float *oh = sc->dh + h * hd;
                cpu_attend_head(m, ml, sc->dqh + h * hd, h, pos,
                                sc->dattn_sc + (size_t)tid * (size_t)sc->dattn_stride, oh);
                if (ml->flags & MLF_ATTN_GATE)
                    k_sigmoid_mul(oh, q_out + (h * 2 + 1) * hd, (size_t)hd);
            }
            pool_barrier(sc);

            // O projection (W4_nt or Q4_RAW) -> dy
            if (tid == 0) prep_hybrid_inputs(sc, NULL, sc->dh, qd, &ol->o, NULL, NULL);
            pool_barrier(sc);
            if (ol->o.fmt != FMT_EXACT) run_hybrid_fused(sc, &ol->o, sc->dy, NULL, NULL, NULL, NULL);
            else if (tid == 0) exact_matvec_1(ol->o.raw, ol->o.type, ol->o.is_r4, qd, n_embd,
                                              sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, sc->dy);
            pool_barrier(sc);
            if (tid == 0 && ml->o_bias) k_add(sc->dy, ml->o_bias, (size_t)n_embd);
        } else {
            // ==== GDN Layer (Qwen3.5) ====
            int64_t ch = m->gdn_ch, inner = m->gdn_inner, kh = m->gdn_kh, vh = m->gdn_vh;
            float *qkv_out = sc->dh2, *z_out = sc->da;
            run_hybrid_fused(sc, &ol->q, qkv_out, &ol->k, z_out, NULL, NULL);
            if (tid == 0) {
                if (ol->q.fmt == FMT_EXACT) exact_matvec_1(ol->q.raw, ol->q.type, ol->q.is_r4, n_embd, ch,
                                                           sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, qkv_out);
                if (ol->k.fmt == FMT_EXACT) exact_matvec_1(ol->k.raw, ol->k.type, ol->k.is_r4, n_embd, inner,
                                                           sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, z_out);
                float ab[vh * 2];
                exact_matvec_1(ml->v, ml->types[MB_V], 0, n_embd, vh,
                               sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, ab);
                exact_matvec_1(ml->ple_gate, ml->types[MB_PLE_GATE], 0, n_embd, vh,
                               sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, ab + vh);
                qwen35_gates(ab, sc->dgb, vh, ml->k_norm, ml->ple_post);
            }
            pool_barrier(sc);

            if (tid == 0) {
                float *cbase = m->conv + ml->index * 3 * ch;
                float *c0 = cbase, *c1 = cbase + ch, *c2 = cbase + 2 * ch;
                k_conv4(c0, c1, c2, qkv_out, ml->q_norm, (size_t)ch, sc->dh);
                memmove(c0, c1, (size_t)(2 * ch) * sizeof(float));
                memcpy(c2, qkv_out, (size_t)ch * sizeof(float));
                k_swiglu(sc->dh, m->ones, (size_t)ch);
                for (int64_t h = 0; h < kh * 2; h++) k_l2norm(sc->dh + h * GDN_DIM);
            }
            pool_barrier(sc);

            for (;;) {
                int64_t h = atomic_fetch_add_explicit(&sc->stage_job, 1, memory_order_relaxed);
                if (h >= vh) break;
                int64_t kh_i = h % kh;
                float *st = m->state + (ml->index * vh + h) * (GDN_DIM * GDN_DIM);
                const float *qh = sc->dh + kh_i * GDN_DIM;
                const float *kh_p = sc->dh + (kh + kh_i) * GDN_DIM;
                float *vh_p = sc->dh + (2 * kh + h) * GDN_DIM;
                k_delta(st, qh, kh_p, vh_p, sc->dgb + h, vh, 0, 1);
                float nrm[GDN_DIM];
                k_rmsnorm_eps(nrm, vh_p, ml->gdn_norm, GDN_DIM, m->rms_eps);
                k_swiglu(z_out + h * GDN_DIM, nrm, GDN_DIM);
            }
            pool_barrier(sc);

            if (tid == 0) prep_hybrid_inputs(sc, NULL, z_out, inner, &ol->o, NULL, NULL);
            pool_barrier(sc);
            if (ol->o.fmt != FMT_EXACT) run_hybrid_fused(sc, &ol->o, sc->dy, NULL, NULL, NULL, NULL);
            else if (tid == 0) exact_matvec_1(ol->o.raw, ol->o.type, ol->o.is_r4, inner, n_embd,
                                              z_out, sc->dq_hi, sc->dq_sc, sc->dq_lo, sc->dy);
            pool_barrier(sc);
        }

        // Post-attention residual merge + ffn_norm + OLR-W2 / W4 input prep for gate & up
        if (tid == 0) {
            if (ml->attn_post) k_add_norm(sc->dx, sc->dy, ml->attn_post, (size_t)n_embd, 1.0f);
            else k_add(sc->dx, sc->dy, (size_t)n_embd);
            k_rmsnorm_eps(sc->dh, sc->dx, ml->ffn_norm, (size_t)n_embd, m->rms_eps);
            prep_hybrid_inputs(sc, &ol->sub[1], sc->dh, n_embd, &ol->gate, &ol->up, NULL);
        }
        pool_barrier(sc);

        int64_t ff = ml->ff;
        run_hybrid_fused(sc, &ol->gate, sc->dh2, &ol->up, sc->da, NULL, NULL);
        if (tid == 0) {
            if (ol->gate.fmt == FMT_EXACT) exact_matvec_1(ol->gate.raw, ol->gate.type, ol->gate.is_r4, n_embd, ff,
                                                          sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, sc->dh2);
            if (ol->up.fmt == FMT_EXACT) exact_matvec_1(ol->up.raw, ol->up.type, ol->up.is_r4, n_embd, ff,
                                                        sc->dh, sc->dq_hi, sc->dq_sc, sc->dq_lo, sc->da);
        }
        pool_barrier(sc);

        // SwiGLU / GeGLU + W4_nt / Q4_RAW input prep for down
        if (tid == 0) {
            if (m->act == ACT_GEGLU) k_geglu(sc->dh2, sc->da, (size_t)ff);
            else k_swiglu(sc->dh2, sc->da, (size_t)ff);
            prep_hybrid_inputs(sc, NULL, sc->dh2, ff, &ol->down, NULL, NULL);
        }
        pool_barrier(sc);

        if (ol->down.fmt != FMT_EXACT) run_hybrid_fused(sc, &ol->down, sc->dy, NULL, NULL, NULL, NULL);
        else if (tid == 0) exact_matvec_1(ol->down.raw, ol->down.type, ol->down.is_r4, ff, n_embd,
                                          sc->dh2, sc->dq_hi, sc->dq_sc, sc->dq_lo, sc->dy);
        pool_barrier(sc);

        // Post-FFN residual merge + parallelized Gemma 4 PLE + layer scale
        if (m->ple > 0) {
            if (tid == 0) {
                if (ml->ffn_post) k_add_norm(sc->dx, sc->dy, ml->ffn_post, (size_t)n_embd, 1.0f);
                else k_add(sc->dx, sc->dy, (size_t)n_embd);
                k_quant_wide(sc->dx, (size_t)(n_embd / 32), sc->dq_hi, sc->dq_sc, sc->dq_lo);
            }
            pool_barrier(sc);
            pool_exact_matvec(sc, ml->ple_gate, ml->types[MB_PLE_GATE], n_embd, m->ple, sc->dx, sc->dh);
            pool_barrier(sc);
            if (tid == 0) {
                k_geglu(sc->dh, sc->dple + l * m->ple, (size_t)m->ple);
                k_quant_wide(sc->dh, (size_t)(m->ple / 32), sc->dq_hi, sc->dq_sc, sc->dq_lo);
            }
            pool_barrier(sc);
            pool_exact_matvec(sc, ml->ple_proj, ml->types[MB_PLE_PROJ], m->ple, n_embd, sc->dh, sc->dy);
            pool_barrier(sc);
            if (tid == 0) {
                if (ml->ple_post) k_add_norm(sc->dx, sc->dy, ml->ple_post, (size_t)n_embd, ml->scale);
                else {
                    k_add(sc->dx, sc->dy, (size_t)n_embd);
                    if (ml->scale != 1.0f) k_scale(sc->dx, (size_t)n_embd, ml->scale);
                }
            }
            pool_barrier(sc);
        } else {
            if (tid == 0) {
                if (ml->ffn_post) k_add_norm(sc->dx, sc->dy, ml->ffn_post, (size_t)n_embd, ml->scale);
                else {
                    k_add(sc->dx, sc->dy, (size_t)n_embd);
                    if (ml->scale != 1.0f) k_scale(sc->dx, (size_t)n_embd, ml->scale);
                }
            }
            pool_barrier(sc);
        }
    }

    // 3. Fused fast draft lm_head (zero extra semaphore wakeup!)
    pool_logits_pass(sc, tid, sc->dx, 1);
}

static void *pool_worker_main(void *arg) {
    struct { spec_ctx *sc; int tid; } *p = arg;
    spec_ctx *sc = p->sc;
    int tid = p->tid;
    free(p);

    for (;;) {
        dispatch_semaphore_wait(sc->sem_wake, DISPATCH_TIME_FOREVER);
        int cmd = atomic_load_explicit(&sc->pool_cmd, memory_order_acquire);
        if (cmd == POOL_EXIT) break;
        if (cmd == POOL_DRAFT) draft_worker_pass(sc, tid);
        else if (cmd == POOL_LOGITS) pool_logits_pass(sc, tid, sc->logits_x, 0);
        if (atomic_fetch_add_explicit(&sc->done_cnt, 1, memory_order_acq_rel) + 1 == sc->n_thr - 1)
            dispatch_semaphore_signal(sc->sem_done);
    }
    return NULL;
}

static void pool_run(spec_ctx *sc, int cmd) {
    atomic_store_explicit(&sc->bar_arrived, 0, memory_order_relaxed);
    atomic_store_explicit(&sc->stage_job, 0, memory_order_relaxed);
    atomic_store_explicit(&sc->done_cnt, 0, memory_order_relaxed);
    atomic_store_explicit(&sc->pool_cmd, cmd, memory_order_release);
    for (int i = 1; i < sc->n_thr; i++) dispatch_semaphore_signal(sc->sem_wake);
    if (cmd == POOL_DRAFT) draft_worker_pass(sc, 0);
    else if (cmd == POOL_LOGITS) pool_logits_pass(sc, 0, sc->logits_x, 0);
    if (sc->n_thr > 1) dispatch_semaphore_wait(sc->sem_done, DISPATCH_TIME_FOREVER);
}

static void spec_draft_forward_and_logits(spec_ctx *sc, int32_t tok, int64_t pos, int greedy) {
    sc->draft_tok = tok;
    sc->draft_pos = pos;
    sc->draft_greedy = greedy;
    pool_run(sc, POOL_DRAFT);
}

// Zero-copy verify logits + distribution build: operates directly in-place on GPU unified-memory screen buffer
// GX_SCR_CPU[tok_idx] (eliminates 1 MB memcpy per verified token on Qwen3.5/Gemma 4!), then restores e->logits.
static void build_dist(engine *e, const sampling *how, const int32_t *seen, int64_t n_seen,
                       const int32_t *hist, int64_t n_hist, uint32_t *pen_mark, uint32_t pen_stamp,
                       int use_pen, token_dist *out);

static void spec_verify_dist(spec_ctx *sc, const float *x, int64_t tok_idx,
                             const sampling *how, const int32_t *seen, int64_t n_seen,
                             const int32_t *hist, int64_t n_hist, uint32_t *pen_mark, uint32_t pen_stamp,
                             int use_pen, token_dist *out) {
    engine *e = sc->e;
    model  *m = sc->m;
    if (sc->use_gpu) {
        float *scr = (float *)model_gpu_screen_scores(tok_idx);
        if (scr) {
            float *saved = e->logits;
            e->logits = scr;
            bare_finish(e, x, WANT_TOP);
            if (m->cap > 0.0f) k_softcap(e->logits, (size_t)e->n_vocab, m->cap);
            build_dist(e, how, seen, n_seen, hist, n_hist, pen_mark, pen_stamp, use_pen, out);
            e->logits = saved;
            return;
        }
    }
    sc->logits_x = x;
    pool_run(sc, POOL_LOGITS);
    build_dist(e, how, seen, n_seen, hist, n_hist, pen_mark, pen_stamp, use_pen, out);
}

// ---- Exact SWA KV ring-buffer backup / restore

static void swa_save_slots(spec_ctx *sc, int64_t pos, int64_t count) {
    if (!sc->swa_k_bak || pos + count - 1 < sc->swa_min_ring) return;
    const model *m = sc->m;
    const engine *e = sc->e;
    for (int64_t j = 0; j < count; j++) {
        __fp16 *dk = sc->swa_k_bak + j * sc->swa_slot_elems;
        __fp16 *dv = sc->swa_v_bak + j * sc->swa_slot_elems;
        for (int64_t l = 0; l < e->n_layer; l++) {
            const mlayer *ml = &m->layers[l];
            if (ml->kind != LAYER_ATTN || !ml->own || ml->ring >= e->n_ctx) continue;
            int64_t slot = (pos + j) % ml->ring;
            for (int64_t h = 0; h < ml->n_kv; h++) {
                memcpy(dk, ml->kc + (h * ml->ring + slot) * ml->head, (size_t)ml->head * 2);
                memcpy(dv, ml->vc + (h * ml->ring + slot) * ml->head, (size_t)ml->head * 2);
                dk += ml->head; dv += ml->head;
            }
        }
    }
}

static void swa_restore_slots(spec_ctx *sc, int64_t pos, int64_t start_j, int64_t count) {
    if (!sc->swa_k_bak || pos + count - 1 < sc->swa_min_ring) return;
    const model *m = sc->m;
    const engine *e = sc->e;
    for (int64_t j = start_j; j < count; j++) {
        const __fp16 *sk = sc->swa_k_bak + j * sc->swa_slot_elems;
        const __fp16 *sv = sc->swa_v_bak + j * sc->swa_slot_elems;
        for (int64_t l = 0; l < e->n_layer; l++) {
            const mlayer *ml = &m->layers[l];
            if (ml->kind != LAYER_ATTN || !ml->own || ml->ring >= e->n_ctx) continue;
            int64_t slot = (pos + j) % ml->ring;
            for (int64_t h = 0; h < ml->n_kv; h++) {
                memcpy(ml->kc + (h * ml->ring + slot) * ml->head, sk, (size_t)ml->head * 2);
                memcpy(ml->vc + (h * ml->ring + slot) * ml->head, sv, (size_t)ml->head * 2);
                sk += ml->head; sv += ml->head;
            }
        }
    }
}

// ---- Exact read-only calibration (only 2 subspaces/layer: attn_in & ffn_in -> fast & zero mutation!)

static void spec_calibrate_range(spec_ctx *sc, const int32_t *ctoks, int64_t B, int64_t pos0) {
    engine *e = sc->e;
    model  *m = sc->m;
    if (B <= 0) return;
    int64_t n_embd = e->n_embd, width = e->width;

    float *c_state = m->n_rec > 0 ? calloc(1, sc->gdn_state_bytes) : NULL;
    float *c_conv  = m->n_rec > 0 ? calloc(1, sc->gdn_conv_bytes)  : NULL;
    float *X    = calloc((size_t)B * (size_t)n_embd, sizeof(float));
    float *Y    = calloc((size_t)B * (size_t)n_embd, sizeof(float));
    float *Xin  = calloc((size_t)B * (size_t)width,  sizeof(float));
    float *O1   = calloc((size_t)B * (size_t)width,  sizeof(float));
    float *O2   = calloc((size_t)B * (size_t)width,  sizeof(float));
    float *O3   = calloc((size_t)B * (size_t)width,  sizeof(float));
    float *pleb = m->ple_total > 0 ? calloc((size_t)B * (size_t)m->ple_total, sizeof(float)) : NULL;
    float *scores = malloc((size_t)(e->n_ctx + 16) * sizeof(float));
    if (!X || !Y || !Xin || !O1 || !O2 || !O3 || !scores ||
        (m->n_rec > 0 && (!c_state || !c_conv)) || (m->ple_total > 0 && !pleb))
        bare_fail("out of memory", 0, 0);

    for (int64_t t = 0; t < B; t++) {
        float *xt = X + t * n_embd;
        bare_embed_row(e, ctoks[t], xt);
        if (m->ple_total > 0) {
            const uint16_t *pf = (const uint16_t *)m->ple_file;
            size_t rb = (size_t)n_embd * 2;
            for (int64_t r = 0; r < m->ple_total; r += 4)
                k_bf16_dot4(pf + r * n_embd, rb, xt, (size_t)n_embd, O1 + r, 1.0f);
            int64_t er = bare_type_row_bytes(m->ple_embd_t, m->ple_total);
            float *pt = pleb + t * m->ple_total;
            bare_dequant_row(m->ple_embd_t, m->ple_embd + (int64_t)ctoks[t] * er, m->ple_total, pt);
            float tmp[m->ple];
            for (int64_t l = 0; l < e->n_layer; l++) {
                k_rmsnorm_eps(tmp, O1 + l * m->ple, m->ple_norm, (size_t)m->ple, m->rms_eps);
                k_mix(pt + l * m->ple, tmp, (size_t)m->ple, m->ple_a, m->ple_b);
            }
        }
        if (m->embd_scale != 1.0f) k_scale(xt, (size_t)n_embd, m->embd_scale);
    }

    // Stop at layer n_layer - 1 (last layer uses W4, no OLR-W2 subspace needed!)
    int64_t last_olr = e->n_layer - 1;
    while (last_olr > 0 && sc->layers[last_olr].gate.fmt != FMT_OLR_W2 && sc->layers[last_olr].q.fmt != FMT_OLR_W2)
        last_olr--;

    for (int64_t l = 0; l <= last_olr; l++) {
        const mlayer *ml = &m->layers[l];
        olr_layer *ol = &sc->layers[l];

        for (int64_t t = 0; t < B; t++)
            k_rmsnorm_eps(Xin + t * width, X + t * n_embd, ml->attn_norm, (size_t)n_embd, m->rms_eps);

        if (ml->kind == LAYER_ATTN) {
            int64_t hd = ml->head, nh = ml->n_head, nkv = ml->n_kv;
            int64_t qd = hd * nh, kvd = hd * nkv;
            int64_t q_rows = (ml->flags & MLF_ATTN_GATE) ? qd * 2 : qd;

            cal_exact_matmul(ol->q.raw, ol->q.type, ol->q.is_r4, n_embd, q_rows, B, Xin, width, O1, width);
            if (ml->own && (ol->k.fmt == FMT_OLR_W2 || ol->v.fmt == FMT_OLR_W2)) {
                cal_exact_matmul(ol->k.raw, ol->k.type, ol->k.is_r4, n_embd, kvd, B, Xin, width, O2, width);
                if (!ol->v.alias)
                    cal_exact_matmul(ol->v.raw, ol->v.type, ol->v.is_r4, n_embd, kvd, B, Xin, width, O3, width);
            }
            olr_mat *amats[3] = {&ol->q, ml->own ? &ol->k : NULL, (ml->own && !ol->v.alias) ? &ol->v : NULL};
            float   *ays[3]   = {O1, O2, O3};
            int64_t  astr[3]  = {width, width, width};
            olr_fit_subspace(&ol->sub[0], amats, ays, astr, 3, Xin, width, B);

            int64_t q_stride = (ml->flags & MLF_ATTN_GATE) ? hd * 2 : hd;
            float htmp[hd];
            __fp16 q16[hd];
            for (int64_t t = 0; t < B; t++) {
                float *qt = O1 + t * width;
                if (ml->q_bias) k_add(qt, ml->q_bias, (size_t)q_rows);
                int64_t abs_p = pos0 + t;
                const float *rope_row = ml->rope + abs_p * ml->rot;
                float *oin = Xin + t * width;
                for (int64_t h = 0; h < nh; h++) {
                    const float *src = qt + h * q_stride;
                    if (ml->q_norm) k_rmsnorm_eps(htmp, src, ml->q_norm, (size_t)hd, m->rms_eps);
                    else memcpy(htmp, src, (size_t)hd * sizeof(float));
                    if (m->rope_type) k_rope_interleaved(htmp, rope_row, (size_t)ml->rot);
                    else k_rope_any(htmp, rope_row, (size_t)ml->rot);
                    k_to_f16(q16, htmp, (size_t)hd);
                    cpu_attend_head(m, ml, q16, h, abs_p, scores, oin + h * hd);
                    if (ml->flags & MLF_ATTN_GATE)
                        k_sigmoid_mul(oin + h * hd, qt + (h * 2 + 1) * hd, (size_t)hd);
                }
            }
            cal_exact_matmul(ol->o.raw, ol->o.type, ol->o.is_r4, qd, n_embd, B, Xin, width, Y, n_embd);
            if (ml->o_bias) for (int64_t t = 0; t < B; t++) k_add(Y + t * n_embd, ml->o_bias, (size_t)n_embd);
        } else {
            int64_t ch = m->gdn_ch, inner = m->gdn_inner, kh = m->gdn_kh, vh = m->gdn_vh;
            cal_exact_matmul(ol->q.raw, ol->q.type, ol->q.is_r4, n_embd, ch, B, Xin, width, O1, width);
            cal_exact_matmul(ol->k.raw, ol->k.type, ol->k.is_r4, n_embd, inner, B, Xin, width, O2, width);
            olr_mat *gmats[2] = {&ol->q, &ol->k};
            float   *gys[2]   = {O1, O2};
            int64_t  gstr[2]  = {width, width};
            olr_fit_subspace(&ol->sub[0], gmats, gys, gstr, 2, Xin, width, B);

            float *cbase = c_conv + ml->index * 3 * ch;
            float *c0 = cbase, *c1 = cbase + ch, *c2 = cbase + 2 * ch;
            float ab[vh * 2], gb[vh * 2];
            for (int64_t t = 0; t < B; t++) {
                exact_matvec_1(ml->v, ml->types[MB_V], 0, n_embd, vh,
                               Xin + t * width, sc->dq_hi, sc->dq_sc, sc->dq_lo, ab);
                exact_matvec_1(ml->ple_gate, ml->types[MB_PLE_GATE], 0, n_embd, vh,
                               Xin + t * width, sc->dq_hi, sc->dq_sc, sc->dq_lo, ab + vh);
                qwen35_gates(ab, gb, vh, ml->k_norm, ml->ple_post);
                float *qt = O1 + t * width, *cv = O3 + t * width;
                k_conv4(c0, c1, c2, qt, ml->q_norm, (size_t)ch, cv);
                memmove(c0, c1, (size_t)(2 * ch) * sizeof(float));
                memcpy(c2, qt, (size_t)ch * sizeof(float));
                k_swiglu(cv, m->ones, (size_t)ch);
                for (int64_t h = 0; h < kh * 2; h++) k_l2norm(cv + h * GDN_DIM);
                float *zt = O2 + t * width;
                for (int64_t h = 0; h < vh; h++) {
                    int64_t kh_i = h % kh;
                    float *st = c_state + (ml->index * vh + h) * (GDN_DIM * GDN_DIM);
                    float *vh_p = cv + (2 * kh + h) * GDN_DIM;
                    k_delta(st, cv + kh_i * GDN_DIM, cv + (kh + kh_i) * GDN_DIM, vh_p, gb + h, vh, 0, 1);
                    float nrm[GDN_DIM];
                    k_rmsnorm_eps(nrm, vh_p, ml->gdn_norm, GDN_DIM, m->rms_eps);
                    k_swiglu(zt + h * GDN_DIM, nrm, GDN_DIM);
                }
            }
            cal_exact_matmul(ol->o.raw, ol->o.type, ol->o.is_r4, inner, n_embd, B, O2, width, Y, n_embd);
        }

        for (int64_t t = 0; t < B; t++) {
            float *xt = X + t * n_embd, *yt = Y + t * n_embd;
            if (ml->attn_post) k_add_norm(xt, yt, ml->attn_post, (size_t)n_embd, 1.0f);
            else k_add(xt, yt, (size_t)n_embd);
            k_rmsnorm_eps(Xin + t * width, xt, ml->ffn_norm, (size_t)n_embd, m->rms_eps);
        }
        int64_t ff = ml->ff;
        cal_exact_matmul(ol->gate.raw, ol->gate.type, ol->gate.is_r4, n_embd, ff, B, Xin, width, O1, width);
        cal_exact_matmul(ol->up.raw,   ol->up.type,   ol->up.is_r4,   n_embd, ff, B, Xin, width, O2, width);
        olr_mat *fmats[2] = {&ol->gate, &ol->up};
        float   *fys[2]   = {O1, O2};
        int64_t  fstr[2]  = {width, width};
        olr_fit_subspace(&ol->sub[1], fmats, fys, fstr, 2, Xin, width, B);

        if (l == last_olr) break;

        for (int64_t t = 0; t < B; t++) {
            if (m->act == ACT_GEGLU) k_geglu(O1 + t * width, O2 + t * width, (size_t)ff);
            else k_swiglu(O1 + t * width, O2 + t * width, (size_t)ff);
        }
        cal_exact_matmul(ol->down.raw, ol->down.type, ol->down.is_r4, ff, n_embd, B, O1, width, Y, n_embd);

        for (int64_t t = 0; t < B; t++) {
            float *xt = X + t * n_embd, *yt = Y + t * n_embd;
            if (m->ple > 0) {
                if (ml->ffn_post) k_add_norm(xt, yt, ml->ffn_post, (size_t)n_embd, 1.0f);
                else k_add(xt, yt, (size_t)n_embd);
                float ph[m->ple];
                exact_matvec_1(ml->ple_gate, ml->types[MB_PLE_GATE], 0, n_embd, m->ple,
                               xt, sc->dq_hi, sc->dq_sc, sc->dq_lo, ph);
                k_geglu(ph, pleb + t * m->ple_total + l * m->ple, (size_t)m->ple);
                exact_matvec_1(ml->ple_proj, ml->types[MB_PLE_PROJ], 0, m->ple, n_embd,
                               ph, sc->dq_hi, sc->dq_sc, sc->dq_lo, yt);
                if (ml->ple_post) k_add_norm(xt, yt, ml->ple_post, (size_t)n_embd, ml->scale);
                else {
                    k_add(xt, yt, (size_t)n_embd);
                    if (ml->scale != 1.0f) k_scale(xt, (size_t)n_embd, ml->scale);
                }
            } else {
                if (ml->ffn_post) k_add_norm(xt, yt, ml->ffn_post, (size_t)n_embd, ml->scale);
                else {
                    k_add(xt, yt, (size_t)n_embd);
                    if (ml->scale != 1.0f) k_scale(xt, (size_t)n_embd, ml->scale);
                }
            }
        }
    }

    free(c_state); free(c_conv);
    free(X); free(Y); free(Xin); free(O1); free(O2); free(O3);
    free(pleb); free(scores);
}

void spec_calibrate(spec_ctx *sc, const int32_t *tokens, int64_t n) {
    if (sc->draft_e) {
        for (int64_t i = 0; i < n; i += MAX_BATCH) {
            int64_t b = n - i < MAX_BATCH ? n - i : MAX_BATCH;
            model_forward(sc->draft_e, tokens + i, b, i, WANT_NONE);
        }
        return;
    }
    if (sc->gpu_draft || sc->bp4_self_draft) return;
    int64_t B = n < OLR_K_MAX ? n : OLR_K_MAX;
    spec_calibrate_range(sc, tokens + (n - B), B, n - B);
}

// ---- Exact filtered distribution builder (100% identical to bare_penalties + bare_sample!)

static void build_dist(engine *e, const sampling *s,
                       const int32_t *seen, int64_t n_seen,
                       const int32_t *hist, int64_t n_hist,
                       uint32_t *pen_mark, uint32_t stamp, int use_pen,
                       token_dist *out) {
    if (use_pen) bare_penalties(e, s, hist, n_hist, pen_mark, stamp);
    float *logits = e->logits;
    if (s->presence != 0.0f) {
        for (int64_t i = 0; i < n_seen; i++) logits[seen[i]] -= s->presence;
    }
    if (s->temp <= 0.0f) {
        out->ids[0] = (int32_t)k_argmax(logits, (size_t)e->n_vocab);
        out->probs[0] = 1.0f;
        out->n = 1;
        return;
    }
    int K = s->top_k;
    if (K < 1) K = 1;
    if (K > TOP_K_MAX) K = TOP_K_MAX;
    float vals[TOP_K_MAX];
    int32_t ids[TOP_K_MAX];
    for (int i = 0; i < TOP_K_MAX; i++) { vals[i] = -INFINITY; ids[i] = 0; }
    float worst = -INFINITY;
    int64_t nv = e->n_vocab;
    for (int64_t v = 0; v < nv;) {              // 32 at a time: nearly all are -inf or too low
        int64_t end = v + 32 < nv ? v + 32 : nv;
        if (end - v == 32 && !(max32_f32(logits + v) > worst)) { v = end; continue; }
        for (; v < end; v++) {
            float lv = logits[v];
            if (lv <= worst) continue;
            int p = K - 1;
            while (p > 0 && lv > vals[p - 1]) {
                vals[p] = vals[p - 1]; ids[p] = ids[p - 1]; p--;
            }
            vals[p] = lv; ids[p] = (int32_t)v; worst = vals[K - 1];
        }
    }
    k_softmax(vals, (size_t)K, 1.0f / s->temp);
    float min_thr = s->min_p * vals[0];
    float sum = 0.0f;
    int keep = 0;
    while (keep < K) {
        float pv = vals[keep];
        if (keep > 0 && pv < min_thr) break;
        sum += pv;
        keep++;
        if (sum >= s->top_p) break;
    }
    float inv = sum > 0.0f ? 1.0f / sum : 1.0f;
    for (int i = 0; i < keep; i++) {
        out->ids[i] = ids[i];
        out->probs[i] = vals[i] * inv;
    }
    out->n = keep;
}

static int32_t sample_dist(const token_dist *d, float r) {
    if (d->n <= 1) return d->ids[0];
    float acc = r;
    for (int i = 0; i < d->n; i++) {
        acc -= d->probs[i];
        if (acc < 0.0f) return d->ids[i];
    }
    return d->ids[0];
}

static float lookup_prob(const token_dist *d, int32_t id) {
    for (int i = 0; i < d->n; i++) if (d->ids[i] == id) return d->probs[i];
    return 0.0f;
}

static int32_t sample_residual(const token_dist *p, const token_dist *q, float r) {
    float res[TOP_K_MAX];
    float sum = 0.0f;
    for (int i = 0; i < p->n; i++) {
        float d = p->probs[i] - lookup_prob(q, p->ids[i]);
        if (d < 0.0f) d = 0.0f;
        res[i] = d;
        sum += d;
    }
    if (sum <= 0.0f) return p->ids[0];
    float acc = r * sum;
    for (int i = 0; i < p->n; i++) {
        acc -= res[i];
        if (acc < 0.0f) return p->ids[i];
    }
    return p->ids[0];
}

static const float *target_verify_forward(spec_ctx *sc, const int32_t *toks, int64_t n, int64_t pos, int64_t want) {
    if (sc->use_gpu) {
        if (!model_forward_gpu(sc->e, toks, n, pos, want))
            bare_fail("the GPU reported an error; try --cpu", 0, 0);
        return model_gpu_x();
    } else {
        model_forward(sc->e, toks, n, pos, want);
        return sc->e->x;
    }
}

// ---- Quantizers for Q2_K (2.625 bpw) & Q3_K (3.44 bpw)
// Exact bit-for-bit match to src/gpu/formats.h

static void quant_q2_k_row(const float *src, int64_t cols, uint8_t *dst) {
    int64_t nsb = cols / 256;
    for (int64_t sb = 0; sb < nsb; sb++) {
        const float *x = src + sb * 256;
        uint8_t *w = dst + sb * 84;
        memset(w, 0, 84);
        float scales[16], mins[16];
        float max_s = 0.0f, max_m = 0.0f;
        for (int k = 0; k < 16; k++) {
            float32x4x4_t v = vld1q_f32_x4(x + k * 16);
            float lo = vminvq_f32(vminq_f32(vminq_f32(v.val[0], v.val[1]), vminq_f32(v.val[2], v.val[3])));
            float hi = vmaxvq_f32(vmaxq_f32(vmaxq_f32(v.val[0], v.val[1]), vmaxq_f32(v.val[2], v.val[3])));
            float mn = lo < 0.0f ? -lo : 0.0f;
            float sc = (hi + mn) * (1.0f / 3.0f);
            scales[k] = sc;
            mins[k] = mn;
            if (sc > max_s) max_s = sc;
            if (mn > max_m) max_m = mn;
        }
        float d  = max_s > 0.0f ? max_s / 15.0f : 0.0f;
        float dm = max_m > 0.0f ? max_m / 15.0f : 0.0f;
        float id  = d  > 0.0f ? 1.0f / d  : 0.0f;
        float idm = dm > 0.0f ? 1.0f / dm : 0.0f;
        __fp16 dh = (__fp16)d, dmh = (__fp16)dm;
        memcpy(w + 80, &dh, 2);
        memcpy(w + 82, &dmh, 2);
        for (int k = 0; k < 16; k++) {
            int ls = (int)lrintf(scales[k] * id);  if (ls < 0) ls = 0; if (ls > 15) ls = 15;
            int lm = (int)lrintf(mins[k]   * idm); if (lm < 0) lm = 0; if (lm > 15) lm = 15;
            w[k] = (uint8_t)(ls | (lm << 4));
            float dl = (float)dh * (float)ls;
            float ml = (float)dmh * (float)lm;
            float idl = dl > 0.0f ? 1.0f / dl : 0.0f;
            int c = k >> 3, j = (k >> 1) & 3, h = k & 1, sh = j * 2;
            uint8_t *qp = w + 16 + c * 32 + h * 16;
            uint8x16_t q = codes16(x + k * 16, ml, idl, 0, 3);
            vst1q_u8(qp, vorrq_u8(vld1q_u8(qp), vshlq_u8(q, vdupq_n_s8((int8_t)sh))));
        }
    }
}

static void quant_q3_k_row(const float *src, int64_t cols, uint8_t *dst) {
    int64_t nsb = cols / 256;
    for (int64_t sb = 0; sb < nsb; sb++) {
        const float *x = src + sb * 256;
        uint8_t *w = dst + sb * 110;
        memset(w, 0, 110);
        float scales[16];
        float max_abs_s = 0.0f;
        for (int k = 0; k < 16; k++) {
            float ext = extreme_f32(x + k * 16, 16);
            // Map extreme value to -4 so [-4..+3] fits with zero clipping!
            float sc = ext != 0.0f ? ext * -0.25f : 0.0f;
            scales[k] = sc;
            if (fabsf(sc) > max_abs_s) max_abs_s = fabsf(sc);
        }
        float d = max_abs_s > 0.0f ? max_abs_s / 31.0f : 0.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        __fp16 dh = (__fp16)d;
        memcpy(w + 108, &dh, 2);

        uint32_t aux[4] = {0, 0, 0, 0};
        for (int k = 0; k < 16; k++) {
            int qs = (int)lrintf(scales[k] * id);
            if (qs < -32) qs = -32; if (qs > 31) qs = 31;
            uint32_t u = (uint32_t)(qs + 32);
            aux[k >> 2] |= (u << ((k & 3) * 8));

            float dl = (float)dh * (float)qs;
            float idl = dl != 0.0f ? 1.0f / dl : 0.0f;
            int c = k >> 3, j = (k >> 1) & 3, h = k & 1, sh = j * 2;
            uint8_t hm = (uint8_t)(1u << (c * 4 + j));
            uint8_t *qp = w + 32 + c * 32 + h * 16;
            uint8_t *hp = w + h * 16;
            uint8x16_t q = codes16(x + k * 16, 0.0f, idl, -4, 3);      // from 0: two low bits and a high one
            uint8x16_t low = vshlq_u8(vandq_u8(q, vdupq_n_u8(3)), vdupq_n_s8((int8_t)sh));
            uint8x16_t high = vandq_u8(vcgeq_u8(q, vdupq_n_u8(4)), vdupq_n_u8(hm));
            vst1q_u8(qp, vorrq_u8(vld1q_u8(qp), low));
            vst1q_u8(hp, vorrq_u8(vld1q_u8(hp), high));
        }
        // Pack 4 x uint32 aux -> 12 bytes (u0, u1, u2) matching gpu.metal Q3_K layout!
        uint32_t u0 = (aux[0] & 0x0f0f0f0fu) | ((aux[2] & 0x0f0f0f0fu) << 4);
        uint32_t u1 = (aux[1] & 0x0f0f0f0fu) | ((aux[3] & 0x0f0f0f0fu) << 4);
        uint32_t u2 = ((aux[0] >> 4) & 0x03030303u)
                    | (((aux[1] >> 4) & 0x03030303u) << 2)
                    | (((aux[2] >> 4) & 0x03030303u) << 4)
                    | (((aux[3] >> 4) & 0x03030303u) << 6);
        memcpy(w + 96,  &u0, 4);
        memcpy(w + 100, &u1, 4);
        memcpy(w + 104, &u2, 4);
    }
}

// ---- Parallel Q2_K / Q3_K / Q4_0 / Q8_0 packer for self-drafting on the GPU

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    int64_t        cols, rows;
    int32_t        src_type, dst_type, is_r4;
} q4_pack_job;

static void q4_pack_rows_fn(void *ctx, size_t ci) {
    const q4_pack_job *j = (const q4_pack_job *)ctx;
    int64_t r0 = (int64_t)ci * 16, r1 = r0 + 16;
    if (r1 > j->rows) r1 = j->rows;
    int64_t cols = j->cols, nb = cols / 32;
    size_t dst_rb = (size_t)bare_type_row_bytes(j->dst_type, cols);
    size_t src_rb = j->is_r4 ? (size_t)nb * 34 : (size_t)bare_type_row_bytes(j->src_type, cols);
    int is_tile = is_bare_tile(j->src_type);
    float *tile_f = is_tile ? malloc(32 * (size_t)cols * sizeof(float)) : NULL;
    float *row_f = is_tile ? NULL : malloc((size_t)cols * sizeof(float));
    uint8_t *q8_4 = j->is_r4 ? malloc(4 * src_rb) : NULL;
    if ((is_tile && !tile_f) || (!is_tile && !row_f) || (j->is_r4 && !q8_4)) bare_fail("out of memory", 0, 0);
    if (is_tile) {
        int64_t t0 = r0 & ~31ll;
        bare_untile(j->src_type, j->src + (size_t)t0 * src_rb, cols, 32, tile_f);
    }
    for (int64_t r = r0; r < r1; r++) {
        const float *rf;
        if (is_tile) {
            rf = tile_f + (r & 31) * cols;
        } else if (j->is_r4) {
            if ((r & 3) == 0) k_r4_unpack(j->src + (size_t)(r / 4) * (size_t)nb * R4_BLOCK, src_rb, (size_t)nb, q8_4);
            bare_dequant_row(TYPE_Q8_0, q8_4 + (size_t)(r & 3) * src_rb, cols, row_f);
            rf = row_f;
        } else {
            bare_dequant_row(j->src_type, j->src + (size_t)r * src_rb, cols, row_f);
            rf = row_f;
        }
        uint8_t *d = j->dst + (size_t)r * dst_rb;
        if (j->dst_type == TYPE_Q2_K) quant_q2_k_row(rf, cols, d);
        else if (j->dst_type == TYPE_Q3_K) quant_q3_k_row(rf, cols, d);
        else if (j->dst_type == TYPE_Q4_0) k_quant_q4_row(rf, cols, d);
        else k_quant_q8_row(rf, cols, d);
    }
    free(tile_f);
    free(row_f);
    free(q8_4);
}

// ---- Parallel fused G4 packer (576 B per 32x32 block: 32 half scales + 4x32 uint32 nibbles)
// Uses 5-step least-squares MSE scale refinement directly on Q8_0 rows for maximum 4-bit acceptance!

#define G4_BLOCK_BYTES 576

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    int64_t        cols, rows;
    int32_t        src_type, is_r4;
} g4_pack_job;

static void g4_pack_group32_fn(void *ctx, size_t g32) {
    const g4_pack_job *j = (const g4_pack_job *)ctx;
    int64_t cols = j->cols, nb = cols / 32;
    size_t src_rb = j->is_r4 ? (size_t)nb * 34 : (size_t)bare_type_row_bytes(j->src_type, cols);
    uint8_t *dst_grp = j->dst + g32 * (size_t)nb * G4_BLOCK_BYTES;
    float row_f[32];
    uint8_t *q8_4 = j->is_r4 ? malloc(4 * src_rb) : NULL;
    int is_tile = is_bare_tile(j->src_type);
    float *tile_f = is_tile ? malloc(32 * (size_t)cols * sizeof(float)) : NULL;
    float *full_row = (!is_tile && j->src_type != TYPE_Q8_0 && !j->is_r4) ? malloc((size_t)cols * sizeof(float)) : NULL;
    if ((j->is_r4 && !q8_4) || (is_tile && !tile_f) || (!is_tile && j->src_type != TYPE_Q8_0 && !j->is_r4 && !full_row)) bare_fail("out of memory", 0, 0);
    if (is_tile) bare_untile(j->src_type, j->src + g32 * 32 * src_rb, cols, 32, tile_f);

    for (int64_t r = 0; r < 32; r++) {
        int64_t row = (int64_t)g32 * 32 + r;
        const uint8_t *q8_row = NULL;
        const float *rf = NULL;
        if (is_tile) {
            rf = tile_f + r * cols;
        } else if (j->is_r4) {
            if ((r & 3) == 0) k_r4_unpack(j->src + (size_t)(row / 4) * (size_t)nb * R4_BLOCK, src_rb, (size_t)nb, q8_4);
            q8_row = q8_4 + (size_t)(r & 3) * src_rb;
        } else if (j->src_type == TYPE_Q8_0) {
            q8_row = j->src + (size_t)row * src_rb;
        } else {
            bare_dequant_row(j->src_type, j->src + (size_t)row * src_rb, cols, full_row);
            rf = full_row;
        }

        for (int64_t b = 0; b < nb; b++) {
            if (q8_row) {
                const uint8_t *bp = q8_row + (size_t)b * 34;
                __fp16 dh; memcpy(&dh, bp, 2);
                float d = (float)dh;
                const int8_t *qs = (const int8_t *)(bp + 2);
                for (int i = 0; i < 32; i++) row_f[i] = (float)qs[i] * d;
            } else {
                memcpy(row_f, rf + b * 32, sizeof row_f);
            }
            float ext = extreme_f32(row_f, 32);

            uint8_t *blk = dst_grp + (size_t)b * G4_BLOCK_BYTES;
            __fp16 *scales = (__fp16 *)blk;
            uint32_t *codes = (uint32_t *)(blk + 64);

            if (ext == 0.0f) {
                scales[r] = (__fp16)0.0f;
                for (int k = 0; k < 4; k++) codes[k * 32 + r] = 0x88888888u;
                continue;
            }

            // 5-step least-squares MSE scale refinement (same principle as k_w4_pack!)
            float inv0 = -8.0f / ext;
            float best_inv = inv0, best_score = -1.0f, best_sc = ext * (-0.125f);
            float inv = inv0;
            for (int step = 0; step < 5; step++) {
                float32x4_t vx[2] = {vdupq_n_f32(0), vdupq_n_f32(0)}, vc[2] = {vx[0], vx[0]};
                for (int i = 0; i < 8; i++) {
                    float32x4_t w = vld1q_f32(row_f + i * 4), q = vrndnq_f32(vmulq_n_f32(w, inv));
                    q = vminq_f32(vmaxq_f32(q, vdupq_n_f32(-8.0f)), vdupq_n_f32(7.0f));
                    vx[i & 1] = vfmaq_f32(vx[i & 1], q, w);
                    vc[i & 1] = vfmaq_f32(vc[i & 1], q, q);
                }
                float cx = vaddvq_f32(vaddq_f32(vx[0], vx[1])), cc = vaddvq_f32(vaddq_f32(vc[0], vc[1]));
                if (cc > 0.0f) {
                    float score = (cx * cx) / cc;
                    if (score > best_score) {
                        best_score = score;
                        best_inv = inv;
                        best_sc = cx / cc;
                    }
                }
                inv *= 1.07f;
            }
            scales[r] = (__fp16)best_sc;
            for (int k = 0; k < 4; k += 2) {                // a word: columns 0-3 in the low nibbles, 4-7 in the high
                uint32x4_t q = vreinterpretq_u32_u8(codes16(row_f + k * 8, 0.0f, best_inv, -8, 7));
                uint8x16_t low = vreinterpretq_u8_u32(vuzp1q_u32(q, q)), high = vreinterpretq_u8_u32(vuzp2q_u32(q, q));
                uint32x4_t word = vreinterpretq_u32_u8(vsliq_n_u8(low, high, 4));
                codes[k * 32 + r] = vgetq_lane_u32(word, 0);
                codes[(k + 1) * 32 + r] = vgetq_lane_u32(word, 1);
            }
        }
    }
    free(q8_4);
    free(tile_f);
    free(full_row);
}

static uint64_t align256(uint64_t v) { return (v + 255) & ~(uint64_t)255; }

// Fused Mode 1 / Mode 2 G4 GPU self-drafting (Qwen3-0.6B-Q8_0, Gemma 4 E2B Q8_0):
//   - 128B-coalesced 4.5-bpw G4 with 5-step MSE scale refinement on all QKV/O/gate/up/down
//   - Zero Mode 0 fences, reuses exact zero-copy G8 PLE + W2/W4 screen
static int init_gpu_g4_draft(spec_ctx *sc) {
    engine *e = sc->e;
    model  *m = sc->m;
    int64_t embd = e->n_embd;
    int32_t is_r4 = (e->layers_r4 == e->layers) ? 1 : 0;

    mlayer *offs = calloc((size_t)e->n_layer, sizeof(mlayer));
    if (!offs) bare_fail("out of memory", 0, 0);
    uint64_t cur = 0;

    #define G4_BYTES(c, r) ((uint64_t)((r) / 32) * (uint64_t)((c) / 32) * G4_BLOCK_BYTES)
    // Note: Q, K, V MUST be strictly contiguous (no padding between them) for fused qkv_g4 / project_g4!
    #define RES_G4_CONTIG(slot_ptr, c, r) do { \
        offs[l].slot_ptr = (const uint8_t *)(uintptr_t)(cur + 1); \
        cur += G4_BYTES((c), (r)); \
    } while (0)

    for (int64_t l = 0; l < e->n_layer; l++) {
        const mlayer *ml = &m->layers[l];
        memcpy(offs[l].types, ml->types, sizeof ml->types);
        int64_t qd = ml->head * ml->n_head, kvd = ml->head * ml->n_kv;
        cur = align256(cur);
        RES_G4_CONTIG(q, embd, qd);
        if (ml->own) {
            RES_G4_CONTIG(k, embd, kvd);
            if (ml->flags & MLF_K_IS_V) {
                offs[l].v = offs[l].k;
            } else {
                RES_G4_CONTIG(v, embd, kvd);
            }
        }
        cur = align256(cur);
        RES_G4_CONTIG(o, qd, embd);
        cur = align256(cur);
        RES_G4_CONTIG(gate, embd, ml->ff);
        cur = align256(cur);
        RES_G4_CONTIG(up, embd, ml->ff);
        cur = align256(cur);
        RES_G4_CONTIG(down, ml->ff, embd);
    }
    cur = align256(cur);
    int64_t scr_off = -1;
    uint8_t *w2_scr_tmp = NULL;
    size_t w2_scr_bytes = 0;
    if (m->screen_bits == 4) {
        w2_scr_tmp = bare_pack_screen(e->output, e->out_type, embd, e->n_vocab, 2);
        w2_scr_bytes = (size_t)(((e->n_vocab + 63) & ~63) / 16) * (size_t)(64 + embd * 4);
        scr_off = (int64_t)cur;
        cur = align256(cur + (uint64_t)w2_scr_bytes);
    }
    #undef G4_BYTES
    #undef RES_G4_CONTIG

    size_t total_bytes = (size_t)((cur + 16383) & ~(uint64_t)16383);
    uint8_t *buf = bare_alloc(total_bytes);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    #define FILL_G4(src_ptr, off_ptr, c, r, stype) do { \
        if (offs[l].off_ptr) { \
            uint64_t off = (uint64_t)(uintptr_t)(offs[l].off_ptr) - 1; \
            g4_pack_job job = {(src_ptr), buf + off, (c), (r), (stype), is_r4}; \
            dispatch_apply_f((size_t)((r) / 32), q, &job, g4_pack_group32_fn); \
        } \
    } while (0)

    for (int64_t l = 0; l < e->n_layer; l++) {
        const mlayer *ml = &m->layers[l];
        int64_t qd = ml->head * ml->n_head, kvd = ml->head * ml->n_kv;
        FILL_G4(ml->q, q, embd, qd, ml->types[MB_Q]);
        if (ml->own) {
            FILL_G4(ml->k, k, embd, kvd, ml->types[MB_K]);
            if (!(ml->flags & MLF_K_IS_V))
                FILL_G4(ml->v, v, embd, kvd, ml->types[MB_V]);
        }
        FILL_G4(ml->o,    o,    qd,     embd,   ml->types[MB_O]);
        FILL_G4(ml->gate, gate, embd,   ml->ff, ml->types[MB_GATE]);
        FILL_G4(ml->up,   up,   embd,   ml->ff, ml->types[MB_UP]);
        FILL_G4(ml->down, down, ml->ff, embd,   ml->types[MB_DOWN]);
    }
    #undef FILL_G4

    screen_fix *scr_fix = NULL;
    if (scr_off >= 0 && w2_scr_tmp) {
        memcpy(buf + scr_off, w2_scr_tmp, w2_scr_bytes);
        munmap(w2_scr_tmp, (w2_scr_bytes + 16383) & ~(size_t)16383);
        engine tmp_e = *e;
        tmp_e.screen = buf + scr_off;
        scr_fix = screen_measure(&tmp_e, 2);
        for (int64_t j = 0; j < embd; j++) scr_fix->loss[j] *= 0.25f;
        scr_fix->rank = e->fix->rank;
        sc->draft_fix = scr_fix;
    }

    int64_t ok = model_gpu_attach_draft(e, buf, total_bytes, offs, -1, scr_off, scr_fix);
    if (ok) model_gpu_set_draft_g4(1);
    free(offs);
    return ok != 0;
}

static int init_gpu_q4_draft(spec_ctx *sc) {
    engine *e = sc->e;
    model  *m = sc->m;
    int64_t embd = e->n_embd;
    int32_t is_r4 = (e->layers_r4 == e->layers) ? 1 : 0;
    int is_q8_target = (model_gpu_mode() != 0);

    // Choose draft quant per matrix:
    //   - On Q8_0 models (Mode 2): Q3_K (3.44 bpw, group-16!) on smooth middle Q/K/V/gate/up,
    //     Q4_0 on outlier-sensitive O/down & boundary layers L0/L_{N-1}.
    //   - On Q4_0 models (Mode 0): Q2_K (2.625 bpw) on smooth middle Q/K/V/gate/up,
    //     zero-copy Q4_0/Q4_1 on O/down/L0/L_{N-1}.
    int32_t body_t = is_q8_target ? TYPE_Q3_K : TYPE_Q2_K;

    mlayer *offs = calloc((size_t)e->n_layer, sizeof(mlayer));
    if (!offs) bare_fail("out of memory", 0, 0);
    uint64_t cur = 0;

    #define PICK_T(c, prefer_small) (((prefer_small) && ((c) % 256 == 0)) ? body_t : TYPE_Q4_0)
    #define RESERVE_MAT(slot_ptr, slot_idx, c, r, dtype) do { \
        offs[l].slot_ptr = (const uint8_t *)(uintptr_t)(cur + 1); \
        offs[l].types[slot_idx] = (uint8_t)(dtype); \
        cur = align256(cur + (uint64_t)bare_type_row_bytes((dtype), (c)) * (uint64_t)(r)); \
    } while (0)

    for (int64_t l = 0; l < e->n_layer; l++) {
        const mlayer *ml = &m->layers[l];
        memcpy(offs[l].types, ml->types, sizeof ml->types);
        int mid = (l > 0 && l + 1 < e->n_layer);
        if (ml->kind == LAYER_ATTN) {
            int64_t qd = ml->head * ml->n_head, kvd = ml->head * ml->n_kv;
            int64_t qr = (ml->flags & MLF_ATTN_GATE) ? qd * 2 : qd;
            int32_t t_qkv = PICK_T(embd, mid);
            int32_t t_o   = is_q8_target ? TYPE_Q4_0 : ((mid && (qd % 256 == 0) && bare_type_row_bytes(ml->types[MB_O], 256) > 144) ? TYPE_Q3_K : -1);
            if (is_q8_target || t_qkv != ml->types[MB_Q]) RESERVE_MAT(q, MB_Q, embd, qr, t_qkv);
            if (ml->own) {
                if (is_q8_target || t_qkv != ml->types[MB_K]) RESERVE_MAT(k, MB_K, embd, kvd, t_qkv);
                if (ml->flags & MLF_K_IS_V) {
                    offs[l].v = offs[l].k;
                    offs[l].types[MB_V] = offs[l].types[MB_K];
                } else if (is_q8_target || t_qkv != ml->types[MB_V]) {
                    RESERVE_MAT(v, MB_V, embd, kvd, t_qkv);
                }
            }
            if (t_o >= 0) RESERVE_MAT(o, MB_O, qd, embd, t_o);
        } else {
            int32_t t_qkv = PICK_T(embd, mid);
            int32_t t_o   = is_q8_target ? TYPE_Q4_0 : ((mid && (m->gdn_inner % 256 == 0) && bare_type_row_bytes(ml->types[MB_O], 256) > 144) ? TYPE_Q3_K : -1);
            if (is_q8_target || t_qkv != ml->types[MB_Q]) RESERVE_MAT(q, MB_Q, embd, m->gdn_ch, t_qkv);
            if (is_q8_target || t_qkv != ml->types[MB_K]) RESERVE_MAT(k, MB_K, embd, m->gdn_inner, t_qkv);
            if (t_o >= 0) RESERVE_MAT(o, MB_O, m->gdn_inner, embd, t_o);
        }
        int32_t t_gu = PICK_T(embd, mid);
        int32_t t_dn = is_q8_target ? TYPE_Q4_0 : ((mid && (ml->ff % 256 == 0) && bare_type_row_bytes(ml->types[MB_DOWN], 256) > 144) ? TYPE_Q3_K : -1);
        if (is_q8_target || t_gu != ml->types[MB_GATE]) RESERVE_MAT(gate, MB_GATE, embd, ml->ff, t_gu);
        if (is_q8_target || t_gu != ml->types[MB_UP])   RESERVE_MAT(up,   MB_UP,   embd, ml->ff, t_gu);
        if (t_dn >= 0) RESERVE_MAT(down, MB_DOWN, ml->ff, embd, t_dn);
        if (m->ple > 0 && is_q8_target) {
            RESERVE_MAT(ple_gate, MB_PLE_GATE, embd, m->ple, TYPE_Q8_0);
            RESERVE_MAT(ple_proj, MB_PLE_PROJ, m->ple, embd, TYPE_Q8_0);
        }
    }
    int64_t ple_proj_off = -1;
    if (m->ple_total > 0 && m->ple_file && is_q8_target) {
        ple_proj_off = (int64_t)cur;
        cur = align256(cur + (uint64_t)bare_type_row_bytes(TYPE_Q8_0, embd) * (uint64_t)m->ple_total);
    }
    // Fast 2-bit W2 GPU draft screen with tightened draft_fix (2.5 sigma -> ~0.2 ms bare_finish!)
    int64_t scr_off = -1;
    uint8_t *w2_scr_tmp = NULL;
    size_t w2_scr_bytes = 0;
    if (m->screen_bits == 4) {
        w2_scr_tmp = bare_pack_screen(e->output, e->out_type, embd, e->n_vocab, 2);
        w2_scr_bytes = (size_t)(((e->n_vocab + 63) & ~63) / 16) * (size_t)(64 + embd * 4);
        scr_off = (int64_t)cur;
        cur = align256(cur + (uint64_t)w2_scr_bytes);
    }
    #undef PICK_T
    #undef RESERVE_MAT

    size_t total_bytes = (size_t)((cur + 16383) & ~(uint64_t)16383);
    uint8_t *buf = bare_alloc(total_bytes);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    #define FILL_MAT(src_ptr, off_ptr, c, r, stype, dtype, r4f) do { \
        if (offs[l].off_ptr) { \
            uint64_t off = (uint64_t)(uintptr_t)(offs[l].off_ptr) - 1; \
            q4_pack_job job = {(src_ptr), buf + off, (c), (r), (stype), (dtype), (r4f)}; \
            dispatch_apply_f((size_t)(((r) + 15) / 16), q, &job, q4_pack_rows_fn); \
        } \
    } while (0)

    for (int64_t l = 0; l < e->n_layer; l++) {
        const mlayer *ml = &m->layers[l];
        if (ml->kind == LAYER_ATTN) {
            int64_t qd = ml->head * ml->n_head, kvd = ml->head * ml->n_kv;
            int64_t qr = (ml->flags & MLF_ATTN_GATE) ? qd * 2 : qd;
            FILL_MAT(ml->q, q, embd, qr, ml->types[MB_Q], offs[l].types[MB_Q], is_r4);
            if (ml->own) {
                FILL_MAT(ml->k, k, embd, kvd, ml->types[MB_K], offs[l].types[MB_K], is_r4);
                if (!(ml->flags & MLF_K_IS_V))
                    FILL_MAT(ml->v, v, embd, kvd, ml->types[MB_V], offs[l].types[MB_V], is_r4);
            }
            FILL_MAT(ml->o, o, qd, embd, ml->types[MB_O], offs[l].types[MB_O], is_r4);
        } else {
            FILL_MAT(ml->q, q, embd, m->gdn_ch, ml->types[MB_Q], offs[l].types[MB_Q], is_r4);
            FILL_MAT(ml->k, k, embd, m->gdn_inner, ml->types[MB_K], offs[l].types[MB_K], is_r4);
            FILL_MAT(ml->o, o, m->gdn_inner, embd, ml->types[MB_O], offs[l].types[MB_O], is_r4);
        }
        FILL_MAT(ml->gate, gate, embd, ml->ff, ml->types[MB_GATE], offs[l].types[MB_GATE], is_r4);
        FILL_MAT(ml->up,   up,   embd, ml->ff, ml->types[MB_UP],   offs[l].types[MB_UP],   is_r4);
        FILL_MAT(ml->down, down, ml->ff, embd, ml->types[MB_DOWN], offs[l].types[MB_DOWN], is_r4);
        if (m->ple > 0 && is_q8_target) {
            FILL_MAT(ml->ple_gate, ple_gate, embd, m->ple, ml->types[MB_PLE_GATE], TYPE_Q8_0, 0);
            FILL_MAT(ml->ple_proj, ple_proj, m->ple, embd, ml->types[MB_PLE_PROJ], TYPE_Q8_0, 0);
        }
    }
    if (ple_proj_off >= 0) {
        q4_pack_job job = {m->ple_file, buf + ple_proj_off, embd, m->ple_total, (int32_t)m->ple_file_t, TYPE_Q8_0, 0};
        dispatch_apply_f((size_t)((m->ple_total + 15) / 16), q, &job, q4_pack_rows_fn);
    }
    #undef FILL_MAT

    screen_fix *scr_fix = NULL;
    if (scr_off >= 0 && w2_scr_tmp) {
        memcpy(buf + scr_off, w2_scr_tmp, w2_scr_bytes);
        munmap(w2_scr_tmp, (w2_scr_bytes + 16383) & ~(size_t)16383);
        engine tmp_e = *e;
        tmp_e.screen = buf + scr_off;
        scr_fix = screen_measure(&tmp_e, 2);
        // Draft screen only needs ~2.5 sigma (target verify always uses full 5.0 sigma exact screen!)
        for (int64_t j = 0; j < embd; j++) scr_fix->loss[j] *= 0.25f;
        scr_fix->rank = e->fix->rank;
        sc->draft_fix = scr_fix;
    }

    int64_t ok = model_gpu_attach_draft(e, buf, total_bytes, offs, ple_proj_off, scr_off, scr_fix);
    free(offs);
    return ok != 0;
}

// ---- Draft-model SWA helpers (universal for any SWA draft model, e.g. Gemma 4)

static void swa_save_model(const model *m, int64_t n_layer, int64_t n_ctx, int64_t min_ring, int64_t slot_elems,
                           __fp16 *k_bak, __fp16 *v_bak, int64_t pos, int64_t count) {
    if (!slot_elems || pos + count <= min_ring) return;
    for (int64_t s = 0; s < count; s++) {
        __fp16 *dk = k_bak + s * slot_elems, *dv = v_bak + s * slot_elems;
        for (int64_t l = 0; l < n_layer; l++) {
            const mlayer *ml = &m->layers[l];
            if (ml->kind != LAYER_ATTN || !ml->own || ml->ring >= n_ctx) continue;
            int64_t slot = (pos + s) % ml->ring;
            for (int64_t h = 0; h < ml->n_kv; h++) {
                memcpy(dk, ml->kc + (h * ml->ring + slot) * ml->head, (size_t)ml->head * 2);
                memcpy(dv, ml->vc + (h * ml->ring + slot) * ml->head, (size_t)ml->head * 2);
                dk += ml->head; dv += ml->head;
            }
        }
    }
}

static void swa_restore_model(const model *m, int64_t n_layer, int64_t n_ctx, int64_t min_ring, int64_t slot_elems,
                              const __fp16 *k_bak, const __fp16 *v_bak, int64_t pos, int64_t from, int64_t count) {
    if (!slot_elems || pos + count <= min_ring) return;
    for (int64_t s = from; s < count; s++) {
        const __fp16 *sk = k_bak + s * slot_elems, *sv = v_bak + s * slot_elems;
        for (int64_t l = 0; l < n_layer; l++) {
            const mlayer *ml = &m->layers[l];
            if (ml->kind != LAYER_ATTN || !ml->own || ml->ring >= n_ctx) continue;
            int64_t slot = (pos + s) % ml->ring;
            for (int64_t h = 0; h < ml->n_kv; h++) {
                memcpy(ml->kc + (h * ml->ring + slot) * ml->head, sk, (size_t)ml->head * 2);
                memcpy(ml->vc + (h * ml->ring + slot) * ml->head, sv, (size_t)ml->head * 2);
                sk += ml->head; sv += ml->head;
            }
        }
    }
}

// Fast NEON top-1 vs top-2 logit margin for greedy confidence early-stopping (ignores best_id).
static float greedy_top2_margin(const float *logits, int64_t n, int32_t best_id) {
    float best = logits[best_id], second = -INFINITY;
    float32x4_t m0 = vdupq_n_f32(-INFINITY), m1 = m0;
    int64_t i = 0, b_lo = (int64_t)best_id & ~7ll;
    for (; i < b_lo; i += 8) {
        m0 = vmaxnmq_f32(m0, vld1q_f32(logits + i));
        m1 = vmaxnmq_f32(m1, vld1q_f32(logits + i + 4));
    }
    int64_t b_hi = b_lo + 8 < n ? b_lo + 8 : n;
    for (; i < b_hi; i++) if (i != best_id && logits[i] > second) second = logits[i];
    for (; i + 8 <= n; i += 8) {
        m0 = vmaxnmq_f32(m0, vld1q_f32(logits + i));
        m1 = vmaxnmq_f32(m1, vld1q_f32(logits + i + 4));
    }
    float v = vmaxnmvq_f32(vmaxnmq_f32(m0, m1));
    if (v > second) second = v;
    for (; i < n; i++) if (i != best_id && logits[i] > second) second = logits[i];
    return isfinite(second) ? (best - second) : 16.0f;
}

// Universal spaced interior full-layer skip plan (0 extra RAM, 0 ms calibration, zero model hardcoding).
// Preserves boundary layers [0..1] and late refinement tail [~0.70*L .. L-1], never skips adjacent layers,
// and preserves sparse attention layers on hybrid recurrent models (m->n_rec > 0).
static int build_bp4_skip_plan(const engine *e, const model *m, int target_skip, uint8_t *plan) {
    int64_t L = e->n_layer;
    memset(plan, 0, 256);
    if (L < 12 || L > 256 || target_skip <= 0) return 0;
    int64_t lo = 2;
    int64_t hi = (L * 70) / 100;
    if (hi > L - 4) hi = L - 4;
    if (hi <= lo) return 0;

    int elig[256], n_elig = 0;
    for (int64_t l = lo; l < hi; l++) {
        if (m->n_rec > 0 && m->layers[l].kind == LAYER_ATTN) continue;
        elig[n_elig++] = (int)l;
    }
    if (n_elig == 0) return 0;
    if (target_skip > n_elig) target_skip = n_elig;

    int picked = 0, last_l = -10;
    for (int k = 0; k < target_skip; k++) {
        int idx = (int)(((int64_t)k * n_elig + n_elig / 2) / target_skip);
        if (idx >= n_elig) idx = n_elig - 1;
        int l = elig[idx];
        if (l == last_l + 1 && idx + 1 < n_elig) l = elig[idx + 1];
        if (l <= last_l + 1) continue;
        plan[l] = 2;
        last_l = l;
        picked++;
    }
    return picked;
}

// Universal 0-RAM, 0.00 ms prompt+history suffix n-gram drafter (greedy exact KL=0).
// Searches recent history for longest 4-gram or 3-gram suffix match and proposes up to max_d continuation tokens.
static int ngram_try_draft(const int32_t *hist, int64_t n_hist, const uint8_t *stop, int max_d, int32_t *out) {
    if (max_d <= 0 || n_hist < 6) return 0;
    int64_t scan_lo = n_hist > 4096 ? n_hist - 4096 : 0;
    for (int ng = 4; ng >= 3; ng--) {
        if (n_hist < ng + 2) continue;
        const int32_t *suf = hist + (n_hist - ng);
        for (int64_t i = n_hist - ng - 1; i >= scan_lo; i--) {
            if (hist[i + ng - 1] != suf[ng - 1]) continue;
            int match = 1;
            for (int k = ng - 2; k >= 0; k--) {
                if (hist[i + k] != suf[k]) { match = 0; break; }
            }
            if (!match) continue;
            int64_t avail = (n_hist - ng) - i;
            int got = (int)(avail < max_d ? avail : max_d);
            if (got <= 0) continue;
            for (int k = 0; k < got; k++) {
                out[k] = hist[i + ng + k];
                if (stop[out[k]]) return k + 1;
            }
            return got;
        }
    }
    return 0;
}

// Relative target verify cost curve t_v(D+1) / t_v(2) by batch bucket (hardware-general; reflects simdgroup_half8x8 few_*).
static double verify_cost_scale(int use_gpu, int D) {
    int B = D + 1;
    if (use_gpu) {
        if (B <= 2) return 1.00;
        if (B == 3) return 1.05;
        if (B == 4) return 1.15;
        if (B <= 6) return 1.24;
        if (B <= 8) return 1.28;
        return 1.28 + 0.09 * (double)(B - 8);
    } else {
        if (B <= 7) return 1.0 + 0.55 * (double)(B - 1);
        return 3.2 + 0.14 * (double)(B - 8);
    }
}

// Pick mathematically optimal draft length D* maximizing expected tokens/sec:
//   TPS(D) = ((1 - p^(D+1)) / (1 - p)) / (D * td + catchup * p^D * td + tv0 * scale(D))
// Works for ANY target+draft pair or 0-RAM BP4 self-draft, CPU or GPU, with zero model-specific hardcoding.
static int choose_opt_draft(const spec_ctx *sc) {
    static const int gpu_ext[] = {2, 3, 5, 7, 12};
    static const int cpu_ext[] = {1, 2, 3, 5, 8, 12};
    static const int gpu_bp4[] = {0, 2, 3, 4};
    static const int cpu_bp4[] = {0, 1, 2, 3};
    const int *cands = sc->bp4_self_draft ? (sc->use_gpu ? gpu_bp4 : cpu_bp4)
                                          : (sc->use_gpu ? gpu_ext : cpu_ext);
    int nc = sc->bp4_self_draft ? 4 : (sc->use_gpu ? 5 : 6);

    double p = sc->ema_p_den > 0.0 ? sc->ema_p_num / sc->ema_p_den : 0.65;
    if (p < 0.05) p = 0.05;
    if (p > 0.99) p = 0.99;
    double td = sc->ema_td > 1e-6 ? sc->ema_td : (sc->bp4_self_draft ? 0.030 : 0.006);
    double tv0 = sc->ema_tv0 > 1e-6 ? sc->ema_tv0 : 0.052;
    double catchup = sc->draft_e ? 1.0 : 0.0;

    int best_d = cands[0];
    double best_tps = -1.0;
    for (int i = 0; i < nc; i++) {
        int d = cands[i];
        if (d > SPEC_DRAFT_MAX) continue;
        double tps;
        if (d == 0) {
            // Exact 1-token forward baseline (~0.95 * tv0(B=2))
            tps = 1.0 / (0.95 * tv0);
        } else {
            double pd = pow(p, (double)d);
            double exp_tok = (1.0 - pd * p) / (1.0 - p);
            double step_t = ((double)d + catchup * pd) * td + tv0 * verify_cost_scale(sc->use_gpu, d);
            tps = exp_tok / step_t;
        }
        if (tps > best_tps) { best_tps = tps; best_d = d; }
    }
    return best_d;
}

// ---- Public API: spec_init_ex / spec_init / spec_warmup / spec_free / spec_step / spec_stats

spec_ctx *spec_init_ex(engine *e, int use_gpu, int draft_len, int top_m, const char *draft_model_path) {
    double t0 = now_s();
    model *m = (model *)e->arch;
    if (m->ext) bare_fail("speculative decoding is not available for %s models", (int64_t)m->arch_name, 0);
    spec_ctx *sc = aligned_alloc(_Alignof(spec_ctx), sizeof *sc);
    if (!sc) bare_fail("out of memory", 0, 0);
    memset(sc, 0, sizeof *sc);
    sc->e = e;
    sc->m = m;
    sc->use_gpu = use_gpu;
    if (draft_len < 0) draft_len = 0;
    if (draft_len > SPEC_DRAFT_MAX) draft_len = SPEC_DRAFT_MAX;
    sc->draft_len = draft_len;
    sc->cur_draft = draft_len > 0 ? draft_len : (draft_model_path ? (use_gpu ? 3 : 2) : 5);
    sc->top_m = (top_m > 0 && top_m <= OLR_K_MAX) ? top_m : 16;
    sc->ema_accept = draft_model_path ? 0.65 : 0.80;
    sc->ema_p_num  = 2.6;   // neutral weak prior: p = 0.65 over 4 virtual trials
    sc->ema_p_den  = 4.0;

    // P-cores only (single shared L2 cluster -> <0.2 us spin barriers & ~90.5 GB/s with ldnp!)
    int32_t pcores = 0; size_t sz = sizeof pcores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, NULL, 0) || pcores < 1)
        pcores = (int32_t)e->n_threads;
    if (pcores > 16) pcores = 16;

    // 1. Target GDN backup & GPU zero-reforward trace (works for ANY recurrent model!)
    if (m->n_rec > 0) {
        sc->gdn_state_bytes = (size_t)m->n_rec * (size_t)m->gdn_vh * GDN_STATE;
        sc->gdn_conv_bytes  = (size_t)m->n_rec * 3 * (size_t)m->gdn_ch * sizeof(float);
        if (use_gpu) {
            int64_t max_b = SPEC_DRAFT_MAX + 1;
            size_t trc_a_bytes  = (size_t)m->n_rec * (size_t)max_b * (size_t)m->gdn_ch * sizeof(float);
            size_t trc_c_bytes  = trc_a_bytes;
            size_t trc_gb_bytes = (size_t)m->n_rec * (size_t)max_b * 2 * (size_t)m->gdn_vh * sizeof(float);
            size_t off_st = 0;
            size_t off_cv = (size_t)align256(off_st + sc->gdn_state_bytes);
            size_t off_a  = (size_t)align256(off_cv + sc->gdn_conv_bytes);
            size_t off_c  = (size_t)align256(off_a  + trc_a_bytes);
            size_t off_gb = (size_t)align256(off_c  + trc_c_bytes);
            size_t total  = ((off_gb + trc_gb_bytes) + 16383) & ~(size_t)16383;
            uint8_t *tbuf = bare_alloc(total);
            gdn_trace_desc desc = {tbuf, total, off_st, off_cv, off_a, off_c, off_gb, max_b};
            if (model_gpu_gdn_trace_init(e, &desc)) {
                sc->gdn_state_bak = (float *)(tbuf + off_st);
                sc->gdn_conv_bak  = (float *)(tbuf + off_cv);
                sc->gpu_gdn_trace = 1;
            }
        }
        if (!sc->gpu_gdn_trace) {
            sc->gdn_state_bak = bare_alloc(sc->gdn_state_bytes);
            sc->gdn_conv_bak  = bare_alloc(sc->gdn_conv_bytes);
        }
    }

    // 2. External draft model (--draft-model FILE): completely general, works on ANY target+draft pair
    if (draft_model_path && *draft_model_path) {
        sc->draft_e = calloc(1, sizeof(engine));
        sc->draft_t = calloc(1, sizeof(tokenizer));
        if (!sc->draft_e || !sc->draft_t) bare_fail("out of memory", 0, 0);
        int saved_bg = model_background;
        model_background = 0;
        model_load(sc->draft_e, sc->draft_t, draft_model_path, e->n_ctx, e->n_threads, 0);
        model_background = saved_bg;
        bare_fetch_wait();
        model_screen_wait(sc->draft_e);
        if (((model *)sc->draft_e->arch)->ext) bare_fail("%s models cannot draft for another one", (int64_t)((model *)sc->draft_e->arch)->arch_name, 0);
        model_cpu_init(sc->draft_e);
        if (sc->draft_e->n_vocab != e->n_vocab)
            bare_fail("--draft-model vocabulary (%lld) does not match target (%lld)", sc->draft_e->n_vocab, e->n_vocab);
        // Draft screen only needs ~2.5 sigma (target verify always uses full 5.0 sigma exact screen -> KL=0!)
        if (sc->draft_e->fix && sc->draft_e->fix->loss)
            for (int64_t j = 0; j < sc->draft_e->n_embd; j++) sc->draft_e->fix->loss[j] *= 0.25f;
        sc->draft_e->fix->rank = e->fix->rank;
        sc->draft_m = (model *)sc->draft_e->arch;

        const char *base = strrchr(draft_model_path, '/');
        base = base ? base + 1 : draft_model_path;
        snprintf(sc->draft_name, sizeof sc->draft_name, "draft:%s", base);

        // Draft model SWA backup (if draft has sliding window layers)
        model *dm = sc->draft_m;
        sc->draft_swa_min_ring = sc->draft_e->n_ctx;
        int64_t dswa = 0;
        for (int64_t l = 0; l < sc->draft_e->n_layer; l++) {
            const mlayer *ml = &dm->layers[l];
            if (ml->kind != LAYER_ATTN || !ml->own || ml->ring >= sc->draft_e->n_ctx) continue;
            if (ml->ring < sc->draft_swa_min_ring) sc->draft_swa_min_ring = ml->ring;
            dswa += ml->n_kv * ml->head;
        }
        if (dswa > 0) {
            sc->draft_swa_slot_elems = dswa;
            sc->draft_swa_k_bak = bare_alloc((size_t)(SPEC_DRAFT_MAX + 1) * (size_t)dswa * 2);
            sc->draft_swa_v_bak = bare_alloc((size_t)(SPEC_DRAFT_MAX + 1) * (size_t)dswa * 2);
        }
        // Draft model multi-snapshot GDN backup (up to 8 snapshots capped at 128 MB -> 0.25 ms zero-reforward rollback!)
        if (dm->n_rec > 0) {
            sc->draft_gdn_state_bytes = (size_t)dm->n_rec * (size_t)dm->gdn_vh * GDN_STATE;
            sc->draft_gdn_conv_bytes  = (size_t)dm->n_rec * 3 * (size_t)dm->gdn_ch * sizeof(float);
            size_t one = sc->draft_gdn_state_bytes + sc->draft_gdn_conv_bytes;
            int ns = one > 0 ? (int)((128ull << 20) / one) : 1;
            if (ns < 1) ns = 1;
            if (ns > 8) ns = 8;
            sc->draft_gdn_snaps = ns;
            for (int i = 0; i < ns; i++) {
                sc->draft_gdn_snap_st[i] = bare_alloc(sc->draft_gdn_state_bytes);
                sc->draft_gdn_snap_cv[i] = bare_alloc(sc->draft_gdn_conv_bytes);
            }
        }
        sc->n_thr = use_gpu ? 1 : pcores;
    } else {
        // Zero-RAM progressive Split-Bitplane BP4 + spaced full-layer skip + suffix n-gram self-drafting
        // (0 extra MB, 0 ms pack time, works on ALL architectures!)
        int is_bp4 = (e->n_layer > 0 && m->layers[0].types[MB_GATE] == TYPE_BP4);
        if (is_bp4 && (m->n_rec == 0 || !use_gpu || sc->gpu_gdn_trace)) {
            sc->bp4_self_draft = 1;
            int64_t L = e->n_layer;
            // 3 adaptive tiers: Tier 0 = ~18% spaced full skip + Mode 3; Tier 1 = ~12% skip + Mode 4; Tier 2 = 0 skip + Mode 3
            int s0 = L >= 24 ? (int)((L * 18) / 100) : 0;
            int s1 = L >= 24 ? (int)((L * 12) / 100) : 0;
            sc->bp4_skip_cnt[0] = build_bp4_skip_plan(e, m, s0, sc->bp4_skip_plan[0]);
            sc->bp4_skip_cnt[1] = build_bp4_skip_plan(e, m, s1, sc->bp4_skip_plan[1]);
            sc->bp4_skip_cnt[2] = build_bp4_skip_plan(e, m, 0,  sc->bp4_skip_plan[2]);
            if (use_gpu) {
                sc->bp4_tier_mode[0] = 3; // Mixed H2/H3 + ~18% spaced full skip
                sc->bp4_tier_mode[1] = 4; // Aggressive H2(incl. down)/H3(O+bounds) + ~12% spaced skip
                sc->bp4_tier_mode[2] = 3; // Pure Mixed H2/H3 (0 skip)
            } else {
                sc->bp4_tier_mode[0] = 1; // CPU H3 + ~18% spaced full skip
                sc->bp4_tier_mode[1] = 1; // CPU H3 + ~12% spaced full skip
                sc->bp4_tier_mode[2] = 1; // CPU H3 (0 skip)
            }
            sc->bp4_tier = 0;
            if (draft_len == 0) sc->cur_draft = use_gpu ? 3 : 2;
            sc->n_thr = use_gpu ? 1 : pcores;
        } else {
        // Self-speculative mode: GPU quantized self-drafting (including recurrent models when gpu_gdn_trace is ready!)
        if (use_gpu && (m->n_rec == 0 || sc->gpu_gdn_trace)) {
            int ok = (model_gpu_mode() == 1) ? init_gpu_g4_draft(sc) : init_gpu_q4_draft(sc);
            if (ok) {
                sc->gpu_draft = 1;
                if (draft_len == 0) sc->cur_draft = 5;
            }
        }
        sc->n_thr = sc->gpu_draft ? 1 : pcores;

        int64_t embd = e->n_embd;
        if (!sc->gpu_draft) {
            // Pack hybrid CPU NEON weights (for --cpu or fallback):
            //   - Smooth RMSNorm-input Q/K/V/gate/up on middle layers (1 .. n_layer - 2): OLR-W2 v2 (2.125 bpw)
            //   - Outlier-sensitive O & down on all layers + boundary layers L0 & L_{N-1}: W4_nt / Q4_RAW (4.5 bpw)
            sc->layers = calloc((size_t)e->n_layer, sizeof(olr_layer));
            if (!sc->layers) bare_fail("out of memory", 0, 0);
            int32_t is_r4 = (e->layers_r4 == e->layers) ? 1 : 0;

            for (int64_t l = 0; l < e->n_layer; l++) {
                const mlayer *ml = &m->layers[l];
                olr_layer *ol = &sc->layers[l];
                int mid = (l > 0 && l + 1 < e->n_layer);
                if (mid) {
                    init_subspace(&ol->sub[0], embd);
                    init_subspace(&ol->sub[1], embd);
                }

                if (ml->kind == LAYER_ATTN) {
                    int64_t qd = ml->head * ml->n_head, kvd = ml->head * ml->n_kv;
                    int64_t q_rows = (ml->flags & MLF_ATTN_GATE) ? qd * 2 : qd;
                    init_olr_mat(&ol->q, ml->q, q_rows, embd, ml->types[MB_Q], is_r4, mid);
                    if (ml->own) {
                        init_olr_mat(&ol->k, ml->k, kvd, embd, ml->types[MB_K], is_r4, mid);
                        if ((ml->flags & MLF_K_IS_V) && !ml->k_bias && !ml->v_bias) {
                            ol->v = ol->k;
                            ol->v.alias = 1;
                        } else {
                            init_olr_mat(&ol->v, ml->v, kvd, embd, ml->types[MB_V], is_r4, mid);
                        }
                    }
                    init_olr_mat(&ol->o, ml->o, embd, qd, ml->types[MB_O], is_r4, 0);
                } else {
                    init_olr_mat(&ol->q, ml->q, m->gdn_ch, embd, ml->types[MB_Q], is_r4, mid);
                    init_olr_mat(&ol->k, ml->k, m->gdn_inner, embd, ml->types[MB_K], is_r4, mid);
                    init_olr_mat(&ol->o, ml->o, embd, m->gdn_inner, ml->types[MB_O], is_r4, 0);
                }
                init_olr_mat(&ol->gate, ml->gate, ml->ff, embd, ml->types[MB_GATE], is_r4, mid);
                init_olr_mat(&ol->up,   ml->up,   ml->ff, embd, ml->types[MB_UP],   is_r4, mid);
                init_olr_mat(&ol->down, ml->down, embd, ml->ff, ml->types[MB_DOWN], is_r4, 0);
            }

            // Fast 2-bit draft screen for CPU drafting on models whose exact verify screen is 4-bit
            if (m->screen_bits == 4) {
                sc->draft_screen = bare_pack_screen(e->output, e->out_type, embd, e->n_vocab, 2);
                engine tmp_e = *e;
                tmp_e.screen = sc->draft_screen;
                sc->draft_fix = screen_measure(&tmp_e, 2);
                sc->draft_fix->rank = e->fix->rank;
                sc->draft_screen_own = 1;
            }

            int64_t width = e->width;
            sc->dx     = bare_alloc((size_t)embd * sizeof(float));
            sc->dy     = bare_alloc((size_t)embd * sizeof(float));
            sc->dh     = bare_alloc((size_t)width * sizeof(float));
            sc->dh2    = bare_alloc((size_t)width * sizeof(float));
            sc->da     = bare_alloc((size_t)width * sizeof(float));
            if (m->ple_total > 0) sc->dple = bare_alloc((size_t)m->ple_total * sizeof(float));
            if (m->qmax > 0) sc->dqh = bare_alloc((size_t)m->qmax * sizeof(__fp16));
            if (m->n_rec > 0) sc->dgb = bare_alloc((size_t)(2 * m->gdn_vh + 16) * sizeof(float));
            sc->dattn_stride = (e->n_ctx + 31) & ~15;
            sc->dattn_sc = bare_alloc((size_t)sc->n_thr * (size_t)sc->dattn_stride * sizeof(float));
            sc->dalpha = bare_alloc(OLR_K_MAX * sizeof(float));
            for (int i = 0; i < 3; i++) sc->dalpha_eff[i] = bare_alloc(OLR_K_MAX * sizeof(float));
            sc->dr     = bare_alloc((size_t)width * sizeof(float));
            sc->drq    = bare_alloc((size_t)width);
            sc->drmeta = bare_alloc((size_t)(width / 128 + 1) * 2 * sizeof(float));
            sc->dq_hi  = bare_alloc((size_t)width);
            sc->dq_sc  = bare_alloc((size_t)(width / 32 + 1) * sizeof(float));
            sc->dq_lo  = bare_alloc((size_t)width);
        }
        }
    }

    // Target SWA ring backup
    sc->swa_min_ring = e->n_ctx;
    int64_t swa_elems = 0;
    for (int64_t l = 0; l < e->n_layer; l++) {
        const mlayer *ml = &m->layers[l];
        if (ml->kind != LAYER_ATTN || !ml->own || ml->ring >= e->n_ctx) continue;
        if (ml->ring < sc->swa_min_ring) sc->swa_min_ring = ml->ring;
        swa_elems += ml->n_kv * ml->head;
    }
    if (swa_elems > 0) {
        sc->swa_slot_elems = swa_elems;
        sc->swa_k_bak = bare_alloc((size_t)(SPEC_DRAFT_MAX + 1) * (size_t)swa_elems * 2);
        sc->swa_v_bak = bare_alloc((size_t)(SPEC_DRAFT_MAX + 1) * (size_t)swa_elems * 2);
    }

    // Draft penalty shadow buffers
    sc->d_hist_cap = e->n_ctx + 32;
    sc->d_seen     = malloc((size_t)e->n_ctx * sizeof(int32_t));
    sc->d_used     = calloc((size_t)e->n_vocab, 1);
    sc->d_hist     = malloc((size_t)sc->d_hist_cap * sizeof(int32_t));
    sc->d_pen_mark = calloc((size_t)e->n_vocab, sizeof(uint32_t));
    if (!sc->d_seen || !sc->d_used || !sc->d_hist || !sc->d_pen_mark) bare_fail("out of memory", 0, 0);

    // Launch P-core worker pool
    sc->sem_wake = dispatch_semaphore_create(0);
    sc->sem_done = dispatch_semaphore_create(0);
    if (sc->n_thr > 1) {
        sc->threads = calloc((size_t)(sc->n_thr - 1), sizeof(pthread_t));
        if (!sc->threads) bare_fail("out of memory", 0, 0);
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
        for (int i = 1; i < sc->n_thr; i++) {
            struct { spec_ctx *sc; int tid; } *arg = malloc(sizeof *arg);
            if (!arg) bare_fail("out of memory", 0, 0);
            arg->sc = sc; arg->tid = i;
            pthread_create(&sc->threads[i - 1], &attr, pool_worker_main, arg);
        }
        pthread_attr_destroy(&attr);
    }

    sc->t_pack_s = now_s() - t0;
    return sc;
}

spec_ctx *spec_init(engine *e, int use_gpu, int draft_len, int top_m) {
    return spec_init_ex(e, use_gpu, draft_len, top_m, NULL);
}

void spec_warmup(spec_ctx *sc) {
    if (!sc || !sc->draft_e) return;
    engine *de = sc->draft_e;
    int32_t tok = de->n_vocab > 1 ? 1 : 0;
    int64_t n = de->n_ctx > 10 ? 10 : de->n_ctx;
    for (int64_t i = 0; i < n; i++)
        model_forward(de, &tok, 1, i, WANT_TOP);
    if (sc->draft_m->n_rec > 0) {
        memset(sc->draft_m->state, 0, sc->draft_gdn_state_bytes);
        memset(sc->draft_m->conv,  0, sc->draft_gdn_conv_bytes);
        sc->draft_m->next = 0;
    }
}

void spec_free(spec_ctx *sc) {
    if (!sc) return;
    if (sc->n_thr > 1) {
        atomic_store_explicit(&sc->pool_cmd, POOL_EXIT, memory_order_release);
        for (int i = 1; i < sc->n_thr; i++) dispatch_semaphore_signal(sc->sem_wake);
        for (int i = 1; i < sc->n_thr; i++) pthread_join(sc->threads[i - 1], NULL);
        free(sc->threads);
    }
    free(sc->draft_e);
    free(sc->draft_t);
    free(sc->d_seen);
    free(sc->d_used);
    free(sc->d_hist);
    free(sc->d_pen_mark);
    free(sc->layers);
    free(sc);
}

int spec_step(spec_ctx *sc, int32_t cur_tok, int64_t pos, int max_emit,
              const sampling *how, const uint8_t *stop,
              uint8_t *used, int32_t *seen, int64_t *n_seen,
              int32_t *hist, int64_t *n_hist, int64_t hist_cap,
              uint32_t *pen_mark, uint32_t *pen_stamp, int use_pen,
              float (*rng_fn)(void),
              int32_t *out_toks, int *hit_stop) {
    engine *e = sc->e;
    model  *m = sc->m;
    *hit_stop = 0;

    // One-time online (Q_k, P_k) refresh once we have generated ~16 assistant tokens (CPU OLR mode)
    if (!sc->draft_e && !sc->gpu_draft && !sc->bp4_self_draft && !sc->did_online_refresh && m->n_rec == 0 && sc->total_emitted >= 16 && *n_hist >= 16 &&
        e->n_layer > 2 && sc->layers[1].sub[0].k < OLR_K_MAX) {
        sc->did_online_refresh = 1;
        int64_t rb = pos < 16 ? pos : 16;
        if (rb > 0 && *n_hist >= pos)
            spec_calibrate_range(sc, hist + (pos - rb), rb, pos - rb);
    }

    int greedy = (how->temp <= 0.0f);
    int64_t avail_ctx = e->n_ctx - pos - 1;
    int max_avail = max_emit - 1;
    if (max_avail > avail_ctx) max_avail = (int)avail_ctx;
    if (max_avail > SPEC_DRAFT_MAX) max_avail = SPEC_DRAFT_MAX;
    if (max_avail < 0) max_avail = 0;

    // 0-RAM 0.00 ms prompt+history suffix n-gram draft (greedy exact KL=0) for all self-speculative modes
    int32_t vtok[SPEC_DRAFT_MAX + 1];
    vtok[0] = cur_tok;
    int d_actual = 0;
    int used_ngram = 0;
    if (!sc->draft_e && greedy && max_avail > 0) {
        int ng_cap = max_avail < 8 ? max_avail : 8;
        int ng_d = ngram_try_draft(hist, *n_hist, stop, ng_cap, vtok + 1);
        if (ng_d > 0) { d_actual = ng_d; used_ngram = 1; }
    }

    int D = used_ngram ? d_actual : (sc->draft_len > 0 ? sc->draft_len : sc->cur_draft);
    if (!used_ngram && sc->bp4_self_draft && sc->draft_len == 0 && sc->bp4_skip_pause > 0) {
        D = 0;
        if (--sc->bp4_skip_pause == 0) {
            sc->cur_draft = 2;
            sc->ema_p_num = 1.4;
            sc->ema_p_den = 2.0;
        }
    }
    if (D > max_avail) D = max_avail;
    if (D < 0) D = 0;

    if (D == 0) {
        double tv0 = now_s();
        const float *vx = target_verify_forward(sc, &cur_tok, 1, pos, WANT_HIDDEN);
        token_dist p;
        (*pen_stamp)++;
        spec_verify_dist(sc, vx, 0, how, seen, *n_seen, hist, *n_hist, pen_mark, *pen_stamp, use_pen, &p);
        sc->t_verify_s += now_s() - tv0;
        int32_t id = sample_dist(&p, rng_fn());
        if (stop[id]) { *hit_stop = 1; return 0; }
        if (!used[id]) { used[id] = 1; seen[(*n_seen)++] = id; }
        if (*n_hist < hist_cap) hist[(*n_hist)++] = id;
        out_toks[0] = id;
        sc->total_verifies++;
        sc->total_emitted++;
        return 1;
    }

    swa_save_slots(sc, pos, D + 1);
    if (sc->draft_e && sc->draft_swa_slot_elems > 0)
        swa_save_model(sc->draft_m, sc->draft_e->n_layer, sc->draft_e->n_ctx,
                       sc->draft_swa_min_ring, sc->draft_swa_slot_elems,
                       sc->draft_swa_k_bak, sc->draft_swa_v_bak, pos, D + 1);
    if (m->n_rec > 0 && ((!sc->draft_e && !used_ngram) || !sc->gpu_gdn_trace)) {
        copy_state(sc->gdn_state_bak, m->state, sc->gdn_state_bytes);
        copy_state(sc->gdn_conv_bak,  m->conv,  sc->gdn_conv_bytes);
    }

    // ---- Phase 1: Draft up to D tokens (0-ms n-gram OR external draft model OR BP4-Skip/GPU/OLR self-draft)
    double td0 = now_s();
    int64_t d_nseen = *n_seen, d_nhist = *n_hist;
    int32_t d_added_seen[SPEC_DRAFT_MAX];
    int n_d_added = 0;
    if (!used_ngram && (how->presence != 0.0f || use_pen)) {
        memcpy(sc->d_seen, seen, (size_t)d_nseen * sizeof(int32_t));
        memcpy(sc->d_hist, hist, (size_t)d_nhist * sizeof(int32_t));
    }

    float cum_conf = 1.0f;
    engine *de = sc->draft_e ? sc->draft_e : e;
    for (int i = 0; !used_ngram && i < D; i++) {
        if (sc->draft_e) {
            model_forward(sc->draft_e, &vtok[i], 1, pos + i, WANT_TOP);
        } else if (sc->bp4_self_draft) {
            int tier = sc->bp4_tier;
            const uint8_t *splan = sc->bp4_skip_cnt[tier] > 0 ? sc->bp4_skip_plan[tier] : NULL;
            if (sc->use_gpu) {
                model_gpu_set_skip(splan);
                model_gpu_set_bp4_mode(sc->bp4_tier_mode[tier]);
                int64_t ok = model_forward_gpu(e, &vtok[i], 1, pos + i, WANT_TOP);
                model_gpu_set_bp4_mode(0);
                model_gpu_set_skip(NULL);
                if (!ok) bare_fail("the GPU reported an error; try --cpu", 0, 0);
            } else {
                bare_set_skip(splan);
                bare_set_bp4_mode(sc->bp4_tier_mode[tier]);
                model_forward(e, &vtok[i], 1, pos + i, WANT_TOP);
                bare_set_bp4_mode(0);
                bare_set_skip(NULL);
            }
        } else if (sc->gpu_draft) {
            if (!model_forward_gpu_draft(e, &vtok[i], 1, pos + i, WANT_TOP))
                bare_fail("the GPU reported an error; try --cpu", 0, 0);
        } else {
            spec_draft_forward_and_logits(sc, vtok[i], pos + i, greedy);
        }
        uint32_t dstamp = (uint32_t)(sc->total_drafted + i + 1);
        build_dist(de, how,
                   (how->presence != 0.0f ? sc->d_seen : seen),
                   (how->presence != 0.0f ? d_nseen : *n_seen),
                   (use_pen ? sc->d_hist : hist),
                   (use_pen ? d_nhist : *n_hist),
                   sc->d_pen_mark, dstamp, use_pen, &sc->ddist[i]);
        int32_t dtok = sample_dist(&sc->ddist[i], rng_fn());
        vtok[i + 1] = dtok;
        d_actual++;
        int stop_draft = (i + 1 == D) || (stop[dtok] != 0);
        if (!stop_draft) {
            if (how->presence != 0.0f && !used[dtok] && !sc->d_used[dtok]) {
                sc->d_used[dtok] = 1;
                d_added_seen[n_d_added++] = dtok;
                sc->d_seen[d_nseen++] = dtok;
            }
            if (use_pen && d_nhist < sc->d_hist_cap) sc->d_hist[d_nhist++] = dtok;
            // Adaptive confidence early-stopping: stop drafting when cumulative confidence drops low
            if ((sc->draft_e || sc->bp4_self_draft) && sc->draft_len == 0) {
                float conf = greedy ? (1.0f / (1.0f + expf(-greedy_top2_margin(de->logits, de->n_vocab, dtok))))
                                    : lookup_prob(&sc->ddist[i], dtok);
                cum_conf *= conf;
                float cut = sc->bp4_self_draft ? 0.42f : 0.30f;
                if (d_actual >= (sc->bp4_self_draft ? 1 : 2) && cum_conf < cut) stop_draft = 1;
            }
        }
        // Save post-step draft GDN snapshot (state at pos + i + 1) when another draft step follows
        if (sc->draft_e && sc->draft_m->n_rec > 0 && !stop_draft && i < sc->draft_gdn_snaps) {
            copy_state(sc->draft_gdn_snap_st[i], sc->draft_m->state, sc->draft_gdn_state_bytes);
            copy_state(sc->draft_gdn_snap_cv[i], sc->draft_m->conv,  sc->draft_gdn_conv_bytes);
        }
        if (stop_draft) break;
    }
    for (int i = 0; i < n_d_added; i++) sc->d_used[d_added_seen[i]] = 0;
    double step_td_s = now_s() - td0;
    sc->t_draft_s += step_td_s;

    if (!sc->draft_e && !used_ngram) {
        swa_restore_slots(sc, pos, 0, D + 1);
        if (m->n_rec > 0) {
            copy_state(m->state, sc->gdn_state_bak, sc->gdn_state_bytes);
            copy_state(m->conv,  sc->gdn_conv_bak,  sc->gdn_conv_bytes);
            m->next = pos;
        }
    }

    // ---- Phase 2: Exact Batched Target Verify (B = d_actual + 1 tokens)
    double tv0 = now_s();
    int B = d_actual + 1;
    if (sc->gpu_gdn_trace) model_gpu_gdn_trace_enable(1);
    const float *vx = target_verify_forward(sc, vtok, B, pos, WANT_HIDDEN);
    if (sc->gpu_gdn_trace) model_gpu_gdn_trace_enable(0);

    // ---- Phase 3: Exact Acceptance / Rejection Sampling (KL = 0!)
    int accepted = 0, emitted = 0, all_accepted = 1;

    for (int i = 0; i < d_actual; i++) {
        token_dist p;
        (*pen_stamp)++;
        spec_verify_dist(sc, vx + (size_t)i * (size_t)e->n_embd, i,
                         how, seen, *n_seen, hist, *n_hist, pen_mark, *pen_stamp, use_pen, &p);

        int32_t dtok = vtok[i + 1];
        int accept = 0;
        if (greedy) {
            accept = (dtok == p.ids[0]);
        } else {
            float px = lookup_prob(&p, dtok);
            float qx = lookup_prob(&sc->ddist[i], dtok);
            if (px >= qx) accept = 1;
            else if (qx > 0.0f && rng_fn() * qx < px) accept = 1;
        }

        if (accept) {
            accepted++;
            if (stop[dtok]) { *hit_stop = 1; all_accepted = 0; break; }
            if (!used[dtok]) { used[dtok] = 1; seen[(*n_seen)++] = dtok; }
            if (*n_hist < hist_cap) hist[(*n_hist)++] = dtok;
            out_toks[emitted++] = dtok;
            if (emitted >= max_emit) { all_accepted = 0; break; }
        } else {
            all_accepted = 0;
            int32_t rep = greedy ? p.ids[0] : sample_residual(&p, &sc->ddist[i], rng_fn());
            if (stop[rep]) { *hit_stop = 1; break; }
            if (!used[rep]) { used[rep] = 1; seen[(*n_seen)++] = rep; }
            if (*n_hist < hist_cap) hist[(*n_hist)++] = rep;
            out_toks[emitted++] = rep;
            break;
        }
    }

    if (all_accepted && !*hit_stop && emitted < max_emit) {
        token_dist p;
        (*pen_stamp)++;
        spec_verify_dist(sc, vx + (size_t)d_actual * (size_t)e->n_embd, d_actual,
                         how, seen, *n_seen, hist, *n_hist, pen_mark, *pen_stamp, use_pen, &p);
        int32_t bonus = sample_dist(&p, rng_fn());
        if (stop[bonus]) {
            *hit_stop = 1;
        } else {
            if (!used[bonus]) { used[bonus] = 1; seen[(*n_seen)++] = bonus; }
            if (*n_hist < hist_cap) hist[(*n_hist)++] = bonus;
            out_toks[emitted++] = bonus;
        }
    }

    // ---- Phase 4: Exact Commit / Rollback of Target & Draft State
    int64_t kept = accepted + 1;
    if (kept < B) swa_restore_slots(sc, pos, kept, B);
    if (m->n_rec > 0) {
        if (sc->gpu_gdn_trace) {
            // O(1) pointer swap if kept == B (0 ms), or ~1 ms GPU delta-only replay if kept < B (zero 9B re-forward!)
            model_gpu_gdn_commit(e, kept, B, &sc->gdn_state_bak, &sc->gdn_conv_bak);
            m->next = pos + kept;
        } else if (kept < B) {
            copy_state(m->state, sc->gdn_state_bak, sc->gdn_state_bytes);
            copy_state(m->conv,  sc->gdn_conv_bak,  sc->gdn_conv_bytes);
            m->next = pos;
            if (!*hit_stop && emitted > 0 && emitted < max_emit)
                target_verify_forward(sc, vtok, kept, pos, WANT_NONE);
        }
    }
    double step_tv_s = now_s() - tv0;
    sc->t_verify_s += step_tv_s;

    // Synchronize external draft model state to `pos + kept` for next step (0.25 ms multi-snapshot GDN restore!)
    if (sc->draft_e && !*hit_stop && emitted > 0 && emitted < max_emit) {
        double ts0 = now_s();
        model *dm = sc->draft_m;
        if (sc->draft_swa_slot_elems > 0 && kept < d_actual)
            swa_restore_model(dm, sc->draft_e->n_layer, sc->draft_e->n_ctx,
                              sc->draft_swa_min_ring, sc->draft_swa_slot_elems,
                              sc->draft_swa_k_bak, sc->draft_swa_v_bak, pos, kept, d_actual);
        if (dm->n_rec > 0) {
            if (accepted == d_actual) {
                model_forward(sc->draft_e, &vtok[d_actual], 1, pos + d_actual, WANT_NONE);
            } else if (accepted < d_actual - 1) {
                if (accepted < sc->draft_gdn_snaps) {
                    copy_state(dm->state, sc->draft_gdn_snap_st[accepted], sc->draft_gdn_state_bytes);
                    copy_state(dm->conv,  sc->draft_gdn_snap_cv[accepted], sc->draft_gdn_conv_bytes);
                    dm->next = pos + kept;
                } else {
                    int last = sc->draft_gdn_snaps - 1;
                    copy_state(dm->state, sc->draft_gdn_snap_st[last], sc->draft_gdn_state_bytes);
                    copy_state(dm->conv,  sc->draft_gdn_snap_cv[last], sc->draft_gdn_conv_bytes);
                    int64_t from = last + 1;
                    dm->next = pos + from;
                    int64_t rem = kept - from;
                    if (rem >= 8) {
                        model_forward(sc->draft_e, vtok + from, rem, pos + from, WANT_NONE);
                    } else {
                        for (int64_t j = from; j < kept; j++)
                            model_forward(sc->draft_e, &vtok[j], 1, pos + j, WANT_NONE);
                    }
                }
            }
            // Note: when accepted == d_actual - 1, dm is ALREADY at pos + d_actual == pos + kept (0 ms!)
        } else if (accepted == d_actual) {
            model_forward(sc->draft_e, &vtok[d_actual], 1, pos + d_actual, WANT_NONE);
        }
        sc->t_draft_s += now_s() - ts0;
    }

    // Telemetry + live-timed exact throughput-optimal adaptive draft length (skip EMA update on 0-ms n-gram steps!)
    sc->total_drafted  += d_actual;
    sc->total_accepted += accepted;
    sc->total_verifies += 1;
    sc->total_emitted  += emitted;
    if (d_actual > 0 && !used_ngram) {
        double rate = (double)accepted / (double)d_actual;
        sc->ema_accept = 0.75 * sc->ema_accept + 0.25 * rate;
        int trials = accepted < d_actual ? accepted + 1 : d_actual;
        sc->ema_p_num = 0.85 * sc->ema_p_num + (double)accepted;
        sc->ema_p_den = 0.85 * sc->ema_p_den + (double)trials;
        double td_one = step_td_s / (double)d_actual;
        double tv_norm = step_tv_s / verify_cost_scale(sc->use_gpu, d_actual);
        sc->ema_td  = sc->ema_td  > 0.0 ? 0.75 * sc->ema_td  + 0.25 * td_one  : td_one;
        sc->ema_tv0 = sc->ema_tv0 > 0.0 ? 0.75 * sc->ema_tv0 + 0.25 * tv_norm : tv_norm;
        if (sc->bp4_self_draft) {
            sc->bp4_tier_steps++;
            // Auto step-down skip aggressiveness if acceptance is low on this prompt/model
            if (sc->bp4_tier < 2 && sc->bp4_tier_steps >= 3 && sc->ema_accept < 0.62) {
                sc->bp4_tier++;
                sc->bp4_tier_steps = 0;
                sc->ema_p_num = 1.6;
                sc->ema_p_den = 2.4;
                sc->ema_td = 0.0;
            }
            if (sc->draft_len == 0) {
                int opt_d = choose_opt_draft(sc);
                if (opt_d == 0) {
                    if (sc->bp4_tier < 2) {
                        sc->bp4_tier++;
                        sc->bp4_tier_steps = 0;
                        sc->ema_p_num = 1.6;
                        sc->ema_p_den = 2.4;
                        sc->ema_td = 0.0;
                        sc->cur_draft = 2;
                    } else if (sc->bp4_tier_steps >= 3) {
                        sc->bp4_skip_pause = 8;
                        sc->cur_draft = 0;
                    } else {
                        sc->cur_draft = 2;
                    }
                } else {
                    sc->cur_draft = opt_d;
                }
            }
        } else if (sc->draft_len == 0) {
            if (sc->draft_e) {
                sc->cur_draft = choose_opt_draft(sc);
            } else {
                int max_d = sc->gpu_draft ? 6 : 5;
                if (sc->ema_accept > 0.82 && sc->cur_draft < max_d) sc->cur_draft++;
                else if (sc->ema_accept < 0.50 && sc->cur_draft > 2) sc->cur_draft--;
            }
        }
    }

    return emitted;
}

const char *spec_mode_name(const spec_ctx *sc) {
    if (!sc) return "none";
    if (sc->draft_e) return sc->draft_name;
    if (sc->bp4_self_draft) return "BP4-0RAM";
    return sc->gpu_draft ? "GPU" : "OLR-W2";
}

void spec_stats(const spec_ctx *sc, double *pack_ms, int64_t *drafted, int64_t *accepted,
                int64_t *verifies, int64_t *emitted, double *draft_ms, double *verify_ms) {
    if (pack_ms)  *pack_ms  = sc->t_pack_s * 1e3;
    if (drafted)  *drafted  = sc->total_drafted;
    if (accepted) *accepted = sc->total_accepted;
    if (verifies) *verifies = sc->total_verifies;
    if (emitted)  *emitted  = sc->total_emitted;
    if (draft_ms) *draft_ms = sc->t_draft_s * 1e3;
    if (verify_ms)*verify_ms = sc->t_verify_s * 1e3;
}
