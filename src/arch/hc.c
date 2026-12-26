// Hyper-connections: hc.h
#include "hc.h"
#include "vexp.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

// ---- kernels. One pass over all streams: 16 floats of each stay in registers.
#define INLINE static inline __attribute__((always_inline))
INLINE void read_n(float *out, const float *x, const float *w, int64_t hc, int64_t n) {
    for (int64_t i = 0; i < n; i += 16) {
        float32x4x4_t s = vld1q_f32_x4(x + i);
        for (int k = 0; k < 4; k++) s.val[k] = vmulq_n_f32(s.val[k], w[0]);
        for (int64_t j = 1; j < hc; j++) {
            float32x4x4_t v = vld1q_f32_x4(x + j * n + i);
            for (int k = 0; k < 4; k++) s.val[k] = vfmaq_n_f32(s.val[k], v.val[k], w[j]);
        }
        vst1q_f32_x4(out + i, s);
    }
}
void k_hc_read(float *out, const float *x, const float *w, int64_t hc, int64_t n) {
    if (hc == 4) read_n(out, x, w, 4, n); else if (hc == 3) read_n(out, x, w, 3, n); else read_n(out, x, w, hc, n);
}
INLINE float write_n(float *x, const float *y, const float *w, const float *mix, int64_t hc, int64_t n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    for (int64_t i = 0; i < n; i += 8) {
        float32x4_t a[8], b[8], y0 = vld1q_f32(y + i), y1 = vld1q_f32(y + i + 4);
        for (int64_t j = 0; j < hc; j++) { a[j] = vld1q_f32(x + j * n + i); b[j] = vld1q_f32(x + j * n + i + 4); }
        for (int64_t d = 0; d < hc; d++) {
            float32x4_t u = vmulq_n_f32(y0, w[d]), v = vmulq_n_f32(y1, w[d]);
            if (mix) for (int64_t j = 0; j < hc; j++) { u = vfmaq_n_f32(u, a[j], mix[d * hc + j]); v = vfmaq_n_f32(v, b[j], mix[d * hc + j]); }
            else { u = vaddq_f32(u, a[d]); v = vaddq_f32(v, b[d]); }
            vst1q_f32(x + d * n + i, u); vst1q_f32(x + d * n + i + 4, v);
            s0 = vfmaq_f32(s0, u, u); s1 = vfmaq_f32(s1, v, v);
        }
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}
// 4 streams, the usual case: the weights stay in registers too, and 8 sums keep the chain of additions short
static float write_4(float *x, const float *y, const float *w, const float *mix, int64_t n) {
    float32x4_t m[4], vw = vld1q_f32(w), s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)}, r[4] = {s[0], s[0], s[0], s[0]};
    for (int d = 0; d < 4; d++) m[d] = vld1q_f32(mix + 4 * d);
    for (int64_t i = 0; i < n; i += 8) {
        float32x4_t a[4], b[4], y0 = vld1q_f32(y + i), y1 = vld1q_f32(y + i + 4);
        for (int j = 0; j < 4; j++) { a[j] = vld1q_f32(x + j * n + i); b[j] = vld1q_f32(x + j * n + i + 4); }
#define TO(d) { \
            float32x4_t u = vmulq_laneq_f32(y0, vw, d), v = vmulq_laneq_f32(y1, vw, d); \
            u = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(u, a[0], m[d], 0), a[1], m[d], 1), a[2], m[d], 2), a[3], m[d], 3); \
            v = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(v, b[0], m[d], 0), b[1], m[d], 1), b[2], m[d], 2), b[3], m[d], 3); \
            vst1q_f32(x + d * n + i, u); vst1q_f32(x + d * n + i + 4, v); \
            s[d] = vfmaq_f32(s[d], u, u); r[d] = vfmaq_f32(r[d], v, v); }
        TO(0) TO(1) TO(2) TO(3)
#undef TO
    }
    for (int d = 0; d < 4; d++) s[d] = vaddq_f32(s[d], r[d]);
    return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
}
float k_hc_write(float *x, const float *y, const float *w, const float *mix, int64_t hc, int64_t n) {
    if (hc > 8) bare_fail("%lld residual streams: at most 8", hc, 0);
    if (hc == 4 && mix) return write_4(x, y, w, mix, n);
    return hc == 3 && mix ? write_n(x, y, w, mix, 3, n) : write_n(x, y, w, mix, hc, n);
}
void k_hc_gated(float *out, const float *v, const float *up, int64_t hc, int64_t s, int64_t n) {
    float32x4_t one = vdupq_n_f32(1.0f);
    for (int64_t i = 0; i < n; i += 16) {
        float32x4x4_t o = {{vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)}};
        for (int64_t j = 0; j < hc; j++) {
            float32x4x4_t a = vld1q_f32_x4(v + j * s + i), g = vld1q_f32_x4(up + j * s + i);
            for (int k = 0; k < 4; k++) o.val[k] = vaddq_f32(o.val[k], vdivq_f32(a.val[k], vaddq_f32(one, v_exp(vnegq_f32(g.val[k])))));
        }
        for (int k = 0; k < 4; k++) o.val[k] = vmulq_n_f32(o.val[k], 1.0f / (float)hc);
        vst1q_f32_x4(out + i, o);
    }
}
void k_hc_norm(float *v, float *x, const float *y, float w, const float *gamma, int64_t n, float eps) {
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int64_t i = 0; i < n; i += 16) {
        float32x4x4_t a = vld1q_f32_x4(x + i);
        if (y) {
            float32x4x4_t b = vld1q_f32_x4(y + i);
            for (int k = 0; k < 4; k++) a.val[k] = vfmaq_n_f32(a.val[k], b.val[k], w);
            vst1q_f32_x4(x + i, a);
        }
        for (int k = 0; k < 4; k++) s[k] = vfmaq_f32(s[k], a.val[k], a.val[k]);
    }
    if (!v) return;
    float r = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3]))) / (float)n + eps);
    for (int64_t i = 0; i < n; i += 16) {
        float32x4x4_t a = vld1q_f32_x4(x + i), g = vld1q_f32_x4(gamma + i);
        for (int k = 0; k < 4; k++) a.val[k] = vmulq_f32(vmulq_n_f32(a.val[k], r), g.val[k]);
        vst1q_f32_x4(v + i, a);
    }
}
// m[b][a]: softmax over a, then sums over b and sums over a become 1 in turn. Only the scales r[b] and c[a] are iterated.
void k_hc_sinkhorn(float *m, int64_t steps, float soft_eps, float sum_eps) {
    float32x4_t k[4], c = vdupq_n_f32(1.0f), r = c, e = vdupq_n_f32(sum_eps);
    for (int b = 0; b < 4; b++) {
        float32x4_t x = vld1q_f32(m + 4 * b);
        x = v_exp(vsubq_f32(x, vdupq_n_f32(vmaxvq_f32(x))));
        k[b] = vaddq_f32(vmulq_n_f32(x, 1.0f / vaddvq_f32(x)), vdupq_n_f32(soft_eps));
    }
    float32x4x2_t t0 = vtrnq_f32(k[0], k[1]), t1 = vtrnq_f32(k[2], k[3]);
    float32x4_t t[4] = {vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0])), vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1])),
                        vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0])), vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1]))};
    for (int64_t i = 0; i < steps; i++) {
        if (i) {
            float32x4_t s = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(t[0], c, 0), t[1], c, 1), t[2], c, 2), t[3], c, 3);
            r = vdivq_f32(r, vfmaq_f32(e, s, r));
        }
        float32x4_t s = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(k[0], r, 0), k[1], r, 1), k[2], r, 2), k[3], r, 3);
        c = vdivq_f32(c, vfmaq_f32(e, s, c));
    }
    float rs[4];
    vst1q_f32(rs, r);
    for (int b = 0; b < 4; b++) vst1q_f32(m + 4 * b, vmulq_f32(vmulq_n_f32(k[b], rs[b]), c));
}

// ---- streams
void a_hc_init(arch *a, hcs *h, int64_t hc, int64_t rows) {
    if (hc < 1 || hc > 8) bare_fail("%lld residual streams: 1 to 8 are supported", hc, 0);
    h->hc = hc; h->xs = hc * a->n_embd; h->gs = A_STRIDE(rows);
    h->x = a_wide(a, h->xs); h->ss = a_alloc((size_t)a->batch * sizeof(float));
    if (rows) h->g = a_wide(a, rows);
    h->eps = a->eps; h->magnitude = 1.0f;
    a_widen(a, h->xs);
}
static void open_job(actx *c, int64_t t, void *p) {
    hcs *h = p;
    int64_t w = c->a->n_embd;
    for (int64_t s = 0; s < h->hc; s++) memcpy(h->x + t * h->xs + s * w, c->a->x + t * w, (size_t)w * 4);
    h->ss[t] = (float)h->hc * k_dotf(c->a->x + t * w, c->a->x + t * w, (size_t)w);
    if (h->late) for (int64_t s = 0; s < h->hc; s++) h->late[t * h->hc + s] = s == 0;
}
void a_hc_open(actx *c, hcs *h) { a_for(c, c->n, open_job, h); }

static const char *name(char *buf, const char *part, const char *end) { snprintf(buf, 96, "%s%s", part, end); return buf; }
hcgate a_hc_gate(arch *a, const hcs *h, int64_t il, const char *part, int64_t rows) {
    char b[96];
    hcgate g = {.fn = a_mat(a, il, name(b, part, "_fn.weight"), h->xs, rows, 1)};
    g.base = a_vec(a, il, name(b, part, "_base.weight"), rows, 1);
    g.scale = a_vec(a, il, name(b, part, "_scale.weight"), rows > 2 * h->hc ? 3 : rows > h->hc ? 2 : 1, 1);
    if (rows > 2 * h->hc && h->hc != 4) bare_fail("%lld residual streams with a mix: only 4 are supported", h->hc, 0);
    return g;
}

typedef struct { hcs *h; const hcgate *g; const float *read, *write, *mix, *norm, *y; float *out; } harg;
static void mixed(actx *c, const harg *p, int64_t t, const float *w) {
    int64_t n = c->a->n_embd;
    k_hc_read(p->out + t * n, p->h->x + t * p->h->xs, w, p->h->hc, n);
    if (p->norm) k_rmsnorm_eps(p->out + t * n, p->out + t * n, p->norm, (size_t)n, p->h->eps);
}
static void read_job(actx *c, int64_t t, void *arg) { const harg *p = arg; mixed(c, p, t, p->read ? p->read : p->h->late + t * p->h->hc); }
static void write_job(actx *c, int64_t t, void *arg) {
    const harg *p = arg;
    hcs *h = p->h;
    h->ss[t] = k_hc_write(h->x + t * h->xs, p->y + t * c->a->n_embd, p->write, p->mix, h->hc, c->a->n_embd);
}
void a_hc_read(actx *c, hcs *h, const float *read, const float *norm, float *out) { a_for(c, c->n, read_job, &(harg){.h = h, .read = read, .norm = norm, .out = out}); }
void a_hc_write(actx *c, hcs *h, const float *write, const float *mix, const float *y) { a_for(c, c->n, write_job, &(harg){.h = h, .write = write, .mix = mix, .y = y}); }

// fn was applied to x itself: the norm only scales its result
static void pre_job(actx *c, int64_t t, void *arg) {
    const harg *p = arg;
    hcs *h = p->h;
    int64_t hc = h->hc, rows = p->g->fn.rows;
    float *g = h->g + t * h->gs, r = 1.0f / sqrtf(h->ss[t] / (float)h->xs + h->eps);
    for (int64_t i = 0; i < rows; i++) g[i] = g[i] * r * p->g->scale[i / hc < 2 ? i / hc : 2] + p->g->base[i];
    a_act(A_SIGMOID, g, (size_t)(rows > hc ? 2 * hc : hc));
    for (int64_t i = 0; i < hc; i++) g[i] += h->read_eps;
    if (rows > hc) for (int64_t i = hc; i < 2 * hc; i++) g[i] = h->magnitude * g[i] + h->write_eps;
    if (rows > 2 * hc) {
        float *m = g + 2 * hc;
        if (h->clamp > 0) for (int i = 0; i < 16; i++) m[i] = fminf(fmaxf(m[i], -h->clamp), h->clamp);
        k_hc_sinkhorn(m, h->steps, h->soft_eps, h->sum_eps);
        if (h->dst_first) for (int i = 0; i < 4; i++) for (int j = 0; j < i; j++) { float v = m[4 * i + j]; m[4 * i + j] = m[4 * j + i]; m[4 * j + i] = v; }
    }
    if (h->late) for (int64_t i = 0; i < hc; i++) { float *l = h->late + t * hc + i, v = *l; *l = g[i]; g[i] = v; }
    mixed(c, p, t, g);
}
void a_hc_pre(actx *c, hcs *h, const hcgate *g, const float *norm, float *out) {
    a_mul(c, &g->fn, h->x, h->xs, h->g, h->gs);
    a_for(c, c->n, pre_job, &(harg){.h = h, .g = g, .norm = norm, .out = out});
}
static void post_job(actx *c, int64_t t, void *arg) {
    const harg *p = arg;
    hcs *h = p->h;
    const float *g = h->g + t * h->gs + h->hc;
    h->ss[t] = k_hc_write(h->x + t * h->xs, p->y + t * c->a->n_embd, g, p->g->fn.rows > 2 * h->hc ? g + h->hc : NULL, h->hc, c->a->n_embd);
}
void a_hc_post(actx *c, hcs *h, const hcgate *g, const float *y) { a_for(c, c->n, post_job, &(harg){.h = h, .g = g, .y = y}); }
void a_hc_head(actx *c, hcs *h, const hcgate *g) {
    float mean[8];
    for (int i = 0; i < 8; i++) mean[i] = 1.0f / (float)h->hc;
    if (g) a_hc_pre(c, h, g, NULL, c->a->x); else a_hc_read(c, h, h->late ? NULL : mean, NULL, c->a->x);
}

// ---- low rank
hclow a_hcl_gate(arch *a, hcs *h, int64_t il, const char *part, int64_t rank) {
    char b[96];
    if (h->gs < rank + 2 * h->hc) bare_fail("no room for the weights of %lld streams", h->hc, 0);
    if (!h->v) { h->v = a_batch(a, h->xs); h->up = a_batch(a, h->xs); }
    hclow g = {.gamma = a_vec(a, il, name(b, part, "_norm.weight"), h->xs, 1), .rank = rank};
    g.down = a_mat(a, il, name(b, part, "_down_inject.weight"), h->xs, rank + h->hc, 0);
    if (!g.down.w) {
        g.down = a_mat(a, il, name(b, part, "_down.weight"), h->xs, rank, 1);
        g.inject = a_mat(a, il, name(b, part, "_inject.weight"), h->xs, h->hc, il >= 0);
    }
    g.up = a_mat(a, il, name(b, part, "_up.weight"), rank, h->xs, 1);
    return g;
}
typedef struct { hcs *h; const hclow *g; const float *y; float *out; } larg;
static void norm_job(actx *c, int64_t j, void *arg) {
    const larg *p = arg;
    hcs *h = p->h;
    int64_t t = j / h->hc, s = j % h->hc, at = t * h->xs + s * c->a->n_embd;
    k_hc_norm(p->g ? h->v + at : NULL, h->x + at, p->y ? p->y + t * c->a->n_embd : NULL, p->y ? h->g[t * h->gs + h->gs - h->hc + s] : 0,
              p->g ? p->g->gamma + s * c->a->n_embd : NULL, c->a->n_embd, h->eps);
}
void a_hcl_norm(actx *c, hcs *h, const hclow *g) { a_for(c, c->n * h->hc, norm_job, &(larg){.h = h, .g = g}); }
void a_hcl_post(actx *c, hcs *h, const float *y, const hclow *next) { a_for(c, c->n * h->hc, norm_job, &(larg){.h = h, .g = next, .y = y}); }
// the weights that write go to the end of the row: the next gate starts at its front
static void low_job(actx *c, int64_t t, void *arg) {
    (void)c;
    const larg *p = arg;
    hcs *h = p->h;
    float *g = h->g + t * h->gs, m = 1.0f / (float)h->hc;
    if (p->g->inject.w || p->g->down.rows > p->g->rank)
        for (int64_t s = 0; s < h->hc; s++) g[h->gs - h->hc + s] = 2.0f / (1.0f + expf(-m * g[p->g->rank + s]));
    for (int64_t i = 0; i < p->g->rank; i++) g[i] *= m;
    a_act(A_SILU, g, (size_t)p->g->rank);
}
static void gated_job(actx *c, int64_t j, void *arg) {      // a single token is cut in 4 pieces
    const larg *p = arg;
    hcs *h = p->h;
    int64_t w = c->a->n_embd, parts = c->n < 4 && w % 64 == 0 ? 4 : 1, t = j / parts, m = w / parts, at = t * h->xs + j % parts * m;
    k_hc_gated(p->out + t * w + j % parts * m, h->v + at, h->up + at, h->hc, w, m);
}
void a_hcl_pre(actx *c, hcs *h, const hclow *g, float *out) {
    larg p = {.h = h, .g = g, .out = out};
    a_prep(c, h->v, h->xs, h->xs);
    a_mulp(c, &g->down, h->g, h->gs);
    if (g->inject.w) a_mulp(c, &g->inject, h->g + g->rank, h->gs);
    a_ahead(c, &g->up);
    a_barrier(c);
    a_prep_after(c, low_job, &p, h->g, h->gs, g->rank);
    a_mulp(c, &g->up, h->up, h->xs);
    a_barrier(c);
    a_for(c, c->n * (c->n < 4 && c->a->n_embd % 64 == 0 ? 4 : 1), gated_job, &p);
}
