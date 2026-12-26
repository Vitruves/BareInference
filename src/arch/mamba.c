// Selective state spaces. Mamba-2: a state per channel and place, s = g s + x dt B', y = s C, with one decay g per head.
// Mamba-1: a decay per channel and place, exp(dt A). PLaMo-2 computes B, C and dt like Mamba-1 and scans like Mamba-2.
#include "recur.h"

// ---------------------------------------------------------------- Mamba-2

void mamba2_load(arch *a, mamba2 *m, int64_t il, rbuf *b, int64_t at) {
    int64_t w = a->n_embd, inner = m->inner = a_int(a, "ssm.inner_size", 0), st = m->state = a_int(a, "ssm.state_size", 0);
    int64_t heads = m->heads = a_int(a, "ssm.time_step_rank", 0), groups = m->groups = a_int(a, "ssm.group_count", 1);
    if (inner < 1 || heads < 1 || groups < 1 || st < 4 || (st & 3) || inner % heads || (inner / heads & 3) || heads % groups || (inner / groups & 15))
        bare_fail("unsupported Mamba-2 layer: %lld channels, %lld heads", inner, heads);
    int64_t ch = inner + 2 * groups * st;
    m->in = a_mat(a, il, "blk.%lld.ssm_in.weight", w, inner + ch + heads, 1);
    m->out = a_mat(a, il, "blk.%lld.ssm_out.weight", inner, w, 1);
    tconv_load(a, &m->conv, il, "blk.%lld.ssm_conv1d.weight", "blk.%lld.ssm_conv1d.bias", a_int(a, "ssm.conv_kernel", 4), ch);
    m->dt_b = a_vec(a, il, "blk.%lld.ssm_dt.bias", heads, 1);
    m->a = a_vec(a, il, "blk.%lld.ssm_a", heads, 1);
    m->d = a_vec(a, il, "blk.%lld.ssm_d", heads, 1);
    m->norm = a_vec(a, il, "blk.%lld.ssm_norm.weight", inner, 0);
    m->norm_eps = a_float(a, "ssm.norm_epsilon", 0) > 0 ? a_float(a, "ssm.norm_epsilon", 0) : a->eps;
    m->s = a_alloc((size_t)(inner * st) * 4);
    rbuf_need(b, at + inner + ch + heads, inner, 2 * heads);
}
void mamba2_reset(const mamba2 *m) {
    memset(m->s, 0, (size_t)(m->inner * m->state) * 4);
    memset(m->conv.hist, 0, (size_t)((m->conv.taps - 1) * m->conv.ch) * 4);
}
void mamba2_in(actx *c, const mamba2 *m, const rbuf *b, int64_t at) { a_mulp(c, &m->in, b->in + at, b->is); }

typedef struct { const mamba2 *m; const rbuf *b; float *in; } m2_arg;
static void m2_places_job(actx *c, int64_t j, void *p) {                // B and C of a group, or the steps
    const m2_arg *g = p;
    const mamba2 *m = g->m;
    if (j < 2 * m->groups) { tconv_run(&m->conv, m->inner + j * m->state, m->state, g->in + 2 * m->inner + j * m->state, g->b->is, c->n, 1); return; }
    for (int64_t t = 0; t < c->n; t++) for (int64_t h = 0; h < m->heads; h++) {
        float dt = softplusf(g->in[t * g->b->is + m->inner + m->conv.ch + h] + m->dt_b[h]), *o = g->b->aux + t * g->b->as + 2 * h;
        o[0] = expf(dt * m->a[h]); o[1] = dt;
    }
}
static void m2_head_job(actx *c, int64_t h, void *p) {
    const m2_arg *g = p;
    const mamba2 *m = g->m;
    int64_t hd = m->inner / m->heads, is = g->b->is, ms = g->b->ms, group = h / (m->heads / m->groups);
    float *z = g->in + h * hd, *x = g->in + m->inner + h * hd, *y = g->b->mid + h * hd, *B = g->in + 2 * m->inner + group * m->state;
    tconv_run(&m->conv, h * hd, hd, x, is, c->n, 1);
    const float *f = g->b->aux + 2 * h;
    k_scan(&(scan){.s = m->s + h * hd * m->state, .y = y, .rows = hd, .cols = m->state, .x = x, .B = B, .C = B + m->groups * m->state, .decay = f, .dt = f + 1,
                   .xs = is, .bs = is, .ds = g->b->as, .ys = ms}, c->n);
    for (int64_t t = 0; t < c->n; t++) for (int64_t i = 0; i < hd; i += 4) {
        float32x4_t v = vfmaq_n_f32(vld1q_f32(y + t * ms + i), vld1q_f32(x + t * is + i), m->d[h]);
        vst1q_f32(y + t * ms + i, vmulq_f32(v, v_silu(vld1q_f32(z + t * is + i))));
    }
}
static void m2_norm_job(actx *c, int64_t t, void *p) {
    (void)c;
    const m2_arg *g = p;
    const mamba2 *m = g->m;
    int64_t n = m->inner / m->groups;
    float *y = g->b->mid + t * g->b->ms;
    if (m->norm) for (int64_t i = 0; i < m->inner; i += n) k_rmsnorm_eps(y + i, y + i, m->norm + i, (size_t)n, m->norm_eps);
}
void mamba2_out(actx *c, const mamba2 *m, const rbuf *b, int64_t at, float *y) {
    m2_arg a = {m, b, b->in + at};
    a_for(c, 2 * m->groups + 1, m2_places_job, &a);
    a_for(c, m->heads, m2_head_job, &a);
    a_prep_after(c, m2_norm_job, &a, b->mid, b->ms, m->inner);
    a_mulp(c, &m->out, y, c->a->n_embd);
    a_barrier(c);
}

// ---------------------------------------------------------------- Mamba-1

void mamba1_load(arch *a, mamba1 *m, int64_t il, rbuf *b) {
    int64_t w = a->n_embd, inner = m->inner = a_int(a, "ssm.inner_size", 0), st = m->state = a_int(a, "ssm.state_size", 0);
    int64_t plamo = !strcmp(a->name, "plamo2"), rank = m->rank = plamo ? (w / 16 > 64 ? w / 16 : 64) : a_int(a, "ssm.time_step_rank", 0);
    m->heads = plamo ? a_int(a, "ssm.time_step_rank", 0) : 0;
    if (inner < 1 || (inner & (plamo ? 3 : 7)) || st < 4 || (st & 3) || rank < 1 || (plamo && (m->heads < 1 || inner % m->heads || (inner / m->heads & 3))))
        bare_fail("unsupported Mamba layer: %lld channels, %lld places", inner, st);
    int64_t ends = plamo ? m->heads : inner;
    m->in = a_mat(a, il, "blk.%lld.ssm_in.weight", w, 2 * inner, 1);
    m->x = a_mat(a, il, "blk.%lld.ssm_x.weight", inner, rank + 2 * st, 1);
    m->dt = a_mat(a, il, "blk.%lld.ssm_dt.weight", rank, ends, 1);
    m->out = a_mat(a, il, "blk.%lld.ssm_out.weight", inner, w, 1);
    tconv_load(a, &m->conv, il, "blk.%lld.ssm_conv1d.weight", plamo ? NULL : "blk.%lld.ssm_conv1d.bias", a_int(a, "ssm.conv_kernel", 4), inner);
    m->dt_b = a_vec(a, il, "blk.%lld.ssm_dt.bias", ends, 1);
    m->a = a_vec(a, il, "blk.%lld.ssm_a", plamo ? ends : inner * st, 1);
    if (!plamo) {                                                       // 8 channels side by side
        float *t = a_alloc((size_t)(inner * st) * 4);
        for (int64_t i = 0; i < inner; i++) for (int64_t k = 0; k < st; k++) t[(i & ~7) * st + 8 * k + (i & 7)] = m->a[i * st + k];
        m->a = t;
    }
    m->d = a_vec(a, il, "blk.%lld.ssm_d", ends, 1);
    m->dt_n = a_vec(a, il, plamo ? "blk.%lld.ssm_dt_norm" : "blk.%lld.ssm_dt_norm.weight", rank, plamo);
    m->b_n = a_vec(a, il, plamo ? "blk.%lld.ssm_b_norm" : "blk.%lld.ssm_b_norm.weight", st, plamo);
    m->c_n = a_vec(a, il, plamo ? "blk.%lld.ssm_c_norm" : "blk.%lld.ssm_c_norm.weight", st, plamo);
    m->rms = a_int(a, "ssm.dt_b_c_rms", 0) || (m->dt_n && m->b_n && m->c_n);
    m->s = a_alloc((size_t)(inner * st) * 4);
    rbuf_need(b, 2 * inner, inner, A_STRIDE(rank + 2 * st) + ends);
}
void mamba1_reset(const mamba1 *m) {
    memset(m->s, 0, (size_t)(m->inner * m->state) * 4);
    memset(m->conv.hist, 0, (size_t)((m->conv.taps - 1) * m->conv.ch) * 4);
}
void mamba1_in(actx *c, const mamba1 *m, const rbuf *b) { a_mulp(c, &m->in, b->in, b->is); }

typedef struct { const mamba1 *m; const rbuf *b; int64_t dt, B, C, ends; } m1_arg;     // where dt, B and C are in a row of aux
#define BLOCK 64                                                        // channels of a job
static void m1_conv_job(actx *c, int64_t j, void *p) {                  // x goes to mid, also when PLaMo-2 has it between the heads of z
    const m1_arg *g = p;
    const mamba1 *m = g->m;
    int64_t d = m->heads ? m->inner / m->heads : BLOCK, c0 = j * d;
    if (c0 + d > m->inner) d = m->inner - c0;
    float *x = g->b->in + (m->heads ? 2 * c0 + d : c0);
    tconv_run(&m->conv, c0, d, x, g->b->is, c->n, 1);
    for (int64_t t = 0; t < c->n; t++) memcpy(g->b->mid + t * g->b->ms + c0, x + t * g->b->is, (size_t)d * 4);
}
static void rms_small(float *x, const float *w, int64_t n, float eps) {
    float s = 1.0f / sqrtf(k_dotf(x, x, (size_t)n) / (float)n + eps);
    for (int64_t i = 0; i < n; i++) x[i] *= w ? s * w[i] : s;
}
static void m1_split_job(actx *c, int64_t t, void *p) {
    const m1_arg *g = p;
    const mamba1 *m = g->m;
    float *f = g->b->aux + t * g->b->as;
    if (!m->rms) return;
    rms_small(f + g->dt, m->dt_n, m->rank, c->a->eps);
    rms_small(f + g->B, m->b_n, m->state, c->a->eps);
    rms_small(f + g->C, m->c_n, m->state, c->a->eps);
}
static void m1_scan_job(actx *c, int64_t j, void *p) {                  // 8 channels go through all tokens; s and a [inner / 8][st][8]
    const m1_arg *g = p;
    const mamba1 *m = g->m;
    int64_t c0 = j * BLOCK, c1 = c0 + BLOCK < m->inner ? c0 + BLOCK : m->inner, st = m->state;
    for (int64_t i = c0; i < c1; i += 8) for (int64_t t = 0; t < c->n; t++) {
        const float *f = g->b->aux + t * g->b->as, *B = f + g->B, *C = f + g->C, *z = g->b->in + t * g->b->is + m->inner + i, *A = m->a + i * st;
        float *x = g->b->mid + t * g->b->ms + i, *s = m->s + i * st;
        float32x4_t dt[2], u[2], y[2];
        for (int w = 0; w < 2; w++) {
            float32x4_t v = vld1q_f32(x + 4 * w);
            dt[w] = v_softplus(vaddq_f32(vld1q_f32(f + g->ends + i + 4 * w), vld1q_f32(m->dt_b + i + 4 * w)));
            u[w] = vmulq_f32(v, dt[w]); y[w] = vmulq_f32(v, vld1q_f32(m->d + i + 4 * w));
        }
        for (int64_t k = 0; k < st; k++) for (int w = 0; w < 2; w++) {
            float *r = s + 8 * k + 4 * w;
            float32x4_t v = vfmaq_n_f32(vmulq_f32(vld1q_f32(r), v_exp(vmulq_f32(vld1q_f32(A + 8 * k + 4 * w), dt[w]))), u[w], B[k]);
            vst1q_f32(r, v); y[w] = vfmaq_n_f32(y[w], v, C[k]);
        }
        for (int w = 0; w < 2; w++) vst1q_f32(x + 4 * w, vmulq_f32(y[w], v_silu(vld1q_f32(z + 4 * w))));
    }
}
static void plamo_job(actx *c, int64_t h, void *p) {
    const m1_arg *g = p;
    const mamba1 *m = g->m;
    int64_t hd = m->inner / m->heads, is = g->b->is, ms = g->b->ms, as = g->b->as;
    float *f = g->b->aux, *x = g->b->mid + h * hd, *z = g->b->in + 2 * h * hd, *y = z + hd;
    for (int64_t t = 0; t < c->n; t++) {
        float dt = softplusf(f[t * as + g->ends + h] + m->dt_b[h]);
        c->scratch[2 * t] = expf(dt * m->a[h]); c->scratch[2 * t + 1] = dt;
    }
    k_scan(&(scan){.s = m->s + h * hd * m->state, .y = y, .rows = hd, .cols = m->state, .x = x, .B = f + g->B, .C = f + g->C, .decay = c->scratch, .dt = c->scratch + 1,
                   .xs = ms, .bs = as, .ds = 2, .ys = is}, c->n);
    for (int64_t t = 0; t < c->n; t++) for (int64_t i = 0; i < hd; i += 4) {
        float32x4_t v = vfmaq_n_f32(vld1q_f32(y + t * is + i), vld1q_f32(x + t * ms + i), m->d[h]);
        vst1q_f32(x + t * ms + i, vmulq_f32(v, v_silu(vld1q_f32(z + t * is + i))));
    }
}
void mamba1_out(actx *c, const mamba1 *m, const rbuf *b, float *y) {
    int64_t st = m->state;
    m1_arg a = {m, b, m->heads ? 2 * st : 0, m->heads ? 0 : m->rank, m->heads ? st : m->rank + st, A_STRIDE(m->rank + 2 * st)};
    a_for(c, m->heads ? m->heads : (m->inner + BLOCK - 1) / BLOCK, m1_conv_job, &a);
    a_mul(c, &m->x, b->mid, b->ms, b->aux, b->as);
    a_prep_after(c, m1_split_job, &a, b->aux + a.dt, b->as, m->rank);
    a_mulp(c, &m->dt, b->aux + a.ends, b->as);
    a_barrier(c);
    if (m->heads) a_for(c, m->heads, plamo_job, &a);
    else a_for(c, (m->inner + BLOCK - 1) / BLOCK, m1_scan_job, &a);
    a_mul(c, &m->out, b->mid, b->ms, y, c->a->n_embd);
}
