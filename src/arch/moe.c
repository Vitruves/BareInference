// Mixture of experts: the router's choice, then the products of the chosen experts. See moe.h.
#include "moe.h"
#include "stream.h"
#include "vexp.h"
#include "../gpu/experts.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define EACH 16                             // most counters that the products of one expert take

// Shared by all layers, which run one after the other.
static struct {
    int64_t n_exp, used, ff, embd;          // room for that much
    float *score, *w, *in, *g, *u, *out;    // [t][n_exp], [t][used]; of a part of the tokens: [t][n_embd], [t][ff] twice, [t][n_embd]
    int32_t *id, *first, *who;              // chosen [t][used]; of each expert the first of its (token * used + rank) in who
    int32_t *count, *order; int64_t n_order;                // tokens of each expert; the experts that have some, in the order of the work
} b;

void a_moe_room(arch *a, const amoe *m) {
    int64_t ff = m->ff > m->sh_ff ? m->ff : m->sh_ff, used = m->used, rows = MAX_BATCH;
    if (m->n_exp <= b.n_exp && used <= b.used && ff <= b.ff && a->n_embd <= b.embd) return;
    if (m->n_exp > b.n_exp) b.n_exp = m->n_exp;
    if (used > b.used) b.used = used;
    if (ff > b.ff) b.ff = ff;
    b.embd = a->n_embd;
    if (b.used > rows) rows = b.used;       // a single token: a row per chosen expert
    a_widen(a, b.ff); a_widen(a, b.n_exp);
    b.score = a_wide(a, b.n_exp); b.w = a_wide(a, b.used); b.in = a_batch(a, b.embd);
    b.g = a_alloc((size_t)(rows * A_STRIDE(b.ff)) * 4); b.u = a_alloc((size_t)(rows * A_STRIDE(b.ff)) * 4);
    b.out = a_alloc((size_t)(rows * A_STRIDE(b.embd)) * 4);
    b.id = a_alloc((size_t)(a->batch * b.used) * 4); b.who = a_alloc((size_t)(a->batch * b.used) * 4);
    b.first = a_alloc((size_t)(b.n_exp + 1) * 4); b.count = a_alloc((size_t)b.n_exp * 4); b.order = a_alloc((size_t)b.n_exp * 4);
    int64_t stages = a->n_layer * (96 + 2 * (2 * EACH + 10 * b.used)) + 64;     // up to two a_moe per layer
    if (stages > a->stages) a->stages = stages;
}

void a_moe_load(arch *a, amoe *m, int64_t il) {
    int64_t w = a->n_embd;
    *m = (amoe){.act = A_SILU, .gating = MOE_SOFTMAX};
    m->n_exp = a_int(a, "expert_count", 0);
    m->used = a_int_at(a, "expert_used_count", il, 0);
    m->gating = (int32_t)a_int(a, "expert_gating_func", 0);
    if (!m->gating) m->gating = MOE_SOFTMAX;
    m->norm = (int32_t)a_int(a, "expert_weights_norm", 0);
    m->scale = a_float(a, "expert_weights_scale", 0);
    m->groups = a_int(a, "expert_group_count", 0); m->groups_used = a_int(a, "expert_group_used_count", 0);
    if (m->groups > 64 || (m->groups > 1 && (m->groups_used < 1 || m->groups_used > m->groups || m->n_exp % m->groups)))
        bare_fail("%lld of %lld groups of experts", m->groups_used, m->groups);
    const gtensor *inp = a_tensor(a, il, "blk.%lld.ffn_gate_inp.weight");
    if (inp && (int64_t)inp->dims[1] < m->n_exp) m->n_exp = (int64_t)inp->dims[1];      // Nemotron 3 Puzzle: fewer in some layers
    if (m->n_exp < 1 || m->used < 1 || m->used > m->n_exp) bare_fail("%lld experts of %lld per token", m->used, m->n_exp);
    const gtensor *down = a_tensor(a, il, "blk.%lld.ffn_down_exps.weight"), *sh = a_tensor(a, il, "blk.%lld.ffn_up_shexp.weight");
    if (!down) bare_fail("no experts in layer %lld", il, 0);
    m->ff = (int64_t)down->dims[0];
    if (a_tensor(a, il, "blk.%lld.ffn_latent_down.weight") || a_tensor(a, il, "blk.%lld.ffn_routed_down.weight")) m->dim = (int64_t)down->dims[1];
    int64_t in = m->dim ? m->dim : w;
    m->eps = a->eps;
    m->inp = a_mat(a, il, "blk.%lld.ffn_gate_inp.weight", inp ? (int64_t)inp->dims[0] : w, m->n_exp, 1);
    m->inp_b = a_vec(a, il, "blk.%lld.ffn_gate_inp.bias", m->n_exp, 0);
    m->probs_b = a_vec(a, il, "blk.%lld.exp_probs_b.bias", m->n_exp, 0);
    if (!m->probs_b) m->probs_b = a_vec(a, il, "blk.%lld.exp_probs_b", m->n_exp, 0);
    m->step = m->ff;
    mat both = a_mat(a, il, "blk.%lld.ffn_gate_up_exps.weight", in, 2 * m->ff * m->n_exp, 0);
    if (both.w) {                           // of each expert the rows of the gate, then those of up
        m->step = 2 * m->ff;
        m->gate = both; m->up = a_slice(&both, m->ff, both.rows - m->ff);
    } else {
        m->gate = a_mat(a, il, "blk.%lld.ffn_gate_exps.weight", in, m->ff * m->n_exp, 0);
        m->up = a_mat(a, il, "blk.%lld.ffn_up_exps.weight", in, m->ff * m->n_exp, 1);
    }
    m->down = a_mat(a, il, "blk.%lld.ffn_down_exps.weight", m->ff, in * m->n_exp, 1);
    if (sh) {
        m->sh_ff = (int64_t)sh->dims[1];
        if (m->dim && (int64_t)sh->dims[0] == m->dim) w = m->dim;
        m->sh_gate = a_mat(a, il, "blk.%lld.ffn_gate_shexp.weight", w, m->sh_ff, 0);
        m->sh_up = a_mat(a, il, "blk.%lld.ffn_up_shexp.weight", w, m->sh_ff, 1);
        m->sh_down = a_mat(a, il, "blk.%lld.ffn_down_shexp.weight", m->sh_ff, w, 1);
        m->sh_inp = a_mat(a, il, "blk.%lld.ffn_gate_inp_shexp.weight", w, 1, 0);
    }
    a_stream_add(m);
    a_moe_room(a, m);
}

typedef struct { const amoe *m; const float *x; float *y; int64_t e, first, n; } marg;

static void keep_groups(float *pick, int64_t size, int64_t groups, int64_t used) {      // -inf in the others
    float best[64];
    for (int64_t g = 0; g < groups; g++) {
        float a = -INFINITY, b2 = -INFINITY;
        for (int64_t i = g * size; i < (g + 1) * size; i++) if (pick[i] > a) { b2 = a; a = pick[i]; } else if (pick[i] > b2) b2 = pick[i];
        best[g] = a + b2;
    }
    for (int64_t k = groups - used; k > 0; k--) {
        int64_t worst = 0;
        for (int64_t g = 1; g < groups; g++) if (best[g] < best[worst]) worst = g;
        best[worst] = INFINITY;
        for (int64_t i = worst * size; i < (worst + 1) * size; i++) pick[i] = -INFINITY;
    }
}
// The k best of n, the best first; of equal ones the first. Most values are below the least of the best so far: 16 at a look.
static void k_best(const float *x, int64_t n, int64_t k, int32_t *id) {
    float best[k];
    int64_t have = 0;
    for (int64_t i = 0; i < n; i++) {
        if (have == k) {
            float32x4_t least = VF(best[k - 1]);
            while (i + 16 <= n) {
                uint32x4_t a = vorrq_u32(vcgtq_f32(vld1q_f32(x + i), least), vcgtq_f32(vld1q_f32(x + i + 4), least));
                a = vorrq_u32(a, vorrq_u32(vcgtq_f32(vld1q_f32(x + i + 8), least), vcgtq_f32(vld1q_f32(x + i + 12), least)));
                if (vmaxvq_u32(a)) break;
                i += 16;
            }
            while (i < n && !(x[i] > best[k - 1])) i++;
            if (i == n) return;
        } else have++;
        int64_t j = have - 1;
        for (; j > 0 && x[i] > best[j - 1]; j--) { best[j] = best[j - 1]; id[j] = id[j - 1]; }
        best[j] = x[i]; id[j] = (int32_t)i;
    }
}
static void choose_job(actx *c, int64_t t, void *p) {       // the experts of token t and their weights
    const amoe *m = ((marg *)p)->m;
    int64_t n = m->n_exp, k = m->used, at = t + ((marg *)p)->first;
    float *s = b.score + t * A_STRIDE(n), *w = b.w + at * A_STRIDE(k), *pick = c->scratch, sum = 0;
    int32_t *id = b.id + at * k;
    if (m->inp_b) k_axpy(s, m->inp_b, (size_t)n, 1.0f);
    if (m->by_logits) memcpy(pick, s, (size_t)n * 4);
    if (m->probs_b && m->bias_on_logits) for (int64_t i = 0; i < n; i++) pick[i] = s[i] + m->probs_b[i];
    if (m->gating == MOE_SOFTMAX) k_softmax(s, (size_t)n, 1.0f);
    else if (m->gating == MOE_SIGMOID) a_act(A_SIGMOID, s, (size_t)n);
    else if (m->gating == MOE_SQRT_SOFTPLUS) { a_act(A_SOFTPLUS, s, (size_t)n); for (int64_t i = 0; i < n; i++) s[i] = sqrtf(s[i]); }
    if (m->by_logits) {}
    else if (!m->probs_b) memcpy(pick, s, (size_t)n * 4);
    else if (!m->bias_on_logits) for (int64_t i = 0; i < n; i++) pick[i] = s[i] + m->probs_b[i];
    if (m->groups > 1) keep_groups(pick, n / m->groups, m->groups, m->groups_used);
    if (m->fixed) for (int64_t j = 0; j < k; j++) { id[j] = m->fixed[c->e->tokens[t] * k + j]; w[j] = s[id[j]]; }
    else {
        k_best(pick, n, k, id);
        for (int64_t j = 0; j < k; j++) {
            w[j] = s[id[j]];
            if (m->none && id[j] == n - 1) id[j] = 0, w[j] = 0; // any expert will do, times 0
            if (m->share) id[j] /= (int32_t)m->share;
        }
    }
    if (m->gating == MOE_SOFTMAX_CHOSEN) k_softmax(w, (size_t)k, 1.0f);
    if (m->norm) {
        for (int64_t j = 0; j < k; j++) sum += w[j];
        if (m->norm_eps > 0) sum += m->norm_eps;
        else if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
        for (int64_t j = 0; j < k; j++) w[j] /= sum;
    }
    if (m->scale != 0) for (int64_t j = 0; j < k; j++) w[j] *= m->scale;
    if (m->told) m->told(c, t, s, id, w, m->arg);
}
static void sort_job(actx *c, int64_t j, void *p) {         // who[first[e] .. first[e + 1]]: the tokens of expert e, by counting
    (void)j;
    const amoe *m = ((marg *)p)->m;
    int64_t all = c->n * m->used;
    memset(b.first, 0, (size_t)(m->n_exp + 1) * 4);
    for (int64_t i = 0; i < all; i++) b.first[b.id[i] + 1]++;
    for (int64_t e = 0; e < m->n_exp; e++) b.first[e + 1] += b.first[e];
    int32_t *at = (int32_t *)c->scratch;
    memcpy(at, b.first, (size_t)m->n_exp * 4);
    for (int64_t i = 0; i < all; i++) b.who[at[b.id[i]]++] = (int32_t)i;
    b.n_order = 0;
    for (int64_t e = 0; e < m->n_exp; e++) if ((b.count[e] = b.first[e + 1] - b.first[e])) b.order[b.n_order++] = (int32_t)e;
    if (!m->live) return;
    a_stream_plan(m->live, b.count, c->n, PLAN);
    memcpy(b.order, m->live->order, (size_t)b.n_order * 4);
}
static void fetch_job(actx *c, int64_t j, void *p) {        // one token: all of its experts at once
    const amoe *m = ((marg *)p)->m;
    (void)c; (void)j;
    memset(b.count, 0, (size_t)m->n_exp * 4);
    for (int64_t k = 0; k < m->used; k++) b.count[b.id[k]]++;
    a_stream_plan(m->live, b.count, 1, PLAN_ALL);
    for (int64_t i = 0; i <= m->live->n_order; i++) a_stream_ready(m->live, i);
}
static void ready_job(actx *c, int64_t j, void *p) { (void)c; (void)j; a_stream_ready(((marg *)p)->m->live, ((marg *)p)->e); }

// u = act(g) * u, or act(u) without a gate. Rows are A_STRIDE apart, so whole vectors may be read and written.
static void glu(int32_t act, float clamp, int first, float *g, float *u, int64_t n, int gated) {
    if (!gated) {
        if (clamp > 0) for (int64_t i = 0; i < n; i += 4) vst1q_f32(u + i, vminq_f32(vld1q_f32(u + i), VF(clamp)));
        a_act(act, u, (size_t)n);
        return;
    }
    if (act == A_SILU && clamp <= 0) {
        for (int64_t i = 0; i < n; i += 4) {
            float32x4_t x = vld1q_f32(g + i);
            vst1q_f32(u + i, vmulq_f32(vdivq_f32(x, vaddq_f32(VF(1), v_exp(vnegq_f32(x)))), vld1q_f32(u + i)));
        }
    } else if (act == A_GELU) for (int64_t i = 0; i < n; i += 4) vst1q_f32(u + i, vmulq_f32(v_gelu(vld1q_f32(g + i)), vld1q_f32(u + i)));
    else if (act == A_RELU) for (int64_t i = 0; i < n; i += 4) vst1q_f32(u + i, vmulq_f32(vmaxq_f32(vld1q_f32(g + i), VF(0)), vld1q_f32(u + i)));
    else if (act == MOE_OAI || act == A_SILU) {
        float top = act == MOE_OAI ? 7.0f : clamp, slope = act == MOE_OAI ? -1.702f : -1.0f, more = act == MOE_OAI ? 1.0f : 0.0f;
        float before = act == MOE_OAI || first ? top : INFINITY, after = act == MOE_OAI || first ? INFINITY : top;
        for (int64_t i = 0; i < n; i += 4) {
            float32x4_t x = vminq_f32(vld1q_f32(g + i), VF(before)), y = vmaxq_f32(vminq_f32(vld1q_f32(u + i), VF(top)), VF(-top));
            x = vminq_f32(vdivq_f32(x, vaddq_f32(VF(1), v_exp(vmulq_n_f32(x, slope)))), VF(after));
            vst1q_f32(u + i, vmulq_f32(x, vaddq_f32(y, VF(more))));
        }
    } else if (clamp <= 0) {
        a_act(act, g, (size_t)n);
        for (int64_t i = 0; i < n; i += 4) vst1q_f32(u + i, vmulq_f32(vld1q_f32(g + i), vld1q_f32(u + i)));
    } else bare_fail("clamped experts with activation %lld", act, 0);
}
static void expert_glu(const amoe *m, int64_t at, int64_t e, float *g, float *u) {     // at: token * used + rank
    int64_t ff = m->ff;
    int gated = m->gate.w != NULL;
    if (m->gate_b && gated) k_axpy(g, m->gate_b + e * ff, (size_t)ff, 1.0f);
    if (m->up_b) k_axpy(u, m->up_b + e * ff, (size_t)ff, 1.0f);
    if (m->weigh_first) {                   // the products are linear: weighing them is the same
        float s = b.w[at / m->used * A_STRIDE(m->used) + at % m->used];
        for (int64_t i = 0; i < ff; i++) { g[i] *= s; u[i] *= s; }
    }
    if (m->situ > 0) k_situ(u, g, (size_t)ff, m->situ, m->situ_linear); else glu(m->act, m->clamp, m->clamp_first, g, u, ff, gated);
}
static int64_t width(const actx *c, const amoe *m) { return m->dim ? m->dim : c->a->n_embd; }
enum { GATE, UP, DOWN };
static mat expert(const actx *c, const amoe *m, int which, int64_t e) {    // one matrix of expert e: nothing else knows where it is
    mat w = which == DOWN ? a_slice(&m->down, e * width(c, m), width(c, m)) : a_slice(which == GATE ? &m->gate : &m->up, e * (m->step ? m->step : m->ff), m->ff);
    if (m->live && w.w) w.w = a_stream_at(m->live, e, which);
    return w;
}
static void gather_job(actx *c, int64_t i, void *p) {
    const marg *g = p;
    int64_t w = width(c, g->m);
    memcpy(b.in + i * w, g->x + b.who[g->first + i] / g->m->used * w, (size_t)w * 4);
}
static void glu_job(actx *c, int64_t i, void *p) {          // for a prompt all of one expert, else one of each
    const marg *g = p;
    int64_t s = A_STRIDE(g->m->ff);
    (void)c;
    expert_glu(g->m, g->e < 0 ? i : b.who[g->first + i], g->e < 0 ? b.id[i] : g->e, b.g + i * s, b.u + i * s);
}
static void exp_norm_job(actx *c, int64_t i, void *p) {
    const marg *g = p;
    int64_t w = width(c, g->m);
    float *y = b.out + i * w;
    if (g->m->exp_norm) k_rmsnorm_eps(y, y, g->m->exp_norm + (g->e < 0 ? b.id[i] : g->e) * w, (size_t)w, g->m->eps);
    if (!g->m->exp_scale) return;
    k_mulv(y, g->m->exp_scale, (size_t)w);
    k_scale(y, (size_t)w, 1.0f / sqrtf(k_dotf(y, y, (size_t)w) / (float)w + g->m->eps));
}
static void scatter_job(actx *c, int64_t j, void *p) {      // 256 columns of all tokens: two of them may be the same token
    const marg *g = p;
    const amoe *m = g->m;
    int64_t w = m->down.w ? width(c, m) : A_STRIDE(m->ff);
    float *out = m->down.w ? b.out : b.u;
    for (int64_t i = 0; i < g->n; i++) {
        int64_t at = g->e < 0 ? i : b.who[g->first + i], t = at / m->used, e = g->e < 0 ? b.id[i] : g->e;
        float *y = g->y + t * w + j * 256, s = m->weigh_first ? 1.0f : b.w[t * A_STRIDE(m->used) + at % m->used];
        int64_t n = w - j * 256 < 256 ? w - j * 256 : 256;
        if (m->down_b) k_axpy(out + i * w + j * 256, m->down_b + e * w + j * 256, (size_t)n, 1.0f);
        k_axpy(y, out + i * w + j * 256, (size_t)n, s);
    }
}
static void zero_job(actx *c, int64_t t, void *p) {
    const marg *g = p;
    int64_t w = g->m->down.w ? width(c, g->m) : A_STRIDE(g->m->ff);
    memset(g->y + t * w, 0, (size_t)w * 4);
}
static void sum_norm_job(actx *c, int64_t t, void *p) {
    const marg *g = p;
    int64_t w = width(c, g->m);
    k_rmsnorm_eps(g->y + t * w, g->y + t * w, g->m->sum_norm, (size_t)w, g->m->eps);
}
static void shared_glu_job(actx *c, int64_t t, void *p) {
    const amoe *m = ((marg *)p)->m;
    int64_t s = A_STRIDE(m->sh_ff);
    (void)c;
    if (m->situ > 0) k_situ(b.u + t * s, b.g + t * s, (size_t)m->sh_ff, m->situ, m->situ_linear);
    else glu(m->act, m->sh_clamp, m->clamp_first, b.g + t * s, b.u + t * s, m->sh_ff, m->sh_gate.w != NULL);
}
static void shared_add_job(actx *c, int64_t t, void *p) {
    const marg *g = p;
    int64_t w = width(c, g->m);
    float s = g->m->sh_inp.w ? 1.0f / (1.0f + expf(-b.score[t * 32])) : 1.0f;
    if (g->m->sh_norm) k_rmsnorm_eps(b.out + t * w, b.out + t * w, g->m->sh_norm, (size_t)w, g->m->eps);
    k_axpy(g->y + t * w, b.out + t * w, (size_t)w, s);
}

static void route(actx *c, const amoe *m, const float *x) {
    int64_t s = m->route_s ? m->route_s : c->a->n_embd, n = c->n;
    if (m->route) x = m->route;
    for (int64_t at = 0; at < n; at += MAX_BATCH) {
        c->n = n - at < MAX_BATCH ? n - at : MAX_BATCH;
        a_mul(c, &m->inp, x + at * s, s, b.score + at * A_STRIDE(m->n_exp), A_STRIDE(m->n_exp));
    }
    c->n = n;
}
// ---- The experts of a prompt on the GPU. A thread of its own follows the disk and the GPU. A pass may give a layer in parts: the CPU
// computes what comes before the experts of one part while the GPU has the experts of the other. The experts of the layer that are
// not in memory are read as soon as the layer before is done with its places, and stay until the last part.
enum { GPU_LEAST = 32, JOBS = 2 };          // tokens from which on it pays; parts that wait or are at work
typedef struct { const amoe *m; const float *x; float *y; int64_t at, n; int last; } job;
static struct {
    job job[JOBS]; int64_t sent, taken;     // jobs so far
    dispatch_semaphore_t go, end;
    uint32_t *token, *pair, *each;          // [pair] its token; [token][used] its pairs; 0, 1, 2, ...
    float *weight;                          // [token] of the shared expert
} gpu;

static void gpu_rounds(const job *j, gx_layer *l, int64_t n) {          // n experts, in the order of b.order
    const amoe *m = j->m;
    stream *s = m->live;
    const mat *of[3] = {&m->gate, &m->up, &m->down};
    int64_t i = 0, open = 0, started = 0, base = gx_done();             // nothing is on its way
    gx_begin(l);
    while (i < n || open) {
        int64_t on = started - (gx_done() - base);
        int go = i == n;
        if (!go && on < GX_ROUNDS && (!s || a_stream_here(s, i))) {
            int64_t e = b.order[i], count = b.first[e + 1] - b.first[e];
            if (gx_room(count)) {
                const uint8_t *w[3];
                for (int k = 0; k < 3; k++) w[k] = s ? a_stream_at(s, e, k) : of[k]->w + e * (k == 2 ? of[k]->rows / m->n_exp : m->step ? m->step : m->ff) * of[k]->rb;
                gx_add(w, count);
                open = 1; i++;
                continue;
            }
            go = 1;
        }
        if (open && (go || !on) && on < GX_ROUNDS) { gx_go(); started++; open = 0; continue; }
        uint64_t t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        usleep(20);
        if (!on) a_stream_waited(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t);         // the disk is late
    }
}
static void gpu_job(const job *j) {
    const amoe *m = j->m;
    stream *s = m->live;
    int64_t all = j->n * m->used, pairs = 0;
    const int32_t *id = b.id + j->at * m->used;
    int32_t at[m->n_exp];
    memset(b.first, 0, (size_t)(m->n_exp + 1) * 4);
    for (int64_t i = 0; i < all; i++) b.first[id[i] + 1]++;
    b.n_order = 0;
    for (int64_t e = 0; e < m->n_exp; e++) if ((b.count[e] = b.first[e + 1])) b.order[b.n_order++] = (int32_t)e;
    if (s) {
        if (!j->at && !m->after) a_stream_guess(s);                     // the first layer: nobody could do it before
        a_stream_plan(s, b.count, j->n, j->last ? PLAN : PLAN_PART);
        memcpy(b.order, s->order, (size_t)b.n_order * 4);
    }
    for (int64_t i = 0; i < b.n_order; i++) { int32_t e = b.order[i]; at[e] = (int32_t)pairs; pairs += b.count[e]; }        // neighbours in the order of the work
    for (int64_t i = 0; i < all; i++) { uint32_t p = (uint32_t)at[id[i]]++; gpu.token[p] = (uint32_t)(i / m->used); gpu.pair[i] = p; }
    for (int64_t e = 0; e < m->n_exp; e++) b.first[e + 1] = b.first[e] + b.count[e];
    gx_layer l = {.cols = m->up.cols, .ff = m->ff, .used = m->used, .type = (int32_t)m->up.type, .down_type = (int32_t)m->down.type,
                  .x = j->x, .y = j->y, .token = gpu.token, .pair = gpu.pair, .weight = b.w + j->at * A_STRIDE(m->used), .ws = A_STRIDE(m->used), .tokens = j->n,
                  .pool = {m->pool}, .pool_bytes = {m->pool_bytes}, .bytes = {(size_t)(m->ff * m->up.rb), (size_t)(m->down.rows / m->n_exp * m->down.rb)}};
    gpu_rounds(j, &l, b.n_order);
    if (m->sh_up.w) {                       // like an expert that every token chose
        const mat *of[3] = {&m->sh_gate, &m->sh_up, &m->sh_down};
        gx_layer sh = {.cols = l.cols, .ff = m->sh_ff, .used = 1, .type = (int32_t)m->sh_up.type, .down_type = (int32_t)m->sh_down.type, .x = l.x, .y = l.y, .add = 1,
                       .token = gpu.each, .pair = gpu.each, .weight = gpu.weight + j->at, .ws = 1, .tokens = j->n, .bytes = {(size_t)(m->sh_up.rows * m->sh_up.rb), (size_t)(m->sh_down.rows * m->sh_down.rb)}};
        const uint8_t *w[3];
        for (int k = 0; k < 3; k++) { w[k] = of[k]->w; sh.pool[k] = w[k]; sh.pool_bytes[k] = sh.bytes[k == 2]; }
        gx_begin(&sh);
        gx_add(w, j->n);
        gx_go();
    }
    gx_wait();
}
static void *gpu_side(void *p) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        dispatch_semaphore_wait(gpu.go, DISPATCH_TIME_FOREVER);
        job j = gpu.job[gpu.taken++ % JOBS];
        gpu_job(&j);
        dispatch_semaphore_signal(gpu.end);
        if (!j.last || !j.m->live) continue;
        a_stream_settle(j.m->live);
        if (j.m->next) a_stream_guess(j.m->next->live);
    }
    return p;
}
static void weight_job(actx *c, int64_t t, void *p) { const marg *g = p; (void)c; gpu.weight[g->first + t] = g->m->sh_inp.w ? 1.0f / (1.0f + expf(-b.in[t * 32])) : 1.0f; }
static void start_job(actx *c, int64_t j, void *p) {
    const marg *g = p;
    (void)j;
    gpu.job[gpu.sent++ % JOBS] = (job){g->m, g->x, g->y, g->first, c->n, g->n != 0};
    dispatch_semaphore_signal(gpu.go);
}
static void finish_job(actx *c, int64_t j, void *p) { (void)c; (void)j; (void)p; dispatch_semaphore_wait(gpu.end, DISPATCH_TIME_FOREVER); }

void a_moe_send(actx *c, const amoe *m, int64_t at, int last, const float *x, float *y) {
    int64_t w = c->a->n_embd, n = c->n;
    marg g = {.m = m, .x = x + at * w, .y = y + at * w, .first = at, .n = last};
    route(c, m, g.x);
    a_for(c, n, choose_job, &g);
    if (m->sh_up.w) for (int64_t i = 0; i < n; i += MAX_BATCH) {
        marg part = {.m = m, .first = at + i};
        c->n = n - i < MAX_BATCH ? n - i : MAX_BATCH;
        if (m->sh_inp.w) a_mul(c, &m->sh_inp, g.x + i * w, w, b.in, 32);
        a_for(c, c->n, weight_job, &part);
    }
    c->n = n;
    a_for(c, 1, start_job, &g);
}
void a_moe_take(actx *c) { a_for(c, 1, finish_job, NULL); }

static int gpu_fits(const arch *a, const amoe *m) {
    const mat *g = &m->sh_gate, *u = &m->sh_up, *d = &m->sh_down;
    if (u->w && (!g->w || !d->w || g->type != u->type || (m->sh_ff & 255) || u->cols != a->n_embd || d->rows != a->n_embd || m->sh_norm || m->sh_clamp > 0 || !gx_can(u->type, d->type))) return 0;
    return m->n_exp && m->gate.w && m->up.w && m->down.w && m->act == A_SILU && !m->gate_b && !m->up_b && !m->down_b && !m->weigh_first && !m->dim && m->clamp <= 0
        && m->situ <= 0 && !m->share && !m->exp_norm && !m->exp_scale && !m->sum_norm && !m->told && !m->fixed && m->gate.type == m->up.type && m->up.cols == a->n_embd
        && m->down.rows == a->n_embd * m->n_exp && !(m->ff & 255) && !(a->n_embd & 255) && gx_can(m->up.type, m->down.type);
}
int a_moe_with_gpu;
static int show(const void *at, int64_t bytes, int always) { return gx_share(at, (size_t)bytes, always); }
int a_moe_gpu(arch *a, amoe *const *list, int64_t n) {
    if (!n || a->batch <= MAX_BATCH || a->batch > GX_PAIRS || !gx_open()) return 0;
    for (int64_t i = 0; i < n; i++) if (!gpu_fits(a, list[i]) || !list[i]->live != !list[0]->live) return 0;
    int64_t pairs = a->batch * b.used, bytes;
    gpu.token = a_alloc((size_t)pairs * 4); gpu.pair = a_alloc((size_t)pairs * 4); gpu.each = a_alloc((size_t)a->batch * 4); gpu.weight = a_alloc((size_t)a->batch * 4);
    for (int64_t i = 0; i < a->batch; i++) gpu.each[i] = (uint32_t)i;
    int ok = show(gpu.token, pairs * 4, 1) && show(gpu.pair, pairs * 4, 1) && show(gpu.each, a->batch * 4, 1) && show(gpu.weight, a->batch * 4, 1)
        && show(b.w, a->batch * A_STRIDE(b.used) * 4, 1);
    for (int64_t i = 0; i < n && ok; i++) {
        amoe *m = list[i];
        const mat *sh[3] = {&m->sh_gate, &m->sh_up, &m->sh_down}, *of[3] = {&m->gate, &m->up, &m->down};
        for (int k = 0; k < 3 && ok; k++) if (sh[k]->w) ok = show(sh[k]->w, sh[k]->rows * sh[k]->rb, 0);
        if (!ok) break;
        const uint8_t *from = of[0]->w, *to = from;
        for (int k = 0; k < 3; k++) {
            if (of[k]->w < from) from = of[k]->w;
            if (of[k]->w + of[k]->rows * of[k]->rb > to) to = of[k]->w + of[k]->rows * of[k]->rb;
        }
        m->pool = m->live ? m->live->pool : from;
        m->pool_bytes = (size_t)(m->live ? m->live->slots * m->live->room : to - from);
        ok = show(m->pool, (int64_t)m->pool_bytes, 0);
    }
    if (ok && list[0]->live) { const uint8_t *lent = a_stream_lent(&bytes); ok = show(lent, bytes, 1); }
    pthread_t thread;
    gpu.go = dispatch_semaphore_create(0); gpu.end = dispatch_semaphore_create(0);
    if (!ok || pthread_create(&thread, NULL, gpu_side, NULL)) return 0;
    gx_size(a->n_embd, b.ff);
    for (int64_t i = 0; i < n; i++) { list[i]->gpu = 1; list[i]->next = i + 1 < n ? list[i + 1] : NULL; list[i]->after = i > 0; }
    return a_moe_with_gpu = 1;
}
void a_moe_show(const float *at, int64_t floats) { if (!model_cpu && gx_open()) show(at, floats * 4, 1); }

static void experts(actx *c, const amoe *m, const float *x, float *y) {
    int64_t w = width(c, m), ff = m->ff, fs = A_STRIDE(ff), n = c->n, ws = m->down.w ? w : fs;
    marg g = {.m = m, .x = x, .y = y, .e = -1, .n = m->used};
    route(c, m, x);
    a_for(c, n, choose_job, &g);
    a_for_nowait(c, n, zero_job, &g);
    if (n == 1) {                           // the same number of stages whatever was chosen: a helper may come late
        if (m->live) a_for(c, 1, fetch_job, &g);
        a_prep(c, x, w, w);
        for (int64_t k = 0; k < m->used; k++) {
            mat gate = expert(c, m, GATE, b.id[k]), up = expert(c, m, UP, b.id[k]);
            if (m->gate.w) a_mulp(c, &gate, b.g + k * fs, fs);
            a_mulp(c, &up, b.u + k * fs, fs);
        }
        a_barrier(c);
        a_for(c, m->used, glu_job, &g);
        if (m->down.w) for (int64_t k = 0; k < m->used; k++) {
            mat down = expert(c, m, DOWN, b.id[k]);
            a_mul(c, &down, b.u + k * fs, fs, b.out + k * w, w);
        }
        if (m->exp_norm || m->exp_scale) a_for(c, m->used, exp_norm_job, &g);
        a_for(c, (ws + 255) / 256, scatter_job, &g);
    } else {
        a_for(c, 1, sort_job, &g);
        // Counters for all experts would be 200000 for 48 layers of 128 experts, and all of them are cleared before each pass, also
        // for one token.
        aturns turns;
        a_turns(c, &turns, EACH);
        for (int64_t i = 0; i < b.n_order; i++) {
            int64_t e = b.order[i], all = b.first[e + 1] - b.first[e];
            mat gate = expert(c, m, GATE, e), up = expert(c, m, UP, e), down = expert(c, m, DOWN, e);
            for (int64_t at = 0; at < all; at += MAX_BATCH) {
                marg h = g;
                h.e = e; h.first = b.first[e] + at; h.n = all - at < MAX_BATCH ? all - at : MAX_BATCH;
                a_turn(c, &turns);
                if (m->live && !at) { marg r = {.m = m, .e = i}; a_for(c, 1, ready_job, &r); }
                a_for(c, h.n, gather_job, &h);
                a_prep_n(c, h.n, b.in, w, w);
                if (m->gate.w) a_mulp_n(c, h.n, &gate, b.g, fs);
                a_mulp_n(c, h.n, &up, b.u, fs);
                a_barrier(c);
                a_for(c, h.n, glu_job, &h);
                if (m->down.w) {
                    a_prep_n(c, h.n, b.u, fs, ff);
                    a_mulp_n(c, h.n, &down, b.out, w);
                    a_barrier(c);
                }
                if (m->exp_norm || m->exp_scale) a_for(c, h.n, exp_norm_job, &h);
                a_for(c, (ws + 255) / 256, scatter_job, &h);
            }
        }
        a_turns_end(c, &turns);
        if (m->live) { marg r = {.m = m, .e = b.n_order}; a_for(c, 1, ready_job, &r); }
    }
    if (m->sum_norm) a_for(c, n, sum_norm_job, &g);
}

static void shared(actx *c, const amoe *m, const float *x, float *y) {
    int64_t w = width(c, m), s = A_STRIDE(m->sh_ff), n = c->n;
    marg g = {.m = m};
    for (int64_t at = 0; at < n; at += MAX_BATCH) {
        c->n = n - at < MAX_BATCH ? n - at : MAX_BATCH;
        g.y = y + at * w;
        a_prep(c, x + at * w, w, w);
        if (m->sh_gate.w) a_mulp(c, &m->sh_gate, b.g, s);
        a_mulp(c, &m->sh_up, b.u, s);
        if (m->sh_inp.w) a_mulp(c, &m->sh_inp, b.score, 32);
        a_barrier(c);
        a_for(c, c->n, shared_glu_job, &g);
        a_mul(c, &m->sh_down, b.u, s, m->n_exp ? b.out : g.y, w);
        if (m->n_exp) a_for(c, c->n, shared_add_job, &g);
    }
    c->n = n;
}

void a_moe(actx *c, const amoe *m, const float *x, float *y) {
    if (m->gpu && c->n >= GPU_LEAST) { a_moe_send(c, m, 0, 1, x, y); a_moe_take(c); return; }
    if (m->n_exp && m->inp.cols != c->a->n_embd && !m->route_s) bare_fail("a router with %lld columns", m->inp.cols, 0);
    if (m->n_exp > b.n_exp || m->used > b.used || m->ff > b.ff || m->sh_ff > b.ff) bare_fail("a_moe_room was not called", 0, 0);
    if (m->n_exp) experts(c, m, x, y);
    if (m->sh_up.w && (!m->dim || m->sh_inside)) shared(c, m, m->sh_x ? m->sh_x : x, y);
}
