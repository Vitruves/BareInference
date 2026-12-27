// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Mixture of experts: the router's choice, then the products of the chosen experts. See moe.h.
#include "moe.h"
#include "few.h"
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
    if (b.used * FEW_TOKENS > rows) rows = b.used * FEW_TOKENS;             // a few tokens: a row per chosen expert
    a_widen(a, b.ff); a_widen(a, b.n_exp);
    b.score = a_wide(a, b.n_exp); b.w = a_wide(a, b.used); b.in = a_batch(a, b.embd);
    b.g = a_alloc((size_t)(rows * A_STRIDE(b.ff)) * 4); b.u = a_alloc((size_t)(rows * A_STRIDE(b.ff)) * 4);
    b.out = a_alloc((size_t)(rows * A_STRIDE(b.embd)) * 4);
    b.id = a_alloc((size_t)(a->batch * b.used) * 4); b.who = a_alloc((size_t)(a->batch * b.used) * 4);
    b.first = a_alloc((size_t)(b.n_exp + 1) * 4); b.count = a_alloc((size_t)b.n_exp * 4); b.order = a_alloc((size_t)b.n_exp * 4);
    int64_t stages = a->n_layer * (96 + 2 * (2 * EACH + 4 * FEW_TOKENS * b.used + 10 * b.used)) + 64;     // up to two a_moe per layer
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
enum { GATE, UP, DOWN };
static void plan_few(const actx *c, const amoe *m) {        // a few tokens: all of their experts at once
    memset(b.count, 0, (size_t)m->n_exp * 4);
    for (int64_t k = 0; k < c->n * m->used; k++) b.count[b.id[k]]++;
    a_stream_plan(m->live, b.count, c->n, PLAN_ALL);
}
static void fetch_job(actx *c, int64_t j, void *p) {
    const amoe *m = ((marg *)p)->m;
    (void)j;
    plan_few(c, m);
    a_stream_wait_few(DOWN);
}
static void ready_job(actx *c, int64_t j, void *p) { (void)c; (void)j; a_stream_ready(((marg *)p)->m->live, ((marg *)p)->e); }

// u = act(g) * u, or act(u) without a gate. Rows are A_STRIDE apart, so whole vectors may be read and written.
static void glu(int32_t act, float clamp, int first, float *g, float *u, int64_t n, int gated) {
    if (!gated) {
        if (clamp > 0) k_at_most(u, (size_t)n, clamp);
        a_act(act, u, (size_t)n);
        return;
    }
    if (act == A_SILU && clamp <= 0) k_silu_mul(u, g, (size_t)n);
    else if (act == A_GELU) k_gelu_mul(u, g, (size_t)n);
    else if (act == A_RELU) k_relu_mul(u, g, (size_t)n);
    else if (act == MOE_OAI || act == A_SILU) {
        float top = act == MOE_OAI ? 7.0f : clamp, before = act == MOE_OAI || first ? top : INFINITY, after = act == MOE_OAI || first ? INFINITY : top;
        k_silu_mul_clamped(u, g, (size_t)n, (float[5]){before, act == MOE_OAI ? 1.702f : 1.0f, after, top, act == MOE_OAI ? 1.0f : 0.0f});
    } else if (clamp <= 0) {
        a_act(act, g, (size_t)n);
        k_mulv(u, g, (size_t)n);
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
// ---- one token or a few: 8-slot ring of expert routing plans so helpers whose
// jobs were stolen by take_back can finish reading their layer's plan safely.
enum { ROWS_SINGLE = 1, ROWS_PAIRED = 2, ROWS_STREAM = 4, ROWS_METAL = 8, FEW_RING = 8 };
static mfew few_ring[FEW_RING];
static float *partials_ring[FEW_RING];
static uint64_t few_seq;
static mfew *few_cur;
int a_moe_decode_gpu;
static void few_open(const engine *e) {
    const model *m = e->arch;
    int64_t all = FEW_TOKENS * b.used, wide = (b.ff + 127) & ~(int64_t)127;
    for (int s = 0; s < FEW_RING; s++) {
        engine *mid = a_alloc((size_t)all * sizeof *mid);
        model *of = a_alloc((size_t)all * sizeof *of);
        uint8_t *pack = a_alloc((size_t)(all * wide * 8));
        float *exact = m->xact ? a_alloc((size_t)(all * wide * 4)) : NULL;
        few_ring[s].pair = a_alloc((size_t)all * sizeof *few_ring[s].pair);
        few_ring[s].turn = a_alloc((size_t)all * sizeof *few_ring[s].turn);
        for (int64_t k = 0; k < all; k++) {
            of[k] = *m; of[k].xact = exact ? exact + k * wide : NULL;
            mid[k] = *e; mid[k].arch = of + k; mid[k].few = mid + k; mid[k].width = wide; mid[k].pack = pack + k * wide * 8;
            few_ring[s].pair[k].mid = mid + k;
        }
    }
    few_cur = &few_ring[0];
}
static void few_glu(const amoe *m, mpair *p) {
    int64_t all = FEW_TOKENS * b.used;
    for (int s = 0; s < FEW_RING; s++) {
        int64_t idx = p - few_ring[s].pair;
        if ((uint64_t)idx < (uint64_t)all) { expert_glu(m, idx, p->e, p->g, p->u); return; }
    }
    expert_glu(m, p - few_cur->pair, p->e, p->g, p->u);
}
static int pair_down(const amoe *m, int64_t n) {
    return n == 2 && (m->few & ROWS_PAIRED) && m->rows[2].both && m->used <= DOWN_RANKS && !m->down_b && !m->share && !m->fixed && !m->none;
}
// One submission can be in flight. Its consumer finishes before the next
// routing plan. If Metal trails the CPU by more than the work it replaces,
// try a smaller batch, then give the CPU a few batches before probing again.
static struct {
    uint64_t start;
    int64_t limit, skip;
} overlap;

void a_moe_wait_gpu(void) {
    mfew *f = few_cur;
    uint64_t ready = __builtin_arm_rsr64("cntvct_el0");
    gx_decode_wait();
    uint64_t wait = __builtin_arm_rsr64("cntvct_el0") - ready;
    int64_t cap = (f->pairs * 2 + 2) / 3;
    if (cap < 1) cap = 1;
    uint64_t span = ready - overlap.start;
    if (wait > span / 8) {
        if (f->gpu > 1) overlap.limit = f->gpu - 1;
        else { overlap.limit = 1; overlap.skip = 4; }
    } else if (wait <= span / 24 && overlap.limit < cap) {
        overlap.limit++;
    }
}

static int exact_ready;
// Giving experts to Metal pays on some Macs and not on others, and on the same Mac less when it is warm: a_share_choose (core.c)
// times passes with and without it and sets this before each pass. Nothing else may change it while threads are in a pass.
int a_moe_share = 1;

// Give the GPU resident experts in parallel with CPU shared & remaining routed
// experts. When exact_ready is active, Metal computes the full gate+pack+down
// pipeline via gx_project and deposits results directly into f->done[].
static int64_t send_resident(const actx *c, const amoe *m, mfew *f, float **full_out) {
    *full_out = NULL;
    int64_t count = f->here - 2 * f->same[0];
    int64_t reads = m->live ? (m->live->n_order - m->live->n_here) : 0;
    if (!a_moe_share || count < 1 || (f->pairs == 1 && !m->sh_up.w)) return 0;
    if (overlap.skip) { overlap.skip--; return 0; }
    int64_t cap = exact_ready ? (reads > 0 ? (f->pairs * 3 + 3) / 4 : (f->pairs * 2 + 2) / 3)
                              : (reads > 0 ? (f->pairs + 1) / 2 : (f->pairs + 2) / 3);
    if (cap < 1) cap = 1;
    if (count > cap) count = cap;
    if (count > overlap.limit) count = overlap.limit;
    gx_codes x[FEW_TOKENS];
    for (int64_t t = 0; t < c->n; t++) {
        const engine *e = a_engine(c, t);
        x[t] = (gx_codes){e->pack, (const float *)(e->pack + e->width)};
    }
    if (exact_ready && gx_decode_open(m->down.type)) {
        int32_t no_lo = m->down.type != TYPE_Q8_0 && m->down.type != TYPE_B8 && m->down.type != TYPE_B12 && m->down.type != TYPE_B16;
        gx_experts batch = {.type = m->up.type, .down = m->down.type, .ff = f->ff,
                            .wide = !no_lo, .count = count, .unit = m->act == MOE_OAI ? GX_OAI : GX_SILU};
        for (int64_t i = 0; i < count; i++) {
            const mpair *p = f->turn[i];
            int t = (int)(p->in != c->e);
            int64_t k = p - f->pair;
            batch.pair[i].token = t;
            batch.pair[i].bias[0] = m->gate_b ? m->gate_b + p->e * m->ff : NULL;
            batch.pair[i].bias[1] = m->up_b ? m->up_b + p->e * m->ff : NULL;
            batch.pair[i].weight = m->weigh_first ? b.w[(k / m->used) * A_STRIDE(m->used) + (k % m->used)] : 1.0f;
            batch.pair[i].w[0] = p->w[0];
            batch.pair[i].w[1] = p->w[1];
            batch.pair[i].w[2] = p->w[2];
        }
        overlap.start = __builtin_arm_rsr64("cntvct_el0");
        float *pout = gx_project(f->w, c->n, x, &batch, 1);
        if (pout) {
            *full_out = pout;
            return count;
        }
    }
    gx_gate g[GX_DECODE];
    for (int64_t i = 0; i < count; i++) {
        const mpair *p = f->turn[i];
        g[i] = (gx_gate){p->w[0], p->w[1], p->in != c->e};
    }
    int64_t bytes = 0;
    const uint8_t *lent = m->live ? a_stream_lent(&bytes) : NULL;
    gx_span primary = {m->pool, m->pool_bytes}, staging = {lent, (size_t)bytes};
    overlap.start = __builtin_arm_rsr64("cntvct_el0");
    float *out = gx_decode(m->up.type, primary, staging, f->w, f->ff, count, g, c->n, x);
    if (!out) return 0;
    for (int64_t i = 0; i < count; i++) {
        f->turn[i]->g = out + 2 * i * f->ff;
        f->turn[i]->u = out + (2 * i + 1) * f->ff;
    }
    return count;
}
static void few_job(actx *c, int64_t j, void *p) {          // starts the reads of those that are not in memory
    const marg *g = p;
    const amoe *m = g->m;
    int64_t all = c->n * m->used, at = 0;
    (void)j;
    if (m->live) plan_few(c, m);
    if (!few_ring[0].pair) few_open(c->e);
    int slot = (int)((few_seq++) & (FEW_RING - 1));
    mfew *f = few_cur = &few_ring[slot];
    float *cur_partials = partials_ring[slot];
    memcpy(f->r, m->rows, sizeof f->r);
    int64_t down = m->down.type;            // formats that read the activations with 15 bits
    int32_t no_lo = down != TYPE_Q8_0 && down != TYPE_B8 && down != TYPE_B12 && down != TYPE_B16;
    f->m = m; f->ff = m->ff; f->w = width(c, m); f->used = m->used; f->pairs = f->here = all;
    f->g = b.g; f->u = b.u; f->y = g->y; f->bias = m->down_b;
    f->glu = m->act == A_SILU && m->gate.w && m->clamp <= 0 && !m->gate_b && !m->up_b && !m->weigh_first && m->situ <= 0 ? NULL : few_glu;
    int64_t twin[all];                      // the pair of the other token with the same expert, or -1
    for (int64_t k = 0; k < all; k++) twin[k] = -1;
    if ((m->few & ROWS_PAIRED) && c->n == 2) for (int64_t i = 0; i < m->used; i++) for (int64_t k = m->used; k < all; k++) if (b.id[i] == b.id[k]) twin[i] = k, twin[k] = i;
    if (pair_down(m, c->n)) for (int64_t k = 0; k < all; k++)
        f->down_rank[k] = twin[k] < 0 ? -1 : (int32_t)((k < m->used ? twin[k] : k) - m->used);
    for (int late = 0; late < 2; late++) {
        f->same[late] = 0;
        for (int part = 0; part < 3; part++) for (int64_t i = 0; i < (part ? m->used : all); i++) {     // those of one token; of both, for the first; for the second
            int64_t k = part < 2 ? i : twin[i];
            if (k < 0 || (twin[k] < 0) == (part > 0)) continue;
            mpair *q = f->pair + k;
            int32_t e = b.id[k];
            if ((m->live && m->live->mark[e] >= 0) != late) continue;
            f->same[late] += part == 1;
            for (int i = 0; i < 3; i++) q->w[i] = expert(c, m, i, e).w;
            q->in = a_engine(c, k / m->used); q->e = e; ((model *)q->mid->arch)->no_lo = no_lo;
            if (part == 1) q->mid->few = f->pair[twin[k]].mid;     // second activation for rows_down_both
            q->weight = m->weigh_first ? 1.0f : b.w[k / m->used * A_STRIDE(m->used) + k % m->used];
            q->g = f->g + at * m->ff; q->u = f->u + at * m->ff;
            f->turn[at++] = q;
        }
        if (!late) f->here = at;
    }
    f->gpu = 0;
    f->part = NULL;
    if ((m->few & ROWS_STREAM) && f->here) {
        float *gpu_full = NULL;
        if (m->few & ROWS_METAL) f->gpu = send_resident(c, m, f, &gpu_full);
        if (gpu_full || f->here < all) {
            f->part = cur_partials;
            memset(f->done, 0, sizeof f->done);
            if (gpu_full) {
                for (int64_t i = 0; i < f->gpu; i++) f->done[f->turn[i] - f->pair] = gpu_full + i * f->w;
            }
            for (int64_t i = f->gpu; i < f->here; i++) f->done[f->turn[i] - f->pair] = cur_partials + i * f->w;
        }
    }
}
// The regular Metal prompt kernels use half inputs. Generation instead
// consumes the same packed codes, scales and reduction order as the CPU.
// The choice covers the whole stack, including the prediction head.
int a_moe_gpu_full;

// Coalesce contiguous streamed expert pools into <= 512 MB Metal buffers so each
// layer's command buffer only wires a small slice in IOGPU while keeping the buffer table tiny.
static int share_live_pools(amoe *const *list, int64_t n) {
    const uint8_t *span = NULL;
    size_t span_bytes = 0;
    for (int64_t i = 0; i < n; i++) {
        const stream *s = list[i]->live;
        if (!s) continue;
        const uint8_t *p = s->pool;
        size_t b = (size_t)(s->slots * s->room);
        if (!b || gx_known(p, b)) continue;
        if (span && span + span_bytes == p && span_bytes + b <= (size_t)(512ULL << 20)) {
            span_bytes += b;
        } else {
            if (span && !gx_share(span, span_bytes, 0)) return 0;
            span = p;
            span_bytes = b;
        }
    }
    if (span && !gx_share(span, span_bytes, 0)) return 0;
    return 1;
}

static int exact_open(arch *a, amoe *const *list, int64_t n) {
    if (!n || !gx_pack_open(GX_SILU)) return 0;
    gx_decode_size(a->width > a->n_embd ? a->width : a->n_embd, b.ff);
    gx_decode_open(TYPE_Q4_0);
    gx_decode_open(TYPE_Q4_1);
    gx_decode_open(TYPE_Q4_K);
    gx_decode_open(TYPE_Q5_K);
    gx_decode_open(TYPE_Q6_K);
    for (int64_t i = 0; i < n; i++) {
        amoe *m = list[i];
        // The unit of gpt-oss and the biases of gate and up are in the kernel that packs the activation. Outside --gpu these
        // experts stay on the CPU: moe_few adds the bias of down only to the sums it makes itself. Rows that do not end at
        // 256 columns need a format made of blocks of 32, and no shared expert, whose quantizer is another.
        int plain = m->act == A_SILU && !m->gate_b && !m->up_b, odd = ((m->ff | a->n_embd) & 255) != 0;
        if (!m->used || m->used > GX_DECODE / FEW_TOKENS || !m->gate.w || !m->down.w ||
            m->gate.type != m->up.type || m->dim || m->route || m->route_s || m->sh_x ||
            (m->act != A_SILU && m->act != MOE_OAI) || !m->gate_b != !m->up_b || m->clamp > 0 || m->sh_clamp > 0 || m->situ > 0 ||
            (!plain && (!model_gpu_only || m->sh_up.w || !gx_pack_open(m->act == MOE_OAI ? GX_OAI : GX_SILU))) ||
            m->exp_norm || m->exp_scale || m->share || m->none ||
            ((m->ff | a->n_embd) & 31) || (m->sh_ff & 255) ||
            !gx_decode_open(m->up.type) || !gx_decode_open(m->down.type)) return 0;
        if (odd && (m->sh_up.w || !gx_decode_any(m->up.type) || !gx_decode_any(m->down.type))) return 0;
        if (m->sh_up.w && (!m->sh_gate.w || !m->sh_down.w || m->sh_gate.type != m->sh_up.type ||
            !gx_decode_open(m->sh_up.type) || !gx_decode_open(m->sh_down.type))) return 0;
    }
    int streamed = 0;
    if (!share_live_pools(list, n)) return 0;
    for (int64_t i = 0; i < n; i++) {
        amoe *m = list[i];
        if (m->live) {
            streamed = 1;
            m->pool = m->live->pool;
            m->pool_bytes = (size_t)(m->live->slots * m->live->room);
            // A layer may have no place of its own when memory is short: its experts are then in the lent places, shared below.
            if (m->pool_bytes && !gx_known(m->pool, m->pool_bytes) && !gx_share(m->pool, m->pool_bytes, 0)) return 0;
        } else {
            const mat *of[3] = {&m->gate, &m->up, &m->down};
            const uint8_t *from = of[0]->w, *to = from;
            for (int k = 0; k < 3; k++) if (of[k]->w) {
                if (of[k]->w < from) from = of[k]->w;
                if (of[k]->w + of[k]->rows * of[k]->rb > to) to = of[k]->w + of[k]->rows * of[k]->rb;
            }
            m->pool = from;
            m->pool_bytes = (size_t)(to - from);
            if (m->pool_bytes && !gx_known(m->pool, m->pool_bytes) && !gx_share(m->pool, m->pool_bytes, 0)) return 0;
        }
        const mat *weights[] = {&m->sh_gate, &m->sh_up, &m->sh_down};
        for (int k = 0; k < 3; k++) {
            const mat *w = weights[k];
            size_t bytes = (size_t)(w->rows * w->rb);
            if (w->w && !gx_known(w->w, bytes) && !gx_share(w->w, bytes, 0)) return 0;
        }
        const float *bias[] = {m->gate_b, m->up_b};
        for (int k = 0; k < 2; k++) {
            size_t bytes = (size_t)(m->ff * m->n_exp) * 4;
            if (bias[k] && !gx_known(bias[k], bytes) && !gx_share(bias[k], bytes, 0)) return 0;
        }
    }
    if (streamed) {
        int64_t bytes;
        const void *p = a_stream_lent(&bytes);
        if (!gx_known(p, (size_t)bytes) && !gx_share(p, (size_t)bytes, 0)) return 0;
    }
    return exact_ready = 1;
}

void a_moe_few(arch *a) {
    int64_t n;
    a_moe_decode_gpu = 0;
    exact_ready = 0;
    overlap.limit = 6;
    overlap.skip = 0;
    amoe *const *l = a_stream_layers(&n);
    int can_exact = !model_cpu && n && exact_open(a, l, n);
    // --gpu uses Metal for all expert projections; --gcpu shares resident & shared
    // expert projections between CPU NEON and Metal across all MoE models.
    a_moe_gpu_full = can_exact && model_gpu_only;
    if (a_moe_gpu_full) {
        for (int64_t i = 0; i < n; i++) l[i]->exact = 1;
        a_moe_with_gpu = a_moe_decode_gpu = 1;
    } else if (can_exact) {
        a_moe_with_gpu = a_moe_decode_gpu = 1;
    }
    int shared_pool = 0;
    for (int64_t i = 0; i < n; i++) {
        amoe *m = l[i];
        if (!m->n_exp || !m->down.w || m->exp_norm || m->exp_scale || ((m->ff | m->up.cols | m->down.cols | (m->dim ? m->dim : a->n_embd)) & 31)) continue;
        const mat *w[3] = {&m->gate, &m->up, &m->down};
        m->few = ROWS_SINGLE;
        for (int k = 0; k < 3; k++) if (w[k]->w) {
            arch_rows_of(a->e, w[k]->type, w[k]->cols, m->rows + k);
            if (!m->rows[k].run || m->rows[k].rb != w[k]->rb) m->few = 0;
        }
        if (m->few && (!m->gate.w || m->rows[0].both) && m->rows[1].both) m->few |= ROWS_PAIRED;
        if (m->few && m->gate.w && m->used <= DOWN_RANKS && !m->down_b && !m->route && !m->route_s && !m->dim) {
            if (!partials_ring[0]) {
                for (int s = 0; s < FEW_RING; s++)
                    partials_ring[s] = a_alloc((size_t)(2 * DOWN_RANKS * a->n_embd) * 4);
            }
            m->few |= ROWS_STREAM;
            if (!model_cpu && !model_gpu_only && gx_open()) {
                gx_decode_size(a->n_embd, b.ff);
                if (gx_decode_open(m->up.type)) {
                    if (!m->pool) {
                        if (m->live) {
                            if (!shared_pool) {
                                int64_t lb = 0;
                                const uint8_t *la = a_stream_lent(&lb);
                                share_live_pools(l, n);
                                if (la && lb > 0 && !gx_known(la, (size_t)lb)) gx_share(la, (size_t)lb, 0);
                                shared_pool = 1;
                            }
                            m->pool = m->live->pool;
                            m->pool_bytes = (size_t)(m->live->slots * m->live->room);
                        } else {
                            const uint8_t *from = w[0]->w, *to = from;
                            for (int k = 0; k < 3; k++) if (w[k]->w) {
                                if (w[k]->w < from) from = w[k]->w;
                                if (w[k]->w + w[k]->rows * w[k]->rb > to) to = w[k]->w + w[k]->rows * w[k]->rb;
                            }
                            m->pool = from;
                            m->pool_bytes = (size_t)(to - from);
                            if (m->pool_bytes && !gx_known(m->pool, m->pool_bytes)) gx_share(m->pool, m->pool_bytes, 0);
                        }
                    }
                    if (m->pool && gx_known(m->pool, m->pool_bytes)) {
                        m->few |= ROWS_METAL;
                        a_moe_with_gpu = a_moe_decode_gpu = 1;
                    }
                }
            }
        }
    }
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
    float *weight, *pair_w;                 // [token] of the shared expert; [pair] router weight if weigh_first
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
        // A single part already knows every choice. Reading the whole layer
        // ahead of a short prompt would fetch many experts it never uses.
        if (!j->last && !j->at && !m->after) a_stream_guess(s);
        a_stream_plan(s, b.count, j->n, j->last ? PLAN : PLAN_PART);
        memcpy(b.order, s->order, (size_t)b.n_order * 4);
    }
    for (int64_t i = 0; i < b.n_order; i++) { int32_t e = b.order[i]; at[e] = (int32_t)pairs; pairs += b.count[e]; }        // neighbours in the order of the work
    for (int64_t i = 0; i < all; i++) {
        uint32_t p = (uint32_t)at[id[i]]++;
        gpu.token[p] = (uint32_t)(i / m->used);
        gpu.pair[i] = p;
        if (m->weigh_first) gpu.pair_w[p] = b.w[(j->at + i / m->used) * A_STRIDE(m->used) + i % m->used];
    }
    for (int64_t e = 0; e < m->n_exp; e++) b.first[e + 1] = b.first[e] + b.count[e];
    gx_layer l = {.cols = m->up.cols, .ff = m->ff, .used = m->used, .type = (int32_t)m->up.type, .down_type = (int32_t)m->down.type,
                  .x = j->x, .y = j->y, .token = gpu.token, .pair = gpu.pair, .weight = b.w + j->at * A_STRIDE(m->used), .ws = A_STRIDE(m->used),
                  .pair_weight = m->weigh_first ? gpu.pair_w : NULL, .tokens = j->n,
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
        // Only split passes read ahead. Finish the last layer before the CPU
        // can start another plan (including the prediction head).
        int settle = j.last && j.at && j.m->live;
        if (settle && !j.m->next) a_stream_settle(j.m->live);
        dispatch_semaphore_signal(gpu.end);
        if (settle && j.m->next) {
            a_stream_settle(j.m->live);
            a_stream_guess(j.m->next->live);
        }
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
    return m->n_exp && m->gate.w && m->up.w && m->down.w && m->act == A_SILU && !m->gate_b && !m->up_b && !m->down_b && !m->dim && m->clamp <= 0
        && m->situ <= 0 && !m->share && !m->exp_norm && !m->exp_scale && !m->sum_norm && !m->told && !m->fixed && m->gate.type == m->up.type && m->up.cols == a->n_embd
        && m->down.rows == a->n_embd * m->n_exp && !(m->ff & 255) && !(a->n_embd & 255) && gx_can(m->up.type, m->down.type);
}
int a_moe_with_gpu;
static int show(const void *at, int64_t bytes, int always) { return gx_share(at, (size_t)bytes, always); }

int a_moe_gpu(arch *a, amoe *const *list, int64_t n) {
    if (model_cpu) return 0;
    while (n && list[n - 1]->decode_only) n--;
    if (!n || a->batch <= MAX_BATCH || a->batch > GX_PAIRS || !gx_open()) return 0;
    int any_wf = 0;
    for (int64_t i = 0; i < n; i++) {
        if (!gpu_fits(a, list[i]) || !list[i]->live != !list[0]->live) return 0;
        any_wf |= list[i]->weigh_first != 0;
    }
    int64_t pairs = a->batch * b.used, bytes;
    gpu.token = a_alloc((size_t)pairs * 4); gpu.pair = a_alloc((size_t)pairs * 4); gpu.each = a_alloc((size_t)a->batch * 4); gpu.weight = a_alloc((size_t)a->batch * 4);
    if (any_wf) gpu.pair_w = a_alloc((size_t)pairs * 4);
    for (int64_t i = 0; i < a->batch; i++) gpu.each[i] = (uint32_t)i;
    int ok = show(gpu.token, pairs * 4, 1) && show(gpu.pair, pairs * 4, 1) && show(gpu.each, a->batch * 4, 1) && show(gpu.weight, a->batch * 4, 1)
        && show(b.w, a->batch * A_STRIDE(b.used) * 4, 1) && (!any_wf || show(gpu.pair_w, pairs * 4, 1));
    if (ok && list[0]->live) ok = share_live_pools(list, n);
    for (int64_t i = 0; i < n && ok; i++) {
        amoe *m = list[i];
        const mat *sh[3] = {&m->sh_gate, &m->sh_up, &m->sh_down}, *of[3] = {&m->gate, &m->up, &m->down};
        for (int k = 0; k < 3 && ok; k++) if (sh[k]->w) ok = gx_known(sh[k]->w, (size_t)(sh[k]->rows * sh[k]->rb)) || show(sh[k]->w, sh[k]->rows * sh[k]->rb, 0);
        if (!ok) break;
        const uint8_t *from = of[0]->w, *to = from;
        for (int k = 0; k < 3; k++) {
            if (of[k]->w < from) from = of[k]->w;
            if (of[k]->w + of[k]->rows * of[k]->rb > to) to = of[k]->w + of[k]->rows * of[k]->rb;
        }
        m->pool = m->live ? m->live->pool : from;
        m->pool_bytes = (size_t)(m->live ? m->live->slots * m->live->room : to - from);
        if (!gx_known(m->pool, m->pool_bytes)) ok = show(m->pool, (int64_t)m->pool_bytes, 0);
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

// The shared expert has no dependency on the router. For a few tokens its result
// can wait in b.out while moe_few uses b.g and b.u for the routed experts.
static void shared_product(actx *c, const amoe *m, float *out) {
    int64_t s = A_STRIDE(m->sh_ff);
    if (m->sh_gate.w) a_mulp(c, &m->sh_gate, b.g, s);
    a_mulp(c, &m->sh_up, b.u, s);
    if (m->sh_inp.w) a_mulp(c, &m->sh_inp, b.score, 32);
    a_barrier(c);
    a_prep_after(c, shared_glu_job, &(marg){.m = m}, b.u, s, m->sh_ff);
    a_mulp(c, &m->sh_down, out, width(c, m));
    a_barrier(c);
}

// Keep the shared and routed reductions separate. The CPU still applies
// the router weights in their original rank order after the Metal fence.
static float *projected, *shared_result;
static void plan_job(actx *c, int64_t j, void *p) {
    (void)j;
    plan_few(c, p);
}
static void project_job(actx *c, int64_t j, void *p) {
    (void)j;
    const amoe *m = p;
    gx_experts batch[2];
    gx_codes x[FEW_TOKENS];
    for (int64_t t = 0; t < c->n; t++) {
        const engine *e = a_engine(c, t);
        x[t] = (gx_codes){e->pack, (const float *)(e->pack + e->width)};
    }
    int groups = 1 + (model_gpu_only && m->sh_up.w);
    for (int sh = 0; sh < groups; sh++) {
        gx_experts *g = batch + sh;
        g->type = sh ? m->sh_up.type : m->up.type;
        g->down = sh ? m->sh_down.type : m->down.type;
        g->ff = sh ? m->sh_ff : m->ff;
        g->wide = sh && !((model *)c->e->arch)->no_lo;
        g->unit = !sh && m->act == MOE_OAI ? GX_OAI : GX_SILU;
        int64_t used = sh ? 1 : m->used;
        g->count = c->n * used;
        for (int64_t i = 0; i < g->count; i++) {
            int t = (int)(i / used);
            g->pair[i].token = t;
            g->pair[i].bias[0] = !sh && m->gate_b ? m->gate_b + b.id[i] * m->ff : NULL;
            g->pair[i].bias[1] = !sh && m->up_b ? m->up_b + b.id[i] * m->ff : NULL;
            g->pair[i].weight = !sh && m->weigh_first ? b.w[t * A_STRIDE(used) + i % used] : 1.0f;
            if (sh) {
                g->pair[i].w[0] = m->sh_gate.w;
                g->pair[i].w[1] = m->sh_up.w;
                g->pair[i].w[2] = m->sh_down.w;
            } else for (int k = 0; k < 3; k++) g->pair[i].w[k] = expert(c, m, k, b.id[i]).w;
        }
    }
    int64_t w = c->a->n_embd;
    if (m->live && m->live->n_here != m->live->n_order) {
        // Overlap resident expert & shared expert projections on Metal while missed experts stream from NVMe!
        gx_experts res = batch[0], miss = batch[0];
        int map_res[GX_DECODE], map_miss[GX_DECODE];
        res.count = miss.count = 0;
        for (int64_t i = 0; i < batch[0].count; i++) {
            if (m->live->mark[b.id[i]] < 0) {
                map_res[res.count] = (int)i;
                res.pair[res.count++] = batch[0].pair[i];
            } else {
                map_miss[miss.count] = (int)i;
                miss.pair[miss.count++] = batch[0].pair[i];
            }
        }
        if (res.count > 0 || groups == 2) {
            static float *early_buf;
            if (!early_buf) early_buf = a_alloc((size_t)(GX_DECODE * 65536));
            gx_experts early_b[2];
            int n_early = 0;
            if (res.count > 0) early_b[n_early++] = res;
            if (groups == 2) early_b[n_early++] = batch[1];
            float *out = gx_project(w, c->n, x, early_b, n_early);
            if (!out) bare_fail("cannot submit resident experts to Metal", 0, 0);
            a_stream_wait_few(DOWN);
            gx_decode_wait();
            if (groups == 2) memcpy(b.out, out + res.count * w, (size_t)(c->n * w) * 4);
            if (res.count > 0) memcpy(early_buf, out, (size_t)(res.count * w) * 4);
            float *mout = gx_project(w, c->n, x, &miss, 1);
            if (!mout) bare_fail("cannot submit streamed experts to Metal", 0, 0);
            gx_decode_wait();
            for (int i = 0; i < miss.count; i++)
                memcpy(early_buf + (res.count + i) * w, mout + i * w, (size_t)w * 4);
            for (int i = 0; i < res.count; i++)
                memcpy(mout + map_res[i] * w, early_buf + i * w, (size_t)w * 4);
            for (int i = 0; i < miss.count; i++)
                memcpy(mout + map_miss[i] * w, early_buf + (res.count + i) * w, (size_t)w * 4);
            projected = mout;
            shared_result = NULL;
            return;
        }
        a_stream_wait_few(DOWN);
    }
    projected = gx_project(w, c->n, x, batch, groups);
    if (!projected) bare_fail("cannot submit expert projections to Metal", 0, 0);
    shared_result = groups == 2 ? projected + c->n * m->used * w : NULL;
    gx_decode_wait();
}
static void reduce_job(actx *c, int64_t j, void *p) {         // 256 columns, or those that are left
    const marg *g = p;
    const amoe *m = g->m;
    int64_t w = c->a->n_embd, len = w - j * 256 < 256 ? w - j * 256 : 256;
    for (int64_t t = 0; t < c->n; t++) {
        float *y = g->y + t * w + j * 256;
        if (shared_result)
            memcpy(b.out + t * w + j * 256, shared_result + t * w + j * 256, (size_t)len * 4);
        memset(y, 0, (size_t)len * 4);
        for (int64_t i = 0; i < m->used; i++) {
            int64_t k = t * m->used + i;
            float *v = projected + k * w + j * 256;
            if (m->down_b) k_axpy(v, m->down_b + b.id[k] * w + j * 256, (size_t)len, 1.0f);
            k_axpy(y, v, (size_t)len, m->weigh_first ? 1.0f : b.w[t * A_STRIDE(m->used) + i]);
        }
    }
}
static void metal_few(actx *c, marg *g) {
    const amoe *m = g->m;
    if (m->live) a_for(c, 1, plan_job, (void *)m);
    // The GPU worker and NEON read the same packed input. The first
    // barrier in shared_product protects it until gx_project has copied
    // the codes. Only then may the CPU pack its intermediate activation.
    a_for_nowait(c, 1, project_job, (void *)m);
    if (!model_gpu_only && m->sh_up.w) shared_product(c, m, b.out);
    else {
        if (m->sh_inp.w) a_mulp(c, &m->sh_inp, b.score, 32);
        a_barrier(c);
    }
    a_for(c, (c->a->n_embd + 255) / 256, reduce_job, g);
    if (m->sum_norm) a_for(c, c->n, sum_norm_job, g);
    if (m->sh_up.w) a_for(c, c->n, shared_add_job, g);
}

// The short-prompt path groups tokens by expert. A run of experts
// selected just once can use the decode kernels, with the prompt's
// original activation precision and scatter order. Keep the stream
// slots until the entire command completes.
static void prompt_project_job(actx *c, int64_t j, void *p) {
    (void)j;
    const marg *g = p;
    const amoe *m = g->m;
    int64_t w = c->a->n_embd;
    gx_experts batch = {.type = m->up.type, .down = m->down.type, .ff = m->ff, .count = g->n,
                        .wide = !((model *)c->e->arch)->no_lo, .unit = m->act == MOE_OAI ? GX_OAI : GX_SILU};
    gx_codes x[GX_DECODE];
    if (m->live) a_stream_ready(m->live, g->first);
    for (int64_t i = 0; i < g->n; i++) {
        int32_t e = b.order[g->first + i], at = b.who[b.first[e]];
        int64_t t = at / m->used;
        const float *in = g->x + t * w;
        int8_t *q = (int8_t *)(b.in + i * w);
        float *d = (float *)(q + w);
        if (batch.wide) k_quant_wide(in, w / 32, q, d, q + 2 * w);
        else k_quant_q8_sums(in, w / 32, q, d, d + w / 32, (int32_t *)(q + 2 * w));
        x[i] = (gx_codes){(uint8_t *)q, d};
        batch.pair[i].token = (int)i;
        batch.pair[i].weight = m->weigh_first ? b.w[t * A_STRIDE(m->used) + at % m->used] : 1.0f;
        batch.pair[i].bias[0] = m->gate_b ? m->gate_b + e * m->ff : NULL;
        batch.pair[i].bias[1] = m->up_b ? m->up_b + e * m->ff : NULL;
        for (int k = 0; k < 3; k++) batch.pair[i].w[k] = expert(c, m, k, e).w;
        if (m->live && i) a_stream_wait(m->live, g->first + i);
    }
    projected = gx_project(w, g->n, x, &batch, 1);
    if (!projected) bare_fail("cannot submit prompt expert projections to Metal", 0, 0);
    gx_decode_wait();
}
static void prompt_scatter_job(actx *c, int64_t j, void *p) {
    const marg *g = p;
    const amoe *m = g->m;
    int64_t w = c->a->n_embd, len = w - j * 256 < 256 ? w - j * 256 : 256;
    for (int64_t i = 0; i < g->n; i++) {
        int32_t e = b.order[g->first + i], at = b.who[b.first[e]];
        int64_t t = at / m->used;
        float *v = projected + i * w + j * 256;
        if (m->down_b) k_axpy(v, m->down_b + e * w + j * 256, (size_t)len, 1.0f);
        k_axpy(g->y + t * w + j * 256, v, (size_t)len, m->weigh_first ? 1.0f : b.w[t * A_STRIDE(m->used) + at % m->used]);
    }
}

static float *gpu_shared_out;
static void submit_shared_gpu_job(actx *c, int64_t j, void *p) {
    (void)j;
    const amoe *m = p;
    gpu_shared_out = NULL;
    gx_codes x[FEW_TOKENS];
    gx_experts sh = {.type = m->sh_up.type, .down = m->sh_down.type, .ff = m->sh_ff,
                     .wide = !((model *)c->e->arch)->no_lo, .count = c->n};
    for (int64_t t = 0; t < c->n; t++) {
        const engine *e = a_engine(c, t);
        x[t] = (gx_codes){e->pack, (const float *)(e->pack + e->width)};
        sh.pair[t].token = (int)t;
        sh.pair[t].weight = 1.0f;
        sh.pair[t].w[0] = m->sh_gate.w;
        sh.pair[t].w[1] = m->sh_up.w;
        sh.pair[t].w[2] = m->sh_down.w;
    }
    gpu_shared_out = gx_project(c->a->n_embd, c->n, x, &sh, 1);
}
static void wait_shared_gpu_job(actx *c, int64_t j, void *p) {
    (void)j; (void)p;
    if (gpu_shared_out) {
        gx_decode_wait();
        memcpy(b.out, gpu_shared_out, (size_t)(c->n * c->a->n_embd) * 4);
        gpu_shared_out = NULL;
    }
}

// The plan of the one expert of a token while it is still read from the disk: plan_job already asked for it, so plan_few is not
// called again. A job, because the ring and few_cur belong to all threads.
static void pipe_job(actx *c, int64_t j, void *p) {
    const marg *g = p;
    const amoe *m = g->m;
    (void)j;
    if (!few_ring[0].pair) few_open(c->e);
    mfew *f = &few_ring[(few_seq++) & (FEW_RING - 1)];
    memcpy(f->r, m->rows, sizeof f->r);
    int64_t down = m->down.type;
    int32_t no_lo = down != TYPE_Q8_0 && down != TYPE_B8 && down != TYPE_B12 && down != TYPE_B16;
    f->m = m; f->ff = m->ff; f->w = width(c, m); f->used = 1; f->pairs = 1; f->here = 0;
    f->g = b.g; f->u = b.u; f->y = g->y; f->bias = m->down_b;
    f->glu = m->act == A_SILU && m->gate.w && m->clamp <= 0 && !m->gate_b && !m->up_b && !m->weigh_first && m->situ <= 0 ? NULL : few_glu;
    f->same[0] = f->same[1] = 0; f->gpu = 0; f->part = NULL;
    mpair *q = f->pair;
    int32_t e = b.id[0];
    for (int k = 0; k < 3; k++) q->w[k] = expert(c, m, k, e).w;
    q->in = c->e; q->e = e; ((model *)q->mid->arch)->no_lo = no_lo;
    q->weight = m->weigh_first ? 1.0f : b.w[0];
    q->g = f->g; q->u = f->u;
    f->turn[0] = q;
    few_cur = f;
}

static void experts(actx *c, const amoe *m, const float *x, float *y, int early) {
    int64_t w = width(c, m), ff = m->ff, fs = A_STRIDE(ff), n = c->n, ws = m->down.w ? w : fs;
    marg g = {.m = m, .x = x, .y = y, .e = -1, .n = n * m->used};
    route(c, m, x);
    a_for(c, n, choose_job, &g);
    if (m->exact && n <= FEW_TOKENS) { metal_few(c, &g); return; }
    // For top-1 + shared expert on --gcpu (e.g. Llama 4 Scout):
    //   - Resident routed hit: Metal runs Routed Expert while CPU NEON runs Shared Expert in parallel!
    //   - Disk routed miss: Metal runs resident Shared Expert while NVMe streams & CPU pipelines Routed Expert!
    if (exact_ready && a_moe_share && !model_gpu_only && n == 1 && m->used == 1 && m->sh_up.w && !m->dim && !m->sh_x) {
        if (m->live) a_for(c, 1, plan_job, (void *)m);
        if (!m->live || m->live->n_here == m->live->n_order) {
            // Plan already ran above if m->live; run project_job (routed on Metal) + shared_product (shared on CPU)!
            a_for_nowait(c, 1, project_job, (void *)m);
            shared_product(c, m, b.out);
            a_for(c, (c->a->n_embd + 255) / 256, reduce_job, &g);
            if (m->sum_norm) a_for(c, c->n, sum_norm_job, &g);
            a_for(c, c->n, shared_add_job, &g);
            return;
        } else if (m->few) {
            // Routed expert is streaming from NVMe: submit Shared Expert to Metal while CPU pipelines Gate->Up->Down!
            a_for(c, 1, submit_shared_gpu_job, (void *)m);
            if (m->sh_inp.w) { a_mulp(c, &m->sh_inp, b.score, 32); a_barrier(c); }
            // Every thread runs this pass: one of them writes the plan, and the barrier of the job shows it to the others.
            a_for(c, 1, pipe_job, &g);
            int flags = (m->gate.w ? FEW_GATED : 0) | FEW_LIVE | FEW_PIPE;
            c->stage = moe_few(c->e, c->stage, c->scratch, few_cur, flags);
            a_for(c, 1, wait_shared_gpu_job, NULL);
            if (m->sum_norm) a_for(c, n, sum_norm_job, &g);
            a_for(c, n, shared_add_job, &g);
            return;
        }
    }
    if (n <= FEW_TOKENS && m->few) {
        // The shared gate and up only read the packed input. Their barrier
        // also publishes the routing plan and the pending Metal products.
        if (early && (m->few & ROWS_STREAM)) a_for_nowait(c, 1, few_job, &g);
        else a_for(c, 1, few_job, &g);
        // route left x packed unless it took a different input. Keep the
        // number of stages independent of how many reads are outstanding.
        if (m->route || m->route_s || m->dim) a_prep(c, x, w, w);
        if (early) {
            shared_product(c, m, b.out);
            a_prep(c, x, w, w);
        }
        int flags = (m->gate.w ? FEW_GATED : 0) | (m->live ? FEW_LIVE : 0) | (m->few & ROWS_PAIRED ? FEW_SAME : 0);
        if (m->few & ROWS_STREAM) flags |= FEW_PIPE;
        c->stage = moe_few(c->e, c->stage, c->scratch, few_cur, flags | (pair_down(m, n) ? FEW_DOWN : 0));
        if (m->sum_norm) a_for(c, n, sum_norm_job, &g);
        if (early) a_for(c, n, shared_add_job, &g);
        return;
    }
    a_for_nowait(c, n, zero_job, &g);
    if (n <= FEW_TOKENS) {                  // the same number of stages whatever was chosen: a helper may come late
        if (m->live) a_for(c, 1, fetch_job, &g);
        a_prep(c, x, w, w);
        for (int64_t k = 0; k < n * m->used; k++) {
            mat gate = expert(c, m, GATE, b.id[k]), up = expert(c, m, UP, b.id[k]);
            if (m->gate.w) a_mulp_of(c, k / m->used, &gate, b.g + k * fs);
            a_mulp_of(c, k / m->used, &up, b.u + k * fs);
        }
        a_barrier(c);
        a_for(c, n * m->used, glu_job, &g);
        c->n = 1;
        if (m->down.w) for (int64_t k = 0; k < n * m->used; k++) {
            mat down = expert(c, m, DOWN, b.id[k]);
            a_mul(c, &down, b.u + k * fs, fs, b.out + k * w, w);
        }
        c->n = n;
        if (m->exp_norm || m->exp_scale) a_for(c, n * m->used, exp_norm_job, &g);
        a_for(c, (ws + 255) / 256, scatter_job, &g);
    } else {
        a_for(c, 1, sort_job, &g);
        // Counters for all experts would be 200000 for 48 layers of 128 experts, and all of them are cleared before each pass, also
        // for one token.
        aturns turns;
        a_turns(c, &turns, EACH);
        for (int64_t i = 0; i < b.n_order; i++) {
            int64_t e = b.order[i], all = b.first[e + 1] - b.first[e];
            if (model_gpu_only && m->exact && all == 1) {
                marg h = g;
                h.first = i; h.n = 1;
                while (h.n < GX_DECODE && i + h.n < b.n_order && b.count[b.order[i + h.n]] == 1) h.n++;
                a_turn(c, &turns);
                a_for(c, 1, prompt_project_job, &h);
                a_for(c, (w + 255) / 256, prompt_scatter_job, &h);
                i += h.n - 1;
                continue;
            }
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
    int64_t w = width(c, m), n = c->n;
    marg g = {.m = m};
    for (int64_t at = 0; at < n; at += MAX_BATCH) {
        c->n = n - at < MAX_BATCH ? n - at : MAX_BATCH;
        g.y = y + at * w;
        a_prep(c, x + at * w, w, w);
        shared_product(c, m, m->n_exp ? b.out : g.y);
        if (m->n_exp) a_for(c, c->n, shared_add_job, &g);
    }
    c->n = n;
}

void a_moe(actx *c, const amoe *m, const float *x, float *y) {
    if (m->gpu && c->n >= GPU_LEAST) { a_moe_send(c, m, 0, 1, x, y); a_moe_take(c); return; }
    if (m->n_exp && m->inp.cols != c->a->n_embd && !m->route_s) bare_fail("a router with %lld columns", m->inp.cols, 0);
    if (m->n_exp > b.n_exp || m->used > b.used || m->ff > b.ff || m->sh_ff > b.ff) bare_fail("a_moe_room was not called", 0, 0);
    int early = (m->live || (m->few & ROWS_METAL)) && m->few && c->n <= FEW_TOKENS && m->sh_up.w && !m->dim && !m->sh_x;
    if (m->n_exp) experts(c, m, x, y, early);
    if (m->exact && m->n_exp && c->n <= FEW_TOKENS) return;
    if (exact_ready && a_moe_share && !model_gpu_only && c->n == 1 && m->used == 1 && m->sh_up.w && !m->dim && !m->sh_x) return;
    if (!early && m->sh_up.w && (!m->dim || m->sh_inside)) shared(c, m, m->sh_x ? m->sh_x : x, y);
}

// ---- passes of many tokens
enum { LONG = 2048, PART = 640 };           // tokens of a pass; counters of a part of it, more for models whose layers need many
static int64_t long_each;

void a_long_load(arch *a) { a->batch = a->n_ctx < LONG ? (a->n_ctx + MAX_BATCH - 1) / MAX_BATCH * MAX_BATCH : LONG; }
void a_long_open(arch *a, int cut, const along *g) {
    if (!cut) { a->batch = MAX_BATCH; return; }
    long_each = PART + 2 * (a->stages / a->n_layer);
    a->stages += 2 * long_each + 256;
    a_moe_show(g->x, a->batch * a->n_embd); a_moe_show(g->y, a->batch * a->n_embd);
}
void a_long(actx *c, const along *g) {
    const arch *a = c->a;
    int64_t n = c->n, pos = c->pos, step = MAX_BATCH;
    while (n > 1 && n % step == 1) step -= 8;               // a part of one token would be computed like the next token of an answer
    int cut = n > step, halves = 0;                         // with the GPU: it has the experts of one half while the CPU is before those of the other
    aturns turns;
    if (cut) {
        a_turns(c, &turns, long_each);
        for (int64_t i = 0; i < a->n_layer; i++) { const amoe *m = g->moe(a, i); halves |= m && m->gpu; }
    }
    int64_t half = halves ? (n / step + 1) / 2 * step : n;
    for (int64_t i = 0; i <= a->n_layer; i++) for (int64_t begin = 0; begin < n; begin += half) {
        const amoe *was = i ? g->moe(a, i - 1) : NULL, *m = i < a->n_layer ? g->moe(a, i) : NULL;
        int64_t end = n - begin < half ? n : begin + half, from = begin;
        if (halves && was && was->gpu) { a_turn(c, &turns); a_moe_take(c); }
        if (i == a->n_layer && c->want == WANT_NONE) continue;
        if (i == a->n_layer && c->want != WANT_HIDDEN && from < (n - 1) / step * step) from = (n - 1) / step * step;       // the output only needs the last part
        for (int64_t at = from; at < end; at += step) {
            c->pos = pos + at; c->n = n - at < step ? n - at : step;
            if (cut) a_turn(c, &turns);
            g->part(c, i, at);
        }
        c->pos = pos; c->n = end - begin;
        if (m) {
            if (cut) a_turn(c, &turns);
            if (halves && m->gpu) a_moe_send(c, m, begin, end == n, g->x, g->y); else a_moe(c, m, g->x + begin * a->n_embd, g->y + begin * a->n_embd);
        }
        c->n = n;
    }
    if (cut) a_turns_end(c, &turns);
}
