// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Transformers without experts: a table of what differs, and one pass that branches on it.
#include "arch.h"
#include "mla.h"
#include "recur.h"
#include <stdio.h>

enum {
    HALVES = 1,             // RoPE turns the pairs (i, i + rot / 2) instead of neighbours
    LN = 2,                 // LayerNorm instead of RMSNorm
    PRE = 4, POST = 8,      // norms at the entrance of attention and MLP, at their exit
    QK = 16, WHOLE = 32,    // queries and keys have norms; over all heads together
    PARALLEL = 64,          // attention and MLP read the same norm
    PLAIN = 128,            // an MLP without gate
    FUSED = 256,            // the gate is the first half of ffn_up
    WINDOW = 512,           // a model without a sliding window is an error
    LOCAL = 1024,           // RoPE only in the layers with a window
    SWABASE = 2048,         // these have a RoPE base of their own
    UNSCALED = 4096,        // and do not follow the scaling of the others
    MULT = 8192,            // multipliers of embeddings, branches and scores; the logits are divided by theirs
    GATED = 1 << 14,        // the output of attention goes through a gate
    BLANK = 1 << 15,        // norms without weights
    START = 1 << 16,        // the embeddings go through a norm
    UNTURNED = 1 << 17,     // no RoPE
    ALIBI = 1 << 18,        // scores that fall with the distance
    LEARNED = 1 << 19,      // a table with a row for each position, added to the embeddings
    CLAMPED = 1 << 20,      // queries, keys and values stay within a limit
    DIFFUSION = 1 << 21,    // not a model that continues a text: refused
};
typedef struct { const char *name; int32_t flags, act, period; } trait;     // period: of the layers with a window when the file has
                                                                            // no list; 0: no windows, -1: the list is required
static const trait traits[] = {
    {"llama",        PRE,                                                        A_SILU,      0},   // of these three only the
    {"mistral3",     PRE,                                                        A_SILU,      0},   // files that forward.S cannot
    {"qwen2",        PRE | HALVES,                                               A_SILU,      0},   // compute, see arch_choose
    {"granite",      PRE | MULT,                                                 A_SILU,      0},
    {"minicpm",      PRE | MULT,                                                 A_SILU,      0},
    {"granite_swa",  PRE | MULT | WINDOW,                                        A_SILU,     -1},
    {"nanbeige",     PRE,                                                        A_SILU,      0},
    {"ernie4_5",     PRE,                                                        A_SILU,      0},
    {"paddleocr",    PRE | HALVES,                                               A_SILU,      0},
    {"muse-glimmer", PRE | POST | QK | GATED | START | WINDOW | LOCAL | SWABASE | UNSCALED, A_SILU, 4},
    {"spark2_5",     PRE | HALVES | GATED | WINDOW | SWABASE,                    A_GELU_ERF, -1},
    {"exaone4",      POST | HALVES | QK | LOCAL,                                 A_SILU,      4},
    {"olmo2",        POST | HALVES | QK | WHOLE | UNSCALED,                      A_SILU,      4},
    {"cohere2",      PRE | LN | PARALLEL | WINDOW | LOCAL,                       A_SILU,      4},
    {"command-r",    PRE | LN | PARALLEL,                                        A_SILU,      0},
    {"plamo3",       PRE | POST | HALVES | QK | FUSED | SWABASE | UNSCALED,      A_SILU,      8},
    {"glm4",         PRE | POST | FUSED,                                         A_SILU,      0},
    {"apertus",      PRE | HALVES | QK | PLAIN,                                  -1,          0},
    {"starcoder2",   PRE | LN | HALVES | PLAIN,                                  A_GELU,      0},
    {"stablelm",     PRE | LN | HALVES,                                          A_SILU,      0},
    {"phi2",         PRE | LN | HALVES | PARALLEL | PLAIN,                       A_GELU,      0},
    {"orion",        PRE | LN | HALVES,                                          A_SILU,      0},
    {"ricursive",    PRE | POST | HALVES | QK | WINDOW | LOCAL | SWABASE,        A_SILU,      5},
    {"domynedge",    PRE | POST | HALVES | QK | WINDOW,                          A_SILU,     -1},
    {"k2-horizon",   PRE | HALVES,                                               A_SILU,      0},
    {"arcee",        PRE | PLAIN,                                                A_RELU2,     0},
    {"bloom",        PRE | LN | PLAIN | START | UNTURNED | ALIBI,                A_GELU,      0},
    {"codeshell",    PRE | LN | HALVES | PLAIN,                                  A_GELU,      0},
    {"cogvlm",       PRE | HALVES,                                               A_SILU,      0},
    {"deci",         PRE,                                                        A_SILU,      0},
    {"falcon",       PRE | LN | HALVES | PARALLEL | PLAIN,                       A_GELU,      0},
    {"gpt2",         PRE | LN | PLAIN | UNTURNED | LEARNED,                      A_GELU,      0},
    {"gptneox",      PRE | LN | HALVES | PLAIN,                                  A_GELU_ERF,  0},
    {"hrm_text",     PRE | BLANK | HALVES | GATED,                               A_SILU,      0},
    {"jais",         PRE | LN | UNTURNED | ALIBI,                                A_SILU,      0},
    {"jais2",        PRE | LN | HALVES | PLAIN,                                  A_RELU2,     0},
    {"limite",       PRE | BLANK | START | WINDOW | LOCAL,                       A_SILU,      4},
    {"minicpm3",     PRE | HALVES,                                               A_SILU,      0},
    {"mpt",          PRE | LN | WHOLE | PLAIN | UNTURNED | ALIBI | LEARNED | CLAMPED, A_GELU, 0},
    {"nemotron",     PRE | LN | HALVES | PLAIN,                                  A_RELU2,     0},
    {"olmo",         PRE | LN | BLANK | CLAMPED,                                 A_SILU,      0},
    {"plamo",        PRE | HALVES | PARALLEL,                                    A_SILU,      0},
    {"pockettts",    PRE | LN | PLAIN,                                           A_GELU,      0},
    {"quark",        PRE | POST | HALVES | QK | START | WINDOW | SWABASE | UNSCALED, A_RELU2, 4},
    {"qwen",         PRE | HALVES,                                               A_SILU,      0},
    {"refact",       PRE | UNTURNED | ALIBI,                                     A_SILU,      0},
    {"starcoder",    PRE | LN | PLAIN | UNTURNED | LEARNED,                      A_GELU,      0},
    {"talkie",       PRE | BLANK | START | HALVES,                               A_SILU,      0},
    {"dream",        DIFFUSION,                                                  0,           0},
    {"llada",        DIFFUSION,                                                  0,           0},
};
#define NAMES " llama+rest mistral3+rest qwen2+rest granite minicpm granite_swa nanbeige ernie4_5 paddleocr muse-glimmer spark2_5 exaone4 olmo2 cohere2 " \
              "command-r plamo3 glm4 apertus starcoder2 stablelm phi2 orion ricursive domynedge k2-horizon arcee bloom codeshell cogvlm deci " \
              "falcon gpt2 gptneox hrm_text jais jais2 limite minicpm3 mpt nemotron olmo plamo pockettts quark qwen refact starcoder talkie " \
              "dream llada "
#define IS(s) !strcmp(a->name, s)

typedef struct { const float *w, *b; int64_t n, parts, each; float eps; int32_t ln; } nrm;  // parts groups of n values, normalized one
                                                                            // by one; each: with weights of their own. n 0: no norm
typedef struct {
    nrm attn, mlp, attn_post, mlp_post, qn, kn;
    const float *qb, *kb, *vb, *ob, *gb, *ub, *db;
    mat qkv, q, k, v, gate, o, g, u, down;                                  // q, k and v absent, o not: o is all of the attention
    int64_t n_head, qd, k_at, v_at, n_ff, u_at, rot;                        // places of k and v in a row, of up after the gate
    const float *sink, *rope, *act;                                         // act: factors after the activation
    float vres, clamp, xielu[4];                                            // alpha_n, alpha_p, beta, eps
    float keep[2], add[2], skip;                                            // x = keep x + add y for attention and MLP; + skip embedding
    int32_t fix, parallel, again, stack;                                    // parallel: 1 with the norm of attention, 2 with its own
                                                                            // again: the first layer of another loop
    kvc kv;
    mla *latent;                                                            // minicpm3: attention with small matrices
    // quark: the values of layer 0 are mixed into those of the others; a convolution over tokens beside the sliding windows
    mat zr; const float *lambda, *local; sconv conv;
    // limite: a gate for values of the token itself; how much of its own value a head loses; earlier layers mixed into the input
    mat own_gate, mix_down, mix_up; const float *xsa, *mix_b, **taps; float *save; int64_t n_taps;
} layer;
typedef struct {
    layer *l;
    int64_t n, qs, gs, fs, vs;                                              // layers and strides
    int32_t flags, act, softplus;
    nrm start, out;
    rope_scale sc;
    float scale, resid, temp, limit, xsa_eps;                               // of the scores, of the branches, of the queries, of q, k and v
    const float *fall;                                                      // [n_head][n_ctx]: ALiBi, for the last n_ctx positions
    const float *low0;                                                      // hrm_text: where the low state begins
    float *qkv, *gate, *h, *y, *z, *mlp, *emb, *low, *side, *v0, *local;    // side: of the gates of values
    mat places, own;                                                        // rows for positions; values of tokens
    rbuf buf;
} dense;
typedef struct { const dense *d; const layer *l; int64_t row; } place;      // row: of the first token of the pass that is still computed

// ---------------------------------------------------------------- loading

#define VEC(name, n, need) a_vec(a, i, "blk.%lld." name, n, need)
#define MAT(name, c, r, need) a_mat(a, i, "blk.%lld." name, c, r, need)

static nrm norm_of(const dense *d, const arch *a, const float *w, const float *b, int64_t n) {
    return (nrm){.w = w, .b = b, .n = w || d->flags & BLANK ? n : 0, .parts = 1, .eps = a->eps, .ln = d->flags & LN};
}
static nrm head_norm(const dense *d, arch *a, int64_t i, const char *w, const char *b, int64_t h, int64_t heads) {
    const gtensor *t = a_tensor(a, i, w);
    if (!t) { if (d->flags & QK) a_vec(a, i, w, h, 1); return (nrm){0}; }
    int64_t all = (int64_t)(t->dims[0] * t->dims[1]);
    if (d->flags & WHOLE) return norm_of(d, a, a_vec(a, i, w, h * heads, 1), d->flags & LN ? a_vec(a, i, b, h * heads, 0) : NULL, h * heads);
    nrm g = norm_of(d, a, a_vec(a, i, w, all == h ? h : h * heads, 1), d->flags & LN ? a_vec(a, i, b, all, 0) : NULL, h);
    g.parts = heads; g.each = all != h;
    return g;
}

static int windowed(const arch *a, const trait *t, int64_t i) {
    const ameta *k = a_find(a, "attention.sliding_window_pattern");
    if (!t->period || a_int(a, "attention.sliding_window", 0) <= 0) return 0;
    if (k && k->type == GGUF_ARRAY) return a_int_at(a, "attention.sliding_window_pattern", i, 0) != 0;
    if (t->period < 0) bare_fail("%s without attention.sliding_window_pattern", (int64_t)a->name, 0);
    int64_t p = a_int(a, "attention.sliding_window_pattern", t->period);
    return !p || i % p < p - 1;
}

static const float *rope_table(arch *a, const dense *d, int64_t rot, float base, int scaled) {      // layers share them
    static struct { const arch *a; int64_t rot; float base; int scaled; float *t; } made[8];
    static int n;
    for (int j = 0; j < n; j++) if (made[j].a == a && made[j].rot == rot && made[j].base == base && made[j].scaled == scaled) return made[j].t;
    if (n == 8) bare_fail("more than 8 kinds of RoPE in a model", 0, 0);
    const float *freqs = NULL;
    if (scaled) freqs = a_vec(a, 0, "rope_freqs.weight", rot / 2, 0);
    rope_scale sc = scaled && !(freqs && IS("quark")) ? d->sc : (rope_scale){0};
    if (scaled && !freqs) freqs = a_vec(a, 0, a->n_ctx > d->sc.orig_ctx ? "rope_factors_long.weight" : "rope_factors_short.weight", rot / 2, 0);
    float *tab = a_rope(a, rot, base, freqs, &sc);
    float m = a_float(a, "rope.scaling.attn_factor", 1.0f);
    if (scaled && d->sc.type != 2 && m != 1.0f) for (int64_t j = 0; j < a->n_ctx * rot; j++) tab[j] *= m;
    made[n].a = a; made[n].rot = rot; made[n].base = base; made[n].scaled = scaled; made[n].t = tab;
    return made[n++].t;
}

static void rope_scaling(arch *a, dense *d) {
    d->sc = a_rope_scale(a);
    if (d->sc.factor <= 0) d->sc.factor = a_float(a, "rope.scale_linear", 1.0f);
    if (d->sc.type != 2) return;
    // The magnitude of YaRN: m(1) / m(log_mult), times a factor. It is all of it in the first files of olmo2.
    float f = d->sc.factor > 1.0f ? 0.1f * logf(d->sc.factor) : 0, given = d->sc.attn_factor > 0 ? d->sc.attn_factor : 1.0f;
    float m = (1.0f + f) / (1.0f + f * d->sc.log_mult);
    d->sc.attn_factor = !strcmp(a->name, "olmo2") && given != 1.0f ? given : given * m;
    d->sc.log_mult = 1.0f;                          // says that attn_factor is the magnitude
}

static void load_attention(arch *a, dense *d, layer *l, int64_t i, int64_t win, int64_t hk, int64_t hv, int64_t n_kv, const float *rope) {
    int64_t w = a->n_embd, f = d->flags, kd = n_kv * hk, vd = n_kv * hv, od = l->n_head * hv;
    if (IS("minicpm3")) {
        l->latent = a_alloc(sizeof *l->latent);
        *l->latent = (mla){.n_head = l->n_head, .lora = a_int(a, "attention.kv_lora_rank", 0), .nope = hk - l->rot, .rot = l->rot, .hv = hv,
                           .rope = rope, .halves = 1, .scale = 1.0f / sqrtf((float)hk)};
        a_mla_load(a, l->latent, i, a_int(a, "attention.q_lora_rank", 0), 0, NULL);
        return;
    }
    l->rope = rope;
    l->qd = l->n_head * hk;
    if (IS("talkie")) {                                     // the norms come after RoPE, which changes no length
        const float *s = VEC("attn_q_norm.weight", l->n_head, 1);
        float *q = a_alloc((size_t)l->qd * 4);
        for (int64_t j = 0; j < l->qd; j++) q[j] = s[j / hk];
        l->qn = (nrm){.w = q, .n = hk, .parts = l->n_head, .each = 1, .eps = a->eps};
        l->kn = (nrm){.n = hk, .parts = n_kv, .eps = a->eps};
    } else {
        nrm plain = {.n = hk, .parts = l->n_head, .eps = a->eps};
        l->qn = IS("domynedge") || IS("limite") ? plain : head_norm(d, a, i, "blk.%lld.attn_q_norm.weight", "blk.%lld.attn_q_norm.bias", hk, l->n_head);
        plain.parts = n_kv;
        l->kn = IS("limite") ? plain : head_norm(d, a, i, "blk.%lld.attn_k_norm.weight", "blk.%lld.attn_k_norm.bias", hk, n_kv);
        if (IS("mpt") && !l->qn.n) l->kn.n = 0;
    }

    l->qkv = MAT("attn_qkv.weight", w, l->qd + kd + vd, 0);
    if (l->qkv.w) {
        l->k_at = l->qd; l->v_at = l->qd + kd;
        const float *b = VEC("attn_qkv.bias", l->qd + kd + vd, 0);
        if (b) { l->qb = b; l->kb = b + l->k_at; l->vb = b + l->v_at; }
    } else {
        l->k_at = A_STRIDE(l->qd); l->v_at = l->k_at + A_STRIDE(kd);
        l->q = MAT("attn_q.weight", w, l->qd, 1); l->k = MAT("attn_k.weight", w, kd, 1); l->v = MAT("attn_v.weight", w, vd, 1);
    }
    if (!l->qb) { l->qb = VEC("attn_q.bias", l->qd, 0); l->kb = VEC("attn_k.bias", kd, 0); l->vb = VEC("attn_v.bias", vd, 0); }
    l->o = MAT("attn_output.weight", od, w, 1); l->ob = VEC("attn_output.bias", w, 0);
    const gtensor *gate = a_tensor(a, i, "blk.%lld.attn_gate.weight");
    if (gate || f & GATED) l->gate = MAT("attn_gate.weight", w, gate && (int64_t)gate->dims[1] == l->n_head ? l->n_head : od, 1);
    l->sink = VEC("attn_sinks.weight", l->n_head, IS("granite_swa") || (IS("quark") && win));

    if (IS("quark")) {
        int64_t first = a_int_at(a, "attention.head_count_kv", 0, a->n_kv);
        if (i) { l->zr = MAT("attn_value_res_z.weight", w, n_kv * (1 + first), 1); l->lambda = VEC("attn_value_res_lambda.weight", n_kv * first, 1); }
        else d->v0 = a_batch(a, vd);
        if (win) { l->local = VEC("local_mix.weight", w, 1); sconv_load(a, &l->conv, i, &d->buf); a->recurrent = 1; }
    }
    if (IS("limite")) { l->own_gate = MAT("attn_ve_gate.weight", w, n_kv, 0); l->xsa = VEC("attn_xsa_alpha.weight", l->n_head, 0); }
    l->fix = l->qb || l->kb || l->vb || l->qn.n || l->kn.n || d->temp != 0 || d->limit > 0 || d->v0 || l->own_gate.w;
    a_kv(a, &l->kv, hk, hv, n_kv, win ? a_int(a, "attention.sliding_window", 0) : 0);

    int64_t qs = l->v_at + vd, vs = l->zr.w ? l->zr.rows : l->own_gate.rows;
    if (qs < od) qs = od;
    if (qs > d->qs) d->qs = A_STRIDE(qs);
    if (vs > d->vs) d->vs = A_STRIDE(vs);
    if (l->gate.rows > d->gs) d->gs = A_STRIDE(l->gate.rows);
}

static void load_mixing(arch *a, dense *d, layer *l, int64_t i) {   // limite: the input is a sum of earlier states, and so is the residual
    int64_t w = a->n_embd, n = a_int(a, "mudd.tap_count", 0), ff = a_int(a, "mudd.feed_forward_length", 0);
    if (n <= 0 || a_int_at(a, "mudd.tap_indices", i * n, -1) < 0) return;
    if (n > 16 || ff < 1) bare_fail("unsupported mixing of %lld layers", n, 0);
    l->n_taps = n; l->taps = a_alloc((size_t)n * sizeof *l->taps);
    for (int64_t j = 0; j < n; j++) {
        int64_t from = a_int_at(a, "mudd.tap_indices", i * n + j, -1);
        if (from < 0 || from > i) bare_fail("layer %lld cannot read the state before layer %lld", i, from);
        if (!d->l[from].save) d->l[from].save = a_batch(a, w);
        l->taps[j] = d->l[from].save;
    }
    l->mix_down = MAT("mudd_down.weight", w, ff, 1);
    l->mix_up = MAT("mudd_up.weight", ff, 2 * n, 1); l->mix_b = VEC("mudd_up.bias", 2 * n, 1);
    int64_t floats = w + ff + 64 + 3 * (w > ff ? w : ff) + 64;
    if (floats > a->scratch) a->scratch = floats;
}

static void load_layer(arch *a, dense *d, const trait *t, layer *l, int64_t i, int any_window) {
    int64_t w = a->n_embd, f = d->flags, win = windowed(a, t, i), n_kv = a_int_at(a, "attention.head_count_kv", i, a->n_kv);
    int64_t hk = a->head, hv = a_int(a, "attention.value_length", a->head), rot = a->rot;
    if (win) {
        hk = a_int(a, "attention.key_length_swa", hk); hv = a_int(a, "attention.value_length_swa", hv);
        rot = a_int(a, "rope.dimension_count_swa", rot);
    }
    l->n_head = a_int_at(a, "attention.head_count", i, a->n_head);
    l->n_ff = a_int_at(a, "feed_forward_length", i, a->n_ff);
    if (IS("qwen")) l->n_ff /= 2;                           // of the two matrices together
    int some = !IS("deci") || l->n_head, linear = some && IS("deci") && !n_kv;      // layers of deci can lack attention, or mix no tokens
    if (some && !linear && (l->n_head < 1 || n_kv < 1 || l->n_head % n_kv)) bare_fail("unsupported heads in layer %lld", i, 0);
    if (hk < 1 || hv < 1 || rot > hk || rot & 1 || l->n_ff < 1) bare_fail("unsupported dimensions in layer %lld", i, 0);

    int pre = (f & PRE) && !(f & BLANK), post = (f & POST) != 0;
    if (some) l->attn = norm_of(d, a, VEC("attn_norm.weight", w, pre), VEC("attn_norm.bias", w, 0), w);
    l->parallel = (f & PARALLEL) || (IS("stablelm") && !a_tensor(a, i, "blk.%lld.ffn_norm.weight"));
    if (!l->parallel) l->mlp = norm_of(d, a, VEC("ffn_norm.weight", w, pre), VEC("ffn_norm.bias", w, 0), w);
    if (!(f & PRE) && (l->attn.n || l->mlp.n)) bare_fail("%s with a norm in front of its branches", (int64_t)a->name, 0);
    if (IS("falcon") && a_tensor(a, i, "blk.%lld.attn_norm_2.weight")) {
        l->mlp = l->attn; l->parallel = 2;
        l->attn = norm_of(d, a, VEC("attn_norm_2.weight", w, 1), VEC("attn_norm_2.bias", w, 0), w);
    }
    if (IS("gptneox") && a_int(a, "use_parallel_residual", 1)) l->parallel = 2;
    int bare = post && a_tensor(a, i, "blk.%lld.post_attention_norm") != NULL;      // plamo3 leaves .weight out
    if (post) {
        l->attn_post = norm_of(d, a, bare ? VEC("post_attention_norm", w, 1) : VEC("post_attention_norm.weight", w, 1), NULL, w);
        l->mlp_post = norm_of(d, a, bare ? VEC("post_ffw_norm", w, 1) : VEC("post_ffw_norm.weight", w, 1), NULL, w);
        if (IS("muse-glimmer")) l->attn_post.eps = l->mlp_post.eps = 1e-8f;
    }

    int turns = !(f & UNTURNED) && (!(f & LOCAL) || win || (!any_window && !(f & WINDOW)));
    if (IS("granite")) turns = a_int(a, "rope.scaling.finetuned", 1) != 0;
    if (IS("granite_swa") || IS("domynedge")) turns = a_int_at(a, "attention.rope_pattern", i, 1) != 0;
    float base = IS("cogvlm") ? 10000.0f : a_float(a, "rope.freq_base", 10000.0f);
    if (win && f & SWABASE) base = a_float(a, "rope.freq_base_swa", IS("plamo3") || IS("quark") ? 10000.0f : base);
    l->rot = rot;
    const float *rope = turns && some && !linear ? rope_table(a, d, rot, base, !(win && f & UNSCALED) && !IS("cogvlm")) : NULL;
    if (linear) l->o = MAT("attn_output.weight", w, w, 1);
    else if (some) load_attention(a, d, l, i, win, hk, hv, n_kv, rope);

    int64_t fused = f & FUSED ? 2 : 1;
    l->u_at = f & PLAIN ? 0 : f & FUSED ? l->n_ff : A_STRIDE(l->n_ff);
    if (!(f & (PLAIN | FUSED))) { l->g = MAT("ffn_gate.weight", w, l->n_ff, 1); l->gb = VEC("ffn_gate.bias", l->n_ff, 0); }
    l->u = MAT("ffn_up.weight", w, l->n_ff * fused, 1); l->ub = VEC("ffn_up.bias", l->n_ff * fused, 0);
    l->down = MAT("ffn_down.weight", l->n_ff, w, 1); l->db = VEC("ffn_down.bias", w, 0);
    int64_t fs = l->u_at + l->n_ff;
    if (fs > d->fs) d->fs = A_STRIDE(fs);

    l->keep[0] = l->keep[1] = 1.0f; l->add[0] = l->add[1] = d->resid;
    if (IS("quark")) for (int j = 0; j < 2; j++) {
        float n = (float)(2 * i + 2 + j);
        l->keep[j] = sqrtf((n - 1.0f) / n); l->add[j] = 1.0f / sqrtf(n);
    }
    if (IS("limite")) {
        l->keep[0] = *VEC("attn_resid_scale.weight", 1, 1); l->keep[1] = *VEC("ffn_resid_scale.weight", 1, 1);
        load_mixing(a, d, l, i);
    }
    if (IS("talkie")) l->skip = *VEC("layer_output_scale.weight", 1, 1);
    const float *vres = VEC("attn_vres_lambda.weight", 1, 0);
    l->vres = vres ? 1.0f / (1.0f + expf(-*vres)) : 1.0f;
    l->clamp = a_float_at(a, "swiglu_clamp", i, 0);
    if (IS("mpt") && (l->act = VEC("ffn.act.scales", l->n_ff, 0))) for (int64_t j = 0; j < l->n_ff; j++) ((float *)l->act)[j] = 1.0f / l->act[j];
    if (IS("apertus")) {
        static const char *const key[4] = {"xielu.alpha_n", "xielu.alpha_p", "xielu.beta", "xielu.eps"};
        for (int j = 0; j < 4; j++) {
            if (!a_find(a, key[j])) bare_fail("%s is missing", (int64_t)key[j], 0);
            l->xielu[j] = a_float_at(a, key[j], i, 0);
        }
        l->xielu[0] = l->xielu[2] + log1pf(expf(l->xielu[0]));
        l->xielu[1] = log1pf(expf(l->xielu[1]));
    }
    // What llama.cpp reads and does not use: biases that no released model has, and the matrices of cogvlm for pictures
    static const char *const idle[] = {"blk.%lld.attn_q_norm.bias", "blk.%lld.attn_k_norm.bias", "blk.%lld.vis_attn_qkv.weight",
        "blk.%lld.vis_attn_output.weight", "blk.%lld.vis_gate.weight", "blk.%lld.vis_down.weight", "blk.%lld.vis_up.weight", "blk.%lld.attn_output.bias"};
    if (IS("apertus")) for (int j = 0; j < 2; j++) a_tensor(a, i, idle[j]);
    if (IS("cogvlm")) for (int j = 2; j < 7; j++) a_tensor(a, i, idle[j]);
    if (linear || !some) a_tensor(a, i, idle[7]);
    if (IS("ernie4_5") || IS("refact")) l->ob = NULL;
    if (IS("refact")) l->gb = l->ub = l->db = NULL;
}

static mat table(arch *a, const char *name, int64_t cols, int need) {       // a row per token or position, never part of a product
    const gtensor *t = a_tensor(a, 0, name);
    int64_t width = a->width;
    mat m = a_mat(a, 0, name, cols, t ? (int64_t)t->dims[1] : 1, need);
    a->width = width > cols ? width : cols;
    return m;
}

static void load_positions(arch *a, dense *d) {             // instead of RoPE
    if (d->flags & LEARNED) {
        d->places = table(a, "position_embd.weight", a->n_embd, !IS("mpt"));
        if (d->places.w && a->n_ctx > d->places.rows) bare_fail("%s knows only %lld positions: use a smaller context", (int64_t)a->name, d->places.rows);
    }
    float most = IS("bloom") || IS("refact") ? 8.0f : d->flags & ALIBI ? a_float(a, "attention.max_alibi_bias", 0) : 0;
    if (most <= 0) return;
    int64_t n = 1;
    while (2 * n <= a->n_head) n *= 2;
    float *fall = a_alloc((size_t)(a->n_head * a->n_ctx) * 4);
    for (int64_t h = 0; h < a->n_head; h++) {               // the heads beyond a power of two get slopes in between
        float slope = h < n ? powf(2.0f, -most / (float)n * (float)(h + 1)) : powf(2.0f, -0.5f * most / (float)n * (float)(2 * (h - n) + 1));
        for (int64_t j = 0; j < a->n_ctx; j++) fall[h * a->n_ctx + j] = -slope * (float)(a->n_ctx - 1 - j);
    }
    d->fall = fall;
}

static int32_t named_act(const arch *a, int32_t otherwise) {
    static const struct { const char *name; int32_t act; } known[] = {{"gelu", A_GELU_ERF}, {"gelu_python", A_GELU_ERF},
        {"gelu_pytorch_tanh", A_GELU}, {"gelu_new", A_GELU}, {"gelu_fast", A_GELU}, {"gelu_accurate", A_GELU}, {"gelu_python_tanh", A_GELU},
        {"silu", A_SILU}, {"swish", A_SILU}, {"relu", A_RELU}};
    uint64_t len;
    const char *s = a_str(a, "hidden_activation", &len);
    if (!s) return otherwise;
    for (size_t i = 0; i < sizeof known / sizeof *known; i++) if (strlen(known[i].name) == len && !memcmp(s, known[i].name, len)) return known[i].act;
    bare_fail("%s with an activation that is not known", (int64_t)a->name, 0);
}

static void load_scales(arch *a, dense *d) {
    int64_t w = a->n_embd;
    int mini = IS("minicpm");
    d->resid = 1.0f;
    if (d->flags & MULT) {
        a->embd_scale = a_float(a, "embedding_scale", mini ? 12.0f : 1.0f);
        d->resid = a_float(a, "residual_scale", mini ? 1.4f / sqrtf((float)a->n_layer) : 1.0f);
        a->logit_scale = 1.0f / a_float(a, "logit_scale", mini ? 256.0f / (float)w : 1.0f);
        d->scale = a_float(a, "attention.scale", 0);
    } else if (IS("minicpm3")) {
        a->embd_scale = 12.0f; d->resid = 1.4f / sqrtf((float)a->n_layer); a->logit_scale = 256.0f / (float)w;
    } else if (IS("ricursive") || IS("hrm_text")) a->embd_scale = a_float(a, "embedding_scale", 1.0f);
    else if (IS("muse-glimmer") || IS("cohere2") || IS("command-r") || IS("talkie")) a->logit_scale = a_float(a, "logit_scale", 1.0f);
    if (a->embd_scale == 0) a->embd_scale = 1.0f;
    if (a->logit_scale == 0) a->logit_scale = 1.0f;
    if (d->resid == 0) d->resid = 1.0f;
    if (IS("muse-glimmer") && (a->m->cap = a_float(a, "final_logit_softcapping", 0)) > 0) a->m->screen_bits = 4;  // as load.c does
    if (IS("jais")) d->scale = 1.0f / (float)a->head;
    if (IS("limite")) {
        d->scale = a_float(a, "attention.scale", 0); d->xsa_eps = a_float(a, "attention.xsa_epsilon", 0);
        for (int j = 0; j < 3; j++) a->squash[j] = a_float_at(a, "final_logit_sigmoid_capping", j, 0);
        if (a->squash[2] == 0) a->squash[0] = 0;
    }
    if (d->flags & CLAMPED) d->limit = a_float(a, "attention.clamp_kqv", 0);
}

static void load_stacks(arch *a, dense *d, const trait *t) {    // hrm_text: two stacks of layers that take turns, each turn with a cache
    int64_t lps = a_int(a, "hrm.layers_per_stack", 0), high = a_int(a, "hrm.h_cycles", 0), low = a_int(a, "hrm.l_cycles", 0);
    if (lps < 1 || high < 1 || low < 1 || high > 4096 || low > 4096 || lps * high * (low + 1) != a->n_layer) bare_fail("hrm_text with %lld layers for %lld in a stack", a->n_layer, lps);
    layer *from = a_alloc((size_t)(2 * lps) * sizeof *from);
    for (int64_t i = 0; i < 2 * lps; i++) load_layer(a, d, t, &from[i], i, 0);
    for (int64_t s = 0; s < d->n; s++) {
        int64_t turn = s / lps, i = s % lps, top = turn % (low + 1) == low;
        layer *l = &d->l[s];
        *l = from[top * lps + i];
        if (turn > top * low) a_kv(a, &l->kv, l->kv.hk, l->kv.hv, l->kv.n_kv, 0);
        if (!i) l->stack = !s ? 1 : turn % (low + 1) ? 2 : 3;
    }
    d->low0 = a_vec(a, 0, "hrm.z_l_init", a->n_embd, 1); d->low = a_batch(a, a->n_embd);
}

static void load(arch *a) {
    const trait *t = traits;
    while (strcmp(t->name, a->name)) t++;
    if (t->flags & DIFFUSION) bare_fail("%s is a diffusion model: it fills in masked tokens in any order and cannot continue a text token by token", (int64_t)a->name, 0);
    dense *d = a->priv = a_alloc(sizeof *d);
    d->flags = t->flags; d->act = t->act;
    int64_t w = a->n_embd, loops = IS("nanbeige") ? a_int(a, "num_loops", 1) : 1;
    if (loops < 1 || loops * a->n_layer > 4096) bare_fail("unsupported number of loops %lld", loops, 0);
    if (d->flags & LN) { a->eps = a_float(a, "attention.layer_norm_epsilon", a->eps); a->out_ln = 1; }
    if (d->flags & BLANK) {
        float *one = a_alloc((size_t)w * 4);
        for (int64_t j = 0; j < w; j++) one[j] = 1.0f;
        a->out_norm = one;
    }
    if (!a->out_norm) bare_fail("%s without output_norm.weight", (int64_t)a->name, 0);
    d->out = (nrm){.w = a->out_norm, .n = w, .parts = 1, .eps = a->eps};
    if (d->flags & START) {
        d->start = norm_of(d, a, a_vec(a, 0, "token_embd_norm.weight", w, !(d->flags & BLANK) && !IS("muse-glimmer")), a_vec(a, 0, "token_embd_norm.bias", w, 0), w);
        d->start.n = w;
    }
    load_scales(a, d);
    load_positions(a, d);
    if (IS("gptneox")) d->act = named_act(a, a->n_layer == 44 && a->n_ff == 24576 ? A_GELU : A_GELU_ERF);
    if (IS("mistral3")) {
        d->temp = a_float(a, "attention.temperature_scale", 0);
        if (a_tensor(a, 0, "blk.%lld.ffn_norm_ada_down.weight")) bare_fail("the realtime audio models of mistral3 are not supported", 0, 0);
    }
    if (IS("glm4") && a_int_at(a, "rope.dimension_sections", 0, 0) > 0 && a_int_at(a, "rope.dimension_sections", 1, 0) > 0) d->flags |= HALVES;
    if (IS("k2-horizon")) {
        d->softplus = 1;
        d->out.parts = a_int(a, "attention.group_norm_groups", 1);
        if (d->out.parts < 1 || w % d->out.parts || w / d->out.parts & 15) bare_fail("unsupported number of norm groups %lld", d->out.parts, 0);
        d->out.each = 1; d->out.n = w / d->out.parts; a->out_groups = d->out.parts;
    }
    if (IS("limite")) d->own = table(a, "value_embd.weight", a->n_kv * a_int(a, "attention.value_length", a->head), 1);
    rope_scaling(a, d);
    if (d->flags & UNSCALED && t->period && !IS("olmo2") && !IS("quark") && d->sc.type && d->sc.factor != 1.0f) bare_fail("%s with RoPE scaling", (int64_t)a->name, 0);
    a->out_b = a_vec(a, 0, "output.bias", a->n_vocab, 0);

    int any = 0;
    for (int64_t i = 0; i < a->n_layer; i++) any |= windowed(a, t, i);
    if (d->flags & WINDOW && !any) bare_fail("%s without a sliding window", (int64_t)a->name, 0);
    d->l = a_alloc((size_t)(a->n_layer * loops) * sizeof *d->l);
    d->n = a->n_layer;
    if (IS("hrm_text")) load_stacks(a, d, t);
    else for (int64_t i = d->n = 0; i < a->n_layer; i++) {
        if (IS("deci") && !a_int_at(a, "feed_forward_length", i, 0)) {      // layers taken out: nothing is left of them
            if (a_int_at(a, "attention.head_count", i, 0)) bare_fail("layer %lld has attention but no feed-forward network", i, 0);
            continue;
        }
        layer *l = &d->l[d->n++];
        load_layer(a, d, t, l, i, any);
        if (d->out.parts > 1) { nrm g = d->out; g.w = l->attn.w; l->attn = g; g.w = l->mlp.w; l->mlp = g; }
    }
    if (!d->n) bare_fail("a model without layers", 0, 0);
    for (int64_t i = a->n_layer; i < a->n_layer * loops; i++, d->n++) {     // the same weights again, with a cache of their own
        layer *l = &d->l[i];
        *l = d->l[i - a->n_layer];
        l->again = i % a->n_layer == 0 && !a_int(a, "skip_loop_final_norm", 0);
        a_kv(a, &l->kv, l->kv.hk, l->kv.hv, l->kv.n_kv, 0);
    }
    a->stages += (loops - 1) * a->n_layer * 64;
    int twice = 0, emb = 0;
    for (int64_t i = 0; i < d->n; i++) { twice |= d->l[i].parallel; emb |= d->l[i].vres != 1.0f || d->l[i].skip != 0 || d->l[i].stack; }
    if (d->qs) d->qkv = a_batch(a, d->qs);
    if (d->gs) d->gate = a_batch(a, d->gs);
    if (d->vs) d->side = a_batch(a, d->vs);
    if (emb) d->emb = a_batch(a, w);
    if (d->buf.is) { rbuf_alloc(&d->buf); d->local = a_batch(a, w); }
    d->mlp = a_batch(a, d->fs); d->h = a_batch(a, w); d->y = a_batch(a, w);
    d->z = twice ? a_batch(a, w) : d->y;
    static const char *const freqs[] = {"rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight"};
    for (int j = 0; j < 3; j++) a_tensor(a, 0, freqs[j]);  // files without RoPE have them too
    a_check(a);
}

// ---------------------------------------------------------------- jobs: a token each

static void norm(float *dst, const float *src, const nrm *g) {
    for (int64_t p = 0; p < g->parts; p++, dst += g->n, src += g->n) {
        const float *w = g->w ? g->w + (g->each ? p * g->n : 0) : NULL, *b = g->b ? g->b + (g->each ? p * g->n : 0) : NULL;
        if (g->ln) k_layernorm(dst, src, w, b, (size_t)g->n, g->eps);
        else if (!(g->n & 15)) k_rmsnorm_eps(dst, src, w, (size_t)g->n, g->eps);
        else {
            float m = 1.0f / sqrtf(k_dotf(src, src, (size_t)g->n) / (float)g->n + g->eps);
            for (int64_t i = 0; i < g->n; i++) dst[i] = src[i] * m * (w ? w[i] : 1.0f);
        }
    }
}

static void add(const layer *l, int branch, float *x, float *y, const float *b, const nrm *post, int64_t w) {      // the end of a branch
    if (b) k_axpy(y, b, (size_t)w, 1.0f);
    if (post->n) norm(y, y, post);
    if (l->keep[branch] != 1.0f) k_scale(x, (size_t)w, l->keep[branch]);
    if (l->add[branch] == 1.0f) k_add(x, y, (size_t)w);
    else k_axpy(x, y, (size_t)w, l->add[branch]);
}
static void finish(const dense *d, const layer *l, int64_t t, float *x, int64_t w) {        // of a layer
    if (l->parallel) add(l, 0, x, d->y + t * w, l->ob, &l->attn_post, w);
    add(l, 1, x, d->z + t * w, l->db, &l->mlp_post, w);
    if (l->skip != 0) k_axpy(x, d->emb + t * w, (size_t)w, l->skip);
}

static float *begin(actx *c, int64_t t, const place *p) {   // the state of token t when a layer begins
    const dense *d = p->d; const layer *l = p->l;
    int64_t w = c->a->n_embd;
    float *x = c->a->x + t * w;
    if (l > d->l) finish(d, l - 1, t, x, w);
    else {
        if (d->places.w) {
            bare_dequant_row(d->places.type, d->places.w + (c->pos + t) * d->places.rb, w, c->scratch);
            k_add(x, c->scratch, (size_t)w);
        }
        if (d->start.n) norm(x, x, &d->start);
        if (d->emb) memcpy(d->emb + t * w, x, (size_t)w * 4);
    }
    if (l->again) norm(x, x, &d->out);
    if (l->stack) {                                         // hrm_text: x was the low or the high state, now it is their sum
        float *high = d->emb + t * w, *low = d->low + t * w;
        if (l->stack == 1) memcpy(low, d->low0, (size_t)w * 4);
        else { norm(x, x, &d->out); memcpy(l->stack == 2 ? low : high, x, (size_t)w * 4); }
        memcpy(x, high, (size_t)w * 4);
        k_add(x, low, (size_t)w);
    }
    return x;
}
static void mix_states(actx *c, const layer *l, int64_t t, float *x, float *h) {
    int64_t w = c->a->n_embd, ff = l->mix_down.rows, n = l->n_taps;
    float *in = c->scratch, *g = in + w, *m = g + A_STRIDE(ff), *tmp = m + 32;
    norm(in, x, &l->attn);
    k_rows(&l->mix_down, in, g, tmp);
    a_act(A_GELU_ERF, g, (size_t)ff);
    k_rows(&l->mix_up, g, m, tmp);
    k_axpy(m, l->mix_b, (size_t)(2 * n), 1.0f);
    memset(h, 0, (size_t)w * 4); memset(x, 0, (size_t)w * 4);
    for (int64_t j = 0; j < n; j++) { k_axpy(h, l->taps[j] + t * w, (size_t)w, m[j]); k_axpy(x, l->taps[j] + t * w, (size_t)w, m[n + j]); }
}
static void enter_layer(actx *c, int64_t t, void *arg) {
    const place *p = arg; const layer *l = p->l;
    int64_t w = c->a->n_embd;
    float *x = begin(c, t, p), *h = p->d->h + t * w;
    if (l->save) memcpy(l->save + t * w, x, (size_t)w * 4);
    if (l->n_taps) { mix_states(c, l, t, x, h); norm(h, h, &l->attn); }
    else if (l->attn.n) norm(h, x, &l->attn);
}
static void enter_mlp(actx *c, int64_t t, void *arg) {
    const place *p = arg; const dense *d = p->d; const layer *l = p->l;
    int64_t w = c->a->n_embd;
    t += p->row;
    float *x = c->a->x + t * w, *y = d->y + t * w;
    if (!l->n_head) begin(c, t, p);                         // a layer without attention
    if (l->local) {
        const float *v = d->local + t * w;
        for (int64_t i = 0; i < w; i++) y[i] = v[i] + (y[i] - v[i]) * l->local[i];
    }
    if (l->n_head && !l->parallel) add(l, 0, x, y, l->ob, &l->attn_post, w);
    if (l->mlp.n) norm(d->h + t * w, x, &l->mlp);
}
static void leave(actx *c, int64_t t, void *arg) {
    const place *p = arg;
    int64_t w = c->a->n_embd;
    finish(p->d, p->l, t + p->row, c->a->x + (t + p->row) * w, w);
}

static void mix_values(actx *c, int64_t t, void *arg) {     // the values of ricursive also see the embeddings
    const place *p = arg;
    int64_t w = c->a->n_embd;
    float *h = p->d->h + t * w;
    k_scale(h, (size_t)w, p->l->vres);
    k_axpy(h, p->d->emb + t * w, (size_t)w, 1.0f - p->l->vres);
}

static void limit(float *x, int64_t n, float most) { for (int64_t i = 0; i < n; i++) x[i] = fminf(fmaxf(x[i], -most), most); }
static void fix_values(actx *c, const dense *d, const layer *l, int64_t t, float *v) {
    int64_t hv = l->kv.hv, n = l->kv.n_kv;
    float *z = d->side + t * d->vs;
    if (l->own_gate.w) {                                    // limite: v += sigmoid(z) * values that belong to the token
        a_act(A_SIGMOID, z, (size_t)n);
        bare_dequant_row(d->own.type, d->own.w + (int64_t)c->e->tokens[t] * d->own.rb, d->own.cols, c->scratch);
        for (int64_t h = 0; h < n; h++) k_axpy(v + h * hv, c->scratch + h * hv, (size_t)hv, z[h]);
    }
    if (!d->v0) return;
    int64_t first = d->l->kv.n_kv;                          // quark: v = 2 sigmoid(z) v + (tanh(z') + lambda) values of layer 0
    float *v0 = d->v0 + t * A_STRIDE(first * hv);
    if (!l->zr.w) { memcpy(v0, v, (size_t)(first * hv) * 4); return; }
    float s = 1.0f / sqrtf((float)c->a->n_embd);
    for (int64_t h = 0; h < n; h++, v += hv) {
        float g = 2.0f / (1.0f + expf(-z[h] * s));
        for (int64_t i = 0; i < hv; i++) v[i] *= g;
        for (int64_t j = 0; j < first; j++) k_axpy(v, v0 + j * hv, (size_t)hv, tanhf(z[n + h * first + j] * s) + l->lambda[h * first + j]);
    }
}

static void fix_qkv(actx *c, int64_t t, void *arg) {
    const place *p = arg; const dense *d = p->d; const layer *l = p->l;
    float *q = d->qkv + t * d->qs, *k = q + l->k_at, *v = q + l->v_at;
    int64_t kd = l->kv.n_kv * l->kv.hk, vd = l->kv.n_kv * l->kv.hv;
    if (l->qb) k_axpy(q, l->qb, (size_t)l->qd, 1.0f);
    if (l->kb) k_axpy(k, l->kb, (size_t)kd, 1.0f);
    if (l->vb) k_axpy(v, l->vb, (size_t)vd, 1.0f);
    if (d->limit > 0) { limit(q, l->qd, d->limit); limit(k, kd, d->limit); limit(v, vd, d->limit); }
    if (d->side || d->v0) fix_values(c, d, l, t, v);
    if (l->qn.n) norm(q, q, &l->qn);
    if (l->kn.n) norm(k, k, &l->kn);
    if (d->temp != 0) {                                     // mistral3: the scores grow with the position
        float m = logf((float)((c->pos + t) / d->sc.orig_ctx) + 1.0f) * d->temp + 1.0f;
        if (m != 1.0f) for (int64_t i = 0; i < l->qd; i++) q[i] *= m;
    }
}

static void gate_heads(actx *c, int64_t t, void *arg) {     // the output of attention, before its last matrix
    const place *p = arg; const dense *d = p->d; const layer *l = p->l;
    (void)c;
    t += p->row;
    float *x = d->qkv + t * d->qs, *g = d->gate + t * d->gs;
    int64_t hv = l->kv.hv, n = l->n_head * hv;
    if (l->xsa) for (int64_t h = 0; h < l->n_head; h++) {   // limite: less of what points along the token's own value
        const float *v = d->qkv + t * d->qs + l->v_at + h * l->kv.n_kv / l->n_head * hv;
        float r = 1.0f / fmaxf(sqrtf(k_dotf(v, v, (size_t)hv)), d->xsa_eps);
        k_axpy(x + h * hv, v, (size_t)hv, -k_dotf(x + h * hv, v, (size_t)hv) * r * r * l->xsa[h]);
    }
    if (!l->gate.w) return;
    if (l->gate.rows == l->n_head && hv > 1) {
        a_act(A_SIGMOID, g, (size_t)l->n_head);
        for (int64_t h = 0; h < l->n_head; h++) for (int64_t i = 0; i < hv; i++) x[h * hv + i] *= g[h];
    } else if (d->softplus) {                               // 1 for a gate of 0
        const float32x4_t ln2 = vdupq_n_f32(0.6931471805599453f), inv = vdupq_n_f32(1.4426950408889634f);
        V_EACH(g, (size_t)n, vmulq_f32(v_softplus(vmulq_f32(v, ln2)), inv));
        k_mulv(x, g, (size_t)n);
    } else k_sigmoid_mul(x, g, (size_t)((n + 7) & ~7));
}

static void activate(actx *c, int64_t t, void *arg) {
    const place *p = arg; const dense *d = p->d; const layer *l = p->l;
    (void)c;
    float *g = d->mlp + (t + p->row) * d->fs, *u = g + l->u_at;
    size_t n = (size_t)l->n_ff, n8 = (n + 7) & ~(size_t)7;
    if (l->ub) k_axpy(l->u.rows > l->n_ff ? g : u, l->ub, (size_t)l->u.rows, 1.0f);
    if (l->gb) k_axpy(g, l->gb, n, 1.0f);
    if (d->act < 0) {                                       // xIELU: a parabola on the right, an exponential on the left
        const float32x4_t an = vdupq_n_f32(l->xielu[0]), ap = vdupq_n_f32(l->xielu[1]), beta = vdupq_n_f32(l->xielu[2]);
        const float32x4_t eps = vdupq_n_f32(l->xielu[3]), zero = vdupq_n_f32(0);
        V_EACH(g, n, vfmaq_f32(vbslq_f32(vcgtq_f32(v, zero), vmulq_f32(ap, vmulq_f32(v, v)),
                                         vmulq_f32(an, vsubq_f32(v_expm1(vminq_f32(v, eps)), v))), beta, v));
        return;
    }
    if (!l->u_at) {
        a_act(d->act, g, n);
        if (l->act) k_mulv(g, l->act, n);
        return;
    }
    if (l->clamp > 0) for (size_t i = 0; i < n; i++) {
        g[i] = fminf(g[i], l->clamp);
        u[i] = fmaxf(fminf(u[i], l->clamp), -l->clamp);
    }
    if (d->act == A_SILU) k_swiglu(g, u, n8);
    else if (d->act == A_GELU) k_geglu(g, u, n8);
    else { a_act(d->act, g, n); k_mulv(g, u, n); }
}

// ---------------------------------------------------------------- the pass

static void attention(actx *c, const dense *d, const layer *l, place *p, int stores) {     // from the state to d->y, before its bias
    arch *a = c->a;
    const int64_t w = a->n_embd;
    if (l->latent) {
        a_for(c, c->n, enter_layer, p);
        a_mla(c, l->latent, d->h, d->y);
        return;
    }
    a_prep_after(c, enter_layer, p, l->attn.n ? d->h : a->x, w, w);
    if (!l->kv.n_kv) { a_mulp(c, &l->o, d->y, w); return; } // deci: a layer that mixes no tokens
    if (l->qkv.w) a_mulp(c, &l->qkv, d->qkv, d->qs);
    else {
        if (!stores) a_mulp(c, &l->q, d->qkv, d->qs);
        a_mulp(c, &l->k, d->qkv + l->k_at, d->qs);
        if (l->vres == 1.0f) a_mulp(c, &l->v, d->qkv + l->v_at, d->qs);
    }
    if (l->gate.w && !stores) a_mulp(c, &l->gate, d->gate, d->gs);
    if (l->zr.w) a_mulp(c, &l->zr, d->side, d->vs);
    if (l->own_gate.w) a_mulp(c, &l->own_gate, d->side, d->vs);
    if (l->conv.in.w) sconv_in(c, &l->conv, &d->buf);
    if (l->parallel == 1 && !stores) {
        if (l->g.w) a_mulp(c, &l->g, d->mlp, d->fs);
        a_mulp(c, &l->u, l->u.rows > l->n_ff ? d->mlp : d->mlp + l->u_at, d->fs);
    }
    a_ahead(c, &l->o);
    a_barrier(c);
    if (l->vres != 1.0f) {
        a_prep_after(c, mix_values, p, d->h, w, w);
        a_mulp(c, &l->v, d->qkv + l->v_at, d->qs);
        a_barrier(c);
    }
    a_attend(c, &(aattn){.kv = &l->kv, .n_head = l->n_head, .q = stores ? NULL : d->qkv, .qs = d->qs,
                         .k = d->qkv + l->k_at, .v = d->qkv + l->v_at, .ks = d->qs, .vs = d->qs, .rope = l->rope, .rot = l->rot,
                         .interleaved = !(d->flags & HALVES), .scale = d->scale, .out = d->qkv, .os = d->qs, .sink = l->sink,
                         .fall = d->fall, .first = l->fix ? fix_qkv : NULL, .arg = p});
    if (l->conv.in.w) sconv_out(c, &l->conv, &d->buf, d->local);
}

static void pass(actx *c) {
    arch *a = c->a;
    const dense *d = a->priv;
    const int64_t w = a->n_embd, n = c->n, want = c->want;
    place p = {d, d->l, 0};
    for (int64_t i = 0; i < d->n; i++) {
        const layer *l = p.l = &d->l[i];
        int last = i + 1 == d->n, stores = last && want == WANT_NONE;       // no logits: the last layer only fills its cache
        if (l->n_head) attention(c, d, l, &p, stores);
        if (stores) { a_barrier(c); return; }
        if (last && want != WANT_HIDDEN) { p.row = n - 1; c->n = 1; }       // the logits need the last token only
        if (l->kv.n_kv) {
            const float *att = d->qkv + p.row * d->qs;
            if (l->gate.w || l->xsa) a_prep_after(c, gate_heads, &p, att, d->qs, l->o.cols);
            else a_prep(c, att, d->qs, l->o.cols);
            a_mulp(c, &l->o, d->y + p.row * w, w);
        }
        a_ahead(c, l->parallel == 1 ? &l->down : l->g.w ? &l->g : &l->u);
        a_barrier(c);
        float *mlp = d->mlp + p.row * d->fs;
        if (l->parallel != 1) {
            a_prep_after(c, enter_mlp, &p, (l->mlp.n ? d->h : a->x) + p.row * w, w, w);
            if (l->g.w) a_mulp(c, &l->g, mlp, d->fs);
            a_mulp(c, &l->u, l->u.rows > l->n_ff ? mlp : mlp + l->u_at, d->fs);
            a_ahead(c, &l->down);
            a_barrier(c);
        }
        a_prep_after(c, activate, &p, mlp, d->fs, l->n_ff);
        a_mulp(c, &l->down, d->z + p.row * w, w);
        if (!last) a_ahead(c, l[1].qkv.w ? &l[1].qkv : &l[1].q);
        a_barrier(c);
    }
    a_for(c, c->n, leave, &p);
    c->n = n;
    a_output(c);
}

static void reset(arch *a) {
    const dense *d = a->priv;
    for (int64_t i = 0; i < d->n; i++) {
        const tconv *v = &d->l[i].conv.conv;
        if (v->hist) memset(v->hist, 0, (size_t)((v->taps - 1) * v->ch) * 4);
    }
}
const archdef arch_dense = {NAMES, load, pass, reset};
