// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Transformers with a mixture of experts: a table of what differs, one pass.
#include "moe.h"
#include "msa.h"
#include "stream.h"
#include <math.h>

enum {
    SOFTMAX = 1, SIGMOID = 2, CHOSEN = 4,   // what the router does whatever the metadata say; else theirs, or a sigmoid
    SUM = 8, NO_SUM = 16,                   // weights divided by their sum, or not; else as the metadata say
    PAIRS = 32,                             // RoPE turns neighbours, not the two halves
    ROPE_FIRST = 64,                        // RoPE before the norms of queries and keys
    NORM_ALL = 128,                         // one norm for the queries of all heads, one for the keys
    POST_IS_FFN = 256,                      // post_attention_norm is the norm of the feed-forward block
    PARALLEL = 512,                         // feed-forward block and attention read the same normalized x
    SWA = 1024,                             // some layers see a sliding window,
    FIRST_FULL = 2048,                      // and without a list the first of each period sees everything, not the last;
    SWA_PLAIN = 4096,                       // their RoPE is not scaled;
    SWA_ONLY = 8192,                        // only they have a RoPE;
    OWN_BASE = 16384,                       // its base is 10000 unless the metadata say so, else that of the other layers;
    FULL_FREQS = 32768,                     // they do not use rope_freqs
    SOFTPLUS = 65536,                       // of the gate of the attention's output; else a sigmoid
};
static const struct { const char *name; int32_t flags; } families[] = {
    {"qwen3moe", SOFTMAX | SUM}, {"qwen3vlmoe", SOFTMAX | SUM}, {"qwen2moe", SOFTMAX | NO_SUM}, {"olmoe", SOFTMAX | NO_SUM | NORM_ALL},
    {"llama", SOFTMAX | SUM | PAIRS}, {"mistral3", SOFTMAX | SUM | PAIRS}, {"phimoe", SOFTMAX | SUM},
    {"granite", SOFTMAX | SUM | PAIRS}, {"granitemoe", SOFTMAX | SUM | PAIRS}, {"minicpm", SOFTMAX | SUM | PAIRS},
    {"ernie4_5-moe", SOFTMAX | SUM | PAIRS}, {"hunyuan-moe", SOFTMAX | SUM | ROPE_FIRST},
    {"gpt-oss", CHOSEN | NO_SUM | POST_IS_FFN | SWA}, {"gemma4", SOFTMAX | SUM | SWA | OWN_BASE | SWA_PLAIN | FULL_FREQS},
    {"glm4moe", POST_IS_FFN}, {"hy_v3", 0}, {"dots1", 0}, {"bailingmoe2", 0}, {"minicpm5_moe", 0}, {"k2-horizon", SOFTPLUS},
    {"minimax-m2", SUM | NORM_ALL}, {"minimax-m3", 0}, {"laguna", SWA | FIRST_FULL | SWA_PLAIN | SOFTPLUS}, {"flint", SWA},
    {"step35", SWA | OWN_BASE | SWA_PLAIN | FULL_FREQS}, {"mimo2", SIGMOID | SUM | SWA | OWN_BASE | SWA_PLAIN},
    {"ergo", SWA | SWA_ONLY | PAIRS}, {"exaone-moe", SWA | SWA_ONLY}, {"maple", SOFTMAX | SUM | SWA | SWA_ONLY},
    {"mellum", SWA | SWA_PLAIN}, {"cohere2moe", SWA | FIRST_FULL | PAIRS | PARALLEL}, {"afmoe", SWA},
    {"smallthinker", SUM | SWA | FIRST_FULL}, {"llama4", SIGMOID | NO_SUM | PAIRS | SWA},
    {"arctic", SOFTMAX | SUM | PAIRS}, {"dbrx", SOFTMAX | SUM}, {"grok", SOFTMAX | SUM}, {"grovemoe", SOFTMAX | SUM}, {"bailingmoe", SOFTMAX | PAIRS},
    {"beam", SWA | SWA_ONLY}, {"bienenelfe1", SWA | SWA_ONLY}, {"maion-coder", SOFTMAX | SUM | SWA | SWA_ONLY},
};

typedef struct {
    const float *attn_norm, *attn_norm_b, *ffn_norm, *ffn_norm_b, *attn_post, *ffn_post, *attn_keep, *ffn_keep;
    const float *qn, *kn, *qb, *kb, *vb, *ob, *gb, *sink, *rope;     // rope NULL: none in this layer. gb [n_head]: added to the gates of a head
    mat q, k, v, qkv, gate, o;              // qkv: all three in one matrix, rows in that order
    int64_t n_head, n_kv, head, rot;
    int32_t temper, unit;                   // queries grow with the logarithm of the position; queries and keys get length one
    amsa msa;                               // minimax-m3: which earlier tokens a head reads
    kvc own; const kvc *kv;                 // kv: own, or that of an earlier layer
    amoe moe, value;                        // value.n_exp: the values are made by experts
    const float *moe_norm, *route_norm;     // the experts read their own norm of x: beside the attention (arctic), or, as the router, after it (gemma4)
    amoe chunk;                             // grovemoe: smaller experts that several experts of the router share
    mat lat_down, lat_up;                   // maion-coder: the experts are narrower than the model
    mat pl_gate, pl_out; const float *pl_norm;  // gemma4: a gate for the vector that each token has for this layer
    float ffn_scale, out_scale;
} layer;
typedef struct {
    layer *l;
    int32_t flags, ln, groups, unit_v;      // LayerNorm instead of RMSNorm; RMSNorm in groups; values get length one
    float keys_scale, keys_cap, clamp;      // of the scores of the attention; queries, keys and values stay within +- clamp
    float attn_scale, gate_beta;            // the gate of the attention: softplus(beta x) / beta
    float temper, temper_from; int64_t temper_len; int32_t temper_pow;      // 1 + temper ln(1 + floor(position / len)), or (1 + position / len) ^ temper
    float *q, *k, *v, *g, *h, *h2, *r, *y, *lat, *lat2;
    mat pl_proj; const float *pl_proj_norm; const gtensor *pl_embd; int64_t pl; float *pls;
} model_t;

// ---------------------------------------------------------------- loading

typedef struct { const arch *a; float base; int64_t rot; int32_t plain; const float *freqs, *tab; } table;
static const float *rope_for(arch *a, float base, int64_t rot, int plain, const float *freqs) {     // one table for equal layers
    static table made[16];
    static int n;
    for (int i = 0; i < n; i++)
        if (made[i].a == a && made[i].base == base && made[i].rot == rot && made[i].plain == plain && made[i].freqs == freqs) return made[i].tab;
    if (n == sizeof made / sizeof *made || (rot & 15) || rot < 16) bare_fail("unsupported RoPE over %lld dimensions", rot, 0);
    rope_scale s = a_rope_scale(a);
    int yarn = s.type == 2 && s.factor > 1.0f;
    if (!strcmp(a->name, "grok") && !a_find(a, "rope.scaling.yarn_beta_fast")) s.beta_fast = 8.0f;
    // llama.cpp: (1 + 0.1 ln factor) / (1 + 0.1 multiplier ln factor); without scaling in a layer the numerator is 1 there
    float grow = yarn ? 1.0f + 0.1f * logf(s.factor) : 1.0f, size = s.attn_factor > 0 ? s.attn_factor : 1.0f;
    if (yarn) size *= (plain ? 1.0f : grow) / (s.log_mult != 0 ? 1.0f + 0.1f * s.log_mult * logf(s.factor) : 1.0f);
    if (!strcmp(a->name, "llama4") && a_int(a, "expert_count", 0) != 128) size = 1.0f;     // it brings queries and keys to length one after RoPE
    s.attn_factor = 1.0f; s.log_mult = 1.0f;
    float *tab = a_rope(a, rot, base, freqs, plain ? NULL : &s);
    if (size != 1.0f) for (int64_t i = 0; i < a->n_ctx * rot; i++) tab[i] *= size;
    made[n++] = (table){a, base, rot, plain, freqs, tab};
    return tab;
}

static void load(arch *a) {
    model_t *d = a->priv = a_alloc(sizeof *d);
    d->l = a_alloc((size_t)a->n_layer * sizeof *d->l);
    for (size_t i = 0; i < sizeof families / sizeof *families; i++) if (!strcmp(a->name, families[i].name)) d->flags = families[i].flags;
    const char *name = a->name;
    #define IS(s) (!strcmp(name, s))
    int gemma = IS("gemma4"), llama4 = IS("llama4"), granite = IS("granite") || IS("granitemoe"), grok = IS("grok"), arctic = IS("arctic"), beam = IS("beam"), mini = IS("minicpm");
    if (IS("rnd1") || IS("llada-moe")) bare_fail("%s is a diffusion model: it fills in whole blocks of text, not one token after the other. Not supported", (int64_t)name, 0);
    if (IS("refact")) bare_fail("refact with a mixture of experts is not supported: there is no reference for it", 0, 0);
    int64_t w = a->n_embd, lead = a_int(a, "leading_dense_block_count", 0), flags = d->flags, wide = 0, most_k = 0, most_g = 32;

    int64_t window = flags & SWA ? a_int(a, "attention.sliding_window", IS("exaone-moe") ? 128 : 0) : 0, chunk = 0;
    if (IS("smallthinker") && window) window = 4096;
    if (llama4) { chunk = a_int(a, "attention.sliding_window", 8192) ? 8192 : 0; window = 0; }
    const ameta *list = a_find(a, "attention.sliding_window_pattern");
    int64_t period = list && list->type != GGUF_ARRAY ? a_int(a, "attention.sliding_window_pattern", 0) : IS("gpt-oss") ? 2 : 4;
    if (list && list->type != GGUF_ARRAY) list = NULL;

    float base = a_float(a, "rope.freq_base", 10000.0f), swa_base = a_float(a, "rope.freq_base_swa", flags & OWN_BASE ? 10000.0f : base);
    if (IS("ergo") || IS("bienenelfe1") || IS("maion-coder") || IS("flint") || IS("exaone-moe") || IS("cohere2moe")) swa_base = base;
    const float *freqs = a_vec(a, 0, "rope_freqs.weight", a->rot / 2, 0);
    if (!freqs) freqs = a_vec(a, 0, a->n_ctx > a_int(a, "rope.scaling.original_context_length", a_int(a, "context_length", 0))
                                    ? "rope_factors_long.weight" : "rope_factors_short.weight", a->rot / 2, 0);
    a_tensor(a, 0, "rope_factors_long.weight"); a_tensor(a, 0, "rope_factors_short.weight");       // one of them is enough
    if (IS("step35")) a->rot /= 2;

    if (IS("cohere2moe")) {
        d->ln = a->out_ln = a_float(a, "attention.layer_norm_rms_epsilon", 0) <= 0;
        a->logit_scale = a_float(a, "logit_scale", 1.0f);
        if (a->logit_scale == 0) a->logit_scale = 1.0f;
    }
    if (IS("dbrx")) { d->ln = a->out_ln = 1; d->clamp = a_float(a, "attention.clamp_kqv", 0); }
    if (IS("k2-horizon")) d->groups = (int32_t)a_int(a, "attention.group_norm_groups", 0);
    d->gate_beta = IS("k2-horizon") ? 0.6931471805599453f : 1.0f;
    if (d->groups > 1 && (w % d->groups || (w / d->groups & 15))) bare_fail("%lld groups in the norm of %lld", d->groups, w);
    if (d->groups > 1) a->out_groups = d->groups;
    d->attn_scale = 1.0f;
    float ffn_scale = 1.0f;
    float s = a_float(a, "attention.value_scale", 0);
    if (IS("mimo2") && s != 0) d->attn_scale = s;
    if (granite || mini) {
        if ((s = a_float(a, "residual_scale", mini ? 1.4f / sqrtf((float)a->n_layer) : 0)) != 0) d->attn_scale = ffn_scale = s;
        if ((s = a_float(a, "embedding_scale", mini ? 12.0f : 0)) != 0) a->embd_scale = s;
        if ((s = a_float(a, "logit_scale", mini ? 256.0f / (float)w : 0)) != 0) a->logit_scale = 1.0f / s;
    }
    if (granite) d->keys_scale = a_float(a, "attention.scale", 0);
    if (gemma) { d->keys_scale = 1.0f; d->unit_v = 1; }
    if (gemma || grok || beam) a->m->cap = a_float(a, "final_logit_softcapping", 0);
    if (grok) {
        d->keys_scale = a_float(a, "attention.output_scale", 0.08838834764831845f); d->keys_cap = a_float(a, "attn_logit_softcapping", 30.0f);
        a->embd_scale = a_float(a, "embedding_scale", 78.38367176906169f); a->logit_scale = a_float(a, "logit_scale", 0.5773502691896257f);
    }
    if (gemma || IS("afmoe")) a->embd_scale = sqrtf((float)w);
    if (IS("mistral3")) { d->temper = a_float(a, "attention.temperature_scale", 0); d->temper_len = a_rope_scale(a).orig_ctx; }
    if (llama4 && chunk) { d->temper = 0.1f; d->temper_len = chunk; d->temper_from = 1.0f; }
    if (beam) { d->temper = a_float(a, "attention.temperature_scale", 0.1f); d->temper_len = a_int(a, "attention.temperature_length", 2048); d->temper_from = 1.0f; d->temper_pow = 1; }
    if (d->temper != 0 && d->temper_len < 1) bare_fail("the temperature of the attention has no length", 0, 0);
    if (IS("phimoe")) a->out_b = a_vec(a, 0, "output.bias", a->n_vocab, 0);

    int64_t shared_from = gemma ? a->n_layer - a_int(a, "attention.shared_kv_layers", 0) : a->n_layer;
    d->pl = gemma ? a_int(a, "embedding_length_per_layer_input", 0) : 0;
    if (d->pl) {
        d->pl_proj = a_mat(a, 0, "per_layer_model_proj.weight", w, d->pl * a->n_layer, 1);
        d->pl_proj_norm = a_vec(a, 0, "per_layer_proj_norm.weight", d->pl, 1);
        d->pl_embd = a_tensor(a, 0, "per_layer_token_embd.weight");
        if (!d->pl_embd || (int64_t)d->pl_embd->dims[0] != d->pl * a->n_layer || (d->pl & 31)) bare_fail("per_layer_token_embd is missing or has another size", 0, 0);
        d->pls = a_batch(a, d->pl * a->n_layer);
    }

    for (int64_t i = 0; i < a->n_layer; i++) {
        layer *l = &d->l[i];
        int64_t at = flags & FIRST_FULL ? i % period != 0 : i % period < period - 1;
        int swa = (window || chunk) && (list ? a_int_at(a, "attention.sliding_window_pattern", i, 0) : period == 0 || at);
        l->n_head = a_int_at(a, "attention.head_count", i, 0); l->n_kv = a_int_at(a, "attention.head_count_kv", i, l->n_head);
        l->head = swa ? a_int(a, "attention.key_length_swa", a->head) : a->head;
        l->rot = swa && !chunk ? a_int(a, "rope.dimension_count_swa", a->rot) : a->rot;
        if (l->n_head < 1 || l->n_kv < 1 || l->n_head % l->n_kv || l->head < 16 || (l->head & 15) || l->rot > l->head)
            bare_fail("unsupported attention: %lld heads of %lld", l->n_head, l->head);

        int turn = !(flags & SWA_ONLY) || swa;
        if (IS("flint") || (llama4 && a_find(a, "attention.rope_pattern"))) turn = a_int_at(a, "attention.rope_pattern", i, 1) != 0;
        else if ((llama4 && chunk) || IS("afmoe")) turn = (i + 1) % 4 != 0;
        else if (IS("smallthinker")) turn = !window || i % 4 != 0;
        else if (IS("cohere2moe")) turn = swa || i < lead;
        else if (IS("granite")) turn = a_int(a, "rope.scaling.finetuned", 1) != 0;
        if (turn) l->rope = rope_for(a, swa ? swa_base : base, l->rot, swa && (flags & SWA_PLAIN), swa && (flags & FULL_FREQS) ? NULL : freqs);
        l->temper = d->temper != 0 && !((llama4 || beam) && turn);
        l->unit = llama4 && turn && a_int(a, "expert_count", 0) != 128;

        int64_t qd = l->n_head * l->head, kd = l->n_kv * l->head;
        l->attn_norm = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1);
        l->attn_norm_b = a_vec(a, i, "blk.%lld.attn_norm.bias", w, 0);
        l->ffn_norm = flags & PARALLEL ? NULL : a_vec(a, i, flags & POST_IS_FFN ? "blk.%lld.post_attention_norm.weight"
                                                       : IS("dbrx") ? "blk.%lld.attn_output_norm.weight" : "blk.%lld.ffn_norm.weight", w, 1);
        l->ffn_norm_b = a_vec(a, i, "blk.%lld.ffn_norm.bias", w, 0);
        l->attn_post = flags & POST_IS_FFN ? NULL : a_vec(a, i, grok ? "blk.%lld.attn_output_norm.weight" : "blk.%lld.post_attention_norm.weight", w, grok);
        l->ffn_post = a_vec(a, i, "blk.%lld.layer_output_norm.weight", w, 0);
        if (!l->ffn_post) l->ffn_post = a_vec(a, i, "blk.%lld.post_ffw_norm.weight", w, grok);
        l->attn_keep = a_vec(a, i, "blk.%lld.attn_resid_scale.weight", w, 0);
        l->ffn_keep = a_vec(a, i, "blk.%lld.ffn_resid_scale.weight", w, 0);
        if (beam) {                         // y / sqrt(i) + x sqrt((i - 1) / i) at the i-th addition: the scale of y goes into its norm
            float *f = a_alloc((size_t)(4 * w) * 4);
            if (!l->attn_post || !l->ffn_post) bare_fail("layer %lld has no norms after its blocks", i, 0);
            for (int64_t j = 0; j < w; j++) {
                double at = 2.0 * (double)(i + 1);
                f[j] = l->attn_post[j] * (float)(1.0 / sqrt(at)); f[w + j] = l->ffn_post[j] * (float)(1.0 / sqrt(at + 1));
                f[2 * w + j] = (float)sqrt((at - 1) / at); f[3 * w + j] = (float)sqrt(at / (at + 1));
            }
            l->attn_post = f; l->ffn_post = f + w; l->attn_keep = f + 2 * w; l->ffn_keep = f + 3 * w;
        }
        const float *scale = a_vec(a, i, "blk.%lld.layer_output_scale.weight", 1, 0);
        l->out_scale = scale ? *scale : 1.0f;

        int shares = i >= shared_from;
        int64_t from = shares ? shared_from - (swa ? 2 : 1) : i;
        l->kv = &d->l[from].own;
        if (!shares) a_kv(a, &l->own, l->head, l->head, l->n_kv, swa ? window : 0);
        if (swa && chunk) l->own.chunk = chunk;
        l->qkv = a_mat(a, i, "blk.%lld.attn_qkv.weight", w, qd + 2 * kd, 0);
        if (!l->qkv.w) {
            l->q = a_mat(a, i, "blk.%lld.attn_q.weight", w, qd, 1);
            if (!shares) l->k = a_mat(a, i, "blk.%lld.attn_k.weight", w, kd, 1);
            if (!shares && a_tensor(a, i, "blk.%lld.attn_v_exps.weight")) {
                l->value = (amoe){.act = A_SILU, .n_exp = a_int(a, "attention.value_expert_count", 0), .used = a_int(a, "attention.value_expert_used_count", 0),
                                  .ff = kd, .gating = (int32_t)a_int(a, "expert_gating_func", MOE_SIGMOID), .norm = (int32_t)a_int(a, "expert_weights_norm", 0),
                                  .scale = a_float(a, "expert_weights_scale", 0)};
                if (l->value.used < 1 || l->value.used > l->value.n_exp) bare_fail("%lld of %lld experts for the values", l->value.used, l->value.n_exp);
                if (!l->value.gating) l->value.gating = MOE_SIGMOID;
                l->value.inp = a_mat(a, i, "blk.%lld.attn_v_gate.weight", w, l->value.n_exp, 1);
                l->value.probs_b = a_vec(a, i, "blk.%lld.attn_v_gate.bias", l->value.n_exp, 0);
                l->value.up = a_mat(a, i, "blk.%lld.attn_v_exps.weight", w, kd * l->value.n_exp, 1);
                a_moe_room(a, &l->value);
            } else if (!shares) l->v = a_mat(a, i, "blk.%lld.attn_v.weight", w, kd, !gemma);
        }
        l->o = a_mat(a, i, "blk.%lld.attn_output.weight", qd, w, 1);
        // In files, but not used by llama.cpp either: biases (mimo2, ernie), the keys of layers that share a cache, the plain
        // block of a layer with experts.
        static const char *const idle[] = {"blk.%lld.attn_q.bias", "blk.%lld.attn_k.bias", "blk.%lld.attn_v.bias", "blk.%lld.attn_output.bias",
            "blk.%lld.attn_k.weight", "blk.%lld.attn_v.weight", "blk.%lld.attn_k_norm.weight", "blk.%lld.ffn_gate.weight", "blk.%lld.ffn_up.weight", "blk.%lld.ffn_down.weight"};
        for (int j = 0; j < 10; j++) if (j < 4 || (j < 7 ? shares : IS("hy_v3") || IS("mimo2"))) a_tensor(a, i, idle[j]);
        if (!IS("mimo2")) {                 // llama.cpp leaves out these, and the last one for ernie
            l->qb = a_vec(a, i, "blk.%lld.attn_q.bias", qd, 0); l->kb = a_vec(a, i, "blk.%lld.attn_k.bias", kd, 0);
            l->vb = a_vec(a, i, "blk.%lld.attn_v.bias", kd, 0);
            if (!IS("ernie4_5-moe")) l->ob = a_vec(a, i, "blk.%lld.attn_output.bias", w, 0);
        }
        l->sink = a_vec(a, i, "blk.%lld.attn_sinks.weight", l->n_head, 0);
        if (IS("minimax-m3") && a_int_at(a, "attention.indexer.types", i, i >= lead)) a_msa_load(a, &l->msa, i);
        const gtensor *gate = a_tensor(a, i, "blk.%lld.attn_gate.weight"), *qn = a_tensor(a, i, "blk.%lld.attn_q_norm.weight");
        if (gate) {
            if ((int64_t)gate->dims[1] != l->n_head && (int64_t)gate->dims[1] != qd) bare_fail("attn_gate has %lld outputs", (int64_t)gate->dims[1], 0);
            l->gate = a_mat(a, i, "blk.%lld.attn_gate.weight", w, (int64_t)gate->dims[1], 1);
            l->gb = a_vec(a, i, "blk.%lld.attn_gate.bias", l->n_head, 0);
            if (l->gate.rows > most_g) most_g = l->gate.rows;
        }
        if (qn && (flags & NORM_ALL || (int64_t)(qn->dims[0] * qn->dims[1]) == l->head)) {   // of one head, for all of them
            l->qn = a_vec(a, i, "blk.%lld.attn_q_norm.weight", flags & NORM_ALL ? qd : l->head, 1);
            if (!shares) l->kn = a_vec(a, i, "blk.%lld.attn_k_norm.weight", flags & NORM_ALL ? kd : l->head, 1);
            if (!(flags & NORM_ALL)) {
                float *all = a_alloc((size_t)(2 * qd) * 4);
                for (int64_t j = 0; j < qd; j++) { all[j] = l->qn[j % l->head]; all[qd + j] = l->kn ? l->kn[j % l->head] : 0; }
                l->qn = all; l->kn = l->kn ? all + qd : NULL;
            }
        } else if (qn) { l->qn = a_vec(a, i, "blk.%lld.attn_q_norm.weight", qd, 1); l->kn = a_vec(a, i, "blk.%lld.attn_k_norm.weight", kd, 1); }
        if (qd + (l->qkv.w ? 2 * kd : 0) > wide) wide = qd + (l->qkv.w ? 2 * kd : 0);
        if (kd > most_k) most_k = kd;

        amoe *m = &l->moe;
        int32_t act = IS("gpt-oss") || IS("minimax-m3") ? MOE_OAI : gemma || grok ? A_GELU : IS("ergo") ? A_RELU2 : IS("smallthinker") ? A_RELU : A_SILU;
        if (a_tensor(a, i, "blk.%lld.ffn_gate_inp.weight")) {
            a_moe_load(a, m, i);
            int32_t gating = (int32_t)a_int(a, "expert_gating_func", 0);
            m->gating = flags & SOFTMAX ? MOE_SOFTMAX : flags & SIGMOID ? MOE_SIGMOID : flags & CHOSEN ? MOE_SOFTMAX_CHOSEN : gating ? gating
                      : IS("mellum") ? MOE_SOFTMAX : MOE_SIGMOID;
            m->norm = flags & SUM ? 1 : flags & NO_SUM ? 0 : (int32_t)a_int(a, "expert_weights_norm", IS("mellum"));
            m->act = act;
            m->clamp = a_float_at(a, "swiglu_clamp_exp", i, 0); m->sh_clamp = a_float_at(a, "swiglu_clamp_shexp", i, 0);
            m->clamp_first = IS("maple");
            if (IS("maple") || IS("bienenelfe1") || IS("maion-coder") || gemma) m->scale = 0;
            if (IS("bienenelfe1")) m->bias_on_logits = 1;
            m->gate_b = a_vec(a, i, "blk.%lld.ffn_gate_exps.bias", m->ff * m->n_exp, 0);
            m->up_b = a_vec(a, i, "blk.%lld.ffn_up_exps.bias", m->ff * m->n_exp, 0);
            m->down_b = a_vec(a, i, "blk.%lld.ffn_down_exps.bias", w * m->n_exp, 0);
            m->exp_norm = a_vec(a, i, "blk.%lld.ffn_post_exp_norm.weight", w * m->n_exp, 0);
            m->sh_norm = a_vec(a, i, "blk.%lld.ffn_post_shexp_norm.weight", w, 0);
            m->weigh_first = llama4; m->by_logits = llama4 || IS("grovemoe");
            if (IS("grovemoe")) {
                const gtensor *down = a_tensor(a, i, "blk.%lld.ffn_down_chexps.weight");
                amoe *s = &l->chunk;
                *s = *m;
                s->share = a_int(a, "experts_per_group", 0);
                if (!down || s->share < 1 || m->n_exp % s->share) bare_fail("%lld experts in groups of %lld", m->n_exp, s->share);
                int64_t n = m->n_exp / s->share;
                s->ff = s->step = (int64_t)down->dims[0];
                s->scale = (m->scale != 0 ? m->scale : 1.0f) * a_float(a, "expert_group_scale", 0);
                s->gate = a_mat(a, i, "blk.%lld.ffn_gate_chexps.weight", w, s->ff * n, 1);
                s->up = a_mat(a, i, "blk.%lld.ffn_up_chexps.weight", w, s->ff * n, 1);
                s->down = a_mat(a, i, "blk.%lld.ffn_down_chexps.weight", s->ff, w * n, 1);
                a_moe_room(a, s);
            }
            if (m->dim) {
                if (m->dim & 31 || m->sh_up.w) bare_fail("unsupported experts: %lld columns, shared expert of %lld", m->dim, m->sh_ff);
                l->lat_down = a_mat(a, i, "blk.%lld.ffn_latent_down.weight", w, m->dim, 1);
                l->lat_up = a_mat(a, i, "blk.%lld.ffn_latent_up.weight", m->dim, w, 1);
                if (!d->lat) { d->lat = a_batch(a, m->dim); d->lat2 = a_batch(a, m->dim); }
            }
        } else *m = (amoe){.act = act, .sh_clamp = a_float_at(a, "swiglu_clamp_shexp", i, 0), .eps = a->eps};
        int beside = m->n_exp && (gemma || ((arctic || grok) && a_tensor(a, i, "blk.%lld.ffn_up.weight")));
        if (!m->n_exp || beside) {          // a plain block; beside the experts it takes the place of a shared expert
            const gtensor *down = a_tensor(a, i, "blk.%lld.ffn_down.weight");
            m->sh_ff = down ? (int64_t)down->dims[0] : a->n_ff;
            m->sh_gate = a_mat(a, i, "blk.%lld.ffn_gate.weight", w, m->sh_ff, act != A_RELU2);
            m->sh_up = a_mat(a, i, "blk.%lld.ffn_up.weight", w, m->sh_ff, 1);
            m->sh_down = a_mat(a, i, "blk.%lld.ffn_down.weight", m->sh_ff, w, 1);
            a_moe_room(a, m);
        }
        if (gemma && m->n_exp) {
            float *r = a_alloc((size_t)w * 4);
            memcpy(r, a_vec(a, i, "blk.%lld.ffn_gate_inp.scale", w, 1), (size_t)w * 4);
            k_scale(r, (size_t)w, 1.0f / sqrtf((float)w));
            l->route_norm = r;
            l->moe_norm = a_vec(a, i, "blk.%lld.pre_ffw_norm_2.weight", w, 1);
            m->sum_norm = a_vec(a, i, "blk.%lld.post_ffw_norm_2.weight", w, 1);
            m->sh_norm = a_vec(a, i, "blk.%lld.post_ffw_norm_1.weight", w, 1);
        }
        if (arctic) l->moe_norm = a_vec(a, i, "blk.%lld.ffn_norm_exps.weight", w, 1);
        l->ffn_scale = IS("cohere2moe") && m->sh_up.w && m->n_exp ? 0.5f : grok && beside ? 0.70710678118654752f : ffn_scale;
        if (d->pl) {
            l->pl_gate = a_mat(a, i, "blk.%lld.inp_gate.weight", w, d->pl, 1);
            l->pl_out = a_mat(a, i, "blk.%lld.proj.weight", d->pl, w, 1);
            l->pl_norm = a_vec(a, i, "blk.%lld.post_norm.weight", w, 1);
        }
    }
    a->stages += a->n_layer * 32;
    if (d->pl > most_g) most_g = d->pl;
    a_widen(a, wide);
    d->q = a_batch(a, wide); d->k = a_batch(a, most_k); d->v = a_batch(a, most_k); d->g = a_batch(a, most_g);
    d->h = a_wide(a, w); d->y = a_wide(a, w); d->h2 = a_batch(a, w); d->r = a_batch(a, w);
    for (int64_t i = 0; i < a->n_layer; i++) {
        amoe *m = &d->l[i].moe;
        if (d->l[i].moe_norm) m->sh_x = d->h2;
        if (d->l[i].route_norm || (IS("smallthinker") && m->n_exp)) m->route = d->r;
        if (m->dim) m->route = d->h;
    }
    #undef IS
    a_check(a);
}

// ---------------------------------------------------------------- the pass

static void norm(const model_t *d, float *y, const float *x, const float *w, const float *b, int64_t n, float eps) {
    if (d->ln) { k_layernorm(y, x, w, b, (size_t)n, eps); return; }
    if (d->groups > 1) for (int64_t g = n / d->groups, i = 0; i < n; i += g) k_rmsnorm_eps(y + i, x + i, w + i, (size_t)g, eps);
    else k_rmsnorm_eps(y, x, w, (size_t)n, eps);
    if (b) k_axpy(y, b, (size_t)n, 1.0f);
}

typedef struct { const layer *l; float *q, *k, *v; int64_t qs, ks, at; } larg;     // at: of the first token in x, h and y, which have the whole pass
static void start_job(actx *c, int64_t t, void *p) {
    const arch *a = c->a; const model_t *d = a->priv; const layer *l = ((larg *)p)->l;
    int64_t w = a->n_embd;
    t += ((larg *)p)->at;
    if (l->moe.route && !l->route_norm) memcpy(d->r + t * w, a->x + t * w, (size_t)w * 4);      // this router reads x as it is before the layer
    norm(d, d->h + t * w, a->x + t * w, l->attn_norm, l->attn_norm_b, w, a->eps);
}
static void heads(float *x, const float *w, int64_t n, int64_t head, float eps) {
    for (int64_t h = 0; h < n; h++) k_rmsnorm_eps(x + h * head, x + h * head, w ? w + h * head : NULL, (size_t)head, eps);
}
static void clamp(float *x, int64_t n, float most) { for (int64_t i = 0; i < n; i++) x[i] = fminf(fmaxf(x[i], -most), most); }
static void qkv_job(actx *c, int64_t t, void *p) {          // what comes between the products and RoPE
    const arch *a = c->a; const model_t *d = a->priv; const larg *g = p; const layer *l = g->l;
    int64_t qd = l->n_head * l->head, kd = l->n_kv * l->head;
    float *q = g->q + t * g->qs, *k = g->k ? g->k + t * g->ks : NULL, *v = g->v ? g->v + t * g->ks : NULL;
    if (v && !l->v.w && !l->qkv.w && !l->value.n_exp) memcpy(v, k, (size_t)kd * 4);     // gemma4 without attn_v: the keys are the values
    if (l->qb) k_axpy(q, l->qb, (size_t)qd, 1.0f);
    if (l->kb && k) k_axpy(k, l->kb, (size_t)kd, 1.0f);
    if (l->vb && v) k_axpy(v, l->vb, (size_t)kd, 1.0f);
    if (d->clamp > 0) { clamp(q, qd, d->clamp); clamp(k, kd, d->clamp); clamp(v, kd, d->clamp); }
    if (d->flags & ROPE_FIRST && l->rope) {
        void (*turn)(float *, const float *, size_t) = d->flags & PAIRS ? k_rope_interleaved : k_rope_any;
        const float *at = l->rope + (c->pos + t) * l->rot;
        for (int64_t h = 0; h < l->n_head; h++) turn(q + h * l->head, at, (size_t)l->rot);
        for (int64_t h = 0; h < l->n_kv; h++) turn(k + h * l->head, at, (size_t)l->rot);
    }
    if (l->qn && d->flags & NORM_ALL) { k_rmsnorm_eps(q, q, l->qn, (size_t)qd, a->eps); k_rmsnorm_eps(k, k, l->kn, (size_t)kd, a->eps); }
    else if (l->qn || l->unit) { heads(q, l->qn, l->n_head, l->head, a->eps); if (k) heads(k, l->kn, l->n_kv, l->head, a->eps); }
    if (d->unit_v && v) heads(v, NULL, l->n_kv, l->head, a->eps);
    if (l->temper) {
        float at = ((float)(c->pos + t) + d->temper_from) / (float)d->temper_len;
        k_scale(q, (size_t)qd, d->temper_pow ? powf(1.0f + at, d->temper) : logf(floorf(at) + 1.0f) * d->temper + 1.0f);
    }
}
static void gate_job(actx *c, int64_t t, void *p) {         // the attention's output times its gate
    const model_t *d = c->a->priv; const larg *g = p; const layer *l = g->l;
    int64_t n = l->gate.rows, qd = l->n_head * l->head;
    float *s = d->g + t * A_STRIDE(n), *y = d->q + t * g->qs;
    if (l->gb) for (int64_t i = 0, each = n / l->n_head; i < n; i++) s[i] += l->gb[i / each];
    if (!(d->flags & SOFTPLUS)) a_act(A_SIGMOID, s, (size_t)n);
    else {
        for (int64_t i = 0; i < n; i++) s[i] *= d->gate_beta;
        a_act(A_SOFTPLUS, s, (size_t)n);
        for (int64_t i = 0; i < n; i++) s[i] /= d->gate_beta;
    }
    if (n == qd) k_mulv(y, s, (size_t)qd);
    else for (int64_t h = 0; h < l->n_head; h++) k_scale(y + h * l->head, (size_t)l->head, s[h]);
}
static void half_job(actx *c, int64_t t, void *p) {         // x += attention, and what the feed-forward block reads
    const arch *a = c->a; const model_t *d = a->priv; const layer *l = ((larg *)p)->l;
    int64_t w = a->n_embd;
    t += ((larg *)p)->at;
    float *x = a->x + t * w, *y = d->y + t * w;
    if (l->ob) k_axpy(y, l->ob, (size_t)w, 1.0f);
    if (d->attn_scale != 1.0f) k_scale(y, (size_t)w, d->attn_scale);
    if (l->attn_post) k_rmsnorm_eps(y, y, l->attn_post, (size_t)w, a->eps);
    if (l->moe_norm && !l->route_norm) k_rmsnorm_eps(d->h + t * w, x, l->moe_norm, (size_t)w, a->eps);
    if (l->attn_keep) k_mulv(x, l->attn_keep, (size_t)w);
    k_add(x, y, (size_t)w);
    if (l->moe_norm) {
        k_rmsnorm_eps(d->h2 + t * w, x, l->ffn_norm, (size_t)w, a->eps);
        if (!l->route_norm) return;
        k_rmsnorm_eps(d->r + t * w, x, l->route_norm, (size_t)w, a->eps);
        k_rmsnorm_eps(d->h + t * w, x, l->moe_norm, (size_t)w, a->eps);
    } else if (l->ffn_norm) norm(d, d->h + t * w, x, l->ffn_norm, l->ffn_norm_b, w, a->eps);
}
static void end_job(actx *c, int64_t t, void *p) {          // x += feed-forward block
    const arch *a = c->a; const model_t *d = a->priv; const layer *l = ((larg *)p)->l;
    int64_t w = a->n_embd;
    t += ((larg *)p)->at;
    float *x = a->x + t * w, *y = d->y + t * w;
    if (l->chunk.n_exp) k_add(y, d->h2 + t * w, (size_t)w);
    if (l->ffn_scale != 1.0f) k_scale(y, (size_t)w, l->ffn_scale);
    if (l->ffn_post) k_rmsnorm_eps(y, y, l->ffn_post, (size_t)w, a->eps);
    if (l->ffn_keep) k_mulv(x, l->ffn_keep, (size_t)w);
    k_add(x, y, (size_t)w);
    if (l->out_scale != 1.0f && !d->pl) k_scale(x, (size_t)w, l->out_scale);
}
static void pl_embd_job(actx *c, int64_t t, void *p) {      // the vectors of token t for all layers
    const arch *a = c->a; const model_t *d = a->priv;
    int64_t n = d->pl, all = n * a->n_layer;
    float *y = d->pls + t * A_STRIDE(all), *e = c->scratch;
    (void)p;
    bare_dequant_row(d->pl_embd->type, a->f->data + d->pl_embd->off + c->e->tokens[t] * bare_type_row_bytes(d->pl_embd->type, all), all, e);
    k_scale(e, (size_t)all, sqrtf((float)n * 0.5f));
    for (int64_t i = 0; i < a->n_layer; i++) k_rmsnorm_eps(y + i * n, y + i * n, d->pl_proj_norm, (size_t)n, a->eps * (float)a->n_embd);
    k_mix(e, y, (size_t)all, 1.0f, sqrtf(0.5f));
    memcpy(y, e, (size_t)all * 4);
}
static void pl_gate_job(actx *c, int64_t t, void *p) {
    const arch *a = c->a; const model_t *d = a->priv; const layer *l = ((larg *)p)->l;
    float *g = d->g + t * A_STRIDE(d->pl);
    a_act(A_GELU, g, (size_t)d->pl);
    k_mulv(g, d->pls + t * A_STRIDE(d->pl * a->n_layer) + (l - d->l) * d->pl, (size_t)d->pl);
}
static void pl_end_job(actx *c, int64_t t, void *p) {
    const arch *a = c->a; const model_t *d = a->priv; const layer *l = ((larg *)p)->l;
    int64_t w = a->n_embd;
    float *x = a->x + t * w, *y = d->y + t * w;
    k_rmsnorm_eps(y, y, l->pl_norm, (size_t)w, a->eps);
    k_add(x, y, (size_t)w);
    if (l->out_scale != 1.0f) k_scale(x, (size_t)w, l->out_scale);
}

static int apart(const layer *l) { return l->lat_down.w || l->chunk.n_exp; }        // more than experts between the attention and end_job
static const amoe *moe_of(const arch *a, int64_t i) { const layer *l = &((const model_t *)a->priv)->l[i]; return apart(l) ? NULL : &l->moe; }
static int cuts(const arch *a, const model_t *d) {          // can the experts have more tokens at once than the attention?
    for (int64_t i = 0; i < a->n_layer; i++) {
        const layer *l = &d->l[i];
        if (apart(l) || l->value.n_exp || l->msa.q.w || l->moe_norm || l->route_norm || l->moe.route || l->kv != &l->own) return 0;
    }
    return !d->pl;
}
static void ending(actx *c, larg *g) {
    const arch *a = c->a; const model_t *d = a->priv; const layer *l = g->l;
    int64_t w = a->n_embd;
    a_for(c, c->n, end_job, g);
    if (!d->pl) return;
    a_mul(c, &l->pl_gate, a->x, w, d->g, A_STRIDE(d->pl));
    a_prep_after(c, pl_gate_job, g, d->g, A_STRIDE(d->pl), d->pl);
    a_mulp(c, &l->pl_out, d->y, w);
    a_barrier(c);
    a_for(c, c->n, pl_end_job, g);
}

static int32_t predict_top_expert(const model_t *d, const layer *l, const float *x, int64_t w, float eps) {
    static float pf_buf[2 * 32768];
    const amoe *m = &l->moe;
    const mat *inp = &m->inp;
    int64_t n = m->n_exp;
    if (n <= 0 || n > 512 || inp->cols != w || w > 32768) return -1;
    float *nx = pf_buf;
    float scores[512];
    if (l->ffn_norm) norm(d, nx, x, l->ffn_norm, l->ffn_norm_b, w, eps);
    else memcpy(nx, x, (size_t)w * 4);
    if (inp->type == TYPE_BF16 && !(w & 15) && !(n & 3)) {
        for (int64_t r = 0; r < n; r += 4)
            k_bf16_dot4((const uint16_t *)(inp->w + r * inp->rb), (size_t)inp->rb, nx, (size_t)w, scores + r, 1.0f);
    } else if (inp->type == TYPE_F32) {
        for (int64_t r = 0; r < n; r++)
            scores[r] = k_dotf((const float *)(inp->w + r * inp->rb), nx, (size_t)w);
    } else {
        float *row = nx + w;
        for (int64_t r = 0; r < n; r++) {
            bare_dequant_row(inp->type, inp->w + r * inp->rb, w, row);
            scores[r] = k_dotf(row, nx, (size_t)w);
        }
    }
    if (m->inp_b) k_axpy(scores, m->inp_b, (size_t)n, 1.0f);
    if (m->probs_b && (m->by_logits || m->bias_on_logits)) k_axpy(scores, m->probs_b, (size_t)n, 1.0f);
    int32_t best = 0;
    float best_v = scores[0];
    for (int64_t r = 1; r < n; r++) if (scores[r] > best_v) { best_v = scores[r]; best = (int32_t)r; }
    return best;
}

static void prefetch_moe_job(actx *c, int64_t j, void *p) {
    (void)j;
    int64_t i = (int64_t)(intptr_t)p;
    const arch *a = c->a;
    const model_t *d = a->priv;
    if (!a_stream_prefetch_idle()) return;
    int64_t lim = i + 6 < a->n_layer ? i + 6 : a->n_layer;
    for (int64_t k = i; k < lim; k++) {
        const layer *lk = &d->l[k];
        if (!lk->moe.live || lk->moe.route || lk->moe_norm || apart(lk)) break;
        int32_t best = predict_top_expert(d, lk, a->x, a->n_embd, a->eps);
        if (best < 0) break;
        if (!a_stream_prefetch(lk->moe.live, best)) break;
    }
}

static void part(actx *c, int64_t i, int64_t from) {
    arch *a = c->a;
    model_t *d = a->priv;
    int64_t w = a->n_embd, n = c->n;
    if (i) ending(c, &(larg){.l = &d->l[i - 1], .at = from});
    if (i == a->n_layer) return;
    layer *l = &d->l[i];
    if (n == 1 && l->moe.live && !model_memory) a_for_nowait(c, 1, prefetch_moe_job, (void *)(intptr_t)i);
    int64_t qd = l->n_head * l->head, kd = l->n_kv * l->head, qs = A_STRIDE(l->qkv.w ? qd + 2 * kd : qd), ks = A_STRIDE(kd);
    larg g = {l, d->q, d->k, d->v, qs, ks, from};
    a_prep_after(c, start_job, &g, d->h + from * w, w, w);
    if (l->gate.w) a_mulp(c, &l->gate, d->g, A_STRIDE(l->gate.rows));
    if (l->msa.q.w) a_msa_mulp(c, &l->msa);
    if (l->qkv.w) { a_mulp(c, &l->qkv, d->q, qs); g.k = d->q + qd; g.v = g.k + kd; g.ks = ks = qs; }
    else {
        a_mulp(c, &l->q, d->q, qs);
        if (l->k.w) a_mulp(c, &l->k, d->k, ks); else g.k = NULL;
        if (l->v.w) a_mulp(c, &l->v, d->v, ks); else if (!g.k) g.v = NULL;
    }
    a_barrier(c);
    if (l->value.n_exp) a_moe(c, &l->value, d->h, d->v);
    aattn at = {.kv = l->kv, .n_head = l->n_head, .q = g.q, .qs = qs, .k = g.k, .v = g.v, .ks = ks, .vs = ks, .scale = d->keys_scale, .cap = d->keys_cap,
                .rope = d->flags & ROPE_FIRST ? NULL : l->rope, .rot = l->rot, .interleaved = (d->flags & PAIRS) != 0,
                .sink = l->sink, .out = d->q, .os = qs, .first = qkv_job, .arg = &g};
    if (l->msa.q.w) a_msa_choose(c, &l->msa, &at);
    a_ahead(c, &l->o);
    a_attend(c, &at);
    a_prep_after(c, l->gate.w ? gate_job : NULL, &g, d->q, qs, qd);
    a_mulp(c, &l->o, d->y + from * w, w);
    a_ahead(c, &l->moe.inp);
    a_barrier(c);
    a_for(c, n, half_job, &g);
    if (!apart(l)) return;                  // a_long goes on
    if (l->lat_down.w) {
        a_mul(c, &l->lat_down, d->h, w, d->lat, l->moe.dim);
        a_moe(c, &l->moe, d->lat, d->lat2);
        a_mul(c, &l->lat_up, d->lat2, l->moe.dim, d->y, w);
    } else a_moe(c, &l->moe, d->h, d->y);
    if (l->chunk.n_exp) a_moe(c, &l->chunk, d->h, d->h2);
}
static along long_of(const model_t *d) { return (along){part, moe_of, d->h, d->y}; }

static void pass(actx *c) {
    arch *a = c->a;
    model_t *d = a->priv;
    along g = long_of(d);
    if (d->pl) {
        a_mul(c, &d->pl_proj, a->x, a->n_embd, d->pls, A_STRIDE(d->pl * a->n_layer));
        a_for(c, c->n, pl_embd_job, NULL);
    }
    a_long(c, &g);
    a_output(c);
}
static void load_all(arch *a) {
    a_long_load(a);
    load(a);
    along g = long_of(a->priv);
    a_long_open(a, cuts(a, a->priv), &g);
}
const archdef arch_moe = {" qwen3moe qwen3vlmoe olmoe qwen2moe llama+moe mistral3+moe phimoe granite+moe granitemoe+moe ernie4_5-moe hunyuan-moe gpt-oss"
                          " gemma4+moe glm4moe hy_v3 dots1 bailingmoe2 minicpm+moe minicpm5_moe k2-horizon+moe minimax-m2 minimax-m3 laguna flint step35 mimo2 ergo exaone-moe"
                          " maple mellum cohere2moe afmoe smallthinker llama4 arctic dbrx grok grovemoe bailingmoe beam bienenelfe1 maion-coder rnd1 llada-moe refact+moe ", load_all, pass, NULL};
