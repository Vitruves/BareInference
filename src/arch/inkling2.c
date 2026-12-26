// Inkling 2: no RoPE but a bias for each distance that depends on the token, a sink that every token makes for itself, short
// convolutions over tokens after k, v and both blocks, and a mix of the states of earlier blocks in front of every block.
// The loop variant runs the layers in the middle several times; from the second pass on they read messages of the pass before.
#include "depth.h"
#include "moe.h"
#include "recur.h"

typedef struct { mat down[4], gain[4], forget[4]; const float *query; int64_t rank; } loop;    // for q, k, v and the experts; query [4][n_embd]
typedef struct {
    int64_t swa, extent, block;             // block: the layer starts a new state
    mat q, k, v, o, gate, sink, rel, kc, vc;                // kc, vc: weights of the convolutions that depend on the token
    const float *q_clip, *rel_clip, *norm[3], *res, *ffn_res, *ffn_norm;
    float *table;                           // [n_rel][A_STRIDE(extent)]: the bias for distances extent - 1 to 0
    tconv conv[4];                          // of k, v and the results of the two blocks: weights shared, tokens before of its own
    kvc kv;
    amoe moe;
    const loop *lp;                         // NULL in the first pass
} visit;
typedef struct {
    visit *l; int64_t n;                    // in the order they run
    int64_t start, end, passes, block, n_rel, taps;
    depth bank[2];                          // the states of this pass and of the one before
    const float *embd_norm, *out_res;
    float qk_clip, rel_clip, floor, alpha;
    float *x, *in[3], *cur, *y, *first, *last, *msg[4], *pair, *low, *gain, *forget;
    float *q, *k, *v, *r, *g, *s, *kc, *vc; __fp16 *qh;
} ink;

// out = scale * (x + conv(x)): the same as another last weight
static void with_input(tconv *v, float scale) {
    float *w = (float *)v->w;
    for (int64_t i = 0; i < v->taps * v->ch; i++) w[i] = scale * (w[i] + (i >= (v->taps - 1) * v->ch));
}
static void own_history(tconv *v) { v->hist = a_alloc((size_t)((v->taps - 1) * v->ch) * 4); }

static void layer_load(arch *a, ink *d, visit *l, int64_t i) {
    int64_t w = a->n_embd, hd = a->head, H = a->n_head, kd = a->n_kv * hd, taps = d->taps, window = a_int(a, "attention.sliding_window", 0);
    l->swa = a_int_at(a, "attention.sliding_window_pattern", i, 0);
    l->extent = l->swa ? window : a_int(a, "attention.relative_extent", 0);
    l->block = i % d->block == 0;
    if (a_int_at(a, "attention.head_count", i, H) != H || a_int_at(a, "attention.head_count_kv", i, a->n_kv) != a->n_kv) bare_fail("layer %lld: other numbers of heads", i, 0);
    l->q = a_mat(a, i, "blk.%lld.attn_q.weight", w, H * hd, 1);
    l->k = a_mat(a, i, "blk.%lld.attn_k.weight", w, kd, 1); l->v = a_mat(a, i, "blk.%lld.attn_v.weight", w, kd, 1);
    l->o = a_mat(a, i, "blk.%lld.attn_output.weight", H * hd, w, 1);
    l->gate = a_mat(a, i, "blk.%lld.attn_gate.weight", w, H * hd, 1);
    l->sink = a_mat(a, i, "blk.%lld.attn_sink_proj.weight", w, H, 1);
    l->rel = a_mat(a, i, "blk.%lld.attn_rel.weight", w, d->n_rel * H, 1);
    l->q_clip = a_vec(a, i, "blk.%lld.attn_q_clip.weight", H * hd, 1); l->rel_clip = a_vec(a, i, "blk.%lld.attn_rel_clip.weight", d->n_rel * H, 1);
    const float *t = a_vec(a, i, "blk.%lld.attn_rel_bias.weight", d->n_rel * l->extent, 1);
    int64_t s = A_STRIDE(l->extent);
    l->table = a_alloc((size_t)(d->n_rel * s) * 4);
    for (int64_t r = 0; r < d->n_rel; r++) for (int64_t j = 0; j < l->extent; j++) l->table[r * s + l->extent - 1 - j] = t[j * d->n_rel + r];
    if (a->n_head / a->n_kv * (s + 32) > a->scratch) a->scratch = a->n_head / a->n_kv * (s + 32);
    tconv_load(a, &l->conv[0], i, "blk.%lld.attn_k_conv.weight", NULL, taps, kd);
    tconv_load(a, &l->conv[1], i, "blk.%lld.attn_v_conv.weight", NULL, taps, kd);
    tconv_load(a, &l->conv[2], i, "blk.%lld.attn_post_conv.weight", NULL, taps, w);
    tconv_load(a, &l->conv[3], i, "blk.%lld.ffn_post_conv.weight", NULL, taps, w);
    for (int j = 0; j < 4; j++) with_input(&l->conv[j], 1.0f / sqrtf((float)((j < 2 && !l->swa ? 2 : 1) * taps + 1)));
    if (l->swa) l->norm[0] = l->norm[1] = l->norm[2] = a_vec(a, i, "blk.%lld.attn_norm.weight", w, 1);
    else {
        l->norm[0] = a_vec(a, i, "blk.%lld.attn_q_inp_norm.weight", w, 1);
        l->norm[1] = a_vec(a, i, "blk.%lld.attn_k_inp_norm.weight", w, 1);
        l->norm[2] = a_vec(a, i, "blk.%lld.attn_v_inp_norm.weight", w, 1);
        l->kc = a_mat(a, i, "blk.%lld.attn_k_conv_proj.weight", w, taps * a->n_kv, 1);
        l->vc = a_mat(a, i, "blk.%lld.attn_v_conv_proj.weight", w, taps * a->n_kv, 1);
    }
    if (i) l->res = a_vec(a, i, "blk.%lld.attn_res_query.weight", (l->swa ? 1 : 3) * w, 1);
    l->ffn_res = a_vec(a, i, "blk.%lld.ffn_res_query.weight", w, 1);
    l->ffn_norm = a_vec(a, i, "blk.%lld.ffn_norm.weight", w, 1);
    a_kv(a, &l->kv, hd, hd, a->n_kv, l->swa ? window : 0);
    amoe *m = &l->moe;
    a_moe_load(a, m, i);
    m->gating = MOE_SIGMOID; m->norm = 1; m->norm_eps = 1e-20f; m->groups = 0;
    m->situ = a_float(a, "activation.situ_beta", 0); m->situ_linear = a_float(a, "activation.situ_linear_beta", 0);
}
static const loop *loop_load(arch *a, int64_t i) {
    static const char *const names[4][3] = {
        {"blk.%lld.loop_q_ctrl_down.weight", "blk.%lld.loop_q_ctrl_gain.weight", "blk.%lld.loop_q_ctrl_forget.weight"},
        {"blk.%lld.loop_k_ctrl_down.weight", "blk.%lld.loop_k_ctrl_gain.weight", "blk.%lld.loop_k_ctrl_forget.weight"},
        {"blk.%lld.loop_v_ctrl_down.weight", "blk.%lld.loop_v_ctrl_gain.weight", "blk.%lld.loop_v_ctrl_forget.weight"},
        {"blk.%lld.loop_ffn_ctrl_down.weight", "blk.%lld.loop_ffn_ctrl_gain.weight", "blk.%lld.loop_ffn_ctrl_forget.weight"}};
    loop *l = a_alloc(sizeof *l);
    int64_t w = a->n_embd;
    l->rank = a_int(a, "loop.gate_rank", 0);
    l->query = a_vec(a, i, "blk.%lld.loop_msg_query.weight", 4 * w, 1);
    for (int j = 0; j < 4; j++) {
        l->down[j] = a_mat(a, i, names[j][0], 2 * w, l->rank, 1);
        l->gain[j] = a_mat(a, i, names[j][1], l->rank, w, 1); l->forget[j] = a_mat(a, i, names[j][2], l->rank, w, 1);
    }
    return l;
}
static void load(arch *a) {
    ink *d = a->priv = a_alloc(sizeof *d);
    int64_t w = a->n_embd, H = a->n_head, hd = a->head, L = a->n_layer;
    int looped = !strcmp(a->name, "inkling2_loop");
    d->passes = 1; d->end = L;
    if (looped) { d->start = a_int(a, "loop.start", 0); d->end = a_int(a, "loop.end", 0); d->passes = a_int(a, "loop.count", 0); }
    d->block = a_int(a, "attn_res.block_size", 0); d->n_rel = a_int(a, "attention.relative_length", 0); d->taps = a_int(a, "shortconv.l_cache", 0);
    d->qk_clip = a_float(a, "attention.qk_clip", 0); d->rel_clip = a_float(a, "attention.relative_clip", 0);
    d->floor = a_float(a, "attention.log_scale_floor", 0); d->alpha = a_float(a, "attention.log_scale_alpha", 0);
    if (d->block < 1 || d->n_rel < 1 || d->qk_clip <= 0 || d->rel_clip <= 0 || d->floor <= 0 || a_float(a, "activation.situ_beta", 0) <= 0
        || a_int(a, "attention.sliding_window", 0) < 1 || a_int(a, "attention.relative_extent", 0) < 1) bare_fail("missing metadata of %s", (int64_t)a->name, 0);
    if (looped && (d->passes < 1 || d->start < 1 || d->start >= d->end || d->end > L || d->start % d->block || d->end % d->block))
        bare_fail("unsupported loop over layers %lld to %lld", d->start, d->end);
    int64_t core = d->end - d->start;
    d->n = L + (d->passes - 1) * core;
    d->l = a_alloc((size_t)d->n * sizeof *d->l);
    for (int64_t i = 0; i < d->end; i++) layer_load(a, d, &d->l[i], i);
    for (int64_t i = d->end; i < L; i++) layer_load(a, d, &d->l[i + (d->passes - 1) * core], i);
    for (int64_t i = d->start; looped && i < d->end; i++) {
        const loop *lp = loop_load(a, i);
        for (int64_t p = 1; p < d->passes; p++) {
            visit *l = &d->l[i + p * core];
            *l = d->l[i];
            l->lp = lp;
            for (int j = 0; j < 4; j++) own_history(&l->conv[j]);
            a_kv(a, &l->kv, hd, hd, a->n_kv, l->swa ? l->kv.window : 0);
        }
    }
    d->embd_norm = a_vec(a, -1, "token_embd_norm.weight", w, 1);
    d->out_res = a_vec(a, -1, "output_res_query.weight", w, 1);
    a->m->cap = a_float(a, "final_logit_softcapping", 0);
    for (int i = 0; i < (looped ? 2 : 1); i++) { d->bank[i].eps = 1e-6f; d->bank[i].scale = 1.0f / sqrtf((float)w); a_depth_init(a, &d->bank[i], (L + d->block - 1) / d->block); }
    for (int i = 0; i < 3; i++) d->in[i] = a_batch(a, w);
    d->x = a_batch(a, w); d->cur = a_batch(a, w); d->y = a_batch(a, w);
    if (looped) {
        for (int i = 0; i < 4; i++) d->msg[i] = a_batch(a, w);
        d->first = a_batch(a, w); d->last = a_batch(a, w); d->pair = a_batch(a, 2 * w); d->low = a_batch(a, a_int(a, "loop.gate_rank", 0));
        d->gain = a_batch(a, w); d->forget = a_batch(a, w);
    }
    d->q = a_batch(a, H * hd); d->k = a_batch(a, a->n_kv * hd); d->v = a_batch(a, a->n_kv * hd); d->r = a_batch(a, d->n_rel * H);
    d->g = a_batch(a, H * hd); d->s = a_batch(a, H); d->kc = a_batch(a, d->taps * a->n_kv); d->vc = a_batch(a, d->taps * a->n_kv);
    d->qh = a_alloc((size_t)(MAX_BATCH * H * hd) * 2);
    a->recurrent = 1;
    a->stages = a->stages / L * d->n + 64 * d->n + 64;
}
static void reset(arch *a) {
    ink *d = a->priv;
    for (int64_t i = 0; i < d->n; i++) for (int j = 0; j < 4; j++) memset(d->l[i].conv[j].hist, 0, (size_t)((d->taps - 1) * d->l[i].conv[j].ch) * 4);
}

typedef struct { ink *d; const visit *l; int j, add; const float *from; float *to; } arg;

// x at most that long
static void clip(float *x, int64_t n, float most) {
    float len = sqrtf(k_dotf(x, x, (size_t)n));
    if (len > most) k_scale(x, (size_t)n, most / len);
}

// ---- a convolution whose weights are those of the file for each channel plus one of the token for each head
static void token_conv(const tconv *v, int64_t c0, int64_t d, float *x, int64_t stride, const float *more, int64_t ms, float scale, int64_t n) {
    int64_t old = v->taps - 1;
    float keep[old][d];
    #define ROW(i) ((i) >= 0 ? x + (i) * stride : v->hist + (old + (i)) * v->ch + c0)
    for (int64_t k = 0; k < old; k++) memcpy(keep[k], ROW(n - old + k), (size_t)d * 4);
    for (int64_t t = n - 1; t >= 0; t--) {                      // backwards: a row is read by those after it
        const float *p[16];
        for (int64_t k = 0; k <= old; k++) p[k] = ROW(t - old + k);
        for (int64_t i = 0; i < d; i += 4) {
            float32x4_t s = VF(0);
            for (int64_t k = 0; k <= old; k++) s = vfmaq_f32(s, vld1q_f32(p[k] + i), vfmaq_n_f32(vld1q_f32(v->w + k * v->ch + c0 + i), VF(scale), more[t * ms + old - k]));
            vst1q_f32(x + t * stride + i, s);
        }
    }
    #undef ROW
    for (int64_t k = 0; k < old; k++) memcpy(v->hist + k * v->ch + c0, keep[k], (size_t)d * 4);
}
static void conv_job(actx *c, int64_t j, void *p) {         // a head of k or v for all tokens
    const arg *g = p;
    const ink *d = g->d;
    int64_t n = c->a->n_kv, hd = c->a->head, s = A_STRIDE(n * hd), h = j % n, val = j >= n;
    float *x = (val ? d->v : d->k) + h * hd;
    const float *more = (val ? d->vc : d->kc) + h * d->taps;
    if (g->l->kc.w) token_conv(&g->l->conv[val], h * hd, hd, x, s, more, A_STRIDE(d->taps * n), 1.0f / sqrtf((float)(2 * d->taps + 1)), c->n);
    else tconv_run(&g->l->conv[val], h * hd, hd, x, s, c->n, 0);
    for (int64_t t = 0; t < c->n; t++, x += s) {
        if (val) k_scale(x, (size_t)hd, 1.0f / sqrtf(k_dotf(x, x, (size_t)hd) / (float)hd + c->a->eps));
        else clip(x, hd, d->qk_clip);
    }
}

// ---- attention
static void query_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    const ink *d = g->d;
    int64_t H = c->a->n_head, hd = c->a->head, n = d->n_rel;
    float *q = d->q + t * A_STRIDE(H * hd), *r = d->r + t * A_STRIDE(H * n), far = (float)(c->pos + t + 1) / d->floor;
    float tau = !g->l->swa && far > 1.0f ? 1.0f + d->alpha * logf(far) : 1.0f;
    k_mulv(q, g->l->q_clip, (size_t)(H * hd)); k_mulv(r, g->l->rel_clip, (size_t)(H * n));
    for (int64_t h = 0; h < H; h++) { clip(q + h * hd, hd, d->qk_clip); clip(r + h * n, n, d->rel_clip); }
    if (tau != 1.0f) { k_scale(q, (size_t)(H * hd), tau); k_scale(r, (size_t)(H * n), tau); }
    for (int64_t h = 0; h < H; h++) k_to_f16(d->qh + (t * H + h) * hd, q + h * hd, (size_t)hd);
}
// the bias of the last n distances: sum of r[i] table[i], all rows in one pass
static void bias(float *out, const float *table, int64_t s, const float *r, int64_t n_rel, int64_t n) {
    for (int64_t i = 0; i < n; i += 16) {
        float32x4x4_t o = {{VF(0), VF(0), VF(0), VF(0)}};
        for (int64_t j = 0; j < n_rel; j++) {
            float32x4x4_t v = vld1q_f32_x4(table + j * s + i);
            for (int k = 0; k < 4; k++) o.val[k] = vfmaq_n_f32(o.val[k], v.val[k], r[j]);
        }
        vst1q_f32_x4(out + i, o);
    }
}
static void attend_job(actx *c, int64_t j, void *p) {       // a head of keys and the heads of queries that share it, for a token
    const arg *g = p;
    const ink *d = g->d;
    const visit *l = g->l;
    const kvc *kv = &l->kv;
    int64_t H = c->a->n_head, hd = kv->hk, h = j / c->n, t = j % c->n, share = H / kv->n_kv, len = c->pos + t + 1, s = A_STRIDE(l->extent), rs = A_STRIDE(H * d->n_rel);
    if (len > kv->window) len = kv->window;
    int64_t first = (c->pos + t + 1 - len) % kv->ring, n = len < kv->ring - first ? len : kv->ring - first;
    int64_t from = len < l->extent ? (l->extent - len) & ~(int64_t)15 : 0;      // distances that do not exist yet
    float *near = c->scratch, *out = d->q + t * A_STRIDE(H * hd) + h * share * hd;
    for (int64_t i = 0; i < share; i++) bias(near + i * s + from, l->table + from, s, d->r + t * rs + (h * share + i) * d->n_rel, d->n_rel, l->extent - from);
    k_attend_runs(d->qh + (t * H + h * share) * hd, kv->k + h * kv->ring * hd, kv->v + h * kv->ring * hd, out, share, hd, hd,
                  (arun[2]){{(int32_t)first, (int32_t)n}, {0, (int32_t)(len - n)}}, 2, 1.0f / sqrtf((float)hd), 0,
                  d->s + t * A_STRIDE(H) + h * share, near, s, l->extent);
    for (int64_t i = 0; i < share; i++) k_sigmoid_mul(out + i * hd, d->g + t * A_STRIDE(H * hd) + (h * share + i) * hd, (size_t)hd);
}
static void attention(actx *c, ink *d, const visit *l, const float *const *in, float *y) {
    arch *a = c->a;
    int64_t w = a->n_embd, H = a->n_head, qs = A_STRIDE(H * a->head), ks = A_STRIDE(a->n_kv * a->head), cs = A_STRIDE(d->taps * a->n_kv);
    arg g = {.d = d, .l = l};
    a_prep(c, in[0], w, w);
    a_mulp(c, &l->q, d->q, qs); a_mulp(c, &l->rel, d->r, A_STRIDE(H * d->n_rel)); a_mulp(c, &l->gate, d->g, qs); a_mulp(c, &l->sink, d->s, A_STRIDE(H));
    if (in[1] != in[0]) { a_barrier(c); a_prep(c, in[1], w, w); }
    a_mulp(c, &l->k, d->k, ks);
    if (l->kc.w) a_mulp(c, &l->kc, d->kc, cs);
    if (in[2] != in[1]) { a_barrier(c); a_prep(c, in[2], w, w); }
    a_mulp(c, &l->v, d->v, ks);
    if (l->vc.w) a_mulp(c, &l->vc, d->vc, cs);
    a_barrier(c);
    a_for_nowait(c, c->n, query_job, &g);
    a_for(c, 2 * a->n_kv, conv_job, &g);
    a_attend(c, &(aattn){.kv = &l->kv, .n_head = H, .k = d->k, .v = d->v, .ks = ks, .vs = ks});     // only stores
    a_for(c, a->n_kv * c->n, attend_job, &g);
    a_mul(c, &l->o, d->q, qs, y, w);
}

// ---- around the blocks
static void after_job(actx *c, int64_t j, void *p) {        // 128 channels: the convolution, then into the state
    const arg *g = p;
    int64_t w = c->a->n_embd, c0 = j * 128, n = w - c0 < 128 ? w - c0 : 128;
    float *y = g->d->y + c0, *x = g->d->x + c0;
    tconv_run(&g->l->conv[g->j], c0, n, y, w, c->n, 0);
    for (int64_t t = 0; t < c->n; t++) if (g->add) k_add(x + t * w, y + t * w, (size_t)n); else memcpy(x + t * w, y + t * w, (size_t)n * 4);
}
static void open_job(actx *c, int64_t t, void *p) {
    const ink *d = p;
    int64_t w = c->a->n_embd;
    k_rmsnorm_eps(d->x + t * w, c->a->x + t * w, d->embd_norm, (size_t)w, c->a->eps);
}
static void norm_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    int64_t w = c->a->n_embd;
    k_rmsnorm_eps(g->to + t * w, g->from + t * w, g->l->norm[g->j], (size_t)w, c->a->eps);
}
static void save_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    memcpy(g->to + t * c->a->n_embd, g->from + t * c->a->n_embd, (size_t)c->a->n_embd * 4);
}

// ---- a message of the pass before: x = (1 - tanh(forget)) x + tanh(gain) message, both from the two normalized
static void pair_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    int64_t w = c->a->n_embd;
    const float *x[2] = {g->from + t * w, g->d->msg[g->j] + t * w};
    for (int i = 0; i < 2; i++) {
        float *o = g->d->pair + t * A_STRIDE(2 * w) + i * w;
        memcpy(o, x[i], (size_t)w * 4);
        k_scale(o, (size_t)w, 1.0f / sqrtf(k_dotf(o, o, (size_t)w) / (float)w + 1e-6f));
    }
}
static void control_job(actx *c, int64_t t, void *p) {
    const arg *g = p;
    int64_t w = c->a->n_embd;
    const float *m = g->d->msg[g->j] + t * w, *norm = g->j < 3 ? g->l->norm[g->j] : g->l->ffn_norm;
    float *x = g->to + t * w, *gain = g->d->gain + t * w, *forget = g->d->forget + t * w;
    for (int64_t i = 0; i < w; i += 4) {
        float32x4_t v = vld1q_f32(g->from + t * w + i);
        v = vfmsq_f32(v, v_tanh(vld1q_f32(forget + i)), v);
        vst1q_f32(x + i, vfmaq_f32(v, v_tanh(vld1q_f32(gain + i)), vld1q_f32(m + i)));
    }
    k_rmsnorm_eps(x, x, norm, (size_t)w, c->a->eps);
}
static void control(actx *c, ink *d, const visit *l, int j, const float *from, float *to) {
    int64_t w = c->a->n_embd, r = l->lp->rank;
    arg g = {.d = d, .l = l, .j = j, .from = from, .to = to};
    a_prep_after(c, pair_job, &g, d->pair, A_STRIDE(2 * w), 2 * w);
    a_mulp(c, &l->lp->down[j], d->low, A_STRIDE(r));
    a_barrier(c);
    a_prep(c, d->low, A_STRIDE(r), r);
    a_mulp(c, &l->lp->gain[j], d->gain, w); a_mulp(c, &l->lp->forget[j], d->forget, w);
    a_barrier(c);
    a_for(c, c->n, control_job, &g);
}

static void pass(actx *c) {
    arch *a = c->a;
    ink *d = a->priv;
    int64_t core = d->end - d->start, states = 0, kept = 0, before = 0;     // states: in the bank of this pass; kept: those of the layers before the loop
    const depth *bank = &d->bank[0], *old = &d->bank[1];
    a_for(c, c->n, open_job, d);
    for (int64_t i = 0; i < d->n; i++) {
        const visit *l = &d->l[i];
        int64_t in_loop = i - d->start, w = a->n_embd;
        arg g = {.d = d, .l = l};
        if (d->passes > 1 && in_loop == 0) { kept = states; a_for(c, c->n, save_job, &(arg){.from = d->x, .to = d->first}); }
        if (l->lp && in_loop % core == 0) {         // the next pass begins with what the first one began with
            const depth *b = bank; bank = old; old = b;
            a_depth_copy(c, bank, old, kept);
            a_for_nowait(c, c->n, save_job, &(arg){.from = d->x, .to = d->last});
            a_barrier(c);
            a_for(c, c->n, save_job, &(arg){.from = d->first, .to = d->x});
            before = states; states = kept;
        }
        if (l->lp) a_depth_mix(c, old, kept + 1, before - kept - 1, d->last, l->lp->query, 4, NULL, d->msg);
        const float *in[3] = {d->in[0], l->swa ? d->in[0] : d->in[1], l->swa ? d->in[0] : d->in[2]};
        int64_t nq = l->swa ? 1 : 3;
        if (l->res) a_depth_mix(c, bank, 0, states, d->x, l->res, nq, l->lp ? NULL : l->norm, d->in);
        else for (int j = 0; j < nq; j++) a_for(c, c->n, norm_job, &(arg){.l = l, .j = j, .from = d->x, .to = d->in[j]});
        if (l->lp) for (int j = 2; j >= 0; j--) { control(c, d, l, j, in[j], d->in[j]); in[j] = d->in[j]; }       // in[0] last: the others may read it
        attention(c, d, l, in, d->y);
        if (l->block) a_depth_push(c, bank, states++, d->x);
        g.j = 2; g.add = !l->block;
        a_for(c, (w + 127) / 128, after_job, &g);
        a_depth_mix(c, bank, 0, states, d->x, l->ffn_res, 1, l->lp ? NULL : &l->ffn_norm, &d->cur);
        if (l->lp) control(c, d, l, 3, d->cur, d->cur);
        a_moe(c, &l->moe, d->cur, d->y);
        g.j = 3; g.add = 1;
        a_for(c, (w + 127) / 128, after_job, &g);
    }
    a_depth_mix(c, bank, 0, states, d->x, d->out_res, 1, NULL, &a->x);
    a_output(c);
}
const archdef arch_inkling2 = {" inkling2 inkling2_loop ", load, pass, reset};
