// Short causal convolutions over tokens, and the convolution layers of LFM2 and LFM3.
#include "recur.h"

void rbuf_need(rbuf *b, int64_t in, int64_t mid, int64_t aux) {
    if (in > b->is) b->is = in;
    if (mid > b->ms) b->ms = mid;
    if (aux > b->as) b->as = aux;
}
// An odd number of 128 byte lines per row: rows a multiple of 16 KB apart would share one set of the first cache.
static float *rows(int64_t *stride) { *stride = A_STRIDE(*stride) | 32; return a_alloc((size_t)(MAX_BATCH * *stride) * 4); }
void rbuf_alloc(rbuf *b) { b->in = rows(&b->is); b->mid = rows(&b->ms); b->aux = rows(&b->as); }

void tconv_load(arch *a, tconv *v, int64_t il, const char *w, const char *b, int64_t taps, int64_t ch) {
    if (taps < 2 || taps > 16 || (ch & 3)) bare_fail("unsupported convolution: %lld tokens, %lld channels", taps, ch);
    const float *f = a_vec(a, il, w, taps * ch, 1);
    float *t = a_alloc((size_t)(taps * ch) * 4);
    for (int64_t i = 0; i < ch; i++) for (int64_t k = 0; k < taps; k++) t[k * ch + i] = f[i * taps + k];
    *v = (tconv){.w = t, .b = b ? a_vec(a, il, b, ch, 0) : NULL, .hist = a_alloc((size_t)((taps - 1) * ch) * 4), .taps = taps, .ch = ch};
}

// The rows before the token stay in registers when taps and w (vectors of channels) are constants
static inline __attribute__((always_inline)) void conv_run(const tconv *v, int64_t c0, float *x, int64_t stride, int64_t n, int silu, int64_t taps, int w) {
    int64_t old = taps - 1, ch = v->ch;
    float32x4_t f[16][2], r[16][2], b[2];
    for (int i = 0; i < w; i++) {
        for (int64_t k = 0; k < taps; k++) f[k][i] = vld1q_f32(v->w + k * ch + c0 + 4 * i);
        for (int64_t k = 0; k < old; k++) r[k][i] = vld1q_f32(v->hist + k * ch + c0 + 4 * i);
        b[i] = v->b ? vld1q_f32(v->b + c0 + 4 * i) : vdupq_n_f32(-0.0f);
    }
    for (int64_t t = 0; t < n; t++, x += stride) for (int i = 0; i < w; i++) {
        r[old][i] = vld1q_f32(x + 4 * i);
        float32x4_t s = vmulq_f32(r[0][i], f[0][i]);
        for (int64_t k = 1; k < taps; k++) { s = vfmaq_f32(s, r[k][i], f[k][i]); r[k - 1][i] = r[k][i]; }
        s = vaddq_f32(s, b[i]);
        vst1q_f32(x + 4 * i, silu ? v_silu(s) : s);
    }
    for (int i = 0; i < w; i++) for (int64_t k = 0; k < old; k++) vst1q_f32(v->hist + k * ch + c0 + 4 * i, r[k][i]);
}
void tconv_run(const tconv *v, int64_t c0, int64_t d, float *x, int64_t stride, int64_t n, int silu) {
    for (int64_t i = 0; i < d; i += 8) {
        if (d - i < 8) conv_run(v, c0 + i, x + i, stride, n, silu, v->taps, 1);
        else if (v->taps == 4) conv_run(v, c0 + i, x + i, stride, n, silu, 4, 2);
        else if (v->taps == 3) conv_run(v, c0 + i, x + i, stride, n, silu, 3, 2);
        else conv_run(v, c0 + i, x + i, stride, n, silu, v->taps, 2);
    }
}

// ---------------------------------------------------------------- LFM2: out(c * conv(b * x)), with b, c, x = in(input)

void sconv_load(arch *a, sconv *s, int64_t il, rbuf *b) {
    int64_t w = a->n_embd;
    s->in = a_mat(a, il, "blk.%lld.shortconv.in_proj.weight", w, 3 * w, 1);
    s->out = a_mat(a, il, "blk.%lld.shortconv.out_proj.weight", w, w, 1);
    tconv_load(a, &s->conv, il, "blk.%lld.shortconv.conv.weight", NULL, a_int(a, "shortconv.l_cache", 3), w);
    rbuf_need(b, 3 * w, w, 0);
}
void sconv_in(actx *c, const sconv *s, const rbuf *b) { a_mulp(c, &s->in, b->in, b->is); }

typedef struct { const sconv *s; const rbuf *b; } sconv_arg;
static void sconv_job(actx *c, int64_t j, void *p) {                    // 128 channels of all tokens
    const sconv_arg *g = p;
    int64_t w = c->a->n_embd, c0 = j * 128, d = w - c0 < 128 ? w - c0 : 128;
    float *in = g->b->in + c0;
    for (int64_t t = 0; t < c->n; t++) k_mulv(in + t * g->b->is, in + t * g->b->is + 2 * w, (size_t)d);
    tconv_run(&g->s->conv, c0, d, in, g->b->is, c->n, 0);
    for (int64_t t = 0; t < c->n; t++) k_mulv(in + t * g->b->is, in + t * g->b->is + w, (size_t)d);
}
void sconv_out(actx *c, const sconv *s, const rbuf *b, float *y) {
    int64_t w = c->a->n_embd;
    a_for(c, (w + 127) / 128, sconv_job, &(sconv_arg){s, b});
    a_mul(c, &s->out, b->in, b->is, y, w);
}
