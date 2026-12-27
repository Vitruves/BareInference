// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Decision models ("System One"): a trunk of a language model that reads a state, a question and its options, and answers with
// one probability per option instead of text. No token is generated and the vocabulary is never scored: the answer is in the
// hidden state of the last token, multiplied with the 2 to 255 rows of the output matrix that belong to the option labels, or
// with a small head of its own. All questions of a request, and later requests about the same state, share the pass over it.
//
//   openjev, lev, nimble, pplx-decider   the logits of one label per option (A, B, ...); lev reads yes/no from a scale of 9
//   kev                                  the last token points at the end token of each option: cls.output
//   lfm2-d1                              labels with several spellings, yes/no and level numbers as their own words
//   decider                              Mapika decider: a plain prompt, and decider_config.json beside the model
#include "decide.h"
#include "arch.h"
#include "json.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D_OPENJEV, D_LEV, D_NIMBLE, D_PPLX, D_KEV, D_LFM2, D_MAPIKA };
static const char *const kinds[] = {"openjev", "lev", "nimble", "pplx-decider", "kev", "lfm2-d1", "decider"};
enum { Q_CHOICE, Q_SCORE, Q_NOUL };
static const char *const types[] = {"choice", "score", "noul"};
enum { MAX_OPTIONS = 255, LEV_RATINGS = 9, SHARE_FROM = 16 };

struct decider {
    bare_session *s;
    int kind;
    gfile f;
    arch a;                                         // only for its metadata
    const char *tpl; size_t tpl_len;                // the template "systemone"
    int32_t labels[MAX_OPTIONS]; char names[MAX_OPTIONS][4]; int n_labels;
    int32_t marker;                                 // kev: ends an option
    float *head; const float *head_b; int64_t n_head;
    // decider: decider_config.json
    float temperature, by_type[3], opt_a, opt_b, opt_min;
    int by_options, isolated, chat;
    int64_t max_state;
    // what the caches of the model hold: the tokens of the last prompt, and a copy of the recurrent state after some of them
    int32_t *live; int64_t n_live;
    int32_t *kept; int64_t n_kept;
    float *state, *conv; size_t state_sz, conv_sz;
    float *hidden, *row; int64_t hidden_cap;
};

typedef struct { const char *key; size_t key_len; const sjson *text; char number[4]; } choice;
typedef struct { const char *id; size_t id_len; int type, n; const sjson *ask; choice *o; } question;
typedef struct { int32_t *ids; int64_t n, *at; int n_at, q, turned, level; } prompt;     // at: positions whose hidden state is read

static void *need(void *p) { if (!p) bare_fail("out of memory", 0, 0); return p; }

// ---- setup

static int32_t one_token(const tokenizer *t, const char *text) {
    int32_t out[32];
    size_t len = strlen(text);
    if (len > sizeof out / sizeof *out) return -1;
    return tokenize(t, text, len, out) == 1 ? out[0] : -1;
}

static int32_t special_token(const tokenizer *t, const char *text) {
    int32_t out[64];
    size_t len = strlen(text);
    return len <= 64 && model_tokenize_special(t, text, len, out) == 1 ? out[0] : -1;
}

static void add_label(decider *d, const char *name) {
    int32_t id = d->n_labels < MAX_OPTIONS ? one_token(&d->s->t, name) : -1;
    if (id < 0) return;
    snprintf(d->names[d->n_labels], sizeof *d->names, "%s", name);
    d->labels[d->n_labels++] = id;
}

static float positive(const json *o, const char *key, float none) {
    double v = json_number(o, key, none);
    if (!(v > 0) || !isfinite(v)) bare_fail("decider_config.json: %s must be above 0", (int64_t)key, 0);
    return (float)v;
}

static int open_mapika(decider *d, const char *path) {
    char folder[1024];
    const char *slash = strrchr(path, '/');
    snprintf(folder, sizeof folder, "%.*s", slash ? (int)(slash - path) : 1, slash ? path : ".");
    json *c = json_file(folder, "decider_config.json");
    if (!c) return 0;
    d->temperature = positive(c, "temperature", 1);
    const json *by = json_get(c, "temperature_by_type"), *n = json_get(c, "temperature_by_options");
    for (int i = 0; i < 3; i++) d->by_type[i] = by ? positive(by, types[i], d->temperature) : d->temperature;
    if (n) {
        d->by_options = 1;
        d->opt_a = (float)json_number(n, "a", 0); d->opt_b = (float)json_number(n, "b", 0); d->opt_min = positive(n, "min", 0.05f);
    }
    const char *layout = json_text(c, "layout");
    d->chat = layout ? !strcmp(layout, "chat") : json_true(c, "chat_template", 0);
    if (layout && !d->chat && strcmp(layout, "plain")) bare_fail("decider_config.json: the prompt layout %s is not supported", (int64_t)layout, 0);
    if (d->chat && special_token(&d->s->t, "<|im_start|>") < 0) bare_fail("decider_config.json: the chat layout is only supported with <|im_start|> templates", 0, 0);
    d->isolated = json_true(c, "isolated_levels", 1);
    d->max_state = json_int(c, "max_state_tokens", 32768);
    return 1;
}

decider *decide_open(bare_session *s, const char *path) {
    decider *d = need(calloc(1, sizeof *d));
    d->s = s;
    gfile_open(&d->f, path);
    d->a.f = &d->f; d->a.name = d->f.arch; d->a.e = &s->e; d->a.m = s->m; d->a.t = &s->t;
    a_meta(&d->a);
    uint64_t len = 0;
    const char *type = a_str(&d->a, "decision.type", &len);
    if (type) {
        for (d->kind = 0; d->kind < D_MAPIKA; d->kind++) if (len == strlen(kinds[d->kind]) && !memcmp(type, kinds[d->kind], len)) break;
        if (d->kind == D_MAPIKA) {
            char sup[128] = "";
            for (int i = 0; i < D_MAPIKA; i++)
                snprintf(sup + strlen(sup), sizeof sup - strlen(sup), "%s%s", i ? ", " : "", kinds[i]);
            bare_die("decision models of type '%.*s' are not supported (supported: %s)", (int)len, type, sup);
        }
        d->tpl = a_str(&d->a, "tokenizer.chat_template.systemone", &len);
        d->tpl_len = len;
        if (!d->tpl) bare_fail("this decision model has no template named systemone", 0, 0);
    } else if (open_mapika(d, path)) d->kind = D_MAPIKA;
    else { gfile_close(&d->f); free(d->a.meta); free(d); return NULL; }

    char name[4] = {0};
    if (d->kind == D_OPENJEV) {
        for (int c = 0; c < 52; c++) { name[0] = (char)(c < 26 ? 'A' + c : 'a' + c - 26); add_label(d, name); }
        if (d->n_labels != 52) bare_fail("a label of this decision model is not a token", 0, 0);
    } else if (d->kind == D_KEV) {
        d->marker = special_token(&s->t, "<|box_end|>");
        const gtensor *w = find_tensor(&d->f, "cls.output.weight");
        if (d->marker < 0 || !w) bare_fail("this decision model has no head", 0, 0);
        d->n_head = (int64_t)w->dims[1];
        mat m = a_mat(&d->a, 0, "cls.output.weight", s->e.n_embd, d->n_head, 1);
        d->head_b = a_vec(&d->a, 0, "cls.output.bias", d->n_head, 0);
        d->head = need(malloc((size_t)(d->n_head * s->e.n_embd) * 4));
        for (int64_t r = 0; r < d->n_head; r++) bare_dequant_row(m.type, m.w + r * m.rb, m.cols, d->head + r * m.cols);
    } else if (d->kind != D_LFM2) {
        for (int i = 0; i < 26; i++) { name[0] = (char)('A' + i); add_label(d, name); }
        for (int i = 0; i < 676; i++) { name[0] = (char)('A' + i / 26); name[1] = (char)('A' + i % 26); add_label(d, name); }
        if (d->n_labels < 26) bare_fail("a label of this decision model is not a token", 0, 0);
    }

    model_screen_wait(&s->e);
    d->live = need(malloc((size_t)s->n_ctx * 4));
    d->kept = need(malloc((size_t)s->n_ctx * 4));
    d->row = need(malloc((size_t)s->e.n_embd * 4));
    if (s->m->n_rec) {
        d->state_sz = (size_t)s->m->n_rec * (size_t)s->m->gdn_vh * GDN_STATE;
        d->conv_sz = (size_t)s->m->n_rec * 3 * (size_t)s->m->gdn_ch * 4;
        d->state = bare_alloc(d->state_sz);
        d->conv = bare_alloc(d->conv_sz);
    }
    return d;
}

const char *decide_kind(const decider *d) { return kinds[d->kind]; }

// ---- the pass

// Evaluates ids[from .. to), and leaves the normalized hidden states of the positions at[] in d->hidden
static void evaluate(decider *d, const int32_t *ids, int64_t from, int64_t to, const int64_t *at, int n_at, int *done) {
    bare_session *s = d->s;
    int64_t batch = s->gpu ? GPU_BATCH : MAX_BATCH, w = s->e.n_embd;
    for (int64_t i = from, b; i < to; i += b) {
        b = to - i < batch ? to - i : batch;
        int64_t want = *done < n_at && at[*done] < i + b ? WANT_HIDDEN : WANT_NONE;
        if (!s->gpu) model_forward(&s->e, ids + i, b, i, want);
        else if (!model_forward_both(&s->e, ids + i, b, i, want)) bare_fail("the GPU reported an error; try --cpu", 0, 0);
        const float *x = s->gpu ? model_gpu_x() : s->e.x;
        for (; *done < n_at && at[*done] < i + b; ++*done) arch_hidden(&s->e, x + (at[*done] - i) * w, d->hidden + *done * w);
    }
}

static int64_t common(const int32_t *a, int64_t n, const int32_t *b, int64_t m) {
    int64_t i = 0;
    while (i < n && i < m && a[i] == b[i]) i++;
    return i;
}

// share: the tokens at the start that later prompts will have too. How many tokens were evaluated.
static int64_t run(decider *d, const prompt *p, int64_t share) {
    bare_session *s = d->s;
    model *m = s->m;
    if (s->cached_len) { d->n_live = d->n_kept = 0; s->cached_len = 0; }       // something else ran since
    if (p->n_at > d->hidden_cap) {
        d->hidden = need(realloc(d->hidden, (size_t)(p->n_at * s->e.n_embd) * 4));
        d->hidden_cap = p->n_at;
    }
    int64_t from = 0;
    int done = 0;
    if (m->n_rec) {
        if (d->n_kept && d->n_kept <= p->at[0] && common(d->kept, d->n_kept, p->ids, p->n) == d->n_kept) {
            from = m->next = d->n_kept;
            memcpy(m->state, d->state, d->state_sz);
            memcpy(m->conv, d->conv, d->conv_sz);
        } else d->n_kept = 0;
        if (share >= SHARE_FROM && share > from && share <= p->at[0]) {
            evaluate(d, p->ids, from, share, p->at, p->n_at, &done);
            memcpy(d->state, m->state, d->state_sz);
            memcpy(d->conv, m->conv, d->conv_sz);
            memcpy(d->kept, p->ids, (size_t)share * 4);
            d->n_kept = share;
            evaluate(d, p->ids, share, p->n, p->at, p->n_at, &done);
            return p->n - from;
        }
    } else if (!(m->ext && m->ext->recurrent) && d->n_live <= s->min_window) {
        from = common(d->live, d->n_live, p->ids, p->n);
        if (from > p->at[0]) from = p->at[0];
    }
    evaluate(d, p->ids, from, p->n, p->at, p->n_at, &done);
    memcpy(d->live, p->ids, (size_t)p->n * 4);
    d->n_live = p->n;
    return p->n - from;
}

static float logit(decider *d, int32_t id, const float *h) {
    const engine *e = &d->s->e;
    bare_dequant_row(e->out_type, e->output + id * bare_type_row_bytes(e->out_type, e->n_embd), e->n_embd, d->row);
    float v = k_dotf(d->row, h, (size_t)e->n_embd), cap = d->s->m->cap;
    return cap > 0 ? cap * tanhf(v / cap) : v;
}

// ---- requests

static int fail(char err[256], const question *q, const char *why) {
    if (q) snprintf(err, 256, "questions.%.*s: %s", q->id_len < 80 ? (int)q->id_len : 80, q->id, why);
    else snprintf(err, 256, "%s", why);
    return -1;
}

static int read_question(const decider *d, const sjson *v, question *q, char err[256]) {
    q->id = v->key; q->id_len = v->key_len;
    if (v->kind != SJ_OBJ) return fail(err, q, "must be an object");
    const char *type = sj_str(v, "type", NULL);
    q->type = !type || !strcmp(type, "choice") ? Q_CHOICE : !strcmp(type, "score") ? Q_SCORE : !strcmp(type, "noul") || !strcmp(type, "bool") ? Q_NOUL : -1;
    if (q->type < 0) return fail(err, q, "\"type\" must be one of: choice, score, noul");
    q->ask = sj_get(v, "instructions");
    if (!q->ask && !(d->kind == D_MAPIKA && q->type == Q_NOUL)) return fail(err, q, "\"instructions\" must be provided");
    const sjson *c = sj_get(v, "criteria");
    int64_t n = c ? (int64_t)c->len : 0;
    int most = d->n_labels ? d->n_labels : MAX_OPTIONS;
    if (q->type == Q_NOUL) {
        if (c && c->kind != SJ_OBJ) return fail(err, q, "\"criteria\" must be an object");
        q->n = 2;
        q->o = need(calloc(2, sizeof *q->o));
        int yes = d->kind == D_OPENJEV || d->kind == D_LFM2 ? 0 : 1;           // which one the model saw first
        q->o[yes] = (choice){.key = "true", .key_len = 4, .text = sj_get(c, "true")};
        q->o[!yes] = (choice){.key = "false", .key_len = 5, .text = sj_get(c, "false")};
        if (!q->ask && !q->o[0].text && !q->o[1].text) return fail(err, q, "without \"instructions\", \"criteria\" must describe true or false");
        return 0;
    }
    if (q->type == Q_SCORE && (!c || c->kind != SJ_ARR || n < 2 || n > 10)) return fail(err, q, "\"criteria\" must be an array of 2 to 10 levels");
    if (q->type == Q_CHOICE && (!c || c->kind != SJ_OBJ || n < 2)) return fail(err, q, "\"criteria\" must be an object with 2 or more options");
    if (n > most) return fail(err, q, "too many options for this model");
    q->n = (int)n;
    q->o = need(calloc((size_t)n, sizeof *q->o));
    int i = 0;
    for (const sjson *o = c->child; o; o = o->next, i++) {
        q->o[i].text = o->kind == SJ_NULL ? NULL : o;
        if (q->type == Q_CHOICE) { q->o[i].key = o->key; q->o[i].key_len = o->key_len; continue; }
        snprintf(q->o[i].number, sizeof q->o[i].number, "%d", i);
        q->o[i].key = q->o[i].number; q->o[i].key_len = strlen(q->o[i].number);
    }
    return 0;
}

// ---- prompts of the models that bring a template

static void put_raw(jbuf *b, const sjson *v) { if (v) jb_put(b, v->raw, v->raw_len); else jb_str(b, "null"); }

// kev was trained on text: objects and arrays as indented lines, names of special tokens broken up
static void kev_lines(jbuf *b, const sjson *v, int indent) {
    if (v->kind == SJ_STR) jb_put(b, v->s, v->len);
    else if (v->kind == SJ_TRUE || v->kind == SJ_FALSE) jb_str(b, v->kind == SJ_TRUE ? "True" : "False");
    else if (v->kind == SJ_NUM) jb_put(b, v->raw, v->raw_len);
    else if (v->kind == SJ_ARR || v->kind == SJ_OBJ) {
        for (const sjson *m = v->child; m; m = m->next) {
            if (m != v->child) jb_str(b, "\n");
            for (int i = 0; i < indent; i++) jb_str(b, "  ");
            if (v->kind == SJ_OBJ) {
                int nested = m->kind == SJ_OBJ || m->kind == SJ_ARR;
                jb_put(b, m->key, m->key_len);
                jb_str(b, nested ? ":\n" : ": ");
                kev_lines(b, m, nested ? indent + 1 : 0);
            } else {
                jbuf t; jb_init(&t, 256);
                kev_lines(&t, m, indent + 1);
                size_t skip = strspn(t.data, " \t\n\r");
                jb_str(b, "- ");
                jb_put(b, t.data + skip, t.len - skip);
                jb_free(&t);
            }
        }
    }
}

static void quote_unspecial(jbuf *b, const char *s, size_t n) {
    jbuf t; jb_init(&t, n + 64);
    size_t done = 0;
    for (size_t i = 0; i + 4 < n; i++) {
        if (s[i] != '<' || s[i + 1] != '|') continue;
        size_t j = i + 2;
        while (j < n && ((s[j] >= 'A' && s[j] <= 'Z') || (s[j] >= 'a' && s[j] <= 'z') || (s[j] >= '0' && s[j] <= '9') || s[j] == '_')) j++;
        if (j == i + 2 || j + 1 >= n || s[j] != '|' || s[j + 1] != '>') continue;
        jb_put(&t, s + done, i - done);
        jb_str(&t, "<\xC2\xA6"); jb_put(&t, s + i + 2, j - i - 2); jb_str(&t, "\xC2\xA6>");
        done = j + 2;
        i = j + 1;
    }
    jb_put(&t, s + done, n - done);
    jb_quoted(b, t.data, t.len);
    jb_free(&t);
}

static void put_text(const decider *d, jbuf *b, const sjson *v) {
    if (d->kind != D_KEV || !v) { put_raw(b, v); return; }
    jbuf t; jb_init(&t, 256);
    kev_lines(&t, v, 0);
    quote_unspecial(b, t.data, t.len);
    jb_free(&t);
}

typedef struct { int32_t id[8]; int n; char name[8]; } spelling;                // lfm2-d1: tokens that mean the same option

static int spell(const decider *d, spelling *l, int n_used, const char *code, const char *const *forms) {
    const tokenizer *t = &d->s->t;
    spelling *out = &l[n_used];
    *out = (spelling){0};
    for (; *forms; forms++) {
        int32_t id = one_token(t, *forms);
        if (id < 0) { if (code && !out->n) return 0; continue; }
        if (code && !out->n) for (int i = 0; i < n_used; i++) if (l[i].id[0] == id) return 0;
        int known = 0;
        for (int i = 0; i < out->n; i++) known |= out->id[i] == id;
        if (!known && out->n < 8) out->id[out->n++] = id;
    }
    return out->n;
}

static int lfm2_labels(const decider *d, const question *q, spelling *l) {
    if (q->type != Q_CHOICE) {
        for (int i = 0; i < q->n; i++) {
            const char *yes[] = {"yes", "Yes", "YES", NULL}, *no[] = {"no", "No", "NO", NULL}, *level[] = {q->o[i].key, NULL};
            if (!spell(d, l, i, NULL, q->type == Q_SCORE ? level : q->o[i].key[0] == 't' ? yes : no)) return 0;
            snprintf(l[i].name, sizeof l->name, "%s", q->o[i].key);
        }
        return 1;
    }
    int letters = 1;
    for (int i = 0; i < q->n; i++) letters &= q->o[i].key_len == 1 && (q->o[i].key[0] | 32) >= 'a' && (q->o[i].key[0] | 32) <= 'z';
    for (int i = 0; i < q->n; i++) {
        for (int k = -1;; k++) {                    // its own code, else the first of the pool that is a token and free
            char c[8], sc[10];
            if (k < 0) {
                if (letters) snprintf(c, sizeof c, "%c", q->o[i].key[0]);
                else if (q->n <= 26) snprintf(c, sizeof c, "%c", 'A' + i);
                else snprintf(c, sizeof c, "%02d", i);
            } else if (k < 26) snprintf(c, sizeof c, "%c", 'A' + k);
            else if (k < 126) snprintf(c, sizeof c, "%02d", k - 26);
            else if (k < 152) snprintf(c, sizeof c, "%c", 'a' + k - 126);
            else if (k < 352) snprintf(c, sizeof c, "#%d", k - 152);
            else if (k < 1028) snprintf(c, sizeof c, "%c%c", 'A' + (k - 352) / 26, 'A' + (k - 352) % 26);
            else return 0;
            snprintf(sc, sizeof sc, " %s", c);
            if (!spell(d, l, i, c, (const char *[]){c, sc, NULL})) continue;
            snprintf(l[i].name, sizeof l->name, "%s", c);
            break;
        }
    }
    return 1;
}

static void put_options(const decider *d, jbuf *b, const question *q, int turned, const spelling *l) {
    jb_str(b, "[");
    for (int i = 0; i < q->n; i++) {
        const choice *o = &q->o[turned ? q->n - 1 - i : i];
        jb_str(b, i ? ",{\"key\":" : "{\"key\":");
        if (d->kind == D_KEV) quote_unspecial(b, o->key, o->key_len); else jb_quoted(b, o->key, o->key_len);
        jb_str(b, ",\"description\":");
        put_text(d, b, o->text);
        const char *name = l ? l[i].name : d->kind != D_OPENJEV && d->n_labels ? d->names[i] : NULL;
        if (name) { jb_str(b, ",\"label\":"); jb_quoted(b, name, strlen(name)); }
        jb_str(b, "}");
    }
    jb_str(b, "]");
}

static void put_question(const decider *d, jbuf *b, const question *q, int turned, const spelling *l, int dummy) {
    jb_str(b, "\"id\":");
    jb_quoted(b, q->id, q->id_len);
    jb_printf(b, ",\"type\":\"%s\",\"instructions\":", types[q->type]);
    if (dummy) jb_str(b, "\"\\u0001\""); else put_text(d, b, q->ask);
    jb_str(b, ",\"options\":");
    put_options(d, b, q, turned, l);
}

// dummy: another question in place of this one, which shows where the part ends that all prompts about this state share
static int template_prompt(decider *d, const sjson *state, const question *qs, int nq, prompt *p, int dummy, char err[256]) {
    const question *q = &qs[p->q];
    spelling *l = NULL;
    if (d->kind == D_LFM2) {
        l = need(calloc(MAX_OPTIONS + 1, sizeof *l));
        if (!lfm2_labels(d, q, l)) { free(l); return fail(err, q, "not enough labels that are single tokens"); }
    }
    jbuf b; jb_init(&b, state ? state->raw_len + 1024 : 1024);
    jb_str(&b, "{");
    put_question(d, &b, q, p->turned, l, dummy);
    jb_str(&b, ",\"images\":[],\"state\":");
    put_text(d, &b, state);
    if (d->kind == D_NIMBLE) {
        jb_str(&b, ",\"questions\":[");
        for (int i = 0; i < nq; i++) { jb_str(&b, i ? ",{" : "{"); put_question(d, &b, &qs[i], 0, NULL, 0); jb_str(&b, "}"); }
        jb_str(&b, "]");
    }
    jb_str(&b, "}");
    free(l);
    size_t len;
    char *text = jinja_render(d->tpl, d->tpl_len, b.data, b.len, d->kind == D_LEV, &len, err);
    jb_free(&b);
    if (!text) return -1;
    p->ids = need(malloc((len + 16) * 4));
    p->n = model_tokenize_special(&d->s->t, text, len, p->ids);
    free(text);
    if (d->kind == D_KEV) {
        p->at = need(malloc((size_t)(q->n + 1) * sizeof *p->at));
        for (int64_t i = 0; i < p->n; i++) if (p->ids[i] == d->marker) { if (p->n_at < q->n) p->at[p->n_at] = i; p->n_at++; }
        if (p->n_at != q->n) return fail(err, q, "the text of the question breaks the prompt of this model");
    } else p->at = need(malloc(sizeof *p->at));
    p->at[p->n_at++] = p->n - 1;
    return 0;
}

// ---- prompts of Mapika decider: "Context:\n...\n\nQuestion: ...\nOptions:\n(A) ...\nAnswer: (", as decider-ai builds them

static void put_value(jbuf *b, const sjson *v) {
    size_t len;
    char *text = jinja_json_text(v->raw, v->raw_len, 0, &len);
    jb_put(b, text, len);
    free(text);
}

static int empty(const sjson *v) { return !v || (v->kind == SJ_STR && !v->len); }

static int64_t mapika_prompt(decider *d, const sjson *state, const question *q, prompt *p) {
    const tokenizer *t = &d->s->t;
    size_t len;
    char *text = jinja_json_text(state->raw, state->raw_len, 1, &len);
    jbuf ctx, b;
    jb_init(&ctx, len + 64);
    jb_str(&ctx, "Context:\n");
    jb_put(&ctx, text, len);
    free(text);
    jb_init(&b, 1024);
    jb_str(&b, "\n\nQuestion: ");
    if (empty(q->ask)) jb_str(&b, "Which answer fits the context?"); else put_value(&b, q->ask);
    int by_level = p->level >= 0;                   // one yes/no prompt per level, which does not see the others
    if (by_level) {
        jb_str(&b, "\nProposed answer: ");
        jbuf l; jb_init(&l, 256);
        put_value(&l, q->o[p->level].text);
        const char *s = l.data, *c = s + strspn(s, " \t\n\r\f\v");             // without "2: " in front
        const char *digits = c + (*c == '-');
        size_t n = strspn(digits, "0123456789");
        c = digits + n;
        c += strspn(c, " \t\n\r\f\v");
        if (n && *c == ':') s = c + 1 + strspn(c + 1, " \t\n\r\f\v");
        jb_put(&b, s, l.len - (size_t)(s - l.data));
        jb_free(&l);
        jb_str(&b, "\nDoes the proposed answer fit?");
    }
    jb_str(&b, "\nOptions:");
    int n_opt = by_level ? 2 : q->n, wide = n_opt > 10;
    size_t bytes = b.len;
    for (int i = 0; i < q->n; i++) bytes += q->o[i].key_len + (q->o[i].text ? q->o[i].text->raw_len * 2 : 0) + 64;
    p->ids = need(malloc((ctx.len + bytes + 256) * 4));
    int64_t n = 0;
    #define PUT(buf) do { n += model_tokenize_special(t, (buf)->data, (buf)->len, p->ids + n); (buf)->len = 0; (buf)->data[0] = 0; } while (0)
    if (d->chat) n += model_tokenize_special(t, "<|im_start|>user\n", 17, p->ids);
    int64_t head = n;
    PUT(&ctx);
    if (n - head > d->max_state) n = head + d->max_state;
    int64_t share = n;
    for (int i = 0; i < n_opt; i++) {
        if (wide) { if (b.len) PUT(&b); jb_str(&b, "\n("); PUT(&b); p->ids[n++] = d->labels[i]; jb_str(&b, ") "); }
        else jb_printf(&b, "\n(%c) ", 'A' + i);
        if (by_level) { jb_str(&b, i ? "yes" : "no"); continue; }
        const choice *o = &q->o[i];
        if (q->type == Q_NOUL) jb_str(&b, i ? "yes" : "no"); else jb_put(&b, o->key, o->key_len);
        if (!empty(o->text) || q->type == Q_SCORE) { jb_str(&b, ": "); if (o->text) put_value(&b, o->text); else jb_str(&b, "null"); }
        if (wide) PUT(&b);
    }
    if (d->chat) {
        if (b.len) PUT(&b);
        jb_str(&b, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        PUT(&b);
        jb_str(&b, "Answer: (");
    } else jb_str(&b, "\nAnswer: (");
    PUT(&b);
    #undef PUT
    jb_free(&ctx); jb_free(&b);
    p->n = n;
    p->at = need(malloc(sizeof *p->at));
    p->at[0] = n - 1; p->n_at = 1;
    return share;
}

// ---- answers

static float temperature(const decider *d, const question *q) {
    if (d->kind == D_MAPIKA) {
        if (!d->by_options) return d->by_type[q->type];
        float t = d->opt_a + d->opt_b * logf((float)q->n);
        return t > d->opt_min ? t : d->opt_min;
    }
    const char *size = d->kind == D_LEV ? (q->n <= 8 ? "small" : q->n <= 26 ? "mid" : "large")
                                        : (q->n <= 2 ? "2" : q->n <= 5 ? "3_5" : q->n <= 10 ? "6_10" : "11");
    char key[64];
    snprintf(key, sizeof key, "decision.temperature.%s", types[q->type]);
    float t = a_float(&d->a, key, 1);
    snprintf(key, sizeof key, "decision.temperature.%s.%s", types[q->type], size);
    t = a_float(&d->a, key, t);
    return t > 0 ? t : 1;
}

static void softmax(double *v, int n, double t) {
    double top = v[0], sum = 0;
    for (int i = 1; i < n; i++) if (v[i] > top) top = v[i];
    for (int i = 0; i < n; i++) sum += v[i] = exp((v[i] - top) / t);
    for (int i = 0; i < n; i++) v[i] /= sum;
}

// The scores of a prompt as probabilities, in the order of the prompt
static int read_answer(decider *d, const question *q, const prompt *p, double *v) {
    int64_t w = d->s->e.n_embd;
    int n = q->n;
    if (d->kind == D_KEV) {
        int64_t half = d->n_head / 2;
        const float *last = d->hidden + (p->n_at - 1) * w;
        float point[half];
        for (int64_t r = 0; r < half; r++) point[r] = k_dotf(d->head + r * w, last, (size_t)w) + (d->head_b ? d->head_b[r] : 0);
        for (int i = 0; i < n; i++) {
            double dot = 0;
            for (int64_t r = 0; r < half; r++)
                dot += (double)point[r] * (k_dotf(d->head + (half + r) * w, d->hidden + i * w, (size_t)w) + (d->head_b ? d->head_b[half + r] : 0));
            v[i] = dot / sqrt((double)half);
        }
    } else if (d->kind == D_LFM2) {
        spelling *l = need(calloc(MAX_OPTIONS + 1, sizeof *l));
        lfm2_labels(d, q, l);
        for (int i = 0; i < n; i++) {
            v[i] = -INFINITY;
            for (int k = 0; k < l[i].n; k++) { double x = logit(d, l[i].id[k], d->hidden); if (x > v[i]) v[i] = x; }
        }
        free(l);
    } else {
        if (d->kind == D_LEV && q->type == Q_NOUL) n = LEV_RATINGS;
        if (p->level >= 0) n = 2;
        for (int i = 0; i < n; i++) v[i] = logit(d, d->labels[i], d->hidden);
    }
    if (q->type == Q_SCORE && d->kind != D_MAPIKA) for (int i = 0; i < n; i++) {
        char key[64];
        snprintf(key, sizeof key, "decision.score_bias.%d.%d", n, i);
        v[i] += a_float(&d->a, key, 0);
    }
    for (int i = 0; i < n; i++) if (isnan(v[i])) return 0;
    softmax(v, n, temperature(d, q));
    return n;
}

static void put_answer(const decider *d, jbuf *out, const question *q, const double *v) {
    jb_quoted(out, q->id, q->id_len);
    jb_printf(out, ":{\"type\":\"%s\"", types[q->type]);
    int n = q->n, best = 0;
    if (q->type == Q_NOUL) {
        double yes = 0;
        if (d->kind == D_LEV) for (int i = 0; i < LEV_RATINGS; i++) yes += v[i] * i / (LEV_RATINGS - 1);
        else yes = v[q->o[0].key[0] == 't' ? 0 : 1];
        jb_printf(out, ",\"noul\":%.6g}", yes);
        return;
    }
    double mean = 0, away = 0, even = 0;
    for (int i = 0; i < n; i++) { if (v[i] > v[best]) best = i; mean += i * v[i]; }
    for (int i = 0; i < n; i++) { away += v[i] * abs(i - best); even += fabs(i - (n - 1) / 2.0) / n; }
    double sure = q->type == Q_CHOICE ? (v[best] - 1.0 / n) / (1 - 1.0 / n) : 1 - away / even;     // as TypeSafe defines them
    if (q->type == Q_CHOICE) { jb_str(out, ",\"choice\":"); jb_quoted(out, q->o[best].key, q->o[best].key_len); }
    else {
        jb_printf(out, ",\"score\":%.6g,\"legend\":{", mean);
        for (int i = 0; i < n; i++) { jb_printf(out, "%s\"%d\":", i ? "," : "", i); put_raw(out, q->o[i].text); }
        jb_str(out, "}");
    }
    jb_str(out, ",\"probabilities\":{");
    for (int i = 0; i < n; i++) { if (i) jb_str(out, ","); jb_quoted(out, q->o[i].key, q->o[i].key_len); jb_printf(out, ":%.6g", v[i]); }
    jb_printf(out, "},\"confidence\":%.6g}", sure > 0 ? sure : 0);
}

int decide_answer(decider *d, const sjson *body, jbuf *out, decide_stats *st, char err[256]) {
    double t0 = cli_now();
    const sjson *state = sj_get(body, "state"), *questions = sj_get(body, "questions");
    *st = (decide_stats){0};
    if (!state && d->kind != D_LFM2) return fail(err, NULL, "\"state\" must be provided");
    if (!questions || questions->kind != SJ_OBJ || !questions->len) return fail(err, NULL, "\"questions\" must be a non-empty object");
    static const char *const files[] = {"files", "images", "audio", "videos"};
    for (int i = 0; i < 4; i++) { const sjson *f = sj_get(body, files[i]); if (f && f->len) return fail(err, NULL, "only text is supported, no images or audio"); }

    int nq = (int)questions->len, np = 0, cap = 0, rc = -1, i = 0;
    question *q = need(calloc((size_t)nq, sizeof *q));
    prompt *p = NULL;
    double *all = NULL;
    for (const sjson *v = questions->child; v; v = v->next, i++) {
        if (read_question(d, v, &q[i], err)) goto done;
        cap += q[i].n + 2;
    }
    p = need(calloc((size_t)cap + 1, sizeof *p));

    // every prompt, then what they share
    int64_t share = INT64_MAX;
    for (i = 0; i < nq; i++) {
        int rows = d->kind == D_LEV && q[i].type == Q_CHOICE ? 2 : d->kind == D_MAPIKA && d->isolated && q[i].type == Q_SCORE ? q[i].n : 1;
        for (int r = 0; r < rows; r++) {
            prompt *w = &p[np++];
            w->q = i; w->turned = d->kind == D_LEV && r; w->level = rows > 1 && !(d->kind == D_LEV) ? r : -1;
            if (d->kind == D_MAPIKA) { int64_t s = mapika_prompt(d, state, &q[i], w); if (s < share) share = s; }
            else if (template_prompt(d, state, q, nq, w, 0, err)) goto done;
            if (w->n >= d->s->n_ctx) {
                snprintf(err, 256, "a question needs %lld tokens, the context has %lld: use --context", w->n, d->s->n_ctx);
                goto done;
            }
            st->tokens += w->n;
        }
    }
    if (d->kind != D_MAPIKA) {
        prompt *w = &p[np];                                 // freed below, never run
        w->q = 0;
        if (template_prompt(d, state, q, nq, w, 1, err)) goto done;
        share = common(p[0].ids, p[0].n, w->ids, w->n);
    }
    for (i = 1; i < np; i++) { int64_t c = common(p[0].ids, p[0].n, p[i].ids, p[i].n); if (c < share) share = c; }

    all = need(calloc((size_t)nq * (MAX_OPTIONS + 1), sizeof *all));
    bare_log(2, "decide: %d question%s, %d prompt%s, shared prefix %lld tok",
             nq, nq == 1 ? "" : "s", np, np == 1 ? "" : "s", share);
    for (i = 0; i < np; i++) {
        double v[MAX_OPTIONS + 1], *to = all + p[i].q * (MAX_OPTIONS + 1);
        int64_t ev = run(d, &p[i], share);
        st->evaluated += ev;
        bare_log(3, "prompt %d/%d (q=%d, turned=%d, level=%d): %lld tok, evaluated %lld",
                 i + 1, np, p[i].q, p[i].turned, p[i].level, p[i].n, ev);
        int n = read_answer(d, &q[p[i].q], &p[i], v);
        if (!n) { fail(err, &q[p[i].q], "the model could not evaluate this"); goto done; }
        if (p[i].level >= 0) to[p[i].level] = v[1];
        else for (int k = 0; k < n; k++) to[p[i].turned ? n - 1 - k : k] += v[k];
    }
    for (i = 0; i < nq; i++) {
        double *v = all + i * (MAX_OPTIONS + 1), sum = 0;
        int n = d->kind == D_LEV && q[i].type == Q_NOUL ? LEV_RATINGS : q[i].n;
        for (int k = 0; k < n; k++) sum += v[k];
        for (int k = 0; k < n; k++) v[k] = sum > 0 ? v[k] / sum : 1.0 / n;
    }
    st->questions = nq;
    st->seconds = cli_now() - t0;
    jb_str(out, "{\"model\":");
    jb_quoted(out, d->s->model_name, strlen(d->s->model_name));
    jb_str(out, ",\"answers\":{");
    for (i = 0; i < nq; i++) { if (i) jb_str(out, ","); put_answer(d, out, &q[i], all + i * (MAX_OPTIONS + 1)); }
    jb_printf(out, "},\"usage\":{\"input_tokens\":%lld,\"output_tokens\":0},\"timings\":{\"evaluated_tokens\":%lld,\"ms\":%.1f}}",
              st->tokens, st->evaluated, st->seconds * 1e3);
    rc = 0;
done:
    for (i = 0; p && i <= np; i++) { free(p[i].ids); free(p[i].at); }
    for (i = 0; i < nq; i++) free(q[i].o);
    free(p); free(q); free(all);
    return rc;
}

// ---- bare decide

char *cli_read_all(const char *path, size_t *len) {
    FILE *f = strcmp(path, "-") ? fopen(path, "rb") : stdin;
    if (!f) bare_die("cannot open %s: %s", path, strerror(errno));
    jbuf b; jb_init(&b, 4096);
    char piece[4096];
    for (size_t n; (n = fread(piece, 1, sizeof piece, f)) > 0;) jb_put(&b, piece, n);
    if (f != stdin) fclose(f);
    *len = b.len;
    return b.data;
}

int cmd_decide(int n_args, char **arg) {
    const command *self = cli_command("decide");
    size_t len = strlen(arg[1]);
    int is_file = !strcmp(arg[1], "-") || (len > 5 && !strcmp(arg[1] + len - 5, ".json"));
    (void)n_args;
    if (is_file == (opt.ask != NULL)) cli_wrong(self, is_file ? "a JSON request brings its own questions, without --ask" : "decide needs --ask \"QUESTION\", or a JSON request");
    jbuf b; jb_init(&b, 1024);
    if (is_file) {
        size_t n;
        char *text = cli_read_all(arg[1], &n);
        jb_put(&b, text, n);
        free(text);
    } else {
        const char *type = opt.scale ? "score" : opt.n_choices ? "choice" : "noul";
        jb_str(&b, "{\"state\":");
        jb_quoted(&b, arg[1], len);
        jb_printf(&b, ",\"questions\":{\"answer\":{\"type\":\"%s\",\"instructions\":", type);
        jb_quoted(&b, opt.ask, strlen(opt.ask));
        if (opt.n_choices) jb_str(&b, opt.scale ? ",\"criteria\":[" : ",\"criteria\":{");
        for (int i = 0; i < opt.n_choices; i++) {
            const char *o = opt.choices[i], *is = opt.scale ? NULL : strstr(o, ": ");
            if (i) jb_str(&b, ",");
            jb_quoted(&b, o, is ? (size_t)(is - o) : strlen(o));
            if (!opt.scale) { jb_str(&b, ":"); if (is) jb_quoted(&b, is + 2, strlen(is + 2)); else jb_str(&b, "null"); }
        }
        if (opt.n_choices) jb_str(&b, opt.scale ? "]" : "}");
        jb_str(&b, "}}}");
    }
    sjson *body = sj_parse(b.data, b.len);
    if (!body || body->kind != SJ_OBJ) bare_fail("the request is not a JSON object", 0, 0);
    static bare_session s;
    bare_session_init(&s, self, arg[0]);
    cli_load_stop();
    decider *d = decide_open(&s, arg[0]);
    if (!d) bare_fail("%s is not a decision model: it has neither decision metadata nor a decider_config.json beside it", (int64_t)arg[0], 0);
    bare_log(1, "decider: %s (%s)", decide_kind(d), bare_session_backend_name(&s));
    jbuf out; jb_init(&out, 1024);
    decide_stats st;
    char err[256];
    if (decide_answer(d, body, &out, &st, err)) bare_fail("%s", (int64_t)err, 0);
    puts(out.data);
    fprintf(stderr, "%s[%s, %s | %lld question%s | %lld tokens, %lld evaluated | %.0f ms]%s\n",
            bare_ansi_dim(stderr), decide_kind(d), bare_session_backend_name(&s),
            st.questions, st.questions == 1 ? "" : "s", st.tokens, st.evaluated, st.seconds * 1e3,
            bare_ansi_reset(stderr));
    return 0;
}
