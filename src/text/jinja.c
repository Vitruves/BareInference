// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Pure-C Jinja2 chat-template engine (zero external dependencies).
// Executes real GGUF `tokenizer.chat_template` templates (Qwen3, Qwen3.5, Gemma 4, Llama 3,
// Mistral, Phi-3, DeepSeek, ChatML, ...) with full support for macros, namespace, set-blocks,
// slicing, tuple unpacking, dictsort, pipe filters, string/dict methods, and whitespace trimming.
#include "model.h"
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---- Arena allocator (freed in one pass after render)

typedef struct jchunk { struct jchunk *next; size_t used, cap; char data[]; } jchunk;
typedef struct { jchunk *head; } jpool;

static void *jp_alloc(jpool *p, size_t n) {
    n = (n + 7) & ~(size_t)7;
    if (!p->head || p->head->used + n > p->head->cap) {
        size_t cap = n > 16384 ? n + 4096 : 16384;
        jchunk *c = malloc(sizeof(jchunk) + cap);
        if (!c) bare_fail("out of memory", 0, 0);
        c->next = p->head; c->used = 0; c->cap = cap;
        p->head = c;
    }
    void *r = p->head->data + p->head->used;
    p->head->used += n;
    memset(r, 0, n);
    return r;
}

static char *jp_strndup(jpool *p, const char *s, size_t n) {
    char *r = jp_alloc(p, n + 1);
    if (n) memcpy(r, s, n);
    r[n] = 0;
    return r;
}

static void jp_free(jpool *p) {
    for (jchunk *c = p->head; c; ) { jchunk *nx = c->next; free(c); c = nx; }
    p->head = NULL;
}

// ---- Dynamic string buffer

typedef struct { char *s; size_t len, cap; } jbuf;

static void jb_grow(jbuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 256;
    while (nc < b->len + extra + 1) nc *= 2;
    b->s = realloc(b->s, nc);
    if (!b->s) bare_fail("out of memory", 0, 0);
    b->cap = nc;
}

static void jb_put(jbuf *b, const char *s, size_t n) {
    if (!n) return;
    jb_grow(b, n);
    memcpy(b->s + b->len, s, n);
    b->len += n;
    b->s[b->len] = 0;
}

static void jb_ch(jbuf *b, char c) { jb_put(b, &c, 1); }

// ---- Dynamic values

typedef enum {
    JV_UNDEF = 0, JV_NONE, JV_BOOL, JV_INT, JV_FLOAT, JV_STR, JV_LIST, JV_DICT, JV_NS, JV_MACRO
} jvkind;

typedef struct jval jval;
typedef struct jnode jnode;
typedef struct jkv { const char *k; jval *v; } jkv;

typedef struct { jval **items; size_t len, cap; } jlist;
typedef struct { jkv *items; size_t len, cap; } jdict;
typedef struct {
    const char *name;
    const char **params;
    const char **def_expr;
    size_t nparams;
    jnode *body;
} jmacro;

struct jval {
    jvkind kind;
    union {
        int b;
        int64_t i;
        double f;
        struct { const char *s; size_t len; } str;
        jlist list;
        jdict dict;
        jmacro macro;
    };
};

static jval *jv_new(jpool *p, jvkind k) { jval *v = jp_alloc(p, sizeof *v); v->kind = k; return v; }
static jval *jv_undef(jpool *p) { return jv_new(p, JV_UNDEF); }
static jval *jv_none(jpool *p)  { return jv_new(p, JV_NONE); }
static jval *jv_bool(jpool *p, int b) { jval *v = jv_new(p, JV_BOOL); v->b = b ? 1 : 0; return v; }
static jval *jv_int(jpool *p, int64_t i) { jval *v = jv_new(p, JV_INT); v->i = i; return v; }
static jval *jv_float(jpool *p, double f) { jval *v = jv_new(p, JV_FLOAT); v->f = f; return v; }
static jval *jv_str(jpool *p, const char *s, size_t n) {
    jval *v = jv_new(p, JV_STR);
    v->str.s = jp_strndup(p, s ? s : "", n);
    v->str.len = n;
    return v;
}
static jval *jv_cstr(jpool *p, const char *s) { return jv_str(p, s ? s : "", s ? strlen(s) : 0); }

static void jl_push(jpool *p, jval *lst, jval *item) {
    if (lst->list.len == lst->list.cap) {
        size_t nc = lst->list.cap ? lst->list.cap * 2 : 8;
        jval **ni = jp_alloc(p, nc * sizeof *ni);
        if (lst->list.len) memcpy(ni, lst->list.items, lst->list.len * sizeof *ni);
        lst->list.items = ni; lst->list.cap = nc;
    }
    lst->list.items[lst->list.len++] = item;
}

static jval *jd_get(const jval *d, const char *k) {
    if (!d || (d->kind != JV_DICT && d->kind != JV_NS)) return NULL;
    for (size_t i = 0; i < d->dict.len; i++)
        if (!strcmp(d->dict.items[i].k, k)) return d->dict.items[i].v;
    return NULL;
}

static void jd_set(jpool *p, jval *d, const char *k, jval *v) {
    for (size_t i = 0; i < d->dict.len; i++) {
        if (!strcmp(d->dict.items[i].k, k)) { d->dict.items[i].v = v; return; }
    }
    if (d->dict.len == d->dict.cap) {
        size_t nc = d->dict.cap ? d->dict.cap * 2 : 8;
        jkv *ni = jp_alloc(p, nc * sizeof *ni);
        if (d->dict.len) memcpy(ni, d->dict.items, d->dict.len * sizeof *ni);
        d->dict.items = ni; d->dict.cap = nc;
    }
    d->dict.items[d->dict.len++] = (jkv){jp_strndup(p, k, strlen(k)), v};
}

static int jv_truthy(const jval *v) {
    if (!v) return 0;
    switch (v->kind) {
    case JV_UNDEF: case JV_NONE: return 0;
    case JV_BOOL:  return v->b != 0;
    case JV_INT:   return v->i != 0;
    case JV_FLOAT: return v->f != 0.0;
    case JV_STR:   return v->str.len > 0;
    case JV_LIST:  return v->list.len > 0;
    case JV_DICT: case JV_NS: return v->dict.len > 0;
    case JV_MACRO: return 1;
    }
    return 0;
}

static int jv_is_num(const jval *v) { return v && (v->kind == JV_INT || v->kind == JV_FLOAT || v->kind == JV_BOOL); }
static double jv_as_num(const jval *v) {
    if (v->kind == JV_FLOAT) return v->f;
    if (v->kind == JV_INT) return (double)v->i;
    if (v->kind == JV_BOOL) return v->b ? 1.0 : 0.0;
    return 0.0;
}

static void jv_to_buf(const jval *v, jbuf *b);

// As Python writes a float: the shortest digits that read back the same, with a point.
static void jb_float(jbuf *b, double f) {
    char tmp[64];
    int n = 0;
    for (int digits = 15; digits <= 17; digits++) {
        n = snprintf(tmp, sizeof tmp, "%.*g", digits, f);
        if (strtod(tmp, NULL) == f) break;
    }
    if (isfinite(f) && !strpbrk(tmp, ".e")) n += snprintf(tmp + n, sizeof tmp - (size_t)n, ".0");
    jb_put(b, tmp, (size_t)n);
}

static void jv_dump(const jval *v, jbuf *b, const char *comma, const char *colon);
static void jv_to_json(const jval *v, jbuf *b) { jv_dump(v, b, ", ", ": "); }
static void jv_dump(const jval *v, jbuf *b, const char *comma, const char *colon) {
    if (!v || v->kind == JV_NONE || v->kind == JV_UNDEF) { jb_put(b, "null", 4); return; }
    if (v->kind == JV_BOOL) { jb_put(b, v->b ? "true" : "false", v->b ? 4 : 5); return; }
    if (v->kind == JV_INT) { char tmp[32]; int n = snprintf(tmp, sizeof tmp, "%lld", (long long)v->i); jb_put(b, tmp, (size_t)n); return; }
    if (v->kind == JV_FLOAT) { jb_float(b, v->f); return; }
    if (v->kind == JV_STR) {
        jb_ch(b, '"');
        for (size_t i = 0; i < v->str.len; i++) {
            unsigned char c = (unsigned char)v->str.s[i];
            if (c == '"') jb_put(b, "\\\"", 2);
            else if (c == '\\') jb_put(b, "\\\\", 2);
            else if (c == '\n') jb_put(b, "\\n", 2);
            else if (c == '\r') jb_put(b, "\\r", 2);
            else if (c == '\t') jb_put(b, "\\t", 2);
            else if (c == '\b') jb_put(b, "\\b", 2);
            else if (c == '\f') jb_put(b, "\\f", 2);
            else if (c < 32) { char u[8]; int n = snprintf(u, sizeof u, "\\u%04x", c); jb_put(b, u, (size_t)n); }
            else jb_ch(b, (char)c);
        }
        jb_ch(b, '"');
        return;
    }
    if (v->kind == JV_LIST) {
        jb_ch(b, '[');
        for (size_t i = 0; i < v->list.len; i++) {
            if (i) jb_put(b, comma, strlen(comma));
            jv_dump(v->list.items[i], b, comma, colon);
        }
        jb_ch(b, ']');
        return;
    }
    if (v->kind == JV_DICT || v->kind == JV_NS) {
        jb_ch(b, '{');
        for (size_t i = 0; i < v->dict.len; i++) {
            if (i) jb_put(b, comma, strlen(comma));
            jval ks = {.kind = JV_STR, .str = {v->dict.items[i].k, strlen(v->dict.items[i].k)}};
            jv_dump(&ks, b, comma, colon);
            jb_put(b, colon, strlen(colon));
            jv_dump(v->dict.items[i].v, b, comma, colon);
        }
        jb_ch(b, '}');
    }
}

static void jv_to_buf(const jval *v, jbuf *b) {
    if (!v || v->kind == JV_UNDEF) return;
    if (v->kind == JV_NONE) { jb_put(b, "None", 4); return; }
    if (v->kind == JV_BOOL) { jb_put(b, v->b ? "True" : "False", v->b ? 4 : 5); return; }
    if (v->kind == JV_INT) { char tmp[32]; int n = snprintf(tmp, sizeof tmp, "%lld", (long long)v->i); jb_put(b, tmp, (size_t)n); return; }
    if (v->kind == JV_FLOAT) { jb_float(b, v->f); return; }
    if (v->kind == JV_STR) { jb_put(b, v->str.s, v->str.len); return; }
    jv_to_json(v, b);
}

static jval *jv_stringify(jpool *p, const jval *v) {
    if (v && v->kind == JV_STR) return (jval *)v;
    jbuf b = {0};
    jv_to_buf(v, &b);
    jval *r = jv_str(p, b.s ? b.s : "", b.len);
    free(b.s);
    return r;
}

static int jv_eq(const jval *a, const jval *b) {
    if (!a || !b) return 0;
    if (a->kind == JV_UNDEF || b->kind == JV_UNDEF) return 0;
    if (a->kind == JV_NONE && b->kind == JV_NONE) return 1;
    if (a->kind == JV_STR && b->kind == JV_STR)
        return a->str.len == b->str.len && (!a->str.len || !memcmp(a->str.s, b->str.s, a->str.len));
    if (jv_is_num(a) && jv_is_num(b)) return jv_as_num(a) == jv_as_num(b);
    if (a->kind == JV_LIST && b->kind == JV_LIST) {
        if (a->list.len != b->list.len) return 0;
        for (size_t i = 0; i < a->list.len; i++) if (!jv_eq(a->list.items[i], b->list.items[i])) return 0;
        return 1;
    }
    return a == b;
}

static int jv_cmp(const jval *a, const jval *b) {
    if (jv_is_num(a) && jv_is_num(b)) {
        double da = jv_as_num(a), db = jv_as_num(b);
        return (da > db) - (da < db);
    }
    if (a && b && a->kind == JV_STR && b->kind == JV_STR) {
        size_t m = a->str.len < b->str.len ? a->str.len : b->str.len;
        int c = m ? memcmp(a->str.s, b->str.s, m) : 0;
        if (c) return c;
        return (a->str.len > b->str.len) - (a->str.len < b->str.len);
    }
    return 0;
}

static int jv_in(const jval *needle, const jval *hay) {
    if (!needle || !hay) return 0;
    if (hay->kind == JV_STR && needle->kind == JV_STR) {
        if (!needle->str.len) return 1;
        return memmem(hay->str.s, hay->str.len, needle->str.s, needle->str.len) != NULL;
    }
    if (hay->kind == JV_LIST) {
        for (size_t i = 0; i < hay->list.len; i++) if (jv_eq(needle, hay->list.items[i])) return 1;
        return 0;
    }
    if ((hay->kind == JV_DICT || hay->kind == JV_NS) && needle->kind == JV_STR)
        return jd_get(hay, needle->str.s) != NULL;
    return 0;
}

// ---- Template AST

typedef enum { JN_TEXT, JN_EXPR, JN_IF, JN_FOR, JN_SET, JN_SET_BLOCK, JN_MACRO, JN_BREAK, JN_CONTINUE } jnkind;
typedef struct jbranch { const char *cond; jnode *body; struct jbranch *next; } jbranch;

struct jnode {
    jnkind kind;
    jnode *next;
    union {
        struct { const char *s; size_t len; } text;
        struct { const char *expr; } expr;
        struct { jbranch *branches; } iff;
        struct { const char *v1, *v2, *iter, *only; jnode *body, *els; } fr;      // only: the condition of "for x in y if ..."
        struct { const char *var, *attr, *expr; } set;
        struct { const char *var; jnode *body; } setb;
        jmacro macro;
    };
};

// ---- Template tokenizer (handles {{ }}, {% %}, {# #}, and - whitespace trimming)

typedef enum { TT_TEXT, TT_EXPR, TT_STMT } ttkind;
typedef struct { ttkind kind; char *s; size_t len; } ttok;

static void trim_right(ttok *t) {
    while (t->len > 0 && (t->s[t->len - 1] == ' ' || t->s[t->len - 1] == '\t' || t->s[t->len - 1] == '\r' || t->s[t->len - 1] == '\n'))
        t->len--;
    t->s[t->len] = 0;
}

static ttok *lex_template(jpool *p, const char *src, size_t len, size_t *out_n) {
    size_t cap = 64, n = 0;
    ttok *toks = jp_alloc(p, cap * sizeof *toks);
    int trim_next = 0, new_line = 1;                            // the text that follows: loses its white space; starts a line
    size_t i = 0;
    while (i < len) {
        size_t pos = i;
        while (pos + 1 < len && !(src[pos] == '{' && (src[pos + 1] == '{' || src[pos + 1] == '%' || src[pos + 1] == '#')))
            pos++;
        int last = pos + 1 >= len;                              // no tag any more: text to the end, less one newline, as Jinja does
        if (last) pos = src[len - 1] == '\n' ? len - 1 : len;
        if (pos > i) {
            const char *ts = src + i; size_t tl = pos - i;
            if (trim_next) {
                while (tl > 0 && (*ts == ' ' || *ts == '\t' || *ts == '\r' || *ts == '\n')) { ts++; tl--; }
                trim_next = 0;
            }
            // lstrip_blocks: a statement or comment alone on its line takes the white space before it along
            if (!last && src[pos + 1] != '{' && !(pos + 2 < len && src[pos + 2] == '+')) {
                size_t k = tl;
                while (k > 0 && isspace((unsigned char)ts[k - 1]) && ts[k - 1] != '\n') k--;
                if (k > 0 ? ts[k - 1] == '\n' : new_line) tl = k;
            }
            if (tl > 0) {
                if (n == cap) { ttok *nt = jp_alloc(p, cap * 2 * sizeof *nt); memcpy(nt, toks, n * sizeof *nt); toks = nt; cap *= 2; }
                toks[n++] = (ttok){TT_TEXT, jp_strndup(p, ts, tl), tl};
            }
        }
        if (last) break;
        char open = src[pos + 1];
        char close = (open == '{') ? '}' : open;
        int trim_l = (pos + 2 < len && (src[pos + 2] == '-' || src[pos + 2] == '+')) ? src[pos + 2] : 0;
        if (trim_l == '-' && n > 0 && toks[n - 1].kind == TT_TEXT) trim_right(&toks[n - 1]);
        size_t body_s = pos + 2 + (trim_l ? 1 : 0);
        size_t j = body_s;
        int in_q = 0;
        while (j + 1 < len) {
            if (open != '#') {
                if (in_q) {
                    if (src[j] == '\\' && j + 1 < len) { j += 2; continue; }
                    if (src[j] == in_q) in_q = 0;
                    j++; continue;
                }
                if (src[j] == '\'' || src[j] == '"') { in_q = src[j++]; continue; }
            }
            if (src[j] == close && src[j + 1] == '}') break;
            j++;
        }
        size_t body_e = j;
        trim_next = 0;
        int keep = 0;                                           // +%}: the line break after it stays
        if (body_e > body_s && src[body_e - 1] == '-') { trim_next = 1; body_e--; }
        else if (open != '{' && body_e > body_s && src[body_e - 1] == '+') { keep = 1; body_e--; }
        i = (j + 1 < len) ? j + 2 : len;
        new_line = 0;
        if (open != '{' && !trim_next && !keep) {               // trim_blocks
            if (i + 1 < len && src[i] == '\r' && src[i + 1] == '\n') i++;
            if (i < len && src[i] == '\n') { i++; new_line = 1; }
        }
        if (open == '#') continue;
        while (body_s < body_e && isspace((unsigned char)src[body_s])) body_s++;
        while (body_e > body_s && isspace((unsigned char)src[body_e - 1])) body_e--;
        if (n == cap) { ttok *nt = jp_alloc(p, cap * 2 * sizeof *nt); memcpy(nt, toks, n * sizeof *nt); toks = nt; cap *= 2; }
        toks[n++] = (ttok){open == '{' ? TT_EXPR : TT_STMT, jp_strndup(p, src + body_s, body_e - body_s), body_e - body_s};
    }
    *out_n = n;
    return toks;
}

// ---- Statement block parser

static int starts_kw(const char *s, const char *kw) {
    size_t k = strlen(kw);
    return !strncmp(s, kw, k) && (s[k] == 0 || isspace((unsigned char)s[k]) || s[k] == '(');
}

static const char *skip_ws(const char *s) { while (*s && isspace((unsigned char)*s)) s++; return s; }

static char *take_ident(jpool *p, const char **sp) {
    const char *s = skip_ws(*sp);
    const char *a = s;
    if (!isalpha((unsigned char)*s) && *s != '_') return NULL;
    while (isalnum((unsigned char)*s) || *s == '_') s++;
    *sp = s;
    return jp_strndup(p, a, (size_t)(s - a));
}

// Find top-level keyword/char outside quotes and () [] {}
static const char *find_top(const char *s, const char *needle, int is_word) {
    size_t nl = strlen(needle);
    int depth = 0, q = 0;
    for (const char *p = s; *p; p++) {
        if (q) { if (*p == '\\' && p[1]) p++; else if (*p == q) q = 0; continue; }
        if (*p == '\'' || *p == '"') { q = *p; continue; }
        if (*p == '(' || *p == '[' || *p == '{') { depth++; continue; }
        if (*p == ')' || *p == ']' || *p == '}') { if (depth > 0) depth--; continue; }
        if (depth == 0 && !strncmp(p, needle, nl)) {
            if (!is_word) return p;
            int before = (p == s) || (!isalnum((unsigned char)p[-1]) && p[-1] != '_');
            int after = (!isalnum((unsigned char)p[nl]) && p[nl] != '_');
            if (before && after) return p;
        }
    }
    return NULL;
}

typedef struct { jpool *pool; ttok *toks; size_t n, pos; char err[256]; } jparse;

static jnode *parse_block(jparse *pr, const char *const *stops, char **stopped) {
    jnode *head = NULL, **tail = &head;
    while (pr->pos < pr->n) {
        ttok *tk = &pr->toks[pr->pos];
        if (tk->kind == TT_STMT) {
            for (int k = 0; stops && stops[k]; k++) {
                if (starts_kw(tk->s, stops[k])) { if (stopped) *stopped = tk->s; pr->pos++; return head; }
            }
        }
        pr->pos++;
        if (tk->kind == TT_TEXT) {
            jnode *nd = jp_alloc(pr->pool, sizeof *nd);
            nd->kind = JN_TEXT; nd->text.s = tk->s; nd->text.len = tk->len;
            *tail = nd; tail = &nd->next;
        } else if (tk->kind == TT_EXPR) {
            jnode *nd = jp_alloc(pr->pool, sizeof *nd);
            nd->kind = JN_EXPR; nd->expr.expr = tk->s;
            *tail = nd; tail = &nd->next;
        } else if (starts_kw(tk->s, "if")) {
            jnode *nd = jp_alloc(pr->pool, sizeof *nd);
            nd->kind = JN_IF;
            jbranch **bt = &nd->iff.branches;
            const char *cond = skip_ws(tk->s + 2);
            static const char *const if_stops[] = {"elif", "else", "endif", NULL};
            for (;;) {
                char *st = NULL;
                jbranch *br = jp_alloc(pr->pool, sizeof *br);
                br->cond = cond;
                br->body = parse_block(pr, if_stops, &st);
                *bt = br; bt = &br->next;
                if (!st || starts_kw(st, "endif")) break;
                if (starts_kw(st, "elif")) cond = skip_ws(st + 4);
                else cond = NULL; // else
            }
            *tail = nd; tail = &nd->next;
        } else if (starts_kw(tk->s, "for")) {
            jnode *nd = jp_alloc(pr->pool, sizeof *nd);
            nd->kind = JN_FOR;
            const char *s = skip_ws(tk->s + 3);
            nd->fr.v1 = take_ident(pr->pool, &s);
            s = skip_ws(s);
            if (*s == ',') { s++; nd->fr.v2 = take_ident(pr->pool, &s); }
            const char *in_p = find_top(s, "in", 1);
            nd->fr.iter = in_p ? skip_ws(in_p + 2) : "";
            const char *only = find_top(nd->fr.iter, "if", 1);
            if (only && !find_top(only, "else", 1)) {
                nd->fr.iter = jp_strndup(pr->pool, nd->fr.iter, (size_t)(only - nd->fr.iter));
                nd->fr.only = skip_ws(only + 2);
            }
            static const char *const for_stops[] = {"else", "endfor", NULL};
            char *st = NULL;
            nd->fr.body = parse_block(pr, for_stops, &st);
            if (st && starts_kw(st, "else")) {
                static const char *const ef[] = {"endfor", NULL};
                nd->fr.els = parse_block(pr, ef, NULL);
            }
            *tail = nd; tail = &nd->next;
        } else if (starts_kw(tk->s, "set")) {
            const char *s = skip_ws(tk->s + 3);
            const char *eq = find_top(s, "=", 0);
            if (eq && eq[1] != '=') {
                jnode *nd = jp_alloc(pr->pool, sizeof *nd);
                nd->kind = JN_SET;
                const char *ls = s;
                nd->set.var = take_ident(pr->pool, &ls);
                ls = skip_ws(ls);
                if (*ls == '.') { ls++; nd->set.attr = take_ident(pr->pool, &ls); }
                nd->set.expr = skip_ws(eq + 1);
                *tail = nd; tail = &nd->next;
            } else {
                jnode *nd = jp_alloc(pr->pool, sizeof *nd);
                nd->kind = JN_SET_BLOCK;
                nd->setb.var = take_ident(pr->pool, &s);
                static const char *const es[] = {"endset", NULL};
                nd->setb.body = parse_block(pr, es, NULL);
                *tail = nd; tail = &nd->next;
            }
        } else if (starts_kw(tk->s, "macro")) {
            jnode *nd = jp_alloc(pr->pool, sizeof *nd);
            nd->kind = JN_MACRO;
            const char *s = skip_ws(tk->s + 5);
            nd->macro.name = take_ident(pr->pool, &s);
            s = skip_ws(s);
            const char *params[32], *defs[32];
            size_t np = 0;
            if (*s == '(') {
                s++;
                while (*s && *s != ')' && np < 32) {
                    s = skip_ws(s);
                    if (*s == ')') break;
                    params[np] = take_ident(pr->pool, &s);
                    defs[np] = NULL;
                    s = skip_ws(s);
                    if (*s == '=') {
                        s++;
                        const char *ds = skip_ws(s);
                        int dep = 0, q = 0;
                        while (*s) {
                            if (q) { if (*s == '\\' && s[1]) s++; else if (*s == q) q = 0; }
                            else if (*s == '\'' || *s == '"') q = *s;
                            else if (*s == '(' || *s == '[' || *s == '{') dep++;
                            else if (*s == ')' || *s == ']' || *s == '}') { if (dep == 0) break; dep--; }
                            else if (*s == ',' && dep == 0) break;
                            s++;
                        }
                        defs[np] = jp_strndup(pr->pool, ds, (size_t)(s - ds));
                    }
                    np++;
                    if (*s == ',') s++;
                }
            }
            nd->macro.nparams = np;
            if (np) {
                nd->macro.params = jp_alloc(pr->pool, np * sizeof(char *));
                nd->macro.def_expr = jp_alloc(pr->pool, np * sizeof(char *));
                memcpy(nd->macro.params, params, np * sizeof(char *));
                memcpy(nd->macro.def_expr, defs, np * sizeof(char *));
            }
            static const char *const em[] = {"endmacro", NULL};
            nd->macro.body = parse_block(pr, em, NULL);
            *tail = nd; tail = &nd->next;
        }
        else if (starts_kw(tk->s, "break") || starts_kw(tk->s, "continue")) {
            jnode *nd = jp_alloc(pr->pool, sizeof *nd);
            nd->kind = tk->s[0] == 'b' ? JN_BREAK : JN_CONTINUE;
            *tail = nd; tail = &nd->next;
        }
        // Other tags (e.g. {% generation %}, {% endgeneration %}) are transparent no-ops
    }
    return head;
}

// ---- Runtime context & scopes

typedef struct jscope { jval *vars; struct jscope *parent; } jscope;
typedef struct {
    jpool pool;
    jscope *scope;
    int depth;
    int failed;
    int jump;                   // JN_BREAK or JN_CONTINUE, until the loop sees it
    int idle;                   // > 0: this part of an expression does not count. It is read to find its end: nothing is called, nothing fails
    char err[256];
} jctx;

static void jctx_fail(jctx *c, const char *fmt, ...) {
    if (c->failed || c->idle) return;
    c->failed = 1;
    va_list ap; va_start(ap, fmt);
    vsnprintf(c->err, sizeof c->err, fmt, ap);
    va_end(ap);
}

static jscope *scope_push(jctx *c) {
    jscope *sc = jp_alloc(&c->pool, sizeof *sc);
    sc->vars = jv_new(&c->pool, JV_DICT);
    sc->parent = c->scope;
    c->scope = sc;
    return sc;
}

static void scope_pop(jctx *c) { if (c->scope) c->scope = c->scope->parent; }

static jval *scope_get(jctx *c, const char *name) {
    for (jscope *sc = c->scope; sc; sc = sc->parent) {
        jval *v = jd_get(sc->vars, name);
        if (v) return v;
    }
    return NULL;
}

static void scope_set(jctx *c, const char *name, jval *val) {
    jd_set(&c->pool, c->scope->vars, name, val);
}

// ---- Expression lexer & recursive-descent evaluator

typedef enum {
    EX_EOF = 0, EX_IDENT, EX_INT, EX_FLOAT, EX_STR,
    EX_LP, EX_RP, EX_LB, EX_RB, EX_LC, EX_RC, EX_COMMA, EX_COLON, EX_DOT, EX_PIPE, EX_TILDE,
    EX_PLUS, EX_MINUS, EX_STAR, EX_SLASH, EX_DSLASH, EX_PCT, EX_EQ, EX_NE, EX_LT, EX_LE, EX_GT, EX_GE, EX_ASSIGN
} exkind;

typedef struct { exkind kind; const char *s; size_t len; int64_t iv; double fv; } extok;
typedef struct { jctx *ctx; extok *toks; size_t n, pos; } exst;

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void lex_expr(jctx *c, const char *src, exst *st) {
    size_t cap = 32, n = 0;
    extok *tk = jp_alloc(&c->pool, cap * sizeof *tk);
    #define PUSH(T) do { if (n == cap) { extok *nt = jp_alloc(&c->pool, cap * 2 * sizeof *nt); memcpy(nt, tk, n * sizeof *nt); tk = nt; cap *= 2; } tk[n++] = (T); } while (0)
    const char *p = src ? src : "";
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        if (*p == '\'' || *p == '"') {
            jbuf sb = {0};
            while (*p == '\'' || *p == '"') {
                char q = *p++;
                while (*p && *p != q) {
                    if (*p == '\\' && p[1]) {
                        p++;
                        if (*p == 'n') jb_ch(&sb, '\n');
                        else if (*p == 'r') jb_ch(&sb, '\r');
                        else if (*p == 't') jb_ch(&sb, '\t');
                        else if (*p == '0') jb_ch(&sb, '\0');
                        else if (*p == 'x' && hexval(p[1]) >= 0 && hexval(p[2]) >= 0) {
                            jb_ch(&sb, (char)((hexval(p[1]) << 4) | hexval(p[2]))); p += 2;
                        } else jb_ch(&sb, *p);
                        p++;
                    } else jb_ch(&sb, *p++);
                }
                if (*p == q) p++;
                // Adjacent string literal concatenation (Python/Jinja2)
                const char *peek = p;
                while (*peek && isspace((unsigned char)*peek)) peek++;
                if (*peek == '\'' || *peek == '"') p = peek; else break;
            }
            char *cs = jp_strndup(&c->pool, sb.s ? sb.s : "", sb.len);
            PUSH(((extok){EX_STR, cs, sb.len, 0, 0}));
            free(sb.s);
            continue;
        }
        if (isdigit((unsigned char)*p)) {
            char *end1 = NULL, *end2 = NULL;
            int64_t iv = strtoll(p, &end1, 10);
            if (*end1 == '.' && isdigit((unsigned char)end1[1])) {
                double fv = strtod(p, &end2);
                PUSH(((extok){EX_FLOAT, p, (size_t)(end2 - p), 0, fv}));
                p = end2;
            } else {
                PUSH(((extok){EX_INT, p, (size_t)(end1 - p), iv, 0}));
                p = end1;
            }
            continue;
        }
        if (isalpha((unsigned char)*p) || *p == '_') {
            const char *a = p;
            while (isalnum((unsigned char)*p) || *p == '_') p++;
            PUSH(((extok){EX_IDENT, jp_strndup(&c->pool, a, (size_t)(p - a)), (size_t)(p - a), 0, 0}));
            continue;
        }
        if (p[0] == '=' && p[1] == '=') { PUSH(((extok){EX_EQ, p, 2, 0, 0})); p += 2; continue; }
        if (p[0] == '!' && p[1] == '=') { PUSH(((extok){EX_NE, p, 2, 0, 0})); p += 2; continue; }
        if (p[0] == '<' && p[1] == '=') { PUSH(((extok){EX_LE, p, 2, 0, 0})); p += 2; continue; }
        if (p[0] == '>' && p[1] == '=') { PUSH(((extok){EX_GE, p, 2, 0, 0})); p += 2; continue; }
        if (p[0] == '/' && p[1] == '/') { PUSH(((extok){EX_DSLASH, p, 2, 0, 0})); p += 2; continue; }
        exkind k = EX_EOF;
        switch (*p) {
        case '(': k = EX_LP; break; case ')': k = EX_RP; break;
        case '[': k = EX_LB; break; case ']': k = EX_RB; break;
        case '{': k = EX_LC; break; case '}': k = EX_RC; break;
        case ',': k = EX_COMMA; break; case ':': k = EX_COLON; break;
        case '.': k = EX_DOT; break; case '|': k = EX_PIPE; break;
        case '~': k = EX_TILDE; break; case '+': k = EX_PLUS; break;
        case '-': k = EX_MINUS; break; case '*': k = EX_STAR; break;
        case '/': k = EX_SLASH; break; case '%': k = EX_PCT; break;
        case '<': k = EX_LT; break; case '>': k = EX_GT; break;
        case '=': k = EX_ASSIGN; break;
        default: p++; continue;
        }
        PUSH(((extok){k, p, 1, 0, 0}));
        p++;
    }
    PUSH(((extok){EX_EOF, "", 0, 0, 0}));
    #undef PUSH
    st->ctx = c; st->toks = tk; st->n = n; st->pos = 0;
}

static extok *ep(exst *st) { return &st->toks[st->pos < st->n ? st->pos : st->n - 1]; }
static int ekw(exst *st, const char *kw) { return ep(st)->kind == EX_IDENT && !strcmp(ep(st)->s, kw); }
static int ematch(exst *st, exkind k) { if (ep(st)->kind == k) { st->pos++; return 1; } return 0; }
static int ematch_kw(exst *st, const char *kw) { if (ekw(st, kw)) { st->pos++; return 1; } return 0; }

static jval *eval_expr_str(jctx *c, const char *s);
static jval *ex_expr(exst *st);
static void exec_nodes(jctx *c, jnode *nd, jbuf *out);

// Helpers for string stripping
static jval *str_strip_impl(jpool *p, const jval *v, const char *chars, int do_l, int do_r) {
    jval *sv = jv_stringify(p, v);
    const char *s = sv->str.s; size_t len = sv->str.len;
    const char *set = chars ? chars : " \t\r\n\v\f";
    if (do_l) while (len > 0 && strchr(set, *s)) { s++; len--; }
    if (do_r) while (len > 0 && strchr(set, s[len - 1])) len--;
    return jv_str(p, s, len);
}

static int kv_cmp(const void *a, const void *b) {
    return strcmp(((const jkv *)a)->k, ((const jkv *)b)->k);
}

static int eval_test(jctx *c, const char *t, const jval *v, jval **args, size_t nargs);
static jval *call_method(jctx *c, jval *obj, const char *m, jval **args, size_t nargs);

static jval *apply_filter(jctx *c, const char *name, jval *val, jval **args, size_t nargs, jkv *kws, size_t nkws) {
    jpool *p = &c->pool;
    (void)kws; (void)nkws;
    if (!strcmp(name, "trim") || !strcmp(name, "strip"))
        return str_strip_impl(p, val, nargs > 0 && args[0]->kind == JV_STR ? args[0]->str.s : NULL, 1, 1);
    if (!strcmp(name, "lstrip"))
        return str_strip_impl(p, val, nargs > 0 && args[0]->kind == JV_STR ? args[0]->str.s : NULL, 1, 0);
    if (!strcmp(name, "rstrip"))
        return str_strip_impl(p, val, nargs > 0 && args[0]->kind == JV_STR ? args[0]->str.s : NULL, 0, 1);
    if (!strcmp(name, "length") || !strcmp(name, "count")) {
        if (val->kind == JV_STR) return jv_int(p, (int64_t)val->str.len);
        if (val->kind == JV_LIST) return jv_int(p, (int64_t)val->list.len);
        if (val->kind == JV_DICT || val->kind == JV_NS) return jv_int(p, (int64_t)val->dict.len);
        return jv_int(p, 0);
    }
    if (!strcmp(name, "default") || !strcmp(name, "d")) {
        jval *def = nargs > 0 ? args[0] : jv_cstr(p, "");
        int by_bool = nargs > 1 ? jv_truthy(args[1]) : 0;
        for (size_t i = 0; i < nkws; i++) if (!strcmp(kws[i].k, "boolean")) by_bool = jv_truthy(kws[i].v);
        if (val->kind == JV_UNDEF || (by_bool && !jv_truthy(val))) return def;
        return val;
    }
    if (!strcmp(name, "upper") || !strcmp(name, "lower") || !strcmp(name, "capitalize") || !strcmp(name, "title")) {
        jval *sv = jv_stringify(p, val);
        char *r = jp_strndup(p, sv->str.s, sv->str.len);
        int up = !strcmp(name, "upper"), lo = !strcmp(name, "lower"), cap = !strcmp(name, "capitalize");
        int word = 1;
        for (size_t i = 0; i < sv->str.len; i++) {
            unsigned char ch = (unsigned char)r[i];
            if (up) r[i] = (char)toupper(ch);
            else if (lo) r[i] = (char)tolower(ch);
            else if (cap) r[i] = (char)(i == 0 ? toupper(ch) : tolower(ch));
            else { r[i] = (char)(word ? toupper(ch) : tolower(ch)); word = !isalpha(ch); }
        }
        jval *out = jv_new(p, JV_STR); out->str.s = r; out->str.len = sv->str.len;
        return out;
    }
    if (!strcmp(name, "string")) return jv_stringify(p, val);
    if (!strcmp(name, "safe")) return val;
    if (!strcmp(name, "int")) {
        if (val->kind == JV_INT) return val;
        if (val->kind == JV_FLOAT) return jv_int(p, (int64_t)val->f);
        if (val->kind == JV_BOOL) return jv_int(p, val->b);
        if (val->kind == JV_STR) return jv_int(p, strtoll(val->str.s, NULL, 10));
        return jv_int(p, 0);
    }
    if (!strcmp(name, "float")) {
        if (val->kind == JV_FLOAT) return val;
        if (val->kind == JV_INT) return jv_float(p, (double)val->i);
        if (val->kind == JV_STR) return jv_float(p, strtod(val->str.s, NULL));
        return jv_float(p, 0.0);
    }
    if (!strcmp(name, "bool")) return jv_bool(p, jv_truthy(val));
    if (!strcmp(name, "list")) {
        if (val->kind == JV_LIST) return val;
        jval *lst = jv_new(p, JV_LIST);
        if (val->kind == JV_STR) {
            for (size_t i = 0; i < val->str.len; i++) jl_push(p, lst, jv_str(p, val->str.s + i, 1));
        } else if (val->kind == JV_DICT || val->kind == JV_NS) {
            for (size_t i = 0; i < val->dict.len; i++) jl_push(p, lst, jv_cstr(p, val->dict.items[i].k));
        }
        return lst;
    }
    if (!strcmp(name, "tojson")) {
        const char *comma = ", ", *colon = ": ";
        for (size_t i = 0; i < nkws; i++) {
            const jval *l = kws[i].v;
            if (strcmp(kws[i].k, "separators") || l->kind != JV_LIST || l->list.len != 2) continue;
            if (l->list.items[0]->kind == JV_STR && l->list.items[1]->kind == JV_STR) { comma = l->list.items[0]->str.s; colon = l->list.items[1]->str.s; }
        }
        jbuf b = {0}; jv_dump(val, &b, comma, colon);
        jval *r = jv_str(p, b.s ? b.s : "null", b.s ? b.len : 4); free(b.s);
        return r;
    }
    if (!strcmp(name, "dictsort")) {
        jval *lst = jv_new(p, JV_LIST);
        if (val->kind == JV_DICT || val->kind == JV_NS) {
            size_t n = val->dict.len;
            jkv *cp = n ? jp_alloc(p, n * sizeof *cp) : NULL;
            if (n) { memcpy(cp, val->dict.items, n * sizeof *cp); qsort(cp, n, sizeof *cp, kv_cmp); }
            for (size_t i = 0; i < n; i++) {
                jval *pair = jv_new(p, JV_LIST);
                jl_push(p, pair, jv_cstr(p, cp[i].k));
                jl_push(p, pair, cp[i].v);
                jl_push(p, lst, pair);
            }
        }
        return lst;
    }
    if (!strcmp(name, "map")) {
        jval *lst = jv_new(p, JV_LIST);
        const char *attr = NULL, *flt = (nargs > 0 && args[0]->kind == JV_STR) ? args[0]->str.s : NULL;
        for (size_t i = 0; i < nkws; i++) if (!strcmp(kws[i].k, "attribute") && kws[i].v->kind == JV_STR) attr = kws[i].v->str.s;
        if (val->kind == JV_LIST) {
            for (size_t i = 0; i < val->list.len; i++) {
                jval *it = val->list.items[i];
                if (attr) { jval *av = jd_get(it, attr); jl_push(p, lst, av ? av : jv_undef(p)); }
                else if (flt) jl_push(p, lst, apply_filter(c, flt, it, NULL, 0, NULL, 0));
                else jl_push(p, lst, it);
            }
        }
        return lst;
    }
    if (!strcmp(name, "join")) {
        const char *sep = (nargs > 0 && args[0]->kind == JV_STR) ? args[0]->str.s : "";
        size_t sl = (nargs > 0 && args[0]->kind == JV_STR) ? args[0]->str.len : 0;
        jbuf b = {0};
        if (val->kind == JV_LIST) {
            for (size_t i = 0; i < val->list.len; i++) {
                if (i && sl) jb_put(&b, sep, sl);
                jv_to_buf(val->list.items[i], &b);
            }
        }
        jval *r = jv_str(p, b.s ? b.s : "", b.len); free(b.s);
        return r;
    }
    if (!strcmp(name, "replace") && nargs >= 2) {
        jval *sv = jv_stringify(p, val), *a = jv_stringify(p, args[0]), *b = jv_stringify(p, args[1]);
        if (!a->str.len) return sv;
        jbuf ob = {0};
        const char *cur = sv->str.s, *end = cur + sv->str.len;
        while (cur < end) {
            const char *hit = memmem(cur, (size_t)(end - cur), a->str.s, a->str.len);
            if (!hit) { jb_put(&ob, cur, (size_t)(end - cur)); break; }
            jb_put(&ob, cur, (size_t)(hit - cur));
            jb_put(&ob, b->str.s, b->str.len);
            cur = hit + a->str.len;
        }
        jval *r = jv_str(p, ob.s ? ob.s : "", ob.len); free(ob.s);
        return r;
    }
    if (!strcmp(name, "reverse")) {
        if (val->kind == JV_LIST) {
            jval *lst = jv_new(p, JV_LIST);
            for (size_t i = val->list.len; i > 0; i--) jl_push(p, lst, val->list.items[i - 1]);
            return lst;
        }
        if (val->kind == JV_STR) {
            char *r = jp_alloc(p, val->str.len + 1);
            for (size_t i = 0; i < val->str.len; i++) r[i] = val->str.s[val->str.len - 1 - i];
            jval *out = jv_new(p, JV_STR); out->str.s = r; out->str.len = val->str.len;
            return out;
        }
    }
    int by_attr = !strcmp(name, "selectattr") || !strcmp(name, "rejectattr");
    if (by_attr || !strcmp(name, "select") || !strcmp(name, "reject")) {     // [attribute,] test, its arguments
        jval *lst = jv_new(p, JV_LIST);
        size_t at = by_attr ? 2 : 1;
        const char *test = nargs >= at && args[at - 1]->kind == JV_STR ? args[at - 1]->str.s : NULL;
        for (size_t i = 0; val->kind == JV_LIST && i < val->list.len; i++) {
            jval *x = val->list.items[i], *v = x;
            if (by_attr) v = nargs && args[0]->kind == JV_STR && (v = jd_get(x, args[0]->str.s)) ? v : jv_undef(p);
            int yes = test ? eval_test(c, test, v, args + at, nargs - at) : jv_truthy(v);
            if (yes == (name[0] == 's')) jl_push(p, lst, x);
        }
        return lst;
    }
    int max = !strcmp(name, "max");
    if (max || !strcmp(name, "min")) {
        jval *best = NULL;
        for (size_t i = 0; val->kind == JV_LIST && i < val->list.len; i++) {
            int order = best ? jv_cmp(val->list.items[i], best) : 0;
            if (!best || (max ? order > 0 : order < 0)) best = val->list.items[i];
        }
        return best ? best : jv_undef(p);
    }
    if (!strcmp(name, "sort") || !strcmp(name, "unique")) {
        jval *lst = jv_new(p, JV_LIST);
        for (size_t i = 0; val->kind == JV_LIST && i < val->list.len; i++) {
            jval *x = val->list.items[i];
            if (name[0] == 'u' && jv_in(x, lst)) continue;
            jl_push(p, lst, x);
            for (size_t k = lst->list.len - 1; name[0] == 's' && k > 0 && jv_cmp(lst->list.items[k - 1], x) > 0; k--) {
                lst->list.items[k] = lst->list.items[k - 1];
                lst->list.items[k - 1] = x;
            }
        }
        return lst;
    }
    if (!strcmp(name, "items")) return call_method(c, val, "items", NULL, 0);
    if (!strcmp(name, "abs")) return val->kind == JV_INT ? jv_int(p, val->i < 0 ? -val->i : val->i) : jv_float(p, fabs(jv_as_num(val)));
    if (!strcmp(name, "first")) return (val->kind == JV_LIST && val->list.len) ? val->list.items[0] : jv_undef(p);
    if (!strcmp(name, "last"))  return (val->kind == JV_LIST && val->list.len) ? val->list.items[val->list.len - 1] : jv_undef(p);
    static const char *const same[] = {"trim", "strip", "lstrip", "rstrip", "safe", "list", "join", "replace", "reverse", "map", "dictsort", "e", "escape", NULL};
    for (int i = 0; same[i]; i++) if (!strcmp(name, same[i])) return val;           // on a value it has nothing to do to
    jctx_fail(c, "chat_template: the filter '%s' is not supported", name);
    return val;
}

static jval *call_method(jctx *c, jval *obj, const char *m, jval **args, size_t nargs) {
    jpool *p = &c->pool;
    if (c->idle) return jv_undef(p);        // append, pop and update change things
    if (obj->kind == JV_DICT || obj->kind == JV_NS) {
        if (!strcmp(m, "get")) {
            jval *def = nargs > 1 ? args[1] : jv_none(p);
            if (nargs < 1 || args[0]->kind != JV_STR) return def;
            jval *v = jd_get(obj, args[0]->str.s);
            return v ? v : def;
        }
        if (!strcmp(m, "keys")) {
            jval *lst = jv_new(p, JV_LIST);
            for (size_t i = 0; i < obj->dict.len; i++) jl_push(p, lst, jv_cstr(p, obj->dict.items[i].k));
            return lst;
        }
        if (!strcmp(m, "values")) {
            jval *lst = jv_new(p, JV_LIST);
            for (size_t i = 0; i < obj->dict.len; i++) jl_push(p, lst, obj->dict.items[i].v);
            return lst;
        }
        if (!strcmp(m, "items")) {
            jval *lst = jv_new(p, JV_LIST);
            for (size_t i = 0; i < obj->dict.len; i++) {
                jval *pair = jv_new(p, JV_LIST);
                jl_push(p, pair, jv_cstr(p, obj->dict.items[i].k));
                jl_push(p, pair, obj->dict.items[i].v);
                jl_push(p, lst, pair);
            }
            return lst;
        }
    }
    if (obj->kind == JV_LIST && !strcmp(m, "append") && nargs >= 1) {
        jl_push(p, obj, args[0]);
        return jv_none(p);
    }
    if (obj->kind == JV_STR) {
        if (!strcmp(m, "strip"))  return str_strip_impl(p, obj, nargs > 0 && args[0]->kind == JV_STR ? args[0]->str.s : NULL, 1, 1);
        if (!strcmp(m, "lstrip")) return str_strip_impl(p, obj, nargs > 0 && args[0]->kind == JV_STR ? args[0]->str.s : NULL, 1, 0);
        if (!strcmp(m, "rstrip")) return str_strip_impl(p, obj, nargs > 0 && args[0]->kind == JV_STR ? args[0]->str.s : NULL, 0, 1);
        if (!strcmp(m, "lower") || !strcmp(m, "upper") || !strcmp(m, "title") || !strcmp(m, "capitalize"))
            return apply_filter(c, m, obj, NULL, 0, NULL, 0);
        if (!strcmp(m, "replace") && nargs >= 2)
            return apply_filter(c, "replace", obj, args, nargs, NULL, 0);
        if (!strcmp(m, "startswith") && nargs >= 1 && args[0]->kind == JV_STR)
            return jv_bool(p, obj->str.len >= args[0]->str.len && !memcmp(obj->str.s, args[0]->str.s, args[0]->str.len));
        if (!strcmp(m, "endswith") && nargs >= 1 && args[0]->kind == JV_STR)
            return jv_bool(p, obj->str.len >= args[0]->str.len && !memcmp(obj->str.s + obj->str.len - args[0]->str.len, args[0]->str.s, args[0]->str.len));
        if (!strcmp(m, "join") && nargs >= 1)
            return apply_filter(c, "join", args[0], &obj, 1, NULL, 0);
        if (!strcmp(m, "format")) {                             // {} and {0}
            jbuf b = {0};
            size_t next = 0;
            for (size_t i = 0; i < obj->str.len; i++) {
                const char *s = obj->str.s + i;
                if ((s[0] == '{' || s[0] == '}') && i + 1 < obj->str.len && s[1] == s[0]) { jb_ch(&b, *s); i++; continue; }
                char *end;
                size_t at = s[0] == '{' && isdigit((unsigned char)s[1]) ? (size_t)strtoul(s + 1, &end, 10) : (end = (char *)s + 1, next);
                if (s[0] != '{' || *end != '}') { jb_ch(&b, *s); continue; }
                if (end == s + 1) next++;
                if (at < nargs) jv_to_buf(args[at], &b);
                i += (size_t)(end - s);
            }
            jval *r = jv_str(p, b.s ? b.s : "", b.len);
            free(b.s);
            return r;
        }
        if (!strcmp(m, "split")) {
            jval *lst = jv_new(p, JV_LIST);
            if (nargs == 0 || args[0]->kind == JV_NONE) {
                size_t i = 0;
                while (i < obj->str.len) {
                    while (i < obj->str.len && isspace((unsigned char)obj->str.s[i])) i++;
                    size_t a = i;
                    while (i < obj->str.len && !isspace((unsigned char)obj->str.s[i])) i++;
                    if (i > a) jl_push(p, lst, jv_str(p, obj->str.s + a, i - a));
                }
            } else {
                jval *sep = jv_stringify(p, args[0]);
                const char *cur = obj->str.s, *end = cur + obj->str.len;
                for (;;) {
                    const char *hit = sep->str.len ? memmem(cur, (size_t)(end - cur), sep->str.s, sep->str.len) : NULL;
                    if (!hit) { jl_push(p, lst, jv_str(p, cur, (size_t)(end - cur))); break; }
                    jl_push(p, lst, jv_str(p, cur, (size_t)(hit - cur)));
                    cur = hit + sep->str.len;
                }
            }
            return lst;
        }
    }
    return jv_undef(p);
}

static void parse_call_args(exst *st, jval **args, size_t *nargs, jkv *kws, size_t *nkws) {
    *nargs = 0; *nkws = 0;
    if (ematch(st, EX_RP)) return;
    while (ep(st)->kind != EX_EOF && ep(st)->kind != EX_RP) {
        if (ep(st)->kind == EX_IDENT && st->pos + 1 < st->n && st->toks[st->pos + 1].kind == EX_ASSIGN) {
            const char *k = ep(st)->s; st->pos += 2;
            jval *v = ex_expr(st);
            if (*nkws < 32) kws[(*nkws)++] = (jkv){k, v};
        } else {
            jval *v = ex_expr(st);
            if (*nargs < 32) args[(*nargs)++] = v;
        }
        if (!ematch(st, EX_COMMA)) break;
    }
    ematch(st, EX_RP);
}

static jval *call_macro(jctx *c, const jmacro *mc, jval **args, size_t nargs, jkv *kws, size_t nkws) {
    if (c->idle) return jv_undef(&c->pool);
    if (c->depth > 64) { jctx_fail(c, "chat template recursion too deep"); return jv_cstr(&c->pool, ""); }
    c->depth++;
    scope_push(c);
    for (size_t i = 0; i < mc->nparams; i++) {
        jval *v = NULL;
        for (size_t j = 0; j < nkws; j++) if (!strcmp(kws[j].k, mc->params[i])) { v = kws[j].v; break; }
        if (!v && i < nargs) v = args[i];
        if (!v && mc->def_expr[i]) v = eval_expr_str(c, mc->def_expr[i]);
        scope_set(c, mc->params[i], v ? v : jv_undef(&c->pool));
    }
    jbuf ob = {0};
    exec_nodes(c, mc->body, &ob);
    scope_pop(c);
    c->depth--;
    jval *r = jv_str(&c->pool, ob.s ? ob.s : "", ob.len);
    free(ob.s);
    return r;
}

static jval *ex_primary(exst *st) {
    jctx *c = st->ctx; jpool *p = &c->pool;
    extok *t = ep(st);
    if (t->kind == EX_INT)   { st->pos++; return jv_int(p, t->iv); }
    if (t->kind == EX_FLOAT) { st->pos++; return jv_float(p, t->fv); }
    if (t->kind == EX_STR)   { st->pos++; return jv_str(p, t->s, t->len); }
    if (ematch(st, EX_LP)) {
        jval *v = ep(st)->kind == EX_RP ? jv_new(p, JV_LIST) : ex_expr(st);
        if (ep(st)->kind == EX_COMMA) {                         // a tuple, which is as good as a list here
            jval *lst = jv_new(p, JV_LIST);
            jl_push(p, lst, v);
            while (ematch(st, EX_COMMA) && ep(st)->kind != EX_RP && ep(st)->kind != EX_EOF) jl_push(p, lst, ex_expr(st));
            v = lst;
        }
        ematch(st, EX_RP);
        return v;
    }
    if (ematch(st, EX_LB)) {
        jval *lst = jv_new(p, JV_LIST);
        while (ep(st)->kind != EX_EOF && ep(st)->kind != EX_RB) {
            jl_push(p, lst, ex_expr(st));
            if (!ematch(st, EX_COMMA)) break;
        }
        ematch(st, EX_RB);
        return lst;
    }
    if (ematch(st, EX_LC)) {
        jval *d = jv_new(p, JV_DICT);
        while (ep(st)->kind != EX_EOF && ep(st)->kind != EX_RC) {
            jval *k = jv_stringify(p, ex_expr(st));
            ematch(st, EX_COLON);
            jval *v = ex_expr(st);
            jd_set(p, d, k->str.s, v);
            if (!ematch(st, EX_COMMA)) break;
        }
        ematch(st, EX_RC);
        return d;
    }
    if (t->kind == EX_IDENT) {
        const char *name = t->s; st->pos++;
        if (!strcmp(name, "true") || !strcmp(name, "True"))   return jv_bool(p, 1);
        if (!strcmp(name, "false") || !strcmp(name, "False")) return jv_bool(p, 0);
        if (!strcmp(name, "none") || !strcmp(name, "None"))   return jv_none(p);
        if (ep(st)->kind == EX_LP) {
            st->pos++;
            jval *args[32]; jkv kws[32]; size_t nargs = 0, nkws = 0;
            parse_call_args(st, args, &nargs, kws, &nkws);
            if (!strcmp(name, "namespace")) {
                jval *ns = jv_new(p, JV_NS);
                for (size_t i = 0; i < nkws; i++) jd_set(p, ns, kws[i].k, kws[i].v);
                return ns;
            }
            if (!strcmp(name, "dict")) {
                jval *d = jv_new(p, JV_DICT);
                for (size_t i = 0; i < nkws; i++) jd_set(p, d, kws[i].k, kws[i].v);
                return d;
            }
            if (!strcmp(name, "range")) {
                int64_t a = 0, b = 0, step = 1;
                if (nargs == 1) b = (int64_t)jv_as_num(args[0]);
                else if (nargs == 2) { a = (int64_t)jv_as_num(args[0]); b = (int64_t)jv_as_num(args[1]); }
                else if (nargs >= 3) { a = (int64_t)jv_as_num(args[0]); b = (int64_t)jv_as_num(args[1]); step = (int64_t)jv_as_num(args[2]); }
                jval *lst = jv_new(p, JV_LIST);
                if (step > 0) for (int64_t i = a; i < b && lst->list.len < 65536; i += step) jl_push(p, lst, jv_int(p, i));
                else if (step < 0) for (int64_t i = a; i > b && lst->list.len < 65536; i += step) jl_push(p, lst, jv_int(p, i));
                return lst;
            }
            if (!strcmp(name, "len") && nargs >= 1)
                return apply_filter(c, "length", args[0], NULL, 0, NULL, 0);
            if (!strcmp(name, "raise_exception")) {
                jval *msg = nargs > 0 ? jv_stringify(p, args[0]) : jv_cstr(p, "template error");
                jctx_fail(c, "chat_template: %s", msg->str.s);
                return jv_cstr(p, "");
            }
            if (!strcmp(name, "strftime_now")) {
                const char *fmt = (nargs > 0 && args[0]->kind == JV_STR) ? args[0]->str.s : "%Y-%m-%d";
                time_t now = time(NULL); struct tm tm; localtime_r(&now, &tm);
                char buf[128]; size_t n = strftime(buf, sizeof buf, fmt, &tm);
                return jv_str(p, buf, n);
            }
            jval *fn = scope_get(c, name);
            if (fn && fn->kind == JV_MACRO) return call_macro(c, &fn->macro, args, nargs, kws, nkws);
            return jv_undef(p);
        }
        jval *v = scope_get(c, name);
        if (!v && (!strcmp(name, "strftime_now") || !strcmp(name, "raise_exception"))) return jv_bool(p, 1);   // "is defined"
        return v ? v : jv_undef(p);
    }
    return jv_undef(p);
}

static jval *ex_postfix(exst *st) {
    jctx *c = st->ctx; jpool *p = &c->pool;
    jval *v = ex_primary(st);
    for (;;) {
        if (ematch(st, EX_DOT)) {
            if (ep(st)->kind != EX_IDENT) break;
            const char *attr = ep(st)->s; st->pos++;
            if (ematch(st, EX_LP)) {
                jval *args[32]; jkv kws[32]; size_t nargs = 0, nkws = 0;
                parse_call_args(st, args, &nargs, kws, &nkws);
                v = call_method(c, v, attr, args, nargs);
            } else {
                jval *av = jd_get(v, attr);
                v = av ? av : jv_undef(p);
            }
        } else if (ematch(st, EX_LB)) {
            int is_slice = 0, has_start = 0, has_stop = 0, has_step = 0;
            jval *a = NULL, *b = NULL, *stepv = NULL;
            if (ep(st)->kind != EX_COLON) { a = ex_expr(st); has_start = 1; }
            if (ematch(st, EX_COLON)) {
                is_slice = 1;
                if (ep(st)->kind != EX_COLON && ep(st)->kind != EX_RB) { b = ex_expr(st); has_stop = 1; }
                if (ematch(st, EX_COLON)) {
                    if (ep(st)->kind != EX_RB) { stepv = ex_expr(st); has_step = 1; }
                }
            }
            ematch(st, EX_RB);
            if (!is_slice) {
                if (v->kind == JV_LIST && a && jv_is_num(a)) {
                    int64_t idx = (int64_t)jv_as_num(a);
                    if (idx < 0) idx += (int64_t)v->list.len;
                    v = (idx >= 0 && (size_t)idx < v->list.len) ? v->list.items[idx] : jv_undef(p);
                } else if (v->kind == JV_STR && a && jv_is_num(a)) {
                    int64_t idx = (int64_t)jv_as_num(a);
                    if (idx < 0) idx += (int64_t)v->str.len;
                    v = (idx >= 0 && (size_t)idx < v->str.len) ? jv_str(p, v->str.s + idx, 1) : jv_undef(p);
                } else if ((v->kind == JV_DICT || v->kind == JV_NS) && a && a->kind == JV_STR) {
                    jval *dv = jd_get(v, a->str.s);
                    v = dv ? dv : jv_undef(p);
                } else v = jv_undef(p);
            } else {
                int64_t len = (v->kind == JV_LIST) ? (int64_t)v->list.len : (v->kind == JV_STR ? (int64_t)v->str.len : 0);
                int64_t step = has_step ? (int64_t)jv_as_num(stepv) : 1;
                if (step == 0) step = 1;
                int64_t start = has_start ? (int64_t)jv_as_num(a) : (step > 0 ? 0 : len - 1);
                int64_t stop  = has_stop  ? (int64_t)jv_as_num(b) : (step > 0 ? len : -len - 1);
                if (has_start && start < 0) start += len;
                if (has_stop  && stop  < 0) stop  += len;
                if (step > 0) {
                    if (start < 0) start = 0;
                    if (stop > len) stop = len;
                } else {
                    if (start >= len) start = len - 1;
                    if (stop < -1) stop = -1;
                }
                if (v->kind == JV_LIST) {
                    jval *out = jv_new(p, JV_LIST);
                    for (int64_t i = start; step > 0 ? i < stop : i > stop; i += step)
                        if (i >= 0 && i < len) jl_push(p, out, v->list.items[i]);
                    v = out;
                } else if (v->kind == JV_STR) {
                    jbuf ob = {0};
                    for (int64_t i = start; step > 0 ? i < stop : i > stop; i += step)
                        if (i >= 0 && i < len) jb_ch(&ob, v->str.s[i]);
                    v = jv_str(p, ob.s ? ob.s : "", ob.len); free(ob.s);
                } else v = jv_undef(p);
            }
        } else if (ematch(st, EX_LP)) {
            jval *args[32]; jkv kws[32]; size_t nargs = 0, nkws = 0;
            parse_call_args(st, args, &nargs, kws, &nkws);
            v = (v->kind == JV_MACRO) ? call_macro(c, &v->macro, args, nargs, kws, nkws) : jv_undef(p);
        } else break;
    }
    return v;
}

static jval *ex_filter(exst *st) {
    jval *v = ex_postfix(st);
    while (ematch(st, EX_PIPE)) {
        if (ep(st)->kind != EX_IDENT) break;
        const char *fname = ep(st)->s; st->pos++;
        jval *args[32]; jkv kws[32]; size_t nargs = 0, nkws = 0;
        if (ematch(st, EX_LP)) parse_call_args(st, args, &nargs, kws, &nkws);
        v = apply_filter(st->ctx, fname, v, args, nargs, kws, nkws);
    }
    return v;
}

static jval *ex_unary(exst *st) {
    if (ematch(st, EX_MINUS)) {
        jval *v = ex_unary(st);
        if (v->kind == JV_INT) return jv_int(&st->ctx->pool, -v->i);
        return jv_float(&st->ctx->pool, -jv_as_num(v));
    }
    if (ematch(st, EX_PLUS)) return ex_unary(st);
    return ex_filter(st);
}

static jval *ex_mul(exst *st) {
    jpool *p = &st->ctx->pool;
    jval *l = ex_unary(st);
    for (;;) {
        if (ematch(st, EX_STAR)) {
            jval *r = ex_unary(st);
            if (l->kind == JV_STR && jv_is_num(r)) {
                int64_t cnt = (int64_t)jv_as_num(r);
                jbuf b = {0};
                for (int64_t i = 0; i < cnt && i < 4096; i++) jb_put(&b, l->str.s, l->str.len);
                l = jv_str(p, b.s ? b.s : "", b.len); free(b.s);
            } else if (l->kind == JV_INT && r->kind == JV_INT) l = jv_int(p, l->i * r->i);
            else l = jv_float(p, jv_as_num(l) * jv_as_num(r));
        } else if (ematch(st, EX_SLASH)) {
            jval *r = ex_unary(st); double d = jv_as_num(r);
            l = jv_float(p, d != 0.0 ? jv_as_num(l) / d : 0.0);
        } else if (ematch(st, EX_DSLASH)) {
            jval *r = ex_unary(st); int64_t d = (int64_t)jv_as_num(r);
            l = jv_int(p, d ? (int64_t)jv_as_num(l) / d : 0);
        } else if (ematch(st, EX_PCT)) {
            jval *r = ex_unary(st); int64_t d = (int64_t)jv_as_num(r);
            l = jv_int(p, d ? (int64_t)jv_as_num(l) % d : 0);
        } else break;
    }
    return l;
}

static jval *ex_add(exst *st) {
    jpool *p = &st->ctx->pool;
    jval *l = ex_mul(st);
    for (;;) {
        if (ematch(st, EX_PLUS)) {
            jval *r = ex_mul(st);
            if (l->kind == JV_STR || r->kind == JV_STR) {
                jval *a = jv_stringify(p, l), *b = jv_stringify(p, r);
                jbuf ob = {0}; jb_put(&ob, a->str.s, a->str.len); jb_put(&ob, b->str.s, b->str.len);
                l = jv_str(p, ob.s ? ob.s : "", ob.len); free(ob.s);
            } else if (l->kind == JV_LIST && r->kind == JV_LIST) {
                jval *out = jv_new(p, JV_LIST);
                for (size_t i = 0; i < l->list.len; i++) jl_push(p, out, l->list.items[i]);
                for (size_t i = 0; i < r->list.len; i++) jl_push(p, out, r->list.items[i]);
                l = out;
            } else if (l->kind == JV_INT && r->kind == JV_INT) l = jv_int(p, l->i + r->i);
            else l = jv_float(p, jv_as_num(l) + jv_as_num(r));
        } else if (ematch(st, EX_MINUS)) {
            jval *r = ex_mul(st);
            if (l->kind == JV_INT && r->kind == JV_INT) l = jv_int(p, l->i - r->i);
            else l = jv_float(p, jv_as_num(l) - jv_as_num(r));
        } else break;
    }
    return l;
}

static jval *ex_concat(exst *st) {
    jpool *p = &st->ctx->pool;
    jval *l = ex_add(st);
    while (ematch(st, EX_TILDE)) {
        jval *r = ex_add(st);
        jval *a = jv_stringify(p, l), *b = jv_stringify(p, r);
        jbuf ob = {0}; jb_put(&ob, a->str.s, a->str.len); jb_put(&ob, b->str.s, b->str.len);
        l = jv_str(p, ob.s ? ob.s : "", ob.len); free(ob.s);
    }
    return l;
}

static int eval_test(jctx *c, const char *t, const jval *v, jval **args, size_t nargs) {
    if (!strcmp(t, "defined"))   return v->kind != JV_UNDEF;
    if (!strcmp(t, "undefined")) return v->kind == JV_UNDEF;
    if (!strcmp(t, "none"))      return v->kind == JV_NONE;
    if (!strcmp(t, "string"))    return v->kind == JV_STR;
    if (!strcmp(t, "mapping"))   return v->kind == JV_DICT || v->kind == JV_NS;
    if (!strcmp(t, "sequence"))  return v->kind == JV_LIST || v->kind == JV_STR;
    if (!strcmp(t, "iterable"))  return v->kind == JV_LIST || v->kind == JV_STR || v->kind == JV_DICT || v->kind == JV_NS;
    if (!strcmp(t, "boolean"))   return v->kind == JV_BOOL;
    if (!strcmp(t, "integer"))   return v->kind == JV_INT;
    if (!strcmp(t, "float"))     return v->kind == JV_FLOAT;
    if (!strcmp(t, "number"))    return v->kind == JV_INT || v->kind == JV_FLOAT;
    if (!strcmp(t, "true"))      return v->kind == JV_BOOL && v->b;
    if (!strcmp(t, "false"))     return v->kind == JV_BOOL && !v->b;
    if (!strcmp(t, "even"))      return v->kind == JV_INT && (v->i % 2 == 0);
    if (!strcmp(t, "odd"))       return v->kind == JV_INT && (v->i % 2 != 0);
    if (!strcmp(t, "callable"))  return v->kind == JV_MACRO;
    if (nargs >= 1) {
        const jval *w = args[0];
        if (!strcmp(t, "in")) return jv_in(v, w);
        if (!strcmp(t, "sameas")) return v->kind == w->kind && jv_eq(v, w);
        if (!strcmp(t, "equalto") || !strcmp(t, "eq") || !strcmp(t, "==")) return jv_eq(v, w);
        if (!strcmp(t, "ne") || !strcmp(t, "!=")) return !jv_eq(v, w);
        if (!strcmp(t, "gt") || !strcmp(t, "greaterthan") || !strcmp(t, ">")) return jv_cmp(v, w) > 0;
        if (!strcmp(t, "lt") || !strcmp(t, "lessthan") || !strcmp(t, "<")) return jv_cmp(v, w) < 0;
        if (!strcmp(t, "ge") || !strcmp(t, ">=")) return jv_cmp(v, w) >= 0;
        if (!strcmp(t, "le") || !strcmp(t, "<=")) return jv_cmp(v, w) <= 0;
        if (!strcmp(t, "divisibleby")) return v->kind == JV_INT && w->kind == JV_INT && w->i && v->i % w->i == 0;
    }
    jctx_fail(c, "chat_template: the test '%s' is not supported", t);
    return 0;
}

static jval *ex_cmp(exst *st) {
    jpool *p = &st->ctx->pool;
    jval *l = ex_concat(st);
    for (;;) {
        if (ematch(st, EX_EQ))      l = jv_bool(p, jv_eq(l, ex_concat(st)));
        else if (ematch(st, EX_NE)) l = jv_bool(p, !jv_eq(l, ex_concat(st)));
        else if (ematch(st, EX_LT)) l = jv_bool(p, jv_cmp(l, ex_concat(st)) < 0);
        else if (ematch(st, EX_LE)) l = jv_bool(p, jv_cmp(l, ex_concat(st)) <= 0);
        else if (ematch(st, EX_GT)) l = jv_bool(p, jv_cmp(l, ex_concat(st)) > 0);
        else if (ematch(st, EX_GE)) l = jv_bool(p, jv_cmp(l, ex_concat(st)) >= 0);
        else if (ematch_kw(st, "in")) l = jv_bool(p, jv_in(l, ex_concat(st)));
        else if (ekw(st, "not") && st->pos + 1 < st->n && st->toks[st->pos + 1].kind == EX_IDENT && !strcmp(st->toks[st->pos + 1].s, "in")) {
            st->pos += 2;
            l = jv_bool(p, !jv_in(l, ex_concat(st)));
        } else if (ematch_kw(st, "is")) {
            int neg = ematch_kw(st, "not");
            if (ep(st)->kind != EX_IDENT) break;
            const char *tname = ep(st)->s; st->pos++;
            jval *args[32]; jkv kws[32]; size_t nargs = 0, nkws = 0;
            if (ematch(st, EX_LP)) parse_call_args(st, args, &nargs, kws, &nkws);
            else if (ep(st)->kind == EX_STR || ep(st)->kind == EX_INT || ekw(st, "true") || ekw(st, "false") || ekw(st, "none")) args[nargs++] = ex_postfix(st);
            int res = eval_test(st->ctx, tname, l, args, nargs);
            l = jv_bool(p, neg ? !res : res);
        } else break;
    }
    return l;
}

static jval *ex_not(exst *st) {
    if (ematch_kw(st, "not")) return jv_bool(&st->ctx->pool, !jv_truthy(ex_not(st)));
    return ex_cmp(st);
}

// Evaluation goes along with parsing, so what does not count is still read, with idle set.
static jval *ex_and(exst *st) {
    jval *l = ex_not(st);
    while (ematch_kw(st, "and")) {
        int off = !jv_truthy(l);
        st->ctx->idle += off;
        jval *r = ex_not(st);
        st->ctx->idle -= off;
        if (!off) l = r;
    }
    return l;
}

static jval *ex_or(exst *st) {
    jval *l = ex_and(st);
    while (ematch_kw(st, "or")) {
        int off = jv_truthy(l);
        st->ctx->idle += off;
        jval *r = ex_and(st);
        st->ctx->idle -= off;
        if (!off) l = r;
    }
    return l;
}

// Does "if" follow the expression that begins here, outside of all brackets?
static int conditional(const exst *st) {
    int depth = 0;
    for (size_t i = st->pos; i < st->n; i++) {
        const extok *t = &st->toks[i];
        if (t->kind == EX_LP || t->kind == EX_LB || t->kind == EX_LC) depth++;
        else if (t->kind == EX_RP || t->kind == EX_RB || t->kind == EX_RC) { if (!depth--) return 0; }
        else if (depth) continue;
        else if (t->kind == EX_COMMA || t->kind == EX_COLON || t->kind == EX_EOF) return 0;
        else if (t->kind == EX_IDENT && i > st->pos && st->toks[i - 1].kind != EX_DOT) {
            if (!strcmp(t->s, "if")) return 1;
            if (!strcmp(t->s, "else")) return 0;
        }
    }
    return 0;
}

// A if CONDITION else B: the condition comes first, then A or B
static jval *ex_expr(exst *st) {
    jctx *c = st->ctx;
    size_t at = st->pos;
    if (!conditional(st)) return ex_or(st);
    c->idle++;
    ex_or(st);
    c->idle--;
    if (!ematch_kw(st, "if")) { st->pos = at; return ex_or(st); }
    int yes = jv_truthy(ex_or(st)) && !c->idle;
    jval *v = NULL;
    if (yes) {
        size_t after = st->pos;
        st->pos = at;
        v = ex_or(st);
        st->pos = after;
    }
    if (ematch_kw(st, "else")) {
        c->idle += yes;
        jval *other = ex_expr(st);
        c->idle -= yes;
        if (!yes) v = other;
    }
    return v ? v : jv_cstr(&c->pool, "");
}

static jval *eval_expr_str(jctx *c, const char *s) {
    if (c->failed) return jv_undef(&c->pool);
    exst st;
    lex_expr(c, s, &st);
    return ex_expr(&st);
}

// ---- AST executor

static void exec_nodes(jctx *c, jnode *nd, jbuf *out) {
    for (; nd && !c->failed && !c->jump; nd = nd->next) {
        switch (nd->kind) {
        case JN_BREAK: case JN_CONTINUE:
            c->jump = (int)nd->kind;
            break;
        case JN_TEXT:
            jb_put(out, nd->text.s, nd->text.len);
            break;
        case JN_EXPR: {
            jval *v = eval_expr_str(c, nd->expr.expr);
            if (!c->failed) jv_to_buf(v, out);
            break;
        }
        case JN_IF:
            for (jbranch *br = nd->iff.branches; br; br = br->next) {
                if (!br->cond || jv_truthy(eval_expr_str(c, br->cond))) {
                    exec_nodes(c, br->body, out);
                    break;
                }
            }
            break;
        case JN_SET: {
            jval *v = eval_expr_str(c, nd->set.expr);
            if (nd->set.attr) {
                jval *ns = scope_get(c, nd->set.var);
                if (ns && (ns->kind == JV_NS || ns->kind == JV_DICT)) jd_set(&c->pool, ns, nd->set.attr, v);
            } else if (nd->set.var) {
                scope_set(c, nd->set.var, v);
            }
            break;
        }
        case JN_SET_BLOCK: {
            jbuf cap = {0};
            exec_nodes(c, nd->setb.body, &cap);
            if (nd->setb.var) scope_set(c, nd->setb.var, jv_str(&c->pool, cap.s ? cap.s : "", cap.len));
            free(cap.s);
            break;
        }
        case JN_MACRO: {
            jval *mv = jv_new(&c->pool, JV_MACRO);
            mv->macro = nd->macro;
            if (nd->macro.name) scope_set(c, nd->macro.name, mv);
            break;
        }
        case JN_FOR: {
            jval *it = eval_expr_str(c, nd->fr.iter);
            jval *seq = jv_new(&c->pool, JV_LIST);
            if (it->kind == JV_LIST) seq = it;
            else if (it->kind == JV_DICT || it->kind == JV_NS) {
                for (size_t i = 0; i < it->dict.len; i++) jl_push(&c->pool, seq, jv_cstr(&c->pool, it->dict.items[i].k));
            } else if (it->kind == JV_STR) {
                for (size_t i = 0; i < it->str.len; i++) jl_push(&c->pool, seq, jv_str(&c->pool, it->str.s + i, 1));
            }
            if (nd->fr.only) {
                jval *kept = jv_new(&c->pool, JV_LIST);
                scope_push(c);
                for (size_t i = 0; i < seq->list.len && !c->failed; i++) {
                    jval *x = seq->list.items[i];
                    int two = nd->fr.v2 && x->kind == JV_LIST && x->list.len >= 2;
                    if (nd->fr.v1) scope_set(c, nd->fr.v1, two ? x->list.items[0] : x);
                    if (two) scope_set(c, nd->fr.v2, x->list.items[1]);
                    if (jv_truthy(eval_expr_str(c, nd->fr.only))) jl_push(&c->pool, kept, x);
                }
                scope_pop(c);
                seq = kept;
            }
            if (seq->list.len == 0) {
                if (nd->fr.els) exec_nodes(c, nd->fr.els, out);
                break;
            }
            size_t len = seq->list.len;
            for (size_t i = 0; i < len && !c->failed; i++) {
                scope_push(c);
                jval *lp = jv_new(&c->pool, JV_DICT);
                jd_set(&c->pool, lp, "index",     jv_int(&c->pool, (int64_t)i + 1));
                jd_set(&c->pool, lp, "index0",    jv_int(&c->pool, (int64_t)i));
                jd_set(&c->pool, lp, "revindex",  jv_int(&c->pool, (int64_t)(len - i)));
                jd_set(&c->pool, lp, "revindex0", jv_int(&c->pool, (int64_t)(len - i - 1)));
                jd_set(&c->pool, lp, "first",     jv_bool(&c->pool, i == 0));
                jd_set(&c->pool, lp, "last",      jv_bool(&c->pool, i + 1 == len));
                jd_set(&c->pool, lp, "length",    jv_int(&c->pool, (int64_t)len));
                jd_set(&c->pool, lp, "previtem",  i > 0 ? seq->list.items[i - 1] : jv_undef(&c->pool));
                jd_set(&c->pool, lp, "nextitem",  i + 1 < len ? seq->list.items[i + 1] : jv_undef(&c->pool));
                scope_set(c, "loop", lp);
                jval *elem = seq->list.items[i];
                if (nd->fr.v2 && elem->kind == JV_LIST && elem->list.len >= 2) {
                    scope_set(c, nd->fr.v1, elem->list.items[0]);
                    scope_set(c, nd->fr.v2, elem->list.items[1]);
                } else if (nd->fr.v1) {
                    scope_set(c, nd->fr.v1, elem);
                }
                exec_nodes(c, nd->fr.body, out);
                scope_pop(c);
                int jump = c->jump;
                c->jump = 0;
                if (jump == JN_BREAK) break;
            }
            break;
        }
        }
    }
}

// ---- JSON text as values, for templates that take more than messages (decision models)

static const char *json_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) p++;
    return p;
}

static unsigned json_hex4(const char *p) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) v = v << 4 | (unsigned)(hexval(p[i]) & 15);
    return v;
}

static jval *json_value(jpool *p, const char **at, const char *end, int sorted);

static jval *json_string(jpool *p, const char **at, const char *end) {
    const char *s = *at + 1;
    jbuf b = {0};
    while (s < end && *s != '"') {
        if (*s != '\\') {
            const char *from = s;
            while (s < end && *s != '"' && *s != '\\') s++;
            jb_put(&b, from, (size_t)(s - from));
            continue;
        }
        if (++s >= end) break;
        char c = *s++;
        if (c == 'u' && end - s >= 4) {
            unsigned u = json_hex4(s);
            s += 4;
            if ((u >> 10) == 0x36 && end - s >= 6 && s[0] == '\\' && s[1] == 'u') { u = 0x10000 + ((u & 0x3ff) << 10) + (json_hex4(s + 2) & 0x3ff); s += 6; }
            if (u >= 0x10000) { jb_ch(&b, (char)(0xf0 | u >> 18)); jb_ch(&b, (char)(0x80 | (u >> 12 & 63))); }
            else if (u >= 0x800) jb_ch(&b, (char)(0xe0 | u >> 12));
            if (u >= 0x800) jb_ch(&b, (char)(0x80 | (u >> 6 & 63)));
            else if (u >= 0x80) jb_ch(&b, (char)(0xc0 | u >> 6));
            jb_ch(&b, (char)(u >= 0x80 ? 0x80 | (u & 63) : u));
        } else {
            const char *from = strchr("n\nt\tr\rb\bf\f", c);
            jb_ch(&b, from && c && strchr("ntrbf", c) ? from[1] : c);
        }
    }
    *at = s < end ? s + 1 : end;
    jval *v = jv_str(p, b.s, b.len);
    free(b.s);
    return v;
}

static jval *json_value(jpool *p, const char **at, const char *end, int sorted) {
    const char *s = json_ws(*at, end);
    *at = s;
    if (s >= end) return jv_none(p);
    if (*s == '"') return json_string(p, at, end);
    if (*s == '{' || *s == '[') {
        int dict = *s == '{';
        jval *v = jv_new(p, dict ? JV_DICT : JV_LIST);
        s = json_ws(s + 1, end);
        while (s < end && *s != '}' && *s != ']') {
            const char *key = NULL;
            *at = s;
            if (dict) {
                key = json_string(p, at, end)->str.s;
                *at = json_ws(*at, end) + 1;                        // the colon
            }
            jval *m = json_value(p, at, end, sorted);
            if (dict) jd_set(p, v, key, m); else jl_push(p, v, m);
            s = json_ws(*at, end);
            if (s < end && *s == ',') s = json_ws(s + 1, end);
        }
        *at = s < end ? s + 1 : end;
        if (dict && sorted && v->dict.len) qsort(v->dict.items, v->dict.len, sizeof *v->dict.items, kv_cmp);
        return v;
    }
    const char *from = s;
    while (s < end && !strchr(",]} \n\t\r", *s)) s++;
    *at = s;
    char word[64];
    size_t n = (size_t)(s - from) < sizeof word - 1 ? (size_t)(s - from) : sizeof word - 1;
    memcpy(word, from, n);
    word[n] = 0;
    if (!n || !strcmp(word, "null")) return jv_none(p);
    if (!strcmp(word, "true") || !strcmp(word, "false")) return jv_bool(p, word[0] == 't');
    if (!strpbrk(word, ".eE") && n < 19) return jv_int(p, strtoll(word, NULL, 10));
    return jv_float(p, strtod(word, NULL));
}

// Renders a template whose variables are the members of a JSON object, which must be valid. sorted: the keys of objects in it
// are sorted. NULL: the template failed, err says why.
char *jinja_render(const char *tpl, size_t tpl_len, const char *json, size_t json_len, int sorted, size_t *out_len, char err[256]) {
    jctx ctx = {0};
    scope_push(&ctx);
    const char *at = json;
    jval *vars = json_value(&ctx.pool, &at, json + json_len, sorted);
    if (vars->kind == JV_DICT) for (size_t i = 0; i < vars->dict.len; i++) scope_set(&ctx, vars->dict.items[i].k, vars->dict.items[i].v);
    size_t ntoks = 0;
    ttok *toks = lex_template(&ctx.pool, tpl, tpl_len, &ntoks);
    jparse pr = {.pool = &ctx.pool, .toks = toks, .n = ntoks, .pos = 0};
    jnode *root = parse_block(&pr, NULL, NULL);
    jbuf out = {0};
    exec_nodes(&ctx, root, &out);
    if (ctx.failed) { snprintf(err, 256, "%s", ctx.err); free(out.s); out.s = NULL; }
    else if (!out.s) out.s = calloc(1, 1);
    jp_free(&ctx.pool);
    *out_len = out.len;
    return out.s;
}

// Arrays of 8 and more tell the position of each element, as decider-ai does.
static jval *number_elements(jpool *p, jval *v) {
    if (v->kind == JV_DICT) for (size_t i = 0; i < v->dict.len; i++) v->dict.items[i].v = number_elements(p, v->dict.items[i].v);
    if (v->kind != JV_LIST) return v;
    int numbered = v->list.len >= 8;
    for (size_t i = 0; i < v->list.len; i++) {
        jval *m = number_elements(p, v->list.items[i]);
        if (numbered) {
            jval *d = jv_new(p, JV_DICT);
            jd_set(p, d, "_index", jv_int(p, (int64_t)i));
            if (m->kind == JV_DICT) for (size_t k = 0; k < m->dict.len; k++) jd_set(p, d, m->dict.items[k].k, m->dict.items[k].v);
            else jd_set(p, d, "value", m);
            m = d;
        }
        v->list.items[i] = m;
    }
    return v;
}

// The text of a JSON string, or any other value as Python's json.dumps(ensure_ascii=False) writes it.
char *jinja_json_text(const char *json, size_t json_len, int numbered, size_t *out_len) {
    jpool pool = {0};
    const char *at = json;
    jval *v = json_value(&pool, &at, json + json_len, 0);
    if (numbered) v = number_elements(&pool, v);
    jbuf out = {0};
    if (v->kind == JV_STR) jb_put(&out, v->str.s, v->str.len); else jv_to_json(v, &out);
    jp_free(&pool);
    if (!out.s) out.s = calloc(1, 1);
    *out_len = out.len;
    return out.s;
}

// ---- Public API: a conversation through the chat template of a file, as a malloc'd string. NULL when it fails: err says why.

char *jinja_render_chat(const char *tpl, size_t tpl_len, const chat_message *msgs, int64_t n, int gen, int think,
                        const char *bos, size_t bos_len, const char *eos, size_t eos_len, size_t *out_len, char err[256]) {
    jctx ctx = {0};
    jpool *p = &ctx.pool;
    scope_push(&ctx);
    jval *list = jv_new(p, JV_LIST);
    for (int64_t i = 0; i < n; i++) {
        jval *d = jv_new(p, JV_DICT);
        jd_set(p, d, "role", jv_cstr(p, msgs[i].role ? msgs[i].role : "user"));
        jd_set(p, d, "content", jv_str(p, msgs[i].content ? msgs[i].content : "", msgs[i].len));
        jl_push(p, list, d);
    }
    scope_set(&ctx, "messages", list);
    scope_set(&ctx, "add_generation_prompt", jv_bool(p, gen != 0));
    scope_set(&ctx, "enable_thinking", jv_bool(p, think != 0));
    scope_set(&ctx, "bos_token", jv_str(p, bos, bos_len));
    scope_set(&ctx, "eos_token", jv_str(p, eos, eos_len));
    scope_set(&ctx, "tools", jv_none(p));
    scope_set(&ctx, "add_vision_id", jv_bool(p, 0));
    scope_set(&ctx, "preserve_thinking", jv_bool(p, 0));

    size_t ntoks = 0;
    ttok *toks = lex_template(p, tpl, tpl_len, &ntoks);
    jparse pr = {.pool = p, .toks = toks, .n = ntoks, .pos = 0};
    jnode *root = parse_block(&pr, NULL, NULL);
    jbuf out = {0};
    exec_nodes(&ctx, root, &out);
    if (ctx.failed) { snprintf(err, 256, "%s", ctx.err); free(out.s); out.s = NULL; }
    else if (!out.s) out.s = calloc(1, 1);
    jp_free(p);
    *out_len = out.len;
    return out.s;
}
