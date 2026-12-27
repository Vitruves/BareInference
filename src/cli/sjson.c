// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// JSON of requests and answers: a growing buffer, and a parser that never exits. The model files use format/json.c.
#include "sjson.h"
#include "bare.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Growable buffer with JSON escaping

void jb_init(jbuf *b, size_t cap) {
    b->cap = cap < 256 ? 256 : cap;
    b->len = 0;
    b->data = malloc(b->cap);
    if (!b->data) bare_fail("out of memory", 0, 0);
    b->data[0] = 0;
}

void jb_free(jbuf *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }

void jb_reserve(jbuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    while (b->len + extra + 1 > b->cap) b->cap *= 2;
    b->data = realloc(b->data, b->cap);
    if (!b->data) bare_fail("out of memory", 0, 0);
}

void jb_put(jbuf *b, const char *s, size_t n) {
    jb_reserve(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = 0;
}

void jb_str(jbuf *b, const char *s) { jb_put(b, s, strlen(s)); }

void jb_printf(jbuf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need > 0) {
        jb_reserve(b, (size_t)need);
        vsnprintf(b->data + b->len, (size_t)need + 1, fmt, ap2);
        b->len += (size_t)need;
    }
    va_end(ap2);
}

void jb_quoted(jbuf *b, const char *s, size_t n) {
    jb_reserve(b, n + 16);
    b->data[b->len++] = '"';
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '"':  jb_put(b, "\\\"", 2); break;
        case '\\': jb_put(b, "\\\\", 2); break;
        case '\b': jb_put(b, "\\b", 2); break;
        case '\f': jb_put(b, "\\f", 2); break;
        case '\n': jb_put(b, "\\n", 2); break;
        case '\r': jb_put(b, "\\r", 2); break;
        case '\t': jb_put(b, "\\t", 2); break;
        default:
            if (c < 0x20) {
                char esc[8];
                snprintf(esc, sizeof esc, "\\u%04x", c);
                jb_put(b, esc, 6);
            } else {
                jb_reserve(b, 1);
                b->data[b->len++] = (char)c;
            }
            break;
        }
    }
    jb_reserve(b, 1);
    b->data[b->len++] = '"';
    b->data[b->len] = 0;
}

// ---- Non-exiting, zero-leak per-request JSON parser

typedef struct { const char *p, *end; int depth, err; } sj_reader;

void sj_free(sjson *v) {
    while (v) {
        sjson *nx = v->next;
        if (v->child) sj_free(v->child);
        free(v->key);
        free(v->s);
        free(v);
        v = nx;
    }
}

static int sj_ws(sj_reader *r) {
    while (r->p < r->end && (*r->p == ' ' || *r->p == '\n' || *r->p == '\t' || *r->p == '\r')) r->p++;
    return r->p < r->end ? (unsigned char)*r->p : 0;
}

static int sj_hex4(sj_reader *r, uint32_t *out) {
    if (r->end - r->p < 4) { r->err = 1; return 0; }
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int c = *r->p++;
        int d = (c >= '0' && c <= '9') ? c - '0' : ((c | 32) >= 'a' && (c | 32) <= 'f') ? (c | 32) - 'a' + 10 : -1;
        if (d < 0) { r->err = 1; return 0; }
        v = (v << 4) | (uint32_t)d;
    }
    *out = v;
    return 1;
}

static char *sj_string(sj_reader *r, size_t *len) {
    if (r->p >= r->end || *r->p != '"') { r->err = 1; return NULL; }
    const char *from = ++r->p, *q = from;
    while (q < r->end && *q != '"') q += (*q == '\\' ? 2 : 1);
    if (q >= r->end) { r->err = 1; return NULL; }
    char *s = malloc((size_t)(q - from) + 4);
    if (!s) { r->err = 1; return NULL; }
    char *o = s;
    while (r->p < q) {
        char c = *r->p++;
        if (c != '\\') { *o++ = c; continue; }
        if (r->p >= q) { free(s); r->err = 1; return NULL; }
        c = *r->p++;
        switch (c) {
        case 'n': *o++ = '\n'; break;
        case 't': *o++ = '\t'; break;
        case 'r': *o++ = '\r'; break;
        case 'b': *o++ = '\b'; break;
        case 'f': *o++ = '\f'; break;
        case 'u': {
            uint32_t u = 0;
            if (!sj_hex4(r, &u)) { free(s); return NULL; }
            if ((u >> 10) == 0x36 && r->end - r->p >= 6 && r->p[0] == '\\' && r->p[1] == 'u') {
                r->p += 2;
                uint32_t lo = 0;
                if (!sj_hex4(r, &lo)) { free(s); return NULL; }
                u = 0x10000 + ((u & 0x3ff) << 10) + (lo & 0x3ff);
            }
            if (u < 0x80) *o++ = (char)u;
            else if (u < 0x800) { *o++ = (char)(0xc0 | (u >> 6)); *o++ = (char)(0x80 | (u & 63)); }
            else if (u < 0x10000) { *o++ = (char)(0xe0 | (u >> 12)); *o++ = (char)(0x80 | ((u >> 6) & 63)); *o++ = (char)(0x80 | (u & 63)); }
            else { *o++ = (char)(0xf0 | (u >> 18)); *o++ = (char)(0x80 | ((u >> 12) & 63)); *o++ = (char)(0x80 | ((u >> 6) & 63)); *o++ = (char)(0x80 | (u & 63)); }
            break;
        }
        default: *o++ = c; break;
        }
    }
    r->p = q + 1;
    *o = 0;
    *len = (size_t)(o - s);
    return s;
}

static sjson *sj_value(sj_reader *r) {
    int c = sj_ws(r);
    if (!c) { r->err = 1; return NULL; }
    sjson *v = calloc(1, sizeof *v);
    if (!v) { r->err = 1; return NULL; }
    v->raw = r->p;
    if (c == '{' || c == '[') {
        char close = c == '{' ? '}' : ']';
        v->kind = c == '{' ? SJ_OBJ : SJ_ARR;
        if (++r->depth > 64) { r->err = 1; sj_free(v); return NULL; }
        r->p++;
        if (sj_ws(r) == close) { r->p++; r->depth--; v->raw_len = (size_t)(r->p - v->raw); return v; }
        sjson **tail = &v->child;
        for (;;) {
            char *key = NULL; size_t klen = 0;
            if (c == '{') {
                if (sj_ws(r) != '"') { r->err = 1; sj_free(v); return NULL; }
                key = sj_string(r, &klen);
                if (!key || sj_ws(r) != ':') { free(key); r->err = 1; sj_free(v); return NULL; }
                r->p++;
            }
            sjson *m = sj_value(r);
            if (!m || r->err) { free(key); sj_free(m); sj_free(v); return NULL; }
            m->key = key; m->key_len = klen;
            *tail = m; tail = &m->next;
            v->len++;
            int d = sj_ws(r);
            if (d == close) { r->p++; break; }
            if (d != ',') { r->err = 1; sj_free(v); return NULL; }
            r->p++;
        }
        r->depth--;
        v->raw_len = (size_t)(r->p - v->raw);
        return v;
    }
    if (c == '"') {
        v->kind = SJ_STR;
        v->s = sj_string(r, &v->len);
        if (!v->s) { sj_free(v); return NULL; }
        v->raw_len = (size_t)(r->p - v->raw);
        return v;
    }
    if (r->end - r->p >= 4 && !memcmp(r->p, "null", 4))  { r->p += 4; v->kind = SJ_NULL;  v->raw_len = 4; return v; }
    if (r->end - r->p >= 4 && !memcmp(r->p, "true", 4))  { r->p += 4; v->kind = SJ_TRUE;  v->raw_len = 4; return v; }
    if (r->end - r->p >= 5 && !memcmp(r->p, "false", 5)) { r->p += 5; v->kind = SJ_FALSE; v->raw_len = 5; return v; }
    char num[64]; size_t n = 0;
    while (r->p + n < r->end && n < sizeof num - 1 && r->p[n] && strchr("+-.0123456789eE", r->p[n])) {
        num[n] = r->p[n]; n++;
    }
    num[n] = 0;
    char *stop = NULL;
    v->kind = SJ_NUM;
    v->num = strtod(num, &stop);
    if (!n || !stop || *stop) { r->err = 1; sj_free(v); return NULL; }
    r->p += n;
    v->raw_len = n;
    return v;
}

sjson *sj_parse(const char *buf, size_t len) {
    sj_reader r = {buf, buf + len, 0, 0};
    sjson *v = sj_value(&r);
    if (!v || r.err || sj_ws(&r) != 0) { sj_free(v); return NULL; }
    return v;
}

const sjson *sj_get(const sjson *o, const char *k) {
    if (!o || o->kind != SJ_OBJ) return NULL;
    size_t kl = strlen(k);
    for (const sjson *m = o->child; m; m = m->next)
        if (m->key_len == kl && !memcmp(m->key, k, kl)) return m->kind == SJ_NULL ? NULL : m;
    return NULL;
}

const char *sj_str(const sjson *o, const char *k, size_t *out_len) {
    const sjson *v = sj_get(o, k);
    if (!v || v->kind != SJ_STR) return NULL;
    if (out_len) *out_len = v->len;
    return v->s;
}

int sj_bool(const sjson *o, const char *k, int def) {
    const sjson *v = sj_get(o, k);
    if (!v) return def;
    if (v->kind == SJ_TRUE) return 1;
    if (v->kind == SJ_FALSE) return 0;
    return def;
}

double sj_num(const sjson *o, const char *k, double def, int *found) {
    const sjson *v = sj_get(o, k);
    if (!v || v->kind != SJ_NUM) { if (found) *found = 0; return def; }
    if (found) *found = 1;
    return v->num;
}
