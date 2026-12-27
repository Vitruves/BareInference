// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// A JSON reader for config.json, tokenizer.json (half a million strings) and the headers of safetensors files.
#include "json.h"
#include "bare.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { const char *p, *end, *what; int depth; } reader;

// Memory for nodes and strings: never given back, the program ends after a conversion
static void *room(size_t n) {
    static char *at; static size_t left;
    n = (n + 7) & ~(size_t)7;
    if (n > left) {
        left = n > 1 << 20 ? n : 1 << 20;
        if (!(at = malloc(left))) bare_fail("out of memory", 0, 0);
    }
    void *p = at;
    at += n; left -= n;
    return p;
}

_Noreturn static void broken(const reader *r) { bare_fail("%s is not valid JSON", (int64_t)r->what, 0); }

static int space(reader *r) {               // the next character, or 0
    while (r->p < r->end && (*r->p == ' ' || *r->p == '\n' || *r->p == '\t' || *r->p == '\r')) r->p++;
    return r->p < r->end ? *r->p : 0;
}

static uint32_t hex4(reader *r) {
    uint32_t v = 0;
    if (r->end - r->p < 4) broken(r);
    for (int i = 0; i < 4; i++) {
        int c = *r->p++, d = c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : -1;
        if (d < 0) broken(r);
        v = v << 4 | (uint32_t)d;
    }
    return v;
}

static const char *string(reader *r, size_t *len) {
    const char *from = ++r->p, *q = from;
    while (q < r->end && *q != '"') q += *q == '\\' ? 2 : 1;
    if (q >= r->end) broken(r);
    char *s = room((size_t)(q - from) + 1), *o = s;     // never longer than its source
    while (r->p < q) {
        char c = *r->p++;
        if (c != '\\') { *o++ = c; continue; }
        c = *r->p++;
        switch (c) {
        case 'n': *o++ = '\n'; break;
        case 't': *o++ = '\t'; break;
        case 'r': *o++ = '\r'; break;
        case 'b': *o++ = '\b'; break;
        case 'f': *o++ = '\f'; break;
        case 'u': {
            uint32_t u = hex4(r);
            if (u >> 10 == 0x36 && r->end - r->p >= 6 && r->p[0] == '\\' && r->p[1] == 'u') {     // two halves
                r->p += 2;
                u = 0x10000 + ((u & 0x3ff) << 10) + (hex4(r) & 0x3ff);
            }
            if (u < 0x80) *o++ = (char)u;
            else if (u < 0x800) { *o++ = (char)(0xc0 | u >> 6); *o++ = (char)(0x80 | (u & 63)); }
            else if (u < 0x10000) { *o++ = (char)(0xe0 | u >> 12); *o++ = (char)(0x80 | (u >> 6 & 63)); *o++ = (char)(0x80 | (u & 63)); }
            else { *o++ = (char)(0xf0 | u >> 18); *o++ = (char)(0x80 | (u >> 12 & 63)); *o++ = (char)(0x80 | (u >> 6 & 63)); *o++ = (char)(0x80 | (u & 63)); }
            break;
        }
        default: *o++ = c;                              // \" \\ \/
        }
    }
    r->p = q + 1;
    *o = 0;
    *len = (size_t)(o - s);
    return s;
}

static json *value(reader *r) {
    json *v = room(sizeof *v);
    memset(v, 0, sizeof *v);
    int c = space(r);
    if (c == '{' || c == '[') {
        char close = c == '{' ? '}' : ']';
        json **last = &v->child;
        v->kind = c == '{' ? J_OBJECT : J_ARRAY;
        if (++r->depth > 200) broken(r);
        r->p++;
        if (space(r) == close) { r->p++; r->depth--; return v; }
        for (;;) {
            const char *key = NULL; size_t key_len = 0;
            if (c == '{') {
                if (space(r) != '"') broken(r);
                key = string(r, &key_len);
                if (space(r) != ':') broken(r);
                r->p++;
            }
            json *m = value(r);
            m->key = key; m->key_len = key_len;
            *last = m; last = &m->next;
            v->len++;
            int d = space(r);
            r->p++;
            if (d == close) break;
            if (d != ',') broken(r);
        }
        r->depth--;
        return v;
    }
    if (c == '"') { v->kind = J_STRING; v->s = string(r, &v->len); return v; }
    static const struct { const char *word; int kind; } words[] = {{"null", J_NULL}, {"true", J_TRUE}, {"false", J_FALSE}, {"NaN", J_NULL}, {"Infinity", J_NULL}};
    for (int i = 0; i < 5; i++) {
        size_t n = strlen(words[i].word);
        if ((size_t)(r->end - r->p) >= n && !memcmp(r->p, words[i].word, n)) { r->p += n; v->kind = words[i].kind; return v; }
    }
    char number[64];
    size_t n = 0;
    while (r->p + n < r->end && n < sizeof number - 1 && r->p[n] && strchr("+-.0123456789eE", r->p[n])) { number[n] = r->p[n]; n++; }
    number[n] = 0;
    char *stop;
    v->kind = J_NUMBER;
    v->number = strtod(number, &stop);
    if (!n || *stop) broken(r);
    r->p += n;
    return v;
}

json *json_parse(const char *text, size_t len, const char *what) {
    reader r = {text, text + len, what, 0};
    json *v = value(&r);
    if (space(&r)) broken(&r);
    return v;
}

json *json_file(const char *folder, const char *name) {
    char *path;
    if (asprintf(&path, "%s/%s", folder, name) < 0) bare_fail("out of memory", 0, 0);
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 && errno == ENOENT) { free(path); return NULL; }
    if (fd < 0 || fstat(fd, &st) || st.st_size < 1) bare_fail("cannot read %s", (int64_t)path, 0);
    void *text = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (text == MAP_FAILED) bare_fail("cannot map %s", (int64_t)path, 0);
    json *v = json_parse(text, (size_t)st.st_size, path);
    munmap(text, (size_t)st.st_size);
    free(path);
    return v;
}

const json *json_get(const json *o, const char *key) {
    if (!o || o->kind != J_OBJECT) return NULL;
    size_t n = strlen(key);
    for (const json *m = o->child; m; m = m->next) if (m->key_len == n && !memcmp(m->key, key, n)) return m->kind == J_NULL ? NULL : m;
    return NULL;
}
double json_number(const json *o, const char *key, double none) { const json *v = json_get(o, key); return v && v->kind == J_NUMBER ? v->number : none; }
int64_t json_int(const json *o, const char *key, int64_t none) {
    double d = json_number(o, key, (double)none);
    return d >= -0x1p62 && d <= 0x1p62 ? (int64_t)d : none;
}
int json_true(const json *o, const char *key, int none) { const json *v = json_get(o, key); return v && (v->kind == J_TRUE || v->kind == J_FALSE) ? v->kind == J_TRUE : none; }
const char *json_text(const json *o, const char *key) { const json *v = json_get(o, key); return v && v->kind == J_STRING ? v->s : NULL; }
