// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// JSON of requests and answers: sjson.c.
#pragma once
#include <stddef.h>

typedef struct {
    char *data;
    size_t len, cap;
} jbuf;
void jb_init(jbuf *b, size_t cap);
void jb_free(jbuf *b);
void jb_put(jbuf *b, const char *s, size_t n);
void jb_str(jbuf *b, const char *s);
void jb_printf(jbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void jb_quoted(jbuf *b, const char *s, size_t n);

enum { SJ_NULL, SJ_FALSE, SJ_TRUE, SJ_NUM, SJ_STR, SJ_ARR, SJ_OBJ };
typedef struct sjson {
    int kind;
    char *key, *s;
    size_t key_len, len;                    // len: of the string, or how many members
    double num;
    const char *raw; size_t raw_len;        // the text it was read from, valid as long as that text
    struct sjson *child, *next;
} sjson;
sjson *sj_parse(const char *buf, size_t len);                               // NULL when the text is broken
void sj_free(sjson *v);
const sjson *sj_get(const sjson *o, const char *k);                         // NULL when absent, null, or o is no object
const char *sj_str(const sjson *o, const char *k, size_t *out_len);
int sj_bool(const sjson *o, const char *k, int def);
double sj_num(const sjson *o, const char *k, double def, int *found);
