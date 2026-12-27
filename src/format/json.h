// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// JSON files as a tree: json.c.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { J_NULL, J_FALSE, J_TRUE, J_NUMBER, J_STRING, J_ARRAY, J_OBJECT };
typedef struct json {
    int kind;
    const char *key, *s;            // key: in an object. s: a string, followed by 0
    size_t key_len, len;            // len: of the string, or how many members
    double number;
    struct json *child, *next;
} json;

json *json_parse(const char *text, size_t len, const char *what);       // exits when the text is broken
json *json_file(const char *folder, const char *name);                  // NULL when there is no such file
const json *json_get(const json *o, const char *key);                   // NULL when absent, null, or o is no object
double json_number(const json *o, const char *key, double none);
int64_t json_int(const json *o, const char *key, int64_t none);
int json_true(const json *o, const char *key, int none);
const char *json_text(const json *o, const char *key);                  // NULL when absent
