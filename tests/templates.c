// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Prints what the renderer of src/text/jinja.c makes of a chat template: build/templates FILE.jinja CASE. tests/templates.py compares.
#include "model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define M(role, text) {role, text, sizeof text - 1}
int main(int argc, char **argv) {
    static const chat_message chat[] = {M("system", "Be brief."), M("user", "What is 2+2?"), M("assistant", "4"), M("user", " And 3 * \"3\"?\n")};
    static const struct { int from, n, gen, think; } cases[] = {{1, 1, 1, 0}, {1, 1, 1, 1}, {0, 2, 1, 0}, {1, 3, 1, 0}, {0, 4, 1, 1}, {0, 3, 0, 0}};
    int c = argc > 2 ? atoi(argv[2]) : -1;
    FILE *f = c >= 0 && c < 6 ? fopen(argv[1], "rb") : NULL;
    if (!f) return 2;
    static char tpl[1 << 20];
    size_t n = fread(tpl, 1, sizeof tpl, f), len;
    char err[256], *s = jinja_render_chat(tpl, n, chat + cases[c].from, cases[c].n, cases[c].gen, cases[c].think, "<s>", 3, "</s>", 4, &len, err);
    if (!s) { fprintf(stderr, "%s\n", err); return 1; }
    fwrite(s, 1, len, stdout);
    return 0;
}
