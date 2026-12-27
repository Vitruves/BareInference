// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// bare: one universal engine runs Qwen3, Qwen3.5, Gemma 4, Llama, Qwen2, Mistral, Gemma 2/3, Phi-3, ... from GGUF files in
// all GGML formats, or from .bare files. The commands are in src/cli.
#include "cli.h"
#include "gfile.h"
#include <string.h>

static int add_v_cluster(const char *s) {
    if (s[0] != '-' || s[1] != 'v') return 0;
    int n = 0;
    for (const char *p = s + 1; *p; p++) {
        if (*p != 'v') return 0;
        n++;
    }
    opt.verbose += n;
    if (opt.verbose > 3) opt.verbose = 3;
    return 1;
}

int main(int argc, char **argv) {
    int i = 1, want_help = 0;
    while (i < argc) {
        const char *a = argv[i];
        if (!strcmp(a, "-V") || !strcmp(a, "--version")) { opt.version = 1; i++; continue; }
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { want_help = 1; i++; continue; }
        if (!strcmp(a, "--verbose")) { if (opt.verbose < 3) opt.verbose++; i++; continue; }
        if (add_v_cluster(a)) { i++; continue; }
        break;
    }
    if (opt.version) {
        // Also pick up trailing -v/-vv/-vvv after -V (e.g. "bare -V -v")
        for (; i < argc; i++) {
            if (!strcmp(argv[i], "--verbose")) { if (opt.verbose < 3) opt.verbose++; }
            else add_v_cluster(argv[i]);
        }
        cli_version(stdout);
        return 0;
    }
    if (want_help) {
        if (i < argc) return cmd_help(1, argv + i);
        cli_usage(NULL, stdout);
        return 0;
    }
    if (i >= argc) { cli_usage(NULL, stderr); return 2; }

    const char *name = argv[i];
    const command *c = cli_command(name);
    if (!c) {
        const char *hint = cli_suggest_command(name);
        if (hint) cli_wrong(NULL, "unknown command '%s' (did you mean '%s'?)", name, hint);
        cli_wrong(NULL, "unknown command '%s' (run 'bare help' to list commands)", name);
    }
    char *arg[MAX_ARGS];
    int n = cli_parse(c, argc - i - 1, argv + i + 1, arg);
    if (opt.version) { cli_version(stdout); return 0; }
    if (opt.help) { cli_usage(c, stdout); return 0; }
    return c->run(n, arg);
}
