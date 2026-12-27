// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Shared persistent model session for bare conversational and bare server:
// loads once, wires Metal/pipelines/screen, maintains exact KV prefix cache across turns/requests.
#pragma once
#include "cli.h"
#include "spec.h"
#include <stdint.h>

typedef struct {
    engine e;
    tokenizer t;
    model *m;
    spec_ctx *sc;
    int gpu;
    int gpu_only;
    int metal;
    int bp4_active_mode;
    int until_probe;
    double cost[2];
    int64_t n_ctx;
    int64_t min_window;
    char model_name[256];
    double load_s;
    double warmup_s;

    // Exact KV cache mirror (invariant: cached_tokens[0..cached_len-1] are currently in KV/GDN state)
    int32_t *cached_tokens;
    int64_t cached_len;

    // Reusable per-session scratch (zero per-request allocations)
    uint8_t *stop;
    uint8_t *used;
    int32_t *seen;
    int32_t *hist;
    uint32_t *pen_mark;
    uint32_t pen_stamp;
} bare_session;

typedef struct {
    sampling how;
    int64_t max_tokens;
    const char *const *stops;
    int n_stops;
    uint64_t seed;
    int has_seed;
    int utf8_safe;                          // buffer incomplete trailing UTF-8 bytes (required for JSON SSE)
    int prefill_dots;                       // show accelerating dots on stderr TTY during prompt prefill
    int (*should_stop)(void *ctx);          // optional cancellation check (Ctrl-C / client disconnect)
} bare_gen_params;

typedef struct {
    int64_t prompt_tokens;
    int64_t cache_hit_tokens;
    int64_t generated_tokens;
    double prefill_s;
    double ttft_s;
    double decode_s;
    const char *finish_reason;              // "stop", "length", "abort"
    int32_t *gen_tokens;                    // optional caller-provided buffer [max_tokens]
    int64_t gen_tokens_cap;
    int64_t gen_tokens_len;
} bare_gen_result;

// Emit callback: return 0 to continue, non-zero to abort generation immediately.
typedef int (*bare_emit_fn)(const char *bytes, size_t len, void *ctx);

void bare_session_init(bare_session *s, const command *self, const char *path);
void bare_session_warmup(bare_session *s);
void bare_session_reset_kv(bare_session *s);
sampling bare_session_default_sampling(const bare_session *s, int think);
const char *bare_session_backend_name(const bare_session *s);
const char *bare_session_weight_fmt(const bare_session *s);
void bare_session_print_stats(const bare_session *s, double wall_s, double cpu_s, double gpu_s,
                              int64_t steps, int64_t avg_pos, int is_spec);

// Returns 0 on success, -1 on empty prompt, -2 if prompt exceeds context.
int bare_session_generate(bare_session *s, const int32_t *prompt_tokens, int64_t n_prompt,
                          const bare_gen_params *gp, bare_emit_fn emit, void *emit_ctx,
                          bare_gen_result *res);
