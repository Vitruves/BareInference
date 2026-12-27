// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Shared persistent model session (bare conversational & bare server).
#include "session.h"
#include "arch.h"
#include "stream.h"
#include "experts.h"
#include "gguf.h"
#include <mach/mach.h>
#include <mach/task_info.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/sysctl.h>

static int parse_bp4_mode_s(const command *self, const char *s) {
    if (!s) return 0;
    if (!strcmp(s, "4") || !strcmp(s, "exact")) return 0;
    if (!strcmp(s, "3") || !strcmp(s, "h3") || !strcmp(s, "H3")) return 1;
    if (!strcmp(s, "2") || !strcmp(s, "h2") || !strcmp(s, "H2")) return 2;
    if (!strcmp(s, "mix") || !strcmp(s, "mixed")) return 3;
    if (!strcmp(s, "mix2")) return 4;
    cli_wrong(self, "--bp4: expected 4/exact, 3/h3, mix, mix2 or 2/h2 (got '%s')", s);
}

static void *init_tok_thread(void *arg) {
    tokenizer_init((tokenizer *)arg);
    return NULL;
}

static float rng_next(uint64_t *seed, int has_seed) {
    if (!has_seed) return (float)(arc4random() >> 8) * 0x1p-24f;
    uint64_t z = (*seed += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return (float)(z >> 40) * 0x1p-24f;
}

static void s_gpu_forward(bare_session *s, const int32_t *tokens, int64_t n, int64_t pos, int64_t want) {
    int64_t ok = (want == WANT_DIRECT) ? model_forward_gpu_direct(&s->e, tokens, n, pos)
                                       : model_forward_both(&s->e, tokens, n, pos, want);
    if (!ok) bare_fail("the GPU reported an error; try --cpu", 0, 0);
}

static void s_prefill(bare_session *s, const int32_t *tokens, int64_t n, int64_t pos, int track_dots) {
    int direct = s->gpu && model_direct(&s->e);
    int64_t first = direct || model_screen_ready() ? n : n - 1;
    for (int64_t i = 0, b; i < first; i += b) {
        b = !s->gpu ? model_batch(&s->e, first - i) : first - i < GPU_BATCH ? first - i : GPU_BATCH;
        int64_t want = i + b < n ? WANT_NONE : direct ? WANT_DIRECT : WANT_TOP;
        if (s->gpu) s_gpu_forward(s, tokens + i, b, pos + i, want);
        else model_forward(&s->e, tokens + i, b, pos + i, want);
        if (track_dots) cli_prefill_done(i + b);
    }
    if (first == n) return;
    model_screen_wait(&s->e);
    if (s->gpu) s_gpu_forward(s, tokens + first, 1, pos + first, WANT_TOP);
    else model_forward(&s->e, tokens + first, 1, pos + first, WANT_TOP);
    if (track_dots) cli_prefill_done(n);
}

static void s_step(bare_session *s, int32_t token, int64_t pos) {
    if (!s->gpu) { arch_step(&s->e, token, pos); return; }
    int direct = model_direct(&s->e);
    int probe = !s->gpu_only && --s->until_probe == 0;
    int side = probe ? !s->metal : s->metal;
    double t0 = cli_now();
    if (side) s_gpu_forward(s, &token, 1, pos, direct ? WANT_DIRECT : WANT_TOP);
    else      model_forward(&s->e, &token, 1, pos, direct ? WANT_ALL : WANT_TOP);
    double t = cli_now() - t0;
    if (!probe) { s->cost[side] = s->cost[side] ? 0.8 * s->cost[side] + 0.2 * t : t; return; }
    int first = (s->cost[side] == 0.0);
    double ratio = s->cost[s->metal] > 0.0 ? t / s->cost[s->metal] : 1.0;
    s->cost[side] = t;
    if (ratio < 1.0) s->metal = side;
    if (first && ratio >= 1.0 && ratio < 1.35) s->until_probe = 4;
    else s->until_probe = ratio < 1.5 ? 24 : ratio < 32.0 ? (int)(16.0 * ratio) : 512;
}

static void derive_model_name(const char *path, char *out, size_t cap) {
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    snprintf(out, cap, "%s", base);
    size_t n = strlen(out);
    if (n > 5 && !strcmp(out + n - 5, ".gguf")) out[n - 5] = 0;
    else if (n > 5 && !strcmp(out + n - 5, ".bare")) out[n - 5] = 0;
    else if (n > 3 && !strcmp(out + n - 3, ".br")) out[n - 3] = 0;
}

// Dense models use gpu_forward. Extended architectures orchestrate their
// own Metal expert/screen commands inside model_forward, including disk streaming.
int cli_backend(engine *e) {
    if (model_cpu) return 0;
    int dense = model_gpu_init(e);
    if (dense) {
        model_gpu_set_hybrid(!model_gpu_only);
        if (opt.verbose >= 2) model_gpu_stats_enable(1);
    }
    // What was asked for is what runs, or bare says why not. A model of src/arch has Metal for its experts and for the screen of
    // the output: with --gpu that is only an answer when all expert products of a token are there, the screen alone is not the
    // model. With --gcpu both work on whatever they can share, and the words are the same for every model.
    int has_gx = !dense && (a_moe_with_gpu || a_moe_gpu_full || gx_open());
    if (model_gpu_only) {
        if (!dense && !a_moe_gpu_full)
            bare_die("--gpu unavailable for %s: Metal has no kernels for its layers (use --cpu or --gcpu)", ((model *)e->arch)->arch_name);
        if (!dense)
            bare_warn("Metal runs the decode expert projections, CPU handles other layers and some prompt batches");
    } else if (dense || has_gx) {
        if (opt.side == SIDE_MIXED || (!dense && a_moe_decode_gpu))
            bare_warn("CPU and GPU share computations");
        else if (!dense && a_moe_with_gpu)
            bare_warn("GPU handles prompt experts, CPU handles generation experts");
    } else {
        const char *lacks = model_gpu_lacks(e);
        if (opt.side == SIDE_MIXED) bare_die("--gcpu unavailable for %s on this device", ((model *)e->arch)->arch_name);
        if (lacks) bare_warn("%s run on the CPU", lacks);
        else bare_warn("Metal is unavailable, running on the CPU");
    }
    return dense;
}

const char *cli_backend_name(int gpu) {
    if (gpu) return model_gpu_only ? "Metal GPU" : "Metal GPU + AMX";
    if (!model_cpu && (a_moe_with_gpu || a_moe_gpu_full || gx_open()))
        return model_gpu_only ? "Metal experts" : "CPU + Metal experts";
    return "CPU NEON + AMX";
}

void bare_session_init(bare_session *s, const command *self, const char *path) {
    memset(s, 0, sizeof *s);
    s->metal = 1;
    s->until_probe = 4;
    s->n_ctx = opt.context;
    s->gpu_only = opt.side == SIDE_GPU;
    int cpu = opt.side == SIDE_CPU;
    int want_spec = opt.spec || opt.draft_model != NULL;
    int req_bp4 = parse_bp4_mode_s(self, opt.bp4_mode);
    int64_t threads = opt.threads ? opt.threads : cli_cores(0);

    if (!cli_cpu_ok()) bare_fail(CPU_NOT_OK, 0, 0);

    derive_model_name(path, s->model_name, sizeof s->model_name);
    bare_log(1, "loading %s (ctx %lld, threads %lld, side %s)", path, s->n_ctx, threads, cpu ? "cpu" : s->gpu_only ? "gpu" : "gcpu");

    double t0 = cli_now();
    cli_load_start(cpu, want_spec);
    model_no_fetch = 0;
    model_cpu = cpu;
    model_gpu_only = opt.side == SIDE_GPU;
    model_background = !cpu && !want_spec;
    model_memory = (int64_t)((double)opt.memory * 1e9);
    model_mtp = opt.mtp && !want_spec && (self->id & RUN);
    model_load(&s->e, &s->t, path, s->n_ctx, threads, opt.fast);
    cli_load_stage(0.25);
    s->m = (model *)s->e.arch;

    pthread_t words;
    int beside = !pthread_create(&words, NULL, init_tok_thread, &s->t);
    s->gpu = cli_backend(&s->e);
    cli_load_stage(want_spec ? 0.45 : 0.65);
    if (!s->gpu) {
        bare_fetch_wait();
        model_screen_wait(&s->e);
        model_cpu_init(&s->e);
        model_amx_init(&s->e);
    }
    cli_load_stage(want_spec ? 0.50 : 0.80);
    if (beside) pthread_join(words, NULL);
    else tokenizer_init(&s->t);
    model_setup_chat(s->m, &s->t, NULL, 0);
    cli_load_stage(want_spec ? 0.55 : 0.88);

    if (want_spec)
        s->sc = spec_init_ex(&s->e, s->gpu, (int)opt.draft, (int)opt.spec_topm, opt.draft_model);
    cli_load_stage(0.93);

    int bp4_want = req_bp4;
    if (!bp4_want && opt.fast && !want_spec && s->e.n_layer > 0 && s->m->layers[0].types[MB_GATE] == TYPE_BP4)
        bp4_want = 1;
    if (bp4_want > 0 && !want_spec && s->e.n_layer > 0 && s->m->layers[0].types[MB_GATE] == TYPE_BP4) {
        bare_set_bp4_mode(bp4_want);
        if (s->gpu) model_gpu_set_bp4_mode(bp4_want);
        s->bp4_active_mode = bp4_want;
    } else if (opt.fast && !opt.spec && opt.draft_model && s->gpu) {
        bare_set_bp4_mode(1);
    }

    bare_fetch_wait();
    if (s->gpu) {
        model_gpu_ensure_wired();
        model_gpu_kernels_wait();
        int direct = !s->e.screen && model_direct(&s->e);
        if (!direct) {
            screen_urgent = 1;
            model_screen_wait(&s->e);
        }
    }
    s->load_s = cli_now() - t0;

    s->min_window = s->n_ctx;
    for (int64_t l = 0; l < s->e.n_layer; l++) {
        const mlayer *ml = &s->m->layers[l];
        if (ml->kind == LAYER_ATTN && ml->window > 0 && ml->window < s->min_window)
            s->min_window = ml->window;
    }

    s->cached_tokens = malloc((size_t)(s->n_ctx + 16) * sizeof *s->cached_tokens);
    s->stop = calloc((size_t)s->t.n_tokens, 1);
    s->used = calloc((size_t)s->t.n_tokens, 1);
    s->seen = malloc((size_t)(s->n_ctx + 16) * sizeof *s->seen);
    s->hist = malloc((size_t)(s->n_ctx + 16) * sizeof *s->hist);
    s->pen_mark = calloc((size_t)s->t.n_tokens, sizeof *s->pen_mark);
    if (!s->cached_tokens || !s->stop || !s->used || !s->seen || !s->hist || !s->pen_mark)
        bare_fail("out of memory", 0, 0);
    model_stops(s->m, &s->t, s->stop);

    sampling def = bare_session_default_sampling(s, opt.think);
    s->e.fix->rank = (def.temp <= 0.0f) ? 1 : (def.top_k > 1 ? def.top_k : 1);

    if (opt.warmup) {
        cli_load_stage(0.95);
        bare_session_warmup(s);
    }
    cli_load_stop();

    if (opt.bp4_mode && (s->e.n_layer == 0 || s->m->layers[0].types[MB_GATE] != TYPE_BP4))
        bare_warn("--bp4 ignored: model is not in BP4 format (convert with 'bare convert MODEL --bp4')");
    bare_log(1, "session %s: %s, %lld layers, embd %lld, vocab %lld, weights %s, %s (load %.0f ms)",
             s->model_name, s->m->arch_name, s->e.n_layer, s->e.n_embd, s->e.n_vocab,
             bare_session_weight_fmt(s), bare_session_backend_name(s), s->load_s * 1e3);
}

void bare_session_warmup(bare_session *s) {
    double t0 = cli_now();
    int direct = s->gpu && !s->e.screen && model_direct(&s->e);
    int64_t want = direct ? WANT_DIRECT : WANT_TOP;
    int32_t dummy[32];
    int32_t tok = s->e.n_vocab > 1 ? 1 : 0;
    for (int i = 0; i < 32; i++) dummy[i] = tok;
    int64_t wb = s->e.n_ctx > 48 ? 32 : (s->e.n_ctx > 20 ? 16 : (s->e.n_ctx > 4 ? s->e.n_ctx - 4 : 1));
    if (s->gpu) s_gpu_forward(s, dummy, wb, 0, want);
    else model_forward(&s->e, dummy, wb, 0, WANT_TOP);
    for (int64_t i = 0; i < 8 && wb + i < s->e.n_ctx; i++) {
        if (s->gpu) s_gpu_forward(s, &tok, 1, wb + i, want);
        else model_forward(&s->e, &tok, 1, wb + i, WANT_TOP);
    }
    if (s->sc) spec_warmup(s->sc);
    s->cached_len = 0;
    s->warmup_s = cli_now() - t0;
}

void bare_session_reset_kv(bare_session *s) {
    s->cached_len = 0;
}

sampling bare_session_default_sampling(const bare_session *s, int think) {
    sampling how = model_sampling(s->m, think);
    if (opt.temp >= 0.0f) how.temp = opt.temp;
    if (opt.top_p > 0.0f) how.top_p = opt.top_p;
    if (opt.top_k == 0) how.top_k = TOP_K_MAX;
    else if (opt.top_k > 0) how.top_k = (int32_t)opt.top_k;
    if (opt.min_p >= 0.0f) how.min_p = opt.min_p;
    if (opt.presence < 1e8f) how.presence = opt.presence;
    if (opt.repeat > 0.0f) how.repeat_penalty = opt.repeat;
    if (opt.repeat_last >= -1) how.repeat_last_n = (int32_t)opt.repeat_last;
    if (opt.freq < 1e8f) how.freq_penalty = opt.freq;
    return how;
}

const char *bare_session_backend_name(const bare_session *s) {
    return cli_backend_name(s->gpu);
}

const char *bare_session_weight_fmt(const bare_session *s) {
    if (s->e.n_layer <= 0) return "?";
    return cli_type(s->m->layers[0].types[MB_GATE]);
}

// Compute how many bytes at the end of buf[0..len-1] belong to an incomplete UTF-8 sequence.
static size_t utf8_incomplete_tail(const uint8_t *buf, size_t len) {
    if (!len || buf[len - 1] < 0x80) return 0;
    size_t back = len < 4 ? len : 4;
    for (size_t k = 1; k <= back; k++) {
        uint8_t b = buf[len - k];
        if ((b & 0xC0) == 0x80) continue;           // continuation byte
        size_t need = 1;
        if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        return k < need ? k : 0;
    }
    return 0;
}

static int flush_utf8(char *ubuf, size_t *ulen, int utf8_safe, int final, bare_emit_fn emit, void *ctx) {
    if (!*ulen) return 0;
    size_t hold = (utf8_safe && !final) ? utf8_incomplete_tail((const uint8_t *)ubuf, *ulen) : 0;
    size_t send = *ulen - hold;
    if (send > 0) {
        if (emit(ubuf, send, ctx) != 0) { *ulen = 0; return 1; }
        if (hold > 0) memmove(ubuf, ubuf + send, hold);
        *ulen = hold;
    }
    return 0;
}

// RNG shim for spec_step (uses thread-local/static active RNG seed inside bare_session_generate).
static uint64_t *spec_rng_seed;
static int spec_rng_has;
static float spec_rng_cb(void) { return rng_next(spec_rng_seed, spec_rng_has); }

int bare_session_generate(bare_session *s, const int32_t *prompt_tokens, int64_t n_prompt,
                          const bare_gen_params *gp, bare_emit_fn emit, void *emit_ctx,
                          bare_gen_result *res) {
    if (res) {
        res->prompt_tokens = n_prompt;
        res->cache_hit_tokens = 0;
        res->generated_tokens = 0;
        res->prefill_s = 0.0;
        res->ttft_s = 0.0;
        res->decode_s = 0.0;
        res->finish_reason = "stop";
        res->gen_tokens_len = 0;
    }
    if (n_prompt <= 0) return -1;
    if (n_prompt >= s->n_ctx) return -2;

    sampling how = gp->how;
    s->e.fix->rank = (how.temp <= 0.0f) ? 1 : (how.top_k > 1 ? how.top_k : 1);
    int64_t max_tok = gp->max_tokens > 0 ? gp->max_tokens : opt.tokens;
    uint64_t seed = gp->seed;
    int has_seed = gp->has_seed;

    // Determine exact reusable KV cache prefix
    int64_t common = 0;
    int64_t lim = s->cached_len < n_prompt ? s->cached_len : n_prompt;
    while (common < lim && s->cached_tokens[common] == prompt_tokens[common]) common++;

    int64_t reuse = 0;
    if (!s->sc) {
        if (common == s->cached_len && s->cached_len > 0 && s->cached_len < n_prompt) {
            // Exact monotonic continuation: valid for ALL models including GDN (Qwen3.5) and SWA (Gemma 4)!
            reuse = s->cached_len;
        } else if (s->m->n_rec == 0 && !(s->m->ext && s->m->ext->recurrent) && s->cached_len <= s->min_window && common > 0) {
            // Pure attention without ring-buffer wrap: safe prefix rollback!
            reuse = common < n_prompt ? common : n_prompt - 1;
        }
    }
    if (res) res->cache_hit_tokens = reuse;
    bare_log(2, "generate: prompt %lld tok (cached %lld, new %lld), max %lld, temp %.2f, top_p %.2f, top_k %d",
             n_prompt, reuse, n_prompt - reuse, max_tok, how.temp, how.top_p, how.top_k);

    double t0 = cli_now();
    double t_pre0 = t0;
    if (gp->prefill_dots) cli_prefill_start(n_prompt - reuse, s->gpu);
    s_prefill(s, prompt_tokens + reuse, n_prompt - reuse, reuse, gp->prefill_dots);
    if (s->sc) spec_calibrate(s->sc, prompt_tokens, n_prompt);
    if (gp->prefill_dots) cli_load_stop();
    double t_pre = cli_now() - t0;
    if (res) res->prefill_s = t_pre;

    memcpy(s->cached_tokens, prompt_tokens, (size_t)n_prompt * sizeof *prompt_tokens);
    s->cached_len = s->sc ? 0 : n_prompt;

    // Reset per-generation sampling tracking (only clear used[] slots touched previously or full memset once)
    memset(s->used, 0, (size_t)s->t.n_tokens);
    memcpy(s->hist, prompt_tokens, (size_t)n_prompt * sizeof *prompt_tokens);
    int64_t n_seen = 0, n_hist = n_prompt, made = 0;
    int use_pen = (how.repeat_penalty > 0.0f && how.repeat_penalty != 1.0f) || how.freq_penalty != 0.0f;

    size_t stop_lens[MAX_STOPS], max_stop = 0;
    int n_stops = gp->n_stops > MAX_STOPS ? MAX_STOPS : gp->n_stops;
    for (int i = 0; i < n_stops; i++) {
        stop_lens[i] = strlen(gp->stops[i]);
        if (stop_lens[i] > max_stop) max_stop = stop_lens[i];
    }

    size_t pcap = max_stop + 2048, plen = 0;
    char *pend = n_stops ? malloc(pcap) : NULL;
    if (n_stops && !pend) bare_fail("out of memory", 0, 0);
    char ubuf[2048];
    size_t ulen = 0;
    const char *reason = "stop";

    #define PUSH_BYTES(ptr, cnt, stop_lbl) do { \
        const char *_p = (ptr); size_t _c = (cnt); \
        while (_c > 0) { \
            size_t _room = sizeof ubuf - ulen; \
            size_t _take = _c < _room ? _c : _room; \
            memcpy(ubuf + ulen, _p, _take); \
            ulen += _take; _p += _take; _c -= _take; \
            if (flush_utf8(ubuf, &ulen, gp->utf8_safe, 0, emit, emit_ctx)) { reason = "abort"; goto stop_lbl; } \
        } \
    } while (0)

    #define EMIT_TOK(tok_id, stop_lbl) do { \
        if (res && res->gen_tokens && res->gen_tokens_len < res->gen_tokens_cap) \
            res->gen_tokens[res->gen_tokens_len++] = (tok_id); \
        char _tb[1024]; \
        size_t _nb = detokenize(&s->t, (tok_id), _tb, sizeof _tb); \
        if (!n_stops) { \
            PUSH_BYTES(_tb, _nb, stop_lbl); \
        } else { \
            if (plen + _nb > pcap) { \
                pcap = (plen + _nb) * 2; \
                pend = realloc(pend, pcap); \
                if (!pend) bare_fail("out of memory", 0, 0); \
            } \
            memcpy(pend + plen, _tb, _nb); \
            plen += _nb; \
            size_t _hit = plen + 1; \
            for (int _si = 0; _si < n_stops; _si++) { \
                if (!stop_lens[_si]) continue; \
                char *_sp = memmem(pend, plen, gp->stops[_si], stop_lens[_si]); \
                if (_sp && (size_t)(_sp - pend) < _hit) _hit = (size_t)(_sp - pend); \
            } \
            if (_hit <= plen) { \
                if (_hit > 0) PUSH_BYTES(pend, _hit, stop_lbl); \
                plen = 0; \
                reason = "stop"; \
                goto stop_lbl; \
            } \
            if (plen >= max_stop) { \
                size_t _safe = plen - (max_stop - 1); \
                PUSH_BYTES(pend, _safe, stop_lbl); \
                memmove(pend, pend + _safe, plen - _safe); \
                plen -= _safe; \
            } \
        } \
    } while (0)

    t0 = cli_now();
    double t_first = 0.0;
    if (!s->sc) {
        for (int64_t pos = n_prompt;; pos++) {
            if (gp->should_stop && gp->should_stop(emit_ctx)) { reason = "abort"; break; }
            if (use_pen) {
                if (++s->pen_stamp == 0) { memset(s->pen_mark, 0, (size_t)s->t.n_tokens * sizeof *s->pen_mark); s->pen_stamp = 1; }
                bare_penalties(&s->e, &how, s->hist, n_hist, s->pen_mark, s->pen_stamp);
            }
            int32_t id = bare_sample(&s->e, &how, s->seen, n_seen, rng_next(&seed, has_seed));
            if (s->stop[id]) {
                if (t_first == 0.0) t_first = cli_now();
                reason = "stop";
                break;
            }
            if (!s->used[id]) { s->used[id] = 1; s->seen[n_seen++] = id; }
            if (n_hist < s->n_ctx + 16) s->hist[n_hist++] = id;
            EMIT_TOK(id, done_gen);
            if (made == 0) t_first = cli_now();
            if (++made >= max_tok) { reason = "length"; break; }
            if (pos + 1 >= s->n_ctx) { reason = "length"; break; }
            s_step(s, id, pos);
            s->cached_tokens[pos] = id;
            s->cached_len = pos + 1;
        }
    } else {
        spec_rng_seed = &seed;
        spec_rng_has = has_seed;
        if (use_pen) {
            if (++s->pen_stamp == 0) { memset(s->pen_mark, 0, (size_t)s->t.n_tokens * sizeof *s->pen_mark); s->pen_stamp = 1; }
            bare_penalties(&s->e, &how, s->hist, n_hist, s->pen_mark, s->pen_stamp);
        }
        int32_t cur = bare_sample(&s->e, &how, s->seen, n_seen, rng_next(&seed, has_seed));
        if (!s->stop[cur]) {
            if (!s->used[cur]) { s->used[cur] = 1; s->seen[n_seen++] = cur; }
            if (n_hist < s->n_ctx + 16) s->hist[n_hist++] = cur;
            EMIT_TOK(cur, done_gen);
            t_first = cli_now();
            made++;
            for (int64_t pos = n_prompt; made < max_tok && pos < s->n_ctx; ) {
                if (gp->should_stop && gp->should_stop(emit_ctx)) { reason = "abort"; break; }
                int32_t batch_out[SPEC_DRAFT_MAX + 1];
                int hit_stop = 0;
                int rem = (int)(max_tok - made);
                int got = spec_step(s->sc, cur, pos, rem, &how, s->stop,
                                    s->used, s->seen, &n_seen, s->hist, &n_hist, s->n_ctx + 16,
                                    s->pen_mark, &s->pen_stamp, use_pen, spec_rng_cb,
                                    batch_out, &hit_stop);
                for (int k = 0; k < got; k++) {
                    EMIT_TOK(batch_out[k], done_gen);
                    made++;
                }
                if (hit_stop) { reason = "stop"; break; }
                if (got <= 0 || made >= max_tok) { reason = "length"; break; }
                cur = batch_out[got - 1];
                pos += got;
            }
        } else {
            t_first = cli_now();
        }
        s->cached_len = 0;
    }

done_gen:
    if (t_first == 0.0) t_first = cli_now();
    if (strcmp(reason, "abort") != 0) {
        if (plen > 0) PUSH_BYTES(pend, plen, after_flush);
    after_flush:
        if (strcmp(reason, "abort") != 0) flush_utf8(ubuf, &ulen, gp->utf8_safe, 1, emit, emit_ctx);
    }
    #undef PUSH_BYTES
    #undef EMIT_TOK
    free(pend);

    double t_dec = cli_now() - t0;
    double t_ttft = t_first - t_pre0;
    bare_log(3, "generate done: %lld tok, finish=%s, ttft=%.1f ms, prefill=%.1f ms, decode=%.1f ms, kv_cached=%lld",
             made, reason, t_ttft * 1e3, t_pre * 1e3, t_dec * 1e3, s->cached_len);
    if (res) {
        res->generated_tokens = made;
        res->ttft_s = t_ttft;
        res->decode_s = t_dec;
        res->finish_reason = reason;
    }
    return 0;
}

static const char *fmt_ram_s(uint64_t bytes, char *buf, size_t cap) {
    double b = (double)bytes;
    if (b >= 1073741824.0) snprintf(buf, cap, "%.2f GiB", b / 1073741824.0);
    else snprintf(buf, cap, "%.0f MiB", b / 1048576.0);
    return buf;
}

void bare_session_print_stats(const bare_session *s, double wall_s, double cpu_s, double gpu_s,
                              int64_t steps, int64_t avg_pos, int is_spec) {
    (void)steps; (void)avg_pos; (void)is_spec;
    struct rusage ru;
    uint64_t max_rss = (getrusage(RUSAGE_SELF, &ru) == 0) ? (uint64_t)ru.ru_maxrss : 0;
    task_vm_info_data_t vm;
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    uint64_t phys = (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &cnt) == KERN_SUCCESS)
                    ? (uint64_t)vm.ledger_phys_footprint_peak : 0;
    uint64_t gpu_alloc = s->gpu ? model_gpu_alloc_bytes() : 0;
    uint64_t ram_max = max_rss > gpu_alloc ? max_rss : gpu_alloc;
    char s_ram[32], s_phys[32], s_gpu[32];
    fmt_ram_s(ram_max, s_ram, sizeof s_ram);
    fmt_ram_s(phys, s_phys, sizeof s_phys);
    int32_t ncpu = 0; size_t sz = sizeof ncpu;
    if (sysctlbyname("hw.ncpu", &ncpu, &sz, NULL, 0) != 0 || ncpu <= 0) ncpu = (int32_t)(cli_cores(0) + cli_cores(1));
    double cores_used = wall_s > 0.0 ? cpu_s / wall_s : 0.0;
    double cpu_pct = ncpu > 0 ? 100.0 * cores_used / (double)ncpu : 0.0;
    if (cpu_pct < 0.0) cpu_pct = 0.0;
    if (cpu_pct > 100.0) cpu_pct = 100.0;
    double gpu_pct = wall_s > 0.0 ? 100.0 * gpu_s / wall_s : 0.0;
    if (gpu_pct < 0.0) gpu_pct = 0.0;
    if (gpu_pct > 100.0) gpu_pct = 100.0;
    const char *D = bare_ansi_dim(stderr), *R = bare_ansi_reset(stderr);
    arch_guesses(&s->e, D, R);
    if (gpu_alloc > 0) {
        fmt_ram_s(gpu_alloc, s_gpu, sizeof s_gpu);
        fprintf(stderr, "%s[stats  | RAM max %s (priv %s, metal %s) | CPU %.1f%% (%.1f/%dc) | GPU %.1f%%]%s\n",
                D, s_ram, s_phys, s_gpu, cpu_pct, cores_used, ncpu, gpu_pct, R);
    } else {
        fprintf(stderr, "%s[stats  | RAM max %s (priv %s) | CPU %.1f%% (%.1f/%dc)]%s\n",
                D, s_ram, s_phys, cpu_pct, cores_used, ncpu, R);
    }
}
