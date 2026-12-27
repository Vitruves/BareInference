// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// bare infere: loads a model, reads the prompt and generates.
#include "cli.h"
#include "arch.h"
#include "stream.h"
#include "experts.h"
#include "gguf.h"
#include "spec.h"
#include <mach/mach.h>
#include <mach/task_info.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <time.h>

static int gpu;                        // GPU path ready
static int metal = 1;                  // side in use
static double cost[2];                 // seconds per generated token: NEON, Metal
static int until_probe = 4;
static int gpu_only;                   // --gpu
static int bp4_active_mode;            // 0=exact 4b, 1=H3 3.5b, 2=H2 2.5b, 3=mix, 4=mix2

static int parse_bp4_mode(const command *self, const char *s) {
    if (!s) return 0;
    if (!strcmp(s, "4") || !strcmp(s, "exact")) return 0;
    if (!strcmp(s, "3") || !strcmp(s, "h3") || !strcmp(s, "H3")) return 1;
    if (!strcmp(s, "2") || !strcmp(s, "h2") || !strcmp(s, "H2")) return 2;
    if (!strcmp(s, "mix") || !strcmp(s, "mixed")) return 3;
    if (!strcmp(s, "mix2")) return 4;
    cli_wrong(self, "--bp4: expected 4/exact, 3/h3, mix, mix2 or 2/h2 (got '%s')", s);
}

static double cpu_time_now(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec * 1e-6 +
           (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec * 1e-6;
}

static int64_t total_cpu_cores(void) {
    int32_t n = 0; size_t sz = sizeof n;
    if (sysctlbyname("hw.ncpu", &n, &sz, NULL, 0) == 0 && n > 0) return n;
    return cli_cores(0) + cli_cores(1);
}

static void mem_peak_stats(uint64_t *max_rss, uint64_t *phys_peak, uint64_t *gpu_alloc) {
    struct rusage ru;
    *max_rss = (getrusage(RUSAGE_SELF, &ru) == 0) ? (uint64_t)ru.ru_maxrss : 0;
    task_vm_info_data_t vm;
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    *phys_peak = (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &cnt) == KERN_SUCCESS)
                 ? (uint64_t)vm.ledger_phys_footprint_peak : 0;
    *gpu_alloc = gpu ? model_gpu_alloc_bytes() : 0;
}

static const char *fmt_ram(uint64_t bytes, char *buf, size_t cap) {
    double b = (double)bytes;
    if (b >= 1073741824.0) snprintf(buf, cap, "%.2f GiB", b / 1073741824.0);
    else snprintf(buf, cap, "%.0f MiB", b / 1048576.0);
    return buf;
}

static const char *fmt_dec_bytes(double bytes, char *buf, size_t cap) {
    if (bytes >= 1e9) snprintf(buf, cap, "%.2f GB", bytes / 1e9);
    else snprintf(buf, cap, "%.0f MB", bytes / 1e6);
    return buf;
}

static double mat_decode_bytes(int type, int64_t rows, int64_t cols, int use_w4,
                               int bp4_mode, int64_t layer, int64_t n_layer, int slot) {
    if (rows <= 0 || cols <= 0) return 0.0;
    if (use_w4) return (double)(((rows + 7) / 8) * (cols / 32) * W4_BLOCK);
    int64_t phys_rows = (type >= TYPE_B4 && type != TYPE_MXFP4) ? ((rows + 31) & ~31ll) : rows;
    double bytes = (double)bare_type_row_bytes(type, cols) * (double)phys_rows;
    if (type == TYPE_BP4 && bp4_mode > 0) {
        int eff = bp4_mode;
        if (bp4_mode == 3) eff = (layer == 0 || layer == n_layer - 1 || slot == MB_O || slot == MB_DOWN) ? 1 : 2;
        else if (bp4_mode == 4) eff = (layer == 0 || layer == n_layer - 1 || slot == MB_O) ? 1 : 2;
        if (eff == 1) bytes *= (448.0 / 576.0);
        else if (eff == 2) bytes *= (320.0 / 576.0);
    }
    return bytes;
}

double cli_step_bytes(const engine *e, int64_t avg_pos) {
    const model *m = (const model *)e->arch;
    int use_w4 = (e->layers4 != NULL && opt.fast);
    if (m->ext) return arch_step_bytes(m->ext);
    int64_t embd = e->n_embd, nl = e->n_layer;
    double total = 0.0;
    for (int64_t l = 0; l < nl; l++) {
        const mlayer *ml = &m->layers[l];
        total += mat_decode_bytes(ml->types[MB_GATE], ml->ff, embd, use_w4, bp4_active_mode, l, nl, MB_GATE);
        total += mat_decode_bytes(ml->types[MB_UP],   ml->ff, embd, use_w4, bp4_active_mode, l, nl, MB_UP);
        total += mat_decode_bytes(ml->types[MB_DOWN], embd, ml->ff, use_w4, bp4_active_mode, l, nl, MB_DOWN);
        if (ml->kind == LAYER_GDN) {
            total += mat_decode_bytes(ml->types[MB_Q],        m->gdn_ch,    embd,         use_w4, bp4_active_mode, l, nl, MB_Q);
            total += mat_decode_bytes(ml->types[MB_K],        m->gdn_inner, embd,         use_w4, bp4_active_mode, l, nl, MB_K);
            total += mat_decode_bytes(ml->types[MB_V],        m->gdn_vh,    embd,         use_w4, bp4_active_mode, l, nl, MB_V);
            total += mat_decode_bytes(ml->types[MB_PLE_GATE], m->gdn_vh,    embd,         use_w4, bp4_active_mode, l, nl, MB_PLE_GATE);
            total += mat_decode_bytes(ml->types[MB_O],        embd,         m->gdn_inner, use_w4, bp4_active_mode, l, nl, MB_O);
            // Recurrent delta-net state: read + write [gdn_vh][128][128] fp32
            total += (double)(2 * m->gdn_vh * GDN_DIM * GDN_DIM * 4);
        } else {
            int64_t qd = ml->n_head * ml->head, kvd = ml->n_kv * ml->head;
            int64_t q_rows = (ml->flags & MLF_ATTN_GATE) ? 2 * qd : qd;
            total += mat_decode_bytes(ml->types[MB_Q], q_rows, embd, use_w4, bp4_active_mode, l, nl, MB_Q);
            if (ml->own) {
                total += mat_decode_bytes(ml->types[MB_K], kvd, embd, use_w4, bp4_active_mode, l, nl, MB_K);
                if (!(ml->flags & MLF_K_IS_V))
                    total += mat_decode_bytes(ml->types[MB_V], kvd, embd, use_w4, bp4_active_mode, l, nl, MB_V);
                int64_t vis = avg_pos > ml->window ? ml->window : (avg_pos > 1 ? avg_pos : 1);
                total += (double)(2 * vis * kvd * 2); // FP16 K + V cache read
            }
            total += mat_decode_bytes(ml->types[MB_O], embd, qd, use_w4, bp4_active_mode, l, nl, MB_O);
        }
        if (m->ple > 0) {
            total += mat_decode_bytes(ml->types[MB_PLE_GATE], m->ple, embd, use_w4, bp4_active_mode, l, nl, MB_PLE_GATE);
            total += mat_decode_bytes(ml->types[MB_PLE_PROJ], embd, m->ple, use_w4, bp4_active_mode, l, nl, MB_PLE_PROJ);
        }
    }
    // Output head: 2-bit / 4-bit screen + fix columns + shortlist, or full output.weight in direct mode
    int64_t out_rb = bare_type_row_bytes(e->out_type, embd);
    if (e->screen && !(gpu && model_direct(e))) {
        double scr_rb = (m->screen_bits == 2) ? ((double)(embd * 4 + 64) / 16.0)
                                              : ((double)(embd / 32 * W4_BLOCK) / 8.0);
        int64_t v_pad = (e->n_vocab + 63) & ~63ll;
        total += (double)v_pad * scr_rb;
        total += (double)e->n_vocab * (double)(SCREEN_COLS * 2);
        int64_t top_rows = e->n_vocab < 128 ? e->n_vocab : 128;
        total += (double)top_rows * (double)out_rb;
    } else {
        total += (double)out_rb * (double)e->n_vocab;
    }
    return total;
}

static struct { int64_t read; double wait; } prompt_disk;            // experts read from the disk for the prompt

static void print_stats(const engine *e, double wall_s, double cpu_s, double gpu_s,
                        int64_t steps, int64_t avg_pos, int is_spec) {
    uint64_t max_rss = 0, phys_peak = 0, gpu_alloc = 0;
    mem_peak_stats(&max_rss, &phys_peak, &gpu_alloc);
    uint64_t ram_max = max_rss > gpu_alloc ? max_rss : gpu_alloc;
    char s_ram[32], s_phys[32], s_gpu[32], s_tok[32];
    fmt_ram(ram_max, s_ram, sizeof s_ram);
    fmt_ram(phys_peak, s_phys, sizeof s_phys);
    const char *D = bare_ansi_dim(stderr), *R = bare_ansi_reset(stderr);
    if (((const model *)e->arch)->ext) {
        double share, wait, plan, busy, per = steps > 0 ? (double)steps : 1; int64_t read;
        a_stream_stats(&share, &read); a_stream_times(&wait, &plan, &busy);
        if (read) fprintf(stderr, "%s[experts| %.0f %% of the choices were in memory | prompt: %.1f GB read, %.1f s of waiting | then per token %.0f MB, %.0f ms]%s\n",
                          D, share * 100, (double)prompt_disk.read * 1e-9, prompt_disk.wait,
                          (double)(read - prompt_disk.read) * 1e-6 / per, (wait - prompt_disk.wait) * 1e3 / per, R);
        arch_guesses(e, D, R);
    }
    double b_step = cli_step_bytes(e, avg_pos);
    fmt_dec_bytes(b_step, s_tok, sizeof s_tok);
    double bw_gbs = (wall_s > 0.0 && steps > 0) ? (b_step * (double)steps) / wall_s / 1e9 : 0.0;
    int64_t ncpu = total_cpu_cores();
    double cores_used = wall_s > 0.0 ? cpu_s / wall_s : 0.0;
    double cpu_pct = (ncpu > 0) ? (100.0 * cores_used / (double)ncpu) : 0.0;
    if (cpu_pct < 0.0) cpu_pct = 0.0;
    if (cpu_pct > 100.0) cpu_pct = 100.0;
    double gpu_pct = wall_s > 0.0 ? (100.0 * gpu_s / wall_s) : 0.0;
    if (gpu_pct < 0.0) gpu_pct = 0.0;
    if (gpu_pct > 100.0) gpu_pct = 100.0;

    if (gpu_alloc > 0) {
        fmt_ram(gpu_alloc, s_gpu, sizeof s_gpu);
        fprintf(stderr, "%s[stats  | RAM max %s (priv %s, metal %s) | %s %.1f GB/s (%s/tok) | CPU %.1f%% (%.1f/%lldc) | GPU %.1f%%]%s\n",
                D, s_ram, s_phys, s_gpu, is_spec ? "BW_eff" : "BW", bw_gbs, s_tok, cpu_pct, cores_used, ncpu, gpu_pct, R);
    } else {
        fprintf(stderr, "%s[stats  | RAM max %s (priv %s) | %s %.1f GB/s (%s/tok) | CPU %.1f%% (%.1f/%lldc) | GPU %.1f%%]%s\n",
                D, s_ram, s_phys, is_spec ? "BW_eff" : "BW", bw_gbs, s_tok, cpu_pct, cores_used, ncpu, gpu_pct, R);
    }
}

static float next_rand(void) {
    if (!opt.has_seed) return (float)(arc4random() >> 8) * 0x1p-24f;
    uint64_t z = (opt.seed += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return (float)(z >> 40) * 0x1p-24f;
}

static void gpu_forward(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want) {
    if (!(want == WANT_DIRECT ? model_forward_gpu_direct(e, tokens, n, pos) : model_forward_both(e, tokens, n, pos, want))) bare_fail("the GPU reported an error; try --cpu", 0, 0);
}

static void prefill(engine *e, const int32_t *tokens, int64_t n, int64_t pos) {
    int direct = gpu && model_direct(e);
    int64_t first = direct || model_screen_ready() ? n : n - 1;   // the output screen is still in the making: only the last token needs it
    for (int64_t i = 0, b; i < first; i += b) {
        b = !gpu ? model_batch(e, first - i) : first - i < GPU_BATCH ? first - i : GPU_BATCH;
        int64_t want = i + b < n ? WANT_NONE : direct ? WANT_DIRECT : WANT_TOP;
        if (gpu) gpu_forward(e, tokens + i, b, pos + i, want);
        else model_forward(e, tokens + i, b, pos + i, want);
    }
    if (first == n) return;
    model_screen_wait(e);
    if (gpu) gpu_forward(e, tokens + first, 1, pos + first, WANT_TOP);
    else model_forward(e, tokens + first, 1, pos + first, WANT_TOP);
}

static void step(engine *e, int32_t token, int64_t pos) {
    if (!gpu) { arch_step(e, token, pos); return; }
    int direct = model_direct(e);
    int probe = !gpu_only && --until_probe == 0;
    int side = probe ? !metal : metal;
    double t0 = cli_now();
    if (side) gpu_forward(e, &token, 1, pos, direct ? WANT_DIRECT : WANT_TOP);
    else      model_forward(e, &token, 1, pos, direct ? WANT_ALL : WANT_TOP);
    double t = cli_now() - t0;
    if (!probe) { cost[side] = cost[side] ? 0.8 * cost[side] + 0.2 * t : t; return; }
    int first = (cost[side] == 0.0);
    double ratio = cost[metal] > 0.0 ? t / cost[metal] : 1.0;
    cost[side] = t;
    if (ratio < 1.0) metal = side;
    if (first && ratio >= 1.0 && ratio < 1.35) until_probe = 4; // re-probe warm after initial soft page faults
    else until_probe = ratio < 1.5 ? 24 : ratio < 32.0 ? (int)(16.0 * ratio) : 512;
}

static int by_value(const void *a, const void *b) { double d = *(const double *)a - *(const double *)b; return (d > 0) - (d < 0); }

static double quantile(double *t, int n, double q) { qsort(t, (size_t)n, sizeof *t, by_value); return t[(int)(q * (n - 1))]; }

static void bench(engine *e) {
    enum { RUNS = 200 };
    static const int sizes[] = {1, 16, 128, 512};
    int32_t tokens[512];
    double t[RUNS];
    for (int i = 0; i < 512; i++) tokens[i] = (int32_t)(1000 + i * 37);
    prefill(e, tokens, 512, 0);
    int show_stats = opt.verbose >= 2;
    for (int s = 0; s < 4; s++) {
        int runs = 0;
        if (sizes[s] == 1) step(e, tokens[0], 0);
        double cpu0 = 0.0, wall_sum = 0.0;
        if (show_stats && sizes[s] == 1) {
            if (gpu) model_gpu_stats_reset();
            cpu0 = cpu_time_now();
        }
        for (double start = cli_now(); runs < RUNS && (runs < 3 || cli_now() - start < 5); runs++) {
            double t0 = cli_now();
            if (sizes[s] == 1) step(e, tokens[runs], runs);
            else prefill(e, tokens, sizes[s], 0);
            t[runs] = cli_now() - t0;
            wall_sum += t[runs];
        }
        double cpu1 = (show_stats && sizes[s] == 1) ? cpu_time_now() : 0.0;
        double gbusy = 0.0;
        if (show_stats && sizes[s] == 1 && gpu) model_gpu_stats_read(&gbusy, NULL);
        double p10 = quantile(t, runs, 0.1), median = quantile(t, runs, 0.5);
        if (s) printf("prompt %4d tokens ", sizes[s]); else printf("generation         ");
        if (s && opt.verbose >= 1)
            printf(" %7.1f tok/s median  %7.1f p10  (%d runs, TTFT %.0f ms)\n", sizes[s] / median, sizes[s] / p10, runs, median * 1e3);
        else
            printf(" %7.1f tok/s median  %7.1f p10  (%d runs)\n", sizes[s] / median, sizes[s] / p10, runs);
        if (show_stats && sizes[s] == 1)
            print_stats(e, wall_sum, cpu1 - cpu0, gbusy, runs, runs / 2, 0);
    }
}

static void warmup_engine(engine *e) {
    if (gpu) {
        model_gpu_ensure_wired();
        model_gpu_kernels_wait();
    }
    int direct = gpu && !e->screen && model_direct(e);
    if (!direct) {
        screen_urgent = 1;
        model_screen_wait(e);
    }
    int64_t want = direct ? WANT_DIRECT : WANT_TOP;
    int32_t dummy[32];
    int32_t tok = e->n_vocab > 1 ? 1 : 0;
    for (int i = 0; i < 32; i++) dummy[i] = tok;
    int64_t wb = e->n_ctx > 48 ? 32 : (e->n_ctx > 20 ? 16 : (e->n_ctx > 4 ? e->n_ctx - 4 : 1));
    // Batched prefill warmup (warms MM/MM16/ATTEND_PROMPT and hybrid AMX co-execution)
    if (gpu) gpu_forward(e, dummy, wb, 0, want);
    else model_forward(e, dummy, wb, 0, WANT_TOP);
    // 8 single-token passes: converges CPU ask_helpers (needs 8 turns) and ramps GPU/DRAM DVFS clocks
    for (int64_t i = 0; i < 8 && wb + i < e->n_ctx; i++) {
        if (gpu) gpu_forward(e, &tok, 1, wb + i, want);
        else model_forward(e, &tok, 1, wb + i, WANT_TOP);
    }
}

static void *init_tokenizer(void *t) { tokenizer_init(t); return NULL; }

int cmd_infere(int n_args, char **arg) {
    const command *self = cli_command("infere");
    const char *path = arg[0], *prompt = n_args > 1 ? arg[1] : NULL;
    int cpu = opt.side == SIDE_CPU;
    gpu_only = opt.side == SIDE_GPU;
    if (prompt && !strcmp(prompt, "-")) {
        if (opt.file) cli_wrong(self, "the prompt comes from '-' or from --file, not both");
        opt.file = "-"; prompt = NULL;
    }
    if (opt.file) {                         // without the line ends at its end, as "$(cat FILE)"; behind the prompt when there is one
        size_t got, ask = prompt ? strlen(prompt) : 0;
        char *text = cli_read_all(opt.file, &got);
        if (memchr(text, 0, got)) bare_die("%s is not a text", strcmp(opt.file, "-") ? opt.file : "the input");
        while (got && (text[got - 1] == '\n' || text[got - 1] == '\r')) text[--got] = 0;
        if (!got) bare_die("%s is empty", strcmp(opt.file, "-") ? opt.file : "the input");
        if (ask) {
            char *both = malloc(ask + got + 3);
            if (!both) bare_fail("out of memory", 0, 0);
            memcpy(both, prompt, ask); memcpy(both + ask, "\n\n", 2); memcpy(both + ask + 2, text, got + 1);
            free(text);
            text = both;
        }
        prompt = text;
    }
    if (!prompt && !opt.bench) cli_wrong(self, "infere requires a prompt (or use --bench)");
    if (prompt && opt.bench) cli_wrong(self, "--bench takes no prompt");
    if (opt.raw && opt.jinja) cli_wrong(self, "--raw and --jinja cannot be used together");
    if (opt.bench && opt.context < 512) cli_wrong(self, "--bench needs a context of 512 tokens or more");
    size_t stop_lens[MAX_STOPS], max_stop = 0;
    for (int i = 0; i < opt.n_stops; i++) if ((stop_lens[i] = strlen(opt.stops[i])) > max_stop) max_stop = stop_lens[i];
    int64_t n_ctx = opt.context, threads = opt.threads ? opt.threads : cli_cores(0);
    if (!cli_cpu_ok()) bare_fail(CPU_NOT_OK, 0, 0);

    static engine e; static tokenizer t;
    int req_bp4 = parse_bp4_mode(self, opt.bp4_mode);
    int want_spec = opt.spec || opt.draft_model != NULL;
    int show_stats = opt.verbose >= 2;
    bare_log(1, "loading %s (ctx %lld, threads %lld, side %s)", path, n_ctx, threads, cpu ? "cpu" : gpu_only ? "gpu" : "gcpu");
    double t0 = cli_now();
    cli_load_start(cpu, want_spec);
    model_no_fetch = 0;
    model_cpu = cpu;
    model_gpu_only = opt.side == SIDE_GPU;
    model_background = !opt.spec && !opt.draft_model && !opt.bench;
    model_memory = (int64_t)((double)opt.memory * 1e9);
    model_mtp = opt.mtp && !opt.bench && !want_spec;
    model_load(&e, &t, path, n_ctx, threads, opt.fast);
    cli_load_stage(0.25);
    model *m = (model *)e.arch;
    pthread_t words;                            // the GPU setup and the tokenizer take 50 ms each
    int beside = !opt.bench && !pthread_create(&words, NULL, init_tokenizer, &t);
    gpu = cli_backend(&e);
    cli_load_stage(want_spec ? 0.45 : 0.65);
    if (!gpu) {
        bare_fetch_wait();
        if (e.screen) screen_urgent = 1;
        model_screen_wait(&e);
        model_cpu_init(&e);
    }
    cli_load_stage(want_spec ? 0.50 : 0.80);
    if (opt.bench) { if (!gpu) model_amx_init(&e); cli_load_stop(); bench(&e); return 0; }
    if (beside) pthread_join(words, NULL); else tokenizer_init(&t);
    model_setup_chat(m, &t, NULL, 0);
    cli_load_stage(want_spec ? 0.55 : 0.90);

    sampling how = model_sampling(m, opt.think);
    if (opt.temp >= 0.0f) how.temp = opt.temp;
    if (opt.top_p > 0.0f) how.top_p = opt.top_p;
    if (opt.top_k == 0) how.top_k = TOP_K_MAX;
    else if (opt.top_k > 0) how.top_k = (int32_t)opt.top_k;
    if (opt.min_p >= 0.0f) how.min_p = opt.min_p;
    if (opt.presence < 1e8f) how.presence = opt.presence;
    if (opt.repeat > 0.0f) how.repeat_penalty = opt.repeat;
    if (opt.repeat_last >= -1) how.repeat_last_n = (int32_t)opt.repeat_last;
    if (opt.freq < 1e8f) how.freq_penalty = opt.freq;

    e.fix->rank = (how.temp <= 0.0f) ? 1 : (how.top_k > 1 ? how.top_k : 1);
    double loaded = cli_now() - t0;

    size_t len = strlen(prompt);
    size_t sys_len = opt.system ? strlen(opt.system) : 0;
    int64_t tok_cap = n_ctx + (int64_t)len + (int64_t)sys_len + 8192;
    int32_t *tokens = malloc((size_t)tok_cap * sizeof *tokens);
    if (!tokens) bare_fail("out of memory", 0, 0);
    int64_t n = 0;
    char *rendered = NULL;
    int show_prompt = opt.show_prompt || opt.verbose >= 3;
    double t_tok0 = cli_now();
    if (opt.raw) {
        if (m->add_bos && t.bos > 0) tokens[n++] = t.bos;
        n += tokenize(&t, prompt, len, tokens + n);
    } else {
        n = model_chat_ex(m, &t, opt.system, prompt, len, opt.think, opt.jinja, show_prompt ? &rendered : NULL, tokens, tok_cap);
    }
    double t_tok = cli_now() - t_tok0;
    if (!n) bare_fail("empty prompt", 0, 0);
    if (n >= n_ctx) bare_fail("the prompt has %lld tokens, the context is %lld", n, n_ctx);

    if (show_prompt) {
        cli_load_stop();
        fputs("--- prompt ---\n", stderr);
        if (rendered) {
            fputs(rendered, stderr);
        } else {
            char buf[1024];
            for (int64_t i = 0; i < n; i++) fwrite(buf, 1, detokenize(&t, tokens[i], buf, sizeof buf), stderr);
        }
        fputs("\n--- end prompt ---\n", stderr);
    }
    free(rendered);
    if (opt.verbose >= 3) {
        char ids[256] = "";
        int64_t lim = n < 24 ? n : 24;
        for (int64_t i = 0; i < lim; i++)
            snprintf(ids + strlen(ids), sizeof ids - strlen(ids), "%s%d", i ? " " : "", tokens[i]);
        bare_log(3, "prompt tokens (%lld): [%s%s]", n, ids, n > lim ? " ..." : "");
    }

    t0 = cli_now();
    if (!gpu) model_amx_init(&e);
    spec_ctx *sc = (opt.spec || opt.draft_model) ? spec_init_ex(&e, gpu, (int)opt.draft, (int)opt.spec_topm, opt.draft_model) : NULL;
    cli_load_stage(0.95);
    // Progressive Split-Bitplane BP4 modes (--bp4 3/mix/mix2/2 or --fast on BP4):
    //   - Standalone --bp4 MODE: drops unused L1 / M1+L1 planes (-22% to -44% DRAM & demand-paged RAM!)
    //   - Standalone --fast on BP4: H3 3-bit progressive mode (-22.2% DRAM, 0 extra files)
    //   - With --draft-model (BP4 draft + --fast): runs external draft in H3 3-bit while target stays exact 4-bit (KL=0)
    int bp4_want = req_bp4;
    if (!bp4_want && opt.fast && !opt.spec && !opt.draft_model && e.n_layer > 0 && m->layers[0].types[MB_GATE] == TYPE_BP4)
        bp4_want = 1;
    if (bp4_want > 0 && !opt.spec && !opt.draft_model && e.n_layer > 0 && m->layers[0].types[MB_GATE] == TYPE_BP4) {
        bare_set_bp4_mode(bp4_want);
        if (gpu) model_gpu_set_bp4_mode(bp4_want);
        bp4_active_mode = bp4_want;
    } else if (opt.fast && !opt.spec && opt.draft_model && gpu) {
        bare_set_bp4_mode(1);
    }
    bare_fetch_wait();          // every pass reads every weight
    if (gpu) {
        model_gpu_ensure_wired();
        model_gpu_kernels_wait();
        if (e.screen) {
            screen_urgent = 1;
            model_screen_wait(&e);
        }
    }
    loaded += cli_now() - t0;

    double t_warm = 0.0;
    if (opt.warmup) {
        t0 = cli_now();
        warmup_engine(&e);
        if (sc) spec_warmup(sc);
        t_warm = cli_now() - t0;
    }
    cli_load_stop();
    if (opt.bp4_mode && (e.n_layer == 0 || m->layers[0].types[MB_GATE] != TYPE_BP4))
        bare_warn("--bp4 ignored: model is not in BP4 format (convert with 'bare convert MODEL --bp4')");
    bare_log(1, "model %s: %lld layers, embd %lld, vocab %lld, weights %s, backend %s (load %.0f ms)",
             m->arch_name, e.n_layer, e.n_embd, e.n_vocab,
             e.n_layer > 0 ? cli_type(m->layers[0].types[MB_GATE]) : "?",
             cli_backend_name(gpu), loaded * 1e3);
    bare_log(2, "sampling: temp=%.2f top_p=%.2f top_k=%d min_p=%.2f presence=%.2f repeat=%.2f freq=%.2f max_tokens=%lld",
             how.temp, how.top_p, how.top_k, how.min_p, how.presence, how.repeat_penalty, how.freq_penalty, opt.tokens);
    bare_log(2, "head: %s | prompt: %lld tokens (%s)",
             (gpu && model_direct(&e)) ? "direct GPU" : (m->screen_bits == 4 ? "W4 screen" : "W2 screen"),
             n, opt.raw ? "raw" : opt.jinja ? "jinja" : "chat");

    double cpu_pre0 = show_stats ? cpu_time_now() : 0.0;
    if (show_stats && gpu) model_gpu_stats_reset();
    t0 = cli_now();
    double t_pre0 = t0;
    prefill(&e, tokens, n, 0);
    if (sc) spec_calibrate(sc, tokens, n);
    double t_prefill = cli_now() - t0;
    if (m->ext) { double share, plan, busy; a_stream_stats(&share, &prompt_disk.read); a_stream_times(&prompt_disk.wait, &plan, &busy); }
    double cpu_pre_s = show_stats ? (cpu_time_now() - cpu_pre0) : 0.0;
    double gpu_pre_s = 0.0;
    if (show_stats && gpu) model_gpu_stats_read(&gpu_pre_s, NULL); else if (a_moe_with_gpu) gpu_pre_s = gx_busy();

    uint8_t *stop = calloc((size_t)t.n_tokens, 1), *used = calloc((size_t)t.n_tokens, 1);
    int32_t *seen = malloc((size_t)n_ctx * sizeof *seen);
    int32_t *hist = malloc((size_t)(n_ctx + 16) * sizeof *hist);
    uint32_t *pen_mark = calloc((size_t)t.n_tokens, sizeof *pen_mark);
    if (!stop || !used || !seen || !hist || !pen_mark) bare_fail("out of memory", 0, 0);
    memcpy(hist, tokens, (size_t)n * sizeof *hist);
    int64_t made = 0, n_seen = 0, n_hist = n;
    model_stops(m, &t, stop);

    size_t pcap = max_stop + 2048, plen = 0;
    char *pend = opt.n_stops ? malloc(pcap) : NULL;
    if (opt.n_stops && !pend) bare_fail("out of memory", 0, 0);
    int use_pen = (how.repeat_penalty > 0.0f && how.repeat_penalty != 1.0f) || how.freq_penalty != 0.0f;

    #define EMIT_TOKEN(tok_id, stop_lbl) do { \
        char buf[1024]; \
        size_t nb = detokenize(&t, (tok_id), buf, sizeof buf); \
        if (!opt.n_stops) { \
            fwrite(buf, 1, nb, stdout); \
            fflush(stdout); \
        } else { \
            if (plen + nb > pcap) { \
                pcap = (plen + nb) * 2; \
                pend = realloc(pend, pcap); \
                if (!pend) bare_fail("out of memory", 0, 0); \
            } \
            memcpy(pend + plen, buf, nb); \
            plen += nb; \
            size_t hit = plen + 1; \
            for (int si = 0; si < opt.n_stops; si++) { \
                char *sp_p = memmem(pend, plen, opt.stops[si], stop_lens[si]); \
                if (sp_p && (size_t)(sp_p - pend) < hit) hit = (size_t)(sp_p - pend); \
            } \
            if (hit <= plen) { \
                if (hit > 0) { fwrite(pend, 1, hit, stdout); fflush(stdout); } \
                plen = 0; \
                goto stop_lbl; \
            } \
            if (plen >= max_stop) { \
                size_t safe = plen - (max_stop - 1); \
                fwrite(pend, 1, safe, stdout); \
                fflush(stdout); \
                memmove(pend, pend + safe, plen - safe); \
                plen -= safe; \
            } \
        } \
    } while (0)

    double cpu_dec0 = show_stats ? cpu_time_now() : 0.0;
    if (show_stats && gpu) model_gpu_stats_reset();
    t0 = cli_now();
    double t_first = 0.0;
    if (!sc) {
        for (int64_t pos = n;; pos++) {
            if (use_pen) bare_penalties(&e, &how, hist, n_hist, pen_mark, (uint32_t)(made + 1));
            int32_t id = bare_sample(&e, &how, seen, n_seen, next_rand());
            if (stop[id]) {
                if (t_first == 0.0) t_first = cli_now();
                break;
            }
            if (!used[id]) used[id] = 1, seen[n_seen++] = id;
            if (n_hist < n_ctx + 16) hist[n_hist++] = id;
            EMIT_TOKEN(id, done_gen);
            if (made == 0) t_first = cli_now();
            if (++made == opt.tokens || pos == n_ctx) break;
            step(&e, id, pos);
        }
    } else {
        // First token from exact prefill logits
        uint32_t pen_stamp = 1;
        if (use_pen) bare_penalties(&e, &how, hist, n_hist, pen_mark, pen_stamp);
        int32_t cur = bare_sample(&e, &how, seen, n_seen, next_rand());
        if (!stop[cur]) {
            if (!used[cur]) used[cur] = 1, seen[n_seen++] = cur;
            if (n_hist < n_ctx + 16) hist[n_hist++] = cur;
            EMIT_TOKEN(cur, done_gen);
            t_first = cli_now();
            made++;
            for (int64_t pos = n; made < opt.tokens && pos < n_ctx; ) {
                int32_t batch_out[SPEC_DRAFT_MAX + 1];
                int hit_stop = 0;
                int rem = (int)(opt.tokens - made);
                int got = spec_step(sc, cur, pos, rem, &how, stop,
                                    used, seen, &n_seen, hist, &n_hist, n_ctx + 16,
                                    pen_mark, &pen_stamp, use_pen, next_rand,
                                    batch_out, &hit_stop);
                for (int k = 0; k < got; k++) {
                    EMIT_TOKEN(batch_out[k], done_gen);
                    made++;
                }
                if (hit_stop || got <= 0 || made >= opt.tokens) break;
                cur = batch_out[got - 1];
                pos += got;
            }
        } else {
            t_first = cli_now();
        }
    }
done_gen:
    #undef EMIT_TOKEN
    if (t_first == 0.0) t_first = cli_now();
    if (plen > 0) { fwrite(pend, 1, plen, stdout); fflush(stdout); }
    double t_decode = cli_now() - t0;
    double t_ttft = t_tok + (t_first - t_pre0);
    double cpu_dec_s = show_stats ? (cpu_time_now() - cpu_dec0) : 0.0;
    double gpu_dec_s = 0.0;
    if (show_stats && gpu) model_gpu_stats_read(&gpu_dec_s, NULL); else if (a_moe_with_gpu) gpu_dec_s = gx_busy() - gpu_pre_s;
    int has_spec = (sc != NULL);
    const char *D = bare_ansi_dim(stderr), *R = bare_ansi_reset(stderr);
    char ttft_buf[64] = "";
    if (opt.verbose >= 1) {
        if (opt.warmup)
            snprintf(ttft_buf, sizeof ttft_buf, " | TTFT %.0f ms", t_ttft * 1e3);
        else
            snprintf(ttft_buf, sizeof ttft_buf, " | TTFT %.0f ms (%.0f ms with load)", t_ttft * 1e3, (loaded + t_ttft) * 1e3);
    }
    if (sc) {
        double pack_ms = 0, draft_ms = 0, verify_ms = 0;
        int64_t dr = 0, acc = 0, ver = 0, em = 0;
        spec_stats(sc, &pack_ms, &dr, &acc, &ver, &em, &draft_ms, &verify_ms);
        if (opt.warmup)
            fprintf(stderr, "\n\n%s[%s | spec %s | load %.0f ms (pack %.0f ms) | warmup %.0f ms | prompt %lld tokens, %.0f tok/s%s | "
                    "generated %lld tokens, %.1f tok/s | accept %lld/%lld (%.1f%%), %.2f tok/step (draft %.0f ms, verify %.0f ms)]%s\n",
                    D, m->arch_name, spec_mode_name(sc), loaded * 1e3, pack_ms, t_warm * 1e3, n, (double)n / t_prefill, ttft_buf, made,
                    made > 1 ? (double)(made - 1) / t_decode : 0.0,
                    acc, dr, dr > 0 ? 100.0 * (double)acc / (double)dr : 0.0,
                    ver > 0 ? (double)em / (double)ver : 0.0, draft_ms, verify_ms, R);
        else
            fprintf(stderr, "\n\n%s[%s | spec %s | load %.0f ms (pack %.0f ms) | prompt %lld tokens, %.0f tok/s%s | "
                    "generated %lld tokens, %.1f tok/s | accept %lld/%lld (%.1f%%), %.2f tok/step (draft %.0f ms, verify %.0f ms)]%s\n",
                    D, m->arch_name, spec_mode_name(sc), loaded * 1e3, pack_ms, n, (double)n / t_prefill, ttft_buf, made,
                    made > 1 ? (double)(made - 1) / t_decode : 0.0,
                    acc, dr, dr > 0 ? 100.0 * (double)acc / (double)dr : 0.0,
                    ver > 0 ? (double)em / (double)ver : 0.0, draft_ms, verify_ms, R);
        spec_free(sc);
    } else if (opt.warmup) {
        fprintf(stderr, "\n\n%s[%s | load %.0f ms | warmup %.0f ms | prompt %lld tokens, %.0f tok/s%s | generated %lld tokens, %.1f tok/s]%s\n",
                D, m->arch_name, loaded * 1e3, t_warm * 1e3, n, (double)n / t_prefill, ttft_buf, made, made > 1 ? (double)(made - 1) / t_decode : 0.0, R);
    } else {
        fprintf(stderr, "\n\n%s[%s | load %.0f ms | prompt %lld tokens, %.0f tok/s%s | generated %lld tokens, %.1f tok/s]%s\n",
                D, m->arch_name, loaded * 1e3, n, (double)n / t_prefill, ttft_buf, made, made > 1 ? (double)(made - 1) / t_decode : 0.0, R);
    }
    if (show_stats) {
        if (made > 1 && t_decode > 0.0)
            print_stats(&e, t_decode, cpu_dec_s, gpu_dec_s, made - 1, n + made / 2, has_spec);
        else
            print_stats(&e, t_prefill, cpu_pre_s, gpu_pre_s, 1, n / 2, 0);
    }
    return 0;
}
