// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// bare conversational (alias: bare chat): interactive multi-turn terminal REPL
// keeping the model resident in RAM/Metal with 100% incremental KV cache reuse across turns.
#include "session.h"
#include <errno.h>
#include <histedit.h>
#include <locale.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>
#include <xlocale.h>

static volatile sig_atomic_t conv_sigint = 0;

static void on_sigint(int sig) {
    (void)sig;
    conv_sigint = 1;
}

static int conv_should_stop(void *ctx) {
    (void)ctx;
    return conv_sigint != 0;
}

static int conv_emit(const char *bytes, size_t len, void *ctx) {
    (void)ctx;
    if (conv_sigint) return 1;
    fwrite(bytes, 1, len, stdout);
    fflush(stdout);
    return 0;
}

static double conv_cpu_time(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec * 1e-6 +
           (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec * 1e-6;
}

static void print_repl_help(int color) {
    const char *b = color ? "\033[1m" : "", *d = color ? "\033[2m" : "", *r = color ? "\033[0m" : "";
    fprintf(stderr,
            "%sCommands:%s\n"
            "  %s/clear%s            reset conversation & KV cache (keeps model loaded)\n"
            "  %s/system%s [TEXT]    show or change the system prompt (resets conversation)\n"
            "  %s/think%s            toggle reasoning mode\n"
            "  %s/temp%s [T]         show or set sampling temperature (e.g. /temp 0.2)\n"
            "  %s/tokens%s [N]       show or set max tokens per reply\n"
            "  %s/stats%s            toggle detailed RAM/CPU/GPU stats per turn\n"
            "  %s/ctx%s              show context & KV cache usage\n"
            "  %s/exit%s             quit (or Ctrl-D)\n"
            "%sTips: end a line with \\ or use \"\"\" for multi-line input; Ctrl-C stops a reply.\n"
            "      Up, down and Ctrl-R find what you wrote before.%s\n",
            b, r, b, r, b, r, b, r, b, r, b, r, b, r, b, r, b, r, d, r);
}

// The line editor of macOS: arrows, history (up, down, Ctrl-R), and what ~/.editrc sets. The history is not written to the disk.
static EditLine *editor;
static History *past;
static locale_t words;                                      // letters of more than one byte. Only while a line is read: the rest of the program works on bytes
static const char *ask_with;
static int cancelled;

static char *editor_prompt(EditLine *el) { (void)el; return (char *)(uintptr_t)ask_with; }
static unsigned char editor_cancel(EditLine *el, int c) { (void)el; (void)c; cancelled = 1; return CC_EOF; }

static void editor_open(void) {
    HistEvent ev;
    words = newlocale(LC_CTYPE_MASK, "", NULL);
    if (words) uselocale(words);
    editor = el_init("bare", stdin, stderr, stderr);
    past = history_init();
    if (editor && past) {
        history(past, &ev, H_SETSIZE, 500);
        history(past, &ev, H_SETUNIQUE, 1);
        el_set(editor, EL_HIST, history, past);
        el_set(editor, EL_PROMPT_ESC, editor_prompt, '\1');
        el_set(editor, EL_EDITOR, "emacs");
        el_set(editor, EL_ADDFN, "bare-cancel", "give up this line", editor_cancel);
        el_set(editor, EL_BIND, "^R", "em-inc-search-prev", NULL);
        el_source(editor, NULL);
        el_set(editor, EL_SETTY, "-d", "intr=", NULL);      // Ctrl-C is a key while a line is edited, and a signal at other times
        el_set(editor, EL_BIND, "^C", "bare-cancel", NULL);
    } else if (editor) { el_end(editor); editor = NULL; }
    uselocale(LC_GLOBAL_LOCALE);
}

static void editor_close(void) {
    if (editor) el_end(editor);
    if (past) history_end(past);
    editor = NULL; past = NULL;
}

// As getline, with the prompt. -1: the end, or conv_sigint
static ssize_t read_line(int interactive, int color, int first, char **line, size_t *cap) {
    const char *prompt = first ? (color ? "\1\033[1;36m\1❯\1\033[0m\1 " : "> ") : (color ? "\1\033[2m\1…\1\033[0m\1 " : ".. ");
    if (!interactive) return getline(line, cap, stdin);
    if (!editor) {
        for (const char *p = prompt; *p; p++) if (*p != '\1') fputc(*p, stderr);
        fflush(stderr);
        return getline(line, cap, stdin);
    }
    int n = 0;
    ask_with = prompt; cancelled = 0;
    if (words) uselocale(words);
    const char *got = el_gets(editor, &n);
    if (cancelled) { el_reset(editor); got = NULL; conv_sigint = 1; }
    else if (got && n > 1) { HistEvent ev; history(past, &ev, H_ENTER, got); }
    uselocale(LC_GLOBAL_LOCALE);
    if (!got || n <= 0) return -1;
    size_t len = strlen(got);
    if (len + 1 > *cap) {
        *cap = len + 256;
        *line = realloc(*line, *cap);
        if (!*line) bare_fail("out of memory", 0, 0);
    }
    memcpy(*line, got, len + 1);
    return (ssize_t)len;
}

// Read one user message (supports trailing '\' continuation and """ multi-line blocks).
// Returns malloc'd NUL-terminated string, or NULL on EOF. Sets *aborted=1 on Ctrl-C at prompt.
static char *read_user_input(int interactive, int color, int *aborted) {
    *aborted = 0;
    size_t cap = 256, len = 0;
    char *buf = malloc(cap);
    if (!buf) bare_fail("out of memory", 0, 0);
    buf[0] = 0;

    char *line = NULL;
    size_t lcap = 0;
    int block_mode = 0;

    for (int first = 1; ; first = 0) {
        conv_sigint = 0;
        errno = 0;
        ssize_t r = read_line(interactive, color, first, &line, &lcap);
        if (r < 0) {
            if (conv_sigint || errno == EINTR) {
                clearerr(stdin);
                if (interactive) fputs("\n", stderr);
                free(line); free(buf);
                *aborted = 1;
                return NULL;
            }
            free(line);
            if (len > 0) return buf;
            free(buf);
            return NULL;
        }
        while (r > 0 && (line[r - 1] == '\n' || line[r - 1] == '\r')) r--;
        line[r] = 0;

        if (first && r == 3 && !strcmp(line, "\"\"\"")) {
            block_mode = 1;
            continue;
        }
        if (block_mode) {
            if (r == 3 && !strcmp(line, "\"\"\"")) break;
            size_t add = (size_t)r + (len > 0 ? 1 : 0);
            if (len + add + 1 > cap) {
                while (len + add + 1 > cap) cap *= 2;
                buf = realloc(buf, cap);
                if (!buf) bare_fail("out of memory", 0, 0);
            }
            if (len > 0) buf[len++] = '\n';
            memcpy(buf + len, line, (size_t)r);
            len += (size_t)r;
            buf[len] = 0;
            continue;
        }

        int cont = (r > 0 && line[r - 1] == '\\');
        if (cont) r--;
        size_t add = (size_t)r + (!first ? 1 : 0);
        if (len + add + 1 > cap) {
            while (len + add + 1 > cap) cap *= 2;
            buf = realloc(buf, cap);
            if (!buf) bare_fail("out of memory", 0, 0);
        }
        if (!first) buf[len++] = '\n';
        memcpy(buf + len, line, (size_t)r);
        len += (size_t)r;
        buf[len] = 0;
        if (!cont) break;
    }
    free(line);
    return buf;
}

int cmd_conversational(int n_args, char **arg) {
    const command *self = cli_command("conversational");
    (void)n_args;
    const char *path = arg[0];
    if (opt.raw && opt.jinja) cli_wrong(self, "--raw and --jinja cannot be used together");

    static bare_session sess;
    bare_session_init(&sess, self, path);

    int interactive = isatty(STDIN_FILENO);
    int color_err = bare_tty_color(stderr);
    const char *d = bare_ansi_dim(stderr), *r = bare_ansi_reset(stderr), *cyn = bare_ansi_cyan(stderr);

    if (interactive) {
        if (sess.warmup_s > 0.0)
            bare_ok(stderr, "conversational · %s%s%s %s(%s, %s · %s · ctx %lld · load %.0f ms + warmup %.0f ms)%s",
                    cyn, sess.model_name, r, d, sess.m->arch_name, bare_session_weight_fmt(&sess),
                    bare_session_backend_name(&sess), sess.n_ctx, sess.load_s * 1e3, sess.warmup_s * 1e3, r);
        else
            bare_ok(stderr, "conversational · %s%s%s %s(%s, %s · %s · ctx %lld · load %.0f ms)%s",
                    cyn, sess.model_name, r, d, sess.m->arch_name, bare_session_weight_fmt(&sess),
                    bare_session_backend_name(&sess), sess.n_ctx, sess.load_s * 1e3, r);
        fprintf(stderr, "%sModel stays resident in memory with incremental KV cache. Type /help for commands, Ctrl-D to quit.%s\n\n", d, r);
    }

    // Install clean SIGINT handler (without SA_RESTART so getline wakes up cleanly)
    struct sigaction sa = {0};
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
    const char *term = getenv("TERM");
    if (interactive && isatty(STDERR_FILENO) && term && strcmp(term, "dumb")) editor_open();

    int32_t *conv_tokens = malloc((size_t)(sess.n_ctx + 64) * sizeof *conv_tokens);
    int32_t *gen_buf = malloc((size_t)(sess.n_ctx + 64) * sizeof *gen_buf);
    if (!conv_tokens || !gen_buf) bare_fail("out of memory", 0, 0);
    int64_t conv_len = 0;
    int turn = 0;

    char *sys_prompt = opt.system ? strdup(opt.system) : NULL;
    int think = opt.think;
    int show_stats = opt.verbose >= 2;
    int64_t max_tokens = opt.tokens;
    sampling how = bare_session_default_sampling(&sess, think);

    for (;;) {
        int aborted = 0;
        char *input = read_user_input(interactive, color_err, &aborted);
        if (!input) {
            if (aborted) continue;
            break;
        }
        // Trim leading/trailing whitespace for empty-line and command detection
        char *p = input;
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) { free(input); continue; }

        if (*p == '/') {
            if (!strcmp(p, "/exit") || !strcmp(p, "/quit") || !strcmp(p, "/q")) {
                free(input);
                break;
            } else if (!strcmp(p, "/help") || !strcmp(p, "/h")) {
                print_repl_help(color_err);
            } else if (!strcmp(p, "/clear") || !strcmp(p, "/reset")) {
                conv_len = 0;
                turn = 0;
                bare_session_reset_kv(&sess);
                bare_ok(stderr, "conversation cleared (model still resident in memory)");
            } else if (!strcmp(p, "/think")) {
                think = !think;
                how = bare_session_default_sampling(&sess, think);
                bare_ok(stderr, "think mode: %s", think ? "on" : "off");
            } else if (!strcmp(p, "/stats")) {
                show_stats = !show_stats;
                if (sess.gpu) model_gpu_stats_enable(show_stats);
                bare_ok(stderr, "stats: %s", show_stats ? "on" : "off");
            } else if (!strcmp(p, "/ctx")) {
                fprintf(stderr, "%scontext: %lld / %lld tokens (%.1f%%) · KV cached: %lld tokens%s\n",
                        d, conv_len, sess.n_ctx, 100.0 * (double)conv_len / (double)sess.n_ctx, sess.cached_len, r);
            } else if (!strncmp(p, "/temp", 5) && (p[5] == 0 || p[5] == ' ')) {
                if (p[5] == ' ' && p[6]) {
                    char *end = NULL;
                    float v = strtof(p + 6, &end);
                    if (end && *end == 0 && v >= 0.0f && v <= 100.0f) {
                        how.temp = v;
                        bare_ok(stderr, "temp = %.2f", how.temp);
                    } else {
                        bare_warn("usage: /temp 0.0..100");
                    }
                } else {
                    fprintf(stderr, "%stemp = %.2f%s\n", d, how.temp, r);
                }
            } else if (!strncmp(p, "/tokens", 7) && (p[7] == 0 || p[7] == ' ')) {
                if (p[7] == ' ' && p[8]) {
                    char *end = NULL;
                    long long v = strtoll(p + 8, &end, 10);
                    if (end && *end == 0 && v >= 1 && v <= 1000000) {
                        max_tokens = (int64_t)v;
                        bare_ok(stderr, "max tokens = %lld", max_tokens);
                    } else {
                        bare_warn("usage: /tokens 1..1000000");
                    }
                } else {
                    fprintf(stderr, "%smax tokens = %lld%s\n", d, max_tokens, r);
                }
            } else if (!strncmp(p, "/system", 7) && (p[7] == 0 || p[7] == ' ')) {
                if (p[7] == ' ') {
                    const char *ns = p + 8;
                    while (*ns == ' ') ns++;
                    free(sys_prompt);
                    sys_prompt = *ns ? strdup(ns) : NULL;
                    conv_len = 0;
                    turn = 0;
                    bare_session_reset_kv(&sess);
                    bare_ok(stderr, "system prompt %s (conversation reset)",
                            sys_prompt ? "updated" : "cleared");
                } else {
                    fprintf(stderr, "%ssystem: %s%s\n", d, sys_prompt ? sys_prompt : "(none)", r);
                }
            } else {
                bare_warn("unknown command '%s' (type /help)", p);
            }
            free(input);
            continue;
        }

        // Format this turn into conv_tokens (exact incremental append on turn > 0 -> 100% KV cache hit!)
        int64_t added = 0;
        size_t ulen = strlen(input);
        int64_t room = sess.n_ctx - conv_len;
        if (room < 32) {
            bare_warn("context full (%lld/%lld tokens) — run /clear to start a fresh conversation",
                      conv_len, sess.n_ctx);
            free(input);
            continue;
        }

        double t_tok0 = cli_now();
        if (conv_len == 0) {
            if (opt.raw) {
                if (sess.m->add_bos && sess.t.bos > 0) conv_tokens[added++] = sess.t.bos;
                int64_t k = model_tokenize_fit(&sess.t, input, ulen, conv_tokens + added, room - added);
                added = k < 0 ? -1 : added + k;
            } else {
                chat_message msgs[2];
                int64_t nm = 0;
                if (sys_prompt && *sys_prompt)
                    msgs[nm++] = (chat_message){"system", sys_prompt, strlen(sys_prompt)};
                msgs[nm++] = (chat_message){"user", input, ulen};
                added = model_chat_messages(sess.m, &sess.t, msgs, nm, think, 1, conv_tokens, room);
            }
        } else {
            if (opt.raw) {
                added = tokenize(&sess.t, "\n", 1, conv_tokens + conv_len);
                int64_t k = model_tokenize_fit(&sess.t, input, ulen, conv_tokens + conv_len + added, room - added);
                added = k < 0 ? -1 : added + k;
            } else {
                added = model_chat_next_turn(sess.m, &sess.t, input, ulen, think, conv_tokens + conv_len, room);
            }
        }
        double t_tok = cli_now() - t_tok0;
        free(input);

        if (added == CHAT_REFUSED) { bare_warn("%s", model_chat_error); continue; }
        if (added < 0 || conv_len + added >= sess.n_ctx - 1) {
            bare_warn("message exceeds remaining context (%lld/%lld tokens) — run /clear to reset",
                      conv_len, sess.n_ctx);
            continue;
        }
        int64_t prompt_len = conv_len + added;

        bare_gen_params gp = {
            .how = how,
            .max_tokens = max_tokens,
            .stops = (const char *const *)opt.stops,
            .n_stops = opt.n_stops,
            .seed = opt.seed,
            .has_seed = opt.has_seed,
            .utf8_safe = 0,
            .prefill_dots = interactive,
            .should_stop = conv_should_stop,
        };
        bare_gen_result res = {
            .gen_tokens = gen_buf,
            .gen_tokens_cap = sess.n_ctx - prompt_len,
        };

        double cpu0 = show_stats ? conv_cpu_time() : 0.0;
        if (show_stats && sess.gpu) model_gpu_stats_reset();
        conv_sigint = 0;
        int rc = bare_session_generate(&sess, conv_tokens, prompt_len, &gp, conv_emit, NULL, &res);
        double cpu_s = show_stats ? (conv_cpu_time() - cpu0) : 0.0;
        double gpu_s = 0.0;
        if (show_stats && sess.gpu) model_gpu_stats_read(&gpu_s, NULL);

        if (rc != 0) {
            bare_err("generation failed (code %d)", rc);
            continue;
        }

        // Append exact generated token IDs to conv_tokens so next turn hits 100% KV cache!
        if (res.gen_tokens_len > 0 && prompt_len + res.gen_tokens_len <= sess.n_ctx) {
            memcpy(conv_tokens + prompt_len, gen_buf, (size_t)res.gen_tokens_len * sizeof *gen_buf);
            conv_len = prompt_len + res.gen_tokens_len;
        } else {
            conv_len = prompt_len;
        }
        turn++;

        fputc('\n', stdout);
        fflush(stdout);

        int64_t new_tok = res.prompt_tokens - res.cache_hit_tokens;
        double pre_tps = res.prefill_s > 0.0 ? (double)new_tok / res.prefill_s : 0.0;
        double dec_tps = (res.generated_tokens > 1 && res.decode_s > 0.0)
                         ? (double)(res.generated_tokens - 1) / res.decode_s : 0.0;
        double ttft_s = t_tok + res.ttft_s;
        int show_ttft = opt.verbose >= 1 || show_stats;
        if (interactive || show_ttft) {
            char ttft_buf[32] = "";
            if (show_ttft) snprintf(ttft_buf, sizeof ttft_buf, " | TTFT %.0f ms", ttft_s * 1e3);
            if (res.cache_hit_tokens > 0)
                fprintf(stderr, "%s[turn %d | +%lld prompt (%lld cached), %.0f tok/s%s | gen %lld tok, %.1f tok/s | ctx %lld/%lld%s]%s\n",
                        d, turn, new_tok, res.cache_hit_tokens, pre_tps, ttft_buf, res.generated_tokens, dec_tps,
                        conv_len, sess.n_ctx, !strcmp(res.finish_reason, "abort") ? " · stopped" : "", r);
            else
                fprintf(stderr, "%s[turn %d | prompt %lld tok, %.0f tok/s%s | gen %lld tok, %.1f tok/s | ctx %lld/%lld%s]%s\n",
                        d, turn, res.prompt_tokens, pre_tps, ttft_buf, res.generated_tokens, dec_tps,
                        conv_len, sess.n_ctx, !strcmp(res.finish_reason, "abort") ? " · stopped" : "", r);
        }
        if (show_stats) {
            double wall = (res.prefill_s + res.decode_s) > 0.0 ? (res.prefill_s + res.decode_s) : res.prefill_s;
            bare_session_print_stats(&sess, wall, cpu_s, gpu_s, res.generated_tokens, conv_len / 2, sess.sc != NULL);
        }
        if (interactive) fputc('\n', stderr);
    }

    editor_close();
    free(sys_prompt);
    free(conv_tokens);
    free(gen_buf);
    if (interactive) fprintf(stderr, "%sbye%s\n", d, r);
    return 0;
}
