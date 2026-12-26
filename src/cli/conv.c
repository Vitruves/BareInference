// bare conversational (alias: bare chat): interactive multi-turn terminal REPL
// keeping the model resident in RAM/Metal with 100% incremental KV cache reuse across turns.
#include "session.h"
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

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
            "%sTips: end a line with \\ or use \"\"\" for multi-line input; Ctrl-C stops a reply.%s\n",
            b, r, b, r, b, r, b, r, b, r, b, r, b, r, b, r, b, r, d, r);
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
        if (interactive) {
            if (first) fputs(color ? "\033[1;36m❯\033[0m " : "> ", stderr);
            else       fputs(color ? "\033[2m…\033[0m " : ".. ", stderr);
            fflush(stderr);
        }
        conv_sigint = 0;
        ssize_t r = getline(&line, &lcap, stdin);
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

    int32_t *conv_tokens = malloc((size_t)(sess.n_ctx + 64) * sizeof *conv_tokens);
    int32_t *gen_buf = malloc((size_t)(sess.n_ctx + 64) * sizeof *gen_buf);
    if (!conv_tokens || !gen_buf) bare_fail("out of memory", 0, 0);
    int64_t conv_len = 0;
    int turn = 0;

    char *sys_prompt = opt.system ? strdup(opt.system) : NULL;
    int think = opt.think;
    int show_stats = opt.stats || opt.verbose >= 2;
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

        if (conv_len == 0) {
            if (opt.raw) {
                if (sess.m->add_bos && sess.t.bos > 0) conv_tokens[added++] = sess.t.bos;
                if ((int64_t)ulen + 16 < room)
                    added += tokenize(&sess.t, input, ulen, conv_tokens + added);
                else added = -1;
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
                if ((int64_t)ulen + 16 < room) {
                    added += tokenize(&sess.t, "\n", 1, conv_tokens + conv_len);
                    added += tokenize(&sess.t, input, ulen, conv_tokens + conv_len + added);
                } else added = -1;
            } else {
                added = model_chat_next_turn(sess.m, &sess.t, input, ulen, think, conv_tokens + conv_len, room);
            }
        }
        free(input);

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
        if (interactive || show_stats) {
            if (res.cache_hit_tokens > 0)
                fprintf(stderr, "%s[turn %d | +%lld prompt (%lld cached), %.0f tok/s | gen %lld tok, %.1f tok/s | ctx %lld/%lld%s]%s\n",
                        d, turn, new_tok, res.cache_hit_tokens, pre_tps, res.generated_tokens, dec_tps,
                        conv_len, sess.n_ctx, !strcmp(res.finish_reason, "abort") ? " · stopped" : "", r);
            else
                fprintf(stderr, "%s[turn %d | prompt %lld tok, %.0f tok/s | gen %lld tok, %.1f tok/s | ctx %lld/%lld%s]%s\n",
                        d, turn, res.prompt_tokens, pre_tps, res.generated_tokens, dec_tps,
                        conv_len, sess.n_ctx, !strcmp(res.finish_reason, "abort") ? " · stopped" : "", r);
        }
        if (show_stats) {
            double wall = res.decode_s > 0.0 ? res.decode_s : res.prefill_s;
            bare_session_print_stats(&sess, wall, cpu_s, gpu_s, res.generated_tokens, conv_len / 2, sess.sc != NULL);
        }
        if (interactive) fputc('\n', stderr);
    }

    free(sys_prompt);
    free(conv_tokens);
    free(gen_buf);
    if (interactive) fprintf(stderr, "%sbye%s\n", d, r);
    return 0;
}
