// The command line: one table of options makes the parser, "bare help" and the shell completions.
#include "cli.h"
#include "gfile.h"
#include "spec.h"
#include <objc/message.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

struct options opt = {
    .tokens = 512, .context = 4096, .spec_topm = OLR_K_MAX, .top_k = -1, .repeat_last = -2, .port = 8080,
    .temp = -1, .top_p = -1, .min_p = -1, .presence = 1e9f, .repeat = -1, .freq = 1e9f, .host = "127.0.0.1",
    .format = PACK_AUTO,
};

const command commands[] = {
    {INFERE, "infere", "infer", "MODEL PROMPT", "generate text (single turn)",
     "MODEL is a .bare/.br or .gguf file. Put -- before a prompt that begins with a dash.\n\n"
     "Examples\n"
     "  bare infere model.bare \"What is 2+2?\"\n"
     "  bare infere model.br \"Write a haiku\" --gpu --temp 0.8 --tokens 100\n"
     "  bare infere model-bp4.bare \"Explain NEON\" --bp4 3 --stats\n"
     "  bare infere model.bare --bench --stats\n",
     1, 2, "bare br gguf", NULL, cmd_infere},
    {CONVERSATIONAL, "conversational", "chat", "MODEL", "interactive multi-turn chat (keeps KV cache)",
     "Loads MODEL once and keeps weights wired in RAM/Metal across turns with 100% incremental KV cache reuse.\n"
     "Alias: 'bare chat MODEL'. Inside the session, use /help, /clear, /system, /think, /temp, /tokens, /stats, /ctx, /exit.\n"
     "Press Ctrl-C to stop a reply without unloading the model, or Ctrl-D to quit.\n\n"
     "Examples\n"
     "  bare conversational model.gguf --gpu\n"
     "  bare chat model-bp4.bare --system \"Answer concisely in French\" --context 8192\n",
     1, 1, "bare br gguf", NULL, cmd_conversational},
    {SERVER, "server", "serve", "MODEL", "OpenAI-compatible HTTP server (keeps KV cache)",
     "Loads MODEL once and serves OpenAI-compatible HTTP/1.1 endpoints with automatic KV prefix caching\n"
     "and SSE streaming. Alias: 'bare serve MODEL'.\n\n"
     "Endpoints\n"
     "  POST /v1/chat/completions   chat completions (stream: true|false, multi-turn prefix cache)\n"
     "  POST /v1/completions        raw text completions (stream: true|false)\n"
     "  POST /v1/systemone          typed questions about a state (decision models)\n"
     "  GET  /v1/models             loaded model metadata\n"
     "  GET  /health                server status, backend & KV cache state\n\n"
     "Examples\n"
     "  bare server model.gguf --gpu --port 8080\n"
     "  bare serve model.bare --host 0.0.0.0 --port 8080 --context 8192 --warmup\n",
     1, 1, "bare br gguf", NULL, cmd_server},
    {DECIDE, "decide", NULL, "MODEL STATE|JSON|-", "typed probability decisions (no text generation)",
     "MODEL is a decision model: Lev, Kev, OpenJev, Nimble, pplx-decider, LFM2-D1 (GGUF files with decision metadata),\n"
     "or Mapika decider, with its decider_config.json in the same folder. One pass gives the probability of every option.\n"
     "Without --option the question is yes/no. REQUEST.json (or - for stdin) holds {\"state\", \"questions\"} as for\n"
     "POST /v1/systemone of 'bare server', with any number of questions of types choice, score and noul.\n\n"
     "Examples\n"
     "  bare decide lev.gguf \"I was charged twice\" --ask \"Which team?\" --option billing --option \"tech: bugs, outages\"\n"
     "  bare decide kev.gguf \"I was charged twice\" --ask \"Is the customer angry?\"\n"
     "  bare decide lev.gguf \"The site is down\" --ask \"How urgent?\" --scale --option later --option today --option now\n"
     "  bare decide lev.gguf request.json\n",
     2, 2, "bare br gguf", NULL, cmd_decide},
    {CONVERT, "convert", NULL, "MODEL", "convert GGUF, PyTorch or MLX into a .bare/.br file",
     "MODEL is a GGUF file (all 23 GGML formats) or a PyTorch/MLX folder (config.json, tokenizer.json,\n"
     ".safetensors or pytorch_model*.bin). Writes 16 KB page-aligned 32x32 hardware tiles (.bare or .br)\n"
     "used zero-copy by both Metal GPU and ARM64 NEON/AMX. Never overwrites an existing file.\n\n"
     "By default, writes into the same folder as MODEL with the suffix matching the quantization\n"
     "(e.g. -b4, -b8, -bp4, -vq2m). Use -o / --output to choose a custom file or directory.\n\n"
     "When is .bare useful? Native GGUF Q4_0/Q5_K_M already saturates ~85-91 GB/s on M3, so a 1:1\n"
     "repack at the same bit-width gives ~same speed. Convert to .bare/.br when you want:\n"
     "  - BP4 progressive modes (--bp4 3/mix/mix2/2: +23-45% speed on one file) or zero-RAM --spec,\n"
     "  - compact native formats unavailable in GGUF (--vq2m ~3.1b, --vq3 3.5b, --vq2 2.5b),\n"
     "  - built-in re-quantization from Q8_0/F16/BF16, PyTorch/MLX import, or zero-copy B8 on Qwen3/Gemma4.\n"
     "Run 'bare help formats' for the full precision/compression table.\n\n"
     "Examples\n"
     "  bare convert model-Q4_0.gguf                   -> model-Q4_0-b4.bare (lossless B4)\n"
     "  bare convert model-Q8_0.gguf --bp4             -> model-Q8_0-bp4.bare (4-bit split bitplanes)\n"
     "  bare convert model-Q8_0.gguf --vq2m            -> model-Q8_0-vq2m.bare (compact mixed ~3.1b)\n"
     "  bare convert model-Q8_0.gguf --b8 -o model.br  -> model.br (custom output path)\n"
     "  bare convert Qwen3-0.6B/ --b8                  -> Qwen3-0.6B-b8.bare (PyTorch/MLX folder)\n",
     1, 1, "gguf safetensors bin", NULL, cmd_convert},
    {QUANTIZ, "quantiz", "quantize", "FILE --FORMAT", "re-quantize a .bare/.br file to another format",
     "Writes a new .bare/.br file (preserving .br if the input ends in .br) with re-quantized layer\n"
     "matrices (embeddings, output matrix and norms are copied unchanged). Never overwrites existing files.\n"
     "By default, writes into the same folder with the new quantization suffix (replacing any trailing\n"
     "format suffix such as -b8). Use -o / --output to choose a custom file or directory.\n\n"
     "Note: lowering bits reduces RAM and increases speed at some precision cost; raising bits never\n"
     "recovers lost precision -- always start from your widest source (F16/BF16/Q8_0 or B8/B16).\n"
     "Exception: B4 -> BP4 is 100% bit-exact lossless. Run 'bare help formats' for the full guide.\n\n"
     "Examples\n"
     "  bare quantiz model-Q8_0-b8.bare --bp4          -> model-Q8_0-bp4.bare (4.5 bpw)\n"
     "  bare quantiz model-Q8_0-b8.br --vq3            -> model-Q8_0-vq3.br (3.5 bpw)\n"
     "  bare quantiz model-Q8_0-b8.bare --b6 -o small.br\n",
     1, 1, "bare br", NULL, cmd_quantiz},
    {AUDIT, "audit", NULL, "[FILE]", "check this Mac's kernels, or verify a model file",
     "Without FILE: checks the chip, SIMD/AMX extensions, and every tile format on CPU and GPU against\n"
     "double-precision arithmetic. With a .bare/.br or .gguf FILE: verifies its directory, SHA-256 hash,\n"
     "and every weight. Exit status 1 when something is wrong.\n\n"
     "Examples\n"
     "  bare audit\n"
     "  bare audit model.bare\n"
     "  bare audit model.br --run --app\n",
     0, 1, "bare br gguf", NULL, cmd_audit},
    {COMPLETIONS, "completions", NULL, "fish|zsh|bash", "print shell completion scripts",
     "Fish (works for BOTH ./bare and bare, even when bare is not in $PATH):\n"
     "  ./bare completions fish > ~/.config/fish/conf.d/bare.fish\n"
     "  # Or, if bare is installed in $PATH:\n"
     "  bare completions fish > ~/.config/fish/completions/bare.fish\n\n"
     "Zsh (in ~/.zshrc, after compinit):\n"
     "  eval \"$(./bare completions zsh)\"\n\n"
     "Bash (in ~/.bashrc):\n"
     "  eval \"$(./bare completions bash)\"\n",
     1, 1, NULL, "fish zsh bash", cmd_completions},
    {HELP, "help", NULL, "[COMMAND|formats]", "explain a command, or show the .bare format guide", NULL,
     0, 1, NULL, "infere conversational chat server serve decide convert quantiz quantize audit completions formats", cmd_help},
    {0}
};

#define TITLE(of, text) {of, NULL, 0, NULL, 0, NULL, 0, 0, text, NULL}
const option options[] = {
    {EVERY, "help", 'h', NULL, 'b', &opt.help, 1, 0, "explain this command", NULL},
    {EVERY, "version", 'V', NULL, 'b', &opt.version, 1, 0, "print version", NULL},
    {EVERY, "verbose", 'v', NULL, '+', &opt.verbose, 1, 3, "increase verbosity (-v info, -vv details, -vvv trace)", NULL},
    {CONVERT | QUANTIZ, "output", 'o', "FILE", 's', &opt.output, 0, 0, "output .bare/.br file or folder (default: same folder with quant suffix)", "path"},
    {RUN, "tokens", 'n', "N", 'i', &opt.tokens, 1, 1000000, "most tokens to generate (default 512)", NULL},
    {LOADS, "context", 'c', "N", 'i', &opt.context, 1, 1000000, "size of the context in tokens (default 4096)", NULL},
    {LOADS, "memory", 0, "GB", 'f', &opt.memory, 0.5, 4096, "models with experts: memory for the weights, the rest stays on disk (default: free)", NULL},
    {LOADS, "threads", 't', "N", 'i', &opt.threads, 1, 64, "CPU threads (default: performance cores)", NULL},
    {INFERE, "bench", 0, NULL, 'b', &opt.bench, 1, 0, "measure speed instead, without a prompt", NULL},
    {RUN, "warmup", 0, NULL, 'b', &opt.warmup, 1, 0, "warm up GPU/CPU clocks, pipelines and caches before serving", NULL},
    {INFERE | CONVERSATIONAL, "stats", 0, NULL, 'b', &opt.stats, 1, 0, "show peak RAM, memory bandwidth, CPU and GPU usage", NULL},

    TITLE(DECIDE, "Question"),
    {DECIDE, "ask", 'q', "TEXT", 's', &opt.ask, 0, 0, "the question about STATE", NULL},
    {DECIDE, "option", 'o', "NAME", 'S', opt.choices, 0, 0, "a possible answer, \"NAME\" or \"NAME: DESCRIPTION\" (2 to 255 times)", NULL},
    {DECIDE, "scale", 0, NULL, 'b', &opt.scale, 1, 0, "the options are levels of a scale, lowest first", NULL},

    TITLE(SERVER, "Network"),
    {SERVER, "host", 0, "ADDR", 's', &opt.host, 0, 0, "bind address (default 127.0.0.1)", NULL},
    {SERVER, "port", 'p', "PORT", 'i', &opt.port, 1, 65535, "TCP port to listen on (default 8080)", NULL},

    TITLE(LOADS, "Where"),
    {LOADS, "gcpu", 0, NULL, 'b', &opt.side, SIDE_MIXED, 0, "Metal and AMX share the prompt, Metal generates, NEON scores the output (default)", NULL},
    {LOADS, "gpu", 0, NULL, 'b', &opt.side, SIDE_GPU, 0, "Metal for every layer (no hybrid CPU prefill)", NULL},
    {LOADS, "cpu", 0, NULL, 'b', &opt.side, SIDE_CPU, 0, "NEON on P+E cores, and AMX/SME matrix unit for prompts", NULL},
    {RUN, "fast", 0, NULL, 'b', &opt.fast, 1, 0, "faster decode: 4-bit W4 on Qwen3 Q8_0, or 3-bit H3 on BP4 models", NULL},
    {RUN, "bp4", 0, "MODE", 's', &opt.bp4_mode, 0, 0, "BP4 bitplane mode: 4/exact (4.5b), 3/h3 (3.5b), mix (~3.0b), mix2 (~2.7b), 2/h2 (2.5b)",
     "4 exact 3 h3 mix mix2 2 h2"},
    {RUN, "spec", 0, NULL, 'b', &opt.spec, 1, 0, "speculative decoding with a draft from the model itself, exact output", NULL},
    {RUN, "draft-model", 0, "FILE", 's', &opt.draft_model, 0, 0, "small draft model (.gguf, .bare or .br) for exact speculative decoding",
     "file:bare br gguf"},
    {RUN, "draft", 0, "N", 'i', &opt.draft, 0, SPEC_DRAFT_MAX, "draft tokens per step of --spec (0 = adaptive, 1 to 15)", NULL},
    {RUN, "spec-topm", 0, "N", 'i', &opt.spec_topm, 1, OLR_K_MAX, NULL, NULL},

    TITLE(RUN, "Prompt"),
    {RUN, "system", 's', "TEXT", 's', &opt.system, 0, 0, "default system prompt", NULL},
    {RUN, "think", 0, NULL, 'b', &opt.think, 1, 0, "let the model reason first", NULL},
    {RUN, "no-think", 0, NULL, 'b', &opt.think, 0, 0, "answer at once (default)", NULL},
    {INFERE, "jinja", 0, NULL, 'b', &opt.jinja, 1, 0, "use the chat template of the file instead of the built-in one", NULL},
    {INFERE | CONVERSATIONAL, "raw", 0, NULL, 'b', &opt.raw, 1, 0, "complete the prompt as it is, without a chat template", NULL},
    {INFERE, "show-prompt", 0, NULL, 'b', &opt.show_prompt, 1, 0, "print the final prompt on stderr", NULL},

    TITLE(RUN, "Sampling (default: model card)"),
    {RUN, "temp", 0, "T", 'f', &opt.temp, 0, 100, "temperature, 0 = always the most likely token", NULL},
    {RUN, "top-p", 0, "P", 'f', &opt.top_p, 1e-6, 1, "keep the most likely tokens that add up to P", NULL},
    {RUN, "top-k", 0, "K", 'i', &opt.top_k, 0, TOP_K_MAX, "keep the K most likely tokens, up to 256 (0 = 256)", NULL},
    {RUN, "min-p", 0, "P", 'f', &opt.min_p, 0, 1, "drop tokens less likely than P times the best (default 0)", NULL},
    {RUN, "presence", 0, "P", 'f', &opt.presence, -10, 10, "subtract P from the logits of tokens already generated", NULL},
    {RUN, "presence-penalty", 0, "P", 'f', &opt.presence, -10, 10, NULL, NULL},
    {RUN, "repeat-penalty", 0, "R", 'f', &opt.repeat, 0.1, 10, "divide the logits of recent tokens by R (default 1 = off)", NULL},
    {RUN, "repeat-last-n", 0, "N", 'i', &opt.repeat_last, -1, 1000000, "what recent means (default 64, -1 = all, 0 = off)", NULL},
    {RUN, "freq-penalty", 0, "F", 'f', &opt.freq, -10, 10, "subtract F for each recent occurrence (default 0)", NULL},
    {RUN, "seed", 0, "S", 'u', &opt.seed, 0, 0, "whole number that makes the output reproducible", NULL},
    {RUN, "stop", 0, "TEXT", 'S', opt.stops, 0, 0, "stop before TEXT (up to 16 times)", NULL},

    TITLE(CONVERT | QUANTIZ, "Format (smallest/fastest to highest precision; see 'bare help formats')"),
    {CONVERT | QUANTIZ, "vq2", 0, NULL, 'b', &opt.format, PACK_VQ2, 0, "2.50 bpw | 2D Gaussian VQ LUT (6.4x vs FP16; extreme compression, noticeable loss)", NULL},
    {CONVERT | QUANTIZ, "b2", 0, NULL, 'b', &opt.format, PACK_B2, 0, "3.00 bpw | 2-bit affine + min (5.3x vs FP16; emergency low-RAM)", NULL},
    {CONVERT | QUANTIZ, "vq2m", 0, NULL, 'b', &opt.format, PACK_VQ2M, 0, "3.10 bpw | smart mixed VQ2/B3/B4 (5.2x vs FP16; best compact ~3b quality)", NULL},
    {CONVERT | QUANTIZ, "b3", 0, NULL, 'b', &opt.format, PACK_B3, 0, "3.50 bpw | 3-bit symmetric (4.6x vs FP16; uniform compact)", NULL},
    {CONVERT | QUANTIZ, "vq3", 0, NULL, 'b', &opt.format, PACK_VQ3, 0, "3.50 bpw | 2D Gaussian 64-centroid VQ LUT (4.6x vs FP16; +1.7 dB vs B3/BP4-H3)", NULL},
    {CONVERT | QUANTIZ, "bp4", 0, NULL, 'b', &opt.format, PACK_BP4, 0, "4.50 bpw | 4-bit split bitplanes (3.6x; lossless B4 + --bp4 3/mix/2 + zero-RAM --spec) [recommended]", NULL},
    {CONVERT | QUANTIZ, "b4", 0, NULL, 'b', &opt.format, PACK_B4, 0, "4.50 bpw | 4-bit symmetric (3.6x; lossless from Q4_0, fast standard 4-bit)", NULL},
    {CONVERT | QUANTIZ, "b4a", 0, NULL, 'b', &opt.format, PACK_B4A, 0, "5.00 bpw | 4-bit affine + min (3.2x; lossless from Q4_1/Q4_K/MLX 4-bit)", NULL},
    {CONVERT | QUANTIZ, "b5", 0, NULL, 'b', &opt.format, PACK_B5, 0, "6.00 bpw | 5-bit affine + min (2.7x; lossless from Q5_K/MLX 5-bit, near-lossless)", NULL},
    {CONVERT | QUANTIZ, "b6", 0, NULL, 'b', &opt.format, PACK_B6, 0, "6.50 bpw | 6-bit symmetric (2.5x; near-Q8 quality, ~22% smaller than B8)", NULL},
    {CONVERT | QUANTIZ, "b8", 0, NULL, 'b', &opt.format, PACK_B8, 0, "8.50 bpw | 8-bit symmetric (1.9x; lossless from Q8_0, reference quality)", NULL},
    {CONVERT | QUANTIZ, "b16", 0, NULL, 'b', &opt.format, PACK_B16, 0, "16.0 bpw | FP16 half precision (1.0x; exact from F16/BF16/F32)", NULL},

    {AUDIT, "run", 0, NULL, 'b', &opt.run, 1, 0, "also load FILE and predict a known text on CPU and GPU", NULL},
    {AUDIT, "app", 0, NULL, 'b', &opt.app, 1, 0, "also check this computer when FILE is provided", NULL},
    {0}
};

// ---- Terminal color & unified bare diagnostics (non-bold red / orange / green "bare")

static int term_256color(void) {
    const char *ct = getenv("COLORTERM");
    if (ct && *ct) return 1;
    const char *term = getenv("TERM");
    if (!term || !*term) return 0;
    return strstr(term, "256") != NULL || strstr(term, "direct") != NULL ||
           strstr(term, "truecolor") != NULL || strstr(term, "kitty") != NULL ||
           strstr(term, "ghostty") != NULL || strstr(term, "alacritty") != NULL ||
           strstr(term, "wezterm") != NULL || strstr(term, "xterm") != NULL ||
           strstr(term, "tmux") != NULL || strstr(term, "screen") != NULL;
}

int bare_tty_color(FILE *to) {
    const char *nc = getenv("NO_COLOR");
    if (nc && *nc) return 0;
    const char *cf = getenv("CLICOLOR_FORCE");
    if (cf && *cf && strcmp(cf, "0") != 0) return 1;
    const char *term = getenv("TERM");
    if (term && !strcmp(term, "dumb")) return 0;
    return isatty(fileno(to)) != 0;
}

const char *bare_ansi_red(FILE *to)    { return bare_tty_color(to) ? "\033[31m" : ""; }
const char *bare_ansi_orange(FILE *to) { return bare_tty_color(to) ? (term_256color() ? "\033[38;5;208m" : "\033[33m") : ""; }
const char *bare_ansi_green(FILE *to)  { return bare_tty_color(to) ? "\033[32m" : ""; }
const char *bare_ansi_cyan(FILE *to)   { return bare_tty_color(to) ? "\033[36m" : ""; }
const char *bare_ansi_dim(FILE *to)    { return bare_tty_color(to) ? "\033[2m" : ""; }
const char *bare_ansi_reset(FILE *to)  { return bare_tty_color(to) ? "\033[0m" : ""; }

static void emit_bare_prefix(FILE *to, int level) {
    const char *col = level == BARE_ERR  ? bare_ansi_red(to)
                    : level == BARE_WARN ? bare_ansi_orange(to)
                                         : bare_ansi_green(to);
    if (*col) fprintf(to, "%sbare\033[0m: ", col);
    else fputs("bare: ", to);
}

static void bare_vmsg(FILE *to, int level, const char *fmt, va_list a) {
    if (level == BARE_WARN) {
        cli_progress_pause();
        emit_bare_prefix(to, level);
        vfprintf(to, fmt, a);
        fputc('\n', to);
        fflush(to);
        cli_progress_resume();
        return;
    }
    cli_load_stop();
    emit_bare_prefix(to, level);
    vfprintf(to, fmt, a);
    fputc('\n', to);
    fflush(to);
}

void bare_msg(FILE *to, int level, const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    bare_vmsg(to, level, fmt, a);
    va_end(a);
}

void bare_err(const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    bare_vmsg(stderr, BARE_ERR, fmt, a);
    va_end(a);
}

void bare_warn(const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    bare_vmsg(stderr, BARE_WARN, fmt, a);
    va_end(a);
}

void bare_ok(FILE *to, const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    bare_vmsg(to, BARE_OK, fmt, a);
    va_end(a);
}

int bare_verbose(void) { return opt.verbose; }

void bare_log(int level, const char *fmt, ...) {
    if (opt.verbose < level) return;
    va_list a;
    cli_progress_pause();
    const char *D = bare_ansi_dim(stderr), *R = bare_ansi_reset(stderr);
    fprintf(stderr, "%sbare: ", D);
    va_start(a, fmt);
    vfprintf(stderr, fmt, a);
    va_end(a);
    fprintf(stderr, "%s\n", R);
    fflush(stderr);
    cli_progress_resume();
}

extern id MTLCreateSystemDefaultDevice(void);
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *pool);

void cli_version(FILE *to) {
    const char *D = bare_ansi_dim(to), *R = bare_ansi_reset(to);
    fprintf(to, "bare %s %s(.bare format %d)%s\n", BARE_RELEASE, D, BARE_VERSION, R);
    if (opt.verbose < 1) return;
    char chip[64] = "?", os[32] = "?";
    int32_t i8mm = 0;
    int64_t ram = 0;
    size_t sz = sizeof chip; sysctlbyname("machdep.cpu.brand_string", chip, &sz, NULL, 0);
    sz = sizeof os; sysctlbyname("kern.osproductversion", os, &sz, NULL, 0);
    sz = sizeof ram; sysctlbyname("hw.memsize", &ram, &sz, NULL, 0);
    sz = sizeof i8mm; sysctlbyname("hw.optional.arm.FEAT_I8MM", &i8mm, &sz, NULL, 0);
    fprintf(to, "  %schip%s   %s (%lldP + %lldE cores, %lld GB)\n", D, R, chip, cli_cores(0), cli_cores(1), ram >> 30);
    fprintf(to, "  %sos%s     macOS %s\n", D, R, os);
    fprintf(to, "  %scpu%s    NEON%s%s%s\n", D, R,
            i8mm ? " i8mm" : " (no i8mm)",
            amx_fp_available() ? ", AMX" : "",
            sme_available() ? ", SME" : "");
    if (opt.verbose >= 2) {
        void *pool = objc_autoreleasePoolPush();
        id dev = MTLCreateSystemDefaultDevice();
        if (dev) {
            id nm = ((id (*)(id, SEL))objc_msgSend)(dev, sel_registerName("name"));
            const char *gname = nm ? ((const char *(*)(id, SEL))objc_msgSend)(nm, sel_registerName("UTF8String")) : "?";
            fprintf(to, "  %sgpu%s    %s (Metal)\n", D, R, gname);
        } else {
            fprintf(to, "  %sgpu%s    unavailable\n", D, R);
        }
        objc_autoreleasePoolPop(pool);
        fprintf(to, "  %sbuild%s  %s\n", D, R, __VERSION__);
    }
}

_Noreturn void bare_die(const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    bare_vmsg(stderr, BARE_ERR, fmt, a);
    va_end(a);
    exit(1);
}

_Noreturn void bare_fail(const char *fmt, int64_t a, int64_t b) {
    cli_load_stop();
    emit_bare_prefix(stderr, BARE_ERR);
    #pragma clang diagnostic push
    #pragma clang diagnostic ignored "-Wformat-nonliteral"
    fprintf(stderr, fmt, a, b);
    #pragma clang diagnostic pop
    fputc('\n', stderr);
    fflush(stderr);
    exit(1);
}

// ---- Command & option parsing

// Small bounded Levenshtein distance for "did you mean ...?" hints on CLI typos.
static int edit_dist(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (la > 31 || lb > 31) return 99;
    int d[32][32];
    for (size_t i = 0; i <= la; i++) d[i][0] = (int)i;
    for (size_t j = 0; j <= lb; j++) d[0][j] = (int)j;
    for (size_t i = 1; i <= la; i++) {
        for (size_t j = 1; j <= lb; j++) {
            int sub = d[i - 1][j - 1] + (a[i - 1] != b[j - 1]);
            int ins = d[i][j - 1] + 1, del = d[i - 1][j] + 1;
            int m = ins < del ? ins : del;
            d[i][j] = sub < m ? sub : m;
        }
    }
    return d[la][lb];
}

const char *cli_suggest_command(const char *s) {
    const char *best = NULL;
    int bd = 3;
    for (const command *c = commands; c->id; c++) {
        int d = edit_dist(s, c->name);
        if (d < bd) { bd = d; best = c->name; }
        if (c->also) {
            int da = edit_dist(s, c->also);
            if (da < bd) { bd = da; best = c->also; }
        }
    }
    return best;
}

static const char *suggest_option(const command *c, const char *raw) {
    char s[32];
    const char *eq = strchr(raw, '=');
    size_t len = eq ? (size_t)(eq - raw) : strlen(raw);
    if (len == 0 || len >= sizeof s) return NULL;
    for (size_t i = 0; i < len; i++) s[i] = raw[i] == '_' ? '-' : raw[i];
    s[len] = 0;

    const char *best = NULL;
    int bd = 3;
    for (const option *o = options; o->of; o++) {
        if (!(o->of & c->id) || !o->name || !o->help) continue;
        int d = edit_dist(s, o->name);
        if (d < bd) { bd = d; best = o->name; }
    }
    return best;
}

const command *cli_command(const char *name) {
    for (const command *c = commands; c->id; c++)
        if (!strcmp(name, c->name) || (c->also && !strcmp(name, c->also))) return c;
    return NULL;
}

void cli_wrong(const command *c, const char *fmt, ...) {
    va_list a;
    cli_load_stop();
    emit_bare_prefix(stderr, BARE_ERR);
    va_start(a, fmt);
    vfprintf(stderr, fmt, a);
    va_end(a);
    const char *D = bare_ansi_dim(stderr), *R = bare_ansi_reset(stderr);
    if (c)
        fprintf(stderr, "\n%s  usage: bare %s %s [--options]\n  help:  bare help %s%s\n", D, c->name, c->args, c->name, R);
    else
        fprintf(stderr, "\n%s  usage: bare COMMAND [ARGS] [--options]\n  help:  bare help%s\n", D, R);
    exit(2);
}

static const option *named(const command *c, const char *name, size_t len) {
    char s[32];
    if (len >= sizeof s) return NULL;
    for (size_t i = 0; i < len; i++) s[i] = name[i] == '_' ? '-' : name[i];
    s[len] = 0;
    for (const option *o = options; o->of; o++)
        if ((o->of & c->id) && o->name && !strcmp(s, o->name)) return o;
    return NULL;
}

static void set(const command *c, const option *o, const char *v) {
    char *end = NULL;
    switch (o->kind) {
    case 'b':
        if (o->to == &opt.format && opt.format != PACK_AUTO && opt.format != (int)o->low)
            cli_wrong(c, "cannot combine multiple output formats ('--%s' conflicts with an earlier format flag)", o->name);
        *(int *)o->to = (int)o->low;
        return;
    case '+': {
        int *p = (int *)o->to;
        *p += (int)o->low;
        if (*p > (int)o->high) *p = (int)o->high;
        return;
    }
    case 's':
        if (o->to == &opt.output && !*v) cli_wrong(c, "'--%s' path cannot be empty", o->name);
        *(const char **)o->to = v;
        return;
    case 'S':
        if (!*v) cli_wrong(c, "'--%s' value cannot be empty", o->name);
        if (o->to == opt.choices) {
            if (opt.n_choices == MAX_CHOICES) cli_wrong(c, "'--%s' cannot be specified more than %d times", o->name, MAX_CHOICES);
            opt.choices[opt.n_choices++] = v;
            return;
        }
        if (opt.n_stops == MAX_STOPS) cli_wrong(c, "'--%s' cannot be specified more than %d times", o->name, MAX_STOPS);
        opt.stops[opt.n_stops++] = v;
        return;
    case 'u':
        if (*v == '-') cli_wrong(c, "'--%s': '%s' must be a non-negative integer", o->name, v);
        *(uint64_t *)o->to = strtoull(v, &end, 0);
        if (*end || end == v) cli_wrong(c, "'--%s': '%s' must be a non-negative integer", o->name, v);
        opt.has_seed = 1;
        return;
    case 'i': {
        long long n = strtoll(v, &end, 10);
        if (*end || end == v || (double)n < o->low || (double)n > o->high)
            cli_wrong(c, "'--%s': '%s' must be an integer between %g and %.0f", o->name, v, o->low, o->high);
        *(int64_t *)o->to = n;
        return;
    }
    case 'f': {
        float x = strtof(v, &end);
        if (*end || end == v || !(x >= (float)o->low && x <= (float)o->high))
            cli_wrong(c, "'--%s': '%s' must be a number between %g and %g", o->name, v, o->low, o->high);
        *(float *)o->to = x;
        return;
    }
    }
}

int cli_parse(const command *c, int argc, char **argv, char **arg) {
    int n = 0, plain = 0;                                   // plain: after --
    for (int i = 0; i < argc; i++) {
        char *a = argv[i];
        if (plain || a[0] != '-' || !a[1]) {
            if (n == c->most) {
                if (c->id == INFERE)
                    cli_wrong(c, "unexpected argument '%s' (put quotes around multi-word prompts)", a);
                if (c->id == CONVERT || c->id == QUANTIZ)
                    cli_wrong(c, "unexpected argument '%s' (use -o / --output FILE to set the output path)", a);
                cli_wrong(c, "unexpected argument '%s'", a);
            }
            arg[n++] = a;
            continue;
        }
        if (!strcmp(a, "--")) { plain = 1; continue; }
        const option *o = NULL;
        const char *value = NULL;
        if (a[1] == '-') {
            value = strchr(a, '=');
            o = named(c, a + 2, value ? (size_t)(value - a) - 2 : strlen(a + 2));
            if (value) value++;
        } else if (a[1] == 'v') {
            int all_v = 1, nv = 0;
            for (const char *p = a + 1; *p; p++) {
                if (*p != 'v') { all_v = 0; break; }
                nv++;
            }
            if (all_v) {
                opt.verbose += nv;
                if (opt.verbose > 3) opt.verbose = 3;
                continue;
            }
        } else if (!a[2]) {
            for (o = options; o->of && !((o->of & c->id) && o->letter == a[1]); o++) {}
        }
        if (!o || !o->of) {
            const char *hint = (a[1] == '-') ? suggest_option(c, a + 2) : NULL;
            if (hint) cli_wrong(c, "unknown option '%s' for '%s' (did you mean '--%s'?)", a, c->name, hint);
            cli_wrong(c, "'%s' has no option '%s'", c->name, a);
        }
        if (!o->arg && value) cli_wrong(c, "'--%s' does not take a value", o->name);
        if (o->arg && !value && !(value = i + 1 < argc ? argv[++i] : NULL))
            cli_wrong(c, "'--%s' requires a value (%s)", o->name, o->arg);
        set(c, o, value);
    }
    if (!opt.help && !opt.version && n < c->least) cli_wrong(c, "'%s' requires %s", c->name, c->args);
    return n;
}

// ---- Help & format guide

void cli_formats(FILE *to) {
    int col = bare_tty_color(to);
    const char *B = col ? "\033[1m" : "", *C = bare_ansi_cyan(to), *D = bare_ansi_dim(to), *R = bare_ansi_reset(to);
    fprintf(to,
        "%s.bare v2 hardware tile format%s %s(extensions: .bare / .br, magic: BARE)%s\n\n"
        "When does .bare actually help vs running .gguf directly?\n"
        "  - Note: BareInference runs GGUF zero-copy too (~85-91 GB/s on M3 for Q4_0/Q5_K_M), so a 1:1\n"
        "    conversion at the same bit-width (e.g. Q4_0.gguf -> B4/BP4 exact) has almost identical speed.\n"
        "  - Convert to .bare when you want:\n"
        "      1. BP4 progressive modes (--bp4 3/mix/mix2/2: +23-45%% tok/s from one file) or zero-RAM --spec.\n"
        "      2. Compact native formats unavailable in GGUF (--vq2m ~3.1 bpw: +35%% speed, -26%% RAM vs 4-bit).\n"
        "      3. Re-quantizing a wider GGUF (Q8_0/F16 -> --bp4/--vq2m/--b6) without external tools.\n"
        "      4. Importing PyTorch (.safetensors/.bin) or MLX folders (bit-exact MLX 2-5b) without Python.\n"
        "      5. Avoiding the private G8 RAM copy on Q8_0 Qwen3 / Gemma 4 E2B (B8 stays zero-copy mmap).\n"
        "  - Embeddings, output.weight and 1D norms/biases are always copied unchanged.\n\n"
        "%s1. Format comparison (layer weights)%s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %s--------------------------------------------------------------------------------------------------------%s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n"
        "  %-7s %-5s %-9s %-12s %-11s %-17s %s\n\n"
        "%s2. Lossless 1:1 auto mode%s ('bare convert model.gguf' with no --FORMAT flag; writes model-<fmt>.bare)\n"
        "  Q2_K/TQ1/TQ2 -> B2 (3.0b)   Q3_K -> B3 (3.5b)        Q4_0 -> B4 (4.5b, bit-exact)\n"
        "  Q4_1/Q4_K/IQ3 -> B4A (5.0b) IQ4_NL/XS -> B4I (4.5b)  MXFP4 -> B4M (4.5b)\n"
        "  Q5_0/1/K     -> B5 (6.0b)   Q6_K -> B6 (6.5b)        Q8_0 -> B8 (8.5b, bit-exact)\n"
        "  F16/BF16/F32 -> B16 (16b)   MLX 2-4b -> B4A, MLX 5b -> B5, MLX 6/8b -> B8\n\n"
        "%s3. Which format to choose?%s\n"
        "  - %sAlready have a Q4_0/Q4_K/Q5_K GGUF at target precision?%s  Keep the .gguf (already ~85-91 GB/s!)\n"
        "  - %sBest all-rounder .bare 4-bit (recommended):%s              --bp4 (exact B4 + --bp4 3/mix/mix2/2 + --spec)\n"
        "  - %sTight on RAM / want +35%% speed over 4-bit:%s              --vq2m (~3.1 bpw, keeps L0/Llast/O in 4-bit)\n"
        "  - %sHigher accuracy than 4-bit, smaller than Q8:%s             --b4a (5.0b), --b5 (6.0b) or --b6 (6.5b)\n"
        "  - %sReference / near-lossless precision (or zero-copy Q8):%s   --b8 (8.5b) or --b16 (16b)\n\n"
        "%s4. BP4 progressive runtime modes%s (one .bare file, adjustable speed/precision at inference):\n"
        "  bare infere model-bp4.bare \"...\" --bp4 4     4.50 bpw (exact 4-bit, identical to B4)\n"
        "  bare infere model-bp4.bare \"...\" --bp4 3     3.50 bpw (H3: drops L1 plane, -22%% DRAM/BW)\n"
        "  bare infere model-bp4.bare \"...\" --bp4 mix   ~3.0 bpw (H2 middle layers, H3 on O/down/L0/Llast)\n"
        "  bare infere model-bp4.bare \"...\" --bp4 mix2  ~2.7 bpw (H2 everywhere except O/L0/Llast, -40%% BW)\n"
        "  bare infere model-bp4.bare \"...\" --bp4 2     2.50 bpw (H2: drops M1+L1 planes, -44%% DRAM/BW)\n"
        "  bare infere model-bp4.bare \"...\" --spec      exact 4-bit output using H2/H3 as zero-RAM self-draft\n\n"
        "%sNote:%s Always quantize from your widest source (F16/BF16/Q8_0). Re-quantizing up (e.g. B4 -> B8)\n"
        "grows the file without restoring lost precision. Only Q4_0 <-> B4 <-> BP4 and Q8_0 -> B8 are bit-exact.\n",
        B, R, D, R,
        C, R,
        "Flag", "Tile", "Bits/wt", "vs FP16", "~8B size*", "Precision", "When to use",
        D, R,
        "--vq2",  "VQ2",  "2.50 bpw", "6.4x (-84%)", "~2.7-3.3G", "Low (VQ 2D)",     "Extreme RAM limit / huge models",
        "--b2",   "B2",   "3.00 bpw", "5.3x (-81%)", "~3.1-3.7G", "Low (2b+min)",    "Emergency low-RAM fallback",
        "--vq2m", "VQ2M", "~3.1 bpw", "5.2x (-81%)", "~3.2-3.9G", "Good (~3b mix)",  "Best compact choice (<4-bit)",
        "--b3",   "B3",   "3.50 bpw", "4.6x (-78%)", "~3.6-4.2G", "Fair-Good (3b)",  "Uniform 3-bit, tight RAM",
        "--vq3",  "VQ3",  "3.50 bpw", "4.6x (-78%)", "~3.6-4.2G", "Good+ (64x2D VQ)", "Best 3.5-bit (+1.7 dB vs B3/BP4-H3)",
        "--bp4",  "BP4",  "4.50 bpw", "3.6x (-72%)", "~4.5-5.0G", "Very good (=B4)", "Recommended 4-bit (+ --bp4 / --spec)",
        "--b4",   "B4",   "4.50 bpw", "3.6x (-72%)", "~4.5-5.0G", "Very good (4b)",  "Fast standard 4-bit (exact Q4_0)",
        "--b4a",  "B4A",  "5.00 bpw", "3.2x (-69%)", "~4.9-5.5G", "Very good+ (4+m)", "Asymmetric 4-bit (exact Q4_1/Q4_K)",
        "--b5",   "B5",   "6.00 bpw", "2.7x (-62%)", "~5.8-6.4G", "Near-lossless",   "High quality (exact Q5_K/MLX 5b)",
        "--b6",   "B6",   "6.50 bpw", "2.5x (-59%)", "~6.2-6.8G", "Near-lossless",   "Near-Q8 quality, -22% vs B8",
        "--b8",   "B8",   "8.50 bpw", "1.9x (-47%)", "~8.0-8.5G", "Ref (~lossless)", "Reference quality (exact Q8_0)",
        "--b16",  "B16",  "16.0 bpw", "1.0x (0%)",   "~15-16G",   "Lossless FP16",   "Full half precision (F16/BF16)",
        C, R,
        C, R,
        B, R, B, R, B, R, B, R, B, R,
        C, R,
        B, R);
    fprintf(to, "%s* ~8B size depends on vocab/embedding format (e.g. Llama 3 128k vocab adds ~0.5-1.0 GB in Q4/Q8).%s\n", D, R);
}

static void print_cmd_row(FILE *to, const command *c, int col_w) {
    const char *C = bare_ansi_cyan(to), *D = bare_ansi_dim(to), *R = bare_ansi_reset(to);
    int vis = (int)strlen(c->name) + (c->args && *c->args ? 1 + (int)strlen(c->args) : 0);
    int pad = col_w - vis;
    if (pad < 2) pad = 2;
    if (c->args && *c->args)
        fprintf(to, "  %s%s%s %s%s%s%*s%s", C, c->name, R, D, c->args, R, pad, "", c->help);
    else
        fprintf(to, "  %s%s%s%*s%s", C, c->name, R, pad, "", c->help);
    if (c->also && c->id != INFERE)
        fprintf(to, " %s(alias: %s)%s", D, c->also, R);
    fputc('\n', to);
}

static void print_tip_row(FILE *to, const char *lhs, const char *rhs, int col_w) {
    const char *D = bare_ansi_dim(to), *R = bare_ansi_reset(to);
    int pad = col_w - (int)strlen(lhs);
    if (pad < 2) pad = 2;
    fprintf(to, "  %s%s%s%*s%s%s%s\n", D, lhs, R, pad, "", D, rhs, R);
}

static void print_more(FILE *to, const char *more, const char *H, const char *R) {
    for (const char *p = more; *p;) {
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if ((len == 8 && !memcmp(p, "Examples", 8)) || (len == 9 && !memcmp(p, "Endpoints", 9)))
            fprintf(to, "%s%.*s%s\n", H, (int)len, p, R);
        else
            fprintf(to, "%.*s\n", (int)len, p);
        p = nl ? nl + 1 : p + len;
    }
}

void cli_usage(const command *c, FILE *to) {
    int col = bare_tty_color(to);
    const char *H = col ? "\033[1m" : "", *C = bare_ansi_cyan(to), *D = bare_ansi_dim(to), *R = bare_ansi_reset(to);
    if (!c) {
        static const struct { const char *title; int mask; } groups[] = {
            {"Run",    INFERE | CONVERSATIONAL | SERVER | DECIDE},
            {"Models", CONVERT | QUANTIZ | AUDIT},
            {"Tools",  COMPLETIONS | HELP},
        };
        enum { COL_W = 29 };
        fprintf(to, "bare %s%s%s %s—%s language models on Apple Silicon\n\n"
                    "%sUsage%s\n"
                    "  bare %sCOMMAND%s %s[ARGS] [--options]%s\n",
                D, BARE_RELEASE, R, D, R,
                H, R, C, R, D, R);
        for (size_t g = 0; g < sizeof groups / sizeof *groups; g++) {
            fprintf(to, "\n%s%s%s\n", H, groups[g].title, R);
            for (const command *it = commands; it->id; it++)
                if (it->id & groups[g].mask) print_cmd_row(to, it, COL_W);
        }
        fprintf(to, "\n%sOptions%s\n", H, R);
        fprintf(to, "  %s-h%s, %s--help%s%*sshow help (or 'bare help COMMAND')\n", C, R, C, R, COL_W - 10, "");
        fprintf(to, "  %s-V%s, %s--version%s%*sprint version (add -v for system info)\n", C, R, C, R, COL_W - 13, "");
        fprintf(to, "  %s-v%s, %s-vv%s, %s-vvv%s, %s--verbose%s%*sincrease verbosity (info, details, trace)\n",
                C, R, C, R, C, R, C, R, COL_W - 24, "");
        fprintf(to, "\n%sMore%s\n", H, R);
        print_tip_row(to, "bare help COMMAND", "options and examples for COMMAND", COL_W);
        print_tip_row(to, "bare help formats", ".bare tile formats, compression and precision guide", COL_W);
        return;
    }

    fprintf(to, "%sUsage%s\n  bare %s%s%s", H, R, C, c->name, R);
    if (c->args && *c->args) fprintf(to, " %s%s%s", D, c->args, R);
    fprintf(to, " %s[--options]%s\n\n%s\n", D, R, c->help);
    if (c->more) { fputc('\n', to); print_more(to, c->more, H, R); }
    fprintf(to, "\n%sOptions%s\n", H, R);
    enum { OPT_W = 22 };
    for (const option *o = options; o->of; o++) {
        if (!(o->of & c->id) || !o->help) continue;
        if (!o->name) { fprintf(to, "\n%s%s%s\n", H, o->help, R); continue; }
        int vis = 2 + (int)strlen(o->name) + (o->arg ? 1 + (int)strlen(o->arg) : 0);
        int pad = OPT_W - vis;
        if (pad < 2) pad = 2;
        if (o->letter) fprintf(to, "  %s-%c%s, ", C, o->letter, R);
        else fputs("      ", to);
        fprintf(to, "%s--%s%s", C, o->name, R);
        if (o->arg) fprintf(to, " %s%s%s", D, o->arg, R);
        fprintf(to, "%*s%s\n", pad, "", o->help);
    }
}

int cmd_help(int n, char **arg) {
    if (n && (!strcmp(arg[0], "formats") || !strcmp(arg[0], "format") || !strcmp(arg[0], "bare") || !strcmp(arg[0], "br"))) {
        cli_formats(stdout);
        return 0;
    }
    const command *c = n ? cli_command(arg[0]) : NULL;
    if (n && !c) {
        const char *hint = cli_suggest_command(arg[0]);
        if (hint) cli_wrong(NULL, "unknown command '%s' (did you mean '%s'?)", arg[0], hint);
        cli_wrong(NULL, "unknown command '%s' (try 'bare help' or 'bare help formats')", arg[0]);
    }
    cli_usage(c, stdout);
    return 0;
}
