// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// bare quantiz MODEL without a format: writes the model in every smaller format, measures how far each one is from MODEL, and
// lets the user tick the ones to keep. Each file runs in a process of its own (bare quantiz --probe), one after the other.
#include "cli.h"
#include "gfile.h"
#include "gguf.h"
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

extern char **environ;

// ---------------------------------------------------------------- one model against the reference, in its own process

enum { MOST = 384, LEAST = 128 };                          // passes of one token, each of which ends in a prediction to compare
static const double PATIENCE = 6;                           // seconds: large models get fewer passes

static const char text[] =
    "La marée monte deux fois par jour parce que la Terre tourne sous deux bourrelets d'eau, l'un du côté de la Lune, l'autre à l'opposé. "
    "Le Soleil agit aussi : quand les trois astres sont alignés, les marées sont plus fortes.\n\n"
    "A hash table stores each value in a slot whose number is computed from its key. When two keys want the same slot, the table "
    "either keeps a short list there or looks for the next free slot. As long as the table is not too full, finding a value takes the "
    "same time whether it holds a hundred entries or a hundred million.\n\n"
    "def binary_search(items, target):\n    low, high = 0, len(items) - 1\n    while low <= high:\n        middle = (low + high) // 2\n"
    "        if items[middle] == target:\n            return middle\n        if items[middle] < target:\n            low = middle + 1\n"
    "        else:\n            high = middle - 1\n    return -1\n\n"
    "Question: A train leaves at 9:40 and arrives at 12:15. How long is the trip?\nAnswer: From 9:40 to 12:00 there are 2 hours and "
    "20 minutes, and 15 more minutes until 12:15. The trip takes 2 hours and 35 minutes.\n\n"
    "Pour faire du pain, on mélange de la farine, de l'eau, du sel et de la levure, puis on pétrit la pâte une dizaine de minutes. "
    "Elle repose ensuite jusqu'à doubler de volume : la levure transforme les sucres en gaz, que le gluten retient en petites bulles. "
    "On façonne, on laisse lever une seconde fois, et on cuit dans un four très chaud avec un peu de vapeur pour que la croûte soit fine.\n\n"
    "Rome was a small town on the Tiber before it ruled the Mediterranean. Its roads, laid in straight lines wherever the ground "
    "allowed, let an army or a letter cross the empire in a few weeks. Many of them are still visible, and some modern roads "
    "follow exactly the same route.\n\n"
    "SELECT customer.name, COUNT(*) AS orders FROM customer JOIN purchase ON purchase.customer_id = customer.id "
    "WHERE purchase.year = 2024 GROUP BY customer.name ORDER BY orders DESC LIMIT 10;\n\n"
    "Water boils at 100 degrees Celsius at sea level, but at about 93 degrees on a mountain 2000 metres high, because the air presses "
    "less on its surface. That is why pasta takes longer to cook there.";

typedef struct { int64_t passes, words; } head;             // of the reference file; then the log-probabilities of every pass

static void log_probabilities(float *x, int64_t n) {
    float top = x[0];
    double sum = 0;
    for (int64_t i = 1; i < n; i++) if (x[i] > top) top = x[i];
    for (int64_t i = 0; i < n; i++) sum += (double)expf(x[i] - top);
    float less = top + (float)log(sum);
    for (int64_t i = 0; i < n; i++) x[i] -= less;
}

int cli_probe(const char *path, const char *reference) {
    static engine e;
    static tokenizer t;
    model_cpu = 1;
    model_load(&e, &t, path, 1024, cli_cores(0), 0);
    bare_fetch_wait();
    model_screen_wait(&e);
    model_cpu_init(&e);
    tokenizer_init(&t);
    static int32_t tok[sizeof text + 8];
    int64_t n = tokenize(&t, text, sizeof text - 1, tok), V = e.n_vocab, most = n - 1 < MOST ? n - 1 : MOST;
    head h = {0, V};
    int writes = access(reference, F_OK) != 0;
    FILE *f = fopen(reference, writes ? "wbx" : "rb");
    if (!f || (writes ? fwrite(&h, sizeof h, 1, f) : fread(&h, sizeof h, 1, f)) != 1) bare_die("cannot open %s: %s", reference, strerror(errno));
    if (h.words != V || h.passes > most) bare_die("internal: the reference is of another model");
    float *q = malloc((size_t)V * 4), *p = malloc((size_t)V * 4);
    if (!q || !p) bare_die("out of memory");
    double apart = 0, unlikely = 0, t0 = 0;
    int64_t same = 0, i = 0;
    for (; i < (writes ? most : h.passes); i++) {
        model_forward(&e, tok + i, 1, i, WANT_ALL);
        memcpy(q, e.logits, (size_t)V * 4);
        log_probabilities(q, V);
        unlikely -= (double)q[tok[i + 1]];
        if (writes) {
            if (fwrite(q, 4, (size_t)V, f) != (size_t)V) bare_die("cannot write %s: %s", reference, strerror(errno));
            if (i == 1) t0 = cli_now();                     // the first passes read the file from the disk
            if (i == 9) { int64_t fit = (int64_t)(PATIENCE / ((cli_now() - t0) / 8)); if (fit < most) most = fit < LEAST ? (most < LEAST ? most : LEAST) : fit; }
            continue;
        }
        if (fread(p, 4, (size_t)V, f) != (size_t)V) bare_die("cannot read %s", reference);
        int64_t a = 0, b = 0;
        for (int64_t v = 0; v < V; v++) {
            if (p[v] > -30) apart += (double)(expf(p[v]) * (p[v] - q[v]));
            if (p[v] > p[a]) a = v;
            if (q[v] > q[b]) b = v;
        }
        same += a == b;
    }
    if (writes) {
        h.passes = same = i;
        if (fseek(f, 0, SEEK_SET) || fwrite(&h, sizeof h, 1, f) != 1) bare_die("cannot write %s: %s", reference, strerror(errno));
    }
    if (fclose(f)) bare_die("cannot write %s: %s", reference, strerror(errno));
    double k = i ? 1.0 / (double)i : 0;
    printf("probe %.6f %.4f %.4f %.0f %lld\n", apart * k, (double)same * k, exp(unlikely * k), cli_step_bytes(&e, 256), i);
    return 0;
}

// ---------------------------------------------------------------- what is left behind when the user stops it

static char room[PATH_MAX];                                 // the folder with the files being compared
static char made[24][PATH_MAX];
static volatile sig_atomic_t n_made, child, raw_mode;
static struct termios before;

static void sweep(void) {                                   // only what a signal handler may call
    if (raw_mode) { tcsetattr(STDIN_FILENO, TCSANOW, &before); (void)!write(STDOUT_FILENO, "\033[?25h\033[?7h", 11); raw_mode = 0; }
    for (int i = 0; i < n_made; i++) if (made[i][0]) unlink(made[i]);
    if (room[0]) rmdir(room);
    room[0] = 0;
}
static void stopped(int sig) {
    if (child > 0) kill((pid_t)child, SIGTERM);
    sweep();
    _exit(128 + sig);
}
static const char *file_in_room(const char *name) {
    char *p = made[n_made];
    if (n_made + 1 >= (int)(sizeof made / sizeof *made) || snprintf(p, PATH_MAX, "%s/%s", room, name) >= PATH_MAX) bare_die("path too long: %s", room);
    n_made++;
    return p;
}

// ---------------------------------------------------------------- the formats

typedef struct {
    const char *name;
    int mode;
    double bits;                                            // about: only to leave out what is not smaller
    // measured
    const char *file;
    char final[PATH_MAX];
    int64_t size, passes;
    double exact, apart, same, perplexity, step;
    int done, kept, there, beaten, advice, ticked;
} candidate;

#define F(n, m, b) {.name = n, .mode = m, .bits = b}
static candidate all[] = {
    F("b8", PACK_B8, 8.5), F("b6", PACK_B6, 6.5), F("b5", PACK_B5, 6), F("b4a", PACK_B4A, 5), F("bp4", PACK_BP4, 4.5), F("b4as", PACK_B4AS, 4.25),
    F("b4s", PACK_B4S, 4.125), F("vq3", PACK_VQ3, 3.5), F("vq3s", PACK_VQ3S, 3.125), F("vq2m", PACK_VQ2M, 2.9), F("vq2s", PACK_VQ2S, 2.125)};
enum { N = sizeof all / sizeof *all };

static const struct { double apart; const char *what; } classes[] = {       // divergence from the source, in nats per word
    {0.01, "closest to the source"}, {0.1, "small loss"}, {0.35, "visible loss, smallest"}};
enum { CLASSES = sizeof classes / sizeof *classes };

static double layer_bits(const char *path, char *types, size_t cap, int64_t *bytes) {   // of a weight in the matrices of the layers
    gfile f;
    gfile_open(&f, path);
    double weights = 0, sum = 0, by[64] = {0};
    for (uint64_t i = 0; i < f.n_tensors; i++) {
        const gtensor *t = &f.tensors[i];
        if (t->len < 5 || memcmp(t->name, "blk.", 4) || t->dims[1] < 2 || t->dims[0] % 32) continue;
        double b = (double)gfile_bytes(&f, t);
        sum += b;
        weights += (double)t->dims[0] * (double)t->dims[1] * (double)t->dims[2] * (double)t->dims[3];
        if (t->type >= 0 && t->type < 64) by[t->type] += b;
    }
    if (bytes) *bytes = f.end - f.base;
    gfile_close(&f);
    int most = 0;
    for (int i = 1; i < 64; i++) if (by[i] > by[most]) most = i;
    if (types) snprintf(types, cap, "%s", cli_type(most));
    return weights > 0 ? sum * 8 / weights : 0;
}

static double memory_speed(void) {                          // bytes in a second that all cores together can read
    enum { PARTS = 64 };
    const size_t part = 6 << 20;
    uint8_t *b = mmap(NULL, part * PARTS, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (b == MAP_FAILED) return 0;
    memset(b, 1, part * PARTS);
    double best = 1e9;
    for (int k = 0; k < 5; k++) {
        double t0 = cli_now();
        dispatch_apply(PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
            uint64x2_t s = vdupq_n_u64(0);
            const uint64_t *p = (const uint64_t *)(b + i * part), *end = p + part / 8;
            for (; p < end; p += 16) {
                uint64x2x4_t x = vld1q_u64_x4(p), y = vld1q_u64_x4(p + 8);
                s = veorq_u64(s, veorq_u64(veorq_u64(veorq_u64(x.val[0], x.val[1]), veorq_u64(x.val[2], x.val[3])), veorq_u64(veorq_u64(y.val[0], y.val[1]), veorq_u64(y.val[2], y.val[3]))));
            }
            __asm__ volatile("" :: "w"(s));                 // it is wanted
        });
        double t = cli_now() - t0;
        if (t < best) best = t;
    }
    munmap(b, part * PARTS);
    return (double)(part * PARTS) / best;
}

static int64_t disk_left(void) {
    struct statfs s;
    return statfs(room, &s) ? 0 : (int64_t)s.f_bavail * (int64_t)s.f_bsize;
}

static int probe(const char *path, const char *reference, candidate *c) {
    char self[PATH_MAX], line[256] = "", said[1024] = "";
    uint32_t size = sizeof self;
    if (_NSGetExecutablePath(self, &size)) bare_die("cannot find my own path");
    int out[2], err[2];
    if (pipe(out) || pipe(err)) bare_die("cannot start a process: %s", strerror(errno));
    posix_spawn_file_actions_t a;
    posix_spawn_file_actions_init(&a);
    posix_spawn_file_actions_adddup2(&a, out[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&a, err[1], STDERR_FILENO);
    for (int i = 0; i < 2; i++) { posix_spawn_file_actions_addclose(&a, out[i]); posix_spawn_file_actions_addclose(&a, err[i]); }
    char *args[] = {"bare", "quantiz", "--probe", (char *)(uintptr_t)reference, (char *)(uintptr_t)path, NULL};
    pid_t pid = 0;
    int e = posix_spawn(&pid, self, &a, NULL, args, environ), status = 0;
    posix_spawn_file_actions_destroy(&a);
    close(out[1]); close(err[1]);
    if (e) bare_die("cannot start a process: %s", strerror(e));
    child = pid;
    size_t n = 0;
    ssize_t r;
    while ((r = read(err[0], said + n, sizeof said - 1 - n)) > 0) if ((n += (size_t)r) >= sizeof said - 1) n = sizeof said / 2;      // keeps the pipe empty
    said[n] = 0;
    n = 0;
    while ((r = read(out[0], line + n, sizeof line - 1 - n)) > 0) n += (size_t)r;
    close(out[0]); close(err[0]);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    child = 0;
    c->done = sscanf(line, "probe %lf %lf %lf %lf %lld", &c->apart, &c->same, &c->perplexity, &c->step, &c->passes) == 5 && status == 0;
    if (!c->done) {
        said[strcspn(said, "\n")] = 0;
        bare_warn("%s cannot be measured%s%s", c->name, said[0] ? ": " : "", said);
    }
    return c->done;
}

static void judge(void) {                                   // what to advise
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++)
        if (i != j && all[i].done && all[j].done && all[j].size <= all[i].size && all[j].apart <= all[i].apart && (all[j].size < all[i].size || all[j].apart < all[i].apart || j < i)) all[i].beaten = j + 1;
    int tick = -1;
    for (int k = CLASSES - 1; k >= 0; k--) {
        int best = -1;
        for (int i = 0; i < N; i++) if (all[i].done && !all[i].beaten && all[i].apart < classes[k].apart && (best < 0 || all[i].size < all[best].size)) best = i;
        if (best < 0) continue;
        all[best].advice = k + 1;                           // of several classes it gets the best one
        if (k == 1 || tick < 0) tick = best;
    }
    if (tick >= 0 && !all[tick].there) all[tick].ticked = 1;
}

static const char *in_units(int64_t bytes, char out[24]) {
    if (bytes >= 1 << 30) snprintf(out, 24, "%.2f GiB", (double)bytes / 1073741824.0); else snprintf(out, 24, "%.0f MiB", (double)bytes / 1048576.0);
    return out;
}

static double speed;                                        // of the memory

static void titles(void) {
    printf("%s       format        size   bits  same word  divergence  perplexity  tok/s limit%s\n", bare_ansi_dim(stdout), bare_ansi_reset(stdout));
}
static void row(const candidate *c, int box, int here) {
    char size[24], note[96] = "";
    const char *D = bare_ansi_dim(stdout), *G = bare_ansi_green(stdout), *C = bare_ansi_cyan(stdout), *R = bare_ansi_reset(stdout);
    if (c->there) snprintf(note, sizeof note, "already there");
    else if (c->advice) snprintf(note, sizeof note, "%s", classes[c->advice - 1].what);
    else if (c->beaten) snprintf(note, sizeof note, "%s is better", all[c->beaten - 1].name);
    printf("%s%s%s%s%s%-6s %10s %6.2f %8.1f %% %11.4f %11.2f %12.0f%s  %s%s%s\n", here ? C : "", here ? " > " : "   ", here ? R : "",
           c->beaten && !c->ticked ? D : "", box ? (c->ticked ? "[x] " : "[ ] ") : "", c->name, in_units(c->size, size), c->exact, 100 * c->same, c->apart, c->perplexity,
           c->step > 0 ? speed / c->step : 0, c->beaten && !c->ticked ? R : "", c->advice ? G : D, note, R);
}

static int choose(void) {                                   // 0: the user wants nothing
    int shown[N], n = 0, at = 0;
    for (int i = 0; i < N; i++) if (all[i].done) { if (all[i].ticked) at = n; shown[n++] = i; }
    struct termios raw;
    if (!n || tcgetattr(STDIN_FILENO, &before)) return 0;
    raw = before;
    raw.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
    raw.c_cc[VMIN] = 1; raw.c_cc[VTIME] = 0;
    raw_mode = 1;
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw);
    fputs("\033[?25l\033[?7l", stdout);                     // no cursor, no wrapped lines
    int answer = -1;
    for (int first = 1; answer < 0; first = 0) {
        if (!first) printf("\033[%dA", n + 2);
        for (int i = 0; i < n; i++) { fputs("\033[2K", stdout); row(&all[shown[i]], 1, i == at); }
        int64_t sum = 0; int count = 0; char size[24];
        for (int i = 0; i < n; i++) if (all[shown[i]].ticked) sum += all[shown[i]].size, count++;
        printf("\033[2K\n\033[2K%s   up/down move   space tick   enter write %d file%s (%s)   q quit%s\n", bare_ansi_dim(stdout), count, count == 1 ? "" : "s", in_units(sum, size), bare_ansi_reset(stdout));
        fflush(stdout);
        char k = 0;
        if (read(STDIN_FILENO, &k, 1) != 1) { answer = 0; break; }
        if (k == '\033') {                                  // an arrow, or the key alone
            struct termios wait = raw;
            char s[2] = "";
            wait.c_cc[VMIN] = 0; wait.c_cc[VTIME] = 1;
            tcsetattr(STDIN_FILENO, TCSANOW, &wait);
            ssize_t got = read(STDIN_FILENO, s, 2);
            tcsetattr(STDIN_FILENO, TCSANOW, &raw);
            if (got <= 0) answer = 0;
            k = got == 2 && (s[0] == '[' || s[0] == 'O') ? (s[1] == 'A' ? 'k' : s[1] == 'B' ? 'j' : 0) : 0;
        }
        if (k == 'k') at = (at + n - 1) % n;
        else if (k == 'j') at = (at + 1) % n;
        else if (k == ' ' && !all[shown[at]].there) all[shown[at]].ticked ^= 1;
        else if (k == '\n' || k == '\r') answer = 1;
        else if (k == 'q' || k == 4) answer = 0;
    }
    tcsetattr(STDIN_FILENO, TCSANOW, &before);
    fputs("\033[?25h\033[?7h", stdout);
    fflush(stdout);
    raw_mode = 0;
    return answer;
}

__attribute__((format(printf, 1, 2)))
static void status(const char *fmt, ...) {                 // on one line that goes away; "": only that
    if (!isatty(STDERR_FILENO)) return;
    va_list a;
    va_start(a, fmt);
    fprintf(stderr, "\r\033[2K%s", bare_ansi_dim(stderr));
    vfprintf(stderr, fmt, a);
    fputs(bare_ansi_reset(stderr), stderr);
    fflush(stderr);
    va_end(a);
}

// in: a file or a folder. stem: of the default names, ext: their end
int cli_analyze(const char *in, const char *stem, const char *ext) {
    if (!cli_cpu_ok()) bare_fail(CPU_NOT_OK, 0, 0);
    struct stat st;
    int folder = !stat(in, &st) && S_ISDIR(st.st_mode), to_folder = opt.output && !stat(opt.output, &st) && S_ISDIR(st.st_mode);
    int ask = isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
    const char *base = strrchr(stem, '/') ? strrchr(stem, '/') + 1 : stem;
    char where[PATH_MAX];
    if (to_folder) snprintf(where, sizeof where, "%s", opt.output);
    else {
        const char *p = opt.output ? opt.output : stem, *slash = strrchr(p, '/');
        snprintf(where, sizeof where, "%.*s", slash ? (int)(slash - p) : 1, slash ? p : ".");
        if (slash == p) snprintf(where, sizeof where, "/");
    }
    if (snprintf(room, sizeof room, "%s/.bare-quantiz-XXXXXX", where) >= (int)sizeof room || !mkdtemp(room)) { room[0] = 0; bare_die("cannot write in %s: %s", where, strerror(errno)); }
    atexit(sweep);
    struct sigaction s = {.sa_handler = stopped};
    sigaction(SIGINT, &s, NULL); sigaction(SIGTERM, &s, NULL); sigaction(SIGHUP, &s, NULL);

    const char *model = in;
    if (folder) {                                           // the engine cannot run a folder: first the same weights as a file
        status("reading %s", in);
        if (isatty(STDERR_FILENO)) fputc('\r', stderr);     // an error writes over it
        model = file_in_room("source.bare");
        if (bare_pack_file_ex(in, model, PACK_AUTO, NULL, NULL, NULL, 0, NULL, 0) <= 0) { status("%s", ""); bare_die("cannot write in %s: %s", room, strerror(errno)); }
    }
    char types[16], size[24];
    int64_t bytes = 0;
    candidate source = {.name = in};
    double bits = layer_bits(model, types, sizeof types, &bytes);
    int count = 0, k = 0;
    for (int i = 0; i < N; i++) if (all[i].bits < 0.97 * bits) {
        const char *p = all[i].final;
        if (opt.output && !to_folder) snprintf(all[i].final, PATH_MAX, "%s", opt.output);
        else if (snprintf(all[i].final, PATH_MAX, "%s/%s-%s%s", where, base, all[i].name, ext) >= PATH_MAX) bare_die("path too long: %s", where);
        all[i].there = !access(p, F_OK);
        count++;
    }
    if (!count) bare_die("%s has %.1f bits per weight: there is no smaller format", in, bits);
    const char *reference = file_in_room("reference");
    speed = memory_speed();
    status("measuring %s", in);
    int runs = probe(model, reference, &source);
    status("%s", "");
    if (!runs) return 1;
    printf("%s: %s, %.1f bits per weight, %s, limit %.0f tok/s\n", in, types, bits, in_units(bytes, size), source.step > 0 ? speed / source.step : 0);
    printf("%sEach format is compared with it on %lld predictions (its own perplexity: %.2f).\nThe limit is what the memory allows at %.0f GB/s; small models, below 2 GB, stay well under it.%s\n\n", bare_ansi_dim(stdout), source.passes, source.perplexity, speed * 1e-9, bare_ansi_reset(stdout));
    if (bits < 7) bare_warn("this file has already lost precision: starting from F16, BF16 or Q8_0 gives better results");
    fflush(stdout);

    const candidate *useless = NULL;                        // the first one that is too far from the source: those with fewer bits are worse
    for (int i = 0; i < N; i++) if (all[i].bits < 0.97 * bits) {
        candidate *c = &all[i];
        if (useless) continue;
        char name[32];
        k++;
        snprintf(name, sizeof name, "%s.bare", c->name);
        c->file = file_in_room(name);
        status("%s (%d of %d): writing", c->name, k, count);
        double t0 = cli_now();
        c->size = bare_pack_file_ex(in, c->file, c->mode, NULL, NULL, NULL, 0, NULL, 0);
        if (c->size <= 0) {
            int e = errno;
            status("%s", "");
            unlink(c->file);
            bare_warn("%s cannot be written: %s", c->name, c->size ? strerror(e) : "nothing to change");
            continue;
        }
        c->exact = layer_bits(c->file, NULL, 0, NULL);
        double t1 = cli_now();
        status("%s (%d of %d): measuring", c->name, k, count);
        int fine = probe(c->file, reference, c);
        if (fine && c->apart > 0.7) useless = c;
        c->kept = fine && disk_left() > c->size + (8ll << 30);      // else it is written again if the user wants it
        if (!c->kept) unlink(c->file);
        bare_log(1, "%s: %.1f s to write, %.1f s to measure", c->name, t1 - t0, cli_now() - t1);
        status("%s", "");
    }
    unlink(reference);
    judge();
    if (useless && useless + 1 < all + N) {
        printf("%sNot measured, because %s is already too far from the source:", bare_ansi_dim(stdout), useless->name);
        for (const candidate *c = useless + 1; c < all + N; c++) printf(" %s", c->name);
        printf("%s\n", bare_ansi_reset(stdout));
    }
    titles();
    if (!ask) {
        for (int i = 0; i < N; i++) if (all[i].done) row(&all[i], 0, 0);
        printf("\nTo write one of them: bare quantiz %s --FORMAT\n", in);
        return 0;
    }
    if (!choose()) return 0;
    int chosen = 0, bad = 0;
    for (int i = 0; i < N; i++) chosen += all[i].ticked;
    if (chosen > 1 && opt.output && !to_folder) { bare_err("%s is one file, and you chose %d formats: give a folder with -o", opt.output, chosen); return 1; }
    for (int i = 0; i < N; i++) if (all[i].ticked) {
        candidate *c = &all[i];
        int e = 0;
        if (c->kept) e = renamex_np(c->file, c->final, RENAME_EXCL) ? errno : 0;
        else {
            status("%s: writing", c->name);
            e = bare_pack_file_ex(in, c->final, c->mode, NULL, NULL, NULL, 0, NULL, 0) > 0 ? 0 : errno;
            status("%s", "");
        }
        if (e == EEXIST) bare_err("refusing to overwrite existing file %s", c->final);
        else if (e) bare_err("cannot write %s: %s", c->final, strerror(e));
        else bare_ok(stdout, "wrote %s (%s)", c->final, in_units(c->size, size));
        bad |= e;
    }
    return bad != 0;
}
