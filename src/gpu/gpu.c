// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The parts of the GPU side that are not worth assembly: which kernels a model needs, hybrid GPU+CPU AMX scheduling, and scoring without the output screen.
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <notify.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#include "gguf.h"
#include "hybrid.h"
#include "kernels.h"
#include "model.h"
#include "wave.h"
#include "experts.h"

typedef struct { const char *name; int64_t pipe; } agx_entry;
extern int64_t metal_agx_batch(const char *path, const agx_entry *list, int64_t n);
extern void *metal_gpu_device(void);

// Hardware Metal GPU busy-time telemetry (-vv), zero overhead when disabled.
static int gpu_stats_on = 0;
static double gpu_busy_s = 0.0, gpu_last_end = 0.0;
static uint64_t gpu_cb_count = 0;
static SEL sel_gpu_start, sel_gpu_end, sel_cur_alloc;

void model_gpu_stats_enable(int on) {
    if (on && !sel_gpu_start) {
        sel_gpu_start = sel_registerName("GPUStartTime");
        sel_gpu_end   = sel_registerName("GPUEndTime");
        sel_cur_alloc = sel_registerName("currentAllocatedSize");
    }
    gpu_busy_s = 0.0;
    gpu_last_end = 0.0;
    gpu_cb_count = 0;
    gpu_stats_on = on ? 1 : 0;
}

void model_gpu_stats_reset(void) {
    gpu_busy_s = 0.0;
    gpu_last_end = 0.0;
    gpu_cb_count = 0;
}

void model_gpu_stats_read(double *busy_s, uint64_t *cbs) {
    if (busy_s) *busy_s = gpu_busy_s;
    if (cbs)    *cbs    = gpu_cb_count;
}

void metal_gpu_record_cb(void *cb) {
    if (!gpu_stats_on || !cb) return;
    double gs = ((double (*)(id, SEL))objc_msgSend)((id)cb, sel_gpu_start);
    double ge = ((double (*)(id, SEL))objc_msgSend)((id)cb, sel_gpu_end);
    if (gs > 0.0 && ge > gs) {
        double s = gs < gpu_last_end ? gpu_last_end : gs;
        if (ge > s) gpu_busy_s += (ge - s);
        if (ge > gpu_last_end) gpu_last_end = ge;
        gpu_cb_count++;
    }
}

uint64_t model_gpu_alloc_bytes(void) {
    void *dev = metal_gpu_device();
    if (!dev) return 0;
    if (!sel_cur_alloc) sel_cur_alloc = sel_registerName("currentAllocatedSize");
    return ((uint64_t (*)(id, SEL))objc_msgSend)((id)dev, sel_cur_alloc);
}

static int agx_loaded = 0;
int model_gpu_agx_count(void) { return agx_loaded; }

// The archive can also contain the expert pipelines compiled for this Mac.
const char *gpu_archive_path(char *path, size_t size) {
    const char *no_agx = getenv("BARE_NO_AGX");
    if (no_agx && no_agx[0] && strcmp(no_agx, "0") != 0) return NULL;
    if (access("build/gpu.archive", R_OK) == 0) return "build/gpu.archive";
    char exe[1024], resolved[PATH_MAX];
    uint32_t sz = sizeof exe;
    if (_NSGetExecutablePath(exe, &sz)) return NULL;
    char *dir = realpath(exe, resolved) ? resolved : exe, *slash = strrchr(dir, '/');
    if (!slash) return NULL;
    *slash = 0;
    static const char *const names[] = {"build/gpu.archive", "../share/bare/gpu.archive", "gpu.archive"};
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
        int n = snprintf(path, size, "%s/%s", dir, names[i]);
        if (n > 0 && (size_t)n < size && access(path, R_OK) == 0) return path;
    }
    return NULL;
}

// Load hand-written Apple M3 AGX3 machine-code pipelines from gpu.archive (0 ms compile time,
// verified with MTLPipelineOptionFailOnBinaryArchiveMiss; skips cleanly on non-M3 or if BARE_NO_AGX=1).
static void load_agx_archive(void) {
    static const agx_entry list[] = {
        {"mv_47",   P_MV   + TYPE_BP4},
        {"silu_47", P_SILU + TYPE_BP4},
        {"gelu_47", P_GELU + TYPE_BP4},
    };
    const int64_t n = (int64_t)(sizeof list / sizeof *list);
    char buf[PATH_MAX];
    const char *path = gpu_archive_path(buf, sizeof buf);
    if (path) agx_loaded = (int)metal_agx_batch(path, list, n);
}

// ---- Hybrid GPU + CPU AMX co-execution (MTLSharedEvent) for batched prefill & verify (16 <= n <= 128) ----

static int hybrid_enabled = 1, hybrid_rows = 1;
static int kernels_ready = 0;
static hybrid_job hybrid_jobs[HYBRID_MAX_JOBS];
hybrid_run_ctx hybrid_run;
static uint64_t hybrid_seq;
static const void *h_base_cpu;
static float *a_base_cpu, *b_base_cpu, *y_base_cpu;

void model_gpu_set_hybrid(int on) { hybrid_enabled = on ? 1 : 0; }

static int hybrid_fast_type(int t) {
    switch (t) {
    case TYPE_B4: case TYPE_B8: case TYPE_B4A: case TYPE_BP4:
    case TYPE_VQ2: case TYPE_VQ3:
    case TYPE_B4S: case TYPE_B4AS: case TYPE_VQ2S: case TYPE_VQ3S: case TYPE_B12:
    case TYPE_Q4_0: case TYPE_Q8_0: case TYPE_Q4_1:
    case TYPE_Q4_K: case TYPE_Q5_K: case TYPE_Q6_K:
    case TYPE_F16: case TYPE_BF16:
        return 1;
    default:
        return 0;
    }
}

// Compute GPU row split (multiple of 64) balancing GPU 10-core Metal vs CPU 4-core AMX FP16.
static int64_t hybrid_gpu_rows(int64_t rows, int64_t n, int type) {
    if (rows < 2048 || !hybrid_fast_type(type)) return rows;
    int pct;
    int is_tile = (type >= TYPE_B4 && type <= TYPE_B12 && type != TYPE_MXFP4);
    if (n <= 16)      pct = is_tile ? 68 : 74;
    else if (n <= 32) pct = is_tile ? 58 : 65;
    else              pct = is_tile ? 54 : 62;
    int64_t g = ((rows * pct / 100) + 63) & ~63ll;
    if (g < 64) g = 64;
    if (g >= rows - 64) return rows;
    return g;
}

static int hybrid_mem_fits(const engine *e, int64_t frac_num, int64_t frac_den) {
    static uint64_t ram;
    if (!ram) {
        size_t sz = sizeof ram;
        if (sysctlbyname("hw.memsize", &ram, &sz, NULL, 0) != 0) ram = 16ULL << 30;
    }
    const model *m = (const model *)e->arch;
    if (!m || !m->hi || m->lo >= m->hi) return 1;
    uint64_t wbytes = (uint64_t)(m->hi - m->lo);
    return wbytes <= (ram * (uint64_t)frac_num) / (uint64_t)frac_den;
}

int64_t hybrid_begin(const engine *e, int64_t n, int64_t cpu_minus_gpu,
                     uint64_t hg, uint64_t ag, uint64_t bg, uint64_t yg, void *ev) {
    hybrid_run.n_jobs = 0;
    hybrid_run.event = ev;
    hybrid_run.jobs = hybrid_jobs;
    if (!hybrid_enabled || !hybrid_rows || wave.on || !ev || !e->amx_fp || e->amx_layers) return 0;
    if ((e->screen && !model_screen_ready()) || !__atomic_load_n(&kernels_ready, __ATOMIC_ACQUIRE)) return 0; // avoid CPU contention during cold screen/pipeline build
    // Row-splitting adds 2-3 MTLSharedEvent syncs per layer + CPU mmap page faults: only pays on compute-bound batches
    // (n >= 32) whose weights fit comfortably in RAM without competing with Metal's wired working set.
    if (n < 32 || n > MAX_BATCH) return 0;
    if (!hybrid_mem_fits(e, 2, 5)) return 0;
    if (e->n_threads < 2) return 0;
    h_base_cpu = (const void *)(uintptr_t)((int64_t)hg + cpu_minus_gpu);
    a_base_cpu = (float *)(uintptr_t)((int64_t)ag + cpu_minus_gpu);
    b_base_cpu = (float *)(uintptr_t)((int64_t)bg + cpu_minus_gpu);
    y_base_cpu = (float *)(uintptr_t)((int64_t)yg + cpu_minus_gpu);
    uint64_t cur = metal_event_get(ev);
    if (cur > hybrid_seq) hybrid_seq = cur;
    return 1;
}

static int64_t plan_pair(const engine *e, int64_t n, int64_t cols,
                         const uint8_t *w0, int64_t rows0, float *dst0, int64_t stride0, int type0,
                         const uint8_t *w1, int64_t rows1, float *dst1, int64_t stride1, int type1,
                         hybrid_plan *out) {
    out->gpu_rows0 = rows0; out->gpu_rows1 = rows1; out->wait_val = 0; out->sig_val = 0;
    if (n < HYBRID_MIN_N || n > MAX_BATCH || hybrid_run.n_jobs >= HYBRID_MAX_JOBS) return 0;
    int64_t g0 = hybrid_gpu_rows(rows0, n, type0);
    int64_t g1 = w1 ? hybrid_gpu_rows(rows1, n, type1) : rows1;
    int64_t c0 = rows0 - g0, c1 = w1 ? (rows1 - g1) : 0;
    if (c0 <= 0 && c1 <= 0) return 0;
    hybrid_job *j = &hybrid_jobs[hybrid_run.n_jobs++];
    j->wait_val = hybrid_seq + 1;
    j->sig_val  = hybrid_seq + 2;
    hybrid_seq += 2;
    j->h_cpu    = h_base_cpu;
    j->h_stride = e->width;
    j->n        = n;
    j->cols     = cols;
    int64_t rb0 = bare_type_row_bytes(type0, cols);
    int64_t rb1 = w1 ? bare_type_row_bytes(type1, cols) : 0;
    if (c0 > 0 && c1 > 0) {
        j->n_mats  = 2;
        j->w0      = w0 + g0 * rb0; j->dst0 = dst0 + g0; j->rows0 = c0; j->stride0 = stride0; j->type0 = type0;
        j->w1      = w1 + g1 * rb1; j->dst1 = dst1 + g1; j->rows1 = c1; j->stride1 = stride1; j->type1 = type1;
    } else if (c0 > 0) {
        j->n_mats  = 1;
        j->w0      = w0 + g0 * rb0; j->dst0 = dst0 + g0; j->rows0 = c0; j->stride0 = stride0; j->type0 = type0;
    } else {
        j->n_mats  = 1;
        j->w0      = w1 + g1 * rb1; j->dst0 = dst1 + g1; j->rows0 = c1; j->stride0 = stride1; j->type0 = type1;
    }
    out->gpu_rows0 = g0;
    out->gpu_rows1 = g1;
    out->wait_val  = j->wait_val;
    out->sig_val   = j->sig_val;
    return 1;
}

int64_t hybrid_plan_gdn_qk(const engine *e, int64_t layer, int64_t n, hybrid_plan *out) {
    const model *m = (const model *)e->arch;
    const mlayer *ml = &m->layers[layer];
    return plan_pair(e, n, e->n_embd,
                     ml->q, m->gdn_ch,    a_base_cpu, e->width, ml->types[MB_Q],
                     ml->k, m->gdn_inner, b_base_cpu, e->width, ml->types[MB_K], out);
}

int64_t hybrid_plan_mlp_gu(const engine *e, int64_t layer, int64_t n, hybrid_plan *out) {
    const model *m = (const model *)e->arch;
    const mlayer *ml = &m->layers[layer];
    return plan_pair(e, n, e->n_embd,
                     ml->gate, ml->ff, a_base_cpu, e->width, ml->types[MB_GATE],
                     ml->up,   ml->ff, b_base_cpu, e->width, ml->types[MB_UP], out);
}

int64_t hybrid_plan_mlp_down(const engine *e, int64_t layer, int64_t n, hybrid_plan *out) {
    const model *m = (const model *)e->arch;
    const mlayer *ml = &m->layers[layer];
    return plan_pair(e, n, ml->ff,
                     ml->down, e->n_embd, y_base_cpu, e->n_embd, ml->types[MB_DOWN],
                     NULL, 0, NULL, 0, 0, out);
}

void hybrid_drain(engine *e) {
    if (hybrid_run.n_jobs <= 0) return;
    void (*saved_pass)(void) = e->pass;
    e->pass = (void (*)(void))bare_hybrid_amx_pass;
    bare_forward(e, NULL, hybrid_jobs[0].n, 0, WANT_NONE);
    e->pass = saved_pass;
    hybrid_run.n_jobs = 0;
}

// ---- A prompt on both sides at once, see wave.h. The tokens go by turns to the GPU and to the CPU: G0 C0 G1 C1... A part begins a
// layer once the part before is done with it: C0 runs along with G0, one layer behind, and G1 follows C0 as soon as G0 has ended.
// The CPU takes few tokens at a time, for its speed can fall to a third from one second to the next, when the watts run out. The GPU
// takes as many as keep it busy until the CPU is through: never must it catch up with the CPU and wait.
// Layer l of pair j is done when the event of its side has reached first_value + j (layers + 1) + l + 1.

enum { WAVE_MIN = 96, CPU_PART = 32, PAIRS = GPU_BATCH / 48 };           // for fewer tokens it does not pay; one tile of the AMX unit

wave_state wave;
static struct { engine *e; const int32_t *tokens; int64_t n, pos, want, ok, warm; } prompt;
static struct { int64_t at, g, c; double from, to; _Atomic double cpu_from, cpu_to; } pair[PAIRS + 1];
static uint64_t first_value = 1;
static int64_t cpu_pair;
static _Atomic int64_t planned, layers_done;                            // pairs that have their sizes; layers of the CPU in its pair
static _Atomic int gpu_ended, cpu_busy;
static _Atomic uint64_t asleep;                                         // ns that the CPU waited for the GPU in this pair
static dispatch_semaphore_t gpu_go, gpu_end;
static double gpu_speed, ratio[3] = {0.38, 0.28, 0.18};                 // tok/s; CPU/GPU throughput ratio: cool, warm, hot

static double seconds(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }
static uint64_t value_of(int64_t j) { return first_value + (uint64_t)(j * (prompt.e->n_layer + 1)); }

static void wait_for_gpu(uint64_t value) {
    for (int i = 0; metal_event_get(wave.ahead) < value && !gpu_ended; i++)
        if (i < 200) __builtin_arm_yield(); else usleep(50);            // a layer takes milliseconds: leave the watts to the GPU
}

void wave_layer(int64_t layer) {
    int64_t before = layer - 1;
    int first = layer && atomic_compare_exchange_strong(&layers_done, &before, layer);
    if (first) metal_event_set(wave.behind, value_of(cpu_pair) + (uint64_t)layer);
    uint64_t value = value_of(cpu_pair) + (uint64_t)layer + 1;
    if (metal_event_get(wave.ahead) >= value) return;
    double t = seconds();
    wait_for_gpu(value);
    if (first) asleep += (uint64_t)((seconds() - t) * 1e9);
}

// The GPU may compute the logits when the threads of the CPU have left their pass
void wave_idle(void) { while (cpu_busy) __builtin_arm_yield(); }

// Learns the speeds from pair j, whose part for the GPU has ended. Returns the seconds of work that the CPU has left of its own
static double learn(int64_t j) {
    double now = seconds(), layers = (double)prompt.e->n_layer, *r = ratio + prompt.warm, t = pair[j].to - pair[j].from, end = pair[j].cpu_to, begun = pair[j].cpu_from;
    double late = j ? pair[j - 1].cpu_to - pair[j].from - t / layers : 0;               // the GPU may have waited: that is no work
    if (late > 0) t -= late < t / 2 ? late : t / 2;
    gpu_speed = (gpu_speed ? gpu_speed + (double)pair[j].g / t : 2 * (double)pair[j].g / t) / 2;
    if (!pair[j].c) { if (j == 0 && *r < 0.4) *r *= 1.25; return 0; }                   // so slow that it had no part: tried again some day
    double work = (end ? end : now) - begun - (double)asleep * 1e-9, done = end ? layers : (double)layers_done + 0.5;
    if (!begun || work <= 0) return 0;
    double each = work / done, is = (double)pair[j].c / (each * layers) / gpu_speed;
    *r = is < *r ? fmax(is, *r / 2) : *r + (is - *r) / 4;               // too much for the CPU costs more than too little
    return each * (layers - done);
}

// Single optimal split (G0, C0) per wave batch: GPU reads weights ONCE (32-aligned ~70-75%), CPU AMX runs
// ONE concurrent batch (<= MAX_BATCH = 128) one layer behind — eliminates 5x redundant weight reads of tiny slices!
static void plan(int64_t j, int64_t at) {
    double r = ratio[prompt.warm];
    if (j > 0) learn(j - 1);
    int64_t rest = prompt.n - at;
    int64_t c = (int64_t)((double)rest * r / (1.0 + r));
    if (c > MAX_BATCH) c = MAX_BATCH;
    int64_t g = (rest - c + 16) & ~31ll;
    if (g < 32) g = 32;
    if (g > rest) g = rest;
    c = rest - g;
    while (c > MAX_BATCH && g + 32 <= rest) { g += 32; c -= 32; }
    if (c < 16 || c > MAX_BATCH || g < 32) { c = 0; g = rest; }
    pair[j].at = at; pair[j].g = g; pair[j].c = c; pair[j].cpu_from = 0; pair[j].cpu_to = 0;
    planned = j + 1;
}

static void *gpu_side(void *arg) {
    for (;;) {
        dispatch_semaphore_wait(gpu_go, DISPATCH_TIME_FOREVER);
        for (int64_t j = 0, at = 0; at < prompt.n && prompt.ok; j++) {
            plan(j, at);
            wave.ahead_from = value_of(j);
            wave.behind_from = j ? value_of(j - 1) : 0;
            pair[j].from = seconds();
            prompt.ok = model_forward_gpu(prompt.e, prompt.tokens + at, pair[j].g, prompt.pos + at, pair[j].c ? WANT_NONE : prompt.want);
            pair[j].to = seconds();
            at += pair[j].g + pair[j].c;
        }
        gpu_ended = 1;
        dispatch_semaphore_signal(gpu_end);
    }
    return arg;
}

static int wave_ready(void) {
    static int state;                                                   // 1: ready, -1: cannot be
    if (state) return state > 0;
    state = -1;
    id dev = (id)metal_gpu_device();
    SEL make = sel_registerName("newSharedEvent");
    wave.ahead = ((void *(*)(id, SEL))objc_msgSend)(dev, make);
    wave.behind = ((void *(*)(id, SEL))objc_msgSend)(dev, make);
    gpu_go = dispatch_semaphore_create(0);
    gpu_end = dispatch_semaphore_create(0);
    pthread_t thread;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
    if (wave.ahead && wave.behind && !pthread_create(&thread, &attr, gpu_side, NULL)) state = 1;
    pthread_attr_destroy(&attr);
    return state > 0;
}

static int64_t heat(void) {                                             // 0: cool, 1: warm, 2: hot
    static int token = -1;
    uint64_t level = 0;
    if (token < 0 && notify_register_check("com.apple.system.thermalpressurelevel", &token)) return 0;
    notify_get_state(token, &level);
    return level < 2 ? (int64_t)level : 2;
}

// For short/medium prompts (many == 0), start with pure GPU (zero CPU mmap page faults and zero SharedEvent stalls
// on TTFT), then probe row-split hybrid once and keep whichever actually measured faster. For long compute-bound
// prompts (many == 1, wave_pass), a cool machine runs both sides when weights fit in RAM; on a warm machine the
// measured speeds decide.
static double speed[2][2];                                              // of few or many tokens, by the GPU alone or by both
static int again(int many) {                                            // time to measure the slower way once more: twice as rare each time it stays slower
    static struct { int since, gap, best; } w[2] = {{0, 8, -1}, {0, 8, -1}};
    int best = speed[many][1] > speed[many][0];
    if (best != w[many].best) { w[many].best = best; w[many].since = 0; w[many].gap = 8; }
    if (++w[many].since < w[many].gap) return 0;
    w[many].since = 0;
    if (w[many].gap < 256) w[many].gap *= 2;
    return 1;
}
static int both_pay(int many, int64_t warm) {
    double *s = speed[many];
    if (!many) {
        if (!s[0]) return 0;                                            // first short/medium prompt: pure GPU for instant TTFT
        if (!s[1]) return warm < 2;                                     // probe hybrid once when not hot
        return (s[1] > s[0]) != again(many);
    }
    // Always preserve measured speed history (cool & warm) so we pick the genuinely faster path!
    if (!s[1]) return warm < 2;                                         // try single-split wave first when not hot
    if (!s[0]) return 0;                                                // then measure pure GPU baseline once
    return (s[1] > s[0]) != again(many);
}

static int64_t wave_pass(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want, int64_t warm) {
    model_seek(e, n, pos);
    prompt.e = e; prompt.tokens = tokens; prompt.n = n; prompt.pos = pos; prompt.want = want; prompt.warm = warm; prompt.ok = 1;
    planned = 0;
    gpu_ended = 0;
    wave.on = 1;
    dispatch_semaphore_signal(gpu_go);
    for (int64_t j = 0, at = 0; at < n; j++) {
        while (planned <= j && !gpu_ended) usleep(20);
        if (planned <= j || !pair[j].c) break;
        int64_t c = pair[j].c;
        at = pair[j].at + pair[j].g;
        cpu_pair = j;
        layers_done = 0;
        asleep = 0;
        wait_for_gpu(value_of(j) + 1);
        cpu_busy = 1;
        pair[j].cpu_from = seconds();
        int64_t cpu_want = at + c < n ? WANT_NONE : (want == WANT_DIRECT ? WANT_ALL : want);
        model_forward(e, tokens + at, c, pos + at, cpu_want);
        metal_event_set(wave.behind, value_of(j) + (uint64_t)e->n_layer);
        pair[j].cpu_to = seconds();
        cpu_busy = 0;
        at += c;
    }
    dispatch_semaphore_wait(gpu_end, DISPATCH_TIME_FOREVER);
    wave.on = 0;
    if (prompt.ok) learn(planned - 1);
    first_value = value_of(planned);
    return prompt.ok;
}

int64_t model_forward_both(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want) {
    int many = n >= WAVE_MIN;
    int min_n = many ? WAVE_MIN : 32;
    int fits = many ? hybrid_mem_fits(e, 1, 2) : hybrid_mem_fits(e, 2, 5);
    int can = hybrid_enabled && fits && n >= min_n && n <= GPU_BATCH
        && (want == WANT_NONE || want == WANT_TOP || want == WANT_DIRECT) && e->n_threads > 1
        && e->amx_fp && !e->amx_layers && !model_gpu_mode() && (!e->screen || model_screen_ready())
        && __atomic_load_n(&kernels_ready, __ATOMIC_ACQUIRE) && (!many || wave_ready());
    if (!can) return model_forward_gpu(e, tokens, n, pos, want);
    int64_t warm = heat(), ok;
    int both = both_pay(many, warm);
    double start = seconds();
    if (many && both) ok = wave_pass(e, tokens, n, pos, want, warm);
    else {
        hybrid_rows = both;                                             // few tokens: each product is cut by rows, see hybrid_begin
        ok = model_forward_gpu(e, tokens, n, pos, want);
        hybrid_rows = 1;
    }
    double s = (double)(many ? n : n + 40) / (seconds() - start);       // the time of the GPU for few tokens is about that of 40 more
    speed[many][both] = speed[many][both] ? (speed[many][both] + s) / 2 : s;
    return ok;
}

// What has no GPU kernels, or NULL: the architectures of src/arch. Such a model runs on the CPU
const char *model_gpu_lacks(const engine *e) {
    static char name[80];
    const model *m = e->arch;
    if (m->ext) { snprintf(name, sizeof name, "%s models", m->arch_name); return name; }
    return NULL;
}

static void prepare_pipe_job(void *arg, size_t i) {
    metal_prepare(((const int64_t *)arg)[i]);
}

// Making a pipeline takes Metal 0.5-30 ms. Collect the unique prefill+decode pipelines this model
// needs and compile them in parallel across all CPU cores (6-10x faster than serial startup);
// rare/optional kernels (P_FEW, P_MVN, P_SCREENS) compile on demand when first used.
static void *make_kernels(void *arg) {
    const engine *e = arg;
    const model *m = e->arch;
    int64_t tiles = model_gpu_mode() != 0;
    int64_t list[192];
    size_t n_list = 0;
    #define ADD(k) do { \
        int64_t _k = (k); \
        int _dup = 0; \
        for (size_t _j = 0; _j < n_list; _j++) if (list[_j] == _k) { _dup = 1; break; } \
        if (!_dup && n_list < 192) list[n_list++] = _k; \
    } while (0)

    ADD(P_CLOSE); ADD(P_SPLIT); ADD(P_GATE);
    int has_bp4 = 0;
    for (int64_t l = 0; l < e->n_layer; l++) {
        const mlayer *ml = &m->layers[l];
        const uint8_t *w[] = {ml->q, ml->k, ml->v, ml->o, ml->gate, ml->up, ml->down, ml->ple_gate, ml->ple_proj};
        for (int i = 0; i < 9; i++) if (w[i]) {
            int t = tiles ? TYPE_B8 : ml->types[i];
            if (t == TYPE_BP4) has_bp4 = 1;
            ADD(P_MM + t); ADD(P_MM16 + t);
            if (MM64_FORMATS >> t & 1) ADD(P_MM64 + t);
            ADD(P_MV + t);
        }
        if (tiles || ml->types[MB_GATE] == ml->types[MB_UP])
            ADD((m->act == ACT_GEGLU ? P_GELU : P_SILU) + (tiles ? TYPE_B8 : ml->types[MB_GATE]));
        if (ml->kind != LAYER_ATTN) continue;
        int64_t wide = ml->head <= 128 ? 1 : ml->head <= 256 ? 2 : 4, cap = m->attn_cap != 0;
        ADD(P_ATTEND_PROMPT + ml->head / 16 + cap);
        int64_t one = (cap ? P_ATTEND_CAP : P_ATTEND) + 4 * wide, share = ml->n_head / ml->n_kv;    // heads together: u_attend
        if (share < 3 || ml->head > 128) ADD(one + 1); else ADD(one + 2);
        if (share >= 3 && ml->head <= 128 && e->n_ctx >= 2048) ADD(one + 4);
        if (tiles) { ADD((wide == 1 ? P_PROJECT1 : wide == 2 ? P_PROJECT2 : P_PROJECT4) + TYPE_B8); ADD(P_RESIDUAL + TYPE_B8); }
    }
    if (has_bp4 && !tiles) {
        int act_p = (m->act == ACT_GEGLU ? P_GELU : P_SILU);
        ADD(P_MV + TYPE_BP4_H3); ADD(act_p + TYPE_BP4_H3);
        ADD(P_MV + TYPE_BP4_H2); ADD(act_p + TYPE_BP4_H2);
    }
    if (m->n_rec) for (int k = P_CONVOLVE; k <= P_DELTA_OUT; k += 64) ADD(k);
    if (m->ple) { ADD(P_PLE); ADD(P_PLE_ONE); ADD(P_GATE_PLE); }
    if (!tiles && !e->screen) ADD(P_MV + e->out_type);
    if (e->screen) ADD(P_SCREEN + m->screen_bits);
    #undef ADD

    if (n_list)
        dispatch_apply_f(n_list, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), list, prepare_pipe_job);
    __atomic_store_n(&kernels_ready, 1, __ATOMIC_RELEASE);
    return NULL;
}

static pthread_t kernels_thr;
static int kernels_thr_live = 0;
static int gpu_wired = 0;

void model_gpu_kernels_wait(void) {
    if (kernels_thr_live) {
        pthread_join(kernels_thr, NULL);
        kernels_thr_live = 0;
    }
}

void model_gpu_kernels(engine *e) {
    model_gpu_kernels_wait();
    load_agx_archive();
    gpu_wired = 0;
    __atomic_store_n(&kernels_ready, 0, __ATOMIC_RELEASE);
    if (!pthread_create(&kernels_thr, NULL, make_kernels, e)) kernels_thr_live = 1;
    else __atomic_store_n(&kernels_ready, 1, __ATOMIC_RELEASE);
}

int model_direct(const engine *e) {
    static int seen;                            // the GPU has the output matrix
    if (e->screen || model_screen_ready() || model_gpu_mode() != 0 || e->n_vocab % 64) {
        if (seen) model_gpu_output(NULL, 0);
        return seen = 0;
    }
    return seen = seen || model_gpu_output(e->output, bare_type_row_bytes(e->out_type, e->n_embd) * e->n_vocab);
}

// At the end of model_gpu_init. Only when the file is in memory: page faults would slow down the threads that read it.
void model_gpu_warm(engine *e) {
    const model *m = e->arch;
    if (!e->screen) model_direct(e);            // only wire output.weight when no screen is being built (avoid mmap PTE shootdown)
    if (gpu_wired) return;
    for (int64_t i = 0; m->hi && i < 256; i++) {
        char in;
        const uint8_t *p = m->lo + (m->hi - m->lo - 1) / 255 * i;
        if (mincore((void *)((uintptr_t)p & ~(uintptr_t)16383), 1, &in) || !(in & 1)) return;
    }
    model_gpu_wire();
    gpu_wired = 1;
}

void model_gpu_ensure_wired(void) {
    if (gpu_wired) return;
    model_gpu_wire();
    gpu_wired = 1;
}

int64_t model_forward_gpu_direct(engine *e, const int32_t *tokens, int64_t n, int64_t pos) {
    static screen_fix *direct;
    screen_fix *fix = e->fix;
    if (!direct) direct = screen_direct(e);
    direct->rank = fix->rank;
    e->fix = direct;
    int64_t ok = (n >= 32) ? model_forward_both(e, tokens, n, pos, WANT_DIRECT)
                           : model_forward_gpu(e, tokens, n, pos, WANT_DIRECT);
    e->fix = fix;
    screen_urgent = 1;
    return ok;
}
