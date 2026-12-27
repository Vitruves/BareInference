// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Terminal progress dots on stderr TTY: prints growing dots (.... -> .....) whose pace
// accelerates proportionally to real completion progress (model load, bare convert/quantiz, or prefill).
#include "cli.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

enum { PROG_LOAD = 0, PROG_PACK = 1, PROG_PREFILL = 2 };

static pthread_mutex_t p_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  p_cv = PTHREAD_COND_INITIALIZER;
static pthread_t p_thr;
static int p_active, p_stop, p_mode, p_cpu, p_spec, p_dim, p_max_dots;
static int p_dots, p_shown;
static int p_stage_milli;           // 0..1000 milestone from main thread
static int64_t p_pre_total, p_pre_done;
static double p_start_t, p_pre_est_s;

static double read_progress(double now) {
    double p = 0.0;
    if (p_mode == PROG_PACK) {
        uint64_t done = 0, tot = 0;
        bare_pack_progress(&done, &tot);
        if (tot > 0) {
            double r = (double)done / (double)tot;
            // 0..95% during 4 MiB slab streaming, ramping to 100% during final fsync/commit
            p = (done >= tot) ? 1.0 : (0.95 * r);
        }
    } else if (p_mode == PROG_PREFILL) {
        int64_t tot = p_pre_total;
        int64_t done = __atomic_load_n(&p_pre_done, __ATOMIC_ACQUIRE);
        double by_tok = (tot > 0) ? (double)done / (double)tot : 0.0;
        double elapsed = now - p_start_t;
        double by_time = (p_pre_est_s > 0.0) ? (elapsed / p_pre_est_s) : 0.0;
        if (by_time > 0.92) by_time = 0.92;
        p = by_tok > by_time ? by_tok : by_time;
    } else {
        uint64_t f_done = 0, f_tot = 0;
        bare_fetch_progress(&f_done, &f_tot);
        double f = (f_tot > 0) ? (double)f_done / (double)f_tot : -1.0;
        double sc = (double)model_screen_progress() * 0.01;
        double st = (double)__atomic_load_n(&p_stage_milli, __ATOMIC_ACQUIRE) * 0.001;
        if (p_spec) {
            p = (f >= 0.0) ? (0.45 * f + 0.15 * sc + 0.40 * st) : (0.25 * sc + 0.75 * st);
        } else if (p_cpu) {
            p = (f >= 0.0) ? (0.60 * f + 0.25 * sc + 0.15 * st) : (0.55 * sc + 0.45 * st);
        } else {
            p = (f >= 0.0) ? (0.85 * f + 0.15 * st) : st;
        }
    }
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    return p;
}

static void write_all(const char *s, size_t n) {
    ssize_t r = write(STDERR_FILENO, s, n);
    (void)r;
}

static void emit_dot(void) {
    if (p_dots >= p_max_dots) {
        // Keep strictly on one terminal line so the final erase always leaves a clean screen.
        const char *rst = p_dim ? "\r\033[2K\033[2m.\033[0m" : "\r\033[2K.";
        write_all(rst, strlen(rst));
        p_dots = 1;
        p_shown = 1;
        return;
    }
    const char *dot = p_dim ? "\033[2m.\033[0m" : ".";
    write_all(dot, strlen(dot));
    p_dots++;
    p_shown = 1;
}

static void *progress_thread(void *arg) {
    (void)arg;
    // Dot rate (dots/s) ramps linearly with completion progress p in [0, 1]:
    //   p = 0.00 ->  2.0 dots/s (500 ms/dot)
    //   p = 0.50 -> 21.0 dots/s ( 48 ms/dot)
    //   p = 1.00 -> 40.0 dots/s ( 25 ms/dot)
    const double v_min = 2.0, v_max = 40.0;
    double p_max = 0.0, phase = 0.85;
    double prev = cli_now();

    pthread_mutex_lock(&p_mu);
    p_dots = 0;
    p_shown = 0;
    // Tiny initial grace window so instant errors or sub-20ms turns emit zero stray dots.
    long grace_ns = (p_mode == PROG_PREFILL) ? 30000000L : 15000000L;
    struct timespec grace = {0, grace_ns};
    if (!p_stop) pthread_cond_timedwait_relative_np(&p_cv, &p_mu, &grace);

    while (!p_stop) {
        double now = cli_now();
        double dt = now - prev;
        if (dt < 0.0) dt = 0.0;
        if (dt > 0.1) dt = 0.1;
        prev = now;

        double p = read_progress(now);
        if (p > p_max) p_max = p;
        double rate = v_min + (v_max - v_min) * p_max;
        phase += rate * dt;
        while (phase >= 1.0) {
            phase -= 1.0;
            emit_dot();
        }

        double need = (1.0 - phase) / rate;
        if (need < 0.004) need = 0.004;
        if (need > 0.020) need = 0.020;
        struct timespec tick = {0, (long)(need * 1e9)};
        pthread_cond_timedwait_relative_np(&p_cv, &p_mu, &tick);
    }
    if (p_shown) {
        write_all("\r\033[2K", 5);
        p_dots = 0;
        p_shown = 0;
    }
    pthread_mutex_unlock(&p_mu);
    return NULL;
}

static void start_common(int mode) {
    pthread_mutex_lock(&p_mu);
    if (p_active) { pthread_mutex_unlock(&p_mu); return; }
    if (!isatty(STDERR_FILENO)) { pthread_mutex_unlock(&p_mu); return; }
    const char *term = getenv("TERM");
    if (term && !strcmp(term, "dumb")) { pthread_mutex_unlock(&p_mu); return; }

    struct winsize ws = {0};
    int cols = (ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 4) ? (int)ws.ws_col - 2 : 78;
    if (cols < 16) cols = 16;
    if (cols > 200) cols = 200;

    p_mode = mode;
    p_dim = getenv("NO_COLOR") == NULL;
    p_max_dots = cols;
    p_stop = 0;
    p_dots = 0;
    p_shown = 0;
    p_start_t = cli_now();
    __atomic_store_n(&p_stage_milli, 0, __ATOMIC_RELEASE);

    if (pthread_create(&p_thr, NULL, progress_thread, NULL) == 0) p_active = 1;
    pthread_mutex_unlock(&p_mu);
}

void cli_load_start(int cpu_mode, int spec_mode) {
    p_cpu = cpu_mode ? 1 : 0;
    p_spec = spec_mode ? 1 : 0;
    start_common(PROG_LOAD);
}

void cli_pack_start(void) {
    start_common(PROG_PACK);
}

void cli_prefill_start(int64_t n_tokens, int is_gpu) {
    p_pre_total = n_tokens > 0 ? n_tokens : 1;
    __atomic_store_n(&p_pre_done, 0, __ATOMIC_RELEASE);
    // Rough prefill duration estimate for single-batch smoothness (~150 tok/s GPU, ~90 tok/s CPU)
    double est = (double)p_pre_total / (is_gpu ? 140.0 : 80.0);
    p_pre_est_s = est < 0.12 ? 0.12 : est;
    start_common(PROG_PREFILL);
}

void cli_prefill_done(int64_t done_tokens) {
    __atomic_store_n(&p_pre_done, done_tokens, __ATOMIC_RELEASE);
}

void cli_load_stage(double stage) {
    if (stage < 0.0) stage = 0.0;
    if (stage > 1.0) stage = 1.0;
    int m = (int)(stage * 1000.0 + 0.5);
    __atomic_store_n(&p_stage_milli, m, __ATOMIC_RELEASE);
}

void cli_load_stop(void) {
    pthread_mutex_lock(&p_mu);
    if (!p_active) {
        pthread_mutex_unlock(&p_mu);
        return;
    }
    p_active = 0;
    p_stop = 1;
    pthread_t thr = p_thr;
    pthread_cond_signal(&p_cv);
    pthread_mutex_unlock(&p_mu);
    pthread_join(thr, NULL);
}

void cli_progress_pause(void) {
    pthread_mutex_lock(&p_mu);
    if (p_active && p_shown) {
        write_all("\r\033[2K", 5);
        p_dots = 0;
        p_shown = 0;
    }
}

void cli_progress_resume(void) {
    pthread_mutex_unlock(&p_mu);
}
