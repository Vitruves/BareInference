// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Shared layout for Hybrid GPU + CPU AMX co-execution (MTLSharedEvent) between gpu.c and amx_blas.S.
#ifndef HYBRID_H
#define HYBRID_H

#define HYBRID_MAX_JOBS 256
#define HYBRID_MIN_N    9

#define HJ_WAIT     0
#define HJ_SIG      8
#define HJ_H_CPU    16
#define HJ_H_STRIDE 24
#define HJ_N        32
#define HJ_COLS     40
#define HJ_N_MATS   48
#define HJ_W0       56
#define HJ_DST0     64
#define HJ_ROWS0    72
#define HJ_STRIDE0  80
#define HJ_TYPE0    88
#define HJ_W1       96
#define HJ_DST1     104
#define HJ_ROWS1    112
#define HJ_STRIDE1  120
#define HJ_TYPE1    128
#define HJ_SIZE     144

#define HR_EVENT    0
#define HR_JOBS     8
#define HR_N_JOBS   16

#ifndef __ASSEMBLER__
#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint64_t wait_val;
    uint64_t sig_val;
    const void *h_cpu;
    int64_t h_stride;
    int64_t n;
    int64_t cols;
    int64_t n_mats;
    const uint8_t *w0;
    float *dst0;
    int64_t rows0;
    int64_t stride0;
    int64_t type0;
    const uint8_t *w1;
    float *dst1;
    int64_t rows1;
    int64_t stride1;
    int64_t type1;
    int64_t pad;
} hybrid_job;

typedef struct {
    void *event;
    const hybrid_job *jobs;
    int64_t n_jobs;
} hybrid_run_ctx;

typedef struct {
    int64_t gpu_rows0;
    int64_t gpu_rows1;
    uint64_t wait_val;
    uint64_t sig_val;
} hybrid_plan;

_Static_assert(sizeof(hybrid_job) == HJ_SIZE, "hybrid_job size");
_Static_assert(offsetof(hybrid_job, w0) == HJ_W0, "HJ_W0");
_Static_assert(offsetof(hybrid_job, w1) == HJ_W1, "HJ_W1");
_Static_assert(offsetof(hybrid_job, type1) == HJ_TYPE1, "HJ_TYPE1");
_Static_assert(offsetof(hybrid_run_ctx, n_jobs) == HR_N_JOBS, "HR_N_JOBS");

extern hybrid_run_ctx hybrid_run;
void     bare_hybrid_amx_pass(void *e, int64_t tid);
uint64_t metal_event_get(void *ev);
void     metal_event_set(void *ev, uint64_t val);
#endif
#endif
