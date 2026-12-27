// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Experts of a model that is larger than the memory it may use. What every token needs (attention, recurrent layers, routers, output)
// is locked in memory; of the experts, those that were chosen most stay there too, and the others are read when a router chose them.
#pragma once
#include "moe.h"

enum { STREAM_READERS = 8, STREAM_BLOCK = 4096 };  // readers besides the waiting thread, alignment of F_NOCACHE reads
extern int model_unread;                    // load.c: the file is not being read in advance
extern int model_fetch_fd;                  // load.c: open fd for selective bare_fetch_range (or -1)
extern int64_t model_memory;                // most bytes that the weights may take in memory, 0: what is free now
int a_is_halved(const uint8_t *w);          // core.c: F32 tensor already halved into wired BF16 memory

typedef struct stream {                     // the experts of one layer
    int64_t n, slots;                       // experts, how many of them have a place
    const uint8_t *file[3]; int64_t bytes[3], skip[3];      // matrix i of expert e: bytes[i] at file[i] + e * skip[i]
    int64_t at[3], room;                    // where matrix i begins in a place, before it is moved to the alignment of the file; size of a place
    int64_t capacity;                       // slots plus spare places used between short passes
    uint8_t *pool, **pages;                 // [slots][room], [n] each place in the primary or staging buffer
    int32_t *slot, *owner;                  // [n] primary place of an expert or -1; [n] the expert or -1
    float *heat;                            // [n] how often it was chosen; what is long ago counts less
    float step;                             // what one choice adds now
    uint8_t **place;                        // [n] where the experts of this pass are, after a_stream_plan
    int32_t *order; int64_t n_order;        // the chosen experts: first those that are here, then the others as they are read
    int64_t n_here;                         // so many are here
    int32_t *queued, *mark;                 // [n] of order[n_here + i] and of expert e: its number among those that are read, or -1
} stream;

// A model without experts whose weights do not fit: every token reads all of them. What fits is locked in memory, and the
// rest is read ahead of each pass into the pages of the file, which are given back behind it. Tell where the pass is:
void a_stream_touch(const uint8_t *w);      // by any thread and for any matrix, before its rows are computed. Nothing waits
void a_stream_add(amoe *m);                 // from a_moe_load: m must stay where it is
amoe *const *a_stream_layers(int64_t *n);
void a_stream_open(arch *a);                // after everything is loaded: sets m->live of all layers if the model is too large
// By one thread, after the choice: count[e] tokens chose expert e. Reading begins. PLAN_ALL: every expert gets a place that lasts, for
// a pass that needs them at the same time (use a_stream_wait_few). Else a place may be lent, until a_stream_used of an expert. PLAN_PART: after a_stream_guess,
// and more tokens of the same pass follow with a plan of their own: what is here stays.
enum { PLAN = 0, PLAN_ALL = 1, PLAN_PART = 2 };
void a_stream_plan(stream *s, const int32_t *count, int64_t tokens, int all);
int  a_stream_prefetch_idle(void);          // 1 when no background expert read is in flight
int  a_stream_prefetch(stream *s, int32_t e);   // 1 if already resident, 0 if prefetch started or queue busy
void a_stream_wait_few(int through);        // PLAN_ALL only: wait through the gates (0), ups (1) or downs (2)
void a_stream_guess(stream *s);             // before the choice: the next plan is for s and many tokens, reading begins now
void a_stream_settle(stream *s);            // after a guess, its plans and their work: the experts that were chosen most stay
void a_stream_wait(const stream *s, int64_t i);         // returns when order[i] is here
int  a_stream_here(const stream *s, int64_t i);         // is it?
void a_stream_used(const stream *s, int64_t i);         // order[0] to order[i] are not needed any more. By one thread
void a_stream_ready(const stream *s, int64_t i);        // used(i - 1), then wait(i): for i = 0, 1, ... to n_order, this ends the plan
const uint8_t *a_stream_lent(int64_t *bytes);           // the lent places
const uint8_t *a_stream_pool(int64_t *bytes);           // the contiguous primary expert pool
void a_stream_waited(uint64_t ns);          // more time for a_stream_times
void a_stream_times(double *wait, double *plan, double *busy);      // seconds
void a_stream_stats(double *share, int64_t *read);          // of the choices, the part that was in memory; bytes read from the disk
static inline const uint8_t *a_stream_at(const stream *s, int64_t e, int64_t i) {       // matrix i: 0 gate, 1 up, 2 down
    return s->place[e] + s->at[i] + ((uintptr_t)(s->file[i] + e * s->skip[i]) & (STREAM_BLOCK - 1));
}
