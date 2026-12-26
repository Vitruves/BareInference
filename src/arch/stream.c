// Experts that are read from the disk: see stream.h.
#include "stream.h"
#include <dispatch/dispatch.h>
#include <errno.h>
#include <mach/mach.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#define PAGE 16384
#define UP(n) (((n) + PAGE - 1) & ~(int64_t)(PAGE - 1))
#define HALF_LIFE 256.0f                    // tokens after which a choice counts half
#define READERS 5                           // threads, and the one that waits: the disk is at its best from 4 on
#define LENT 16                             // places for experts that are read, used once and forgotten
#define LENT_WIDE 96                        // the same for passes of many tokens on the CPU, which need nearly all experts
                                            // on the GPU: for all that have no place of their own, a layer is read as a whole

int64_t model_memory;
static amoe **layers; static int64_t n_layers;

void a_stream_add(amoe *m) {
    if (!(n_layers & 63)) layers = realloc(layers, (size_t)(n_layers + 64) * sizeof *layers);
    if (!layers) bare_fail("out of memory", 0, 0);
    layers[n_layers++] = m;
}

amoe *const *a_stream_layers(int64_t *n) { *n = n_layers; return layers; }

static stream *describe(const amoe *m) {    // NULL: not in the usual form
    if (!m->n_exp || !m->up.w || !m->down.w) return NULL;
    stream *s = a_alloc(sizeof *s);
    int64_t step = m->step ? m->step : m->ff, out = m->down.rows / m->n_exp;
    s->n = m->n_exp; s->step = 1;
    if (m->gate.w) { s->file[0] = m->gate.w; s->skip[0] = step * m->gate.rb; s->bytes[0] = m->ff * m->gate.rb; }
    s->file[1] = m->up.w; s->skip[1] = step * m->up.rb; s->bytes[1] = m->ff * m->up.rb;
    s->file[2] = m->down.w; s->skip[2] = out * m->down.rb; s->bytes[2] = out * m->down.rb;
    for (int i = 0; i < 3; i++) if (s->bytes[i]) { s->at[i] = s->room; s->room += UP(s->bytes[i]) + PAGE; }     // any alignment fits
    return s;
}

// ---------------------------------------------------------------- what stays

static int is_expert(const uint8_t *w) {
    for (int64_t i = 0; i < n_layers; i++) if (w == layers[i]->gate.w || w == layers[i]->up.w || w == layers[i]->down.w) return 1;
    return 0;
}
enum { KEPT, EXPERT, ROWS };                // ROWS: a table of which a token reads a few rows
static int kind(const arch *a, uint64_t i, const uint8_t **at, int64_t *bytes) {
    const gtensor *t = &a->f->tensors[i];
    *at = a->f->data + t->off; *bytes = gfile_bytes(a->f, t);
    if (!a->seen[i] || *bytes <= 0) return ROWS;
    if (is_expert(*at)) return EXPERT;
    if (memmem(t->name, t->len, "per_layer_token_embd", 20) || memmem(t->name, t->len, "engram", 6)) return ROWS;
    return *at == a->e->embd && a->e->embd != a->e->output ? ROWS : KEPT;
}

static int64_t held, refused;
typedef struct { const uint8_t *at; int64_t bytes; } hold_span;
typedef struct { const hold_span *spans; } hold_ctx;
static void hold_job(void *arg, size_t i) {
    const hold_span *s = &((const hold_ctx *)arg)->spans[i];
    uintptr_t from = (uintptr_t)s->at & ~(uintptr_t)(PAGE - 1);
    uintptr_t to = ((uintptr_t)s->at + (uintptr_t)s->bytes + PAGE - 1) & ~(uintptr_t)(PAGE - 1);
    if (mlock((void *)from, to - from)) {
        __atomic_add_fetch(&refused, s->bytes, __ATOMIC_RELAXED);
        madvise((void *)from, to - from, MADV_WILLNEED);
    } else {
        __atomic_add_fetch(&held, s->bytes, __ATOMIC_RELAXED);
    }
}

static void start_reading(int64_t n, int64_t room, int64_t lend);
static void ahead(const arch *a, int but) { // macOS reads what the passes need, except one kind
    int64_t bytes; const uint8_t *at;
    for (uint64_t i = 0; i < a->f->n_tensors; i++) {
        int k = kind(a, i, &at, &bytes);
        if (k == ROWS || k == but) continue;
        uintptr_t from = (uintptr_t)at & ~(uintptr_t)(PAGE - 1);
        madvise((void *)from, (uintptr_t)at + (uintptr_t)bytes - from, MADV_WILLNEED);
    }
}

// What this Mac can give now without pushing the memory of other programs to the disk: all but what programs, macOS and the
// compressor hold (the pages of files do not count, they can be read again), and something for them to go on with.
static int64_t can_have(int64_t ram) {
    vm_statistics64_data_t v; mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) != KERN_SUCCESS) return ram / 2;
    int64_t taken = ((int64_t)v.internal_page_count - (int64_t)v.purgeable_count + v.wire_count + v.compressor_page_count) * (int64_t)vm_kernel_page_size;
    int64_t left = ram - taken - ram / 8, most = ram / 100 * 65;
    if (left < ram / 8) left = ram / 8;
    return left < most ? left : most;
}

static void fetch_non_rows(const arch *a, uint64_t ram) {
    const uint8_t *lo = (const uint8_t *)(uintptr_t)-1, *hi = NULL;
    int64_t bytes; const uint8_t *at;
    for (uint64_t i = 0; i < a->f->n_tensors; i++) {
        int k = kind(a, i, &at, &bytes);
        if (k == ROWS || bytes <= 0) continue;
        if (at < lo) lo = at;
        if (at + bytes > hi) hi = at + bytes;
    }
    if (model_fetch_fd >= 0 && model_unread && ram && hi && lo < hi
        && (uint64_t)(hi - lo) <= ram / 4 * 3) {
        int fd = model_fetch_fd;
        model_fetch_fd = -1;
        model_unread = 0;
        bare_fetch_range(fd, a->f->base, (size_t)(lo - a->f->base), (size_t)(hi - lo));
        return;
    }
    if (model_fetch_fd >= 0) { close(model_fetch_fd); model_fetch_fd = -1; }
    if (model_unread) ahead(a, -1);
}

void a_stream_open(arch *a) {
    uint64_t ram = 0; size_t sz = sizeof ram;
    if (sysctlbyname("hw.memsize", &ram, &sz, NULL, 0)) ram = 0;
    if (!n_layers || !ram) { fetch_non_rows(a, ram); return; }
    int64_t kept = 0, experts = 0, wanted = 0, bytes, lend = a->batch > MAX_BATCH ? LENT_WIDE : LENT; const uint8_t *at;
    for (uint64_t i = 0; i < a->f->n_tensors; i++) switch (kind(a, i, &at, &bytes)) { case KEPT: kept += bytes; break; case EXPERT: experts += bytes; }
    int64_t most = model_memory ? model_memory : can_have((int64_t)ram);
    if (kept + experts <= most) { fetch_non_rows(a, ram); return; }
    if (model_fetch_fd >= 0) { close(model_fetch_fd); model_fetch_fd = -1; }
    stream **s = calloc((size_t)n_layers, sizeof *s);
    if (!s) bare_fail("out of memory", 0, 0);
    for (int64_t i = 0; i < n_layers; i++) if ((s[i] = describe(layers[i]))) wanted += s[i]->n * s[i]->room;
    if (!wanted) { free(s); return; }
    int64_t pool = 0, largest = 0, whole = 0;
    for (int64_t i = 0; i < n_layers; i++) if (s[i]) { if (s[i]->room > largest) largest = s[i]->room; if (s[i]->n > whole) whole = s[i]->n; }
    int gpu = lend > LENT && !model_cpu;    // then so many are lent as have no place: whole - slots
    int64_t extra = (gpu ? whole : lend > LENT ? lend : 0) * largest;
    double share = (double)(most - kept - extra) / (double)(wanted - (gpu ? extra : 0));
    if (share < 0) share = 0; else if (share > 1) share = 1;
    for (int64_t i = 0; i < n_layers; i++) if (s[i]) {
        int64_t least = 2 * layers[i]->used;
        s[i]->slots = (int64_t)(share * (double)s[i]->n);
        if (s[i]->slots < least) s[i]->slots = least < s[i]->n ? least : s[i]->n;
        pool += s[i]->slots * s[i]->room;
        if (gpu && s[i]->n - s[i]->slots > lend) lend = s[i]->n - s[i]->slots;
    }
    uint8_t *p = bare_alloc((size_t)pool);  // locked place by place, when an expert first comes there
    ahead(a, EXPERT);
    hold_span *spans = malloc((size_t)a->f->n_tensors * sizeof *spans);
    size_t n_spans = 0;
    if (spans) {
        for (uint64_t i = 0; i < a->f->n_tensors; i++)
            if (kind(a, i, &at, &bytes) == KEPT) spans[n_spans++] = (hold_span){at, bytes};
        if (n_spans) {
            hold_ctx hc = {spans};
            dispatch_apply_f(n_spans, DISPATCH_APPLY_AUTO, &hc, hold_job);
        }
        free(spans);
    }
    int64_t n = 0;
    for (int64_t i = 0; i < n_layers; i++) if (s[i]) {
        stream *t = s[i];
        t->pool = p; p += t->slots * t->room;
        t->slot = a_alloc((size_t)t->n * 4); t->heat = a_alloc((size_t)t->n * 4);
        t->queued = a_alloc((size_t)t->n * 4); t->mark = a_alloc((size_t)t->n * 4); memset(t->mark, 0xff, (size_t)t->n * 4);
        t->owner = a_alloc((size_t)t->slots * 4); t->order = a_alloc((size_t)t->n * 4); t->place = a_alloc((size_t)t->n * sizeof *t->place);
        memset(t->slot, 0xff, (size_t)t->n * 4); memset(t->owner, 0xff, (size_t)t->slots * 4);
        layers[i]->live = t;
        if (t->n > n) n = t->n;
    }
    free(s);
    start_reading(n, largest, lend);
    if (model_memory != 1) {                // 1: the tests
        bare_warn("model exceeds memory budget: %.1f GB resident + %.1f/%.1f GB experts in RAM; remaining experts stream from disk",
                  (double)kept * 1e-9, (double)pool * 1e-9, (double)experts * 1e-9);
        if (refused) bare_warn("macOS could not wire %.1f GB in memory", (double)refused * 1e-9);
    }
}

// ---------------------------------------------------------------- reading

static struct {
    pthread_mutex_t lock; pthread_cond_t work, done;
    stream *s;                              // of the current plan
    int32_t *e, *left;                      // [n] the experts to read, in order; matrices of each that are not here yet
    int32_t *upto;                          // [n] so many of those before it are lent
    int8_t *lent, *drop;                    // [n] its place is free again after use; not needed after all
    int64_t n, next, back, active;          // experts; matrices given to a thread; lent places that are free again; reads that run
    int guess;                              // made before the choice was known
    uint8_t *place; int64_t room, lend;     // [lend][room]
    int64_t hits, all, bytes;
    uint64_t wait, plan, busy;              // ns: the passes waited, plans were made, reads took (all threads together)
} q = {.lock = PTHREAD_MUTEX_INITIALIZER, .work = PTHREAD_COND_INITIALIZER, .done = PTHREAD_COND_INITIALIZER};

static uint64_t ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static void read_part(const stream *s, int64_t e, int64_t i) {
    const uint8_t *w = s->file[i] + e * s->skip[i];
    int64_t off, lead = (int64_t)((uintptr_t)w & (PAGE - 1)), need = lead + s->bytes[i], got = 0;       // files are mapped at pages
    int fd = gfile_where(w - lead, &off);
    while (got < need) {                    // whole pages go from the disk to their place without a copy
        ssize_t k = pread(fd, s->place[e] + s->at[i] + got, (size_t)(UP(need) - got), off + got);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) bare_fail("cannot read an expert from the model file", 0, 0);
        got += k;
    }
}
static int work(void) {                     // with the lock: reads the next matrix, 0: there is none, or no place for it
    while (q.next < 3 * q.n && q.drop[q.next / 3]) q.next = (q.next / 3 + 1) * 3;
    int64_t j = q.next, k = j / 3, i = j % 3;
    if (k >= q.n || (q.lent[k] && q.upto[k] >= q.back + q.lend)) return 0;
    stream *s = q.s;
    q.next++; q.active++;
    pthread_mutex_unlock(&q.lock);
    uint64_t t0 = ns();
    if (s->bytes[i]) read_part(s, q.e[k], i);
    t0 = ns() - t0;
    pthread_mutex_lock(&q.lock);
    q.busy += t0;
    q.bytes += s->bytes[i];
    q.active--;
    if (!__atomic_sub_fetch(&q.left[k], 1, __ATOMIC_RELEASE) || !q.active) pthread_cond_broadcast(&q.done);
    return 1;
}
static void *reader(void *p) {
    (void)p;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    pthread_mutex_lock(&q.lock);
    for (;;) if (!work()) pthread_cond_wait(&q.work, &q.lock);
    return NULL;
}
static void start_reading(int64_t n, int64_t room, int64_t lend) {
    q.e = a_alloc((size_t)n * 4); q.left = a_alloc((size_t)n * 4); q.upto = a_alloc((size_t)n * 4);
    q.lent = a_alloc((size_t)n); q.drop = a_alloc((size_t)n);
    q.room = room; q.lend = lend; q.place = bare_alloc((size_t)(lend * room));
    pthread_t t;
    for (int i = 0; i < READERS; i++) if (pthread_create(&t, NULL, reader, NULL)) bare_fail("cannot start a thread", 0, 0);
}
const uint8_t *a_stream_lent(int64_t *bytes) { *bytes = q.lend * q.room; return q.place; }

int a_stream_here(const stream *s, int64_t i) {
    return i < s->n_here || !__atomic_load_n(&q.left[s->queued[i - s->n_here]], __ATOMIC_ACQUIRE);
}
void a_stream_used(const stream *s, int64_t i) {
    if (i < s->n_here) return;
    int64_t k = s->queued[i - s->n_here], back = q.upto[k] + q.lent[k];
    pthread_mutex_lock(&q.lock);
    if (back > q.back) { q.back = back; pthread_cond_broadcast(&q.work); }
    pthread_mutex_unlock(&q.lock);
}
void a_stream_wait(const stream *s, int64_t i) {
    if (i < s->n_here || i >= s->n_order) return;
    int64_t k = s->queued[i - s->n_here];
    uint64_t t0 = ns();
    pthread_mutex_lock(&q.lock);
    while (q.left[k]) if (!work()) pthread_cond_wait(&q.done, &q.lock);
    q.wait += ns() - t0;
    pthread_mutex_unlock(&q.lock);
}
void a_stream_ready(const stream *s, int64_t i) { if (i) a_stream_used(s, i - 1); a_stream_wait(s, i); }
void a_stream_times(double *wait, double *plan, double *busy) { *wait = (double)q.wait * 1e-9; *plan = (double)q.plan * 1e-9; *busy = (double)q.busy * 1e-9; }
void a_stream_stats(double *share, int64_t *bytes) { *share = q.all ? (double)q.hits / (double)q.all : 1.0; *bytes = q.bytes; }
void a_stream_waited(uint64_t t) { q.wait += t; }

// ---------------------------------------------------------------- who stays

// With the lock: what is left of the last plan has to be here before its places get new experts
static void finish(void) {
    for (;;) {
        if (work()) continue;
        if (!q.active) break;
        pthread_cond_wait(&q.done, &q.lock);
    }
    for (int64_t k = 0; k < q.n; k++) q.s->mark[q.e[k]] = -1;
    q.n = q.next = q.back = 0; q.guess = 0;
}
static void enqueue(stream *s, int64_t e, int64_t slot) {      // with the lock. slot < 0: a lent place
    int64_t k = q.n, lent = k ? q.upto[k - 1] + q.lent[k - 1] : 0;
    q.e[k] = (int32_t)e; q.left[k] = 3; q.drop[k] = 0; q.lent[k] = slot < 0; q.upto[k] = (int32_t)lent;
    s->mark[e] = (int32_t)k;
    if (slot < 0) s->place[e] = q.place + lent % q.lend * q.room;
    else {
        s->place[e] = s->pool + slot * s->room;
        if (s->owner[slot] >= 0) s->slot[s->owner[slot]] = -1; else if (mlock(s->place[e], (size_t)s->room)) refused += s->room;
        s->owner[slot] = (int32_t)e; s->slot[e] = (int32_t)slot;
    }
    q.n = k + 1;
}
static void hottest_first(int32_t *id, int64_t n, const float *heat) {
    for (int64_t i = 1; i < n; i++) {
        int32_t e = id[i]; int64_t j = i;
        for (; j > 0 && heat[id[j - 1]] < heat[e]; j--) id[j] = id[j - 1];
        id[j] = e;
    }
}

// The next plan will be for s and for many tokens, which choose nearly all experts: those that are not here are read while the
// layer before is still at work, the ones that were chosen most first. Every read of the last plan has to be over.
void a_stream_guess(stream *s) {
    int32_t id[s->n]; int64_t n = 0, slot = 0, lent = 0;
    for (int64_t e = 0; e < s->n; e++) if (s->slot[e] < 0) id[n++] = (int32_t)e;
    hottest_first(id, n, s->heat);
    pthread_mutex_lock(&q.lock);
    finish();
    q.s = s; q.guess = 1;
    for (int64_t i = 0; i < n; i++) {
        while (slot < s->slots && s->owner[slot] >= 0) slot++;
        if (slot == s->slots && lent++ == q.lend) break;
        enqueue(s, id[i], slot < s->slots ? slot : -1);
    }
    pthread_cond_broadcast(&q.work);
    pthread_mutex_unlock(&q.lock);
}

// After the last use of a layer that was read ahead: those that were chosen more than what has a place take the place, by a copy.
void a_stream_settle(stream *s) {
    int32_t id[s->n], cold[s->n]; int64_t n = 0, m = 0;
    pthread_mutex_lock(&q.lock);
    for (int64_t k = 0; k < q.n; k++) if (q.lent[k] && !q.drop[k] && !q.left[k]) id[n++] = q.e[k];
    pthread_mutex_unlock(&q.lock);          // nothing else touches these places before the next plan
    for (int64_t j = 0; j < s->slots; j++) if (s->owner[j] >= 0 && (s->mark[s->owner[j]] < 0 || !__atomic_load_n(&q.left[s->mark[s->owner[j]]], __ATOMIC_ACQUIRE))) cold[m++] = s->owner[j];
    hottest_first(id, n, s->heat); hottest_first(cold, m, s->heat);
    for (int64_t i = 0; i < n && m; i++) {
        int32_t e = id[i], o = cold[--m], slot = s->slot[o];
        if (s->heat[e] <= 1.25f * s->heat[o]) break;
        uint8_t *to = s->pool + slot * s->room;
        memcpy(to, s->place[e], (size_t)s->room);
        s->place[e] = to; s->slot[e] = slot; s->slot[o] = -1; s->owner[slot] = e;
    }
}

void a_stream_plan(stream *s, const int32_t *count, int64_t tokens, int all) {
    int32_t id[s->n]; int64_t n = 0;
    uint64_t t0 = ns();
    s->n_order = 0;
    pthread_mutex_lock(&q.lock);
    if (q.s != s || !q.guess) { if (q.s) finish(); q.s = s; }
    for (int64_t e = 0; e < s->n; e++) if (count[e]) {
        s->heat[e] += s->step * (float)count[e];
        q.all += count[e];
        if (s->mark[e] >= 0) continue;
        if (s->slot[e] < 0) { id[n++] = (int32_t)e; continue; }
        q.hits += count[e];
        s->place[e] = s->pool + s->slot[e] * s->room;
        s->order[s->n_order++] = (int32_t)e;
    }
    s->n_here = s->n_order;
    for (int64_t k = 0; k < q.n; k++) {     // the guess
        int64_t e = q.e[k];
        if (count[e]) { s->queued[s->n_order - s->n_here] = (int32_t)k; s->order[s->n_order++] = (int32_t)e; continue; }
        if (q.next > 3 * k || all == PLAN_PART) continue;       // on its way, or for the tokens that follow
        q.drop[k] = 1;
        if (!q.lent[k]) { s->owner[s->slot[e]] = -1; s->slot[e] = -1; }
    }
    hottest_first(id, n, s->heat);
    for (int64_t i = 0; i < n; i++) {
        int64_t e = id[i], to = -1;
        float least = INFINITY;
        for (int64_t j = 0; j < s->slots; j++) {                        // the place of the one that is chosen least, but not now
            int32_t o = s->owner[j];
            float h = o < 0 ? -1.0f : s->heat[o];
            if ((o < 0 || (!count[o] && s->mark[o] < 0)) && h < least) { least = h; to = j; }
        }
        if (all == PLAN_ALL && to < 0) bare_fail("no room in memory for the experts of a token", 0, 0);
        s->queued[s->n_order - s->n_here] = (int32_t)q.n;
        s->order[s->n_order++] = (int32_t)e;
        enqueue(s, e, to >= 0 && (all == PLAN_ALL || least < s->heat[e]) ? to : -1);
    }
    s->step *= exp2f((float)tokens / HALF_LIFE);
    if (s->step > 1e30f) { for (int64_t e = 0; e < s->n; e++) s->heat[e] /= s->step; s->step = 1; }
    q.guess = all == PLAN_PART;
    q.plan += ns() - t0;
    if (q.n) pthread_cond_broadcast(&q.work);
    pthread_mutex_unlock(&q.lock);
}
