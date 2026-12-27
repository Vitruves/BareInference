// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Experts that are read from the disk: see stream.h.
#include "stream.h"
#include "../gpu/experts.h"
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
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
#define BLOCK_UP(n) (((n) + STREAM_BLOCK - 1) & ~(int64_t)(STREAM_BLOCK - 1))
#define HALF_LIFE 256.0f                    // tokens after which a choice counts half in a prompt
#define DECODE_HALF_LIFE 32.0f              // adapt to the recent choices of the answer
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
    // Keep the primary slots unchanged: their order determines the order
    // of floating-point additions for a prompt on the CPU.
    for (int i = 0; i < 3; i++) if (s->bytes[i]) s->room += UP(s->bytes[i]) + PAGE;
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
    if (a_is_halved(*at)) return ROWS;
    if (memmem(t->name, t->len, "per_layer_token_embd", 20) || memmem(t->name, t->len, "engram", 6)) return ROWS;
    // The output matrix is read by rows too, but by hundreds for every token, wherever the screen found candidates: with the
    // model larger than the memory, macOS drops its pages between two tokens and reads them again one by one. It is kept.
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

static uint8_t *pool_base;
static int64_t pool_total_bytes;
const uint8_t *a_stream_pool(int64_t *bytes) { *bytes = pool_total_bytes; return pool_base; }

static void start_reading(int64_t n, int64_t room, int64_t lend, int64_t spare, int64_t max_used);
static void wire_open(int k, uint8_t *at, int64_t bytes);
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
// That holds for a model that stays in the pages of its file. Experts that are read into a pool are memory of this program: macOS
// keeps a share of the memory for files (vm.vm_page_filecache_min), and below it compresses the memory of programs to get it back.
// Experts are cold most of the time and do not compress: they would be the first to go, and come back from the swap file. So a
// pool may take what is free and the pages of files, less the share that macOS keeps for files. own: what the program needs besides.
static int64_t can_have(int64_t ram, int64_t own) {
    vm_statistics64_data_t v; mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) != KERN_SUCCESS) return ram / 2;
    int64_t page = (int64_t)vm_kernel_page_size, most = ram / 100 * 72, left;
    if (own < 0) {
        int64_t taken = ((int64_t)v.internal_page_count - (int64_t)v.purgeable_count + v.wire_count + v.compressor_page_count) * page;
        int64_t headroom = ram / 20 < (1LL << 30) ? ram / 20 : (1LL << 30);
        left = ram - taken - headroom;
    } else {
        // Of the memory that it can still page (free, files, programs: wired memory is not among it), macOS wants 10/36 for
        // files, so 26/36 of what is left after the weights are wired has to hold the programs and the rest of this one. The
        // value of the sysctl is this share of the memory at some earlier moment, with another program's wired memory or without.
        int64_t loose = ((int64_t)v.free_count + (int64_t)v.purgeable_count) * page, files = (int64_t)v.external_page_count * page;
        int64_t theirs = ((int64_t)v.internal_page_count - (int64_t)v.purgeable_count) * page, rest = own + ram / 32;
        if (theirs < 0) theirs = 0;
        left = loose + files + theirs - (theirs + rest) / 26 * 36;
        bare_log(2, "memory: %.1f GB free, %.1f GB of files, %.1f GB of programs, %.1f GB for the rest of this one: %.1f GB for the weights",
                 (double)loose * 1e-9, (double)files * 1e-9, (double)theirs * 1e-9, (double)rest * 1e-9, (double)left * 1e-9);
    }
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

static void start_warmer(int64_t max_used);
static int tide_open(arch *a, int64_t ram);

void a_stream_open(arch *a) {
    uint64_t ram = 0; size_t sz = sizeof ram;
    if (sysctlbyname("hw.memsize", &ram, &sz, NULL, 0)) ram = 0;
    if (!n_layers || !ram) { if (!ram || !tide_open(a, (int64_t)ram)) fetch_non_rows(a, ram); return; }
    int64_t kept = 0, experts = 0, wanted = 0, bytes, lend = a->batch > MAX_BATCH ? LENT_WIDE : LENT; const uint8_t *at;
    for (uint64_t i = 0; i < a->f->n_tensors; i++) switch (kind(a, i, &at, &bytes)) { case KEPT: kept += bytes; break; case EXPERT: experts += bytes; }
    int64_t most = model_memory ? model_memory : can_have((int64_t)ram, -1);
    if (!model_memory && !model_cpu) {
        int64_t gpu_soft = (int64_t)(ram / 100 * 58);
        if (most > gpu_soft) most = gpu_soft;
        int64_t gpu_ws = gx_working_set_max();
        if (gpu_ws > 0) {
            int64_t gpu_cap = kept + (gpu_ws - gpu_ws / 4);
            if (most > gpu_cap) most = gpu_cap;
        }
    }
    if (kept + experts <= most) { fetch_non_rows(a, ram); return; }
    if (!model_memory) {                    // the screen of the output, its columns, and what a pass works with
        int64_t rows = (a->n_vocab + 63) & ~(int64_t)63, own = rows * (a->n_embd / 4 + 4 + SCREEN_COLS * 2) + (512LL << 20);
        int64_t pooled = can_have((int64_t)ram, own);
        if (pooled < most) most = pooled;
    }
    if (model_fetch_fd >= 0) { close(model_fetch_fd); model_fetch_fd = -1; }
    stream **s = calloc((size_t)n_layers, sizeof *s);
    if (!s) bare_fail("out of memory", 0, 0);
    for (int64_t i = 0; i < n_layers; i++) if ((s[i] = describe(layers[i]))) wanted += s[i]->n * s[i]->room;
    if (!wanted) { free(s); return; }
    int64_t pool = 0, largest = 0, whole = 0, max_used = 1;
    int can_borrow = 1;
    for (int64_t i = 0; i < n_layers; i++) if (s[i]) {
        if (s[i]->room > largest) largest = s[i]->room;
        if (s[i]->n > whole) whole = s[i]->n;
        if (layers[i]->used > max_used) max_used = layers[i]->used;
    }
    int was_wide = lend > LENT;
    if (lend > whole) lend = whole;
    int gpu = was_wide && !model_cpu;       // then so many are lent as have no place: whole - slots
    if (!model_memory && !gpu && was_wide && most > kept && largest > 0) {
        int64_t cap = (most - kept) / (8 * largest);
        if (cap < 4) cap = 4;
        if (lend > cap) lend = cap;
    }
    int64_t extra = (gpu ? whole : was_wide ? lend : 0) * largest;
    int64_t need = wanted - (gpu ? extra : 0);
    double share = need > 0 ? (double)(most - kept - extra) / (double)need : 0;
    if (share < 0) share = 0; else if (share > 1) share = 1;
    largest = 0;
    double want_slots = 0;
    int64_t got_slots = 0;
    for (int64_t i = 0; i < n_layers; i++) if (s[i]) {
        // For top-1 layers a second permanent slot can cost several GB
        // over the stack. A second token can borrow a prompt slot instead.
        // Without a budget from the user, a layer of single experts may have no place at all: its experts then come to the places
        // that are lent, one token after the other. Reading them every time is slow, but memory that macOS has to take back is slower.
        int64_t least = layers[i]->used == 1 && !a->mtp.has ? (model_memory ? 1 : 0) : FEW_TOKENS * layers[i]->used;
        if (model_memory) {
            s[i]->slots = (int64_t)(share * (double)s[i]->n);
        } else {
            want_slots += share * (double)s[i]->n;
            s[i]->slots = (int64_t)(want_slots + 1e-9) - got_slots;
        }
        if (s[i]->slots < least) s[i]->slots = least < s[i]->n ? least : s[i]->n;
        if (s[i]->slots > s[i]->n) s[i]->slots = s[i]->n;
        got_slots += s[i]->slots;
        // Each locked slot starts on a VM page. Inside it, independent
        // reads into the shared CPU/Metal pool only need disk alignment.
        stream *t = s[i];
        int64_t size = 0;
        for (int k = 0; k < 3; k++) if (t->bytes[k]) {
            t->at[k] = size;
            size += BLOCK_UP(t->bytes[k] + STREAM_BLOCK - 1);
        }
        t->room = UP(size);
        t->capacity = t->slots;
        if (t->slots < least) can_borrow = 0;
        if (t->room > largest) largest = t->room;
        pool += t->slots * t->room;
        if (gpu && s[i]->n - s[i]->slots > lend) lend = s[i]->n - s[i]->slots;
    }
    // PLAN_ALL never needs the prompt staging area. During generation it
    // can hold evicted experts, along with the padding saved inside slots.
    int64_t spare = can_borrow && most > kept + pool ? most - kept - pool : 0;
    uint8_t *p = bare_alloc((size_t)(pool ? pool : PAGE));  // locked place by place, when an expert first comes there: wire
    pool_base = p;
    pool_total_bytes = pool;
    wire_open(0, p, pool);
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
        t->pages = a_alloc((size_t)t->n * sizeof *t->pages);
        for (int64_t j = 0; j < t->slots; j++) t->pages[j] = t->pool + j * t->room;
        t->slot = a_alloc((size_t)t->n * 4); t->heat = a_alloc((size_t)t->n * 4);
        t->queued = a_alloc((size_t)t->n * 4); t->mark = a_alloc((size_t)t->n * 4); memset(t->mark, 0xff, (size_t)t->n * 4);
        t->owner = a_alloc((size_t)t->n * 4); t->order = a_alloc((size_t)t->n * 4); t->place = a_alloc((size_t)t->n * sizeof *t->place);
        memset(t->slot, 0xff, (size_t)t->n * 4); memset(t->owner, 0xff, (size_t)t->n * 4);
        layers[i]->live = t;
        if (t->n > n) n = t->n;
    }
    free(s);
    start_reading(n, largest, lend, spare, max_used);
    if (!model_memory && experts <= 2 * most) start_warmer(max_used);
    if (model_memory != 1) {                // 1: the tests
        bare_warn("model exceeds memory budget: %.1f GB resident + up to %.1f/%.1f GB experts in RAM; remaining experts stream from disk",
                  (double)kept * 1e-9, (double)(pool + spare) * 1e-9, (double)experts * 1e-9);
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
    int prefetch, borrowed;                 // decode single-expert lookahead prefetch; spare pages lent to layers
    int64_t offset;                          // next slice of a large projection, under lock
    int few; int64_t pending[3];            // PLAN_ALL: matrices not yet read, by projection
    uint8_t *place; int64_t room, lend;     // [lend][room] during a prompt
    int64_t spare, decode_lend;             // bytes available in place for generation; non-evicting decode scratch slots
    int64_t hits, all, bytes;
    uint64_t wait, plan, busy;              // ns: the passes waited, plans were made, reads took (all threads together)
} q = {.lock = PTHREAD_MUTEX_INITIALIZER, .work = PTHREAD_COND_INITIALIZER, .done = PTHREAD_COND_INITIALIZER};

static uint64_t ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// Dedicated F_NOCACHE file descriptors so streaming pread() DMAs directly from
// NVMe into our expert pool without double-buffering in XNU's UBC or evicting ROWS.
static pthread_mutex_t nc_lock = PTHREAD_MUTEX_INITIALIZER;
static struct { int orig_fd, nc_fd; } nc_map[32];
static int nc_count;
static int stream_nocache_fd(int fd) {
    for (int i = 0; i < __atomic_load_n(&nc_count, __ATOMIC_ACQUIRE); i++)
        if (nc_map[i].orig_fd == fd) return nc_map[i].nc_fd;
    pthread_mutex_lock(&nc_lock);
    for (int i = 0; i < nc_count; i++) {
        if (nc_map[i].orig_fd == fd) { int r = nc_map[i].nc_fd; pthread_mutex_unlock(&nc_lock); return r; }
    }
    int nfd = dup(fd);
    if (nfd >= 0) fcntl(nfd, F_NOCACHE, 1);
    else nfd = fd;
    if (nc_count < 32) {
        nc_map[nc_count].orig_fd = fd;
        nc_map[nc_count].nc_fd = nfd;
        __atomic_store_n(&nc_count, nc_count + 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&nc_lock);
    return nfd;
}

// A place is wired when weights first come there, a megabyte at a time. macOS cannot compress what is wired; of the memory of
// programs it compresses first what was not used for a while, which is what most experts are, and they do not compress: they
// went to the swap file and came back from it. When macOS says that memory is critically short, everything is released again.
enum { WIRE = 20 };
static struct { uint8_t *at; int64_t bytes; uint8_t *done; } wires[2];      // the pool, and the places that are lent
static int wire_off;
static void wire_open(int k, uint8_t *at, int64_t bytes) {
    wires[k].done = calloc((size_t)(bytes >> WIRE) + 1, 1);
    wires[k].at = at; wires[k].bytes = wires[k].done ? bytes : 0;
}
static void wire(const uint8_t *at, int64_t bytes) {
    if (bytes <= 0 || __atomic_load_n(&wire_off, __ATOMIC_RELAXED)) return;
    for (int k = 0; k < 2; k++) {
        if (at < wires[k].at || at >= wires[k].at + wires[k].bytes) continue;
        int64_t from = (at - wires[k].at) >> WIRE, to = (at + bytes - 1 - wires[k].at) >> WIRE, last = (wires[k].bytes - 1) >> WIRE;
        for (int64_t g = from; g <= to && g <= last; g++) {
            uint8_t no = 0;
            if (__atomic_load_n(&wires[k].done[g], __ATOMIC_RELAXED)) continue;
            if (!__atomic_compare_exchange_n(&wires[k].done[g], &no, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) continue;
            int64_t off = g << WIRE, len = wires[k].bytes - off < (1LL << WIRE) ? wires[k].bytes - off : 1LL << WIRE;
            if (mlock(wires[k].at + off, (size_t)len)) { __atomic_store_n(&wire_off, 1, __ATOMIC_RELAXED); return; }
        }
    }
}
static void unwire(void *p) {
    (void)p;
    if (__atomic_exchange_n(&wire_off, 1, __ATOMIC_ACQ_REL)) return;
    for (int k = 0; k < 2; k++) if (wires[k].bytes) munlock(wires[k].at, (size_t)wires[k].bytes);
}

static void read_part(const stream *s, int64_t e, int64_t i, int64_t got, int64_t limit) {
    const uint8_t *w = s->file[i] + e * s->skip[i];
    int64_t off, lead = (int64_t)((uintptr_t)w & (STREAM_BLOCK - 1)), need = lead + s->bytes[i];       // files are mapped at pages
    if (need > limit) need = limit;
    int fd = stream_nocache_fd(gfile_where(w - lead, &off));
    wire(s->place[e] + s->at[i] + got, BLOCK_UP(need) - got);
    while (got < need) {                    // whole blocks go from the disk to their place without a copy
        ssize_t k = pread(fd, s->place[e] + s->at[i] + got, (size_t)(BLOCK_UP(need) - got), off + got);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) bare_fail("cannot read an expert from the model file", 0, 0);
        got += k;
    }
}
static int work(void) {                     // with the lock: reads the next matrix, 0: there is none, or no place for it
    int64_t k, i;
    if (q.few) {
        // All slots are reserved. The CPU can start gates while we read
        // ups, then start ups while we read the output weights.
        if (q.next >= 3 * q.n) return 0;
        i = q.next / q.n;
        k = q.next % q.n;
    } else {
        while (q.next < 3 * q.n && q.drop[q.next / 3]) q.next = (q.next / 3 + 1) * 3;
        k = q.next / 3; i = q.next % 3;
        if (k >= q.n || (q.lent[k] && q.upto[k] >= q.back + q.lend)) return 0;
    }
    stream *s = q.s;
    // A single large expert would give just three readers work. Slice
    // its aligned file ranges to fill the queue, preserving the fence
    // per projection. Never split the smaller reads of a many-expert plan.
    int64_t from = q.offset, limit = s->bytes[i] + STREAM_BLOCK;
    int64_t slice = BLOCK_UP((s->bytes[i] + STREAM_READERS - 1) / STREAM_READERS);
    if (slice < (1 << 20)) slice = 1 << 20;
    else if (slice > (8 << 20)) slice = 8 << 20;
    if (q.few && q.n <= 2 && s->bytes[i] - from > slice) {
        limit = q.offset = from + slice;
        q.pending[i]++;
    } else {
        q.offset = 0;
        q.next++;
    }
    q.active++;
    pthread_mutex_unlock(&q.lock);
    uint64_t t0 = ns();
    if (s->bytes[i]) read_part(s, q.e[k], i, from, limit);
    t0 = ns() - t0;
    pthread_mutex_lock(&q.lock);
    q.busy += t0;
    if (!from) q.bytes += s->bytes[i];
    q.active--;
    if (q.few) {
        if (!--q.pending[i] || !q.active) pthread_cond_broadcast(&q.done);
    } else if (!__atomic_sub_fetch(&q.left[k], 1, __ATOMIC_RELEASE) || !q.active) pthread_cond_broadcast(&q.done);
    return 1;
}
static void *reader(void *p) {
    (void)p;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    pthread_mutex_lock(&q.lock);
    for (;;) if (!work()) pthread_cond_wait(&q.work, &q.lock);
    return NULL;
}
static int64_t staging_size(void) { return q.spare > q.lend * q.room ? q.spare : q.lend * q.room; }
static void start_reading(int64_t n, int64_t room, int64_t lend, int64_t spare, int64_t max_used) {
    q.e = a_alloc((size_t)n * 4); q.left = a_alloc((size_t)n * 4); q.upto = a_alloc((size_t)n * 4);
    q.lent = a_alloc((size_t)n); q.drop = a_alloc((size_t)n);
    q.room = room; q.lend = lend; q.spare = spare;
    int64_t dl = FEW_TOKENS * max_used;
    if (dl > 16) dl = 16;
    if (!model_memory && room > 0 && spare > 8 * dl * room) q.decode_lend = dl;
    else if (!model_memory && room > 0 && lend > 0) q.decode_lend = dl < lend ? dl : lend;
    else q.decode_lend = 0;
    q.place = bare_alloc((size_t)staging_size());
    wire_open(1, q.place, staging_size());
    dispatch_source_t hard = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, DISPATCH_MEMORYPRESSURE_CRITICAL,
                                                    dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    if (hard) { dispatch_source_set_event_handler_f(hard, unwire); dispatch_resume(hard); }
    pthread_t t;
    for (int i = 0; i < STREAM_READERS; i++) if (pthread_create(&t, NULL, reader, NULL)) bare_fail("cannot start a thread", 0, 0);
}
const uint8_t *a_stream_lent(int64_t *bytes) { *bytes = staging_size(); return q.place; }

void a_stream_wait_few(int through) {
    uint64_t t0 = ns();
    pthread_mutex_lock(&q.lock);
    for (int i = 0; i <= through; i++) while (q.pending[i]) {
        if (q.next < (through + 1) * q.n && work()) continue;
        pthread_cond_wait(&q.done, &q.lock);
    }
    q.wait += ns() - t0;
    pthread_mutex_unlock(&q.lock);
}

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
void a_stream_times(double *wait, double *plan, double *busy) {
    pthread_mutex_lock(&q.lock);
    *wait = (double)q.wait * 1e-9; *plan = (double)q.plan * 1e-9; *busy = (double)q.busy * 1e-9;
    pthread_mutex_unlock(&q.lock);
}
void a_stream_stats(double *share, int64_t *bytes) {
    pthread_mutex_lock(&q.lock);
    *share = q.all ? (double)q.hits / (double)q.all : 1.0; *bytes = q.bytes;
    pthread_mutex_unlock(&q.lock);
}
void a_stream_waited(uint64_t t) {
    pthread_mutex_lock(&q.lock);
    q.wait += t;
    pthread_mutex_unlock(&q.lock);
}

// ---------------------------------------------------------------- who stays

// More distinct experts than primary slots in the prompt predicts more
// misses in this layer. Keep a share for layers without a prompt (MTP).
static int64_t demand(const amoe *m) {
    const stream *s = m->live;
    if (!s || s->n == s->slots) return 0;
    if (m->decode_only && !s->n_order) {
        int64_t guess = s->n / 4 < s->n - s->slots ? s->n / 4 : s->n - s->slots;
        return guess > m->used ? guess : m->used;
    }
    int64_t n = s->n_order - s->slots;
    return n > m->used ? n : m->used;
}
static void borrow_pages(void) {
    int64_t st = staging_size(), scratch = q.decode_lend * q.room;
    int64_t cap = st > scratch ? st - scratch : 0;
    int64_t budget = q.spare < cap ? q.spare : cap, left = budget, total = 0;
    for (int64_t i = 0; i < n_layers; i++) total += demand(layers[i]);
    for (int64_t i = 0; i < n_layers; i++) {
        stream *s = layers[i]->live;
        int64_t weight = demand(layers[i]);
        if (!weight) continue;
        int64_t avail = left / s->room;
        int64_t extra = (avail * weight + total / 2) / total;
        if (extra > avail) extra = avail;
        if (extra > s->n - s->slots) extra = s->n - s->slots;
        s->capacity = s->slots + extra;
        for (int64_t j = s->slots; j < s->capacity; j++) {
            s->pages[j] = q.place + (budget - left);
            s->owner[j] = -1;
            left -= s->room;
        }
        total -= weight;
    }
}
static int in_pool(const stream *s, const uint8_t *p) {
    return (uintptr_t)p - (uintptr_t)s->pool < (uintptr_t)(s->slots * s->room);
}
// Before another prompt uses the staging area, move any primary expert
// that still lives there back to a displaced page in its original pool.
static void return_pages(void) {
    for (int64_t i = 0; i < n_layers; i++) {
        stream *s = layers[i]->live;
        if (!s || s->capacity == s->slots) continue;
        int64_t src = s->slots;
        for (int64_t j = 0; j < s->slots; j++) if (!in_pool(s, s->pages[j])) {
            while (src < s->capacity && !in_pool(s, s->pages[src])) src++;
            if (src == s->capacity) bare_fail("lost an expert buffer", 0, 0);
            uint8_t *to = s->pages[src++];
            int32_t e = s->owner[j];
            if (e >= 0) {
                wire(to, s->room);
                memcpy(to, s->pages[j], (size_t)s->room);
                s->place[e] = to;
            }
            s->pages[j] = to;
        }
        s->capacity = s->slots;
    }
}

// With the lock: what is left of the last plan has to be here before its places get new experts
static void finish(int few) {
    if (q.prefetch) {
        q.next = 3 * q.n;
        q.offset = 0;
    }
    for (;;) {
        if (work()) continue;
        if (!q.active) break;
        pthread_cond_wait(&q.done, &q.lock);
    }
    if (q.prefetch && q.n == 1 && (q.pending[0] || q.pending[1] || q.pending[2])) {
        int32_t pe = q.e[0], sl = q.s->slot[pe];
        if (sl >= 0) { q.s->owner[sl] = -1; q.s->slot[pe] = -1; }
    }
    for (int64_t k = 0; k < q.n; k++) q.s->mark[q.e[k]] = -1;
    if (q.spare && few != q.borrowed) {
        if (few) borrow_pages(); else return_pages();
        q.borrowed = few;
    }
    q.n = q.next = q.back = q.offset = 0;
    q.guess = q.few = q.prefetch = 0;
}
static void enqueue_ex(stream *s, int64_t e, int64_t slot, int decode_scratch) {
    int64_t k = q.n, lent = k ? q.upto[k - 1] + q.lent[k - 1] : 0;
    q.e[k] = (int32_t)e; q.left[k] = 3; q.drop[k] = 0; q.lent[k] = slot < 0; q.upto[k] = (int32_t)lent;
    s->mark[e] = (int32_t)k;
    if (slot < 0) {
        if (decode_scratch && q.decode_lend > 0)
            s->place[e] = q.place + staging_size() - ((lent % q.decode_lend) + 1) * q.room;
        else
            s->place[e] = q.place + lent % q.lend * q.room;
    } else {
        s->place[e] = s->pages[slot];
        if (s->owner[slot] >= 0) s->slot[s->owner[slot]] = -1;
        s->owner[slot] = (int32_t)e; s->slot[e] = (int32_t)slot;
    }
    q.n = k + 1;
}
static void enqueue(stream *s, int64_t e, int64_t slot) { enqueue_ex(s, e, slot, 0); }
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
    finish(0);
    q.s = s; q.guess = 1;
    for (int64_t i = 0; i < n; i++) {
        while (slot < s->slots && s->owner[slot] != -1) slot++;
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
        uint8_t *to = s->pages[slot];
        wire(to, s->room);
        memcpy(to, s->place[e], (size_t)s->room);
        s->place[e] = to; s->slot[e] = slot; s->slot[o] = -1; s->owner[slot] = e;
    }
}

// Short passes choose the same primary slots as before. Keep displaced
// experts in the spare pages. A hit swaps pointers between Metal buffers,
// so neither copying the weights nor reading them from disk is necessary.
static int reuse(stream *s, int32_t e, int64_t slot, const int32_t *count) {
    int32_t old = s->owner[slot];
    int64_t pick = -1;
    float least = old < 0 ? -1 : s->heat[old];
    for (int64_t i = s->slots; i < s->capacity; i++) {
        int32_t o = s->owner[i];
        if (o == e) { pick = i; break; }
        if (o >= 0 && count[o]) continue;   // may be needed later in this plan
        float h = o < 0 ? -1 : s->heat[o];
        if (h < least) { least = h; pick = i; }
    }
    if (pick < 0) return 0;
    uint8_t *p = s->pages[pick];
    s->pages[pick] = s->pages[slot]; s->pages[slot] = p;
    if (old >= 0) s->slot[old] = -1;
    s->owner[slot] = s->owner[pick]; s->owner[pick] = old;
    if (s->owner[slot] != e) return 0;      // enqueue will fill the vacated place
    s->slot[e] = (int32_t)slot;
    s->place[e] = p;
    return 1;
}

int a_stream_prefetch_idle(void) {
    return !model_memory && !__atomic_load_n(&q.active, __ATOMIC_RELAXED) && !__atomic_load_n(&q.n, __ATOMIC_RELAXED);
}

int a_stream_prefetch(stream *s, int32_t e) {
    if (model_memory || !s || e < 0 || e >= s->n) return 0;
    if (s->slot[e] >= 0) return 1;
    for (int64_t j = s->slots; j < s->capacity; j++) if (s->owner[j] == e) return 1;
    pthread_mutex_lock(&q.lock);
    if (s->slot[e] >= 0) { pthread_mutex_unlock(&q.lock); return 1; }
    for (int64_t j = s->slots; j < s->capacity; j++) if (s->owner[j] == e) { pthread_mutex_unlock(&q.lock); return 1; }
    if (q.active || q.n) { pthread_mutex_unlock(&q.lock); return 0; }
    if (q.spare && !q.borrowed) { borrow_pages(); q.borrowed = 1; }
    for (int64_t j = s->slots; j < s->capacity; j++) if (s->owner[j] == e) { pthread_mutex_unlock(&q.lock); return 1; }
    int64_t to = -1;
    float least = INFINITY;
    for (int64_t j = 0; j < s->slots; j++) {
        int32_t o = s->owner[j];
        if (o == -2) continue;
        float h = o < 0 ? -1.0f : s->heat[o];
        if (h < least) { least = h; to = j; }
    }
    if (to < 0) { pthread_mutex_unlock(&q.lock); return 0; }
    q.s = s;
    q.n = q.next = q.back = q.offset = 0;
    if (s->capacity > s->slots) {
        int64_t pick = -1;
        float coldest = least;
        for (int64_t j = s->slots; j < s->capacity; j++) {
            int32_t o = s->owner[j];
            float h = o < 0 ? -1.0f : s->heat[o];
            if (h < coldest) { coldest = h; pick = j; }
        }
        if (pick >= 0) {
            int32_t old = s->owner[to];
            uint8_t *p = s->pages[pick];
            s->pages[pick] = s->pages[to]; s->pages[to] = p;
            if (old >= 0) s->slot[old] = -1;
            s->owner[to] = s->owner[pick]; s->owner[pick] = old;
        }
        enqueue(s, e, to);
    } else if (q.decode_lend > 0 && least >= 0.0f && least > s->heat[e]) {
        enqueue_ex(s, e, -1, 1);
    } else if (s->slots == 1 && !q.spare && least >= 0.0f && least > s->heat[e]) {
        enqueue(s, e, -1);
    } else {
        enqueue(s, e, to);
    }
    q.few = 1;
    q.prefetch = 1;
    for (int i = 0; i < 3; i++) q.pending[i] = 1;
    pthread_cond_broadcast(&q.work);
    pthread_mutex_unlock(&q.lock);
    return 0;
}

// Multi-threaded contiguous batch pre-warmer: when >= 50% of the model's experts
// fit in our allocated RAM pool, 4 reader threads issue large sequential F_NOCACHE
// pread() bursts (16 contiguous experts = ~2 MB per syscall at 6+ GB/s NVMe DMA)
// during idle NVMe windows so short decode answers hit >= 93% in RAM.
enum { WARM_THREADS = 4, WARM_BATCH = 16 };
static int64_t warmer_reserve;
static int64_t warmer_decode_done;
static int64_t warmer_cursor;

static void *warmer_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    size_t buf_cap = 0;
    uint8_t *buf = NULL;
    for (int pass_decode_only = 1; pass_decode_only >= 0; pass_decode_only--) {
        for (;;) {
            int any_work = 0;
            int64_t start_li = (tid * n_layers) / WARM_THREADS;
            for (int64_t step_li = 0; step_li < n_layers; step_li++) {
                int64_t li = (start_li + step_li) % n_layers;
                amoe *m = layers[li];
                if ((m->decode_only != 0) != pass_decode_only) continue;
                stream *s = m->live;
                if (!s || s->slots <= warmer_reserve) continue;

                int32_t picks[WARM_BATCH], slots[WARM_BATCH];
                uint8_t *dsts[WARM_BATCH];
                int count = 0;

                pthread_mutex_lock(&q.lock);
                while (q.active || q.n) {
                    pthread_mutex_unlock(&q.lock);
                    usleep(100);
                    pthread_mutex_lock(&q.lock);
                }
                int64_t empty = 0;
                for (int64_t j = 0; j < s->slots; j++) if (s->owner[j] == -1) empty++;
                if (empty > warmer_reserve) {
                    int64_t max_claim = empty - warmer_reserve;
                    if (max_claim > WARM_BATCH) max_claim = WARM_BATCH;
                    int64_t cur = (__atomic_fetch_add(&warmer_cursor, WARM_BATCH, __ATOMIC_RELAXED)) % s->n;
                    int64_t e0 = -1;
                    for (int64_t st = 0; st < s->n; st++) {
                        int64_t cand = (cur + st) % s->n;
                        if (s->slot[cand] < 0 && s->mark[cand] < 0) {
                            int in_sp = 0;
                            for (int64_t j = s->slots; j < s->capacity; j++) if (s->owner[j] == cand) { in_sp = 1; break; }
                            if (!in_sp) { e0 = cand; break; }
                        }
                    }
                    if (e0 >= 0) {
                        int64_t j_scan = 0;
                        for (int64_t e = e0; e < s->n && count < max_claim; e++) {
                            if (s->slot[e] >= 0 || s->mark[e] >= 0) break;
                            int in_sp = 0;
                            for (int64_t j = s->slots; j < s->capacity; j++) if (s->owner[j] == e) { in_sp = 1; break; }
                            if (in_sp) break;
                            while (j_scan < s->slots && (s->owner[j_scan] != -1 || !in_pool(s, s->pages[j_scan]))) j_scan++;
                            if (j_scan >= s->slots) break;
                            s->owner[j_scan] = -2;
                            picks[count] = (int32_t)e;
                            slots[count] = (int32_t)j_scan;
                            dsts[count] = s->pages[j_scan];
                            count++;
                            j_scan++;
                        }
                    }
                }
                pthread_mutex_unlock(&q.lock);
                if (!count) continue;
                any_work = 1;

                for (int i = 0; i < 3; i++) {
                    if (!s->bytes[i]) continue;
                    if (count > 1 && s->skip[i] == s->bytes[i]) {
                        const uint8_t *w0 = s->file[i] + (int64_t)picks[0] * s->skip[i];
                        int64_t off0, lead0 = (int64_t)((uintptr_t)w0 & (STREAM_BLOCK - 1));
                        int64_t span = lead0 + (int64_t)count * s->bytes[i];
                        size_t aligned = (size_t)BLOCK_UP(span);
                        if (aligned > buf_cap) {
                            if (buf) munmap(buf, buf_cap);
                            buf_cap = (aligned + PAGE - 1) & ~(size_t)(PAGE - 1);
                            buf = bare_alloc(buf_cap);
                        }
                        int fd = stream_nocache_fd(gfile_where(w0 - lead0, &off0));
                        size_t got = 0;
                        while (got < aligned) {
                            ssize_t k = pread(fd, buf + got, aligned - got, off0 + (int64_t)got);
                            if (k < 0 && errno == EINTR) continue;
                            if (k <= 0) break;
                            got += (size_t)k;
                        }
                        for (int c = 0; c < count; c++) {
                            const uint8_t *wc = w0 + (int64_t)c * s->bytes[i];
                            int64_t leadc = (int64_t)((uintptr_t)wc & (STREAM_BLOCK - 1));
                            int64_t src_off = (lead0 + (int64_t)c * s->bytes[i]) - leadc;
                            size_t copy_len = (size_t)(leadc + s->bytes[i]);
                            if ((size_t)src_off + copy_len <= got) {
                                wire(dsts[c] + s->at[i], (int64_t)copy_len);
                                memcpy(dsts[c] + s->at[i], buf + src_off, copy_len);
                            }
                        }
                    } else {
                        for (int c = 0; c < count; c++) {
                            const uint8_t *wc = s->file[i] + (int64_t)picks[c] * s->skip[i];
                            int64_t off, lead = (int64_t)((uintptr_t)wc & (STREAM_BLOCK - 1)), need = lead + s->bytes[i], got = 0;
                            int fd = stream_nocache_fd(gfile_where(wc - lead, &off));
                            wire(dsts[c] + s->at[i], BLOCK_UP(need));
                            while (got < need) {
                                ssize_t k = pread(fd, dsts[c] + s->at[i] + got, (size_t)(BLOCK_UP(need) - got), off + got);
                                if (k < 0 && errno == EINTR) continue;
                                if (k <= 0) break;
                                got += k;
                            }
                        }
                    }
                }

                pthread_mutex_lock(&q.lock);
                for (int c = 0; c < count; c++) {
                    int32_t sl = slots[c], pk = picks[c];
                    if (s->owner[sl] == -2) {
                        int dup_sp = 0;
                        for (int64_t j = s->slots; j < s->capacity; j++) if (s->owner[j] == pk) { dup_sp = 1; break; }
                        if (s->slot[pk] < 0 && s->mark[pk] < 0 && !dup_sp && s->pages[sl] == dsts[c]) {
                            s->owner[sl] = pk;
                            s->slot[pk] = sl;
                            s->place[pk] = dsts[c];
                        } else {
                            s->owner[sl] = -1;
                        }
                    }
                }
                pthread_mutex_unlock(&q.lock);
            }
            if (!any_work) break;
        }
        if (pass_decode_only == 1) __atomic_fetch_add(&warmer_decode_done, 1, __ATOMIC_RELEASE);
    }
    if (buf) munmap(buf, buf_cap);
    return NULL;
}
static void start_warmer(int64_t max_used) {
    warmer_reserve = 2 * FEW_TOKENS * max_used;
    if (warmer_reserve < 4) warmer_reserve = 4;
    __atomic_store_n(&warmer_decode_done, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&warmer_cursor, 0, __ATOMIC_RELAXED);
    int launched = 0;
    for (int i = 0; i < WARM_THREADS; i++) {
        pthread_t t;
        if (!pthread_create(&t, NULL, warmer_worker, (void *)(intptr_t)i)) {
            pthread_detach(t);
            launched++;
        }
    }
    // Give decode_only MTP layers a brief <= 75 ms head-start burst at 6+ GB/s so
    // Layer 40 is already warm before prefill and decode start.
    if (launched > 0) {
        uint64_t t0 = ns();
        while (__atomic_load_n(&warmer_decode_done, __ATOMIC_ACQUIRE) < launched &&
               ns() - t0 < 75000000ULL) {
            usleep(1000);
        }
    }
}

void a_stream_plan(stream *s, const int32_t *count, int64_t tokens, int all) {
    int32_t id[s->n]; int64_t n = 0;
    uint64_t t0 = ns();
    pthread_mutex_lock(&q.lock);
    // Keep an in-flight lookahead prefetch for a future layer running across
    // 100%-resident layers so NVMe DMA overlaps with their compute.
    if (all == PLAN_ALL && q.prefetch && q.s != s) {
        int all_here = 1;
        for (int64_t e = 0; e < s->n; e++) if (count[e] && (s->slot[e] < 0 || s->mark[e] >= 0)) { all_here = 0; break; }
        if (all_here) {
            s->n_order = 0;
            for (int64_t e = 0; e < s->n; e++) if (count[e]) {
                s->heat[e] += s->step * (float)count[e];
                q.all += count[e];
                q.hits += count[e];
                s->place[e] = s->pages[s->slot[e]];
                s->order[s->n_order++] = (int32_t)e;
            }
            s->n_here = s->n_order;
            s->step *= exp2f((float)tokens / DECODE_HALF_LIFE);
            if (s->step > 1e30f) { for (int64_t e = 0; e < s->n; e++) s->heat[e] /= s->step; s->step = 1; }
            q.plan += ns() - t0;
            pthread_mutex_unlock(&q.lock);
            return;
        }
    }
    if (all == PLAN_ALL && q.prefetch && q.s == s && q.n == 1) {
        int32_t pe = q.e[0];
        int can_adopt = count[pe] > 0;
        if (can_adopt) {
            for (int64_t e = 0; e < s->n; e++) if (count[e] && e != pe && s->slot[e] < 0) { can_adopt = 0; break; }
        }
        if (can_adopt) {
            s->n_order = 0;
            for (int64_t e = 0; e < s->n; e++) if (count[e]) {
                s->heat[e] += s->step * (float)count[e];
                q.all += count[e];
                if (e == pe) continue;
                q.hits += count[e];
                s->place[e] = s->pages[s->slot[e]];
                s->order[s->n_order++] = (int32_t)e;
            }
            s->n_here = s->n_order;
            s->queued[0] = 0;
            s->order[s->n_order++] = pe;
            q.prefetch = 0;
            s->step *= exp2f((float)tokens / DECODE_HALF_LIFE);
            if (s->step > 1e30f) { for (int64_t e = 0; e < s->n; e++) s->heat[e] /= s->step; s->step = 1; }
            q.plan += ns() - t0;
            pthread_mutex_unlock(&q.lock);
            return;
        }
    }
    if (q.s != s || !q.guess || all == PLAN_ALL) { finish(all == PLAN_ALL); q.s = s; }
    s->n_order = 0;
    for (int64_t e = 0; e < s->n; e++) if (count[e]) {
        s->heat[e] += s->step * (float)count[e];
        q.all += count[e];
        if (s->mark[e] >= 0) continue;
        if (s->slot[e] < 0) { id[n++] = (int32_t)e; continue; }
        q.hits += count[e];
        s->place[e] = s->pages[s->slot[e]];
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
    int64_t decode_lent = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t e = id[i], to = -1;
        float least = INFINITY;
        for (int64_t j = 0; j < s->slots; j++) {                        // the place of the one that is chosen least, but not now
            int32_t o = s->owner[j];
            if (o == -2) continue;
            float h = o < 0 ? -1.0f : s->heat[o];
            if ((o < 0 || (!count[o] && s->mark[o] < 0)) && h < least) { least = h; to = j; }
        }
        if (all == PLAN_ALL && (!s->slots || (s->slots == 1 && !q.spare && (to < 0 || least > s->heat[e])))) {
            // The two tokens together need at most two places. Keep the
            // more frequent expert across a one-off miss. A layer without a place of its own uses those that are never handed out.
            if (s->slots) enqueue(s, e, -1); else enqueue_ex(s, e, -1, q.decode_lend > 0);
            continue;
        }
        if (all == PLAN_ALL && to < 0) bare_fail("no room in memory for the experts of a token", 0, 0);
        if (all == PLAN_ALL) {
            if (s->capacity > s->slots) {
                int in_spare = 0;
                float coldest = least;
                for (int64_t j = s->slots; j < s->capacity; j++) {
                    int32_t o = s->owner[j];
                    if (o == e) { in_spare = 1; break; }
                    if (o >= 0 && count[o]) continue;
                    float h = o < 0 ? -1.0f : s->heat[o];
                    if (h < coldest) coldest = h;
                }
                if (in_spare && reuse(s, (int32_t)e, to, count)) {
                    q.hits += count[e];
                    s->order[s->n_here++] = (int32_t)e;
                    continue;
                }
                // LFU admission guard: do not evict a warmer resident expert for a cold one-off miss.
                if (q.decode_lend > 0 && coldest >= 0.0f && coldest > s->heat[e] && decode_lent < q.decode_lend) {
                    decode_lent++;
                    enqueue_ex(s, e, -1, 1);
                    continue;
                }
                if (reuse(s, (int32_t)e, to, count)) {
                    q.hits += count[e];
                    s->order[s->n_here++] = (int32_t)e;
                    continue;
                }
            } else if (q.decode_lend > 0 && least >= 0.0f && least > s->heat[e] && decode_lent < q.decode_lend) {
                decode_lent++;
                enqueue_ex(s, e, -1, 1);
                continue;
            }
        } else {
            s->queued[s->n_order - s->n_here] = (int32_t)q.n;
            s->order[s->n_order++] = (int32_t)e;
        }
        enqueue(s, e, to >= 0 && (all == PLAN_ALL || least < s->heat[e]) ? to : -1);
    }
    q.few = all == PLAN_ALL;
    if (q.few) {
        s->n_order = s->n_here;
        for (int64_t k = 0; k < q.n; k++) { s->queued[k] = (int32_t)k; s->order[s->n_order++] = q.e[k]; }
        for (int i = 0; i < 3; i++) q.pending[i] = q.n;
    }
    s->step *= exp2f((float)tokens / (q.few ? DECODE_HALF_LIFE : HALF_LIFE));
    if (s->step > 1e30f) { for (int64_t e = 0; e < s->n; e++) s->heat[e] /= s->step; s->step = 1; }
    q.guess = all == PLAN_PART;
    q.plan += ns() - t0;
    if (q.n) pthread_cond_broadcast(&q.work);
    pthread_mutex_unlock(&q.lock);
}

// ---------------------------------------------------------------- weights that every token reads and that do not fit

// A model without experts reads all of its weights for every token, in the order of the file. When they do not fit, macOS brings
// them back one fault after the other, at a third of what the disk gives, and of the pages it has it drops those that the pass
// needs next. So what fits is locked in memory, and the rest is a tide: readers bring it into the pages of the file ahead of the
// pass, and the pages that the pass has left are given back at once. Nothing waits for the readers: a page that is not there yet
// comes with a fault, as before. Positions count the bytes of the tide from the first pass on and never go back.
enum { TIDE_READERS = 4, TIDE_CHUNK = 4 << 20, TIDE_LEAST = 4 };
typedef struct { const uint8_t *at; int64_t bytes, off; int fd; } tide_span;
static struct {
    pthread_mutex_t lock; pthread_cond_t work;
    tide_span *span; int64_t *from;         // [n] the matrices of the tide by their address; [n + 1] bytes of those before each
    tide_span *held; int64_t n_held;        // the matrices that stay
    int64_t n, all, window, margin;         // matrices and their bytes; the readers are at most window ahead; the pages go margin behind the pass
    int64_t used, read, gone;               // where the pass is; the readers; up to where the pages were given back
    const uint8_t *lo, *hi, *last;          // the addresses between which the tide is; the matrix of the last touch
    int off;                                // memory is critically short: nothing is locked any more
} tide = {.lock = PTHREAD_MUTEX_INITIALIZER, .work = PTHREAD_COND_INITIALIZER};

static int tide_index(int64_t bytes) {      // the matrix of this byte of the tide
    int64_t lo = 0, hi = tide.n - 1;
    while (lo < hi) { int64_t mid = (lo + hi + 1) / 2; if (tide.from[mid] <= bytes) lo = mid; else hi = mid - 1; }
    return (int)lo;
}
void a_stream_touch(const uint8_t *w) {
    if (w < tide.lo || w >= tide.hi || __atomic_load_n(&tide.last, __ATOMIC_RELAXED) == w) return;
    pthread_mutex_lock(&tide.lock);
    if (tide.last != w) {
        int64_t lo = 0, hi = tide.n - 1;
        while (lo < hi) { int64_t mid = (lo + hi + 1) / 2; if (tide.span[mid].at <= w) lo = mid; else hi = mid - 1; }
        __atomic_store_n(&tide.last, w, __ATOMIC_RELAXED);
        if (w >= tide.span[lo].at && w < tide.span[lo].at + tide.span[lo].bytes) {
            // Forward, or around to the start for the next pass. A layer is not in the file in the order of its products: a
            // matrix a little before the last one would look like nearly a whole pass, and moves nothing.
            int64_t now = tide.used % tide.all, step = tide.from[lo] >= now ? tide.from[lo] - now : tide.from[lo] + tide.all - now;
            if (step && step < tide.all / 2) { tide.used += step; pthread_cond_broadcast(&tide.work); }
        }
    }
    pthread_mutex_unlock(&tide.lock);
}
static void tide_read(const tide_span *s, int64_t from, int64_t bytes, uint8_t *buf) {     // into the pages of the file: buf is thrown away
    while (bytes > 0 && s->fd >= 0) {
        ssize_t k = pread(s->fd, buf, (size_t)(bytes < TIDE_CHUNK ? bytes : TIDE_CHUNK), s->off + from);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return;                 // the pass reads it itself
        from += k; bytes -= k;
    }
}
static void *tide_reader(void *p) {
    uint8_t *buf = bare_alloc(TIDE_CHUNK);
    (void)p;
    pthread_mutex_lock(&tide.lock);
    for (;;) {
        const tide_span *s = &tide.span[tide_index(tide.gone % tide.all)];
        if (tide.gone + s->bytes + tide.margin <= tide.used) {          // whole pages only: its neighbours share the others
            tide.gone += s->bytes;
            pthread_mutex_unlock(&tide.lock);
            uintptr_t from = (uintptr_t)UP((int64_t)(uintptr_t)s->at), to = (uintptr_t)(s->at + s->bytes) & ~(uintptr_t)(PAGE - 1);
            if (to > from) msync((void *)from, to - from, MS_INVALIDATE | MS_ASYNC);
            pthread_mutex_lock(&tide.lock);
            continue;
        }
        if (tide.read < tide.used) tide.read = tide.used;               // the pass was faster
        if (tide.read >= tide.used + tide.window) { pthread_cond_wait(&tide.work, &tide.lock); continue; }
        int64_t at = tide.read % tide.all, in;
        s = &tide.span[tide_index(at)];
        in = at - tide.from[s - tide.span];
        int64_t bytes = s->bytes - in < TIDE_CHUNK ? s->bytes - in : TIDE_CHUNK;
        tide.read += bytes;
        pthread_mutex_unlock(&tide.lock);
        tide_read(s, in, bytes, buf);
        pthread_mutex_lock(&tide.lock);
    }
    return NULL;
}
static void tide_part(void *arg, size_t i) {
    static __thread uint8_t *buf;
    const tide_span *s = arg;
    int64_t from = (int64_t)i * TIDE_CHUNK;
    if (!buf) buf = bare_alloc(TIDE_CHUNK);
    tide_read(s, from, s->bytes - from < TIDE_CHUNK ? s->bytes - from : TIDE_CHUNK, buf);
}
static void *tide_hold(void *p) {           // what stays: read like the tide, which is faster than the faults of mlock, then locked
    (void)p;
    for (int64_t i = 0; i < tide.n_held && !__atomic_load_n(&tide.off, __ATOMIC_RELAXED); i++) {
        tide_span *s = &tide.held[i];
        if (s->fd >= 0) dispatch_apply_f((size_t)((s->bytes + TIDE_CHUNK - 1) / TIDE_CHUNK), DISPATCH_APPLY_AUTO, s, tide_part);
        hold_job(&(hold_ctx){&(hold_span){s->at, s->bytes}}, 0);
    }
    return NULL;
}
static void tide_free(void *p) {            // macOS says that memory is critically short
    (void)p;
    if (__atomic_exchange_n(&tide.off, 1, __ATOMIC_ACQ_REL)) return;
    for (int64_t i = 0; i < tide.n_held; i++) {
        uintptr_t from = (uintptr_t)tide.held[i].at & ~(uintptr_t)(PAGE - 1);
        munlock((void *)from, (uintptr_t)tide.held[i].at + (uintptr_t)tide.held[i].bytes - from);
    }
}
static int by_address(const void *a, const void *b) {
    const tide_span *x = a, *y = b;
    return x->at < y->at ? -1 : x->at > y->at;
}
static int cached_fd(const uint8_t *p, int64_t *off) {     // gfile_where gives a descriptor that reads past the pages of the file
    static struct { int past, mine; } seen[64]; static int n;
    char path[1024];                        // MAXPATHLEN
    int past = gfile_where(p, off), mine;
    for (int i = 0; i < n; i++) if (seen[i].past == past) return seen[i].mine;
    mine = fcntl(past, F_GETPATH, path) ? -1 : open(path, O_RDONLY);
    if (n < 64) { seen[n].past = past; seen[n++].mine = mine; }
    return mine;
}
static int tide_open(arch *a, int64_t ram) {                // 0: the weights fit, or the tide would be a few matrices only
    int64_t kept = 0, bytes, largest = 0, n = 0, n_all = 0; const uint8_t *at;
    for (uint64_t i = 0; i < a->f->n_tensors; i++) if (kind(a, i, &at, &bytes) == KEPT) { kept += bytes; n_all++; }
    int64_t most = model_memory ? model_memory : can_have(ram, -1);
    if (kept <= most || !n_all) return 0;
    if (!model_memory) {                    // as for experts: the screen of the output and what a pass works with
        int64_t rows = (a->n_vocab + 63) & ~(int64_t)63, bits = a->m->screen_bits ? a->m->screen_bits : 2;
        int64_t own = rows * (a->n_embd * bits / 8 + 4 + SCREEN_COLS * 2) + (512LL << 20);
        int64_t pooled = can_have(ram, own);
        if (pooled < most) most = pooled;
    }
    tide_span *all = malloc((size_t)n_all * sizeof *all), *held = malloc((size_t)n_all * sizeof *held);
    if (!all || !held) bare_fail("out of memory", 0, 0);
    for (uint64_t i = 0; i < a->f->n_tensors; i++) if (kind(a, i, &at, &bytes) == KEPT) {
        all[n++] = (tide_span){at, bytes, 0, -1};
        if (bytes > largest) largest = bytes;
    }
    qsort(all, (size_t)n, sizeof *all, by_address);
    // The readers work while the pass is in what stays, so the window is what they read in that time, and it is not much: every
    // byte of it is one that does not stay. Behind the pass the threads may still be in the matrices before the last touch.
    tide.window = most / 10 < (1LL << 30) ? most / 10 : 1LL << 30;
    tide.margin = 3 * largest;
    int64_t room = most - tide.window - tide.margin - largest, got = 0;
    // The output is read by rows, wherever the screen found candidates, and small arrays share their pages: these stay first.
    // Then the matrices in the order of the file, as long as they fit.
    for (int pass = 0; pass < 2; pass++) for (int64_t i = 0; i < n; i++) {
        int first = all[i].at == a->e->output || all[i].bytes < (1 << 20);
        if (all[i].fd == -2 || first != !pass || (pass && got + all[i].bytes > room)) continue;
        got += all[i].bytes;
        held[tide.n_held++] = all[i];
        all[i].fd = -2;
    }
    n_all = 0;
    for (int64_t i = 0; i < n; i++) if (all[i].fd != -2) all[n_all++] = all[i];
    if (n_all < TIDE_LEAST) { free(all); free(held); tide.n_held = 0; return 0; }
    tide.span = all; tide.n = n_all; tide.held = held;
    tide.from = malloc((size_t)(n_all + 1) * sizeof *tide.from);
    if (!tide.from) bare_fail("out of memory", 0, 0);
    for (int64_t i = 0; i < n_all; i++) { tide.from[i] = tide.all; tide.all += all[i].bytes; all[i].fd = cached_fd(all[i].at, &all[i].off); }
    tide.from[n_all] = tide.all;
    for (int64_t i = 0; i < tide.n_held; i++) held[i].fd = cached_fd(held[i].at, &held[i].off);
    if (tide.window > tide.all / 2) tide.window = tide.all / 2;
    if (model_fetch_fd >= 0) { close(model_fetch_fd); model_fetch_fd = -1; }
    dispatch_source_t short_of = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, DISPATCH_MEMORYPRESSURE_CRITICAL, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0));
    if (short_of) { dispatch_source_set_event_handler_f(short_of, tide_free); dispatch_resume(short_of); }
    pthread_t t;
    pthread_attr_t detached;
    pthread_attr_init(&detached);
    pthread_attr_setdetachstate(&detached, PTHREAD_CREATE_DETACHED);
    pthread_create(&t, &detached, tide_hold, NULL);
    for (int i = 0; i < TIDE_READERS; i++) pthread_create(&t, &detached, tide_reader, NULL);
    pthread_attr_destroy(&detached);
    __atomic_store_n(&tide.hi, all[n_all - 1].at + all[n_all - 1].bytes, __ATOMIC_RELEASE);
    __atomic_store_n(&tide.lo, all[0].at, __ATOMIC_RELEASE);
    if (model_memory != 1)
        bare_warn("model exceeds memory budget: %.1f of %.1f GB of weights stay in RAM; every token reads the other %.1f GB from disk",
                  (double)got * 1e-9, (double)kept * 1e-9, (double)tide.all * 1e-9);
    return 1;
}
