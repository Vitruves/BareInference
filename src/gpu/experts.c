// Experts on the GPU: experts.h. The rounds of a layer follow each other on the GPU, for they share the buffers between the products.
#include "experts.h"
#include "bare.h"
#include "gguf.h"
#include <dispatch/dispatch.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>

extern id MTLCreateSystemDefaultDevice(void);
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *);
extern id objc_retain(id); extern void objc_release(id);
extern const uint8_t bare_metallib[], bare_metallib_end[];

typedef struct { uint64_t w[3]; uint32_t first, n; } piece;             // as in products.metal
typedef struct { uint64_t p[10]; uint32_t u[8]; } args;                 // struct Args of formats.h
typedef struct { size_t x, y, z; } size3;
typedef struct { const uint8_t *at; size_t bytes; uint64_t gpu; id buffer; int always; } region;
enum { MOST_PIECES = GX_PAIRS };                                        // of a round

static id device, queue, library, event, sum_kernel, in_kernel;
static id kernels[4][64];                                               // glu, glu16, down, down16 for each format
static region *regions; static int64_t n_regions;
static struct { uint64_t in, h, out; piece *list; } room;               // [GX_PAIRS + 32][cols], [..][ff], [..][cols] halves; [GX_ROUNDS][MOST_PIECES]
static int64_t room_cols, room_ff;
static const gx_layer *now;
static struct { int64_t first, pairs, full, small; } round_;         // its first pair; pieces of up to 32 pairs from the front of the list, of 16 from the back
static int64_t number;                                                  // rounds so far
static id commands[GX_ROUNDS];
static double busy, last_end;

#define SEND(type, ...) ((type (*)(id, SEL, ##__VA_ARGS__))objc_msgSend)
static SEL s(const char *name) { return sel_registerName(name); }
static SEL s_buffer, s_encoder, s_pipe, s_bytes, s_memory, s_dispatch, s_barrier, s_use, s_end, s_commit, s_signal, s_wait, s_value, s_wait_done, s_start, s_stop, s_status;

static id kernel(const char *name) {
    id text = SEND(id, const char *)((id)objc_getClass("NSString"), s("stringWithUTF8String:"), name), error = nil;
    id f = SEND(id, id)(library, s("newFunctionWithName:"), text);
    return f ? SEND(id, id, id *)(device, s("newComputePipelineStateWithFunction:error:"), f, &error) : nil;
}

int gx_open(void) {
    static int state;
    if (state) return state > 0;
    state = -1;
    void *pool = objc_autoreleasePoolPush();
    id error = nil;
    if (!(device = MTLCreateSystemDefaultDevice())) return 0;
    dispatch_data_t data = dispatch_data_create(bare_metallib, (size_t)(bare_metallib_end - bare_metallib), NULL, ^{});
    library = SEND(id, id, id *)(device, s("newLibraryWithData:error:"), (id)data, &error);
    queue = SEND(id)(device, s("newCommandQueue"));
    event = SEND(id)(device, s("newSharedEvent"));
    if (library && queue && event) { in_kernel = kernel("experts_in"); sum_kernel = kernel("experts_sum"); }
    objc_autoreleasePoolPop(pool);
    if (!in_kernel || !sum_kernel) return 0;
    s_buffer = s("commandBuffer"); s_encoder = s("computeCommandEncoderWithDispatchType:"); s_pipe = s("setComputePipelineState:");
    s_bytes = s("setBytes:length:atIndex:"); s_memory = s("setThreadgroupMemoryLength:atIndex:"); s_dispatch = s("dispatchThreadgroups:threadsPerThreadgroup:");
    s_barrier = s("memoryBarrierWithScope:"); s_use = s("useResources:count:usage:"); s_end = s("endEncoding"); s_commit = s("commit");
    s_signal = s("encodeSignalEvent:value:"); s_wait = s("encodeWaitForEvent:value:"); s_value = s("signaledValue"); s_wait_done = s("waitUntilCompleted");
    s_start = s("GPUStartTime"); s_stop = s("GPUEndTime"); s_status = s("status");
    state = 1;
    return 1;
}

int gx_can(int64_t type, int64_t down_type) {
    static const char *const names[4] = {"glu_%lld", "glu16_%lld", "down_%lld", "down16_%lld"};
    if (!gx_open()) return 0;
    void *pool = objc_autoreleasePoolPush();
    int ok = 1;
    for (int k = 0; k < 4; k++) {
        int64_t t = k < 2 ? type : down_type;
        char name[32];
        if (t < 0 || t > 63) { ok = 0; break; }
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Wformat-nonliteral"
        snprintf(name, sizeof name, names[k], t);
        #pragma clang diagnostic pop
        if (!kernels[k][t] && !(kernels[k][t] = kernel(name))) { ok = 0; break; }
    }
    objc_autoreleasePoolPop(pool);
    return ok;
}

int gx_share(const void *at, size_t bytes, int always) {
    size_t page = (size_t)getpagesize(), lead = (size_t)((uintptr_t)at & (page - 1));       // small arrays share pages
    at = (const uint8_t *)at - lead;
    bytes = (bytes + lead + page - 1) & ~(page - 1);
    id b = SEND(id, const void *, size_t, unsigned long, id)(device, s("newBufferWithBytesNoCopy:length:options:deallocator:"), at, bytes, 0x100, nil);
    if (!b) return 0;
    if (!(n_regions & 63)) regions = realloc(regions, (size_t)(n_regions + 64) * sizeof *regions);
    if (!regions) bare_fail("out of memory", 0, 0);
    regions[n_regions++] = (region){at, bytes, SEND(uint64_t)(b, s("gpuAddress")), b, always};
    return 1;
}
static const region *look(const void *p, size_t bytes) {                 // small arrays and neighbours in the file share pages: it has to hold all of it
    static int64_t last;                                                // most often the same as before
    for (int64_t i = 0; i < n_regions; i++) {
        const region *r = &regions[(last + i) % n_regions];
        if ((const uint8_t *)p >= r->at && (const uint8_t *)p + bytes <= r->at + r->bytes) { last = r - regions; return r; }
    }
    return NULL;
}
static const region *find(const void *p, size_t bytes) {
    const region *r = look(p, bytes);
    if (!r) bare_fail("memory that the GPU does not know", 0, 0);
    return r;
}
static uint64_t address(const void *p, size_t bytes) { const region *r = find(p, bytes); return r->gpu + (uint64_t)((const uint8_t *)p - r->at); }

static void *shared(size_t bytes, uint64_t *gpu) {
    void *p = bare_alloc(bytes);
    if (!gx_share(p, bytes, 1)) bare_fail("no memory for the experts on the GPU", 0, 0);
    if (gpu) *gpu = regions[n_regions - 1].gpu;
    return p;
}

void gx_size(int64_t cols, int64_t ff) {
    shared((size_t)((GX_PAIRS + 32) * cols) * 2, &room.in);
    shared((size_t)((GX_PAIRS + 32) * ff) * 2, &room.h);
    shared((size_t)((GX_PAIRS + 32) * cols) * 2, &room.out);
    room.list = shared((size_t)(GX_ROUNDS * MOST_PIECES) * sizeof(piece), NULL);
    room_cols = cols; room_ff = ff;
}
void gx_begin(const gx_layer *l) {
    if (l->cols > room_cols || l->ff > room_ff) bare_fail("experts with %lld rows: gx_size was not told", l->ff, 0);
    now = l;
    round_.first = round_.pairs = round_.full = round_.small = 0;
}
int gx_room(int64_t pairs) { return round_.pairs + pairs <= GX_PAIRS; }

void gx_add(const uint8_t *const w[3], int64_t pairs) {
    const size_t *bytes = now->bytes;
    piece *list = room.list + (number % GX_ROUNDS) * MOST_PIECES, p = {{address(w[0], bytes[0]), address(w[1], bytes[0]), address(w[2], bytes[1])}, 0, 0};
    for (int64_t at = 0; at < pairs; at += 32) {
        p.first = (uint32_t)(round_.pairs + at);
        p.n = (uint32_t)(pairs - at < 32 ? pairs - at : 32);
        if (p.n > 16) list[round_.full++] = p; else list[MOST_PIECES - ++round_.small] = p;
    }
    round_.pairs += pairs;
}

static void put(id e, id pipe, const args *a, int64_t x, int64_t y, int64_t threads) {
    size3 groups = {(size_t)x, (size_t)y, 1}, each = {(size_t)threads, 1, 1};
    if (!x || !y) return;
    SEND(void, id)(e, s_pipe, pipe);
    SEND(void, const void *, size_t, size_t)(e, s_bytes, a, sizeof *a, 0);
    SEND(void, size_t, size_t)(e, s_memory, 64 * 32 * 2, 0);
    SEND(void, size3, size3)(e, s_dispatch, groups, each);
}

static void retire(id *slot) {                                         // a round that is over
    if (!*slot) return;
    SEND(void)(*slot, s_wait_done);
    if (SEND(unsigned long)(*slot, s_status) != 4) bare_fail("the GPU reported an error; try --cpu", 0, 0);
    double from = SEND(double)(*slot, s_start), to = SEND(double)(*slot, s_stop);
    if (from < last_end) from = last_end;
    if (to > from) { busy += to - from; last_end = to; }
    objc_release(*slot);
    *slot = nil;
}

int64_t gx_go(void) {
    const gx_layer *l = now;
    if (!round_.pairs) return 0;
    void *pool = objc_autoreleasePoolPush();
    id use[64], c = SEND(id)(queue, s_buffer), e;
    size_t n = 0;
    for (int i = 0; i < 3; i++) if (l->pool[i]) use[n++] = find(l->pool[i], l->pool_bytes[i])->buffer;
    for (int64_t i = 0; i < n_regions && n < 64; i++) if (regions[i].always) use[n++] = regions[i].buffer;
    if (number) SEND(void, id, uint64_t)(c, s_wait, event, (uint64_t)number);
    e = SEND(id, unsigned long)(c, s_encoder, 1);
    SEND(void, const id *, size_t, unsigned long)(e, s_use, use, n, 3);
    const piece *list = room.list + (number % GX_ROUNDS) * MOST_PIECES, *small = list + MOST_PIECES - round_.small;
    uint64_t list_at = address(list, MOST_PIECES * sizeof *list);
    int64_t wide = round_.full, few = round_.small;
    size_t row = (size_t)l->cols * 4, all = (size_t)l->tokens;
    args a = {{address(l->token + round_.first, (size_t)round_.pairs * 4), address(l->x, all * row), room.in}, {(uint32_t)l->cols}};
    put(e, in_kernel, &a, round_.pairs, 1, 32);
    SEND(void, unsigned long)(e, s_barrier, 1);
    a = (args){{list_at, room.in, room.h}, {(uint32_t)l->cols / 32, (uint32_t)l->cols, (uint32_t)l->ff}};
    put(e, kernels[0][l->type], &a, l->ff / 64, wide, 64);
    a.p[0] = list_at + (uint64_t)((const char *)small - (const char *)list);
    put(e, kernels[1][l->type], &a, l->ff / 64, few, 64);
    SEND(void, unsigned long)(e, s_barrier, 1);
    a = (args){{list_at, room.h, room.out}, {(uint32_t)l->ff / 32, (uint32_t)l->ff, (uint32_t)l->cols}};
    put(e, kernels[2][l->down_type], &a, l->cols / 64, wide, 64);
    a.p[0] = list_at + (uint64_t)((const char *)small - (const char *)list);
    put(e, kernels[3][l->down_type], &a, l->cols / 64, few, 64);
    SEND(void, unsigned long)(e, s_barrier, 1);
    a = (args){{address(l->pair, all * (size_t)l->used * 4), address(l->weight, all * (size_t)l->ws * 4), address(l->y, all * row), room.out},
               {(uint32_t)l->cols, (uint32_t)l->used, (uint32_t)l->ws, (uint32_t)round_.first, (uint32_t)round_.pairs, round_.first == 0 && !l->add}};
    put(e, sum_kernel, &a, l->tokens, 1, 32);
    SEND(void)(e, s_end);
    SEND(void, id, uint64_t)(c, s_signal, event, (uint64_t)++number);
    id *slot = &commands[number % GX_ROUNDS];                           // the caller keeps fewer than GX_ROUNDS on their way
    retire(slot);
    *slot = objc_retain(c);
    SEND(void)(c, s_commit);
    objc_autoreleasePoolPop(pool);
    round_.first += round_.pairs;
    round_.pairs = round_.full = round_.small = 0;
    return number;
}
int64_t gx_done(void) { return (int64_t)SEND(uint64_t)(event, s_value); }
void gx_wait(void) { for (int64_t r = number - GX_ROUNDS + 1; r <= number; r++) if (r > 0) retire(&commands[r % GX_ROUNDS]); }
int gx_known(const void *p, size_t bytes) { return look(p, bytes) != NULL; }
double gx_busy(void) { return busy; }
