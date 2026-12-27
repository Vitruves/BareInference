// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Experts on the GPU: experts.h. The rounds of a layer follow each other on the GPU, for they share the buffers between the products.
#include "experts.h"
#include "bare.h"
#include "gguf.h"
#include "../format/iq2.h"
#include "../format/iq3.h"
#include <dispatch/dispatch.h>
#include <limits.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

extern id MTLCreateSystemDefaultDevice(void);
extern int model_cpu;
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
static region *regions; static int64_t n_regions, n_always;
static struct { uint64_t in, h, out; piece *list; } room;               // [GX_PAIRS + 32][cols], [..][ff], [..][cols] halves; [GX_ROUNDS][MOST_PIECES]
static int64_t room_cols, room_ff;
static const gx_layer *now;
static struct { int64_t first, pairs, full, small; } round_;         // its first pair; pieces of up to 32 pairs from the front of the list, of 16 from the back
static int64_t number;                                                  // rounds so far
static id commands[GX_ROUNDS];
static double busy, last_end;
static id decode_kernel[64], decode_command, prev_decode_command, decode_event;
static uint64_t decode_seq;
static uint8_t *decode_space;
enum { DECODE_GRID_BYTES = 16384 };

#define SEND(type, ...) ((type (*)(id, SEL, ##__VA_ARGS__))objc_msgSend)
static SEL s(const char *name) { return sel_registerName(name); }
static SEL s_buffer, s_encoder, s_pipe, s_bytes, s_memory, s_dispatch, s_barrier, s_use, s_end, s_commit, s_signal, s_wait, s_value, s_wait_done, s_start, s_stop, s_status;

// Only accept a matching compiled pipeline. Missing archives, older archives
// with just BP4 and other GPU families all use the regular Metal compiler.
static id archives;
static void open_archive(id dev) {
    char buf[PATH_MAX];
    const char *path = gpu_archive_path(buf, sizeof buf);
    if (!path) return;
    id text = SEND(id, const char *)((id)objc_getClass("NSString"), s("stringWithUTF8String:"), path);
    if (!text) return;
    id url = SEND(id, id)((id)objc_getClass("NSURL"), s("fileURLWithPath:"), text);
    id d = SEND(id)((id)objc_getClass("MTLBinaryArchiveDescriptor"), s("new"));
    SEND(void, id)(d, s("setUrl:"), url);
    id archive = SEND(id, id, id *)(dev, s("newBinaryArchiveWithDescriptor:error:"), d, NULL);
    if (archive) archives = objc_retain(SEND(id, id)((id)objc_getClass("NSArray"), s("arrayWithObject:"), archive));
    objc_release(archive);
    objc_release(d);
}
// Also used by the dense backend, whose pipelines are prepared in parallel.
id metal_pipeline(id dev, id f) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{ open_archive(dev); });
    id error = nil;
    id pipe = nil;
    if (archives) {
        enum { FailOnBinaryArchiveMiss = 4 }; // MTLPipelineOptionFailOnBinaryArchiveMiss
        id d = SEND(id)((id)objc_getClass("MTLComputePipelineDescriptor"), s("new"));
        SEND(void, id)(d, s("setComputeFunction:"), f);
        SEND(void, id)(d, s("setBinaryArchives:"), archives);
        pipe = SEND(id, id, unsigned long, id *, id *)(dev, s("newComputePipelineStateWithDescriptor:options:reflection:error:"), d, FailOnBinaryArchiveMiss, NULL, &error);
        objc_release(d);
    }
    if (!pipe) pipe = SEND(id, id, id *)(dev, s("newComputePipelineStateWithFunction:error:"), f, &error);
    return pipe;
}
static id kernel(const char *name) {
    id text = SEND(id, const char *)((id)objc_getClass("NSString"), s("stringWithUTF8String:"), name);
    id f = SEND(id, id)(library, s("newFunctionWithName:"), text);
    if (!f) return nil;
    id pipe = metal_pipeline(device, f);
    objc_release(f);
    return pipe;
}

int gx_open(void) {
    if (model_cpu) return 0;
    static int state;
    if (state) return state > 0;
    state = -1;
    void *pool = objc_autoreleasePoolPush();
    id error = nil;
    if (!(device = MTLCreateSystemDefaultDevice())) { objc_autoreleasePoolPop(pool); return 0; }
    dispatch_data_t data = dispatch_data_create(bare_metallib, (size_t)(bare_metallib_end - bare_metallib), NULL, ^{});
    library = SEND(id, id, id *)(device, s("newLibraryWithData:error:"), (id)data, &error);
    queue = SEND(id)(device, s("newCommandQueue"));
    event = SEND(id)(device, s("newSharedEvent"));
    decode_event = SEND(id)(device, s("newSharedEvent"));
    if (library && queue && event && decode_event) {
        in_kernel = kernel("experts_in"); sum_kernel = kernel("experts_sum");
    }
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
    n_always += always != 0;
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

void gx_decode_size(int64_t cols, int64_t ff) {
    room_cols = cols; room_ff = ff;
}
void gx_size(int64_t cols, int64_t ff) {
    shared((size_t)((GX_PAIRS + 32) * cols) * 2, &room.in);
    shared((size_t)((GX_PAIRS + 32) * ff) * 2, &room.h);
    shared((size_t)((GX_PAIRS + 32) * cols) * 2, &room.out);
    room.list = shared((size_t)(GX_ROUNDS * MOST_PIECES) * sizeof(piece), NULL);
    gx_decode_size(cols, ff);
}
void gx_begin(const gx_layer *l) {
    if (l->cols > room_cols || l->ff > room_ff) bare_fail("experts with %lld rows: gx_size was not told", l->ff, 0);
    now = l;
    round_.first = round_.pairs = round_.full = round_.small = 0;
}
int gx_room(int64_t pairs) { return round_.pairs + pairs <= GX_PAIRS; }

static void retire(id *slot);
void gx_add(const uint8_t *const w[3], int64_t pairs) {
    // The shared expert can follow a full queue. Protect the piece list
    // before writing it, even when the previous command has not yet started.
    if (!round_.pairs) retire(&commands[(number + 1) % GX_ROUNDS]);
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
    SEND(void, size_t, size_t)(e, s_memory, 64 * 32 * 2 * 2, 0);
    SEND(void, size3, size3)(e, s_dispatch, groups, each);
}

static void retire(id *slot) {                                         // a round that is over
    if (!*slot) return;
    if (SEND(unsigned long)(*slot, s_status) != 4) {
        SEND(void)(*slot, s_wait_done);
        if (SEND(unsigned long)(*slot, s_status) != 4) bare_fail("the GPU reported an error; try --cpu", 0, 0);
    }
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
    id ro[3], rw[n_always + 3], c = SEND(id)(queue, s_buffer), e;
    size_t n_ro = 0, n_rw = 0;
    for (int i = 0; i < 3; i++) if (l->pool[i]) ro[n_ro++] = find(l->pool[i], l->pool_bytes[i])->buffer;
    for (int64_t i = 0; i < n_regions; i++) if (regions[i].always) rw[n_rw++] = regions[i].buffer;
    if (number) SEND(void, id, uint64_t)(c, s_wait, event, (uint64_t)number);
    e = SEND(id, unsigned long)(c, s_encoder, 1);
    if (n_rw) SEND(void, const id *, size_t, unsigned long)(e, s_use, rw, n_rw, 3);
    if (n_ro) SEND(void, const id *, size_t, unsigned long)(e, s_use, ro, n_ro, 1);
    const piece *list = room.list + (number % GX_ROUNDS) * MOST_PIECES, *small = list + MOST_PIECES - round_.small;
    uint64_t list_at = address(list, MOST_PIECES * sizeof *list);
    int64_t wide = round_.full, few = round_.small;
    size_t row = (size_t)l->cols * 4, all = (size_t)l->tokens;
    args a = {{address(l->token + round_.first, (size_t)round_.pairs * 4), address(l->x, all * row), room.in}, {(uint32_t)l->cols}};
    put(e, in_kernel, &a, round_.pairs, 1, 32);
    SEND(void, unsigned long)(e, s_barrier, 1);
    uint64_t pw_at = l->pair_weight ? address(l->pair_weight, (size_t)(l->tokens * l->used) * 4) : 0;
    a = (args){{list_at, room.in, room.h, pw_at}, {(uint32_t)l->cols / 32, (uint32_t)l->cols, (uint32_t)l->ff}};
    put(e, kernels[0][l->type], &a, l->ff / 64, wide, 64);
    a.p[0] = list_at + (uint64_t)((const char *)small - (const char *)list);
    put(e, kernels[1][l->type], &a, l->ff / 64, few, 64);
    SEND(void, unsigned long)(e, s_barrier, 1);
    // If the whole layer fits, keep the downs of earlier rounds in room.out.
    // Sum just once in router order, independent of disk completion times.
    int64_t total = l->tokens * l->used, end = round_.first + round_.pairs;
    int together = total <= GX_PAIRS;
    uint64_t out = room.out + (together ? round_.first * l->cols * sizeof(__fp16) : 0);
    a = (args){{list_at, room.h, out}, {(uint32_t)l->ff / 32, (uint32_t)l->ff, (uint32_t)l->cols}};
    put(e, kernels[2][l->down_type], &a, l->cols / 64, wide, 64);
    a.p[0] = list_at + (uint64_t)((const char *)small - (const char *)list);
    put(e, kernels[3][l->down_type], &a, l->cols / 64, few, 64);
    if (!together || end == total) {
        uint32_t first = together ? 0 : (uint32_t)round_.first;
        SEND(void, unsigned long)(e, s_barrier, 1);
        a = (args){{address(l->pair, all * (size_t)l->used * 4),
                    l->pair_weight ? 0 : address(l->weight, all * (size_t)l->ws * 4),
                    address(l->y, all * row), room.out},
                   {(uint32_t)l->cols, (uint32_t)l->used, (uint32_t)l->ws, first, (uint32_t)end - first, first == 0 && !l->add}};
        put(e, sum_kernel, &a, l->tokens, 1, 32);
    }
    SEND(void)(e, s_end);
    SEND(void, id, uint64_t)(c, s_signal, event, (uint64_t)++number);
    commands[number % GX_ROUNDS] = objc_retain(c);
    SEND(void)(c, s_commit);
    objc_autoreleasePoolPop(pool);
    round_.first += round_.pairs;
    round_.pairs = round_.full = round_.small = 0;
    return number;
}
int64_t gx_done(void) { return (int64_t)SEND(uint64_t)(event, s_value); }
void gx_wait(void) { for (int64_t r = number - GX_ROUNDS + 1; r <= number; r++) if (r > 0) retire(&commands[r % GX_ROUNDS]); }
int gx_known(const void *p, size_t bytes) { return look(p, bytes) != NULL; }
double gx_busy(void) { if (prev_decode_command) retire(&prev_decode_command); return busy; }
int64_t gx_working_set_max(void) {
    if (model_cpu || !gx_open()) return 0;
    return (int64_t)SEND(uint64_t)(device, s("recommendedMaxWorkingSetSize"));
}

static void init_decode_grid(uint32_t *dst) {
    static const uint16_t iq2_packed[1024] = {IQ2_S_GRID};
    static const uint32_t iq3_all[768] = {IQ3_XXS_GRID, IQ3_S_GRID};
    memcpy(dst, iq2_packed, sizeof iq2_packed);         // words 0..511   (2 KB)
    memcpy(dst + 512, iq3_all, sizeof iq3_all);         // words 512..1279 (3 KB)
}

// No prompt command is pending when decoding starts. The staging buffer
// can now contain more resident experts alongside the layer's own pool.
int gx_decode_open(int64_t type) {
    switch (type) {
    case TYPE_Q4_0: case TYPE_Q4_1: case TYPE_Q4_K: case TYPE_Q5_K: case TYPE_Q6_K:
    case TYPE_IQ2_S: case TYPE_IQ3_S: case TYPE_IQ3_XXS: case TYPE_MXFP4: break;
    default: return 0;
    }
    if (decode_kernel[type]) return 1;
    if (!room_cols || !room_ff || !gx_open()) return 0;
    char name[32];
    snprintf(name, sizeof name, "experts_decode_%lld", type);
    void *pool = objc_autoreleasePoolPush();
    if (!decode_space) {
        // Keep this workspace out of the resource list of prompt commands.
        int64_t width = room_cols > room_ff ? room_cols : room_ff;
        size_t bytes = DECODE_GRID_BYTES + (size_t)(GX_DECODE * width * (9 + 2 * (32 + 64 + 9)) / 8);
        uint8_t *space = bare_alloc(bytes);
        init_decode_grid((uint32_t *)space);
        if (!gx_share(space, bytes, 0)) { objc_autoreleasePoolPop(pool); return 0; }
        decode_space = space;
    }
    decode_kernel[type] = kernel(name);
    objc_autoreleasePoolPop(pool);
    return decode_kernel[type] != nil;
}

static id pack_kernel[GX_UNITS];
int gx_pack_open(int unit) {
    static const char *const names[GX_UNITS] = {"experts_pack", "experts_pack_oai"};
    if (unit < 0 || unit >= GX_UNITS || !gx_open()) return 0;
    if (!pack_kernel[unit]) {
        void *local = objc_autoreleasePoolPush();
        pack_kernel[unit] = kernel(names[unit]);
        objc_autoreleasePoolPop(local);
    }
    return pack_kernel[unit] != nil;
}
typedef struct {
    uint64_t gate, up, x0, x1, s0, s1;
    uint32_t slot0, slot1;
} decode_pair;
typedef struct {
    uint64_t out, grid, pairs;
    uint32_t blocks, rows, out_stride, dual, tail;
} decode_args;
typedef struct { uint64_t input, output; uint32_t ff, wide; float weight[GX_DECODE]; uint32_t biased; uint64_t bias[GX_DECODE][2]; } pack_args;

int gx_decode_has(int64_t type) {
    return type >= 0 && type < 64 && decode_kernel[type] != nil;
}
int gx_decode_any(int64_t type) { return type == TYPE_MXFP4; }
static void uses(id *use, size_t *count, id buffer) {
    size_t h = 1;
    while (h < *count && use[h] != buffer) h++;
    if (h == *count) use[(*count)++] = buffer;
}

static void encode_threads(id e, id pipe, const void *args, size_t bytes, size_t groups_x, size_t count, size_t threads) {
    SEND(void, id)(e, s_pipe, pipe);
    SEND(void, const void *, size_t, size_t)(e, s_bytes, args, bytes, 0);
    size3 groups = {groups_x, count, 1}, each = {threads, 1, 1};
    SEND(void, size3, size3)(e, s_dispatch, groups, each);
}

// Encode all gates and ups, the SiLU/quantization and all downs in one
// command. Coalesce twin pairs that selected the same expert across two tokens
// so Metal unpacks shared/overlapping expert weights only once.
float *gx_project(int64_t cols, int64_t tokens, const gx_codes *x, const gx_experts *batch, int n) {
    if (decode_command || !decode_space || !x || !batch || n < 1 || n > 2 ||
        tokens < 1 || tokens > GX_DECODE || cols < 256 || (cols & 31) || cols > room_cols) return NULL;
    if (prev_decode_command) retire(&prev_decode_command);
    int64_t pairs = 0;
    for (int j = 0; j < n; j++) {
        const gx_experts *b = batch + j;
        if (b->type < 0 || b->type >= 64 || b->down < 0 || b->down >= 64 || b->unit < 0 || b->unit >= GX_UNITS ||
            !decode_kernel[b->type] || !decode_kernel[b->down] || !pack_kernel[b->unit] || b->ff < 256 || (b->ff & 31) ||
            ((cols & 255) && !gx_decode_any(b->type)) || ((b->ff & 255) && !gx_decode_any(b->down)) ||
            b->ff > room_ff || b->count < 1 || b->count > GX_DECODE) return NULL;
        pairs += b->count;
    }
    size_t stride = (size_t)cols * 9 / 8, offset = tokens * stride;
    uint8_t *work = decode_space + DECODE_GRID_BYTES;
    const region *scratch = find(decode_space, DECODE_GRID_BYTES + offset + pairs * (cols * 4 + room_ff * (8 * 8 + 9) / 8));
    uint64_t grid_gpu = scratch->gpu + (uint64_t)(decode_space - scratch->at);
    uint64_t pairs_gpu_base = grid_gpu + 8192;
    decode_pair *gu_pairs = (decode_pair *)(decode_space + 8192);
    decode_pair *dn_pairs = gu_pairs + 2 * GX_DECODE;
    uint64_t base = grid_gpu + DECODE_GRID_BYTES;
    uint64_t result = base + offset, next = result + pairs * cols * 4;
    id use[1 + 10 * GX_DECODE] = {scratch->buffer};
    size_t count = 1;
    decode_args gu[2] = {0}, down[2] = {0};
    pack_args pack[2] = {0};
    size_t uniq[2] = {0, 0};
    for (int j = 0; j < n; j++) {
        const gx_experts *b = batch + j;
        int64_t ff = b->ff;
        uint64_t gu_p_gpu = pairs_gpu_base + (uint64_t)(j * GX_DECODE * sizeof(decode_pair));
        uint64_t dn_p_gpu = pairs_gpu_base + (uint64_t)((2 + j) * GX_DECODE * sizeof(decode_pair));
        decode_pair *gup = gu_pairs + j * GX_DECODE;
        decode_pair *dnp = dn_pairs + j * GX_DECODE;
        gu[j] = (decode_args){next, grid_gpu, gu_p_gpu, (uint32_t)(cols / 256), (uint32_t)ff, (uint32_t)ff, 1, (uint32_t)(cols / 32 & 7)};
        pack[j].input = next;
        next += b->count * ff * 8;
        pack[j].output = next;
        pack[j].ff = (uint32_t)ff;
        pack[j].wide = (uint32_t)b->wide;
        down[j] = (decode_args){result, grid_gpu, dn_p_gpu, (uint32_t)(ff / 256), (uint32_t)cols, (uint32_t)cols, 0, (uint32_t)(ff / 32 & 7)};
        pack[j].biased = b->pair[0].bias[0] != NULL;
        result += b->count * cols * 4;
        size_t in_bytes = (size_t)ff * bare_type_row_bytes(b->type, cols);
        size_t out_bytes = (size_t)cols * bare_type_row_bytes(b->down, ff);
        uint64_t addr_all[GX_DECODE][3], mid_x[GX_DECODE];
        for (int i = 0; i < b->count; i++) {
            int t = b->pair[i].token;
            if (t < 0 || t >= tokens) return NULL;
            for (int k = 0; k < 3; k++) {
                const uint8_t *w = b->pair[i].w[k];
                const region *r = look(w, k == 2 ? out_bytes : in_bytes);
                if (!r) return NULL;
                addr_all[i][k] = r->gpu + (uint64_t)(w - r->at);
                uses(use, &count, r->buffer);
            }
            for (int k = 0; k < 2; k++) {
                const float *bias = b->pair[i].bias[k];
                if (!bias != !pack[j].biased) return NULL;
                if (!bias) continue;
                const region *r = look(bias, (size_t)ff * 4);
                if (!r) return NULL;
                pack[j].bias[i][k] = r->gpu + (uint64_t)((const uint8_t *)bias - r->at);
                uses(use, &count, r->buffer);
            }
            pack[j].weight[i] = b->pair[i].weight;
            mid_x[i] = next;
            next += ff * 9 / 8;
        }
        uint32_t seen = 0;
        size_t u = 0;
        for (int i = 0; i < b->count; i++) {
            if (seen & (1u << i)) continue;
            seen |= (1u << i);
            int mate = -1;
            for (int m = i + 1; m < b->count; m++) {
                if (!(seen & (1u << m)) &&
                    addr_all[m][0] == addr_all[i][0] &&
                    addr_all[m][1] == addr_all[i][1] &&
                    addr_all[m][2] == addr_all[i][2]) {
                    mate = m;
                    seen |= (1u << m);
                    break;
                }
            }
            int t0 = b->pair[i].token, t1 = mate >= 0 ? b->pair[mate].token : t0;
            gup[u].gate  = addr_all[i][0];
            gup[u].up    = addr_all[i][1];
            gup[u].x0    = base + (uint64_t)t0 * stride;
            gup[u].s0    = base + (uint64_t)t0 * stride + (uint64_t)cols;
            gup[u].x1    = base + (uint64_t)t1 * stride;
            gup[u].s1    = base + (uint64_t)t1 * stride + (uint64_t)cols;
            gup[u].slot0 = (uint32_t)i;
            gup[u].slot1 = mate >= 0 ? (uint32_t)mate : 0xffffffffu;

            dnp[u].gate  = addr_all[i][2];
            dnp[u].up    = 0;
            dnp[u].x0    = mid_x[i];
            dnp[u].s0    = mid_x[i] + (uint64_t)ff;
            dnp[u].x1    = mate >= 0 ? mid_x[mate] : mid_x[i];
            dnp[u].s1    = (mate >= 0 ? mid_x[mate] : mid_x[i]) + (uint64_t)ff;
            dnp[u].slot0 = (uint32_t)i;
            dnp[u].slot1 = mate >= 0 ? (uint32_t)mate : 0xffffffffu;
            u++;
        }
        uniq[j] = u;
    }
    for (int t = 0; t < tokens; t++) {
        memcpy(work + t * stride, x[t].hi, (size_t)cols);
        memcpy(work + t * stride + cols, x[t].scales, (size_t)cols / 8);
    }
    void *local = objc_autoreleasePoolPush();
    id c = SEND(id)(queue, s_buffer), e = SEND(id, unsigned long)(c, s_encoder, 1);
    if (!e) { objc_autoreleasePoolPop(local); return NULL; }
    SEND(void, const id *, size_t, unsigned long)(e, s_use, use, 1, 3);
    if (count > 1) SEND(void, const id *, size_t, unsigned long)(e, s_use, use + 1, count - 1, 1);
    for (int j = 0; j < n; j++)
        encode_threads(e, decode_kernel[batch[j].type], gu + j, sizeof *gu, ((size_t)batch[j].ff + 7) / 8, 2 * uniq[j], 128);
    SEND(void, unsigned long)(e, s_barrier, 1);
    for (int j = 0; j < n; j++)
        encode_threads(e, pack_kernel[batch[j].unit], pack + j, sizeof *pack, ((size_t)batch[j].ff + 127) / 128, (size_t)batch[j].count, 128);
    SEND(void, unsigned long)(e, s_barrier, 1);
    for (int j = 0; j < n; j++)
        encode_threads(e, decode_kernel[batch[j].down], down + j, sizeof *down, ((size_t)cols + 7) / 8, uniq[j], 128);
    SEND(void)(e, s_end);
    SEND(void, id, uint64_t)(c, s_signal, decode_event, ++decode_seq);
    decode_command = objc_retain(c);
    SEND(void)(c, s_commit);
    objc_autoreleasePoolPop(local);
    return (float *)(work + offset);
}

// use[0] is the writable target buffer; use[1..n-1] are read-only weight/input buffers.
static int submit_decode_ex(id pipe, const void *args, size_t bytes, const id *use, size_t n, size3 groups, size_t threads) {
    if (prev_decode_command) retire(&prev_decode_command);
    void *local = objc_autoreleasePoolPush();
    id c = SEND(id)(queue, s_buffer), e = SEND(id, unsigned long)(c, s_encoder, 0);
    if (!e) { objc_autoreleasePoolPop(local); return 0; }
    SEND(void, const id *, size_t, unsigned long)(e, s_use, use, 1, 3);
    if (n > 1) SEND(void, const id *, size_t, unsigned long)(e, s_use, use + 1, n - 1, 1);
    SEND(void, id)(e, s_pipe, pipe);
    SEND(void, const void *, size_t, size_t)(e, s_bytes, args, bytes, 0);
    size3 each = {threads, 1, 1};
    SEND(void, size3, size3)(e, s_dispatch, groups, each);
    SEND(void)(e, s_end);
    SEND(void, id, uint64_t)(c, s_signal, decode_event, ++decode_seq);
    decode_command = objc_retain(c);
    SEND(void)(c, s_commit);
    objc_autoreleasePoolPop(local);
    return 1;
}
static int submit_decode(id pipe, const void *args, size_t bytes, const id *use, size_t n, size3 groups) {
    return submit_decode_ex(pipe, args, bytes, use, n, groups, 128);
}

static int contains_pair(gx_span span, const gx_gate *p, size_t size) {
    return span.bytes >= size && (uintptr_t)p->gate - (uintptr_t)span.at <= span.bytes - size
                              && (uintptr_t)p->up - (uintptr_t)span.at <= span.bytes - size;
}
float *gx_decode(int64_t type, gx_span pool, gx_span staging, int64_t cols, int64_t ff, int64_t count,
                 const gx_gate *gates, int64_t tokens, const gx_codes *x) {
    if (type < 0 || type >= 64 || !decode_kernel[type] || !decode_space || decode_command || count < 1 || count > GX_DECODE
        || tokens < 1 || tokens > 2 || cols < 256 || cols > room_cols || (cols & 255) || ff < 4 || ff > room_ff || (ff & 3)) return NULL;
    const region *weights = look(pool.at, pool.bytes), *extra = NULL;
    if (!weights) return NULL;
    size_t stride = (size_t)cols * 9 / 8, size = (size_t)ff * bare_type_row_bytes(type, cols);
    uint8_t *work = decode_space + DECODE_GRID_BYTES;
    const region *scratch = find(decode_space, DECODE_GRID_BYTES + tokens * stride + count * 2 * ff * 4);
    uint64_t grid_gpu = scratch->gpu + (uint64_t)(decode_space - scratch->at);
    uint64_t pairs_gpu = grid_gpu + 8192;
    decode_pair *dp = (decode_pair *)(decode_space + 8192);
    uint64_t base = grid_gpu + DECODE_GRID_BYTES;
    decode_args a = {
        .out = base + tokens * stride, .grid = grid_gpu, .pairs = pairs_gpu,
        .blocks = (uint32_t)(cols / 256), .rows = (uint32_t)ff, .out_stride = (uint32_t)ff, .dual = 1};
    for (int i = 0; i < count; i++) {
        const gx_gate *p = gates + i;
        if (p->token < 0 || p->token >= tokens) return NULL;
        const region *r = weights;
        if (!contains_pair(pool, p, size)) {
            if (!contains_pair(staging, p, size)) return NULL;
            if (!extra && !(extra = look(staging.at, staging.bytes))) return NULL;
            r = extra;
        }
        dp[i].gate  = r->gpu + (uint64_t)(p->gate - r->at);
        dp[i].up    = r->gpu + (uint64_t)(p->up - r->at);
        dp[i].x0    = base + p->token * stride;
        dp[i].s0    = dp[i].x0 + cols;
        dp[i].x1    = dp[i].x0;
        dp[i].s1    = dp[i].s0;
        dp[i].slot0 = (uint32_t)i;
        dp[i].slot1 = 0xffffffffu;
    }
    for (int t = 0; t < tokens; t++) {
        memcpy(work + t * stride, x[t].hi, (size_t)cols);
        memcpy(work + t * stride + cols, x[t].scales, (size_t)cols / 8);
    }
    id use[] = {scratch->buffer, weights->buffer, extra ? extra->buffer : nil};
    size3 groups = {((size_t)ff + 7) / 8, (size_t)count * 2, 1};
    if (!submit_decode_ex(decode_kernel[type], &a, sizeof a, use, extra ? 3 : 2, groups, 128)) return NULL;
    return (float *)(work + tokens * stride);
}

// Queued dense/kept trunk matmuls on Metal for --gpu (batches Q/K/V etc. into 1 command buffer
// and keeps the AGX GPU clock at full P-state without 0.5 ms CPU idle gaps).
enum { GX_MAT_MAX = 8 };
static pthread_mutex_t mat_lock = PTHREAD_MUTEX_INITIALIZER;
static struct {
    int64_t type, cols, rows, stride, tokens;
    uint64_t w_gpu, out_gpu;
    id w_buf, out_buf;
} mat_q[GX_MAT_MAX];
static int mat_q_n;
static int64_t mat_q_cols, mat_q_tokens;

static const region *ensure_region(const void *p, size_t bytes) {
    const region *r = look(p, bytes);
    if (r) return r;
    void *local = objc_autoreleasePoolPush();
    int ok = gx_share(p, bytes, 0);
    objc_autoreleasePoolPop(local);
    return ok ? look(p, bytes) : NULL;
}

int gx_matmul_add(int64_t type, const uint8_t *w, int64_t cols, int64_t rows,
                  float *dst, int64_t stride, int64_t tokens, const gx_codes *x) {
    if (type < 0 || type >= 64 || !decode_kernel[type] || !decode_space || !w || !dst || !x ||
        tokens < 1 || tokens > 2 || cols < 256 || (cols & 255) || cols > room_cols || rows < 2) return 0;
    size_t w_bytes = (size_t)rows * (size_t)bare_type_row_bytes(type, cols);
    int64_t eff_stride = tokens > 1 ? stride : rows;
    size_t out_bytes = (size_t)((tokens - 1) * eff_stride + rows) * sizeof(float);

    pthread_mutex_lock(&mat_lock);
    if (mat_q_n >= GX_MAT_MAX || (mat_q_n > 0 && (cols != mat_q_cols || tokens != mat_q_tokens))) {
        pthread_mutex_unlock(&mat_lock);
        return 0;
    }
    const region *wr = ensure_region(w, w_bytes);
    const region *or_ = wr ? ensure_region(dst, out_bytes) : NULL;
    if (!wr || !or_) {
        pthread_mutex_unlock(&mat_lock);
        return 0;
    }
    if (mat_q_n == 0) {
        size_t x_stride = (size_t)cols * 9 / 8;
        uint8_t *work = decode_space + DECODE_GRID_BYTES;
        for (int64_t t = 0; t < tokens; t++) {
            memcpy(work + (size_t)t * x_stride, x[t].hi, (size_t)cols);
            memcpy(work + (size_t)t * x_stride + (size_t)cols, x[t].scales, (size_t)cols / 8);
        }
        mat_q_cols = cols;
        mat_q_tokens = tokens;
    }
    int idx = mat_q_n++;
    mat_q[idx].type = type;
    mat_q[idx].cols = cols;
    mat_q[idx].rows = rows;
    mat_q[idx].stride = eff_stride;
    mat_q[idx].tokens = tokens;
    mat_q[idx].w_gpu = wr->gpu + (uint64_t)(w - wr->at);
    mat_q[idx].out_gpu = or_->gpu + (uint64_t)((const uint8_t *)dst - or_->at);
    mat_q[idx].w_buf = wr->buffer;
    mat_q[idx].out_buf = or_->buffer;
    pthread_mutex_unlock(&mat_lock);
    return 1;
}

void gx_matmul_flush(void) {
    pthread_mutex_lock(&mat_lock);
    int n = mat_q_n;
    mat_q_n = 0;
    pthread_mutex_unlock(&mat_lock);
    if (n <= 0) return;
    if (decode_command) gx_decode_wait();
    if (prev_decode_command) retire(&prev_decode_command);

    size_t x_stride = (size_t)mat_q_cols * 9 / 8;
    const region *scratch = find(decode_space, DECODE_GRID_BYTES + (size_t)mat_q_tokens * x_stride);
    uint64_t grid_gpu = scratch->gpu + (uint64_t)(decode_space - scratch->at);
    uint64_t pairs_base = grid_gpu + 12288;
    decode_pair *mp = (decode_pair *)(decode_space + 12288);
    uint64_t base = grid_gpu + DECODE_GRID_BYTES;

    id rw[1 + GX_MAT_MAX] = {scratch->buffer};
    size_t n_rw = 1;
    id ro[GX_MAT_MAX];
    size_t n_ro = 0;

    decode_args args[GX_MAT_MAX];
    for (int i = 0; i < n; i++) {
        mp[i].gate  = mat_q[i].w_gpu;
        mp[i].up    = 0;
        mp[i].x0    = base;
        mp[i].s0    = base + (uint64_t)mat_q_cols;
        mp[i].x1    = mat_q_tokens > 1 ? base + x_stride : base;
        mp[i].s1    = mp[i].x1 + (uint64_t)mat_q_cols;
        mp[i].slot0 = 0;
        mp[i].slot1 = mat_q_tokens > 1 ? 1u : 0xffffffffu;

        args[i] = (decode_args){
            .out = mat_q[i].out_gpu,
            .grid = grid_gpu,
            .pairs = pairs_base + (uint64_t)i * sizeof(decode_pair),
            .blocks = (uint32_t)(mat_q[i].cols / 256),
            .rows = (uint32_t)mat_q[i].rows,
            .out_stride = (uint32_t)mat_q[i].stride,
            .dual = 0
        };
        size_t h = 0;
        while (h < n_rw && rw[h] != mat_q[i].out_buf) h++;
        if (h == n_rw) rw[n_rw++] = mat_q[i].out_buf;
        h = 0;
        while (h < n_ro && ro[h] != mat_q[i].w_buf) h++;
        if (h == n_ro) ro[n_ro++] = mat_q[i].w_buf;
    }

    void *local = objc_autoreleasePoolPush();
    id c = SEND(id)(queue, s_buffer), e = SEND(id, unsigned long)(c, s_encoder, 1);
    if (e) {
        SEND(void, const id *, size_t, unsigned long)(e, s_use, rw, n_rw, 3);
        if (n_ro > 0) SEND(void, const id *, size_t, unsigned long)(e, s_use, ro, n_ro, 1);
        for (int i = 0; i < n; i++)
            encode_threads(e, decode_kernel[mat_q[i].type], &args[i], sizeof args[i], ((size_t)mat_q[i].rows + 7) / 8, 1, 128);
        SEND(void)(e, s_end);
        SEND(void, id, uint64_t)(c, s_signal, decode_event, ++decode_seq);
        decode_command = objc_retain(c);
        SEND(void)(c, s_commit);
    }
    objc_autoreleasePoolPop(local);
    gx_decode_wait();
}
void gx_decode_wait(void) {
    if (!decode_command) return;
    if (SEND(uint64_t)(decode_event, s_value) < decode_seq) {
        uint64_t limit = __builtin_arm_rsr64("cntvct_el0") + __builtin_arm_rsr64("cntfrq_el0") / 2000;
        while (SEND(uint64_t)(decode_event, s_value) < decode_seq) {
            if (__builtin_arm_rsr64("cntvct_el0") >= limit) {
                retire(&decode_command);
                return;
            }
            __builtin_arm_yield();
        }
    }
    if (prev_decode_command) retire(&prev_decode_command);
    prev_decode_command = decode_command;
    decode_command = nil;
}

// The output screen is built in the background. Register its GPU slice
// only after the first pair has reached the output and the screen is ready.
int gx_screen_pair(const uint8_t *w, int64_t cols, int64_t rows, const int8_t *x0, const int8_t *x1,
                   float bias0, float bias1, float *scores, int64_t stride) {
    static id pipe;
    static uint8_t *input;
    static int64_t width;
    if (decode_command || rows <= 0 || (rows & 63) || cols <= 0 || (cols & 31) || stride < rows || !gx_open()) return 0;
    size_t size = (size_t)rows * (cols / 4 + 4), out = (size_t)(stride + rows) * 4;
    if (!width) {
        width = cols;
        void *pool = objc_autoreleasePoolPush();
        pipe = kernel("experts_screen_pair");
        if (pipe) {
            uint8_t *codes = bare_alloc(2 * (size_t)cols);
            if (gx_share(codes, 2 * cols, 0) && (gx_known(w, size) || gx_share(w, size, 0))
                && (gx_known(scores, out) || gx_share(scores, out, 0))) input = codes;
        }
        objc_autoreleasePoolPop(pool);
    }
    if (!input || cols != width) return 0;
    const region *weights = look(w, size), *target = look(scores, out), *x = find(input, 2 * cols);
    if (!weights || !target) return 0;
    memcpy(input, x0, cols);
    memcpy(input + cols, x1, cols);
    struct { uint64_t w, x, scores; uint32_t cols, stride; float bias0, bias1; } a = {
        weights->gpu + (uint64_t)(w - weights->at), x->gpu, target->gpu + (uint64_t)((uint8_t *)scores - target->at),
        (uint32_t)cols, (uint32_t)stride, bias0, bias1};
    id use[] = {target->buffer, weights->buffer, x->buffer};
    return submit_decode(pipe, &a, sizeof a, use, 3, (size3){(size_t)rows / 64, 1, 1});
}

int gx_screen_one(const uint8_t *w, int64_t cols, int64_t rows, const int8_t *x0,
                  float bias0, float *scores) {
    static id pipe;
    static uint8_t *input;
    static int64_t width;
    if (decode_command || rows <= 0 || (rows & 63) || cols <= 0 || (cols & 31) || !gx_open()) return 0;
    size_t size = (size_t)rows * (cols / 4 + 4), out = (size_t)rows * 4;
    if (!width) {
        width = cols;
        void *pool = objc_autoreleasePoolPush();
        pipe = kernel("experts_screen_one");
        if (pipe) {
            uint8_t *codes = bare_alloc((size_t)cols);
            if (gx_share(codes, (size_t)cols, 0)) input = codes;
        }
        objc_autoreleasePoolPop(pool);
    }
    if (!input || cols != width) return 0;
    if (!gx_known(w, size)) {
        void *pool = objc_autoreleasePoolPush();
        int ok = gx_share(w, size, 0);
        objc_autoreleasePoolPop(pool);
        if (!ok) return 0;
    }
    if (!gx_known(scores, out)) {
        void *pool = objc_autoreleasePoolPush();
        int ok = gx_share(scores, out, 0);
        objc_autoreleasePoolPop(pool);
        if (!ok) return 0;
    }
    const region *weights = look(w, size), *target = look(scores, out), *x = find(input, (size_t)cols);
    if (!weights || !target) return 0;
    memcpy(input, x0, (size_t)cols);
    struct { uint64_t w, x, scores; uint32_t cols; float bias0; } a = {
        weights->gpu + (uint64_t)(w - weights->at), x->gpu, target->gpu + (uint64_t)((uint8_t *)scores - target->at),
        (uint32_t)cols, bias0};
    id use[] = {target->buffer, weights->buffer, x->buffer};
    return submit_decode(pipe, &a, sizeof a, use, 3, (size3){(size_t)rows / 64, 1, 1});
}
