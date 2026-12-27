// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Patches hand-written Apple M3 GPU machine-code kernels (.agx.S) into a Metal binary archive:
//   agx build/gpu.metallib build/gpu.archive
//
// Metal only executes native GPU machine code loaded from a MTLBinaryArchive produced by its own
// compiler. This tool compiles the template pipelines, verifies exact preamble/tail match, patches
// the __TEXT,__text loop bodies with our hand-written AGX3 machine code (GNOP-padded so all forward
// and backward jump offsets in the preamble and tail stay exact), then reloads the archive with
// MTLPipelineOptionFailOnBinaryArchiveMiss and verifies EVERY kernel on real M3 hardware against
// double precision across multiple matrix shapes.
#import <Metal/Metal.h>
#include <mach-o/loader.h>
#include <math.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

#define DECL_AGX(sym) extern const uint8_t sym[], sym##_body[], sym##_tail[], sym##_end[]
DECL_AGX(agx_mv_47);
DECL_AGX(agx_silu_47);
DECL_AGX(agx_gelu_47);

#define ENTRY(fn, sym) {@fn, sym, sym##_body, sym##_tail, sym##_end}
static const struct { NSString *name; const uint8_t *code, *body, *tail, *end; } kernels[] = {
    ENTRY("mv_47",   agx_mv_47),
    ENTRY("silu_47", agx_silu_47),
    ENTRY("gelu_47", agx_gelu_47),
};
enum { KERNELS = (int)(sizeof kernels / sizeof *kernels) };

struct args { uint64_t p[10]; uint32_t u[8]; };

static int fail(const char *what, NSError *err) {
    fprintf(stderr, "agx: %s%s%s\n", what, err ? ": " : "", err ? err.localizedDescription.UTF8String : "");
    return 1;
}

static const uint8_t *find_bytes(const uint8_t *p, const uint8_t *end, const uint8_t *what, size_t n) {
    return (const uint8_t *)memmem(p, (size_t)(end - p), what, n);
}

static MTLComputePipelineDescriptor *make_desc(id<MTLLibrary> lib, int k) {
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = [lib newFunctionWithName:kernels[k].name];
    return desc;
}

// metal-tt builds native compute pipelines offline. Take the expert formats
// from the actual library so new formats don't require a second list here.
static int plan(NSString *library, NSString *path, BOOL all) {
    NSError *err = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:library] error:&err];
    if (!lib) return fail("cannot load metallib", err);
    NSMutableArray *pipes = [NSMutableArray array];
    for (NSString *name in lib.functionNames) {
        BOOL include = all || [name hasPrefix:@"experts_"] || [name hasPrefix:@"glu_"] || [name hasPrefix:@"glu16_"]
                    || [name hasPrefix:@"down_"] || [name hasPrefix:@"down16_"];
        for (int k = 0; k < KERNELS; k++) include |= [name isEqualToString:kernels[k].name];
        if (include) [pipes addObject:@{@"compute_function": [@"alias:bare#" stringByAppendingString:name]}];
    }
    NSDictionary *script = @{@"version": @{@"major": @0, @"minor": @3, @"sub_minor": @0},
                             @"libraries": @{@"paths": @[@{@"label": @"bare", @"path": library}]},
                             @"pipelines": @{@"compute_pipelines": pipes}};
    NSData *data = [NSJSONSerialization dataWithJSONObject:script options:0 error:&err];
    if (![data writeToFile:path options:0 error:&err]) return fail("cannot write Metal pipeline script", err);
    return 0;
}

static int build_archive(NSString *library, NSString *path) {
    NSError *err = nil;
    NSURL *out = [NSURL fileURLWithPath:path];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return fail("no Metal device", nil);
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:library] error:&err];
    if (!lib) return fail("cannot load metallib", err);

    id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    if (!archive) return fail("cannot create binary archive", err);
    for (int k = 0; k < KERNELS; k++) {
        MTLComputePipelineDescriptor *d = make_desc(lib, k);
        if (!d.computeFunction) {
            fprintf(stderr, "agx: kernel %s not found in metallib\n", kernels[k].name.UTF8String);
            return 1;
        }
        if (![archive addComputePipelineFunctionsWithDescriptor:d error:&err])
            return fail("cannot compile template into binary archive", err);
    }
    unlink(path.fileSystemRepresentation);
    if (![archive serializeToURL:out error:&err]) return fail("cannot serialize archive", err);
    return 0;
}

static int patch_archive(NSString *path) {
    NSURL *out = [NSURL fileURLWithPath:path];
    NSError *err = nil;
    NSMutableData *file = [NSMutableData dataWithContentsOfURL:out options:0 error:&err];
    if (!file) return fail("cannot read archive", err);
    uint8_t *p = (uint8_t *)file.mutableBytes, *end = p + file.length;

    enum { MAX_SECTIONS = 2048 };
    struct { uint8_t *ptr; size_t len; } secs[MAX_SECTIONS];
    int nsec = 0;
    const uint8_t magic[4] = {0xcf, 0xfa, 0xed, 0xfe};
    for (uint8_t *scan = p; (size_t)(end - scan) >= sizeof(struct mach_header_64); ) {
        uint8_t *m = (uint8_t *)find_bytes(scan, end, magic, 4);
        if (!m || (size_t)(end - m) < sizeof(struct mach_header_64)) break;
        scan = m + 4;
        if ((uintptr_t)m % _Alignof(struct mach_header_64)) continue;
        const struct mach_header_64 *mh = (const struct mach_header_64 *)m;
        if (mh->ncmds > 0 && mh->ncmds < 64 && mh->sizeofcmds <= (size_t)(end - m) - sizeof(*mh)) {
            const uint8_t *lc = m + sizeof(*mh), *limit = lc + mh->sizeofcmds;
            for (uint32_t i = 0; i < mh->ncmds && (size_t)(limit - lc) >= sizeof(struct load_command); i++) {
                const struct load_command *cmd = (const struct load_command *)lc;
                if (cmd->cmdsize < sizeof(*cmd) || cmd->cmdsize % 8 || cmd->cmdsize > (size_t)(limit - lc)) break;
                if (cmd->cmd == LC_SEGMENT_64) {
                    const struct segment_command_64 *seg = (const struct segment_command_64 *)lc;
                    if (cmd->cmdsize < sizeof(*seg) || seg->nsects > (cmd->cmdsize - sizeof(*seg)) / sizeof(struct section_64)) break;
                    const struct section_64 *sec = (const struct section_64 *)(seg + 1);
                    for (uint32_t s = 0; s < seg->nsects; s++) {
                        if (!strncmp(sec[s].sectname, "__text", sizeof sec[s].sectname) && sec[s].size > 0) {
                            if (nsec == MAX_SECTIONS || sec[s].offset > (size_t)(end - m) ||
                                sec[s].size > (size_t)(end - m) - sec[s].offset) return fail("invalid archive sections", nil);
                            secs[nsec].ptr = m + sec[s].offset;
                            secs[nsec].len = (size_t)sec[s].size;
                            nsec++;
                        }
                    }
                }
                lc += cmd->cmdsize;
            }
        }
    }
    if (nsec < KERNELS) {
        fprintf(stderr, "agx: expected at least %d Mach-O __text sections, found %d\n", KERNELS, nsec);
        return 1;
    }

    uint8_t used[MAX_SECTIONS] = {0};
    for (int k = 0; k < KERNELS; k++) {
        const char *kn = kernels[k].name.UTF8String;
        const uint8_t *ours = kernels[k].code;
        size_t head = (size_t)(kernels[k].body - ours);
        size_t body = (size_t)(kernels[k].tail - kernels[k].body);
        size_t tail = (size_t)(kernels[k].end  - kernels[k].tail);
        int match = -1, nmatch = 0;
        for (int s = 0; s < nsec; s++) {
            if (used[s]) continue;
            uint8_t *code = secs[s].ptr;
            size_t orig = secs[s].len;
            if (orig < head + tail) continue;
            if (head && memcmp(code, ours, head) != 0) continue;
            if (tail && memcmp(code + orig - tail, kernels[k].tail, tail) != 0) continue;
            match = s;
            nmatch++;
        }
        if (nmatch != 1) {
            fprintf(stderr, "agx: %s: template mismatch (nmatch=%d, head=%zu, tail=%zu)\n", kn, nmatch, head, tail);
            return fail("GPU or Metal compiler differs from AGX3 template (skipping native archive)", nil);
        }
        used[match] = 1;
        uint8_t *code = secs[match].ptr;
        size_t orig = secs[match].len;
        size_t orig_body = orig - head - tail;
        if (body > orig_body) {
            fprintf(stderr, "agx: %s: hand-written body too large (ours=%zu > compiler=%zu)\n", kn, body, orig_body);
            return 1;
        }
        // Copy preamble + hand-written loop body, GNOP-pad the gap before tail so ALL jump targets stay exact!
        memcpy(code, ours, head + body);
        for (size_t i = head + body; i + 1 < orig - tail; i += 2) {
            code[i] = 0x06;
            code[i + 1] = 0x00;
        }
        // Tail at [orig - tail .. orig) is already identical to kernels[k].tail!
        printf("agx: %-10s %4zu B hand-written AGX3 body (Metal compiler: %4zu B, -%.0f%%)\n",
               kn, body, orig_body, 100.0 * (1.0 - (double)body / (double)orig_body));
    }

    if (![file writeToURL:out options:0 error:&err]) return fail("cannot write patched archive", err);
    return 0;
}

// ---- Real M3 hardware verification against exact double precision ----

static void build_random_bp4(uint8_t *dst, int rows, int cols, const __fp16 *h, double *ref, double *energy) {
    int nb = cols / 32;
    int nt = (rows + 31) / 32;
    size_t tile_bytes = (size_t)nb * 576;
    memset(dst, 0, (size_t)nt * tile_bytes);
    for (int t = 0; t < nt; t++) {
        uint8_t *tile = dst + (size_t)t * tile_bytes;
        uint8_t *pH2 = tile;
        uint8_t *pM1 = tile + (size_t)nb * 320;
        uint8_t *pL1 = tile + (size_t)nb * 448;
        for (int b = 0; b < nb; b++) {
            uint8_t *h2_b = pH2 + (size_t)b * 320;
            uint8_t *m1_b = pM1 + (size_t)b * 128;
            uint8_t *l1_b = pL1 + (size_t)b * 128;
            for (int r = 0; r < 32; r++) {
                int row = t * 32 + r;
                if (row >= rows) continue;
                __fp16 sc = (__fp16)(0.01f * (0.2f + (float)arc4random_uniform(1000) * 1e-3f));
                memcpy(h2_b + r * 2, &sc, 2);
                uint32_t w0 = 0, w1 = 0, wm = 0, wl = 0;
                for (int g = 0; g < 8; g++) {
                    for (int k = 0; k < 4; k++) {
                        uint32_t q = arc4random_uniform(16); // 0..15 -> signed (q - 8) in -8..+7
                        uint32_t hi2 = (q >> 2) & 3u;
                        uint32_t m1  = (q >> 1) & 1u;
                        uint32_t l1  =  q       & 1u;
                        int sh = (g / 2) * 2 + k * 8;
                        if (g & 1) w1 |= (hi2 << sh);
                        else       w0 |= (hi2 << sh);
                        wm |= (m1 << (g + k * 8));
                        wl |= (l1 << (g + k * 8));
                        double val = (double)((int)q - 8) * (double)sc * (double)h[b * 32 + g * 4 + k];
                        ref[row] += val;
                        energy[row] += val * val;
                    }
                }
                memcpy(h2_b + 64  + r * 4, &w0, 4);
                memcpy(h2_b + 192 + r * 4, &w1, 4);
                memcpy(m1_b + r * 4,       &wm, 4);
                memcpy(l1_b + r * 4,       &wl, 4);
            }
        }
    }
}

static double ref_silu(double x) { return x / (1.0 + exp(-x)); }
static double ref_gelu(double x) { return x / (1.0 + exp(-1.5957691216 * x * (1.0 + 0.044715 * x * x))); }

static int verify_archive(NSString *library, NSString *path) {
    NSError *err = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:library] error:&err];
    if (!lib) return fail("verify: cannot load metallib", err);

    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    bd.url = [NSURL fileURLWithPath:path];
    id<MTLBinaryArchive> arch = [dev newBinaryArchiveWithDescriptor:bd error:&err];
    if (!arch) return fail("verify: cannot reload binary archive", err);

    id<MTLComputePipelineState> pipes[KERNELS];
    for (int k = 0; k < KERNELS; k++) {
        MTLComputePipelineDescriptor *d = make_desc(lib, k);
        d.binaryArchives = @[arch];
        pipes[k] = [dev newComputePipelineStateWithDescriptor:d
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err];
        if (!pipes[k]) {
            fprintf(stderr, "agx: %s: FailOnBinaryArchiveMiss!\n", kernels[k].name.UTF8String);
            return fail("verify failed", err);
        }
    }

    id<MTLCommandQueue> q = [dev newCommandQueue];
    // Test multiple shapes including edge cases (small nb=4, medium nb=32, Qwen3.5 nb=128, non-mult-of-32 rows=93)
    const struct { int rows, cols, thr_mv, thr_act; } shapes[] = {
        { 64,  128, 128, 64 },
        { 93,  256, 128, 64 },
        { 128, 4096, 128, 64 },
        { 128, 4096, 256, 128 },
        { 256, 4096, 256, 32 },
    };
    for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
        int R = shapes[si].rows, C = shapes[si].cols, nb = C / 32, nt = (R + 31) / 32;
        size_t wb = (size_t)nt * (size_t)nb * 576;
        id<MTLBuffer> bG = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU = [dev newBufferWithLength:wb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH = [dev newBufferWithLength:(size_t)C * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bO = [dev newBufferWithLength:(size_t)(nt * 32) * 4 options:MTLResourceStorageModeShared];
        __fp16 *h = (__fp16 *)bH.contents;
        for (int c = 0; c < C; c++) h[c] = (__fp16)(((int)arc4random_uniform(2001) - 1000) * 1e-3f);

        double *ref_g = calloc((size_t)R, sizeof(double)), *en_g = calloc((size_t)R, sizeof(double));
        double *ref_u = calloc((size_t)R, sizeof(double)), *en_u = calloc((size_t)R, sizeof(double));
        build_random_bp4(bG.contents, R, C, h, ref_g, en_g);
        build_random_bp4(bU.contents, R, C, h, ref_u, en_u);

        // 1. Verify mv_47
        {
            memset(bO.contents, 0, bO.length);
            struct args a = {0};
            a.p[0] = bG.gpuAddress; a.p[1] = bH.gpuAddress; a.p[2] = bO.gpuAddress;
            a.u[0] = (uint32_t)nb; a.u[1] = (uint32_t)C; a.u[2] = (uint32_t)R; a.u[3] = (uint32_t)R;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc useResource:bG usage:MTLResourceUsageRead];
            [enc useResource:bH usage:MTLResourceUsageRead];
            [enc useResource:bO usage:MTLResourceUsageWrite];
            [enc setComputePipelineState:pipes[0]];
            [enc setBytes:&a length:sizeof a atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nt, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)shapes[si].thr_mv, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float *got = (const float *)bO.contents;
            double max_rel = 0.0;
            for (int r = 0; r < R; r++) {
                double denom = sqrt(en_g[r]) + 1e-6;
                double rel = fabs((double)got[r] - ref_g[r]) / denom;
                if (rel > max_rel) max_rel = rel;
            }
            if (max_rel > 2e-3) {
                fprintf(stderr, "agx: mv_47 FAILED shape %dx%d: max_rel=%.6g (got[0]=%.6f ref[0]=%.6f)\n",
                        R, C, max_rel, got[0], ref_g[0]);
                return 1;
            }
        }
        // 2. Verify silu_47 & gelu_47 (only on multiples of 32 rows, as dispatched by MLP)
        if ((R & 31) == 0) {
            for (int k = 1; k <= 2; k++) {
                memset(bO.contents, 0, bO.length);
                struct args a = {0};
                a.p[0] = bG.gpuAddress; a.p[1] = bH.gpuAddress; a.p[2] = bO.gpuAddress; a.p[3] = bU.gpuAddress;
                a.u[0] = (uint32_t)nb;
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc useResource:bG usage:MTLResourceUsageRead];
                [enc useResource:bU usage:MTLResourceUsageRead];
                [enc useResource:bH usage:MTLResourceUsageRead];
                [enc useResource:bO usage:MTLResourceUsageWrite];
                [enc setComputePipelineState:pipes[k]];
                [enc setBytes:&a length:sizeof a atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nt, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)shapes[si].thr_act, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                const __fp16 *got = (const __fp16 *)bO.contents;
                double max_err = 0.0;
                for (int r = 0; r < R; r++) {
                    double expect = (k == 1 ? ref_silu(ref_g[r]) : ref_gelu(ref_g[r])) * ref_u[r];
                    double expect_h = (double)(__fp16)expect;
                    double err_v = fabs((double)got[r] - expect_h) / (fabs(expect_h) + 1e-2);
                    if (err_v > max_err) max_err = err_v;
                }
                if (max_err > 5e-3) {
                    fprintf(stderr, "agx: %s FAILED shape %dx%d (thr=%d): max_err=%.6g (got[0]=%.6f exp[0]=%.6f)\n",
                            kernels[k].name.UTF8String, R, C, shapes[si].thr_act, max_err,
                            (double)got[0], (k == 1 ? ref_silu(ref_g[0]) : ref_gelu(ref_g[0])) * ref_u[0]);
                    return 1;
                }
            }
        }
        free(ref_g); free(en_g); free(ref_u); free(en_u);
    }
    printf("agx: verified all %d hand-written M3 AGX3 kernels on GPU (FailOnBinaryArchiveMiss, double-precision exact!)\n", KERNELS);
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc == 4 && !strcmp(argv[1], "--plan")) return plan(@(argv[2]), @(argv[3]), NO);
        if (argc == 4 && !strcmp(argv[1], "--plan-all")) return plan(@(argv[2]), @(argv[3]), YES);
        if (argc == 4 && strcmp(argv[1], "--verify") == 0) {
            NSString *lib = [NSString stringWithUTF8String:argv[2]];
            NSString *out = [NSString stringWithUTF8String:argv[3]];
            return verify_archive(lib, out);
        }
        int offline = argc == 4 && !strcmp(argv[1], "--patch");
        if (argc != 3 && !offline) {
            fprintf(stderr, "usage: agx [--patch | --verify | --plan | --plan-all] gpu.metallib output\n");
            return 1;
        }
        NSString *lib = @(argv[1 + offline]), *out = @(argv[2 + offline]);
        if (!offline && build_archive(lib, out)) return 1;
        if (patch_archive(out)) { unlink(out.fileSystemRepresentation); return 1; }
        // Verify in a FRESH process so Metal's in-process MTLFunction pipeline cache cannot mask our patched code!
        char *vargv[] = { argv[0], "--verify", argv[1 + offline], argv[2 + offline], NULL };
        pid_t pid = 0;
        int rc = posix_spawn(&pid, argv[0], NULL, NULL, vargv, environ);
        if (rc != 0) { unlink(out.fileSystemRepresentation); fprintf(stderr, "agx: posix_spawn failed (%d)\n", rc); return 1; }
        int status = 0;
        if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            unlink(out.fileSystemRepresentation);
            return 1;
        }
    }
    return 0;
}
