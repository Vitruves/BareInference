// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Universal GGUF reader (v2 and v3), and what all loaders in src/models/ share:
// architecture detection, memory, repacked weights, rope table, counters, and threads.
#include "gguf.h"

.section __TEXT,__const
scalar_size:
    .byte 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
.text
// bare_fail is implemented in C (src/cli/options.c) with the same (x0=fmt, x1=a, x2=b) ABI.

// ---------------------------------------------------------------- reading: x19 cursor, x20 end

// Advances over x0 bytes and returns their address
.p2align 4
.globl _gguf_take
_gguf_take:
    sub     x9, x20, x19
    cmp     x0, x9
    FAIL_IF hi, "truncated GGUF file"
    mov     x9, x19
    add     x19, x19, x0
    mov     x0, x9
    ret

// -> x0 address, x1 length
.p2align 4
.globl _gguf_read_string
_gguf_read_string:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    READ    x1, 8
    str     x1, [sp, #16]
    mov     x0, x1
    bl      _gguf_take
    ldr     x1, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// Does the string x0, x1 equal the C string x2? eq / ne. Uses x3-x6.
.p2align 4
.globl _gguf_matches
_gguf_matches:
    mov     x3, #0
1:  ldrb    w4, [x2, x3]
    cmp     x3, x1
    b.hs    2f
    ldrb    w5, [x0, x3]
    cbz     w4, 3f
    add     x3, x3, #1
    cmp     w4, w5
    b.eq    1b
    ret
2:  cmp     w4, #0
    ret
3:  cmp     x3, #-1
    ret

.macro KEY_IS text                          // key in x25, x26
    mov     x0, x25
    mov     x1, x26
    STR     x2, "\text"
    bl      _gguf_matches
.endm

// w0 = type -> x0 = its size in bytes
.p2align 4
.globl _gguf_size_of
_gguf_size_of:
    mov     w1, w0
    cmp     w0, #12
    FAIL_IF hi, "unsupported GGUF value type %lld"
    ADDR    x9, scalar_size
    ldrb    w0, [x9, x1]
    cmp     w0, #0
    FAIL_IF eq, "unsupported GGUF value type %lld"
    ret

// Skips any GGUF value of type w0 (including strings, arrays, nested arrays). Uses x19, x20.
.p2align 4
skip_value:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x21, x22, [sp, #16]
    cmp     w0, #GGUF_STRING
    b.eq    1f
    cmp     w0, #GGUF_ARRAY
    b.eq    2f
    bl      _gguf_size_of
    bl      _gguf_take
    b       9f
1:  bl      _gguf_read_string
    b       9f
2:  READ    w21, 4                          // element type
    READ    x22, 8                          // count
    cmp     w21, #GGUF_STRING
    ccmp    w21, #GGUF_ARRAY, #4, ne
    b.eq    3f
    mov     w0, w21
    bl      _gguf_size_of
    umulh   x9, x0, x22
    cmp     x9, #0
    FAIL_IF ne, "corrupt GGUF array"
    mul     x0, x0, x22
    bl      _gguf_take
    b       9f
3:  cbz     x22, 9f
    mov     w0, w21
    bl      skip_value
    sub     x22, x22, #1
    b       3b
9:  ldp     x21, x22, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// int64_t gguf_arch(const char *path, char *out, size_t cap): reads general.architecture into out.
// Returns 1 on success, 0 if key is absent. Fails on I/O or format errors.
FUNC gguf_arch
    PROLOGUE
    mov     x21, x0                         // path
    mov     x22, x1                         // out
    mov     x23, x2                         // cap
    mov     w1, #0                          // O_RDONLY
    sub     sp, sp, #16
    str     xzr, [sp]
    bl      _open
    add     sp, sp, #16
    mov     w25, w0
    mov     x1, x21
    cmp     w0, #0
    FAIL_IF lt, "cannot open %s"
    mov     x1, #0
    mov     w2, #2                          // SEEK_END
    bl      _lseek
    mov     x26, x0                         // file size
    mov     x1, x21
    cmp     x0, #0
    FAIL_IF le, "cannot read %s"
    mov     x0, #0
    mov     x1, x26
    mov     w2, #1                          // PROT_READ
    mov     w3, #1                          // MAP_SHARED
    mov     w4, w25
    mov     x5, #0
    bl      _mmap
    mov     x24, x0                         // base
    mov     x1, x21
    cmn     x0, #1
    FAIL_IF eq, "cannot map %s"
    mov     w0, w25
    bl      _close
    mov     x19, x24
    add     x20, x24, x26
    READ    w9, 4
    mov     x1, x21
    movz    w10, #0x4747
    movk    w10, #0x4655, lsl #16
    cmp     w9, w10
    FAIL_IF ne, "%s is not a GGUF file"
    READ    w1, 4
    cmp     w1, #2
    ccmp    w1, #3, #4, ne
    FAIL_IF ne, "GGUF version %lld is not supported"
    mov     x0, #8                          // skip n_tensors
    bl      _gguf_take
    READ    x27, 8                          // n_kv
    mov     x28, #0                         // found = 0
1:  cbz     x27, 4f
    sub     x27, x27, #1
    bl      _gguf_read_string
    mov     x25, x0
    mov     x21, x1
    READ    w9, 4
    cmp     w9, #GGUF_STRING
    b.ne    2f
    mov     x0, x25
    mov     x1, x21
    STR     x2, "general.architecture"
    bl      _gguf_matches
    b.ne    3f
    bl      _gguf_read_string               // x0 = ptr, x1 = len
    sub     x9, x23, #1
    cmp     x1, x9
    csel    x1, x1, x9, lo
    mov     x25, x1
    mov     x2, x1
    mov     x1, x0
    mov     x0, x22
    bl      _memcpy
    strb    wzr, [x22, x25]
    mov     x28, #1
    b       4f
3:  bl      _gguf_read_string
    b       1b
2:  mov     w0, w9
    bl      skip_value
    b       1b
4:  mov     x0, x24
    mov     x1, x26
    bl      _munmap
    mov     x0, x28
    EPILOGUE

// x0 = bytes -> page-aligned zeroed memory, committed on first use
FUNC bare_alloc
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x0, [sp, #16]
    mov     x1, x0
    mov     x0, #0
    mov     w2, #3                          // read | write
    mov     w3, #0x1002                     // private, anonymous
    mov     w4, #-1
    mov     x5, #0
    bl      _mmap
    ldr     x1, [sp, #16]
    cmn     x0, #1
    FAIL_IF eq, "cannot allocate %lld bytes"
    ldp     x29, x30, [sp], #32
    ret

// ---------------------------------------------------------------- reading the file ahead

// A file that is not in memory yet comes 3 to 8 times faster through read(2) than through page faults, and the GPU
// faults slowest of all: 2 s instead of 7 to 17 s for 6.7 GB on an M3. Threads read the pieces that are missing, in
// the order of the file, which is the order the loader and the first pass need them in. Mapping the pages too would
// not help: the GPU does not go through the page table of the process (measured, 0.2 s lost on 6.7 GB).
#define FETCH_THREADS 6
#define FETCH_PIECE   (4 << 20)                 // bytes per read, a multiple of the page size (finer mincore skip + lower scratch)
#define FETCH_PAGES   (FETCH_PIECE >> 14)
#define FT_FD         0
#define FT_BASE       8
#define FT_END        16                        // end file offset (off + bytes)
#define FT_NEXT       24                        // first byte nobody took yet (starts at off)
#define FT_DONE       32                        // bytes finished (already in RAM or pread done)
#define FT_TOTAL      40                        // total bytes requested (FT_END - off)
#define FT_THREADS    48
.zerofill __DATA,__bss,fetch_state,(FT_THREADS + 8 * FETCH_THREADS),6

.p2align 4
fetch_thread:
    PROLOGUE
    sub     sp, sp, #FETCH_PAGES
    ADDR    x19, fetch_state
    mov     x0, #FETCH_PIECE
    bl      _bare_alloc
    mov     x20, x0                         // where the bytes go, only to be dropped
1:  mov     x9, #FETCH_PIECE
    add     x10, x19, #FT_NEXT
    ldadd   x9, x21, [x10]                  // x21 = offset of this piece
    ldr     x22, [x19, #FT_END]
    subs    x22, x22, x21
    b.ls    9f
    cmp     x22, x9
    csel    x22, x22, x9, lo                // its size
    ldr     x0, [x19, #FT_BASE]
    add     x0, x0, x21
    mov     x1, x22
    mov     x2, sp
    bl      _mincore
    cbnz    w0, 3f
    add     x9, x22, #4095
    add     x9, x9, #12288
    lsr     x9, x9, #14                     // pages, of 16 KB
    mov     x10, sp
    mov     w11, #1
2:  ldrb    w12, [x10], #1
    and     w11, w11, w12
    subs    x9, x9, #1
    b.ne    2b
    tbnz    w11, #0, 4f                     // every page is in memory already
3:  ldr     w0, [x19, #FT_FD]
    mov     x1, x20
    mov     x2, x22
    mov     x3, x21
    bl      _pread                          // a failure only leaves the pages to the faults
4:  add     x10, x19, #FT_DONE
    ldadd   x22, xzr, [x10]                 // count bytes finished
    b       1b
9:  mov     x0, x20
    mov     x1, #FETCH_PIECE
    bl      _munmap
    add     sp, sp, #FETCH_PAGES
    mov     x0, #0
    EPILOGUE

// void bare_fetch(int fd, const void *base, size_t bytes): starts reading the whole file mapped at base. Takes fd over.
FUNC bare_fetch
    mov     x3, x2
    mov     x2, #0
    b       _bare_fetch_range

// void bare_fetch_range(int fd, const void *base, size_t off, size_t bytes): selective parallel read-ahead of [off, off+bytes).
// Takes fd over and closes it when done (or immediately if bytes == 0).
FUNC bare_fetch_range
    PROLOGUE
    cbnz    x3, 0f
    bl      _close
    EPILOGUE
0:  and     x9, x2, #0x3fff                 // align start down to 16 KB page
    sub     x2, x2, x9
    add     x3, x3, x9
    add     x10, x2, x3                     // FT_END = aligned_off + aligned_bytes
    ADDR    x19, fetch_state
    str     x2, [x19, #FT_NEXT]             // FT_NEXT = off
    str     xzr, [x19, #FT_DONE]            // FT_DONE = 0
    str     x3, [x19, #FT_TOTAL]            // FT_TOTAL = bytes
    dmb     ishst
    str     x0, [x19, #FT_FD]
    stp     x1, x10, [x19, #FT_BASE]        // FT_BASE, FT_END
    mov     x20, #0
1:  add     x0, x19, #FT_THREADS
    add     x0, x0, x20, lsl #3
    mov     x1, #0
    ADDR    x2, fetch_thread
    mov     x3, #0
    bl      _pthread_create
    cbz     w0, 2f
    add     x9, x19, #FT_THREADS
    str     xzr, [x9, x20, lsl #3]
2:  add     x20, x20, #1
    cmp     x20, #FETCH_THREADS
    b.lo    1b
    EPILOGUE

// void bare_fetch_progress(uint64_t *done, uint64_t *total): lock-free snapshot of read-ahead progress.
FUNC bare_fetch_progress
    ADDR    x9, fetch_state
    ldr     x10, [x9, #FT_TOTAL]
    dmb     ishld
    ldr     x11, [x9, #FT_DONE]
    cmp     x11, x10
    csel    x11, x10, x11, hi
    cbz     x0, 1f
    str     x11, [x0]
1:  cbz     x1, 2f
    str     x10, [x1]
2:  ret

// void bare_fetch_wait(void): returns when the file is read. Does nothing without bare_fetch before.
FUNC bare_fetch_wait
    PROLOGUE
    ADDR    x19, fetch_state
    ldr     x9, [x19, #FT_BASE]
    cbz     x9, 9f
    mov     x20, #0
1:  add     x9, x19, #FT_THREADS
    ldr     x0, [x9, x20, lsl #3]
    str     xzr, [x9, x20, lsl #3]
    cbz     x0, 2f
    mov     x1, #0
    bl      _pthread_join
2:  add     x20, x20, #1
    cmp     x20, #FETCH_THREADS
    b.lo    1b
    ldr     x9, [x19, #FT_TOTAL]
    str     x9, [x19, #FT_DONE]
    str     xzr, [x19, #FT_BASE]
    ldr     w0, [x19, #FT_FD]
    bl      _close
9:  EPILOGUE

// Universal tensor lookup: x0 = name (C string), x1 = expected ggml type (or TYPE_ANY = -1),
// x2 = columns, x3 = rows, x4 = required (0 = return 0 if missing). Needs V_* at x23.
// Returns x0 = address (or 0), x1 = actual ggml type (or expected if converted).
// Auto-converts non-F32 -> F32 when TYPE_F32 requested, and non-Q8_0 -> Q8_0 when TYPE_Q8_0 requested!
.p2align 4
.globl _gguf_find
_gguf_find:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x24, x25, [sp, #48]
    stp     x26, x27, [sp, #64]
    str     x4, [sp, #80]
    mov     x19, x0                         // name
    mov     x20, x1                         // expected type (or TYPE_ANY = -1)
    mov     x21, x2                         // cols
    mov     x22, x3                         // rows
    ldr     x24, [x23, #V_TENSORS]
    ldr     x25, [x23, #V_NTENSORS]
1:  cbz     x25, 5f
    ldp     x0, x1, [x24]
    mov     x2, x19
    bl      _gguf_matches
    b.eq    2f
    add     x24, x24, #64
    sub     x25, x25, #1
    b       1b
2:  ldp     x26, x27, [x24, #48]            // x26 = actual type, x27 = offset
    ldp     x9, x11, [x24, #16]
    ldp     x12, x13, [x24, #32]
    mov     x1, x19
    cmp     x9, x21
    ccmp    x11, x22, #0, eq
    ccmp    x12, #1, #0, eq
    ccmp    x13, #1, #0, eq
    FAIL_IF ne, "%s has an unexpected shape"
    // Compute byte size using universal type table
    mov     x0, x26
    mov     x1, x21
    bl      _bare_type_row_bytes
    mov     x1, x19
    mov     x2, x26
    cmp     x0, #0
    FAIL_IF lt, "%s has unsupported ggml type %lld"
    mul     x11, x0, x22                    // total tensor bytes
    ldr     x9, [x23, #V_DATA]
    ldr     x12, [x23, #V_END]
    sub     x12, x12, x9
    mov     x1, x19
    cmp     x27, x12
    FAIL_IF hi, "%s lies outside the file"
    sub     x12, x12, x27
    cmp     x11, x12
    FAIL_IF hi, "%s lies outside the file"
    tst     x27, #3
    FAIL_IF ne, "%s is misaligned"
    add     x0, x9, x27                     // raw data pointer
    mov     x1, x26                         // actual type
    // Check if caller wants raw type or exact match
    cmn     x20, #1                         // TYPE_ANY?
    b.eq    6f
    cmp     x26, x20
    b.eq    6f
    // Auto-convert F32 vectors (e.g. F16/BF16 norms -> F32)
    cmp     x20, #TYPE_F32
    b.ne    3f
    mov     x1, x26
    mul     x2, x21, x22
    bl      _bare_to_f32
    mov     x1, #TYPE_F32
    b       6f
3:  // Auto-convert matrices to Q8_0 when caller requires TYPE_Q8_0 (e.g. qwen3 loading Q4_K/F16/etc.)
    cmp     x20, #TYPE_Q8_0
    b.ne    4f
    mov     x1, x26
    mov     x2, x21
    mov     x3, x22
    bl      _bare_to_q8
    mov     x1, #TYPE_Q8_0
    b       6f
4:  mov     x1, x19
    mov     x2, x26
    STR     x0, "%s has unsupported ggml type %lld"
    b       _bare_fail
5:  ldr     x9, [sp, #80]
    mov     x1, x19
    cmp     x9, #0
    FAIL_IF ne, "tensor %s is missing"
    mov     x0, #0
    mov     x1, #0
6:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x24, x25, [sp, #48]
    ldp     x26, x27, [sp, #64]
    ldp     x29, x30, [sp], #96
    ret

// ---------------------------------------------------------------- derived tables

// dispatch_apply_f worker: x0 = {source, blocks per row, output, kernel, rows per group, bytes per group}
.p2align 4
pack_job:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    ldp     x0, x2, [x19]
    ldr     x4, [x19, #32]
    mov     w1, #34
    mul     x1, x1, x2
    mul     x3, x20, x4
    ldr     x5, [x19, #56]
    bl      _bare_rows
    str     x1, [sp, #32]
    ldr     x2, [x19, #8]
    mov     w1, #34
    mul     x1, x1, x2
    ldp     x3, x10, [x19, #16]
    ldr     x12, [x19, #40]
    madd    x3, x20, x12, x3
    blr     x10
    ldr     x0, [sp, #32]
    bl      _free
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// Rows x3 to x3 + x4 of the matrix x0 in the order of Q8_0, x1 bytes and x2 blocks per row; x5 = 1 when the matrix is
// in R4, then x4 is a multiple of 4. The rows in x0; x1 = what to free, or 0.
.globl _bare_rows
.p2align 4
_bare_rows:
    madd    x0, x3, x1, x0
    cbnz    x5, 1f
    mov     x1, #0
    ret
1:  PROLOGUE
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x4
    mul     x0, x1, x4
    bl      _malloc
    cmp     x0, #0
    FAIL_IF eq, "out of memory"
    mov     x23, x0
    mov     x24, x0
2:  mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x24
    bl      _k_r4_unpack
    add     x19, x19, x20, lsl #2
    add     x24, x24, x20, lsl #2
    subs    x22, x22, #4
    b.hi    2b
    mov     x0, x23
    mov     x1, x23
    EPILOGUE

// Repacks x1 columns x x2 rows of Q8_0 at x0 with kernel x3, x4 rows and x5 bytes per group; x6 = 1 when x0 is in R4
.globl _bare_repack
.p2align 4
_bare_repack:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    lsr     x1, x1, #5
    stp     x0, x1, [sp, #16]
    str     x3, [sp, #40]
    stp     x4, x5, [sp, #48]
    str     x6, [sp, #72]
    udiv    x9, x2, x4
    str     x9, [sp, #64]
    mul     x0, x9, x5
    bl      _bare_alloc
    str     x0, [sp, #32]
    ldr     x0, [sp, #64]
    mov     x1, #0
    add     x2, sp, #16
    ADDR    x3, pack_job
    bl      _dispatch_apply_f
    ldr     x0, [sp, #32]
    ldp     x29, x30, [sp], #80
    ret

// Fills x0 with x1 rows [cos 64][sin 64] for positions 0, 1, ... and frequency base s0.
.p2align 4
.globl _bare_rope_table
_bare_rope_table:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     d8, d9, [sp, #48]
    sub     sp, sp, #2048
    mov     x19, x0
    mov     x20, x1
    fcvt    d8, s0
    mov     x21, #0
1:  neg     x9, x21
    scvtf   d1, x9
    mov     x9, #0x3f90000000000000         // 2 / HEAD_DIM
    fmov    d2, x9
    fmov    d0, d8
    fmul    d1, d1, d2
    bl      _pow
    fmov    d9, d0
    bl      _cos
    add     x22, sp, x21, lsl #3
    str     d0, [x22, #1024]
    fmov    d0, d9
    bl      _sin
    str     d0, [x22, #1536]
    fmov    d0, #1.0
    str     d0, [x22]
    str     xzr, [x22, #512]
    add     x21, x21, #1
    cmp     x21, #64
    b.lo    1b
2:  cbz     x20, 4f
    mov     x9, sp
    add     x10, sp, #512
    add     x11, sp, #1024
    add     x12, sp, #1536
    add     x13, x19, #256
    mov     w14, #8
3:  ldp     q0, q1, [x9]
    ldp     q2, q3, [x9, #32]
    ldp     q4, q5, [x10]
    ldp     q6, q7, [x10, #32]
    fcvtn   v16.2s, v0.2d
    fcvtn2  v16.4s, v1.2d
    fcvtn   v17.2s, v2.2d
    fcvtn2  v17.4s, v3.2d
    fcvtn   v18.2s, v4.2d
    fcvtn2  v18.4s, v5.2d
    fcvtn   v19.2s, v6.2d
    fcvtn2  v19.4s, v7.2d
    stp     q16, q17, [x19], #32
    stp     q18, q19, [x13], #32
    ldp     q20, q21, [x11], #32
    ldp     q22, q23, [x11], #32
    ldp     q24, q25, [x12], #32
    ldp     q26, q27, [x12], #32
.macro ROTATE c, s, cr, sr
    fmul    v28.2d, \c\().2d, \cr\().2d
    fmul    v29.2d, \s\().2d, \cr\().2d
    fmls    v28.2d, \s\().2d, \sr\().2d
    fmla    v29.2d, \c\().2d, \sr\().2d
    mov     \c\().16b, v28.16b
    mov     \s\().16b, v29.16b
.endm
    ROTATE  v0, v4, v20, v24
    ROTATE  v1, v5, v21, v25
    ROTATE  v2, v6, v22, v26
    ROTATE  v3, v7, v23, v27
    stp     q0, q1, [x9], #32
    stp     q2, q3, [x9], #32
    stp     q4, q5, [x10], #32
    stp     q6, q7, [x10], #32
    subs    w14, w14, #1
    b.ne    3b
    add     x19, x19, #256
    sub     x20, x20, #1
    b       2b
4:  mov     sp, x29
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     d8, d9, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret

.p2align 4
thread_main:
    ldp     x0, x1, [x0]
    b       _bare_thread

// ---------------------------------------------------------------- loading, in the frame of a loader:
//   x19 cursor, x20 end of file, x21 engine, x22 tokenizer, x23 locals (V_*), x24 start of file

// Maps V_PATH and reads the metadata.
// Supports both legacy V_KEYS/V_CHECKS (when V_KEYTAB == 0) and generalized V_KEYTAB/V_STRTAB
// (KEY_ENTRY with scalars & arrays, plus string match or capture). Changes x25-x28.
.globl _gguf_open
.p2align 4
_gguf_open:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x0, [x23, #V_PATH]
    mov     w1, #0                          // read only
    sub     sp, sp, #16
    str     xzr, [sp]
    bl      _open
    add     sp, sp, #16
    mov     w25, w0
    ldr     x1, [x23, #V_PATH]
    cmp     w0, #0
    FAIL_IF lt, "cannot open %s"
    mov     x1, #0
    mov     w2, #2                          // SEEK_END
    bl      _lseek
    mov     x26, x0
    ldr     x1, [x23, #V_PATH]
    cmp     x0, #0
    FAIL_IF le, "cannot read %s"
    mov     x0, #0
    mov     x1, x26
    mov     w2, #1                          // read
    mov     w3, #1                          // shared
    mov     w4, w25
    mov     x5, #0
    bl      _mmap
    mov     x24, x0
    ldr     x1, [x23, #V_PATH]
    cmn     x0, #1
    FAIL_IF eq, "cannot map %s"
    mov     w0, w25
    bl      _close
    mov     x0, x24
    mov     x1, x26
    mov     w2, #3                          // will need
    bl      _madvise
    mov     x19, x24
    add     x20, x24, x26
    str     x20, [x23, #V_END]

    READ    w9, 4
    ldr     x1, [x23, #V_PATH]
    movz    w10, #0x4747
    movk    w10, #0x4655, lsl #16
    cmp     w9, w10
    FAIL_IF ne, "%s is not a GGUF file"
    READ    w1, 4
    cmp     w1, #2
    ccmp    w1, #3, #4, ne
    FAIL_IF ne, "GGUF version %lld is not supported"
    READ    x9, 8
    str     x9, [x23, #V_NTENSORS]
    READ    x9, 8
    str     x9, [x23, #V_NKV]

next_key:
    ldr     x9, [x23, #V_NKV]
    cbz     x9, keys_done
    sub     x9, x9, #1
    str     x9, [x23, #V_NKV]
    bl      _gguf_read_string
    mov     x25, x0
    mov     x26, x1
    READ    w27, 4
    cmp     w27, #GGUF_STRING
    b.eq    string_value
    cmp     w27, #GGUF_ARRAY
    b.eq    array_value
    mov     w0, w27
    bl      _gguf_size_of
    bl      _gguf_take
    mov     x28, x0
    // V_KEYTAB path (KEY_ENTRY {name, type, offset}) vs legacy V_KEYS path
    ldr     x7, [x23, #V_KEYTAB]
    cbnz    x7, scalar_keytab
    ldr     x7, [x23, #V_KEYS]
    mov     x8, #0
1:  mov     x0, x25
    mov     x1, x26
    ldr     x2, [x7], #16
    cbz     x2, next_key
    bl      _gguf_matches
    b.eq    2f
    add     x8, x8, #1
    b       1b
2:  ldur    x9, [x7, #-8]
    cmp     x9, x27
    b.ne    next_key
    ldr     w9, [x28]
    str     x9, [x23, x8, lsl #3]
    b       next_key

scalar_keytab:
10: ldr     x2, [x7]
    cbz     x2, next_key
    mov     x0, x25
    mov     x1, x26
    bl      _gguf_matches
    b.ne    11f
    ldr     w9, [x7, #8]
    cmp     w9, w27
    b.ne    11f
    ldr     w10, [x7, #12]
    ldr     w9, [x28]
    str     x9, [x23, x10]
    b       next_key
11: add     x7, x7, #16
    b       10b

string_value:
    bl      _gguf_read_string
    mov     x27, x0
    mov     x28, x1
    ldr     x7, [x23, #V_STRTAB]
    cbnz    x7, string_tab
    ldr     x7, [x23, #V_CHECKS]
    cbz     x7, next_key
    mov     x8, #1
3:  mov     x0, x25
    mov     x1, x26
    ldr     x2, [x7], #16
    bl      _gguf_matches
    b.ne    4f
    mov     x0, x27
    mov     x1, x28
    ldur    x2, [x7, #-8]
    bl      _gguf_matches
    b.ne    4f
    ldr     x9, [x23, #V_STRINGS]
    orr     x9, x9, x8
    str     x9, [x23, #V_STRINGS]
4:  lsl     x8, x8, #1
    cmp     x8, #8
    b.lo    3b
    b       next_key

// V_STRTAB: pairs {key_cstr, expected_cstr_or_frame_offset}, terminated by key == 0.
// If second quad < 4096, captures {ptr, len} into [x23 + offset]; else checks match and sets bit in V_STRINGS.
string_tab:
    mov     x8, #1
30: ldr     x2, [x7]
    cbz     x2, next_key
    mov     x0, x25
    mov     x1, x26
    bl      _gguf_matches
    b.ne    32f
    ldr     x2, [x7, #8]
    cmp     x2, #4096
    b.hs    31f
    add     x9, x23, x2
    stp     x27, x28, [x9]
    b       32f
31: mov     x0, x27
    mov     x1, x28
    bl      _gguf_matches
    b.ne    32f
    ldr     x9, [x23, #V_STRINGS]
    orr     x9, x9, x8
    str     x9, [x23, #V_STRINGS]
32: add     x7, x7, #16
    lsl     x8, x8, #1
    b       30b

array_value:
    READ    w27, 4                          // element type
    READ    x28, 8                          // count
    cmp     w27, #GGUF_STRING
    b.ne    6f
    sub     x9, x20, x19
    cmp     x28, x9, lsr #3
    FAIL_IF hi, "truncated GGUF file"
    KEY_IS  "tokenizer.ggml.tokens"
    b.ne    45f
    ldr     x9, [x22, #T_TOKENS]
    cmp     x9, #0
    FAIL_IF ne, "duplicate vocabulary"
    lsl     x0, x28, #4
    bl      _malloc
    cmp     x0, #0
    FAIL_IF eq, "out of memory"
    str     x0, [x22, #T_TOKENS]
    str     x28, [x22, #T_N_TOKENS]
    mov     x27, x0
5:  cbz     x28, next_key
    bl      _gguf_read_string
    stp     x0, x1, [x27], #16
    sub     x28, x28, #1
    b       5b
45: KEY_IS  "tokenizer.ggml.merges"
    b.ne    55f
    str     x28, [x22, #T_N_MERGES]
    str     x19, [x22, #T_MERGES]
55: cbz     x28, next_key
    bl      _gguf_read_string
    sub     x28, x28, #1
    b       55b
6:  cmp     w27, #GGUF_ARRAY                // nested array: skip safely
    b.ne    60f
61: cbz     x28, next_key
    mov     w0, #GGUF_ARRAY
    bl      skip_value
    sub     x28, x28, #1
    b       61b
60: mov     w0, w27
    bl      _gguf_size_of
    umulh   x9, x0, x28
    cmp     x9, #0
    FAIL_IF ne, "corrupt GGUF array"
    mul     x0, x0, x28
    bl      _gguf_take
    mov     x7, x0                          // array data ptr
    cmp     w27, #5                         // int32
    b.ne    65f
    KEY_IS  "tokenizer.ggml.token_type"
    b.ne    65f
    str     x7, [x22, #T_TYPES]
    str     x28, [x23, #V_NTYPES]
    b       next_key
65: // Check V_KEYTAB for GGUF_ARRAY entries: stores {data_ptr, count, elem_type} (24 bytes) at offset
    ldr     x8, [x23, #V_KEYTAB]
    cbz     x8, next_key
    str     x7, [sp, #-16]!                 // save array data ptr across _gguf_matches
66: ldr     x2, [x8]
    cbz     x2, 68f
    mov     x0, x25
    mov     x1, x26
    bl      _gguf_matches
    b.ne    67f
    ldr     w9, [x8, #8]
    cmp     w9, #GGUF_ARRAY
    b.ne    67f
    ldr     w10, [x8, #12]
    ldr     x7, [sp]
    add     x9, x23, x10
    stp     x7, x28, [x9]
    str     w27, [x9, #16]
    b       68f
67: add     x8, x8, #16
    b       66b
68: add     sp, sp, #16
    b       next_key

keys_done:
    ldp     x29, x30, [sp], #16
    ret

// Reads the tensor directory, for _gguf_find. Changes x25-x28.
.globl _gguf_directory
.p2align 4
_gguf_directory:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x25, [x23, #V_NTENSORS]
    sub     x9, x20, x19
    mov     x10, #24
    udiv    x9, x9, x10
    cmp     x25, x9
    FAIL_IF hi, "truncated GGUF file"
    lsl     x0, x25, #6
    bl      _malloc
    cmp     x0, #0
    FAIL_IF eq, "out of memory"
    str     x0, [x23, #V_TENSORS]
    mov     x26, x0
4:  cbz     x25, 7f
    bl      _gguf_read_string
    stp     x0, x1, [x26]
    mov     x9, #1
    stp     x9, x9, [x26, #16]
    stp     x9, x9, [x26, #32]
    READ    w27, 4
    cmp     w27, #4
    FAIL_IF hi, "corrupt tensor directory"
    add     x28, x26, #16
5:  cbz     w27, 6f
    READ    x9, 8
    str     x9, [x28], #8
    sub     w27, w27, #1
    b       5b
6:  READ    w9, 4
    str     x9, [x26, #48]
    READ    x9, 8
    str     x9, [x26, #56]
    add     x26, x26, #64
    sub     x25, x25, #1
    b       4b
7:  ldr     x9, [x23, #V_ALIGN]
    cmp     x9, #8
    ccmp    x9, #0, #4, hs
    b.eq    8f
    tst     x9, #7
    b.eq    9f
8:  STR     x0, "corrupt GGUF alignment"
    b       _bare_fail
9:  sub     x10, x19, x24
    add     x10, x10, x9
    sub     x10, x10, #1
    udiv    x10, x10, x9
    madd    x10, x10, x9, x24
    cmp     x10, x20
    FAIL_IF hi, "truncated GGUF file"
    str     x10, [x23, #V_DATA]
    ldp     x29, x30, [sp], #16
    ret

// Allocates stage counters for engine x21 and sets E_CLOSED (and helper counters if E_HELPERS > 0).
.globl _bare_init_counters
.p2align 4
_bare_init_counters:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    ldr     x0, [x21, #E_N_LAYER]
    add     x0, x0, #1
    mov     x9, #(STAGES_PER_LAYER * COUNTER_SIZE)
    mul     x19, x0, x9
    str     x19, [x21, #E_CLOSED]
    lsl     x0, x19, #1
    bl      _bare_alloc
    str     x0, [x21, #E_COUNTERS]
    add     x0, x0, x19
    mov     x9, #(1 << 30)
1:  str     x9, [x0], #COUNTER_SIZE
    subs    x19, x19, #COUNTER_SIZE
    b.ne    1b
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// Counts the helpers of engine x21, one per efficiency core. Changes x0-x17.
.globl _bare_helpers
.p2align 4
_bare_helpers:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    mov     x9, #4
    stp     xzr, x9, [sp, #16]
    STR     x0, "hw.perflevel1.physicalcpu"
    add     x1, sp, #16
    add     x2, sp, #24
    mov     x3, #0
    mov     x4, #0
    bl      _sysctlbyname
    ldr     w9, [sp, #16]
    str     x9, [x21, #E_HELPERS]
    ldp     x29, x30, [sp], #32
    ret

// Starts the threads of engine x21. Changes x25.
.globl _bare_start
.p2align 4
_bare_start:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x0, #0
    bl      _dispatch_semaphore_create
    str     x0, [x21, #E_SEM]
    mov     x0, #0
    bl      _dispatch_semaphore_create
    str     x0, [x21, #E_SEM2]
    sub     sp, sp, #96
    mov     x0, sp
    bl      _pthread_attr_init
    mov     x0, sp
    mov     w1, #2                          // detached
    bl      _pthread_attr_setdetachstate
    mov     x0, sp
    mov     w1, #0x21                       // QOS_CLASS_USER_INTERACTIVE
    mov     w2, #0
    bl      _pthread_attr_set_qos_class_np
    mov     x25, #1
16: ldr     x9, [x21, #E_N_THREADS]
    ldr     x10, [x21, #E_HELPERS]
    add     x10, x10, x9
    cmp     x25, x10
    b.hs    17f
    ldr     x9, [x21, #E_N_THREADS]
    cmp     x25, x9
    b.ne    165f
    mov     x0, sp
    mov     w1, #0x11                       // QOS_CLASS_UTILITY
    mov     w2, #0
    bl      _pthread_attr_set_qos_class_np
165:
    mov     x0, #16
    bl      _malloc
    cmp     x0, #0
    FAIL_IF eq, "out of memory"
    stp     x21, x25, [x0]
    mov     x3, x0
    add     x0, sp, #64
    mov     x1, sp
    ADDR    x2, thread_main
    bl      _pthread_create
    cmp     w0, #0
    FAIL_IF ne, "cannot start a thread"
    add     x25, x25, #1
    b       16b
17: mov     x0, sp
    bl      _pthread_attr_destroy
    mov     w0, #0x21
    mov     w1, #0
    bl      _pthread_set_qos_class_self_np
    add     sp, sp, #96
    ldp     x29, x30, [sp], #16
    ret

// C-callable wrapper: void bare_start_c(engine *e)
FUNC bare_start_c
    PROLOGUE
    mov     x21, x0
    bl      _bare_start
    EPILOGUE
