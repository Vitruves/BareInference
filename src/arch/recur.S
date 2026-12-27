// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The recurrent states for a few tokens, one by one: recur.c, kda.c, rwkv.c. Many at once are in state.amx.S.
// 4 or 8 rows of a state go through all tokens before the next ones; 8 columns at a time.
#include "asm.h"
#define LATE_F  0                           // struct delta_late: the decay,
#define LATE_K  64                          // k,
#define LATE_E  576                         // beta (v - S k)

.text
.macro ZERO r, more:vararg
    movi    \r\().2d, #0
    .ifnb   \more
    ZERO    \more
    .endif
.endm
.macro SUMS d, a, b, c, e                   // the sum of each of the four, side by side
    faddp   \a\().4s, \a\().4s, \b\().4s
    faddp   \c\().4s, \c\().4s, \e\().4s
    faddp   \d\().4s, \a\().4s, \c\().4s
.endm
.macro ROWS s, step, eight                  // x10-x13 or x10-x17: rows of the state
    mov     x10, \s
    add     x11, x10, \step
    add     x12, x11, \step
    add     x13, x12, \step
    .if \eight
    add     x14, x13, \step
    add     x15, x14, \step
    add     x16, x15, \step
    add     x17, x16, \step
    .endif
.endm

// ---------------------------------------------------------------- S = decay S + x B', y = S C

// void k_scan_run(const scan *g, const float (*f)[4], int64_t n). f: what multiplies x, the sums, and S before the token.
// 2 tokens take one load and one store of the state. x0 g, x1 f, x5 bytes to the row, x6 tokens left, x19 s, x20 y, x21 bytes of a
// row, x22 and x3 B, x23 and x4 C, x24 x, x25 f, x26-x28 bytes from a token to the next of x, B and C, y
.macro SCAN_ROW x, u0, u1, lane, a, b, two, mul, wide
    .if \wide
    ldp     q0, q1, [\x]
    .else
    ldr     q0, [\x]
    .endif
    .if \mul
    fmul    v0.4s, v0.4s, v14.s[2]
    .if \wide
    fmul    v1.4s, v1.4s, v14.s[2]
    .endif
    .endif
    fmla    v0.4s, v2.4s, \u0\().s[\lane]
    .if \wide
    fmla    v1.4s, v3.4s, \u0\().s[\lane]
    .endif
    fmla    \a\().4s, v0.4s, v6.4s
    .if \wide
    fmla    \a\().4s, v1.4s, v7.4s
    .endif
    .if \two
    .if \mul
    fmul    v0.4s, v0.4s, v15.s[2]
    .if \wide
    fmul    v1.4s, v1.4s, v15.s[2]
    .endif
    .endif
    fmla    v0.4s, v4.4s, \u1\().s[\lane]
    .if \wide
    fmla    v1.4s, v5.4s, \u1\().s[\lane]
    .endif
    fmla    \b\().4s, v0.4s, v8.4s
    .if \wide
    fmla    \b\().4s, v1.4s, v9.4s
    .endif
    .endif
    .if \wide
    stp     q0, q1, [\x], #32
    .else
    str     q0, [\x], #16
    .endif
.endm
.macro SCAN_COLS eight, two, mul, wide
    .if \wide
    ldp     q2, q3, [x22], #32
    ldp     q6, q7, [x23], #32
    .if \two
    ldp     q4, q5, [x3], #32
    ldp     q8, q9, [x4], #32
    .endif
    .else
    ldr     q2, [x22], #16
    ldr     q6, [x23], #16
    .if \two
    ldr     q4, [x3], #16
    ldr     q8, [x4], #16
    .endif
    .endif
    SCAN_ROW x10, v10, v12, 0, v16, v24, \two, \mul, \wide
    SCAN_ROW x11, v10, v12, 1, v17, v25, \two, \mul, \wide
    SCAN_ROW x12, v10, v12, 2, v18, v26, \two, \mul, \wide
    SCAN_ROW x13, v10, v12, 3, v19, v27, \two, \mul, \wide
    .if \eight
    SCAN_ROW x14, v11, v13, 0, v20, v28, \two, \mul, \wide
    SCAN_ROW x15, v11, v13, 1, v21, v29, \two, \mul, \wide
    SCAN_ROW x16, v11, v13, 2, v22, v30, \two, \mul, \wide
    SCAN_ROW x17, v11, v13, 3, v23, v31, \two, \mul, \wide
    .endif
.endm
.macro SCAN_PASS eight, two, mul            // v14 and v15: f of the tokens
    ROWS    x19, x21, \eight
    ldr     q10, [x24]
    ZERO    v16, v17, v18, v19
    fmul    v10.4s, v10.4s, v14.s[0]
    .if \eight
    ldr     q11, [x24, #16]
    ZERO    v20, v21, v22, v23
    fmul    v11.4s, v11.4s, v14.s[0]
    .endif
    add     x24, x24, x26
    .if \two
    ldr     q12, [x24]
    ZERO    v24, v25, v26, v27
    fmul    v12.4s, v12.4s, v15.s[0]
    .if \eight
    ldr     q13, [x24, #16]
    ZERO    v28, v29, v30, v31
    fmul    v13.4s, v13.4s, v15.s[0]
    .endif
    add     x24, x24, x26
    add     x3, x22, x27
    add     x4, x23, x27
    .endif
    subs    x7, x21, #32
    b.lo    Ltail\@
Lcols\@:
    SCAN_COLS \eight, \two, \mul, 1
    subs    x7, x7, #32
    b.hs    Lcols\@
Ltail\@:
    tbz     x7, #4, Lsums\@
    SCAN_COLS \eight, \two, \mul, 0
Lsums\@:
    SUMS    v16, v16, v17, v18, v19
    fmul    v16.4s, v16.4s, v14.s[1]
    str     q16, [x20]
    .if \eight
    SUMS    v20, v20, v21, v22, v23
    fmul    v20.4s, v20.4s, v14.s[1]
    str     q20, [x20, #16]
    .endif
    add     x20, x20, x28
    .if \two
    SUMS    v24, v24, v25, v26, v27
    fmul    v24.4s, v24.4s, v15.s[1]
    str     q24, [x20]
    .if \eight
    SUMS    v28, v28, v29, v30, v31
    fmul    v28.4s, v28.4s, v15.s[1]
    str     q28, [x20, #16]
    .endif
    add     x20, x20, x28
    add     x22, x3, x9
    add     x23, x4, x9
    .else
    add     x22, x22, x9
    add     x23, x23, x9
    .endif
.endm
.macro SCAN_BLOCK eight                     // 8 or 4 rows, all tokens
    ldp     x24, x22, [x0, #32]
    ldr     x23, [x0, #48]
    ldr     x20, [x0, #8]
    add     x24, x24, x5
    add     x20, x20, x5
    mov     x25, x1
    mov     x6, x2
    tbz     x6, #0, Lpairs\@
    ldr     q14, [x25], #16
    SCAN_PASS \eight, 0, 1
    subs    x6, x6, #1
    b.eq    Lnext\@
Lpairs\@:
    ldr     w3, [x25, #8]
    ldr     w4, [x25, #24]
    mov     w8, #0x3f800000
    ldp     q14, q15, [x25], #32
    cmp     w3, w8
    ccmp    w4, w8, #0, eq
    b.ne    Lmul\@
    SCAN_PASS \eight, 1, 0
    subs    x6, x6, #2
    b.ne    Lpairs\@
    b       Lnext\@
Lmul\@:
    SCAN_PASS \eight, 1, 1
    subs    x6, x6, #2
    b.ne    Lpairs\@
Lnext\@:
    add     x19, x19, x21, lsl #(2 + \eight)
    add     x5, x5, #(16 << \eight)
.endm
FUNC k_scan_run
    PROLOGUE
    SAVE_D8_D15
    ldr     x19, [x0]
    ldr     x21, [x0, #24]
    ldp     x26, x27, [x0, #72]
    ldr     x28, [x0, #96]
    lsl     x21, x21, #2
    lsl     x26, x26, #2
    lsl     x27, x27, #2
    lsl     x28, x28, #2
    sub     x9, x27, x21
    mov     x5, #0
1:  ldr     x8, [x0, #16]
    sub     x8, x8, x5, lsr #2              // rows left
    cbz     x8, 9f
    cmp     x8, #8
    b.lo    4f
    SCAN_BLOCK 1
    b       1b
4:  SCAN_BLOCK 0
    b       1b
9:  LOAD_D8_D15
    EPILOGUE

// ---------------------------------------------------------------- S = S decay, S += beta (v - S k) k', y = scale S q

// void k_delta_run(const delta *g, const float (*f)[4], int64_t n). f: k . q, the factor of what a token reads, that of what it adds.
// The update of a token goes with the products of the next one, so that each token loads and stores the state once. The last one takes
// the running factor in: g->end for each column, or f[n - 1][1]. x0 g, x1 f, x3 w of the token before, x4 end, x5 bytes to the row,
// x6 tokens left, x8 f, x19 s, x20 y, x21 bytes of a row, x22 q, x23 k, x24 v, x25 beta, x26-x28 bytes from a token to the next
.macro DELTA_ROW x, u, lane, a, b, read, write, last
    .if \write
    ldp     q0, q1, [\x]
    .if \last
    fmul    v0.4s, v0.4s, v12.4s
    fmul    v1.4s, v1.4s, v13.4s
    .endif
    fmla    v0.4s, v8.4s, \u\().s[\lane]
    fmla    v1.4s, v9.4s, \u\().s[\lane]
    stp     q0, q1, [\x], #32
    .else
    ldp     q0, q1, [\x], #32
    .endif
    .if \read
    fmla    \a\().4s, v0.4s, v4.4s
    fmla    \b\().4s, v0.4s, v6.4s
    fmla    \a\().4s, v1.4s, v5.4s
    fmla    \b\().4s, v1.4s, v7.4s
    .endif
.endm
.macro DELTA_PASS read, write, last         // last: 1 one factor, in v12 and v13, 2 one for each column
    ROWS    x19, x21, 1
    .if \read
    ZERO    v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31
    .endif
    mov     x7, x21
Lcols\@:
    .if \read
    ldp     q4, q5, [x23], #32
    ldp     q6, q7, [x22], #32
    .endif
    .if \write
    ldp     q8, q9, [x3], #32
    .endif
    .if \last == 2
    ldp     q12, q13, [x4], #32
    .endif
    DELTA_ROW x10, v10, 0, v16, v24, \read, \write, \last
    DELTA_ROW x11, v10, 1, v17, v25, \read, \write, \last
    DELTA_ROW x12, v10, 2, v18, v26, \read, \write, \last
    DELTA_ROW x13, v10, 3, v19, v27, \read, \write, \last
    DELTA_ROW x14, v11, 0, v20, v28, \read, \write, \last
    DELTA_ROW x15, v11, 1, v21, v29, \read, \write, \last
    DELTA_ROW x16, v11, 2, v22, v30, \read, \write, \last
    DELTA_ROW x17, v11, 3, v23, v31, \read, \write, \last
    subs    x7, x7, #32
    b.ne    Lcols\@
    .if \write
    add     x3, x3, x9
    .endif
    .if \read
    add     x22, x22, x9
    add     x23, x23, x9
    SUMS    v16, v16, v17, v18, v19
    SUMS    v20, v20, v21, v22, v23
    SUMS    v24, v24, v25, v26, v27
    SUMS    v28, v28, v29, v30, v31
    ldr     q3, [x8], #16
    ldp     q0, q1, [x24]
    add     x24, x24, x26
    fmls    v0.4s, v16.4s, v3.s[1]
    fmls    v1.4s, v20.4s, v3.s[1]
    ld1r    {v2.4s}, [x25], x27
    fmul    v24.4s, v24.4s, v3.s[1]
    fmul    v28.4s, v28.4s, v3.s[1]
    fmul    v0.4s, v0.4s, v2.4s             // beta (v - S k)
    fmul    v1.4s, v1.4s, v2.4s
    fmla    v24.4s, v0.4s, v3.s[0]
    fmla    v28.4s, v1.4s, v3.s[0]
    fmul    v10.4s, v0.4s, v3.s[2]
    fmul    v11.4s, v1.4s, v3.s[2]
    fmul    v24.4s, v24.4s, v15.s[0]
    fmul    v28.4s, v28.4s, v15.s[0]
    stp     q24, q28, [x20]
    add     x20, x20, x28
    .endif
.endm
FUNC k_delta_run
    PROLOGUE
    SAVE_D8_D15
    ldr     x19, [x0]
    ldr     x21, [x0, #16]
    ldp     x26, x27, [x0, #56]
    ldr     x28, [x0, #72]
    lsl     x21, x21, #2
    lsl     x26, x26, #2
    lsl     x27, x27, #2
    lsl     x28, x28, #2
    sub     x9, x26, x21
    ldr     s15, [x0, #80]
    mov     x5, #0
1:  ldr     x20, [x0, #8]
    ldp     x22, x23, [x0, #24]
    ldp     x24, x25, [x0, #40]
    ldp     x3, x4, [x0, #88]
    add     x20, x20, x5
    add     x24, x24, x5
    mov     x8, x1
    mov     x6, x2
    DELTA_PASS 1, 0, 0
    b       3f
2:  DELTA_PASS 1, 1, 0
3:  subs    x6, x6, #1
    b.ne    2b
    cbz     x4, 4f
    DELTA_PASS 0, 1, 2
    b       5f
4:  ldr     s12, [x8, #-12]
    dup     v12.4s, v12.s[0]
    mov     v13.16b, v12.16b
    DELTA_PASS 0, 1, 1
5:  add     x19, x19, x21, lsl #3
    add     x5, x5, #32
    cmp     x5, x21
    b.ne    1b
    LOAD_D8_D15
    EPILOGUE

// void k_delta_late_run(const delta *g, const float (*f)[4], int64_t n, delta_late *l, int64_t take, int64_t leave)
// The same tokens one by one, each with a decay of its own, but every pass over 8 rows writes what the token before added and reads for the
// next one. take: first what l holds is written. leave: what the last token adds goes to l and not into the state. The results are those
// of k_delta_run with one token after the other, to the last bit. Like there, but x4 l, x6 tokens left, x3 k of what is written
FUNC k_delta_late_run
    PROLOGUE
    SAVE_D8_D15
    sub     sp, sp, #32
    stp     x4, x5, [sp]
    mov     x4, x3
    ldr     x19, [x0]
    ldr     x21, [x0, #16]
    ldp     x26, x27, [x0, #56]
    ldr     x28, [x0, #72]
    lsl     x21, x21, #2
    lsl     x26, x26, #2
    lsl     x27, x27, #2
    lsl     x28, x28, #2
    sub     x9, x26, x21
    ldr     s15, [x0, #80]
    mov     x5, #0
1:  ldr     x20, [x0, #8]
    ldp     x22, x23, [x0, #24]
    ldp     x24, x25, [x0, #40]
    add     x20, x20, x5
    add     x24, x24, x5
    mov     x8, x1
    mov     x6, x2
    ldr     x11, [sp]
    cbz     x11, 3f
    add     x10, x4, #LATE_E
    add     x10, x10, x5
    ldp     q10, q11, [x10]
    add     x3, x4, #LATE_K
    ldr     s12, [x4, #LATE_F]
    dup     v12.4s, v12.s[0]
    mov     v13.16b, v12.16b
    cbz     x6, 6f
    DELTA_PASS 1, 1, 1
    b       4f
3:  DELTA_PASS 1, 0, 0
4:  ldr     x3, [x0, #32]                   // k of the first token
5:  subs    x6, x6, #1
    ldr     s12, [x8, #-12]                 // the decay of the token that was read last
    dup     v12.4s, v12.s[0]
    mov     v13.16b, v12.16b
    b.eq    7f
    DELTA_PASS 1, 1, 1
    b       5b
7:  ldr     x11, [sp, #8]
    cbz     x11, 6f
    add     x10, x4, #LATE_E
    add     x10, x10, x5
    stp     q10, q11, [x10]
    b       8f
6:  DELTA_PASS 0, 1, 1
8:  add     x19, x19, x21, lsl #3
    add     x5, x5, #32
    cmp     x5, x21
    b.ne    1b
    add     sp, sp, #32
    LOAD_D8_D15
    EPILOGUE

// ---------------------------------------------------------------- S = S decay, S += beta (v - S k) k' for each step, y = scale S q

// void k_delta_net_run(float *s, const dnet *d, int64_t n, const float (*kk)[4]). kk[4 t + i]: k_i . k_j, and k_i . q last. One pass takes
// the products with all k and with q before any update: what the updates change in them follows from kk. Then one pass writes.
// x4 tokens left, x5 bytes to the row, x6 decay, x8 x14 x15 k, x9 q, x19 x20 bytes between the steps of k and v, x21 of a row,
// x22 q, x23 k, x24 v, x25 beta, x26 decay, x27 y, x28 bytes between the tokens of q, k and v, x30 kk
.macro NET_SUM a, p0, p1
    fmla    \a\().4s, v0.4s, \p0\().4s
    fmla    \a\().4s, v1.4s, \p1\().4s
.endm
.macro NET_READ x, steps, q, a, b, c
    ldp     q0, q1, [\x], #32
    NET_SUM \q, v10, v11
    NET_SUM \a, v4, v5
    .if \steps == 3
    NET_SUM \b, v6, v7
    NET_SUM \c, v8, v9
    .endif
.endm
.macro TIMES_DECAY a, b
    fmul    \a\().4s, \a\().4s, v2.4s
    fmul    \b\().4s, \b\().4s, v3.4s
.endm
.macro NET_WRITE x, lane, steps, u0, u1, u2
    ldp     q0, q1, [\x]
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v1.4s, v1.4s, v3.4s
    fmla    v0.4s, v4.4s, \u0\().s[\lane]
    fmla    v1.4s, v5.4s, \u0\().s[\lane]
    .if \steps == 3
    fmla    v0.4s, v6.4s, \u1\().s[\lane]
    fmla    v1.4s, v7.4s, \u1\().s[\lane]
    fmla    v0.4s, v8.4s, \u2\().s[\lane]
    fmla    v1.4s, v9.4s, \u2\().s[\lane]
    .endif
    stp     q0, q1, [\x], #32
.endm
.macro NET_POINTERS steps
    mov     x8, x23
    mov     x6, x26
    .if \steps == 3
    add     x14, x8, x19
    add     x15, x14, x19
    .endif
    mov     x7, x21
.endm
.macro NET_KEYS steps
    ldp     q2, q3, [x6], #32
    ldp     q4, q5, [x8], #32
    .if \steps == 3
    ldp     q6, q7, [x14], #32
    ldp     q8, q9, [x15], #32
    .endif
.endm
.macro NET_BLOCK steps, eight
    ldp     x22, x23, [x1, #24]
    ldp     x24, x25, [x1, #40]
    ldp     x26, x27, [x1, #56]
    add     x24, x24, x5
    add     x27, x27, x5
    mov     x30, x3
    mov     x4, x2
Ltoken\@:
    ROWS    x0, x21, \eight
    NET_POINTERS \steps
    mov     x9, x22
    ZERO    v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31
Lread\@:
    NET_KEYS \steps
    ldp     q10, q11, [x9], #32
    TIMES_DECAY v4, v5
    TIMES_DECAY v10, v11
    .if \steps == 3
    TIMES_DECAY v6, v7
    TIMES_DECAY v8, v9
    .endif
    NET_READ x10, \steps, v28, v16, v20, v24
    NET_READ x11, \steps, v29, v17, v21, v25
    NET_READ x12, \steps, v30, v18, v22, v26
    NET_READ x13, \steps, v31, v19, v23, v27
    .if \eight
    NET_READ x14, \steps, v24, v20
    NET_READ x15, \steps, v25, v21
    NET_READ x16, \steps, v26, v22
    NET_READ x17, \steps, v27, v23
    .endif
    subs    x7, x7, #32
    b.ne    Lread\@
    ldr     s15, [x1, #128]
    SUMS    v16, v16, v17, v18, v19
    .if \steps == 3
    SUMS    v20, v20, v21, v22, v23
    SUMS    v24, v24, v25, v26, v27
    SUMS    v28, v28, v29, v30, v31
    ldr     x8, [x1, #88]
    ldp     q12, q13, [x30]
    ldr     q14, [x30, #32]
    add     x7, x24, x20
    ldr     q0, [x24]
    ldr     q1, [x7]
    ldr     q2, [x7, x20]
    lsl     x8, x8, #2
    add     x7, x25, x8
    ldr     s3, [x25]
    ldr     s4, [x7]
    ldr     s5, [x7, x8]
    fsub    v0.4s, v0.4s, v16.4s
    fmul    v16.4s, v0.4s, v3.s[0]
    fmla    v20.4s, v16.4s, v12.s[1]
    fsub    v1.4s, v1.4s, v20.4s
    fmul    v17.4s, v1.4s, v4.s[0]
    fmla    v24.4s, v16.4s, v12.s[2]
    fmla    v24.4s, v17.4s, v13.s[2]
    fsub    v2.4s, v2.4s, v24.4s
    fmul    v18.4s, v2.4s, v5.s[0]
    fmla    v28.4s, v16.4s, v12.s[3]
    fmla    v28.4s, v17.4s, v13.s[3]
    fmla    v28.4s, v18.4s, v14.s[3]
    fmul    v28.4s, v28.4s, v15.s[0]
    str     q28, [x27]
    .else
    SUMS    v28, v28, v29, v30, v31
    ldr     q12, [x30]
    ldr     s3, [x25]
    ldr     q0, [x24]
    fsub    v0.4s, v0.4s, v16.4s
    fmul    v16.4s, v0.4s, v3.s[0]
    fmla    v28.4s, v16.4s, v12.s[3]
    fmul    v28.4s, v28.4s, v15.s[0]
    str     q28, [x27]
    .if \eight
    SUMS    v20, v20, v21, v22, v23
    SUMS    v24, v24, v25, v26, v27
    ldr     q1, [x24, #16]
    fsub    v1.4s, v1.4s, v20.4s
    fmul    v17.4s, v1.4s, v3.s[0]
    fmla    v24.4s, v17.4s, v12.s[3]
    fmul    v24.4s, v24.4s, v15.s[0]
    str     q24, [x27, #16]
    .endif
    .endif
    ROWS    x0, x21, \eight
    NET_POINTERS \steps
Lwrite\@:
    NET_KEYS \steps
    NET_WRITE x10, 0, \steps, v16, v17, v18
    NET_WRITE x11, 1, \steps, v16, v17, v18
    NET_WRITE x12, 2, \steps, v16, v17, v18
    NET_WRITE x13, 3, \steps, v16, v17, v18
    .if \eight
    NET_WRITE x14, 0, \steps, v17, v17, v18
    NET_WRITE x15, 1, \steps, v17, v17, v18
    NET_WRITE x16, 2, \steps, v17, v17, v18
    NET_WRITE x17, 3, \steps, v17, v17, v18
    .endif
    subs    x7, x7, #32
    b.ne    Lwrite\@
    ldp     x7, x8, [x1, #104]              // decay, beta
    ldr     x9, [x1, #120]
    add     x22, x22, x28
    add     x23, x23, x28
    add     x24, x24, x28
    add     x26, x26, x7, lsl #2
    add     x25, x25, x8, lsl #2
    add     x27, x27, x9, lsl #2
    add     x30, x30, #64
    subs    x4, x4, #1
    b.ne    Ltoken\@
    add     x0, x0, x21, lsl #(2 + \eight)
    add     x5, x5, #(16 << \eight)
.endm
FUNC k_delta_net_run
    PROLOGUE
    SAVE_D8_D15
    ldr     x21, [x1, #8]
    ldp     x19, x20, [x1, #72]
    ldr     x28, [x1, #96]
    lsl     x21, x21, #2
    lsl     x19, x19, #2
    lsl     x20, x20, #2
    lsl     x28, x28, #2
    mov     x5, #0
1:  ldp     x8, x7, [x1]
    ldr     x7, [x1, #16]
    sub     x8, x8, x5, lsr #2              // rows left
    cbz     x8, 9f
    cmp     x7, #3
    b.eq    3f
    cmp     x8, #8
    b.lo    2f
    NET_BLOCK 1, 1
    b       1b
2:  NET_BLOCK 1, 0
    b       1b
3:  NET_BLOCK 3, 0
    b       1b
9:  LOAD_D8_D15
    EPILOGUE

// ---------------------------------------------------------------- S = S w + v k' - (S a) b', y = S r: RWKV-7

// void k_rwkv_run(const rwkv_state *g, int64_t n). The products S a of a token are taken while the token before it writes the state,
// so that each token loads and stores it once. x4 bytes to the row, x6 tokens left, x9 from the end of a row of w, k, r to the next,
// x19 s, x20 y, x21 bytes of a row, x22 w, x23 k, x24 r, x25 b, x26 a, x27 v, x28 bytes between tokens
.macro RWKV_ROW x, v, sa, lane, q, n, first, next
    .if \first
    ldp     q0, q1, [\x], #32
    .else
    ldp     q0, q1, [\x]
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v1.4s, v1.4s, v3.4s
    fmla    v0.4s, v4.4s, \v\().s[\lane]
    fmla    v1.4s, v5.4s, \v\().s[\lane]
    fmls    v0.4s, v6.4s, \sa\().s[\lane]
    fmls    v1.4s, v7.4s, \sa\().s[\lane]
    stp     q0, q1, [\x], #32
    fmla    \q\().4s, v0.4s, v8.4s
    fmla    \q\().4s, v1.4s, v9.4s
    .endif
    .if \next
    fmla    \n\().4s, v0.4s, v10.4s
    fmla    \n\().4s, v1.4s, v11.4s
    .endif
.endm
.macro RWKV_PASS first, next
    ROWS    x19, x21, 1
    .if \first == 0
    ldp     q12, q13, [x27]
    add     x27, x27, x28
    ZERO    v16, v17, v18, v19, v20, v21, v22, v23
    .endif
    .if \next
    ZERO    v24, v25, v26, v27, v28, v29, v30, v31
    .endif
    mov     x7, x21
Lcols\@:
    .if \first == 0
    ldp     q2, q3, [x22], #32
    ldp     q4, q5, [x23], #32
    ldp     q6, q7, [x25], #32
    ldp     q8, q9, [x24], #32
    .endif
    .if \next
    ldp     q10, q11, [x26], #32
    .endif
    RWKV_ROW x10, v12, v14, 0, v16, v24, \first, \next
    RWKV_ROW x11, v12, v14, 1, v17, v25, \first, \next
    RWKV_ROW x12, v12, v14, 2, v18, v26, \first, \next
    RWKV_ROW x13, v12, v14, 3, v19, v27, \first, \next
    RWKV_ROW x14, v13, v15, 0, v20, v28, \first, \next
    RWKV_ROW x15, v13, v15, 1, v21, v29, \first, \next
    RWKV_ROW x16, v13, v15, 2, v22, v30, \first, \next
    RWKV_ROW x17, v13, v15, 3, v23, v31, \first, \next
    subs    x7, x7, #32
    b.ne    Lcols\@
    .if \first == 0
    SUMS    v16, v16, v17, v18, v19
    SUMS    v20, v20, v21, v22, v23
    stp     q16, q20, [x20]
    add     x20, x20, x28
    add     x22, x22, x9
    add     x23, x23, x9
    add     x24, x24, x9
    .endif
    .if \next
    SUMS    v14, v24, v25, v26, v27
    SUMS    v15, v28, v29, v30, v31
    .endif
.endm
FUNC k_rwkv_run
    PROLOGUE
    SAVE_D8_D15
    ldr     x19, [x0]
    ldp     x21, x28, [x0, #64]
    lsl     x21, x21, #2
    lsl     x28, x28, #2
    sub     x9, x28, x21
    mov     x4, #0
1:  ldp     x20, x22, [x0, #8]
    ldp     x23, x27, [x0, #24]
    ldp     x24, x26, [x0, #40]
    ldr     x25, [x0, #56]
    add     x20, x20, x4
    add     x27, x27, x4
    mov     x6, x1
    RWKV_PASS 1, 1
    b       3f
2:  RWKV_PASS 0, 1
3:  subs    x6, x6, #1
    b.ne    2b
    RWKV_PASS 0, 0
    add     x19, x19, x21, lsl #3
    add     x4, x4, #32
    cmp     x4, x21
    b.ne    1b
    LOAD_D8_D15
    EPILOGUE
