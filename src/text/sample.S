// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Token sampling and repetition/frequency penalties in ARM64 NEON assembly.
#include "asm.h"
.text

// void bare_penalties(engine *e, const sampling *s, const int32_t *hist, int64_t n_hist, uint32_t *mark, uint32_t stamp)
// Applies multiplicative repeat_penalty (once per unique token in the last repeat_last_n window) and
// additive freq_penalty (once per occurrence in the window), preserving -inf pruned logits.
FUNC bare_penalties
    cbz     x3, 9f
    ldrsw   x6, [x1, #28]                   // repeat_last_n
    cbz     x6, 9f
    cmp     x6, #0
    b.lt    1f                              // < 0 -> full history
    cmp     x6, x3
    b.ge    1f
    sub     x7, x3, x6
    add     x2, x2, x7, lsl #2              // hist += (n_hist - repeat_last_n)
    mov     x3, x6
1:  ldr     x9, [x0, #E_LOGITS]
    ldr     x10, [x0, #E_N_VOCAB]
    ldp     s0, s1, [x1, #20]               // repeat_penalty, freq_penalty
    fmov    s3, #1.0
    fcmp    s0, #0.0
    b.le    4f                              // <= 0 -> disabled
    fcmp    s0, s3
    b.eq    4f                              // == 1.0 -> disabled
    movz    w14, #0xff80, lsl #16           // -inf bit pattern
    mov     x11, x2
    mov     x12, x3
2:  ldrsw   x13, [x11], #4
    cmp     x13, x10
    b.hs    3f
    ldr     w15, [x4, x13, lsl #2]
    cmp     w15, w5
    b.eq    3f                              // already penalized in this window
    str     w5, [x4, x13, lsl #2]
    ldr     s2, [x9, x13, lsl #2]
    fmov    w15, s2
    cmp     w15, w14                        // keep -inf untouched
    b.eq    3f
    fdiv    s4, s2, s0                      // v > 0 ? v / rp : v * rp
    fmul    s5, s2, s0
    fcmp    s2, #0.0
    fcsel   s2, s4, s5, gt
    str     s2, [x9, x13, lsl #2]
3:  subs    x12, x12, #1
    b.ne    2b
4:  fcmp    s1, #0.0
    b.eq    9f
    mov     x11, x2
    mov     x12, x3
5:  ldrsw   x13, [x11], #4
    cmp     x13, x10
    b.hs    6f
    ldr     s2, [x9, x13, lsl #2]
    fsub    s2, s2, s1                      // -inf - finite stays -inf
    str     s2, [x9, x13, lsl #2]
6:  subs    x12, x12, #1
    b.ne    5b
9:  ret

// int32_t bare_sample(engine *e, const sampling *s, const int32_t *seen, int64_t n_seen, float random)
// Lowers the logits of the tokens in seen, all different, by the presence penalty. Then temperature 0
// takes the most likely token; else the top_k best tokens are kept, filtered by min_p * p_max, and
// of these the first ones that together reach top_p. random is uniform in [0, 1).
FUNC bare_sample
    ldr     x9, [x0, #E_LOGITS]
    ldr     s1, [x1, #12]
    cbz     x3, 2f
    fcmp    s1, #0.0                        // without a penalty, spare a cache miss per token
    b.eq    2f
1:  ldrsw   x10, [x2], #4
    ldr     s2, [x9, x10, lsl #2]
    fsub    s2, s2, s1
    str     s2, [x9, x10, lsl #2]
    subs    x3, x3, #1
    b.ne    1b
2:  fmov    s1, s0                          // random
    ldp     s0, s16, [x1]                   // temperature, top_p
    ldrsw   x8, [x1, #8]                    // top_k
    ldr     s17, [x1, #16]                  // min_p
    ldr     x1, [x0, #E_N_VOCAB]
    fcmp    s0, #0.0
    b.gt    1f
    mov     x0, x9
    b       _k_argmax
1:  cmp     x8, #1
    mov     x10, #1
    csel    x8, x10, x8, lt                 // clamp top_k to [1, TOP_K_MAX]
    mov     x10, #TOP_K_MAX
    cmp     x8, x10
    csel    x8, x10, x8, gt
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     s1, s16, [sp, #16]              // [x29, #16] = random, [x29, #20] = top_p
    str     s17, [sp, #24]                  // [x29, #24] = min_p
    str     x8, [sp, #32]                   // [x29, #32] = top_k
    sub     sp, sp, #(8 * TOP_K_MAX)        // values [0..4*K), ids [4*K..8*K), best first
    sub     x8, x8, #1                      // place of the worst one
    fmov    s2, #1.0
    fdiv    s0, s2, s0
    movz    w10, #0xff80, lsl #16           // -inf
    dup     v3.4s, w10
    movi    v4.4s, #0
    mov     x10, sp
    add     x12, sp, #(4 * TOP_K_MAX)
    mov     w11, #(TOP_K_MAX / 8)
15: stp     q4, q4, [x12], #32
    stp     q3, q3, [x10], #32
    subs    w11, w11, #1
    b.ne    15b
    mov     x10, #0                         // token; v3 = worst value kept so far
2:  add     x5, x10, #32                    // 32 logits at a time: nearly all are -inf or too low
    cmp     x5, x1
    b.hi    21f
    add     x16, x9, x10, lsl #2
    ldp     q16, q17, [x16]
    ldp     q18, q19, [x16, #32]
    ldp     q20, q21, [x16, #64]
    ldp     q22, q23, [x16, #96]
    fmaxnm  v16.4s, v16.4s, v17.4s
    fmaxnm  v18.4s, v18.4s, v19.4s
    fmaxnm  v20.4s, v20.4s, v21.4s
    fmaxnm  v22.4s, v22.4s, v23.4s
    fmaxnm  v16.4s, v16.4s, v18.4s
    fmaxnm  v20.4s, v20.4s, v22.4s
    fmaxnm  v16.4s, v16.4s, v20.4s
    fmaxnmv s16, v16.4s
    fcmp    s16, s3
    b.gt    22f
    mov     x10, x5
    b       2b
21: cmp     x10, x1                         // the last ones
    b.hs    8f
    mov     x5, x1
22: add     x16, x9, x10, lsl #2            // four by four up to x5
    ldr     q2, [x16]
    fcmgt   v5.4s, v2.4s, v3.4s
    umaxv   s5, v5.4s
    fmov    w11, s5
    cbnz    w11, 4f
3:  add     x10, x10, #4
    cmp     x10, x5
    b.lo    22b
    b       2b
4:  mov     x12, #0                         // at least one of these four enters the list
5:  add     x13, x10, x12
    cmp     x13, x1
    b.hs    7f
    ldr     s2, [x9, x13, lsl #2]
    fcmp    s2, s3
    b.le    7f
    mov     x14, x8
6:  cbz     x14, 65f                        // insertion from the end
    sub     x15, x14, #1
    ldr     s5, [sp, x15, lsl #2]
    fcmp    s5, s2
    b.ge    65f
    str     s5, [sp, x14, lsl #2]
    add     x16, sp, #(4 * TOP_K_MAX)
    ldr     w17, [x16, x15, lsl #2]
    str     w17, [x16, x14, lsl #2]
    mov     x14, x15
    b       6b
65: str     s2, [sp, x14, lsl #2]
    add     x16, sp, #(4 * TOP_K_MAX)
    str     w13, [x16, x14, lsl #2]
    ldr     s3, [sp, x8, lsl #2]
    dup     v3.4s, v3.s[0]
7:  add     x12, x12, #1
    cmp     x12, #4
    b.lo    5b
    b       3b

8:  mov     x0, sp
    ldr     x1, [x29, #32]                  // top_k: the places after it are never read
    bl      _k_softmax                      // s0 = 1 / temperature
    ldr     s2, [x29, #20]                  // top_p
    ldr     s5, [x29, #24]                  // min_p
    ldr     s4, [sp]                        // p_max = best probability
    fmul    s5, s5, s4                      // min_p * p_max threshold
    ldr     x8, [x29, #32]                  // top_k
    movi    d3, #0
    mov     x10, #0
9:  ldr     s4, [sp, x10, lsl #2]
    cbz     x10, 91f                        // always keep at least top-1
    fcmp    s4, s5                          // drop tokens below min_p * p_max
    b.lt    10f
91: fadd    s3, s3, s4
    add     x10, x10, #1
    cmp     x10, x8
    b.eq    10f
    fcmp    s3, s2
    b.lt    9b
10: ldr     s1, [x29, #16]
    fmul    s1, s1, s3                      // a point in the kept mass
    mov     x11, #0
11: ldr     s4, [sp, x11, lsl #2]
    fsub    s1, s1, s4
    fcmp    s1, #0.0
    b.lt    12f
    add     x11, x11, #1
    cmp     x11, x10
    b.lo    11b
    mov     x11, #0                         // rounding left nothing: the best token
12: add     x9, sp, #(4 * TOP_K_MAX)
    ldr     w0, [x9, x11, lsl #2]
    mov     sp, x29
    ldp     x29, x30, [sp], #48
    ret
