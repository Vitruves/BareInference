// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// GPT-2 style byte-level BPE with the Qwen2 pre-tokenizer.
//
// Text becomes three parallel arrays (code point, class, byte offset), 16 ASCII characters at a
// time; words are cut on the classes, then merged by rank with a NEON search for the lowest rank.
#include "asm.h"

#define OTHER   0
#define LETTER  1
#define NUMBER  2
#define SPACE   3
#define NEWLINE 4
#define END     5

.section __TEXT,__const
.p2align 4
ascii_class:
    .byte 0,0,0,0,0,0,0,0,0,3,4,3,3,4,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    .byte 3,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 2,2,2,2,2,2,2,2,2,2,0,0,0,0,0,0
    .byte 0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0
    .byte 0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0
iota:
    .long 0, 1, 2, 3
.zerofill __DATA,__bss,_byte_of_char,512,4  // GPT-2 printable character -> byte

.text
// ---------------------------------------------------------------- hash tables (open addressing)

// w9 = hash of the x2 bytes at x1. Keeps x0-x2; uses x10-x12.
.macro HASH_BYTES
    mov     w9, #-1
    mov     x10, x1
    mov     x11, x2
1:  subs    x11, x11, #8
    b.lo    2f
    ldr     x12, [x10], #8
    crc32cx w9, w9, x12
    b       1b
2:  tbz     x11, #2, 3f
    ldr     w12, [x10], #4
    crc32cw w9, w9, w12
3:  tbz     x11, #1, 4f
    ldrh    w12, [x10], #2
    crc32ch w9, w9, w12
4:  tbz     x11, #0, 5f
    ldrb    w12, [x10]
    crc32cb w9, w9, w12
5:
.endm

// int32_t token_id(const tokenizer *t, const char *s, size_t len): -1 when absent. Leaf, x0-x17 only.
FUNC token_id
    HASH_BYTES
    ldp     x3, x4, [x0, #T_VOCAB]
    ldr     x5, [x0, #T_TOKENS]
6:  and     x9, x9, x4
    ldrsw   x6, [x3, x9, lsl #2]
    tbnz    x6, #63, 11f
    add     x7, x5, x6, lsl #4
    ldp     x10, x8, [x7]
    cmp     x8, x2
    b.ne    10f
    mov     x11, x1                         // same length: compare
    mov     x12, x2
7:  subs    x12, x12, #8
    b.lo    8f
    ldr     x13, [x10], #8
    ldr     x14, [x11], #8
    cmp     x13, x14
    b.eq    7b
    b       10f
8:  adds    x12, x12, #8
    b.eq    11f
9:  ldrb    w13, [x10], #1
    ldrb    w14, [x11], #1
    cmp     w13, w14
    b.ne    10f
    subs    x12, x12, #1
    b.ne    9b
    b       11f
10: add     x9, x9, #1
    b       6b
11: mov     w0, w6
    ret

// Merge of tokens w0, w1 for tokenizer x19: x2 = {a, b, rank, id}, or 0. Uses x3-x8.
.p2align 4
find_merge:
    ldp     x3, x4, [x19, #T_PAIRS]
    bfi     x0, x1, #32, #32
    mov     w5, #-1
    crc32cx w5, w5, x0
1:  and     x5, x5, x4
    add     x2, x3, x5, lsl #4
    ldp     x6, x7, [x2]
    tbnz    x7, #63, 2f                     // id < 0: free slot
    cmp     x6, x0
    b.eq    3f
    add     x5, x5, #1
    b       1b
2:  mov     x2, #0
3:  ret

// x0 = entries wanted -> x0 = table filled with -1, x1 = mask. x2 = log2 of the entry size
.p2align 4
new_table:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x20, x21, [sp, #16]
    lsl     x0, x0, #1
    clz     x9, x0
    mov     x20, #1
    neg     x9, x9
    lsl     x20, x20, x9                    // next power of two (shift counts are modulo 64)
    lsl     x21, x20, x2
    mov     x0, x21
    bl      _malloc
    cmp     x0, #0
    FAIL_IF eq, "out of memory"
    mov     w1, #0xff
    mov     x2, x21
    bl      _memset
    sub     x1, x20, #1
    ldp     x20, x21, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// void tokenizer_init(tokenizer *t)
FUNC tokenizer_init
    PROLOGUE
    sub     sp, sp, #16
    mov     x19, x0
    ldr     x20, [x19, #T_N_TOKENS]
    mov     x0, x20
    mov     x2, #2
    bl      new_table
    stp     x0, x1, [x19, #T_VOCAB]
    mov     x21, x0
    mov     x22, x1
    ldr     x23, [x19, #T_TOKENS]
    mov     x24, #0
1:  ldp     x1, x2, [x23], #16
    bl      hash_string
2:  and     x9, x9, x22
    ldr     w10, [x21, x9, lsl #2]
    tbnz    w10, #31, 3f
    add     x9, x9, #1
    b       2b
3:  str     w24, [x21, x9, lsl #2]
    add     x24, x24, #1
    cmp     x24, x20
    b.lo    1b

    ldr     x20, [x19, #T_N_MERGES]
    cbz     x20, 10f
    mov     x0, x19
    bl      _merge_table                    // merge.c

    // The vocabulary writes byte b as the character b when printable, else as the next one from 256
10: ldr     x9, [x19, #T_BYTE_SETUP]
    cbz     x9, 105f
    blr     x9
    add     sp, sp, #16
    EPILOGUE
105:
    mov     x20, #0
    mov     w21, #256
    ADDR    x22, _byte_of_char
    add     x23, x19, #T_BYTES
11: sub     w9, w20, #'!'
    cmp     w9, #('~' - '!')
    b.ls    12f
    cmp     w20, #0xa1
    b.lo    13f
    cmp     w20, #0xad
    b.eq    13f
12: mov     w9, w20
    b       14f
13: mov     w9, w21
    add     w21, w21, #1
14: strb    w20, [x22, x9]
    strb    w9, [sp]
    mov     x2, #1
    cmp     w9, #0x80
    b.lo    15f
    lsr     w10, w9, #6
    orr     w10, w10, #0xc0
    and     w9, w9, #0x3f
    orr     w9, w9, #0x80
    strb    w10, [sp]
    strb    w9, [sp, #1]
    mov     x2, #2
15: mov     x0, x19
    mov     x1, sp
    bl      _token_id
    tbz     w0, #31, 16f
    sub     w9, w20, #' '
    cmp     w9, #('~' - ' ')
    mov     x1, x20
    FAIL_IF ls, "byte %lld is not in the vocabulary"
    mov     w0, #0                          // small models leave out control characters and bytes that UTF-8 never has
16: str     w0, [x23, x20, lsl #2]
    add     x20, x20, #1
    cmp     x20, #256
    b.lo    11b
    add     sp, sp, #16
    EPILOGUE

.p2align 4
hash_string:
    HASH_BYTES
    ret

// ---------------------------------------------------------------- characters

// Class of code point w0 >= 0x80. Unicode categories come from CoreFoundation.
.p2align 4
unicode_class:
    cmp     w0, #0x85
    b.eq    1f
    cmp     w0, #0xa0
    b.eq    1f
    mov     w9, #0x1680
    cmp     w0, w9
    b.eq    1f
    sub     w9, w0, #0x2000
    cmp     w9, #0x0a
    b.ls    1f
    cmp     w9, #0x28
    b.eq    1f
    cmp     w9, #0x29
    b.eq    1f
    cmp     w9, #0x2f
    b.eq    1f
    cmp     w9, #0x5f
    b.eq    1f
    cmp     w0, #3, lsl #12
    b.eq    1f
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    ldr     w20, [x19, #T_MARKS]
    mov     w19, w0
.macro MEMBER set                           // sets: 5 = L + M, 8 = M, 10 = L + M + N
    mov     x0, #\set
    bl      _CFCharacterSetGetPredefined
    mov     w1, w19
    bl      _CFCharacterSetIsLongCharacterMember
.endm
    cbnz    w20, 2f
    MEMBER  8
    mov     w9, #OTHER
    cbnz    w0, 3f
2:  MEMBER  5
    mov     w9, #LETTER
    cbnz    w0, 3f
    MEMBER  10
    cmp     w0, #0
    mov     w9, #NUMBER
    csel    w9, w9, wzr, ne
3:  mov     w0, w9
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
1:  mov     w0, #SPACE
    ret

// Decodes the x21 bytes at x20 into code points x23, offsets x24, classes x25. Returns the count,
// with class END after it. An invalid byte is a symbol of its own. Uses x26-x28.
.p2align 4
decode_utf8:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x26, #0                         // byte
    mov     x27, #0                         // character
1:  sub     x9, x21, x26
    cmp     x9, #16
    b.lo    2f
    ldr     q0, [x20, x26]
    umaxv   b1, v0.16b
    fmov    w9, s1
    tbnz    w9, #7, 2f
    ADDR    x9, ascii_class                 // 16 ASCII characters
    ld1     {v16.16b-v19.16b}, [x9], #64
    ld1     {v20.16b-v23.16b}, [x9], #64
    ldr     q24, [x9]
    movi    v2.16b, #64
    tbl     v1.16b, {v16.16b-v19.16b}, v0.16b
    sub     v2.16b, v0.16b, v2.16b
    tbx     v1.16b, {v20.16b-v23.16b}, v2.16b
    str     q1, [x25, x27]
    ushll   v2.8h, v0.8b, #0
    ushll2  v3.8h, v0.16b, #0
    ushll   v4.4s, v2.4h, #0
    ushll2  v5.4s, v2.8h, #0
    ushll   v6.4s, v3.4h, #0
    ushll2  v7.4s, v3.8h, #0
    add     x10, x23, x27, lsl #2
    stp     q4, q5, [x10]
    stp     q6, q7, [x10, #32]
    dup     v0.4s, w26
    movi    v25.4s, #4
    add     v0.4s, v0.4s, v24.4s
    add     v1.4s, v0.4s, v25.4s
    add     v2.4s, v1.4s, v25.4s
    add     v3.4s, v2.4s, v25.4s
    add     x10, x24, x27, lsl #2
    stp     q0, q1, [x10]
    stp     q2, q3, [x10, #32]
    add     x26, x26, #16
    add     x27, x27, #16
    b       1b

2:  cmp     x26, x21
    b.hs    9f
    str     w26, [x24, x27, lsl #2]
    ldrb    w0, [x20, x26]
    tbnz    w0, #7, 3f
    add     x26, x26, #1
    ADDR    x9, ascii_class
    ldrb    w9, [x9, x0]
    b       8f
3:  mvn     w9, w0                          // leading ones = bytes in the sequence
    lsl     w9, w9, #24
    clz     w9, w9
    sub     w10, w9, #2
    cmp     w10, #2
    b.hi    6f
    add     x11, x26, x9
    cmp     x11, x21
    b.hi    6f
    mov     w12, #0x7f
    lsr     w12, w12, w9
    and     w0, w0, w12
    add     x10, x26, #1
4:  ldrb    w12, [x20, x10]
    lsr     w13, w12, #6
    cmp     w13, #2
    b.ne    6f
    and     w12, w12, #0x3f
    orr     w0, w12, w0, lsl #6
    add     x10, x10, #1
    cmp     x10, x11
    b.lo    4b
    mov     x26, x11
    b       7f
6:  add     x26, x26, #1
    mov     w0, #0xfffd
7:  mov     w28, w0
    mov     w9, #OTHER
    cmp     w0, #0x80                       // an overlong form can decode to ASCII
    b.lo    75f
    bl      unicode_class
    mov     w9, w0
75: mov     w0, w28
8:  str     w0, [x23, x27, lsl #2]
    strb    w9, [x25, x27]
    add     x27, x27, #1
    b       1b
9:  str     w21, [x24, x27, lsl #2]
    str     wzr, [x23, x27, lsl #2]
    mov     w9, #END
    strb    w9, [x25, x27]
    mov     x0, x27
    ldp     x29, x30, [sp], #16
    ret

// Characters in the word that starts at x0 (code points), x1 (classes); at least 1. Leaf.
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]*
//   | \s*[\r\n]+ | \s+(?!\S) | \s+
.p2align 4
next_word:
    ldr     w2, [x0]
    ldrb    w3, [x1]
    cmp     w2, #0x27                       // '
    b.ne    3f
    ldrb    w4, [x1, #1]
    cmp     w4, #END
    b.eq    3f
    ldr     w4, [x0, #4]
    mov     w6, #0x17f                      // the long s case-folds to s
    cmp     w4, w6
    mov     w6, #'s'
    csel    w4, w6, w4, eq
    orr     w6, w4, #0x20
    cmp     w4, #0x80
    csel    w4, w6, w4, lo
    cmp     w4, #'s'
    b.eq    2f
    cmp     w4, #'t'
    b.eq    2f
    cmp     w4, #'m'
    b.eq    2f
    cmp     w4, #'d'
    b.eq    2f
    ldrb    w5, [x1, #2]
    cmp     w5, #END
    b.eq    3f
    ldr     w5, [x0, #8]
    orr     w6, w5, #0x20
    cmp     w5, #0x80
    csel    w5, w6, w5, lo
    orr     w4, w5, w4, lsl #16
    movz    w6, #'r', lsl #16
    movk    w6, #'e'
    cmp     w4, w6
    movz    w6, #'v', lsl #16
    movk    w6, #'e'
    ccmp    w4, w6, #4, ne
    movz    w6, #'l', lsl #16
    movk    w6, #'l'
    ccmp    w4, w6, #4, ne
    b.ne    3f
    mov     x0, #3
    ret
2:  mov     x0, #2
    ret

3:  mov     x5, #1                          // letters, after at most one other character
    cmp     w3, #LETTER
    b.eq    4f
    cmp     w3, #OTHER
    ccmp    w3, #SPACE, #4, ne
    b.ne    5f
    ldrb    w4, [x1, #1]
    cmp     w4, #LETTER
    b.ne    5f
4:  ldrb    w4, [x1, x5]
    cmp     w4, #LETTER
    b.ne    12f
    add     x5, x5, #1
    b       4b
5:  cmp     w3, #NUMBER
    b.eq    12f

    cmp     w2, #' '                        // symbols, after an optional space
    cset    x5, eq
    ldrb    w4, [x1, x5]
    cmp     w4, #OTHER
    b.ne    8f
6:  add     x5, x5, #1
    ldrb    w4, [x1, x5]
    cmp     w4, #OTHER
    b.eq    6b
7:  cmp     w4, #NEWLINE
    b.ne    12f
    add     x5, x5, #1
    ldrb    w4, [x1, x5]
    b       7b

8:  mov     x5, #0                          // white space: up to the last newline if there is one
    mov     x6, #0
9:  ldrb    w4, [x1, x5]
    sub     w7, w4, #SPACE
    cmp     w7, #1
    b.hi    10f
    add     x5, x5, #1
    cmp     w4, #NEWLINE
    csel    x6, x5, x6, eq
    b       9b
10: cbnz    x6, 11f
    cmp     w4, #END                        // else leave one space to the word that follows
    b.eq    12f
    cmp     x5, #1
    b.eq    12f
    sub     x5, x5, #1
    b       12f
11: mov     x5, x6
12: mov     x0, x5
    ret

// ---------------------------------------------------------------- merging

// Rank of the pair at index x9 (kept) of the ids x22 into the ranks x26. Uses x0-x8.
.macro RANK_PAIR
    add     x0, x22, x9, lsl #2
    ldp     w0, w1, [x0]
    bl      find_merge
    mov     w3, #-1
    cbz     x2, 88f
    ldr     w3, [x2, #8]
88: str     w3, [x26, x9, lsl #2]
.endm

// Tokens of the x1 bytes at x0, written to x22: lowest rank first, leftmost first. Returns the count.
.p2align 4
bpe:
    add     x9, x19, #T_BYTES
    mov     x10, #0
1:  ldrb    w11, [x0, x10]
    ldr     w11, [x9, x11, lsl #2]
    str     w11, [x22, x10, lsl #2]
    add     x10, x10, #1
    cmp     x10, x1
    b.lo    1b
// Merges the x1 token ids already at x22 (x19 = tokenizer, x26 = ranks scratch). Returns new count.
.p2align 4
bpe_merge:
    cmp     x1, #128                        // a round costs a pass over all pairs: long runs go to a heap
    b.hs    10f
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x27, x28, [sp, #16]
    mov     x27, x1                         // tokens
    mov     x9, #0
2:  add     x10, x9, #1
    cmp     x10, x27
    b.hs    3f
    RANK_PAIR
    add     x9, x9, #1
    b       2b

3:  subs    x10, x27, #1                    // pairs
    b.eq    9f
    mvni    v0.4s, #0
    add     x11, x26, x10, lsl #2
    str     q0, [x11]                       // padding for the vector loop
    mov     x11, x26
    mov     x12, x10
4:  ldr     q1, [x11], #16
    umin    v0.4s, v0.4s, v1.4s
    subs    x12, x12, #4
    b.hi    4b
    uminv   s0, v0.4s
    fmov    w11, s0
    cmn     w11, #1
    b.eq    9f                              // nothing left to merge
    mov     x28, #0
5:  ldr     w12, [x26, x28, lsl #2]
    cmp     w12, w11
    b.eq    6f
    add     x28, x28, #1
    b       5b
6:  add     x9, x22, x28, lsl #2
    ldp     w0, w1, [x9]
    bl      find_merge
    ldr     w0, [x2, #12]
    str     w0, [x22, x28, lsl #2]
    add     x0, x22, x28, lsl #2            // close the gap in both arrays
    add     x0, x0, #4
    add     x1, x0, #4
    sub     x2, x27, x28
    sub     x2, x2, #2
    lsl     x2, x2, #2
    bl      _memmove
    add     x0, x26, x28, lsl #2
    add     x1, x0, #4
    sub     x2, x27, x28
    sub     x2, x2, #2
    lsl     x2, x2, #2
    bl      _memmove
    sub     x27, x27, #1
    cbz     x28, 7f                         // the two pairs around the new token
    sub     x9, x28, #1
    RANK_PAIR
7:  add     x10, x28, #1
    cmp     x10, x27
    b.hs    3b
    mov     x9, x28
    RANK_PAIR
    b       3b
9:  mov     x0, x27
    ldp     x27, x28, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
10: mov     x2, x1
    mov     x0, x19
    mov     x1, x22
    b       _merge_long                     // merge.c

// int64_t tokenize(const tokenizer *t, const char *text, size_t len, int32_t *out): out holds len ids
FUNC tokenize
    ldr     x9, [x0, #T_TOKENIZE]
    cbz     x9, 0f
    br      x9
0:  PROLOGUE
    sub     sp, sp, #32
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    str     x3, [sp]
    add     x25, x21, #32                   // room for whole vectors past the end
    lsl     x0, x25, #4
    bl      _malloc
    cmp     x0, #0
    FAIL_IF eq, "out of memory"
    str     x0, [sp, #8]
    mov     x23, x0                         // code points
    add     x24, x23, x25, lsl #2           // offsets
    add     x26, x24, x25, lsl #2           // ranks
    str     x26, [sp, #16]
    add     x25, x26, x25, lsl #2           // classes
    bl      decode_utf8
    ldr     x26, [sp, #16]
    mov     x27, x0
    mov     x28, #0
    ldr     w0, [x19, #T_MARKS]
    cmp     w0, #1
    b.ls    1f
    mov     x1, x23                         // a rule of split.c: the classes become marks at the start of the words
    mov     x2, x27
    mov     x3, x25
    bl      _split_words
1:  cmp     x28, x27
    b.hs    2f
    ldr     w9, [x19, #T_MARKS]
    cmp     w9, #1
    b.ls    12f
    add     x9, x25, x28
    mov     x0, #0
11: add     x0, x0, #1
    ldrb    w10, [x9, x0]
    cbz     w10, 11b
    b       13f
12: add     x0, x23, x28, lsl #2
    add     x1, x25, x28
    bl      next_word
13: ldr     w9, [x24, x28, lsl #2]
    add     x28, x28, x0
    ldr     w10, [x24, x28, lsl #2]
    add     x0, x20, x9
    sub     x1, x10, x9
    ldr     w9, [x19, #T_WHOLE]
    cbz     w9, 14f
    stp     x0, x1, [sp, #16]
    mov     x2, x1
    mov     x1, x0
    mov     x0, x19
    bl      _split_whole
    str     w0, [x22]
    mov     w9, w0
    ldp     x0, x1, [sp, #16]
    tbnz    w9, #31, 14f
    add     x22, x22, #4
    b       1b
14: bl      bpe
    add     x22, x22, x0, lsl #2
    b       1b
2:  ldr     x0, [sp, #8]
    bl      _free
    ldr     x9, [sp]
    sub     x0, x22, x9
    asr     x0, x0, #2
    add     sp, sp, #32
    EPILOGUE

// size_t detokenize(const tokenizer *t, int32_t id, char *out, size_t cap): raw bytes, may split UTF-8
FUNC detokenize
    ldr     x9, [x0, #T_DETOKENIZE]
    cbz     x9, 0f
    br      x9
0:  ldr     x10, [x0, #T_TYPES]
    mov     w9, #1                          // 1 = normal; special tokens are stored as plain text
    cbz     x10, 05f                        // a file without types
    ldr     w9, [x10, w1, sxtw #2]
05:
    ldr     x10, [x0, #T_TOKENS]
    add     x10, x10, w1, sxtw #4
    ldp     x10, x11, [x10]
    add     x11, x10, x11
    mov     x0, #0
    ADDR    x12, _byte_of_char
1:  cmp     x10, x11
    ccmp    x0, x3, #2, lo
    b.hs    3f
    ldrb    w13, [x10], #1
    cmp     w9, #1
    b.ne    2f
    tbz     w13, #7, 15f
    cmp     x10, x11
    b.hs    3f
    ldrb    w14, [x10], #1
    and     w14, w14, #0x3f
    bfi     w14, w13, #6, #3
    mov     w13, w14
15: ldrb    w13, [x12, x13]
2:  strb    w13, [x2, x0]
    add     x0, x0, #1
    b       1b
3:  ret

// ---------------------------------------------------------------- SentencePiece BPE (Gemma 4, Llama, Mistral, Gemma 2/3)

#define TYPE_BYTE 6

.section __TEXT,__const
sp_space_mark: .byte 0xe2, 0x96, 0x81
sp_hex_digits: .ascii "0123456789ABCDEF"
sp_bos_gemma:  .ascii "<bos>"
sp_bos_llama:  .ascii "<s>"
.text

// void tokenizer_use_sp(tokenizer *t, int32_t add_space): installs SentencePiece hooks on t
FUNC tokenizer_use_sp
    str     w1, [x0, #T_ADD_SPACE]
    ADDR    x9, sp_byte_tokens
    ADDR    x10, sp_tokenize
    ADDR    x11, sp_detokenize
    str     x9, [x0, #T_BYTE_SETUP]
    str     x10, [x0, #T_TOKENIZE]
    str     x11, [x0, #T_DETOKENIZE]
    ret

// Hook byte_setup: fills byte_token[0..255] with <0x00>..<0xFF> and ensures T_BOS is populated if present.
.p2align 4
sp_byte_tokens:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x20, x21, [sp, #16]
    mov     x20, #0
1:  movz    w9, #0x303c                     // "<0x"
    movk    w9, #0x0078, lsl #16
    str     w9, [sp, #32]
    ADDR    x10, sp_hex_digits
    lsr     x11, x20, #4
    ldrb    w11, [x10, x11]
    strb    w11, [sp, #35]
    and     x11, x20, #15
    ldrb    w11, [x10, x11]
    strb    w11, [sp, #36]
    mov     w11, #'>'
    strb    w11, [sp, #37]
    mov     x0, x19
    add     x1, sp, #32
    mov     x2, #6
    bl      _token_id
    tbz     w0, #31, 2f
    strb    w20, [sp, #32]                  // Gemma 2 has the tab only as itself
    mov     x0, x19
    add     x1, sp, #32
    mov     x2, #1
    bl      _token_id
    cmp     w0, #0
    mov     x1, x20
    FAIL_IF lt, "byte %lld is not in the vocabulary"
2:
    add     x9, x19, #T_BYTES
    str     w0, [x9, x20, lsl #2]
    add     x20, x20, #1
    cmp     x20, #256
    b.lo    1b
    ldr     w9, [x19, #T_BOS]
    cbnz    w9, 3f
    mov     x0, x19
    ADDR    x1, sp_bos_gemma
    mov     x2, #5
    bl      _token_id
    cmp     w0, #0
    b.gt    2f
    mov     x0, x19
    ADDR    x1, sp_bos_llama
    mov     x2, #3
    bl      _token_id
    cmp     w0, #0
    b.le    3f
2:  str     w0, [x19, #T_BOS]
3:  ldp     x20, x21, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// SentencePiece tokenize (exact Gemma 4 behavior when add_space == 0; prepends space when add_space != 0)
.p2align 4
sp_tokenize:
    PROLOGUE
    sub     sp, sp, #32
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x23, x3
    str     x3, [sp]
    str     xzr, [sp, #16]                  // optional prefixed buffer to free
    ldr     w9, [x19, #T_ADD_SPACE]
    cbz     w9, 0f
    cbz     x21, 0f
    add     x0, x21, #1
    bl      _malloc
    cmp     x0, #0
    FAIL_IF eq, "out of memory"
    str     x0, [sp, #16]
    mov     w9, #' '
    strb    w9, [x0]
    add     x0, x0, #1
    mov     x1, x20
    mov     x2, x21
    bl      _memcpy
    ldr     x20, [sp, #16]
    add     x21, x21, #1
0:  add     x0, x21, #8
    lsl     x0, x0, #3
    bl      _malloc
    cmp     x0, #0
    FAIL_IF eq, "out of memory"
    str     x0, [sp, #8]
    mov     x22, x0
    add     x26, x21, #8
    add     x26, x22, x26, lsl #2
    mov     x24, #0
1:  cmp     x24, x21
    b.hs    9f
    ldrb    w9, [x20, x24]
    cmp     w9, #10
    cset    w28, eq
    mov     x25, x24
2:  add     x25, x25, #1
    cmp     x25, x21
    b.hs    3f
    ldrb    w9, [x20, x25]
    cmp     w9, #10
    cset    w9, eq
    cmp     w9, w28
    b.eq    2b
3:  cbz     w28, 4f
    mov     x0, x19
    add     x1, x20, x24
    sub     x2, x25, x24
    bl      _token_id
    tbnz    w0, #31, 4f
    str     w0, [x23], #4
    mov     x24, x25
    b       1b
4:  mov     x27, #0
5:  ldrb    w9, [x20, x24]
    mov     x28, #1
    cmp     w9, #0xc0
    b.lo    6f
    mov     x28, #2
    cmp     w9, #0xe0
    b.lo    6f
    mov     x28, #3
    cmp     w9, #0xf0
    b.lo    6f
    mov     x28, #4
6:  sub     x10, x25, x24
    cmp     x28, x10
    csel    x28, x28, x10, lo
    mov     x0, x19
    add     x1, x20, x24
    mov     x2, x28
    cmp     w9, #' '
    b.ne    7f
    ADDR    x1, sp_space_mark
    mov     x2, #3
7:  bl      _token_id
    orr     w9, w24, #0x80000000
    cmp     w0, #0
    csel    w0, w9, w0, lt
    str     w0, [x22, x27, lsl #2]
    add     x27, x27, #1
    add     x24, x24, x28
    cmp     x24, x25
    b.lo    5b
    mov     x1, x27
    ldr     x9, [x19, #T_N_MERGES]
    cbnz    x9, 75f
    ldr     x9, [x19, #T_SCORES]
    cbz     x9, 76f
    mov     x0, x19                         // by score, as Llama 2 and Mistral: merge.c
    mov     x1, x22
    mov     x2, x27
    bl      _merge_by_score
    b       77f
75: bl      bpe_merge
    b       77f
76: mov     x0, x27
77: mov     x9, x22
8:  ldr     w10, [x9], #4
    tbnz    w10, #31, 82f
    str     w10, [x23], #4
81: subs    x0, x0, #1
    b.ne    8b
    b       1b
82: and     x10, x10, #0x7fffffff           // an unknown character, byte by byte: as many as at 5, so that
    add     x12, x19, #T_BYTES              // stray continuation bytes are written once and out holds them
    ldrb    w11, [x20, x10]
    add     x13, x10, #1
    cmp     w11, #0xc0
    cinc    x13, x13, hs
    cmp     w11, #0xe0
    cinc    x13, x13, hs
    cmp     w11, #0xf0
    cinc    x13, x13, hs
    cmp     x13, x25
    csel    x13, x13, x25, lo
83: ldrb    w11, [x20, x10]
    ldr     w11, [x12, x11, lsl #2]
    str     w11, [x23], #4
    add     x10, x10, #1
    cmp     x10, x13
    b.lo    83b
    b       81b
9:  ldr     x0, [sp, #8]
    bl      _free
    ldr     x0, [sp, #16]
    cbz     x0, 95f
    bl      _free
95: ldr     x9, [sp]
    sub     x0, x23, x9
    asr     x0, x0, #2
    add     sp, sp, #32
    EPILOGUE

// SentencePiece detokenize
.p2align 4
sp_detokenize:
    ldr     x9, [x0, #T_TYPES]
    cbz     x9, 3f
    ldr     w9, [x9, w1, sxtw #2]
    ldr     x10, [x0, #T_TOKENS]
    add     x10, x10, w1, sxtw #4
    ldp     x10, x11, [x10]
    mov     x0, #0
    cmp     w9, #TYPE_BYTE
    ccmp    x11, #6, #0, eq
    b.ne    35f
    cbz     x3, 9f
    ldrb    w12, [x10, #3]                  // <0xXX>
    ldrb    w13, [x10, #4]
.macro SP_HEX r
    sub     w14, \r, #('A' - 10)
    sub     \r, \r, #'0'
    cmp     \r, #9
    csel    \r, w14, \r, hi
.endm
    SP_HEX  w12
    SP_HEX  w13
    orr     w12, w13, w12, lsl #4
    strb    w12, [x2]
    mov     x0, #1
    ret
3:  ldr     x10, [x0, #T_TOKENS]
    add     x10, x10, w1, sxtw #4
    ldp     x10, x11, [x10]
    mov     x0, #0
35: add     x11, x10, x11
4:  cmp     x10, x11
    ccmp    x0, x3, #2, lo
    b.hs    9f
    ldrb    w13, [x10], #1
    cmp     w13, #0xe2
    b.ne    5f
    sub     x14, x11, x10
    cmp     x14, #2
    b.lo    5f
    ldrh    w14, [x10]
    mov     w15, #0x8196
    cmp     w14, w15
    b.ne    5f
    add     x10, x10, #2
    mov     w13, #' '
5:  strb    w13, [x2, x0]
    add     x0, x0, #1
    b       4b
9:  ret
