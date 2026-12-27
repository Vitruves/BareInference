// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// What the loaders share: see gguf.S.
#pragma once
#ifdef __ASSEMBLER__
#include "asm.h"
#endif

#define GGUF_U32    4
#define GGUF_I32    5
#define GGUF_F32    6
#define GGUF_BOOL   7
#define GGUF_STRING 8
#define GGUF_ARRAY  9

#define TYPE_ANY    -1
#define TYPE_F32    0
#define TYPE_F16    1
#define TYPE_Q4_0   2
#define TYPE_Q4_1   3
#define TYPE_Q5_0   6
#define TYPE_Q5_1   7
#define TYPE_Q8_0   8
#define TYPE_Q8_1   9
#define TYPE_Q2_K   10
#define TYPE_Q3_K   11
#define TYPE_Q4_K   12
#define TYPE_Q5_K   13
#define TYPE_Q6_K   14
#define TYPE_Q8_K   15
#define TYPE_IQ2_XXS 16
#define TYPE_IQ2_XS 17
#define TYPE_IQ3_XXS 18
#define TYPE_IQ4_NL 20
#define TYPE_IQ3_S  21
#define TYPE_IQ2_S  22
#define TYPE_IQ4_XS 23
#define TYPE_BF16   30
#define TYPE_TQ1_0  34
#define TYPE_TQ2_0  35
#define TYPE_B4     36
#define TYPE_B8     37
#define TYPE_B4A    38
#define TYPE_MXFP4  39
#define TYPE_B2     40
#define TYPE_B3     41
#define TYPE_B4I    42
#define TYPE_B4M    43
#define TYPE_B5     44
#define TYPE_B6     45
#define TYPE_B16    46
#define TYPE_BP4    47
#define TYPE_BP4_H3 48
#define TYPE_BP4_H2 49
#define TYPE_VQ2    50
#define TYPE_VQ3    51
#define TYPE_B4S    52
#define TYPE_B4AS   53
#define TYPE_VQ2S   54
#define TYPE_VQ3S   55
#define TYPE_B12    56

// Locals of a loader, at x23.
// Room is reserved for up to 12 extra scalars (V_MORE) and 8 extra dimensions (D_MORE)
// so qwen3, qwen35, and gemma4 share the exact same frame layout.
#define V_ALIGN    0                        // metadata, in the order of the common scalar keys
#define V_LAYERS   8
#define V_CTX      16
#define V_EMBD     24
#define V_FF       32
#define V_HEAD     40
#define V_KV       48
#define V_KEY      56
#define V_EPS      64
#define V_ROPE     72
#define V_EOS      80
#define V_MORE     88                       // 12 architecture-specific scalars (96 bytes: 88..184)
#define V_STRINGS  184                      // bit per entry of string checks that matched
#define D_ONE      192                      // tensor dimensions, in the order of DIM_*
#define D_EMBD     200
#define D_Q        208
#define D_KV       216
#define D_FF       224
#define D_HEAD     232
#define D_VOCAB    240
#define D_MORE     248                      // 8 architecture-specific dimensions (64 bytes: 248..312)
#define V_PATH     312
#define V_NCTX     320
#define V_THREADS  328
#define V_FAST     336
#define V_NTENSORS 344
#define V_NKV      352
#define V_TENSORS  360
#define V_DATA     368
#define V_NTYPES   376
#define V_NAME     384                      // 64 bytes (384..448)
#define V_END      448                      // end of the mapped file
#define V_KEYS     456                      // {name, GGUF type}, ends with 0 (when V_KEYTAB == 0)
#define V_CHECKS   464                      // {name, required value} x 3 (when V_KEYTAB == 0)
#define V_KEYTAB   472                      // {name, GGUF type, frame_offset}, ends with 0 (optional)
#define V_STRTAB   480                      // {name, value_ptr_or_offset}, ends with 0 (when V_KEYTAB != 0)
#define V_BYTES    496

#define DIM_ONE  0
#define DIM_EMBD 1
#define DIM_Q    2
#define DIM_KV   3
#define DIM_FF   4
#define DIM_HEAD 5
#define DIM_VOCAB 6

#ifdef __ASSEMBLER__
.macro KEY_ENTRY name, type, offset
    .quad   \name
    .long   \type, \offset
.endm
.macro READ reg, size                       // little-endian integer
    mov     x0, #\size
    bl      _gguf_take
    ldr     \reg, [x0]
.endm
.macro RANGE value, low, high, multiple     // low <= value <= high, whole multiple (a power of two)
    sub     x9, \value, #\low
    mov     x10, #(\high - \low)
    cmp     x9, x10
    b.hi    bad_size
.if \multiple > 1
    tst     \value, #(\multiple - 1)
    b.ne    bad_size
.endif
.endm
#endif
