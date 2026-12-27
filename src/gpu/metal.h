// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// What the Metal encoder shares: the state block and the selectors of metal.S.
#pragma once
#include "asm.h"
#include "kernels.h"

// Fields of the static state block
#define G_ARGS     0          // struct Args of gpu.metal: 10 addresses, 8 ints
#define G_INTS     80
#define ARGS_SIZE  112
#define G_DEVICE   112
#define G_QUEUE    120
#define G_ARENA    128           // cpu address of the G8 weights (or in-place arena)
#define G_ARENA_G  136           // gpu address
#define G_LAYERS   144           // layer table holding gpu addresses
#define G_X        152           // cpu address of the residual stream
#define G_XG       160           // gpu addresses from here on
#define G_YG       168
#define G_HG       176
#define G_AG       184
#define G_BG       192
#define G_QHG      200
#define G_ROPEG    208
#define G_KCG      216
#define G_VCG      224
#define G_SCREENG  232
#define G_LOGITSG  240
#define G_OUTNORMG 248
#define G_ERROR    256
#define G_BUFS     264          // up to 16 buffers for useResources (128 bytes)
#define G_SIZES    392          // two MTLSize (48 bytes)
#define G_SELS     440          // 26 selectors (208 bytes)
#define G_LIBRARY  648
#define G_AHEAD    656          // command buffer of the next token, encoded during the last one, or 0
#define G_AHEAD_AT 664          // its position
#define G_EVENT    672          // MTLSharedEvent for hybrid GPU+CPU co-execution
#define G_OWN      680          // 256 bytes for metal_pass.S
#define G_SIZE     1024

#define S_QUEUE 0
#define S_LIBRARY 1
#define S_FUNCTION 2
#define S_PIPELINE 3
#define S_STRING 4
#define S_BUFFER 5
#define S_WRAP 6
#define S_CONTENTS 7
#define S_ADDRESS 8
#define S_CMDBUF 9
#define S_ENCODER 10
#define S_USE 11
#define S_SETPIPE 12
#define S_SETBYTES 13
#define S_SETMEM 14
#define S_DISPATCH 15
#define S_BARRIER 16
#define S_END 17
#define S_COMMIT 18
#define S_WAIT 19
#define S_STATUS 20
#define S_SHARED_EVENT 21
#define S_SIG_EVENT 22
#define S_WAIT_EVENT 23
#define S_GET_SIG 24
#define S_SET_SIG 25
#define N_SELS 26

.macro MSG sel                              // x0 = receiver, x2... = arguments, x19 = state
    ldr     x1, [x19, #(G_SELS + 8 * \sel)]
    bl      _objc_msgSend
.endm
