// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// A prompt on both sides at once: the GPU computes some tokens, the CPU those that follow, one layer behind. What a token needs from
// the ones before it, the KV cache and the recurrent state of its layer, is in memory that both see. So the two meet once per layer.
#pragma once
#define WAVE_ON      0          // struct wave: a prompt is being shared
#define WAVE_AHEAD   8          // the event that the GPU signals and its value before the first layer; + l: l layers are done
#define WAVE_BEHIND  24         // the event of the CPU, and that value for the tokens before those of the GPU, or 0
#ifndef __ASSEMBLER__
#include <stddef.h>
#include <stdint.h>
typedef struct { int64_t on; void *ahead; uint64_t ahead_from; void *behind; uint64_t behind_from; } wave_state;
_Static_assert(offsetof(wave_state, ahead) == WAVE_AHEAD && offsetof(wave_state, behind) == WAVE_BEHIND, "wave");
extern wave_state wave;
void wave_layer(int64_t layer);     // from model_pass, on every thread, before a layer
void wave_idle(void);               // from model_forward_gpu, before the logits
#endif
