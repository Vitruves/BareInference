// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
#pragma once
// Kernels: 64 numbers per family, for the formats (TYPE_*) or variants it exists in. The names are in metal.S.
#define P_MV             0      // one token
#define P_MM             64     // tiles of 32 tokens
#define P_MM16           128    // of 16
#define P_FEW            192    // 2 to 8 tokens
#define P_ATTEND         256    // + 4 x vectors per lane + heads together
#define P_ATTEND_CAP     320    // the same with capped scores
#define P_ATTEND_PROMPT  384    // + H / 16 for heads of H values, + 1 with capped scores
#define P_ATTEND_JOIN    448
#define P_RESIDUAL       512    // one token, products merged with something else
#define P_SILU           576
#define P_GELU           640
#define P_PROJECT1       704    // heads of 128 values
#define P_PROJECT2       768    // of 256
#define P_PROJECT4       832    // of 512
#define P_SCREEN         896    // + bits
#define P_SCREENS        960
#define P_CLOSE          1024
#define P_ADD_BIAS       1088
#define P_GATE           1152
#define P_SPLIT          1216
#define P_ZERO           1280
#define P_GATE_PLE       1344
#define P_PLE            1408
#define P_PLE_ONE        1472
#define P_CONVOLVE       1536
#define P_CONVOLVE_KEEP  1600
#define P_DELTA_GATES    1664
#define P_DELTA          1728
#define P_DELTA_OUT      1792
#define P_MVN            1856   // 2 to 8 tokens, row formats
#define P_MM64           1920   // tiles of 64, for MM64_FORMATS
#define P_FAMILIES       31
#define MM64_FORMATS     0x400637800    // a bit for each: Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_S, IQ2_S, TQ1_0
#define TYPE_G4          4      // the tiles of the --spec draft, a number ggml does not use
