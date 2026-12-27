// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The architectures with several residual streams or a memory of layers: each has a file of its own.
#include "arch.h"
#include <stdio.h>

extern const archdef arch_qwen4, arch_nemochonk, arch_inkling2, arch_dsv4, arch_kimi, arch_manifold, arch_metis, arch_muse;
static const archdef *const defs[] = { &arch_qwen4, &arch_nemochonk, &arch_inkling2, &arch_dsv4, &arch_kimi, &arch_manifold, &arch_metis, &arch_muse };

static void load(arch *a) {
    char key[80];
    snprintf(key, sizeof key, " %s ", a->name);
    for (size_t i = 0; i < sizeof defs / sizeof *defs; i++) if (strstr(defs[i]->names, key)) { a->def = defs[i]; a->def->load(a); return; }
    bare_fail("%s is not written yet", (int64_t)a->name, 0);
}
const archdef arch_hyper = {" qwen4exp nemochonk inkling2 inkling2_loop hy_v4 hy_v4_flash xing4_0 glm5-next metis16 muse-spark deepseek4 deepseek41 kimi-k3 kimi-k31 ", load, NULL, NULL};
