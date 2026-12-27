// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
#include "arch.h"
static void load(arch *a) { bare_fail("%s is not written yet", (int64_t)a->name, 0); }
static void pass(actx *c) { a_output(c); }
const archdef arch_decide = {" ", load, pass, NULL};
