#include "arch.h"
static void load(arch *a) { bare_fail("%s is not written yet", (int64_t)a->name, 0); }
static void pass(actx *c) { a_output(c); }
const archdef arch_decide = {" ", load, pass, NULL};
