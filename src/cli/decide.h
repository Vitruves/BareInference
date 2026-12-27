// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Decision models: one pass over a state and a question gives the probability of every option. decide.c
#pragma once
#include "session.h"
#include "sjson.h"

typedef struct decider decider;
typedef struct { int64_t tokens, evaluated, questions; double seconds; } decide_stats;

decider *decide_open(bare_session *s, const char *path);        // NULL when the model does not make decisions
const char *decide_kind(const decider *d);
// The answers to a request in the form of POST /v1/systemone, appended to out. 0, or -1 with the reason in err.
int decide_answer(decider *d, const sjson *body, jbuf *out, decide_stats *st, char err[256]);
