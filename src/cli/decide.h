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
