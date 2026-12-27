// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Exact Self-Speculative Decoding (--spec) using Bandwidth-Optimized OLR-W2 v2:
//   - Self-draft: y = P_i8^T * alpha_eff + W2_g128 * r (2.125 bpw, non-temporal ldnp NEON,
//     all P+E cores with dynamic work-stealing spin-barrier pool, zero extra model)
//   - Target verify: exact batched forward (D + 1 tokens) + exact Leviathan/Chen rejection
//     sampling (KL = 0; bit-for-bit exact in greedy --temp 0; exact distribution for --temp > 0)
#ifndef SPEC_H
#define SPEC_H

#include "model.h"

#define OLR_K_MAX       32     // max orthonormal basis vectors per subspace
#define SPEC_DRAFT_MAX  15     // max draft tokens per verify step (verify batch <= 16)

typedef struct spec_ctx spec_ctx;

// Initialize speculative engine: external draft_model_path (when non-NULL) or OLR-W2 / GPU self-draft.
spec_ctx *spec_init_ex(engine *e, int use_gpu, int draft_len, int top_m, const char *draft_model_path);
spec_ctx *spec_init(engine *e, int use_gpu, int draft_len, int top_m);

// Free all memory and stop draft worker threads.
void spec_free(spec_ctx *sc);

// Build initial orthonormal (Q_k, P_k) subspace from the last min(n, OLR_K_MAX) prompt tokens
// in a read-only pass over the already-populated KV cache (zero mutation of target KV/GDN/logits).
void spec_calibrate(spec_ctx *sc, const int32_t *tokens, int64_t n);

// Optional warmup for external draft model (calibrates CPU E-core helpers & wires pages).
void spec_warmup(spec_ctx *sc);

// Exact multi-token logits extraction on CPU (identical WANT_TOP semantics to bare_finish + softcap).
void spec_logits(engine *e, const float *x);

// Run one exact self-speculative step starting from `cur_tok` at position `pos`:
//   - Drafts up to D tokens using OLR-W2 v2 on all P+E cores
//   - Verifies batch [cur_tok, draft[0..D-1]] with exact target backend
//   - Performs exact greedy or Leviathan/Chen stochastic rejection sampling (+ bonus token)
// Writes 1 .. D+1 accepted tokens into `out_toks` (updates `seen`, `used`, `hist`, `n_seen`, `n_hist`),
// stopping early if a token hits `stop[]` or `max_emit` is reached.
// Returns the number of newly emitted tokens (`>= 1`, unless immediate stop token on first emission -> 0).
// Sets `*hit_stop = 1` if generation should stop due to a stop token.
int spec_step(spec_ctx *sc, int32_t cur_tok, int64_t pos, int max_emit,
              const sampling *how, const uint8_t *stop,
              uint8_t *used, int32_t *seen, int64_t *n_seen,
              int32_t *hist, int64_t *n_hist, int64_t hist_cap,
              uint32_t *pen_mark, uint32_t *pen_stamp, int use_pen,
              float (*rng_fn)(void),
              int32_t *out_toks, int *hit_stop);

// Name of active self-draft backend ("GPU" or "OLR-W2").
const char *spec_mode_name(const spec_ctx *sc);

// Print self-speculative telemetry summary (acceptance rate, mean tokens/verify, breakdown).
void spec_stats(const spec_ctx *sc, double *pack_ms, int64_t *drafted, int64_t *accepted,
                int64_t *verifies, int64_t *emitted, double *draft_ms, double *verify_ms);

#endif
