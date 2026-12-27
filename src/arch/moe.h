// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Mixture of experts, for all architectures of this folder: moe.c
#pragma once
#include "arch.h"
#include "few.h"

enum { MOE_SOFTMAX = 1, MOE_SIGMOID = 2, MOE_SOFTMAX_CHOSEN = 3, MOE_SQRT_SOFTPLUS = 4 };      // the numbers of <arch>.expert_gating_func
enum { MOE_OAI = 32 };                      // one more activation: the GLU of gpt-oss, x sigmoid(1.702 x) (up + 1) with x and up clamped to 7
typedef struct amoe {
    mat inp;                                // router: n_embd columns, n_exp rows
    const float *inp_b, *probs_b;           // bias of the router; bias for the choice only (exp_probs_b); or NULL
    mat gate, up, down;                     // all experts in one matrix each: rows = ff * n_exp (down: n_embd * n_exp). gate absent: no GLU
    mat sh_gate, sh_up, sh_down;            // the shared expert, or absent
    int64_t n_exp, used, ff, sh_ff;         // n_exp 0: only the shared expert, which is a plain feed-forward block
    int32_t act, gating, norm;              // A_SILU... or MOE_OAI; MOE_*; norm: weights of the chosen divided by their sum
    float scale;                            // of the weights, 0 = 1
    // more fields may follow: always initialize with {0} or designated initializers
    const float *route;                     // [n][n_embd] what the router reads, when it is not x
    int64_t route_s;                        // floats between its rows, 0: n_embd. Needed when the router has other columns than the model
    const float *gate_b, *up_b, *down_b;    // biases, laid out like the matrices, or NULL
    int64_t step;                           // rows of gate and up from one expert to the next, 0: ff. Both in one matrix: 2 ff
    int64_t groups, groups_used;            // the choice is made within the best groups of experts (by their two best); 0: none
    int32_t bias_on_logits;                 // probs_b is added to the logits instead of the probabilities
    int32_t by_logits;                      // the choice looks at the logits
    int32_t weigh_first;                    // the weights multiply the input of the experts instead of their output
    float norm_eps;                         // of norm: added to the sum
    const int32_t *fixed;                   // [n_vocab][used]: the experts of each token, so that the router only weighs them; or NULL
    int64_t dim;                            // columns of x and y when the experts are narrower than the model (between ffn_latent_down
                                            // and ffn_latent_up): route is needed, and the shared expert is left to the caller. 0: n_embd
    int32_t sh_inside;                      // unless this is set: the shared expert has dim columns too
    float clamp, sh_clamp;                  // GLU: act(gate) at most clamp, up within +- clamp; without gate: up at most clamp. 0: none
                                            // sh_clamp: the same of the shared expert
    int32_t clamp_first;                    // the gate is clamped before the activation instead
    float situ, situ_linear;                // GLU: k_situ with these instead of act; 0: none
    int64_t share;                          // so many neighbouring experts of the router are one of the matrices, 0: each its own
    int32_t none;                           // the last row of the router has no expert: a token that chooses it gets 0
    mat sh_inp;                             // one row: the shared expert is multiplied by sigmoid(sh_inp x), or absent
    const float *sh_x;                      // [n][n_embd] what the shared expert reads, when it is not x
    float eps;                              // of the RMSNorms that follow, each one absent when NULL:
    const float *exp_norm;                  // [n_exp][n_embd] of what each expert returns
    const float *exp_scale;                 // [n_embd] what each expert returns is multiplied by this before an RMSNorm without weights
    const float *sum_norm, *sh_norm;        // [n_embd] of the sum of the experts; of the shared expert
    // the choice of token t, for who wants to know: score [n_exp] (free to change) and the weights of the experts id [used]
    void (*told)(actx *c, int64_t t, float *score, const int32_t *id, const float *w, void *arg); void *arg;
    struct stream *live;                    // where its experts are when the model is larger than the memory, or NULL: stream.h
    int32_t gpu, exact;                     // batched Metal prompt kernels, exact Metal decode kernels
    const void *pool; size_t pool_bytes;    // expert weights or the streaming pool
    struct amoe *next; int32_t after;       // the layer after it; is there one before it
    int32_t decode_only;                    // prediction head at the end of the list, never part of a prompt
    int32_t few; mrows rows[3];             // 1: moe.S, 2: paired gates and ups, 4: overlap disk, 8: Metal decode
} amoe;
void a_moe_load(arch *a, amoe *m, int64_t il);      // the usual names and metadata; change the fields afterwards
void a_moe_few(arch *a);                            // when the model is loaded: which layers moe.S can compute
void a_moe_room(arch *a, const amoe *m);            // buffers for m: again after a change of n_exp, used, ff or sh_ff
// y[t] = experts(x[t]) + shared(x[t]); x and y [n][n_embd], x is normalized. Ends with a barrier.
// Without down (values made by experts) y is [n][A_STRIDE(ff)] and there is no shared expert.
void a_moe(actx *c, const amoe *m, const float *x, float *y);
int  a_moe_gpu(arch *a, amoe *const *list, int64_t n);      // after a_stream_open: gives the experts of long passes to the GPU, 0: it cannot have them
void a_moe_show(const float *at, int64_t floats);           // while the model is loaded, for that: the arrays that x and y of a_moe are in
// The same as a_moe for c->n tokens from `at` on, but the GPU goes on by itself until a_moe_take, which waits for the oldest. At most two
// are on their way. last: no more tokens of this pass for this layer. x and y belong to the whole pass. Only when m->gpu is set.
void a_moe_send(actx *c, const amoe *m, int64_t at, int last, const float *x, float *y);
void a_moe_take(actx *c);
// A pass of many tokens, layer by layer: the experts take all tokens at once, since each one is read and unpacked once for all that chose it.
// What is around them takes MAX_BATCH at a time, which is what the matrix unit and its buffers are made for.
typedef struct {
    void (*part)(actx *c, int64_t i, int64_t at);           // what follows the experts of layer i - 1, then what comes before those of layer i, for
                                            // the c->n tokens from `at` on, c->pos is that of the first. i = n_layer: only what follows
    const amoe *(*moe)(const arch *a, int64_t i);           // the experts of layer i; NULL when it has none, or part computes them
    const float *x; float *y;               // [a->batch][n_embd] of these experts
} along;
void a_long_load(arch *a);                                  // first thing in load: a->batch, from which the arrays get their size
void a_long_open(arch *a, int cut, const along *g);         // last thing in load. cut 0: this model needs passes of MAX_BATCH after all
void a_long(actx *c, const along *g);                       // all layers, without a_output
extern int a_moe_gpu_full;                 // exact Metal projections for every routed and shared expert
extern int a_moe_with_gpu;                  // Metal participates in this architecture
extern int a_moe_decode_gpu;                // Metal is available during generation
extern int a_moe_share;                     // and takes experts in this pass
