// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Unified model descriptor shared by load.c, chat.c, forward.S, and metal.S.
// One model module handles Qwen3, Qwen3.5, Gemma 4, and generic Llama/Qwen2/Mistral/Gemma2-3/Phi3
// GGUF files across all GGML quantization formats.
#ifndef MODEL_H
#define MODEL_H

#ifdef __ASSEMBLER__
#include "asm.h"
#else
#include "bare.h"
#endif

// Layer kinds
#define LAYER_ATTN    0
#define LAYER_GDN     1

// MLP activation kinds
#define ACT_SWIGLU    0
#define ACT_GEGLU     1

// RoPE conventions
#define ROPE_NEOX     0     // rotate_half: (x[i], x[i + rot/2])
#define ROPE_NORM     1     // interleaved: (x[2i], x[2i + 1])

// Per-layer flags (ML_FLAGS)
#define MLF_ATTN_GATE 1     // Q projection holds interleaved [head_dim Q, head_dim sigmoid-gate] (Qwen3.5)
#define MLF_V_NORM    2     // unit RMSNorm on V heads (Gemma 4)
#define MLF_K_IS_V    4     // V shares K weights (Gemma 4 global layers without attn_v)
#define MLF_HAS_POST  8     // post-attention / post-FFN RMSNorm before residual add (Gemma 2/3/4)

// Matrix slot indices in ML_TYPES (each entry holds the exact GGML type ID, zero-copy!)
#define MB_Q          0
#define MB_K          1
#define MB_V          2
#define MB_O          3
#define MB_GATE       4
#define MB_UP         5
#define MB_DOWN       6
#define MB_PLE_GATE   7     // also GDN ssm_beta
#define MB_PLE_PROJ   8

// Chat template kinds (M_CHAT_KIND)
#define CHAT_RAW      0
#define CHAT_QWEN3    1
#define CHAT_QWEN35   2
#define CHAT_GEMMA4   3
#define CHAT_GEMMA2   4
#define CHAT_LLAMA3   5
#define CHAT_MISTRAL  6
#define CHAT_CHATML   7
#define CHAT_PHI3     8
#define CHAT_FILE     9     // the template of the file

// struct mlayer (280 bytes; CPU holds CPU addresses, Metal keeps a parallel array with GPU addresses)
#define ML_ATTN_NORM  0
#define ML_Q          8
#define ML_K          16
#define ML_V          24
#define ML_O          32
#define ML_Q_NORM     40    // Q norm weight (ATTN) or ssm_conv1d (GDN)
#define ML_K_NORM     48    // K norm weight (ATTN) or ssm_dt.bias (GDN)
#define ML_ATTN_POST  56    // post_attention_norm (Gemma2/3/4), or NULL
#define ML_FFN_NORM   64
#define ML_GATE       72
#define ML_UP         80
#define ML_DOWN       88
#define ML_FFN_POST   96    // post_ffw_norm (Gemma2/3/4), or NULL
#define ML_PLE_GATE   104   // Gemma4 inp_gate (ATTN) or GDN ssm_beta (GDN)
#define ML_PLE_PROJ   112   // Gemma4 proj (ATTN)
#define ML_PLE_POST   120   // Gemma4 post_norm (ATTN) or GDN ssm_a (GDN)
#define ML_GDN_NORM   128   // GDN ssm_norm (GDN), or NULL
#define ML_Q_BIAS     136
#define ML_K_BIAS     144
#define ML_V_BIAS     152
#define ML_O_BIAS     160
#define ML_ROPE       168   // [ctx][rot_dim] (cos rot/2, sin rot/2)
#define ML_KC         176   // [n_kv][ring][head_dim] fp16
#define ML_VC         184   // [n_kv][ring][head_dim] fp16
#define ML_HEAD       192
#define ML_N_HEAD     200
#define ML_N_KV       208
#define ML_FF         216
#define ML_WINDOW     224
#define ML_RING       232
#define ML_ROT        240
#define ML_INDEX      248   // GDN layer index among GDN layers
#define ML_KIND       256   // int32
#define ML_OWN        260   // int32 (1 = owns KV cache, 0 = borrows)
#define ML_SCALE      264   // float layer_output_scale
#define ML_ATTN_SCALE 268   // float 1/sqrt(head_dim) or 1.0
#define ML_FLAGS      272   // uint32 MLF_*
#define ML_TYPES      276   // uint8[12] native GGML type per matrix (indexed by MB_*)
#define ML_SIZE       288

// struct model (at E_ARCH)
#define M_LAYERS        0
#define M_LAYERS4       8
#define M_LAYERS_R4     16
#define M_LAYERS_AMX    24
#define M_N_OWN         32
#define M_N_REC         40
#define M_GDN_KH        48
#define M_GDN_VH        56
#define M_GDN_CH        64
#define M_GDN_INNER     72
#define M_STATE         80
#define M_CONV          88
#define M_A             96
#define M_GB            104
#define M_NEXT          112
#define M_PLE           120
#define M_PLE_TOTAL     128
#define M_PLE_EMBD      136
#define M_PLE_EMBD_T    144
#define M_PLE_FILE      152
#define M_PLE_FILE_T    160
#define M_PLE_NORM      168
#define M_PLE_BUF       176
#define M_ONES          184
#define M_ROPE_MAIN     192
#define M_ROPE_SWA      200
#define M_ROPE_MAIN_SZ  208
#define M_ROPE_SWA_SZ   216
#define M_KV            224
#define M_KV_BYTES      232
#define M_QMAX          240
#define M_FILE          248
#define M_FILE_SZ       256
#define M_LO            264
#define M_HI            272
#define M_ARENA         280
#define M_ARENA_SZ      288
#define M_RMS_EPS       296
#define M_EMBD_SCALE    300
#define M_PLE_A         304
#define M_PLE_B         308
#define M_CAP           312
#define M_ATTN_CAP      316
#define M_ACT           320
#define M_ROPE_TYPE     324
#define M_SCREEN_BITS   328
#define M_ALL_Q8        332
#define M_FAST_Q8       336
#define M_GEMMA_FUSED   340
#define M_EMPTY_THOUGHT 344
#define M_ADD_BOS       348
#define M_ARCH_NAME     352   // char[32]
#define M_CHAT_KIND     384
#define M_TEMP          388
#define M_TOP_P         392
#define M_TOP_K         396
#define M_PRESENCE      400
#define M_THINK_TEMP    404
#define M_THINK_TOP_P   408
#define M_THINK_TOP_K   412
#define M_THINK_PRES    416
#define M_XACT          424   // float* [MAX_BATCH][width] exact FP32 activations for native non-Q8/Q4 matmuls
#define M_ALL_B8        456   // int32: 1 when all layer matrices are already TYPE_B8 (G8) on disk (zero-copy GPU!)
#define M_IS_BARE       460   // int32: 0 = GGUF, 1 = .bare
#define M_HAS_F32       464   // int32: 1 when a layer matrix is TYPE_F32: the AMX engine multiplies it with M_XACT
#define M_NO_LO         468   // int32: 1 when no layer matrix needs 15-bit lo halves (skip lo in n==1 quant)
#define M_EXT           472   // struct arch *, or NULL
#define M_SIZE          488

// GDN constants
#define GDN_DIM         128
#define GDN_STATE       65536

#ifndef __ASSEMBLER__
typedef struct mlayer {
    const float *attn_norm;
    const uint8_t *q, *k, *v, *o;
    const float *q_norm, *k_norm, *attn_post, *ffn_norm;
    const uint8_t *gate, *up, *down;
    const float *ffn_post;
    const uint8_t *ple_gate, *ple_proj;
    const float *ple_post, *gdn_norm;
    const float *q_bias, *k_bias, *v_bias, *o_bias;
    const float *rope;
    __fp16 *kc, *vc;
    int64_t head, n_head, n_kv, ff, window, ring, rot, index;
    int32_t kind, own;
    float scale, attn_scale;
    uint32_t flags;
    uint8_t types[12];
} mlayer;

typedef struct model {
    mlayer *layers;
    mlayer *layers4;
    mlayer *layers_r4;
    mlayer *layers_amx;
    int64_t n_own, n_rec, gdn_kh, gdn_vh, gdn_ch, gdn_inner;
    float *state, *conv, *a, *gb;
    int64_t next;
    int64_t ple, ple_total;
    const uint8_t *ple_embd; int64_t ple_embd_t;
    const uint8_t *ple_file; int64_t ple_file_t;
    const float *ple_norm;
    float *ple_buf;
    const float *ones;
    float *rope_main, *rope_swa;
    int64_t rope_main_sz, rope_swa_sz;
    __fp16 *kv;
    int64_t kv_bytes, qmax;
    const uint8_t *file;
    int64_t file_sz;
    const uint8_t *lo, *hi;
    uint8_t *arena;
    int64_t arena_sz;
    float rms_eps, embd_scale, ple_a, ple_b, cap, attn_cap;
    int32_t act, rope_type, screen_bits, all_q8, fast_q8, gemma_fused, empty_thought, add_bos;
    char arch_name[32];
    int32_t chat_kind;
    float temp, top_p; int32_t top_k; float presence;
    float think_temp, think_top_p; int32_t think_top_k; float think_pres;
    float *xact;
    void *dir;                                      // the tensor directory, for model_pack
    const char *chat_tpl;                           // tokenizer.chat_template inside mmapped GGUF, or NULL
    size_t chat_tpl_len;
    int32_t all_b8, is_bare, has_f32, no_lo;
    struct arch *ext;                               // an architecture of src/arch, which has its own pass, or NULL
    int32_t end_ids[2];                             // tokenizer.ggml.eot_token_id and eom_token_id, 0: absent
} model;

#define SAME(t, f, o) _Static_assert(offsetof(t, f) == (o), #f)
SAME(mlayer, q, ML_Q); SAME(mlayer, q_norm, ML_Q_NORM); SAME(mlayer, ffn_norm, ML_FFN_NORM);
SAME(mlayer, ple_gate, ML_PLE_GATE); SAME(mlayer, gdn_norm, ML_GDN_NORM); SAME(mlayer, q_bias, ML_Q_BIAS);
SAME(mlayer, rope, ML_ROPE); SAME(mlayer, kc, ML_KC); SAME(mlayer, head, ML_HEAD);
SAME(mlayer, rot, ML_ROT); SAME(mlayer, kind, ML_KIND); SAME(mlayer, scale, ML_SCALE);
SAME(mlayer, attn_scale, ML_ATTN_SCALE); SAME(mlayer, flags, ML_FLAGS); SAME(mlayer, types, ML_TYPES);
_Static_assert(sizeof(mlayer) == ML_SIZE, "mlayer size");

SAME(model, layers, M_LAYERS); SAME(model, n_own, M_N_OWN); SAME(model, gdn_ch, M_GDN_CH);
SAME(model, state, M_STATE); SAME(model, next, M_NEXT); SAME(model, ple, M_PLE);
SAME(model, ple_buf, M_PLE_BUF); SAME(model, rope_main, M_ROPE_MAIN); SAME(model, kv, M_KV);
SAME(model, file, M_FILE); SAME(model, lo, M_LO); SAME(model, arena, M_ARENA);
SAME(model, rms_eps, M_RMS_EPS); SAME(model, act, M_ACT); SAME(model, fast_q8, M_FAST_Q8);
SAME(model, arch_name, M_ARCH_NAME); SAME(model, chat_kind, M_CHAT_KIND);
SAME(model, think_pres, M_THINK_PRES); SAME(model, xact, M_XACT);
SAME(model, all_b8, M_ALL_B8); SAME(model, is_bare, M_IS_BARE); SAME(model, has_f32, M_HAS_F32); SAME(model, no_lo, M_NO_LO); SAME(model, ext, M_EXT);
_Static_assert(sizeof(model) == M_SIZE, "model size");
#undef SAME

// Unified model API
// Pack modes for bare_pack_file / model_pack_ex:
// PACK_AUTO = exact 1-to-1 native bit-width for all 20 GGML quants, PACK_B2..PACK_B16 = force hardware tile format
#define PACK_AUTO 0
#define PACK_B2   1
#define PACK_B3   2
#define PACK_B4   3
#define PACK_B4A  4
#define PACK_B5   5
#define PACK_B6   6
#define PACK_B8   7
#define PACK_B16  8
#define PACK_BP4  9
#define PACK_VQ2  10
#define PACK_VQ2M 11
#define PACK_VQ3  12
#define PACK_B4S  13
#define PACK_B4AS 14
#define PACK_VQ2S 15
#define PACK_VQ3S 16
#define PACK_B12  17
int64_t bare_pack_file(const char *in_path, const char *out_path, int64_t mode);    // .bare files too, unless PACK_AUTO
int64_t bare_pack_file_ex(const char *in_path, const char *out_path, int64_t mode,
                          const char *default_stem, const char *default_ext,
                          char *resolved_out, size_t resolved_cap,
                          char *resolved_label, size_t label_cap);
void bare_pack_progress(uint64_t *done, uint64_t *total);                           // lock-free bytes written vs total
int64_t model_pack(engine *e, const char *path);
int64_t model_pack_ex(engine *e, const char *path, int64_t mode);
void model_load(engine *e, tokenizer *t, const char *path, int64_t n_ctx, int64_t n_threads, int64_t fast);
extern int model_background;        // set before model_load: it returns before the file is read and the screen built, see load.c
extern int model_gpu_only;          // explicit --gpu: no scheduling of expert projections on the CPU
extern int model_cpu;               // set before model_load: the GPU will not be asked, see arch_choose
extern int model_mtp;                       // load the head that guesses tokens, when the file has one: src/arch/mtp.h
extern int model_no_fetch;          // set before model_load: skip prefaulting the whole file (saves physical RAM for adaptive BP4)
int model_screen_ready(void);
int model_screen_progress(void);    // 0..100 percent of output screen build completed
void model_screen_wait(engine *e);  // before any pass that wants logits, except
int model_direct(const engine *e);  // when this says that model_forward_gpu_direct can do without the screen
int64_t model_forward_gpu_direct(engine *e, const int32_t *tokens, int64_t n, int64_t pos);     // what WANT_TOP leaves
int64_t model_gpu_output(const uint8_t *w, int64_t bytes);
void model_gpu_wire(void);
void model_gpu_ensure_wired(void);
void model_gpu_kernels_wait(void);
void metal_prepare(int64_t kernel);  // makes the pipeline of a kernel (kernels.h) unless it exists
void model_screen_start(engine *e);
extern int screen_urgent;
extern int screen_fetch_fd;         // optional open fd handed from load.c to screen_build for cold pread()
void model_cpu_init(engine *e);
int64_t model_amx_init(engine *e);
void model_forward(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want);
int64_t model_batch(const engine *e, int64_t left);     // tokens that the next call of it takes from a prompt of which so many are left
void model_seek(engine *e, int64_t n, int64_t pos);
void model_pass(void);
const char *model_gpu_lacks(const engine *e);
int64_t model_gpu_init(engine *e);
void    model_gpu_set_hybrid(int on);
void    model_gpu_stats_enable(int on);
void    model_gpu_stats_reset(void);
void    model_gpu_stats_read(double *busy_s, uint64_t *cbs);
uint64_t model_gpu_alloc_bytes(void);
void    model_gpu_set_bp4_mode(int mode);   // 0=exact 4-bit, 1=H3 3-bit draft, 2=H2 2-bit draft, 3=mixed H2/H3 draft
void    bare_set_bp4_mode(int mode);        // CPU NEON progressive BP4 mode: 0=exact, 1=H3 3-bit, 2=H2 2-bit
void    model_gpu_set_skip(const uint8_t *plan); // per-layer skip plan (0=full, 1=skip MLP, 2=skip full; NULL=off)
void    bare_set_skip(const uint8_t *plan);      // CPU per-layer skip plan (0=full, 1=skip MLP, 2=skip full; NULL=off)
int64_t model_forward_gpu(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want);
int64_t model_forward_both(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want);  // a prompt on the GPU and the CPU at once, if that pays
const float *model_gpu_x(void);
int64_t model_gpu_mode(void);
int64_t model_gpu_attach_draft(engine *e, void *buf, size_t bytes, const mlayer *offs, int64_t ple_proj_off, int64_t scr_off, screen_fix *scr_fix);
void model_gpu_set_draft_g4(int64_t on);
int64_t model_forward_gpu_draft(engine *e, const int32_t *tokens, int64_t n, int64_t pos, int64_t want);
const float *model_gpu_screen_scores(int64_t tok_idx);
typedef struct gdn_trace_desc {
    void *buf;
    size_t bytes, off_st, off_cv, off_a, off_c, off_gb;
    int64_t max_b;
} gdn_trace_desc;
int64_t model_gpu_gdn_trace_init(engine *e, const gdn_trace_desc *desc);
void    model_gpu_gdn_trace_enable(int64_t on);
void    model_gpu_gdn_commit(engine *e, int64_t kept, int64_t B, float **cpu_state_bak, float **cpu_conv_bak);

// jinja.c
typedef struct {
    const char *role;       // "system", "user", "assistant"
    const char *content;
    size_t len;
} chat_message;
char *jinja_render_chat(const char *tpl, size_t tpl_len, const chat_message *msgs, int64_t n, int gen, int think,
                        const char *bos, size_t bos_len, const char *eos, size_t eos_len, size_t *out_len, char err[256]);
char *jinja_render(const char *tpl, size_t tpl_len, const char *json, size_t json_len, int sorted, size_t *out_len, char err[256]);
char *jinja_json_text(const char *json, size_t json_len, int numbered, size_t *out_len);

// chat.c
void model_setup_chat(model *m, const tokenizer *t, const char *chat_tpl, size_t chat_tpl_len);
int64_t model_tokenize_special(const tokenizer *t, const char *text, size_t len, int32_t *out);
int64_t model_tokenize_fit(const tokenizer *t, const char *text, size_t len, int32_t *out, int64_t cap);        // -1: more than cap
int64_t model_chat(const model *m, const tokenizer *t, const char *text, size_t len, int think, int32_t *out);
int64_t model_chat_ex(const model *m, const tokenizer *t, const char *system_prompt,
                      const char *text, size_t len, int think, int use_jinja,
                      char **rendered_out, int32_t *out, int64_t out_cap);
// -1: more than out_cap tokens. CHAT_REFUSED: the template of the file does not take this conversation, model_chat_error says why
enum { CHAT_REFUSED = -2 };
extern char model_chat_error[256];
int64_t model_chat_messages(const model *m, const tokenizer *t,
                            const chat_message *msgs, int64_t n_msgs,
                            int think, int add_gen, int32_t *out, int64_t out_cap);
int64_t model_chat_next_turn(const model *m, const tokenizer *t,
                             const char *user_text, size_t user_len,
                             int think, int32_t *out, int64_t out_cap);
void model_stops(const model *m, const tokenizer *t, uint8_t *stop);
sampling model_sampling(const model *m, int think);
#endif
#endif
