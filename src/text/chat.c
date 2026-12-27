// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Universal chat template, GGUF Jinja2 rendering, special-token splitting, and sampling defaults.
#include "model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int64_t special(const tokenizer *t, const char *s, int32_t *out) {
    int32_t id = token_id(t, s, strlen(s));
    if (id < 0) bare_fail("a control token of the chat template is missing", 0, 0);
    *out = id;
    return 1;
}

static int has_tok(const tokenizer *t, const char *s) {
    return token_id(t, s, strlen(s)) >= 0;
}

typedef struct { const char *s; size_t len; int32_t id; } sp_entry;

static int sp_cmp(const void *a, const void *b) {
    const sp_entry *x = a, *y = b;
    if (x->len != y->len) return x->len < y->len ? 1 : -1;      // longest match first
    return (x->id > y->id) - (x->id < y->id);
}

int64_t model_tokenize_special(const tokenizer *t, const char *text, size_t len, int32_t *out) {
    if (!len) return 0;
    size_t nsp = 0, cap = 64;
    sp_entry *sp = malloc(cap * sizeof *sp);
    uint8_t *added = calloc((size_t)t->n_tokens, 1);
    if (!sp || !added) bare_fail("out of memory", 0, 0);

    #define ADD_SP(ID) do { \
        int32_t _id = (ID); \
        if (_id >= 0 && _id < t->n_tokens && !added[_id] && t->tokens[_id].len > 0) { \
            added[_id] = 1; \
            if (nsp == cap) { \
                cap *= 2; \
                sp = realloc(sp, cap * sizeof *sp); \
                if (!sp) bare_fail("out of memory", 0, 0); \
            } \
            sp[nsp++] = (sp_entry){t->tokens[_id].s, (size_t)t->tokens[_id].len, _id}; \
        } \
    } while (0)

    if (t->types) {
        for (int64_t id = 0; id < t->n_tokens; id++) {
            int32_t ty = t->types[id];
            if (ty == 3 || ty == 4) ADD_SP((int32_t)id);        // CONTROL or USER_DEFINED
        }
    } else {
        static const char *const fallback[] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
            "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>", "<bos>", "<eos>",
            "<start_of_turn>", "<end_of_turn>", "<|begin_of_text|>", "<|end_of_text|>",
            "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
            "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "[INST]", "[/INST]", "<s>", "</s>", NULL
        };
        for (const char *const *p = fallback; *p; p++) ADD_SP(token_id(t, *p, strlen(*p)));
    }
    ADD_SP(t->bos);
    ADD_SP(t->eos);
    #undef ADD_SP

    qsort(sp, nsp, sizeof *sp, sp_cmp);
    uint8_t lead[256] = {0};
    for (size_t i = 0; i < nsp; i++) lead[(uint8_t)sp[i].s[0]] = 1;

    tokenizer t_nosp = *t;
    t_nosp.add_space = 0;

    int64_t n = 0;
    size_t pos = 0, seg = 0;
    while (pos < len) {
        int32_t hit_id = -1;
        size_t hit_len = 0;
        if (lead[(uint8_t)text[pos]]) {
            size_t rem = len - pos;
            for (size_t j = 0; j < nsp; j++) {
                if (sp[j].len <= rem && !memcmp(text + pos, sp[j].s, sp[j].len)) {
                    hit_id = sp[j].id;
                    hit_len = sp[j].len;
                    break;
                }
            }
        }
        if (hit_id >= 0) {
            if (pos > seg) n += tokenize(seg == 0 ? t : &t_nosp, text + seg, pos - seg, out + n);
            out[n++] = hit_id;
            pos += hit_len;
            seg = pos;
        } else {
            pos++;
        }
    }
    if (len > seg) n += tokenize(seg == 0 ? t : &t_nosp, text + seg, len - seg, out + n);

    free(sp);
    free(added);
    return n;
}

// ---- The template of the file

static char *render(const model *m, const tokenizer *t, const chat_message *msgs, int64_t n, int think, int gen, size_t *len, char err[256]) {
    int b = t->bos >= 0 && t->bos < t->n_tokens, e = t->eos >= 0 && t->eos < t->n_tokens;
    #define RENDER(msgs, n) jinja_render_chat(m->chat_tpl, m->chat_tpl_len, msgs, n, gen, think, b ? t->tokens[t->bos].s : "", \
        b ? (size_t)t->tokens[t->bos].len : 0, e ? t->tokens[t->eos].s : "", e ? (size_t)t->tokens[t->eos].len : 0, len, err)
    char *text = RENDER(msgs, n);
    if (text || n < 2 || !msgs[0].role || strcmp(msgs[0].role, "system")) return text;
    // Some templates refuse a system prompt: it goes in front of the first message then
    chat_message *merged = malloc((size_t)n * sizeof *merged);
    char *first = malloc(msgs[0].len + msgs[1].len + 2);
    if (!merged || !first) bare_fail("out of memory", 0, 0);
    memcpy(merged, msgs + 1, (size_t)(n - 1) * sizeof *merged);
    memcpy(first, msgs[0].content, msgs[0].len);
    memcpy(first + msgs[0].len, "\n\n", 2);
    memcpy(first + msgs[0].len + 2, msgs[1].content, msgs[1].len);
    merged[0].content = first; merged[0].len += msgs[0].len + 2;
    text = RENDER(merged, n - 1);
    free(first); free(merged);
    return text;
    #undef RENDER
}

// The tokens of a text, or -1: more than cap. tokenize wants room for as many tokens as there are bytes, and most texts need far fewer
int64_t model_tokenize_fit(const tokenizer *t, const char *text, size_t len, int32_t *out, int64_t cap) {
    if (!len) return 0;
    if ((int64_t)len + 4 <= cap) return tokenize(t, text, len, out);
    int32_t *ids = malloc((len + 16) * sizeof *ids);
    if (!ids) bare_fail("out of memory", 0, 0);
    int64_t n = tokenize(t, text, len, ids);
    if (n > cap) n = -1; else memcpy(out, ids, (size_t)n * sizeof *ids);
    free(ids);
    return n;
}

// The tokens of text[from..]; with the first token of the model in front when it wants one and from is 0. -1: more than cap
static int64_t rendered_tokens(const model *m, const tokenizer *t, const char *text, size_t len, size_t from, int32_t *out, int64_t cap) {
    tokenizer inside = *t;
    inside.add_space = 0;
    int32_t *ids = malloc((len - from + 16) * sizeof *ids);
    if (!ids) bare_fail("out of memory", 0, 0);
    int64_t n = model_tokenize_special(from ? &inside : t, text + from, len - from, ids);
    int bos = !from && m->add_bos && t->bos > 0 && (!n || ids[0] != t->bos);
    if (n + bos > cap) n = -1;
    else {
        if (bos) *out++ = t->bos;
        memcpy(out, ids, (size_t)n * sizeof *ids);
        n += bos;
    }
    free(ids);
    return n;
}

char model_chat_error[256];

static int64_t file_chat(const model *m, const tokenizer *t, const chat_message *msgs, int64_t n, int think, int gen,
                         char **rendered, int32_t *out, int64_t cap) {
    size_t len;
    char err[256], *text = render(m, t, msgs, n, think, gen, &len, err);
    if (!text) { snprintf(model_chat_error, sizeof model_chat_error, "the chat template of this file failed: %.200s", err); return CHAT_REFUSED; }
    n = rendered_tokens(m, t, text, len, 0, out, cap);
    if (rendered) *rendered = text; else free(text);
    return n;
}

// What a template puts between an answer and the next one: after the answer in a made up conversation that ends with this message.
static int64_t file_next_turn(const model *m, const tokenizer *t, const char *text, size_t len, int think, int32_t *out, int64_t cap) {
    static const char answer[] = "@answer@";
    const chat_message msgs[] = {{"user", "-", 1}, {"assistant", answer, sizeof answer - 1}, {"user", text, len}};
    size_t all;
    char err[256], *s = render(m, t, msgs, 3, think, 1, &all, err), *at = s ? strstr(s, answer) : NULL;
    if (!at) {
        free(s);
        snprintf(model_chat_error, sizeof model_chat_error, "the chat template of this file has no room for a second message");
        return CHAT_REFUSED;
    }
    int64_t n = rendered_tokens(m, t, s, all, (size_t)(at - s) + sizeof answer - 1, out, cap);
    free(s);
    return n;
}

void model_setup_chat(model *m, const tokenizer *t, const char *chat_tpl, size_t chat_tpl_len) {
    if (chat_tpl && chat_tpl_len) {
        m->chat_tpl = chat_tpl;
        m->chat_tpl_len = chat_tpl_len;
    }
    if (m->chat_tpl && m->chat_tpl_len >= 29 && memmem(m->chat_tpl, m->chat_tpl_len, "<|channel>thought\\n<channel|>", 29))
        m->empty_thought = 1;

    // Architecture-specific templates & model-card defaults first
    if (!strcmp(m->arch_name, "qwen3")) {
        m->chat_kind = CHAT_QWEN3;
        m->temp = 0.7f; m->top_p = 0.8f; m->top_k = 20; m->presence = 1.5f;
        m->think_temp = 0.6f; m->think_top_p = 0.95f; m->think_top_k = 20; m->think_pres = 1.5f;
        return;
    }
    if (!strcmp(m->arch_name, "qwen35")) {
        m->chat_kind = CHAT_QWEN35;
        m->temp = 0.7f; m->top_p = 0.8f; m->top_k = 20; m->presence = 1.5f;
        m->think_temp = 1.0f; m->think_top_p = 0.95f; m->think_top_k = 20; m->think_pres = 1.5f;
        return;
    }
    if (!strcmp(m->arch_name, "gemma4")) {
        m->chat_kind = CHAT_GEMMA4;
        m->temp = 1.0f; m->top_p = 0.95f; m->top_k = 64; m->presence = 0.0f;
        m->think_temp = 1.0f; m->think_top_p = 0.95f; m->think_top_k = 64; m->think_pres = 0.0f;
        return;
    }

    // Generic defaults (may already be overridden by general.sampling.* from GGUF if set > 0)
    if (m->temp <= 0.0f) m->temp = 0.7f;
    if (m->top_p <= 0.0f) m->top_p = 0.9f;
    if (m->top_k <= 0) m->top_k = 40;
    m->think_temp = m->temp; m->think_top_p = m->top_p; m->think_top_k = m->top_k; m->think_pres = m->presence;

    // Auto-detect chat template from vocabulary control tokens
    if (has_tok(t, "<|turn>") && has_tok(t, "<turn|>")) m->chat_kind = CHAT_GEMMA4;
    else if (has_tok(t, "<start_of_turn>") && has_tok(t, "<end_of_turn>")) m->chat_kind = CHAT_GEMMA2;
    else if (has_tok(t, "<|start_header_id|>") && has_tok(t, "<|end_header_id|>") && has_tok(t, "<|eot_id|>")) m->chat_kind = CHAT_LLAMA3;
    else if (has_tok(t, "<|im_start|>") && has_tok(t, "<|im_end|>")) m->chat_kind = CHAT_CHATML;
    else if (has_tok(t, "<|user|>") && has_tok(t, "<|assistant|>") && has_tok(t, "<|end|>")) m->chat_kind = CHAT_PHI3;
    else if (has_tok(t, "[INST]") && has_tok(t, "[/INST]")) m->chat_kind = CHAT_MISTRAL;
    else m->chat_kind = CHAT_RAW;
    // The architectures of src/arch speak too many formats to know them all: the file says which, if its template can be rendered.
    if (m->chat_tpl && (m->ext || m->chat_kind == CHAT_RAW)) {
        size_t len;
        char err[256], *text = render(m, t, &(chat_message){"user", "-", 1}, 1, 0, 1, &len, err);
        if (text) m->chat_kind = CHAT_FILE;
        else bare_warn("file chat template failed (%s), falling back to built-in format", err);
        free(text);
    }
}

static void trim_ws(const char **p, size_t *len) {
    static const char sp[] = " \t\n\v\f\r";
    while (*len && memchr(sp, (*p)[0], sizeof sp - 1)) (*p)++, (*len)--;
    while (*len && memchr(sp, (*p)[*len - 1], sizeof sp - 1)) (*len)--;
}

int64_t model_chat_ex(const model *m, const tokenizer *t, const char *system_prompt,
                      const char *text, size_t len, int think, int use_jinja,
                      char **rendered_out, int32_t *out, int64_t out_cap) {
    if (rendered_out) *rendered_out = NULL;
    if (use_jinja || m->chat_kind == CHAT_FILE) {
        if (!m->chat_tpl || !m->chat_tpl_len) bare_fail("this GGUF file has no tokenizer.chat_template metadata (omit --jinja)", 0, 0);
        chat_message msgs[2];
        int64_t k = 0;
        if (system_prompt && *system_prompt) msgs[k++] = (chat_message){"system", system_prompt, strlen(system_prompt)};
        msgs[k++] = (chat_message){"user", text, len};
        int64_t made = file_chat(m, t, msgs, k, think, 1, rendered_out, out, out_cap);
        if (made == CHAT_REFUSED) bare_fail("%s", (int64_t)model_chat_error, 0);
        if (made < 0) bare_fail("the prompt is too long", 0, 0);
        return made;
    }

    int has_sys = system_prompt && *system_prompt;
    size_t slen = has_sys ? strlen(system_prompt) : 0;
    if ((int64_t)len + (int64_t)slen + 64 > out_cap)
        bare_fail("prompt is too long (%lld bytes)", (int64_t)(len + slen), 0);

    int64_t n = 0;
    #define SPEC(s) (n += special(t, s, out + n))
    #define TXT(s)  (n += tokenize(t, s, strlen(s), out + n))
    switch (m->chat_kind) {
    case CHAT_QWEN3:
        if (has_sys) {
            SPEC("<|im_start|>"); TXT("system\n"); n += tokenize(t, system_prompt, slen, out + n); SPEC("<|im_end|>"); TXT("\n");
        }
        SPEC("<|im_start|>"); TXT("user\n"); n += tokenize(t, text, len, out + n); SPEC("<|im_end|>"); TXT("\n");
        SPEC("<|im_start|>"); TXT("assistant\n");
        if (!think && has_tok(t, "<think>") && has_tok(t, "</think>")) {
            SPEC("<think>"); TXT("\n\n"); SPEC("</think>"); TXT("\n\n");
        }
        return n;
    case CHAT_QWEN35: {
        trim_ws(&text, &len);
        if (has_sys) {
            const char *sp = system_prompt; size_t sl = slen;
            trim_ws(&sp, &sl);
            SPEC("<|im_start|>"); TXT("system\n"); n += tokenize(t, sp, sl, out + n); SPEC("<|im_end|>"); TXT("\n");
        }
        SPEC("<|im_start|>"); TXT("user\n"); n += tokenize(t, text, len, out + n); SPEC("<|im_end|>"); TXT("\n");
        SPEC("<|im_start|>"); TXT("assistant\n"); SPEC("<think>");
        if (think) return n + tokenize(t, "\n", 1, out + n);
        TXT("\n\n"); SPEC("</think>"); return n + tokenize(t, "\n\n", 2, out + n);
    }
    case CHAT_GEMMA4:
        trim_ws(&text, &len);
        SPEC("<bos>");
        if (think || has_sys) {
            SPEC("<|turn>"); TXT("system\n");
            if (think) { SPEC("<|think|>"); TXT("\n"); }
            if (has_sys) {
                const char *sp = system_prompt; size_t sl = slen;
                trim_ws(&sp, &sl);
                n += tokenize(t, sp, sl, out + n);
            }
            SPEC("<turn|>"); TXT("\n");
        }
        SPEC("<|turn>"); TXT("user\n"); n += tokenize(t, text, len, out + n); SPEC("<turn|>"); TXT("\n");
        SPEC("<|turn>"); TXT("model\n");
        if (!think && m->empty_thought) { SPEC("<|channel>"); TXT("thought\n"); SPEC("<channel|>"); }
        return n;
    case CHAT_GEMMA2:
        if (t->bos > 0) out[n++] = t->bos;
        SPEC("<start_of_turn>"); TXT("user\n");
        if (has_sys) { n += tokenize(t, system_prompt, slen, out + n); TXT("\n\n"); }
        n += tokenize(t, text, len, out + n); SPEC("<end_of_turn>"); TXT("\n");
        SPEC("<start_of_turn>"); TXT("model\n");
        return n;
    case CHAT_LLAMA3:
        if (t->bos > 0) out[n++] = t->bos;
        if (has_sys) {
            SPEC("<|start_header_id|>"); TXT("system"); SPEC("<|end_header_id|>"); TXT("\n\n");
            n += tokenize(t, system_prompt, slen, out + n); SPEC("<|eot_id|>");
        }
        SPEC("<|start_header_id|>"); TXT("user"); SPEC("<|end_header_id|>"); TXT("\n\n");
        n += tokenize(t, text, len, out + n); SPEC("<|eot_id|>");
        SPEC("<|start_header_id|>"); TXT("assistant"); SPEC("<|end_header_id|>"); TXT("\n\n");
        return n;
    case CHAT_CHATML:
        if (m->add_bos && t->bos > 0) out[n++] = t->bos;
        if (has_sys) {
            SPEC("<|im_start|>"); TXT("system\n"); n += tokenize(t, system_prompt, slen, out + n); SPEC("<|im_end|>"); TXT("\n");
        }
        SPEC("<|im_start|>"); TXT("user\n"); n += tokenize(t, text, len, out + n); SPEC("<|im_end|>"); TXT("\n");
        SPEC("<|im_start|>"); TXT("assistant\n");
        return n;
    case CHAT_PHI3:
        if (t->bos > 0) out[n++] = t->bos;
        if (has_sys && has_tok(t, "<|system|>")) {
            SPEC("<|system|>"); TXT("\n"); n += tokenize(t, system_prompt, slen, out + n); SPEC("<|end|>"); TXT("\n");
        }
        SPEC("<|user|>"); TXT("\n"); n += tokenize(t, text, len, out + n); SPEC("<|end|>"); TXT("\n");
        SPEC("<|assistant|>"); TXT("\n");
        return n;
    case CHAT_MISTRAL:
        if (t->bos > 0) out[n++] = t->bos;
        if (has_tok(t, "[SYSTEM_PROMPT]") && has_tok(t, "[/SYSTEM_PROMPT]")) {
            if (has_sys) { SPEC("[SYSTEM_PROMPT]"); n += tokenize(t, system_prompt, slen, out + n); SPEC("[/SYSTEM_PROMPT]"); }
            SPEC("[INST]"); n += tokenize(t, text, len, out + n); SPEC("[/INST]");
        } else {
            SPEC("[INST]"); TXT(" ");
            if (has_sys) { n += tokenize(t, system_prompt, slen, out + n); TXT("\n\n"); }
            n += tokenize(t, text, len, out + n); TXT(" "); SPEC("[/INST]");
        }
        return n;
    default:
        if (m->add_bos && t->bos > 0) out[n++] = t->bos;
        if (has_sys) { n += tokenize(t, system_prompt, slen, out + n); TXT("\n\n"); }
        return n + tokenize(t, text, len, out + n);
    }
    #undef SPEC
    #undef TXT
}

int64_t model_chat(const model *m, const tokenizer *t, const char *text, size_t len, int think, int32_t *out) {
    return model_chat_ex(m, t, NULL, text, len, think, 0, NULL, out, (int64_t)len + 64);
}

static int role_is(const char *role, const char *want) {
    return role && strcmp(role, want) == 0;
}

static int64_t append_spec(const tokenizer *t, const char *s, int32_t *out, int64_t n, int64_t cap) {
    if (n + 1 > cap) return -1;
    int32_t id = token_id(t, s, strlen(s));
    if (id < 0) return n;
    out[n] = id;
    return n + 1;
}

static int64_t append_txt(const tokenizer *t, const char *s, size_t len, int32_t *out, int64_t n, int64_t cap) {
    int64_t k = model_tokenize_fit(t, s, len, out + n, cap - n);
    return k < 0 ? -1 : n + k;
}

// Multi-turn chat formatter supporting all 9 architectures. Returns token count, or -1 if out_cap is too small.
int64_t model_chat_messages(const model *m, const tokenizer *t,
                            const chat_message *msgs, int64_t n_msgs,
                            int think, int add_gen, int32_t *out, int64_t out_cap) {
    int64_t n = 0;
    #define SP(s)       do { n = append_spec(t, (s), out, n, out_cap); if (n < 0) return -1; } while (0)
    #define TX(s, l)    do { n = append_txt(t, (s), (l), out, n, out_cap); if (n < 0) return -1; } while (0)
    #define LIT(s)      TX((s), strlen(s))

    if (m->chat_kind == CHAT_FILE) return file_chat(m, t, msgs, n_msgs, think, add_gen, NULL, out, out_cap);
    // Collect leading system prompt (if any) for templates that fold system into the first turn
    const char *sys_p = NULL;
    size_t sys_l = 0;
    int64_t start = 0;
    if (n_msgs > 0 && role_is(msgs[0].role, "system")) {
        sys_p = msgs[0].content;
        sys_l = msgs[0].len;
        start = 1;
    }

    switch (m->chat_kind) {
    case CHAT_QWEN3:
    case CHAT_QWEN35:
    case CHAT_CHATML: {
        int is_q3 = m->chat_kind == CHAT_QWEN3;
        int is_q35 = m->chat_kind == CHAT_QWEN35;
        int has_think_tags = has_tok(t, "<think>") && has_tok(t, "</think>");
        if (m->chat_kind == CHAT_CHATML && m->add_bos && t->bos > 0) { if (n + 1 > out_cap) return -1; out[n++] = t->bos; }
        for (int64_t i = 0; i < n_msgs; i++) {
            const char *c = msgs[i].content; size_t l = msgs[i].len;
            if (is_q35) trim_ws(&c, &l);
            const char *role = msgs[i].role ? msgs[i].role : "user";
            SP("<|im_start|>"); LIT(role); LIT("\n");
            if (role_is(role, "assistant") && !think && (is_q35 || (is_q3 && has_think_tags))
                && (l < 7 || memcmp(c, "<think>", 7) != 0)) {
                SP("<think>"); LIT("\n\n"); SP("</think>"); LIT("\n\n");
            }
            TX(c, l); SP("<|im_end|>"); LIT("\n");
        }
        if (add_gen) {
            SP("<|im_start|>"); LIT("assistant\n");
            if (is_q35) {
                SP("<think>");
                if (think) LIT("\n");
                else { LIT("\n\n"); SP("</think>"); LIT("\n\n"); }
            } else if (is_q3 && !think && has_think_tags) {
                SP("<think>"); LIT("\n\n"); SP("</think>"); LIT("\n\n");
            }
        }
        return n;
    }
    case CHAT_GEMMA4:
        SP("<bos>");
        if (think || (sys_p && sys_l)) {
            SP("<|turn>"); LIT("system\n");
            if (think) { SP("<|think|>"); LIT("\n"); }
            if (sys_p && sys_l) {
                const char *sp = sys_p; size_t sl = sys_l;
                trim_ws(&sp, &sl);
                TX(sp, sl);
            }
            SP("<turn|>"); LIT("\n");
        }
        for (int64_t i = start; i < n_msgs; i++) {
            const char *c = msgs[i].content; size_t l = msgs[i].len;
            trim_ws(&c, &l);
            int is_asst = role_is(msgs[i].role, "assistant") || role_is(msgs[i].role, "model");
            SP("<|turn>"); LIT(is_asst ? "model\n" : "user\n");
            if (is_asst && !think && m->empty_thought) {
                SP("<|channel>"); LIT("thought\n"); SP("<channel|>");
            }
            TX(c, l); SP("<turn|>"); LIT("\n");
        }
        if (add_gen) {
            SP("<|turn>"); LIT("model\n");
            if (!think && m->empty_thought) { SP("<|channel>"); LIT("thought\n"); SP("<channel|>"); }
        }
        return n;
    case CHAT_GEMMA2:
        if (t->bos > 0) { if (n + 1 > out_cap) return -1; out[n++] = t->bos; }
        for (int64_t i = start; i < n_msgs; i++) {
            int is_asst = role_is(msgs[i].role, "assistant") || role_is(msgs[i].role, "model");
            SP("<start_of_turn>"); LIT(is_asst ? "model\n" : "user\n");
            if (i == start && !is_asst && sys_p && sys_l) { TX(sys_p, sys_l); LIT("\n\n"); }
            TX(msgs[i].content, msgs[i].len); SP("<end_of_turn>"); LIT("\n");
        }
        if (add_gen) { SP("<start_of_turn>"); LIT("model\n"); }
        return n;
    case CHAT_LLAMA3:
        if (t->bos > 0) { if (n + 1 > out_cap) return -1; out[n++] = t->bos; }
        for (int64_t i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            SP("<|start_header_id|>"); LIT(role); SP("<|end_header_id|>"); LIT("\n\n");
            TX(msgs[i].content, msgs[i].len); SP("<|eot_id|>");
        }
        if (add_gen) { SP("<|start_header_id|>"); LIT("assistant"); SP("<|end_header_id|>"); LIT("\n\n"); }
        return n;
    case CHAT_PHI3: {
        int has_sys_tok = has_tok(t, "<|system|>");
        if (t->bos > 0) { if (n + 1 > out_cap) return -1; out[n++] = t->bos; }
        if (sys_p && sys_l && has_sys_tok) {
            SP("<|system|>"); LIT("\n"); TX(sys_p, sys_l); SP("<|end|>"); LIT("\n");
        }
        for (int64_t i = start; i < n_msgs; i++) {
            int is_asst = role_is(msgs[i].role, "assistant");
            SP(is_asst ? "<|assistant|>" : "<|user|>"); LIT("\n");
            if (i == start && !is_asst && sys_p && sys_l && !has_sys_tok) { TX(sys_p, sys_l); LIT("\n\n"); }
            TX(msgs[i].content, msgs[i].len); SP("<|end|>"); LIT("\n");
        }
        if (add_gen) { SP("<|assistant|>"); LIT("\n"); }
        return n;
    }
    case CHAT_MISTRAL: {
        int tekken = has_tok(t, "[SYSTEM_PROMPT]") && has_tok(t, "[/SYSTEM_PROMPT]");
        if (t->bos > 0) { if (n + 1 > out_cap) return -1; out[n++] = t->bos; }
        if (tekken && sys_p && sys_l) {
            SP("[SYSTEM_PROMPT]"); TX(sys_p, sys_l); SP("[/SYSTEM_PROMPT]");
        }
        for (int64_t i = start; i < n_msgs; i++) {
            if (role_is(msgs[i].role, "assistant")) {
                TX(msgs[i].content, msgs[i].len);
                if (t->eos >= 0) { if (n + 1 > out_cap) return -1; out[n++] = t->eos; }
                else SP("</s>");
            } else {
                SP("[INST]");
                if (!tekken) LIT(" ");
                if (i == start && !tekken && sys_p && sys_l) { TX(sys_p, sys_l); LIT("\n\n"); }
                TX(msgs[i].content, msgs[i].len);
                if (!tekken) LIT(" ");
                SP("[/INST]");
            }
        }
        return n;
    }
    default:
        if (m->add_bos && t->bos > 0) { if (n + 1 > out_cap) return -1; out[n++] = t->bos; }
        if (sys_p && sys_l) { TX(sys_p, sys_l); LIT("\n\n"); }
        for (int64_t i = start; i < n_msgs; i++) {
            if (n_msgs - start == 1 && !role_is(msgs[i].role, "assistant")) {
                TX(msgs[i].content, msgs[i].len);
            } else if (role_is(msgs[i].role, "assistant")) {
                LIT("Assistant: "); TX(msgs[i].content, msgs[i].len); LIT("\n");
            } else {
                LIT("User: "); TX(msgs[i].content, msgs[i].len); LIT("\n");
            }
        }
        if (add_gen && (n_msgs - start > 1)) LIT("Assistant: ");
        return n;
    }
    #undef SP
    #undef TX
    #undef LIT
}

// Closes the previous assistant turn and opens the next user + assistant turn incrementally
// (preserves exact prior KV tokens for 100% cache hit in bare conversational).
int64_t model_chat_next_turn(const model *m, const tokenizer *t,
                             const char *user_text, size_t user_len,
                             int think, int32_t *out, int64_t out_cap) {
    int64_t n = 0;
    #define SP(s)       do { n = append_spec(t, (s), out, n, out_cap); if (n < 0) return -1; } while (0)
    #define TX(s, l)    do { n = append_txt(t, (s), (l), out, n, out_cap); if (n < 0) return -1; } while (0)
    #define LIT(s)      TX((s), strlen(s))

    if (m->chat_kind == CHAT_FILE) return file_next_turn(m, t, user_text, user_len, think, out, out_cap);
    switch (m->chat_kind) {
    case CHAT_QWEN3:
    case CHAT_QWEN35:
    case CHAT_CHATML: {
        int is_q3 = m->chat_kind == CHAT_QWEN3;
        int is_q35 = m->chat_kind == CHAT_QWEN35;
        int has_think_tags = has_tok(t, "<think>") && has_tok(t, "</think>");
        if (is_q35) trim_ws(&user_text, &user_len);
        SP("<|im_end|>"); LIT("\n");
        SP("<|im_start|>"); LIT("user\n"); TX(user_text, user_len); SP("<|im_end|>"); LIT("\n");
        SP("<|im_start|>"); LIT("assistant\n");
        if (is_q35) {
            SP("<think>");
            if (think) LIT("\n");
            else { LIT("\n\n"); SP("</think>"); LIT("\n\n"); }
        } else if (is_q3 && !think && has_think_tags) {
            SP("<think>"); LIT("\n\n"); SP("</think>"); LIT("\n\n");
        }
        return n;
    }
    case CHAT_GEMMA4:
        trim_ws(&user_text, &user_len);
        SP("<turn|>"); LIT("\n");
        SP("<|turn>"); LIT("user\n"); TX(user_text, user_len); SP("<turn|>"); LIT("\n");
        SP("<|turn>"); LIT("model\n");
        if (!think && m->empty_thought) { SP("<|channel>"); LIT("thought\n"); SP("<channel|>"); }
        return n;
    case CHAT_GEMMA2:
        SP("<end_of_turn>"); LIT("\n");
        SP("<start_of_turn>"); LIT("user\n"); TX(user_text, user_len); SP("<end_of_turn>"); LIT("\n");
        SP("<start_of_turn>"); LIT("model\n");
        return n;
    case CHAT_LLAMA3:
        SP("<|eot_id|>");
        SP("<|start_header_id|>"); LIT("user"); SP("<|end_header_id|>"); LIT("\n\n");
        TX(user_text, user_len); SP("<|eot_id|>");
        SP("<|start_header_id|>"); LIT("assistant"); SP("<|end_header_id|>"); LIT("\n\n");
        return n;
    case CHAT_PHI3:
        SP("<|end|>"); LIT("\n");
        SP("<|user|>"); LIT("\n"); TX(user_text, user_len); SP("<|end|>"); LIT("\n");
        SP("<|assistant|>"); LIT("\n");
        return n;
    case CHAT_MISTRAL: {
        int tekken = has_tok(t, "[SYSTEM_PROMPT]") && has_tok(t, "[/SYSTEM_PROMPT]");
        if (t->eos >= 0) { if (n + 1 > out_cap) return -1; out[n++] = t->eos; }
        else SP("</s>");
        SP("[INST]");
        if (!tekken) LIT(" ");
        TX(user_text, user_len);
        if (!tekken) LIT(" ");
        SP("[/INST]");
        return n;
    }
    default:
        LIT("\nUser: "); TX(user_text, user_len); LIT("\nAssistant: ");
        return n;
    }
    #undef SP
    #undef TX
    #undef LIT
}

void model_stops(const model *m, const tokenizer *t, uint8_t *stop) {
    static const char *const common[] = {
        "<|im_end|>", "<|endoftext|>", "<eos>", "<turn|>", "<|tool_response>", "<end_of_turn>", "<|eot_id|>", "<|end|>", "</s>",
        "<|eot|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]",
        "<|end_of_text|>", "<end_of_utterance>", "<｜end▁of▁sentence｜>", "[e~[", "<|ifm|im_end|>", NULL
    };
    const int32_t ids[] = {t->eos, m->end_ids[0] ? m->end_ids[0] : -1, m->end_ids[1] ? m->end_ids[1] : -1};
    for (int i = 0; i < 3; i++) if (ids[i] >= 0 && ids[i] < t->n_tokens) stop[ids[i]] = 1;
    for (const char *const *s = common; *s; s++) {
        int32_t id = token_id(t, *s, strlen(*s));
        if (id >= 0 && id < t->n_tokens) stop[id] = 1;
    }
    if (!strcmp(m->arch_name, "glm4")) {            // GLM-4.1V writes its answer between <answer> and </answer>, then goes on
        static const char *const more[] = {"</answer>", "<|user|>", "<|observation|>"};
        for (int i = 0; i < 3; i++) { int32_t id = token_id(t, more[i], strlen(more[i])); if (id >= 0 && id < t->n_tokens) stop[id] = 1; }
    }
    // <|end|> only ends a message, not the answer, in the formats with several messages per answer (gpt-oss, solar-open)
    if ((has_tok(t, "<|return|>") && has_tok(t, "<|call|>")) || (has_tok(t, "<|flush|>") && has_tok(t, "<|calls|>"))) {
        int32_t id = token_id(t, "<|end|>", 7);
        if (id >= 0) stop[id] = 0;
    }
}

sampling model_sampling(const model *m, int think) {
    if (think) return (sampling){
        .temp = m->think_temp, .top_p = m->think_top_p, .top_k = m->think_top_k, .presence = m->think_pres,
        .min_p = 0.0f, .repeat_penalty = 1.0f, .freq_penalty = 0.0f, .repeat_last_n = 64,
    };
    return (sampling){
        .temp = m->temp, .top_p = m->top_p, .top_k = m->top_k, .presence = m->presence,
        .min_p = 0.0f, .repeat_penalty = 1.0f, .freq_penalty = 0.0f, .repeat_last_n = 64,
    };
}
