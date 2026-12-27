// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Cutting text into words before the merges of BPE, for the vocabularies that do not cut it as Qwen2 and Qwen3.5 do (these two
// have a loop of their own in tokenizer.S). Each one names its rule in tokenizer.ggml.pre; the rules are the regular expressions
// of the original tokenizer.json files, applied one after the other: matches and what lies between them become the pieces
// that the next expression cuts further. A small matcher runs them on code points and their categories.
#include "bare.h"
#include "unicode.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- the rules

#define CONTRACTION "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
#define WORD        "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
#define SPACES      "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
#define SYMBOLS     " ?[^\\s\\p{L}\\p{N}]+"
#define UPPER       "\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}"
#define LOWER       "\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}"
#define NO_HAN      "&&[^\\p{Han}]"
#define GPT2        "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+|" SYMBOLS "|\\s+(?!\\S)"
#define QWEN2       CONTRACTION "|" WORD "|\\p{N}|" SYMBOLS "[\\r\\n]*|" SPACES
#define LLAMA3      CONTRACTION "|" WORD "|\\p{N}{1,3}|" SYMBOLS "[\\r\\n]*|" SPACES
#define CASED(end)  "[^\\r\\n\\p{L}\\p{N}]?[" UPPER "]*[" LOWER "]+" end "|[^\\r\\n\\p{L}\\p{N}]?[" UPPER "]+[" LOWER "]*" end
#define RIGHT3      "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))"
#define CJK         "一-龥぀-ゟ゠-ヿ"
#define DEEPSEEK3   "[!-/:-@\\[-`{-~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|" SPACES
#define GPT4O       CASED(CONTRACTION "?") "|\\p{N}{1,3}|" SYMBOLS "[\\r\\n/]*|" SPACES
#define NOT_AHEAD(n) "|\\s{" n "}(?!\\S)"

enum { WHOLE = 1, BOS = 2 };                    // WHOLE: a word that is a token is not merged; BOS: added unless the file says no
static const struct { const char *names; int flags; const char *steps[6]; } rules[] = {
    {" qwen2 deepseek-r1-qwen kormo f2llmv2 domyn-edge megrez hunyuan stablelm2 solar-open grok-2 ", 0, {QWEN2}},
    {" qwen35 ", 0, {NULL}},
    {" qwen4 ", WHOLE, {CONTRACTION "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|" SPACES}},
    {" llama3 llama-v3 llama-bpe falcon3 falcon-h1 midm-2.0 jina-v5-nano lfm2 ", WHOLE | BOS, {LLAMA3}},
    {" glm4 glm5 ", WHOLE, {LLAMA3}},
    {" chatglm-bpe dbrx smaug-bpe ", 0, {LLAMA3}},
    {" bilge ", 0, {WORD "|\\p{N}{1,3}|" SYMBOLS "[\\r\\n]*|" SPACES}},
    {" ufakzeka ", 0, {WORD "|\\p{N}|" SYMBOLS "[\\r\\n]*|" SPACES}},
    {" k2-horizon ", 0, {CONTRACTION "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}\\x{200C}\\x{200D}]+|\\p{N}{1,3}|" SYMBOLS "[\\r\\n]*|" SPACES}},
    {" minicpm5 ", WHOLE, {"\\p{N}{1,3}", CONTRACTION "|" WORD "|\\p{N}+|" SYMBOLS "[\\r\\n]*|" SPACES}},
    {" jais-2 ", 0, {CONTRACTION "|" WORD "|\\p{N}{1,3}|" SYMBOLS "[\\r\\n]*|\\s*[\\r\\n]+" NOT_AHEAD("512") NOT_AHEAD("256") NOT_AHEAD("128")
        NOT_AHEAD("64") NOT_AHEAD("32") NOT_AHEAD("16") NOT_AHEAD("8") NOT_AHEAD("4") NOT_AHEAD("1,2") "|\\s"}},
    {" tekken pixtral nemotron-3.5-embed ", WHOLE | BOS, {CASED("") "|\\p{N}|" SYMBOLS "[\\r\\n/]*|" SPACES}},
    {" tekken-num3 ", WHOLE | BOS, {CASED("") "|" RIGHT3 "|\\p{N}{1,2}|" SYMBOLS "[\\r\\n/]*|" SPACES}},
    {" gpt-4o llama4 kanana2 talkie minimax-m2 ", 0, {GPT4O}},
    {" inkling2 granite-embed-multi-97m ", WHOLE, {GPT4O}},
    {" tiny_aya cohere2moe ", 0, {"\\p{Nd}{1,3}(?=(?:\\p{Nd}{3})*\\b)", GPT4O}},
    {" youtu ", WHOLE, {"[ᄀ-ᇿ\\x{302E}-\\x{302F}ㄱ-ㆎ㈀-㈞㉠-㉾ꥠ-ꥼ가-힣ힰ-ퟆퟋ-ퟻﾠ-ﾾￂ-ￇￊ-ￏￒ-ￗￚ-ￜ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[" CJK "]+",
        CASED(CONTRACTION "?") "|\\p{N}|" SYMBOLS "[\\r\\n/]*|" SPACES}},
    {" kimi-k2 ", 0, {"\\p{Han}+|[^\\r\\n\\p{L}\\p{N}]?[" UPPER NO_HAN "]*[" LOWER NO_HAN "]+" CONTRACTION "?|[^\\r\\n\\p{L}\\p{N}]?[" UPPER NO_HAN "]+["
        LOWER NO_HAN "]*" CONTRACTION "?|\\p{N}{1,3}|" SYMBOLS "[\\r\\n]*|" SPACES}},
    {" deepseek-v3 hunyuan-dense joyai-llm hy_v4 ", 0, {"\\p{N}{1,3}", "[" CJK "]+", DEEPSEEK3}},
    {" flint ", 0, {"\\p{N}{1,3}", "[" CJK "]+", CASED(CONTRACTION "?") "| ?[\\p{P}\\p{S}]+[\\r\\n]*|" SPACES}},
    {" spark2_5 ", 0, {"\\p{N}{1,3}", "[" CJK "]+", "[!-/:-@\\[-`{-~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\\r\\n]|\\s+(?!\\S)|\\s+", "\\p{N}"}},
    {" afmoe ", 0, {"\\p{N}+", "\\p{Nd}{1,3}(?=(?:\\p{Nd}{3})*(?!\\p{Nd}))",
        "[一-鿿㐀-䶿\\x{F900}-\\x{FAFF}぀-ゟ゠-ヿ･-ﾟ⼀-⿟]+|[\\x{0E00}-\\x{0E7F}]+|[\\x{0E80}-\\x{0EFF}]+|[\\x{1780}-\\x{17FF}]+|[\\x{1000}-\\x{109F}\\x{AA60}-\\x{AA7F}\\x{A9E0}-\\x{A9FF}]+|[\\x{AC00}-\\x{D7AF}\\x{1100}-\\x{11FF}]+",
        DEEPSEEK3}},
    {" deepseek-coder ", 0, {"[\\r\\n]", "\\s?\\p{L}+", "\\s?\\p{P}+", "[一-龥ࠀ-一가-\\x{D7FF}]+", "\\p{N}"}},
    {" deepseek-llm ", 0, {"[\\r\\n]", "\\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗ"
        "ὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼ\\x{1FBE}ῂ-ῄῆ-ῌῐ-\\x{1FD3}ῖ-\\x{1FDB}ῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤ\\x{2126}ℨ\\x{212A}-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
        "\\s?[!-/:-~！-／：-～‘-‟\\x{3000}-。]+", "\\s+$", "[一-龥ࠀ-一가-\\x{D7FF}]+", "\\p{N}"}},
    {" falcon ", 0, {"[\\p{P}$+<=>^~|`]+", GPT2, "[0-9][0-9][0-9]"}},
    {" starcoder refact command-r smollm codeshell exaone minerva-7b mellum2 ", 0, {"\\p{N}", GPT2}},
    {" gpt-2 phi-2 gigachat a.x-4.0 mellum mpt olmo jais trillion granite-docling exaone4 jina-es jina-de jina-v2-es jina-v2-de jina-v1-en jina-v2-code roberta-bpe modern-bert ", 0, {GPT2}},
    {" poro-chat bloom gpt3-finnish ", 0, {" ?[^\\s(|.,!?…。，、।۔،)]+"}},
    {" viking ", 0, {" ?[^\\s(|.,!?…。，、।۔،)]+", "\\p{N}"}},
    {" bailingmoe bailingmoe2 llada-moe ", 0, {"'(?i:[sdmt]|ll|ve|re)|" WORD "|\\p{N}|" SYMBOLS "[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"}},
    {" seed-coder ", 0, {CONTRACTION "|" WORD "|\\p{N}| ?[^\\s\\p{L}\\p{N}\\r\\n]+|" SPACES}},
    {" exaone-moe ", 0, {CONTRACTION "|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|\\p{N}|" SYMBOLS "[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"}},
    {" superbpe ", 0, {"\\p{N}+", "(?=(?:\\p{Nd}{3})+(?!\\p{Nd}))"}},
    {" laguna ", 0, {"(?:\\r?\\n)+(?:[^\\r\\n]|\\r(?!\\n))*", QWEN2}},
    {" default ", 0, {"[\\p{P}$+<=>^~|]+", GPT2, "\\p{N}+", "[0-9][0-9][0-9]"}},
};
enum { N_RULES = sizeof rules / sizeof *rules, MAX_STEPS = 6, IS_HAN = 12, IS_SPACE = 13 };

// ---- expressions become small programs

enum { SET, RUN, SPLIT, JUMP, REPEAT, AHEAD, NOT_AHEAD_OF, BORDER, LAST, MATCH };
typedef struct { uint64_t ascii[2]; uint32_t cats, but; int negated, n; struct { uint32_t lo, hi; } r[112]; } set;
typedef struct { int op, set, x, y; int least, most; } inst;    // RUN: least to most of a set; REPEAT: the program at pc + 1, then on at x
typedef struct { inst code[256]; int n; set *sets; int n_sets; } program;
typedef struct { const char *p; program *to; int fold; } compiler;

static _Noreturn void broken(const compiler *c) { bare_fail("broken word rule at %s", (int64_t)c->p, 0); }

static uint32_t take_char(compiler *c) {                        // UTF-8, or \x{...}, or an escaped character
    const uint8_t *s = (const uint8_t *)c->p;
    if (*s == '\\') {
        c->p += 2;
        switch (s[1]) {
        case 'r': return '\r';
        case 'n': return '\n';
        case 't': return '\t';
        case 'x': { char *end; uint32_t v = (uint32_t)strtoul(c->p + 1, &end, 16); c->p = end + 1; return v; }
        }
        return s[1];
    }
    int more = *s < 0x80 ? 0 : *s < 0xe0 ? 1 : *s < 0xf0 ? 2 : 3;
    uint32_t v = more ? *s & (0x3fu >> more) : *s;
    for (int i = 1; i <= more; i++) v = v << 6 | (s[i] & 63);
    c->p += more + 1;
    return v;
}

static uint32_t take_category(compiler *c) {                    // after the backslash: s, S is handled by the caller, p{...}
    static const struct { const char *name; uint32_t cats; } known[] = {
        {"{L}", 1 << U_LU | 1 << U_LL | 1 << U_LT | 1 << U_LM | 1 << U_LO}, {"{Lu}", 1 << U_LU}, {"{Ll}", 1 << U_LL}, {"{Lt}", 1 << U_LT},
        {"{Lm}", 1 << U_LM}, {"{Lo}", 1 << U_LO}, {"{M}", 1 << U_M}, {"{Nd}", 1 << U_ND}, {"{N}", 1 << U_ND | 1 << U_N},
        {"{P}", 1 << U_P}, {"{S}", 1 << U_S}, {"{Han}", 1 << IS_HAN}};
    for (size_t i = 0; i < sizeof known / sizeof *known; i++) {
        size_t n = strlen(known[i].name);
        if (!strncmp(c->p, known[i].name, n)) { c->p += n; return known[i].cats; }
    }
    broken(c);
}

static void add_range(compiler *c, set *s, uint32_t lo, uint32_t hi) {
    if (s->n == sizeof s->r / sizeof *s->r) broken(c);
    s->r[s->n].lo = lo; s->r[s->n++].hi = hi;
    if (c->fold && lo == hi && lo >= 'a' && lo <= 'z') {
        add_range(c, s, lo - 32, lo - 32);
        if (lo == 's') add_range(c, s, 0x17f, 0x17f);           // the long s
    }
}

static int new_set(compiler *c) {
    program *p = c->to;
    p->sets = realloc(p->sets, (size_t)(p->n_sets + 1) * sizeof *p->sets);
    if (!p->sets) bare_fail("out of memory", 0, 0);
    p->sets[p->n_sets] = (set){0};
    return p->n_sets++;
}

static int take_set(compiler *c) {                              // one character, a class, or [...]
    int at = new_set(c);
    set *s = &c->to->sets[at];
    if (*c->p != '[') {
        if (c->p[0] == '\\' && (c->p[1] == 'p')) { c->p += 2; s->cats = take_category(c); }
        else if (c->p[0] == '\\' && (c->p[1] == 's' || c->p[1] == 'S')) { s->cats = 1 << IS_SPACE; s->negated = c->p[1] == 'S'; c->p += 2; }
        else { uint32_t v = take_char(c); add_range(c, s, v, v); }
        return at;
    }
    c->p++;
    if (*c->p == '^') { s->negated = 1; c->p++; }
    while (*c->p != ']') {
        if (!*c->p) broken(c);
        if (!strncmp(c->p, "&&[^\\p", 6)) { c->p += 6; s->but = take_category(c); c->p++; continue; }
        if (c->p[0] == '\\' && c->p[1] == 'p') { c->p += 2; s->cats |= take_category(c); continue; }
        if (c->p[0] == '\\' && c->p[1] == 's') { c->p += 2; s->cats |= 1 << IS_SPACE; continue; }
        uint32_t lo = take_char(c), hi = lo;
        if (c->p[0] == '-' && c->p[1] != ']') { c->p++; hi = take_char(c); }
        add_range(c, s, lo, hi);
    }
    c->p++;
    return at;
}

static int emit(compiler *c, inst i) {
    if (c->to->n == 256) broken(c);
    c->to->code[c->to->n] = i;
    return c->to->n++;
}

static void take_either(compiler *c);

static void take_repeat(compiler *c, int *least, int *most) {
    *least = *most = 1;
    if (*c->p == '?') { *least = 0; c->p++; }
    else if (*c->p == '*') { *least = 0; *most = -1; c->p++; }
    else if (*c->p == '+') { *most = -1; c->p++; }
    else if (*c->p == '{') {
        char *end;
        *least = *most = (int)strtol(c->p + 1, &end, 10);
        if (*end == ',') *most = (int)strtol(end + 1, &end, 10);
        c->p = end + 1;
    }
}

static void take_sequence(compiler *c) {
    program *p = c->to;
    while (*c->p && *c->p != '|' && *c->p != ')') {
        int least, most;
        if (*c->p == '$') { c->p++; emit(c, (inst){.op = LAST}); continue; }
        if (!strncmp(c->p, "\\b", 2)) { c->p += 2; emit(c, (inst){.op = BORDER, .set = p->n_sets}); compiler w = {"[\\p{L}\\p{N}\\p{M}_]", p, 0}; take_set(&w); continue; }
        if (*c->p != '(') {
            int s = take_set(c);
            take_repeat(c, &least, &most);
            emit(c, (inst){.op = least == 1 && most == 1 ? SET : RUN, .set = s, .least = least, .most = most});
            continue;
        }
        int ahead = !strncmp(c->p, "(?=", 3) ? AHEAD : !strncmp(c->p, "(?!", 3) ? NOT_AHEAD_OF : 0, fold = c->fold;
        if (!strncmp(c->p, "(?i:", 4)) { c->fold = 1; c->p += 4; }
        else if (ahead || !strncmp(c->p, "(?:", 3)) c->p += 3;
        else broken(c);
        int at = emit(c, (inst){.op = ahead ? ahead : REPEAT});
        take_either(c);
        if (*c->p++ != ')') broken(c);
        emit(c, (inst){.op = MATCH});
        c->fold = fold;
        take_repeat(c, &least, &most);
        p->code[at].x = p->n; p->code[at].least = least; p->code[at].most = most;
    }
}

static void take_either(compiler *c) {
    int jumps[24], n = 0;
    for (;;) {
        int split = emit(c, (inst){.op = SPLIT, .x = c->to->n + 1});
        take_sequence(c);
        if (*c->p != '|') { c->to->code[split] = (inst){.op = JUMP, .x = split + 1}; break; }
        c->p++;
        if (n == 24) broken(c);
        jumps[n++] = emit(c, (inst){.op = JUMP});
        c->to->code[split].y = c->to->n;
    }
    while (n) c->to->code[jumps[--n]].x = c->to->n;
}

static int is_space(uint32_t c) { return (c >= 9 && c <= 13) || c == ' ' || c == 0x85; }

static int is_han(uint32_t c) {
    return (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x20000 && c <= 0x2a6df) || (c >= 0x2a700 && c <= 0x2ebef)
        || (c >= 0xf900 && c <= 0xfaff) || (c >= 0x2f800 && c <= 0x2fa1f);
}

static uint32_t categories(uint32_t c) {                        // as a mask
    int lo = 0, hi = sizeof unicode_ranges / sizeof *unicode_ranges;
    while (hi - lo > 1) { int m = (lo + hi) / 2; if (unicode_ranges[m] >> 4 <= c) lo = m; else hi = m; }
    uint32_t k = unicode_ranges[lo] & 15, mask = 1u << k;
    if (k == U_Z || is_space(c)) mask |= 1 << IS_SPACE;
    if (is_han(c)) mask |= 1 << IS_HAN;
    return mask;
}

static int belongs(const set *s, uint32_t c, uint32_t cats) {
    if (cats & s->but) return 0;
    int in = (cats & s->cats) != 0;
    for (int i = 0; !in && i < s->n; i++) in = c >= s->r[i].lo && c <= s->r[i].hi;
    return in != s->negated;
}

static uint16_t of_ascii[128];

static program *compile(const char *text) {
    program *p = calloc(1, sizeof *p);
    if (!p) bare_fail("out of memory", 0, 0);
    compiler c = {text, p, 0};
    take_either(&c);
    if (*c.p) broken(&c);
    emit(&c, (inst){.op = MATCH});
    for (int i = 0; i < p->n_sets; i++)
        for (uint32_t a = 0; a < 128; a++) if (belongs(&p->sets[i], a, of_ascii[a])) p->sets[i].ascii[a >> 6] |= 1ull << (a & 63);
    return p;
}

// ---- matching

typedef struct { const program *p; const uint32_t *cp; const uint16_t *cats; int64_t from, end; } matcher;

static inline int has(const matcher *m, int s, int64_t i) {
    uint32_t c = m->cp[i];
    const set *t = &m->p->sets[s];
    return c < 128 ? t->ascii[c >> 6] >> (c & 63) & 1 : belongs(t, c, m->cats[i]);
}

static int64_t match(const matcher *m, int pc, int64_t i) {     // the end of the match that begins at i, or -1
    for (;;) {
        const inst *c = &m->p->code[pc];
        switch (c->op) {
        case SET:
            if (i >= m->end || !has(m, c->set, i)) return -1;
            i++; pc++;
            break;
        case RUN: {
            int64_t k = 0, most = c->most < 0 || c->most > m->end - i ? m->end - i : c->most;
            while (k < most && has(m, c->set, i + k)) k++;
            if (k < c->least) return -1;
            pc++;
            while (m->p->code[pc].op == JUMP) pc = m->p->code[pc].x;
            if (m->p->code[pc].op == MATCH) return i + k;
            for (; k > c->least; k--) { int64_t r = match(m, pc, i + k); if (r >= 0) return r; }
            i += k;
            break;
        }
        case SPLIT: { int64_t r = match(m, c->x, i); if (r >= 0) return r; pc = c->y; break; }
        case JUMP: pc = c->x; break;
        case REPEAT: {                                          // what a round has matched is not given back
            int n = 0;
            for (; c->most < 0 || n < c->most; n++) { int64_t r = match(m, pc + 1, i); if (r < 0 || (r == i && n >= c->least)) break; i = r; }
            if (n < c->least) return -1;
            pc = c->x;
            break;
        }
        case AHEAD: if (match(m, pc + 1, i) < 0) return -1; pc = c->x; break;
        case NOT_AHEAD_OF: if (match(m, pc + 1, i) >= 0) return -1; pc = c->x; break;
        case BORDER: if ((i > m->from && has(m, c->set, i - 1)) == (i < m->end && has(m, c->set, i))) return -1; pc++; break;
        case LAST: if (i != m->end) return -1; pc++; break;
        default: return i;
        }
    }
}

// ---- for the tokenizer

static program *steps[N_RULES][MAX_STEPS];

// What T_MARKS holds: 0 and 1 are the two rules of tokenizer.S, others are a row of the table + 2. Unknown names: 0, with a warning.
int32_t split_rule(const char *pre, int32_t *whole, int *bos) {
    char key[80];
    snprintf(key, sizeof key, " %s ", *pre ? pre : "default");
    for (int i = 0; i < N_RULES; i++) if (strstr(rules[i].names, key)) {
        *whole = rules[i].flags & WHOLE;
        *bos = (rules[i].flags & BOS) != 0;
        if (i < 2) return i;
        for (uint32_t a = 0; a < 128; a++) of_ascii[a] = (uint16_t)categories(a);
        for (int s = 0; s < MAX_STEPS && rules[i].steps[s]; s++) if (!steps[i][s]) steps[i][s] = compile(rules[i].steps[s]);
        return i + 2;
    }
    bare_warn("unknown tokenizer pre-rule '%s', falling back to Qwen2 (some tokens may differ)", pre);
    *whole = *bos = 0;
    return 0;
}

// Sets start[i] to 1 where a word begins and to 0 elsewhere, for the n code points cp; start[n] = 1.
void split_words(int32_t rule, const uint32_t *cp, int64_t n, uint8_t *start) {
    memset(start, 0, (size_t)n);
    start[n] = 1;
    if (!n) return;
    start[0] = 1;
    uint16_t *cats = malloc((size_t)n * sizeof *cats);
    if (!cats) bare_fail("out of memory", 0, 0);
    for (int64_t i = 0; i < n; i++) cats[i] = cp[i] < 128 ? of_ascii[cp[i]] : (uint16_t)categories(cp[i]);
    program **p = steps[rule - 2];
    for (int s = 0; s < MAX_STEPS && p[s]; s++) {
        for (int64_t from = 0, end; from < n; from = end) {     // the pieces of the step before
            for (end = from + 1; !start[end]; end++) {}
            matcher m = {p[s], cp, cats, from, end};
            for (int64_t i = from; i < end;) {
                int64_t r = match(&m, 0, i);
                if (r < 0) { i++; continue; }
                start[i] = 1;                                   // an empty match only cuts
                if (r == i) { i++; continue; }
                start[r] = 1;
                i = r;
            }
        }
    }
    free(cats);
}

// The token that is the n bytes at s, or -1. Bytes are written as in the vocabulary.
int32_t split_whole(const tokenizer *t, const char *s, size_t n) {
    static char names[256][2]; static uint8_t len[256];
    if (!len[0]) {
        uint32_t next = 256;
        for (int b = 255; b >= 0; b--) len[b] = 0;
        for (uint32_t b = 0; b < 256; b++) {
            uint32_t c = (b >= '!' && b <= '~') || (b >= 0xa1 && b != 0xad) ? b : next++;
            if (c < 128) { names[b][0] = (char)c; len[b] = 1; }
            else { names[b][0] = (char)(0xc0 | c >> 6); names[b][1] = (char)(0x80 | (c & 63)); len[b] = 2; }
        }
    }
    char text[512];
    size_t k = 0;
    if (n > sizeof text / 2) return -1;
    for (size_t i = 0; i < n; i++) { uint8_t b = (uint8_t)s[i]; text[k] = names[b][0]; text[k + 1] = names[b][1]; k += len[b]; }
    return token_id(t, text, k);
}

// ---- Added tokens (type 4, "user defined": runs of spaces and tabs in Gemma 3, GPT-NeoX and MPT, <table>, <think>): they leave the
// text before it is cut into words, the longest first, whatever the family of the vocabulary.

typedef struct {
    int64_t (*rest)(const void *t, const char *text, size_t len, int32_t *out);      // for the text between them, or NULL: tokenizer.S
    int32_t first[257];                         // where the tokens that begin with each byte are in id
    int32_t id[];                               // by first byte, then the longest first
} added_tokens;

static int64_t tokenize_added(const void *p, const char *text, size_t len, int32_t *out) {
    tokenizer t = *(const tokenizer *)p;
    const added_tokens *a = t.added;
    const int32_t space = t.add_space;
    t.tokenize_fn = a->rest;
    int64_t n = 0;
    size_t from = 0;
    for (size_t i = 0; i < len;) {
        int32_t k = a->first[(uint8_t)text[i]], end = a->first[(uint8_t)text[i] + 1];
        while (k < end && (t.tokens[a->id[k]].len > len - i || memcmp(t.tokens[a->id[k]].s, text + i, t.tokens[a->id[k]].len))) k++;
        if (k == end) { i++; continue; }
        if (i > from) n += tokenize(&t, text + from, i - from, out + n);
        out[n++] = a->id[k];
        from = i += t.tokens[a->id[k]].len;
        t.add_space = space && t.tokens[a->id[k]].len > 1;      // as at the start of a text; never more than len + 1 tokens in all
    }
    return len > from ? n + tokenize(&t, text + from, len - from, out + n) : n;
}

void split_added(tokenizer *t) {
    int32_t count = 0;
    for (int64_t i = 0; t->types && i < t->n_tokens; i++) count += t->types[i] == 4 && t->tokens[i].len;
    if (!count) return;
    added_tokens *a = calloc(1, sizeof *a + (size_t)count * sizeof *a->id);
    if (!a) bare_fail("out of memory", 0, 0);
    int32_t n = 0;
    for (int64_t i = 0; i < t->n_tokens; i++) if (t->types[i] == 4 && t->tokens[i].len) {
        int32_t at = n++;
        const uint8_t head = (uint8_t)t->tokens[i].s[0];
        for (; at; at--) {                      // few and nearly sorted
            const int32_t b = a->id[at - 1];
            const uint8_t h = (uint8_t)t->tokens[b].s[0];
            if (h < head || (h == head && t->tokens[b].len >= t->tokens[i].len)) break;
            a->id[at] = b;
        }
        a->id[at] = (int32_t)i;
        a->first[head + 1]++;
    }
    for (int i = 0; i < 256; i++) a->first[i + 1] += a->first[i];
    a->rest = t->tokenize_fn;
    t->added = a;
    t->tokenize_fn = tokenize_added;
}
