// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The parts of the tokenizer that work on many merges: the table of all of them, built by every core,
// and long runs of text. Those take the next merge from a heap, O(n log n) in all, where the search of
// tokenizer.S through every pair is O(n^2): the same merges in the same order.
#include "bare.h"
#include <arm_acle.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { CHUNK = 2048, AHEAD = 16 };
#define NONE UINT32_MAX

typedef __typeof__(*((tokenizer *)0)->pairs) entry;                 // as find_merge of tokenizer.S reads it
static inline uint64_t key_of(int32_t a, int32_t b) { return (uint32_t)a | (uint64_t)(uint32_t)b << 32; }
static inline uint64_t hash_of(int32_t a, int32_t b) { return __crc32cd(~0u, key_of(a, b)); }

// ---------------------------------------------------------------- table of the merges

struct table_job { const tokenizer *t; const uint8_t **start; entry *out; };

static void table_chunk(void *ctx, size_t c) {
    const struct table_job *j = ctx;
    const uint8_t *p = j->start[c];
    int64_t end = ((int64_t)c + 1) * CHUNK < j->t->n_merges ? ((int64_t)c + 1) * CHUNK : j->t->n_merges;
    char both[4096];                                                // Command R has merges of 1024 bytes
    for (int64_t rank = (int64_t)c * CHUNK; rank < end; rank++) {
        uint64_t len;                                               // "left right"
        memcpy(&len, p, 8);
        p += 8;
        const uint8_t *cut = len <= sizeof both ? memchr(p, ' ', len) : NULL;
        if (!cut) bare_fail("corrupt merge %lld", rank, 0);
        size_t left = (size_t)(cut - p), right = len - left - 1;
        memcpy(both, p, left);
        memcpy(both + left, cut + 1, right);
        int32_t a = token_id(j->t, (const char *)p, left), b = token_id(j->t, (const char *)cut + 1, right);
        int32_t id = token_id(j->t, both, left + right);
        if ((a | b | id) < 0) bare_fail("merge %lld uses unknown tokens", rank, 0);
        j->out[rank] = (entry){a, b, (int32_t)rank, id};
        p += len;
    }
}

// Fills pairs and pairs_mask. The strings are looked up in parallel, then inserted by rank.
void merge_table(tokenizer *t) {
    int64_t n = t->n_merges;
    size_t chunks = (size_t)(n + CHUNK - 1) / CHUNK, size = (size_t)1 << (64 - __builtin_clzll((uint64_t)n * 2));
    const uint8_t *p = t->merges;                                   // bounds were checked while parsing the file
    struct table_job j = {t, malloc(chunks * sizeof *j.start), malloc((size_t)n * sizeof *j.out)};
    entry *table = malloc(size * sizeof *table);
    if (!j.start || !j.out || !table) bare_fail("out of memory", 0, 0);
    for (int64_t rank = 0; rank < n; rank++) {
        uint64_t len;
        memcpy(&len, p, 8);
        if (rank % CHUNK == 0) j.start[rank / CHUNK] = p;
        p += 8 + len;
    }
    dispatch_apply_f(chunks, DISPATCH_APPLY_AUTO, &j, table_chunk);
    memset(table, 0xff, size * sizeof *table);
    for (int64_t i = 0; i < n; i++) {
        if (i + AHEAD < n) __builtin_prefetch(&table[hash_of(j.out[i + AHEAD].a, j.out[i + AHEAD].b) & (size - 1)], 1);
        uint64_t h = hash_of(j.out[i].a, j.out[i].b) & (size - 1);
        while (table[h].id >= 0) h = (h + 1) & (size - 1);
        table[h] = j.out[i];
    }
    t->pairs = (void *)table;
    t->pairs_mask = size - 1;
    free(j.start);
    free(j.out);
}

// ---------------------------------------------------------------- long runs

typedef struct { uint32_t rank; int32_t id; } merge;                // rank NONE: the two do not merge

static inline merge by_rank(const tokenizer *t, int32_t a, int32_t b) {
    for (uint64_t h = hash_of(a, b);; h++) {
        const entry *e = &t->pairs[h & t->pairs_mask];
        if (e->id < 0) return (merge){NONE, 0};
        if (e->a == a && e->b == b) return (merge){(uint32_t)e->rank, e->id};
    }
}

// SentencePiece without a list of merges: two tokens whose text together is a token, best score first
static inline merge by_score(const tokenizer *t, int32_t a, int32_t b) {
    char both[1024];
    if ((a | b) < 0 || t->tokens[a].len + t->tokens[b].len > sizeof both) return (merge){NONE, 0};
    memcpy(both, t->tokens[a].s, t->tokens[a].len);
    memcpy(both + t->tokens[a].len, t->tokens[b].s, t->tokens[b].len);
    int32_t id = token_id(t, both, t->tokens[a].len + t->tokens[b].len);
    if (id < 0 || !(t->scores[id] > -INFINITY)) return (merge){NONE, 0};
    float score = t->scores[id] + 0.0f;                             // -0 and 0 are equal
    int32_t bits;
    memcpy(&bits, &score, 4);
    return (merge){(uint32_t)bits ^ (uint32_t)~(bits >> 31) >> 1, id};     // lower for a higher score
}

static inline void sift_down(uint64_t *heap, int64_t n, int64_t at, uint64_t key) {
    for (int64_t kid; (kid = 2 * at + 1) < n; at = kid) {
        kid += kid + 1 < n && heap[kid + 1] < heap[kid];
        if (heap[kid] >= key) break;
        heap[at] = heap[kid];
    }
    heap[at] = key;
}

static inline void push(uint64_t *heap, int64_t at, uint64_t key) {
    for (int64_t up; at > 0 && heap[up = (at - 1) / 2] > key; at = up) heap[at] = heap[up];
    heap[at] = key;
}

// Lowest rank first, leftmost first. The heap holds rank and place of each pair; a pair that has changed
// since stays there, and is told by its rank.
static inline __attribute__((always_inline)) int64_t merge_all(const tokenizer *t, int32_t *ids, int64_t n,
                                                               merge (*find)(const tokenizer *, int32_t, int32_t)) {
    if (n < 2) return n;
    struct { merge m; int32_t next, prev; } *at = malloc((size_t)n * sizeof *at);   // m: with the next token
    uint64_t *heap = malloc((size_t)n * 2 * sizeof *heap);          // n - 1 pairs, and one more after each merge
    if (!at || !heap) bare_fail("out of memory", 0, 0);
    int64_t size = 0, kept = 0;
    #define SET(I, NEXT) do { \
        at[I].m = (NEXT) < n ? find(t, ids[I], ids[NEXT]) : (merge){NONE, 0}; \
        if (at[I].m.rank != NONE) push(heap, size++, (uint64_t)at[I].m.rank << 32 | (uint64_t)(I)); \
    } while (0)
    for (int64_t i = 0; i < n; i++) {
        at[i].next = (int32_t)(i + 1);
        at[i].prev = (int32_t)(i - 1);
        SET(i, i + 1);
    }
    while (size) {
        uint64_t top = heap[0];
        if (--size) sift_down(heap, size, 0, heap[size]);
        int64_t i = (int64_t)(top & UINT32_MAX);
        if (at[i].m.rank != top >> 32) continue;
        int64_t gone = at[i].next, next = at[gone].next, prev = at[i].prev;
        ids[i] = at[i].m.id;
        at[gone].m.rank = NONE;
        at[i].next = (int32_t)next;
        if (next < n) at[next].prev = (int32_t)i;
        SET(i, next);
        if (prev >= 0) SET(prev, i);
    }
    #undef SET
    for (int64_t i = 0; i < n; i = at[i].next) ids[kept++] = ids[i];
    free(at);
    free(heap);
    return kept;
}

int64_t merge_long(const tokenizer *t, int32_t *ids, int64_t n) { return merge_all(t, ids, n, by_rank); }
int64_t merge_by_score(const tokenizer *t, int32_t *ids, int64_t n) { return merge_all(t, ids, n, by_score); }
