// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The two containers that PyTorch and MLX models come in. Both stay mapped: a tensor is a name, a shape and an address.
// A .bin file is a zip of raw numbers and a pickle, a small program that says what they are. It is read here as data:
// tensors, dictionaries and numbers are understood, everything else is a value without meaning, and nothing is run.
#include "weights.h"
#include "bare.h"
#include "gguf.h"
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void add(weights *all, weight w) {
    if (all->n == all->room) {
        all->room = all->room ? all->room * 2 : 512;
        if (!(all->w = realloc(all->w, (size_t)all->room * sizeof w))) bare_fail("out of memory", 0, 0);
    }
    all->w[all->n++] = w;
}

static int64_t size_of(int64_t type) { return type == TYPE_F32 ? 4 : type == TYPE_F16 || type == TYPE_BF16 ? 2 : 0; }

static int shape_ok(weight *w) {            // sets count; every size up to 2^40
    w->count = 1;
    for (int d = 0; d < w->nd; d++) if (w->shape[d] < 0 || w->shape[d] >> 40 || __builtin_mul_overflow(w->count, w->shape[d], &w->count) || w->count >> 44) return 0;
    return 1;
}

// ---------------------------------------------------------------- safetensors

static void read_safetensors(weights *all, const char *path, const uint8_t *base, uint64_t size) {
    uint64_t head = 0;
    if (size >= 8) memcpy(&head, base, 8);
    if (size < 8 || head > size - 8) bare_fail("%s is truncated", (int64_t)path, 0);
    const json *dir = json_parse((const char *)base + 8, head, path);
    const uint8_t *data = base + 8 + head;
    uint64_t room = size - 8 - head;
    for (const json *t = dir->child; t; t = t->next) {
        if (!strcmp(t->key, "__metadata__")) continue;
        const char *type = json_text(t, "dtype");
        const json *shape = json_get(t, "shape"), *at = json_get(t, "data_offsets");
        if (!type || !shape || shape->kind != J_ARRAY || !at || at->len != 2) bare_fail("%s: %s has no type, shape or place", (int64_t)path, (int64_t)t->key);
        weight w = {.name = t->key, .nd = (int)(shape->len > 4 ? 5 : shape->len)};
        w.type = !strcmp(type, "F32") ? TYPE_F32 : !strcmp(type, "F16") ? TYPE_F16 : !strcmp(type, "BF16") ? TYPE_BF16 : !strcmp(type, "U32") ? TYPE_CODES : TYPE_OTHER;
        double from = at->child->number, to = at->child->next->number;
        if (!(from >= 0 && from <= to && to <= (double)room)) bare_fail("%s: %s lies outside the file, which is truncated", (int64_t)path, (int64_t)t->key);
        w.data = data + (uint64_t)from;
        if (w.nd > 4) w.type = TYPE_OTHER, w.nd = 0;
        int d = 0;
        for (const json *s = shape->child; s && d < w.nd; s = s->next) w.shape[d++] = s->number >= 0 && s->number < 0x1p41 ? (int64_t)s->number : -1;
        int64_t each = w.type == TYPE_CODES ? 4 : size_of(w.type);
        if (!shape_ok(&w) || (each && (double)(w.count * each) != to - from)) bare_fail("%s: the shape of %s does not match its size", (int64_t)path, (int64_t)t->key);
        add(all, w);
    }
}

// ---------------------------------------------------------------- PyTorch: zip + pickle

typedef struct { const uint8_t *base; uint64_t size; const char *path; struct entry { const char *name; uint32_t len; const uint8_t *data; uint64_t bytes; } *e; uint64_t n; } archive;

static uint64_t le(const uint8_t *p, int n) { uint64_t v = 0; memcpy(&v, p, (size_t)n); return v; }

static void read_zip(archive *z) {
    const uint8_t *b = z->base;
    uint64_t end = 0;
    for (uint64_t back = 22; back <= z->size && back < 66000; back++) if (le(b + z->size - back, 4) == 0x06054b50) { end = z->size - back; break; }
    if (!end) bare_fail("%s is not a PyTorch checkpoint of version 1.6 or later, or is truncated", (int64_t)z->path, 0);
    uint64_t n = le(b + end + 10, 2), at = le(b + end + 16, 4);
    if (end >= 20 && le(b + end - 20, 4) == 0x07064b50) {                       // zip64
        uint64_t far = le(b + end - 12, 8);
        if (far > z->size - 56 || le(b + far, 4) != 0x06064b50) bare_fail("%s is a broken zip file", (int64_t)z->path, 0);
        n = le(b + far + 32, 8); at = le(b + far + 48, 8);
    }
    if (n > z->size / 46 || !(z->e = calloc(n + 1, sizeof *z->e))) bare_fail("%s is a broken zip file", (int64_t)z->path, 0);
    for (; z->n < n; z->n++) {
        if (at > z->size || z->size - at < 46 || le(b + at, 4) != 0x02014b50) bare_fail("%s is a broken zip file", (int64_t)z->path, 0);
        const uint8_t *c = b + at;
        uint64_t packed = le(c + 20, 4), bytes = le(c + 24, 4), name = le(c + 28, 2), extra = le(c + 30, 2), local = le(c + 42, 4);
        uint64_t next = at + 46 + name + extra + le(c + 32, 2);
        if (next > z->size) bare_fail("%s is a broken zip file", (int64_t)z->path, 0);
        for (const uint8_t *x = c + 46 + name, *stop = x + extra; stop - x >= 4; x += 4 + le(x + 2, 2)) {
            if (le(x, 2) != 1 || (uint64_t)(stop - x - 4) < le(x + 2, 2)) continue;
            const uint8_t *v = x + 4, *w = v + le(x + 2, 2);                    // only the fields that did not fit
            if (bytes == 0xffffffff && w - v >= 8) bytes = le(v, 8), v += 8;
            if (packed == 0xffffffff && w - v >= 8) packed = le(v, 8), v += 8;
            if (local == 0xffffffff && w - v >= 8) local = le(v, 8);
        }
        if (le(c + 10, 2) || packed != bytes) bare_fail("%s is a compressed zip file, which PyTorch does not write", (int64_t)z->path, 0);
        if (local > z->size || z->size - local < 30 || le(b + local, 4) != 0x04034b50) bare_fail("%s is a broken zip file", (int64_t)z->path, 0);
        uint64_t from = local + 30 + le(b + local + 26, 2) + le(b + local + 28, 2);
        if (from > z->size || bytes > z->size - from) bare_fail("%s is truncated", (int64_t)z->path, 0);
        z->e[z->n] = (struct entry){(const char *)c + 46, (uint32_t)name, b + from, bytes};
        at = next;
    }
}

static const struct entry *entry(const archive *z, const char *end, size_t len) {     // the one with this end of name
    for (uint64_t i = 0; i < z->n; i++) if (z->e[i].len >= len && !memcmp(z->e[i].name + z->e[i].len - len, end, len)) return &z->e[i];
    return NULL;
}

typedef struct thing {
    enum { NOTHING, MARK, INTEGER, TEXT, GLOBAL, TUPLE, STORAGE, TENSOR } kind;
    int64_t number;                         // INTEGER; the type of a STORAGE
    const char *s; size_t len;              // TEXT, GLOBAL (module and name, a space between)
    struct thing *items; int64_t n;         // TUPLE
    const uint8_t *data; uint64_t bytes;    // STORAGE
    weight *w;                              // TENSOR
} thing;

static void *kept(const void *p, size_t n) { void *q = malloc(n + 1); if (!q) bare_fail("out of memory", 0, 0); memcpy(q, p, n); ((char *)q)[n] = 0; return q; }
static int is(const thing *t, int kind, const char *s) { return t->kind == (unsigned)kind && t->len == strlen(s) && !memcmp(t->s, s, t->len); }

static thing storage(const archive *z, const thing *id) {   // ("storage", type, key, device, count)
    static const struct { const char *name; int64_t type; } types[] = {
        {"torch FloatStorage", TYPE_F32}, {"torch HalfStorage", TYPE_F16}, {"torch BFloat16Storage", TYPE_BF16}};
    thing s = {STORAGE, .number = TYPE_OTHER};
    if (id->kind != TUPLE || id->n < 3 || id->items[2].kind != TEXT || id->items[2].len > 200) return (thing){0};
    for (int i = 0; i < 3; i++) if (is(&id->items[1], GLOBAL, types[i].name)) s.number = types[i].type;
    char name[256];
    int n = snprintf(name, sizeof name, "/data/%.*s", (int)id->items[2].len, id->items[2].s);
    const struct entry *e = entry(z, name, (size_t)n);
    if (!e) bare_fail("%s: the numbers %s are missing", (int64_t)z->path, (int64_t)name);
    s.data = e->data; s.bytes = e->bytes;
    return s;
}

static thing call(const archive *z, const thing *f, const thing *a) {
    if (f->kind != GLOBAL || a->kind != TUPLE) return (thing){0};
    if (is(f, GLOBAL, "torch._utils _rebuild_parameter") && a->n) return a->items[0];
    if (!is(f, GLOBAL, "torch._utils _rebuild_tensor_v2") || a->n < 4) return (thing){0};
    const thing *s = a->items, *shape = s + 2, *stride = s + 3;         // storage, first number, shape, stride
    if (s->kind != STORAGE || s[1].kind != INTEGER || shape->kind != TUPLE || stride->kind != TUPLE || stride->n != shape->n) return (thing){0};
    weight w = {.type = shape->n > 4 ? TYPE_OTHER : s->number, .nd = shape->n > 4 ? 0 : (int)shape->n};
    for (int d = 0; d < w.nd; d++) w.shape[d] = shape->items[d].number;
    if (!shape_ok(&w)) bare_fail("%s: a tensor has an impossible shape", (int64_t)z->path, 0);
    int64_t step = 1, each = size_of(w.type);
    for (int d = w.nd - 1; d >= 0; step *= w.shape[d--])
        if (w.shape[d] > 1 && stride->items[d].number != step) w.type = TYPE_OTHER;        // transposed or cut out: no weight of a model is
    if (each && (s[1].number < 0 || s[1].number >> 44 || (uint64_t)((s[1].number + w.count) * each) > s->bytes)) bare_fail("%s: a tensor lies outside its numbers", (int64_t)z->path, 0);
    w.data = s->data + s[1].number * each;
    return (thing){TENSOR, .w = kept(&w, sizeof w)};
}

static void read_torch(weights *all, const char *path, const uint8_t *base, uint64_t size) {
    archive z = {.base = base, .size = size, .path = path};
    read_zip(&z);
    const struct entry *e = entry(&z, "/data.pkl", 9);
    if (!e) bare_fail("%s holds no PyTorch checkpoint", (int64_t)path, 0);
    const uint8_t *p = e->data, *end = p + e->bytes;
    int64_t depth = 0, deepest = 0, n_memo = 0, room_memo = 0;
    thing *stack = NULL, *memo = NULL;
    #define NEED(k) do { if ((uint64_t)(end - p) < (uint64_t)(k)) goto bad; } while (0)
    #define HAVE(k) do { if (depth < (k)) goto bad; } while (0)
    #define PUSH(...) do { \
        thing pushed = __VA_ARGS__; \
        if (depth == deepest && !(stack = realloc(stack, (size_t)(deepest = deepest * 2 + 256) * sizeof *stack))) bare_fail("out of memory", 0, 0); \
        stack[depth++] = pushed; } while (0)
    #define MEMO(at) do { \
        int64_t to = (int64_t)(at); \
        HAVE(1); \
        if (to > 1 << 26) goto bad; \
        if (to >= room_memo) { int64_t was = room_memo; room_memo = to * 2 + 256; if (!(memo = realloc(memo, (size_t)room_memo * sizeof *memo))) bare_fail("out of memory", 0, 0); memset(memo + was, 0, (size_t)(room_memo - was) * sizeof *memo); } \
        memo[to] = stack[depth - 1]; if (to >= n_memo) n_memo = to + 1; } while (0)
    #define TO_MARK(first) int64_t first = depth; while (first > 0 && stack[first - 1].kind != MARK) first--; if (!first) goto bad
    #define TUPLE_OF(k) do { int64_t taken = (k); HAVE(taken); thing made = {.kind = TUPLE, .n = taken, .items = kept(stack + depth - taken, (size_t)taken * sizeof *stack)}; depth -= taken; PUSH(made); } while (0)
    while (p < end) {
        uint8_t op = *p++;
        uint64_t k;
        switch (op) {
        case 0x80: NEED(1); p++; break;                                             // protocol
        case 0x95: NEED(8); p += 8; break;                                          // frame
        case '.': goto done;
        case '(': PUSH({.kind = MARK}); break;
        case 'N': case 0x88: case 0x89: case ']': case '}': case 0x8f: PUSH({.kind = NOTHING}); break;
        case ')': PUSH({.kind = TUPLE}); break;
        case 'K': NEED(1); PUSH({INTEGER, .number = p[0]}); p++; break;
        case 'M': NEED(2); PUSH({INTEGER, .number = (int64_t)le(p, 2)}); p += 2; break;
        case 'J': NEED(4); PUSH({INTEGER, .number = (int32_t)le(p, 4)}); p += 4; break;
        case 0x8a: NEED(1); k = *p++; NEED(k); PUSH({INTEGER, .number = k <= 8 ? (int64_t)le(p, (int)k) : -1}); p += k; break;
        case 'G': NEED(8); PUSH({.kind = NOTHING}); p += 8; break;
        case 'X': case 'B': case 'T': NEED(4); k = le(p, 4); p += 4; NEED(k); PUSH({TEXT, .s = (const char *)p, .len = k}); p += k; break;
        case 0x8c: case 'C': case 'U': NEED(1); k = *p++; NEED(k); PUSH({TEXT, .s = (const char *)p, .len = k}); p += k; break;
        case 'c': {                                                                 // module \n name \n
            const uint8_t *a = memchr(p, '\n', (size_t)(end - p)), *b = a ? memchr(a + 1, '\n', (size_t)(end - a - 1)) : NULL;
            if (!b) goto bad;
            char *s = kept(p, (size_t)(b - p));
            s[a - p] = ' ';
            PUSH({GLOBAL, .s = s, .len = (size_t)(b - p)});
            p = b + 1;
            break;
        }
        case 0x93: {                                                                // the same from the stack
            HAVE(2);
            const thing *m = &stack[depth - 2], *f = m + 1;
            if (m->kind != TEXT || f->kind != TEXT) goto bad;
            char *s = kept(m->s, m->len + 1 + f->len);
            s[m->len] = ' ';
            memcpy(s + m->len + 1, f->s, f->len);
            thing g = {GLOBAL, .s = s, .len = m->len + 1 + f->len};
            depth -= 2;
            PUSH(g);
            break;
        }
        case 'q': NEED(1); MEMO(*p); p++; break;
        case 'r': NEED(4); MEMO(le(p, 4)); p += 4; break;
        case 0x94: MEMO(n_memo); break;
        case 'h': NEED(1); k = *p++; if ((int64_t)k >= n_memo) goto bad; PUSH(memo[k]); break;
        case 'j': NEED(4); k = le(p, 4); p += 4; if ((int64_t)k >= n_memo) goto bad; PUSH(memo[k]); break;
        case 0x85: TUPLE_OF(1); break;
        case 0x86: TUPLE_OF(2); break;
        case 0x87: TUPLE_OF(3); break;
        case 't': { TO_MARK(from); int64_t many = depth - from; TUPLE_OF(many); stack[depth - 2] = stack[depth - 1]; depth--; break; }
        case 'Q': { HAVE(1); thing s = storage(&z, &stack[depth - 1]); stack[depth - 1] = s; break; }
        case 'R': case 0x81: { HAVE(2); thing v = call(&z, &stack[depth - 2], &stack[depth - 1]); depth--; stack[depth - 1] = v; break; }
        case 'b': case 'a': HAVE(2); depth--; break;
        case 'e': case 0x90: { TO_MARK(from); depth = from - 1; HAVE(1); break; }
        case '0': HAVE(1); depth--; break;
        case 's': case 'u': {                                                       // dictionary[key] = value, one or up to the mark
            int64_t from;
            if (op == 's') { HAVE(3); from = depth - 2; } else { TO_MARK(at); from = at; }
            for (int64_t i = from; i + 1 < depth; i += 2) {
                if (stack[i].kind != TEXT || stack[i + 1].kind != TENSOR) continue;
                weight w = *stack[i + 1].w;
                w.name = kept(stack[i].s, stack[i].len);
                add(all, w);
            }
            depth = op == 's' ? from : from - 1;
            HAVE(1);
            break;
        }
        default: bare_fail("%s: its pickle has the operation %lld, which no checkpoint of weights needs", (int64_t)path, op);
        }
    }
bad:
    bare_fail("%s: its pickle is broken", (int64_t)path, 0);
done:
    free(stack); free(memo); free(z.e);
}

// ---------------------------------------------------------------- the files of a folder

static void read_file(weights *all, const char *folder, const char *name) {
    char *path;
    if (asprintf(&path, "%s/%s", folder, name) < 0) bare_fail("out of memory", 0, 0);
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size < 32) bare_fail("cannot read %s", (int64_t)path, 0);
    const uint8_t *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) bare_fail("cannot map %s", (int64_t)path, 0);
    size_t n = strlen(name);
    if (n > 12 && !strcmp(name + n - 12, ".safetensors")) read_safetensors(all, path, base, (uint64_t)st.st_size);
    else read_torch(all, path, base, (uint64_t)st.st_size);
}

static int by_name(const void *a, const void *b) { return strcmp(((const weight *)a)->name, ((const weight *)b)->name); }

void weights_read(weights *all, const char *folder) {
    static const struct { const char *index, *start, *end; } kinds[] = {
        {"model.safetensors.index.json", "", ".safetensors"}, {"pytorch_model.bin.index.json", "pytorch_model", ".bin"}};
    for (int k = 0; k < 2 && !all->n; k++) {
        const json *map = json_get(json_file(folder, kinds[k].index), "weight_map");
        if (map) {                                                              // the files it names, each once
            for (const json *m = map->child; m; m = m->next) {
                const json *b = map->child;
                if (m->kind != J_STRING || strchr(m->s, '/')) bare_fail("%s names an impossible file", (int64_t)kinds[k].index, 0);
                while (b != m && strcmp(b->s, m->s)) b = b->next;
                if (b == m) read_file(all, folder, m->s);
            }
            continue;
        }
        DIR *d = opendir(folder);
        if (!d) bare_fail("cannot open %s", (int64_t)folder, 0);
        for (struct dirent *f; (f = readdir(d));) {
            size_t n = strlen(f->d_name), e = strlen(kinds[k].end), s = strlen(kinds[k].start);
            if (n < e || strcmp(f->d_name + n - e, kinds[k].end) || strncmp(f->d_name, kinds[k].start, s)) continue;
            if (f->d_name[0] == '.' || !strncmp(f->d_name, "consolidated", 12) || !strncmp(f->d_name, "adapter", 7)) continue;     // the same weights again; a LoRA
            read_file(all, folder, f->d_name);
        }
        closedir(d);
    }
    if (!all->n) bare_fail("%s has no .safetensors file and no pytorch_model.bin", (int64_t)folder, 0);
    qsort(all->w, (size_t)all->n, sizeof *all->w, by_name);
    for (int64_t i = 1; i < all->n; i++) if (!strcmp(all->w[i].name, all->w[i - 1].name)) bare_fail("%s is there twice", (int64_t)all->w[i].name, 0);
}

const weight *weights_find(const weights *all, const char *name) {
    weight key = {.name = name};
    return bsearch(&key, all->w, (size_t)all->n, sizeof key, by_name);
}
