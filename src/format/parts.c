// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// Maps a model file. A GGUF model in several files (NAME-00001-of-00004.gguf, ...) becomes one: its files are mapped one after
// the other, behind a directory with the tensors of all of them. The readers see a single file, and no weight is copied.
#include "gfile.h"
#include "bare.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define PAGE(n) (((n) + 16383) & ~(size_t)16383)
#define TAIL 20                                             // of "-00001-of-00004.gguf"

int gfile_parts(const char *path) {                         // number of files of the model, 1: a single one
    size_t n = strlen(path);
    int no, of, end = 0;
    if (n <= TAIL || sscanf(path + n - TAIL, "-%5d-of-%5d.gguf%n", &no, &of, &end) != 2 || end != TAIL) return 1;
    return no >= 1 && of >= no ? of : 1;
}

// The files behind the mapped models, for who reads them past the page cache
static struct { const uint8_t *at; size_t size; char *path; int fd; } where[4096]; static int n_where;
static void remember(const uint8_t *at, size_t size, const char *path) {
    if (n_where < 4096) { where[n_where].at = at; where[n_where].size = size; where[n_where].path = strdup(path); where[n_where++].fd = -1; }
}
int gfile_where(const uint8_t *p, int64_t *off) {
    for (int i = n_where - 1; i >= 0; i--) if (p >= where[i].at && p < where[i].at + where[i].size) {
        int fd = __atomic_load_n(&where[i].fd, __ATOMIC_ACQUIRE), none = -1;
        if (fd < 0) {
            int mine = open(where[i].path, O_RDONLY);
            if (mine < 0) bare_die("cannot open %s: %s", where[i].path, strerror(errno));
            fcntl(mine, F_NOCACHE, 1);
            if (__atomic_compare_exchange_n(&where[i].fd, &none, mine, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) fd = mine; else { close(mine); fd = none; }
        }
        *off = p - where[i].at;
        return fd;
    }
    bare_fail("an address outside of the model file", 0, 0);
}

static const uint8_t *map_file(const char *path, size_t *size, int *fd) {
    struct stat st;
    *fd = open(path, O_RDONLY);
    if (*fd < 0) bare_die("cannot open %s: %s", path, strerror(errno));
    if (fstat(*fd, &st)) bare_die("cannot read %s: %s", path, strerror(errno));
    if (S_ISDIR(st.st_mode)) bare_die("%s is a directory (expected a .gguf, .bare or .br file)", path);
    if (st.st_size < 24) bare_die("%s is too small (%lld bytes) to be a valid model file", path, (long long)st.st_size);
    *size = (size_t)st.st_size;
    const uint8_t *p = mmap(NULL, *size, PROT_READ, MAP_SHARED, *fd, 0);
    if (p == MAP_FAILED) bare_die("cannot map %s: %s", path, strerror(errno));
    return p;
}

// Bytes from the address of the first tensor's entry to the end of the directory; *at: that address
static size_t directory(const gfile *f, const uint8_t **at) {
    *at = f->n_tensors ? (const uint8_t *)f->tensors[0].name - 8 : f->cur;
    return (size_t)(f->cur - *at);
}

const uint8_t *gfile_map(const char *path, size_t *size, int *fd) {
    int parts = gfile_parts(path);
    if (parts == 1) { const uint8_t *one = map_file(path, size, fd); remember(one, *size, path); return one; }
    size_t stem = strlen(path) - TAIL, head = 0, total = 0;
    struct part { char *path; gfile f; size_t size; int fd; } *p = calloc((size_t)parts, sizeof *p);
    if (!p) bare_fail("out of memory", 0, 0);
    uint64_t tensors = 0;
    const uint8_t *dir;
    for (int i = 0; i < parts; i++) {
        if (asprintf(&p[i].path, "%.*s-%05d-of-%05d.gguf", (int)stem, path, i + 1, parts) < 0) bare_fail("out of memory", 0, 0);
        const uint8_t *base = map_file(p[i].path, &p[i].size, &p[i].fd);
        gfile_parse(&p[i].f, base, p[i].size, p[i].path);
        if (p[i].f.magic != GGUF_MAGIC) bare_fail("%s is not a GGUF file", (int64_t)p[i].path, 0);
        head += directory(&p[i].f, &dir);
        if (!i) head += (size_t)(dir - base);               // the metadata is that of the first file
        tensors += p[i].f.n_tensors;
        total += PAGE(p[i].size);
    }
    size_t front = PAGE(head + 4096), align = (size_t)p[0].f.align;
    uint8_t *all = mmap(NULL, front + total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0), *o = all, *to = all + front;
    if (all == MAP_FAILED) bare_fail("cannot map %s", (int64_t)path, 0);
    size_t data = (head + align - 1) / align * align;       // where the readers count from
    for (int i = 0; i < parts; i++) {
        const gfile *f = &p[i].f;
        size_t bytes = directory(f, &dir);
        if (!i) { memcpy(o, f->base, (size_t)(dir - f->base)); memcpy(o + 8, &tensors, 8); o += dir - f->base; }
        memcpy(o, dir, bytes);
        uint64_t shift = (uint64_t)(to - all) + (uint64_t)(f->data - f->base) - data;
        for (uint64_t t = 0; t < f->n_tensors; t++) {       // the offset ends the entry of a tensor
            const uint8_t *next = t + 1 < f->n_tensors ? (const uint8_t *)f->tensors[t + 1].name - 8 : f->cur;
            uint64_t off = f->tensors[t].off + shift;
            if (f->tensors[t].off > p[i].size) bare_fail("corrupt tensor directory in %s", (int64_t)p[i].path, 0);
            memcpy(o + (next - dir) - 8, &off, 8);
        }
        o += bytes;
        if (mmap(to, p[i].size, PROT_READ, MAP_SHARED | MAP_FIXED, p[i].fd, 0) == MAP_FAILED) bare_fail("cannot map %s", (int64_t)p[i].path, 0);
        remember(to, p[i].size, p[i].path);
        to += PAGE(p[i].size);
        close(p[i].fd);
    }
    for (int i = 0; i < parts; i++) { gfile_close(&p[i].f); free(p[i].path); }
    free(p);
    *size = front + total;
    *fd = -1;
    return all;
}
