// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// The directory of a mapped GGUF or .bare file: load.c.
#pragma once
#include <stdint.h>
#include <string.h>

#define BARE_MAGIC   0x45524142u                    // "BARE"
#define BARE_VERSION 3
#define GGUF_MAGIC   0x46554747u

typedef struct { const char *name; uint64_t len; uint64_t dims[4]; int64_t type; uint64_t off; } gtensor;

typedef struct {
    const uint8_t *base, *cur, *end;
    const char *path;
    uint64_t n_tensors, n_kv;
    gtensor *tensors;
    const uint8_t *data;
    // from gfile_open
    uint32_t magic, version;
    char arch[64];
    int64_t align, n_layer, n_extra, n_tokens;      // n_extra: layers that only predict further tokens, among n_layer
    const struct source *from;                      // of each tensor when it is not in the file: hub.h
} gfile;

void gfile_open(gfile *f, const char *path);        // maps the file and reads its directory; exits when it cannot be read
const uint8_t *gfile_map(const char *path, size_t *size, int *fd);     // the file, or all files of a model in several: parts.c. fd -1: several
int gfile_where(const uint8_t *p, int64_t *off);    // a descriptor without caching and the offset there of an address in a mapped model
int gfile_parts(const char *path);                  // how many they are, by the name
void gfile_parse(gfile *f, const uint8_t *base, size_t size, const char *path);
void gfile_close(gfile *f);
int64_t gfile_bytes(const gfile *f, const gtensor *t);      // of its weights; -1: unknown type or impossible shape, -2: outside the file
const gtensor *find_tensor(const gfile *f, const char *name);

static inline int is_bare_tile(int64_t type) { return (type >= 36 && type <= 47 && type != 39) || (type >= 50 && type <= 56); }     // TYPE_B4..TYPE_BP4 + VQ2/VQ3 + v3 B4S..VQ3S, not MXFP4
static inline int is_bare_v3_tile(int64_t type) { return type >= 52 && type <= 55; }                                                 // 32x128 superblock tiles (B4S, B4AS, VQ2S, VQ3S)

// rows (1 to 32) x cols weights of a row of tiles
void bare_untile(int64_t type, const uint8_t *tile, int64_t cols, int64_t rows, float *out);
