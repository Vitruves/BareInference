// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// bare convert: GGUF, PyTorch or MLX -> .bare/.br, the same weights. bare quantiz: all of them -> .bare/.br with smaller weights. The work is in load.c, bare_pack_file_ex.
#include "cli.h"
#include "gfile.h"
#include "gguf.h"
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>

double cli_now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

int64_t cli_cores(int level) {
    int32_t cores = 0;
    size_t size = sizeof cores;
    if (!sysctlbyname(level ? "hw.perflevel1.physicalcpu" : "hw.perflevel0.physicalcpu", &cores, &size, NULL, 0) && cores > 0) return cores;
    return level ? 0 : 4;
}

int cli_cpu_ok(void) {
#ifdef BARE_M1
    return 1;
#else
    int32_t i8mm = 0;
    size_t size = sizeof i8mm;
    return !sysctlbyname("hw.optional.arm.FEAT_I8MM", &i8mm, &size, NULL, 0) && i8mm;
#endif
}

const char *cli_type(int64_t type) {
    static const char *const names[] = {
        [TYPE_F32] = "F32", [TYPE_F16] = "F16", [TYPE_BF16] = "BF16", [TYPE_Q4_0] = "Q4_0", [TYPE_Q4_1] = "Q4_1", [TYPE_Q5_0] = "Q5_0",
        [TYPE_Q5_1] = "Q5_1", [TYPE_Q8_0] = "Q8_0", [TYPE_Q2_K] = "Q2_K", [TYPE_Q3_K] = "Q3_K", [TYPE_Q4_K] = "Q4_K", [TYPE_Q5_K] = "Q5_K",
        [TYPE_Q6_K] = "Q6_K", [TYPE_IQ3_XXS] = "IQ3_XXS", [TYPE_IQ3_S] = "IQ3_S", [TYPE_IQ4_NL] = "IQ4_NL", [TYPE_IQ4_XS] = "IQ4_XS", [TYPE_TQ1_0] = "TQ1_0", [TYPE_TQ2_0] = "TQ2_0", [TYPE_MXFP4] = "MXFP4",
        [TYPE_B2] = "B2", [TYPE_B3] = "B3", [TYPE_B4] = "B4", [TYPE_B4A] = "B4A", [TYPE_B4I] = "B4I", [TYPE_B4M] = "B4M", [TYPE_B5] = "B5",
        [TYPE_B6] = "B6", [TYPE_B8] = "B8", [TYPE_B16] = "B16", [TYPE_BP4] = "BP4", [TYPE_VQ2] = "VQ2", [TYPE_VQ3] = "VQ3",
        [TYPE_B4S] = "B4S", [TYPE_B4AS] = "B4AS", [TYPE_VQ2S] = "VQ2S", [TYPE_VQ3S] = "VQ3S", [TYPE_B12] = "B12"};
    const char *s = type >= 0 && type < (int64_t)(sizeof names / sizeof *names) ? names[type] : NULL;
    return s ? s : "unknown";
}

static const struct { const char *name; const char *label; int64_t type; } formats[] = {
    [PACK_AUTO] = {"", "auto", 0},            [PACK_B2]   = {"-b2", "B2", TYPE_B2},
    [PACK_B3]   = {"-b3", "B3", TYPE_B3},      [PACK_B4]   = {"-b4", "B4", TYPE_B4},
    [PACK_B4A]  = {"-b4a", "B4A", TYPE_B4A},   [PACK_B5]   = {"-b5", "B5", TYPE_B5},
    [PACK_B6]   = {"-b6", "B6", TYPE_B6},      [PACK_B8]   = {"-b8", "B8", TYPE_B8},
    [PACK_B16]  = {"-b16", "B16", TYPE_B16},   [PACK_BP4]  = {"-bp4", "BP4", TYPE_BP4},
    [PACK_VQ2]  = {"-vq2", "VQ2", TYPE_VQ2},   [PACK_VQ2M] = {"-vq2m", "VQ2M", TYPE_VQ2},
    [PACK_VQ3]  = {"-vq3", "VQ3", TYPE_VQ3},   [PACK_B4S]  = {"-b4s", "B4S", TYPE_B4S},
    [PACK_B4AS] = {"-b4as", "B4AS", TYPE_B4AS}, [PACK_VQ2S] = {"-vq2s", "VQ2S", TYPE_VQ2S},
    [PACK_VQ3S] = {"-vq3s", "VQ3S", TYPE_VQ3S}, [PACK_B12] = {"-b12", "B12", TYPE_B12}};

static uint32_t magic(const char *path) {
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode))
        bare_die("%s is a directory (expected a model file)", path);
    uint32_t m = 0;
    FILE *f = fopen(path, "rb");
    if (!f) bare_die("cannot open %s: %s", path, strerror(errno));
    if (fread(&m, 4, 1, f) != 1) m = 0;
    fclose(f);
    return m;                                   // whatever else is wrong, gfile_open says it
}

static int ends(const char *s, const char *end) { size_t n = strlen(s), e = strlen(end); return n > e && !strcmp(s + n - e, end); }

static void strip_bare_suffix(char *stem) {
    static const char *const sufs[] = {
        "-vq2s", "-vq3s", "-vq2m", "-vq2", "-vq3", "-b4as", "-b4s", "-bp4", "-b4a", "-b4i", "-b4m", "-b16", "-b12",
        "-b2", "-b3", "-b4", "-b5", "-b6", "-b8"
    };
    size_t n = strlen(stem);
    const char *base = strrchr(stem, '/');
    size_t min_len = base ? (size_t)(base - stem) + 2 : 2;
    for (size_t i = 0; i < sizeof sufs / sizeof *sufs; i++) {
        size_t e = strlen(sufs[i]);
        if (n >= e + min_len && strncasecmp(stem + n - e, sufs[i], e) == 0) {
            stem[n - e] = 0;
            return;
        }
    }
}

static const char *fmt_bytes(int64_t bytes, char *buf, size_t cap) {
    double b = (double)bytes;
    if (b >= 1073741824.0) snprintf(buf, cap, "%.2f GiB", b / 1073741824.0);
    else snprintf(buf, cap, "%.1f MiB", b / 1048576.0);
    return buf;
}

static char *stem_of(const char *in, const char *extension, int replace_suf) {          // of the default names; to be freed
    size_t n = strlen(in);
    if (extension && ends(in, extension)) n -= strlen(extension);
    if (gfile_parts(in) > 1) n -= strlen("-00001-of-00004");
    char *stem = strndup(in, n);
    if (!stem) bare_die("out of memory");
    if (replace_suf) strip_bare_suffix(stem);
    return stem;
}

static int pack(const char *in, const char *out, const char *extension, const char *out_ext, int replace_suf) {
    char *stem = stem_of(in, extension, replace_suf);

    struct stat st;
    int64_t in_bytes = (!stat(in, &st) && S_ISREG(st.st_mode) && gfile_parts(in) == 1) ? (int64_t)st.st_size : 0;
    char resolved_out[PATH_MAX] = "", label[64] = "";
    double t0 = cli_now();
    cli_pack_start();
    int64_t size = bare_pack_file_ex(in, out, opt.format, stem, out_ext,
                                     resolved_out, sizeof resolved_out, label, sizeof label);
    cli_load_stop();
    const char *shown_out = resolved_out[0] ? resolved_out : (out ? out : in);
    const char *shown_lbl = label[0] ? label : formats[opt.format].label;
    if (size < 0) {
        if (errno == EEXIST)
            bare_err("refusing to overwrite existing file %s (use -o to choose another path)", shown_out);
        else
            bare_err("cannot write %s: %s", shown_out, strerror(errno));
        free(stem);
        return 1;
    }
    if (!size && opt.format) {
        bare_warn("nothing to do: %s is already in %s", in, shown_lbl);
    } else if (!size) {
        bare_err("%s has no convertible layer matrices", in);
    } else {
        char s_out[32], s_in[32];
        fmt_bytes(size, s_out, sizeof s_out);
        if (in_bytes > 0) {
            double pct = 100.0 * ((double)size - (double)in_bytes) / (double)in_bytes;
            bare_ok(stdout, "wrote %s (%s, %s, %+.1f%% from %s) in %.2f s",
                    shown_out, s_out, shown_lbl, pct, fmt_bytes(in_bytes, s_in, sizeof s_in), cli_now() - t0);
        } else {
            bare_ok(stdout, "wrote %s (%s, %s) in %.2f s", shown_out, s_out, shown_lbl, cli_now() - t0);
        }
    }
    free(stem);
    return !size;
}

// The folder of a PyTorch or MLX model that in names, itself or by one of its files, without a slash at the end; NULL: it is a file
static const char *folder_of(char *in) {
    static char folder[PATH_MAX];
    struct stat st;
    if (ends(in, ".safetensors") || ends(in, ".bin")) {             // the rest of the model is beside it
        char *slash = strrchr(in, '/');
        if (slash) *slash = 0; else in = ".";
    }
    if (stat(in, &st) || !S_ISDIR(st.st_mode)) return NULL;
    size_t len = strlen(in);
    while (len > 1 && in[len - 1] == '/') len--;
    int need_real = (len == 1 && (in[0] == '.' || in[0] == '/')) ||
                    (len == 2 && in[0] == '.' && in[1] == '.') ||
                    (len >= 2 && !memcmp(in + len - 2, "/.", 2)) ||
                    (len >= 3 && !memcmp(in + len - 3, "/..", 3));
    if (need_real) {
        if (!realpath(in, folder)) bare_die("cannot open %s: %s", in, strerror(errno));
    } else {
        if (len >= sizeof folder) bare_die("path too long: %s", in);
        memcpy(folder, in, len);
        folder[len] = 0;
    }
    return folder;
}

int cmd_convert(int n, char **arg) {
    (void)n;
    if (opt.more_doc) { cli_bare_doc(stdout); return 0; }
    const char *folder = folder_of(arg[0]);
    if (folder) return pack(folder, opt.output, NULL, ".bare", 0);
    if (magic(arg[0]) == BARE_MAGIC)
        bare_die("%s is already a .bare/.br file (use 'bare quantiz' to change its weight format)", arg[0]);
    return pack(arg[0], opt.output, ".gguf", ".bare", 0);
}

int cmd_quantiz(int n, char **arg) {
    (void)n;
    if (opt.probe) return cli_probe(arg[0], opt.probe);
    const char *folder = folder_of(arg[0]), *in = folder ? folder : arg[0];
    int tiles = !folder && magic(in) == BARE_MAGIC;
    const char *ext = tiles && ends(in, ".br") ? ".br" : ".bare", *old = folder ? NULL : tiles ? ext : ".gguf";
    if (!opt.format) {
        char *stem = stem_of(in, old, tiles);
        int status = cli_analyze(in, stem, ext);
        free(stem);
        return status;
    }
    if (!tiles) return pack(in, opt.output, old, ext, 0);
    gfile f;
    gfile_open(&f, in);
    int64_t widest = -1;                        // tile format of the source
    for (uint64_t i = 0; i < f.n_tensors; i++) {
        int64_t t = f.tensors[i].type;
        if (is_bare_tile(t) && (widest < 0 || bare_type_row_bytes(t, 128) > bare_type_row_bytes(widest, 128))) widest = t;
    }
    gfile_close(&f);
    int64_t to = formats[opt.format].type;
    int status = pack(in, opt.output, ext, ext, 1);
    if (!status && opt.format != PACK_VQ2M && widest >= 0 && bare_type_row_bytes(to, 128) > bare_type_row_bytes(widest, 128))
        bare_warn("upscaled %s -> %s: file is larger, but precision lost earlier cannot be recovered", cli_type(widest), cli_type(to));
    return status;
}
