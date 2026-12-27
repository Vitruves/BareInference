// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// bare server: persistent OpenAI-compatible HTTP/1.1 server keeping the model resident
// in RAM/Metal across requests with automatic KV prefix caching and SSE streaming.
#include "session.h"
#include "decide.h"
#include "sjson.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t srv_stop = 0;

// A thread for each connection reads its request, and answers what needs no model. The others go through a pipe to the main thread,
// which is the only one that uses the model: one after the other, in the order in which they came.
enum { MOST_CLIENTS = 64, MAX_HDR = 65536, MAX_BODY = 16 * 1024 * 1024, IO_SECONDS = 30, READ_SECONDS = 120 };
static int line_in = -1, line_out = -1;                     // the pipe carries pointers to jobs; NULL: stop
static int clients;                                         // connections that are open

static void on_term(int sig) {
    int saved = errno;
    void *none = NULL;
    (void)sig;
    srv_stop = 1;
    (void)!write(line_in, &none, sizeof none);
    errno = saved;
}

// ---- Socket I/O helpers

static int send_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = send(fd, buf + off, len - off, 0);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

static char cors[768];                                      // the headers about pages of other origins, set once
static void set_cors(const char *origin) {
    if (!strcmp(origin, "none")) return;
    int n = snprintf(cors, sizeof cors, "Access-Control-Allow-Origin: %s\r\n%s"
                     "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n", origin, strcmp(origin, "*") ? "Vary: Origin\r\n" : "");
    if (n < 0 || n >= (int)sizeof cors || strpbrk(origin, "\r\n ,")) bare_die("--cors takes one origin, such as https://example.org, or * or none");
}

static void send_json_resp(int fd, int status, const char *reason, const char *body, size_t len) {
    char hdr[1024];
    int hl = snprintf(hdr, sizeof hdr,
                      "HTTP/1.1 %d %s\r\n"
                      "Content-Type: application/json; charset=utf-8\r\n"
                      "Content-Length: %zu\r\n"
                      "%s%s"
                      "Connection: close\r\n\r\n",
                      status, reason, len, cors, status == 401 ? "WWW-Authenticate: Bearer\r\n" : "");
    if (hl > 0 && send_all(fd, hdr, (size_t)hl) == 0 && len > 0)
        (void)send_all(fd, body, len);
}

static void send_error(int fd, int status, const char *reason, const char *msg) {
    jbuf b; jb_init(&b, 256);
    jb_str(&b, "{\"error\":{\"message\":");
    jb_quoted(&b, msg, strlen(msg));
    jb_str(&b, ",\"type\":\"invalid_request_error\"}}");
    send_json_resp(fd, status, reason, b.data, b.len);
    jb_free(&b);
}

static void send_cors_204(int fd) {
    char hdr[1024];
    int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 204 No Content\r\n%sContent-Length: 0\r\nConnection: close\r\n\r\n", cors);
    if (n > 0) (void)send_all(fd, hdr, (size_t)n);
}

static int send_sse_headers(int fd) {
    char hdr[1024];
    int n = snprintf(hdr, sizeof hdr,
                     "HTTP/1.1 200 OK\r\n"
                     "Content-Type: text/event-stream; charset=utf-8\r\n"
                     "Cache-Control: no-cache\r\n"
                     "X-Accel-Buffering: no\r\n"
                     "%s"
                     "Connection: close\r\n\r\n", cors);
    return n > 0 ? send_all(fd, hdr, (size_t)n) : -1;
}

// ---- HTTP request reader: a body of Content-Length bytes, or in chunks

typedef struct {
    char method[16];
    char path[256];
    char key[256];              // of Authorization: Bearer
    char *body;
    size_t body_len;
} http_req;

typedef struct { int fd; double until; char *s; size_t at, len, cap; } incoming;    // s[at..len] has been received but not used, a zero follows

// More bytes: 0, or -1 when there are none
static int more(incoming *in) {
    if (in->at) { memmove(in->s, in->s + in->at, in->len - in->at); in->len -= in->at; in->at = 0; }
    if (in->len + 4096 > in->cap) {
        size_t cap = in->cap ? 2 * in->cap : 8192;
        char *s = realloc(in->s, cap);
        if (!s) return -1;
        in->s = s; in->cap = cap;
    }
    for (;;) {
        if (srv_stop || cli_now() > in->until) return -1;
        ssize_t r = recv(in->fd, in->s + in->len, in->cap - in->len - 1, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        in->len += (size_t)r;
        in->s[in->len] = 0;
        return 0;
    }
}

// The next line without its end, or NULL. *rc = -1: the connection ended, 413: too long. Valid until the next call
static char *next_line(incoming *in, int *rc) {
    char *end;
    while (!(end = in->len > in->at ? memmem(in->s + in->at, in->len - in->at, "\r\n", 2) : NULL)) {
        if (in->len - in->at > MAX_HDR) { *rc = 413; return NULL; }
        if (more(in)) { *rc = -1; return NULL; }
    }
    char *line = in->s + in->at;
    *end = 0;
    in->at = (size_t)(end - in->s) + 2;
    return line;
}

static int take(incoming *in, jbuf *to, size_t n) {
    while (n) {
        if (in->at == in->len && more(in)) return -1;
        size_t k = in->len - in->at < n ? in->len - in->at : n;
        jb_put(to, in->s + in->at, k);
        in->at += k; n -= k;
    }
    return 0;
}

static const char *header(const char *line, const char *name) {     // its value, or NULL when the line is another header
    size_t n = strlen(name);
    if (strncasecmp(line, name, n) || line[n] != ':') return NULL;
    for (line += n + 1; *line == ' ' || *line == '\t'; line++) {}
    return line;
}

static int whole_number(const char *s, int base, size_t *n) {
    char *end;
    if (!isxdigit((unsigned char)*s)) return 0;
    errno = 0;
    unsigned long long v = strtoull(s, &end, base);
    while (*end == ' ' || *end == '\t') end++;
    if (end == s || errno || (*end && *end != ';')) return 0;       // ; an extension of a chunk
    *n = (size_t)v;
    return 1;
}

static int read_parts(incoming *in, http_req *req, jbuf *body) {     // 0, -1: no request, or the status of the error
    int rc = 0, chunked = 0, waits = 0;
    size_t length = 0, headers = 0;
    char *line = next_line(in, &rc);
    if (!line) return rc;
    char *path = strchr(line, ' ');
    if (!path) return 400;
    *path++ = 0;
    path[strcspn(path, " ?")] = 0;
    snprintf(req->method, sizeof req->method, "%s", line);
    snprintf(req->path, sizeof req->path, "%s", path);
    while ((line = next_line(in, &rc)) && *line) {
        const char *v;
        if ((headers += strlen(line)) > MAX_HDR) return 413;
        if ((v = header(line, "Content-Length"))) { if (!whole_number(v, 10, &length)) return 400; }
        else if ((v = header(line, "Transfer-Encoding"))) {
            if (strcasecmp(v, "chunked")) return 501;
            chunked = 1;
        }
        else if ((v = header(line, "Expect"))) waits = !strcasecmp(v, "100-continue");
        else if ((v = header(line, "Authorization")) && !strncasecmp(v, "Bearer ", 7)) snprintf(req->key, sizeof req->key, "%s", v + 7);
    }
    if (!line) return rc;
    if (!chunked && length > MAX_BODY) return 413;
    if (waits && send_all(in->fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) return -1;
    if (!chunked) return take(in, body, length);
    for (;;) {
        if (!(line = next_line(in, &rc))) return rc;
        if (!whole_number(line, 16, &length)) return 400;
        if (!length) break;
        if (length > MAX_BODY || body->len + length > MAX_BODY) return 413;
        if (take(in, body, length)) return -1;
        if (!(line = next_line(in, &rc))) return rc;
        if (*line) return 400;
    }
    while ((line = next_line(in, &rc)) && *line) {}         // headers behind the chunks
    return line ? 0 : rc;
}

static int read_http_request(int fd, http_req *req) {
    incoming in = {.fd = fd, .until = cli_now() + READ_SECONDS};
    jbuf body;
    memset(req, 0, sizeof *req);
    jb_init(&body, 256);
    int rc = read_parts(&in, req, &body);
    free(in.s);
    if (rc) { jb_free(&body); return rc; }
    req->body = body.data; req->body_len = body.len;
    return 0;
}

// ---- Streaming / buffered emit callbacks

typedef struct {
    int fd;
    int stream;
    int is_chat;
    const char *id;
    const char *model;
    long created;
    int failed;
    jbuf acc;
} emit_state;

static int srv_should_stop(void *ctx) {
    emit_state *es = (emit_state *)ctx;
    return srv_stop != 0 || es->failed != 0;
}

static int srv_emit(const char *bytes, size_t len, void *ctx) {
    emit_state *es = (emit_state *)ctx;
    if (srv_stop || es->failed) return 1;
    if (!es->stream) {
        jb_put(&es->acc, bytes, len);
        return 0;
    }
    jbuf chunk; jb_init(&chunk, len + 256);
    if (es->is_chat) {
        jb_printf(&chunk, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
                  es->id, es->created);
        jb_quoted(&chunk, es->model, strlen(es->model));
        jb_str(&chunk, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
        jb_quoted(&chunk, bytes, len);
        jb_str(&chunk, "},\"finish_reason\":null}]}\n\n");
    } else {
        jb_printf(&chunk, "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":",
                  es->id, es->created);
        jb_quoted(&chunk, es->model, strlen(es->model));
        jb_str(&chunk, ",\"choices\":[{\"index\":0,\"text\":");
        jb_quoted(&chunk, bytes, len);
        jb_str(&chunk, ",\"finish_reason\":null}]}\n\n");
    }
    int rc = send_all(es->fd, chunk.data, chunk.len);
    jb_free(&chunk);
    if (rc != 0) { es->failed = 1; return 1; }
    return 0;
}

static void parse_sampling_overrides(const bare_session *s, const sjson *body, int think,
                                     bare_gen_params *gp, const char *stop_arr[MAX_STOPS]) {
    sampling how = bare_session_default_sampling(s, think);
    int f = 0; double v;
    v = sj_num(body, "temperature", 0, &f);       if (f && v >= 0.0 && v <= 100.0) how.temp = (float)v;
    v = sj_num(body, "top_p", 0, &f);             if (f && v > 0.0 && v <= 1.0)    how.top_p = (float)v;
    v = sj_num(body, "top_k", 0, &f);             if (f && v >= 0.0)               how.top_k = v == 0.0 ? TOP_K_MAX : (int32_t)(v > TOP_K_MAX ? TOP_K_MAX : v);
    v = sj_num(body, "min_p", 0, &f);             if (f && v >= 0.0 && v <= 1.0)   how.min_p = (float)v;
    v = sj_num(body, "presence_penalty", 0, &f);  if (f && v >= -10.0 && v <= 10.0) how.presence = (float)v;
    v = sj_num(body, "frequency_penalty", 0, &f); if (f && v >= -10.0 && v <= 10.0) how.freq_penalty = (float)v;
    v = sj_num(body, "repeat_penalty", 0, &f);    if (f && v >= 0.1 && v <= 10.0)  how.repeat_penalty = (float)v;

    int64_t max_tok = opt.tokens;
    v = sj_num(body, "max_completion_tokens", 0, &f);
    if (!f) v = sj_num(body, "max_tokens", 0, &f);
    if (f && v >= 1.0 && v <= 1000000.0) max_tok = (int64_t)v;

    uint64_t seed = opt.seed; int has_seed = opt.has_seed;
    v = sj_num(body, "seed", 0, &f);
    if (f) { seed = (uint64_t)(int64_t)v; has_seed = 1; }

    int n_stops = 0;
    const sjson *st = sj_get(body, "stop");
    if (st && st->kind == SJ_STR && st->len > 0) {
        stop_arr[n_stops++] = st->s;
    } else if (st && st->kind == SJ_ARR) {
        for (const sjson *it = st->child; it && n_stops < MAX_STOPS; it = it->next)
            if (it->kind == SJ_STR && it->len > 0) stop_arr[n_stops++] = it->s;
    } else {
        for (int i = 0; i < opt.n_stops && n_stops < MAX_STOPS; i++) stop_arr[n_stops++] = opt.stops[i];
    }

    gp->how = how;
    gp->max_tokens = max_tok;
    gp->stops = stop_arr;
    gp->n_stops = n_stops;
    gp->seed = seed;
    gp->has_seed = has_seed;
    gp->utf8_safe = 1;
    gp->should_stop = srv_should_stop;
}

static double srv_cpu_time(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec * 1e-6 +
           (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec * 1e-6;
}

static void log_request(const char *method, const char *path, int status,
                        const bare_gen_result *res, double total_s, int color) {
    time_t now = time(NULL);
    struct tm tm_now;
    localtime_r(&now, &tm_now);
    char ts[16];
    strftime(ts, sizeof ts, "%H:%M:%S", &tm_now);
    (void)color;
    const char *d = bare_ansi_dim(stderr), *r = bare_ansi_reset(stderr);
    const char *sc = status < 300 ? bare_ansi_green(stderr) : status < 500 ? bare_ansi_orange(stderr) : bare_ansi_red(stderr);
    if (res) {
        int64_t new_tok = res->prompt_tokens - res->cache_hit_tokens;
        double pre_tps = res->prefill_s > 0.0 ? (double)new_tok / res->prefill_s : 0.0;
        double dec_tps = (res->generated_tokens > 1 && res->decode_s > 0.0)
                         ? (double)(res->generated_tokens - 1) / res->decode_s : 0.0;
        char ttft_buf[32] = "";
        if (opt.verbose >= 1 && res->ttft_s > 0.0)
            snprintf(ttft_buf, sizeof ttft_buf, " | TTFT %.0f ms", res->ttft_s * 1e3);
        if (res->cache_hit_tokens > 0)
            fprintf(stderr, "%s[%s]%s %s %s %s%d%s %s| prompt %lld tok (%lld cached, %.0f tok/s)%s | gen %lld tok (%.1f tok/s) | %.2fs%s\n",
                    d, ts, r, method, path, sc, status, r, d, res->prompt_tokens, res->cache_hit_tokens,
                    pre_tps, ttft_buf, res->generated_tokens, dec_tps, total_s, r);
        else
            fprintf(stderr, "%s[%s]%s %s %s %s%d%s %s| prompt %lld tok (%.0f tok/s)%s | gen %lld tok (%.1f tok/s) | %.2fs%s\n",
                    d, ts, r, method, path, sc, status, r, d, res->prompt_tokens, pre_tps,
                    ttft_buf, res->generated_tokens, dec_tps, total_s, r);
    } else {
        fprintf(stderr, "%s[%s]%s %s %s %s%d%s\n", d, ts, r, method, path, sc, status, r);
    }
}

static void handle_completion(bare_session *sess, int fd, const http_req *req, int is_chat,
                              int32_t *tok_buf, uint64_t req_seq, int color) {
    double req_t0 = cli_now();
    sjson *body = sj_parse(req->body, req->body_len);
    if (!body || body->kind != SJ_OBJ) {
        sj_free(body);
        send_error(fd, 400, "Bad Request", "request body must be a valid JSON object");
        log_request(req->method, req->path, 400, NULL, cli_now() - req_t0, color);
        return;
    }

    int stream = sj_bool(body, "stream", 0);
    int think = sj_bool(body, "think", opt.think);
    int64_t n_prompt = 0;

    if (is_chat) {
        const sjson *msgs_j = sj_get(body, "messages");
        if (!msgs_j || msgs_j->kind != SJ_ARR || msgs_j->len == 0) {
            sj_free(body);
            send_error(fd, 400, "Bad Request", "'messages' must be a non-empty array");
            log_request(req->method, req->path, 400, NULL, cli_now() - req_t0, color);
            return;
        }
        int64_t cap_m = (int64_t)msgs_j->len + 1;
        chat_message *msgs = calloc((size_t)cap_m, sizeof *msgs);
        char **owned = calloc((size_t)cap_m, sizeof *owned);
        if (!msgs || !owned) bare_fail("out of memory", 0, 0);
        int64_t nm = 0;

        // If CLI --system was provided and request has no leading system message, prepend it
        const sjson *first_m = msgs_j->child;
        const char *first_role = first_m ? sj_str(first_m, "role", NULL) : NULL;
        if (opt.system && *opt.system && (!first_role || strcmp(first_role, "system") != 0))
            msgs[nm++] = (chat_message){"system", opt.system, strlen(opt.system)};

        for (const sjson *it = msgs_j->child; it; it = it->next) {
            if (it->kind != SJ_OBJ) continue;
            const char *role = sj_str(it, "role", NULL);
            if (!role) role = "user";
            const sjson *cj = sj_get(it, "content");
            if (cj && cj->kind == SJ_STR) {
                msgs[nm++] = (chat_message){role, cj->s, cj->len};
            } else if (cj && cj->kind == SJ_ARR) {
                // OpenAI content-parts array: concatenate text parts
                jbuf part; jb_init(&part, 256);
                for (const sjson *p = cj->child; p; p = p->next) {
                    const char *t = sj_str(p, "text", NULL);
                    if (t) jb_str(&part, t);
                }
                owned[nm] = part.data;
                msgs[nm++] = (chat_message){role, part.data, part.len};
            } else {
                msgs[nm++] = (chat_message){role, "", 0};
            }
        }
        n_prompt = model_chat_messages(sess->m, &sess->t, msgs, nm, think, 1, tok_buf, sess->n_ctx);
        for (int64_t i = 0; i < cap_m; i++) free(owned[i]);
        free(owned);
        free(msgs);
    } else {
        size_t plen = 0;
        const char *prompt = sj_str(body, "prompt", &plen);
        if (!prompt || plen == 0) {
            sj_free(body);
            send_error(fd, 400, "Bad Request", "'prompt' must be a non-empty string");
            log_request(req->method, req->path, 400, NULL, cli_now() - req_t0, color);
            return;
        }
        if (sess->m->add_bos && sess->t.bos > 0) tok_buf[n_prompt++] = sess->t.bos;
        int64_t k = model_tokenize_fit(&sess->t, prompt, plen, tok_buf + n_prompt, sess->n_ctx - n_prompt);
        n_prompt = k < 0 ? -1 : n_prompt + k;
    }

    if (n_prompt <= 0 || n_prompt >= sess->n_ctx) {
        sj_free(body);
        char emsg[256];
        if (n_prompt == CHAT_REFUSED) snprintf(emsg, sizeof emsg, "%s", model_chat_error);
        else if (!n_prompt) snprintf(emsg, sizeof emsg, "the prompt is empty");
        else snprintf(emsg, sizeof emsg, "prompt exceeds model context limit (%lld tokens)", sess->n_ctx);
        send_error(fd, 400, "Bad Request", emsg);
        log_request(req->method, req->path, 400, NULL, cli_now() - req_t0, color);
        return;
    }

    const char *stop_arr[MAX_STOPS] = {0};
    bare_gen_params gp = {0};
    parse_sampling_overrides(sess, body, think, &gp, stop_arr);
    bare_log(2, "%s %s: stream=%d think=%d prompt=%lld max_tokens=%lld temp=%.2f",
             req->method, req->path, stream, think, n_prompt, gp.max_tokens, gp.how.temp);

    char id_buf[48];
    long created = (long)time(NULL);
    snprintf(id_buf, sizeof id_buf, "%s-%lx-%llu", is_chat ? "chatcmpl" : "cmpl", created, (unsigned long long)req_seq);

    emit_state es = {
        .fd = fd, .stream = stream, .is_chat = is_chat,
        .id = id_buf, .model = sess->model_name, .created = created, .failed = 0,
    };
    if (!stream) jb_init(&es.acc, 1024);

    if (stream) {
        if (send_sse_headers(fd) != 0) {
            sj_free(body);
            return;
        }
        if (is_chat) {
            jbuf init_c; jb_init(&init_c, 256);
            jb_printf(&init_c, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
                      id_buf, created);
            jb_quoted(&init_c, sess->model_name, strlen(sess->model_name));
            jb_str(&init_c, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
            if (send_all(fd, init_c.data, init_c.len) != 0) es.failed = 1;
            jb_free(&init_c);
        }
    }

    int show_stats = opt.verbose >= 2;
    double cpu0 = show_stats ? srv_cpu_time() : 0.0;
    if (show_stats && sess->gpu) model_gpu_stats_reset();
    double t_prep = cli_now() - req_t0;
    bare_gen_result res = {0};
    if (!es.failed)
        bare_session_generate(sess, tok_buf, n_prompt, &gp, srv_emit, &es, &res);
    double cpu_s = show_stats ? (srv_cpu_time() - cpu0) : 0.0;
    double gpu_s = 0.0;
    if (show_stats && sess->gpu) model_gpu_stats_read(&gpu_s, NULL);
    if (res.ttft_s > 0.0) res.ttft_s += t_prep;

    int64_t new_tok = res.prompt_tokens - res.cache_hit_tokens;
    double pre_tps = res.prefill_s > 0.0 ? (double)new_tok / res.prefill_s : 0.0;
    double dec_tps = (res.generated_tokens > 1 && res.decode_s > 0.0)
                     ? (double)(res.generated_tokens - 1) / res.decode_s : 0.0;
    const char *fr = (!strcmp(res.finish_reason, "length")) ? "length" : "stop";

    if (stream) {
        if (!es.failed) {
            jbuf fin; jb_init(&fin, 512);
            jb_printf(&fin, "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":",
                      id_buf, is_chat ? "chat.completion.chunk" : "text_completion", created);
            jb_quoted(&fin, sess->model_name, strlen(sess->model_name));
            if (is_chat)
                jb_printf(&fin, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]", fr);
            else
                jb_printf(&fin, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]", fr);
            jb_printf(&fin, ",\"usage\":{\"prompt_tokens\":%lld,\"completion_tokens\":%lld,\"total_tokens\":%lld}"
                            ",\"timings\":{\"ttft_ms\":%.1f,\"prompt_ms\":%.1f,\"predicted_ms\":%.1f,\"prompt_per_second\":%.1f,\"predicted_per_second\":%.1f,\"cache_hit_tokens\":%lld}}\n\n"
                            "data: [DONE]\n\n",
                      res.prompt_tokens, res.generated_tokens, res.prompt_tokens + res.generated_tokens,
                      res.ttft_s * 1e3, res.prefill_s * 1e3, res.decode_s * 1e3, pre_tps, dec_tps, res.cache_hit_tokens);
            (void)send_all(fd, fin.data, fin.len);
            jb_free(&fin);
        }
    } else {
        jbuf resp; jb_init(&resp, es.acc.len + 512);
        jb_printf(&resp, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":",
                  id_buf, is_chat ? "chat.completion" : "text_completion", created);
        jb_quoted(&resp, sess->model_name, strlen(sess->model_name));
        if (is_chat) {
            jb_str(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            jb_quoted(&resp, es.acc.data, es.acc.len);
            jb_printf(&resp, "},\"finish_reason\":\"%s\"}]", fr);
        } else {
            jb_str(&resp, ",\"choices\":[{\"index\":0,\"text\":");
            jb_quoted(&resp, es.acc.data, es.acc.len);
            jb_printf(&resp, ",\"finish_reason\":\"%s\"}]", fr);
        }
        jb_printf(&resp, ",\"usage\":{\"prompt_tokens\":%lld,\"completion_tokens\":%lld,\"total_tokens\":%lld}"
                         ",\"timings\":{\"ttft_ms\":%.1f,\"prompt_ms\":%.1f,\"predicted_ms\":%.1f,\"prompt_per_second\":%.1f,\"predicted_per_second\":%.1f,\"cache_hit_tokens\":%lld}}",
                  res.prompt_tokens, res.generated_tokens, res.prompt_tokens + res.generated_tokens,
                  res.ttft_s * 1e3, res.prefill_s * 1e3, res.decode_s * 1e3, pre_tps, dec_tps, res.cache_hit_tokens);
        send_json_resp(fd, 200, "OK", resp.data, resp.len);
        jb_free(&resp);
        jb_free(&es.acc);
    }

    sj_free(body);
    double total_s = cli_now() - req_t0;
    log_request(req->method, req->path, 200, &res, total_s, color);
    if (show_stats) {
        double wall = (res.prefill_s + res.decode_s) > 0.0 ? (res.prefill_s + res.decode_s) : total_s;
        bare_session_print_stats(sess, wall, cpu_s, gpu_s, res.generated_tokens, n_prompt + res.generated_tokens / 2, sess->sc != NULL);
    }
}

static void handle_decision(decider *dec, int fd, const http_req *req, int color) {
    double t0 = cli_now();
    int status = 200;
    jbuf out; jb_init(&out, 1024);
    char err[256];
    decide_stats st;
    sjson *body = sj_parse(req->body, req->body_len);
    if (!dec) { status = 501; send_error(fd, 501, "Not Implemented", "the loaded model is not a decision model"); }
    else if (!body || body->kind != SJ_OBJ) { status = 400; send_error(fd, 400, "Bad Request", "request body must be a valid JSON object"); }
    else if (decide_answer(dec, body, &out, &st, err)) { status = 400; send_error(fd, 400, "Bad Request", err); }
    else send_json_resp(fd, 200, "OK", out.data, out.len);
    sj_free(body);
    jb_free(&out);
    if (status == 200) {
        bare_gen_result res = {.prompt_tokens = st.tokens, .cache_hit_tokens = st.tokens - st.evaluated, .prefill_s = st.seconds};
        log_request(req->method, req->path, status, &res, cli_now() - t0, color);
    } else log_request(req->method, req->path, status, NULL, cli_now() - t0, color);
}

static int open_listen_socket(const char *host, int64_t port) {
    char port_s[16];
    snprintf(port_s, sizeof port_s, "%lld", port);
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    int gai = getaddrinfo(host, port_s, &hints, &res);
    if (gai != 0) bare_fail("cannot resolve %s:%s", (int64_t)host, (int64_t)port_s);

    int lfd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        lfd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (lfd < 0) continue;
        int one = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (bind(lfd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(lfd, 64) == 0) break;
        close(lfd);
        lfd = -1;
    }
    freeaddrinfo(res);
    if (lfd < 0) bare_fail("cannot bind %s:%lld (port already in use?)", (int64_t)host, port);
    return lfd;
}

// ---- Connections

typedef struct { const bare_session *sess; const char *key; long started; int listener, color; } server;
enum { TEXT, CHAT, DECISION };
typedef struct { const server *srv; int fd, kind; http_req req; } job;

static void done(job *j) {
    free(j->req.body);
    shutdown(j->fd, SHUT_WR);
    close(j->fd);
    free(j);
    __atomic_sub_fetch(&clients, 1, __ATOMIC_RELAXED);
}

static int same_key(const char *want, const char *got) {    // takes as long for a key that is nearly right
    size_t n = strlen(want), k = strlen(got);
    unsigned differ = n != k;
    for (size_t i = 0; i < n; i++) differ |= (unsigned)(unsigned char)want[i] ^ (unsigned char)(i < k ? got[i] : 0);
    return !differ;
}

// 1: the main thread has it now
static int route(job *j) {
    const server *srv = j->srv;
    const bare_session *sess = srv->sess;
    const http_req *req = &j->req;
    int fd = j->fd, status = 200, rc = read_http_request(fd, &j->req);
    if (rc < 0) return 0;
    if (rc) {
        if (rc == 413) send_error(fd, 413, "Payload Too Large", "request body exceeds 16 MiB limit");
        else if (rc == 501) send_error(fd, 501, "Not Implemented", "the only Transfer-Encoding is chunked");
        else send_error(fd, 400, "Bad Request", "malformed HTTP request");
        return 0;
    }
    bare_log(3, "http %s %s (%zu bytes body)", req->method, req->path, req->body_len);
    #define IS(what, name, other) (!strcmp(req->method, what) && (!strcmp(req->path, name) || !strcmp(req->path, other)))
    int health = IS("GET", "/health", "/");
    if (!strcmp(req->method, "OPTIONS")) { send_cors_204(fd); return 0; }
    if (srv->key && !health && !same_key(srv->key, req->key)) {
        send_error(fd, 401, "Unauthorized", "this server needs 'Authorization: Bearer KEY' with its key");
        status = 401;
    } else if (health) {
        jbuf resp; jb_init(&resp, 256);
        jb_str(&resp, "{\"status\":\"ok\",\"model\":");
        jb_quoted(&resp, sess->model_name, strlen(sess->model_name));
        jb_printf(&resp, ",\"arch\":\"%s\",\"format\":\"%s\",\"backend\":\"%s\",\"context\":%lld,\"cached_tokens\":%lld}",
                  sess->m->arch_name, bare_session_weight_fmt(sess), bare_session_backend_name(sess), sess->n_ctx,
                  __atomic_load_n(&sess->cached_len, __ATOMIC_RELAXED));
        send_json_resp(fd, 200, "OK", resp.data, resp.len);
        jb_free(&resp);
    } else if (IS("GET", "/v1/models", "/models")) {
        jbuf resp; jb_init(&resp, 256);
        jb_str(&resp, "{\"object\":\"list\",\"data\":[{\"id\":");
        jb_quoted(&resp, sess->model_name, strlen(sess->model_name));
        jb_printf(&resp, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"bare\"}]}", srv->started);
        send_json_resp(fd, 200, "OK", resp.data, resp.len);
        jb_free(&resp);
    } else {
        j->kind = IS("POST", "/v1/chat/completions", "/chat/completions") ? CHAT : IS("POST", "/v1/completions", "/completions") ? TEXT
                : IS("POST", "/v1/systemone", "/systemone") ? DECISION : -1;
        if (j->kind >= 0) return write(line_in, &j, sizeof j) == sizeof j;      // there is always room: a pipe holds more than MOST_CLIENTS pointers
        send_error(fd, 404, "Not Found", "unknown endpoint (use /v1/chat/completions, /v1/completions, /v1/systemone, /v1/models, or /health)");
        status = 404;
    }
    #undef IS
    log_request(req->method, req->path, status, NULL, 0.0, srv->color);
    return 0;
}

static void *serve_one(void *p) {
    if (!route(p)) done(p);
    return NULL;
}

static void *accept_all(void *p) {
    const server *srv = p;
    sigset_t all;
    sigfillset(&all);
    pthread_sigmask(SIG_BLOCK, &all, NULL);                 // signals are for the main thread; the threads made here inherit this
    pthread_attr_t apart;
    pthread_attr_init(&apart);
    pthread_attr_setdetachstate(&apart, PTHREAD_CREATE_DETACHED);
    while (!srv_stop) {
        int fd = accept(srv->listener, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR || errno == ECONNABORTED) continue;
            if (errno == EMFILE || errno == ENFILE) { usleep(100000); continue; }
            break;
        }
        int one = 1;
        struct timeval most = {.tv_sec = IO_SECONDS};       // a client that neither sends nor reads for so long is gone
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &most, sizeof most);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &most, sizeof most);
        job *j = __atomic_add_fetch(&clients, 1, __ATOMIC_RELAXED) <= MOST_CLIENTS ? calloc(1, sizeof *j) : NULL;
        pthread_t t;
        if (j) { j->srv = srv; j->fd = fd; }
        if (j && !pthread_create(&t, &apart, serve_one, j)) continue;
        send_error(fd, 503, "Service Unavailable", "too many connections");
        close(fd);
        free(j);
        __atomic_sub_fetch(&clients, 1, __ATOMIC_RELAXED);
    }
    return NULL;
}

int cmd_server(int n_args, char **arg) {
    const command *self = cli_command("server");
    (void)n_args;
    const char *path = arg[0];
    const char *host = (opt.host && *opt.host) ? opt.host : "127.0.0.1";
    int64_t port = opt.port > 0 ? opt.port : 8080;

    static bare_session sess;
    bare_session_init(&sess, self, path);
    decider *dec = decide_open(&sess, path);

    server srv = {.sess = &sess, .started = (long)time(NULL), .color = bare_tty_color(stderr)};
    srv.key = opt.api_key ? opt.api_key : getenv("BARE_API_KEY");
    if (srv.key && !*srv.key) srv.key = NULL;
    set_cors(opt.cors ? opt.cors : "*");
    int both[2];
    if (pipe(both)) bare_die("cannot make a pipe: %s", strerror(errno));
    line_out = both[0]; line_in = both[1];

    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa = {0};
    sa.sa_handler = on_term;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    srv.listener = open_listen_socket(host, port);
    int32_t *tok_buf = malloc((size_t)(sess.n_ctx + 64) * sizeof *tok_buf);
    if (!tok_buf) bare_fail("out of memory", 0, 0);

    int color = srv.color;
    const char *d = bare_ansi_dim(stderr), *r = bare_ansi_reset(stderr);
    const char *cyn = bare_ansi_cyan(stderr), *grn = bare_ansi_green(stderr);
    if (sess.warmup_s > 0.0)
        bare_ok(stderr, "server · %s%s%s %s(%s, %s · %s · ctx %lld · load %.0f ms + warmup %.0f ms)%s",
                cyn, sess.model_name, r, d, sess.m->arch_name, bare_session_weight_fmt(&sess),
                bare_session_backend_name(&sess), sess.n_ctx, sess.load_s * 1e3, sess.warmup_s * 1e3, r);
    else
        bare_ok(stderr, "server · %s%s%s %s(%s, %s · %s · ctx %lld · load %.0f ms)%s",
                cyn, sess.model_name, r, d, sess.m->arch_name, bare_session_weight_fmt(&sess),
                bare_session_backend_name(&sess), sess.n_ctx, sess.load_s * 1e3, r);
    fprintf(stderr, "      %slistening on http://%s:%lld%s %s(POST /v1/chat/completions, /v1/completions%s · GET /v1/models, /health)%s\n",
            grn, host, port, r, d, dec ? ", /v1/systemone" : "", r);
    if (!srv.key && strcmp(host, "127.0.0.1") && strcmp(host, "localhost") && strcmp(host, "::1"))
        bare_warn("everybody who reaches %s can use this server: --api-key KEY asks for a key", host);

    pthread_t t;
    if (pthread_create(&t, NULL, accept_all, &srv)) bare_fail("cannot start a thread", 0, 0);
    uint64_t req_seq = 0;
    for (job *j; !srv_stop;) {
        ssize_t got = read(line_out, &j, sizeof j);
        if (got < 0 && errno == EINTR) continue;
        if (got != sizeof j || !j) break;
        if (j->kind == DECISION) handle_decision(dec, j->fd, &j->req, color);
        else handle_completion(&sess, j->fd, &j->req, j->kind == CHAT, tok_buf, ++req_seq, color);
        done(j);
    }

    close(srv.listener);
    free(tok_buf);
    fputc('\n', stderr);
    bare_ok(stderr, "server stopped");
    return 0;
}
