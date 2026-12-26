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
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t srv_stop = 0;
static void on_term(int sig) { (void)sig; srv_stop = 1; }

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

static void send_json_resp(int fd, int status, const char *reason, const char *body, size_t len) {
    char hdr[512];
    int hl = snprintf(hdr, sizeof hdr,
                      "HTTP/1.1 %d %s\r\n"
                      "Content-Type: application/json; charset=utf-8\r\n"
                      "Content-Length: %zu\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                      "Connection: close\r\n\r\n",
                      status, reason, len);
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
    static const char resp[] =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    (void)send_all(fd, resp, sizeof resp - 1);
}

static int send_sse_headers(int fd) {
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, hdr, sizeof hdr - 1);
}

// ---- HTTP request reader (handles fragmented reads + Content-Length)

typedef struct {
    char method[16];
    char path[256];
    char *body;
    size_t body_len;
} http_req;

static int read_http_request(int fd, http_req *req) {
    memset(req, 0, sizeof *req);
    enum { MAX_HDR = 65536, MAX_BODY = 16 * 1024 * 1024 };
    size_t cap = 8192, len = 0;
    char *buf = malloc(cap);
    if (!buf) return -1;

    char *hdr_end = NULL;
    while (!hdr_end) {
        if (len + 4096 > cap) {
            if (cap >= MAX_HDR) { free(buf); return 413; }
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); return -1; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1, 0);
        if (r < 0) {
            if (errno == EINTR && !srv_stop) continue;
            free(buf); return -1;
        }
        if (r == 0) { free(buf); return -1; }
        len += (size_t)r;
        buf[len] = 0;
        hdr_end = strstr(buf, "\r\n\r\n");
    }

    // Parse request line: METHOD PATH HTTP/1.x
    char *eol = strstr(buf, "\r\n");
    if (!eol || eol > hdr_end) { free(buf); return 400; }
    *eol = 0;
    char *sp1 = strchr(buf, ' ');
    if (!sp1) { free(buf); return 400; }
    *sp1 = 0;
    char *sp2 = strchr(sp1 + 1, ' ');
    if (sp2) *sp2 = 0;
    snprintf(req->method, sizeof req->method, "%s", buf);
    char *qmark = strchr(sp1 + 1, '?');
    if (qmark) *qmark = 0;
    snprintf(req->path, sizeof req->path, "%s", sp1 + 1);

    // Parse Content-Length (case-insensitive)
    size_t content_len = 0;
    char *h = eol + 2;
    while (h < hdr_end) {
        char *he = strstr(h, "\r\n");
        if (!he || he > hdr_end) break;
        if (he - h > 15 && strncasecmp(h, "Content-Length:", 15) == 0) {
            content_len = (size_t)strtoull(h + 15, NULL, 10);
        }
        h = he + 2;
    }
    if (content_len > MAX_BODY) { free(buf); return 413; }

    size_t body_off = (size_t)(hdr_end - buf) + 4;
    size_t have = len - body_off;
    req->body = malloc(content_len + 1);
    if (!req->body) { free(buf); return -1; }
    if (have > 0) {
        size_t cp = have < content_len ? have : content_len;
        memcpy(req->body, buf + body_off, cp);
        have = cp;
    }
    free(buf);

    while (have < content_len) {
        ssize_t r = recv(fd, req->body + have, content_len - have, 0);
        if (r < 0) {
            if (errno == EINTR && !srv_stop) continue;
            free(req->body); req->body = NULL; return -1;
        }
        if (r == 0) { free(req->body); req->body = NULL; return -1; }
        have += (size_t)r;
    }
    req->body[content_len] = 0;
    req->body_len = content_len;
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
        if (res->cache_hit_tokens > 0)
            fprintf(stderr, "%s[%s]%s %s %s %s%d%s %s| prompt %lld tok (%lld cached, %.0f tok/s) | gen %lld tok (%.1f tok/s) | %.2fs%s\n",
                    d, ts, r, method, path, sc, status, r, d, res->prompt_tokens, res->cache_hit_tokens,
                    pre_tps, res->generated_tokens, dec_tps, total_s, r);
        else
            fprintf(stderr, "%s[%s]%s %s %s %s%d%s %s| prompt %lld tok (%.0f tok/s) | gen %lld tok (%.1f tok/s) | %.2fs%s\n",
                    d, ts, r, method, path, sc, status, r, d, res->prompt_tokens, pre_tps,
                    res->generated_tokens, dec_tps, total_s, r);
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
        if ((int64_t)plen + 16 >= sess->n_ctx) n_prompt = -1;
        else {
            if (sess->m->add_bos && sess->t.bos > 0) tok_buf[n_prompt++] = sess->t.bos;
            n_prompt += tokenize(&sess->t, prompt, plen, tok_buf + n_prompt);
        }
    }

    if (n_prompt <= 0 || n_prompt >= sess->n_ctx) {
        sj_free(body);
        char emsg[128];
        snprintf(emsg, sizeof emsg, "prompt exceeds model context limit (%lld tokens)", sess->n_ctx);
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

    bare_gen_result res = {0};
    if (!es.failed)
        bare_session_generate(sess, tok_buf, n_prompt, &gp, srv_emit, &es, &res);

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
                            ",\"timings\":{\"prompt_ms\":%.1f,\"predicted_ms\":%.1f,\"prompt_per_second\":%.1f,\"predicted_per_second\":%.1f,\"cache_hit_tokens\":%lld}}\n\n"
                            "data: [DONE]\n\n",
                      res.prompt_tokens, res.generated_tokens, res.prompt_tokens + res.generated_tokens,
                      res.prefill_s * 1e3, res.decode_s * 1e3, pre_tps, dec_tps, res.cache_hit_tokens);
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
                         ",\"timings\":{\"prompt_ms\":%.1f,\"predicted_ms\":%.1f,\"prompt_per_second\":%.1f,\"predicted_per_second\":%.1f,\"cache_hit_tokens\":%lld}}",
                  res.prompt_tokens, res.generated_tokens, res.prompt_tokens + res.generated_tokens,
                  res.prefill_s * 1e3, res.decode_s * 1e3, pre_tps, dec_tps, res.cache_hit_tokens);
        send_json_resp(fd, 200, "OK", resp.data, resp.len);
        jb_free(&resp);
        jb_free(&es.acc);
    }

    sj_free(body);
    log_request(req->method, req->path, 200, &res, cli_now() - req_t0, color);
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

int cmd_server(int n_args, char **arg) {
    const command *self = cli_command("server");
    (void)n_args;
    const char *path = arg[0];
    const char *host = (opt.host && *opt.host) ? opt.host : "127.0.0.1";
    int64_t port = opt.port > 0 ? opt.port : 8080;

    static bare_session sess;
    bare_session_init(&sess, self, path);
    decider *dec = decide_open(&sess, path);

    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa = {0};
    sa.sa_handler = on_term;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    int lfd = open_listen_socket(host, port);
    int32_t *tok_buf = malloc((size_t)(sess.n_ctx + 64) * sizeof *tok_buf);
    if (!tok_buf) bare_fail("out of memory", 0, 0);

    int color = bare_tty_color(stderr);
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

    uint64_t req_seq = 0;
    long start_ts = (long)time(NULL);

    while (!srv_stop) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int one = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct timeval tv = {.tv_sec = 30, .tv_usec = 0};
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);

        http_req req;
        int rc = read_http_request(cfd, &req);
        if (rc == 0) bare_log(3, "http %s %s (%zu bytes body)", req.method, req.path, req.body_len);
        if (rc == 400) {
            send_error(cfd, 400, "Bad Request", "malformed HTTP request");
            close(cfd);
            continue;
        } else if (rc == 413) {
            send_error(cfd, 413, "Payload Too Large", "request body exceeds 16 MiB limit");
            close(cfd);
            continue;
        } else if (rc != 0) {
            close(cfd);
            continue;
        }

        if (!strcmp(req.method, "OPTIONS")) {
            send_cors_204(cfd);
        } else if (!strcmp(req.method, "GET") && (!strcmp(req.path, "/health") || !strcmp(req.path, "/"))) {
            jbuf resp; jb_init(&resp, 256);
            jb_str(&resp, "{\"status\":\"ok\",\"model\":");
            jb_quoted(&resp, sess.model_name, strlen(sess.model_name));
            jb_printf(&resp, ",\"arch\":\"%s\",\"format\":\"%s\",\"backend\":\"%s\",\"context\":%lld,\"cached_tokens\":%lld}",
                      sess.m->arch_name, bare_session_weight_fmt(&sess),
                      bare_session_backend_name(&sess), sess.n_ctx, sess.cached_len);
            send_json_resp(cfd, 200, "OK", resp.data, resp.len);
            jb_free(&resp);
            log_request(req.method, req.path, 200, NULL, 0.0, color);
        } else if (!strcmp(req.method, "GET") && (!strcmp(req.path, "/v1/models") || !strcmp(req.path, "/models"))) {
            jbuf resp; jb_init(&resp, 256);
            jb_str(&resp, "{\"object\":\"list\",\"data\":[{\"id\":");
            jb_quoted(&resp, sess.model_name, strlen(sess.model_name));
            jb_printf(&resp, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"bare\"}]}", start_ts);
            send_json_resp(cfd, 200, "OK", resp.data, resp.len);
            jb_free(&resp);
            log_request(req.method, req.path, 200, NULL, 0.0, color);
        } else if (!strcmp(req.method, "POST") && (!strcmp(req.path, "/v1/chat/completions") || !strcmp(req.path, "/chat/completions"))) {
            handle_completion(&sess, cfd, &req, 1, tok_buf, ++req_seq, color);
        } else if (!strcmp(req.method, "POST") && (!strcmp(req.path, "/v1/completions") || !strcmp(req.path, "/completions"))) {
            handle_completion(&sess, cfd, &req, 0, tok_buf, ++req_seq, color);
        } else if (!strcmp(req.method, "POST") && (!strcmp(req.path, "/v1/systemone") || !strcmp(req.path, "/systemone"))) {
            handle_decision(dec, cfd, &req, color);
        } else {
            send_error(cfd, 404, "Not Found", "unknown endpoint (use /v1/chat/completions, /v1/completions, /v1/systemone, /v1/models, or /health)");
            log_request(req.method, req.path, 404, NULL, 0.0, color);
        }

        free(req.body);
        close(cfd);
    }

    close(lfd);
    free(tok_buf);
    fputc('\n', stderr);
    bare_ok(stderr, "server stopped");
    return 0;
}
