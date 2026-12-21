#include "pf_trace.h"

#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char *data;
    size_t len;
    size_t cap;
    bool oom;
} jbuf_t;

static void jbuf_init(jbuf_t *b, size_t initial_cap) {
    b->data = malloc(initial_cap);
    b->len = 0;
    b->cap = b->data ? initial_cap : 0;
    b->oom = (b->data == NULL);
}

static void jbuf_free(jbuf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static void jbuf_reserve(jbuf_t *b, size_t extra) {
    if (b->oom) {
        return;
    }
    if (b->len + extra <= b->cap) {
        return;
    }
    size_t new_cap = b->cap ? b->cap : 256;
    while (new_cap < b->len + extra) {
        if (new_cap > (size_t)1 << 26) {
            b->oom = true;
            return;
        }
        new_cap *= 2;
    }
    char *grown = realloc(b->data, new_cap);
    if (!grown) {
        b->oom = true;
        return;
    }
    b->data = grown;
    b->cap = new_cap;
}

static void jbuf_append_raw(jbuf_t *b, const char *s, size_t n) {
    if (b->oom || n == 0) {
        return;
    }
    jbuf_reserve(b, n);
    if (b->oom) {
        return;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
}

static void jbuf_append_cstr(jbuf_t *b, const char *s) {
    jbuf_append_raw(b, s, strlen(s));
}

static void jbuf_append_char(jbuf_t *b, char c) {
    jbuf_append_raw(b, &c, 1);
}

static void jbuf_append_printf(jbuf_t *b, const char *fmt, ...) {
    if (b->oom) {
        return;
    }
    char tmp[128];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) {
        b->oom = true;
        return;
    }
    if ((size_t)n < sizeof(tmp)) {
        jbuf_append_raw(b, tmp, (size_t)n);
        return;
    }
    char *heap = malloc((size_t)n + 1);
    if (!heap) {
        b->oom = true;
        return;
    }
    va_start(ap, fmt);
    vsnprintf(heap, (size_t)n + 1, fmt, ap);
    va_end(ap);
    jbuf_append_raw(b, heap, (size_t)n);
    free(heap);
}

/* Validate a UTF-8 sequence starting at p (remaining len bytes). Returns sequence length or 0 if invalid. */
static size_t valid_utf8_len(const unsigned char *p, size_t rem) {
    unsigned char c0 = p[0];
    if (c0 < 0x80) {
        return 1;
    }
    if ((c0 & 0xE0) == 0xC0) {
        if (rem < 2) return 0;
        if ((p[1] & 0xC0) != 0x80) return 0;
        if (c0 < 0xC2) return 0; /* overlong */
        return 2;
    }
    if ((c0 & 0xF0) == 0xE0) {
        if (rem < 3) return 0;
        if ((p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80) return 0;
        if (c0 == 0xE0 && p[1] < 0xA0) return 0; /* overlong */
        if (c0 == 0xED && p[1] >= 0xA0) return 0; /* surrogate */
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0) {
        if (rem < 4) return 0;
        if ((p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80) return 0;
        if (c0 == 0xF0 && p[1] < 0x90) return 0; /* overlong */
        if (c0 > 0xF4 || (c0 == 0xF4 && p[1] >= 0x90)) return 0; /* > U+10FFFF */
        return 4;
    }
    return 0;
}

static void jbuf_append_json_str(jbuf_t *b, const char *s) {
    jbuf_append_char(b, '"');
    const unsigned char *p = (const unsigned char *)s;
    size_t len = strlen(s);
    size_t i = 0;
    while (i < len) {
        unsigned char c = p[i];
        switch (c) {
        case '"':
            jbuf_append_raw(b, "\\\"", 2);
            i++;
            break;
        case '\\':
            jbuf_append_raw(b, "\\\\", 2);
            i++;
            break;
        case '\b':
            jbuf_append_raw(b, "\\b", 2);
            i++;
            break;
        case '\f':
            jbuf_append_raw(b, "\\f", 2);
            i++;
            break;
        case '\n':
            jbuf_append_raw(b, "\\n", 2);
            i++;
            break;
        case '\r':
            jbuf_append_raw(b, "\\r", 2);
            i++;
            break;
        case '\t':
            jbuf_append_raw(b, "\\t", 2);
            i++;
            break;
        default:
            if (c < 0x20) {
                jbuf_append_printf(b, "\\u%04x", (unsigned int)c);
                i++;
            } else if (c < 0x80) {
                jbuf_append_char(b, (char)c);
                i++;
            } else {
                size_t ulen = valid_utf8_len(p + i, len - i);
                if (ulen > 0) {
                    jbuf_append_raw(b, (const char *)(p + i), ulen);
                    i += ulen;
                } else {
                    /* Escape invalid non-UTF-8 filename byte so JSONL stays valid UTF-8. */
                    jbuf_append_printf(b, "\\u%04x", (unsigned int)c);
                    i++;
                }
            }
            break;
        }
    }
    jbuf_append_char(b, '"');
}

static void jbuf_kv_str(jbuf_t *b, const char *key, const char *val) {
    if (!val) {
        return;
    }
    jbuf_append_char(b, ',');
    jbuf_append_json_str(b, key);
    jbuf_append_char(b, ':');
    jbuf_append_json_str(b, val);
}

static void jbuf_kv_i64(jbuf_t *b, const char *key, int64_t val) {
    jbuf_append_char(b, ',');
    jbuf_append_json_str(b, key);
    jbuf_append_printf(b, ":%" PRId64, val);
}

static void jbuf_kv_u64(jbuf_t *b, const char *key, uint64_t val) {
    jbuf_append_char(b, ',');
    jbuf_append_json_str(b, key);
    jbuf_append_printf(b, ":%" PRIu64, val);
}

int write_all(int fd, const void *buf, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t written = 0;
    while (written < len) {
        ssize_t n = write(fd, p + written, len - written);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        written += (size_t)n;
    }
    return 0;
}

static int jbuf_flush_line(jbuf_t *b, int fd) {
    jbuf_append_raw(b, "}\n", 2);
    if (b->oom) {
        jbuf_free(b);
        return -1;
    }
    int rc = write_all(fd, b->data, b->len);
    jbuf_free(b);
    return rc;
}

static void jbuf_begin_frame(jbuf_t *b, const char *kind, int64_t ts_ns,
                             pid_t pid, pid_t ppid, pid_t tgid, const char *attempt_id) {
    jbuf_init(b, 512);
    jbuf_append_cstr(b, "{\"schema_version\":\"" PF_TRACE_SCHEMA_VERSION "\",\"kind\":");
    jbuf_append_json_str(b, kind);
    jbuf_kv_i64(b, "ts_ns", ts_ns);
    jbuf_kv_i64(b, "pid", (int64_t)pid);
    if (ppid > 0) {
        jbuf_kv_i64(b, "ppid", (int64_t)ppid);
    }
    if (tgid > 0) {
        jbuf_kv_i64(b, "tgid", (int64_t)tgid);
    }
    if (attempt_id && attempt_id[0] != '\0') {
        jbuf_kv_str(b, "attempt_id", attempt_id);
    }
}

int64_t monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000);
}

int64_t realtime_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        return 0;
    }
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

bool is_valid_identifier(const char *s) {
    if (!s || s[0] == '\0') {
        return false;
    }
    unsigned char first = (unsigned char)s[0];
    bool first_ok = (first >= 'A' && first <= 'Z') ||
                    (first >= 'a' && first <= 'z') ||
                    (first >= '0' && first <= '9');
    if (!first_ok) {
        return false;
    }
    size_t len = 1;
    for (; s[len] != '\0'; len++) {
        if (len >= 128) {
            return false;
        }
        unsigned char c = (unsigned char)s[len];
        bool ok = (c >= 'A' && c <= 'Z') ||
                  (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') ||
                  c == '.' || c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

int emit_cmd_start(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                   const char *attempt_id, const char *cmd, const char *cwd) {
    jbuf_t b;
    jbuf_begin_frame(&b, "cmd_start", ts_ns, pid, ppid, tgid, attempt_id);
    jbuf_kv_str(&b, "cmd", cmd);
    if (cwd && cwd[0] != '\0') {
        jbuf_kv_str(&b, "cwd", cwd);
    }
    return jbuf_flush_line(&b, fd);
}

int emit_pipe_event(trace_ctx_t *ctx, tracee_t *t, uint64_t id, const char *direction,
                    int64_t count, int64_t ts) {
    jbuf_t b;
    jbuf_begin_frame(&b, "pipe", ts, t->tid, t->ppid, t->tgid, ctx->attempt_id);
    jbuf_append_printf(&b, ",\"extra\":{\"pipe_id\":%" PRIu64 ",\"direction\":\"%s\","
                       "\"count\":%" PRId64 ",\"start\":%" PRId64 ",\"unit_seq\":%u}",
                       id, direction, count, t->pending.pipe_start, t->unit_seq);
    return jbuf_flush_line(&b, ctx->out_fd);
}

int emit_open_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                    const char *attempt_id, const char *syscall_name,
                    const char *path, const char *mode, uint64_t flags,
                    uint64_t open_id, int opened_fd) {
    jbuf_t b;
    jbuf_begin_frame(&b, "open", ts_ns, pid, ppid, tgid, attempt_id);
    jbuf_kv_str(&b, "syscall", syscall_name);
    jbuf_kv_str(&b, "path", path);
    if (mode) {
        jbuf_kv_str(&b, "mode", mode);
    }
    jbuf_kv_u64(&b, "flags", flags);
    jbuf_append_printf(&b, ",\"extra\":{\"open_id\":%" PRIu64 ",\"fd\":%d}", open_id, opened_fd);
    return jbuf_flush_line(&b, fd);
}

static void jbuf_fd_identity(jbuf_t *b, uint64_t open_id, int fd, bool inherited, bool deleted) {
    jbuf_append_printf(b, ",\"extra\":{\"open_id\":%" PRIu64 ",\"fd\":%d", open_id, fd);
    if (inherited) {
        jbuf_append_cstr(b, ",\"inherited\":true");
    }
    if (deleted) {
        jbuf_append_cstr(b, ",\"deleted\":true");
    }
}

int emit_read_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                    const char *attempt_id, const char *syscall_name, const char *path,
                    uint64_t open_id, int read_fd, const char *result, int64_t bytes,
                    int err, bool inherited, bool deleted) {
    jbuf_t b;
    jbuf_begin_frame(&b, "read", ts_ns, pid, ppid, tgid, attempt_id);
    jbuf_kv_str(&b, "syscall", syscall_name);
    jbuf_kv_str(&b, "path", path);
    jbuf_fd_identity(&b, open_id, read_fd, inherited, deleted);
    jbuf_kv_str(&b, "result", result);
    jbuf_kv_i64(&b, "bytes", bytes);
    if (err > 0) {
        jbuf_kv_i64(&b, "errno", (int64_t)err);
    }
    jbuf_append_char(&b, '}');
    return jbuf_flush_line(&b, fd);
}

int emit_map_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                   const char *attempt_id, const char *path, uint64_t open_id,
                   int map_fd, uint64_t prot, uint64_t map_flags, bool inherited, bool deleted) {
    jbuf_t b;
    jbuf_begin_frame(&b, "map", ts_ns, pid, ppid, tgid, attempt_id);
    jbuf_kv_str(&b, "syscall", "mmap");
    jbuf_kv_str(&b, "path", path);
    jbuf_fd_identity(&b, open_id, map_fd, inherited, deleted);
    jbuf_kv_u64(&b, "prot", prot);
    jbuf_kv_u64(&b, "map_flags", map_flags);
    jbuf_append_char(&b, '}');
    return jbuf_flush_line(&b, fd);
}

int emit_rename_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                      const char *attempt_id, const char *syscall_name,
                      const char *src_path, const char *dst_path,
                      bool has_flags, uint64_t flags) {
    jbuf_t b;
    jbuf_begin_frame(&b, "rename", ts_ns, pid, ppid, tgid, attempt_id);
    jbuf_kv_str(&b, "syscall", syscall_name);
    jbuf_kv_str(&b, "path", src_path);
    jbuf_kv_str(&b, "dst_path", dst_path);
    if (has_flags) {
        jbuf_kv_u64(&b, "flags", flags);
    }
    return jbuf_flush_line(&b, fd);
}

int emit_unlink_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                      const char *attempt_id, const char *syscall_name,
                      const char *path, bool has_flags, uint64_t flags) {
    jbuf_t b;
    jbuf_begin_frame(&b, "unlink", ts_ns, pid, ppid, tgid, attempt_id);
    jbuf_kv_str(&b, "syscall", syscall_name);
    jbuf_kv_str(&b, "path", path);
    if (has_flags) {
        jbuf_kv_u64(&b, "flags", flags);
    }
    return jbuf_flush_line(&b, fd);
}

int emit_exec_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                    int64_t spawn_ns, const char *attempt_id, const char *syscall_name,
                    const char *path, const char *exe_realpath, const char *cwd,
                    uint32_t unit_seq, bool has_argv, char *const *exec_argv, size_t exec_argc) {
    jbuf_t b;
    jbuf_begin_frame(&b, "exec", ts_ns, pid, ppid, tgid, attempt_id);
    jbuf_kv_str(&b, "syscall", syscall_name);
    jbuf_kv_str(&b, "path", path);
    jbuf_kv_str(&b, "mode", "x");
    if (cwd && cwd[0] != '\0') {
        jbuf_kv_str(&b, "cwd", cwd);
    }
    bool has_exe_realpath = (exe_realpath && exe_realpath[0] != '\0');
    bool has_extra = (unit_seq > 0) || (spawn_ns > 0) || has_exe_realpath || has_argv;
    if (has_extra) {
        bool first = true;
        jbuf_append_cstr(&b, ",\"extra\":{");
        if (unit_seq > 0) {
            jbuf_append_printf(&b, "\"unit_seq\":%" PRIu32, unit_seq);
            first = false;
        }
        if (spawn_ns > 0) {
            if (!first) {
                jbuf_append_char(&b, ',');
            }
            jbuf_append_printf(&b, "\"spawn_ns\":%" PRId64, spawn_ns);
            first = false;
        }
        if (has_exe_realpath) {
            if (!first) {
                jbuf_append_char(&b, ',');
            }
            jbuf_append_cstr(&b, "\"exe_realpath\":");
            jbuf_append_json_str(&b, exe_realpath);
            first = false;
        }
        if (has_argv) {
            if (!first) {
                jbuf_append_char(&b, ',');
            }
            jbuf_append_cstr(&b, "\"argv\":[");
            for (size_t i = 0; i < exec_argc; i++) {
                if (i > 0) {
                    jbuf_append_char(&b, ',');
                }
                jbuf_append_json_str(&b, exec_argv[i] ? exec_argv[i] : "");
            }
            jbuf_append_char(&b, ']');
        }
        jbuf_append_char(&b, '}');
    }
    return jbuf_flush_line(&b, fd);
}

int emit_proc_exit(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                   const char *attempt_id,
                   bool has_exit_code, int exit_code,
                   bool has_signal, int sig) {
    jbuf_t b;
    jbuf_begin_frame(&b, "proc_exit", ts_ns, pid, ppid, tgid, attempt_id);
    if (has_exit_code) {
        jbuf_kv_i64(&b, "exit_code", (int64_t)exit_code);
    }
    if (has_signal) {
        jbuf_kv_i64(&b, "signal", (int64_t)sig);
    }
    return jbuf_flush_line(&b, fd);
}

int emit_truncated_event(int fd, int64_t ts_ns, pid_t pid, pid_t tgid,
                         const char *attempt_id, int64_t duration_ms,
                         int sig, const char *reason,
                         int64_t timeout_ms, int64_t kill_grace_ms) {
    jbuf_t b;
    jbuf_begin_frame(&b, "truncated", ts_ns, pid, 0, tgid, attempt_id);
    if (sig > 0) {
        jbuf_kv_i64(&b, "signal", (int64_t)sig);
    }
    jbuf_kv_i64(&b, "duration_ms", duration_ms >= 0 ? duration_ms : 0);
    jbuf_append_cstr(&b, ",\"extra\":{\"reason\":");
    jbuf_append_json_str(&b, reason ? reason : "truncated");
    if (timeout_ms > 0) {
        jbuf_kv_i64(&b, "timeout_ms", timeout_ms);
    }
    jbuf_kv_i64(&b, "kill_grace_ms", kill_grace_ms);
    jbuf_append_char(&b, '}');
    return jbuf_flush_line(&b, fd);
}

int emit_cmd_end(int fd, int64_t ts_ns, pid_t pid, pid_t tgid, const char *attempt_id,
                 bool has_exit_code, int exit_code,
                 bool has_signal, int sig, int64_t duration_ms) {
    jbuf_t b;
    jbuf_begin_frame(&b, "cmd_end", ts_ns, pid, 0, tgid, attempt_id);
    if (has_exit_code) {
        jbuf_kv_i64(&b, "exit_code", (int64_t)exit_code);
    }
    if (has_signal) {
        jbuf_kv_i64(&b, "signal", (int64_t)sig);
    }
    jbuf_kv_i64(&b, "duration_ms", duration_ms >= 0 ? duration_ms : 0);
    return jbuf_flush_line(&b, fd);
}
