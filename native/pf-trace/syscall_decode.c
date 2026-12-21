#include "pf_trace.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/audit.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <unistd.h>

#ifndef PTRACE_GET_SYSCALL_INFO
#include <linux/ptrace.h>
#endif

#ifndef SYS_openat2
#define SYS_openat2 437
#endif

#ifndef SYS_clone3
#define SYS_clone3 435
#endif

#ifndef SYS_close_range
#define SYS_close_range 436
#endif

#ifndef CLONE_THREAD
#define CLONE_THREAD 0x00010000
#endif

#ifndef AT_EMPTY_PATH
#define AT_EMPTY_PATH 0x1000
#endif

#ifndef O_PATH
#define O_PATH 010000000
#endif

#ifndef O_DIRECTORY
#define O_DIRECTORY 0200000
#endif

#ifndef F_DUPFD_CLOEXEC
#define F_DUPFD_CLOEXEC 1030
#endif

#define PF_IOV_MAX 1024u
#define PF_STDIO_UNITS_HARD_CAP (1u << 20)

#ifndef CLONE_FILES
#define CLONE_FILES 0x00000400
#endif

#ifndef CLOSE_RANGE_UNSHARE
#define CLOSE_RANGE_UNSHARE (1U << 1)
#endif

#ifndef CLOSE_RANGE_CLOEXEC
#define CLOSE_RANGE_CLOEXEC (1U << 2)
#endif

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS 0x20
#endif

#ifndef SYS_preadv2
#define SYS_preadv2 327
#endif

#ifndef SYS_copy_file_range
#define SYS_copy_file_range 326
#endif

void pending_clear(pending_syscall_t *p) {
    free(p->path);
    free(p->dst_path);
    free(p->cwd);
    if (p->exec_argv) {
        for (size_t i = 0; i < p->exec_argc; i++) {
            free(p->exec_argv[i]);
        }
        free(p->exec_argv);
    }
    memset(p, 0, sizeof(*p));
}

static uint64_t fnv1a_64(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static bool outside_written_contains(const outside_written_set_t *set, const char *path) {
    if (set->degraded) {
        return true;
    }
    if (!path || set->count == 0) {
        return false;
    }
    const size_t mask = PF_OUTSIDE_WRITTEN_BUCKETS - 1;
    size_t idx = (size_t)fnv1a_64(path) & mask;
    for (size_t step = 0; step < PF_OUTSIDE_WRITTEN_BUCKETS; step++) {
        const char *slot = set->slots[idx];
        if (!slot) {
            return false;
        }
        if (strcmp(slot, path) == 0) {
            return true;
        }
        idx = (idx + 1) & mask;
    }
    return false;
}

static void outside_written_insert(outside_written_set_t *set, const char *path) {
    if (set->degraded || !path || path[0] == '\0') {
        return;
    }
    const size_t mask = PF_OUTSIDE_WRITTEN_BUCKETS - 1;
    size_t idx = (size_t)fnv1a_64(path) & mask;
    for (size_t step = 0; step < PF_OUTSIDE_WRITTEN_BUCKETS; step++) {
        const char *slot = set->slots[idx];
        if (!slot) {
            if (set->count >= PF_OUTSIDE_WRITTEN_MAX_ENTRIES) {
                set->degraded = true;
                return;
            }
            char *copy = strdup(path);
            if (!copy) {
                set->degraded = true;
                return;
            }
            set->slots[idx] = copy;
            set->count++;
            return;
        }
        if (strcmp(slot, path) == 0) {
            return;
        }
        idx = (idx + 1) & mask;
    }
    set->degraded = true;
}

void trace_ctx_cleanup(trace_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
    for (size_t i = 0; i < PF_OUTSIDE_WRITTEN_BUCKETS; i++) {
        free(ctx->outside_written.slots[i]);
        ctx->outside_written.slots[i] = NULL;
    }
    ctx->outside_written.count = 0;
    ctx->outside_written.degraded = false;
    free(ctx->stdio_units);
    ctx->stdio_units = NULL;
    ctx->stdio_units_cap = 0;
    free(ctx->stdio_buf);
    ctx->stdio_buf = NULL;
    ctx->stdio_buf_cap = 0;
}

const char *classify_open_mode(uint64_t flags) {
    uint64_t acc = flags & (uint64_t)O_ACCMODE;
    if ((flags & (uint64_t)O_TRUNC) != 0) {
        return "w_trunc";
    }
    if (acc == (uint64_t)O_WRONLY) {
        return "w";
    }
    if (acc == (uint64_t)O_RDWR) {
        return "rw";
    }
    return "r";
}

bool path_matches_skip_prefix(const trace_ctx_t *ctx, const char *path) {
    if (!ctx || ctx->skip_prefix_count == 0 || !path || path[0] != '/') {
        return false;
    }
    for (size_t i = 0; i < ctx->skip_prefix_count; i++) {
        const char *prefix = ctx->skip_prefixes[i];
        size_t len = ctx->skip_prefix_lens[i];
        if (len == 1 && prefix[0] == '/') {
            return true;
        }
        if (strncmp(path, prefix, len) == 0 && (path[len] == '\0' || path[len] == '/')) {
            return true;
        }
    }
    return false;
}

bool path_in_workspace(const trace_ctx_t *ctx, const char *path) {
    if (!ctx || !ctx->workspace_root) {
        return true;
    }
    if (!path || path[0] != '/') {
        return false;
    }
    size_t len = ctx->workspace_root_len;
    if (len == 1 && ctx->workspace_root[0] == '/') {
        return true;
    }
    return strncmp(path, ctx->workspace_root, len) == 0 &&
           (path[len] == '\0' || path[len] == '/');
}

bool path_is_pseudo_fs(const char *path) {
    if (!path || path[0] != '/') {
        return false;
    }
    return (strncmp(path, "/dev", 4) == 0 && (path[4] == '\0' || path[4] == '/')) ||
           (strncmp(path, "/proc", 5) == 0 && (path[5] == '\0' || path[5] == '/')) ||
           (strncmp(path, "/sys", 4) == 0 && (path[4] == '\0' || path[4] == '/'));
}

static bool is_fd_directory(pid_t tid, int fd) {
    char proc_fd[64];
    snprintf(proc_fd, sizeof(proc_fd), "/proc/%d/fd/%d", (int)tid, fd);
    struct stat st;
    if (stat(proc_fd, &st) != 0) {
        return false;
    }
    return S_ISDIR(st.st_mode);
}

static void invalidate_stdio_cache(trace_ctx_t *ctx, tracee_t *t, bool inv_out, bool inv_err) {
    if (!inv_out && !inv_err) {
        return;
    }
    if (inv_out) {
        t->stdout_valid = false;
    }
    if (inv_err) {
        t->stderr_valid = false;
    }
    if (ctx && ctx->invalidate_tgid_stdio && t->tgid > 0) {
        ctx->invalidate_tgid_stdio(ctx->invalidate_user, t->tgid, inv_out, inv_err);
    }
}

static stdio_unit_state_t *stdio_unit_get(trace_ctx_t *ctx, uint32_t unit_seq, bool create) {
    if (unit_seq >= PF_STDIO_UNITS_HARD_CAP) {
        return NULL;
    }
    if (unit_seq < ctx->stdio_units_cap) {
        return &ctx->stdio_units[unit_seq];
    }
    if (!create) {
        return NULL;
    }
    size_t new_cap = ctx->stdio_units_cap ? ctx->stdio_units_cap : 64;
    while (new_cap <= unit_seq) {
        if (new_cap >= PF_STDIO_UNITS_HARD_CAP) {
            new_cap = PF_STDIO_UNITS_HARD_CAP;
            break;
        }
        new_cap *= 2;
    }
    if (new_cap <= unit_seq) {
        return NULL;
    }
    stdio_unit_state_t *grown = realloc(ctx->stdio_units, new_cap * sizeof(stdio_unit_state_t));
    if (!grown) {
        return NULL;
    }
    memset(grown + ctx->stdio_units_cap, 0,
           (new_cap - ctx->stdio_units_cap) * sizeof(stdio_unit_state_t));
    ctx->stdio_units = grown;
    ctx->stdio_units_cap = new_cap;
    return &ctx->stdio_units[unit_seq];
}

static size_t stdio_allowed_bytes_for_unit(const trace_ctx_t *ctx, size_t unit_bytes) {
    if (!ctx || ctx->stdio_fd < 0) {
        return 0;
    }
    size_t max_unit = ctx->stdio_max_unit_bytes;
    size_t soft_total = ctx->stdio_soft_total_bytes;
    size_t unit_floor = ctx->stdio_unit_floor_bytes;
    size_t hard_total = ctx->stdio_hard_total_bytes;

    if (unit_floor > max_unit) {
        unit_floor = max_unit;
    }
    if (ctx->stdio_total_bytes >= hard_total) {
        return 0;
    }
    size_t hard_rem = hard_total - ctx->stdio_total_bytes;

    if (ctx->stdio_total_bytes < soft_total) {
        if (unit_bytes >= max_unit) {
            return 0;
        }
        size_t unit_rem = max_unit - unit_bytes;
        size_t soft_rem = soft_total - ctx->stdio_total_bytes;
        size_t floor_rem = (unit_bytes < unit_floor) ? (unit_floor - unit_bytes) : 0;
        size_t budget = (soft_rem > floor_rem) ? soft_rem : floor_rem;
        if (budget > unit_rem) {
            budget = unit_rem;
        }
        if (budget > hard_rem) {
            budget = hard_rem;
        }
        return budget;
    }

    if (unit_bytes >= unit_floor) {
        return 0;
    }
    size_t floor_rem = unit_floor - unit_bytes;
    return (floor_rem < hard_rem) ? floor_rem : hard_rem;
}

static bool stdio_can_capture(const trace_ctx_t *ctx, uint32_t unit_seq) {
    if (!ctx || ctx->stdio_fd < 0 || unit_seq >= PF_STDIO_UNITS_HARD_CAP) {
        return false;
    }
    size_t unit_bytes = 0;
    if (unit_seq < ctx->stdio_units_cap) {
        const stdio_unit_state_t *u = &ctx->stdio_units[unit_seq];
        if (u->is_binary) {
            return false;
        }
        unit_bytes = u->bytes;
    }
    return stdio_allowed_bytes_for_unit(ctx, unit_bytes) > 0;
}

static bool stdio_ensure_buf(trace_ctx_t *ctx, size_t needed) {
    if (ctx->stdio_buf_cap >= needed) {
        return true;
    }
    size_t new_cap = ctx->stdio_buf_cap ? ctx->stdio_buf_cap : 8192;
    while (new_cap < needed) {
        new_cap *= 2;
    }
    uint8_t *grown = realloc(ctx->stdio_buf, new_cap);
    if (!grown) {
        return false;
    }
    ctx->stdio_buf = grown;
    ctx->stdio_buf_cap = new_cap;
    return true;
}

static void put_le32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xffu);
    dst[1] = (uint8_t)((v >> 8) & 0xffu);
    dst[2] = (uint8_t)((v >> 16) & 0xffu);
    dst[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void put_le64(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)(v & 0xffu);
    dst[1] = (uint8_t)((v >> 8) & 0xffu);
    dst[2] = (uint8_t)((v >> 16) & 0xffu);
    dst[3] = (uint8_t)((v >> 24) & 0xffu);
    dst[4] = (uint8_t)((v >> 32) & 0xffu);
    dst[5] = (uint8_t)((v >> 40) & 0xffu);
    dst[6] = (uint8_t)((v >> 48) & 0xffu);
    dst[7] = (uint8_t)((v >> 56) & 0xffu);
}

static void resolve_stdio_dev_ino(tracee_t *t, uint8_t fd, uint64_t *out_dev, uint64_t *out_ino) {
    if (fd == 1 && t->stdout_valid) {
        *out_dev = t->stdout_dev;
        *out_ino = t->stdout_ino;
        return;
    }
    if (fd == 2 && t->stderr_valid) {
        *out_dev = t->stderr_dev;
        *out_ino = t->stderr_ino;
        return;
    }
    char proc_fd[64];
    snprintf(proc_fd, sizeof(proc_fd), "/proc/%d/fd/%u", (int)t->tid, (unsigned int)fd);
    struct stat st;
    if (stat(proc_fd, &st) == 0) {
        uint64_t dev = (uint64_t)st.st_dev;
        uint64_t ino = (uint64_t)st.st_ino;
        if (fd == 1) {
            t->stdout_dev = dev;
            t->stdout_ino = ino;
            t->stdout_valid = true;
        } else if (fd == 2) {
            t->stderr_dev = dev;
            t->stderr_ino = ino;
            t->stderr_valid = true;
        }
        *out_dev = dev;
        *out_ino = ino;
    } else {
        *out_dev = 0;
        *out_ino = 0;
    }
}

static bool read_exec_argv(pid_t tid, uintptr_t argv_ptr, char ***out_argv, size_t *out_argc) {
    *out_argv = NULL;
    *out_argc = 0;
    if (argv_ptr == 0) {
        return false;
    }

    char *items[PF_EXEC_ARGV_MAX_ITEMS];
    size_t count = 0;
    size_t total_bytes = 0;

    for (size_t i = 0; i < PF_EXEC_ARGV_MAX_ITEMS && total_bytes < PF_EXEC_ARGV_MAX_TOTAL_BYTES; i++) {
        uint64_t elem_ptr = 0;
        uintptr_t ptr_addr = argv_ptr + i * sizeof(uint64_t);
        if (read_tracee_bytes(tid, ptr_addr, &elem_ptr, sizeof(elem_ptr)) != 0) {
            if (i == 0) {
                return false;
            }
            break;
        }
        if (elem_ptr == 0) {
            break;
        }
        size_t rem = PF_EXEC_ARGV_MAX_TOTAL_BYTES - total_bytes;
        size_t max_chars = rem < PF_EXEC_ARGV_MAX_ITEM_LEN ? rem : PF_EXEC_ARGV_MAX_ITEM_LEN;
        char item_buf[PF_EXEC_ARGV_MAX_ITEM_LEN + 1];
        if (read_tracee_string(tid, (uintptr_t)elem_ptr, item_buf, max_chars + 1) != 0) {
            break;
        }
        size_t slen = strlen(item_buf);
        char *copy = strdup(item_buf);
        if (!copy) {
            for (size_t j = 0; j < count; j++) {
                free(items[j]);
            }
            return false;
        }
        items[count++] = copy;
        total_bytes += slen;
    }

    if (count == 0) {
        return true;
    }
    char **arr = malloc(count * sizeof(char *));
    if (!arr) {
        for (size_t j = 0; j < count; j++) {
            free(items[j]);
        }
        return false;
    }
    memcpy(arr, items, count * sizeof(char *));
    *out_argv = arr;
    *out_argc = count;
    return true;
}

static void maybe_drop_open_on_entry(const trace_ctx_t *ctx, tracee_t *t) {
    /* Filtered opens are never emitted, but their fd still gets an untracked slot at exit so
     * later reads on it hit the O(1) fast path instead of a /proc lookup. */
    if (!t->pending.path) {
        return; /* Defer to handle_exit fd fallback */
    }
    if (path_matches_skip_prefix(ctx, t->pending.path)) {
        t->pending.skip = true;
        return;
    }
    if (ctx->workspace_root != NULL && !path_in_workspace(ctx, t->pending.path)) {
        if (path_is_pseudo_fs(t->pending.path)) {
            t->pending.skip = true;
            return;
        }
        bool is_read_only = (t->pending.mode && t->pending.mode[0] == 'r' && t->pending.mode[1] == '\0');
        if (is_read_only && !outside_written_contains(&ctx->outside_written, t->pending.path)) {
            t->pending.skip = true;
            return;
        }
    }
}

/* ------------------------------------------------------------------------- */
/* File descriptor identity, read evidence, and path mutation generations.    */
/* ------------------------------------------------------------------------- */

fd_table_t *tracee_fdt(tracee_t *t) {
    if (!t->fdt) {
        t->fdt = fdt_new();
    }
    return t->fdt;
}

static uint32_t path_epoch_bucket(const char *path) {
    return (uint32_t)(fnv1a_64(path) & (PF_PATH_EPOCH_BUCKETS - 1));
}

static void bump_path_epoch(trace_ctx_t *ctx, const char *path) {
    if (path && path[0] != '\0') {
        ctx->path_epoch[path_epoch_bucket(path)]++;
    }
}

static void bump_fd_epoch(trace_ctx_t *ctx, tracee_t *t, int fd) {
    if (!t->fdt || fd < 0) {
        return;
    }
    fd_slot_t *s = fdt_get(t->fdt, fd);
    if (s && s->ofd->tracked) {
        ctx->path_epoch[s->ofd->epoch_bucket]++;
    }
}

/* Same keep/drop decision as for `open` events: workspace paths, or outside paths that were
 * written earlier in this trace (e.g. /tmp/a.o), excluding skip prefixes and pseudo-fs. */
static bool path_is_traced_input(const trace_ctx_t *ctx, const char *path) {
    if (!path || path[0] != '/' || path_matches_skip_prefix(ctx, path)) {
        return false;
    }
    if (ctx->workspace_root == NULL || path_in_workspace(ctx, path)) {
        return true;
    }
    if (path_is_pseudo_fs(path)) {
        return false;
    }
    return outside_written_contains(&ctx->outside_written, path);
}

static ofd_t *new_tracked_ofd(trace_ctx_t *ctx, const char *path, bool tracked) {
    ofd_t *o = ofd_new(++ctx->next_open_id, path, tracked);
    if (o && o->tracked) {
        o->epoch_bucket = path_epoch_bucket(o->path);
    }
    return o;
}

static bool read_fdinfo_cloexec(pid_t tid, int fd) {
    char p[64];
    snprintf(p, sizeof(p), "/proc/%d/fdinfo/%d", (int)tid, fd);
    int pfd = open(p, O_RDONLY | O_CLOEXEC);
    if (pfd < 0) {
        return false;
    }
    char buf[512];
    ssize_t n = read(pfd, buf, sizeof(buf) - 1);
    close(pfd);
    if (n <= 0) {
        return false;
    }
    buf[n] = '\0';
    const char *f = strstr(buf, "flags:");
    if (!f) {
        return false;
    }
    unsigned long flags = strtoul(f + 6, NULL, 8);
    return (flags & (unsigned long)O_CLOEXEC) != 0;
}

/* Look up `fd` in the tracee's table, resolving an unknown fd (inherited from outside the
 * trace or created by an unmodeled syscall such as pipe/socket) from /proc exactly once. */
static ofd_t *fd_lookup_or_resolve(trace_ctx_t *ctx, tracee_t *t, int fd) {
    if (fd < 0) {
        return NULL;
    }
    fd_table_t *tbl = tracee_fdt(t);
    fd_slot_t *slot = fdt_get(tbl, fd);
    if (slot) {
        return slot->ofd;
    }
    char link[PF_MAX_PATH];
    char sub[64];
    snprintf(sub, sizeof(sub), "fd/%d", fd);
    if (read_proc_link(t->tid, sub, link, sizeof(link)) != 0) {
        return NULL;
    }
    bool deleted = false;
    bool tracked = false;
    char norm[PF_MAX_PATH];
    const char *path = NULL;
    if (link[0] == '/') {
        size_t len = strlen(link);
        static const char suffix[] = " (deleted)";
        size_t slen = sizeof(suffix) - 1;
        if (len > slen && strcmp(link + len - slen, suffix) == 0) {
            link[len - slen] = '\0';
            deleted = true;
        }
        path = (normalize_abs_path(link, norm, sizeof(norm)) == 0) ? norm : link;
        struct stat st;
        char proc_fd[64];
        snprintf(proc_fd, sizeof(proc_fd), "/proc/%d/fd/%d", (int)t->tid, fd);
        tracked = path_is_traced_input(ctx, path) && stat(proc_fd, &st) == 0 && S_ISREG(st.st_mode);
    }
    ofd_t *o = new_tracked_ofd(ctx, path, tracked);
    if (!o) {
        return NULL;
    }
    /* Unknown origin (e.g. SCM_RIGHTS). Never join by a recycled kernel inode. */
    if (strncmp(link, "pipe:[", 6) == 0) o->pipe_id = UINT64_MAX;
    o->inherited = true;
    o->deleted = deleted;
    fdt_install(tbl, fd, o, read_fdinfo_cloexec(t->tid, fd));
    slot = fdt_get(tbl, fd);
    return slot ? slot->ofd : NULL;
}

static read_key_t current_read_key(const trace_ctx_t *ctx, const tracee_t *t, const ofd_t *o) {
    read_key_t k;
    k.tgid = t->tgid > 0 ? t->tgid : t->tid;
    k.unit_seq = t->unit_seq;
    k.epoch = ctx->path_epoch[o->epoch_bucket];
    return k;
}

static bool read_key_eq(read_key_t a, read_key_t b) {
    return a.tgid == b.tgid && a.unit_seq == b.unit_seq && a.epoch == b.epoch;
}

/* Arm exit-time processing only when this read could add new evidence for its reader. */
static void pending_read_entry(trace_ctx_t *ctx, tracee_t *t, int fd, const char *name) {
    ofd_t *o = fd_lookup_or_resolve(ctx, t, fd);
    if (!o || !o->tracked) {
        return;
    }
    if (o->data_emitted && read_key_eq(o->data_key, current_read_key(ctx, t, o))) {
        return;
    }
    t->pending.active = true;
    t->pending.kind = PENDING_READ;
    t->pending.fd = fd;
    /* sendfile/splice read and pipe write belong to one syscall entry. */
    t->pending.entry_ts_ns = t->pending.pipe_start ? t->pending.pipe_start : realtime_ns();
    snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "%s", name);
}

static void handle_read_exit(trace_ctx_t *ctx, tracee_t *t, int64_t rval, bool is_error, int64_t ts_ns) {
    fd_slot_t *slot = fdt_get(tracee_fdt(t), t->pending.fd);
    if (!slot || !slot->ofd->tracked) {
        return;
    }
    ofd_t *o = slot->ofd;
    read_key_t key = current_read_key(ctx, t, o);
    if (o->data_emitted && read_key_eq(o->data_key, key)) {
        return;
    }
    const char *result;
    int err = 0;
    if (!is_error && rval > 0) {
        result = "data";
        o->data_emitted = true;
        o->data_key = key;
    } else {
        /* EOF and failures stay observations: emit once per reader before any data. */
        if (o->obs_emitted && read_key_eq(o->obs_key, key)) {
            return;
        }
        o->obs_emitted = true;
        o->obs_key = key;
        if (!is_error && rval == 0) {
            result = "eof";
        } else {
            result = "error";
            err = (rval < 0) ? (int)(-rval) : 0;
            rval = 0;
        }
    }
    /* Stamp read at syscall entry so single-syscall transfers (copy_file_range / sendfile)
     * order strictly before the FUSE write mtime produced inside the same syscall, and so
     * reads entering before a concurrent writer finishes conservatively detect overlap. */
    int64_t emit_ts = (t->pending.entry_ts_ns > 0) ? t->pending.entry_ts_ns : ts_ns;
    emit_read_event(ctx->out_fd, emit_ts, t->tid, t->ppid, t->tgid, ctx->attempt_id,
                    t->pending.syscall_name, o->path, o->open_id, t->pending.fd, result,
                    rval > 0 ? rval : 0, err, o->inherited, o->deleted);
}

static void handle_map_exit(trace_ctx_t *ctx, tracee_t *t, int64_t ts_ns) {
    ofd_t *o = fd_lookup_or_resolve(ctx, t, t->pending.fd);
    if (!o || !o->tracked) {
        return;
    }
    read_key_t key = current_read_key(ctx, t, o);
    if (o->map_emitted && read_key_eq(o->map_key, key)) {
        return;
    }
    o->map_emitted = true;
    o->map_key = key;
    emit_map_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, ctx->attempt_id, o->path,
                   o->open_id, t->pending.fd, t->pending.arg, t->pending.arg2, o->inherited, o->deleted);
}

static void pending_fdop(tracee_t *t, fdop_kind_t op, int fd, int fd2, uint64_t arg, uint64_t arg2) {
    t->pending.active = true;
    t->pending.kind = PENDING_FDOP;
    t->pending.fdop = op;
    t->pending.fd = fd;
    t->pending.fd2 = fd2;
    t->pending.arg = arg;
    t->pending.arg2 = arg2;
}

static void handle_fdop_exit(trace_ctx_t *ctx, tracee_t *t, int64_t rval, bool is_error) {
    pending_syscall_t *p = &t->pending;
    bool stdio = ctx->stdio_fd >= 0;
    if (p->fdop == FDOP_CLOSE) {
        /* Linux releases the descriptor even when close() reports EINTR/EIO. */
        if (!is_error || rval != -EBADF) {
            fdt_close(tracee_fdt(t), p->fd);
        }
        if (!is_error && stdio && (p->fd == 1 || p->fd == 2)) {
            invalidate_stdio_cache(ctx, t, p->fd == 1, p->fd == 2);
        }
        return;
    }
    if (is_error || rval < 0) {
        return;
    }
    switch (p->fdop) {
    case FDOP_DUP:
    case FDOP_FCNTL_DUPFD:
    case FDOP_FCNTL_DUPFD_CLOEXEC: {
        int new_fd = (int)rval;
        fd_lookup_or_resolve(ctx, t, p->fd);
        fdt_dup(tracee_fdt(t), p->fd, new_fd, p->fdop == FDOP_FCNTL_DUPFD_CLOEXEC);
        if (stdio && (new_fd == 1 || new_fd == 2)) {
            invalidate_stdio_cache(ctx, t, new_fd == 1, new_fd == 2);
        }
        break;
    }
    case FDOP_DUP2:
    case FDOP_DUP3: {
        if (p->fd != p->fd2) {
            fd_lookup_or_resolve(ctx, t, p->fd);
            bool cloexec = p->fdop == FDOP_DUP3 && (p->arg & (uint64_t)O_CLOEXEC) != 0;
            fdt_dup(tracee_fdt(t), p->fd, p->fd2, cloexec);
        }
        if (stdio && (p->fd2 == 1 || p->fd2 == 2)) {
            invalidate_stdio_cache(ctx, t, p->fd2 == 1, p->fd2 == 2);
        }
        break;
    }
    case FDOP_FCNTL_SETFD:
        fdt_set_cloexec(tracee_fdt(t), p->fd, (p->arg & (uint64_t)FD_CLOEXEC) != 0);
        break;
    case FDOP_CLOSE_RANGE: {
        unsigned int first = (unsigned int)p->fd;
        unsigned int last = (unsigned int)p->arg;
        uint64_t flags = p->arg2;
        if (flags & CLOSE_RANGE_UNSHARE) {
            t->fdt = fdt_unshare(tracee_fdt(t));
        }
        fdt_close_range(tracee_fdt(t), first, last, (flags & CLOSE_RANGE_CLOEXEC) != 0);
        if (stdio) {
            bool inv_out = first <= 1u && last >= 1u;
            bool inv_err = first <= 2u && last >= 2u;
            invalidate_stdio_cache(ctx, t, inv_out, inv_err);
        }
        break;
    }
    case FDOP_UNSHARE:
        if (p->arg & (uint64_t)CLONE_FILES) {
            t->fdt = fdt_unshare(tracee_fdt(t));
        }
        break;
    default:
        break;
    }
}

/* execve: the kernel unshares a CLONE_FILES table and closes every FD_CLOEXEC descriptor. */
static void fdt_on_exec(tracee_t *t) {
    t->fdt = fdt_unshare(tracee_fdt(t));
    fdt_drop_cloexec(t->fdt);
}

static void pipe_io(trace_ctx_t *ctx, tracee_t *t, int fd, bool input) {
    /* Unit zero is our launcher's go_pipe rendezvous, before exec. */
    if (!t->unit_seq) return;
    ofd_t *o = fd_lookup_or_resolve(ctx, t, fd);
    if (!o || !o->pipe_id) return;
    if (input) t->pending.pipe_read = o->pipe_id;
    else t->pending.pipe_write = o->pipe_id;
    if (!t->pending.pipe_start) t->pending.pipe_start = realtime_ns();
    t->pending.active = true;
}

static void handle_entry(trace_ctx_t *ctx, tracee_t *t, uint32_t arch, uint64_t nr, const uint64_t args[6]) {
    pending_clear(&t->pending);
    t->clone_flags_known = false;
    t->clone_is_thread = false;
    t->clone_flags = 0;

    /* We target Linux x86-64 (AUDIT_ARCH_X86_64). */
    if (arch != AUDIT_ARCH_X86_64) {
        return;
    }

    char raw_path[PF_MAX_PATH];
    char raw_dst[PF_MAX_PATH];

    switch (nr) {
    case SYS_pipe:
    case SYS_pipe2:
        t->pending.active = true;
        t->pending.kind = PENDING_PIPE;
        t->pending.arg = args[0];
        t->pending.flags = nr == SYS_pipe2 ? args[1] : 0;
        t->pending.pipe_start = realtime_ns();
        return;
    case SYS_read:
    case SYS_readv:
        pipe_io(ctx, t, (int)args[0], true);
        break;
    case SYS_write:
    case SYS_writev:
    case SYS_vmsplice:
    case SYS_sendfile:
        pipe_io(ctx, t, (int)args[0], false);
        break;
    case SYS_splice:
        pipe_io(ctx, t, (int)args[0], true);
        pipe_io(ctx, t, (int)args[2], false);
        break;
    case SYS_tee:
        /* tee copies bytes without consuming the input queue. */
        pipe_io(ctx, t, (int)args[1], false);
        if (t->pending.active) t->pending.pipe_read = UINT64_MAX;
        break;
    }
    switch (nr) {
    case SYS_write: {
        int fd = (int)args[0];
        bump_fd_epoch(ctx, t, fd);
        if (ctx->stdio_fd < 0) {
            return;
        }
        if ((fd != 1 && fd != 2) || !stdio_can_capture(ctx, t->unit_seq)) {
            return;
        }
        t->pending.active = true;
        t->pending.kind = PENDING_WRITE;
        t->pending.stdio_fd = (uint8_t)fd;
        t->pending.stdio_ptr = (uintptr_t)args[1];
        t->pending.stdio_count = (size_t)args[2];
        break;
    }
    case SYS_writev: {
        int fd = (int)args[0];
        bump_fd_epoch(ctx, t, fd);
        if (ctx->stdio_fd < 0) {
            return;
        }
        int iovcnt = (int)args[2];
        if ((fd != 1 && fd != 2) || iovcnt <= 0 || !stdio_can_capture(ctx, t->unit_seq)) {
            return;
        }
        t->pending.active = true;
        t->pending.kind = PENDING_WRITEV;
        t->pending.stdio_fd = (uint8_t)fd;
        t->pending.stdio_ptr = (uintptr_t)args[1];
        t->pending.stdio_count = (size_t)iovcnt;
        break;
    }
    case SYS_pwrite64:
    case SYS_pwritev:
    case SYS_pwritev2:
    case SYS_ftruncate:
        bump_fd_epoch(ctx, t, (int)args[0]);
        break;
    case SYS_read:
    case SYS_pread64:
    case SYS_readv:
    case SYS_preadv:
    case SYS_preadv2:
    case SYS_copy_file_range:
    case SYS_splice: {
        if (nr == SYS_copy_file_range || nr == SYS_splice) {
            bump_fd_epoch(ctx, t, (int)args[2]);
        }
        const char *name = nr == SYS_read ? "read"
                           : nr == SYS_pread64 ? "pread64"
                           : nr == SYS_readv ? "readv"
                           : nr == SYS_preadv ? "preadv"
                           : nr == SYS_preadv2 ? "preadv2"
                           : nr == SYS_copy_file_range ? "copy_file_range"
                                                       : "splice";
        pending_read_entry(ctx, t, (int)args[0], name);
        break;
    }
    case SYS_sendfile:
        /* sendfile(out_fd, in_fd, ...): only the input side is a read. */
        bump_fd_epoch(ctx, t, (int)args[0]);
        pending_read_entry(ctx, t, (int)args[1], "sendfile");
        break;
    case SYS_mmap: {
        int fd = (int)args[4];
        uint64_t mflags = args[3];
        if (fd >= 0 && (mflags & (uint64_t)MAP_ANONYMOUS) == 0) {
            t->pending.active = true;
            t->pending.kind = PENDING_MAP;
            t->pending.fd = fd;
            t->pending.arg = args[2];
            t->pending.arg2 = mflags;
        }
        break;
    }
    case SYS_dup:
        pending_fdop(t, FDOP_DUP, (int)args[0], -1, 0, 0);
        break;
    case SYS_dup2:
        pending_fdop(t, FDOP_DUP2, (int)args[0], (int)args[1], 0, 0);
        break;
    case SYS_dup3:
        pending_fdop(t, FDOP_DUP3, (int)args[0], (int)args[1], args[2], 0);
        break;
    case SYS_close:
        pending_fdop(t, FDOP_CLOSE, (int)args[0], -1, 0, 0);
        break;
    case SYS_close_range:
        pending_fdop(t, FDOP_CLOSE_RANGE, (int)(uint32_t)args[0], -1, (uint32_t)args[1], args[2]);
        break;
    case SYS_fcntl: {
        int cmd = (int)args[1];
        if (cmd == F_DUPFD) {
            pending_fdop(t, FDOP_FCNTL_DUPFD, (int)args[0], -1, args[2], 0);
        } else if (cmd == F_DUPFD_CLOEXEC) {
            pending_fdop(t, FDOP_FCNTL_DUPFD_CLOEXEC, (int)args[0], -1, args[2], 0);
        } else if (cmd == F_SETFD) {
            pending_fdop(t, FDOP_FCNTL_SETFD, (int)args[0], -1, args[2], 0);
        }
        break;
    }
    case SYS_unshare:
        if (args[0] & (uint64_t)CLONE_FILES) {
            pending_fdop(t, FDOP_UNSHARE, -1, -1, args[0], 0);
        }
        break;
    case SYS_clone: {
        uint64_t flags = args[0];
        t->clone_flags_known = true;
        t->clone_flags = flags;
        t->clone_is_thread = ((flags & (uint64_t)CLONE_THREAD) != 0);
        break;
    }
    case SYS_clone3: {
        uintptr_t cl_args_ptr = (uintptr_t)args[0];
        uint64_t cl_size = args[1];
        uint64_t flags = 0;
        if (cl_size >= sizeof(uint64_t) &&
            read_tracee_bytes(t->tid, cl_args_ptr, &flags, sizeof(flags)) == 0) {
            t->clone_flags_known = true;
            t->clone_flags = flags;
            t->clone_is_thread = ((flags & (uint64_t)CLONE_THREAD) != 0);
        }
        break;
    }
    case SYS_fork:
    case SYS_vfork:
        t->clone_flags_known = true;
        t->clone_flags = 0;
        t->clone_is_thread = false;
        break;
    case SYS_open: {
        uint64_t flags = (uint32_t)args[1];
        if ((flags & (uint64_t)(O_DIRECTORY | O_PATH)) != 0) {
            return;
        }
        t->pending.active = true;
        t->pending.kind = PENDING_OPEN;
        snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "open");
        t->pending.flags = flags;
        t->pending.has_flags = true;
        t->pending.mode = classify_open_mode(flags);
        if (read_tracee_string(t->tid, (uintptr_t)args[0], raw_path, sizeof(raw_path)) == 0) {
            t->pending.path = resolve_tracee_path(t->tid, AT_FDCWD, raw_path);
        }
        maybe_drop_open_on_entry(ctx, t);
        break;
    }
    case SYS_creat: {
        uint64_t flags = (uint64_t)(O_WRONLY | O_CREAT | O_TRUNC);
        t->pending.active = true;
        t->pending.kind = PENDING_OPEN;
        snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "creat");
        t->pending.flags = flags;
        t->pending.has_flags = true;
        t->pending.mode = classify_open_mode(flags);
        if (read_tracee_string(t->tid, (uintptr_t)args[0], raw_path, sizeof(raw_path)) == 0) {
            t->pending.path = resolve_tracee_path(t->tid, AT_FDCWD, raw_path);
        }
        maybe_drop_open_on_entry(ctx, t);
        break;
    }
    case SYS_openat: {
        int dirfd = (int)args[0];
        uint64_t flags = (uint32_t)args[2];
        if ((flags & (uint64_t)(O_DIRECTORY | O_PATH)) != 0) {
            return;
        }
        t->pending.active = true;
        t->pending.kind = PENDING_OPEN;
        snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "openat");
        t->pending.flags = flags;
        t->pending.has_flags = true;
        t->pending.mode = classify_open_mode(flags);
        if (read_tracee_string(t->tid, (uintptr_t)args[1], raw_path, sizeof(raw_path)) == 0) {
            t->pending.path = resolve_tracee_path(t->tid, dirfd, raw_path);
        }
        maybe_drop_open_on_entry(ctx, t);
        break;
    }
    case SYS_openat2: {
        int dirfd = (int)args[0];
        uintptr_t how_ptr = (uintptr_t)args[2];
        uint64_t how_size = args[3];
        uint64_t flags = 0;
        if (how_size >= sizeof(uint64_t)) {
            if (read_tracee_bytes(t->tid, how_ptr, &flags, sizeof(flags)) != 0) {
                flags = 0;
            }
        }
        if ((flags & (uint64_t)(O_DIRECTORY | O_PATH)) != 0) {
            return;
        }
        t->pending.active = true;
        t->pending.kind = PENDING_OPEN;
        snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "openat2");
        t->pending.flags = flags;
        t->pending.has_flags = true;
        t->pending.mode = classify_open_mode(flags);
        if (read_tracee_string(t->tid, (uintptr_t)args[1], raw_path, sizeof(raw_path)) == 0) {
            t->pending.path = resolve_tracee_path(t->tid, dirfd, raw_path);
        }
        maybe_drop_open_on_entry(ctx, t);
        break;
    }
    case SYS_rename: {
        if (read_tracee_string(t->tid, (uintptr_t)args[0], raw_path, sizeof(raw_path)) != 0) {
            return;
        }
        if (read_tracee_string(t->tid, (uintptr_t)args[1], raw_dst, sizeof(raw_dst)) != 0) {
            return;
        }
        t->pending.path = resolve_tracee_path(t->tid, AT_FDCWD, raw_path);
        t->pending.dst_path = resolve_tracee_path(t->tid, AT_FDCWD, raw_dst);
        if (!t->pending.path || !t->pending.dst_path ||
            (path_matches_skip_prefix(ctx, t->pending.path) &&
             path_matches_skip_prefix(ctx, t->pending.dst_path))) {
            pending_clear(&t->pending);
            return;
        }
        if (ctx->workspace_root != NULL) {
            bool src_keep = path_in_workspace(ctx, t->pending.path) ||
                            (!path_is_pseudo_fs(t->pending.path) &&
                             outside_written_contains(&ctx->outside_written, t->pending.path));
            bool dst_keep = path_in_workspace(ctx, t->pending.dst_path) ||
                            (!path_is_pseudo_fs(t->pending.dst_path) &&
                             outside_written_contains(&ctx->outside_written, t->pending.dst_path));
            if (!src_keep && !dst_keep) {
                pending_clear(&t->pending);
                return;
            }
        }
        t->pending.active = true;
        t->pending.kind = PENDING_RENAME;
        snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "rename");
        break;
    }
    case SYS_renameat:
    case SYS_renameat2: {
        int olddirfd = (int)args[0];
        int newdirfd = (int)args[2];
        if (read_tracee_string(t->tid, (uintptr_t)args[1], raw_path, sizeof(raw_path)) != 0) {
            return;
        }
        if (read_tracee_string(t->tid, (uintptr_t)args[3], raw_dst, sizeof(raw_dst)) != 0) {
            return;
        }
        t->pending.path = resolve_tracee_path(t->tid, olddirfd, raw_path);
        t->pending.dst_path = resolve_tracee_path(t->tid, newdirfd, raw_dst);
        if (!t->pending.path || !t->pending.dst_path ||
            (path_matches_skip_prefix(ctx, t->pending.path) &&
             path_matches_skip_prefix(ctx, t->pending.dst_path))) {
            pending_clear(&t->pending);
            return;
        }
        if (ctx->workspace_root != NULL) {
            bool src_keep = path_in_workspace(ctx, t->pending.path) ||
                            (!path_is_pseudo_fs(t->pending.path) &&
                             outside_written_contains(&ctx->outside_written, t->pending.path));
            bool dst_keep = path_in_workspace(ctx, t->pending.dst_path) ||
                            (!path_is_pseudo_fs(t->pending.dst_path) &&
                             outside_written_contains(&ctx->outside_written, t->pending.dst_path));
            if (!src_keep && !dst_keep) {
                pending_clear(&t->pending);
                return;
            }
        }
        t->pending.active = true;
        t->pending.kind = PENDING_RENAME;
        if (nr == SYS_renameat2) {
            snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "renameat2");
            t->pending.flags = (uint32_t)args[4];
            t->pending.has_flags = true;
        } else {
            snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "renameat");
        }
        break;
    }
    case SYS_unlink: {
        if (read_tracee_string(t->tid, (uintptr_t)args[0], raw_path, sizeof(raw_path)) != 0) {
            return;
        }
        t->pending.path = resolve_tracee_path(t->tid, AT_FDCWD, raw_path);
        if (!t->pending.path || path_matches_skip_prefix(ctx, t->pending.path) ||
            (ctx->workspace_root != NULL && !path_in_workspace(ctx, t->pending.path))) {
            pending_clear(&t->pending);
            return;
        }
        t->pending.active = true;
        t->pending.kind = PENDING_UNLINK;
        snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "unlink");
        break;
    }
    case SYS_unlinkat: {
        int dirfd = (int)args[0];
        if (read_tracee_string(t->tid, (uintptr_t)args[1], raw_path, sizeof(raw_path)) != 0) {
            return;
        }
        t->pending.path = resolve_tracee_path(t->tid, dirfd, raw_path);
        if (!t->pending.path || path_matches_skip_prefix(ctx, t->pending.path) ||
            (ctx->workspace_root != NULL && !path_in_workspace(ctx, t->pending.path))) {
            pending_clear(&t->pending);
            return;
        }
        t->pending.active = true;
        t->pending.kind = PENDING_UNLINK;
        snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "unlinkat");
        t->pending.flags = (uint32_t)args[2];
        t->pending.has_flags = true;
        break;
    }
    case SYS_execve: {
        if (read_tracee_string(t->tid, (uintptr_t)args[0], raw_path, sizeof(raw_path)) == 0) {
            t->pending.path = resolve_tracee_path(t->tid, AT_FDCWD, raw_path);
        }
        t->pending.has_exec_argv = read_exec_argv(
            t->tid, (uintptr_t)args[1], &t->pending.exec_argv, &t->pending.exec_argc);
        char cwd_buf[PF_MAX_PATH];
        if (read_proc_link(t->tid, "cwd", cwd_buf, sizeof(cwd_buf)) == 0) {
            t->pending.cwd = strdup(cwd_buf);
        }
        t->pending.active = true;
        t->pending.kind = PENDING_EXEC;
        snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "execve");
        t->pending.mode = "x";
        break;
    }
    case SYS_execveat: {
        int dirfd = (int)args[0];
        uint64_t flags = (uint32_t)args[4];
        if (read_tracee_string(t->tid, (uintptr_t)args[1], raw_path, sizeof(raw_path)) == 0) {
            if (raw_path[0] == '\0' && (flags & (uint64_t)AT_EMPTY_PATH) != 0) {
                t->pending.path = resolve_tracee_path(t->tid, dirfd, "");
            } else {
                t->pending.path = resolve_tracee_path(t->tid, dirfd, raw_path);
            }
        }
        t->pending.has_exec_argv = read_exec_argv(
            t->tid, (uintptr_t)args[2], &t->pending.exec_argv, &t->pending.exec_argc);
        char cwd_buf[PF_MAX_PATH];
        if (read_proc_link(t->tid, "cwd", cwd_buf, sizeof(cwd_buf)) == 0) {
            t->pending.cwd = strdup(cwd_buf);
        }
        t->pending.active = true;
        t->pending.kind = PENDING_EXEC;
        snprintf(t->pending.syscall_name, sizeof(t->pending.syscall_name), "execveat");
        t->pending.mode = "x";
        t->pending.flags = flags;
        t->pending.has_flags = true;
        break;
    }
    default:
        break;
    }
}

static void handle_stdio_write_exit(trace_ctx_t *ctx, tracee_t *t, int64_t rval, int64_t ts_ns) {
    if (ctx->stdio_fd < 0 || rval <= 0) {
        return;
    }
    uint32_t uid = t->unit_seq;
    stdio_unit_state_t *unit = stdio_unit_get(ctx, uid, true);
    if (!unit || unit->is_binary) {
        return;
    }
    size_t rem = stdio_allowed_bytes_for_unit(ctx, unit->bytes);
    if (rem == 0) {
        return;
    }
    size_t to_read = ((size_t)rval < rem) ? (size_t)rval : rem;
    if (!stdio_ensure_buf(ctx, PF_STDIO_FRAME_HDR_LEN + to_read)) {
        return;
    }

    uint8_t *payload = ctx->stdio_buf + PF_STDIO_FRAME_HDR_LEN;
    size_t actual_read = 0;

    if (t->pending.kind == PENDING_WRITE) {
        if (read_tracee_bytes(t->tid, t->pending.stdio_ptr, payload, to_read) != 0) {
            return;
        }
        actual_read = to_read;
    } else {
        /* PENDING_WRITEV: walk struct iovec entries up to to_read bytes. */
        size_t iovcnt = t->pending.stdio_count;
        if (iovcnt > PF_IOV_MAX) {
            iovcnt = PF_IOV_MAX;
        }
        struct iovec iovs[64];
        size_t idx = 0;
        while (idx < iovcnt && actual_read < to_read) {
            size_t batch = iovcnt - idx;
            if (batch > 64) {
                batch = 64;
            }
            uintptr_t remote_iov = t->pending.stdio_ptr + idx * sizeof(struct iovec);
            if (read_tracee_bytes(t->tid, remote_iov, iovs, batch * sizeof(struct iovec)) != 0) {
                return;
            }
            for (size_t j = 0; j < batch && actual_read < to_read; j++) {
                if (iovs[j].iov_len == 0 || iovs[j].iov_base == NULL) {
                    continue;
                }
                size_t take = iovs[j].iov_len;
                if (take > to_read - actual_read) {
                    take = to_read - actual_read;
                }
                if (read_tracee_bytes(t->tid, (uintptr_t)iovs[j].iov_base,
                                      payload + actual_read, take) != 0) {
                    return;
                }
                actual_read += take;
            }
            idx += batch;
        }
    }

    if (actual_read == 0) {
        return;
    }
    if (memchr(payload, '\0', actual_read) != NULL) {
        unit->is_binary = true;
        return;
    }

    uint64_t dev = 0;
    uint64_t ino = 0;
    resolve_stdio_dev_ino(t, t->pending.stdio_fd, &dev, &ino);

    uint8_t *hdr = ctx->stdio_buf;
    put_le32(hdr + 0, uid);
    hdr[4] = t->pending.stdio_fd;
    hdr[5] = 0;
    hdr[6] = 0;
    hdr[7] = 0;
    put_le64(hdr + 8, dev);
    put_le64(hdr + 16, ino);
    put_le64(hdr + 24, (uint64_t)ts_ns);
    put_le32(hdr + 32, (uint32_t)actual_read);

    if (write_all(ctx->stdio_fd, ctx->stdio_buf, PF_STDIO_FRAME_HDR_LEN + actual_read) == 0) {
        unit->bytes += (uint32_t)actual_read;
        ctx->stdio_total_bytes += actual_read;
    }
}

static void handle_exit(trace_ctx_t *ctx, tracee_t *t, int64_t rval, bool is_error) {
    if (!t->pending.active) {
        return;
    }
    int64_t ts_ns = realtime_ns();
    if (t->pending.kind == PENDING_PIPE) {
        int ends[2];
        if (!is_error && rval == 0 &&
            read_tracee_bytes(t->tid, t->pending.arg, ends, sizeof(ends)) == 0) {
            uint64_t id = ++ctx->next_open_id;
            for (int i = 0; i < 2; ++i) {
                ofd_t *o = new_tracked_ofd(ctx, NULL, false);
                if (!o) continue;
                o->pipe_id = id;
                fdt_install(tracee_fdt(t), ends[i], o, (t->pending.flags & O_CLOEXEC) != 0);
            }
            emit_pipe_event(ctx, t, id, "create", 0, ts_ns);
        }
        pending_clear(&t->pending);
        return;
    }
    if (t->pending.pipe_read)
        emit_pipe_event(ctx, t, t->pending.pipe_read, "read", rval, ts_ns);
    if (t->pending.pipe_write && t->pending.pipe_write != UINT64_MAX)
        emit_pipe_event(ctx, t, t->pending.pipe_write, "write", rval, ts_ns);
    if (t->pending.kind == PENDING_READ) {
        handle_read_exit(ctx, t, rval, is_error, ts_ns);
        pending_clear(&t->pending);
        return;
    }
    if (t->pending.kind == PENDING_FDOP) {
        handle_fdop_exit(ctx, t, rval, is_error);
        pending_clear(&t->pending);
        return;
    }
    if (is_error || rval < 0) {
        pending_clear(&t->pending);
        return;
    }

    switch (t->pending.kind) {
    case PENDING_WRITE:
    case PENDING_WRITEV:
        handle_stdio_write_exit(ctx, t, rval, ts_ns);
        break;
    case PENDING_MAP:
        handle_map_exit(ctx, t, ts_ns);
        break;
    case PENDING_OPEN: {
        int opened_fd = (int)rval;
        if (ctx->stdio_fd >= 0 && (opened_fd == 1 || opened_fd == 2)) {
            invalidate_stdio_cache(ctx, t, opened_fd == 1, opened_fd == 2);
        }
        fd_table_t *fdt = tracee_fdt(t);
        bool cloexec = (t->pending.flags & (uint64_t)O_CLOEXEC) != 0;
        if (t->pending.skip || is_fd_directory(t->tid, opened_fd)) {
            fdt_install(fdt, opened_fd, new_tracked_ofd(ctx, NULL, false), cloexec);
            break;
        }
        const char *path = t->pending.path;
        char fallback[PF_MAX_PATH];
        char fallback_norm[PF_MAX_PATH];
        if (!path || path[0] == '\0') {
            char fd_sub[64];
            snprintf(fd_sub, sizeof(fd_sub), "fd/%d", opened_fd);
            if (read_proc_link(t->tid, fd_sub, fallback, sizeof(fallback)) == 0 && fallback[0] == '/') {
                if (normalize_abs_path(fallback, fallback_norm, sizeof(fallback_norm)) == 0) {
                    path = fallback_norm;
                } else {
                    path = fallback;
                }
            }
        }
        if (!path || path[0] == '\0' || path_matches_skip_prefix(ctx, path)) {
            fdt_install(fdt, opened_fd, new_tracked_ofd(ctx, NULL, false), cloexec);
            break;
        }
        bool write_mode = !(t->pending.mode && t->pending.mode[0] == 'r' && t->pending.mode[1] == '\0');
        if (ctx->workspace_root != NULL && !path_in_workspace(ctx, path)) {
            if (path_is_pseudo_fs(path)) {
                fdt_install(fdt, opened_fd, new_tracked_ofd(ctx, NULL, false), cloexec);
                break;
            }
            if (!write_mode) {
                if (!outside_written_contains(&ctx->outside_written, path)) {
                    fdt_install(fdt, opened_fd, new_tracked_ofd(ctx, NULL, false), cloexec);
                    break;
                }
            } else {
                outside_written_insert(&ctx->outside_written, path);
            }
        }
        ofd_t *ofd = new_tracked_ofd(ctx, path, true);
        emit_open_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, ctx->attempt_id,
                        t->pending.syscall_name, path, t->pending.mode, t->pending.flags,
                        ofd ? ofd->open_id : 0, opened_fd);
        if (write_mode) {
            bump_path_epoch(ctx, path);
        }
        fdt_install(fdt, opened_fd, ofd, cloexec);
        break;
    }
    case PENDING_RENAME:
        if (t->pending.path && t->pending.dst_path &&
            !(path_matches_skip_prefix(ctx, t->pending.path) &&
              path_matches_skip_prefix(ctx, t->pending.dst_path))) {
            emit_rename_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, ctx->attempt_id,
                              t->pending.syscall_name, t->pending.path, t->pending.dst_path,
                              t->pending.has_flags, t->pending.flags);
            bump_path_epoch(ctx, t->pending.path);
            bump_path_epoch(ctx, t->pending.dst_path);
            if (ctx->workspace_root != NULL &&
                !path_in_workspace(ctx, t->pending.dst_path) &&
                !path_is_pseudo_fs(t->pending.dst_path)) {
                outside_written_insert(&ctx->outside_written, t->pending.dst_path);
            }
        }
        break;
    case PENDING_UNLINK:
        if (t->pending.path && !path_matches_skip_prefix(ctx, t->pending.path) &&
            (ctx->workspace_root == NULL || path_in_workspace(ctx, t->pending.path))) {
            emit_unlink_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, ctx->attempt_id,
                              t->pending.syscall_name, t->pending.path,
                              t->pending.has_flags, t->pending.flags);
            bump_path_epoch(ctx, t->pending.path);
        }
        break;
    case PENDING_EXEC: {
        /* Fallback only if PTRACE_EVENT_EXEC did not already consume pending. */
        t->tgid = t->tid;
        t->stdout_valid = false;
        t->stderr_valid = false;
        fdt_on_exec(t);
        uint32_t seq = ctx->next_unit_seq++;
        t->unit_seq = seq;
        const char *path = t->pending.path;
        char exe_buf[PF_MAX_PATH];
        const char *exe_realpath = NULL;
        if (read_proc_link(t->tid, "exe", exe_buf, sizeof(exe_buf)) == 0 && exe_buf[0] != '\0') {
            exe_realpath = exe_buf;
            if (!path || path[0] == '\0') {
                path = exe_buf;
            }
        }
        if (path && path[0] != '\0') {
            emit_exec_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, t->spawn_ns,
                            ctx->attempt_id, t->pending.syscall_name, path, exe_realpath, t->pending.cwd,
                            seq, t->pending.has_exec_argv, t->pending.exec_argv, t->pending.exec_argc);
        }
        t->spawn_ns = 0;
        break;
    }
    default:
        break;
    }

    pending_clear(&t->pending);
}

void handle_exec_event(trace_ctx_t *ctx, tracee_t *t, pid_t former_tid, tracee_t *former_t) {
    /* Multi-threaded exec: transfer pending execve metadata and fd table from former thread. */
    if (former_t && former_t != t) {
        if (former_t->pending.active && former_t->pending.kind == PENDING_EXEC) {
            pending_clear(&t->pending);
            t->pending = former_t->pending;
            memset(&former_t->pending, 0, sizeof(former_t->pending));
        }
        if (former_t->fdt && former_t->fdt != t->fdt) {
            fdt_unref(t->fdt);
            t->fdt = fdt_ref(former_t->fdt);
        }
    }
    (void)former_tid;

    char exe_buf[PF_MAX_PATH];
    char cwd_buf[PF_MAX_PATH];
    const char *path = NULL;
    const char *exe_realpath = NULL;
    const char *cwd = NULL;
    const char *sc_name = "execve";
    bool has_argv = false;
    char *const *exec_argv = NULL;
    size_t exec_argc = 0;

    if (t->pending.active && t->pending.kind == PENDING_EXEC) {
        if (t->pending.path && t->pending.path[0] != '\0') {
            path = t->pending.path;
        }
        if (t->pending.cwd && t->pending.cwd[0] != '\0') {
            cwd = t->pending.cwd;
        }
        if (t->pending.syscall_name[0] != '\0') {
            sc_name = t->pending.syscall_name;
        }
        has_argv = t->pending.has_exec_argv;
        exec_argv = t->pending.exec_argv;
        exec_argc = t->pending.exec_argc;
    }

    if (read_proc_link(t->tid, "exe", exe_buf, sizeof(exe_buf)) == 0 && exe_buf[0] != '\0') {
        exe_realpath = exe_buf;
        if (!path) {
            path = exe_buf;
        }
    }
    if (!cwd && read_proc_link(t->tid, "cwd", cwd_buf, sizeof(cwd_buf)) == 0) {
        cwd = cwd_buf;
    }

    t->tgid = t->tid;
    t->stdout_valid = false;
    t->stderr_valid = false;
    fdt_on_exec(t);
    uint32_t seq = ctx->next_unit_seq++;
    t->unit_seq = seq;

    if (path && path[0] != '\0') {
        emit_exec_event(ctx->out_fd, realtime_ns(), t->tid, t->ppid, t->tgid, t->spawn_ns,
                        ctx->attempt_id, sc_name, path, exe_realpath, cwd,
                        seq, has_argv, exec_argv, exec_argc);
    }

    t->spawn_ns = 0;
    pending_clear(&t->pending);
    t->in_syscall = false;
}

void handle_syscall_stop(trace_ctx_t *ctx, tracee_t *t) {
    if (ctx->use_syscall_info) {
        struct __ptrace_syscall_info info;
        memset(&info, 0, sizeof(info));
        long rc = ptrace(PTRACE_GET_SYSCALL_INFO, t->tid, (void *)sizeof(info), &info);
        if (rc >= 0) {
            if (info.op == PTRACE_SYSCALL_INFO_ENTRY) {
                uint64_t args[6];
                for (int i = 0; i < 6; i++) {
                    args[i] = info.entry.args[i];
                }
                handle_entry(ctx, t, info.arch, info.entry.nr, args);
            } else if (info.op == PTRACE_SYSCALL_INFO_EXIT) {
                handle_exit(ctx, t, info.exit.rval, info.exit.is_error != 0);
            }
            return;
        }
        if (errno == ESRCH) {
            return;
        }
        if (errno == EINVAL || errno == EIO || errno == EOPNOTSUPP) {
            ctx->use_syscall_info = false;
        } else {
            return;
        }
    }

    /* Fallback path via PTRACE_GETREGS (x86-64 only). */
    struct user_regs_struct regs;
    if (ptrace(PTRACE_GETREGS, t->tid, NULL, &regs) != 0) {
        return;
    }
    if (!t->in_syscall) {
        t->in_syscall = true;
        uint64_t args[6] = {
            regs.rdi, regs.rsi, regs.rdx, regs.r10, regs.r8, regs.r9
        };
        handle_entry(ctx, t, AUDIT_ARCH_X86_64, regs.orig_rax, args);
    } else {
        t->in_syscall = false;
        int64_t rval = (int64_t)regs.rax;
        bool is_err = (rval < 0 && rval >= -4095);
        handle_exit(ctx, t, rval, is_err);
    }
}
