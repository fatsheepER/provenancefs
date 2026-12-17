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
    if (!t->pending.path) {
        return; /* Defer to handle_exit fd fallback */
    }
    if (path_matches_skip_prefix(ctx, t->pending.path)) {
        pending_clear(&t->pending);
        return;
    }
    if (ctx->workspace_root != NULL && !path_in_workspace(ctx, t->pending.path)) {
        if (path_is_pseudo_fs(t->pending.path)) {
            pending_clear(&t->pending);
            return;
        }
        bool is_read_only = (t->pending.mode && t->pending.mode[0] == 'r' && t->pending.mode[1] == '\0');
        if (is_read_only && !outside_written_contains(&ctx->outside_written, t->pending.path)) {
            pending_clear(&t->pending);
            return;
        }
    }
}

static void handle_entry(trace_ctx_t *ctx, tracee_t *t, uint32_t arch, uint64_t nr, const uint64_t args[6]) {
    pending_clear(&t->pending);
    t->clone_flags_known = false;
    t->clone_is_thread = false;

    /* We target Linux x86-64 (AUDIT_ARCH_X86_64). */
    if (arch != AUDIT_ARCH_X86_64) {
        return;
    }

    char raw_path[PF_MAX_PATH];
    char raw_dst[PF_MAX_PATH];

    switch (nr) {
    case SYS_write: {
        if (ctx->stdio_fd < 0) {
            return;
        }
        int fd = (int)args[0];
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
        if (ctx->stdio_fd < 0) {
            return;
        }
        int fd = (int)args[0];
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
    case SYS_dup: {
        if (ctx->stdio_fd >= 0) {
            t->pending.active = true;
            t->pending.kind = PENDING_FD_DUP;
        }
        break;
    }
    case SYS_dup2:
    case SYS_dup3: {
        if (ctx->stdio_fd >= 0) {
            int newfd = (int)args[1];
            if (newfd == 1 || newfd == 2) {
                t->pending.active = true;
                t->pending.kind = PENDING_FD_INV;
                t->pending.stdio_inv_mask = (newfd == 1) ? 1u : 2u;
            }
        }
        break;
    }
    case SYS_close: {
        if (ctx->stdio_fd >= 0) {
            int fd = (int)args[0];
            if (fd == 1 || fd == 2) {
                t->pending.active = true;
                t->pending.kind = PENDING_FD_INV;
                t->pending.stdio_inv_mask = (fd == 1) ? 1u : 2u;
            }
        }
        break;
    }
    case SYS_close_range: {
        if (ctx->stdio_fd >= 0) {
            uint32_t first = (uint32_t)args[0];
            uint32_t last = (uint32_t)args[1];
            uint8_t mask = 0;
            if (first <= 1u && last >= 1u) {
                mask |= 1u;
            }
            if (first <= 2u && last >= 2u) {
                mask |= 2u;
            }
            if (mask != 0) {
                t->pending.active = true;
                t->pending.kind = PENDING_FD_INV;
                t->pending.stdio_inv_mask = mask;
            }
        }
        break;
    }
    case SYS_fcntl: {
        if (ctx->stdio_fd >= 0) {
            int cmd = (int)args[1];
            if (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) {
                int min_fd = (int)args[2];
                if (min_fd <= 2) {
                    t->pending.active = true;
                    t->pending.kind = PENDING_FD_DUP;
                }
            }
        }
        break;
    }
    case SYS_clone: {
        uint64_t flags = args[0];
        t->clone_flags_known = true;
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
            t->clone_is_thread = ((flags & (uint64_t)CLONE_THREAD) != 0);
        }
        break;
    }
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
    if (is_error || rval < 0) {
        pending_clear(&t->pending);
        return;
    }

    int64_t ts_ns = realtime_ns();

    switch (t->pending.kind) {
    case PENDING_WRITE:
    case PENDING_WRITEV:
        handle_stdio_write_exit(ctx, t, rval, ts_ns);
        break;
    case PENDING_FD_DUP: {
        int new_fd = (int)rval;
        if (new_fd == 1 || new_fd == 2) {
            invalidate_stdio_cache(ctx, t, new_fd == 1, new_fd == 2);
        }
        break;
    }
    case PENDING_FD_INV: {
        uint8_t mask = t->pending.stdio_inv_mask;
        invalidate_stdio_cache(ctx, t, (mask & 1u) != 0, (mask & 2u) != 0);
        break;
    }
    case PENDING_OPEN: {
        int opened_fd = (int)rval;
        if (ctx->stdio_fd >= 0 && (opened_fd == 1 || opened_fd == 2)) {
            invalidate_stdio_cache(ctx, t, opened_fd == 1, opened_fd == 2);
        }
        if (is_fd_directory(t->tid, opened_fd)) {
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
            break;
        }
        if (ctx->workspace_root != NULL && !path_in_workspace(ctx, path)) {
            if (path_is_pseudo_fs(path)) {
                break;
            }
            bool is_read_only = (t->pending.mode && t->pending.mode[0] == 'r' && t->pending.mode[1] == '\0');
            if (is_read_only) {
                if (!outside_written_contains(&ctx->outside_written, path)) {
                    break;
                }
            } else {
                outside_written_insert(&ctx->outside_written, path);
            }
        }
        emit_open_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, ctx->attempt_id,
                        t->pending.syscall_name, path, t->pending.mode, t->pending.flags);
        break;
    }
    case PENDING_RENAME:
        if (t->pending.path && t->pending.dst_path &&
            !(path_matches_skip_prefix(ctx, t->pending.path) &&
              path_matches_skip_prefix(ctx, t->pending.dst_path))) {
            emit_rename_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, ctx->attempt_id,
                              t->pending.syscall_name, t->pending.path, t->pending.dst_path,
                              t->pending.has_flags, t->pending.flags);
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
        }
        break;
    case PENDING_EXEC: {
        /* Fallback only if PTRACE_EVENT_EXEC did not already consume pending. */
        t->tgid = t->tid;
        t->stdout_valid = false;
        t->stderr_valid = false;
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
    /* Multi-threaded exec: transfer pending execve metadata from former thread if needed. */
    if (former_t && former_t != t && former_t->pending.active && former_t->pending.kind == PENDING_EXEC) {
        pending_clear(&t->pending);
        t->pending = former_t->pending;
        memset(&former_t->pending, 0, sizeof(former_t->pending));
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
