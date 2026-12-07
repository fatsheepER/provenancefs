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

void pending_clear(pending_syscall_t *p) {
    free(p->path);
    free(p->dst_path);
    free(p->cwd);
    memset(p, 0, sizeof(*p));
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

static bool is_fd_directory(pid_t tid, int fd) {
    char proc_fd[64];
    snprintf(proc_fd, sizeof(proc_fd), "/proc/%d/fd/%d", (int)tid, fd);
    struct stat st;
    if (stat(proc_fd, &st) != 0) {
        return false;
    }
    return S_ISDIR(st.st_mode);
}

static void handle_entry(const trace_ctx_t *ctx, tracee_t *t, uint32_t arch, uint64_t nr, const uint64_t args[6]) {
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
        if (t->pending.path && path_matches_skip_prefix(ctx, t->pending.path)) {
            pending_clear(&t->pending);
        }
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
        if (t->pending.path && path_matches_skip_prefix(ctx, t->pending.path)) {
            pending_clear(&t->pending);
        }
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
        if (t->pending.path && path_matches_skip_prefix(ctx, t->pending.path)) {
            pending_clear(&t->pending);
        }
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
        if (t->pending.path && path_matches_skip_prefix(ctx, t->pending.path)) {
            pending_clear(&t->pending);
        }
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
        if (!t->pending.path || path_matches_skip_prefix(ctx, t->pending.path)) {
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
        if (!t->pending.path || path_matches_skip_prefix(ctx, t->pending.path)) {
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
    case PENDING_OPEN: {
        int opened_fd = (int)rval;
        if (is_fd_directory(t->tid, opened_fd)) {
            break;
        }
        const char *path = t->pending.path;
        char fallback[PF_MAX_PATH];
        if (!path || path[0] == '\0') {
            char fd_sub[64];
            snprintf(fd_sub, sizeof(fd_sub), "fd/%d", opened_fd);
            if (read_proc_link(t->tid, fd_sub, fallback, sizeof(fallback)) == 0 && fallback[0] == '/') {
                path = fallback;
            }
        }
        if (path && path[0] != '\0' && !path_matches_skip_prefix(ctx, path)) {
            emit_open_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, ctx->attempt_id,
                            t->pending.syscall_name, path, t->pending.mode, t->pending.flags);
        }
        break;
    }
    case PENDING_RENAME:
        if (t->pending.path && t->pending.dst_path &&
            !(path_matches_skip_prefix(ctx, t->pending.path) &&
              path_matches_skip_prefix(ctx, t->pending.dst_path))) {
            emit_rename_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, ctx->attempt_id,
                              t->pending.syscall_name, t->pending.path, t->pending.dst_path,
                              t->pending.has_flags, t->pending.flags);
        }
        break;
    case PENDING_UNLINK:
        if (t->pending.path && !path_matches_skip_prefix(ctx, t->pending.path)) {
            emit_unlink_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, ctx->attempt_id,
                              t->pending.syscall_name, t->pending.path,
                              t->pending.has_flags, t->pending.flags);
        }
        break;
    case PENDING_EXEC: {
        /* Fallback only if PTRACE_EVENT_EXEC did not already consume pending. */
        t->tgid = t->tid;
        const char *path = t->pending.path;
        char exe_buf[PF_MAX_PATH];
        if (!path || path[0] == '\0') {
            if (read_proc_link(t->tid, "exe", exe_buf, sizeof(exe_buf)) == 0) {
                path = exe_buf;
            }
        }
        if (path && path[0] != '\0') {
            emit_exec_event(ctx->out_fd, ts_ns, t->tid, t->ppid, t->tgid, t->spawn_ns,
                            ctx->attempt_id, t->pending.syscall_name, path, t->pending.cwd);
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
    const char *cwd = NULL;
    const char *sc_name = "execve";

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
    }

    if (!path && read_proc_link(t->tid, "exe", exe_buf, sizeof(exe_buf)) == 0) {
        path = exe_buf;
    }
    if (!cwd && read_proc_link(t->tid, "cwd", cwd_buf, sizeof(cwd_buf)) == 0) {
        cwd = cwd_buf;
    }

    t->tgid = t->tid;
    if (path && path[0] != '\0') {
        emit_exec_event(ctx->out_fd, realtime_ns(), t->tid, t->ppid, t->tgid, t->spawn_ns,
                        ctx->attempt_id, sc_name, path, cwd);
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
