#ifndef PF_TRACE_H
#define PF_TRACE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#define PF_TRACE_VERSION "0.2.0"
#define PF_TRACE_SCHEMA_VERSION "pf.trace.v2"

#define PF_MAX_PATH 4096
#define PF_MAX_SKIP_PREFIXES 32
#define PF_DEFAULT_KILL_GRACE_MS 1000
#define PF_MAX_KILL_GRACE_MS 60000
#define PF_POST_EXIT_DRAIN_MS 200

typedef enum {
    PENDING_NONE = 0,
    PENDING_OPEN,
    PENDING_RENAME,
    PENDING_UNLINK,
    PENDING_EXEC,
} pending_kind_t;

typedef struct {
    bool active;
    pending_kind_t kind;
    char syscall_name[16];
    char *path;
    char *dst_path;
    char *cwd;
    const char *mode;
    uint64_t flags;
    bool has_flags;
    bool skip;
} pending_syscall_t;

typedef struct tracee {
    pid_t tid;
    pid_t ppid;
    pid_t tgid;
    int64_t spawn_ns;
    bool early_stop;
    bool in_syscall; /* Fallback toggle if PTRACE_GET_SYSCALL_INFO is unavailable */
    bool clone_flags_known;
    bool clone_is_thread;
    pending_syscall_t pending;
    struct tracee *next;
} tracee_t;

typedef struct {
    int out_fd;
    const char *attempt_id;
    bool use_syscall_info;
    const char *skip_prefixes[PF_MAX_SKIP_PREFIXES];
    size_t skip_prefix_lens[PF_MAX_SKIP_PREFIXES];
    size_t skip_prefix_count;
} trace_ctx_t;

/* json_out.c */
int64_t monotonic_ms(void);
int64_t realtime_ns(void);
bool is_valid_identifier(const char *s);
int emit_cmd_start(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                   const char *attempt_id, const char *cmd, const char *cwd);
int emit_open_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                    const char *attempt_id, const char *syscall_name,
                    const char *path, const char *mode, uint64_t flags);
int emit_rename_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                      const char *attempt_id, const char *syscall_name,
                      const char *src_path, const char *dst_path,
                      bool has_flags, uint64_t flags);
int emit_unlink_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                      const char *attempt_id, const char *syscall_name,
                      const char *path, bool has_flags, uint64_t flags);
int emit_exec_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                    int64_t spawn_ns, const char *attempt_id, const char *syscall_name,
                    const char *path, const char *cwd);
int emit_proc_exit(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                   const char *attempt_id);
int emit_truncated_event(int fd, int64_t ts_ns, pid_t pid, pid_t tgid,
                         const char *attempt_id, int64_t duration_ms,
                         int sig, const char *reason,
                         int64_t timeout_ms, int64_t kill_grace_ms);
int emit_cmd_end(int fd, int64_t ts_ns, pid_t pid, pid_t tgid, const char *attempt_id,
                 bool has_exit_code, int exit_code,
                 bool has_signal, int sig, int64_t duration_ms);

/* path_resolve.c */
int read_tracee_bytes(pid_t tid, uintptr_t remote_addr, void *buf, size_t len);
int read_tracee_string(pid_t tid, uintptr_t remote_addr, char *buf, size_t max_len);
int read_proc_link(pid_t tid, const char *subpath, char *buf, size_t buf_size);
int normalize_abs_path(const char *input, char *out, size_t out_size);
char *resolve_tracee_path(pid_t tid, int dirfd, const char *raw_path);

/* syscall_decode.c */
void pending_clear(pending_syscall_t *p);
const char *classify_open_mode(uint64_t flags);
bool path_matches_skip_prefix(const trace_ctx_t *ctx, const char *path);
void handle_syscall_stop(trace_ctx_t *ctx, tracee_t *t);
void handle_exec_event(trace_ctx_t *ctx, tracee_t *t, pid_t former_tid, tracee_t *former_t);

#endif /* PF_TRACE_H */
