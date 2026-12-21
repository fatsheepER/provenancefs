#ifndef PF_TRACE_H
#define PF_TRACE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#define PF_TRACE_VERSION "0.3.0"
/* v3: `open` is an observation only; content dependencies come from `read` (positive bytes
 * returned by read/pread64/readv/preadv/preadv2 or the input side of sendfile/splice/
 * copy_file_range). `map` (mmap of a traced file) is an observation, never a read. */
#define PF_TRACE_SCHEMA_VERSION "pf.trace.v4"

#define PF_MAX_PATH 4096
#define PF_MAX_SKIP_PREFIXES 32
#define PF_DEFAULT_KILL_GRACE_MS 1000
#define PF_MAX_KILL_GRACE_MS 60000
#define PF_POST_EXIT_DRAIN_MS 200

#define PF_EXEC_ARGV_MAX_ITEMS 32
#define PF_EXEC_ARGV_MAX_ITEM_LEN 256
#define PF_EXEC_ARGV_MAX_TOTAL_BYTES 2048

#define PF_STDIO_MAGIC "PFSTDIO1"
#define PF_STDIO_MAGIC_LEN 8
#define PF_STDIO_FRAME_HDR_LEN 36
#define PF_STDIO_MAX_UNIT_BYTES (512u * 1024u)
#define PF_STDIO_SOFT_TOTAL_BYTES (16u * 1024u * 1024u)
#define PF_STDIO_UNIT_FLOOR_BYTES (128u * 1024u)
#define PF_STDIO_HARD_TOTAL_BYTES (64u * 1024u * 1024u)

#define PF_OUTSIDE_WRITTEN_MAX_ENTRIES 4096
#define PF_OUTSIDE_WRITTEN_BUCKETS 8192

/* Highest fd number mirrored in a tracer-side fd table; larger fds are resolved per use. */
#define PF_FDT_MAX_FD (1 << 20)
/* Path-hash buckets whose generation advances on every traced mutation (write-open, rename,
 * unlink). A reader re-emits `read` after its path bucket advanced, so read-time ordering
 * against later writes stays observable without logging every read syscall. */
#define PF_PATH_EPOCH_BUCKETS 1024

typedef struct {
    pid_t tgid;
    uint32_t unit_seq;
    uint32_t epoch;
} read_key_t;

/* Open file description (kernel `struct file`), shared by dup/fork. */
typedef struct ofd {
    uint32_t refs;
    uint64_t pipe_id;
    uint64_t open_id;
    char *path;       /* normalized absolute path when tracked */
    bool tracked;     /* path passes the workspace/outside-written trace filter */
    bool inherited;   /* resolved lazily from /proc (open not observed in this trace) */
    bool deleted;     /* /proc link reported "(deleted)" at resolution time */
    uint32_t epoch_bucket;
    bool data_emitted;
    read_key_t data_key;
    bool obs_emitted;
    read_key_t obs_key;
    bool map_emitted;
    read_key_t map_key;
} ofd_t;

typedef struct {
    ofd_t *ofd;
    bool cloexec;
} fd_slot_t;

typedef struct fd_table {
    uint32_t refs;
    fd_slot_t *slots;
    size_t cap;
} fd_table_t;

typedef enum {
    FDOP_NONE = 0,
    FDOP_DUP,
    FDOP_DUP2,
    FDOP_DUP3,
    FDOP_FCNTL_DUPFD,
    FDOP_FCNTL_DUPFD_CLOEXEC,
    FDOP_FCNTL_SETFD,
    FDOP_CLOSE,
    FDOP_CLOSE_RANGE,
    FDOP_UNSHARE,
} fdop_kind_t;

typedef enum {
    PENDING_NONE = 0,
    PENDING_PIPE,
    PENDING_OPEN,
    PENDING_RENAME,
    PENDING_UNLINK,
    PENDING_EXEC,
    PENDING_WRITE,
    PENDING_WRITEV,
    PENDING_FDOP,
    PENDING_READ,
    PENDING_MAP,
} pending_kind_t;

typedef struct {
    uint64_t pipe_read, pipe_write;
    int64_t pipe_start;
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
    char **exec_argv;
    size_t exec_argc;
    bool has_exec_argv;
    uint8_t stdio_fd;
    uint8_t stdio_inv_mask; /* bit 0 = stdout (fd 1), bit 1 = stderr (fd 2) */
    uintptr_t stdio_ptr;
    size_t stdio_count;
    fdop_kind_t fdop;
    int fd;          /* PENDING_READ / PENDING_MAP / fd ops: primary fd */
    int fd2;         /* dup2/dup3 newfd */
    uint64_t arg;    /* fcntl arg / close_range last / mmap prot / unshare flags */
    uint64_t arg2;   /* close_range flags / mmap flags */
    int64_t entry_ts_ns; /* CLOCK_REALTIME at read syscall entry (precedes in-syscall writes) */
} pending_syscall_t;

typedef struct tracee {
    pid_t tid;
    pid_t ppid;
    pid_t tgid;
    int64_t spawn_ns;
    uint32_t unit_seq;
    bool early_stop;
    bool in_syscall; /* Fallback toggle if PTRACE_GET_SYSCALL_INFO is unavailable */
    bool clone_flags_known;
    bool clone_is_thread;
    uint64_t clone_flags;
    fd_table_t *fdt;
    uint64_t stdout_dev;
    uint64_t stdout_ino;
    bool stdout_valid;
    uint64_t stderr_dev;
    uint64_t stderr_ino;
    bool stderr_valid;
    pending_syscall_t pending;
    struct tracee *next;
} tracee_t;

typedef struct {
    uint32_t bytes;
    bool is_binary;
} stdio_unit_state_t;

typedef struct {
    char *slots[PF_OUTSIDE_WRITTEN_BUCKETS];
    size_t count;
    bool degraded;
} outside_written_set_t;

typedef void (*invalidate_tgid_stdio_fn)(void *user, pid_t tgid, bool inv_out, bool inv_err);

typedef struct {
    int out_fd;
    int stdio_fd;
    const char *attempt_id;
    bool use_syscall_info;
    uint32_t next_unit_seq;
    const char *skip_prefixes[PF_MAX_SKIP_PREFIXES];
    size_t skip_prefix_lens[PF_MAX_SKIP_PREFIXES];
    size_t skip_prefix_count;
    const char *workspace_root;
    size_t workspace_root_len;
    outside_written_set_t outside_written;
    stdio_unit_state_t *stdio_units;
    size_t stdio_units_cap;
    size_t stdio_total_bytes;
    size_t stdio_max_unit_bytes;
    size_t stdio_soft_total_bytes;
    size_t stdio_unit_floor_bytes;
    size_t stdio_hard_total_bytes;
    uint8_t *stdio_buf;
    size_t stdio_buf_cap;
    invalidate_tgid_stdio_fn invalidate_tgid_stdio;
    void *invalidate_user;
    uint64_t next_open_id;
    uint32_t path_epoch[PF_PATH_EPOCH_BUCKETS];
} trace_ctx_t;

/* json_out.c */
int write_all(int fd, const void *buf, size_t len);
int64_t monotonic_ms(void);
int64_t realtime_ns(void);
bool is_valid_identifier(const char *s);
int emit_cmd_start(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                   const char *attempt_id, const char *cmd, const char *cwd);
int emit_open_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                    const char *attempt_id, const char *syscall_name,
                    const char *path, const char *mode, uint64_t flags,
                    uint64_t open_id, int opened_fd);
int emit_read_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                    const char *attempt_id, const char *syscall_name, const char *path,
                    uint64_t open_id, int read_fd, const char *result, int64_t bytes,
                    int err, bool inherited, bool deleted);
int emit_map_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                   const char *attempt_id, const char *path, uint64_t open_id,
                   int map_fd, uint64_t prot, uint64_t map_flags, bool inherited, bool deleted);
int emit_rename_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                      const char *attempt_id, const char *syscall_name,
                      const char *src_path, const char *dst_path,
                      bool has_flags, uint64_t flags);
int emit_unlink_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                      const char *attempt_id, const char *syscall_name,
                      const char *path, bool has_flags, uint64_t flags);
int emit_exec_event(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                    int64_t spawn_ns, const char *attempt_id, const char *syscall_name,
                    const char *path, const char *exe_realpath, const char *cwd,
                    uint32_t unit_seq, bool has_argv, char *const *exec_argv, size_t exec_argc);
int emit_proc_exit(int fd, int64_t ts_ns, pid_t pid, pid_t ppid, pid_t tgid,
                   const char *attempt_id,
                   bool has_exit_code, int exit_code,
                   bool has_signal, int sig);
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

int emit_pipe_event(trace_ctx_t *ctx, tracee_t *t, uint64_t id, const char *direction, int64_t count, int64_t ts);

/* fd_table.c */
ofd_t *ofd_new(uint64_t open_id, const char *path, bool tracked);
void ofd_unref(ofd_t *o);
fd_table_t *fdt_new(void);
fd_table_t *fdt_ref(fd_table_t *t);
void fdt_unref(fd_table_t *t);
fd_table_t *fdt_clone(const fd_table_t *src);
fd_table_t *fdt_unshare(fd_table_t *t);
fd_slot_t *fdt_get(fd_table_t *t, int fd);
void fdt_close(fd_table_t *t, int fd);
void fdt_install(fd_table_t *t, int fd, ofd_t *ofd, bool cloexec);
void fdt_dup(fd_table_t *t, int oldfd, int newfd, bool cloexec);
void fdt_set_cloexec(fd_table_t *t, int fd, bool cloexec);
void fdt_close_range(fd_table_t *t, unsigned int first, unsigned int last, bool cloexec_only);
void fdt_drop_cloexec(fd_table_t *t);

/* syscall_decode.c */
fd_table_t *tracee_fdt(tracee_t *t);
void pending_clear(pending_syscall_t *p);
void trace_ctx_cleanup(trace_ctx_t *ctx);
const char *classify_open_mode(uint64_t flags);
bool path_matches_skip_prefix(const trace_ctx_t *ctx, const char *path);
bool path_in_workspace(const trace_ctx_t *ctx, const char *path);
bool path_is_pseudo_fs(const char *path);
void handle_syscall_stop(trace_ctx_t *ctx, tracee_t *t);
void handle_exec_event(trace_ctx_t *ctx, tracee_t *t, pid_t former_tid, tracee_t *former_t);

#endif /* PF_TRACE_H */
