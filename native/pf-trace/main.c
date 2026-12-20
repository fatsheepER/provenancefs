#include "pf_trace.h"
#include "../common/pf_rpc.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/signalfd.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sched.h>
#include <unistd.h>

#ifndef CLONE_FILES
#define CLONE_FILES 0x00000400
#endif

#ifndef PTRACE_O_EXITKILL
#define PTRACE_O_EXITKILL (1 << 20)
#endif

#ifndef PTRACE_EVENT_STOP
#define PTRACE_EVENT_STOP 128
#endif

/* Dynamic hash table of active tracees (keyed by TID). */
#define TRACEE_BUCKETS 1024

typedef struct {
    tracee_t *buckets[TRACEE_BUCKETS];
    size_t count;
} tracee_table_t;

static unsigned int tid_hash(pid_t tid) {
    return ((unsigned int)tid * 2654435761u) % TRACEE_BUCKETS;
}

static tracee_t *table_find(tracee_table_t *tbl, pid_t tid) {
    unsigned int h = tid_hash(tid);
    for (tracee_t *cur = tbl->buckets[h]; cur != NULL; cur = cur->next) {
        if (cur->tid == tid) {
            return cur;
        }
    }
    return NULL;
}

static pid_t read_proc_tgid(pid_t tid) {
    char status_path[64];
    snprintf(status_path, sizeof(status_path), "/proc/%d/status", (int)tid);
    int fd = open(status_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return tid;
    }
    char buf[1024];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) {
        return tid;
    }
    buf[n] = '\0';
    const char *p = strstr(buf, "Tgid:");
    if (!p) {
        return tid;
    }
    p += 5;
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    char *endp = NULL;
    long v = strtol(p, &endp, 10);
    if (!endp || endp == p || v <= 0) {
        return tid;
    }
    return (pid_t)v;
}

static tracee_t *table_insert(tracee_table_t *tbl, pid_t tid, pid_t ppid, pid_t tgid,
                              int64_t spawn_ns, bool early_stop) {
    tracee_t *existing = table_find(tbl, tid);
    if (existing) {
        if (ppid > 0) {
            existing->ppid = ppid;
        }
        if (tgid > 0) {
            existing->tgid = tgid;
        }
        if (spawn_ns > 0 && (existing->spawn_ns <= 0 || spawn_ns < existing->spawn_ns)) {
            existing->spawn_ns = spawn_ns;
        }
        return existing;
    }
    tracee_t *node = calloc(1, sizeof(tracee_t));
    if (!node) {
        return NULL;
    }
    node->tid = tid;
    node->ppid = ppid;
    node->tgid = tgid;
    node->spawn_ns = spawn_ns;
    node->early_stop = early_stop;
    unsigned int h = tid_hash(tid);
    node->next = tbl->buckets[h];
    tbl->buckets[h] = node;
    tbl->count++;
    return node;
}

static void table_remove(tracee_table_t *tbl, pid_t tid) {
    unsigned int h = tid_hash(tid);
    tracee_t **pp = &tbl->buckets[h];
    while (*pp) {
        if ((*pp)->tid == tid) {
            tracee_t *victim = *pp;
            *pp = victim->next;
            pending_clear(&victim->pending);
            fdt_unref(victim->fdt);
            free(victim);
            tbl->count--;
            return;
        }
        pp = &(*pp)->next;
    }
}

static void table_clear(tracee_table_t *tbl) {
    for (size_t i = 0; i < TRACEE_BUCKETS; i++) {
        tracee_t *cur = tbl->buckets[i];
        while (cur) {
            tracee_t *next = cur->next;
            pending_clear(&cur->pending);
            fdt_unref(cur->fdt);
            free(cur);
            cur = next;
        }
        tbl->buckets[i] = NULL;
    }
    tbl->count = 0;
}

static void table_invalidate_tgid_stdio(void *user, pid_t tgid, bool inv_out, bool inv_err) {
    tracee_table_t *tbl = (tracee_table_t *)user;
    if (!tbl || tbl->count <= 1 || tgid <= 0) {
        return;
    }
    for (size_t i = 0; i < TRACEE_BUCKETS; i++) {
        for (tracee_t *cur = tbl->buckets[i]; cur != NULL; cur = cur->next) {
            if (cur->tgid == tgid) {
                if (inv_out) {
                    cur->stdout_valid = false;
                }
                if (inv_err) {
                    cur->stderr_valid = false;
                }
            }
        }
    }
}

static void emit_proc_exit_status(int out_fd, int64_t ts_ns, pid_t tid, pid_t ppid, pid_t tgid,
                                  const char *attempt_id, bool has_status, int status) {
    bool has_exit_code = has_status && WIFEXITED(status);
    int exit_code = has_exit_code ? WEXITSTATUS(status) : 0;
    bool has_signal = has_status && WIFSIGNALED(status);
    int sig = has_signal ? WTERMSIG(status) : 0;
    emit_proc_exit(out_fd, ts_ns, tid, ppid, tgid, attempt_id,
                   has_exit_code, exit_code, has_signal, sig);
}

/* Scan /proc to kill any descendants that escaped root_pgid (e.g. via setsid()). */
typedef struct {
    pid_t pid;
    pid_t ppid;
    pid_t pgid;
    pid_t sid;
} proc_entry_t;

static void kill_proc_descendants(pid_t root_pid, tracee_table_t *tbl, int sig) {
    pid_t self_pid = getpid();

    /* 1. Signal the entire process group of root_pid. */
    if (root_pid > 1) {
        (void)kill(-root_pid, sig);
    }

    /* 2. Signal every tracked tracee TID directly (covers setsid() children). */
    for (size_t i = 0; i < TRACEE_BUCKETS; i++) {
        for (tracee_t *t = tbl->buckets[i]; t != NULL; t = t->next) {
            if (t->tid > 1 && t->tid != self_pid) {
                (void)kill(t->tid, sig);
            }
        }
    }

    /* 3. Defense-in-depth: scan /proc for any transitive descendants of root_pid. */
    DIR *dir = opendir("/proc");
    if (!dir) {
        return;
    }
    size_t cap = 256;
    size_t len = 0;
    proc_entry_t *entries = malloc(cap * sizeof(proc_entry_t));
    if (!entries) {
        closedir(dir);
        return;
    }

    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        if (!isdigit((unsigned char)de->d_name[0])) {
            continue;
        }
        char *endp = NULL;
        long pid_l = strtol(de->d_name, &endp, 10);
        if (!endp || *endp != '\0' || pid_l <= 1 || pid_l == (long)self_pid) {
            continue;
        }
        char stat_path[64];
        snprintf(stat_path, sizeof(stat_path), "/proc/%ld/stat", pid_l);
        int fd = open(stat_path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            continue;
        }
        char buf[512];
        ssize_t n = read(fd, buf, sizeof(buf) - 1);
        close(fd);
        if (n <= 0) {
            continue;
        }
        buf[n] = '\0';
        char *rparen = strrchr(buf, ')');
        if (!rparen || rparen[1] != ' ') {
            continue;
        }
        char state = 0;
        int ppid = 0, pgid = 0, sid = 0;
        if (sscanf(rparen + 2, "%c %d %d %d", &state, &ppid, &pgid, &sid) != 4) {
            continue;
        }
        if (len == cap) {
            cap *= 2;
            proc_entry_t *grown = realloc(entries, cap * sizeof(proc_entry_t));
            if (!grown) {
                break;
            }
            entries = grown;
        }
        entries[len++] = (proc_entry_t){
            .pid = (pid_t)pid_l,
            .ppid = (pid_t)ppid,
            .pgid = (pid_t)pgid,
            .sid = (pid_t)sid,
        };
    }
    closedir(dir);

    bool *marked = calloc(len ? len : 1, sizeof(bool));
    if (marked) {
        bool changed = true;
        for (size_t i = 0; i < len; i++) {
            if (entries[i].pid == root_pid ||
                entries[i].ppid == root_pid ||
                entries[i].pgid == root_pid ||
                entries[i].sid == root_pid ||
                table_find(tbl, entries[i].pid) != NULL) {
                marked[i] = true;
            }
        }
        while (changed) {
            changed = false;
            for (size_t i = 0; i < len; i++) {
                if (marked[i]) {
                    continue;
                }
                for (size_t j = 0; j < len; j++) {
                    if (marked[j] && entries[i].ppid == entries[j].pid) {
                        marked[i] = true;
                        changed = true;
                        break;
                    }
                }
            }
        }
        for (size_t i = 0; i < len; i++) {
            if (marked[i] && entries[i].pid > 1 && entries[i].pid != self_pid) {
                (void)kill(entries[i].pid, sig);
            }
        }
        free(marked);
    }
    free(entries);
}

static void resume_early_stops_for_abort(tracee_table_t *tbl, int sig) {
    for (size_t i = 0; i < TRACEE_BUCKETS; i++) {
        for (tracee_t *t = tbl->buckets[i]; t != NULL; t = t->next) {
            if (t->early_stop) {
                t->early_stop = false;
                (void)ptrace(PTRACE_CONT, t->tid, NULL, (void *)(uintptr_t)sig);
            }
        }
    }
}

static bool resume_orphaned_early_stops(tracee_table_t *tbl, pid_t fallback_ppid) {
    if (tbl->count == 0) {
        return false;
    }
    for (size_t i = 0; i < TRACEE_BUCKETS; i++) {
        for (tracee_t *t = tbl->buckets[i]; t != NULL; t = t->next) {
            if (!t->early_stop) {
                return false;
            }
        }
    }
    /* Every remaining tracee is stuck in early_stop (parents exited before delivering FORK). */
    for (size_t i = 0; i < TRACEE_BUCKETS; i++) {
        for (tracee_t *t = tbl->buckets[i]; t != NULL; t = t->next) {
            t->early_stop = false;
            if (t->ppid == 0) {
                t->ppid = fallback_ppid;
            }
            if (t->tgid == 0) {
                t->tgid = read_proc_tgid(t->tid);
            }
            (void)ptrace(PTRACE_SYSCALL, t->tid, NULL, NULL);
        }
    }
    return true;
}

static void print_help(void) {
    fputs(
        "pf-trace " PF_TRACE_VERSION " — Linux x86-64 ptrace multi-process syscall observer\n"
        "usage: pf-trace [options] -- <cmd> [args...]\n"
        "options:\n"
        "  --out <path>            Write JSONL trace events to <path> (env: PF_TRACE_OUT)\n"
        "  --out-fd <fd>           Write JSONL trace events to open file descriptor\n"
        "  --trace-dir <dir>       Write per-attempt JSONL under <dir> (env: PF_TRACE_DIR)\n"
        "  --attempt-id <id>       Attempt identifier (env: PF_ATTEMPT_ID)\n"
        "  --timeout-ms <ms>       Command timeout in milliseconds (0 = no timeout)\n"
        "  --timeout-sec <sec>     Command timeout in seconds (float allowed, 0 = no timeout)\n"
        "  --kill-grace-ms <ms>    SIGTERM -> SIGKILL grace window (default: 1000)\n"
        "  --cmd-label <str>       Command label recorded in cmd_start\n"
        "  --skip-prefix <dir>     Skip open/unlink/internal-rename under <dir> (repeatable, max 32)\n"
        "  --workspace-root <dir>  Filter outside-workspace read-only opens unless dynamically written\n"
        "  --stdio-out <path>      Capture bounded (dev,ino)-tagged stdout/stderr binary frames to <path>\n"
        "  --stdio-soft-total-bytes <n>\n"
        "                          Soft global stdio cap in bytes before per-unit floor applies (default: 16777216)\n"
        "  --stdio-unit-floor-bytes <n>\n"
        "                          Guaranteed per-unit stdio floor in bytes after soft cap (default: 131072, max: 524288)\n"
        "  --stdio-hard-total-bytes <n>\n"
        "                          Hard global stdio cap ceiling in bytes (default: 67108864)\n"
        "  -V, --version           Print version and exit\n"
        "  -h, --help              Show this help and exit\n",
        stdout
    );
}

static bool parse_nonneg_i64(const char *s, int64_t *out) {
    if (!s || s[0] == '\0' || s[0] == '-') {
        return false;
    }
    errno = 0;
    char *endp = NULL;
    long long v = strtoll(s, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || v < 0) {
        return false;
    }
    *out = (int64_t)v;
    return true;
}

static bool parse_pos_size(const char *s, size_t *out) {
    if (!s || !isdigit((unsigned char)s[0])) {
        return false;
    }
    errno = 0;
    char *endp = NULL;
    unsigned long long v = strtoull(s, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || v == 0 || v > (unsigned long long)SIZE_MAX) {
        return false;
    }
    *out = (size_t)v;
    return true;
}

static bool parse_nonneg_sec_to_ms(const char *s, int64_t *out_ms) {
    if (!s || s[0] == '\0' || s[0] == '-') {
        return false;
    }
    errno = 0;
    char *endp = NULL;
    double secs = strtod(s, &endp);
    if (errno != 0 || !endp || *endp != '\0' || !(secs >= 0.0) || secs > 86400.0 * 365.0) {
        return false;
    }
    *out_ms = (int64_t)(secs * 1000.0 + 0.5);
    return true;
}

static char *join_argv(int argc, char **argv) {
    size_t total = 1;
    for (int i = 0; i < argc; i++) {
        total += strlen(argv[i]) + 1;
    }
    char *buf = malloc(total);
    if (!buf) {
        return NULL;
    }
    char *p = buf;
    for (int i = 0; i < argc; i++) {
        if (i > 0) {
            *p++ = ' ';
        }
        size_t len = strlen(argv[i]);
        memcpy(p, argv[i], len);
        p += len;
    }
    *p = '\0';
    return buf;
}

static int ensure_dir_exists(const char *dir) {
    struct stat st;
    if (stat(dir, &st) == 0) {
        return S_ISDIR(st.st_mode) ? 0 : -1;
    }
    if (mkdir(dir, 0755) == 0 || errno == EEXIST) {
        return 0;
    }
    return -1;
}

static char g_skip_prefix_bufs[PF_MAX_SKIP_PREFIXES][PF_MAX_PATH];

static int add_skip_prefix(const char *raw,
                           const char *prefixes[PF_MAX_SKIP_PREFIXES],
                           size_t lens[PF_MAX_SKIP_PREFIXES],
                           size_t *count) {
    if (!raw || raw[0] != '/') {
        fprintf(stderr, "pf-trace: --skip-prefix requires an absolute directory path: %s\n",
                raw ? raw : "");
        return -1;
    }
    char norm[PF_MAX_PATH];
    if (normalize_abs_path(raw, norm, sizeof(norm)) != 0) {
        fprintf(stderr, "pf-trace: invalid or too-long --skip-prefix path: %s\n", raw);
        return -1;
    }
    size_t norm_len = strlen(norm);
    for (size_t k = 0; k < *count; k++) {
        if (lens[k] == norm_len && strcmp(prefixes[k], norm) == 0) {
            return 0;
        }
    }
    if (*count >= PF_MAX_SKIP_PREFIXES) {
        fprintf(stderr, "pf-trace: too many --skip-prefix options (max %d)\n",
                PF_MAX_SKIP_PREFIXES);
        return -1;
    }
    size_t idx = *count;
    memcpy(g_skip_prefix_bufs[idx], norm, norm_len + 1);
    prefixes[idx] = g_skip_prefix_bufs[idx];
    lens[idx] = norm_len;
    *count = idx + 1;
    return 0;
}

int main(int argc, char **argv) {
    const char *out_path = NULL;
    const char *stdio_out_path = NULL;
    const char *workspace_root_arg = NULL;
    const char *trace_dir = NULL;
    const char *attempt_id = NULL;
    const char *cmd_label = NULL;
    int out_fd_arg = -1;
    int64_t timeout_ms = 0;
    int64_t kill_grace_ms = PF_DEFAULT_KILL_GRACE_MS;
    size_t stdio_soft_total_bytes = PF_STDIO_SOFT_TOTAL_BYTES;
    size_t stdio_unit_floor_bytes = PF_STDIO_UNIT_FLOOR_BYTES;
    size_t stdio_hard_total_bytes = PF_STDIO_HARD_TOTAL_BYTES;
    bool stdio_soft_total_set = false;
    bool stdio_unit_floor_set = false;
    bool stdio_hard_total_set = false;
    const char *skip_prefixes[PF_MAX_SKIP_PREFIXES];
    size_t skip_prefix_lens[PF_MAX_SKIP_PREFIXES];
    size_t skip_prefix_count = 0;
    memset(skip_prefixes, 0, sizeof(skip_prefixes));
    memset(skip_prefix_lens, 0, sizeof(skip_prefix_lens));
    char workspace_root_norm[PF_MAX_PATH];
    const char *workspace_root = NULL;
    size_t workspace_root_len = 0;

    int cmd_idx = -1;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--") == 0) {
            cmd_idx = i + 1;
            break;
        }
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_help();
            return 0;
        }
        if (strcmp(arg, "-V") == 0 || strcmp(arg, "--version") == 0) {
            puts("pf-trace " PF_TRACE_VERSION);
            return 0;
        }
        if (strcmp(arg, "--out") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "pf-trace: --out requires a path\n");
                return 2;
            }
            out_path = argv[i];
        } else if (strcmp(arg, "--out-fd") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "pf-trace: --out-fd requires an integer fd\n");
                return 2;
            }
            int64_t v = 0;
            if (!parse_nonneg_i64(argv[i], &v) || v > INT_MAX) {
                fprintf(stderr, "pf-trace: invalid --out-fd value: %s\n", argv[i]);
                return 2;
            }
            out_fd_arg = (int)v;
        } else if (strcmp(arg, "--trace-dir") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "pf-trace: --trace-dir requires a directory\n");
                return 2;
            }
            trace_dir = argv[i];
        } else if (strcmp(arg, "--attempt-id") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "pf-trace: --attempt-id requires an identifier\n");
                return 2;
            }
            attempt_id = argv[i];
        } else if (strcmp(arg, "--timeout-ms") == 0) {
            if (++i >= argc || !parse_nonneg_i64(argv[i], &timeout_ms)) {
                fprintf(stderr, "pf-trace: invalid --timeout-ms value\n");
                return 2;
            }
        } else if (strcmp(arg, "--timeout-sec") == 0) {
            if (++i >= argc || !parse_nonneg_sec_to_ms(argv[i], &timeout_ms)) {
                fprintf(stderr, "pf-trace: invalid --timeout-sec value\n");
                return 2;
            }
        } else if (strcmp(arg, "--kill-grace-ms") == 0) {
            if (++i >= argc || !parse_nonneg_i64(argv[i], &kill_grace_ms) ||
                kill_grace_ms > PF_MAX_KILL_GRACE_MS) {
                fprintf(stderr, "pf-trace: invalid --kill-grace-ms value (0..%d)\n",
                        PF_MAX_KILL_GRACE_MS);
                return 2;
            }
        } else if (strcmp(arg, "--cmd-label") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "pf-trace: --cmd-label requires a string\n");
                return 2;
            }
            cmd_label = argv[i];
        } else if (strcmp(arg, "--skip-prefix") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "pf-trace: --skip-prefix requires an absolute directory path\n");
                return 2;
            }
            if (add_skip_prefix(argv[i], skip_prefixes, skip_prefix_lens, &skip_prefix_count) != 0) {
                return 2;
            }
        } else if (strcmp(arg, "--workspace-root") == 0) {
            if (++i >= argc || argv[i][0] != '/') {
                fprintf(stderr, "pf-trace: --workspace-root requires an absolute directory path\n");
                return 2;
            }
            workspace_root_arg = argv[i];
            if (normalize_abs_path(workspace_root_arg, workspace_root_norm, sizeof(workspace_root_norm)) != 0) {
                fprintf(stderr, "pf-trace: invalid or too-long --workspace-root path: %s\n", workspace_root_arg);
                return 2;
            }
            workspace_root = workspace_root_norm;
            workspace_root_len = strlen(workspace_root_norm);
        } else if (strcmp(arg, "--stdio-out") == 0) {
            if (++i >= argc || argv[i][0] == '\0') {
                fprintf(stderr, "pf-trace: --stdio-out requires a non-empty path\n");
                return 2;
            }
            stdio_out_path = argv[i];
        } else if (strcmp(arg, "--stdio-soft-total-bytes") == 0) {
            if (++i >= argc || !parse_pos_size(argv[i], &stdio_soft_total_bytes)) {
                fprintf(stderr, "pf-trace: --stdio-soft-total-bytes requires a positive integer\n");
                return 2;
            }
            stdio_soft_total_set = true;
        } else if (strcmp(arg, "--stdio-unit-floor-bytes") == 0) {
            if (++i >= argc || !parse_pos_size(argv[i], &stdio_unit_floor_bytes) ||
                stdio_unit_floor_bytes > PF_STDIO_MAX_UNIT_BYTES) {
                fprintf(stderr, "pf-trace: --stdio-unit-floor-bytes requires a positive integer (1..%u)\n",
                        PF_STDIO_MAX_UNIT_BYTES);
                return 2;
            }
            stdio_unit_floor_set = true;
        } else if (strcmp(arg, "--stdio-hard-total-bytes") == 0) {
            if (++i >= argc || !parse_pos_size(argv[i], &stdio_hard_total_bytes)) {
                fprintf(stderr, "pf-trace: --stdio-hard-total-bytes requires a positive integer\n");
                return 2;
            }
            stdio_hard_total_set = true;
        } else if (arg[0] == '-') {
            fprintf(stderr, "pf-trace: unknown option: %s\n", arg);
            return 2;
        } else {
            cmd_idx = i;
            break;
        }
    }

    if (cmd_idx < 0 || cmd_idx >= argc) {
        fprintf(stderr, "pf-trace: missing target command (use: pf-trace [options] -- <cmd> [args...])\n");
        return 2;
    }

    if (!stdio_soft_total_set && stdio_hard_total_set &&
        stdio_soft_total_bytes > stdio_hard_total_bytes) {
        stdio_soft_total_bytes = stdio_hard_total_bytes;
    }
    if (!stdio_unit_floor_set && stdio_hard_total_set &&
        stdio_unit_floor_bytes > stdio_hard_total_bytes) {
        stdio_unit_floor_bytes = stdio_hard_total_bytes;
    }
    if (stdio_soft_total_bytes > stdio_hard_total_bytes) {
        fprintf(stderr,
                "pf-trace: --stdio-soft-total-bytes (%zu) cannot exceed --stdio-hard-total-bytes (%zu)\n",
                stdio_soft_total_bytes, stdio_hard_total_bytes);
        return 2;
    }
    if (stdio_unit_floor_bytes > stdio_hard_total_bytes) {
        fprintf(stderr,
                "pf-trace: --stdio-unit-floor-bytes (%zu) cannot exceed --stdio-hard-total-bytes (%zu)\n",
                stdio_unit_floor_bytes, stdio_hard_total_bytes);
        return 2;
    }

    /* Fall back to environment variables for attempt_id / output path / trace dir. */
    if (!attempt_id) {
        const char *env_att = getenv("PF_ATTEMPT_ID");
        if (env_att && env_att[0] != '\0') {
            attempt_id = env_att;
        }
    }
    if (attempt_id && !is_valid_identifier(attempt_id)) {
        fprintf(stderr, "pf-trace: invalid attempt_id: %s\n", attempt_id);
        return 2;
    }
    if (!out_path && out_fd_arg < 0) {
        const char *env_out = getenv("PF_TRACE_OUT");
        if (env_out && env_out[0] != '\0') {
            out_path = env_out;
        }
    }
    if (!trace_dir) {
        const char *env_dir = getenv("PF_TRACE_DIR");
        if (env_dir && env_dir[0] != '\0') {
            trace_dir = env_dir;
        }
    }

    char derived_path[PF_MAX_PATH];
    if (!out_path && out_fd_arg < 0) {
        if (!trace_dir) {
            fprintf(stderr, "pf-trace: specify --out, --out-fd, --trace-dir, PF_TRACE_OUT, or PF_TRACE_DIR\n");
            return 2;
        }
        if (ensure_dir_exists(trace_dir) != 0) {
            fprintf(stderr, "pf-trace: cannot access trace directory %s: %s\n",
                    trace_dir, strerror(errno));
            return 2;
        }
        int n;
        if (attempt_id) {
            n = snprintf(derived_path, sizeof(derived_path), "%s/%s.jsonl", trace_dir, attempt_id);
        } else {
            n = snprintf(derived_path, sizeof(derived_path), "%s/trace-%d.jsonl", trace_dir, (int)getpid());
        }
        if (n <= 0 || (size_t)n >= sizeof(derived_path)) {
            fprintf(stderr, "pf-trace: derived trace path too long\n");
            return 2;
        }
        out_path = derived_path;
    }

    /* Open dedicated output fd with O_CLOEXEC above stdio fds so traced child never sees it. */
    int out_fd = -1;
    if (out_fd_arg >= 0) {
        out_fd = fcntl(out_fd_arg, F_DUPFD_CLOEXEC, 3);
        if (out_fd < 0) {
            fprintf(stderr, "pf-trace: invalid --out-fd %d: %s\n", out_fd_arg, strerror(errno));
            return 2;
        }
    } else {
        int raw_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (raw_fd < 0) {
            fprintf(stderr, "pf-trace: cannot open %s: %s\n", out_path, strerror(errno));
            return 2;
        }
        if (raw_fd <= 2) {
            out_fd = fcntl(raw_fd, F_DUPFD_CLOEXEC, 3);
            close(raw_fd);
            if (out_fd < 0) {
                fprintf(stderr, "pf-trace: dup trace fd failed: %s\n", strerror(errno));
                return 2;
            }
        } else {
            out_fd = raw_fd;
        }
    }

    int stdio_fd = -1;
    if (stdio_out_path) {
        int raw_sfd = open(stdio_out_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (raw_sfd < 0) {
            fprintf(stderr, "pf-trace: cannot open --stdio-out %s: %s\n", stdio_out_path, strerror(errno));
            close(out_fd);
            return 2;
        }
        if (raw_sfd <= 2) {
            stdio_fd = fcntl(raw_sfd, F_DUPFD_CLOEXEC, 3);
            close(raw_sfd);
            if (stdio_fd < 0) {
                fprintf(stderr, "pf-trace: dup stdio-out fd failed: %s\n", strerror(errno));
                close(out_fd);
                return 2;
            }
        } else {
            stdio_fd = raw_sfd;
        }
        if (write_all(stdio_fd, PF_STDIO_MAGIC, PF_STDIO_MAGIC_LEN) != 0) {
            fprintf(stderr, "pf-trace: failed writing stdio header to %s: %s\n",
                    stdio_out_path, strerror(errno));
            close(stdio_fd);
            close(out_fd);
            return 2;
        }
    }

    char *joined_cmd = NULL;
    const char *effective_cmd = cmd_label;
    if (!effective_cmd || effective_cmd[0] == '\0') {
        joined_cmd = join_argv(argc - cmd_idx, argv + cmd_idx);
        effective_cmd = joined_cmd ? joined_cmd : argv[cmd_idx];
    }

    char cwd_buf[PF_MAX_PATH];
    const char *start_cwd = getcwd(cwd_buf, sizeof(cwd_buf)) ? cwd_buf : NULL;

    /* Become child subreaper so orphaned grandchildren reparent to pf-trace (not container PID 1)
     * and get completely reaped with zero zombies left behind. */
    (void)prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);

    /* Block SIGTERM, SIGINT, SIGCHLD before fork so signalfd captures all signals race-free. */
    sigset_t sigmask, oldmask;
    sigemptyset(&sigmask);
    sigaddset(&sigmask, SIGTERM);
    sigaddset(&sigmask, SIGINT);
    sigaddset(&sigmask, SIGCHLD);
    if (sigprocmask(SIG_BLOCK, &sigmask, &oldmask) != 0) {
        if (stdio_fd >= 0) close(stdio_fd);
        close(out_fd);
        free(joined_cmd);
        return 125;
    }

    int sfd = signalfd(-1, &sigmask, SFD_NONBLOCK | SFD_CLOEXEC);
    if (sfd < 0) {
        sigprocmask(SIG_SETMASK, &oldmask, NULL);
        if (stdio_fd >= 0) close(stdio_fd);
        close(out_fd);
        free(joined_cmd);
        return 125;
    }

    int ready_pipe[2] = { -1, -1 };
    int go_pipe[2] = { -1, -1 };
    if (pipe2(ready_pipe, O_CLOEXEC) != 0 || pipe2(go_pipe, O_CLOEXEC) != 0) {
        if (ready_pipe[0] >= 0) { close(ready_pipe[0]); close(ready_pipe[1]); }
        if (go_pipe[0] >= 0) { close(go_pipe[0]); close(go_pipe[1]); }
        close(sfd);
        sigprocmask(SIG_SETMASK, &oldmask, NULL);
        if (stdio_fd >= 0) close(stdio_fd);
        close(out_fd);
        free(joined_cmd);
        return 125;
    }

    int64_t start_mono_ms = monotonic_ms();
    int64_t start_real_ns = realtime_ns();

    pid_t root_pid = fork();
    if (root_pid < 0) {
        close(ready_pipe[0]); close(ready_pipe[1]);
        close(go_pipe[0]); close(go_pipe[1]);
        close(sfd);
        sigprocmask(SIG_SETMASK, &oldmask, NULL);
        if (stdio_fd >= 0) close(stdio_fd);
        close(out_fd);
        free(joined_cmd);
        return 125;
    }

    if (root_pid == 0) {
        /* Child: place in its own process group, synchronize with parent, then execvp target. */
        (void)setpgid(0, 0);
        if (stdio_fd >= 0) {
            close(stdio_fd);
        }
        close(out_fd);
        close(sfd);
        if (out_fd_arg >= 0 && out_fd_arg > 2) {
            close(out_fd_arg);
        }
        close(ready_pipe[0]);
        close(go_pipe[1]);

        /* Propagate trace-active marker and attempt_id to the traced subtree before PTRACE_SEIZE. */
        (void)setenv(PF_TRACE_ACTIVE_ENV, "1", 1);
        if (attempt_id && attempt_id[0] != '\0') {
            (void)setenv(PF_ATTEMPT_ENV, attempt_id, 1);
        }

        /* Notify parent that setpgid(0, 0) is complete and child is ready for PTRACE_SEIZE. */
        char byte = 'R';
        while (write(ready_pipe[1], &byte, 1) < 0 && errno == EINTR) {}
        close(ready_pipe[1]);

        /* Wait until parent finishes PTRACE_SEIZE + PTRACE_INTERRUPT and releases us. */
        while (read(go_pipe[0], &byte, 1) < 0 && errno == EINTR) {}
        close(go_pipe[0]);

        /* Restore clean signal mask and default handlers before execing target command. */
        signal(SIGTERM, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        signal(SIGCHLD, SIG_DFL);
        signal(SIGPIPE, SIG_DFL);
        sigprocmask(SIG_SETMASK, &oldmask, NULL);

        execvp(argv[cmd_idx], argv + cmd_idx);
        _exit(errno == ENOENT ? 127 : 126);
    }

    /* Parent tracer: never write to target stdout/stderr from here onward. */
    close(ready_pipe[1]);
    close(go_pipe[0]);
    (void)setpgid(root_pid, root_pid);

    char sync_byte = 0;
    while (read(ready_pipe[0], &sync_byte, 1) < 0 && errno == EINTR) {}
    close(ready_pipe[0]);

    unsigned long ptrace_opts = PTRACE_O_TRACEFORK |
                                PTRACE_O_TRACEVFORK |
                                PTRACE_O_TRACECLONE |
                                PTRACE_O_TRACEEXEC |
                                PTRACE_O_TRACESYSGOOD |
                                PTRACE_O_EXITKILL;

    long seize_rc = ptrace(PTRACE_SEIZE, root_pid, NULL, (void *)ptrace_opts);
    if (seize_rc != 0 && errno == EINVAL) {
        ptrace_opts &= ~(unsigned long)PTRACE_O_EXITKILL;
        seize_rc = ptrace(PTRACE_SEIZE, root_pid, NULL, (void *)ptrace_opts);
    }
    if (seize_rc != 0) {
        /* Cannot attach ptrace: cleanly terminate child and fail without stdout/stderr noise. */
        (void)kill(-root_pid, SIGKILL);
        close(go_pipe[1]);
        int st = 0;
        while (waitpid(root_pid, &st, __WALL) < 0 && errno == EINTR) {}
        emit_cmd_start(out_fd, start_real_ns, root_pid, getpid(), root_pid, attempt_id, effective_cmd, start_cwd);
        emit_cmd_end(out_fd, realtime_ns(), root_pid, root_pid, attempt_id, true, 125, false, 0,
                     monotonic_ms() - start_mono_ms);
        close(sfd);
        if (stdio_fd >= 0) close(stdio_fd);
        close(out_fd);
        free(joined_cmd);
        return 125;
    }

    (void)ptrace(PTRACE_INTERRUPT, root_pid, NULL, NULL);

    /* Wait for root_pid to enter its initial PTRACE_EVENT_STOP. */
    bool root_ready = false;
    bool root_exited = false;
    bool have_root_status = false;
    int root_status = 0;
    while (!root_ready && !root_exited) {
        int st = 0;
        pid_t w = waitpid(root_pid, &st, __WALL);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            root_exited = true;
            break;
        }
        if (WIFEXITED(st) || WIFSIGNALED(st)) {
            root_exited = true;
            have_root_status = true;
            root_status = st;
            break;
        }
        if (WIFSTOPPED(st)) {
            root_ready = true;
            break;
        }
    }

    emit_cmd_start(out_fd, start_real_ns, root_pid, getpid(), root_pid, attempt_id, effective_cmd, start_cwd);

    tracee_table_t tbl;
    memset(&tbl, 0, sizeof(tbl));

    trace_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.out_fd = out_fd;
    ctx.stdio_fd = stdio_fd;
    ctx.attempt_id = attempt_id;
    ctx.use_syscall_info = true;
    ctx.next_unit_seq = 1;
    ctx.skip_prefix_count = skip_prefix_count;
    for (size_t i = 0; i < skip_prefix_count; i++) {
        ctx.skip_prefixes[i] = skip_prefixes[i];
        ctx.skip_prefix_lens[i] = skip_prefix_lens[i];
    }
    ctx.workspace_root = workspace_root;
    ctx.workspace_root_len = workspace_root_len;
    ctx.stdio_max_unit_bytes = PF_STDIO_MAX_UNIT_BYTES;
    ctx.stdio_soft_total_bytes = stdio_soft_total_bytes;
    ctx.stdio_unit_floor_bytes = stdio_unit_floor_bytes;
    ctx.stdio_hard_total_bytes = stdio_hard_total_bytes;
    ctx.invalidate_tgid_stdio = table_invalidate_tgid_stdio;
    ctx.invalidate_user = &tbl;

    if (!root_exited) {
        table_insert(&tbl, root_pid, getpid(), root_pid, start_real_ns, false);
        /* Release child from sync pipe and start syscall tracing. */
        char go = 'G';
        while (write(go_pipe[1], &go, 1) < 0 && errno == EINTR) {}
        close(go_pipe[1]);
        (void)ptrace(PTRACE_SYSCALL, root_pid, NULL, NULL);
    } else {
        emit_proc_exit_status(out_fd, realtime_ns(), root_pid, getpid(), root_pid, attempt_id,
                              have_root_status, root_status);
        close(go_pipe[1]);
    }

    int64_t timeout_deadline_ms = (timeout_ms > 0) ? (start_mono_ms + timeout_ms) : 0;
    int abort_stage = 0; /* 0 = running, 1 = SIGTERM sent, 2 = SIGKILL sent */
    const char *abort_reason = NULL;
    int abort_signal = 0;
    int64_t kill_deadline_ms = 0;
    int64_t reap_deadline_ms = 0;
    int64_t drain_deadline_ms = 0;

    while (!root_exited || tbl.count > 0) {
        /* 1. Drain signalfd first so SIGTERM/SIGINT/SIGCHLD are consumed before waitpid. */
        struct signalfd_siginfo si;
        for (;;) {
            ssize_t n = read(sfd, &si, sizeof(si));
            if (n != (ssize_t)sizeof(si)) {
                break;
            }
            if ((si.ssi_signo == SIGTERM || si.ssi_signo == SIGINT) && abort_stage == 0) {
                abort_reason = "signal";
                abort_signal = (int)si.ssi_signo;
            }
        }

        /* 2. Drain all pending tracee state changes without blocking. */
        bool saw_event = false;
        for (;;) {
            int st = 0;
            pid_t tid = waitpid(-1, &st, __WALL | WNOHANG);
            if (tid == 0) {
                break;
            }
            if (tid < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (errno == ECHILD) {
                    table_clear(&tbl);
                    if (!root_exited) {
                        root_exited = true;
                    }
                }
                break;
            }
            saw_event = true;

            if (WIFEXITED(st) || WIFSIGNALED(st)) {
                tracee_t *exiting = table_find(&tbl, tid);
                pid_t ex_ppid = exiting ? exiting->ppid : (tid == root_pid ? getpid() : 0);
                pid_t ex_tgid = (exiting && exiting->tgid > 0) ? exiting->tgid : tid;
                emit_proc_exit_status(out_fd, realtime_ns(), tid, ex_ppid, ex_tgid, attempt_id, true, st);
                table_remove(&tbl, tid);
                if (tid == root_pid) {
                    root_exited = true;
                    have_root_status = true;
                    root_status = st;
                    if (abort_stage == 0 && tbl.count > 0) {
                        drain_deadline_ms = monotonic_ms() + PF_POST_EXIT_DRAIN_MS;
                    }
                }
                continue;
            }

            if (!WIFSTOPPED(st)) {
                continue;
            }

            int sig = WSTOPSIG(st);
            unsigned int event = (unsigned int)st >> 16;
            tracee_t *t = table_find(&tbl, tid);

            if (!t) {
                /* Child arrived before parent's PTRACE_EVENT_FORK/VFORK/CLONE. */
                int64_t early_spawn_ns = realtime_ns();
                if (abort_stage > 0) {
                    int deliver = (abort_stage >= 2) ? SIGKILL : SIGTERM;
                    table_insert(&tbl, tid, root_pid, read_proc_tgid(tid), early_spawn_ns, false);
                    (void)ptrace(PTRACE_CONT, tid, NULL, (void *)(uintptr_t)deliver);
                } else {
                    table_insert(&tbl, tid, 0, 0, early_spawn_ns, true);
                }
                continue;
            }

            if (event == PTRACE_EVENT_FORK ||
                event == PTRACE_EVENT_VFORK ||
                event == PTRACE_EVENT_CLONE) {
                unsigned long child_msg = 0;
                int64_t child_spawn_ns = realtime_ns();
                if (ptrace(PTRACE_GETEVENTMSG, tid, NULL, &child_msg) == 0 && child_msg > 0) {
                    pid_t child_tid = (pid_t)child_msg;
                    pid_t child_tgid = child_tid;
                    if (event == PTRACE_EVENT_CLONE) {
                        if (t->clone_flags_known) {
                            child_tgid = t->clone_is_thread
                                             ? (t->tgid > 0 ? t->tgid : tid)
                                             : child_tid;
                        } else {
                            child_tgid = read_proc_tgid(child_tid);
                        }
                    }
                    tracee_t *ct = table_find(&tbl, child_tid);
                    if (!ct) {
                        ct = table_insert(&tbl, child_tid, tid, child_tgid, child_spawn_ns, false);
                        if (ct) {
                            ct->unit_seq = t->unit_seq;
                        }
                    } else {
                        ct->ppid = tid;
                        ct->tgid = child_tgid;
                        if (ct->unit_seq == 0) {
                            ct->unit_seq = t->unit_seq;
                        }
                        if (ct->spawn_ns <= 0 || child_spawn_ns < ct->spawn_ns) {
                            ct->spawn_ns = child_spawn_ns;
                        }
                    }
                    if (ct) {
                        /* CLONE_FILES shares the parent's descriptor table (threads); fork,
                         * vfork and plain clone copy it, sharing open file descriptions. */
                        bool share_files = t->clone_flags_known
                                               ? (t->clone_flags & (uint64_t)CLONE_FILES) != 0
                                               : (event == PTRACE_EVENT_CLONE && child_tgid != child_tid);
                        fd_table_t *parent_fdt = tracee_fdt(t);
                        fdt_unref(ct->fdt);
                        ct->fdt = share_files ? fdt_ref(parent_fdt) : fdt_clone(parent_fdt);
                    }
                    if (ct && ct->early_stop) {
                        ct->early_stop = false;
                        if (abort_stage > 0) {
                            int deliver = (abort_stage >= 2) ? SIGKILL : SIGTERM;
                            (void)ptrace(PTRACE_CONT, child_tid, NULL, (void *)(uintptr_t)deliver);
                        } else {
                            (void)ptrace(PTRACE_SYSCALL, child_tid, NULL, NULL);
                        }
                    }
                }
                t->clone_flags_known = false;
                t->clone_is_thread = false;
                t->clone_flags = 0;
                if (abort_stage > 0) {
                    (void)ptrace(PTRACE_CONT, tid, NULL, NULL);
                } else {
                    (void)ptrace(PTRACE_SYSCALL, tid, NULL, NULL);
                }
                continue;
            }

            if (event == PTRACE_EVENT_EXEC) {
                unsigned long former_msg = 0;
                pid_t former_tid = 0;
                tracee_t *former_t = NULL;
                if (ptrace(PTRACE_GETEVENTMSG, tid, NULL, &former_msg) == 0 && former_msg > 0) {
                    former_tid = (pid_t)former_msg;
                    if (former_tid != tid) {
                        former_t = table_find(&tbl, former_tid);
                        if (former_t && t->spawn_ns <= 0 && former_t->spawn_ns > 0) {
                            t->spawn_ns = former_t->spawn_ns;
                        }
                    }
                }
                t->tgid = tid;
                handle_exec_event(&ctx, t, former_tid, former_t);
                if (former_t && former_tid != tid) {
                    table_remove(&tbl, former_tid);
                }
                if (abort_stage > 0) {
                    (void)ptrace(PTRACE_CONT, tid, NULL, NULL);
                } else {
                    (void)ptrace(PTRACE_SYSCALL, tid, NULL, NULL);
                }
                continue;
            }

            if (event == PTRACE_EVENT_STOP) {
                /* Seized newborn/interrupt stop vs genuine group-stop. */
                if (abort_stage > 0) {
                    int deliver = (abort_stage >= 2) ? SIGKILL : SIGTERM;
                    (void)ptrace(PTRACE_CONT, tid, NULL, (void *)(uintptr_t)deliver);
                } else if (sig == SIGSTOP || sig == SIGTSTP || sig == SIGTTIN || sig == SIGTTOU) {
                    (void)ptrace(PTRACE_LISTEN, tid, NULL, NULL);
                } else {
                    (void)ptrace(PTRACE_SYSCALL, tid, NULL, NULL);
                }
                continue;
            }

            if (sig == (SIGTRAP | 0x80)) {
                if (abort_stage == 0) {
                    handle_syscall_stop(&ctx, t);
                    (void)ptrace(PTRACE_SYSCALL, tid, NULL, NULL);
                } else {
                    (void)ptrace(PTRACE_CONT, tid, NULL, NULL);
                }
                continue;
            }

            /* Normal signal-delivery stop: forward the exact signal to tracee. */
            if (abort_stage > 0) {
                (void)ptrace(PTRACE_CONT, tid, NULL, (void *)(uintptr_t)sig);
            } else {
                (void)ptrace(PTRACE_SYSCALL, tid, NULL, (void *)(uintptr_t)sig);
            }
        }

        if (root_exited && tbl.count == 0) {
            break;
        }

        int64_t now_ms = monotonic_ms();

        /* 3. Check command timeout / external signal abort state machine. */
        if (abort_stage == 0) {
            if (!abort_reason && timeout_deadline_ms > 0 && now_ms >= timeout_deadline_ms) {
                abort_reason = "timeout";
                abort_signal = 0;
            }
            if (abort_reason) {
                abort_stage = 1;
                emit_truncated_event(out_fd, realtime_ns(), root_pid, root_pid, attempt_id,
                                     now_ms - start_mono_ms, abort_signal, abort_reason,
                                     timeout_ms, kill_grace_ms);
                resume_early_stops_for_abort(&tbl, SIGTERM);
                kill_proc_descendants(root_pid, &tbl, SIGTERM);
                kill_deadline_ms = now_ms + kill_grace_ms;
                continue;
            }
        }

        if (abort_stage == 1 && now_ms >= kill_deadline_ms) {
            abort_stage = 2;
            resume_early_stops_for_abort(&tbl, SIGKILL);
            kill_proc_descendants(root_pid, &tbl, SIGKILL);
            reap_deadline_ms = now_ms + 2000;
            continue;
        }

        if (abort_stage == 2) {
            /* Keep sending SIGKILL to any stragglers and reap until empty or safety cap. */
            if (now_ms >= reap_deadline_ms) {
                break;
            }
            if (!saw_event) {
                kill_proc_descendants(root_pid, &tbl, SIGKILL);
            }
        }

        /* Post-root-exit drain for background descendants on normal exit. */
        if (abort_stage == 0 && root_exited && tbl.count > 0 && drain_deadline_ms > 0 &&
            now_ms >= drain_deadline_ms) {
            /* Detach remaining background descendants cleanly without hanging. */
            for (size_t i = 0; i < TRACEE_BUCKETS; i++) {
                for (tracee_t *t = tbl.buckets[i]; t != NULL; t = t->next) {
                    (void)ptrace(PTRACE_INTERRUPT, t->tid, NULL, NULL);
                }
            }
            /* Reap/detach briefly, then exit (PTRACE_O_EXITKILL protects against leaks). */
            int64_t detach_end = monotonic_ms() + 100;
            while (tbl.count > 0 && monotonic_ms() < detach_end) {
                int st = 0;
                pid_t tid = waitpid(-1, &st, __WALL | WNOHANG);
                if (tid <= 0) {
                    struct pollfd pfd = { .fd = sfd, .events = POLLIN };
                    (void)poll(&pfd, 1, 10);
                    continue;
                }
                if (WIFEXITED(st) || WIFSIGNALED(st)) {
                    tracee_t *exiting = table_find(&tbl, tid);
                    pid_t ex_ppid = exiting ? exiting->ppid : (tid == root_pid ? getpid() : 0);
                    pid_t ex_tgid = (exiting && exiting->tgid > 0) ? exiting->tgid : tid;
                    emit_proc_exit_status(out_fd, realtime_ns(), tid, ex_ppid, ex_tgid, attempt_id, true, st);
                    table_remove(&tbl, tid);
                } else if (WIFSTOPPED(st)) {
                    (void)ptrace(PTRACE_DETACH, tid, NULL, NULL);
                    table_remove(&tbl, tid);
                }
            }
            break;
        }

        if (saw_event) {
            continue;
        }

        if (abort_stage == 0 && resume_orphaned_early_stops(&tbl, root_pid)) {
            continue;
        }

        /* 4. Sleep in poll() on signalfd until the next signal or earliest deadline. */
        int poll_ms = -1;
        int64_t next_deadline = 0;
        if (abort_stage == 1) {
            next_deadline = kill_deadline_ms;
        } else if (abort_stage == 2) {
            next_deadline = reap_deadline_ms;
        } else if (root_exited && drain_deadline_ms > 0) {
            next_deadline = drain_deadline_ms;
        } else if (timeout_deadline_ms > 0) {
            next_deadline = timeout_deadline_ms;
        }

        if (next_deadline > 0) {
            int64_t rem = next_deadline - now_ms;
            if (rem <= 0) {
                poll_ms = 0;
            } else if (rem > 5000) {
                poll_ms = 5000;
            } else {
                poll_ms = (int)rem;
            }
            if (abort_stage == 2 && poll_ms > 20) {
                poll_ms = 20;
            }
        }

        struct pollfd pfd = { .fd = sfd, .events = POLLIN };
        (void)poll(&pfd, 1, poll_ms);
    }

    /* Final safety reap on abort to guarantee zero zombies/orphans (wait until ECHILD). */
    if (abort_stage > 0) {
        kill_proc_descendants(root_pid, &tbl, SIGKILL);
        int64_t final_reap_end = monotonic_ms() + 2000;
        for (;;) {
            int st = 0;
            pid_t w = waitpid(-1, &st, __WALL | WNOHANG);
            if (w > 0) {
                if (w == root_pid && !root_exited && (WIFEXITED(st) || WIFSIGNALED(st))) {
                    root_exited = true;
                    root_status = st;
                }
                if (WIFSTOPPED(st)) {
                    (void)ptrace(PTRACE_CONT, w, NULL, (void *)(uintptr_t)SIGKILL);
                } else {
                    table_remove(&tbl, w);
                }
                continue;
            }
            if (w < 0) {
                if (errno == EINTR) {
                    continue;
                }
                /* ECHILD: every single descendant and zombie has been reaped! */
                break;
            }
            /* w == 0: some reparented child is still terminating; nudge and poll briefly. */
            if (monotonic_ms() >= final_reap_end) {
                break;
            }
            kill_proc_descendants(root_pid, &tbl, SIGKILL);
            struct pollfd pfd = { .fd = sfd, .events = POLLIN };
            (void)poll(&pfd, 1, 10);
            struct signalfd_siginfo si;
            while (read(sfd, &si, sizeof(si)) == (ssize_t)sizeof(si)) {}
        }
    } else {
        /* Drain any reparented zombies that finished right as root exited. */
        int st = 0;
        while (waitpid(-1, &st, __WALL | WNOHANG) > 0) {}
    }

    int64_t total_duration_ms = monotonic_ms() - start_mono_ms;
    if (total_duration_ms < 0) {
        total_duration_ms = 0;
    }

    bool has_exit_code = false;
    int exit_code = 0;
    bool has_signal = false;
    int term_sig = 0;
    int tracer_exit = 0;

    if (root_exited) {
        if (WIFEXITED(root_status)) {
            has_exit_code = true;
            exit_code = WEXITSTATUS(root_status);
            tracer_exit = exit_code;
        } else if (WIFSIGNALED(root_status)) {
            has_signal = true;
            term_sig = WTERMSIG(root_status);
            tracer_exit = 128 + term_sig;
        }
    }

    if (abort_stage > 0) {
        if (!has_exit_code && !has_signal) {
            has_signal = true;
            term_sig = (abort_stage >= 2) ? SIGKILL : (abort_signal ? abort_signal : SIGTERM);
        }
        if (abort_reason && strcmp(abort_reason, "timeout") == 0) {
            tracer_exit = 124;
        } else if (abort_signal > 0) {
            tracer_exit = 128 + abort_signal;
        } else {
            tracer_exit = 143;
        }
    } else if (!has_exit_code && !has_signal) {
        has_exit_code = true;
        exit_code = 1;
        tracer_exit = 1;
    }

    emit_cmd_end(out_fd, realtime_ns(), root_pid, root_pid, attempt_id,
                 has_exit_code, exit_code, has_signal, term_sig, total_duration_ms);

    trace_ctx_cleanup(&ctx);
    table_clear(&tbl);
    close(sfd);
    if (stdio_fd >= 0) {
        close(stdio_fd);
    }
    close(out_fd);
    free(joined_cmd);
    return tracer_exit;
}
