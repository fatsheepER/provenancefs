#include "../common/pf_buf.h"
#include "../common/pf_json.h"
#include "../common/pf_rpc.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define PF_RUN_USAGE_HELP \
    "usage: pf run [--check | --at-base | --at PUB] [--cwd DIR] [--timeout SEC] [--json | --toon] [--] <cmd...>\n" \
    "flags: --check, --at-base, --at PUB (N or pub:N), --cwd DIR, --timeout SEC, --json, --toon, --help"

#define PF_PASSTHROUGH_KILL_GRACE_MS 1000

static volatile sig_atomic_t g_pt_sig = 0;
static volatile pid_t g_pt_child = -1;
static int g_pt_pipe_wr = -1;

static void pt_term_handler(int sig) {
    int saved_errno = errno;
    if (g_pt_sig == 0) {
        g_pt_sig = sig;
    }
    pid_t child = g_pt_child;
    if (child > 1) {
        (void)kill(-child, sig);
    }
    if (g_pt_pipe_wr >= 0) {
        char b = (char)(sig & 0xFF);
        ssize_t unused = write(g_pt_pipe_wr, &b, 1);
        (void)unused;
    }
    errno = saved_errno;
}

static void pt_chld_handler(int sig) {
    int saved_errno = errno;
    (void)sig;
    if (g_pt_pipe_wr >= 0) {
        char b = 'C';
        ssize_t unused = write(g_pt_pipe_wr, &b, 1);
        (void)unused;
    }
    errno = saved_errno;
}

static int64_t now_monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000);
}

static bool has_json_flag_before_dd(int argc, char *const *argv) {
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) {
            break;
        }
        if (strcmp(argv[i], "--json") == 0) {
            return true;
        }
    }
    return false;
}

typedef struct {
    bool global_json;
    bool global_toon;
    const char *global_cwd;
    int subcmd_idx;
    bool is_run;
} pf_global_parse_t;

static void parse_global_prefix(int argc, char *const *argv, pf_global_parse_t *out) {
    memset(out, 0, sizeof(*out));
    out->subcmd_idx = -1;

    int i = 0;
    while (i < argc && argv[i][0] == '-') {
        const char *tok = argv[i];
        if (strcmp(tok, "--") == 0) {
            i += 1;
            break;
        }
        if (strcmp(tok, "-h") == 0 || strcmp(tok, "--help") == 0 ||
            strcmp(tok, "-v") == 0 || strcmp(tok, "-V") == 0 ||
            strcmp(tok, "--version") == 0) {
            return;
        }
        if (strcmp(tok, "--json") == 0) {
            out->global_json = true;
            i += 1;
        } else if (strcmp(tok, "--toon") == 0) {
            out->global_toon = true;
            i += 1;
        } else if (strcmp(tok, "--cwd") == 0) {
            if (i + 1 >= argc) {
                return;
            }
            out->global_cwd = argv[i + 1];
            i += 2;
        } else if (strncmp(tok, "--cwd=", 6) == 0) {
            out->global_cwd = tok + 6;
            i += 1;
        } else {
            /* Unknown global flag: defer to host CLI for canonical usage error. */
            return;
        }
    }

    if (i < argc) {
        out->subcmd_idx = i;
        out->is_run = (strcmp(argv[i], "run") == 0);
    }
}

static void scan_run_flags_for_rpc(int run_argc, char *const *run_argv,
                                   bool *has_help, bool *has_at_base, bool *has_check) {
    *has_help = false;
    *has_at_base = false;
    *has_check = false;
    int j = 0;
    while (j < run_argc) {
        const char *tok = run_argv[j];
        if (strcmp(tok, "--") == 0) {
            break;
        }
        if (tok[0] != '-') {
            break;
        }
        if (strcmp(tok, "-h") == 0 || strcmp(tok, "--help") == 0) {
            *has_help = true;
            return;
        }
        if (strcmp(tok, "--check") == 0) {
            *has_check = true;
            j += 1;
        } else if (strcmp(tok, "--at-base") == 0 || strncmp(tok, "--at=", 5) == 0) {
            *has_at_base = true;
            j += 1;
        } else if (strcmp(tok, "--at") == 0) {
            *has_at_base = true;
            j += (j + 1 < run_argc) ? 2 : 1;
        } else if (strcmp(tok, "--cwd") == 0 || strcmp(tok, "--timeout") == 0) {
            j += (j + 1 < run_argc) ? 2 : 1;
        } else {
            j += 1;
        }
    }
}

static void emit_axi_usage_error(const char *msg, bool json_mode) {
    pf_buf_t out;
    pf_buf_init(&out);
    if (json_mode) {
        pf_buf_append_cstr(&out, "{\"error\":");
        pf_json_append_cstr(&out, msg);
        pf_buf_append_cstr(&out, ",\"kind\":\"usage\",\"help\":");
        pf_json_append_cstr(&out, PF_RUN_USAGE_HELP);
        pf_buf_append_cstr(&out, "}\n");
    } else {
        pf_buf_appendf(&out, "error: %s\n%s\n", msg, PF_RUN_USAGE_HELP);
    }
    if (out.data != NULL && out.len > 0) {
        (void)pf_write_all(STDOUT_FILENO, out.data, out.len);
    }
    pf_buf_free(&out);
}

static void emit_axi_error(const char *msg, const char *hint, bool json_mode) {
    pf_buf_t out;
    pf_buf_init(&out);
    if (json_mode) {
        pf_buf_append_cstr(&out, "{\"error\":");
        pf_json_append_cstr(&out, msg);
        if (hint != NULL && hint[0] != '\0') {
            pf_buf_append_cstr(&out, ",\"hint\":");
            pf_json_append_cstr(&out, hint);
        }
        pf_buf_append_cstr(&out, "}\n");
    } else {
        pf_buf_appendf(&out, "error: %s\n", msg);
        if (hint != NULL && hint[0] != '\0') {
            pf_buf_appendf(&out, "hint: %s\n", hint);
        }
    }
    if (out.data != NULL && out.len > 0) {
        (void)pf_write_all(STDOUT_FILENO, out.data, out.len);
    }
    pf_buf_free(&out);
}

static bool parse_positive_timeout_sec(const char *s, double *out_sec) {
    if (s == NULL || s[0] == '\0') {
        return false;
    }
    errno = 0;
    char *endp = NULL;
    double val = strtod(s, &endp);
    if (errno != 0 || endp == s || endp == NULL || *endp != '\0') {
        return false;
    }
    if (!(val > 0.0) || val > 86400.0 * 365.0) {
        return false;
    }
    *out_sec = val;
    return true;
}

/* Match pf_core/cli.py `_relative_cwd`: reject absolute paths and `..` escapes. */
static int normalize_relative_cwd(const char *raw, char *out, size_t out_size) {
    if (raw == NULL || out == NULL || out_size < 2) {
        return -1;
    }
    const char *start = raw;
    while (*start != '\0' && isspace((unsigned char)*start)) {
        start++;
    }
    const char *end = start + strlen(start);
    while (end > start && isspace((unsigned char)end[-1])) {
        end--;
    }
    size_t len = (size_t)(end - start);
    if (len == 0 || (len == 1 && start[0] == '.')) {
        out[0] = '.';
        out[1] = '\0';
        return 0;
    }
    if (start[0] == '/') {
        return -1;
    }

    const char *seg_ptrs[512];
    size_t seg_lens[512];
    size_t depth = 0;

    const char *p = start;
    while (p < end) {
        while (p < end && *p == '/') {
            p++;
        }
        if (p >= end) {
            break;
        }
        const char *seg = p;
        while (p < end && *p != '/') {
            p++;
        }
        size_t slen = (size_t)(p - seg);
        if (slen == 1 && seg[0] == '.') {
            continue;
        }
        if (slen == 2 && seg[0] == '.' && seg[1] == '.') {
            if (depth == 0) {
                return -1;
            }
            depth--;
            continue;
        }
        if (depth >= 512) {
            return -1;
        }
        seg_ptrs[depth] = seg;
        seg_lens[depth] = slen;
        depth++;
    }

    if (depth == 0) {
        out[0] = '.';
        out[1] = '\0';
        return 0;
    }

    size_t pos = 0;
    for (size_t k = 0; k < depth; k++) {
        size_t needed = (k > 0 ? 1u : 0u) + seg_lens[k] + 1u;
        if (pos + needed > out_size) {
            return -2;
        }
        if (k > 0) {
            out[pos++] = '/';
        }
        memcpy(out + pos, seg_ptrs[k], seg_lens[k]);
        pos += seg_lens[k];
    }
    out[pos] = '\0';
    return 0;
}

static int apply_run_cwd(const char *cwd_opt, const char *cur_cwd) {
    char norm_rel[PATH_MAX];
    int nrc = normalize_relative_cwd(cwd_opt, norm_rel, sizeof(norm_rel));
    if (nrc != 0) {
        pf_buf_t msg;
        pf_buf_init(&msg);
        pf_buf_appendf(&msg, "cwd must stay within workspace root: '%s'", cwd_opt);
        emit_axi_error(msg.data != NULL ? msg.data : "cwd must stay within workspace root", NULL, false);
        pf_buf_free(&msg);
        return 1;
    }

    const char *ws_root = getenv(PF_WORKSPACE_ROOT_ENV);
    const char *base_dir = (ws_root != NULL && ws_root[0] != '\0') ? ws_root : cur_cwd;
    if (base_dir == NULL || base_dir[0] == '\0') {
        emit_axi_error("cannot resolve workspace root for --cwd", NULL, false);
        return 1;
    }

    pf_buf_t target;
    pf_buf_init(&target);
    if (strcmp(norm_rel, ".") == 0) {
        pf_buf_append_cstr(&target, base_dir);
    } else {
        size_t blen = strlen(base_dir);
        while (blen > 1 && base_dir[blen - 1] == '/') {
            blen--;
        }
        if (blen == 1 && base_dir[0] == '/') {
            pf_buf_append_char(&target, '/');
            pf_buf_append_cstr(&target, norm_rel);
        } else {
            pf_buf_append(&target, base_dir, blen);
            pf_buf_append_char(&target, '/');
            pf_buf_append_cstr(&target, norm_rel);
        }
    }
    if (target.data == NULL) {
        pf_buf_free(&target);
        emit_axi_error("out of memory resolving --cwd", NULL, false);
        return 1;
    }

    if (chdir(target.data) != 0) {
        int saved = errno;
        pf_buf_t msg;
        pf_buf_init(&msg);
        pf_buf_appendf(&msg, "cannot change directory to '%s': %s", target.data, strerror(saved));
        emit_axi_error(msg.data != NULL ? msg.data : "cannot change directory", NULL, false);
        pf_buf_free(&msg);
        pf_buf_free(&target);
        return 1;
    }
    pf_buf_free(&target);
    return 0;
}

static int exec_passthrough_with_timeout(char **cmd_argv, double timeout_sec) {
    int64_t timeout_ms = (int64_t)(timeout_sec * 1000.0 + 0.5);
    if (timeout_ms < 1) {
        timeout_ms = 1;
    }

    int sig_pipe[2] = {-1, -1};
    if (pipe2(sig_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        pf_buf_t msg;
        pf_buf_init(&msg);
        pf_buf_appendf(&msg, "failed to create signal pipe: %s", strerror(errno));
        emit_axi_error(msg.data != NULL ? msg.data : "pipe2 failed", NULL, false);
        pf_buf_free(&msg);
        return 1;
    }

    sigset_t block_mask, old_mask;
    sigemptyset(&block_mask);
    sigaddset(&block_mask, SIGTERM);
    sigaddset(&block_mask, SIGINT);
    sigaddset(&block_mask, SIGCHLD);
    if (sigprocmask(SIG_BLOCK, &block_mask, &old_mask) != 0) {
        close(sig_pipe[0]);
        close(sig_pipe[1]);
        emit_axi_error("failed to configure signal mask", NULL, false);
        return 1;
    }

    g_pt_sig = 0;
    g_pt_child = -1;
    g_pt_pipe_wr = sig_pipe[1];

    struct sigaction sa_term, sa_chld, prev_term, prev_int, prev_chld;
    memset(&sa_term, 0, sizeof(sa_term));
    sa_term.sa_handler = pt_term_handler;
    sigemptyset(&sa_term.sa_mask);
    sa_term.sa_flags = 0;

    memset(&sa_chld, 0, sizeof(sa_chld));
    sa_chld.sa_handler = pt_chld_handler;
    sigemptyset(&sa_chld.sa_mask);
    sa_chld.sa_flags = 0;

    sigaction(SIGTERM, &sa_term, &prev_term);
    sigaction(SIGINT, &sa_term, &prev_int);
    sigaction(SIGCHLD, &sa_chld, &prev_chld);

    pid_t child = fork();
    if (child < 0) {
        int saved = errno;
        sigaction(SIGTERM, &prev_term, NULL);
        sigaction(SIGINT, &prev_int, NULL);
        sigaction(SIGCHLD, &prev_chld, NULL);
        g_pt_pipe_wr = -1;
        sigprocmask(SIG_SETMASK, &old_mask, NULL);
        close(sig_pipe[0]);
        close(sig_pipe[1]);

        pf_buf_t msg;
        pf_buf_init(&msg);
        pf_buf_appendf(&msg, "failed to fork command: %s", strerror(saved));
        emit_axi_error(msg.data != NULL ? msg.data : "fork failed", NULL, false);
        pf_buf_free(&msg);
        return 1;
    }

    if (child == 0) {
        (void)setpgid(0, 0);
        close(sig_pipe[0]);
        close(sig_pipe[1]);

        signal(SIGTERM, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        signal(SIGCHLD, SIG_DFL);
        sigprocmask(SIG_SETMASK, &old_mask, NULL);

        execvp(cmd_argv[0], cmd_argv);
        int saved = errno;
        char errbuf[512];
        int n = snprintf(errbuf, sizeof(errbuf), "pf run: exec '%s' failed: %s\n",
                         cmd_argv[0], strerror(saved));
        if (n > 0) {
            size_t to_write = (size_t)n < sizeof(errbuf) ? (size_t)n : sizeof(errbuf) - 1;
            (void)pf_write_all(STDERR_FILENO, errbuf, to_write);
        }
        _exit(saved == ENOENT ? 127 : 126);
    }

    /* Eliminate setpgid race between parent and child. */
    (void)setpgid(child, child);
    g_pt_child = child;
    sigprocmask(SIG_SETMASK, &old_mask, NULL);

    int64_t deadline_ms = now_monotonic_ms() + timeout_ms;
    int stage = 0; /* 0 = running, 1 = SIGTERM/signal sent, 2 = SIGKILL sent */
    bool timed_out = false;
    int64_t kill_deadline_ms = 0;
    int status = 0;
    bool exited = false;

    for (;;) {
        pid_t w = waitpid(child, &status, WNOHANG);
        if (w == child) {
            exited = true;
            break;
        }
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }

        int64_t now_ms = now_monotonic_ms();
        int ext_sig = (int)g_pt_sig;

        if (stage == 0 && ext_sig != 0) {
            stage = 1;
            (void)kill(-child, ext_sig);
            kill_deadline_ms = now_ms + PF_PASSTHROUGH_KILL_GRACE_MS;
        } else if (stage == 0 && now_ms >= deadline_ms) {
            timed_out = true;
            stage = 1;
            (void)kill(-child, SIGTERM);
            kill_deadline_ms = now_ms + PF_PASSTHROUGH_KILL_GRACE_MS;
        } else if (stage == 1 && now_ms >= kill_deadline_ms) {
            stage = 2;
            (void)kill(-child, SIGKILL);
        }

        int poll_ms = 50;
        if (stage == 0) {
            int64_t rem = deadline_ms - now_ms;
            if (rem <= 0) {
                poll_ms = 0;
            } else if (rem < 500) {
                poll_ms = (int)rem;
            } else {
                poll_ms = 500;
            }
        } else if (stage == 1) {
            int64_t rem = kill_deadline_ms - now_ms;
            if (rem <= 0) {
                poll_ms = 0;
            } else if (rem < 100) {
                poll_ms = (int)rem;
            } else {
                poll_ms = 100;
            }
        }

        struct pollfd pfd = { .fd = sig_pipe[0], .events = POLLIN, .revents = 0 };
        (void)poll(&pfd, 1, poll_ms);
        if (pfd.revents & POLLIN) {
            char drain[64];
            while (read(sig_pipe[0], drain, sizeof(drain)) > 0) {}
        }
    }

    if (timed_out || g_pt_sig != 0) {
        /* Ensure any grandchildren left in child's process group are terminated cleanly. */
        (void)kill(-child, SIGKILL);
    }

    g_pt_child = -1;
    g_pt_pipe_wr = -1;
    sigaction(SIGTERM, &prev_term, NULL);
    sigaction(SIGINT, &prev_int, NULL);
    sigaction(SIGCHLD, &prev_chld, NULL);
    close(sig_pipe[0]);
    close(sig_pipe[1]);

    if (timed_out) {
        return 124;
    }
    if (g_pt_sig != 0) {
        return 128 + (int)g_pt_sig;
    }
    if (exited) {
        if (WIFEXITED(status)) {
            return WEXITSTATUS(status);
        }
        if (WIFSIGNALED(status)) {
            return 128 + WTERMSIG(status);
        }
    }
    return 1;
}

static int run_local_passthrough(int run_argc, char **run_argv,
                                 const pf_global_parse_t *gp,
                                 const char *cur_cwd) {
    bool json_mode = gp->global_json;
    bool toon_mode = gp->global_toon;
    const char *cwd_opt = gp->global_cwd;
    bool has_timeout = false;
    double timeout_sec = 0.0;
    bool is_check = false;

    int j = 0;
    while (j < run_argc) {
        const char *tok = run_argv[j];
        if (strcmp(tok, "--") == 0) {
            j += 1;
            break;
        }
        if (tok[0] != '-') {
            break;
        }
        if (strcmp(tok, "--json") == 0) {
            json_mode = true;
            j += 1;
        } else if (strcmp(tok, "--toon") == 0) {
            toon_mode = true;
            j += 1;
        } else if (strcmp(tok, "--check") == 0) {
            is_check = true;
            j += 1;
        } else if (strcmp(tok, "--cwd") == 0) {
            if (j + 1 >= run_argc) {
                emit_axi_usage_error("--cwd requires a value", json_mode);
                return 2;
            }
            cwd_opt = run_argv[j + 1];
            j += 2;
        } else if (strncmp(tok, "--cwd=", 6) == 0) {
            cwd_opt = tok + 6;
            j += 1;
        } else if (strcmp(tok, "--timeout") == 0) {
            if (j + 1 >= run_argc) {
                emit_axi_usage_error("--timeout requires a value", json_mode);
                return 2;
            }
            if (!parse_positive_timeout_sec(run_argv[j + 1], &timeout_sec)) {
                bool eff_json = json_mode || has_json_flag_before_dd(run_argc - (j + 2), run_argv + j + 2);
                pf_buf_t msg;
                pf_buf_init(&msg);
                pf_buf_appendf(&msg, "invalid --timeout value: '%s' (must be > 0)", run_argv[j + 1]);
                emit_axi_usage_error(msg.data != NULL ? msg.data : "invalid --timeout value", eff_json);
                pf_buf_free(&msg);
                return 2;
            }
            has_timeout = true;
            j += 2;
        } else if (strncmp(tok, "--timeout=", 10) == 0) {
            const char *raw_t = tok + 10;
            if (!parse_positive_timeout_sec(raw_t, &timeout_sec)) {
                bool eff_json = json_mode || has_json_flag_before_dd(run_argc - (j + 1), run_argv + j + 1);
                pf_buf_t msg;
                pf_buf_init(&msg);
                pf_buf_appendf(&msg, "invalid --timeout value: '%s' (must be > 0)", raw_t);
                emit_axi_usage_error(msg.data != NULL ? msg.data : "invalid --timeout value", eff_json);
                pf_buf_free(&msg);
                return 2;
            }
            has_timeout = true;
            j += 1;
        } else {
            bool eff_json = json_mode || has_json_flag_before_dd(run_argc - (j + 1), run_argv + j + 1);
            pf_buf_t msg;
            pf_buf_init(&msg);
            pf_buf_appendf(&msg, "unknown flag '%s' for `run`", tok);
            emit_axi_usage_error(msg.data != NULL ? msg.data : "unknown flag for `run`", eff_json);
            pf_buf_free(&msg);
            return 2;
        }
    }

    if (j >= run_argc) {
        emit_axi_usage_error("missing command to execute", json_mode);
        return 2;
    }

    if (json_mode && toon_mode) {
        emit_axi_usage_error("cannot combine --json and --toon", true);
        return 2;
    }

    if (json_mode) {
        emit_axi_error("`pf run --json` is not supported inside an already-traced shell",
                       "run the command directly without `pf run`",
                       true);
        return 2;
    }

    if (toon_mode) {
        emit_axi_error("`pf run --toon` is not supported inside an already-traced shell",
                       "run the command directly without `pf run`",
                       false);
        return 2;
    }

    if (cwd_opt != NULL) {
        int cwd_rc = apply_run_cwd(cwd_opt, cur_cwd);
        if (cwd_rc != 0) {
            return cwd_rc;
        }
    }

    if (!is_check) {
        const char diag[] = "pf run: already inside traced shell; executing directly under active trace\n";
        (void)pf_write_all(STDERR_FILENO, diag, sizeof(diag) - 1);
    }

    char **cmd_argv = run_argv + j;
    if (!has_timeout) {
        execvp(cmd_argv[0], cmd_argv);
        int saved = errno;
        pf_buf_t err;
        pf_buf_init(&err);
        pf_buf_appendf(&err, "pf run: exec '%s' failed: %s\n", cmd_argv[0], strerror(saved));
        if (err.data != NULL && err.len > 0) {
            (void)pf_write_all(STDERR_FILENO, err.data, err.len);
        }
        pf_buf_free(&err);
        return (saved == ENOENT) ? 127 : 126;
    }

    return exec_passthrough_with_timeout(cmd_argv, timeout_sec);
}

/* Returns: 0 on success (buf->len may be 0), 1 if stdin exceeded limit, -1 on OOM. */
static int read_bounded_stdin(pf_buf_t *out, size_t max_bytes) {
    if (isatty(STDIN_FILENO)) {
        return 0;
    }
    uint8_t chunk[16384];
    for (;;) {
        size_t remaining_plus_one = (max_bytes + 1) - out->len;
        size_t to_read = remaining_plus_one < sizeof(chunk) ? remaining_plus_one : sizeof(chunk);
        ssize_t r = read(STDIN_FILENO, chunk, to_read);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            /* Non-readable stdin (e.g. EBADF) treated as no stdin. */
            pf_buf_clear(out);
            return 0;
        }
        if (r == 0) {
            break;
        }
        if (out->len + (size_t)r > max_bytes) {
            return 1;
        }
        if (pf_buf_append(out, chunk, (size_t)r) != 0) {
            return -1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 &&
        (strcmp(argv[1], "-v") == 0 || strcmp(argv[1], "-V") == 0 || strcmp(argv[1], "--version") == 0)) {
        const char ver[] = PF_TOOLCHAIN_VERSION "\n";
        (void)pf_write_all(STDOUT_FILENO, ver, sizeof(ver) - 1);
        return 0;
    }

    char cwd_buf[PATH_MAX];
    const char *cwd = getcwd(cwd_buf, sizeof(cwd_buf));
    if (cwd == NULL) {
        cwd = "";
    }

    pf_global_parse_t gp;
    parse_global_prefix(argc - 1, argv + 1, &gp);

    bool json_mode = has_json_flag_before_dd(argc - 1, argv + 1);

    bool run_has_help = false;
    bool run_has_at_base = false;
    bool run_has_check = false;
    if (gp.is_run) {
        int run_argc = (argc - 1) - (gp.subcmd_idx + 1);
        char **run_argv = argv + 1 + gp.subcmd_idx + 1;
        scan_run_flags_for_rpc(run_argc, run_argv, &run_has_help, &run_has_at_base, &run_has_check);

        if (run_has_at_base && run_has_check && !run_has_help) {
            emit_axi_usage_error("cannot combine --check with --at-base or --at", json_mode);
            return 2;
        }

        const char *trace_active = getenv(PF_TRACE_ACTIVE_ENV);
        if (trace_active != NULL && strcmp(trace_active, "1") == 0 &&
            !run_has_help && !run_has_at_base) {
            return run_local_passthrough(run_argc, run_argv, &gp, cwd);
        }
    }

    const char *sock_path = getenv(PF_RPC_SOCK_ENV);
    if (sock_path == NULL || sock_path[0] == '\0') {
        sock_path = PF_RPC_DEFAULT_SOCK;
    }

    pf_buf_t stdin_buf;
    pf_buf_init(&stdin_buf);
    if (gp.is_run && run_has_at_base && !run_has_help) {
        int rrc = read_bounded_stdin(&stdin_buf, PF_MAX_AT_BASE_STDIN_BYTES);
        if (rrc == 1) {
            pf_buf_free(&stdin_buf);
            const char *msg = "stdin exceeds 512 KiB limit";
            const char *hint = "write large inputs to /tmp and read them from the command";
            if (json_mode) {
                pf_buf_t err;
                pf_buf_init(&err);
                pf_buf_append_cstr(&err, "{\"error\":");
                pf_json_append_cstr(&err, msg);
                pf_buf_append_cstr(&err, ",\"hint\":");
                pf_json_append_cstr(&err, hint);
                pf_buf_append_cstr(&err, "}\n");
                if (err.data != NULL) {
                    (void)pf_write_all(STDOUT_FILENO, err.data, err.len);
                }
                pf_buf_free(&err);
            } else {
                char err[256];
                int n = snprintf(err, sizeof(err), "pf: error: %s\nhint: %s\n", msg, hint);
                if (n > 0) {
                    (void)pf_write_all(STDERR_FILENO, err, (size_t)n);
                }
            }
            return 2;
        }
        if (rrc < 0) {
            pf_buf_free(&stdin_buf);
            const char oom[] = "pf: error: out of memory reading stdin\n";
            (void)pf_write_all(STDERR_FILENO, oom, sizeof(oom) - 1);
            return 2;
        }
    }

    char request_id[33] = {0};
    if (gp.subcmd_idx >= 0 && gp.subcmd_idx < argc - 1 &&
        strcmp(argv[gp.subcmd_idx + 1], "checkpoint") == 0) {
        unsigned char bytes[16];
        if (getrandom(bytes, sizeof(bytes), 0) == (ssize_t)sizeof(bytes)) {
            for (size_t i = 0; i < sizeof(bytes); ++i)
                snprintf(request_id + i * 2, 3, "%02x", bytes[i]);
        }
    }
    pf_rpc_opts_t opts = {
        .request_id = request_id[0] ? request_id : NULL,
        .prog_name = "pf",
        .sock_path = sock_path,
        .argv = argv + 1,
        .argc = argc - 1,
        .cwd = cwd,
        .attempt_id = getenv(PF_ATTEMPT_ENV),
        .session_id = getenv(PF_SESSION_ENV),
        .worker_id = getenv(PF_WORKER_ENV),
        .stdin_data = stdin_buf.len > 0 ? (const uint8_t *)stdin_buf.data : NULL,
        .stdin_len = stdin_buf.len,
        .json_mode = json_mode,
        .axi_stdout_errors = false,
    };

    int rc = pf_rpc_execute(&opts);
    pf_buf_free(&stdin_buf);
    return rc;
}
