#include "../common/pf_buf.h"
#include "../common/pf_json.h"
#include "../common/pf_rpc.h"

#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

static bool needs_at_base_stdin(int argc, char *const *argv) {
    int i = 0;
    while (i < argc) {
        const char *tok = argv[i];
        if (strcmp(tok, "--") == 0) {
            return false;
        }
        if (tok[0] != '-') {
            break;
        }
        const char *eq = strchr(tok, '=');
        size_t flen = eq ? (size_t)(eq - tok) : strlen(tok);
        if ((flen == 2 && (strncmp(tok, "-h", 2) == 0 || strncmp(tok, "-v", 2) == 0 || strncmp(tok, "-V", 2) == 0)) ||
            (flen == 6 && strncmp(tok, "--help", 6) == 0) ||
            (flen == 9 && strncmp(tok, "--version", 9) == 0)) {
            return false;
        }
        if (eq == NULL &&
            ((flen == 6 && strncmp(tok, "--page", 6) == 0) ||
             (flen == 7 && strncmp(tok, "--lines", 7) == 0) ||
             (flen == 5 && strncmp(tok, "--cwd", 5) == 0))) {
            i += 2;
        } else {
            i += 1;
        }
    }
    if (i >= argc || strcmp(argv[i], "run") != 0) {
        return false;
    }
    bool found_at = false;
    for (int j = i + 1; j < argc; j++) {
        const char *tok = argv[j];
        if (strcmp(tok, "--") == 0) {
            break;
        }
        if (strcmp(tok, "-h") == 0 || strcmp(tok, "--help") == 0) {
            return false;
        }
        if (strcmp(tok, "--at-base") == 0 || strcmp(tok, "--at") == 0 || strncmp(tok, "--at=", 5) == 0) {
            found_at = true;
        }
    }
    return found_at;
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

    const char *sock_path = getenv(PF_RPC_SOCK_ENV);
    if (sock_path == NULL || sock_path[0] == '\0') {
        sock_path = PF_RPC_DEFAULT_SOCK;
    }

    char cwd_buf[PATH_MAX];
    const char *cwd = getcwd(cwd_buf, sizeof(cwd_buf));
    if (cwd == NULL) {
        cwd = "";
    }

    bool json_mode = has_json_flag_before_dd(argc - 1, argv + 1);

    pf_buf_t stdin_buf;
    pf_buf_init(&stdin_buf);
    if (needs_at_base_stdin(argc - 1, argv + 1)) {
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

    pf_rpc_opts_t opts = {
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
