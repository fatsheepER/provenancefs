#include "pf_rpc.h"

#include "pf_b64.h"
#include "pf_buf.h"
#include "pf_json.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_cancel_sig = 0;
static int g_sig_pipe_wr = -1;

static void rpc_signal_handler(int sig) {
    int saved_errno = errno;
    if (g_cancel_sig == 0) {
        g_cancel_sig = sig;
    }
    if (g_sig_pipe_wr >= 0) {
        char b = (char)(sig & 0xFF);
        ssize_t unused = write(g_sig_pipe_wr, &b, 1);
        (void)unused;
    }
    errno = saved_errno;
}

int pf_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t w = write(fd, p + sent, len - sent);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (w == 0) {
            errno = EIO;
            return -1;
        }
        sent += (size_t)w;
    }
    return 0;
}

static int64_t now_monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000);
}

static void emit_local_error(const pf_rpc_opts_t *opts, const char *err, const char *help) {
    pf_buf_t out;
    pf_buf_init(&out);
    int fd = opts->axi_stdout_errors ? STDOUT_FILENO : STDERR_FILENO;

    if (opts->json_mode) {
        fd = STDOUT_FILENO;
        pf_buf_append_cstr(&out, "{\"error\":");
        pf_json_append_cstr(&out, err);
        if (help != NULL && help[0] != '\0') {
            pf_buf_append_cstr(&out, ",\"help\":");
            pf_json_append_cstr(&out, help);
        }
        pf_buf_append_cstr(&out, "}\n");
    } else if (opts->axi_stdout_errors) {
        pf_buf_appendf(&out, "error: %s\n", err);
        if (help != NULL && help[0] != '\0') {
            pf_buf_appendf(&out, "help: %s\n", help);
        }
    } else {
        pf_buf_appendf(&out, "%s: %s\n", opts->prog_name, err);
        if (help != NULL && help[0] != '\0') {
            pf_buf_appendf(&out, "help: %s\n", help);
        }
    }
    if (out.data != NULL && out.len > 0) {
        (void)pf_write_all(fd, out.data, out.len);
    }
    pf_buf_free(&out);
}

static int connect_unix_socket(const char *path) {
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return -1;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;

    size_t path_len = strlen(path);
    if (path_len < sizeof(addr.sun_path)) {
        memcpy(addr.sun_path, path, path_len + 1);
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
            return fd;
        }
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }

    /* Long path fallback via /proc/self/fd/<dirfd>/<basename> */
    const char *slash = strrchr(path, '/');
    const char *name = slash != NULL ? slash + 1 : path;
    char *parent = NULL;
    if (slash == NULL) {
        parent = strdup(".");
    } else if (slash == path) {
        parent = strdup("/");
    } else {
        parent = strndup(path, (size_t)(slash - path));
    }
    if (parent == NULL) {
        close(fd);
        errno = ENOMEM;
        return -1;
    }

    int dfd = open(parent, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    free(parent);
    if (dfd < 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }

    int n = snprintf(addr.sun_path, sizeof(addr.sun_path), "/proc/self/fd/%d/%s", dfd, name);
    if (n < 0 || (size_t)n >= sizeof(addr.sun_path)) {
        close(dfd);
        close(fd);
        errno = ENAMETOOLONG;
        return -1;
    }

    int rc = connect(fd, (struct sockaddr *)&addr, sizeof(addr));
    int saved = errno;
    close(dfd);
    if (rc != 0) {
        close(fd);
        errno = saved;
        return -1;
    }
    return fd;
}

static int build_request_frame(const pf_rpc_opts_t *opts, pf_buf_t *out) {
    if (pf_buf_append_cstr(out, "{\"schema_version\":") != 0) return -1;
    if (pf_json_append_cstr(out, PF_RPC_SCHEMA_VERSION) != 0) return -1;

    if (pf_buf_append_cstr(out, ",\"argv\":[") != 0) return -1;
    for (int i = 0; i < opts->argc; i++) {
        if (i > 0 && pf_buf_append_char(out, ',') != 0) return -1;
        if (pf_json_append_cstr(out, opts->argv[i]) != 0) return -1;
    }
    if (pf_buf_append_cstr(out, "],\"cwd\":") != 0) return -1;
    if (pf_json_append_cstr(out, opts->cwd != NULL ? opts->cwd : "") != 0) return -1;

    if (opts->request_id != NULL) {
        if (pf_buf_append_cstr(out, ",\"request_id\":") != 0) return -1;
        if (pf_json_append_cstr(out, opts->request_id) != 0) return -1;
    }
    if (opts->attempt_id != NULL && opts->attempt_id[0] != '\0') {
        if (pf_buf_append_cstr(out, ",\"attempt_id\":") != 0) return -1;
        if (pf_json_append_cstr(out, opts->attempt_id) != 0) return -1;
    }
    if (opts->session_id != NULL && opts->session_id[0] != '\0') {
        if (pf_buf_append_cstr(out, ",\"session_id\":") != 0) return -1;
        if (pf_json_append_cstr(out, opts->session_id) != 0) return -1;
    }
    if (opts->worker_id != NULL && opts->worker_id[0] != '\0') {
        if (pf_buf_append_cstr(out, ",\"worker_id\":") != 0) return -1;
        if (pf_json_append_cstr(out, opts->worker_id) != 0) return -1;
    }
    if (opts->stdin_data != NULL && opts->stdin_len > 0) {
        if (pf_buf_append_cstr(out, ",\"stdin_b64\":\"") != 0) return -1;
        if (pf_b64_encode(out, opts->stdin_data, opts->stdin_len) != 0) return -1;
        if (pf_buf_append_char(out, '"') != 0) return -1;
    }

    if (pf_buf_append_cstr(out, "}\n") != 0) return -1;
    return 0;
}

static int read_response_line(int sock_fd, int sig_pipe_rd, pf_buf_t *resp_buf) {
    bool cancel_sent = false;
    int64_t cancel_deadline_ms = 0;
    char chunk[65536];

    for (;;) {
        if (g_cancel_sig != 0 && !cancel_sent) {
            cancel_sent = true;
            cancel_deadline_ms = now_monotonic_ms() + PF_RPC_CANCEL_GRACE_MS;
            char cancel_frame[64];
            int n = snprintf(cancel_frame, sizeof(cancel_frame),
                             "{\"cancel\":true,\"signal\":%d}\n", (int)g_cancel_sig);
            if (n > 0 && (size_t)n < sizeof(cancel_frame)) {
                if (pf_write_all(sock_fd, cancel_frame, (size_t)n) != 0) {
                    /* Peer already closed; break cleanly. */
                    break;
                }
            }
        }

        int timeout_ms = 100;
        if (cancel_sent) {
            int64_t rem = cancel_deadline_ms - now_monotonic_ms();
            if (rem <= 0) {
                break;
            }
            if (rem < timeout_ms) {
                timeout_ms = (int)rem;
            }
        }

        struct pollfd fds[2];
        fds[0].fd = sock_fd;
        fds[0].events = POLLIN | POLLHUP | POLLERR;
        fds[0].revents = 0;

        nfds_t nfds = 1;
        if (sig_pipe_rd >= 0) {
            fds[1].fd = sig_pipe_rd;
            fds[1].events = POLLIN;
            fds[1].revents = 0;
            nfds = 2;
        }

        int prc = poll(fds, nfds, timeout_ms);
        if (prc < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (prc == 0) {
            continue;
        }

        if (nfds == 2 && (fds[1].revents & POLLIN)) {
            char drain[32];
            while (read(sig_pipe_rd, drain, sizeof(drain)) > 0) {
                /* drain self-pipe */
            }
        }

        /* Always drain POLLIN before acting on POLLHUP so fast responses are never lost. */
        if (fds[0].revents & POLLIN) {
            ssize_t r = recv(sock_fd, chunk, sizeof(chunk), 0);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            if (r == 0) {
                break;
            }
            size_t prev_len = resp_buf->len;
            if (pf_buf_append(resp_buf, chunk, (size_t)r) != 0) {
                return -1;
            }
            char *nl = memchr(resp_buf->data + prev_len, '\n', (size_t)r);
            if (nl != NULL) {
                resp_buf->len = (size_t)(nl - resp_buf->data) + 1;
                resp_buf->data[resp_buf->len] = '\0';
                return 0;
            }
            continue;
        }

        if (fds[0].revents & (POLLHUP | POLLERR | POLLNVAL)) {
            break;
        }
    }
    return 0;
}

int pf_rpc_execute_ex(const pf_rpc_opts_t *opts, bool *connect_failed_out) {
    if (connect_failed_out != NULL) {
        *connect_failed_out = false;
    }
    pf_buf_t req_buf;
    pf_buf_init(&req_buf);
    if (build_request_frame(opts, &req_buf) != 0) {
        pf_buf_free(&req_buf);
        emit_local_error(opts, "out of memory building RPC request", NULL);
        return 2;
    }

    if (req_buf.len > PF_MAX_RPC_REQUEST_BYTES) {
        pf_buf_free(&req_buf);
        emit_local_error(opts, "RPC request frame exceeds 1 MiB limit",
                         "reduce arguments or stdin payload size");
        return 2;
    }

    /* Ignore SIGPIPE so closed sockets or stdout pipes return EPIPE cleanly. */
    struct sigaction sa_ign, prev_pipe;
    memset(&sa_ign, 0, sizeof(sa_ign));
    sa_ign.sa_handler = SIG_IGN;
    sigemptyset(&sa_ign.sa_mask);
    sigaction(SIGPIPE, &sa_ign, &prev_pipe);

    int sig_pipe[2] = {-1, -1};
    if (pipe2(sig_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        sig_pipe[0] = -1;
        sig_pipe[1] = -1;
    }
    g_cancel_sig = 0;
    g_sig_pipe_wr = sig_pipe[1];

    struct sigaction sa_cancel, prev_term, prev_int;
    memset(&sa_cancel, 0, sizeof(sa_cancel));
    sa_cancel.sa_handler = rpc_signal_handler;
    sigemptyset(&sa_cancel.sa_mask);
    /* Deliberately omit SA_RESTART so blocking syscalls wake on signal. */
    sa_cancel.sa_flags = 0;
    sigaction(SIGTERM, &sa_cancel, &prev_term);
    sigaction(SIGINT, &sa_cancel, &prev_int);

    int sock_fd = connect_unix_socket(opts->sock_path);
    if (sock_fd < 0) {
        int saved = errno;
        sigaction(SIGTERM, &prev_term, NULL);
        sigaction(SIGINT, &prev_int, NULL);
        sigaction(SIGPIPE, &prev_pipe, NULL);
        g_sig_pipe_wr = -1;
        if (sig_pipe[0] >= 0) close(sig_pipe[0]);
        if (sig_pipe[1] >= 0) close(sig_pipe[1]);
        pf_buf_free(&req_buf);

        if (connect_failed_out != NULL) {
            *connect_failed_out = true;
        }
        if (opts->suppress_connect_error) {
            return -1;
        }

        char errmsg[512];
        snprintf(errmsg, sizeof(errmsg), "host RPC unavailable at %s (%s)",
                 opts->sock_path, strerror(saved));
        char helpmsg[256];
        snprintf(helpmsg, sizeof(helpmsg), "verify host RPC server is running and socket env is set");
        emit_local_error(opts, errmsg, helpmsg);
        return opts->axi_stdout_errors ? 1 : 2;
    }

    /* Keep the write half open so the host server detects abrupt client death (POLLHUP)
     * and can receive an explicit RpcCancelFrame on SIGTERM/SIGINT. */
    int send_rc = pf_write_all(sock_fd, req_buf.data, req_buf.len);
    int send_errno = errno;
    pf_buf_free(&req_buf);

    pf_buf_t resp_buf;
    pf_buf_init(&resp_buf);
    int read_rc = 0;
    if (send_rc == 0) {
        read_rc = read_response_line(sock_fd, sig_pipe[0], &resp_buf);
    }

    close(sock_fd);
    sigaction(SIGTERM, &prev_term, NULL);
    sigaction(SIGINT, &prev_int, NULL);
    g_sig_pipe_wr = -1;
    if (sig_pipe[0] >= 0) close(sig_pipe[0]);
    if (sig_pipe[1] >= 0) close(sig_pipe[1]);

    int cancel_sig = (int)g_cancel_sig;

    if (send_rc != 0) {
        pf_buf_free(&resp_buf);
        sigaction(SIGPIPE, &prev_pipe, NULL);
        if (cancel_sig != 0) {
            return 128 + cancel_sig;
        }
        char errmsg[256];
        snprintf(errmsg, sizeof(errmsg), "failed to send RPC request (%s)", strerror(send_errno));
        emit_local_error(opts, errmsg, NULL);
        return 2;
    }

    if (read_rc != 0) {
        pf_buf_free(&resp_buf);
        sigaction(SIGPIPE, &prev_pipe, NULL);
        emit_local_error(opts, "out of memory reading RPC response", NULL);
        return 2;
    }

    if (resp_buf.len == 0) {
        pf_buf_free(&resp_buf);
        sigaction(SIGPIPE, &prev_pipe, NULL);
        if (cancel_sig != 0) {
            return 128 + cancel_sig;
        }
        emit_local_error(opts, "host RPC closed without a response", NULL);
        return 2;
    }

    char parse_err[256];
    pf_json_val_t *root = pf_json_parse(resp_buf.data, resp_buf.len, parse_err, sizeof(parse_err));
    pf_buf_free(&resp_buf);
    if (root == NULL || root->type != PF_JSON_OBJECT) {
        pf_json_free(root);
        sigaction(SIGPIPE, &prev_pipe, NULL);
        char errmsg[384];
        snprintf(errmsg, sizeof(errmsg), "invalid host RPC response (%s)",
                 parse_err[0] ? parse_err : "expected JSON object");
        emit_local_error(opts, errmsg, NULL);
        return 2;
    }

    int64_t exit_code = 2;
    const pf_json_val_t *ec_val = pf_json_obj_get(root, "exit_code");
    if (!pf_json_as_int64(ec_val, &exit_code)) {
        pf_json_free(root);
        sigaction(SIGPIPE, &prev_pipe, NULL);
        emit_local_error(opts, "invalid host RPC response (missing integer exit_code)", NULL);
        return 2;
    }

    pf_buf_t out_decoded;
    pf_buf_t err_decoded;
    pf_buf_init(&out_decoded);
    pf_buf_init(&err_decoded);

    const char *out_ptr = NULL;
    size_t out_len = 0;
    const pf_json_val_t *out_b64_val = pf_json_obj_get(root, "stdout_b64");
    if (out_b64_val != NULL && out_b64_val->type != PF_JSON_NULL) {
        size_t b64_len = 0;
        const char *b64_str = pf_json_as_str(out_b64_val, &b64_len);
        if (b64_str == NULL || pf_b64_decode(&out_decoded, b64_str, b64_len) != 0) {
            pf_buf_free(&out_decoded);
            pf_buf_free(&err_decoded);
            pf_json_free(root);
            sigaction(SIGPIPE, &prev_pipe, NULL);
            emit_local_error(opts, "invalid host RPC response (invalid stdout_b64)", NULL);
            return 2;
        }
        out_ptr = out_decoded.data;
        out_len = out_decoded.len;
    } else {
        out_ptr = pf_json_as_str(pf_json_obj_get(root, "stdout"), &out_len);
    }

    const char *err_ptr = NULL;
    size_t err_len = 0;
    const pf_json_val_t *err_b64_val = pf_json_obj_get(root, "stderr_b64");
    if (err_b64_val != NULL && err_b64_val->type != PF_JSON_NULL) {
        size_t b64_len = 0;
        const char *b64_str = pf_json_as_str(err_b64_val, &b64_len);
        if (b64_str == NULL || pf_b64_decode(&err_decoded, b64_str, b64_len) != 0) {
            pf_buf_free(&out_decoded);
            pf_buf_free(&err_decoded);
            pf_json_free(root);
            sigaction(SIGPIPE, &prev_pipe, NULL);
            emit_local_error(opts, "invalid host RPC response (invalid stderr_b64)", NULL);
            return 2;
        }
        err_ptr = err_decoded.data;
        err_len = err_decoded.len;
    } else {
        err_ptr = pf_json_as_str(pf_json_obj_get(root, "stderr"), &err_len);
    }

    if (out_ptr != NULL && out_len > 0) {
        if (pf_write_all(STDOUT_FILENO, out_ptr, out_len) != 0) {
            int werr = errno;
            pf_buf_free(&out_decoded);
            pf_buf_free(&err_decoded);
            pf_json_free(root);
            sigaction(SIGPIPE, &prev_pipe, NULL);
            if (werr == EPIPE) {
                return 0;
            }
            return 1;
        }
    }
    if (err_ptr != NULL && err_len > 0) {
        (void)pf_write_all(STDERR_FILENO, err_ptr, err_len);
    }

    pf_buf_free(&out_decoded);
    pf_buf_free(&err_decoded);
    pf_json_free(root);
    sigaction(SIGPIPE, &prev_pipe, NULL);
    return (int)exit_code;
}

int pf_rpc_execute(const pf_rpc_opts_t *opts) {
    return pf_rpc_execute_ex(opts, NULL);
}
