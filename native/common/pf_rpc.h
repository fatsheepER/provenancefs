#ifndef PF_COMMON_RPC_H
#define PF_COMMON_RPC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Shared wire contract constants aligned with pf_core/contracts.py */
#define PF_TOOLCHAIN_VERSION       "0.2.0"
#define PF_RPC_SCHEMA_VERSION      "pf.rpc.v2"

#define PF_RPC_DEFAULT_SOCK        "/e2e_workspace/pf-rpc/pf.sock"
#define PF_BOARD_DEFAULT_SOCK      "/e2e_workspace/board-rpc/board.sock"

#define PF_RPC_SOCK_ENV            "PF_RPC_SOCK"
#define PF_BOARD_SOCK_ENV          "PF_BOARD_SOCK"
#define PF_BOARD_PROTOCOL_ENV      "PF_BOARD_PROTOCOL"
#define PF_ATTEMPT_ENV             "PF_ATTEMPT_ID"
#define PF_SESSION_ENV             "PF_SESSION_ID"
#define PF_WORKER_ENV              "PF_WORKER_ID"
#define PF_TRACE_ACTIVE_ENV        "PF_TRACE_ACTIVE"
#define PF_WORKSPACE_ROOT_ENV      "PF_WORKSPACE_ROOT"

#define PF_MAX_AT_BASE_STDIN_BYTES (512u * 1024u)
#define PF_MAX_RPC_REQUEST_BYTES   (1024u * 1024u)
#define PF_RPC_CANCEL_GRACE_MS     2000

typedef struct {
    const char *prog_name;      /* "pf" or "board" */
    const char *sock_path;      /* Resolved AF_UNIX path */
    char *const *argv;          /* Arguments after binary name */
    int argc;                   /* Count of arguments in argv */
    const char *cwd;            /* Current working directory (nullable) */
    const char *request_id;     /* Per invocation, independent of the outer shell attempt */
    const char *attempt_id;     /* Optional PF_ATTEMPT_ID */
    const char *session_id;     /* Optional PF_SESSION_ID */
    const char *worker_id;      /* Optional PF_WORKER_ID */
    const uint8_t *stdin_data;  /* Optional raw stdin payload */
    size_t stdin_len;           /* Length of stdin_data */
    bool json_mode;             /* Emit local errors as JSON on stdout */
    bool axi_stdout_errors;     /* Emit local errors on stdout in AXI format */
    bool suppress_connect_error;/* Return -1 silently on connect() failure (for offline --help fallback) */
} pf_rpc_opts_t;

/* Execute an AF_UNIX RPC call, write response stdout/stderr, and return process exit code. */
int pf_rpc_execute(const pf_rpc_opts_t *opts);

/* Same as pf_rpc_execute, optionally reporting socket connection failure via connect_failed_out. */
int pf_rpc_execute_ex(const pf_rpc_opts_t *opts, bool *connect_failed_out);

/* Write all bytes to fd, handling EINTR. Returns 0 on success, -1 on error (errno preserved). */
int pf_write_all(int fd, const void *buf, size_t len);

#endif /* PF_COMMON_RPC_H */
