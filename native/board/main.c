#include "../common/pf_buf.h"
#include "../common/pf_json.h"
#include "../common/pf_rpc.h"

#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static bool is_legacy_protocol_env(const char *val) {
    if (val == NULL || val[0] == '\0') {
        return false;
    }
    return strcmp(val, "legacy") == 0 || strcmp(val, "claim-board") == 0;
}

static bool is_explicit_free_protocol_env(const char *val) {
    if (val == NULL || val[0] == '\0') {
        return false;
    }
    return strcmp(val, "free") == 0 || strcmp(val, "free-collab") == 0;
}

static void print_free_top_help(void) {
    const char text[] =
        "usage: board [--json] <subcommand> [args...]\n"
        "description: Attachment-free peer communication and readiness board\n"
        "subcommands:\n"
        "  status    Show team phase, member states, full notes, key events, and review state (default)\n"
        "  note      Broadcast a short team message via arg or `-m` (max 1200 chars)\n"
        "  wait      Non-blocking transition to `waiting` (returns immediately; host pauses until next event)\n"
        "  ready     Declare your deliverables are published or dropped\n"
        "  wake      Wake a peer (or `all`) back to working and revoke active acceptance\n"
        "  finalize  Confirm bound trunk snapshot for `--epoch <N>` and finish\n"
        "flags:\n"
        "  --json          Output structured JSON\n"
        "  -h, --help      Show help (use `board <subcommand> --help` for details)\n"
        "  -v, --version   Print version and exit\n";
    (void)pf_write_all(STDOUT_FILENO, text, sizeof(text) - 1);
}

static void print_free_subcommand_help(const char *cmd) {
    const char *text = NULL;
    if (strcmp(cmd, "status") == 0) {
        text =
            "usage: board [status] [--notes <N>] [--since <seq>] [--full] [--json]\n"
            "description: Show collaboration phase, member states, full notes, key events, and review state.\n"
            "flags:\n"
            "  --notes <N>    Max notes to show (default 10)\n"
            "  --since <seq>  Show notes and key events after event sequence <seq>\n"
            "  --full         Keep full note bodies (default already shows valid notes in full)\n"
            "  --json         Output structured JSON (always full)\n"
            "examples:\n"
            "  board\n"
            "  board status --notes 20\n"
            "  board status --since 12 --json\n";
    } else if (strcmp(cmd, "note") == 0) {
        text =
            "usage: board note \"<message>\" [--json]\n"
            "       board note -m \"<message>\" [--json]\n"
            "description: Broadcast a short attachment-free team note (max 1200 chars). Wakes WAITING peers.\n"
            "flags:\n"
            "  -m, --message <text>  Note message (alternative to positional argument)\n"
            "  --json                Output structured JSON\n"
            "examples:\n"
            "  board note \"Parser API updated; unit tests green\"\n"
            "  board note -m \"Investigating timeout in solver\" --json\n";
    } else if (strcmp(cmd, "wait") == 0) {
        text =
            "usage: board wait [-m \"<reason>\"] [--since <seq>] [--json]\n"
            "description: Non-blocking state-transition command that returns immediately (optional -m reason, max 1200 chars).\n"
            "  If unread relevant events exist, returns them immediately while staying `working`.\n"
            "  Otherwise switches to `waiting` and the host suspends the session until a new relevant event arrives\n"
            "  (no need to wrap with `timeout` or write `sleep` polling loops).\n"
            "examples:\n"
            "  board wait -m \"waiting for peer trunk publish\"\n"
            "  board wait --since 10 --json\n";
    } else if (strcmp(cmd, "ready") == 0) {
        text =
            "usage: board ready [-m \"<summary>\"] [--json]\n"
            "description: Declare your deliverables are published to trunk (or dropped); optional -m summary (max 1200 chars).\n"
            "  When all available members are ready and no trunk writes are in flight, the last ready member\n"
            "  receives unique acceptance authority to review and run `board finalize --epoch <N>`.\n"
            "examples:\n"
            "  board ready -m \"Core fix and tests published\"\n"
            "  board ready --json\n";
    } else if (strcmp(cmd, "wake") == 0) {
        text =
            "usage: board wake <worker_id|all> -m \"<reason>\" [--json]\n"
            "description: Wake one peer or all available peers from WAITING/READY back to WORKING (-m reason, max 1200 chars).\n"
            "  Immediately revokes any active acceptance epoch.\n"
            "examples:\n"
            "  board wake w2 -m \"Need edge-case check on parser output\"\n"
            "  board wake all -m \"Reopening after integration failure\" --json\n";
    } else if (strcmp(cmd, "finalize") == 0) {
        text =
            "usage: board finalize --epoch <N> [-m \"<summary>\"] [--json]\n"
            "description: Confirm the bound trunk snapshot for acceptance epoch <N> and finalize the run (optional -m summary, max 1200 chars).\n"
            "  Only the active verifier for epoch <N> may finalize when zero trunk writes are in flight.\n"
            "examples:\n"
            "  board finalize --epoch 1 -m \"Verified trunk snapshot end-to-end\"\n"
            "  board finalize --epoch 2 --json\n";
    }
    if (text != NULL) {
        (void)pf_write_all(STDOUT_FILENO, text, strlen(text));
    } else {
        print_free_top_help();
    }
}

static void print_legacy_top_help(void) {
    const char text[] =
        "usage: board [--json] <subcommand> [args...]\n"
        "description: Decentralized attachment-free task board RPC client (legacy claim-board)\n"
        "subcommands:\n"
        "  list      List tasks on the board (default when run with no args)\n"
        "  show      Show full details and notes for a task\n"
        "  post      Post a new work task to the board (use `note` for announcements)\n"
        "  claim     Claim ONE open task (max 1 in_progress task per worker)\n"
        "  done      Mark a claimed task as done\n"
        "  cancel    Cancel an open or self-claimed duplicate/withdrawn task\n"
        "  note      Broadcast a concise note (`board note \"<msg>\"`) or attach to a task (max 1200 chars)\n"
        "  release   Release a claimed task back to open\n"
        "  finalize  Finalize the board after all tasks are complete\n"
        "rules:\n"
        "  - Hold at most 1 in_progress task per worker (`done` or `release` before claiming another).\n"
        "  - Never pass multiple task IDs, chain multiple `board claim` calls, or announce unclaimed tasks.\n"
        "  - Chain post-claim `board note` with `&&` (not `;`) and only announce the task actually claimed.\n"
        "flags:\n"
        "  --json          Output structured JSON\n"
        "  -h, --help      Show help (use `board <subcommand> --help` for details)\n"
        "  -v, --version   Print version and exit\n";
    (void)pf_write_all(STDOUT_FILENO, text, sizeof(text) - 1);
}

static void print_legacy_subcommand_help(const char *cmd) {
    const char *text = NULL;
    if (strcmp(cmd, "list") == 0) {
        text =
            "usage: board list [--status <all|open|in_progress|done|cancelled>] [--limit <N>] [--notes <N>] [--json]\n"
            "examples:\n"
            "  board list\n"
            "  board list --status open\n"
            "  board list --status cancelled --json\n";
    } else if (strcmp(cmd, "show") == 0) {
        text =
            "usage: board show <task_id> [--notes <N>] [--json]\n"
            "examples:\n"
            "  board show t1\n"
            "  board show t1 --json\n";
    } else if (strcmp(cmd, "post") == 0) {
        text =
            "usage: board post \"<title>\" [--desc \"<scope & acceptance>\"] [--claim|-c] [--json]\n"
            "note: Pass `--claim` (`-c`) to atomically post and claim the task in one transaction (and cleanly pause `[INTEGRATION]` if active).\n"
            "  Use `board note \"<short broadcast>\"` for announcements or status updates, not `board post`.\n"
            "examples:\n"
            "  board post \"Implement parser unit tests\" --desc \"Cover edge cases\"\n"
            "  board post \"Stress-test hidden configs\" --claim\n"
            "  board post \"Fix solver boundary condition\" --json\n";
    } else if (strcmp(cmd, "claim") == 0) {
        text =
            "usage: board claim <task_id> [--json]\n"
            "rules: Each worker may hold at most 1 in_progress task at a time.\n"
            "  Finish with `board done <id>` or release with `board release <id>` before claiming another.\n"
            "  Never pass multiple task IDs, chain multiple `board claim` commands, or announce unclaimed tasks.\n"
            "  If broadcasting a note after claiming, chain with `&&` (not `;`) and only announce the claimed task.\n"
            "examples:\n"
            "  board claim t1\n"
            "  board claim t2 --json\n";
    } else if (strcmp(cmd, "done") == 0) {
        text =
            "usage: board done <task_id> [-m \"<summary>\"] [--note \"<summary>\"] [--json]\n"
            "examples:\n"
            "  board done t1\n"
            "  board done t1 -m \"Verified with pytest\"\n";
    } else if (strcmp(cmd, "cancel") == 0) {
        text =
            "usage: board cancel <task_id> [-m \"<reason>\"] [--reason \"<reason>\"] [--json]\n"
            "description: Withdraw an open or self-claimed duplicate/mistaken task without claiming first.\n"
            "examples:\n"
            "  board cancel t5 -m \"duplicate of t1\"\n"
            "  board cancel t6 --reason \"posted as note by mistake\" --json\n";
    } else if (strcmp(cmd, "note") == 0) {
        text =
            "usage: board note \"<short broadcast>\" [--json]\n"
            "       board note <task_id> \"<message>\" [--json]\n"
            "description: Post a concise attachment-free announcement (max 1200 chars) globally or on a task.\n"
            "note: Only announce ownership of a task you have successfully claimed (chain with `&&`, not `;`).\n"
            "examples:\n"
            "  board note \"API schema frozen; check src/api.py before editing\"\n"
            "  board note t1 \"Blocked on schema update\"\n";
    } else if (strcmp(cmd, "release") == 0) {
        text =
            "usage: board release <task_id> [--note <reason>] [--json]\n"
            "examples:\n"
            "  board release t1 --note \"Switching to integration task\"\n";
    } else if (strcmp(cmd, "finalize") == 0) {
        text =
            "usage: board finalize [--note <summary>] [--json]\n"
            "examples:\n"
            "  board finalize\n"
            "  board finalize --json\n";
    }
    if (text != NULL) {
        (void)pf_write_all(STDOUT_FILENO, text, strlen(text));
    } else {
        print_legacy_top_help();
    }
}

static void emit_usage_error(bool json_mode, const char *err, const char *code, const char *help) {
    pf_buf_t out;
    pf_buf_init(&out);
    if (json_mode) {
        pf_buf_append_cstr(&out, "{\"error\":");
        pf_json_append_cstr(&out, err);
        if (code != NULL && code[0] != '\0') {
            pf_buf_append_cstr(&out, ",\"error_code\":");
            pf_json_append_cstr(&out, code);
        }
        if (help != NULL && help[0] != '\0') {
            pf_buf_append_cstr(&out, ",\"help\":");
            pf_json_append_cstr(&out, help);
        }
        pf_buf_append_cstr(&out, "}\n");
    } else {
        pf_buf_appendf(&out, "error: %s\n", err);
        if (help != NULL && help[0] != '\0') {
            pf_buf_appendf(&out, "help: %s\n", help);
        }
    }
    if (out.data != NULL && out.len > 0) {
        (void)pf_write_all(STDOUT_FILENO, out.data, out.len);
    }
    pf_buf_free(&out);
}

int main(int argc, char **argv) {
    /* Zero-RPC fast path for bare -v / -V / --version (AXI §10). */
    if (argc == 2 &&
        (strcmp(argv[1], "-v") == 0 || strcmp(argv[1], "-V") == 0 || strcmp(argv[1], "--version") == 0)) {
        const char ver[] = PF_TOOLCHAIN_VERSION "\n";
        (void)pf_write_all(STDOUT_FILENO, ver, sizeof(ver) - 1);
        return 0;
    }

    bool json_mode = false;
    bool help_requested = false;
    bool has_worker_flag = false;
    int subcmd_idx = -1;

    for (int i = 1; i < argc; i++) {
        const char *tok = argv[i];
        if (strcmp(tok, "--") == 0) {
            break;
        }
        if (strcmp(tok, "--json") == 0) {
            json_mode = true;
            continue;
        }
        if (strcmp(tok, "-h") == 0 || strcmp(tok, "--help") == 0) {
            help_requested = true;
            continue;
        }
        if (strcmp(tok, "--worker") == 0 || strncmp(tok, "--worker=", 9) == 0) {
            has_worker_flag = true;
            if (strcmp(tok, "--worker") == 0 && i + 1 < argc) {
                i++;
            }
            continue;
        }
        if (subcmd_idx < 0 && tok[0] != '-') {
            subcmd_idx = i;
        }
    }

    const char *proto_env = getenv(PF_BOARD_PROTOCOL_ENV);

    /* Defense-in-depth: reject `--worker` locally when PF_BOARD_PROTOCOL explicitly selects free-collab. */
    if (has_worker_flag && is_explicit_free_protocol_env(proto_env)) {
        emit_usage_error(
            json_mode,
            "flag --worker is forbidden in free-collaboration mode: identity is bound to the container connection",
            "worker_override_forbidden",
            "Remove `--worker`; each member operates under its own authenticated connection");
        return 2;
    }

    const char *sock_path = getenv(PF_BOARD_SOCK_ENV);
    if (sock_path == NULL || sock_path[0] == '\0') {
        sock_path = PF_BOARD_DEFAULT_SOCK;
    }

    char cwd_buf[PATH_MAX];
    const char *cwd = getcwd(cwd_buf, sizeof(cwd_buf));
    if (cwd == NULL) {
        cwd = "";
    }

    /* Forward argv[1..] verbatim (including empty argv and --help) to host BoardRpcServer. */
    pf_rpc_opts_t opts = {
        .prog_name = "board",
        .sock_path = sock_path,
        .argv = argv + 1,
        .argc = argc - 1,
        .cwd = cwd,
        .attempt_id = getenv(PF_ATTEMPT_ENV),
        .session_id = getenv(PF_SESSION_ENV),
        .worker_id = getenv(PF_WORKER_ENV),
        .stdin_data = NULL,
        .stdin_len = 0,
        .json_mode = json_mode,
        .axi_stdout_errors = true,
        .suppress_connect_error = help_requested,
    };

    bool connect_failed = false;
    int rc = pf_rpc_execute_ex(&opts, &connect_failed);
    if (connect_failed && help_requested) {
        /* Offline fallback help strictly respects PF_BOARD_PROTOCOL (default: free). */
        if (is_legacy_protocol_env(proto_env)) {
            if (subcmd_idx >= 0) {
                print_legacy_subcommand_help(argv[subcmd_idx]);
            } else {
                print_legacy_top_help();
            }
        } else {
            if (subcmd_idx >= 0) {
                print_free_subcommand_help(argv[subcmd_idx]);
            } else {
                print_free_top_help();
            }
        }
        return 0;
    }

    return rc;
}
