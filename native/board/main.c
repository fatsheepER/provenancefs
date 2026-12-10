#include "../common/pf_buf.h"
#include "../common/pf_json.h"
#include "../common/pf_rpc.h"

#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char *const BOARD_ACTIONS[] = {
    "list",
    "show",
    "post",
    "claim",
    "done",
    "cancel",
    "note",
    "release",
    "finalize",
};
static const size_t BOARD_ACTIONS_COUNT = sizeof(BOARD_ACTIONS) / sizeof(BOARD_ACTIONS[0]);

static bool is_valid_action(const char *cmd) {
    for (size_t i = 0; i < BOARD_ACTIONS_COUNT; i++) {
        if (strcmp(cmd, BOARD_ACTIONS[i]) == 0) {
            return true;
        }
    }
    return false;
}

static void print_top_help(void) {
    const char text[] =
        "usage: board [--json] <subcommand> [args...]\n"
        "description: Decentralized attachment-free task board RPC client\n"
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
        "  -v, --version   Print version and exit\n"
        "env:\n"
        "  PF_BOARD_SOCK   Override socket path (default /e2e_workspace/board-rpc/board.sock)\n"
        "  PF_WORKER_ID    Worker identifier attached to RPC requests\n"
        "  PF_SESSION_ID   Session identifier attached to RPC requests\n";
    (void)pf_write_all(STDOUT_FILENO, text, sizeof(text) - 1);
}

static void print_subcommand_help(const char *cmd) {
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
        print_top_help();
    }
}

static void emit_usage_error(bool json_mode, const char *err, const char *help) {
    pf_buf_t out;
    pf_buf_init(&out);
    if (json_mode) {
        pf_buf_append_cstr(&out, "{\"error\":");
        pf_json_append_cstr(&out, err);
        pf_buf_append_cstr(&out, ",\"help\":");
        pf_json_append_cstr(&out, help);
        pf_buf_append_cstr(&out, "}\n");
    } else {
        pf_buf_appendf(&out, "error: %s\nhelp: %s\n", err, help);
    }
    if (out.data != NULL && out.len > 0) {
        (void)pf_write_all(STDOUT_FILENO, out.data, out.len);
    }
    pf_buf_free(&out);
}

int main(int argc, char **argv) {
    if (argc == 2 &&
        (strcmp(argv[1], "-v") == 0 || strcmp(argv[1], "-V") == 0 || strcmp(argv[1], "--version") == 0)) {
        const char ver[] = PF_TOOLCHAIN_VERSION "\n";
        (void)pf_write_all(STDOUT_FILENO, ver, sizeof(ver) - 1);
        return 0;
    }

    bool json_mode = false;
    bool help_requested = false;
    int subcmd_idx = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) {
            break;
        }
        if (strcmp(argv[i], "--json") == 0) {
            json_mode = true;
        }
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            help_requested = true;
        }
    }

    /* Locate first positional token (subcommand) and reject unknown leading flags. */
    for (int i = 1; i < argc; i++) {
        const char *tok = argv[i];
        if (strcmp(tok, "--json") == 0 || strcmp(tok, "-h") == 0 || strcmp(tok, "--help") == 0) {
            continue;
        }
        if (tok[0] == '-') {
            char errmsg[256];
            snprintf(errmsg, sizeof(errmsg), "unknown flag %s", tok);
            emit_usage_error(json_mode, errmsg,
                             "valid global flags: --json, --help, --version; subcommands: list, show, post, claim, done, cancel, note, release, finalize");
            return 2;
        }
        subcmd_idx = i;
        break;
    }

    if (help_requested) {
        if (subcmd_idx >= 0 && is_valid_action(argv[subcmd_idx])) {
            print_subcommand_help(argv[subcmd_idx]);
        } else {
            print_top_help();
        }
        return 0;
    }

    if (subcmd_idx >= 0 && !is_valid_action(argv[subcmd_idx])) {
        char errmsg[256];
        snprintf(errmsg, sizeof(errmsg), "unknown subcommand '%s'", argv[subcmd_idx]);
        emit_usage_error(json_mode, errmsg,
                         "valid subcommands: list, show, post, claim, done, cancel, note, release, finalize (run `board --help` for usage)");
        return 2;
    }

    /* AXI Content-First: bare `board` or `board --json` defaults to `list`. */
    char *default_argv_text[1] = {"list"};
    char *default_argv_json[2] = {"list", "--json"};
    char *const *forward_argv = argv + 1;
    int forward_argc = argc - 1;
    if (subcmd_idx < 0) {
        if (json_mode) {
            forward_argv = default_argv_json;
            forward_argc = 2;
        } else {
            forward_argv = default_argv_text;
            forward_argc = 1;
        }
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

    pf_rpc_opts_t opts = {
        .prog_name = "board",
        .sock_path = sock_path,
        .argv = forward_argv,
        .argc = forward_argc,
        .cwd = cwd,
        .attempt_id = getenv(PF_ATTEMPT_ENV),
        .session_id = getenv(PF_SESSION_ENV),
        .worker_id = getenv(PF_WORKER_ENV),
        .stdin_data = NULL,
        .stdin_len = 0,
        .json_mode = json_mode,
        .axi_stdout_errors = true,
    };

    return pf_rpc_execute(&opts);
}
