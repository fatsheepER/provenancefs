#include "fsop.h"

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

static bool parse_i64(const char *s, int64_t *out) {
    if (s == NULL || s[0] == '\0') return false;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    *out = (int64_t)v;
    return true;
}

static int read_all_stdin(pf_buf_t *out) {
    char chunk[16384];
    for (;;) {
        ssize_t r = read(STDIN_FILENO, chunk, sizeof(chunk));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        if (pf_buf_append(out, chunk, (size_t)r) != 0) {
            return -1;
        }
    }
    return 0;
}

static void print_top_help(void) {
    const char text[] =
        "usage: pf-fsop [--json] <subcommand> [options...]\n"
        "       pf-fsop --json-stdin < request.json\n"
        "       pf-fsop [--json] --reap-token <token>\n"
        "description: Zero-dependency container-side file tool executor honoring native container USER\n"
        "subcommands:\n"
        "  read_file     Read UTF-8 text file with 1-based line numbers and pagination\n"
        "  write_file    Atomically write or overwrite a file (temp file + rename)\n"
        "  edit_file     Exact string replacement with ambiguity/not-found diagnostics\n"
        "  search_files  Search files by POSIX ERE regex or literal substring (skips Tier 3 dirs)\n"
        "  glob_files    Match files by glob pattern including ** and {a,b} (skips Tier 3 dirs)\n"
        "flags:\n"
        "  --json              Output structured JSON\n"
        "  --json-stdin        Read {\"tool\":...,\"args\":{...}} or [\"tool\",{...}] from stdin\n"
        "  --reap-token <tok>  Reap processes matching PF_EXEC_TOKEN=<tok> (SIGTERM -> 500ms -> SIGKILL)\n"
        "  -h, --help          Show help (use `pf-fsop <subcommand> --help` for details)\n"
        "  -v, --version       Print version and exit\n";
    (void)pf_write_all(STDOUT_FILENO, text, sizeof(text) - 1);
}

static void print_subcommand_help(const char *cmd) {
    const char *text = NULL;
    if (strcmp(cmd, "read_file") == 0) {
        text =
            "usage: pf-fsop read_file <path> [--start-line N | --offset N] [--end-line M | --limit N] [--max-bytes B] [--json]\n"
            "defaults: --start-line 1, --limit 250, --max-bytes 32768\n"
            "examples:\n"
            "  pf-fsop read_file /etc/os-release\n"
            "  pf-fsop read_file src/main.c --start-line 50 --limit 40 --json\n";
    } else if (strcmp(cmd, "write_file") == 0) {
        text =
            "usage: pf-fsop write_file <path> [--content STR | --content-stdin] [--parents | --no-parents] [--json]\n"
            "defaults: --parents enabled; reads stdin if --content omitted and stdin is non-TTY\n"
            "examples:\n"
            "  pf-fsop write_file app/hello.txt --content \"hello\\n\"\n"
            "  printf 'data' | pf-fsop write_file app/out.txt --content-stdin --json\n";
    } else if (strcmp(cmd, "edit_file") == 0) {
        text =
            "usage: pf-fsop edit_file <path> --old STR --new STR [--replace-all] [--json]\n"
            "       pf-fsop edit_file <path> --old-file PATH --new-file PATH [--replace-all] [--json]\n"
            "examples:\n"
            "  pf-fsop edit_file src/app.c --old \"foo = 1\" --new \"foo = 2\"\n"
            "  pf-fsop edit_file src/app.c --old \"TODO\" --new \"DONE\" --replace-all --json\n";
    } else if (strcmp(cmd, "search_files") == 0) {
        text =
            "usage: pf-fsop search_files <pattern> [--path DIR|FILE] [--glob PAT] [--literal|-F] [--ignore-case|-i] [--context|-C N] [--max-results N] [--max-bytes B] [--json]\n"
            "defaults: --path ., --context 0 (0-5), --max-results 100 (max 500), --max-bytes 16384\n"
            "examples:\n"
            "  pf-fsop search_files \"def parse_.*\" --path src --glob \"*.py\"\n"
            "  pf-fsop search_files \"a[0]+b\" --literal --ignore-case --json\n";
    } else if (strcmp(cmd, "glob_files") == 0) {
        text =
            "usage: pf-fsop glob_files <pattern> [--path DIR] [--max-results N] [--max-bytes B] [--json]\n"
            "defaults: --path ., --max-results 200 (max 1000), --max-bytes 16384\n"
            "examples:\n"
            "  pf-fsop glob_files \"**/*.{c,h}\" --path native\n"
            "  pf-fsop glob_files \"*.py\" --json\n";
    }
    if (text != NULL) {
        (void)pf_write_all(STDOUT_FILENO, text, strlen(text));
    } else {
        print_top_help();
    }
}

static bool has_help_flag(int argc, char **argv) {
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) break;
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) return true;
    }
    return false;
}

static bool has_json_flag(int argc, char **argv) {
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) break;
        if (strcmp(argv[i], "--json") == 0) return true;
    }
    return false;
}

/* ---- Subcommand CLI parsers ---- */

static int cmd_read_file(int argc, char **argv, bool json_mode) {
    if (has_help_flag(argc, argv)) {
        print_subcommand_help("read_file");
        return 0;
    }
    json_mode = json_mode || has_json_flag(argc, argv);

    fsop_read_opts_t opts = {
        .path = NULL,
        .start_line = 1,
        .end_line = 0,
        .limit = 0,
        .max_bytes = FSOP_DEFAULT_READ_BYTES,
        .json_mode = json_mode,
    };

    bool positional_only = false;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!positional_only && strcmp(a, "--") == 0) {
            positional_only = true;
            continue;
        }
        if (!positional_only && a[0] == '-') {
            if (strcmp(a, "--json") == 0) {
                opts.json_mode = true;
            } else if (strcmp(a, "--path") == 0 && i + 1 < argc) {
                opts.path = argv[++i];
            } else if ((strcmp(a, "--start-line") == 0 || strcmp(a, "--offset") == 0) && i + 1 < argc) {
                int64_t v = 0;
                if (!parse_i64(argv[++i], &v) || v < 1) {
                    fsop_emit_error(opts.json_mode, "invalid_args", "--start-line/--offset must be an integer >= 1", NULL);
                    return 2;
                }
                opts.start_line = v;
            } else if (strcmp(a, "--end-line") == 0 && i + 1 < argc) {
                int64_t v = 0;
                if (!parse_i64(argv[++i], &v) || v < 1) {
                    fsop_emit_error(opts.json_mode, "invalid_args", "--end-line must be an integer >= 1", NULL);
                    return 2;
                }
                opts.end_line = v;
            } else if (strcmp(a, "--limit") == 0 && i + 1 < argc) {
                int64_t v = 0;
                if (!parse_i64(argv[++i], &v) || v < 1) {
                    fsop_emit_error(opts.json_mode, "invalid_args", "--limit must be an integer >= 1", NULL);
                    return 2;
                }
                opts.limit = v;
            } else if (strcmp(a, "--max-bytes") == 0 && i + 1 < argc) {
                int64_t v = 0;
                if (!parse_i64(argv[++i], &v) || v < 1) {
                    fsop_emit_error(opts.json_mode, "invalid_args", "--max-bytes must be an integer >= 1", NULL);
                    return 2;
                }
                opts.max_bytes = (size_t)v;
            } else {
                char msg[256];
                snprintf(msg, sizeof(msg), "unknown or incomplete flag '%s' for `read_file`", a);
                fsop_emit_error(opts.json_mode, "invalid_args", msg,
                                "valid flags: --path, --start-line, --offset, --end-line, --limit, --max-bytes, --json, --help");
                return 2;
            }
        } else if (opts.path == NULL) {
            opts.path = a;
        } else {
            char msg[256];
            snprintf(msg, sizeof(msg), "unexpected extra argument '%s' for `read_file`", a);
            fsop_emit_error(opts.json_mode, "invalid_args", msg, NULL);
            return 2;
        }
    }

    return fsop_read_file(&opts);
}

static int cmd_write_file(int argc, char **argv, bool json_mode) {
    if (has_help_flag(argc, argv)) {
        print_subcommand_help("write_file");
        return 0;
    }
    json_mode = json_mode || has_json_flag(argc, argv);

    const char *path = NULL;
    const char *content_arg = NULL;
    bool content_stdin = false;
    bool create_parents = true;

    bool positional_only = false;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!positional_only && strcmp(a, "--") == 0) {
            positional_only = true;
            continue;
        }
        if (!positional_only && a[0] == '-') {
            if (strcmp(a, "--json") == 0) {
                json_mode = true;
            } else if (strcmp(a, "--path") == 0 && i + 1 < argc) {
                path = argv[++i];
            } else if (strcmp(a, "--content") == 0 && i + 1 < argc) {
                content_arg = argv[++i];
            } else if (strcmp(a, "--content-stdin") == 0) {
                content_stdin = true;
            } else if (strcmp(a, "--parents") == 0) {
                create_parents = true;
            } else if (strcmp(a, "--no-parents") == 0) {
                create_parents = false;
            } else {
                char msg[256];
                snprintf(msg, sizeof(msg), "unknown or incomplete flag '%s' for `write_file`", a);
                fsop_emit_error(json_mode, "invalid_args", msg,
                                "valid flags: --path, --content, --content-stdin, --parents, --no-parents, --json, --help");
                return 2;
            }
        } else if (path == NULL) {
            path = a;
        } else {
            char msg[256];
            snprintf(msg, sizeof(msg), "unexpected extra argument '%s' for `write_file`", a);
            fsop_emit_error(json_mode, "invalid_args", msg, NULL);
            return 2;
        }
    }

    if (path == NULL) {
        fsop_emit_error(json_mode, "invalid_args", "path is required for `write_file`",
                        "usage: pf-fsop write_file <path> --content <text> [--no-parents]");
        return 2;
    }
    if (content_arg != NULL && content_stdin) {
        fsop_emit_error(json_mode, "invalid_args", "cannot combine --content and --content-stdin", NULL);
        return 2;
    }

    pf_buf_t stdin_buf;
    pf_buf_init(&stdin_buf);
    const char *data = content_arg;
    size_t data_len = content_arg ? strlen(content_arg) : 0;

    if (content_arg == NULL) {
        if (!content_stdin && isatty(STDIN_FILENO)) {
            fsop_emit_error(json_mode, "invalid_args", "--content or piped stdin is required",
                            "pass --content <text> or pipe content with --content-stdin");
            return 2;
        }
        if (read_all_stdin(&stdin_buf) != 0) {
            pf_buf_free(&stdin_buf);
            fsop_emit_error(json_mode, "io_error", "failed reading content from stdin", NULL);
            return 1;
        }
        data = stdin_buf.data ? stdin_buf.data : "";
        data_len = stdin_buf.len;
    }

    fsop_write_opts_t opts = {
        .path = path,
        .content = data,
        .content_len = data_len,
        .create_parents = create_parents,
        .json_mode = json_mode,
    };
    int rc = fsop_write_file(&opts);
    pf_buf_free(&stdin_buf);
    return rc;
}

static int cmd_edit_file(int argc, char **argv, bool json_mode) {
    if (has_help_flag(argc, argv)) {
        print_subcommand_help("edit_file");
        return 0;
    }
    json_mode = json_mode || has_json_flag(argc, argv);

    const char *path = NULL;
    const char *old_arg = NULL;
    const char *new_arg = NULL;
    const char *old_file = NULL;
    const char *new_file = NULL;
    bool replace_all = false;

    bool positional_only = false;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!positional_only && strcmp(a, "--") == 0) {
            positional_only = true;
            continue;
        }
        if (!positional_only && a[0] == '-') {
            if (strcmp(a, "--json") == 0) {
                json_mode = true;
            } else if (strcmp(a, "--path") == 0 && i + 1 < argc) {
                path = argv[++i];
            } else if (strcmp(a, "--old") == 0 && i + 1 < argc) {
                old_arg = argv[++i];
            } else if (strcmp(a, "--new") == 0 && i + 1 < argc) {
                new_arg = argv[++i];
            } else if (strcmp(a, "--old-file") == 0 && i + 1 < argc) {
                old_file = argv[++i];
            } else if (strcmp(a, "--new-file") == 0 && i + 1 < argc) {
                new_file = argv[++i];
            } else if (strcmp(a, "--replace-all") == 0) {
                replace_all = true;
            } else {
                char msg[256];
                snprintf(msg, sizeof(msg), "unknown or incomplete flag '%s' for `edit_file`", a);
                fsop_emit_error(json_mode, "invalid_args", msg,
                                "valid flags: --path, --old, --new, --old-file, --new-file, --replace-all, --json, --help");
                return 2;
            }
        } else if (path == NULL) {
            path = a;
        } else {
            char msg[256];
            snprintf(msg, sizeof(msg), "unexpected extra argument '%s' for `edit_file`", a);
            fsop_emit_error(json_mode, "invalid_args", msg, NULL);
            return 2;
        }
    }

    if (path == NULL) {
        fsop_emit_error(json_mode, "invalid_args", "path is required for `edit_file`",
                        "usage: pf-fsop edit_file <path> --old <text> --new <text> [--replace-all]");
        return 2;
    }
    if ((old_arg == NULL && old_file == NULL) || (new_arg == NULL && new_file == NULL)) {
        fsop_emit_error(json_mode, "invalid_args", "both --old (or --old-file) and --new (or --new-file) are required",
                        "usage: pf-fsop edit_file <path> --old <text> --new <text> [--replace-all]");
        return 2;
    }

    pf_buf_t old_buf, new_buf;
    pf_buf_init(&old_buf);
    pf_buf_init(&new_buf);
    char errbuf[512];

    const char *old_text = old_arg;
    size_t old_len = old_arg ? strlen(old_arg) : 0;
    if (old_file != NULL) {
        if (fsop_read_file_all(old_file, &old_buf, false, errbuf, sizeof(errbuf)) != 0) {
            fsop_emit_error(json_mode, "io_error", errbuf, NULL);
            pf_buf_free(&old_buf);
            return 1;
        }
        old_text = old_buf.data ? old_buf.data : "";
        old_len = old_buf.len;
    }

    const char *new_text = new_arg;
    size_t new_len = new_arg ? strlen(new_arg) : 0;
    if (new_file != NULL) {
        if (fsop_read_file_all(new_file, &new_buf, false, errbuf, sizeof(errbuf)) != 0) {
            fsop_emit_error(json_mode, "io_error", errbuf, NULL);
            pf_buf_free(&old_buf);
            pf_buf_free(&new_buf);
            return 1;
        }
        new_text = new_buf.data ? new_buf.data : "";
        new_len = new_buf.len;
    }

    fsop_edit_hunk_t hunk = {
        .old_text = old_text,
        .old_len = old_len,
        .new_text = new_text,
        .new_len = new_len,
        .replace_all = replace_all,
    };
    fsop_edit_opts_t opts = {
        .path = path,
        .hunks = &hunk,
        .hunk_count = 1,
        .json_mode = json_mode,
    };
    int rc = fsop_edit_file(&opts);
    pf_buf_free(&old_buf);
    pf_buf_free(&new_buf);
    return rc;
}

static int cmd_search_files(int argc, char **argv, bool json_mode) {
    if (has_help_flag(argc, argv)) {
        print_subcommand_help("search_files");
        return 0;
    }
    json_mode = json_mode || has_json_flag(argc, argv);

    fsop_search_opts_t opts = {
        .pattern = NULL,
        .path = NULL,
        .glob_filter = NULL,
        .literal = false,
        .ignore_case = false,
        .context_lines = 0,
        .max_results = FSOP_DEFAULT_SEARCH_RESULTS,
        .max_bytes = FSOP_DEFAULT_SEARCH_BYTES,
        .json_mode = json_mode,
    };

    bool positional_only = false;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!positional_only && strcmp(a, "--") == 0) {
            positional_only = true;
            continue;
        }
        if (!positional_only && a[0] == '-') {
            if (strcmp(a, "--json") == 0) {
                opts.json_mode = true;
            } else if (strcmp(a, "--pattern") == 0 && i + 1 < argc) {
                opts.pattern = argv[++i];
            } else if (strcmp(a, "--path") == 0 && i + 1 < argc) {
                opts.path = argv[++i];
            } else if (strcmp(a, "--glob") == 0 && i + 1 < argc) {
                opts.glob_filter = argv[++i];
            } else if (strcmp(a, "--literal") == 0 || strcmp(a, "-F") == 0) {
                opts.literal = true;
            } else if (strcmp(a, "--ignore-case") == 0 || strcmp(a, "-i") == 0) {
                opts.ignore_case = true;
            } else if ((strcmp(a, "--context") == 0 || strcmp(a, "--context-lines") == 0 || strcmp(a, "-C") == 0) &&
                       i + 1 < argc) {
                int64_t v = 0;
                if (!parse_i64(argv[++i], &v) || v < 0 || v > FSOP_MAX_CONTEXT_LINES) {
                    fsop_emit_error(opts.json_mode, "invalid_args", "--context must be an integer between 0 and 5", NULL);
                    return 2;
                }
                opts.context_lines = (int)v;
            } else if (strcmp(a, "--max-results") == 0 && i + 1 < argc) {
                int64_t v = 0;
                if (!parse_i64(argv[++i], &v) || v < 1) {
                    fsop_emit_error(opts.json_mode, "invalid_args", "--max-results must be an integer >= 1", NULL);
                    return 2;
                }
                opts.max_results = (v > FSOP_MAX_SEARCH_RESULTS) ? FSOP_MAX_SEARCH_RESULTS : (int)v;
            } else if (strcmp(a, "--max-bytes") == 0 && i + 1 < argc) {
                int64_t v = 0;
                if (!parse_i64(argv[++i], &v) || v < 1) {
                    fsop_emit_error(opts.json_mode, "invalid_args", "--max-bytes must be an integer >= 1", NULL);
                    return 2;
                }
                opts.max_bytes = (size_t)v;
            } else {
                char msg[256];
                snprintf(msg, sizeof(msg), "unknown or incomplete flag '%s' for `search_files`", a);
                fsop_emit_error(opts.json_mode, "invalid_args", msg,
                                "valid flags: --pattern, --path, --glob, --literal/-F, --ignore-case/-i, --context/-C, --max-results, --max-bytes, --json, --help");
                return 2;
            }
        } else if (opts.pattern == NULL) {
            opts.pattern = a;
        } else {
            char msg[256];
            snprintf(msg, sizeof(msg), "unexpected extra argument '%s' for `search_files`", a);
            fsop_emit_error(opts.json_mode, "invalid_args", msg, NULL);
            return 2;
        }
    }

    return fsop_search_files(&opts);
}

static int cmd_glob_files(int argc, char **argv, bool json_mode) {
    if (has_help_flag(argc, argv)) {
        print_subcommand_help("glob_files");
        return 0;
    }
    json_mode = json_mode || has_json_flag(argc, argv);

    fsop_glob_opts_t opts = {
        .pattern = NULL,
        .path = NULL,
        .max_results = FSOP_DEFAULT_GLOB_RESULTS,
        .max_bytes = FSOP_DEFAULT_GLOB_BYTES,
        .json_mode = json_mode,
    };

    bool positional_only = false;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!positional_only && strcmp(a, "--") == 0) {
            positional_only = true;
            continue;
        }
        if (!positional_only && a[0] == '-') {
            if (strcmp(a, "--json") == 0) {
                opts.json_mode = true;
            } else if (strcmp(a, "--pattern") == 0 && i + 1 < argc) {
                opts.pattern = argv[++i];
            } else if (strcmp(a, "--path") == 0 && i + 1 < argc) {
                opts.path = argv[++i];
            } else if (strcmp(a, "--max-results") == 0 && i + 1 < argc) {
                int64_t v = 0;
                if (!parse_i64(argv[++i], &v) || v < 1) {
                    fsop_emit_error(opts.json_mode, "invalid_args", "--max-results must be an integer >= 1", NULL);
                    return 2;
                }
                opts.max_results = (v > FSOP_MAX_GLOB_RESULTS) ? FSOP_MAX_GLOB_RESULTS : (int)v;
            } else if (strcmp(a, "--max-bytes") == 0 && i + 1 < argc) {
                int64_t v = 0;
                if (!parse_i64(argv[++i], &v) || v < 1) {
                    fsop_emit_error(opts.json_mode, "invalid_args", "--max-bytes must be an integer >= 1", NULL);
                    return 2;
                }
                opts.max_bytes = (size_t)v;
            } else {
                char msg[256];
                snprintf(msg, sizeof(msg), "unknown or incomplete flag '%s' for `glob_files`", a);
                fsop_emit_error(opts.json_mode, "invalid_args", msg,
                                "valid flags: --pattern, --path, --max-results, --max-bytes, --json, --help");
                return 2;
            }
        } else if (opts.pattern == NULL) {
            opts.pattern = a;
        } else {
            char msg[256];
            snprintf(msg, sizeof(msg), "unexpected extra argument '%s' for `glob_files`", a);
            fsop_emit_error(opts.json_mode, "invalid_args", msg, NULL);
            return 2;
        }
    }

    return fsop_glob_files(&opts);
}

/* ---- Structured --json-stdin dispatch ---- */

static int run_json_stdin(void) {
    pf_buf_t raw;
    pf_buf_init(&raw);
    if (read_all_stdin(&raw) != 0) {
        pf_buf_free(&raw);
        fsop_emit_error(true, "io_error", "failed reading JSON from stdin", NULL);
        return 1;
    }

    char perr[256];
    pf_json_val_t *root = pf_json_parse(raw.data ? raw.data : "", raw.len, perr, sizeof(perr));
    pf_buf_free(&raw);
    if (root == NULL) {
        fsop_emit_error(true, "invalid_json", perr[0] ? perr : "invalid JSON", NULL);
        return 2;
    }

    const char *tool = NULL;
    const pf_json_val_t *args = NULL;

    if (root->type == PF_JSON_OBJECT) {
        tool = pf_json_as_str(pf_json_obj_get(root, "tool"), NULL);
        args = pf_json_obj_get(root, "args");
    } else if (root->type == PF_JSON_ARRAY && root->u.arr.count == 2) {
        tool = pf_json_as_str(root->u.arr.items[0], NULL);
        args = root->u.arr.items[1];
    }

    if (tool == NULL || args == NULL || args->type != PF_JSON_OBJECT) {
        pf_json_free(root);
        fsop_emit_error(true, "invalid_args",
                        "JSON stdin must be {\"tool\":...,\"args\":{...}} or [\"tool\",{...}]", NULL);
        return 2;
    }

    int rc = 2;
    if (strcmp(tool, "read_file") == 0) {
        fsop_read_opts_t opts = {
            .path = pf_json_as_str(pf_json_obj_get(args, "path"), NULL),
            .start_line = 1,
            .end_line = 0,
            .limit = 0,
            .max_bytes = FSOP_DEFAULT_READ_BYTES,
            .json_mode = true,
        };
        int64_t v = 0;
        if (pf_json_as_int64(pf_json_obj_get(args, "start_line"), &v)) opts.start_line = v;
        else if (pf_json_as_int64(pf_json_obj_get(args, "offset"), &v)) opts.start_line = v;
        if (pf_json_as_int64(pf_json_obj_get(args, "end_line"), &v)) opts.end_line = v;
        if (pf_json_as_int64(pf_json_obj_get(args, "limit"), &v)) opts.limit = v;
        if (pf_json_as_int64(pf_json_obj_get(args, "max_bytes"), &v) && v > 0) opts.max_bytes = (size_t)v;
        rc = fsop_read_file(&opts);
    } else if (strcmp(tool, "write_file") == 0) {
        size_t clen = 0;
        const char *content = pf_json_as_str(pf_json_obj_get(args, "content"), &clen);
        const char *path = pf_json_as_str(pf_json_obj_get(args, "path"), NULL);
        if (content == NULL) {
            fsop_emit_error(true, "invalid_args", "write_file requires string 'content'", NULL);
            rc = 2;
        } else {
            bool create_parents = true;
            pf_json_as_bool(pf_json_obj_get(args, "create_parents"), &create_parents);
            fsop_write_opts_t opts = {
                .path = path,
                .content = content,
                .content_len = clen,
                .create_parents = create_parents,
                .json_mode = true,
            };
            rc = fsop_write_file(&opts);
        }
    } else if (strcmp(tool, "edit_file") == 0) {
        const char *path = pf_json_as_str(pf_json_obj_get(args, "path"), NULL);
        bool default_replace_all = false;
        pf_json_as_bool(pf_json_obj_get(args, "replace_all"), &default_replace_all);

        const pf_json_val_t *edits_arr = pf_json_obj_get(args, "edits");
        if (edits_arr != NULL && edits_arr->type == PF_JSON_ARRAY && edits_arr->u.arr.count > 0) {
            size_t n = edits_arr->u.arr.count;
            fsop_edit_hunk_t *hunks = calloc(n, sizeof(*hunks));
            if (hunks == NULL) {
                fsop_emit_error(true, "oom", "out of memory", NULL);
                rc = 1;
            } else {
                bool valid = true;
                for (size_t i = 0; i < n; i++) {
                    const pf_json_val_t *item = edits_arr->u.arr.items[i];
                    if (item == NULL || item->type != PF_JSON_OBJECT) {
                        valid = false;
                        break;
                    }
                    hunks[i].old_text = pf_json_as_str(pf_json_obj_get(item, "old"), &hunks[i].old_len);
                    hunks[i].new_text = pf_json_as_str(pf_json_obj_get(item, "new"), &hunks[i].new_len);
                    hunks[i].replace_all = default_replace_all;
                    pf_json_as_bool(pf_json_obj_get(item, "replace_all"), &hunks[i].replace_all);
                    if (hunks[i].old_text == NULL || hunks[i].new_text == NULL) {
                        valid = false;
                        break;
                    }
                }
                if (!valid) {
                    fsop_emit_error(true, "invalid_args", "each entry in 'edits' requires string 'old' and 'new'", NULL);
                    rc = 2;
                } else {
                    fsop_edit_opts_t opts = {
                        .path = path,
                        .hunks = hunks,
                        .hunk_count = n,
                        .json_mode = true,
                    };
                    rc = fsop_edit_file(&opts);
                }
                free(hunks);
            }
        } else {
            size_t olen = 0, nlen = 0;
            const char *old_s = pf_json_as_str(pf_json_obj_get(args, "old"), &olen);
            const char *new_s = pf_json_as_str(pf_json_obj_get(args, "new"), &nlen);
            if (old_s == NULL || new_s == NULL) {
                fsop_emit_error(true, "invalid_args", "edit_file requires ('old','new') or non-empty 'edits'", NULL);
                rc = 2;
            } else {
                fsop_edit_hunk_t hunk = {
                    .old_text = old_s,
                    .old_len = olen,
                    .new_text = new_s,
                    .new_len = nlen,
                    .replace_all = default_replace_all,
                };
                fsop_edit_opts_t opts = {
                    .path = path,
                    .hunks = &hunk,
                    .hunk_count = 1,
                    .json_mode = true,
                };
                rc = fsop_edit_file(&opts);
            }
        }
    } else if (strcmp(tool, "search_files") == 0) {
        fsop_search_opts_t opts = {
            .pattern = pf_json_as_str(pf_json_obj_get(args, "pattern"), NULL),
            .path = pf_json_as_str(pf_json_obj_get(args, "path"), NULL),
            .glob_filter = pf_json_as_str(pf_json_obj_get(args, "glob"), NULL),
            .literal = false,
            .ignore_case = false,
            .context_lines = 0,
            .max_results = FSOP_DEFAULT_SEARCH_RESULTS,
            .max_bytes = FSOP_DEFAULT_SEARCH_BYTES,
            .json_mode = true,
        };
        pf_json_as_bool(pf_json_obj_get(args, "literal"), &opts.literal);
        pf_json_as_bool(pf_json_obj_get(args, "ignore_case"), &opts.ignore_case);
        int64_t v = 0;
        if (pf_json_as_int64(pf_json_obj_get(args, "context_lines"), &v)) opts.context_lines = (int)v;
        if (pf_json_as_int64(pf_json_obj_get(args, "max_results"), &v)) opts.max_results = (int)v;
        if (pf_json_as_int64(pf_json_obj_get(args, "max_bytes"), &v) && v > 0) opts.max_bytes = (size_t)v;
        rc = fsop_search_files(&opts);
    } else if (strcmp(tool, "glob_files") == 0) {
        fsop_glob_opts_t opts = {
            .pattern = pf_json_as_str(pf_json_obj_get(args, "pattern"), NULL),
            .path = pf_json_as_str(pf_json_obj_get(args, "path"), NULL),
            .max_results = FSOP_DEFAULT_GLOB_RESULTS,
            .max_bytes = FSOP_DEFAULT_GLOB_BYTES,
            .json_mode = true,
        };
        int64_t v = 0;
        if (pf_json_as_int64(pf_json_obj_get(args, "max_results"), &v)) opts.max_results = (int)v;
        if (pf_json_as_int64(pf_json_obj_get(args, "max_bytes"), &v) && v > 0) opts.max_bytes = (size_t)v;
        rc = fsop_glob_files(&opts);
    } else {
        char msg[256];
        snprintf(msg, sizeof(msg), "unknown tool '%s'", tool);
        fsop_emit_error(true, "invalid_args", msg,
                        "valid tools: read_file, write_file, edit_file, search_files, glob_files");
        rc = 2;
    }

    pf_json_free(root);
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 2 &&
        (strcmp(argv[1], "-v") == 0 || strcmp(argv[1], "-V") == 0 || strcmp(argv[1], "--version") == 0)) {
        const char ver[] = PF_TOOLCHAIN_VERSION "\n";
        (void)pf_write_all(STDOUT_FILENO, ver, sizeof(ver) - 1);
        return 0;
    }

    if (argc < 2) {
        print_top_help();
        return 0;
    }

    bool json_mode = false;
    const char *reap_token = NULL;
    int idx = 1;
    while (idx < argc && argv[idx][0] == '-') {
        if (strcmp(argv[idx], "--json") == 0) {
            json_mode = true;
            idx++;
        } else if (strcmp(argv[idx], "--json-stdin") == 0) {
            return run_json_stdin();
        } else if (strcmp(argv[idx], "--reap-token") == 0) {
            if (idx + 1 >= argc) {
                fsop_emit_error(json_mode, "invalid_args", "--reap-token requires a token value",
                                "usage: pf-fsop [--json] --reap-token <token>");
                return 2;
            }
            reap_token = argv[idx + 1];
            idx += 2;
        } else if (strncmp(argv[idx], "--reap-token=", 13) == 0) {
            reap_token = argv[idx] + 13;
            idx++;
        } else if (strcmp(argv[idx], "-h") == 0 || strcmp(argv[idx], "--help") == 0) {
            print_top_help();
            return 0;
        } else {
            char msg[256];
            snprintf(msg, sizeof(msg), "unknown global flag '%s'", argv[idx]);
            fsop_emit_error(json_mode, "invalid_args", msg,
                            "valid global flags: --json, --json-stdin, --reap-token, --help, --version; subcommands: read_file, write_file, edit_file, search_files, glob_files");
            return 2;
        }
    }

    if (reap_token != NULL) {
        if (idx < argc) {
            fsop_emit_error(json_mode, "invalid_args", "unexpected extra arguments after --reap-token",
                            "usage: pf-fsop [--json] --reap-token <token>");
            return 2;
        }
        return fsop_reap_token(reap_token, json_mode);
    }

    if (idx >= argc) {
        print_top_help();
        return 0;
    }

    const char *subcmd = argv[idx];
    int sub_argc = argc - idx - 1;
    char **sub_argv = argv + idx + 1;

    if (strcmp(subcmd, "read_file") == 0) {
        return cmd_read_file(sub_argc, sub_argv, json_mode);
    }
    if (strcmp(subcmd, "write_file") == 0) {
        return cmd_write_file(sub_argc, sub_argv, json_mode);
    }
    if (strcmp(subcmd, "edit_file") == 0) {
        return cmd_edit_file(sub_argc, sub_argv, json_mode);
    }
    if (strcmp(subcmd, "search_files") == 0) {
        return cmd_search_files(sub_argc, sub_argv, json_mode);
    }
    if (strcmp(subcmd, "glob_files") == 0) {
        return cmd_glob_files(sub_argc, sub_argv, json_mode);
    }

    char msg[256];
    snprintf(msg, sizeof(msg), "unknown subcommand '%s'", subcmd);
    fsop_emit_error(json_mode, "invalid_args", msg,
                    "valid subcommands: read_file, write_file, edit_file, search_files, glob_files");
    return 2;
}
