#include "fsop.h"

#include "../common/pf_json.h"
#include "../common/pf_rpc.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <regex.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    char **items;
    size_t count;
    size_t cap;
} str_list_t;

static void str_list_init(str_list_t *l) {
    l->items = NULL;
    l->count = 0;
    l->cap = 0;
}

static void str_list_free(str_list_t *l) {
    for (size_t i = 0; i < l->count; i++) {
        free(l->items[i]);
    }
    free(l->items);
    l->items = NULL;
    l->count = 0;
    l->cap = 0;
}

static int str_list_push_dup(str_list_t *l, const char *s) {
    if (l->count == l->cap) {
        size_t new_cap = l->cap ? l->cap * 2 : 16;
        char **grown = realloc(l->items, new_cap * sizeof(*grown));
        if (grown == NULL) {
            return -1;
        }
        l->items = grown;
        l->cap = new_cap;
    }
    char *copy = strdup(s);
    if (copy == NULL) {
        return -1;
    }
    l->items[l->count++] = copy;
    return 0;
}

static int cmp_cstr_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static void str_list_sort(str_list_t *l) {
    if (l->count > 1) {
        qsort(l->items, l->count, sizeof(l->items[0]), cmp_cstr_ptr);
    }
}

static char *join_path(const char *a, const char *b) {
    if (a == NULL || a[0] == '\0' || strcmp(a, ".") == 0) {
        return strdup(b);
    }
    size_t alen = strlen(a);
    while (alen > 1 && a[alen - 1] == '/') {
        alen--;
    }
    bool need_slash = (a[alen - 1] != '/');
    size_t blen = strlen(b);
    char *out = malloc(alen + (need_slash ? 1 : 0) + blen + 1);
    if (out == NULL) return NULL;
    memcpy(out, a, alen);
    size_t pos = alen;
    if (need_slash) out[pos++] = '/';
    memcpy(out + pos, b, blen + 1);
    return out;
}

/* ---- search_files ---- */

typedef struct {
    const fsop_search_opts_t *opts;
    bool use_regex;
    regex_t rx;
    const char *display_prefix; /* "" when base is ".", else normalized base */
    pf_buf_t hits;
    int matches;
    bool truncated;
    char *prev_rel;
    size_t prev_lineno;
} search_ctx_t;

static bool search_line_matches(const search_ctx_t *ctx, const char *line) {
    if (ctx->use_regex) {
        return regexec(&ctx->rx, line, 0, NULL, 0) == 0;
    }
    if (ctx->opts->ignore_case) {
        return strcasestr(line, ctx->opts->pattern) != NULL;
    }
    return strstr(line, ctx->opts->pattern) != NULL;
}

/* Returns: 0 = appended, 1 = truncated/stop, 2 = appended first truncated line & stop */
static int search_append_line(search_ctx_t *ctx, const char *display_path,
                              size_t lineno, char sep, const char *line_text) {
    pf_buf_t entry;
    pf_buf_init(&entry);
    if (ctx->opts->context_lines > 0 && ctx->prev_rel != NULL &&
        (strcmp(ctx->prev_rel, display_path) != 0 || lineno > ctx->prev_lineno + 1)) {
        pf_buf_append_cstr(&entry, "--\n");
    }
    pf_buf_appendf(&entry, "%s%c%zu%c%s\n", display_path, sep, lineno, sep, line_text);

    size_t limit = ctx->opts->max_bytes > 0 ? ctx->opts->max_bytes : FSOP_DEFAULT_SEARCH_BYTES;
    if (ctx->hits.len + entry.len > limit) {
        if (ctx->hits.len == 0) {
            pf_buf_append(&ctx->hits, entry.data, limit < entry.len ? limit : entry.len);
            free(ctx->prev_rel);
            ctx->prev_rel = strdup(display_path);
            ctx->prev_lineno = lineno;
            ctx->truncated = true;
            pf_buf_free(&entry);
            return 2;
        }
        ctx->truncated = true;
        pf_buf_free(&entry);
        return 1;
    }

    pf_buf_append(&ctx->hits, entry.data, entry.len);
    free(ctx->prev_rel);
    ctx->prev_rel = strdup(display_path);
    ctx->prev_lineno = lineno;
    pf_buf_free(&entry);
    return 0;
}

static void search_one_file(search_ctx_t *ctx, const char *fs_path, const char *display_path) {
    if (ctx->truncated) return;

    pf_buf_t content;
    pf_buf_init(&content);
    char errbuf[256];
    int rrc = fsop_read_file_all(fs_path, &content, true, errbuf, sizeof(errbuf));
    if (rrc != 0) {
        pf_buf_free(&content);
        return;
    }
    if (content.len == 0) {
        pf_buf_free(&content);
        return;
    }
    /* Skip files with NUL byte anywhere */
    if (memchr(content.data, '\0', content.len) != NULL) {
        pf_buf_free(&content);
        return;
    }

    /* Split content into lines in-place */
    size_t line_cap = 64;
    size_t line_count = 0;
    char **lines = malloc(line_cap * sizeof(*lines));
    if (lines == NULL) {
        pf_buf_free(&content);
        return;
    }

    size_t pos = 0;
    while (pos < content.len) {
        char *start = content.data + pos;
        char *nl = memchr(start, '\n', content.len - pos);
        size_t len = nl != NULL ? (size_t)(nl - start) : (content.len - pos);
        size_t next_pos = nl != NULL ? (size_t)(nl - content.data) + 1 : content.len;
        if (len > 0 && start[len - 1] == '\r') {
            start[len - 1] = '\0';
        }
        if (nl != NULL) {
            *nl = '\0';
        }
        if (line_count == line_cap) {
            size_t new_cap = line_cap * 2;
            char **grown = realloc(lines, new_cap * sizeof(*grown));
            if (grown == NULL) break;
            lines = grown;
            line_cap = new_cap;
        }
        lines[line_count++] = start;
        pos = next_pos;
    }

    int ctx_n = ctx->opts->context_lines;
    if (ctx_n == 0) {
        for (size_t i = 0; i < line_count; i++) {
            if (search_line_matches(ctx, lines[i])) {
                if (ctx->matches >= ctx->opts->max_results) {
                    ctx->truncated = true;
                    break;
                }
                int rc = search_append_line(ctx, display_path, i + 1, ':', lines[i]);
                if (rc == 0 || rc == 2) {
                    ctx->matches++;
                }
                if (rc != 0) {
                    break;
                }
            }
        }
    } else {
        size_t *matched = NULL;
        size_t matched_count = 0;
        size_t matched_cap = 0;

        for (size_t i = 0; i < line_count; i++) {
            if (search_line_matches(ctx, lines[i])) {
                if (matched_count == matched_cap) {
                    size_t new_cap = matched_cap ? matched_cap * 2 : 16;
                    size_t *grown = realloc(matched, new_cap * sizeof(*grown));
                    if (grown == NULL) break;
                    matched = grown;
                    matched_cap = new_cap;
                }
                matched[matched_count++] = i;
            }
        }

        if (matched_count > 0) {
            int remaining = ctx->opts->max_results - ctx->matches;
            size_t accepted = matched_count;
            bool hit_cap = false;
            size_t next_dropped = line_count;
            if ((int)matched_count > remaining) {
                accepted = remaining > 0 ? (size_t)remaining : 0;
                next_dropped = matched[accepted];
                hit_cap = true;
            }

            if (accepted == 0) {
                ctx->truncated = true;
            } else {
                /* Build merged inclusive [lo, hi] context ranges */
                typedef struct { size_t lo; size_t hi; } range_t;
                range_t *ranges = malloc(accepted * sizeof(*ranges));
                bool *is_match_map = calloc(line_count, sizeof(bool));
                if (ranges != NULL && is_match_map != NULL) {
                    size_t range_count = 0;
                    for (size_t k = 0; k < accepted; k++) {
                        size_t idx = matched[k];
                        is_match_map[idx] = true;
                        size_t lo = idx > (size_t)ctx_n ? idx - (size_t)ctx_n : 0;
                        size_t hi = idx + (size_t)ctx_n < line_count ? idx + (size_t)ctx_n : line_count - 1;
                        if (hit_cap && hi >= next_dropped) {
                            hi = next_dropped > 0 ? next_dropped - 1 : 0;
                        }
                        if (range_count > 0 && lo <= ranges[range_count - 1].hi + 1) {
                            if (hi > ranges[range_count - 1].hi) {
                                ranges[range_count - 1].hi = hi;
                            }
                        } else {
                            ranges[range_count].lo = lo;
                            ranges[range_count].hi = hi;
                            range_count++;
                        }
                    }

                    for (size_t r = 0; r < range_count && !ctx->truncated; r++) {
                        for (size_t idx = ranges[r].lo; idx <= ranges[r].hi; idx++) {
                            bool is_m = is_match_map[idx];
                            int rc = search_append_line(ctx, display_path, idx + 1,
                                                        is_m ? ':' : '-', lines[idx]);
                            if ((rc == 0 || rc == 2) && is_m) {
                                ctx->matches++;
                            }
                            if (rc != 0) {
                                break;
                            }
                        }
                    }
                    if (hit_cap) {
                        ctx->truncated = true;
                    }
                }
                free(ranges);
                free(is_match_map);
            }
        }
        free(matched);
    }

    free(lines);
    pf_buf_free(&content);
}

#define FSOP_MAX_WALK_DEPTH 128

static void search_walk_dir(search_ctx_t *ctx, const char *dir_fs_path, const char *rel_dir, int depth) {
    if (ctx->truncated || depth > FSOP_MAX_WALK_DEPTH) return;

    DIR *dp = opendir(dir_fs_path);
    if (dp == NULL) return;

    str_list_t dirs;
    str_list_t files;
    str_list_init(&dirs);
    str_list_init(&files);

    struct dirent *ent;
    while ((ent = readdir(dp)) != NULL) {
        const char *name = ent->d_name;
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;

        char *child_fs = join_path(dir_fs_path, name);
        if (child_fs == NULL) continue;

        struct stat st;
        if (lstat(child_fs, &st) != 0) {
            free(child_fs);
            continue;
        }
        if (S_ISLNK(st.st_mode)) {
            if (!fsop_resolve_whitelisted_shared_symlink(child_fs, NULL, 0) ||
                stat(child_fs, &st) != 0) {
                free(child_fs);
                continue;
            }
        }
        if (S_ISDIR(st.st_mode)) {
            if (!fsop_is_skip_dir(name)) {
                str_list_push_dup(&dirs, name);
            }
        } else if (S_ISREG(st.st_mode)) {
            str_list_push_dup(&files, name);
        }
        free(child_fs);
    }
    closedir(dp);

    str_list_sort(&dirs);
    str_list_sort(&files);

    /* Match os.walk order: files in current dir, then sorted subdirs */
    for (size_t i = 0; i < files.count && !ctx->truncated; i++) {
        char *rel = join_path(rel_dir, files.items[i]);
        char *fs_path = join_path(dir_fs_path, files.items[i]);
        if (rel != NULL && fs_path != NULL) {
            bool ok = true;
            if (ctx->opts->glob_filter != NULL && ctx->opts->glob_filter[0] != '\0') {
                ok = fsop_glob_match(ctx->opts->glob_filter, rel, true);
            }
            if (ok) {
                char *disp = join_path(ctx->display_prefix, rel);
                if (disp != NULL) {
                    search_one_file(ctx, fs_path, disp);
                    free(disp);
                }
            }
        }
        free(rel);
        free(fs_path);
    }

    for (size_t i = 0; i < dirs.count && !ctx->truncated; i++) {
        char *child_rel = join_path(rel_dir, dirs.items[i]);
        char *child_fs = join_path(dir_fs_path, dirs.items[i]);
        if (child_rel != NULL && child_fs != NULL) {
            search_walk_dir(ctx, child_fs, child_rel, depth + 1);
        }
        free(child_rel);
        free(child_fs);
    }

    str_list_free(&dirs);
    str_list_free(&files);
}

int fsop_search_files(const fsop_search_opts_t *opts) {
    if (opts->pattern == NULL || opts->pattern[0] == '\0') {
        fsop_emit_error(opts->json_mode, "invalid_args", "pattern must be non-empty",
                        "usage: pf-fsop search_files <pattern> [--path DIR] [--glob PAT] [--literal] [--ignore-case] [--context N]");
        return 2;
    }
    if (opts->context_lines < 0 || opts->context_lines > FSOP_MAX_CONTEXT_LINES) {
        fsop_emit_error(opts->json_mode, "invalid_args", "context_lines must be between 0 and 5", NULL);
        return 2;
    }
    int max_results = opts->max_results > 0 ? opts->max_results : FSOP_DEFAULT_SEARCH_RESULTS;
    if (max_results > FSOP_MAX_SEARCH_RESULTS) {
        max_results = FSOP_MAX_SEARCH_RESULTS;
    }

    const char *target = (opts->path != NULL && opts->path[0] != '\0') ? opts->path : ".";
    struct stat st;
    if (stat(target, &st) != 0) {
        char msg[512];
        snprintf(msg, sizeof(msg), "path not found '%s': %s", target, strerror(errno));
        fsop_emit_error(opts->json_mode, "not_found", msg, NULL);
        return 1;
    }

    fsop_search_opts_t eff_opts = *opts;
    eff_opts.max_results = max_results;

    search_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.opts = &eff_opts;
    ctx.use_regex = !opts->literal;
    pf_buf_init(&ctx.hits);

    if (ctx.use_regex) {
        int cflags = REG_EXTENDED | REG_NOSUB | (opts->ignore_case ? REG_ICASE : 0);
        int rc = regcomp(&ctx.rx, opts->pattern, cflags);
        if (rc != 0) {
            char rerr[256];
            regerror(rc, &ctx.rx, rerr, sizeof(rerr));
            char msg[384];
            snprintf(msg, sizeof(msg), "invalid regex pattern '%s': %s", opts->pattern, rerr);
            fsop_emit_error(opts->json_mode, "invalid_regex", msg,
                            "pass --literal (-F) to search for a fixed substring");
            pf_buf_free(&ctx.hits);
            return 2;
        }
    }

    if (S_ISREG(st.st_mode)) {
        bool ok = true;
        if (opts->glob_filter != NULL && opts->glob_filter[0] != '\0') {
            ok = fsop_glob_match(opts->glob_filter, target, true);
        }
        if (ok) {
            search_one_file(&ctx, target, target);
        }
    } else if (S_ISDIR(st.st_mode)) {
        ctx.display_prefix = (strcmp(target, ".") == 0) ? "" : target;
        search_walk_dir(&ctx, target, "", 0);
    } else {
        if (ctx.use_regex) regfree(&ctx.rx);
        pf_buf_free(&ctx.hits);
        fsop_emit_error(opts->json_mode, "invalid_args", "search path must be a regular file or directory", NULL);
        return 1;
    }

    if (ctx.use_regex) {
        regfree(&ctx.rx);
    }
    free(ctx.prev_rel);

    pf_buf_t resp;
    pf_buf_init(&resp);
    if (opts->json_mode) {
        pf_buf_append_cstr(&resp, "{\"output\":");
        pf_json_append_string(&resp, ctx.hits.data ? ctx.hits.data : "", ctx.hits.len);
        pf_buf_append_cstr(&resp, ",\"matches\":");
        pf_json_append_int64(&resp, ctx.matches);
        pf_buf_append_cstr(&resp, ",\"truncated\":");
        pf_json_append_bool(&resp, ctx.truncated);
        pf_buf_append_cstr(&resp, ",\"bytes\":");
        if (ctx.truncated) {
            pf_buf_append_cstr(&resp, "null");
        } else {
            pf_json_append_uint64(&resp, (uint64_t)ctx.hits.len);
        }
        pf_buf_append_cstr(&resp, "}\n");
    } else {
        if (ctx.matches == 0) {
            pf_buf_append_cstr(&resp, "matches: 0 matches found\n");
        } else {
            pf_buf_appendf(&resp, "matches: %d%s\n", ctx.matches, ctx.truncated ? " (truncated)" : "");
            if (ctx.hits.data != NULL && ctx.hits.len > 0) {
                pf_buf_append(&resp, ctx.hits.data, ctx.hits.len);
                if (ctx.hits.data[ctx.hits.len - 1] != '\n') {
                    pf_buf_append_char(&resp, '\n');
                }
            }
            if (ctx.truncated) {
                pf_buf_append_cstr(&resp, "help: Narrow with --path, --glob, or increase --max-results\n");
            }
        }
    }

    if (resp.data != NULL && resp.len > 0) {
        (void)pf_write_all(STDOUT_FILENO, resp.data, resp.len);
    }
    pf_buf_free(&resp);
    pf_buf_free(&ctx.hits);
    return 0;
}

/* ---- glob_files ---- */

typedef struct {
    const char *pattern;
    const char *display_prefix;
    bool dir_only;
    str_list_t matches;
} glob_ctx_t;

static void glob_walk_dir(glob_ctx_t *ctx, const char *dir_fs_path, const char *rel_dir, int depth) {
    if (depth > FSOP_MAX_WALK_DEPTH) return;

    DIR *dp = opendir(dir_fs_path);
    if (dp == NULL) return;

    str_list_t dirs;
    str_list_t files;
    str_list_init(&dirs);
    str_list_init(&files);

    struct dirent *ent;
    while ((ent = readdir(dp)) != NULL) {
        const char *name = ent->d_name;
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;

        char *child_fs = join_path(dir_fs_path, name);
        if (child_fs == NULL) continue;

        struct stat st;
        if (lstat(child_fs, &st) != 0) {
            free(child_fs);
            continue;
        }
        bool from_shared_lnk = false;
        if (S_ISLNK(st.st_mode)) {
            if (!fsop_resolve_whitelisted_shared_symlink(child_fs, NULL, 0) ||
                stat(child_fs, &st) != 0) {
                free(child_fs);
                continue;
            }
            from_shared_lnk = true;
        }
        if (S_ISDIR(st.st_mode)) {
            if (!fsop_is_skip_dir(name)) {
                str_list_push_dup(&dirs, name);
            }
        } else if (!from_shared_lnk || S_ISREG(st.st_mode)) {
            str_list_push_dup(&files, name);
        }
        free(child_fs);
    }
    closedir(dp);

    str_list_sort(&dirs);
    str_list_sort(&files);

    for (size_t i = 0; i < dirs.count; i++) {
        char *child_rel = join_path(rel_dir, dirs.items[i]);
        char *child_fs = join_path(dir_fs_path, dirs.items[i]);
        if (child_rel != NULL && child_fs != NULL) {
            if (fsop_glob_match(ctx->pattern, child_rel, false)) {
                char *disp = join_path(ctx->display_prefix, child_rel);
                if (disp != NULL) {
                    str_list_push_dup(&ctx->matches, disp);
                    free(disp);
                }
            }
            glob_walk_dir(ctx, child_fs, child_rel, depth + 1);
        }
        free(child_rel);
        free(child_fs);
    }

    if (!ctx->dir_only) {
        for (size_t i = 0; i < files.count; i++) {
            char *child_rel = join_path(rel_dir, files.items[i]);
            if (child_rel != NULL) {
                if (fsop_glob_match(ctx->pattern, child_rel, false)) {
                    char *disp = join_path(ctx->display_prefix, child_rel);
                    if (disp != NULL) {
                        str_list_push_dup(&ctx->matches, disp);
                        free(disp);
                    }
                }
                free(child_rel);
            }
        }
    }

    str_list_free(&dirs);
    str_list_free(&files);
}

int fsop_glob_files(const fsop_glob_opts_t *opts) {
    if (opts->pattern == NULL || opts->pattern[0] == '\0') {
        fsop_emit_error(opts->json_mode, "invalid_args", "pattern must be non-empty",
                        "usage: pf-fsop glob_files <pattern> [--path DIR] [--max-results N]");
        return 2;
    }

    int max_results = opts->max_results > 0 ? opts->max_results : FSOP_DEFAULT_GLOB_RESULTS;
    if (max_results > FSOP_MAX_GLOB_RESULTS) {
        max_results = FSOP_MAX_GLOB_RESULTS;
    }
    size_t max_bytes = opts->max_bytes > 0 ? opts->max_bytes : FSOP_DEFAULT_GLOB_BYTES;

    const char *base = (opts->path != NULL && opts->path[0] != '\0') ? opts->path : ".";
    struct stat st;
    if (stat(base, &st) != 0) {
        char msg[512];
        snprintf(msg, sizeof(msg), "path not found '%s': %s", base, strerror(errno));
        fsop_emit_error(opts->json_mode, "not_found", msg, NULL);
        return 1;
    }
    if (!S_ISDIR(st.st_mode)) {
        fsop_emit_error(opts->json_mode, "invalid_args", "glob_files --path must be a directory", NULL);
        return 2;
    }

    size_t plen = strlen(opts->pattern);
    bool dir_only = (plen > 0 && opts->pattern[plen - 1] == '/');
    char *clean_pat = strdup(opts->pattern);
    if (clean_pat == NULL) {
        fsop_emit_error(opts->json_mode, "oom", "out of memory", NULL);
        return 1;
    }
    while (plen > 0 && clean_pat[plen - 1] == '/') {
        clean_pat[--plen] = '\0';
    }
    if (plen == 0) {
        free(clean_pat);
        fsop_emit_error(opts->json_mode, "invalid_args", "pattern must be non-empty", NULL);
        return 2;
    }

    glob_ctx_t ctx;
    ctx.pattern = clean_pat;
    ctx.display_prefix = (strcmp(base, ".") == 0) ? "" : base;
    ctx.dir_only = dir_only;
    str_list_init(&ctx.matches);

    glob_walk_dir(&ctx, base, "", 0);
    free(clean_pat);

    str_list_sort(&ctx.matches);

    size_t total_matches = ctx.matches.count;
    size_t shown_count = 0;
    bool truncated = false;
    pf_buf_t out_lines;
    pf_buf_init(&out_lines);

    for (size_t i = 0; i < total_matches; i++) {
        if ((int)shown_count >= max_results) {
            truncated = true;
            break;
        }
        const char *m = ctx.matches.items[i];
        size_t mlen = strlen(m);
        if (out_lines.len + mlen + 1 > max_bytes) {
            if (out_lines.len == 0) {
                pf_buf_t one;
                pf_buf_init(&one);
                pf_buf_append(&one, m, mlen);
                pf_buf_append_char(&one, '\n');
                if (one.data != NULL) {
                    pf_buf_append(&out_lines, one.data, max_bytes < one.len ? max_bytes : one.len);
                }
                pf_buf_free(&one);
                shown_count++;
            }
            truncated = true;
            break;
        }
        pf_buf_append(&out_lines, m, mlen);
        pf_buf_append_char(&out_lines, '\n');
        shown_count++;
    }
    str_list_free(&ctx.matches);

    pf_buf_t resp;
    pf_buf_init(&resp);
    if (opts->json_mode) {
        pf_buf_append_cstr(&resp, "{\"output\":");
        pf_json_append_string(&resp, out_lines.data ? out_lines.data : "", out_lines.len);
        pf_buf_append_cstr(&resp, ",\"count\":");
        pf_json_append_uint64(&resp, (uint64_t)shown_count);
        pf_buf_append_cstr(&resp, ",\"total_matches\":");
        pf_json_append_uint64(&resp, (uint64_t)total_matches);
        pf_buf_append_cstr(&resp, ",\"truncated\":");
        pf_json_append_bool(&resp, truncated);
        pf_buf_append_cstr(&resp, ",\"bytes\":");
        if (truncated) {
            pf_buf_append_cstr(&resp, "null");
        } else {
            pf_json_append_uint64(&resp, (uint64_t)out_lines.len);
        }
        pf_buf_append_cstr(&resp, "}\n");
    } else {
        if (total_matches == 0) {
            pf_buf_append_cstr(&resp, "files: 0 files matched\n");
        } else {
            pf_buf_appendf(&resp, "count: %zu of %zu total%s\n",
                           shown_count, total_matches, truncated ? " (truncated)" : "");
            if (out_lines.data != NULL && out_lines.len > 0) {
                pf_buf_append(&resp, out_lines.data, out_lines.len);
                if (out_lines.data[out_lines.len - 1] != '\n') {
                    pf_buf_append_char(&resp, '\n');
                }
            }
            if (truncated) {
                pf_buf_append_cstr(&resp, "help: Narrow pattern or pass --max-results <N>\n");
            }
        }
    }

    if (resp.data != NULL && resp.len > 0) {
        (void)pf_write_all(STDOUT_FILENO, resp.data, resp.len);
    }
    pf_buf_free(&resp);
    pf_buf_free(&out_lines);
    return 0;
}
