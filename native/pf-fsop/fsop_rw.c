#include "fsop.h"

#include "../common/pf_json.h"
#include "../common/pf_rpc.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- read_file ---- */

int fsop_read_file(const fsop_read_opts_t *opts) {
    if (opts->path == NULL || opts->path[0] == '\0') {
        fsop_emit_error(opts->json_mode, "invalid_args", "path is required",
                        "usage: pf-fsop read_file <path> [--start-line N] [--end-line M | --limit N]");
        return 2;
    }
    int64_t start_line = opts->start_line > 0 ? opts->start_line : 1;
    if (opts->start_line < 0) {
        fsop_emit_error(opts->json_mode, "invalid_args", "start_line must be >= 1", NULL);
        return 2;
    }
    if (opts->end_line > 0 && opts->limit > 0) {
        fsop_emit_error(opts->json_mode, "invalid_args", "cannot specify both --end-line and --limit", NULL);
        return 2;
    }
    if (opts->end_line > 0 && opts->end_line < start_line) {
        fsop_emit_error(opts->json_mode, "invalid_args", "end_line must be >= start_line", NULL);
        return 2;
    }
    if (opts->limit < 0) {
        fsop_emit_error(opts->json_mode, "invalid_args", "limit must be >= 1", NULL);
        return 2;
    }

    bool explicit_range = (opts->end_line > 0 || opts->limit > 0);
    int64_t target_end;
    if (opts->end_line > 0) {
        target_end = opts->end_line;
    } else if (opts->limit > 0) {
        target_end = start_line + opts->limit - 1;
    } else {
        target_end = start_line + FSOP_DEFAULT_READ_LINES - 1;
    }
    size_t max_bytes = opts->max_bytes > 0 ? opts->max_bytes : FSOP_DEFAULT_READ_BYTES;

    int fd = open(opts->path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        int err = errno;
        char msg[512];
        snprintf(msg, sizeof(msg), "cannot open '%s': %s", opts->path, strerror(err));
        const char *code = (err == ENOENT) ? "not_found" : (err == EACCES || err == EPERM) ? "permission_denied" : "io_error";
        fsop_emit_error(opts->json_mode, code, msg, NULL);
        return 1;
    }

    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISDIR(st.st_mode)) {
        close(fd);
        char msg[512];
        snprintf(msg, sizeof(msg), "'%s' is a directory", opts->path);
        fsop_emit_error(opts->json_mode, "is_directory", msg,
                        "use `pf-fsop glob_files '**/*' --path <dir>` to list directory contents");
        return 1;
    }

    pf_buf_t out_lines;
    pf_buf_init(&out_lines);
    pf_buf_t cur_line;
    pf_buf_init(&cur_line);

    uint8_t chunk[32768];
    uint64_t total_bytes = 0;
    size_t probed = 0;
    int64_t lineno = 0;
    int64_t actual_start = 0;
    int64_t actual_end = 0;
    bool hit_byte_limit = false;
    bool stop_capturing = false;
    bool line_in_progress = false;

    for (;;) {
        ssize_t r = read(fd, chunk, sizeof(chunk));
        if (r < 0) {
            if (errno == EINTR) continue;
            int err = errno;
            close(fd);
            pf_buf_free(&out_lines);
            pf_buf_free(&cur_line);
            char msg[512];
            snprintf(msg, sizeof(msg), "read failed for '%s': %s", opts->path, strerror(err));
            fsop_emit_error(opts->json_mode, "io_error", msg, NULL);
            return 1;
        }
        if (r == 0) {
            break;
        }

        if (probed < FSOP_BINARY_PROBE_BYTES) {
            size_t check_n = (size_t)r;
            if (probed + check_n > FSOP_BINARY_PROBE_BYTES) {
                check_n = FSOP_BINARY_PROBE_BYTES - probed;
            }
            if (memchr(chunk, '\0', check_n) != NULL) {
                close(fd);
                pf_buf_free(&out_lines);
                pf_buf_free(&cur_line);
                fsop_emit_error(opts->json_mode, "binary_file",
                                "binary file cannot be read as UTF-8 text", NULL);
                return 1;
            }
            probed += check_n;
        }
        total_bytes += (uint64_t)r;

        size_t pos = 0;
        while (pos < (size_t)r) {
            uint8_t *nl = memchr(chunk + pos, '\n', (size_t)r - pos);
            size_t seg_len = nl != NULL ? (size_t)(nl - (chunk + pos)) + 1 : ((size_t)r - pos);
            bool ended_line = (nl != NULL);

            if (!line_in_progress) {
                lineno++;
                line_in_progress = true;
            }

            if (!stop_capturing && lineno >= start_line && lineno <= target_end) {
                size_t cap_line = max_bytes + 64;
                if (cur_line.len < cap_line) {
                    size_t take = seg_len;
                    if (cur_line.len + take > cap_line) {
                        take = cap_line - cur_line.len;
                    }
                    if (pf_buf_append(&cur_line, chunk + pos, take) != 0) {
                        close(fd);
                        pf_buf_free(&out_lines);
                        pf_buf_free(&cur_line);
                        fsop_emit_error(opts->json_mode, "oom", "out of memory", NULL);
                        return 1;
                    }
                }
            }

            if (ended_line) {
                if (!stop_capturing && lineno >= start_line && lineno <= target_end) {
                    char prefix[32];
                    int plen = snprintf(prefix, sizeof(prefix), "%" PRId64 "\t", lineno);
                    size_t entry_len = (size_t)plen + cur_line.len;
                    if (out_lines.len + entry_len > max_bytes) {
                        if (out_lines.len == 0) {
                            /* Truncate oversized single line to max_bytes */
                            pf_buf_t one;
                            pf_buf_init(&one);
                            pf_buf_append(&one, prefix, (size_t)plen);
                            pf_buf_append(&one, cur_line.data, cur_line.len);
                            if (one.data != NULL) {
                                pf_buf_append(&out_lines, one.data, max_bytes < one.len ? max_bytes : one.len);
                            }
                            pf_buf_free(&one);
                            actual_start = lineno;
                            actual_end = lineno;
                        }
                        hit_byte_limit = true;
                        stop_capturing = true;
                    } else {
                        if (actual_start == 0) actual_start = lineno;
                        actual_end = lineno;
                        pf_buf_append(&out_lines, prefix, (size_t)plen);
                        pf_buf_append(&out_lines, cur_line.data, cur_line.len);
                    }
                    pf_buf_clear(&cur_line);
                } else if (lineno > target_end) {
                    stop_capturing = true;
                }
                line_in_progress = false;
            }

            pos += seg_len;
        }
    }
    close(fd);

    /* Handle final line without trailing newline */
    if (line_in_progress && !stop_capturing && lineno >= start_line && lineno <= target_end) {
        char prefix[32];
        int plen = snprintf(prefix, sizeof(prefix), "%" PRId64 "\t", lineno);
        size_t entry_len = (size_t)plen + cur_line.len;
        if (out_lines.len + entry_len > max_bytes) {
            if (out_lines.len == 0) {
                pf_buf_t one;
                pf_buf_init(&one);
                pf_buf_append(&one, prefix, (size_t)plen);
                pf_buf_append(&one, cur_line.data, cur_line.len);
                if (one.data != NULL) {
                    pf_buf_append(&out_lines, one.data, max_bytes < one.len ? max_bytes : one.len);
                }
                pf_buf_free(&one);
                actual_start = lineno;
                actual_end = lineno;
            }
            hit_byte_limit = true;
        } else {
            if (actual_start == 0) actual_start = lineno;
            actual_end = lineno;
            pf_buf_append(&out_lines, prefix, (size_t)plen);
            pf_buf_append(&out_lines, cur_line.data, cur_line.len);
        }
    }
    pf_buf_free(&cur_line);

    int64_t total_lines = lineno;
    bool has_more = (actual_end > 0 && actual_end < total_lines);
    bool truncated = hit_byte_limit || (!explicit_range && has_more);

    pf_buf_t resp;
    pf_buf_init(&resp);
    if (opts->json_mode) {
        pf_buf_append_cstr(&resp, "{\"path\":");
        pf_json_append_cstr(&resp, opts->path);
        pf_buf_append_cstr(&resp, ",\"output\":");
        pf_json_append_string(&resp, out_lines.data ? out_lines.data : "", out_lines.len);
        pf_buf_append_cstr(&resp, ",\"start_line\":");
        pf_json_append_int64(&resp, actual_start);
        pf_buf_append_cstr(&resp, ",\"end_line\":");
        pf_json_append_int64(&resp, actual_end);
        pf_buf_append_cstr(&resp, ",\"total_lines\":");
        pf_json_append_int64(&resp, total_lines);
        pf_buf_append_cstr(&resp, ",\"bytes\":");
        pf_json_append_uint64(&resp, total_bytes);
        pf_buf_append_cstr(&resp, ",\"truncated\":");
        pf_json_append_bool(&resp, truncated);
        pf_buf_append_cstr(&resp, ",\"has_more\":");
        pf_json_append_bool(&resp, has_more);
        pf_buf_append_cstr(&resp, "}\n");
    } else {
        pf_buf_appendf(&resp, "path: %s\n", opts->path);
        if (total_lines == 0) {
            pf_buf_appendf(&resp, "lines: 0 of 0 (%" PRIu64 " bytes, empty file)\n", total_bytes);
        } else if (actual_start == 0) {
            pf_buf_appendf(&resp, "lines: 0 shown of %" PRId64 " total (%" PRIu64 " bytes; start_line %" PRId64 " past EOF)\n",
                           total_lines, total_bytes, start_line);
        } else {
            pf_buf_appendf(&resp, "lines: %" PRId64 "-%" PRId64 " of %" PRId64 " (%" PRIu64 " bytes%s)\n---\n",
                           actual_start, actual_end, total_lines, total_bytes,
                           truncated ? ", truncated" : "");
            if (out_lines.data != NULL && out_lines.len > 0) {
                pf_buf_append(&resp, out_lines.data, out_lines.len);
                if (out_lines.data[out_lines.len - 1] != '\n') {
                    pf_buf_append_char(&resp, '\n');
                }
            }
            if (has_more) {
                pf_buf_appendf(&resp, "help: Run `pf-fsop read_file %s --start-line %" PRId64 "` for next lines\n",
                               opts->path, actual_end + 1);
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

/* ---- write_file ---- */

int fsop_write_file(const fsop_write_opts_t *opts) {
    if (opts->path == NULL || opts->path[0] == '\0') {
        fsop_emit_error(opts->json_mode, "invalid_args", "path is required",
                        "usage: pf-fsop write_file <path> --content <text> [--no-parents]");
        return 2;
    }

    char errbuf[512];
    if (fsop_atomic_write(opts->path, opts->content ? opts->content : "", opts->content_len,
                          opts->create_parents, errbuf, sizeof(errbuf)) != 0) {
        const char *code = (errno == EACCES || errno == EPERM || errno == EROFS) ? "permission_denied" : "io_error";
        fsop_emit_error(opts->json_mode, code, errbuf, NULL);
        return 1;
    }

    pf_buf_t resp;
    pf_buf_init(&resp);
    if (opts->json_mode) {
        pf_buf_append_cstr(&resp, "{\"path\":");
        pf_json_append_cstr(&resp, opts->path);
        pf_buf_append_cstr(&resp, ",\"bytes_written\":");
        pf_json_append_uint64(&resp, (uint64_t)opts->content_len);
        pf_buf_append_cstr(&resp, "}\n");
    } else {
        pf_buf_appendf(&resp, "written: %s (%zu bytes)\n", opts->path, opts->content_len);
    }
    if (resp.data != NULL && resp.len > 0) {
        (void)pf_write_all(STDOUT_FILENO, resp.data, resp.len);
    }
    pf_buf_free(&resp);
    return 0;
}

/* ---- edit_file ---- */

static size_t count_lines_in_buf(const char *data, size_t len) {
    if (len == 0) return 0;
    size_t lines = 0;
    for (size_t i = 0; i < len; i++) {
        if (data[i] == '\n') lines++;
    }
    if (data[len - 1] != '\n') lines++;
    return lines;
}

static size_t line_number_at_offset(const char *data, size_t offset) {
    size_t line = 1;
    for (size_t i = 0; i < offset; i++) {
        if (data[i] == '\n') line++;
    }
    return line;
}

static void build_closest_line_hint(const char *hay, size_t hay_len,
                                    const char *needle, size_t needle_len,
                                    pf_buf_t *hint_out) {
    /* Find first non-empty trimmed line of needle */
    size_t pos = 0;
    const char *probe = NULL;
    size_t probe_len = 0;
    while (pos < needle_len) {
        size_t nl = pos;
        while (nl < needle_len && needle[nl] != '\n') nl++;
        size_t s = pos;
        size_t e = nl;
        while (s < e && isspace((unsigned char)needle[s])) s++;
        while (e > s && isspace((unsigned char)needle[e - 1])) e--;
        if (e > s) {
            probe = needle + s;
            probe_len = e - s;
            break;
        }
        pos = nl < needle_len ? nl + 1 : needle_len;
    }
    if (probe == NULL || probe_len == 0) {
        return;
    }

    size_t hits[6];
    size_t hit_count = 0;
    size_t total_hits = 0;
    size_t lpos = 0;
    size_t lineno = 1;
    while (lpos < hay_len) {
        size_t nl = lpos;
        while (nl < hay_len && hay[nl] != '\n') nl++;
        if (nl - lpos >= probe_len && memmem(hay + lpos, nl - lpos, probe, probe_len) != NULL) {
            total_hits++;
            if (hit_count < 5) {
                hits[hit_count++] = lineno;
            }
        }
        lpos = nl < hay_len ? nl + 1 : hay_len;
        lineno++;
    }
    if (hit_count == 0) {
        return;
    }

    size_t sample_len = probe_len > 60 ? 60 : probe_len;
    pf_buf_append_cstr(hint_out, " Closest line(s) containing '");
    pf_buf_append(hint_out, probe, sample_len);
    pf_buf_append_cstr(hint_out, "': ");
    for (size_t i = 0; i < hit_count; i++) {
        if (i > 0) pf_buf_append_cstr(hint_out, ", ");
        pf_buf_appendf(hint_out, "%zu", hits[i]);
    }
    if (total_hits > hit_count) {
        pf_buf_append_cstr(hint_out, "...");
    }
    pf_buf_append_char(hint_out, '.');
}

int fsop_edit_file(const fsop_edit_opts_t *opts) {
    if (opts->path == NULL || opts->path[0] == '\0' || opts->hunks == NULL || opts->hunk_count == 0) {
        fsop_emit_error(opts->json_mode, "invalid_args", "path and at least one edit are required",
                        "usage: pf-fsop edit_file <path> --old <text> --new <text> [--replace-all]");
        return 2;
    }

    for (size_t i = 0; i < opts->hunk_count; i++) {
        if (opts->hunks[i].old_text == NULL || opts->hunks[i].old_len == 0) {
            fsop_emit_error(opts->json_mode, "invalid_args", "old text must be non-empty", NULL);
            return 2;
        }
    }

    pf_buf_t working;
    pf_buf_init(&working);
    char errbuf[512];
    int rrc = fsop_read_file_all(opts->path, &working, true, errbuf, sizeof(errbuf));
    if (rrc != 0) {
        pf_buf_free(&working);
        const char *code = (rrc == -2) ? "binary_file" :
                           (errno == ENOENT) ? "not_found" :
                           (errno == EACCES || errno == EPERM) ? "permission_denied" : "io_error";
        fsop_emit_error(opts->json_mode, code, errbuf, NULL);
        return 1;
    }

    size_t total_replacements = 0;
    bool multi = opts->hunk_count > 1;

    for (size_t h = 0; h < opts->hunk_count; h++) {
        const fsop_edit_hunk_t *hk = &opts->hunks[h];
        const char *base = working.data ? working.data : "";
        size_t base_len = working.len;

        /* Collect all non-overlapping match offsets */
        size_t *offsets = NULL;
        size_t match_count = 0;
        size_t match_cap = 0;

        size_t search_pos = 0;
        while (search_pos + hk->old_len <= base_len) {
            const char *found = memmem(base + search_pos, base_len - search_pos,
                                       hk->old_text, hk->old_len);
            if (found == NULL) {
                break;
            }
            size_t off = (size_t)(found - base);
            if (match_count == match_cap) {
                size_t new_cap = match_cap ? match_cap * 2 : 8;
                size_t *grown = realloc(offsets, new_cap * sizeof(*grown));
                if (grown == NULL) {
                    free(offsets);
                    pf_buf_free(&working);
                    fsop_emit_error(opts->json_mode, "oom", "out of memory", NULL);
                    return 1;
                }
                offsets = grown;
                match_cap = new_cap;
            }
            offsets[match_count++] = off;
            search_pos = off + hk->old_len;
        }

        if (match_count == 0) {
            free(offsets);
            size_t total_lines = count_lines_in_buf(base, base_len);
            pf_buf_t msg;
            pf_buf_init(&msg);
            if (multi) {
                pf_buf_appendf(&msg, "Edit #%zu: ", h + 1);
            }
            pf_buf_appendf(&msg, "old text not found in %s (%zu lines). "
                                 "Check exact indentation, whitespace, and newlines.",
                           opts->path, total_lines);
            build_closest_line_hint(base, base_len, hk->old_text, hk->old_len, &msg);

            pf_buf_t help;
            pf_buf_init(&help);
            pf_buf_appendf(&help, "Run `pf-fsop read_file %s` to inspect exact file contents", opts->path);

            fsop_emit_error(opts->json_mode, "not_found",
                            msg.data ? msg.data : "old text not found",
                            help.data);
            pf_buf_free(&msg);
            pf_buf_free(&help);
            pf_buf_free(&working);
            return 1;
        }

        if (match_count > 1 && !hk->replace_all) {
            pf_buf_t msg;
            pf_buf_init(&msg);
            if (multi) {
                pf_buf_appendf(&msg, "Edit #%zu: ", h + 1);
            }
            pf_buf_appendf(&msg, "old text matched %zu times in %s at lines ", match_count, opts->path);
            size_t shown = match_count < 20 ? match_count : 20;
            for (size_t i = 0; i < shown; i++) {
                if (i > 0) pf_buf_append_cstr(&msg, ", ");
                pf_buf_appendf(&msg, "%zu", line_number_at_offset(base, offsets[i]));
            }
            if (match_count > shown) {
                pf_buf_append_cstr(&msg, "...");
            }
            pf_buf_append_cstr(&msg, ". Include more surrounding context to make the match unique, or pass --replace-all.");

            if (opts->json_mode) {
                pf_buf_t jerr;
                pf_buf_init(&jerr);
                pf_buf_append_cstr(&jerr, "{\"error\":");
                pf_json_append_cstr(&jerr, msg.data ? msg.data : "ambiguous match");
                pf_buf_append_cstr(&jerr, ",\"error_code\":\"ambiguous\",\"match_count\":");
                pf_json_append_uint64(&jerr, (uint64_t)match_count);
                pf_buf_append_cstr(&jerr, ",\"match_lines\":[");
                for (size_t i = 0; i < shown; i++) {
                    if (i > 0) pf_buf_append_char(&jerr, ',');
                    pf_json_append_uint64(&jerr, (uint64_t)line_number_at_offset(base, offsets[i]));
                }
                pf_buf_append_cstr(&jerr, "]}\n");
                if (jerr.data != NULL) {
                    (void)pf_write_all(STDOUT_FILENO, jerr.data, jerr.len);
                }
                pf_buf_free(&jerr);
            } else {
                fsop_emit_error(false, "ambiguous",
                                msg.data ? msg.data : "ambiguous match",
                                "Provide more surrounding context or pass --replace-all");
            }
            pf_buf_free(&msg);
            free(offsets);
            pf_buf_free(&working);
            return 1;
        }

        /* Perform replacement into next_buf */
        pf_buf_t next_buf;
        pf_buf_init(&next_buf);
        size_t replace_n = hk->replace_all ? match_count : 1;
        size_t cursor = 0;
        for (size_t i = 0; i < replace_n; i++) {
            size_t off = offsets[i];
            if (off > cursor) {
                if (pf_buf_append(&next_buf, base + cursor, off - cursor) != 0) {
                    free(offsets);
                    pf_buf_free(&next_buf);
                    pf_buf_free(&working);
                    fsop_emit_error(opts->json_mode, "oom", "out of memory", NULL);
                    return 1;
                }
            }
            if (hk->new_len > 0) {
                if (pf_buf_append(&next_buf, hk->new_text, hk->new_len) != 0) {
                    free(offsets);
                    pf_buf_free(&next_buf);
                    pf_buf_free(&working);
                    fsop_emit_error(opts->json_mode, "oom", "out of memory", NULL);
                    return 1;
                }
            }
            cursor = off + hk->old_len;
        }
        if (cursor < base_len) {
            if (pf_buf_append(&next_buf, base + cursor, base_len - cursor) != 0) {
                free(offsets);
                pf_buf_free(&next_buf);
                pf_buf_free(&working);
                fsop_emit_error(opts->json_mode, "oom", "out of memory", NULL);
                return 1;
            }
        }
        free(offsets);
        pf_buf_free(&working);
        working = next_buf;
        total_replacements += replace_n;
    }

    if (fsop_atomic_write(opts->path, working.data ? working.data : "", working.len,
                          false, errbuf, sizeof(errbuf)) != 0) {
        const char *code = (errno == EACCES || errno == EPERM || errno == EROFS) ? "permission_denied" : "io_error";
        pf_buf_free(&working);
        fsop_emit_error(opts->json_mode, code, errbuf, NULL);
        return 1;
    }

    pf_buf_t resp;
    pf_buf_init(&resp);
    if (opts->json_mode) {
        pf_buf_append_cstr(&resp, "{\"path\":");
        pf_json_append_cstr(&resp, opts->path);
        pf_buf_append_cstr(&resp, ",\"bytes_written\":");
        pf_json_append_uint64(&resp, (uint64_t)working.len);
        pf_buf_append_cstr(&resp, ",\"replacements\":");
        pf_json_append_uint64(&resp, (uint64_t)total_replacements);
        pf_buf_append_cstr(&resp, "}\n");
    } else {
        pf_buf_appendf(&resp, "edited: %s (%zu replacement(s), %zu bytes)\n",
                       opts->path, total_replacements, working.len);
    }
    if (resp.data != NULL && resp.len > 0) {
        (void)pf_write_all(STDOUT_FILENO, resp.data, resp.len);
    }
    pf_buf_free(&resp);
    pf_buf_free(&working);
    return 0;
}
