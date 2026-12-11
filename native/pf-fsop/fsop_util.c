#include "fsop.h"

#include "../common/pf_json.h"
#include "../common/pf_rpc.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static const char *const TIER3_SKIP_DIRS[] = {
    ".git",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    "target",
    "build",
    "dist",
    ".venv",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
};

bool fsop_is_skip_dir(const char *name) {
    for (size_t i = 0; i < sizeof(TIER3_SKIP_DIRS) / sizeof(TIER3_SKIP_DIRS[0]); i++) {
        if (strcmp(name, TIER3_SKIP_DIRS[i]) == 0) {
            return true;
        }
    }
    return false;
}

bool fsop_resolve_whitelisted_shared_symlink(const char *path, char *out_target, size_t out_sz) {
    if (path == NULL || path[0] == '\0') {
        return false;
    }

    const char *raw_prefix = getenv("PF_SHARED_DIR");
    if (raw_prefix == NULL || raw_prefix[0] == '\0') {
        raw_prefix = FSOP_DEFAULT_SHARED_DIR;
    }
    if (raw_prefix[0] != '/') {
        return false;
    }

    size_t plen = strlen(raw_prefix);
    while (plen > 0 && raw_prefix[plen - 1] == '/') {
        plen--;
    }
    /* Never allow empty or root "/" as a blanket whitelist. */
    if (plen == 0) {
        return false;
    }

    char target[PATH_MAX + 1];
    ssize_t n = readlink(path, target, sizeof(target) - 1);
    if (n <= 0 || (size_t)n >= sizeof(target) - 1) {
        return false;
    }
    target[n] = '\0';

    /* Target must lie strictly under "<normalized_prefix>/". */
    if ((size_t)n <= plen) {
        return false;
    }
    if (memcmp(target, raw_prefix, plen) != 0 || target[plen] != '/') {
        return false;
    }
    const char *after = target + plen + 1;
    while (*after == '/') {
        after++;
    }
    if (*after == '\0') {
        return false;
    }

    /* Defensive traversal check: reject any "/../" or trailing "/..". */
    if (strstr(target, "/../") != NULL) {
        return false;
    }
    if ((size_t)n >= 3 && memcmp(target + n - 3, "/..", 3) == 0) {
        return false;
    }

    if (out_target != NULL) {
        if (out_sz <= (size_t)n) {
            return false;
        }
        memcpy(out_target, target, (size_t)n + 1);
    }
    return true;
}

void fsop_emit_error(bool json_mode, const char *error_code, const char *msg, const char *help) {
    pf_buf_t out;
    pf_buf_init(&out);
    if (json_mode) {
        pf_buf_append_cstr(&out, "{\"error\":");
        pf_json_append_cstr(&out, msg);
        if (error_code != NULL && error_code[0] != '\0') {
            pf_buf_append_cstr(&out, ",\"error_code\":");
            pf_json_append_cstr(&out, error_code);
        }
        if (help != NULL && help[0] != '\0') {
            pf_buf_append_cstr(&out, ",\"help\":");
            pf_json_append_cstr(&out, help);
        }
        pf_buf_append_cstr(&out, "}\n");
    } else {
        pf_buf_appendf(&out, "error: %s\n", msg);
        if (help != NULL && help[0] != '\0') {
            pf_buf_appendf(&out, "help: %s\n", help);
        }
    }
    if (out.data != NULL && out.len > 0) {
        (void)pf_write_all(STDOUT_FILENO, out.data, out.len);
    }
    pf_buf_free(&out);
}

int fsop_mkdir_parents(const char *path, char *errbuf, size_t errsz) {
    const char *slash = strrchr(path, '/');
    if (slash == NULL || slash == path) {
        return 0;
    }
    size_t dir_len = (size_t)(slash - path);
    char *dir = malloc(dir_len + 1);
    if (dir == NULL) {
        snprintf(errbuf, errsz, "out of memory");
        return -1;
    }
    memcpy(dir, path, dir_len);
    dir[dir_len] = '\0';

    for (char *p = dir + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
                int saved = errno;
                snprintf(errbuf, errsz, "cannot create directory '%s': %s", dir, strerror(saved));
                free(dir);
                errno = saved;
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
        int saved = errno;
        snprintf(errbuf, errsz, "cannot create directory '%s': %s", dir, strerror(saved));
        free(dir);
        errno = saved;
        return -1;
    }

    struct stat st;
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
        int saved = errno ? errno : ENOTDIR;
        snprintf(errbuf, errsz, "parent path '%s' is not a directory", dir);
        free(dir);
        errno = saved;
        return -1;
    }

    free(dir);
    return 0;
}

int fsop_atomic_write(const char *path, const void *data, size_t len,
                      bool create_parents, char *errbuf, size_t errsz) {
    if (path == NULL || path[0] == '\0') {
        snprintf(errbuf, errsz, "path must be non-empty");
        return -1;
    }

    char resolved_shared[PATH_MAX + 1];
    const char *write_path = path;
    struct stat lst;
    if (lstat(path, &lst) == 0 && S_ISLNK(lst.st_mode)) {
        if (fsop_resolve_whitelisted_shared_symlink(path, resolved_shared, sizeof(resolved_shared))) {
            write_path = resolved_shared;
        }
    }

    if (create_parents) {
        if (fsop_mkdir_parents(write_path, errbuf, errsz) != 0) {
            return -1;
        }
    }

    struct stat existing_st;
    bool existed = (stat(write_path, &existing_st) == 0);
    if (existed && S_ISDIR(existing_st.st_mode)) {
        snprintf(errbuf, errsz, "cannot overwrite directory '%s'", path);
        return -1;
    }

    mode_t target_mode = 0644;
    if (existed) {
        target_mode = existing_st.st_mode & 0777;
    } else {
        mode_t u = umask(0);
        umask(u);
        target_mode = (mode_t)(0666 & ~u);
    }

    const char *slash = strrchr(write_path, '/');
    pf_buf_t tmpl;
    pf_buf_init(&tmpl);
    if (slash == NULL) {
        pf_buf_append_cstr(&tmpl, ".pf-fsop.tmp.XXXXXX");
    } else if (slash == write_path) {
        pf_buf_append_cstr(&tmpl, "/.pf-fsop.tmp.XXXXXX");
    } else {
        pf_buf_append(&tmpl, write_path, (size_t)(slash - write_path));
        pf_buf_append_cstr(&tmpl, "/.pf-fsop.tmp.XXXXXX");
    }
    if (tmpl.data == NULL) {
        snprintf(errbuf, errsz, "out of memory");
        return -1;
    }

    int fd = mkstemp(tmpl.data);
    if (fd < 0) {
        int saved = errno;
        snprintf(errbuf, errsz, "cannot create temp file for '%s': %s", path, strerror(saved));
        pf_buf_free(&tmpl);
        errno = saved;
        return -1;
    }

    int rc = 0;
    int saved_err = 0;
    if (len > 0 && pf_write_all(fd, data, len) != 0) {
        saved_err = errno;
        snprintf(errbuf, errsz, "write failed for '%s': %s", path, strerror(saved_err));
        rc = -1;
    }
    if (rc == 0 && fchmod(fd, target_mode) != 0) {
        saved_err = errno;
        snprintf(errbuf, errsz, "fchmod failed for '%s': %s", path, strerror(saved_err));
        rc = -1;
    }
    if (rc == 0 && fsync(fd) != 0 && errno != EINVAL && errno != EROFS) {
        saved_err = errno;
        snprintf(errbuf, errsz, "fsync failed for '%s': %s", path, strerror(saved_err));
        rc = -1;
    }
    if (close(fd) != 0 && rc == 0) {
        saved_err = errno;
        snprintf(errbuf, errsz, "close failed for '%s': %s", path, strerror(saved_err));
        rc = -1;
    }
    if (rc == 0 && rename(tmpl.data, write_path) != 0) {
        saved_err = errno;
        snprintf(errbuf, errsz, "rename failed for '%s': %s", path, strerror(saved_err));
        rc = -1;
    }
    if (rc != 0) {
        unlink(tmpl.data);
    }
    pf_buf_free(&tmpl);
    if (rc != 0) {
        errno = saved_err;
    }
    return rc;
}

int fsop_read_file_all(const char *path, pf_buf_t *out, bool reject_binary,
                       char *errbuf, size_t errsz) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        int saved = errno;
        snprintf(errbuf, errsz, "cannot open '%s': %s", path, strerror(saved));
        errno = saved;
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISDIR(st.st_mode)) {
        close(fd);
        snprintf(errbuf, errsz, "'%s' is a directory", path);
        errno = EISDIR;
        return -1;
    }

    char chunk[16384];
    size_t probed = 0;
    for (;;) {
        ssize_t r = read(fd, chunk, sizeof(chunk));
        if (r < 0) {
            if (errno == EINTR) continue;
            int saved = errno;
            snprintf(errbuf, errsz, "read failed for '%s': %s", path, strerror(saved));
            close(fd);
            errno = saved;
            return -1;
        }
        if (r == 0) break;
        if (reject_binary && probed < FSOP_BINARY_PROBE_BYTES) {
            size_t check_n = (size_t)r;
            if (probed + check_n > FSOP_BINARY_PROBE_BYTES) {
                check_n = FSOP_BINARY_PROBE_BYTES - probed;
            }
            if (memchr(chunk, '\0', check_n) != NULL) {
                close(fd);
                snprintf(errbuf, errsz, "binary file '%s' cannot be processed as UTF-8 text", path);
                return -2;
            }
            probed += check_n;
        }
        if (pf_buf_append(out, chunk, (size_t)r) != 0) {
            close(fd);
            snprintf(errbuf, errsz, "out of memory reading '%s'", path);
            return -1;
        }
    }
    close(fd);
    return 0;
}

/* ---- Pure C11 glob matcher supporting **, *, ?, [...], and {a,b} ---- */

static bool match_char_class(const char **pat_ptr, char ch) {
    const char *p = *pat_ptr + 1; /* after '[' */
    bool negate = false;
    if (*p == '!' || *p == '^') {
        negate = true;
        p++;
    }
    bool matched = false;
    bool first = true;
    while (*p != '\0' && (*p != ']' || first)) {
        first = false;
        if (p[1] == '-' && p[2] != '\0' && p[2] != ']') {
            unsigned char lo = (unsigned char)p[0];
            unsigned char hi = (unsigned char)p[2];
            unsigned char uch = (unsigned char)ch;
            if (lo <= uch && uch <= hi) {
                matched = true;
            }
            p += 3;
        } else {
            if (*p == ch) {
                matched = true;
            }
            p++;
        }
    }
    if (*p != ']') {
        /* Unterminated '[' treated literally */
        *pat_ptr = *pat_ptr + 1;
        return ch == '[';
    }
    *pat_ptr = p + 1;
    return negate ? !matched : matched;
}

static bool glob_match_single_rec(const char *p, const char *s, int depth) {
    if (depth > 256) {
        return false;
    }
    while (*p != '\0') {
        if (p[0] == '*' && p[1] == '*') {
            while (p[0] == '*' && p[1] == '*') {
                p++;
            }
            p++; /* advance past final '*' */
            if (*p == '/') {
                p++;
                // double-star + slash matches zero or more leading directory segments
                if (glob_match_single_rec(p, s, depth + 1)) {
                    return true;
                }
                while (*s != '\0') {
                    if (*s == '/') {
                        if (glob_match_single_rec(p, s + 1, depth + 1)) {
                            return true;
                        }
                    }
                    s++;
                }
                return false;
            }
            /* '**' matches anything including '/' */
            if (*p == '\0') {
                return true;
            }
            while (*s != '\0') {
                if (glob_match_single_rec(p, s, depth + 1)) {
                    return true;
                }
                s++;
            }
            return glob_match_single_rec(p, s, depth + 1);
        }
        if (*p == '*') {
            while (*p == '*') {
                p++;
            }
            /* Single '*' matches zero or more non-'/' characters */
            for (;;) {
                if (glob_match_single_rec(p, s, depth + 1)) {
                    return true;
                }
                if (*s == '\0' || *s == '/') {
                    return false;
                }
                s++;
            }
        }
        if (*s == '\0') {
            return false;
        }
        if (*p == '?') {
            if (*s == '/') {
                return false;
            }
            p++;
            s++;
        } else if (*p == '[') {
            if (*s == '/') {
                return false;
            }
            const char *next_p = p;
            if (!match_char_class(&next_p, *s)) {
                return false;
            }
            p = next_p;
            s++;
        } else {
            if (*p != *s) {
                return false;
            }
            p++;
            s++;
        }
    }
    return *s == '\0';
}

static bool match_expanded_pattern(const char *pat, const char *rel_path, bool basename_fallback, int brace_depth) {
    if (brace_depth > 8) {
        return false;
    }
    /* Strip leading "./" from pattern */
    while (pat[0] == '.' && pat[1] == '/') {
        pat += 2;
    }

    /* Check for single-level {a,b,...} brace expansion */
    const char *lb = strchr(pat, '{');
    if (lb != NULL) {
        const char *rb = strchr(lb + 1, '}');
        if (rb != NULL) {
            /* Ensure no nested '{' before '}' */
            const char *nested = strchr(lb + 1, '{');
            if (nested == NULL || nested > rb) {
                size_t prefix_len = (size_t)(lb - pat);
                const char *suffix = rb + 1;
                const char *opt = lb + 1;
                while (opt <= rb) {
                    const char *comma = opt;
                    while (comma < rb && *comma != ',') {
                        comma++;
                    }
                    pf_buf_t candidate;
                    pf_buf_init(&candidate);
                    pf_buf_append(&candidate, pat, prefix_len);
                    pf_buf_append(&candidate, opt, (size_t)(comma - opt));
                    pf_buf_append_cstr(&candidate, suffix);
                    bool hit = false;
                    if (candidate.data != NULL) {
                        hit = match_expanded_pattern(candidate.data, rel_path, basename_fallback, brace_depth + 1);
                    }
                    pf_buf_free(&candidate);
                    if (hit) {
                        return true;
                    }
                    if (comma == rb) {
                        break;
                    }
                    opt = comma + 1;
                }
                return false;
            }
        }
    }

    if (basename_fallback && strchr(pat, '/') == NULL) {
        const char *slash = strrchr(rel_path, '/');
        const char *base = slash != NULL ? slash + 1 : rel_path;
        return glob_match_single_rec(pat, base, 0);
    }
    return glob_match_single_rec(pat, rel_path, 0);
}

bool fsop_glob_match(const char *pattern, const char *rel_path, bool match_basename_if_no_slash) {
    if (pattern == NULL || rel_path == NULL) {
        return false;
    }
    return match_expanded_pattern(pattern, rel_path, match_basename_if_no_slash, 0);
}
