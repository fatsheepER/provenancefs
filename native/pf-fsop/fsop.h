#ifndef PF_FSOP_H
#define PF_FSOP_H

#include "../common/pf_buf.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define FSOP_DEFAULT_READ_LINES     250
#define FSOP_DEFAULT_READ_BYTES     32768u
#define FSOP_DEFAULT_SEARCH_RESULTS 100
#define FSOP_MAX_SEARCH_RESULTS     500
#define FSOP_MAX_CONTEXT_LINES      5
#define FSOP_DEFAULT_SEARCH_BYTES   16384u
#define FSOP_DEFAULT_GLOB_RESULTS   200
#define FSOP_MAX_GLOB_RESULTS       1000
#define FSOP_DEFAULT_GLOB_BYTES     16384u
#define FSOP_BINARY_PROBE_BYTES     8192u
#define FSOP_DEFAULT_SHARED_DIR     "/e2e_workspace/pf-shared"

typedef struct {
    const char *path;
    int64_t start_line;       /* 1-based, default 1 */
    int64_t end_line;         /* 0 = unset */
    int64_t limit;            /* 0 = unset */
    size_t max_bytes;         /* default FSOP_DEFAULT_READ_BYTES */
    bool json_mode;
} fsop_read_opts_t;

typedef struct {
    const char *path;
    const char *content;
    size_t content_len;
    bool create_parents;      /* default true */
    bool json_mode;
} fsop_write_opts_t;

typedef struct {
    const char *old_text;
    size_t old_len;
    const char *new_text;
    size_t new_len;
    bool replace_all;
} fsop_edit_hunk_t;

typedef struct {
    const char *path;
    const fsop_edit_hunk_t *hunks;
    size_t hunk_count;
    bool json_mode;
} fsop_edit_opts_t;

typedef struct {
    const char *pattern;
    const char *path;         /* nullable -> "." */
    const char *glob_filter;  /* nullable */
    bool literal;
    bool ignore_case;
    int context_lines;        /* 0..5 */
    int max_results;          /* 1..500 */
    size_t max_bytes;         /* default FSOP_DEFAULT_SEARCH_BYTES */
    bool json_mode;
} fsop_search_opts_t;

typedef struct {
    const char *pattern;
    const char *path;         /* nullable -> "." */
    int max_results;          /* 1..1000 */
    size_t max_bytes;         /* default FSOP_DEFAULT_GLOB_BYTES */
    bool json_mode;
} fsop_glob_opts_t;

/* Utilities (fsop_util.c) */
bool fsop_is_skip_dir(const char *name);
bool fsop_resolve_whitelisted_shared_symlink(const char *path, char *out_target, size_t out_sz);
int fsop_mkdir_parents(const char *path, char *errbuf, size_t errsz);
int fsop_atomic_write(const char *path, const void *data, size_t len,
                      bool create_parents, char *errbuf, size_t errsz);
int fsop_read_file_all(const char *path, pf_buf_t *out, bool reject_binary,
                       char *errbuf, size_t errsz);
bool fsop_glob_match(const char *pattern, const char *rel_path, bool match_basename_if_no_slash);
void fsop_emit_error(bool json_mode, const char *error_code, const char *msg, const char *help);

/* Operations (fsop_rw.c, fsop_find.c, fsop_reap.c) */
int fsop_read_file(const fsop_read_opts_t *opts);
int fsop_write_file(const fsop_write_opts_t *opts);
int fsop_edit_file(const fsop_edit_opts_t *opts);
int fsop_search_files(const fsop_search_opts_t *opts);
int fsop_glob_files(const fsop_glob_opts_t *opts);
int fsop_reap_token(const char *token, bool json_mode);

#endif /* PF_FSOP_H */
