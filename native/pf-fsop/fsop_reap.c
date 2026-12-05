#include "fsop.h"

#include "../common/pf_buf.h"
#include "../common/pf_rpc.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define REAP_ENV_PREFIX       "PF_EXEC_TOKEN="
#define REAP_ENV_PREFIX_LEN   14u
#define REAP_MAX_TOKEN_LEN    256u
#define REAP_MAX_ENVIRON_SIZE (4u * 1024u * 1024u)
#define REAP_GRACE_MS         500
#define REAP_POLL_MS          25
#define REAP_POST_KILL_MS     100
#define REAP_POST_KILL_STEP   10
#define REAP_MAX_ANCESTORS    64u

typedef struct {
    pid_t *items;
    size_t len;
    size_t cap;
} pid_list_t;

static void pid_list_free(pid_list_t *list) {
    free(list->items);
    list->items = NULL;
    list->len = 0;
    list->cap = 0;
}

static void pid_list_clear(pid_list_t *list) {
    list->len = 0;
}

static int pid_list_push(pid_list_t *list, pid_t pid) {
    if (list->len == list->cap) {
        size_t next_cap = list->cap ? (list->cap * 2u) : 32u;
        pid_t *grown = (pid_t *)realloc(list->items, next_cap * sizeof(pid_t));
        if (grown == NULL) {
            return -1;
        }
        list->items = grown;
        list->cap = next_cap;
    }
    list->items[list->len++] = pid;
    return 0;
}

static int64_t reap_monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000);
}

static void reap_sleep_ms(int ms) {
    if (ms <= 0) {
        return;
    }
    struct timespec req;
    req.tv_sec = ms / 1000;
    req.tv_nsec = (long)(ms % 1000) * 1000000L;
    while (nanosleep(&req, &req) != 0 && errno == EINTR) {
        /* continue remaining sleep */
    }
}

static bool read_proc_stat_info(pid_t pid, char *state_out, pid_t *ppid_out) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/stat", (long)pid);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    char buf[512];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) {
        return false;
    }
    buf[n] = '\0';
    char *rparen = strrchr(buf, ')');
    if (rparen == NULL || rparen[1] != ' ') {
        return false;
    }
    char st = 0;
    long ppid_l = 0;
    if (sscanf(rparen + 2, "%c %ld", &st, &ppid_l) != 2) {
        return false;
    }
    if (state_out != NULL) {
        *state_out = st;
    }
    if (ppid_out != NULL) {
        *ppid_out = (pid_t)ppid_l;
    }
    return true;
}

static size_t collect_self_and_ancestors(pid_t *out, size_t max_out) {
    size_t count = 0;
    pid_t cur = getpid();
    while (cur > 1 && count < max_out) {
        bool seen = false;
        for (size_t i = 0; i < count; i++) {
            if (out[i] == cur) {
                seen = true;
                break;
            }
        }
        if (seen) {
            break;
        }
        out[count++] = cur;
        pid_t ppid = 0;
        if (!read_proc_stat_info(cur, NULL, &ppid) || ppid <= 1 || ppid == cur) {
            break;
        }
        cur = ppid;
    }
    return count;
}

static bool pid_is_skipped(pid_t pid, const pid_t *skip_pids, size_t skip_count) {
    if (pid <= 1) {
        return true;
    }
    for (size_t i = 0; i < skip_count; i++) {
        if (skip_pids[i] == pid) {
            return true;
        }
    }
    return false;
}

static bool is_all_digits(const char *s) {
    if (s == NULL || s[0] == '\0') {
        return false;
    }
    for (const char *p = s; *p != '\0'; p++) {
        if (!isdigit((unsigned char)*p)) {
            return false;
        }
    }
    return true;
}

static bool proc_matches_token(pid_t pid, const char *needle, size_t needle_len, pf_buf_t *scratch) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/environ", (long)pid);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }

    pf_buf_clear(scratch);
    char chunk[8192];
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            return false;
        }
        if (n == 0) {
            break;
        }
        if (scratch->len + (size_t)n > REAP_MAX_ENVIRON_SIZE) {
            size_t avail = REAP_MAX_ENVIRON_SIZE - scratch->len;
            if (avail > 0) {
                (void)pf_buf_append(scratch, chunk, avail);
            }
            break;
        }
        if (pf_buf_append(scratch, chunk, (size_t)n) != 0) {
            close(fd);
            return false;
        }
    }
    close(fd);

    if (scratch->len < needle_len || scratch->data == NULL) {
        return false;
    }

    const char *base = scratch->data;
    size_t total = scratch->len;
    size_t offset = 0;
    while (offset + needle_len <= total) {
        const void *hit_v = memmem(base + offset, total - offset, needle, needle_len);
        if (hit_v == NULL) {
            return false;
        }
        const char *hit = (const char *)hit_v;
        size_t pos = (size_t)(hit - base);
        bool start_ok = (pos == 0 || base[pos - 1] == '\0');
        bool end_ok = (pos + needle_len == total || base[pos + needle_len] == '\0');
        if (start_ok && end_ok) {
            return true;
        }
        offset = pos + 1;
    }
    return false;
}

static void scan_matching_pids(
    const char *needle,
    size_t needle_len,
    const pid_t *skip_pids,
    size_t skip_count,
    pid_list_t *out,
    pf_buf_t *scratch
) {
    pid_list_clear(out);
    DIR *dir = opendir("/proc");
    if (dir == NULL) {
        return;
    }
    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        if (!is_all_digits(de->d_name)) {
            continue;
        }
        errno = 0;
        char *endp = NULL;
        long pid_l = strtol(de->d_name, &endp, 10);
        if (errno != 0 || endp == NULL || *endp != '\0' || pid_l <= 1) {
            continue;
        }
        pid_t pid = (pid_t)pid_l;
        if (pid_is_skipped(pid, skip_pids, skip_count)) {
            continue;
        }
        char st = 0;
        if (!read_proc_stat_info(pid, &st, NULL) || st == 'Z' || st == 'X' || st == 'x') {
            continue;
        }
        if (proc_matches_token(pid, needle, needle_len, scratch)) {
            if (pid_list_push(out, pid) != 0) {
                break;
            }
        }
    }
    closedir(dir);
}

static bool validate_token(const char *token, size_t *len_out) {
    if (token == NULL || token[0] == '\0') {
        return false;
    }
    size_t len = strlen(token);
    if (len == 0 || len > REAP_MAX_TOKEN_LEN) {
        return false;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)token[i];
        if (c <= 0x20 || c >= 0x7f || c == '=') {
            return false;
        }
    }
    *len_out = len;
    return true;
}

int fsop_reap_token(const char *token, bool json_mode) {
    size_t tok_len = 0;
    if (!validate_token(token, &tok_len)) {
        fsop_emit_error(json_mode, "invalid_args", "invalid --reap-token value",
                        "usage: pf-fsop [--json] --reap-token <token>");
        return 2;
    }

    char needle[REAP_ENV_PREFIX_LEN + REAP_MAX_TOKEN_LEN + 1];
    memcpy(needle, REAP_ENV_PREFIX, REAP_ENV_PREFIX_LEN);
    memcpy(needle + REAP_ENV_PREFIX_LEN, token, tok_len);
    size_t needle_len = REAP_ENV_PREFIX_LEN + tok_len;
    needle[needle_len] = '\0';

    pid_t skip_pids[REAP_MAX_ANCESTORS];
    size_t skip_count = collect_self_and_ancestors(skip_pids, REAP_MAX_ANCESTORS);

    pf_buf_t scratch;
    pf_buf_init(&scratch);
    pid_list_t pids = {0};

    size_t term_sent = 0;
    size_t kill_sent = 0;

    /* Pass 1: send SIGTERM so pf-trace runs kill_proc_descendants() + emit_cmd_end(). */
    scan_matching_pids(needle, needle_len, skip_pids, skip_count, &pids, &scratch);
    for (size_t i = 0; i < pids.len; i++) {
        if (kill(pids.items[i], SIGTERM) == 0) {
            term_sent++;
        }
    }

    /* Wait up to 500 ms grace period, exiting early once all matching processes exit. */
    if (pids.len > 0) {
        int64_t deadline = reap_monotonic_ms() + REAP_GRACE_MS;
        for (;;) {
            int64_t now = reap_monotonic_ms();
            if (now >= deadline) {
                break;
            }
            int step = REAP_POLL_MS;
            if (deadline - now < step) {
                step = (int)(deadline - now);
            }
            reap_sleep_ms(step);
            scan_matching_pids(needle, needle_len, skip_pids, skip_count, &pids, &scratch);
            if (pids.len == 0) {
                break;
            }
        }

        /* Pass 2: SIGKILL any survivors (and any newly forked descendants sharing the token). */
        scan_matching_pids(needle, needle_len, skip_pids, skip_count, &pids, &scratch);
        for (size_t i = 0; i < pids.len; i++) {
            if (kill(pids.items[i], SIGKILL) == 0) {
                kill_sent++;
            }
        }

        if (kill_sent > 0) {
            int64_t settle_deadline = reap_monotonic_ms() + REAP_POST_KILL_MS;
            while (reap_monotonic_ms() < settle_deadline) {
                scan_matching_pids(needle, needle_len, skip_pids, skip_count, &pids, &scratch);
                if (pids.len == 0) {
                    break;
                }
                reap_sleep_ms(REAP_POST_KILL_STEP);
            }
        }
    }

    pid_list_free(&pids);
    pf_buf_free(&scratch);

    char outbuf[128];
    int outlen;
    if (json_mode) {
        outlen = snprintf(outbuf, sizeof(outbuf),
                          "{\"ok\":true,\"reaped_term\":%zu,\"reaped_kill\":%zu}\n",
                          term_sent, kill_sent);
    } else {
        outlen = snprintf(outbuf, sizeof(outbuf),
                          "reaped term=%zu kill=%zu\n",
                          term_sent, kill_sent);
    }
    if (outlen > 0) {
        (void)pf_write_all(STDOUT_FILENO, outbuf, (size_t)outlen);
    }
    return 0;
}
