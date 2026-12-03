#include "pf_trace.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/uio.h>
#include <unistd.h>

static int read_via_peekdata(pid_t tid, uintptr_t remote_addr, void *buf, size_t len) {
    unsigned char *dst = (unsigned char *)buf;
    size_t offset = 0;
    const size_t word_size = sizeof(long);

    while (offset < len) {
        uintptr_t cur = remote_addr + offset;
        uintptr_t aligned = cur & ~(uintptr_t)(word_size - 1);
        size_t skip = (size_t)(cur - aligned);
        errno = 0;
        long word = ptrace(PTRACE_PEEKDATA, tid, (void *)aligned, NULL);
        if (word == -1 && errno != 0) {
            return -1;
        }
        unsigned char bytes[sizeof(long)];
        memcpy(bytes, &word, word_size);
        size_t avail = word_size - skip;
        size_t copy = (len - offset < avail) ? (len - offset) : avail;
        memcpy(dst + offset, bytes + skip, copy);
        offset += copy;
    }
    return 0;
}

int read_tracee_bytes(pid_t tid, uintptr_t remote_addr, void *buf, size_t len) {
    if (remote_addr == 0 || len == 0) {
        return -1;
    }
    struct iovec local_iov = { .iov_base = buf, .iov_len = len };
    struct iovec remote_iov = { .iov_base = (void *)remote_addr, .iov_len = len };
    ssize_t n = process_vm_readv(tid, &local_iov, 1, &remote_iov, 1, 0);
    if (n == (ssize_t)len) {
        return 0;
    }
    /* Fallback to PTRACE_PEEKDATA when process_vm_readv is blocked by seccomp or partial. */
    return read_via_peekdata(tid, remote_addr, buf, len);
}

int read_tracee_string(pid_t tid, uintptr_t remote_addr, char *buf, size_t max_len) {
    if (remote_addr == 0 || max_len < 2) {
        return -1;
    }

    /* Fast path: chunked process_vm_readv stopping at page boundaries to avoid spurious EFAULT. */
    size_t offset = 0;
    bool use_vm = true;
    while (offset < max_len - 1) {
        uintptr_t cur = remote_addr + offset;
        size_t page_rem = 4096 - (size_t)(cur & 4095);
        size_t chunk = max_len - 1 - offset;
        if (chunk > page_rem) {
            chunk = page_rem;
        }
        if (chunk > 256) {
            chunk = 256;
        }

        if (use_vm) {
            struct iovec local_iov = { .iov_base = buf + offset, .iov_len = chunk };
            struct iovec remote_iov = { .iov_base = (void *)cur, .iov_len = chunk };
            ssize_t n = process_vm_readv(tid, &local_iov, 1, &remote_iov, 1, 0);
            if (n > 0) {
                void *nul = memchr(buf + offset, '\0', (size_t)n);
                if (nul) {
                    return 0;
                }
                offset += (size_t)n;
                continue;
            }
            if (errno == EPERM || errno == ENOSYS || errno == EACCES) {
                use_vm = false;
            } else {
                /* Retry byte/word-aligned via PTRACE_PEEKDATA in case of partial page edge. */
                use_vm = false;
            }
        }

        /* Word-by-word PTRACE_PEEKDATA fallback. */
        const size_t word_size = sizeof(long);
        uintptr_t aligned = cur & ~(uintptr_t)(word_size - 1);
        size_t skip = (size_t)(cur - aligned);
        errno = 0;
        long word = ptrace(PTRACE_PEEKDATA, tid, (void *)aligned, NULL);
        if (word == -1 && errno != 0) {
            return -1;
        }
        unsigned char bytes[sizeof(long)];
        memcpy(bytes, &word, word_size);
        for (size_t i = skip; i < word_size && offset < max_len - 1; i++) {
            buf[offset] = (char)bytes[i];
            if (bytes[i] == '\0') {
                return 0;
            }
            offset++;
        }
    }

    buf[max_len - 1] = '\0';
    return 0;
}

int read_proc_link(pid_t tid, const char *subpath, char *buf, size_t buf_size) {
    char proc_path[128];
    int n = snprintf(proc_path, sizeof(proc_path), "/proc/%d/%s", (int)tid, subpath);
    if (n <= 0 || (size_t)n >= sizeof(proc_path)) {
        return -1;
    }
    ssize_t len = readlink(proc_path, buf, buf_size - 1);
    if (len < 0) {
        return -1;
    }
    buf[len] = '\0';
    return 0;
}

int normalize_abs_path(const char *input, char *out, size_t out_size) {
    if (!input || input[0] != '/' || out_size < 2) {
        return -1;
    }

    /* Stack of component start pointers & lengths within input. */
    const char *comp_ptr[512];
    size_t comp_len[512];
    size_t depth = 0;

    const char *p = input;
    while (*p != '\0') {
        while (*p == '/') {
            p++;
        }
        if (*p == '\0') {
            break;
        }
        const char *start = p;
        while (*p != '\0' && *p != '/') {
            p++;
        }
        size_t len = (size_t)(p - start);
        if (len == 1 && start[0] == '.') {
            continue;
        }
        if (len == 2 && start[0] == '.' && start[1] == '.') {
            if (depth > 0) {
                depth--;
            }
            continue;
        }
        if (depth >= 512) {
            return -1;
        }
        comp_ptr[depth] = start;
        comp_len[depth] = len;
        depth++;
    }

    if (depth == 0) {
        out[0] = '/';
        out[1] = '\0';
        return 0;
    }

    size_t pos = 0;
    for (size_t i = 0; i < depth; i++) {
        if (pos + 1 + comp_len[i] >= out_size) {
            return -1;
        }
        out[pos++] = '/';
        memcpy(out + pos, comp_ptr[i], comp_len[i]);
        pos += comp_len[i];
    }
    out[pos] = '\0';
    return 0;
}

char *resolve_tracee_path(pid_t tid, int dirfd, const char *raw_path) {
    if (!raw_path) {
        return NULL;
    }
    char combined[PF_MAX_PATH * 2];
    char normalized[PF_MAX_PATH];

    if (raw_path[0] == '/') {
        if (normalize_abs_path(raw_path, normalized, sizeof(normalized)) != 0) {
            return strdup(raw_path);
        }
        return strdup(normalized);
    }

    char base[PF_MAX_PATH];
    if (dirfd == AT_FDCWD) {
        if (read_proc_link(tid, "cwd", base, sizeof(base)) != 0) {
            return NULL;
        }
    } else {
        char fd_sub[64];
        snprintf(fd_sub, sizeof(fd_sub), "fd/%d", dirfd);
        if (read_proc_link(tid, fd_sub, base, sizeof(base)) != 0) {
            return NULL;
        }
    }

    if (base[0] != '/') {
        /* Non-filesystem descriptor (e.g. socket:[...], pipe:[...]) */
        return NULL;
    }

    if (raw_path[0] == '\0') {
        if (normalize_abs_path(base, normalized, sizeof(normalized)) != 0) {
            return strdup(base);
        }
        return strdup(normalized);
    }

    int n = snprintf(combined, sizeof(combined), "%s/%s", base, raw_path);
    if (n <= 0 || (size_t)n >= sizeof(combined)) {
        return NULL;
    }
    if (normalize_abs_path(combined, normalized, sizeof(normalized)) != 0) {
        return strdup(combined);
    }
    return strdup(normalized);
}
