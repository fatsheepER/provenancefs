#include "pf_trace.h"

#include <stdlib.h>
#include <string.h>

/*
 * Per-process file descriptor tables mirroring the kernel model:
 *   fd slot -> (open file description, per-fd FD_CLOEXEC flag)
 * Open file descriptions (`ofd_t`) are refcounted and shared by dup/fork, exactly like
 * `struct file`. Tables are refcounted and shared by CLONE_FILES (threads), copied by
 * fork/vfork, and unshared by execve / unshare(CLONE_FILES) / close_range(UNSHARE).
 *
 * Invariant: a slot is populated only while the tracer knows the fd currently refers to
 * that description. Every fd-releasing syscall (close, close_range, dup2/dup3 target,
 * execve FD_CLOEXEC) clears slots; any fd created by an unmodeled syscall can only reuse a
 * cleared slot and is therefore resolved lazily from /proc on first use.
 */

ofd_t *ofd_new(uint64_t open_id, const char *path, bool tracked) {
    ofd_t *o = calloc(1, sizeof(*o));
    if (!o) {
        return NULL;
    }
    o->refs = 1;
    o->open_id = open_id;
    o->tracked = tracked && path != NULL;
    if (o->tracked) {
        o->path = strdup(path);
        if (!o->path) {
            o->tracked = false;
        }
    }
    return o;
}

static ofd_t *ofd_ref(ofd_t *o) {
    if (o) {
        o->refs++;
    }
    return o;
}

void ofd_unref(ofd_t *o) {
    if (!o) {
        return;
    }
    if (--o->refs == 0) {
        free(o->path);
        free(o);
    }
}

fd_table_t *fdt_new(void) {
    fd_table_t *t = calloc(1, sizeof(*t));
    if (t) {
        t->refs = 1;
    }
    return t;
}

fd_table_t *fdt_ref(fd_table_t *t) {
    if (t) {
        t->refs++;
    }
    return t;
}

void fdt_unref(fd_table_t *t) {
    if (!t) {
        return;
    }
    if (--t->refs > 0) {
        return;
    }
    for (size_t i = 0; i < t->cap; i++) {
        ofd_unref(t->slots[i].ofd);
    }
    free(t->slots);
    free(t);
}

fd_table_t *fdt_clone(const fd_table_t *src) {
    fd_table_t *t = fdt_new();
    if (!t || !src || src->cap == 0) {
        return t;
    }
    t->slots = calloc(src->cap, sizeof(fd_slot_t));
    if (!t->slots) {
        /* Degrade to an empty table: every fd is then resolved lazily from /proc. */
        return t;
    }
    t->cap = src->cap;
    for (size_t i = 0; i < src->cap; i++) {
        t->slots[i].ofd = ofd_ref(src->slots[i].ofd);
        t->slots[i].cloexec = src->slots[i].cloexec;
    }
    return t;
}

fd_table_t *fdt_unshare(fd_table_t *t) {
    if (!t || t->refs <= 1) {
        return t;
    }
    fd_table_t *copy = fdt_clone(t);
    if (!copy) {
        return t;
    }
    fdt_unref(t);
    return copy;
}

fd_slot_t *fdt_get(fd_table_t *t, int fd) {
    if (!t || fd < 0 || (size_t)fd >= t->cap || !t->slots[fd].ofd) {
        return NULL;
    }
    return &t->slots[fd];
}

static bool fdt_grow(fd_table_t *t, int fd) {
    if ((size_t)fd < t->cap) {
        return true;
    }
    if (fd >= PF_FDT_MAX_FD) {
        return false;
    }
    size_t new_cap = t->cap ? t->cap : 64;
    while (new_cap <= (size_t)fd) {
        new_cap *= 2;
    }
    fd_slot_t *grown = realloc(t->slots, new_cap * sizeof(fd_slot_t));
    if (!grown) {
        return false;
    }
    memset(grown + t->cap, 0, (new_cap - t->cap) * sizeof(fd_slot_t));
    t->slots = grown;
    t->cap = new_cap;
    return true;
}

void fdt_close(fd_table_t *t, int fd) {
    if (!t || fd < 0 || (size_t)fd >= t->cap) {
        return;
    }
    ofd_unref(t->slots[fd].ofd);
    t->slots[fd].ofd = NULL;
    t->slots[fd].cloexec = false;
}

void fdt_install(fd_table_t *t, int fd, ofd_t *ofd, bool cloexec) {
    /* Takes ownership of one reference to `ofd`. */
    if (!t || fd < 0) {
        ofd_unref(ofd);
        return;
    }
    fdt_close(t, fd);
    if (!ofd || !fdt_grow(t, fd)) {
        ofd_unref(ofd);
        return;
    }
    t->slots[fd].ofd = ofd;
    t->slots[fd].cloexec = cloexec;
}

void fdt_dup(fd_table_t *t, int oldfd, int newfd, bool cloexec) {
    if (!t || newfd < 0 || oldfd == newfd) {
        return;
    }
    fd_slot_t *src = fdt_get(t, oldfd);
    if (!src) {
        /* Source unknown: the new fd must be resolved lazily, never left stale. */
        fdt_close(t, newfd);
        return;
    }
    fdt_install(t, newfd, ofd_ref(src->ofd), cloexec);
}

void fdt_set_cloexec(fd_table_t *t, int fd, bool cloexec) {
    fd_slot_t *s = fdt_get(t, fd);
    if (s) {
        s->cloexec = cloexec;
    }
}

void fdt_close_range(fd_table_t *t, unsigned int first, unsigned int last, bool cloexec_only) {
    if (!t || t->cap == 0 || first > last) {
        return;
    }
    size_t end = (size_t)last;
    if (end >= t->cap) {
        end = t->cap - 1;
    }
    for (size_t fd = first; fd <= end; fd++) {
        if (cloexec_only) {
            if (t->slots[fd].ofd) {
                t->slots[fd].cloexec = true;
            }
        } else {
            fdt_close(t, (int)fd);
        }
    }
}

void fdt_drop_cloexec(fd_table_t *t) {
    if (!t) {
        return;
    }
    for (size_t fd = 0; fd < t->cap; fd++) {
        if (t->slots[fd].ofd && t->slots[fd].cloexec) {
            fdt_close(t, (int)fd);
        }
    }
}
