#include "pf_buf.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void pf_buf_init(pf_buf_t *b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

void pf_buf_free(pf_buf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

void pf_buf_clear(pf_buf_t *b) {
    b->len = 0;
    if (b->data != NULL) {
        b->data[0] = '\0';
    }
}

int pf_buf_reserve(pf_buf_t *b, size_t extra) {
    if (extra > SIZE_MAX - b->len - 1) {
        return -1;
    }
    size_t needed = b->len + extra + 1;
    if (needed <= b->cap) {
        return 0;
    }
    size_t new_cap = b->cap ? b->cap : 256;
    while (new_cap < needed) {
        if (new_cap > SIZE_MAX / 2) {
            new_cap = needed;
            break;
        }
        new_cap *= 2;
    }
    char *grown = realloc(b->data, new_cap);
    if (grown == NULL) {
        return -1;
    }
    b->data = grown;
    b->cap = new_cap;
    return 0;
}

int pf_buf_append(pf_buf_t *b, const void *src, size_t n) {
    if (pf_buf_reserve(b, n) != 0) {
        return -1;
    }
    if (n > 0) {
        memcpy(b->data + b->len, src, n);
        b->len += n;
    }
    b->data[b->len] = '\0';
    return 0;
}

int pf_buf_append_cstr(pf_buf_t *b, const char *s) {
    if (s == NULL) {
        return 0;
    }
    return pf_buf_append(b, s, strlen(s));
}

int pf_buf_append_char(pf_buf_t *b, char c) {
    return pf_buf_append(b, &c, 1);
}

int pf_buf_appendf(pf_buf_t *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap_copy;
    va_copy(ap_copy, ap);
    int needed = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (needed < 0) {
        va_end(ap_copy);
        return -1;
    }
    if (pf_buf_reserve(b, (size_t)needed) != 0) {
        va_end(ap_copy);
        return -1;
    }
    vsnprintf(b->data + b->len, (size_t)needed + 1, fmt, ap_copy);
    va_end(ap_copy);
    b->len += (size_t)needed;
    return 0;
}
