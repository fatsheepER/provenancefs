#ifndef PF_COMMON_BUF_H
#define PF_COMMON_BUF_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} pf_buf_t;

void pf_buf_init(pf_buf_t *b);
void pf_buf_free(pf_buf_t *b);
void pf_buf_clear(pf_buf_t *b);

int pf_buf_reserve(pf_buf_t *b, size_t extra);
int pf_buf_append(pf_buf_t *b, const void *src, size_t n);
int pf_buf_append_cstr(pf_buf_t *b, const char *s);
int pf_buf_append_char(pf_buf_t *b, char c);
int pf_buf_appendf(pf_buf_t *b, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

#endif /* PF_COMMON_BUF_H */
