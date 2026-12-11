#ifndef PF_COMMON_B64_H
#define PF_COMMON_B64_H

#include "pf_buf.h"
#include <stddef.h>
#include <stdint.h>

int pf_b64_encode(pf_buf_t *out, const uint8_t *src, size_t len);
int pf_b64_decode(pf_buf_t *out, const char *src, size_t len);

#endif /* PF_COMMON_B64_H */
