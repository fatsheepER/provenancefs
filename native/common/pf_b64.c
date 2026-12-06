#include "pf_b64.h"

static const char B64_TABLE[65] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

int pf_b64_encode(pf_buf_t *out, const uint8_t *src, size_t len) {
    if (len == 0) {
        return 0;
    }
    size_t encoded_len = ((len + 2) / 3) * 4;
    if (pf_buf_reserve(out, encoded_len) != 0) {
        return -1;
    }
    char *dst = out->data + out->len;
    size_t i = 0;
    while (i + 3 <= len) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1] << 8) | (uint32_t)src[i + 2];
        *dst++ = B64_TABLE[(v >> 18) & 0x3Fu];
        *dst++ = B64_TABLE[(v >> 12) & 0x3Fu];
        *dst++ = B64_TABLE[(v >> 6) & 0x3Fu];
        *dst++ = B64_TABLE[v & 0x3Fu];
        i += 3;
    }
    size_t rem = len - i;
    if (rem == 1) {
        uint32_t v = (uint32_t)src[i] << 16;
        *dst++ = B64_TABLE[(v >> 18) & 0x3Fu];
        *dst++ = B64_TABLE[(v >> 12) & 0x3Fu];
        *dst++ = '=';
        *dst++ = '=';
    } else if (rem == 2) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1] << 8);
        *dst++ = B64_TABLE[(v >> 18) & 0x3Fu];
        *dst++ = B64_TABLE[(v >> 12) & 0x3Fu];
        *dst++ = B64_TABLE[(v >> 6) & 0x3Fu];
        *dst++ = '=';
    }
    out->len += encoded_len;
    out->data[out->len] = '\0';
    return 0;
}
