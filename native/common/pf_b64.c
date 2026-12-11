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

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') {
        return (int)(c - 'A');
    }
    if (c >= 'a' && c <= 'z') {
        return (int)(c - 'a' + 26);
    }
    if (c >= '0' && c <= '9') {
        return (int)(c - '0' + 52);
    }
    if (c == '+') {
        return 62;
    }
    if (c == '/') {
        return 63;
    }
    return -1;
}

int pf_b64_decode(pf_buf_t *out, const char *src, size_t len) {
    if (len == 0) {
        return 0;
    }
    if ((len % 4) != 0) {
        return -1;
    }
    size_t pad = 0;
    if (src[len - 1] == '=') {
        pad++;
        if (src[len - 2] == '=') {
            pad++;
        }
    } else if (src[len - 2] == '=') {
        return -1;
    }

    size_t decoded_len = (len / 4) * 3 - pad;
    if (pf_buf_reserve(out, decoded_len) != 0) {
        return -1;
    }

    uint8_t *dst = (uint8_t *)(out->data + out->len);
    size_t written = 0;
    for (size_t i = 0; i < len; i += 4) {
        int is_last = (i + 4 == len);
        int v0 = b64_val((unsigned char)src[i]);
        int v1 = b64_val((unsigned char)src[i + 1]);
        if (v0 < 0 || v1 < 0) {
            return -1;
        }
        int c2_pad = (is_last && src[i + 2] == '=');
        int c3_pad = (is_last && src[i + 3] == '=');
        if (c2_pad && !c3_pad) {
            return -1;
        }
        int v2 = c2_pad ? 0 : b64_val((unsigned char)src[i + 2]);
        int v3 = c3_pad ? 0 : b64_val((unsigned char)src[i + 3]);
        if (v2 < 0 || v3 < 0) {
            return -1;
        }

        uint32_t triple = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12) |
                          ((uint32_t)v2 << 6) | (uint32_t)v3;
        dst[written++] = (uint8_t)((triple >> 16) & 0xFFu);
        if (!c2_pad) {
            dst[written++] = (uint8_t)((triple >> 8) & 0xFFu);
        }
        if (!c3_pad) {
            dst[written++] = (uint8_t)(triple & 0xFFu);
        }
    }

    out->len += written;
    out->data[out->len] = '\0';
    return 0;
}
