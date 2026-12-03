#include "pf_json.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PF_JSON_MAX_DEPTH 64

int pf_json_append_string(pf_buf_t *b, const char *s, size_t len) {
    if (pf_buf_append_char(b, '"') != 0) {
        return -1;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':
                if (pf_buf_append(b, "\\\"", 2) != 0) return -1;
                break;
            case '\\':
                if (pf_buf_append(b, "\\\\", 2) != 0) return -1;
                break;
            case '\b':
                if (pf_buf_append(b, "\\b", 2) != 0) return -1;
                break;
            case '\f':
                if (pf_buf_append(b, "\\f", 2) != 0) return -1;
                break;
            case '\n':
                if (pf_buf_append(b, "\\n", 2) != 0) return -1;
                break;
            case '\r':
                if (pf_buf_append(b, "\\r", 2) != 0) return -1;
                break;
            case '\t':
                if (pf_buf_append(b, "\\t", 2) != 0) return -1;
                break;
            default:
                if (c < 0x20u) {
                    char esc[7];
                    snprintf(esc, sizeof(esc), "\\u%04x", (unsigned int)c);
                    if (pf_buf_append(b, esc, 6) != 0) return -1;
                } else {
                    if (pf_buf_append_char(b, (char)c) != 0) return -1;
                }
                break;
        }
    }
    return pf_buf_append_char(b, '"');
}

int pf_json_append_cstr(pf_buf_t *b, const char *s) {
    if (s == NULL) {
        return pf_buf_append(b, "null", 4);
    }
    return pf_json_append_string(b, s, strlen(s));
}

int pf_json_append_int64(pf_buf_t *b, int64_t v) {
    return pf_buf_appendf(b, "%" PRId64, v);
}

int pf_json_append_uint64(pf_buf_t *b, uint64_t v) {
    return pf_buf_appendf(b, "%" PRIu64, v);
}

int pf_json_append_bool(pf_buf_t *b, bool v) {
    return v ? pf_buf_append(b, "true", 4) : pf_buf_append(b, "false", 5);
}

/* ---- Parser ---- */

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    char *errbuf;
    size_t errbuf_sz;
} parser_t;

static void set_err(parser_t *p, const char *msg) {
    if (p->errbuf != NULL && p->errbuf_sz > 0 && p->errbuf[0] == '\0') {
        snprintf(p->errbuf, p->errbuf_sz, "%s at byte %zu", msg, p->pos);
    }
}

static void skip_ws(parser_t *p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            p->pos++;
        } else {
            break;
        }
    }
}

static pf_json_val_t *alloc_val(pf_json_type_t type) {
    pf_json_val_t *v = calloc(1, sizeof(*v));
    if (v != NULL) {
        v->type = type;
    }
    return v;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int parse_hex4(parser_t *p, uint32_t *out) {
    if (p->pos + 4 > p->len) {
        set_err(p, "truncated unicode escape");
        return -1;
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int hv = hex_val(p->src[p->pos++]);
        if (hv < 0) {
            set_err(p, "invalid hex digit in unicode escape");
            return -1;
        }
        v = (v << 4) | (uint32_t)hv;
    }
    *out = v;
    return 0;
}

static int append_utf8(pf_buf_t *b, uint32_t cp) {
    char tmp[4];
    if (cp <= 0x7Fu) {
        tmp[0] = (char)cp;
        return pf_buf_append(b, tmp, 1);
    } else if (cp <= 0x7FFu) {
        tmp[0] = (char)(0xC0u | (cp >> 6));
        tmp[1] = (char)(0x80u | (cp & 0x3Fu));
        return pf_buf_append(b, tmp, 2);
    } else if (cp <= 0xFFFFu) {
        tmp[0] = (char)(0xE0u | (cp >> 12));
        tmp[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[2] = (char)(0x80u | (cp & 0x3Fu));
        return pf_buf_append(b, tmp, 3);
    } else if (cp <= 0x10FFFFu) {
        tmp[0] = (char)(0xF0u | (cp >> 18));
        tmp[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        tmp[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[3] = (char)(0x80u | (cp & 0x3Fu));
        return pf_buf_append(b, tmp, 4);
    }
    return -1;
}

static int parse_raw_string(parser_t *p, char **out_str, size_t *out_len) {
    if (p->pos >= p->len || p->src[p->pos] != '"') {
        set_err(p, "expected string");
        return -1;
    }
    p->pos++; /* consume '"' */

    pf_buf_t buf;
    pf_buf_init(&buf);
    if (pf_buf_reserve(&buf, 16) != 0) {
        set_err(p, "out of memory");
        return -1;
    }
    buf.data[0] = '\0';

    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->src[p->pos++];
        if (c == '"') {
            *out_str = buf.data;
            if (out_len != NULL) {
                *out_len = buf.len;
            }
            return 0;
        }
        if (c < 0x20u) {
            set_err(p, "unescaped control character in string");
            pf_buf_free(&buf);
            return -1;
        }
        if (c != '\\') {
            if (pf_buf_append_char(&buf, (char)c) != 0) {
                set_err(p, "out of memory");
                pf_buf_free(&buf);
                return -1;
            }
            continue;
        }
        if (p->pos >= p->len) {
            set_err(p, "unterminated string escape");
            pf_buf_free(&buf);
            return -1;
        }
        char esc = p->src[p->pos++];
        switch (esc) {
            case '"':  if (pf_buf_append_char(&buf, '"') != 0) goto oom; break;
            case '\\': if (pf_buf_append_char(&buf, '\\') != 0) goto oom; break;
            case '/':  if (pf_buf_append_char(&buf, '/') != 0) goto oom; break;
            case 'b':  if (pf_buf_append_char(&buf, '\b') != 0) goto oom; break;
            case 'f':  if (pf_buf_append_char(&buf, '\f') != 0) goto oom; break;
            case 'n':  if (pf_buf_append_char(&buf, '\n') != 0) goto oom; break;
            case 'r':  if (pf_buf_append_char(&buf, '\r') != 0) goto oom; break;
            case 't':  if (pf_buf_append_char(&buf, '\t') != 0) goto oom; break;
            case 'u': {
                uint32_t u1 = 0;
                if (parse_hex4(p, &u1) != 0) {
                    pf_buf_free(&buf);
                    return -1;
                }
                uint32_t cp = u1;
                if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                    if (p->pos + 2 <= p->len && p->src[p->pos] == '\\' && p->src[p->pos + 1] == 'u') {
                        p->pos += 2;
                        uint32_t u2 = 0;
                        if (parse_hex4(p, &u2) != 0) {
                            pf_buf_free(&buf);
                            return -1;
                        }
                        if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                            cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                        } else {
                            set_err(p, "invalid low surrogate");
                            pf_buf_free(&buf);
                            return -1;
                        }
                    } else {
                        set_err(p, "unpaired high surrogate");
                        pf_buf_free(&buf);
                        return -1;
                    }
                } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                    set_err(p, "unpaired low surrogate");
                    pf_buf_free(&buf);
                    return -1;
                }
                if (append_utf8(&buf, cp) != 0) goto oom;
                break;
            }
            default:
                set_err(p, "invalid escape character");
                pf_buf_free(&buf);
                return -1;
        }
    }
    set_err(p, "unterminated string");
    pf_buf_free(&buf);
    return -1;

oom:
    set_err(p, "out of memory");
    pf_buf_free(&buf);
    return -1;
}

static pf_json_val_t *parse_value(parser_t *p, int depth);

static pf_json_val_t *parse_number(parser_t *p) {
    size_t start = p->pos;
    bool is_float = false;

    if (p->pos < p->len && p->src[p->pos] == '-') {
        p->pos++;
    }
    if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) {
        set_err(p, "invalid number");
        return NULL;
    }
    if (p->src[p->pos] == '0') {
        p->pos++;
    } else {
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) {
            p->pos++;
        }
    }
    if (p->pos < p->len && p->src[p->pos] == '.') {
        is_float = true;
        p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) {
            set_err(p, "invalid fractional number");
            return NULL;
        }
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) {
            p->pos++;
        }
    }
    if (p->pos < p->len && (p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
        is_float = true;
        p->pos++;
        if (p->pos < p->len && (p->src[p->pos] == '+' || p->src[p->pos] == '-')) {
            p->pos++;
        }
        if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) {
            set_err(p, "invalid exponent");
            return NULL;
        }
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) {
            p->pos++;
        }
    }

    size_t nlen = p->pos - start;
    char stack_tmp[64];
    char *tmp = stack_tmp;
    if (nlen >= sizeof(stack_tmp)) {
        tmp = malloc(nlen + 1);
        if (tmp == NULL) {
            set_err(p, "out of memory");
            return NULL;
        }
    }
    memcpy(tmp, p->src + start, nlen);
    tmp[nlen] = '\0';

    pf_json_val_t *v = NULL;
    if (!is_float) {
        errno = 0;
        char *endptr = NULL;
        long long ll = strtoll(tmp, &endptr, 10);
        if (errno == 0 && endptr == tmp + nlen) {
            v = alloc_val(PF_JSON_INT);
            if (v != NULL) {
                v->u.i = (int64_t)ll;
            }
        }
    }
    if (v == NULL) {
        errno = 0;
        char *endptr = NULL;
        double d = strtod(tmp, &endptr);
        if (errno != 0 || endptr != tmp + nlen) {
            if (tmp != stack_tmp) free(tmp);
            set_err(p, "number out of range");
            return NULL;
        }
        v = alloc_val(PF_JSON_DOUBLE);
        if (v != NULL) {
            v->u.d = d;
        }
    }

    if (tmp != stack_tmp) {
        free(tmp);
    }
    if (v == NULL) {
        set_err(p, "out of memory");
    }
    return v;
}

static pf_json_val_t *parse_array(parser_t *p, int depth) {
    p->pos++; /* consume '[' */
    pf_json_val_t *arr = alloc_val(PF_JSON_ARRAY);
    if (arr == NULL) {
        set_err(p, "out of memory");
        return NULL;
    }
    skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == ']') {
        p->pos++;
        return arr;
    }

    size_t cap = 0;
    for (;;) {
        skip_ws(p);
        pf_json_val_t *item = parse_value(p, depth + 1);
        if (item == NULL) {
            pf_json_free(arr);
            return NULL;
        }
        if (arr->u.arr.count == cap) {
            size_t new_cap = cap ? cap * 2 : 8;
            pf_json_val_t **grown = realloc(arr->u.arr.items, new_cap * sizeof(*grown));
            if (grown == NULL) {
                pf_json_free(item);
                pf_json_free(arr);
                set_err(p, "out of memory");
                return NULL;
            }
            arr->u.arr.items = grown;
            cap = new_cap;
        }
        arr->u.arr.items[arr->u.arr.count++] = item;

        skip_ws(p);
        if (p->pos >= p->len) {
            set_err(p, "unterminated array");
            pf_json_free(arr);
            return NULL;
        }
        if (p->src[p->pos] == ']') {
            p->pos++;
            return arr;
        }
        if (p->src[p->pos] != ',') {
            set_err(p, "expected ',' or ']' in array");
            pf_json_free(arr);
            return NULL;
        }
        p->pos++;
    }
}

static pf_json_val_t *parse_object(parser_t *p, int depth) {
    p->pos++; /* consume '{' */
    pf_json_val_t *obj = alloc_val(PF_JSON_OBJECT);
    if (obj == NULL) {
        set_err(p, "out of memory");
        return NULL;
    }
    skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == '}') {
        p->pos++;
        return obj;
    }

    size_t cap = 0;
    for (;;) {
        skip_ws(p);
        char *key = NULL;
        size_t key_len = 0;
        if (parse_raw_string(p, &key, &key_len) != 0) {
            pf_json_free(obj);
            return NULL;
        }
        skip_ws(p);
        if (p->pos >= p->len || p->src[p->pos] != ':') {
            free(key);
            set_err(p, "expected ':' after object key");
            pf_json_free(obj);
            return NULL;
        }
        p->pos++;
        skip_ws(p);
        pf_json_val_t *val = parse_value(p, depth + 1);
        if (val == NULL) {
            free(key);
            pf_json_free(obj);
            return NULL;
        }
        if (obj->u.obj.count == cap) {
            size_t new_cap = cap ? cap * 2 : 8;
            pf_json_member_t *grown = realloc(obj->u.obj.members, new_cap * sizeof(*grown));
            if (grown == NULL) {
                free(key);
                pf_json_free(val);
                pf_json_free(obj);
                set_err(p, "out of memory");
                return NULL;
            }
            obj->u.obj.members = grown;
            cap = new_cap;
        }
        obj->u.obj.members[obj->u.obj.count].key = key;
        obj->u.obj.members[obj->u.obj.count].val = val;
        obj->u.obj.count++;

        skip_ws(p);
        if (p->pos >= p->len) {
            set_err(p, "unterminated object");
            pf_json_free(obj);
            return NULL;
        }
        if (p->src[p->pos] == '}') {
            p->pos++;
            return obj;
        }
        if (p->src[p->pos] != ',') {
            set_err(p, "expected ',' or '}' in object");
            pf_json_free(obj);
            return NULL;
        }
        p->pos++;
    }
}

static pf_json_val_t *parse_value(parser_t *p, int depth) {
    if (depth > PF_JSON_MAX_DEPTH) {
        set_err(p, "maximum JSON nesting depth exceeded");
        return NULL;
    }
    skip_ws(p);
    if (p->pos >= p->len) {
        set_err(p, "unexpected end of JSON");
        return NULL;
    }
    char c = p->src[p->pos];
    if (c == '{') {
        return parse_object(p, depth);
    }
    if (c == '[') {
        return parse_array(p, depth);
    }
    if (c == '"') {
        char *s = NULL;
        size_t slen = 0;
        if (parse_raw_string(p, &s, &slen) != 0) {
            return NULL;
        }
        pf_json_val_t *v = alloc_val(PF_JSON_STRING);
        if (v == NULL) {
            free(s);
            set_err(p, "out of memory");
            return NULL;
        }
        v->u.s.data = s;
        v->u.s.len = slen;
        return v;
    }
    if (c == 't' && p->pos + 4 <= p->len && memcmp(p->src + p->pos, "true", 4) == 0) {
        p->pos += 4;
        pf_json_val_t *v = alloc_val(PF_JSON_BOOL);
        if (v == NULL) {
            set_err(p, "out of memory");
            return NULL;
        }
        v->u.b = true;
        return v;
    }
    if (c == 'f' && p->pos + 5 <= p->len && memcmp(p->src + p->pos, "false", 5) == 0) {
        p->pos += 5;
        pf_json_val_t *v = alloc_val(PF_JSON_BOOL);
        if (v == NULL) {
            set_err(p, "out of memory");
            return NULL;
        }
        v->u.b = false;
        return v;
    }
    if (c == 'n' && p->pos + 4 <= p->len && memcmp(p->src + p->pos, "null", 4) == 0) {
        p->pos += 4;
        pf_json_val_t *v = alloc_val(PF_JSON_NULL);
        if (v == NULL) {
            set_err(p, "out of memory");
        }
        return v;
    }
    if (c == '-' || isdigit((unsigned char)c)) {
        return parse_number(p);
    }
    set_err(p, "unexpected token");
    return NULL;
}

pf_json_val_t *pf_json_parse(const char *src, size_t len, char *errbuf, size_t errbuf_sz) {
    if (errbuf != NULL && errbuf_sz > 0) {
        errbuf[0] = '\0';
    }
    if (src == NULL) {
        if (errbuf != NULL && errbuf_sz > 0) {
            snprintf(errbuf, errbuf_sz, "null JSON input");
        }
        return NULL;
    }
    parser_t p = {
        .src = src,
        .len = len,
        .pos = 0,
        .errbuf = errbuf,
        .errbuf_sz = errbuf_sz,
    };
    pf_json_val_t *root = parse_value(&p, 0);
    if (root == NULL) {
        return NULL;
    }
    skip_ws(&p);
    if (p.pos != p.len) {
        set_err(&p, "trailing garbage after JSON value");
        pf_json_free(root);
        return NULL;
    }
    return root;
}

void pf_json_free(pf_json_val_t *v) {
    if (v == NULL) {
        return;
    }
    switch (v->type) {
        case PF_JSON_STRING:
            free(v->u.s.data);
            break;
        case PF_JSON_ARRAY:
            for (size_t i = 0; i < v->u.arr.count; i++) {
                pf_json_free(v->u.arr.items[i]);
            }
            free(v->u.arr.items);
            break;
        case PF_JSON_OBJECT:
            for (size_t i = 0; i < v->u.obj.count; i++) {
                free(v->u.obj.members[i].key);
                pf_json_free(v->u.obj.members[i].val);
            }
            free(v->u.obj.members);
            break;
        default:
            break;
    }
    free(v);
}

const pf_json_val_t *pf_json_obj_get(const pf_json_val_t *obj, const char *key) {
    if (obj == NULL || obj->type != PF_JSON_OBJECT || key == NULL) {
        return NULL;
    }
    /* Return last matching key if duplicated (RFC 8259 / Python json.loads convention). */
    const pf_json_val_t *found = NULL;
    for (size_t i = 0; i < obj->u.obj.count; i++) {
        if (strcmp(obj->u.obj.members[i].key, key) == 0) {
            found = obj->u.obj.members[i].val;
        }
    }
    return found;
}

const char *pf_json_as_str(const pf_json_val_t *v, size_t *out_len) {
    if (v == NULL || v->type != PF_JSON_STRING) {
        return NULL;
    }
    if (out_len != NULL) {
        *out_len = v->u.s.len;
    }
    return v->u.s.data;
}

bool pf_json_as_int64(const pf_json_val_t *v, int64_t *out) {
    if (v == NULL || v->type != PF_JSON_INT) {
        return false;
    }
    if (out != NULL) {
        *out = v->u.i;
    }
    return true;
}

bool pf_json_as_bool(const pf_json_val_t *v, bool *out) {
    if (v == NULL || v->type != PF_JSON_BOOL) {
        return false;
    }
    if (out != NULL) {
        *out = v->u.b;
    }
    return true;
}
