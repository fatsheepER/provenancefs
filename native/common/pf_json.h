#ifndef PF_COMMON_JSON_H
#define PF_COMMON_JSON_H

#include "pf_buf.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* JSON writer helpers */
int pf_json_append_string(pf_buf_t *b, const char *s, size_t len);
int pf_json_append_cstr(pf_buf_t *b, const char *s);
int pf_json_append_int64(pf_buf_t *b, int64_t v);
int pf_json_append_uint64(pf_buf_t *b, uint64_t v);
int pf_json_append_bool(pf_buf_t *b, bool v);

/* Minimal strict JSON DOM parser */
typedef enum {
    PF_JSON_NULL = 0,
    PF_JSON_BOOL,
    PF_JSON_INT,
    PF_JSON_DOUBLE,
    PF_JSON_STRING,
    PF_JSON_ARRAY,
    PF_JSON_OBJECT
} pf_json_type_t;

typedef struct pf_json_val pf_json_val_t;

typedef struct {
    char *key;
    pf_json_val_t *val;
} pf_json_member_t;

struct pf_json_val {
    pf_json_type_t type;
    union {
        bool b;
        int64_t i;
        double d;
        struct {
            char *data;
            size_t len;
        } s;
        struct {
            pf_json_val_t **items;
            size_t count;
        } arr;
        struct {
            pf_json_member_t *members;
            size_t count;
        } obj;
    } u;
};

pf_json_val_t *pf_json_parse(const char *src, size_t len, char *errbuf, size_t errbuf_sz);
void pf_json_free(pf_json_val_t *v);

const pf_json_val_t *pf_json_obj_get(const pf_json_val_t *obj, const char *key);
const char *pf_json_as_str(const pf_json_val_t *v, size_t *out_len);
bool pf_json_as_int64(const pf_json_val_t *v, int64_t *out);
bool pf_json_as_bool(const pf_json_val_t *v, bool *out);

#endif /* PF_COMMON_JSON_H */
