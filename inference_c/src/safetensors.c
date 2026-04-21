/*
 * safetensors.c — Qwen3.5-2B GwenBitNet C inference engine
 *
 * Safetensors file reader implementation.
 *
 * Part of Qwen3.5-2B GwenBitNet C inference engine.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>
#include "safetensors.h"

/* ============================================================================
 * Helpers
 * ============================================================================ */

const char* safetensors_dtype_name(StDtype dt) {
    switch (dt) {
        case ST_DTYPE_F16: return "F16";
        case ST_DTYPE_F32: return "F32";
        case ST_DTYPE_U8:  return "U8";
        case ST_DTYPE_I8:  return "I8";
        case ST_DTYPE_I32: return "I32";
        default: return "UNKNOWN";
    }
}

size_t safetensors_tensor_nbytes(const StTensor *t) {
    size_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= (size_t)t->shape[i];
    switch (t->dtype) {
        case ST_DTYPE_F16:
        case ST_DTYPE_BF16: return n * 2;
        case ST_DTYPE_F32:  return n * 4;
        case ST_DTYPE_U8:
        case ST_DTYPE_I8:   return n;
        case ST_DTYPE_I32:  return n * 4;
        default: return 0;
    }
}

static StDtype parse_dtype(const char *s) {
    if (strcmp(s, "F16")  == 0) return ST_DTYPE_F16;
    if (strcmp(s, "F32")  == 0) return ST_DTYPE_F32;
    if (strcmp(s, "BF16") == 0) return ST_DTYPE_BF16;
    if (strcmp(s, "U8")   == 0) return ST_DTYPE_U8;
    if (strcmp(s, "I8")   == 0) return ST_DTYPE_I8;
    if (strcmp(s, "I32")  == 0) return ST_DTYPE_I32;
    return ST_DTYPE_UNKNOWN;
}

/* Minimal JSON parser for safetensors header.
 * Extracts tensors into st->tensors array. */
static int parse_header(Safetensors *st, const char *json, size_t len) {
    st->num_tensors = 0;

    /* Scan for tensor entries: "name": { ... } */
    const char *p = json;
    const char *end = json + len;

    while (p < end && st->num_tensors < ST_MAX_TENSORS) {
        /* Find next "tensor_name": { */
        const char *name_start = strstr(p, "\"");
        if (!name_start || name_start >= end) break;
        name_start++;

        /* Extract name (until next " before :) */
        const char *name_end = strstr(name_start, "\"");
        if (!name_end || name_end >= end) break;

        /* Check if this is a tensor (followed by : { with "dtype") */
        const char *after = name_end + 1;
        while (after < end && (*after == ' ' || *after == '\t' || *after == '\n')) after++;
        if (after >= end || *after != ':') { p = name_end + 1; continue; }
        after++;
        while (after < end && (*after == ' ' || *after == '\t' || *after == '\n')) after++;
        if (after >= end || *after != '{') { p = name_end + 1; continue; }

        /* This looks like a tensor entry. Extract name. */
        int name_len = name_end - name_start;
        if (name_len >= ST_MAX_NAME) name_len = ST_MAX_NAME - 1;
        strncpy(st->tensors[st->num_tensors].name, name_start, name_len);
        st->tensors[st->num_tensors].name[name_len] = '\0';

        /* Find dtype inside this object */
        const char *obj_start = after;
        const char *obj_end = obj_start;
        int depth = 1;
        obj_end++;
        while (obj_end < end && depth > 0) {
            if (*obj_end == '{') depth++;
            if (*obj_end == '}') depth--;
            obj_end++;
        }

        /* Extract dtype */
        const char *dtype_p = strstr(obj_start, "\"dtype\"");
        StDtype dtype = ST_DTYPE_UNKNOWN;
        if (dtype_p && dtype_p < obj_end) {
            dtype_p = strstr(dtype_p, ":");
            if (dtype_p) {
                dtype_p++;
                while (*dtype_p && (*dtype_p == ' ' || *dtype_p == '"')) dtype_p++;
                char dtstr[16];
                int di = 0;
                while (*dtype_p && *dtype_p != '"' && di < 15) dtstr[di++] = *dtype_p++;
                dtstr[di] = '\0';
                dtype = parse_dtype(dtstr);
            }
        }
        st->tensors[st->num_tensors].dtype = dtype;

        /* Extract shape */
        const char *shape_p = strstr(obj_start, "\"shape\"");
        int ndim = 0;
        if (shape_p && shape_p < obj_end) {
            shape_p = strstr(shape_p, "[");
            if (shape_p) {
                shape_p++;
                while (shape_p < obj_end && *shape_p != ']') {
                    while (shape_p < obj_end && (*shape_p == ' ' || *shape_p == ',')) shape_p++;
                    if (shape_p >= obj_end || *shape_p == ']') break;
                    st->tensors[st->num_tensors].shape[ndim++] = atoi(shape_p);
                    while (shape_p < obj_end && *shape_p >= '0' && *shape_p <= '9') shape_p++;
                }
            }
        }
        st->tensors[st->num_tensors].ndim = ndim;

        /* Extract data_offsets */
        const char *off_p = strstr(obj_start, "\"data_offsets\"");
        if (off_p && off_p < obj_end) {
            off_p = strstr(off_p, "[");
            if (off_p) {
                off_p++;
                size_t start = (size_t)atoll(off_p);
                while (off_p < obj_end && *off_p != ',') off_p++;
                off_p++;
                size_t end_off = (size_t)atoll(off_p);
                st->tensors[st->num_tensors].offset = start;
                st->tensors[st->num_tensors].size = end_off - start;
            }
        }

        st->num_tensors++;
        p = obj_end;
    }

    return 0;
}

/* ============================================================================
 * Open / Close
 * ============================================================================ */

int safetensors_open(Safetensors *st, const char *path) {
    memset(st, 0, sizeof(*st));

    st->fd = open(path, O_RDONLY);
    if (st->fd < 0) return -1;

    struct stat sb;
    if (fstat(st->fd, &sb) < 0) { close(st->fd); return -1; }
    st->map_size = sb.st_size;

    st->map = mmap(NULL, st->map_size, PROT_READ, MAP_PRIVATE, st->fd, 0);
    if (st->map == MAP_FAILED) { close(st->fd); return -1; }

    /* Hint sequential access: layers are read in order during forward pass.
     * Helps kernel prefetch next layer's pages while current layer runs. */
    madvise(st->map, st->map_size, MADV_SEQUENTIAL);

    /* Validate minimum file size */
    if (st->map_size < 8) {
        fprintf(stderr, "Error: safetensors file too small (%zu bytes)\n", st->map_size);
        munmap(st->map, st->map_size); close(st->fd); return -1;
    }

    /* Read header length */
    uint64_t header_len;
    memcpy(&header_len, st->map, 8);
    if (header_len > st->map_size - 8 || header_len > 100 * 1024 * 1024) {
        fprintf(stderr, "Error: invalid safetensors header length (%llu)\n",
                (unsigned long long)header_len);
        munmap(st->map, st->map_size); close(st->fd); return -1;
    }
    st->header_len = (size_t)header_len;
    st->data_start = 8 + st->header_len;

    /* Parse JSON header */
    const char *json = (const char *)st->map + 8;
    parse_header(st, json, st->header_len);

    return 0;
}

void safetensors_close(Safetensors *st) {
    if (st->map && st->map != MAP_FAILED) {
        munmap(st->map, st->map_size);
    }
    if (st->fd >= 0) close(st->fd);
    memset(st, 0, sizeof(*st));
}

/* ============================================================================
 * Access
 * ============================================================================ */

int safetensors_get_tensor(Safetensors *st, const char *name, StTensor *out) {
    for (int i = 0; i < st->num_tensors; i++) {
        if (strcmp(st->tensors[i].name, name) == 0) {
            if (out) *out = st->tensors[i];
            return 0;
        }
    }
    return -1;
}

void* safetensors_data_ptr(Safetensors *st, const StTensor *tensor) {
    if (!st->map || !tensor) return NULL;
    size_t end = st->data_start + tensor->offset + tensor->size;
    if (end > st->map_size) {
        fprintf(stderr, "Error: tensor '%s' exceeds file bounds\n", tensor->name);
        return NULL;
    }
    return (char *)st->map + st->data_start + tensor->offset;
}
