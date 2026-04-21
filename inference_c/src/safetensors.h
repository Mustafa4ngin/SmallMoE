/*
 * safetensors.h — Qwen3.5-2B GwenBitNet C inference engine
 *
 * Safetensors file reader. Minimal implementation.
 * Format: [uint64 LE header_len][JSON header][tensor data]
 */

#ifndef SAFETENSORS_H
#define SAFETENSORS_H

#include <stdint.h>
#include <stddef.h>

/* ============================================================================
 * Safetensors
 * ============================================================================
 * Each tensor has:
 *   - name (string)
 *   - dtype: "F16", "F32", "U8", etc.
 *   - shape: [dim0, dim1, ...]
 *   - data_offsets: [start, end] in bytes from tensor data start
 */

#define ST_MAX_TENSORS 1024
#define ST_MAX_NAME 128
#define ST_MAX_DIMS 8

typedef enum {
    ST_DTYPE_F16 = 0,
    ST_DTYPE_F32 = 1,
    ST_DTYPE_BF16 = 2,
    ST_DTYPE_U8  = 3,
    ST_DTYPE_I8  = 4,
    ST_DTYPE_I32 = 5,
    ST_DTYPE_UNKNOWN = -1,
} StDtype;

typedef struct {
    char    name[ST_MAX_NAME];
    StDtype dtype;
    int     ndim;
    int     shape[ST_MAX_DIMS];
    size_t  offset;   /* byte offset in data section */
    size_t  size;     /* byte size */
} StTensor;

typedef struct {
    int       num_tensors;
    StTensor  tensors[ST_MAX_TENSORS];

    /* Raw file mapping */
    int       fd;
    void     *map;
    size_t    map_size;

    /* Header info */
    size_t    header_len;
    size_t    data_start;  /* offset where tensor data begins */
} Safetensors;

/* ============================================================================
 * Open / Close
 * ============================================================================ */

int  safetensors_open(Safetensors *st, const char *path);
void safetensors_close(Safetensors *st);

/* ============================================================================
 * Access
 * ============================================================================ */

/* Find tensor by name. Returns 0 on success, -1 if not found. */
int safetensors_get_tensor(Safetensors *st, const char *name, StTensor *out);

/* Get raw data pointer for a tensor (offset into map) */
void* safetensors_data_ptr(Safetensors *st, const StTensor *tensor);

/* ============================================================================
 * Helpers
 * ============================================================================ */

const char* safetensors_dtype_name(StDtype dt);
size_t      safetensors_tensor_nbytes(const StTensor *t);

#endif /* SAFETENSORS_H */
