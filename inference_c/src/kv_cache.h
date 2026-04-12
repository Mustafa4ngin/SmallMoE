/*
 * kv_cache.h -- Qwen3-8B-BitNet C inference engine
 *
 * KV cache for autoregressive generation.
 * Supports full-precision and TurboQuant compressed modes.
 */

#ifndef KV_CACHE_H
#define KV_CACHE_H

#include <stdint.h>
#include <stddef.h>

/* ============================================================================
 * KV Cache (full precision)
 * ============================================================================ */

typedef struct {
    float *K;              /* (max_seq_len, num_kv_heads, head_dim) */
    float *V;              /* (max_seq_len, num_kv_heads, head_dim) */
} LayerKVCache;

typedef struct {
    int num_layers;
    int max_seq_len;
    int num_kv_heads;
    int head_dim;

    int seq_len;           /* current cached sequence length */

    LayerKVCache *layers;  /* [num_layers] */
} KVCache;

/* Init / Free */
int  kv_cache_init(KVCache *cache, int num_layers, int max_seq_len,
                   int num_kv_heads, int head_dim);
void kv_cache_free(KVCache *cache);

/* Operations */
void kv_cache_reset(KVCache *cache);
int  kv_cache_append(KVCache *cache, int layer_idx, int seq_len,
                     const float *K_in, const float *V_in);
void kv_cache_get(const KVCache *cache, int layer_idx,
                  const float **K_out, const float **V_out);

static inline int kv_cache_len(const KVCache *cache) {
    return cache->seq_len;
}

size_t kv_cache_mem_size(int num_layers, int max_seq_len,
                         int num_kv_heads, int head_dim);

/* ============================================================================
 * TurboQuant KV Cache (4-bit compressed)
 * ============================================================================
 * Keeps recent tokens in full precision, compresses older tokens
 * using scalar quantization (norm + indices per vector).
 *
 * Storage per compressed vector: head_dim * bits / 8 + 4 bytes (norm)
 * vs full precision: head_dim * 4 bytes
 * Compression ratio: ~4x for bits=4, head_dim=128
 */

#define TQ_MAX_LEVELS 16   /* 2^4 = 16 for 4-bit */

typedef struct {
    /* Compressed storage: indices + norms */
    uint8_t *indices;      /* (compressed_len, num_kv_heads, head_dim) uint8 */
    float   *norms;        /* (compressed_len, num_kv_heads) float */
    int      compressed_len;

    /* Recent full-precision buffer */
    float   *recent_K;     /* (keep_recent, num_kv_heads, head_dim) */
    float   *recent_V;
    int      recent_len;

    /* Decompressed buffer for attention (rebuilt each step) */
    float   *full_K;       /* (total_len, num_kv_heads, head_dim) */
    float   *full_V;
} TQLayerCache;

typedef struct {
    int num_layers;
    int max_seq_len;
    int num_kv_heads;
    int head_dim;
    int bits;              /* quantization bits (default 4) */
    int keep_recent;       /* full-precision recent tokens (default 64) */
    int n_levels;          /* 2^bits */

    int seq_len;           /* total cached sequence length */

    /* Lloyd-Max centroids for N(0, 1/d) */
    float centroids[TQ_MAX_LEVELS];

    /* Rotation matrix (head_dim x head_dim) */
    float *rotation;

    TQLayerCache *layers;  /* [num_layers] */
} TQKVCache;

int  tq_cache_init(TQKVCache *cache, int num_layers, int max_seq_len,
                   int num_kv_heads, int head_dim, int bits, int keep_recent);
void tq_cache_free(TQKVCache *cache);
void tq_cache_reset(TQKVCache *cache);

/* Append new K,V and get full (decompressed) K,V for attention */
int  tq_cache_append(TQKVCache *cache, int layer_idx, int new_len,
                     const float *K_in, const float *V_in);
void tq_cache_get(TQKVCache *cache, int layer_idx,
                  const float **K_out, const float **V_out, int *total_len);

size_t tq_cache_mem_size(int num_layers, int max_seq_len,
                         int num_kv_heads, int head_dim, int bits, int keep_recent);

#endif /* KV_CACHE_H */
