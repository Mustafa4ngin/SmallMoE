/*
 * kv_cache.h — Qwen3-8B-BitNet C inference engine
 *
 * KV cache for autoregressive generation.
 * Stores K and V for each layer to avoid recomputation.
 */

#ifndef KV_CACHE_H
#define KV_CACHE_H

#include <stdint.h>
#include <stddef.h>

/* ============================================================================
 * KV Cache
 * ============================================================================
 * For each layer, we cache all previous K and V vectors.
 * During generation:
 *   - Prefill: compute K,V for all prompt tokens, store in cache
 *   - Decode: compute K,V for new token, append to cache, reuse old K,V
 *
 * Shape per layer: (max_seq_len, num_kv_heads, head_dim)
 */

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

/* ============================================================================
 * Init / Free
 * ============================================================================ */

int  kv_cache_init(KVCache *cache, int num_layers, int max_seq_len,
                   int num_kv_heads, int head_dim);
void kv_cache_free(KVCache *cache);

/* ============================================================================
 * Operations
 * ============================================================================ */

/* Reset seq_len to 0 (clear cache, keep allocated buffers) */
void kv_cache_reset(KVCache *cache);

/* Append new K,V vectors for a layer at current seq_len position.
 * layer_idx: which layer (0..num_layers-1)
 * K_in, V_in: (seq_len, num_kv_heads, head_dim) — batch of tokens
 * Returns: new seq_len (or -1 on error)
 */
int kv_cache_append(KVCache *cache, int layer_idx, int seq_len,
                    const float *K_in,
                    const float *V_in);

/* Get pointer to cached K,V for a layer.
 * K_out, V_out: pointers set to (seq_len, num_kv_heads, head_dim)
 */
void kv_cache_get(const KVCache *cache, int layer_idx,
                  const float **K_out, const float **V_out);

/* Get current sequence length */
static inline int kv_cache_len(const KVCache *cache) {
    return cache->seq_len;
}

/* ============================================================================
 * Memory size
 * ============================================================================ */

size_t kv_cache_mem_size(int num_layers, int max_seq_len,
                         int num_kv_heads, int head_dim);

#endif /* KV_CACHE_H */
