/*
 * kv_cache.c — Qwen3-8B-BitNet C inference engine
 *
 * KV cache implementation.
 */

#include <stdlib.h>
#include "kv_cache.h"

/* ============================================================================
 * Init / Free
 * ============================================================================ */

int kv_cache_init(KVCache *cache, int num_layers, int max_seq_len,
                  int num_kv_heads, int head_dim) {
    cache->num_layers = num_layers;
    cache->max_seq_len = max_seq_len;
    cache->num_kv_heads = num_kv_heads;
    cache->head_dim = head_dim;
    cache->seq_len = 0;

    cache->layers = (LayerKVCache *)calloc(num_layers, sizeof(LayerKVCache));
    if (cache->layers == NULL) return -1;

    size_t layer_size = (size_t)max_seq_len * num_kv_heads * head_dim * sizeof(float);

    for (int l = 0; l < num_layers; l++) {
        cache->layers[l].K = (float *)malloc(layer_size);
        cache->layers[l].V = (float *)malloc(layer_size);
        if (cache->layers[l].K == NULL || cache->layers[l].V == NULL) {
            kv_cache_free(cache);
            return -1;
        }
    }

    return 0;
}

void kv_cache_free(KVCache *cache) {
    if (cache->layers == NULL) return;

    for (int l = 0; l < cache->num_layers; l++) {
        free(cache->layers[l].K);
        free(cache->layers[l].V);
    }
    free(cache->layers);

    cache->layers = NULL;
    cache->num_layers = 0;
    cache->seq_len = 0;
}

/* ============================================================================
 * Operations
 * ============================================================================ */

void kv_cache_reset(KVCache *cache) {
    cache->seq_len = 0;
}

int kv_cache_append(KVCache *cache, int layer_idx, int seq_len,
                    const float *K_in,
                    const float *V_in) {
    if (cache->seq_len + seq_len > cache->max_seq_len) return -1;
    if (layer_idx < 0 || layer_idx >= cache->num_layers) return -1;
    if (seq_len <= 0) return cache->seq_len;

    int pos = cache->seq_len;
    size_t kv_size = (size_t)cache->num_kv_heads * cache->head_dim;

    /* Append each token to cache */
    for (int s = 0; s < seq_len; s++) {
        size_t offset = (size_t)(pos + s) * kv_size;
        float *K_dst = cache->layers[layer_idx].K + offset;
        float *V_dst = cache->layers[layer_idx].V + offset;
        const float *K_src = K_in + (size_t)s * kv_size;
        const float *V_src = V_in + (size_t)s * kv_size;

        for (size_t i = 0; i < kv_size; i++) {
            K_dst[i] = K_src[i];
            V_dst[i] = V_src[i];
        }
    }

    /* Increment seq_len after EVERY layer append.
     * All layers append to the same position (pos = seq_len before increment).
     * After increment, next layer appends to the NEXT position — but we want same slot.
     * Fix: use pos = seq_len - seq_len (i.e., old value) for ALL layers.
     * Actually: track old_seq_len before first append, use that for all layers.
     * Simpler: caller saves old_len, passes to append as base_pos.
     * For now: increment only on last layer (original design). Caller must handle.
     */
    if (layer_idx == cache->num_layers - 1) {
        cache->seq_len += seq_len;
    }
    return cache->seq_len;
}

void kv_cache_get(const KVCache *cache, int layer_idx,
                  const float **K_out, const float **V_out) {
    if (layer_idx < 0 || layer_idx >= cache->num_layers) {
        *K_out = NULL;
        *V_out = NULL;
        return;
    }
    *K_out = cache->layers[layer_idx].K;
    *V_out = cache->layers[layer_idx].V;
}

size_t kv_cache_mem_size(int num_layers, int max_seq_len,
                         int num_kv_heads, int head_dim) {
    size_t per_layer = (size_t)max_seq_len * num_kv_heads * head_dim * sizeof(float);
    return (size_t)num_layers * per_layer * 2;  /* K + V */
}
