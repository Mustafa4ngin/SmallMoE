/*
 * kv_cache.c — Qwen3-8B-BitNet C inference engine
 *
 * KV cache implementation.
 */

#include <stdlib.h>
#include <string.h>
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

        memcpy(K_dst, K_src, kv_size * sizeof(float));
        memcpy(V_dst, V_src, kv_size * sizeof(float));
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

/* ============================================================================
 * TurboQuant KV Cache
 * ============================================================================ */

#include <math.h>
#include <string.h>

/* Lloyd-Max centroids for N(0, sigma^2) where sigma = 1/sqrt(dim) */
static void compute_lloyd_max_centroids(float *centroids, int n_levels, int dim) {
    float sigma = 1.0f / sqrtf((float)dim);
    float lo = -3.5f * sigma;
    float hi =  3.5f * sigma;

    /* Initialize uniformly */
    for (int i = 0; i < n_levels; i++) {
        centroids[i] = lo + (hi - lo) * ((float)i + 0.5f) / (float)n_levels;
    }

    float inv_2sigma2 = 1.0f / (2.0f * sigma * sigma);
    float norm_const = 1.0f / (sigma * sqrtf(2.0f * 3.14159265f));

    #define N_QUAD 500
    /* Iterate Lloyd-Max */
    for (int iter = 0; iter < 100; iter++) {
        /* Compute boundaries (midpoints) */
        float edges[TQ_MAX_LEVELS + 1];
        edges[0] = lo * 3.0f;
        edges[n_levels] = hi * 3.0f;
        for (int i = 0; i < n_levels - 1; i++) {
            edges[i + 1] = (centroids[i] + centroids[i + 1]) * 0.5f;
        }

        /* Update centroids */
        float max_shift = 0.0f;
        for (int i = 0; i < n_levels; i++) {
            float a = edges[i], b = edges[i + 1];
            if (b <= a) continue;
            float dx = (b - a) / N_QUAD;
            float num = 0.0f, den = 0.0f;
            for (int k = 0; k <= N_QUAD; k++) {
                float x = a + k * dx;
                float pdf = norm_const * expf(-x * x * inv_2sigma2);
                float w = (k == 0 || k == N_QUAD) ? 0.5f : 1.0f;
                num += w * x * pdf * dx;
                den += w * pdf * dx;
            }
            if (den > 1e-15f) {
                float new_c = num / den;
                float shift = fabsf(new_c - centroids[i]);
                if (shift > max_shift) max_shift = shift;
                centroids[i] = new_c;
            }
        }
        if (max_shift < 1e-10f) break;
    }
    #undef N_QUAD
}

/* Simple random orthogonal matrix via QR (Gram-Schmidt) */
static float *generate_rotation_matrix(int dim, int seed) {
    float *Q = (float *)malloc((size_t)dim * dim * sizeof(float));

    /* Generate random matrix with simple LCG */
    uint32_t rng = (uint32_t)seed;
    for (int i = 0; i < dim * dim; i++) {
        rng = rng * 1103515245 + 12345;
        /* Box-Muller approximation: uniform -> gaussian-ish */
        float u1 = ((rng >> 16) & 0x7FFF) / 32768.0f + 0.0001f;
        rng = rng * 1103515245 + 12345;
        float u2 = ((rng >> 16) & 0x7FFF) / 32768.0f;
        Q[i] = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    }

    /* Gram-Schmidt orthogonalization */
    for (int i = 0; i < dim; i++) {
        float *qi = Q + i * dim;
        for (int j = 0; j < i; j++) {
            float *qj = Q + j * dim;
            float dot = 0.0f;
            for (int k = 0; k < dim; k++) dot += qi[k] * qj[k];
            for (int k = 0; k < dim; k++) qi[k] -= dot * qj[k];
        }
        float norm = 0.0f;
        for (int k = 0; k < dim; k++) norm += qi[k] * qi[k];
        norm = 1.0f / sqrtf(norm + 1e-10f);
        for (int k = 0; k < dim; k++) qi[k] *= norm;
    }

    return Q;
}

int tq_cache_init(TQKVCache *cache, int num_layers, int max_seq_len,
                  int num_kv_heads, int head_dim, int bits, int keep_recent) {
    memset(cache, 0, sizeof(*cache));
    if (bits < 1 || bits > 4) return -1;
    if (keep_recent < 1) return -1;
    cache->num_layers = num_layers;
    cache->max_seq_len = max_seq_len;
    cache->num_kv_heads = num_kv_heads;
    cache->head_dim = head_dim;
    cache->bits = bits;
    cache->keep_recent = keep_recent;
    cache->n_levels = 1 << bits;
    cache->seq_len = 0;

    /* Compute Lloyd-Max centroids */
    compute_lloyd_max_centroids(cache->centroids, cache->n_levels, head_dim);

    /* Generate rotation matrix */
    cache->rotation = generate_rotation_matrix(head_dim, 42);

    /* Allocate per-layer caches */
    size_t kv_dim = (size_t)num_kv_heads * head_dim;
    int max_compressed = max_seq_len;  /* worst case */

    cache->layers = (TQLayerCache *)calloc(num_layers, sizeof(TQLayerCache));
    for (int l = 0; l < num_layers; l++) {
        TQLayerCache *lc = &cache->layers[l];
        /* Compressed storage (K only for now, V separate) */
        lc->indices = (uint8_t *)malloc((size_t)max_compressed * kv_dim * 2);  /* K+V */
        lc->norms = (float *)malloc((size_t)max_compressed * num_kv_heads * 2 * sizeof(float));
        lc->compressed_len = 0;

        /* Recent buffer */
        lc->recent_K = (float *)malloc((size_t)keep_recent * kv_dim * sizeof(float));
        lc->recent_V = (float *)malloc((size_t)keep_recent * kv_dim * sizeof(float));
        lc->recent_len = 0;

        /* Full decompressed buffer */
        lc->full_K = (float *)malloc((size_t)max_seq_len * kv_dim * sizeof(float));
        lc->full_V = (float *)malloc((size_t)max_seq_len * kv_dim * sizeof(float));
    }

    return 0;
}

void tq_cache_free(TQKVCache *cache) {
    if (cache->layers) {
        for (int l = 0; l < cache->num_layers; l++) {
            TQLayerCache *lc = &cache->layers[l];
            free(lc->indices); free(lc->norms);
            free(lc->recent_K); free(lc->recent_V);
            free(lc->full_K); free(lc->full_V);
        }
        free(cache->layers);
    }
    free(cache->rotation);
    memset(cache, 0, sizeof(*cache));
}

void tq_cache_reset(TQKVCache *cache) {
    cache->seq_len = 0;
    for (int l = 0; l < cache->num_layers; l++) {
        cache->layers[l].compressed_len = 0;
        cache->layers[l].recent_len = 0;
    }
}

/* Quantize a single vector: rotate, normalize, find nearest centroid */
static void tq_quantize_vector(const float *input, int dim,
                                const float *rotation, const float *centroids,
                                int n_levels,
                                uint8_t *indices_out, float *norm_out) {
    /* Compute L2 norm */
    float norm_sq = 0.0f;
    for (int i = 0; i < dim; i++) norm_sq += input[i] * input[i];
    float norm = sqrtf(norm_sq + 1e-8f);
    *norm_out = norm;

    /* Normalize to unit sphere */
    float inv_norm = 1.0f / (norm + 1e-8f);

    /* Rotate (matrix-vector multiply) and quantize in one pass */
    for (int i = 0; i < dim; i++) {
        /* Compute rotated coordinate i */
        float rotated = 0.0f;
        const float *rot_row = rotation + i * dim;
        for (int j = 0; j < dim; j++) {
            rotated += rot_row[j] * input[j] * inv_norm;
        }

        /* Find nearest centroid */
        int best = 0;
        float best_dist = fabsf(rotated - centroids[0]);
        for (int c = 1; c < n_levels; c++) {
            float dist = fabsf(rotated - centroids[c]);
            if (dist < best_dist) { best_dist = dist; best = c; }
        }
        indices_out[i] = (uint8_t)best;
    }
}

/* Dequantize a single vector: centroid lookup, inverse rotate, scale by norm */
static void tq_dequantize_vector(const uint8_t *indices, float norm, int dim,
                                  const float *rotation, const float *centroids,
                                  float *output) {
    /* Dequantize: indices -> centroid values */
    float rotated_q[256];  /* max head_dim */
    for (int i = 0; i < dim; i++) {
        rotated_q[i] = centroids[indices[i]];
    }

    /* Inverse rotate (transpose of orthogonal matrix) */
    for (int i = 0; i < dim; i++) {
        float val = 0.0f;
        for (int j = 0; j < dim; j++) {
            val += rotation[j * dim + i] * rotated_q[j];  /* R^T */
        }
        output[i] = val * norm;
    }
}

int tq_cache_append(TQKVCache *cache, int layer_idx, int new_len,
                    const float *K_in, const float *V_in) {
    if (layer_idx < 0 || layer_idx >= cache->num_layers) return -1;
    TQLayerCache *lc = &cache->layers[layer_idx];
    int kv_dim = cache->num_kv_heads * cache->head_dim;
    int hd = cache->head_dim;
    int kv_heads = cache->num_kv_heads;

    /* Bounds check: total tokens must not exceed buffer capacity */
    if (lc->compressed_len + lc->recent_len + new_len > cache->max_seq_len) return -1;

    /* Append to recent buffer */
    for (int s = 0; s < new_len; s++) {
        if (lc->recent_len >= cache->keep_recent) {
            /* Compress oldest token in recent buffer */
            int comp_idx = lc->compressed_len;
            for (int h = 0; h < kv_heads; h++) {
                /* Compress K */
                tq_quantize_vector(
                    lc->recent_K + h * hd,  /* first token, head h */
                    hd, cache->rotation, cache->centroids, cache->n_levels,
                    lc->indices + (size_t)comp_idx * kv_dim + h * hd,
                    lc->norms + comp_idx * kv_heads * 2 + h
                );
                /* Compress V */
                tq_quantize_vector(
                    lc->recent_V + h * hd,
                    hd, cache->rotation, cache->centroids, cache->n_levels,
                    lc->indices + (size_t)(cache->max_seq_len * kv_dim) + (size_t)comp_idx * kv_dim + h * hd,
                    lc->norms + comp_idx * kv_heads * 2 + kv_heads + h
                );
            }
            lc->compressed_len++;

            /* Decompress into full buffer (one-time cost per token) */
            for (int hh = 0; hh < kv_heads; hh++) {
                tq_dequantize_vector(
                    lc->indices + (size_t)comp_idx * kv_dim + hh * hd,
                    lc->norms[comp_idx * kv_heads * 2 + hh],
                    hd, cache->rotation, cache->centroids,
                    lc->full_K + (size_t)comp_idx * kv_dim + hh * hd
                );
                tq_dequantize_vector(
                    lc->indices + (size_t)(cache->max_seq_len * kv_dim) + (size_t)comp_idx * kv_dim + hh * hd,
                    lc->norms[comp_idx * kv_heads * 2 + kv_heads + hh],
                    hd, cache->rotation, cache->centroids,
                    lc->full_V + (size_t)comp_idx * kv_dim + hh * hd
                );
            }

            /* Shift recent buffer left by 1 */
            if (lc->recent_len > 1) {
                memmove(lc->recent_K, lc->recent_K + kv_dim,
                        (size_t)(lc->recent_len - 1) * kv_dim * sizeof(float));
                memmove(lc->recent_V, lc->recent_V + kv_dim,
                        (size_t)(lc->recent_len - 1) * kv_dim * sizeof(float));
            }
            lc->recent_len--;
        }

        /* Add new token to recent buffer */
        memcpy(lc->recent_K + (size_t)lc->recent_len * kv_dim,
               K_in + (size_t)s * kv_dim, kv_dim * sizeof(float));
        memcpy(lc->recent_V + (size_t)lc->recent_len * kv_dim,
               V_in + (size_t)s * kv_dim, kv_dim * sizeof(float));
        lc->recent_len++;
    }

    if (layer_idx == cache->num_layers - 1) {
        cache->seq_len += new_len;
    }
    return cache->seq_len;
}

void tq_cache_get(TQKVCache *cache, int layer_idx,
                  const float **K_out, const float **V_out, int *total_len) {
    TQLayerCache *lc = &cache->layers[layer_idx];
    int kv_dim = cache->num_kv_heads * cache->head_dim;

    /* Compressed tokens already decompressed in full_K/full_V during append.
     * Only copy current recent tokens into the tail of the full buffer. */
    if (lc->recent_len > 0) {
        memcpy(lc->full_K + (size_t)lc->compressed_len * kv_dim,
               lc->recent_K, (size_t)lc->recent_len * kv_dim * sizeof(float));
        memcpy(lc->full_V + (size_t)lc->compressed_len * kv_dim,
               lc->recent_V, (size_t)lc->recent_len * kv_dim * sizeof(float));
    }

    *K_out = lc->full_K;
    *V_out = lc->full_V;
    *total_len = lc->compressed_len + lc->recent_len;
}

size_t tq_cache_mem_size(int num_layers, int max_seq_len,
                         int num_kv_heads, int head_dim, int bits, int keep_recent) {
    size_t kv_dim = (size_t)num_kv_heads * head_dim;
    /* Per layer: compressed indices + norms + recent + full decompressed */
    size_t compressed = (size_t)max_seq_len * kv_dim * 2;  /* K+V indices */
    size_t norms = (size_t)max_seq_len * num_kv_heads * 2 * sizeof(float);
    size_t recent = (size_t)keep_recent * kv_dim * 2 * sizeof(float);
    size_t full = (size_t)max_seq_len * kv_dim * 2 * sizeof(float);
    return (size_t)num_layers * (compressed + norms + recent + full);
}
