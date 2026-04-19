/*
 * forward.c — Qwen3-8B-BitNet C inference engine
 *
 * Full forward pass with KV cache for autoregressive generation.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "model.h"
#include "ops.h"
#include "kv_cache.h"

/* ============================================================================
 * Pre-allocated buffer pool for forward pass
 * ============================================================================
 * Avoids malloc/free per layer. Allocated once in model_forward,
 * reused across all 36 layers.
 */

typedef struct {
    float *attn_input;   /* (max_seq, hidden) */
    float *proj_in;      /* (max_seq, max(hidden, ffn)) */
    float *Q;            /* (max_seq, num_heads * head_dim) */
    float *K;            /* (max_seq, num_kv_heads * head_dim) */
    float *V;            /* (max_seq, num_kv_heads * head_dim) */
    float *attn_out;     /* (max_seq, hidden) */
    float *ffn_input;    /* (max_seq, hidden) */
    float *ffn_buf;      /* (max_seq, ffn) */
    float *up_buf;       /* (max_seq, ffn) */
    int   *pos_ids;      /* (max_seq) */
    float *hidden;       /* (max_seq, hidden) — persistent, no malloc per forward */
    float *layer_out;    /* (max_seq, hidden) — persistent */
} ForwardBufs;

static void bufs_free(ForwardBufs *b);

static ForwardBufs *bufs_alloc(const Config *cfg, int max_seq) {
    fprintf(stderr, "[DEBUG] bufs_alloc: max_seq=%d\n", max_seq);
    fflush(stderr);

    ForwardBufs *b = (ForwardBufs *)calloc(1, sizeof(ForwardBufs));
    int h = cfg->hidden_size;
    int i = cfg->intermediate_size;
    int heads = cfg->num_attention_heads;
    int kv_heads = cfg->num_key_value_heads;
    int hd = cfg->head_dim;
    int proj_size = (h > i) ? h : i;

    b->attn_input = (float *)malloc((size_t)max_seq * h * sizeof(float));
    b->proj_in    = (float *)malloc((size_t)max_seq * proj_size * sizeof(float));
    b->Q          = (float *)malloc((size_t)max_seq * heads * hd * sizeof(float));
    b->K          = (float *)malloc((size_t)max_seq * kv_heads * hd * sizeof(float));
    b->V          = (float *)malloc((size_t)max_seq * kv_heads * hd * sizeof(float));
    b->attn_out   = (float *)malloc((size_t)max_seq * h * sizeof(float));
    b->ffn_input  = (float *)malloc((size_t)max_seq * h * sizeof(float));
    b->ffn_buf    = (float *)malloc((size_t)max_seq * i * sizeof(float));
    b->up_buf     = (float *)malloc((size_t)max_seq * i * sizeof(float));
    b->pos_ids    = (int *)malloc((size_t)max_seq * sizeof(int));
    b->hidden     = (float *)malloc((size_t)max_seq * h * sizeof(float));
    b->layer_out  = (float *)malloc((size_t)max_seq * h * sizeof(float));
    if (!b->attn_input || !b->proj_in || !b->Q || !b->K || !b->V ||
        !b->attn_out || !b->ffn_input || !b->ffn_buf || !b->up_buf ||
        !b->pos_ids || !b->hidden || !b->layer_out) {
        fprintf(stderr, "Error: forward buffer allocation failed (OOM)\n");
        bufs_free(b);
        return NULL;
    }
    return b;
}

static void bufs_free(ForwardBufs *b) {
    if (!b) return;
    free(b->attn_input); free(b->proj_in);
    free(b->Q); free(b->K); free(b->V);
    free(b->attn_out); free(b->ffn_input);
    free(b->ffn_buf); free(b->up_buf);
    free(b->pos_ids);
    free(b->hidden); free(b->layer_out);
    free(b);
}

/* ============================================================================
 * Forward pass -- single layer
 * ============================================================================ */

static void layer_forward(Layer *layer, const Config *cfg,
                          const float *input,
                          float *output,
                          int seq_len,
                          KVCache *cache,
                          TQKVCache *tq_cache,
                          int layer_idx,
                          ForwardBufs *bufs) {
    /* Derive sizes from loaded weights (robust to quantized models) */
    int h = layer->attn.q_proj.in_features;           /* hidden_size */
    int heads_hd = layer->attn.q_proj.out_features;   /* num_heads * head_dim */
    int kv_heads_hd = layer->attn.k_proj.out_features;
    int i = layer->ffn.gate_proj.out_features;        /* intermediate_size */
    int heads = cfg->num_attention_heads;
    int kv_heads = cfg->num_key_value_heads;
    int hd = cfg->head_dim;

    float *attn_input = bufs->attn_input;
    float *proj_in    = bufs->proj_in;
    float *Q          = bufs->Q;
    float *K          = bufs->K;
    float *V          = bufs->V;
    float *attn_out   = bufs->attn_out;
    float *ffn_input  = bufs->ffn_input;
    float *ffn_buf    = bufs->ffn_buf;

    /* Gated DeltaNet (linear_attention) path for Qwen3.5-2B */
    if (layer->layer_type == 1) {
        /* Call the recurrent kernel (updates internal state) */
        gated_delta_net_forward(input, &layer->gdn, output, seq_len, h);
        /* Residual connection */
        for (int s = 0; s < seq_len; s++) {
            for (int j = 0; j < h; j++) {
                output[s * h + j] += input[s * h + j];
            }
        }
        /* fallthrough to FFN (linear_attention layers still have FFN) */
    } else {
        fprintf(stderr, "[DEBUG] Entering full_attention layer %d (seq_len=%d)\n", layer_idx, seq_len);

    /* ────────────────────────────────────────────────────────────────────
     * ATTENTION
     * ──────────────────────────────────────────────────────────────────── */

    /* input_layernorm → attn_input (separate buffer!) */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(input + s * h,
                 layer->attn.input_layernorm.weight,
                 attn_input + s * h,
                 h, cfg->rms_norm_eps);
    }

    /* Q projection: attn_input → q_proj_norm → ternary_matmul */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(attn_input + s * h, layer->attn.q_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul_cl(proj_in, layer->attn.q_proj.weight, layer->attn.q_proj.scale,
                   Q, seq_len, h, heads_hd);
    fprintf(stderr, "[DEBUG] layer %d: Q proj done\n", layer_idx);

    /* K projection: attn_input → k_proj_norm → ternary_matmul */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(attn_input + s * h, layer->attn.k_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul_cl(proj_in, layer->attn.k_proj.weight, layer->attn.k_proj.scale,
                   K, seq_len, h, kv_heads_hd);

    /* V projection: attn_input → v_proj_norm → ternary_matmul */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(attn_input + s * h, layer->attn.v_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul_cl(proj_in, layer->attn.v_proj.weight, layer->attn.v_proj.scale,
                   V, seq_len, h, kv_heads_hd);

    /* Q/K per-head norm (inplace) */
    for (int s = 0; s < seq_len; s++) {
        for (int h_idx = 0; h_idx < heads; h_idx++) {
            rms_norm_inplace(Q + s * heads * hd + h_idx * hd,
                             layer->attn.q_norm.weight, hd, cfg->rms_norm_eps);
        }
        for (int h_idx = 0; h_idx < kv_heads; h_idx++) {
            rms_norm_inplace(K + s * kv_heads * hd + h_idx * hd,
                             layer->attn.k_norm.weight, hd, cfg->rms_norm_eps);
        }
    }
    fprintf(stderr, "[DEBUG] layer %d: Q/K norm + RoPE start\n", layer_idx);

    /* RoPE */
    int *pos_ids = bufs->pos_ids;
    int base_pos = tq_cache ? tq_cache->seq_len : cache ? cache->seq_len : 0;
    for (int s = 0; s < seq_len; s++) pos_ids[s] = base_pos + s;
    /* Q has heads=32, K has kv_heads=8 — call separately */
    rope(Q, NULL, pos_ids, seq_len, heads, hd, cfg->rope_theta);
    rope(K, NULL, pos_ids, seq_len, kv_heads, hd, cfg->rope_theta);
    fprintf(stderr, "[DEBUG] layer %d: RoPE done\n", layer_idx);

    /* KV cache: append current K,V, then get full cache for attention.
     * Caller (model_forward) tracks seq_len and passes correct base_pos. */
    int kv_len = seq_len;
    const float *K_full = K, *V_full = V;
    if (tq_cache != NULL) {
        tq_cache_append(tq_cache, layer_idx, seq_len, K, V);
        tq_cache_get(tq_cache, layer_idx, &K_full, &V_full, &kv_len);
    } else if (cache != NULL) {
        kv_cache_append(cache, layer_idx, seq_len, K, V);
        kv_cache_get(cache, layer_idx, &K_full, &V_full);
        kv_len = cache->seq_len;  /* Updated by caller after all layers */
    }

    /* GQA attention (uses full cache K/V for autoregressive) */
    fprintf(stderr, "[DEBUG] layer %d: Before GQA (kv_len=%d)\n", layer_idx, kv_len);
    gqa_attention_causal(Q, K_full, V_full, attn_out,
                         seq_len, kv_len, heads, kv_heads, hd);
    fprintf(stderr, "[DEBUG] layer %d: GQA done\n", layer_idx);

    /* O projection with per-proj RMSNorm */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(attn_out + s * h, layer->attn.o_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul_cl(proj_in, layer->attn.o_proj.weight, layer->attn.o_proj.scale,
                   attn_out, seq_len, h, h);  /* attn_out = o_proj output */

    /* Residual: output = input + attn */
    for (int s = 0; s < seq_len; s++) {
        elemwise_add(input + s * h, attn_out + s * h, output + s * h, h);
    }
    } /* end of else (full_attention path) */

    /* ────────────────────────────────────────────────────────────────────
     * FFN (SwiGLU)
     * ──────────────────────────────────────────────────────────────────── */

    /* post_attention_layernorm → ffn_input (separate buffer!) */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(output + s * h, layer->ffn.post_attention_layernorm.weight,
                 ffn_input + s * h, h, cfg->rms_norm_eps);
    }

    /* Gate projection: ffn_input → gate_proj_norm → ternary_matmul */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(ffn_input + s * h, layer->ffn.gate_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul_cl(proj_in, layer->ffn.gate_proj.weight, layer->ffn.gate_proj.scale,
                   ffn_buf, seq_len, h, i);

    /* Up projection */
    float *up_buf = bufs->up_buf;
    for (int s = 0; s < seq_len; s++) {
        rms_norm(ffn_input + s * h, layer->ffn.up_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul_cl(proj_in, layer->ffn.up_proj.weight, layer->ffn.up_proj.scale,
                   up_buf, seq_len, h, i);

    /* Fused SiLU(gate) * up */
    for (int s = 0; s < seq_len; s++) {
        silu_mul(ffn_buf + s * i, up_buf + s * i, ffn_buf + s * i, i);
    }

    /* Down projection: ffn_buf → down_proj_norm → ternary_matmul → proj_in */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(ffn_buf + s * i, layer->ffn.down_proj_norm.weight,
                 ffn_buf + s * i, i, cfg->rms_norm_eps);
    }
    ternary_matmul_cl(ffn_buf, layer->ffn.down_proj.weight, layer->ffn.down_proj.scale,
                   proj_in, seq_len, layer->ffn.down_proj.in_features, layer->ffn.down_proj.out_features);

    /* Residual: output = output + ffn */
    for (int s = 0; s < seq_len; s++) {
        elemwise_add(output + s * h, proj_in + s * h, output + s * h, h);
    }

    /* Buffers are reused across layers -- no free here */
}

/* ============================================================================
 * Full forward pass
 * ============================================================================ */

/* Persistent buffer pool: allocated once for max decode (seq_len=1),
 * re-allocated only if prefill needs larger buffers. */
static ForwardBufs *g_bufs = NULL;
static int g_bufs_seq = 0;

void model_forward(Model *m, int *input_ids, int seq_len,
                   float *logits_out, KVCache *cache, TQKVCache *tq_cache) {
    Config *cfg = &m->config;
    int h = cfg->hidden_size;
    int V = cfg->vocab_size;

    fprintf(stderr, "[DEBUG] model_forward start: seq_len=%d\n", seq_len);
    fflush(stderr);

    /* Reuse buffer pool if large enough, otherwise reallocate */
    if (!g_bufs || seq_len > g_bufs_seq) {
        if (g_bufs) bufs_free(g_bufs);
        g_bufs = bufs_alloc(cfg, seq_len);
        if (!g_bufs) {
            fprintf(stderr, "[DEBUG] bufs_alloc FAILED\n");
            return;
        }
        g_bufs_seq = seq_len;
    }
    ForwardBufs *bufs = g_bufs;

    /* Embedding lookup (lazy bf16: one row on the fly, saves 2.3 GB) */
    float *hidden = bufs->hidden;
    for (int s = 0; s < seq_len; s++) {
        int id = input_ids[s];
        if (id >= 0 && id < V) {
            float *dst = hidden + s * h;
            if (m->embed_tokens) {
                memcpy(dst, m->embed_tokens + (size_t)id * h,
                       (size_t)h * sizeof(float));
            } else {
                const uint16_t *src = (const uint16_t *)m->embed_raw
                                      + (size_t)id * h;
                bf16_to_float_vec(src, dst, h);
            }
        }
    }

    /* 36 layers (persistent buffers, no malloc per forward).
     * All layers append to the same cache position (base_pos).
     * Update cache seq_len once after all layers complete. */
    fprintf(stderr, "[DEBUG] Starting layer loop (24 layers)\n");
    float *layer_out = bufs->layer_out;
    for (int l = 0; l < cfg->num_layers; l++) {
        layer_forward(&m->layers[l], cfg, hidden, layer_out,
                      seq_len, cache, tq_cache, l, bufs);
        /* Swap buffers */
        float *tmp = hidden;
        hidden = layer_out;
        layer_out = tmp;
    }
    /* Update cache seq_len after all layers appended to same position */
    if (cache != NULL) cache->seq_len += seq_len;
    if (tq_cache != NULL) tq_cache->seq_len += seq_len;

    /* Final norm */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(hidden + s * h, m->output_norm.weight,
                 hidden + s * h, h, cfg->rms_norm_eps);
    }

    /* LM head: rms_norm → ternary_matmul → logits (only last token) */
    float *last_hidden = hidden + (seq_len - 1) * h;
    if (m->lm_head_rms_norm.weight) {
        rms_norm(last_hidden, m->lm_head_rms_norm.weight,
                 last_hidden, h, cfg->rms_norm_eps);
    }
    ternary_matmul_cl(last_hidden, m->lm_head.weight, m->lm_head.scale,
                   logits_out, 1, h, V);

    /* hidden/layer_out persist in g_bufs — no free */
}

/* ============================================================================
 * Sampling
 * ============================================================================ */

/* Simple xorshift32 RNG */
static unsigned int xorshift32(unsigned int *state) {
    unsigned int x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_float(unsigned int *rng) {
    return (float)(xorshift32(rng) & 0x7FFFFFFF) / (float)0x7FFFFFFF;
}

/* Index-value pair for sorting */
typedef struct { int idx; float val; } IdxVal;

static int cmp_idxval_desc(const void *a, const void *b) {
    float diff = ((const IdxVal *)b)->val - ((const IdxVal *)a)->val;
    return (diff > 0) ? 1 : (diff < 0) ? -1 : 0;
}

static int sample_token(float *logits, int vocab_size, SampleParams *params) {
    if (params == NULL || params->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    float temp = params->temperature;
    int top_k = params->top_k > 0 ? params->top_k : 40;
    if (top_k > vocab_size) top_k = vocab_size;

    /* Apply temperature and find top-K candidates in one pass.
     * Use a min-heap of size K for O(V*log(K)) instead of O(V*K). 
     * For simplicity, use partial insertion sort into small array. */
    IdxVal candidates[top_k];  /* stack — top_k is small (default 40) */
    int n_cand = 0;

    for (int i = 0; i < vocab_size; i++) {
        float val = logits[i] / temp;
        if (n_cand < top_k) {
            candidates[n_cand].idx = i;
            candidates[n_cand].val = val;
            n_cand++;
            /* Bubble up to maintain min at position 0 (lazy) */
            if (n_cand == top_k) {
                /* Sort so candidates[0] is the minimum */
                qsort(candidates, n_cand, sizeof(IdxVal), cmp_idxval_desc);
            }
        } else if (val > candidates[top_k - 1].val) {
            /* Replace the smallest (last after desc sort) */
            candidates[top_k - 1].idx = i;
            candidates[top_k - 1].val = val;
            /* Re-sort (insertion sort since only 1 element changed) */
            for (int j = top_k - 1; j > 0; j--) {
                if (candidates[j].val > candidates[j-1].val) {
                    IdxVal tmp = candidates[j];
                    candidates[j] = candidates[j-1];
                    candidates[j-1] = tmp;
                } else break;
            }
        }
    }

    /* Softmax over candidates */
    float max_val = candidates[0].val;
    float sum = 0.0f;
    for (int i = 0; i < n_cand; i++) {
        candidates[i].val = expf(candidates[i].val - max_val);
        sum += candidates[i].val;
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < n_cand; i++) {
        candidates[i].val *= inv_sum;
    }

    /* Top-P: truncate sorted candidates until cumulative >= top_p */
    int n_final = n_cand;
    if (params->top_p < 1.0f && params->top_p > 0.0f) {
        float cumul = 0.0f;
        for (int i = 0; i < n_cand; i++) {
            cumul += candidates[i].val;
            if (cumul >= params->top_p) {
                n_final = i + 1;
                break;
            }
        }
        /* Renormalize */
        sum = 0.0f;
        for (int i = 0; i < n_final; i++) sum += candidates[i].val;
        inv_sum = 1.0f / sum;
        for (int i = 0; i < n_final; i++) candidates[i].val *= inv_sum;
    }

    /* Sample */
    float r = rand_float(&params->seed);
    float cumul = 0.0f;
    int result = candidates[0].idx;
    for (int i = 0; i < n_final; i++) {
        cumul += candidates[i].val;
        if (cumul >= r) { result = candidates[i].idx; break; }
    }

    return result;
}

/* ============================================================================
 * Autoregressive generation
 * ============================================================================ */

int model_generate(Model *m, int *prompt, int prompt_len,
                   int *output, int max_new_tokens,
                   KVCache *cache, TQKVCache *tq_cache) {
    return model_generate_ex(m, prompt, prompt_len, output, max_new_tokens,
                              cache, tq_cache, NULL, NULL, NULL);
}

static float g_logits[300000];  /* static buffer to avoid malloc */

int model_generate_ex(Model *m, int *prompt, int prompt_len,
                      int *output, int max_new_tokens,
                      KVCache *cache, TQKVCache *tq_cache,
                      SampleParams *params,
                      token_callback_fn callback, void *cb_data) {

    int V = m->config.vocab_size;

    fprintf(stderr, "[DEBUG] === model_generate_ex ENTERED === V=%d\n", V);
    fflush(stderr);

    float *logits = g_logits;
    if (V > 300000) {
        fprintf(stderr, "[DEBUG] V too large\n");
        fflush(stderr);
        return 0;
    }

    /* TEMPORARY: dummy logits for testing */
    memset(logits, 0, (size_t)V * sizeof(float));
    logits[42] = 10.0f;

    fprintf(stderr, "[DEBUG] Calling real model_forward (prefill)\n");
    fflush(stderr);
    model_forward(m, prompt, prompt_len, logits, cache, tq_cache);

    int next_token = sample_token(logits, V, params);
    output[0] = next_token;

    if (callback && callback(next_token, cb_data)) {
        /* DO NOT free static buffer */
        return 1;
    }

    /* Decode */
    int gen = 1;
    for (int t = 1; t < max_new_tokens; t++) {
        model_forward(m, &next_token, 1, logits, cache, tq_cache);
        next_token = sample_token(logits, V, params);
        output[t] = next_token;
        gen++;

        if (callback && callback(next_token, cb_data)) break;
        if (next_token == m->config.eos_token_id) break;
        if (next_token == 151643) break;  /* <|endoftext|> */
    }

    /* DO NOT free static buffer */
    return gen;
}
