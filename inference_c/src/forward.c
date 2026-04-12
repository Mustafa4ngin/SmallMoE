/*
 * forward.c — Qwen3-8B-BitNet C inference engine
 *
 * Full forward pass with KV cache for autoregressive generation.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "model.h"
#include "ops.h"
#include "kv_cache.h"

/* ============================================================================
 * Forward pass — single layer
 * ============================================================================ */

static void layer_forward(Layer *layer, const Config *cfg,
                          const float *input,   /* (seq, hidden) */
                          float *output,        /* (seq, hidden) — output buffer */
                          int seq_len,
                          KVCache *cache,       /* NULL = prefill only, no append */
                          int layer_idx) {
    int h = cfg->hidden_size;
    int i = cfg->intermediate_size;
    int heads = cfg->num_attention_heads;
    int kv_heads = cfg->num_key_value_heads;
    int hd = cfg->head_dim;

    /* Temporary buffers */
    float *attn_input = (float *)malloc((size_t)seq_len * h * sizeof(float));  /* attn_norm output */
    int proj_size = (h > i) ? h : i;  /* max for attention (h) and FFN (i) */
    float *proj_in = (float *)malloc((size_t)seq_len * proj_size * sizeof(float));  /* per-proj input */
    float *Q = (float *)malloc((size_t)seq_len * heads * hd * sizeof(float));
    float *K = (float *)malloc((size_t)seq_len * kv_heads * hd * sizeof(float));
    float *V = (float *)malloc((size_t)seq_len * kv_heads * hd * sizeof(float));
    float *attn_out = (float *)malloc((size_t)seq_len * h * sizeof(float));
    float *ffn_input = (float *)malloc((size_t)seq_len * h * sizeof(float));   /* ffn_norm output */
    float *ffn_buf = (float *)malloc((size_t)seq_len * i * sizeof(float));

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
    ternary_matmul(proj_in, layer->attn.q_proj.weight, layer->attn.q_proj.scale,
                   Q, seq_len, h, heads * hd);

    /* K projection: attn_input → k_proj_norm → ternary_matmul */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(attn_input + s * h, layer->attn.k_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul(proj_in, layer->attn.k_proj.weight, layer->attn.k_proj.scale,
                   K, seq_len, h, kv_heads * hd);

    /* V projection: attn_input → v_proj_norm → ternary_matmul */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(attn_input + s * h, layer->attn.v_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul(proj_in, layer->attn.v_proj.weight, layer->attn.v_proj.scale,
                   V, seq_len, h, kv_heads * hd);

    /* Q/K per-head norm */
    for (int s = 0; s < seq_len; s++) {
        for (int h_idx = 0; h_idx < heads; h_idx++) {
            rms_norm(Q + s * heads * hd + h_idx * hd,
                     layer->attn.q_norm.weight,
                     Q + s * heads * hd + h_idx * hd,
                     hd, cfg->rms_norm_eps);
        }
        for (int h_idx = 0; h_idx < kv_heads; h_idx++) {
            rms_norm(K + s * kv_heads * hd + h_idx * hd,
                     layer->attn.k_norm.weight,
                     K + s * kv_heads * hd + h_idx * hd,
                     hd, cfg->rms_norm_eps);
        }
    }

    /* RoPE — apply to each head separately */
    /* position_ids: prefill [0..seq-1], decode [cache_len..cache_len+seq-1] */
    int *pos_ids = (int *)malloc(seq_len * sizeof(int));
    int base_pos = (cache != NULL) ? cache->seq_len : 0;
    for (int s = 0; s < seq_len; s++) pos_ids[s] = base_pos + s;
    /* Q has heads=32, K has kv_heads=8 — call separately */
    rope(Q, NULL, pos_ids, seq_len, heads, hd, cfg->rope_theta);
    rope(K, NULL, pos_ids, seq_len, kv_heads, hd, cfg->rope_theta);
    free(pos_ids);

    /* KV cache: append current K,V, then get full cache for attention */
    int kv_len = seq_len;
    const float *K_full = K, *V_full = V;
    if (cache != NULL) {
        int old_len = cache->seq_len;
        kv_cache_append(cache, layer_idx, seq_len, K, V);
        kv_cache_get(cache, layer_idx, &K_full, &V_full);
        kv_len = old_len + seq_len;  /* valid length (seq_len may not be incremented yet) */
    }

    /* GQA attention (uses full cache K/V for autoregressive) */
    gqa_attention_causal(Q, K_full, V_full, attn_out,
                         seq_len, kv_len, heads, kv_heads, hd);

    /* O projection with per-proj RMSNorm */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(attn_out + s * h, layer->attn.o_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul(proj_in, layer->attn.o_proj.weight, layer->attn.o_proj.scale,
                   attn_out, seq_len, h, h);  /* attn_out = o_proj output */

    /* Residual: output = input + attn */
    for (int s = 0; s < seq_len; s++) {
        for (int d = 0; d < h; d++) {
            output[s * h + d] = to_bf16(input[s * h + d] + attn_out[s * h + d]);
        }
    }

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
    ternary_matmul(proj_in, layer->ffn.gate_proj.weight, layer->ffn.gate_proj.scale,
                   ffn_buf, seq_len, h, i);

    /* Up projection: ffn_input → up_proj_norm → ternary_matmul → up_buf */
    float *up_buf = (float *)malloc((size_t)seq_len * i * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        rms_norm(ffn_input + s * h, layer->ffn.up_proj_norm.weight,
                 proj_in + s * h, h, cfg->rms_norm_eps);
    }
    ternary_matmul(proj_in, layer->ffn.up_proj.weight, layer->ffn.up_proj.scale,
                   up_buf, seq_len, h, i);

    /* SiLU(gate) * up */
    for (int s = 0; s < seq_len; s++) {
        silu(ffn_buf + s * i, ffn_buf + s * i, i);
        elemwise_mul(ffn_buf + s * i, up_buf + s * i, ffn_buf + s * i, i);
    }
    free(up_buf);

    /* Down projection: ffn_buf → down_proj_norm → ternary_matmul → proj_in */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(ffn_buf + s * i, layer->ffn.down_proj_norm.weight,
                 ffn_buf + s * i, i, cfg->rms_norm_eps);
    }
    ternary_matmul(ffn_buf, layer->ffn.down_proj.weight, layer->ffn.down_proj.scale,
                   proj_in, seq_len, i, h);

    /* Residual: output = output + ffn */
    for (int s = 0; s < seq_len; s++) {
        for (int d = 0; d < h; d++) {
            output[s * h + d] = to_bf16(output[s * h + d] + proj_in[s * h + d]);
        }
    }

    free(attn_input); free(proj_in);
    free(Q); free(K); free(V);
    free(attn_out); free(ffn_input); free(ffn_buf);
}

/* ============================================================================
 * Full forward pass
 * ============================================================================ */

void model_forward(Model *m, int *input_ids, int seq_len,
                   float *logits_out, KVCache *cache) {
    Config *cfg = &m->config;
    int h = cfg->hidden_size;
    int V = cfg->vocab_size;

    /* Embedding lookup */
    float *hidden = (float *)malloc((size_t)seq_len * h * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        int id = input_ids[s];
        if (id >= 0 && id < V) {
            memcpy(hidden + s * h, m->embed_tokens + id * h,
                   (size_t)h * sizeof(float));
        }
    }

    /* 36 layers */
    float *layer_out = (float *)malloc((size_t)seq_len * h * sizeof(float));
    for (int l = 0; l < cfg->num_layers; l++) {
        layer_forward(&m->layers[l], cfg, hidden, layer_out,
                      seq_len, cache, l);
        /* Swap buffers */
        float *tmp = hidden;
        hidden = layer_out;
        layer_out = tmp;
    }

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
    ternary_matmul(last_hidden, m->lm_head.weight, m->lm_head.scale,
                   logits_out, 1, h, V);

    free(hidden);
    free(layer_out);
}

/* ============================================================================
 * Autoregressive generation
 * ============================================================================ */

int model_generate(Model *m, int *prompt, int prompt_len,
                   int *output, int max_new_tokens,
                   KVCache *cache) {
    int total = prompt_len;

    /* Prefill: process full prompt */
    float *logits = (float *)malloc(m->config.vocab_size * sizeof(float));
    model_forward(m, prompt, prompt_len, logits, cache);

    /* Decode loop */
    int next_token = 0;
    int best_logit = 0;
    for (int v = 1; v < m->config.vocab_size; v++) {
        if (logits[v] > logits[best_logit]) best_logit = v;
    }
    next_token = best_logit;
    output[0] = next_token;
    total++;

    /* Generate remaining tokens */
    for (int t = 1; t < max_new_tokens; t++) {
        /* Forward with single token + cache */
        model_forward(m, &next_token, 1, logits, cache);
        best_logit = 0;
        for (int v = 1; v < m->config.vocab_size; v++) {
            if (logits[v] > logits[best_logit]) best_logit = v;
        }
        next_token = best_logit;
        output[t] = next_token;
        total++;

        if (next_token == m->config.eos_token_id) break; /* EOS */
    }

    free(logits);
    return total - prompt_len;  /* new tokens generated */
}
