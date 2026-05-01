/*
 * forward.c -- UmAI C inference engine
 *
 * Hybrid forward pass: GDN (linear_attention) + full attention + FFN.
 * GDN layers: 0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22
 * Full attn layers: 3,7,11,15,19,23
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "model.h"
#include "ops.h"
#include "kv_cache.h"

/* ============================================================================
 * Static forward buffers (allocated once, reused across all calls)
 * ============================================================================ */

typedef struct {
    float *buf_a;     /* general purpose (max_seq * max_dim) */
    float *buf_b;     /* general purpose (max_seq * max_dim) */
    float *buf_c;     /* general purpose (max_seq * max_dim) */
    float *Q;         /* (max_seq, q_proj_out) -- q_proj may output 4096 with gate */
    float *K;         /* (max_seq, kv_heads * head_dim) */
    float *V;         /* (max_seq, kv_heads * head_dim) */
    float *hidden;    /* (max_seq, hidden) */
    float *layer_out; /* (max_seq, hidden) */
    float *moe_tmp;   /* MoE expert temp buffer (3 * intermediate_size) */
    int   *pos_ids;   /* (max_seq) */
    int    max_seq;
} ForwardBufs;

static ForwardBufs g_bufs = {0};

static int bufs_ensure(const Config *cfg, int max_seq) {
    if (g_bufs.max_seq >= max_seq) return 0;

    /* Free old if any */
    free(g_bufs.buf_a); free(g_bufs.buf_b); free(g_bufs.buf_c);
    free(g_bufs.Q); free(g_bufs.K); free(g_bufs.V);
    free(g_bufs.hidden); free(g_bufs.layer_out); free(g_bufs.moe_tmp);
    free(g_bufs.pos_ids);

    int h = cfg->hidden_size;
    int ffn = cfg->intermediate_size;
    int max_dim = h > ffn ? h : ffn;
    /* Q buffer needs to hold q_proj output which can be 2x hidden (attn_output_gate) */
    int q_dim = cfg->attn_output_gate ? h * 2 : cfg->num_attention_heads * cfg->head_dim;

    g_bufs.buf_a     = (float *)calloc((size_t)max_seq * max_dim, sizeof(float));
    g_bufs.buf_b     = (float *)calloc((size_t)max_seq * max_dim, sizeof(float));
    g_bufs.buf_c     = (float *)calloc((size_t)max_seq * max_dim, sizeof(float));
    g_bufs.Q         = (float *)calloc((size_t)max_seq * q_dim, sizeof(float));
    g_bufs.K         = (float *)calloc((size_t)max_seq * cfg->num_key_value_heads * cfg->head_dim, sizeof(float));
    g_bufs.V         = (float *)calloc((size_t)max_seq * cfg->num_key_value_heads * cfg->head_dim, sizeof(float));
    g_bufs.hidden    = (float *)calloc((size_t)max_seq * h, sizeof(float));
    g_bufs.layer_out = (float *)calloc((size_t)max_seq * h, sizeof(float));
    /* MoE temp: 3 buffers of intermediate_size for single-token expert FFN */
    g_bufs.moe_tmp   = cfg->is_moe ? (float *)calloc(3 * (size_t)ffn, sizeof(float)) : NULL;
    g_bufs.pos_ids   = (int *)calloc((size_t)max_seq, sizeof(int));

    if (!g_bufs.buf_a || !g_bufs.buf_b || !g_bufs.buf_c ||
        !g_bufs.Q || !g_bufs.K || !g_bufs.V ||
        !g_bufs.hidden || !g_bufs.layer_out || !g_bufs.pos_ids ||
        (cfg->is_moe && !g_bufs.moe_tmp)) {
        fprintf(stderr, "Error: forward buffer allocation failed (OOM)\n");
        return -1;
    }
    g_bufs.max_seq = max_seq;
    return 0;
}

/* ============================================================================
 * Per-row scale: apply after ternary_matmul when model has per-row scales
 * ============================================================================ */

/* ============================================================================
 * Null-safe RMSNorm: if weight is NULL, just copy input to output
 * ============================================================================ */

static inline void safe_rms_norm(const float *input, const float *weight,
                                  float *output, int size, float eps) {
    if (weight) {
        rms_norm(input, weight, output, size, eps);
    } else {
        if (input != output) memcpy(output, input, (size_t)size * sizeof(float));
    }
}

static inline void safe_rms_norm_inplace(float *data, const float *weight,
                                          int size, float eps) {
    if (weight) {
        rms_norm_inplace(data, weight, size, eps);
    }
}

/* ============================================================================
 * FFN (SwiGLU) -- shared by both GDN and full attention layers
 * ============================================================================ */

static void ffn_forward(FFNLayer *ffn, const Config *cfg,
                         const float *input, float *output,
                         int seq_len, float *buf_a, float *buf_b, float *buf_c) {
    int h = cfg->hidden_size;
    float eps = cfg->rms_norm_eps;

    /* If gate_proj weight is missing, this layer has no FFN -- just copy */
    if (!ffn->gate_proj.weight) {
        if (input != output) memcpy(output, input, (size_t)seq_len * h * sizeof(float));
        return;
    }

    /* FFN dimensions (always real/unpacked, set by load_packed_linear from config) */
    int gate_out = ffn->gate_proj.out_features;
    int gate_in  = ffn->gate_proj.in_features;
    int down_in  = ffn->down_proj.in_features;
    int down_out = ffn->down_proj.out_features;

    /* post_attention_layernorm -> buf_a */
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(input + s * h, ffn->post_attention_layernorm.weight,
                      buf_a + s * h, h, eps);
    }

    /* Gate projection: buf_a -> gate_proj_norm -> matmul -> buf_b */
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(buf_a + s * h, ffn->gate_proj_norm.weight,
                      buf_c + s * h, h, eps);
    }
    ternary_matmul_cl(buf_c, ffn->gate_proj.weight, ffn->gate_proj.scale,
                      ffn->gate_proj.group_scale, ffn->gate_proj.num_groups,
                      buf_b, seq_len, gate_in, gate_out);

    /* Up projection: buf_a -> up_proj_norm -> matmul -> buf_c */
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(buf_a + s * h, ffn->up_proj_norm.weight,
                      buf_c + s * h, h, eps);
    }
    ternary_matmul_cl(buf_c, ffn->up_proj.weight, ffn->up_proj.scale,
                      ffn->up_proj.group_scale, ffn->up_proj.num_groups,
                      buf_c, seq_len, gate_in, gate_out);

    /* Fused SiLU(gate) * up */
    for (int s = 0; s < seq_len; s++) {
        silu_mul(buf_b + s * gate_out, buf_c + s * gate_out,
                 buf_b + s * gate_out, gate_out);
    }

    /* Down projection: buf_b -> down_proj_norm -> matmul -> buf_a */
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(buf_b + s * gate_out, ffn->down_proj_norm.weight,
                      buf_b + s * gate_out, gate_out, eps);
    }
    ternary_matmul_cl(buf_b, ffn->down_proj.weight, ffn->down_proj.scale,
                      ffn->down_proj.group_scale, ffn->down_proj.num_groups,
                      buf_a, seq_len, down_in, down_out);

    /* Residual: output = input + ffn_output */
    for (int s = 0; s < seq_len; s++) {
        elemwise_add(input + s * h, buf_a + s * h, output + s * h, h);
    }
}

/* ============================================================================
 * MoE FFN forward (Mixture of Experts)
 * ============================================================================
 * For each token: router(hidden) -> softmax -> top-K experts -> weighted sum
 */

static void moe_ffn_forward(MoELayer *moe, const Config *cfg,
                              const float *input, float *output,
                              int seq_len) {
    int h = cfg->hidden_size;
    int ffn_dim = cfg->intermediate_size;
    int ne = moe->num_experts;
    int topk = moe->num_experts_per_tok;
    float eps = cfg->rms_norm_eps;

    /* Dedicated MoE temp buffers (each intermediate_size floats) */
    float *m_buf_a = g_bufs.moe_tmp;
    float *m_buf_b = g_bufs.moe_tmp + ffn_dim;
    float *m_buf_c = g_bufs.moe_tmp + 2 * ffn_dim;

    /* Process each token independently */
    for (int s = 0; s < seq_len; s++) {
        const float *tok_in = input + s * h;
        float *tok_out = output + s * h;

        /* Router: SIMD dot product of hidden with gate_weight rows */
        float router_logits[ne];
        for (int e = 0; e < ne; e++) {
            router_logits[e] = vec_dot_f32(tok_in, moe->gate_weight + e * h, h);
        }

        /* Softmax over router logits */
        float max_logit = router_logits[0];
        for (int e = 1; e < ne; e++) {
            if (router_logits[e] > max_logit) max_logit = router_logits[e];
        }
        float sum_exp = 0.0f;
        for (int e = 0; e < ne; e++) {
            router_logits[e] = expf(router_logits[e] - max_logit);
            sum_exp += router_logits[e];
        }
        for (int e = 0; e < ne; e++) {
            router_logits[e] /= sum_exp;
        }

        /* Top-K selection */
        int top_idx[topk];
        float top_weight[topk];
        for (int k = 0; k < topk; k++) {
            int best = -1;
            float best_val = -1e30f;
            for (int e = 0; e < ne; e++) {
                /* Skip already selected */
                int skip = 0;
                for (int j = 0; j < k; j++) {
                    if (top_idx[j] == e) { skip = 1; break; }
                }
                if (skip) continue;
                if (router_logits[e] > best_val) {
                    best_val = router_logits[e];
                    best = e;
                }
            }
            top_idx[k] = best;
            top_weight[k] = best_val;
        }

        /* Renormalize top-K weights */
        float wsum = 0.0f;
        for (int k = 0; k < topk; k++) wsum += top_weight[k];
        float inv_wsum = 1.0f / (wsum + 1e-9f);
        for (int k = 0; k < topk; k++) top_weight[k] *= inv_wsum;

        /* Zero output for this token */
        memset(tok_out, 0, (size_t)h * sizeof(float));

        /* Run each selected expert and accumulate */
        for (int k = 0; k < topk; k++) {
            int eidx = top_idx[k];
            float w = top_weight[k];
            FFNLayer *exp = &moe->experts[eidx];

            if (!exp->gate_proj.weight) continue;

            int gate_out = exp->gate_proj.out_features;
            int gate_in  = exp->gate_proj.in_features;
            int down_in  = exp->down_proj.in_features;
            int down_out = exp->down_proj.out_features;

            /* gate_proj: tok_in -> norm -> matmul -> m_buf_a */
            safe_rms_norm(tok_in, exp->gate_proj_norm.weight,
                          m_buf_c, h, eps);
            ternary_matmul_cl(m_buf_c, exp->gate_proj.weight, exp->gate_proj.scale,
                              exp->gate_proj.group_scale, exp->gate_proj.num_groups,
                              m_buf_a, 1, gate_in, gate_out);

            /* up_proj: tok_in -> norm -> matmul -> m_buf_b */
            safe_rms_norm(tok_in, exp->up_proj_norm.weight,
                          m_buf_c, h, eps);
            ternary_matmul_cl(m_buf_c, exp->up_proj.weight, exp->up_proj.scale,
                              exp->up_proj.group_scale, exp->up_proj.num_groups,
                              m_buf_b, 1, gate_in, gate_out);

            /* SiLU(gate) * up */
            silu_mul(m_buf_a, m_buf_b, m_buf_a, gate_out);

            /* down_proj: m_buf_a -> norm -> matmul -> m_buf_b */
            safe_rms_norm(m_buf_a, exp->down_proj_norm.weight,
                          m_buf_a, gate_out, eps);
            ternary_matmul_cl(m_buf_a, exp->down_proj.weight, exp->down_proj.scale,
                              exp->down_proj.group_scale, exp->down_proj.num_groups,
                              m_buf_c, 1, down_in, down_out);

            /* Weighted accumulate: tok_out += w * expert_output (SIMD) */
            vec_fma_f32(tok_out, m_buf_c, w, h);
        }
    }
}

/* ============================================================================
 * GDN layer forward (linear_attention layers)
 * ============================================================================ */

static void gdn_layer_forward(Layer *layer, const Config *cfg,
                                const float *input, float *output,
                                int seq_len) {
    int h = cfg->hidden_size;

    /* input_layernorm -> normed input for GDN */
    float *normed = g_bufs.buf_a;
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(input + s * h, layer->attn.input_layernorm.weight,
                      normed + s * h, h, cfg->rms_norm_eps);
    }

    /* GDN recurrent kernel */
    gated_delta_net_forward(normed, &layer->gdn, output, seq_len, h);

    /* Residual: output = input + gdn_output */
    for (int s = 0; s < seq_len; s++) {
        elemwise_add(input + s * h, output + s * h, output + s * h, h);
    }

    /* FFN (all layers have FFN, including GDN layers) */
    ffn_forward(&layer->ffn, cfg, output, output, seq_len,
                g_bufs.buf_a, g_bufs.buf_b, g_bufs.buf_c);
}

/* ============================================================================
 * Full attention layer forward
 * ============================================================================ */

static void full_attn_layer_forward(Layer *layer, const Config *cfg,
                                     const float *input, float *output,
                                     int seq_len, KVCache *cache,
                                     TQKVCache *tq_cache, int layer_idx) {
    int h = cfg->hidden_size;
    int heads = cfg->num_attention_heads;
    int kv_heads = cfg->num_key_value_heads;
    int hd = cfg->head_dim;
    int kv_heads_hd = kv_heads * hd;
    float eps = cfg->rms_norm_eps;

    /* q_proj output dimension (real, set by load_packed_linear from config) */
    int q_proj_out = layer->attn.q_proj.out_features;

    float *buf_a = g_bufs.buf_a;
    float *buf_b = g_bufs.buf_b;
    float *Q = g_bufs.Q;
    float *K = g_bufs.K;
    float *V = g_bufs.V;

    /* input_layernorm */
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(input + s * h, layer->attn.input_layernorm.weight,
                      buf_a + s * h, h, eps);
    }

    /* Q projection (may output 4096 = 2*hidden with gate) */
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(buf_a + s * h, layer->attn.q_proj_norm.weight,
                      buf_b + s * h, h, eps);
    }
    ternary_matmul_cl(buf_b, layer->attn.q_proj.weight, layer->attn.q_proj.scale,
                      layer->attn.q_proj.group_scale, layer->attn.q_proj.num_groups,
                      Q, seq_len, h, q_proj_out);

    /* If attn_output_gate: split Q into actual Q (first half) and gate (second half) */
    float *gate_buf = NULL;
    int actual_q_dim = heads * hd;  /* 8 * 256 = 2048 */
    if (cfg->attn_output_gate && q_proj_out > actual_q_dim) {
        gate_buf = Q + actual_q_dim; /* gate starts at offset actual_q_dim per token */
        /* We need to reorganize: Q buffer has [Q0|gate0|Q1|gate1|...] layout
         * Each token's q_proj output is [actual_q_dim values of Q, actual_q_dim values of gate]
         * For now, we handle this by noting gate_buf stride = q_proj_out per token */
    }

    /* K projection */
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(buf_a + s * h, layer->attn.k_proj_norm.weight,
                      buf_b + s * h, h, eps);
    }
    ternary_matmul_cl(buf_b, layer->attn.k_proj.weight, layer->attn.k_proj.scale,
                      layer->attn.k_proj.group_scale, layer->attn.k_proj.num_groups,
                      K, seq_len, h, kv_heads_hd);

    /* V projection */
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(buf_a + s * h, layer->attn.v_proj_norm.weight,
                      buf_b + s * h, h, eps);
    }
    ternary_matmul_cl(buf_b, layer->attn.v_proj.weight, layer->attn.v_proj.scale,
                      layer->attn.v_proj.group_scale, layer->attn.v_proj.num_groups,
                      V, seq_len, h, kv_heads_hd);

    /* Q/K per-head norm */
    if (layer->attn.q_norm.weight) {
        for (int s = 0; s < seq_len; s++) {
            for (int hi = 0; hi < heads; hi++) {
                safe_rms_norm_inplace(Q + s * q_proj_out + hi * hd,
                                      layer->attn.q_norm.weight, hd, eps);
            }
        }
    }
    if (layer->attn.k_norm.weight) {
        for (int s = 0; s < seq_len; s++) {
            for (int hi = 0; hi < kv_heads; hi++) {
                safe_rms_norm_inplace(K + s * kv_heads_hd + hi * hd,
                                      layer->attn.k_norm.weight, hd, eps);
            }
        }
    }

    /* RoPE (partial: only first rotary_dim dimensions of each head) */
    int rotary_dim = (int)(cfg->partial_rotary_factor * hd);
    if (rotary_dim <= 0 || rotary_dim > hd) rotary_dim = hd;

    int *pos_ids = g_bufs.pos_ids;
    int base_pos = tq_cache ? tq_cache->seq_len : cache ? cache->seq_len : 0;
    for (int s = 0; s < seq_len; s++) pos_ids[s] = base_pos + s;

    /* Apply RoPE to Q (stride = q_proj_out per token, not heads*hd) */
    /* We need a temporary contiguous Q for RoPE if gate is interleaved */
    if (cfg->attn_output_gate && q_proj_out > actual_q_dim) {
        /* Q is laid out as [Q_0(2048)|gate_0(2048)|Q_1(2048)|gate_1(2048)|...]
         * RoPE needs contiguous Q per token. Extract Q part to buf_b, apply RoPE, copy back */
        for (int s = 0; s < seq_len; s++) {
            memcpy(buf_b + s * actual_q_dim, Q + s * q_proj_out, actual_q_dim * sizeof(float));
        }
        rope(buf_b, NULL, pos_ids, seq_len, heads, hd, cfg->rope_theta, rotary_dim);
        for (int s = 0; s < seq_len; s++) {
            memcpy(Q + s * q_proj_out, buf_b + s * actual_q_dim, actual_q_dim * sizeof(float));
        }
    } else {
        rope(Q, NULL, pos_ids, seq_len, heads, hd, cfg->rope_theta, rotary_dim);
    }
    rope(K, NULL, pos_ids, seq_len, kv_heads, hd, cfg->rope_theta, rotary_dim);

    /* KV cache */
    int kv_len = seq_len;
    const float *K_full = K, *V_full = V;
    if (tq_cache != NULL) {
        if (tq_cache_append(tq_cache, layer_idx, seq_len, K, V) < 0) {
            fprintf(stderr, "[WARN] TQ cache overflow at layer %d, stale KV\n", layer_idx);
        }
        tq_cache_get(tq_cache, layer_idx, &K_full, &V_full, &kv_len);
    } else if (cache != NULL) {
        kv_cache_append(cache, layer_idx, seq_len, K, V);
        kv_cache_get(cache, layer_idx, &K_full, &V_full);
        kv_len = cache->seq_len + seq_len;
    }

    /* GQA attention -- use contiguous Q (buf_b) if gate mode */
    float *attn_out = buf_a; /* reuse buf_a for attention output */
    if (cfg->attn_output_gate && q_proj_out > actual_q_dim) {
        /* Q is still interleaved with gate in Q buffer. Use buf_b which has contiguous Q */
        gqa_attention_causal(buf_b, K_full, V_full, attn_out,
                             seq_len, kv_len, heads, kv_heads, hd);
    } else {
        gqa_attention_causal(Q, K_full, V_full, attn_out,
                             seq_len, kv_len, heads, kv_heads, hd);
    }

    /* Apply output gate: attn_out *= sigmoid(gate) */
    if (gate_buf && cfg->attn_output_gate) {
        for (int s = 0; s < seq_len; s++) {
            float *ao = attn_out + s * actual_q_dim;
            float *g = Q + s * q_proj_out + actual_q_dim; /* gate part */
            sigmoid_mul_inplace(ao, g, actual_q_dim);
        }
    }

    /* O projection */
    for (int s = 0; s < seq_len; s++) {
        safe_rms_norm(attn_out + s * actual_q_dim, layer->attn.o_proj_norm.weight,
                      buf_b + s * h, h, eps);
    }
    ternary_matmul_cl(buf_b, layer->attn.o_proj.weight, layer->attn.o_proj.scale,
                      layer->attn.o_proj.group_scale, layer->attn.o_proj.num_groups,
                      attn_out, seq_len, h, h);

    /* Residual: output = input + attn */
    for (int s = 0; s < seq_len; s++) {
        elemwise_add(input + s * h, attn_out + s * h, output + s * h, h);
    }

    /* FFN: dense or MoE */
    if (layer->layer_type == 2) {
        /* MoE FFN: post_attention_layernorm then MoE dispatch */
        float *moe_in = g_bufs.buf_a;
        for (int s = 0; s < seq_len; s++) {
            safe_rms_norm(output + s * h, layer->ffn.post_attention_layernorm.weight,
                          moe_in + s * h, h, eps);
        }
        float *moe_out = g_bufs.buf_b;
        moe_ffn_forward(&layer->moe, cfg, moe_in, moe_out, seq_len);
        /* Residual: output = output + moe_out */
        for (int s = 0; s < seq_len; s++) {
            elemwise_add(output + s * h, moe_out + s * h, output + s * h, h);
        }
    } else {
        ffn_forward(&layer->ffn, cfg, output, output, seq_len,
                    g_bufs.buf_a, g_bufs.buf_b, g_bufs.buf_c);
    }
}

/* ============================================================================
 * Full model forward pass
 * ============================================================================ */

void model_forward(Model *m, int *input_ids, int seq_len,
                   float *logits_out, KVCache *cache, TQKVCache *tq_cache) {
    Config *cfg = &m->config;
    int h = cfg->hidden_size;
    int V = cfg->vocab_size;

    if (bufs_ensure(cfg, seq_len) != 0) return;

    /* Embedding lookup */
    float *hidden = g_bufs.hidden;
    for (int s = 0; s < seq_len; s++) {
        int id = input_ids[s];
        if (id < 0 || id >= V) continue;
        float *dst = hidden + s * h;
        if (m->embed_tokens) {
            memcpy(dst, m->embed_tokens + (size_t)id * h, (size_t)h * sizeof(float));
        } else if (m->embed_raw) {
            bf16_to_float_vec((const uint16_t *)m->embed_raw + (size_t)id * h, dst, h);
        }
    }

    /* Layer loop */
    float *layer_out = g_bufs.layer_out;
    for (int l = 0; l < cfg->num_layers; l++) {
        Layer *layer = &m->layers[l];

        if (layer->layer_type == 1) {
            gdn_layer_forward(layer, cfg, hidden, layer_out, seq_len);
        } else {
            full_attn_layer_forward(layer, cfg, hidden, layer_out,
                                     seq_len, cache, tq_cache, l);
        }
        float *tmp = hidden;
        hidden = layer_out;
        layer_out = tmp;

    }
    if (cache != NULL) cache->seq_len += seq_len;
    if (tq_cache != NULL) tq_cache->seq_len += seq_len;

    /* Final norm */
    for (int s = 0; s < seq_len; s++) {
        rms_norm(hidden + s * h, m->output_norm.weight,
                 hidden + s * h, h, cfg->rms_norm_eps);
    }

    /* LM head */
    float *last_hidden = hidden + (seq_len - 1) * h;
    if (m->lm_head_rms_norm.weight) {
        rms_norm(last_hidden, m->lm_head_rms_norm.weight,
                 last_hidden, h, cfg->rms_norm_eps);
    }
    if (m->lm_head.dtype == 1) {
        /* bf16 lm_head: use float matmul (mmap'd bf16 data) */
        matmul_bf16(last_hidden, (const uint16_t *)m->lm_head.weight,
                    logits_out, 1, h, V);
    } else if (m->lm_head.dtype == 2) {
        /* f32 lm_head (e.g. F16 converted to f32 at load time) */
        const float *w_f32 = (const float *)m->lm_head.weight;
        for (int n = 0; n < V; n++) {
            float sum = vec_dot_f32(last_hidden, w_f32 + (size_t)n * h, h);
            logits_out[n] = sum;
        }
    } else {
        ternary_matmul_cl(last_hidden, m->lm_head.weight, m->lm_head.scale,
                          m->lm_head.group_scale, m->lm_head.num_groups,
                          logits_out, 1, h, V);
    }



}

/* ============================================================================
 * Sampling
 * ============================================================================ */

/* Simple xorshift32 RNG */
static unsigned int xorshift32(unsigned int *state) {
    unsigned int x = *state;
    if (x == 0) x = 0x12345678u;  /* xorshift has fixed point at 0 */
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

    if (V > 300000) {
        fprintf(stderr, "Error: vocab_size too large\n");
        return 0;
    }

    float *logits = g_logits;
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
        if (m->config.eos_token_id2 >= 0 && next_token == m->config.eos_token_id2) break;
    }

    /* DO NOT free static buffer */
    return gen;
}
