/*
 * model.h -- UmAI C inference engine
 *
 * Struct definitions for model, config, layers, and weights.
 * All weights are stored in packed format (uint8 for ternary).
 */

#ifndef MODEL_H
#define MODEL_H

#include <stdint.h>
#include <stddef.h>
#include "kv_cache.h"

/* ============================================================================
 * CONFIG
 * ============================================================================ */

typedef struct {
    int num_layers;              /* 2B:24, 9B:32 */
    int hidden_size;             /* 2B:2048, 9B:4096 */
    int num_attention_heads;     /* 2B:8, 9B:16 */
    int num_key_value_heads;     /* 2B:2, 9B:4 */
    int head_dim;                /* 256 */
    int intermediate_size;       /* 2B:6144, 9B:12288 */
    int vocab_size;              /* 248320 */
    float rope_theta;            /* 10000000.0 */
    float rms_norm_eps;          /* 1e-6 */
    int max_position_embeddings; /* 262144 */
    int bos_token_id;            /* Mixtral:1, Qwen:-1 */
    int eos_token_id;            /* 248046 */
    int eos_token_id2;           /* secondary EOS: Qwen3.5=248044 (<|endoftext|>), Mixtral=-1 */
    int model_type;              /* 0=qwen3.5, 1=mixtral */
    float partial_rotary_factor; /* 0.25 for Qwen3.5 (apply RoPE to first 25% of head_dim) */
    int   attn_output_gate;      /* 1 = q_proj outputs Q+gate (2x width), Qwen3.5 style */
    int   full_attention_interval; /* every Nth layer is full_attention (4 for Qwen3.5) */
    int   gdn_num_heads;         /* recurrence heads (= A_log dim): 2B:16, 9B:32 */
    int   gdn_num_key_heads;     /* Q/K heads in GDN: 16 for both 2B and 9B */
    int   gdn_key_head_dim;      /* 128 */
    int   gdn_conv_kernel_size;  /* 4 */

    /* MoE (Mixture of Experts) -- 0 = dense FFN (default) */
    int   num_local_experts;     /* total experts per layer (Mixtral: 8, Grok-1: 8) */
    int   num_experts_per_tok;   /* top-K experts per token (Mixtral: 2, Grok-1: 2) */
    int   is_moe;                /* 1 = MoE model, 0 = dense */

    /* Think tokens (Qwen3.5 only, -1 = disabled) */
    int   think_open_id;         /* <think> token id */
    int   think_close_id;        /* </think> token id */

    /* Packing format: 0 = 2-bit (4/byte, codys12), 1 = base5 (5/byte) */
    int   packing_base5;
} Config;

/* ============================================================================
 * PACKED LINEAR (ternary weight)
 * ============================================================================
 * Weight stored as packed uint8: (out_features/4, in_features)
 * 4 ternary values {-1,0,+1} per byte
 * Scale is per-tensor float32
 */

typedef struct {
    uint8_t *weight;      /* packed: (out_features/4) x in_features bytes, OR bf16/f32 data */
    float    scale;       /* per-tensor scale (used when group_scale==NULL) */
    float   *group_scale; /* per-group scale [out_features * num_groups], NULL = per-tensor */
    int      group_size;  /* elements per group (e.g. 128), 0 = per-tensor */
    int      num_groups;  /* in_features / group_size, 0 = per-tensor */
    int      out_features;
    int      in_features;
    int      is_mmap;     /* 1 if weight points into mmap'd region (don't free) */
    int      dtype;       /* 0 = packed ternary (uint8), 1 = bf16, 2 = f32 */
    int      packed_len;  /* total packed bytes: 2bit=(N/4)*K, base5=N*ceil(K/5) */
} PackedLinear;

/* ============================================================================
 * RMSNorm
 * ============================================================================ */

typedef struct {
    float *weight;  /* (hidden_size) float — stored as f32 for simplicity */
    float  eps;
} RMSNorm;

/* ============================================================================
 * ATTENTION LAYER
 * ============================================================================ */

typedef struct {
    RMSNorm input_layernorm;          /* pre-attention norm */

    /* Per-projection RMSNorms (BitNet) */
    RMSNorm q_proj_norm;
    RMSNorm k_proj_norm;
    RMSNorm v_proj_norm;
    RMSNorm o_proj_norm;

    /* Qwen3 Q/K norms */
    RMSNorm q_norm;
    RMSNorm k_norm;

    /* Projections (packed ternary) */
    PackedLinear q_proj;
    PackedLinear k_proj;
    PackedLinear v_proj;
    PackedLinear o_proj;
} AttentionLayer;

/* ============================================================================
 * FFN (SwiGLU)
 * ============================================================================ */

typedef struct {
    RMSNorm post_attention_layernorm; /* pre-FFN norm */

    /* Per-projection RMSNorms (BitNet) */
    RMSNorm gate_proj_norm;
    RMSNorm up_proj_norm;
    RMSNorm down_proj_norm;

    /* Projections (packed ternary) */
    PackedLinear gate_proj;
    PackedLinear up_proj;
    PackedLinear down_proj;
} FFNLayer;

/* ============================================================================
 * MoE (Mixture of Experts) FFN Layer
 * ============================================================================
 * Each MoE layer has N experts (each a full SwiGLU FFN) + a router gate.
 * Router: linear(hidden_size -> num_experts), no bias.
 * Per token: softmax(router) -> top-K -> weighted sum of expert outputs.
 */

typedef struct {
    /* Router gate: hidden_size -> num_experts (small, always f32 or bf16) */
    float *gate_weight;          /* (num_experts, hidden_size) f32 */
    int    num_experts;
    int    num_experts_per_tok;  /* top-K */

    /* Expert FFNs: array of FFNLayer */
    FFNLayer *experts;           /* [num_experts] */
} MoELayer;

/* ============================================================================
 * Gated DeltaNet Layer (Qwen3.5-2B linear_attention)
 * ============================================================================ */

typedef struct GatedDeltaNetLayer {
    /* Pre-norm */
    RMSNorm norm;

    /* Packed ternary projections */
    PackedLinear in_proj_qkv;
    PackedLinear in_proj_a;
    PackedLinear in_proj_b;
    PackedLinear in_proj_z;
    PackedLinear out_proj;

    /* Non-packed parameters */
    float *A_log;
    float *dt_bias;
    float *conv1d_weight;
    int   conv_kernel_size;

    /* Runtime state (for decode) */
    float *state;
    int   state_size;

    int num_heads;       /* = num_value_heads for recurrence (A_log dim) */
    int num_key_heads;   /* Q/K head count (may differ from num_heads in 9B+) */
    int head_dim;        /* key_head_dim = value_head_dim = 128 */
} GatedDeltaNetLayer;

/* ============================================================================
 * DECODER LAYER (Hybrid)
 * ============================================================================ */

typedef struct {
    AttentionLayer     attn;       /* for full_attention layers */
    FFNLayer           ffn;        /* dense FFN (used when layer_type != 2) */
    GatedDeltaNetLayer gdn;        /* for linear_attention layers */
    MoELayer           moe;        /* MoE FFN (used when layer_type == 2) */
    int                layer_type; /* 0 = full_attention, 1 = linear_attention, 2 = moe_attention */
} Layer;

/* ============================================================================
 * FULL MODEL
 * ============================================================================ */

typedef struct {
    Config config;

    /* Embedding (lazy: zero-copy bf16 from mmap, convert one row at a time) */
    float *embed_tokens;       /* f32 version (NULL when using lazy bf16) */
    const void *embed_raw;     /* raw mmap pointer for lazy bf16/f16 */
    int embed_dtype;           /* 0=f32 (use embed_tokens), 1=bf16, 2=f16 */

    /* Layers */
    Layer *layers;         /* [num_layers] */

    /* Final norm */
    RMSNorm output_norm;

    /* LM head (packed ternary) */
    RMSNorm lm_head_rms_norm;
    PackedLinear lm_head;

    /* Safetensors mmap (kept open for zero-copy weight access) */
    void  *_st_handle;     /* Safetensors* (opaque, freed by model_free) */
    void  *weight_pool;    /* hugepage-backed pool for ternary weights */
    size_t weight_pool_sz; /* total bytes in weight_pool */
} Model;

/* ============================================================================
 * INIT / FREE
 * ============================================================================ */

int  model_init(Model *m, const Config *cfg);
void model_free(Model *m);

/* Load weights from custom binary format */
int  model_load(Model *m, const char *path);

/* Load config from JSON (or hardcode defaults) */
void config_default(Config *cfg);   /* Qwen3.5-2B */
void config_9b(Config *cfg);       /* Qwen3.5-9B */
void config_27b(Config *cfg);      /* Qwen3.5-27B */
void config_bonsai8b(Config *cfg); /* PrismML Ternary-Bonsai-8B */
void config_mixtral(Config *cfg);  /* Mixtral-8x7B MoE */

/* ============================================================================
 * Forward Pass
 * ============================================================================ */

void model_forward(Model *m, int *input_ids, int seq_len,
                   float *logits_out, KVCache *cache, TQKVCache *tq_cache);

/* Sampling parameters */
typedef struct {
    float temperature;    /* 0 = greedy, >0 = sampling (default 0.7) */
    float top_p;          /* nucleus sampling threshold (default 0.9) */
    int   top_k;          /* top-k filter, 0 = disabled (default 40) */
    unsigned int seed;    /* RNG seed */
} SampleParams;

/* Callback: called after each token is generated. Return 0 to continue, 1 to stop. */
typedef int (*token_callback_fn)(int token_id, void *user_data);

int  model_generate(Model *m, int *prompt, int prompt_len,
                    int *output, int max_new_tokens,
                    KVCache *cache, TQKVCache *tq_cache);

int  model_generate_ex(Model *m, int *prompt, int prompt_len,
                       int *output, int max_new_tokens,
                       KVCache *cache, TQKVCache *tq_cache,
                       SampleParams *params,
                       token_callback_fn callback, void *cb_data);

#endif /* MODEL_H */
