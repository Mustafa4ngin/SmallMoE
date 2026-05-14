/*
 * model.c -- UmAI C inference engine
 *
 * Model loading from safetensors → Model struct.
 * Maps tensor names to struct fields.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include "model.h"
#include "ops.h"
#include "pack.h"
#include "safetensors.h"

/* ============================================================================
 * Helpers: BF16/F16 → float conversion
 * ============================================================================ */

static float bf16_to_float(uint16_t bf16) {
    /* BF16: sign(1) | exp(8) | mantissa(7) */
    /* Extend to float: add 16 zero bits to mantissa */
    uint32_t f32 = (uint32_t)bf16 << 16;
    float f;
    memcpy(&f, &f32, 4);
    return f;
}

static float f16_to_float(uint16_t f16) {
    /* F16: sign(1) | exp(5) | mantissa(10), bias=15 */
    uint32_t sign = (f16 >> 15) & 0x1;
    uint32_t exp = (f16 >> 10) & 0x1F;
    uint32_t mant = f16 & 0x3FF;

    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        /* Denormalized: 2^(-14) * (mant / 1024) */
        float f = (float)mant / 1024.0f * powf(2.0f, -14.0f);
        return sign ? -f : f;
    } else if (exp == 31) {
        static const float pos_inf = 1.0f / 0.0f;
        static const float neg_inf = -1.0f / 0.0f;
        static const float qnan = 0.0f / 0.0f;
        if (mant == 0) return sign ? neg_inf : pos_inf;
        return qnan;
    } else {
        /* Normalized: 2^(exp-15) * (1 + mant/1024) */
        float f = (1.0f + (float)mant / 1024.0f) * powf(2.0f, (float)exp - 15.0f);
        return sign ? -f : f;
    }
}

static void copy_bf16_to_float(const void *src, float *dst, int n) {
    const uint16_t *s = (const uint16_t *)src;
    for (int i = 0; i < n; i++) {
        dst[i] = bf16_to_float(s[i]);
    }
}

static void copy_f16_to_float(const void *src, float *dst, int n) {
    const uint16_t *s = (const uint16_t *)src;
    for (int i = 0; i < n; i++) {
        dst[i] = f16_to_float(s[i]);
    }
}

/* ============================================================================
 * Helpers: load tensor into Model field
 * ============================================================================ */

static int load_packed_linear(Safetensors *st, PackedLinear *pl,
                               const char *weight_name, const char *scale_name,
                               int expected_out, int expected_in) {
    StTensor wt, sc;

    if (safetensors_get_tensor(st, weight_name, &wt) != 0) {
        return -1;  /* critical missing weight */
    }
    pl->group_scale = NULL;
    pl->group_size = 0;
    pl->num_groups = 0;
    if (safetensors_get_tensor(st, scale_name, &sc) != 0) {
        pl->scale = 1.0f;
    } else if (sc.ndim == 2 && sc.shape[1] > 1) {
        /* Per-group scale [N, num_groups] */
        int N = (int)sc.shape[0];
        int ng = (int)sc.shape[1];
        size_t bytes = (size_t)N * ng * sizeof(float);
        pl->group_scale = (float *)malloc(bytes);
        if (pl->group_scale) {
            memcpy(pl->group_scale, safetensors_data_ptr(st, &sc), bytes);
        }
        pl->num_groups = ng;
        pl->group_size = expected_in / ng;
        pl->scale = 1.0f;
    } else if (sc.shape[0] > 1) {
        /* Per-row scale [N] — treat as 1 group covering full row */
        int N = (int)sc.shape[0];
        pl->group_scale = (float *)malloc((size_t)N * sizeof(float));
        if (pl->group_scale) {
            memcpy(pl->group_scale, safetensors_data_ptr(st, &sc),
                   (size_t)N * sizeof(float));
        }
        pl->num_groups = 1;
        pl->group_size = expected_in;
        pl->scale = 1.0f;
    } else {
        float *scale_ptr = (float *)safetensors_data_ptr(st, &sc);
        pl->scale = *scale_ptr;
    }

    /* Zero-copy mmap */
    if (pl->weight && !pl->is_mmap) free(pl->weight);
    pl->weight = (uint8_t *)safetensors_data_ptr(st, &wt);
    pl->is_mmap = 1;
    pl->packed_len = (int)wt.size;

    /* Detect dtype from safetensors tensor dtype */
    /* StDtype enum in our header: F16=0, F32=1, BF16=2, U8=3 */
    if (wt.dtype == ST_DTYPE_BF16) {
        pl->dtype = 1;
        pl->out_features = (int)wt.shape[0];
        pl->in_features  = wt.ndim > 1 ? (int)wt.shape[1] : 1;
    } else if (wt.dtype == ST_DTYPE_F32) {
        pl->dtype = 2;
        pl->out_features = (int)wt.shape[0];
        pl->in_features  = wt.ndim > 1 ? (int)wt.shape[1] : 1;
    } else if (wt.dtype == ST_DTYPE_F16) {
        /* F16: convert to f32 at load time (no F16 matmul kernel) */
        pl->dtype = 2;
        pl->out_features = (int)wt.shape[0];
        pl->in_features  = wt.ndim > 1 ? (int)wt.shape[1] : 1;
        int n = pl->out_features * pl->in_features;
        float *f32_data = (float *)malloc((size_t)n * sizeof(float));
        if (!f32_data) return -1;
        copy_f16_to_float(safetensors_data_ptr(st, &wt), f32_data, n);
        if (pl->weight && !pl->is_mmap) free(pl->weight);
        pl->weight = (uint8_t *)f32_data;
        pl->is_mmap = 0;
        pl->packed_len = n * (int)sizeof(float);
        return 0;
    } else if (wt.dtype == ST_DTYPE_U8 && wt.ndim == 1) {
        /* Base-5 format: 1D uint8 tensor, shape from caller (config) */
        pl->dtype = 0;
        pl->out_features = expected_out;
        pl->in_features  = expected_in;
    } else {
        /* 2-bit format: 2D uint8 tensor (N/4, K).
         * Use expected dimensions (real N and K from config), not packed shape.
         * wt.shape[0] = N/4, but callers pass the real N as expected_out. */
        pl->dtype = 0;
        pl->out_features = expected_out;
        pl->in_features  = expected_in;
    }

    return 0;
}

static int load_rmsnorm(Safetensors *st, RMSNorm *rn,
                        const char *name, int expected_size) {
    StTensor t;
    if (safetensors_get_tensor(st, name, &t) != 0) return 0; /* tolerate missing */

    /* CRITICAL: Use ACTUAL tensor size from safetensors, NOT the expected_size parameter.
     * This makes the engine work with any model size (quantized or full-precision).
     * The expected_size parameter is kept for API compatibility but ignored for allocation. */
    int actual_size = (int)t.shape[0];

    /* Free any pre-existing allocation (from model_init or previous load) if size differs */
    if (rn->weight) {
        free(rn->weight);
        rn->weight = NULL;
    }

    /* Allocate with actual tensor size */
    rn->weight = (float *)malloc((size_t)actual_size * sizeof(float));
    if (!rn->weight) return -1;

    rn->eps = 1e-6f;  /* default */

    void *src = safetensors_data_ptr(st, &t);
    if (t.dtype == ST_DTYPE_BF16) {
        copy_bf16_to_float(src, rn->weight, actual_size);
    } else if (t.dtype == ST_DTYPE_F16) {
        copy_f16_to_float(src, rn->weight, actual_size);
    } else {
        memcpy(rn->weight, src, (size_t)actual_size * sizeof(float));
    }
    return 0;
}

static int load_embedding_lazy(Safetensors *st, Model *m,
                               const char *name, int vocab, int hidden) {
    (void)vocab; (void)hidden;
    StTensor t;
    if (safetensors_get_tensor(st, name, &t) != 0) return 0; /* tolerate missing */

    void *src = safetensors_data_ptr(st, &t);

    if (t.dtype == ST_DTYPE_BF16) {
        m->embed_raw = src;
        m->embed_dtype = 1;
        m->embed_tokens = NULL;  /* saves ~2.3 GB RAM */
    } else if (t.dtype == ST_DTYPE_F16) {
        m->embed_raw = src;
        m->embed_dtype = 2;
        m->embed_tokens = NULL;
    } else {
        /* f32: point directly into mmap */
        m->embed_tokens = (float *)src;
        m->embed_raw = NULL;
        m->embed_dtype = 0;
    }
    return 0;
}

/* ============================================================================
 * Model init / free
 * ============================================================================ */

int model_init(Model *m, const Config *cfg) {
    memset(m, 0, sizeof(*m));
    m->config = *cfg;

    m->layers = (Layer *)calloc(cfg->num_layers, sizeof(Layer));
    if (!m->layers) return -1;

    /* Allocate per-layer buffers */
    for (int l = 0; l < cfg->num_layers; l++) {
        Layer *layer = &m->layers[l];
        /* RMSNorm weights: NOT pre-allocated here.
         * load_rmsnorm() allocates based on ACTUAL tensor size from safetensors.
         * This makes the engine robust to any model size (quantized or real).
         * PackedLinear weights are also not pre-allocated (zero-copy mmap). */

        /* Attention RMSNorms - will be allocated by load_rmsnorm */
        layer->attn.input_layernorm.weight = NULL;
        layer->attn.q_proj_norm.weight     = NULL;
        layer->attn.k_proj_norm.weight     = NULL;
        layer->attn.v_proj_norm.weight     = NULL;
        layer->attn.o_proj_norm.weight     = NULL;
        layer->attn.q_norm.weight          = NULL;
        layer->attn.k_norm.weight          = NULL;

        /* PackedLinear weights: NOT pre-allocated.
         * load_packed_linear() sets them to zero-copy mmap pointers.
         * Saves ~1.8 GB peak memory during loading. */
        layer->attn.q_proj.weight = NULL;
        layer->attn.k_proj.weight = NULL;
        layer->attn.v_proj.weight = NULL;
        layer->attn.o_proj.weight = NULL;

        /* FFN RMSNorms - will be allocated by load_rmsnorm */
        layer->ffn.post_attention_layernorm.weight = NULL;
        layer->ffn.gate_proj_norm.weight           = NULL;
        layer->ffn.up_proj_norm.weight             = NULL;
        layer->ffn.down_proj_norm.weight           = NULL;

        /* FFN PackedLinear weights: set by load_packed_linear (mmap) */
        layer->ffn.gate_proj.weight = NULL;
        layer->ffn.up_proj.weight = NULL;
        layer->ffn.down_proj.weight = NULL;

        /* MoE layer setup */
        if (cfg->is_moe) {
            layer->layer_type = 2;  /* MoE attention (full attn + MoE FFN) */
            int ne = cfg->num_local_experts;
            layer->moe.num_experts = ne;
            layer->moe.num_experts_per_tok = cfg->num_experts_per_tok;
            layer->moe.gate_weight = NULL;  /* loaded from safetensors */
            layer->moe.experts = (FFNLayer *)calloc(ne, sizeof(FFNLayer));
            if (!layer->moe.experts) {
                fprintf(stderr, "Error: MoE expert alloc failed layer %d\n", l);
                return -1;
            }
        }

        /* GatedDeltaNetLayer allocation (Qwen3.5 hybrid -- config-driven) */
        if (!cfg->is_moe && cfg->full_attention_interval > 0) {
            layer->layer_type = ((l % cfg->full_attention_interval) != (cfg->full_attention_interval - 1)) ? 1 : 0;
        } else if (!cfg->is_moe) {
            layer->layer_type = 0;
        }
        if (layer->layer_type == 1) {
            int nh  = cfg->gdn_num_heads;       /* value/recurrence heads */
            int nkh = cfg->gdn_num_key_heads;   /* Q/K heads */
            int hd  = cfg->gdn_key_head_dim;
            int ks  = cfg->gdn_conv_kernel_size;

            layer->gdn.num_heads     = nh;
            layer->gdn.num_key_heads = nkh;
            layer->gdn.head_dim      = hd;
            layer->gdn.conv_kernel_size = ks;

            /* QKV dim: Q(nkh*hd) + K(nkh*hd) + V(nh*hd) */
            int gdn_qkv_dim = 2 * nkh * hd + nh * hd;
            layer->gdn.A_log  = (float *)malloc((size_t)nh * sizeof(float));
            layer->gdn.dt_bias = (float *)malloc((size_t)nh * sizeof(float));
            layer->gdn.conv1d_weight = (float *)malloc((size_t)gdn_qkv_dim * ks * sizeof(float));
            layer->gdn.state_size = nh * hd * hd;
            layer->gdn.state = (float *)malloc((size_t)layer->gdn.state_size * sizeof(float));
            if (layer->gdn.state) {
                memset(layer->gdn.state, 0, (size_t)layer->gdn.state_size * sizeof(float));
            }
        }
    }

    /* Note: RMSNorm weights are intentionally NULL here.
     * load_rmsnorm() will allocate them based on actual tensor sizes from safetensors.
     * No verification of RMSNorms needed — load_rmsnorm handles allocation.
     * Only verify GatedDeltaNetLayer allocations for linear_attention layers. */
    for (int l2 = 0; l2 < cfg->num_layers; l2++) {
        Layer *chk = &m->layers[l2];
        if (chk->layer_type == 1) {
            if (!chk->gdn.A_log || !chk->gdn.dt_bias || !chk->gdn.conv1d_weight ||
                !chk->gdn.state) {
                fprintf(stderr, "Error: model_init layer %d GatedDeltaNet alloc failed\n", l2);
                return -1;
            }
        }
    }

    /* Final norm and LM head RMSNorm: NOT pre-allocated.
     * load_rmsnorm() will allocate based on actual tensor size. */
    m->output_norm.weight = NULL;
    m->lm_head_rms_norm.weight = NULL;

    /* Note: output_norm and lm_head_rms_norm are intentionally NULL.
     * load_rmsnorm() will allocate them in model_load based on actual tensor sizes. */

    return 0;
}

/* g_weight_pool set by model_load so free_packed_linear skips pool-backed weights */
static uint8_t *g_weight_pool = NULL;
static size_t   g_weight_pool_sz = 0;

static void free_packed_linear(PackedLinear *pl) {
    if (pl->weight && !pl->is_mmap) {
        uint8_t *w = pl->weight;
        if (!(g_weight_pool && w >= g_weight_pool && w < g_weight_pool + g_weight_pool_sz))
            free(w);
    }
    pl->weight = NULL;
    free(pl->group_scale);
    pl->group_scale = NULL;
}

void model_free(Model *m) {
    if (!m) return;

    if (m->layers) {
        for (int l = 0; l < m->config.num_layers; l++) {
            Layer *layer = &m->layers[l];
            /* Free attention norms (always malloc'd, bf16->f32 converted) */
            free(layer->attn.input_layernorm.weight);
            free(layer->attn.q_proj_norm.weight);
            free(layer->attn.k_proj_norm.weight);
            free(layer->attn.v_proj_norm.weight);
            free(layer->attn.o_proj_norm.weight);
            free(layer->attn.q_norm.weight);
            free(layer->attn.k_norm.weight);
            /* Free packed weights (skip if mmap'd) */
            free_packed_linear(&layer->attn.q_proj);
            free_packed_linear(&layer->attn.k_proj);
            free_packed_linear(&layer->attn.v_proj);
            free_packed_linear(&layer->attn.o_proj);
            /* Free FFN */
            free(layer->ffn.post_attention_layernorm.weight);
            free(layer->ffn.gate_proj_norm.weight);
            free(layer->ffn.up_proj_norm.weight);
            free(layer->ffn.down_proj_norm.weight);
            free_packed_linear(&layer->ffn.gate_proj);
            free_packed_linear(&layer->ffn.up_proj);
            free_packed_linear(&layer->ffn.down_proj);

            /* Free GatedDeltaNetLayer allocations */
            if (layer->layer_type == 1) {
                free(layer->gdn.A_log);
                free(layer->gdn.dt_bias);
                free(layer->gdn.conv1d_weight);
                free(layer->gdn.state);
            }

            /* Free MoE allocations */
            if (layer->layer_type == 2 && layer->moe.experts) {
                for (int e = 0; e < layer->moe.num_experts; e++) {
                    FFNLayer *exp = &layer->moe.experts[e];
                    free(exp->gate_proj_norm.weight);
                    free(exp->up_proj_norm.weight);
                    free(exp->down_proj_norm.weight);
                    free_packed_linear(&exp->gate_proj);
                    free_packed_linear(&exp->up_proj);
                    free_packed_linear(&exp->down_proj);
                }
                free(layer->moe.experts);
                free(layer->moe.gate_weight);
            }
        }
        free(m->layers);
    }

    /* embed_tokens: NULL (lazy bf16) or points into mmap (f32) — don't free */
    free(m->output_norm.weight);
    free(m->lm_head_rms_norm.weight);
    free_packed_linear(&m->lm_head);

    /* Free hugepage weight pool */
    if (m->weight_pool) {
        munmap(m->weight_pool, m->weight_pool_sz);
        g_weight_pool = NULL;
        g_weight_pool_sz = 0;
    }

    /* Close safetensors mmap */
    if (m->_st_handle) {
        safetensors_close((Safetensors *)m->_st_handle);
        free(m->_st_handle);
    }

    memset(m, 0, sizeof(*m));
}

/* ============================================================================
 * Base5 -> 2-bit runtime repacking (eliminates mullo decode chain)
 * ============================================================================
 * 2-bit format: (N/4, K) uint8.  Each byte packs 4 neurons:
 *   bits 0-1 = neuron pr,  bits 2-3 = neuron pr+N/4,
 *   bits 4-5 = neuron pr+2*N/4,  bits 6-7 = neuron pr+3*N/4.
 * Value encoding: 0->-1, 1->0, 2->+1.
 */
/* Calculate 2-bit size for a packed linear (used by pool pre-allocation) */
static size_t twobit_size(const PackedLinear *pl) {
    if (!pl->weight || pl->dtype != 0) return 0;
    int N = pl->out_features, K = pl->in_features;
    if (N < 4 || K == 0 || (N % 4) != 0) return 0;
    return (size_t)(N / 4) * K;
}

/* Convert base5→2bit into pre-allocated destination buffer (pool or calloc) */
static int convert_pl_base5_to_2bit_into(PackedLinear *pl, uint8_t *dst) {
    if (!pl->weight || pl->dtype != 0) return 0;
    int N = pl->out_features, K = pl->in_features;
    if (N < 4 || K == 0 || (N % 4) != 0) return 0;

    int quarter = N / 4;
    int pK5 = (K + 4) / 5;
    size_t new_len = (size_t)quarter * K;
    memset(dst, 0, new_len);

    const uint8_t *base5 = pl->weight;
    for (int n = 0; n < N; n++) {
        const uint8_t *row = base5 + (size_t)n * pK5;
        int quad = n / quarter;
        int pr   = n % quarter;
        int shift = (3 - quad) * 2;
        uint8_t *out_row = dst + (size_t)pr * K;
        int k = 0;
        for (int j = 0; j < pK5 && k < K; j++) {
            const int8_t *v = BASE5_LUT[row[j]];
            int rem = K - k;
            if (rem > 5) rem = 5;
            for (int d = 0; d < rem; d++, k++)
                out_row[k] |= (uint8_t)((v[d] + 1) << shift);
        }
    }

    pl->weight = dst;
    pl->is_mmap = 0;
    pl->packed_len = (int)new_len;
    return 1;
}

/* ============================================================================
 * Load from safetensors
 * ============================================================================ */

int model_load(Model *m, const char *path) {
    /* Allocate on heap so it persists (mmap'd weights point into it) */
    Safetensors *st = (Safetensors *)malloc(sizeof(Safetensors));
    if (safetensors_open(st, path) != 0) { free(st); return -1; }
    m->_st_handle = st;
    Config *cfg = &m->config;
    int h = cfg->hidden_size;
    int i = cfg->intermediate_size;
    int hd = cfg->head_dim;
    int V = cfg->vocab_size;
    int qh = cfg->num_attention_heads;
    int kvh = cfg->num_key_value_heads;
    int q_out = qh * hd * (cfg->attn_output_gate ? 2 : 1);
    int k_out = kvh * hd;
    int v_out = kvh * hd;
    int o_out = h;

    /* Auto-detect base-5 format: check if first ternary tensor is 1D */
    {
        StTensor probe;
        if (safetensors_get_tensor(st, "model.layers.0.self_attn.q_proj.weight", &probe) == 0) {
            if (probe.dtype == ST_DTYPE_U8 && probe.ndim == 1) {
                cfg->packing_base5 = 1;
                base5_init_lut();
                ops_set_packing_base5(1);
                printf("[INFO] Base-5 packing detected (5 values/byte)\n");
            }
        }
    }

    /* Embedding (lazy: zero-copy bf16 from mmap) */
    if (load_embedding_lazy(st, m, "model.embed_tokens.weight", V, h) != 0) {
        fprintf(stderr, "Error: failed to load embedding weights\n");
        return -1;
    }

    /* Layers */
    for (int l = 0; l < cfg->num_layers; l++) {
        Layer *layer = &m->layers[l];
        char name[ST_MAX_NAME];

        /* Input layernorm */
        snprintf(name, sizeof(name), "model.layers.%d.input_layernorm.weight", l);
        load_rmsnorm(st, &layer->attn.input_layernorm, name, h);

        /* Per-proj RMSNorms + PackedLinears */
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.q_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_proj.weight", l);
        char scale_name[ST_MAX_NAME];
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.q_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.q_proj, name, scale_name, q_out, h);

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.k_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.k_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.k_proj, name, scale_name, k_out, h);

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.v_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.v_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.v_proj, name, scale_name, v_out, h);

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.o_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.o_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.o_proj, name, scale_name, o_out, qh * hd);

        /* Q/K norms */
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_norm.weight", l);
        load_rmsnorm(st, &layer->attn.q_norm, name, hd);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_norm.weight", l);
        load_rmsnorm(st, &layer->attn.k_norm, name, hd);

        /* Post-attention layernorm */
        snprintf(name, sizeof(name), "model.layers.%d.post_attention_layernorm.weight", l);
        load_rmsnorm(st, &layer->ffn.post_attention_layernorm, name, h);

        /* Dense FFN loading (skip for MoE layers — experts loaded below) */
        if (layer->layer_type != 2) {
            snprintf(name, sizeof(name), "model.layers.%d.mlp.gate_proj.rms_norm.weight", l);
            load_rmsnorm(st, &layer->ffn.gate_proj_norm, name, h);
            snprintf(name, sizeof(name), "model.layers.%d.mlp.gate_proj.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.mlp.gate_proj.weight_scale", l);
            load_packed_linear(st, &layer->ffn.gate_proj, name, scale_name, i, h);

            snprintf(name, sizeof(name), "model.layers.%d.mlp.up_proj.rms_norm.weight", l);
            load_rmsnorm(st, &layer->ffn.up_proj_norm, name, h);
            snprintf(name, sizeof(name), "model.layers.%d.mlp.up_proj.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.mlp.up_proj.weight_scale", l);
            load_packed_linear(st, &layer->ffn.up_proj, name, scale_name, i, h);

            snprintf(name, sizeof(name), "model.layers.%d.mlp.down_proj.rms_norm.weight", l);
            load_rmsnorm(st, &layer->ffn.down_proj_norm, name, i);
            snprintf(name, sizeof(name), "model.layers.%d.mlp.down_proj.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.mlp.down_proj.weight_scale", l);
            load_packed_linear(st, &layer->ffn.down_proj, name, scale_name, h, i);
        }

        /* MoE (Mixture of Experts) loading for Mixtral/Grok-1 */
        if (layer->layer_type == 2) {
            char moe_name[ST_MAX_NAME];

            /* Router gate: model.layers.N.block_sparse_moe.gate.weight */
            snprintf(moe_name, sizeof(moe_name),
                     "model.layers.%d.block_sparse_moe.gate.weight", l);
            StTensor gate_t;
            if (safetensors_get_tensor(st, moe_name, &gate_t) == 0) {
                int ne = cfg->num_local_experts;
                int gate_elems = ne * h;
                layer->moe.gate_weight = (float *)malloc((size_t)gate_elems * sizeof(float));
                void *src = safetensors_data_ptr(st, &gate_t);
                if (gate_t.dtype == ST_DTYPE_BF16) {
                    copy_bf16_to_float(src, layer->moe.gate_weight, gate_elems);
                } else if (gate_t.dtype == ST_DTYPE_F16) {
                    copy_f16_to_float(src, layer->moe.gate_weight, gate_elems);
                } else {
                    memcpy(layer->moe.gate_weight, src, (size_t)gate_elems * sizeof(float));
                }
            } else {
                fprintf(stderr, "[WARN] MoE gate not found for layer %d\n", l);
            }

            /* Expert FFNs: w1=gate_proj, w2=down_proj, w3=up_proj */
            for (int e = 0; e < cfg->num_local_experts; e++) {
                FFNLayer *exp = &layer->moe.experts[e];

                /* w1 (gate_proj) */
                snprintf(moe_name, sizeof(moe_name),
                         "model.layers.%d.block_sparse_moe.experts.%d.w1.weight", l, e);
                snprintf(scale_name, sizeof(scale_name),
                         "model.layers.%d.block_sparse_moe.experts.%d.w1.weight_scale", l, e);
                load_packed_linear(st, &exp->gate_proj, moe_name, scale_name, i, h);

                /* w1 rms_norm (ternary models only) */
                snprintf(moe_name, sizeof(moe_name),
                         "model.layers.%d.block_sparse_moe.experts.%d.w1.rms_norm.weight", l, e);
                load_rmsnorm(st, &exp->gate_proj_norm, moe_name, h);

                /* w3 (up_proj) */
                snprintf(moe_name, sizeof(moe_name),
                         "model.layers.%d.block_sparse_moe.experts.%d.w3.weight", l, e);
                snprintf(scale_name, sizeof(scale_name),
                         "model.layers.%d.block_sparse_moe.experts.%d.w3.weight_scale", l, e);
                load_packed_linear(st, &exp->up_proj, moe_name, scale_name, i, h);

                /* w3 rms_norm (ternary models only) */
                snprintf(moe_name, sizeof(moe_name),
                         "model.layers.%d.block_sparse_moe.experts.%d.w3.rms_norm.weight", l, e);
                load_rmsnorm(st, &exp->up_proj_norm, moe_name, h);

                /* w2 (down_proj) */
                snprintf(moe_name, sizeof(moe_name),
                         "model.layers.%d.block_sparse_moe.experts.%d.w2.weight", l, e);
                snprintf(scale_name, sizeof(scale_name),
                         "model.layers.%d.block_sparse_moe.experts.%d.w2.weight_scale", l, e);
                load_packed_linear(st, &exp->down_proj, moe_name, scale_name, h, i);

                /* w2 rms_norm (ternary models only) */
                snprintf(moe_name, sizeof(moe_name),
                         "model.layers.%d.block_sparse_moe.experts.%d.w2.rms_norm.weight", l, e);
                load_rmsnorm(st, &exp->down_proj_norm, moe_name, i);
            }
        }

        /* Gated DeltaNet (linear_attention) loading for Qwen3.5-2B hybrid */
        if (layer->layer_type == 1) {
            /* Load GDN tensors: linear_attn.* (NOT self_attn.*) */
            char gdn_name[ST_MAX_NAME];
            
            /* GDN pre-norm */
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.norm.weight", l);
            load_rmsnorm(st, &layer->gdn.norm, gdn_name, h);
            
            /* GDN dimension calculations */
            int gdn_nh  = layer->gdn.num_heads;
            int gdn_nkh = layer->gdn.num_key_heads;
            int gdn_hd  = layer->gdn.head_dim;
            int gdn_qkv_out = 2 * gdn_nkh * gdn_hd + gdn_nh * gdn_hd;

            /* GDN input projections (QKV combined + A/B/Z gates) */
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.in_proj_qkv.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.in_proj_qkv.weight_scale", l);
            load_packed_linear(st, &layer->gdn.in_proj_qkv, gdn_name, scale_name, gdn_qkv_out, h);
            
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.in_proj_a.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.in_proj_a.weight_scale", l);
            load_packed_linear(st, &layer->gdn.in_proj_a, gdn_name, scale_name, gdn_nh, h);
            
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.in_proj_b.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.in_proj_b.weight_scale", l);
            load_packed_linear(st, &layer->gdn.in_proj_b, gdn_name, scale_name, gdn_nh, h);
            
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.in_proj_z.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.in_proj_z.weight_scale", l);
            load_packed_linear(st, &layer->gdn.in_proj_z, gdn_name, scale_name, h, h);
            
            /* GDN output projection */
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.out_proj.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.out_proj.weight_scale", l);
            load_packed_linear(st, &layer->gdn.out_proj, gdn_name, scale_name, h, h);
            
            /* GDN recurrent parameters (A_log, dt_bias, conv1d) - fp32 arrays, not PackedLinear */
            /* These are CRITICAL for GDN to function. If not loaded, fall back to full_attention. */
            int nh = layer->gdn.num_heads;
            int nkh = layer->gdn.num_key_heads;
            int hd = layer->gdn.head_dim;
            int gdn_param_size = nh * sizeof(float);
            int gdn_qkv = 2 * nkh * hd + nh * hd;
            int conv_elems = gdn_qkv * layer->gdn.conv_kernel_size;
            
            /* Try to load A_log (log of decay parameter) */
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.A_log", l);
            StTensor a_log_t;
            if (safetensors_get_tensor(st, gdn_name, &a_log_t) == 0) {
                if (layer->gdn.A_log) free(layer->gdn.A_log);
                layer->gdn.A_log = (float *)malloc(gdn_param_size);
                void *src = safetensors_data_ptr(st, &a_log_t);
                if (a_log_t.dtype == ST_DTYPE_F32) {
                    memcpy(layer->gdn.A_log, src, gdn_param_size);
                } else if (a_log_t.dtype == ST_DTYPE_BF16) {
                    /* Convert bf16 to f32 */
                    for (int i = 0; i < layer->gdn.num_heads; i++) {
                        uint16_t bf = ((uint16_t *)src)[i];
                        uint32_t f = (uint32_t)bf << 16;
                        memcpy(&layer->gdn.A_log[i], &f, 4);
                    }
                }
            } else {
                /* A_log not found - GDN cannot function, fall back to full_attention */
                fprintf(stderr, "[WARN] linear_attn.A_log not found for layer %d, using full_attention\n", l);
                layer->layer_type = 0;
            }
            
            if (layer->layer_type == 1) {
                /* Load dt_bias */
                snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.dt_bias", l);
                StTensor dt_t;
                if (safetensors_get_tensor(st, gdn_name, &dt_t) == 0) {
                    if (layer->gdn.dt_bias) free(layer->gdn.dt_bias);
                    layer->gdn.dt_bias = (float *)malloc(gdn_param_size);
                    void *src = safetensors_data_ptr(st, &dt_t);
                    if (dt_t.dtype == ST_DTYPE_F32) {
                        memcpy(layer->gdn.dt_bias, src, gdn_param_size);
                    } else if (dt_t.dtype == ST_DTYPE_BF16) {
                        for (int i = 0; i < layer->gdn.num_heads; i++) {
                            uint16_t bf = ((uint16_t *)src)[i];
                            uint32_t f = (uint32_t)bf << 16;
                            memcpy(&layer->gdn.dt_bias[i], &f, 4);
                        }
                    }
                }
                
                /* Load conv1d_weight */
                snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.conv1d.weight", l);
                StTensor conv_t;
                if (safetensors_get_tensor(st, gdn_name, &conv_t) == 0) {
                    if (layer->gdn.conv1d_weight) free(layer->gdn.conv1d_weight);
                    layer->gdn.conv1d_weight = (float *)malloc((size_t)conv_elems * sizeof(float));
                    void *src = safetensors_data_ptr(st, &conv_t);
                    if (conv_t.dtype == ST_DTYPE_F32) {
                        memcpy(layer->gdn.conv1d_weight, src, (size_t)conv_elems * sizeof(float));
                    } else if (conv_t.dtype == ST_DTYPE_BF16) {
                        for (int i = 0; i < conv_elems; i++) {
                            uint16_t bf = ((uint16_t *)src)[i];
                            uint32_t f = (uint32_t)bf << 16;
                            memcpy(&layer->gdn.conv1d_weight[i], &f, 4);
                        }
                    }
                }
            }
        }

        /* LM head scale placeholder */
        /* In real load, we'd read actual scale tensors */
    }

    /* Final norm */
    if (load_rmsnorm(st, &m->output_norm, "model.norm.weight", h) != 0) {
        fprintf(stderr, "Error: failed to load model.norm.weight\n");
        return -1;
    }

    /* LM head */
    load_rmsnorm(st, &m->lm_head_rms_norm, "lm_head.rms_norm.weight", h);
    if (load_packed_linear(st, &m->lm_head, "lm_head.weight", "lm_head.weight_scale", V, h) != 0) {
        fprintf(stderr, "Error: failed to load lm_head weights\n");
        return -1;
    }

    /* ── Hugepage weight pool ──
     * Consolidate all ternary weights into a single hugepage-backed mmap.
     * For base5 models: repack base5→2bit directly into the pool (zero copies).
     * For 2bit models: copy from mmap into pool.
     * Hugepages (2 MB) reduce TLB misses by 512× vs 4 KB pages. */
    {
        int is_base5 = cfg->packing_base5 && !getenv("SKIP_2BIT");

        /* Macro to accumulate size: use 2bit size for base5, packed_len for 2bit */
#define SZ_PL(pl) do { \
    if ((pl)->weight && (pl)->dtype == 0) \
        pool_total += is_base5 ? twobit_size(pl) : (size_t)(pl)->packed_len; \
} while(0)

        size_t pool_total = 0;
        for (int l = 0; l < cfg->num_layers; l++) {
            Layer *layer = &m->layers[l];
            SZ_PL(&layer->attn.q_proj); SZ_PL(&layer->attn.k_proj);
            SZ_PL(&layer->attn.v_proj); SZ_PL(&layer->attn.o_proj);
            if (layer->layer_type == 2) {
                for (int e = 0; e < layer->moe.num_experts; e++) {
                    FFNLayer *exp = &layer->moe.experts[e];
                    SZ_PL(&exp->gate_proj); SZ_PL(&exp->up_proj); SZ_PL(&exp->down_proj);
                }
            } else {
                SZ_PL(&layer->ffn.gate_proj); SZ_PL(&layer->ffn.up_proj);
                SZ_PL(&layer->ffn.down_proj);
            }
            if (layer->layer_type == 1) {
                SZ_PL(&layer->gdn.in_proj_qkv); SZ_PL(&layer->gdn.in_proj_a);
                SZ_PL(&layer->gdn.in_proj_b);   SZ_PL(&layer->gdn.in_proj_z);
                SZ_PL(&layer->gdn.out_proj);
            }
        }
        SZ_PL(&m->lm_head);
#undef SZ_PL

        if (pool_total > 0) {
            uint8_t *pool = (uint8_t *)mmap(NULL, pool_total, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (pool == MAP_FAILED) {
                fprintf(stderr, "[WARN] hugepage pool mmap failed (%.1f MB), using heap\n",
                        pool_total / (1024.0 * 1024.0));
                pool = NULL;
            }
            if (pool) {
                madvise(pool, pool_total, MADV_HUGEPAGE);
                m->weight_pool = pool;
                m->weight_pool_sz = pool_total;
                g_weight_pool = pool;
                g_weight_pool_sz = pool_total;
                uint8_t *pp = pool;
                int cnt = 0;

                /* Macro: repack base5→2bit into pool, or memcpy 2bit into pool */
#define POOL_PL(pl) do { \
    if ((pl)->weight && (pl)->dtype == 0) { \
        if (is_base5) { \
            size_t sz = twobit_size(pl); \
            if (sz > 0) { convert_pl_base5_to_2bit_into(pl, pp); pp += sz; cnt++; } \
        } else { \
            memcpy(pp, (pl)->weight, (pl)->packed_len); \
            if (!(pl)->is_mmap) free((pl)->weight); \
            (pl)->weight = pp; (pl)->is_mmap = 0; \
            pp += (pl)->packed_len; cnt++; \
        } \
    } \
} while(0)

                for (int l = 0; l < cfg->num_layers; l++) {
                    Layer *layer = &m->layers[l];
                    POOL_PL(&layer->attn.q_proj); POOL_PL(&layer->attn.k_proj);
                    POOL_PL(&layer->attn.v_proj); POOL_PL(&layer->attn.o_proj);
                    if (layer->layer_type == 2) {
                        for (int e = 0; e < layer->moe.num_experts; e++) {
                            FFNLayer *exp = &layer->moe.experts[e];
                            POOL_PL(&exp->gate_proj); POOL_PL(&exp->up_proj); POOL_PL(&exp->down_proj);
                        }
                    } else {
                        POOL_PL(&layer->ffn.gate_proj); POOL_PL(&layer->ffn.up_proj);
                        POOL_PL(&layer->ffn.down_proj);
                    }
                    if (layer->layer_type == 1) {
                        POOL_PL(&layer->gdn.in_proj_qkv); POOL_PL(&layer->gdn.in_proj_a);
                        POOL_PL(&layer->gdn.in_proj_b);   POOL_PL(&layer->gdn.in_proj_z);
                        POOL_PL(&layer->gdn.out_proj);
                    }
                }
                POOL_PL(&m->lm_head);
#undef POOL_PL

                if (is_base5) {
                    cfg->packing_base5 = 0;
                    ops_set_packing_base5(0);
                }
                printf("[INFO] Weight pool: %d tensors, %.1f MB (hugepage-backed%s)\n",
                       cnt, pool_total / (1024.0 * 1024.0),
                       is_base5 ? ", base5->2bit" : "");
            }
        }
    }

    return 0;
}

/* Shared Qwen3.5 defaults (same across all sizes) */
static void config_common(Config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->head_dim = 256;
    cfg->vocab_size = 248320;
    cfg->rope_theta = 10000000.0f;
    cfg->rms_norm_eps = 1e-6f;
    cfg->max_position_embeddings = 262144;
    cfg->bos_token_id = -1;
    cfg->eos_token_id = 248046;
    cfg->eos_token_id2 = 248044;   /* <|endoftext|> */
    cfg->model_type = 0;           /* qwen3.5 */
    cfg->partial_rotary_factor = 0.25f;
    cfg->attn_output_gate = 1;
    cfg->full_attention_interval = 4;
    cfg->gdn_key_head_dim = 128;
    cfg->gdn_conv_kernel_size = 4;
    cfg->think_open_id  = 248068;  /* <think> */
    cfg->think_close_id = 248069;  /* </think> */
}

/* Qwen3.5-2B preset */
void config_default(Config *cfg) {
    config_common(cfg);
    cfg->num_layers = 24;
    cfg->hidden_size = 2048;
    cfg->num_attention_heads = 8;
    cfg->num_key_value_heads = 2;
    cfg->intermediate_size = 6144;
    cfg->gdn_num_heads = 16;
    cfg->gdn_num_key_heads = 16;
}

/* Qwen3.5-9B preset */
void config_9b(Config *cfg) {
    config_common(cfg);
    cfg->num_layers = 32;
    cfg->hidden_size = 4096;
    cfg->num_attention_heads = 16;
    cfg->num_key_value_heads = 4;
    cfg->intermediate_size = 12288;
    cfg->gdn_num_heads = 32;
    cfg->gdn_num_key_heads = 16;
}

/* Qwen3.5-27B preset */
void config_27b(Config *cfg) {
    config_common(cfg);
    cfg->num_layers = 64;
    cfg->hidden_size = 5120;
    cfg->num_attention_heads = 24;
    cfg->num_key_value_heads = 4;
    cfg->intermediate_size = 17408;
    cfg->gdn_num_heads = 48;
    cfg->gdn_num_key_heads = 16;
}

/* PrismML Ternary-Bonsai-8B preset (Qwen3 architecture, native ternary) */
void config_bonsai8b(Config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers = 36;
    cfg->hidden_size = 4096;
    cfg->num_attention_heads = 32;
    cfg->num_key_value_heads = 8;
    cfg->head_dim = 128;
    cfg->intermediate_size = 12288;
    cfg->vocab_size = 151669;
    cfg->rope_theta = 1000000.0f;
    cfg->rms_norm_eps = 1e-6f;
    cfg->max_position_embeddings = 65536;
    cfg->bos_token_id = -1;
    cfg->eos_token_id = 151645;          /* <|im_end|> */
    cfg->eos_token_id2 = 151643;         /* <|endoftext|> */
    cfg->model_type = 0;                 /* standard transformer */
    cfg->partial_rotary_factor = 1.0f;   /* full RoPE */
    cfg->attn_output_gate = 0;           /* no output gate */
    cfg->full_attention_interval = 0;    /* all layers are full attention */
    cfg->gdn_num_heads = 0;              /* no GDN */
    cfg->gdn_num_key_heads = 0;
    cfg->gdn_key_head_dim = 0;
    cfg->gdn_conv_kernel_size = 0;
    cfg->is_moe = 0;
    cfg->think_open_id  = -1;
    cfg->think_close_id = -1;
    cfg->packing_base5  = 0;
}

/* Mixtral-8x7B MoE preset */
void config_mixtral(Config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers = 32;
    cfg->hidden_size = 4096;
    cfg->num_attention_heads = 32;
    cfg->num_key_value_heads = 8;
    cfg->head_dim = 128;
    cfg->intermediate_size = 14336;
    cfg->vocab_size = 32000;
    cfg->rope_theta = 1000000.0f;
    cfg->rms_norm_eps = 1e-5f;
    cfg->max_position_embeddings = 32768;
    cfg->bos_token_id = 1;
    cfg->eos_token_id = 2;
    cfg->eos_token_id2 = -1;            /* no secondary EOS */
    cfg->model_type = 1;                /* mixtral */
    cfg->partial_rotary_factor = 1.0f;  /* full RoPE */
    cfg->attn_output_gate = 0;          /* no output gate */
    cfg->full_attention_interval = 0;   /* all layers are full attention */
    cfg->gdn_num_heads = 0;             /* no GDN */
    cfg->gdn_num_key_heads = 0;
    cfg->gdn_key_head_dim = 0;
    cfg->gdn_conv_kernel_size = 0;
    /* MoE */
    cfg->num_local_experts = 8;
    cfg->num_experts_per_tok = 2;
    cfg->is_moe = 1;
    /* No think tokens for Mixtral */
    cfg->think_open_id  = -1;
    cfg->think_close_id = -1;
    cfg->packing_base5  = 0;  /* auto-detected from tensor shape at load time */
}
