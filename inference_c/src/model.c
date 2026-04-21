/*
 * model.c -- Qwen3.5-2B GwenBitNet C inference engine
 *
 * Model loading from safetensors → Model struct.
 * Maps tensor names to struct fields.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "model.h"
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
    if (safetensors_get_tensor(st, scale_name, &sc) != 0) {
        pl->scale = 1.0f;  /* default */
    } else {
        float *scale_ptr = (float *)safetensors_data_ptr(st, &sc);
        pl->scale = *scale_ptr;
    }

    int real_out = (int)wt.shape[0];
    int real_in  = (int)wt.shape[1];
    /* Zero-copy mmap */
    if (pl->weight && !pl->is_mmap) free(pl->weight);
    pl->weight = (uint8_t *)safetensors_data_ptr(st, &wt);
    pl->is_mmap = 1;

    pl->out_features = real_out;   /* use real shape */
    pl->in_features  = real_in;

    /* Detect dtype from safetensors tensor dtype */
    /* StDtype: 0=f32, 1=f16, 2=bf16, 7=u8 (packed ternary) */
    if (wt.dtype == 2) {        /* bf16 */
        pl->dtype = 1;
    } else if (wt.dtype == 0) { /* f32 */
        pl->dtype = 2;
    } else if (wt.dtype == 7) { /* u8 (packed ternary) */
        pl->dtype = 0;
    } else {
        pl->dtype = 0;  /* default: assume packed ternary */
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

        /* GatedDeltaNetLayer allocation (Qwen3.5 hybrid -- config-driven) */
        if (cfg->full_attention_interval > 0) {
            layer->layer_type = ((l % cfg->full_attention_interval) != (cfg->full_attention_interval - 1)) ? 1 : 0;
        } else {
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

static void free_packed_linear(PackedLinear *pl) {
    if (pl->weight && !pl->is_mmap) free(pl->weight);
    pl->weight = NULL;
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
        }
        free(m->layers);
    }

    /* embed_tokens: NULL (lazy bf16) or points into mmap (f32) — don't free */
    free(m->output_norm.weight);
    free(m->lm_head_rms_norm.weight);
    free_packed_linear(&m->lm_head);

    /* Close safetensors mmap */
    if (m->_st_handle) {
        safetensors_close((Safetensors *)m->_st_handle);
        free(m->_st_handle);
    }

    memset(m, 0, sizeof(*m));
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
        load_packed_linear(st, &layer->attn.q_proj, name, scale_name, 0, 0);  /* real shape */

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.k_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.k_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.k_proj, name, scale_name, 0, 0);

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.v_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.v_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.v_proj, name, scale_name, 0, 0);

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.o_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.o_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.o_proj, name, scale_name, 0, 0);

        /* Q/K norms */
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_norm.weight", l);
        load_rmsnorm(st, &layer->attn.q_norm, name, hd);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_norm.weight", l);
        load_rmsnorm(st, &layer->attn.k_norm, name, hd);

        /* Post-attention layernorm */
        snprintf(name, sizeof(name), "model.layers.%d.post_attention_layernorm.weight", l);
        load_rmsnorm(st, &layer->ffn.post_attention_layernorm, name, h);

        /* FFN per-proj RMSNorms */
        snprintf(name, sizeof(name), "model.layers.%d.mlp.gate_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->ffn.gate_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.gate_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.mlp.gate_proj.weight_scale", l);
        load_packed_linear(st, &layer->ffn.gate_proj, name, scale_name, 0, 0);

        snprintf(name, sizeof(name), "model.layers.%d.mlp.up_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->ffn.up_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.up_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.mlp.up_proj.weight_scale", l);
        load_packed_linear(st, &layer->ffn.up_proj, name, scale_name, 0, 0);

        snprintf(name, sizeof(name), "model.layers.%d.mlp.down_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->ffn.down_proj_norm, name, i);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.down_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.mlp.down_proj.weight_scale", l);
        load_packed_linear(st, &layer->ffn.down_proj, name, scale_name, 0, 0);

        /* Gated DeltaNet (linear_attention) loading for Qwen3.5-2B hybrid */
        if (layer->layer_type == 1) {
            /* Load GDN tensors: linear_attn.* (NOT self_attn.*) */
            char gdn_name[ST_MAX_NAME];
            
            /* GDN pre-norm */
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.norm.weight", l);
            load_rmsnorm(st, &layer->gdn.norm, gdn_name, h);
            
            /* GDN input projections (QKV combined + A/B/Z gates) */
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.in_proj_qkv.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.in_proj_qkv.weight_scale", l);
            load_packed_linear(st, &layer->gdn.in_proj_qkv, gdn_name, scale_name, 0, 0);
            
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.in_proj_a.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.in_proj_a.weight_scale", l);
            load_packed_linear(st, &layer->gdn.in_proj_a, gdn_name, scale_name, 0, 0);
            
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.in_proj_b.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.in_proj_b.weight_scale", l);
            load_packed_linear(st, &layer->gdn.in_proj_b, gdn_name, scale_name, 0, 0);
            
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.in_proj_z.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.in_proj_z.weight_scale", l);
            load_packed_linear(st, &layer->gdn.in_proj_z, gdn_name, scale_name, 0, 0);
            
            /* GDN output projection */
            snprintf(gdn_name, sizeof(gdn_name), "model.layers.%d.linear_attn.out_proj.weight", l);
            snprintf(scale_name, sizeof(scale_name), "model.layers.%d.linear_attn.out_proj.weight_scale", l);
            load_packed_linear(st, &layer->gdn.out_proj, gdn_name, scale_name, 0, 0);
            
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
    if (load_packed_linear(st, &m->lm_head, "lm_head.weight", "lm_head.weight_scale", 0, 0) != 0) {
        fprintf(stderr, "Error: failed to load lm_head weights\n");
        return -1;
    }

    /* safetensors stays open: packed weights are zero-copy mmap pointers.
     * Closed by model_free(). */
    return 0;
}

/* Shared Qwen3.5 defaults (same across all sizes) */
static void config_common(Config *cfg) {
    cfg->head_dim = 256;
    cfg->vocab_size = 248320;
    cfg->rope_theta = 10000000.0f;
    cfg->rms_norm_eps = 1e-6f;
    cfg->max_position_embeddings = 262144;
    cfg->eos_token_id = 248046;
    cfg->partial_rotary_factor = 0.25f;
    cfg->attn_output_gate = 1;
    cfg->full_attention_interval = 4;
    cfg->gdn_key_head_dim = 128;
    cfg->gdn_conv_kernel_size = 4;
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
