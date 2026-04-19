/*
 * model.c — Qwen3-8B-BitNet C inference engine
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
        fprintf(stderr, "[WARN] Missing tensor: %s\n", weight_name);
        return -1;
    }
    if (safetensors_get_tensor(st, scale_name, &sc) != 0) {
        fprintf(stderr, "[WARN] Missing scale: %s → default scale=1.0\n", scale_name);
        pl->scale = 1.0f;  /* default */
    } else {
        float *scale_ptr = (float *)safetensors_data_ptr(st, &sc);
        pl->scale = *scale_ptr;
    }

    /* === SHAPE CHECK + DEBUG === */
    int real_out = (int)wt.shape[0];
    int real_in  = (int)wt.shape[1];
    fprintf(stderr, "[DEBUG] Loaded %s → shape=[%d, %d] (expected [%d, %d])\n",
            weight_name, real_out, real_in, expected_out, expected_in);
    fflush(stderr);

    if (real_out != expected_out || real_in != expected_in) {
        fprintf(stderr, "[ERROR] SHAPE MISMATCH in %s: expected [%d,%d] got [%d,%d]\n",
                weight_name, expected_out, expected_in, real_out, real_in);
    }

    /* Zero-copy mmap */
    if (pl->weight && !pl->is_mmap) free(pl->weight);
    pl->weight = (uint8_t *)safetensors_data_ptr(st, &wt);
    pl->is_mmap = 1;

    /* Only read scale if it was successfully loaded */
    if (safetensors_get_tensor(st, scale_name, &sc) == 0) {
        float *scale_ptr = (float *)safetensors_data_ptr(st, &sc);
        pl->scale = *scale_ptr;
    }

    pl->out_features = real_out;   /* use real shape */
    pl->in_features  = real_in;

    return 0;
}

static int load_rmsnorm(Safetensors *st, RMSNorm *rn,
                        const char *name, int hidden) {
    StTensor t;
    if (safetensors_get_tensor(st, name, &t) != 0) return 0; /* tolerate missing */

    /* Allocate only if not already malloc'd by model_init */
    if (!rn->weight) {
        rn->weight = (float *)malloc((size_t)hidden * sizeof(float));
        if (!rn->weight) return -1;
    }

    rn->eps = 1e-6f;  /* default */

    void *src = safetensors_data_ptr(st, &t);
    if (t.dtype == ST_DTYPE_BF16) {
        copy_bf16_to_float(src, rn->weight, hidden);
    } else if (t.dtype == ST_DTYPE_F16) {
        copy_f16_to_float(src, rn->weight, hidden);
    } else {
        memcpy(rn->weight, src, (size_t)hidden * sizeof(float));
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
        int h = cfg->hidden_size;
        int i = cfg->intermediate_size;
        int hd = cfg->head_dim;

        /* Attention RMSNorms */
        layer->attn.input_layernorm.weight = (float *)malloc(h * sizeof(float));
        layer->attn.q_proj_norm.weight     = (float *)malloc(h * sizeof(float));
        layer->attn.k_proj_norm.weight     = (float *)malloc(h * sizeof(float));
        layer->attn.v_proj_norm.weight     = (float *)malloc(h * sizeof(float));
        layer->attn.o_proj_norm.weight     = (float *)malloc(h * sizeof(float));
        layer->attn.q_norm.weight          = (float *)malloc(hd * sizeof(float));
        layer->attn.k_norm.weight          = (float *)malloc(hd * sizeof(float));

        /* PackedLinear weights: NOT pre-allocated.
         * load_packed_linear() sets them to zero-copy mmap pointers.
         * Saves ~1.8 GB peak memory during loading. */

        /* FFN RMSNorms */
        int ii = cfg->intermediate_size;   // quantized size (1536)
        layer->ffn.post_attention_layernorm.weight = (float *)malloc(h * sizeof(float));
        layer->ffn.gate_proj_norm.weight           = (float *)malloc(h * sizeof(float));
        layer->ffn.up_proj_norm.weight             = (float *)malloc(h * sizeof(float));
        layer->ffn.down_proj_norm.weight           = (float *)malloc(ii * sizeof(float));

        /* FFN PackedLinear weights: set by load_packed_linear (mmap) */

        /* GatedDeltaNetLayer allocation (Qwen3.5-2B hybrid) */
        /* For 24-layer models: linear_attention on all except every 4th layer */
        if (cfg->num_layers == 24) {
            layer->layer_type = ((l % 4) != 3) ? 1 : 0; /* 1 = linear_attention */
            if (layer->layer_type == 1) {
                /* Qwen3.5-2B linear attention uses different head config */
                layer->gdn.num_heads = 16;           // linear_num_key_heads
                layer->gdn.head_dim  = 128;          // linear_key_head_dim
                layer->gdn.conv_kernel_size = 4;

                layer->gdn.A_log = (float *)malloc(16 * sizeof(float));
                layer->gdn.dt_bias = (float *)malloc(16 * sizeof(float));
                layer->gdn.conv1d_weight = (float *)malloc(2048 * 4 * sizeof(float));
                layer->gdn.state_size = 16 * 128 * 128;   // num_heads * head_dim * head_dim
                layer->gdn.state = (float *)malloc(layer->gdn.state_size * sizeof(float));
                if (layer->gdn.state) {
                    memset(layer->gdn.state, 0, layer->gdn.state_size * sizeof(float));
                }
            }
        }
    }

    /* Verify per-layer allocations */
    for (int l2 = 0; l2 < cfg->num_layers; l2++) {
        Layer *chk = &m->layers[l2];
        if (!chk->attn.input_layernorm.weight || !chk->attn.q_proj_norm.weight ||
            !chk->attn.k_proj_norm.weight || !chk->attn.v_proj_norm.weight ||
            !chk->attn.o_proj_norm.weight || !chk->attn.q_norm.weight ||
            !chk->attn.k_norm.weight || !chk->ffn.post_attention_layernorm.weight ||
            !chk->ffn.gate_proj_norm.weight || !chk->ffn.up_proj_norm.weight ||
            !chk->ffn.down_proj_norm.weight) {
            fprintf(stderr, "Error: model_init layer %d alloc failed\n", l2);
            return -1;
        }
        /* Verify GatedDeltaNetLayer allocations for linear_attention layers */
        if (chk->layer_type == 1) {
            if (!chk->gdn.A_log || !chk->gdn.dt_bias || !chk->gdn.conv1d_weight ||
                !chk->gdn.state) {
                fprintf(stderr, "Error: model_init layer %d GatedDeltaNet alloc failed\n", l2);
                return -1;
            }
        }
    }

    /* Final norm */
    m->output_norm.weight = (float *)malloc(cfg->hidden_size * sizeof(float));

    /* LM head (RMSNorm only; packed weight set by load_packed_linear) */
    m->lm_head_rms_norm.weight = (float *)malloc(cfg->hidden_size * sizeof(float));

    if (!m->output_norm.weight || !m->lm_head_rms_norm.weight) {
        fprintf(stderr, "Error: model_init final norm alloc failed\n");
        return -1;
    }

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
    int heads = cfg->num_attention_heads;
    int kv_heads = cfg->num_key_value_heads;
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
        load_packed_linear(st, &layer->attn.q_proj, name, scale_name, heads * hd, h);

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.k_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.k_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.k_proj, name, scale_name, kv_heads * hd, h);

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.v_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.v_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.v_proj, name, scale_name, kv_heads * hd, h);

        snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.rms_norm.weight", l);
        load_rmsnorm(st, &layer->attn.o_proj_norm, name, h);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.weight", l);
        snprintf(scale_name, sizeof(scale_name), "model.layers.%d.self_attn.o_proj.weight_scale", l);
        load_packed_linear(st, &layer->attn.o_proj, name, scale_name, h, heads * hd);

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

        /* Gated DeltaNet (linear_attention) - COMPLETELY DISABLED */
        if (layer->layer_type == 1) {
            layer->layer_type = 0;
        }

        /* (GDN loading completely removed) */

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

    /* safetensors stays open: packed weights are zero-copy mmap pointers.
     * Closed by model_free(). */
    return 0;
}

/* Config defaults */
void config_default(Config *cfg) {
    /* Qwen3.5-2B BitNet/quantized defaults (from user's converted model) */
    cfg->num_layers = 24;
    cfg->hidden_size = 2048;
    cfg->num_attention_heads = 4;        // q_proj=1024 → 4 heads
    cfg->num_key_value_heads = 1;        // k/v_proj=128
    cfg->head_dim = 256;
    cfg->intermediate_size = 1536;       // QUANTIZED SIZE (critical)
    cfg->vocab_size = 62080;             // QUANTIZED LM head size (critical)
    cfg->rope_theta = 10000000.0f;
    cfg->rms_norm_eps = 1e-6f;
    cfg->max_position_embeddings = 262144;
    cfg->eos_token_id = 248044;
}
