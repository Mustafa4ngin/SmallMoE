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
        if (mant == 0) return sign ? -INFINITY : INFINITY;
        return NAN;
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
                               int out_features, int in_features) {
    StTensor wt, sc;
    if (safetensors_get_tensor(st, weight_name, &wt) != 0) return -1;
    if (safetensors_get_tensor(st, scale_name, &sc) != 0) return -1;

    /* Zero-copy: point directly into mmap'd safetensors data */
    /* Free any pre-allocated buffer from model_init */
    if (pl->weight && !pl->is_mmap) {
        free(pl->weight);
    }
    pl->weight = (uint8_t *)safetensors_data_ptr(st, &wt);
    pl->is_mmap = 1;

    /* Scale: single float */
    float *scale_ptr = (float *)safetensors_data_ptr(st, &sc);
    pl->scale = *scale_ptr;

    pl->out_features = out_features;
    pl->in_features = in_features;
    return 0;
}

static int load_rmsnorm(Safetensors *st, RMSNorm *rn,
                        const char *name, int hidden) {
    StTensor t;
    if (safetensors_get_tensor(st, name, &t) != 0) return -1;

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

static int load_embedding(Safetensors *st, float **embed,
                          const char *name, int vocab, int hidden) {
    StTensor t;
    if (safetensors_get_tensor(st, name, &t) != 0) return -1;

    /* Allocate only if not already malloc'd by model_init */
    if (!*embed) {
        *embed = (float *)malloc((size_t)vocab * hidden * sizeof(float));
        if (!*embed) return -1;
    }

    void *src = safetensors_data_ptr(st, &t);
    if (t.dtype == ST_DTYPE_BF16) {
        copy_bf16_to_float(src, *embed, vocab * hidden);
    } else if (t.dtype == ST_DTYPE_F16) {
        copy_f16_to_float(src, *embed, vocab * hidden);
    } else {
        memcpy(*embed, src, (size_t)vocab * hidden * sizeof(float));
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
        int heads = cfg->num_attention_heads;
        int hd = cfg->head_dim;

        /* Attention RMSNorms */
        layer->attn.input_layernorm.weight = (float *)malloc(h * sizeof(float));
        layer->attn.q_proj_norm.weight     = (float *)malloc(h * sizeof(float));
        layer->attn.k_proj_norm.weight     = (float *)malloc(h * sizeof(float));
        layer->attn.v_proj_norm.weight     = (float *)malloc(h * sizeof(float));
        layer->attn.o_proj_norm.weight     = (float *)malloc(h * sizeof(float));
        layer->attn.q_norm.weight          = (float *)malloc(hd * sizeof(float));
        layer->attn.k_norm.weight          = (float *)malloc(hd * sizeof(float));

        /* Attention PackedLinears */
        layer->attn.q_proj.weight = (uint8_t *)malloc((size_t)(heads * hd / 4) * h);
        layer->attn.k_proj.weight = (uint8_t *)malloc((size_t)(cfg->num_key_value_heads * hd / 4) * h);
        layer->attn.v_proj.weight = (uint8_t *)malloc((size_t)(cfg->num_key_value_heads * hd / 4) * h);
        layer->attn.o_proj.weight = (uint8_t *)malloc((size_t)(h / 4) * (heads * hd));

        /* FFN RMSNorms */
        layer->ffn.post_attention_layernorm.weight = (float *)malloc(h * sizeof(float));
        layer->ffn.gate_proj_norm.weight           = (float *)malloc(h * sizeof(float));
        layer->ffn.up_proj_norm.weight             = (float *)malloc(h * sizeof(float));
        layer->ffn.down_proj_norm.weight           = (float *)malloc(i * sizeof(float));

        /* FFN PackedLinears */
        layer->ffn.gate_proj.weight = (uint8_t *)malloc((size_t)(i / 4) * h);
        layer->ffn.up_proj.weight   = (uint8_t *)malloc((size_t)(i / 4) * h);
        layer->ffn.down_proj.weight = (uint8_t *)malloc((size_t)(h / 4) * i);

        /* Check allocations */
        if (!layer->attn.q_proj.weight || !layer->ffn.gate_proj.weight) {
            model_free(m);
            return -1;
        }
    }

    /* Final norm */
    m->output_norm.weight = (float *)malloc(cfg->hidden_size * sizeof(float));

    /* LM head */
    m->lm_head_rms_norm.weight = (float *)malloc(cfg->hidden_size * sizeof(float));
    m->lm_head.weight = (uint8_t *)malloc((size_t)(cfg->vocab_size / 4) * cfg->hidden_size);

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
        }
        free(m->layers);
    }

    free(m->embed_tokens);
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

    /* Embedding */
    load_embedding(st, &m->embed_tokens, "model.embed_tokens.weight", V, h);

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

        /* LM head scale placeholder */
        /* In real load, we'd read actual scale tensors */
    }

    /* Final norm */
    load_rmsnorm(st, &m->output_norm, "model.norm.weight", h);

    /* LM head */
    load_rmsnorm(st, &m->lm_head_rms_norm, "lm_head.rms_norm.weight", h);
    load_packed_linear(st, &m->lm_head, "lm_head.weight", "lm_head.weight_scale", V, h);

    /* safetensors stays open: packed weights are zero-copy mmap pointers.
     * Closed by model_free(). */
    return 0;
}

/* Config defaults */
void config_default(Config *cfg) {
    cfg->num_layers = 36;
    cfg->hidden_size = 4096;
    cfg->num_attention_heads = 32;
    cfg->num_key_value_heads = 8;
    cfg->head_dim = 128;
    cfg->intermediate_size = 12288;
    cfg->vocab_size = 151936;
    cfg->rope_theta = 1000000.0f;
    cfg->rms_norm_eps = 1e-6f;
    cfg->max_position_embeddings = 40960;
    cfg->eos_token_id = 151645;
}
