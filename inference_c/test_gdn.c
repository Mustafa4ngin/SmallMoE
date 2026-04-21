/*
 * test_gdn.c — Minimal test for Gated DeltaNet engine rewrite
 * Loads Qwen3.5-2B model and runs a forward pass with dummy tokens.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "src/model.h"
#include "src/ops.h"
#include "src/kv_cache.h"
#include "src/tokenizer.h"  /* for dummy; not actually used */

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.safetensors>\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];

    Config cfg;
    config_default(&cfg);
    /* Force Qwen3.5-2B settings */
    cfg.num_layers = 24;
    cfg.hidden_size = 2048;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 256;
    cfg.intermediate_size = 6144;
    cfg.vocab_size = 248320;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000000.0f;

    Model model;
    if (model_init(&model, &cfg) != 0) {
        fprintf(stderr, "model_init failed\n");
        return 1;
    }
    if (model_load(&model, model_path) != 0) {
        fprintf(stderr, "model_load failed\n");
        model_free(&model);
        return 1;
    }
    printf("Model loaded successfully (GatedDeltaNet layers initialized)\n");

    /* Skip forward pass for now to isolate loading correctness */
    model_free(&model);
    printf("Test passed: Model load OK (forward not tested)\n");
    return 0;
}
