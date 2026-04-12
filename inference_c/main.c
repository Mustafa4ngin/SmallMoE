/*
 * main.c — Qwen3-8B-BitNet C inference engine
 *
 * CLI entry point.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "src/model.h"
#include "src/kv_cache.h"
#include "src/safetensors.h"
#include "src/tokenizer.h"

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --model PATH --prompt TEXT [options]\n"
        "  --model PATH     Path to Qwen3-8B-BitNet safetensors\n"
        "  --prompt TEXT    Input prompt\n"
        "  --max-tokens N   Max new tokens (default 64)\n"
        "  --help           Show this help\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = NULL;
    int max_new_tokens = 64;

    /* Parse args */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_new_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    if (!model_path || !prompt) {
        usage(argv[0]);
        return 1;
    }

    printf("Loading model from %s...\n", model_path);

    /* Config */
    Config cfg;
    config_default(&cfg);

    /* Model */
    Model model;
    if (model_init(&model, &cfg) != 0) {
        fprintf(stderr, "model_init failed\n");
        return 1;
    }

    /* Load weights from safetensors */
    if (model_load(&model, model_path) != 0) {
        fprintf(stderr, "model_load failed (safetensors?)\n");
        model_free(&model);
        return 1;
    }

    printf("Model loaded: %d layers, %d hidden, %d vocab\n",
           cfg.num_layers, cfg.hidden_size, cfg.vocab_size);

    /* KV cache */
    KVCache cache;
    if (kv_cache_init(&cache, cfg.num_layers, 4096,
                      cfg.num_key_value_heads, cfg.head_dim) != 0) {
        fprintf(stderr, "kv_cache_init failed\n");
        model_free(&model);
        return 1;
    }

    /* Tokenize prompt (hardcoded test IDs for now; tokenizer_load needs convert_tokenizer.py) */
    /* Qwen3: "Hello world!" ≈ [9707, 1879, 0] */
    int prompt_ids[8] = {9707, 1879, 0, 151645, 0, 0, 0, 0};
    int prompt_len = 4;

    printf("Prompt (hardcoded tokens): ");
    for (int i = 0; i < prompt_len; i++) printf("%d ", prompt_ids[i]);
    printf("\n");

    /* Generate */
    int *output = (int *)malloc(max_new_tokens * sizeof(int));
    int gen_len = model_generate(&model, prompt_ids, prompt_len,
                                  output, max_new_tokens, &cache);

    printf("Generated %d tokens:\n", gen_len);
    for (int i = 0; i < gen_len; i++) {
        printf("%d ", output[i]);
        if ((i + 1) % 16 == 0) printf("\n");
    }
    printf("\n");

    /* Cleanup */
    free(output);
    kv_cache_free(&cache);
    model_free(&model);

    printf("Done.\n");
    return 0;
}
