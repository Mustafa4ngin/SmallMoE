/*
 * main.c -- Qwen3-8B-BitNet C inference engine
 *
 * CLI entry point with real tokenizer.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "src/model.h"
#include "src/kv_cache.h"
#include "src/safetensors.h"
#include "src/tokenizer.h"
#include "src/ops.h"

#ifndef NUM_THREADS
#define NUM_THREADS 4
#endif

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --model PATH --tokenizer PATH --prompt TEXT [options]\n"
        "\n"
        "  --model PATH       Path to model.safetensors\n"
        "  --tokenizer PATH   Path to tokenizer.bin\n"
        "  --prompt TEXT      Input prompt\n"
        "  --max-tokens N     Max new tokens (default 64)\n"
        "  --max-context N    Max context length (default 2048)\n"
        "  --help             Show this help\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *tokenizer_path = NULL;
    const char *prompt = NULL;
    int max_new_tokens = 64;
    int max_context = 2048;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_new_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-context") == 0 && i + 1 < argc) {
            max_context = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    if (!model_path || !prompt) {
        usage(argv[0]);
        return 1;
    }

    /* Load tokenizer */
    Tokenizer tok;
    int has_tokenizer = 0;
    if (tokenizer_path) {
        printf("Loading tokenizer from %s...\n", tokenizer_path);
        if (tokenizer_load(&tok, tokenizer_path) == 0) {
            has_tokenizer = 1;
        } else {
            fprintf(stderr, "WARNING: tokenizer load failed, using raw token IDs\n");
        }
    }

    /* Config */
    Config cfg;
    config_default(&cfg);

    /* Thread pool */
    ops_thread_pool_init(NUM_THREADS);
    printf("Thread pool: %d threads\n", NUM_THREADS);

    /* Model */
    printf("Loading model from %s...\n", model_path);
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

    printf("Model loaded: %d layers, %d hidden, %d vocab\n",
           cfg.num_layers, cfg.hidden_size, cfg.vocab_size);

    /* KV cache */
    KVCache cache;
    if (kv_cache_init(&cache, cfg.num_layers, max_context,
                      cfg.num_key_value_heads, cfg.head_dim) != 0) {
        fprintf(stderr, "kv_cache_init failed\n");
        model_free(&model);
        return 1;
    }

    size_t kv_mem = kv_cache_mem_size(cfg.num_layers, max_context,
                                       cfg.num_key_value_heads, cfg.head_dim);
    printf("KV cache: %zu MB (max context: %d)\n", kv_mem / (1024*1024), max_context);

    /* Tokenize prompt */
    int prompt_ids[4096];
    int prompt_len = 0;

    if (has_tokenizer) {
        prompt_len = tokenizer_encode(&tok, prompt, prompt_ids, 4096);
        if (prompt_len <= 0) {
            fprintf(stderr, "Tokenization failed\n");
            return 1;
        }
        printf("\nPrompt: \"%s\"\n", prompt);
        printf("Tokens (%d): [", prompt_len);
        for (int i = 0; i < prompt_len; i++) {
            printf("%s%d", i ? ", " : "", prompt_ids[i]);
        }
        printf("]\n\n");
    } else {
        /* Fallback: parse comma-separated token IDs */
        const char *p = prompt;
        while (*p && prompt_len < 4096) {
            prompt_ids[prompt_len++] = atoi(p);
            while (*p && *p != ',') p++;
            if (*p == ',') p++;
        }
        printf("Raw token IDs (%d): ", prompt_len);
        for (int i = 0; i < prompt_len; i++) printf("%d ", prompt_ids[i]);
        printf("\n\n");
    }

    /* Generate */
    printf("Generating (max %d tokens)...\n", max_new_tokens);
    int *output = (int *)malloc(max_new_tokens * sizeof(int));

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    int gen_len = model_generate(&model, prompt_ids, prompt_len,
                                  output, max_new_tokens, &cache);

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    double elapsed = (t_end.tv_sec - t_start.tv_sec) +
                     (t_end.tv_nsec - t_start.tv_nsec) / 1e9;

    /* Decode and print output */
    if (has_tokenizer && gen_len > 0) {
        char decoded[65536];
        tokenizer_decode(&tok, output, gen_len, decoded, sizeof(decoded));
        printf("\n--- Output ---\n%s\n--- End ---\n", decoded);
    }

    printf("\nGenerated %d tokens in %.2f s (%.2f tok/s)\n",
           gen_len, elapsed, gen_len > 0 ? gen_len / elapsed : 0);

    /* Print token IDs */
    printf("Token IDs: [");
    for (int i = 0; i < gen_len; i++) {
        printf("%s%d", i ? ", " : "", output[i]);
    }
    printf("]\n");

    /* Cleanup */
    free(output);
    kv_cache_free(&cache);
    model_free(&model);
    if (has_tokenizer) tokenizer_free(&tok);
    ops_thread_pool_shutdown();

    return 0;
}
