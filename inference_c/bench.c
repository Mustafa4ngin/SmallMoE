/*
 * bench.c -- UmAI benchmark: speed + resource usage
 *
 * Build: make bench
 * Run:   ./bench --model PATH --tokenizer PATH [--tokens N] [--threads N]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>
#include "src/model.h"
#include "src/kv_cache.h"
#include "src/tokenizer.h"
#include "src/ops.h"

#ifndef NUM_THREADS
#define NUM_THREADS 6  /* phones: 6-8 threads */
#endif

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *tokenizer_path = NULL;
    int num_tokens = 50;
    int num_threads = NUM_THREADS;
    int use_tq_cache = 0;
    int tq_bits = 4;
    int tq_recent = 64;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i+1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--tokenizer") == 0 && i+1 < argc) tokenizer_path = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i+1 < argc) num_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i+1 < argc) num_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tq-cache") == 0) use_tq_cache = 1;
        else if (strcmp(argv[i], "--tq-bits") == 0 && i+1 < argc) tq_bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tq-recent") == 0 && i+1 < argc) tq_recent = atoi(argv[++i]);
        else if (strcmp(argv[i], "--preset") == 0 && i+1 < argc) i++; /* handled below */
    }
    if (!model_path || !tokenizer_path) {
        fprintf(stderr, "Usage: %s --model PATH --tokenizer PATH [--tokens N] [--threads N] [--tq-cache]\n", argv[0]);
        return 1;
    }
    if (use_tq_cache && (tq_bits < 1 || tq_bits > 4)) {
        fprintf(stderr, "Error: --tq-bits must be 1-4 (got %d)\n", tq_bits);
        return 1;
    }
    if (use_tq_cache && tq_recent < 1) {
        fprintf(stderr, "Error: --tq-recent must be >= 1 (got %d)\n", tq_recent);
        return 1;
    }

    printf("========================================\n");
    printf("  UmAI Benchmark\n");
    printf("========================================\n\n");

    /* CPU info */
    printf("[CPU]\n");
    FILE *fp = fopen("/proc/cpuinfo", "r");
    if (fp) {
        char line[256];
        int found_model = 0;
        int cores = 0;
        while (fgets(line, sizeof(line), fp)) {
            if (!found_model &&
                (strncmp(line, "model name", 10) == 0 ||
                 strncmp(line, "Hardware", 8) == 0)) {
                char *p = strchr(line, ':');
                if (p) printf("  Model:   %s", p + 2);
                found_model = 1;
            }
            if (strncmp(line, "processor", 9) == 0) cores++;
        }
        fclose(fp);
        if (cores > 0) printf("  Cores:    %d\n", cores);
    }
    printf("  Threads:  %d (used)\n", num_threads);
    /* Check SIMD */
    #if defined(__AVX2__)
    printf("  SIMD:     AVX2 (256-bit)\n");
    #elif defined(__SSE2__)
    printf("  SIMD:     SSE2 (128-bit)\n");
    #elif defined(__aarch64__) || defined(__ARM_NEON)
    #if defined(__ARM_FEATURE_DOTPROD)
    printf("  SIMD:     NEON+SDOT (128-bit, dotprod)\n");
    #else
    printf("  SIMD:     NEON (128-bit)\n");
    #endif
    #else
    printf("  SIMD:     None (scalar)\n");
    #endif

    /* Memory info */
    printf("\n[Memory]\n");
    fp = fopen("/proc/meminfo", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "MemTotal:", 9) == 0 || strncmp(line, "MemAvailable:", 13) == 0) {
                printf("  %s", line);
            }
        }
        fclose(fp);
    }

    /* Load tokenizer */
    printf("\n[Loading]\n");
    struct timespec t0, t1;

    Tokenizer tok;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (tokenizer_load(&tok, tokenizer_path) != 0) {
        fprintf(stderr, "Error: failed to load tokenizer from '%s'\n", tokenizer_path);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double tok_time = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("  Tokenizer: %.2fs (vocab=%d, merges=%d)\n", tok_time, tok.vocab_size, tok.num_merges);

    /* Load model */
    Config cfg;
    /* Check for --preset flag */
    const char *preset = "2b";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--preset") == 0 && i+1 < argc) { preset = argv[i+1]; break; }
    }
    if (strcmp(preset, "9b") == 0) config_9b(&cfg);
    else if (strcmp(preset, "27b") == 0) config_27b(&cfg);
    else if (strcmp(preset, "mixtral") == 0) config_mixtral(&cfg);
    else if (strcmp(preset, "bonsai") == 0) config_bonsai8b(&cfg);
    else config_default(&cfg);
    ops_thread_pool_init(num_threads);

    Model model;
    model_init(&model, &cfg);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (model_load(&model, model_path) != 0) {
        fprintf(stderr, "Error: failed to load model from '%s'\n", model_path);
        model_free(&model);
        tokenizer_free(&tok);
        ops_thread_pool_shutdown();
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double model_time = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("  Model:     %.2fs (%d layers, %d hidden, %d vocab)\n",
           model_time, cfg.num_layers, cfg.hidden_size, cfg.vocab_size);

    /* Model size */
    printf("\n[Model Size]\n");
    long model_file_size = 0;
    fp = fopen(model_path, "rb");
    if (fp) { fseek(fp, 0, SEEK_END); model_file_size = ftell(fp); fclose(fp); }
    printf("  Weight file:  %.1f MB\n", model_file_size / 1e6);
    /* Estimate parameter count from config */
    long long est_params = 0;
    {
        int q_dim  = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        int num_experts = cfg.is_moe ? 8 : 1;
        est_params += (long long)cfg.vocab_size * cfg.hidden_size * 2; /* embed + lm_head */
        est_params += (long long)cfg.num_layers * (
            (long long)cfg.hidden_size * (q_dim + 2 * kv_dim + q_dim) +
            (long long)cfg.hidden_size * cfg.intermediate_size * 3 * num_experts +
            (long long)cfg.hidden_size * 4
        );
    }
    printf("  Parameters:   ~%.1fB (ternary 1.58-bit)\n", est_params / 1e9);
    printf("  Effective:    %.1f MB (packed ternary)\n", model_file_size / 1e6);

    /* Encode benchmark prompt using tokenizer */
    const char *prompt_text = "What is the capital of France?";
    int prompt[256];
    int prompt_len = tokenizer_encode(&tok, prompt_text, prompt, 256);
    if (prompt_len <= 0) {
        /* Fallback: use small valid token IDs */
        for (int i = 0; i < 15; i++) prompt[i] = i + 1;
        prompt_len = 15;
    }

    /* KV cache */
    KVCache cache;
    KVCache *cache_ptr = NULL;
    TQKVCache tq_cache;
    TQKVCache *tq_cache_ptr = NULL;

    int max_ctx = prompt_len + num_tokens + 16;  /* tight fit, saves ~560 MB */

    if (use_tq_cache) {
        tq_cache_init(&tq_cache, cfg.num_layers, max_ctx,
                      cfg.num_key_value_heads, cfg.head_dim, tq_bits, tq_recent);
        tq_cache_ptr = &tq_cache;
        size_t kv_mem = tq_cache_mem_size(cfg.num_layers, max_ctx,
                                           cfg.num_key_value_heads, cfg.head_dim,
                                           tq_bits, tq_recent);
        printf("  KV cache:     TQ %d-bit, recent=%d, %zu MB (%d ctx)\n",
               tq_bits, tq_recent, kv_mem / (1024*1024), max_ctx);
    } else {
        kv_cache_init(&cache, cfg.num_layers, max_ctx, cfg.num_key_value_heads, cfg.head_dim);
        cache_ptr = &cache;
        size_t kv_mem = kv_cache_mem_size(cfg.num_layers, max_ctx, cfg.num_key_value_heads, cfg.head_dim);
        printf("  KV cache:     f32, %zu MB (%d context)\n", kv_mem / (1024*1024), max_ctx);
    }

    /* RSS before generation */
    struct rusage ru_before;
    getrusage(RUSAGE_SELF, &ru_before);

    /* Benchmark: warm prefill + decode (separate timing) */
    float *logits = (float *)malloc(cfg.vocab_size * sizeof(float));
    int *output = (int *)malloc(num_tokens * sizeof(int));
    int V = cfg.vocab_size;

    /* Warm prefill */
    printf("\n[Benchmark: Prefill]\n");
    clock_gettime(CLOCK_MONOTONIC, &t0);
    model_forward(&model, prompt, prompt_len, logits, cache_ptr, tq_cache_ptr);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double prefill_time = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("  Prompt:       %d tokens\n", prompt_len);
    printf("  Prefill time: %.3fs (%.1f tok/s)\n", prefill_time, prompt_len / prefill_time);

    /* Decode: time each forward pass individually */
    printf("\n[Benchmark: Decode]\n");
    int next_token = 0;
    { float mx = logits[0]; for (int j = 1; j < V; j++) if (logits[j] > mx) { mx = logits[j]; next_token = j; } }
    output[0] = next_token;
    int gen_len = 1;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int t = 1; t < num_tokens; t++) {
        model_forward(&model, &next_token, 1, logits, cache_ptr, tq_cache_ptr);
        next_token = 0;
        { float mx = logits[0]; for (int j = 1; j < V; j++) if (logits[j] > mx) { mx = logits[j]; next_token = j; } }
        output[t] = next_token;
        gen_len++;
        if (next_token == cfg.eos_token_id || next_token == cfg.eos_token_id2) break;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double decode_time = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double decode_tps = gen_len > 0 && decode_time > 0 ? gen_len / decode_time : 0;
    double gen_total = prefill_time + decode_time;

    printf("  Generated:    %d tokens\n", gen_len);
    printf("  Total time:   %.2fs\n", gen_total);
    printf("  Prefill:      %.3fs\n", prefill_time);
    printf("  Decode:       %.2fs\n", decode_time);
    printf("  Decode speed: %.2f tok/s\n", decode_tps);
    printf("  Overall:      %.2f tok/s\n", gen_len / gen_total);

    /* Decode output */
    char decoded[4096];
    tokenizer_decode(&tok, output, gen_len, decoded, sizeof(decoded));
    printf("  Output:       \"%s\"\n", decoded);

    /* RSS after */
    struct rusage ru_after;
    getrusage(RUSAGE_SELF, &ru_after);
    printf("\n[Memory Usage]\n");
    printf("  Peak RSS:     %ld MB\n", ru_after.ru_maxrss / 1024);

    /* Summary */
    printf("\n========================================\n");
    printf("  SUMMARY\n");
    printf("========================================\n");
    printf("  Model:        UmAI %dL-%d (ternary)%s\n", cfg.num_layers, cfg.hidden_size,
           cfg.is_moe ? " [MoE]" : "");
    printf("  Size:         %.1f MB\n", model_file_size / 1e6);
    printf("  Peak RAM:     %ld MB\n", ru_after.ru_maxrss / 1024);
    printf("  Threads:      %d\n", num_threads);
    #if defined(__AVX2__)
    printf("  SIMD:         AVX2\n");
    #elif defined(__SSE2__)
    printf("  SIMD:         SSE2\n");
    #elif defined(__aarch64__) || defined(__ARM_NEON)
    printf("  SIMD:         NEON\n");
    #else
    printf("  SIMD:         Scalar\n");
    #endif
    printf("  Decode speed: %.2f tok/s\n", decode_tps);
    printf("  Prefill:      %.3fs (%d tokens)\n", prefill_time, prompt_len);
    printf("========================================\n");

    free(logits);
    free(output);
    if (use_tq_cache) tq_cache_free(&tq_cache);
    else kv_cache_free(&cache);
    model_free(&model);
    tokenizer_free(&tok);
    ops_thread_pool_shutdown();
    return 0;
}
