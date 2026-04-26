/*
 * main.c -- UmAI C inference engine
 *
 * CLI with streaming output, chat mode, and sampling.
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
#define NUM_THREADS 6  /* 6-8 good for modern phones; override with -DNUM_THREADS=N */
#endif

/* ============================================================================
 * Streaming callback: decode and print each token as it's generated
 * ============================================================================ */

typedef struct {
    Tokenizer *tok;
    int        count;
    int        in_think;       /* 1 = inside <think>...</think>, suppress output */
    int        thinking_done;  /* 1 = saw </think>, start printing */
    int        enable_thinking; /* show think content to user */
    int        think_open_id;  /* token id for <think>, -1 = disabled */
    int        think_close_id; /* token id for </think>, -1 = disabled */
    struct timespec start_time;
} StreamState;

static int stream_callback(int token_id, void *user_data) {
    StreamState *st = (StreamState *)user_data;
    st->count++;

    /* Track <think>...</think> blocks (Qwen3.5 only) */
    if (st->think_open_id >= 0 && token_id == st->think_open_id) {
        st->in_think = 1;
        if (st->enable_thinking) {
            fprintf(stderr, "[thinking] ");
        }
        return 0;
    }
    if (st->think_close_id >= 0 && token_id == st->think_close_id) {
        st->in_think = 0;
        st->thinking_done = 1;
        if (st->enable_thinking) {
            fprintf(stderr, "\n");
        }
        return 0;
    }

    /* Suppress think content unless --think is enabled */
    if (st->in_think) {
        if (st->enable_thinking) {
            if (st->tok && !tokenizer_is_special(st->tok, token_id)) {
                char buf[256];
                int len = tokenizer_decode(st->tok, &token_id, 1, buf, sizeof(buf));
                if (len > 0) fwrite(buf, 1, len, stderr);
            }
        }
        return 0;
    }

    /* Normal output */
    if (st->tok && !tokenizer_is_special(st->tok, token_id)) {
        char buf[256];
        int len = tokenizer_decode(st->tok, &token_id, 1, buf, sizeof(buf));
        if (len > 0) {
            /* Filter control chars (\r, \b, etc.) that overwrite terminal output.
             * Keep \n and \t as they are useful formatting. */
            int j = 0;
            for (int i = 0; i < len; i++) {
                unsigned char c = (unsigned char)buf[i];
                if (c == '\r' || c == '\b' || (c < 0x20 && c != '\n' && c != '\t'))
                    continue;
                buf[j++] = buf[i];
            }
            if (j > 0) fwrite(buf, 1, j, stdout);
            if ((st->count % 8) == 0) fflush(stdout);
        }
    }
    return 0;
}

/* ============================================================================
 * Chat template: wrap user message based on model type
 * ============================================================================ */

static int build_chat_prompt(Tokenizer *tok, const char *user_msg,
                              int *ids, int max_ids, int enable_thinking,
                              int model_type) {
    char template_buf[65536];

    if (model_type == 1) {
        /* Mixtral: [INST] ... [/INST] format (base model, no system prompt) */
        snprintf(template_buf, sizeof(template_buf),
                 "[INST] %s [/INST]", user_msg);
    } else {
        /* Qwen3.5: ChatML format */
        if (enable_thinking) {
            snprintf(template_buf, sizeof(template_buf),
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                     user_msg);
        } else {
            snprintf(template_buf, sizeof(template_buf),
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
                     user_msg);
        }
    }
    return tokenizer_encode(tok, template_buf, ids, max_ids);
}

/* Helper for seed update */
static unsigned int xorshift_next(unsigned int x) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return x;
}

/* ============================================================================
 * Main
 * ============================================================================ */

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --model PATH --tokenizer PATH [options]\n"
        "\n"
        "Modes:\n"
        "  --prompt TEXT      Single prompt (completion mode)\n"
        "  --chat             Interactive chat mode\n"
        "\n"
        "Options:\n"
        "  --model PATH       Path to model.safetensors\n"
        "  --tokenizer PATH   Path to tokenizer.bin\n"
        "  --max-tokens N     Max new tokens (default 256)\n"
        "  --max-context N    Max context length (default 2048)\n"
        "  --temp FLOAT       Temperature (default 0.7, 0=greedy)\n"
        "  --top-p FLOAT      Top-p nucleus sampling (default 0.9)\n"
        "  --top-k INT        Top-k filter (default 40)\n"
        "  --seed INT         Random seed (default: time-based)\n"
        "  --think            Enable thinking mode (default: off)\n"
        "  --no-chat-template Raw completion (no ChatML wrapping)\n"
        "  --tq-cache         Use TurboQuant compressed KV cache\n"
        "  --tq-bits N        TQ quantization bits (default 4)\n"
        "  --tq-recent N      TQ full-precision recent tokens (default 64)\n"
        "  --preset NAME      Model preset: 2b (default), 9b, 27b, mixtral\n"
        "  --gpu              Enable OpenCL GPU acceleration (experimental)\n"
        "  --help             Show this help\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *tokenizer_path = NULL;
    const char *prompt = NULL;
    int chat_mode = 0;
    int use_chat_template = 1;
    int enable_thinking = 0;
    int max_new_tokens = 256;
    int max_context = 2048;
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    unsigned int seed = 0;
    int use_tq_cache = 0;
    int tq_bits = 4;
    int tq_recent = 64;
    int use_gpu = 0;
    int num_threads = NUM_THREADS;
    const char *preset = "2b";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--chat") == 0) {
            chat_mode = 1;
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_new_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-context") == 0 && i + 1 < argc) {
            max_context = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            temperature = atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            top_p = atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            top_k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (unsigned int)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--think") == 0) {
            enable_thinking = 1;
        } else if (strcmp(argv[i], "--no-chat-template") == 0) {
            use_chat_template = 0;

        } else if (strcmp(argv[i], "--tq-cache") == 0) {
            use_tq_cache = 1;
        } else if (strcmp(argv[i], "--tq-bits") == 0 && i + 1 < argc) {
            tq_bits = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--tq-recent") == 0 && i + 1 < argc) {
            tq_recent = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) {
            preset = argv[++i];
        } else if (strcmp(argv[i], "--gpu") == 0) {
            use_gpu = 1;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            num_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    if (!model_path || !tokenizer_path || (!prompt && !chat_mode)) {
        usage(argv[0]);
        return 1;
    }

    if (seed == 0) seed = (unsigned int)time(NULL);

    if (use_tq_cache && (tq_bits < 1 || tq_bits > 4)) {
        fprintf(stderr, "Error: --tq-bits must be 1-4 (got %d)\n", tq_bits);
        return 1;
    }
    if (use_tq_cache && tq_recent < 1) {
        fprintf(stderr, "Error: --tq-recent must be >= 1 (got %d)\n", tq_recent);
        return 1;
    }

    /* Load tokenizer */
    Tokenizer tok;
    fprintf(stderr, "Loading tokenizer...\n");
    if (tokenizer_load(&tok, tokenizer_path) != 0) {
        fprintf(stderr, "Failed to load tokenizer\n");
        return 1;
    }

    /* Config + thread pool + OpenCL GPU */
    Config cfg;
    if (strcmp(preset, "9b") == 0) {
        config_9b(&cfg);
    } else if (strcmp(preset, "27b") == 0) {
        config_27b(&cfg);
    } else if (strcmp(preset, "mixtral") == 0) {
        config_mixtral(&cfg);
    } else {
        config_default(&cfg);
    }
    ops_thread_pool_init(num_threads);
    if (use_gpu) ops_opencl_init();

    /* Model */
    fprintf(stderr, "Loading model...\n");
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
    fprintf(stderr, "Model: %d layers, %d hidden, %d vocab, %d threads%s\n",
            cfg.num_layers, cfg.hidden_size, cfg.vocab_size, num_threads,
            cfg.is_moe ? " [MoE]" : "");

    /* KV cache */
    KVCache cache;
    KVCache *cache_ptr = NULL;
    TQKVCache tq_cache;
    TQKVCache *tq_cache_ptr = NULL;

    if (use_tq_cache) {
        tq_cache_init(&tq_cache, cfg.num_layers, max_context,
                      cfg.num_key_value_heads, cfg.head_dim, tq_bits, tq_recent);
        tq_cache_ptr = &tq_cache;
        size_t mem = tq_cache_mem_size(cfg.num_layers, max_context,
                                        cfg.num_key_value_heads, cfg.head_dim,
                                        tq_bits, tq_recent);
        fprintf(stderr, "TQ KV cache: %d-bit, keep_recent=%d (%.1f MB)\n",
                tq_bits, tq_recent, mem / 1048576.0);
    } else {
        kv_cache_init(&cache, cfg.num_layers, max_context,
                      cfg.num_key_value_heads, cfg.head_dim);
        cache_ptr = &cache;
        size_t mem = kv_cache_mem_size(cfg.num_layers, max_context,
                                        cfg.num_key_value_heads, cfg.head_dim);
        fprintf(stderr, "KV cache: f32 (%.1f MB)\n", mem / 1048576.0);
    }

    /* Sampling params */
    SampleParams sparams;
    sparams.temperature = temperature;
    sparams.top_p = top_p;
    sparams.top_k = top_k;
    sparams.seed = seed;

    int *prompt_ids = (int *)malloc(max_context * sizeof(int));
    int *output_ids = (int *)malloc(max_new_tokens * sizeof(int));

    if (chat_mode) {
        /* ============================================================
         * Interactive chat mode
         * ============================================================ */
        fprintf(stderr, "Chat mode (temp=%.1f, top_p=%.1f). Type 'quit' to exit.\n\n",
                temperature, top_p);

        char input_buf[4096];
        while (1) {
            printf("You: ");
            fflush(stdout);
            if (!fgets(input_buf, sizeof(input_buf), stdin)) break;

            /* Remove trailing newline */
            int len = strlen(input_buf);
            if (len > 0 && input_buf[len-1] == '\n') input_buf[--len] = '\0';
            if (len == 0) continue;
            if (strcmp(input_buf, "quit") == 0 || strcmp(input_buf, "exit") == 0) break;

            /* Reset cache each turn (single-turn mode) */
            if (cache_ptr) kv_cache_reset(cache_ptr);
            if (tq_cache_ptr) tq_cache_reset(tq_cache_ptr);

            /* Build prompt with chat template */
            int prompt_len;
            if (use_chat_template) {
                prompt_len = build_chat_prompt(&tok, input_buf, prompt_ids, max_context, enable_thinking, cfg.model_type);
            } else {
                prompt_len = tokenizer_encode(&tok, input_buf, prompt_ids, max_context);
            }
            if (prompt_len <= 0) {
                fprintf(stderr, "(tokenization failed)\n");
                continue;
            }

            /* Generate with streaming */
            printf("AI: ");
            fflush(stdout);

            StreamState ss = {0};
            ss.tok = &tok;
            ss.enable_thinking = enable_thinking;
            ss.think_open_id  = cfg.think_open_id;
            ss.think_close_id = cfg.think_close_id;
            clock_gettime(CLOCK_MONOTONIC, &ss.start_time);

            int gen_len = model_generate_ex(&model, prompt_ids, prompt_len,
                                             output_ids, max_new_tokens,
                                             cache_ptr, tq_cache_ptr,
                                             &sparams, stream_callback, &ss);

            struct timespec t_end;
            clock_gettime(CLOCK_MONOTONIC, &t_end);
            double elapsed = (t_end.tv_sec - ss.start_time.tv_sec) +
                             (t_end.tv_nsec - ss.start_time.tv_nsec) / 1e9;

            printf("\n");
            fprintf(stderr, "[%d tokens, %.1f tok/s]\n\n",
                    gen_len, gen_len > 0 ? gen_len / elapsed : 0);

            /* Update seed for next turn */
            sparams.seed = xorshift_next(sparams.seed);
        }
    } else {
        /* ============================================================
         * Single prompt mode
         * ============================================================ */
        int prompt_len;
        if (use_chat_template) {
            prompt_len = build_chat_prompt(&tok, prompt, prompt_ids, max_context, enable_thinking, cfg.model_type);
        } else {
            prompt_len = tokenizer_encode(&tok, prompt, prompt_ids, max_context);
        }
        if (prompt_len <= 0) {
            fprintf(stderr, "Tokenization failed\n");
            return 1;
        }

        fprintf(stderr, "Prompt: %d tokens, generating max %d...\n", prompt_len, max_new_tokens);
        fflush(stderr);

        StreamState ss = {0};
        ss.tok = &tok;
        ss.enable_thinking = enable_thinking;
        ss.think_open_id  = cfg.think_open_id;
        ss.think_close_id = cfg.think_close_id;
        clock_gettime(CLOCK_MONOTONIC, &ss.start_time);

        int gen_len = model_generate_ex(&model, prompt_ids, prompt_len,
                                         output_ids, max_new_tokens,
                                         cache_ptr, tq_cache_ptr,
                                         &sparams, stream_callback, &ss);

        struct timespec t_end;
        clock_gettime(CLOCK_MONOTONIC, &t_end);
        double elapsed = (t_end.tv_sec - ss.start_time.tv_sec) +
                         (t_end.tv_nsec - ss.start_time.tv_nsec) / 1e9;

        printf("\n");
        fprintf(stderr, "\n%d tokens in %.2f s (%.2f tok/s)\n",
                gen_len, elapsed, gen_len > 0 ? gen_len / elapsed : 0);
    }

    /* Cleanup */
    free(prompt_ids);
    free(output_ids);
    if (use_tq_cache) tq_cache_free(&tq_cache);
    else kv_cache_free(&cache);
    model_free(&model);
    tokenizer_free(&tok);
    ops_opencl_shutdown();
    ops_thread_pool_shutdown();

    return 0;
}
