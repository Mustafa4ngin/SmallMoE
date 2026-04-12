/*
 * ops.c — Qwen3-8B-BitNet C inference engine
 *
 * Core mathematical operations implementation.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "ops.h"

/* ============================================================================
 * RMSNorm
 * ============================================================================ */

void rms_norm(
    const float *input,
    const float *weight,
    float       *output,
    int          size,
    float        eps
) {
    /* Compute mean of squares */
    float sum_sq = 0.0f;
    for (int i = 0; i < size; i++) {
        float v = input[i];
        sum_sq += v * v;
    }
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)size + eps);

    /* Normalize and apply weight (bf16 precision to match Transformers) */
    for (int i = 0; i < size; i++) {
        output[i] = to_bf16(input[i] * inv_rms * weight[i]);
    }
}

void rms_norm_inplace(
    float       *data,
    const float *weight,
    int          size,
    float        eps
) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; i++) {
        float v = data[i];
        sum_sq += v * v;
    }
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)size + eps);

    for (int i = 0; i < size; i++) {
        data[i] = to_bf16(data[i] * inv_rms * weight[i]);
    }
}

/* ============================================================================
 * Ternary MatMul — ON-THE-FLY UNPACK (zero extra memory)
 * ============================================================================
 * output[m, n] = sum_k( input[m,k] * ternary(weight_packed[n/4, k], n%4) ) * scale
 *
 * weight_packed: (N/4, K) uint8
 * For each output row n, we unpack 4 rows at once (n/4 gives the packed row).
 * But we only need one output row at a time, so we unpack per-output-element.
 */

/* ============================================================================
 * Thread pool for ternary_matmul
 * ============================================================================ */

#ifndef NUM_THREADS
#define NUM_THREADS 4
#endif

typedef struct {
    const int8_t  *input_q;        /* pre-quantized input row (K) */
    const uint8_t *weight_packed;  /* (N/4, K) */
    float         *output;         /* output row (N) */
    float          dequant_scale;  /* 1.0 / (input_scale * weight_scale) */
    int            K;
    int            N;
    int            n_start;        /* output neuron range */
    int            n_end;
} MatmulTask;

static void *matmul_worker(void *arg) {
    MatmulTask *t = (MatmulTask *)arg;
    int quarter = t->N / 4;

    for (int n = t->n_start; n < t->n_end; n++) {
        int packed_row = n % quarter;
        int shift      = (n / quarter) * 2;
        const uint8_t *w_row = t->weight_packed + (size_t)packed_row * t->K;

        /* Accumulate: input_q[k] * ternary(w[k]) */
        int32_t acc = 0;
        for (int k = 0; k < t->K; k++) {
            int8_t w_val = ((w_row[k] >> shift) & 0x03) - 1;
            acc += (int32_t)t->input_q[k] * (int32_t)w_val;
        }

        t->output[n] = to_bf16((float)acc * t->dequant_scale);
    }
    return NULL;
}

void ternary_matmul(
    const float   *input,         /* (M, K) */
    const uint8_t *weight_packed, /* (N/4, K) */
    float          scale,
    float         *output,        /* (M, N) */
    int            M,
    int            K,
    int            N
) {
    /*
     * Optimized BitLinear forward:
     * 1. Pre-quantize input to int8 ONCE per row (outside N loop)
     * 2. Integer accumulation (no bf16 per-element in inner loop)
     * 3. Multi-threaded across output neurons
     * 4. Single dequant at the end: output = acc / (input_scale * weight_scale)
     */
    int8_t *input_q = (int8_t *)malloc((size_t)K * sizeof(int8_t));

    for (int m = 0; m < M; m++) {
        const float *inp_row = input + m * K;

        /* Step 1: Activation quantization (per-token absmax) */
        float abs_max = 0.0f;
        for (int k = 0; k < K; k++) {
            float a = fabsf(inp_row[k]);
            if (a > abs_max) abs_max = a;
        }
        if (abs_max < 1e-5f) abs_max = 1e-5f;
        float input_scale = 127.0f / abs_max;

        /* Pre-quantize entire input row to int8 */
        for (int k = 0; k < K; k++) {
            float x_q = rintf(inp_row[k] * input_scale);
            if (x_q < -128.0f) x_q = -128.0f;
            if (x_q > 127.0f) x_q = 127.0f;
            input_q[k] = (int8_t)to_bf16(x_q);
        }

        float dequant_scale = 1.0f / (input_scale * scale);
        float *out_row = output + m * N;

        /* Multi-threaded matmul across output neurons */
        int num_threads = NUM_THREADS;
        if (N < num_threads * 64) num_threads = 1;  /* not worth threading for small N */

        if (num_threads <= 1) {
            /* Single-threaded fast path */
            int quarter = N / 4;
            for (int n = 0; n < N; n++) {
                int packed_row = n % quarter;
                int shift      = (n / quarter) * 2;
                const uint8_t *w_row = weight_packed + (size_t)packed_row * K;

                int32_t acc = 0;
                for (int k = 0; k < K; k++) {
                    int8_t w_val = ((w_row[k] >> shift) & 0x03) - 1;
                    acc += (int32_t)input_q[k] * (int32_t)w_val;
                }
                out_row[n] = to_bf16((float)acc * dequant_scale);
            }
        } else {
            pthread_t threads[NUM_THREADS];
            MatmulTask tasks[NUM_THREADS];
            int chunk = (N + num_threads - 1) / num_threads;

            for (int t = 0; t < num_threads; t++) {
                tasks[t].input_q = input_q;
                tasks[t].weight_packed = weight_packed;
                tasks[t].output = out_row;
                tasks[t].dequant_scale = dequant_scale;
                tasks[t].K = K;
                tasks[t].N = N;
                tasks[t].n_start = t * chunk;
                tasks[t].n_end = (t + 1) * chunk;
                if (tasks[t].n_end > N) tasks[t].n_end = N;
                pthread_create(&threads[t], NULL, matmul_worker, &tasks[t]);
            }
            for (int t = 0; t < num_threads; t++) {
                pthread_join(threads[t], NULL);
            }
        }
    }

    free(input_q);
}

/* ============================================================================
 * Softmax
 * ============================================================================ */

void softmax(
    const float *input,
    float       *output,
    int          size
) {
    /* Find max */
    float max_val = input[0];
    for (int i = 1; i < size; i++) {
        if (input[i] > max_val) max_val = input[i];
    }

    /* Compute exp and sum */
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        float e = expf(input[i] - max_val);
        output[i] = e;
        sum += e;
    }

    /* Normalize */
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        output[i] *= inv_sum;
    }
}

void softmax_inplace(
    float *data,
    int    size
) {
    float max_val = data[0];
    for (int i = 1; i < size; i++) {
        if (data[i] > max_val) max_val = data[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        data[i] = expf(data[i] - max_val);
        sum += data[i];
    }

    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        data[i] *= inv_sum;
    }
}

void softmax_2d(
    float *data,
    int    rows,
    int    cols
) {
    for (int r = 0; r < rows; r++) {
        softmax_inplace(data + r * cols, cols);
    }
}

/* ============================================================================
 * SiLU
 * ============================================================================ */

void silu(
    const float *input,
    float       *output,
    int          size
) {
    for (int i = 0; i < size; i++) {
        float x = input[i];
        output[i] = to_bf16(x / (1.0f + expf(-x)));  /* x * sigmoid(x) */
    }
}

void silu_inplace(
    float *data,
    int    size
) {
    for (int i = 0; i < size; i++) {
        float x = data[i];
        data[i] = to_bf16(x / (1.0f + expf(-x)));
    }
}

/* ============================================================================
 * Element-wise
 * ============================================================================ */

void elemwise_mul(
    const float *a,
    const float *b,
    float       *c,
    int          size
) {
    for (int i = 0; i < size; i++) {
        c[i] = to_bf16(a[i] * b[i]);
    }
}

void elemwise_add(
    const float *a,
    const float *b,
    float       *c,
    int          size
) {
    for (int i = 0; i < size; i++) {
        c[i] = to_bf16(a[i] + b[i]);
    }
}

/* ============================================================================
 * RoPE
 * ============================================================================ */

void rope_per_head(
    float       *data,          /* (seq_len, head_dim) */
    const int   *position_ids,  /* (seq_len) */
    int          seq_len,
    int          head_dim,
    float        theta
) {
    /* For each position and each pair (2i, 2i+1) in head_dim:
     *   cos = cos(pos / theta^(2i/head_dim))
     *   sin = sin(pos / theta^(2i/head_dim))
     *   x'  = x * cos - y * sin
     *   y'  = x * sin + y * cos
     */
    for (int pos = 0; pos < seq_len; pos++) {
        int pos_id = position_ids[pos];
        float *row = data + pos * head_dim;

        for (int i = 0; i < head_dim / 2; i++) {
            float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
            float angle = (float)pos_id * freq;
            float c = cosf(angle);
            float s = sinf(angle);

            float x = row[2*i];
            float y = row[2*i + 1];
            row[2*i]     = to_bf16(x * c - y * s);
            row[2*i + 1] = to_bf16(x * s + y * c);
        }
    }
}

void rope(
    float       *q,             /* (seq_len, num_heads * head_dim) */
    float       *k,             /* (seq_len, num_kv_heads * head_dim) or NULL */
    const int   *position_ids,
    int          seq_len,
    int          num_heads,
    int          head_dim,
    float        theta
) {
    /* Q: each head has head_dim, layout is (seq_len, num_heads, head_dim) */
    /* Apply rotation per head, per position */
    for (int h = 0; h < num_heads; h++) {
        for (int pos = 0; pos < seq_len; pos++) {
            float *row = q + pos * num_heads * head_dim + h * head_dim;
            int pos_id = position_ids[pos];
            for (int i = 0; i < head_dim / 2; i++) {
                float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
                float angle = (float)pos_id * freq;
                float c = cosf(angle);
                float s = sinf(angle);
                float x = row[2*i];
                float y = row[2*i + 1];
                row[2*i]     = x * c - y * s;
                row[2*i + 1] = x * s + y * c;
            }
        }
    }
    /* K: separate call with num_kv_heads (caller passes k with correct num_heads) */
    if (k != NULL) {
        /* Note: when k is passed, num_heads param should be num_kv_heads */
        /* This is a limitation — caller should call rope separately for K */
        for (int h = 0; h < num_heads; h++) {
            for (int pos = 0; pos < seq_len; pos++) {
                float *row = k + pos * num_heads * head_dim + h * head_dim;
                int pos_id = position_ids[pos];
                for (int i = 0; i < head_dim / 2; i++) {
                    float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
                    float angle = (float)pos_id * freq;
                    float c = cosf(angle);
                    float s = sinf(angle);
                    float x = row[2*i];
                    float y = row[2*i + 1];
                    row[2*i]     = x * c - y * s;
                    row[2*i + 1] = x * s + y * c;
                }
            }
        }
    }
}

/* ============================================================================
 * Reshape / Transpose
 * ============================================================================ */

void reshape_3d_to_2d(
    const float *input,   /* (seq, heads, head_dim) */
    float       *output,  /* (seq, hidden) */
    int          seq_len,
    int          heads,
    int          head_dim
) {
    int hidden = heads * head_dim;
    memcpy(output, input, (size_t)seq_len * hidden * sizeof(float));
}

void reshape_2d_to_3d(
    const float *input,   /* (seq, hidden) */
    float       *output,  /* (seq, heads, head_dim) */
    int          seq_len,
    int          heads,
    int          head_dim
) {
    int hidden = heads * head_dim;
    memcpy(output, input, (size_t)seq_len * hidden * sizeof(float));
}

void transpose_0213(
    const float *input,   /* (seq, heads, head_dim) */
    float       *output,  /* (heads, seq, head_dim) */
    int          seq_len,
    int          heads,
    int          head_dim
) {
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < heads; h++) {
            for (int d = 0; d < head_dim; d++) {
                output[h * seq_len * head_dim + s * head_dim + d] =
                    input[s * heads * head_dim + h * head_dim + d];
            }
        }
    }
}

/* ============================================================================
 * GQA Attention
 * ============================================================================ */

void gqa_attention(
    const float *Q,              /* (seq, num_heads, head_dim) */
    const float *K,              /* (seq, num_kv_heads, head_dim) */
    const float *V,              /* (seq, num_kv_heads, head_dim) */
    float       *output,         /* (seq, num_heads, head_dim) */
    int          seq_len,
    int          num_heads,
    int          num_kv_heads,
    int          head_dim
) {
    /* Non-causal: attend to all positions */
    gqa_attention_causal(Q, K, V, output, seq_len, seq_len, num_heads, num_kv_heads, head_dim);
}

void gqa_attention_causal(
    const float *Q,
    const float *K,
    const float *V,
    float       *output,
    int          q_seq_len,
    int          kv_seq_len,
    int          num_heads,
    int          num_kv_heads,
    int          head_dim
) {
    int kv_groups = num_heads / num_kv_heads;
    float scale = 1.0f / sqrtf((float)head_dim);

    /* Temp buffer for scores (max kv_seq_len) */
    float *scores = (float *)malloc((size_t)kv_seq_len * sizeof(float));
    int base_pos = kv_seq_len - q_seq_len;  /* global pos offset for Q */

    for (int i = 0; i < q_seq_len; i++) {
        for (int h = 0; h < num_heads; h++) {
            int kv_h = h / kv_groups;

            const float *q_ih = Q + i * num_heads * head_dim + h * head_dim;
            int q_global = base_pos + i;  /* global position of this Q token */

            /* Compute scores Q[i,h,:] · K[j,kv_h,:] / sqrt(d) for j <= q_global */
            for (int j = 0; j <= q_global && j < kv_seq_len; j++) {
                const float *k_j = K + j * num_kv_heads * head_dim + kv_h * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    dot += q_ih[d] * k_j[d];
                }
                scores[j] = dot * scale;
            }

            /* Causal mask: j > q_global → -inf */
            for (int j = q_global + 1; j < kv_seq_len; j++) {
                scores[j] = -1e9f;
            }

            /* Softmax over scores[0..kv_seq_len-1] */
            softmax_inplace(scores, kv_seq_len);

            /* Output: sum_j( attn[j] * V[j,kv_h,:] ) */
            float *out_ih = output + i * num_heads * head_dim + h * head_dim;
            for (int d = 0; d < head_dim; d++) out_ih[d] = 0.0f;

            for (int j = 0; j <= q_global && j < kv_seq_len; j++) {
                const float *v_j = V + j * num_kv_heads * head_dim + kv_h * head_dim;
                float a = scores[j];
                for (int d = 0; d < head_dim; d++) {
                    out_ih[d] += a * v_j[d];
                }
            }
        }
    }

    free(scores);
}
