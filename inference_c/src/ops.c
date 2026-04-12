/*
 * ops.c — Qwen3-8B-BitNet C inference engine
 *
 * Core mathematical operations implementation.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include "ops.h"

/* SIMD detection */
#if defined(__AVX2__)
#include <immintrin.h>
#define USE_AVX2 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define USE_SSE2 1
#endif

/* ============================================================================
 * Persistent thread pool
 * ============================================================================
 * Workers spin-wait on a task pointer. Main thread sets the task and
 * waits for all workers to finish. Avoids pthread_create/join per matmul.
 */

typedef void (*pool_fn)(void *arg, int thread_id, int num_threads);

static struct {
    pthread_t *threads;
    int        num_threads;
    int        active;

    /* Shared task state */
    pool_fn            fn;
    void              *fn_arg;
    atomic_int         generation;  /* incremented when new task is posted */
    atomic_int         done_count;  /* workers increment when done */
    atomic_int         shutdown;
} g_pool;

static void *pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    int my_gen = 0;

    while (!atomic_load(&g_pool.shutdown)) {
        /* Spin-wait for new task */
        int gen = atomic_load(&g_pool.generation);
        if (gen == my_gen) {
            /* Yield CPU briefly */
            sched_yield();
            continue;
        }
        my_gen = gen;

        /* Execute task */
        g_pool.fn(g_pool.fn_arg, tid, g_pool.num_threads);

        /* Signal completion */
        atomic_fetch_add(&g_pool.done_count, 1);
    }
    return NULL;
}

void ops_thread_pool_init(int num_threads) {
    if (num_threads <= 1 || g_pool.active) return;
    g_pool.num_threads = num_threads;
    g_pool.threads = (pthread_t *)malloc(num_threads * sizeof(pthread_t));
    atomic_store(&g_pool.generation, 0);
    atomic_store(&g_pool.done_count, 0);
    atomic_store(&g_pool.shutdown, 0);
    g_pool.active = 1;

    for (int i = 0; i < num_threads; i++) {
        pthread_create(&g_pool.threads[i], NULL, pool_worker, (void *)(intptr_t)i);
    }
}

void ops_thread_pool_shutdown(void) {
    if (!g_pool.active) return;
    atomic_store(&g_pool.shutdown, 1);
    /* Post a dummy task to wake up spinners */
    atomic_fetch_add(&g_pool.generation, 1);
    for (int i = 0; i < g_pool.num_threads; i++) {
        pthread_join(g_pool.threads[i], NULL);
    }
    free(g_pool.threads);
    g_pool.active = 0;
}

/* Dispatch work to thread pool and wait for completion */
static void pool_dispatch(pool_fn fn, void *arg) {
    if (!g_pool.active) {
        /* No pool: run single-threaded */
        fn(arg, 0, 1);
        return;
    }
    g_pool.fn = fn;
    g_pool.fn_arg = arg;
    atomic_store(&g_pool.done_count, 0);
    atomic_fetch_add(&g_pool.generation, 1);

    /* Wait for all workers to finish */
    while (atomic_load(&g_pool.done_count) < g_pool.num_threads) {
        sched_yield();
    }
}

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

/*
 * Process 4 output neurons at once from the same packed byte row.
 * Each byte contains 4 ternary values (shifts 0,2,4,6).
 * This reads input[] and weight[] each only once for 4 outputs.
 *
 * Uses branchless arithmetic: ternary * input = (ternary_bits - 1) * input
 * But since ternary is {-1,0,+1}, we use a lookup approach:
 *   val=0 -> -1 -> subtract
 *   val=1 ->  0 -> nothing
 *   val=2 -> +1 -> add
 * Branchless: acc += (val - 1) * x  (single multiply, no branch)
 */
#ifdef USE_AVX2
/*
 * AVX2 version: process 32 packed bytes (= 32 K elements) per iteration.
 * For each of 4 neurons, extract ternary from packed bytes, multiply with
 * input, accumulate as int16 then int32.
 *
 * Key trick: ternary values are {-1, 0, +1} encoded as {0, 1, 2}.
 * We compute: acc += input * (ternary - 1)
 * Using _mm256_sign_epi8: sign(input, ternary-1) gives:
 *   ternary=0 (-1): -input
 *   ternary=1 ( 0): 0
 *   ternary=2 (+1): +input
 * Then horizontal sum with _mm256_maddubs_epi16 + _mm256_madd_epi16.
 */

static inline int32_t hsum_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}

static inline void matmul_4neurons(const int8_t *input_q, const uint8_t *packed_row,
                                    int K, float dequant_scale, float *out4) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    __m256i mask2 = _mm256_set1_epi8(0x03);
    __m256i ones = _mm256_set1_epi8(1);
    __m256i ones16 = _mm256_set1_epi16(1);

    int k = 0;
    int K32 = K & ~31;
    for (; k < K32; k += 32) {
        __m256i packed = _mm256_loadu_si256((const __m256i *)(packed_row + k));
        __m256i inp = _mm256_loadu_si256((const __m256i *)(input_q + k));

        /* Extract 4 ternary planes and subtract 1 to get {-1, 0, +1} as signed */
        __m256i t0 = _mm256_sub_epi8(_mm256_and_si256(packed, mask2), ones);
        __m256i t1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 2), mask2), ones);
        __m256i t2 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 4), mask2), ones);
        __m256i t3 = _mm256_sub_epi8(_mm256_srli_epi16(packed, 6), ones);  /* top 2 bits, no mask needed after shift */

        /* Fix t3: after srli_epi16 by 6, high bytes may have garbage from adjacent 16-bit lanes */
        t3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 6), mask2), ones);

        /* Multiply input * ternary using sign trick:
         * _mm256_sign_epi8(abs_input, ternary) gives: |input| * sign(ternary)
         * But we need signed input * signed ternary.
         * Instead: use _mm256_maddubs_epi16(unsigned, signed) which computes
         * u[i]*s[i] + u[i+1]*s[i+1] as int16.
         * We need unsigned input and signed ternary, but input is signed.
         * Trick: compute using sign manipulation.
         *
         * Simpler approach: use _mm256_sign_epi8 to conditionally negate input,
         * then sum with _mm256_maddubs_epi16 using ones as the unsigned operand.
         *
         * Actually simplest correct approach:
         * signed_product = input * ternary (both int8, result fits int16)
         * Use manual multiply: split into positive/negative parts.
         *
         * Fastest correct: _mm256_sign_epi8(input, ternary) gives:
         *   ternary > 0: +input, ternary == 0: 0, ternary < 0: -input
         * This is exactly what we want! Then horizontal sum.
         */
        __m256i p0 = _mm256_sign_epi8(inp, t0);
        __m256i p1 = _mm256_sign_epi8(inp, t1);
        __m256i p2 = _mm256_sign_epi8(inp, t2);
        __m256i p3 = _mm256_sign_epi8(inp, t3);

        /* Horizontal sum: int8 -> int16 -> int32
         * _mm256_maddubs_epi16(ones_unsigned, signed_vals) sums pairs as uint8*int8
         * But we have signed values. Use abs + sign trick:
         * sum_pairs = _mm256_maddubs_epi16(1, abs(p)) * sign_correction
         * Actually simpler: manual widen and add.
         *
         * Correct approach: extend int8 to int16, then to int32.
         * _mm256_cvtepi8_epi16 only works on 128-bit, so split.
         *
         * Fastest: use _mm256_maddubs_epi16 with a trick.
         * If all p values are in [-127, 127], we can add 128 to make unsigned,
         * use maddubs, then subtract the bias.
         *
         * Even simpler: _mm256_madd_epi16(_mm256_maddubs_epi16(ones, p_abs), ones16)
         * where we track signs separately. But this gets complicated.
         *
         * Let's use the straightforward approach:
         * Widen to int16 with unpack, sum pairs, then widen to int32.
         */

        /* p0: 32 x int8. Widen to int16 by sign-extending, sum adjacent pairs */
        __m256i p0_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p0));
        __m256i p0_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p0, 1));
        /* Sum pairs: use madd with ones16 to sum adjacent int16 -> int32 */
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0_lo, ones16));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0_hi, ones16));

        __m256i p1_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p1));
        __m256i p1_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p1, 1));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1_lo, ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1_hi, ones16));

        __m256i p2_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p2));
        __m256i p2_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p2, 1));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p2_lo, ones16));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p2_hi, ones16));

        __m256i p3_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p3));
        __m256i p3_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p3, 1));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p3_lo, ones16));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p3_hi, ones16));
    }

    int32_t s0 = hsum_avx2(acc0);
    int32_t s1 = hsum_avx2(acc1);
    int32_t s2 = hsum_avx2(acc2);
    int32_t s3 = hsum_avx2(acc3);

    /* Scalar remainder */
    for (; k < K; k++) {
        uint8_t b = packed_row[k];
        int32_t x = input_q[k];
        s0 += x * (int32_t)((int8_t)((b      ) & 3) - 1);
        s1 += x * (int32_t)((int8_t)((b >> 2) & 3) - 1);
        s2 += x * (int32_t)((int8_t)((b >> 4) & 3) - 1);
        s3 += x * (int32_t)((int8_t)((b >> 6) & 3) - 1);
    }

    out4[0] = to_bf16((float)s0 * dequant_scale);
    out4[1] = to_bf16((float)s1 * dequant_scale);
    out4[2] = to_bf16((float)s2 * dequant_scale);
    out4[3] = to_bf16((float)s3 * dequant_scale);
}

#else
/* Scalar fallback */
static inline void matmul_4neurons(const int8_t *input_q, const uint8_t *packed_row,
                                    int K, float dequant_scale, float *out4) {
    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    int k = 0;

    int K4 = K & ~3;
    for (; k < K4; k += 4) {
        uint8_t b0 = packed_row[k], b1 = packed_row[k+1];
        uint8_t b2 = packed_row[k+2], b3 = packed_row[k+3];
        int32_t x0 = input_q[k], x1 = input_q[k+1];
        int32_t x2 = input_q[k+2], x3 = input_q[k+3];

        acc0 += x0*((int8_t)((b0   )&3)-1) + x1*((int8_t)((b1   )&3)-1)
              + x2*((int8_t)((b2   )&3)-1) + x3*((int8_t)((b3   )&3)-1);
        acc1 += x0*((int8_t)((b0>>2)&3)-1) + x1*((int8_t)((b1>>2)&3)-1)
              + x2*((int8_t)((b2>>2)&3)-1) + x3*((int8_t)((b3>>2)&3)-1);
        acc2 += x0*((int8_t)((b0>>4)&3)-1) + x1*((int8_t)((b1>>4)&3)-1)
              + x2*((int8_t)((b2>>4)&3)-1) + x3*((int8_t)((b3>>4)&3)-1);
        acc3 += x0*((int8_t)((b0>>6)  )-1) + x1*((int8_t)((b1>>6)  )-1)
              + x2*((int8_t)((b2>>6)  )-1) + x3*((int8_t)((b3>>6)  )-1);
    }
    for (; k < K; k++) {
        uint8_t b = packed_row[k]; int32_t x = input_q[k];
        acc0 += x * ((int8_t)((b   )&3)-1);
        acc1 += x * ((int8_t)((b>>2)&3)-1);
        acc2 += x * ((int8_t)((b>>4)&3)-1);
        acc3 += x * ((int8_t)((b>>6)  )-1);
    }

    out4[0] = to_bf16((float)acc0 * dequant_scale);
    out4[1] = to_bf16((float)acc1 * dequant_scale);
    out4[2] = to_bf16((float)acc2 * dequant_scale);
    out4[3] = to_bf16((float)acc3 * dequant_scale);
}
#endif

/* Pool-compatible matmul worker: each thread processes a range of packed rows */
static void matmul_pool_fn(void *arg, int thread_id, int num_threads) {
    MatmulTask *t = (MatmulTask *)arg;
    int quarter = t->N / 4;

    /* Divide packed rows among threads */
    int pr_per_thread = (quarter + num_threads - 1) / num_threads;
    int pr_start = thread_id * pr_per_thread;
    int pr_end   = pr_start + pr_per_thread;
    if (pr_end > quarter) pr_end = quarter;

    for (int pr = pr_start; pr < pr_end; pr++) {
        const uint8_t *w_row = t->weight_packed + (size_t)pr * t->K;
        float out4[4];
        matmul_4neurons(t->input_q, w_row, t->K, t->dequant_scale, out4);

        t->output[pr]               = out4[0];
        t->output[pr + quarter]     = out4[1];
        t->output[pr + quarter * 2] = out4[2];
        t->output[pr + quarter * 3] = out4[3];
    }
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

        /* Dispatch to thread pool (falls back to single-threaded if no pool) */
        MatmulTask task;
        task.input_q = input_q;
        task.weight_packed = weight_packed;
        task.output = out_row;
        task.dequant_scale = dequant_scale;
        task.K = K;
        task.N = N;
        task.n_start = 0;
        task.n_end = N;
        pool_dispatch(matmul_pool_fn, &task);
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
