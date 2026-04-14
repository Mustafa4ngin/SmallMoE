#define _GNU_SOURCE
/*
 * ops.c — Qwen3-8B-BitNet C inference engine
 *
 * Core mathematical operations implementation.
 */

#include <math.h>
#include <stdio.h>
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
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define USE_NEON 1
#endif

/* Low-latency spin-wait primitive */
#if defined(__x86_64__) || defined(__i386__)
#define cpu_relax() _mm_pause()
#elif defined(__aarch64__)
#define cpu_relax() __asm__ __volatile__("yield")
#else
#define cpu_relax() ((void)0)
#endif

/* Thread-to-core pinning (Linux) */
#ifdef __linux__
#include <sched.h>
#include <unistd.h>

/*
 * Detect P-core IDs on Intel hybrid CPUs (Alder Lake / Raptor Lake).
 * P-cores expose 2 hyperthreads and report higher max frequency.
 * Reads /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq.
 * Falls back to sequential IDs if sysfs is unavailable.
 */
static int detect_p_cores(int *core_ids, int max_cores) {
    int ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus <= 0) ncpus = max_cores;

    /* Read max frequency for each CPU */
    int *freqs = (int *)calloc(ncpus, sizeof(int));
    int max_freq = 0;
    for (int i = 0; i < ncpus; i++) {
        char path[128];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        if (f) {
            if (fscanf(f, "%d", &freqs[i]) == 1) {
                if (freqs[i] > max_freq) max_freq = freqs[i];
            }
            fclose(f);
        }
    }

    if (max_freq == 0) {
        /* sysfs unreadable (e.g. Android without root) -- don't pin,
           let the kernel scheduler pick cores. */
        free(freqs);
        return 0;
    }

    /* P-cores have the highest max_freq; allow 5% tolerance */
    int threshold = (int)(max_freq * 0.95);
    int count = 0;
    for (int i = 0; i < ncpus && count < max_cores; i++) {
        if (freqs[i] >= threshold) {
            core_ids[count++] = i;
        }
    }
    free(freqs);

    /* Uniform CPU -- no pinning benefit */
    if (count == 0) return 0;
    return count;
}

static void pin_thread_to_core(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
}
#endif /* __linux__ */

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

    /* Big-core IDs for worker self-pinning */
#ifdef __linux__
    int        big_core_ids[64];
    int        n_big_cores;
#endif
} g_pool;

static void *pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    int my_gen = 0;

    /* Self-pin to big core */
#ifdef __linux__
    if (g_pool.n_big_cores > 0) {
        pin_thread_to_core(g_pool.big_core_ids[tid % g_pool.n_big_cores]);
    }
#endif

    while (!atomic_load(&g_pool.shutdown)) {
        /* Spin-wait for new task */
        int gen = atomic_load(&g_pool.generation);
        if (gen == my_gen) {
            cpu_relax();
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

    /* Detect big/P-cores before spawning — workers self-pin on start */
#ifdef __linux__
    g_pool.n_big_cores = detect_p_cores(g_pool.big_core_ids, 64);
#endif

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
        cpu_relax();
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
#ifdef USE_NEON
    float32x4_t vsum = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t v = vld1q_f32(input + i);
        vsum = vfmaq_f32(vsum, v, v);
    }
    float sum_sq = vaddvq_f32(vsum);
    for (; i < size; i++) sum_sq += input[i] * input[i];
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)size + eps);
    float32x4_t vinv = vdupq_n_f32(inv_rms);
    i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t vin = vld1q_f32(input + i);
        float32x4_t vw  = vld1q_f32(weight + i);
        vst1q_f32(output + i, vmulq_f32(vmulq_f32(vin, vinv), vw));
    }
    for (; i < size; i++) output[i] = input[i] * inv_rms * weight[i];
#else
    float sum_sq = 0.0f;
    for (int i = 0; i < size; i++) sum_sq += input[i] * input[i];
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)size + eps);
    for (int i = 0; i < size; i++) output[i] = input[i] * inv_rms * weight[i];
#endif
}

void rms_norm_inplace(
    float       *data,
    const float *weight,
    int          size,
    float        eps
) {
#ifdef USE_NEON
    float32x4_t vsum = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t v = vld1q_f32(data + i);
        vsum = vfmaq_f32(vsum, v, v);
    }
    float sum_sq = vaddvq_f32(vsum);
    for (; i < size; i++) sum_sq += data[i] * data[i];
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)size + eps);
    float32x4_t vinv = vdupq_n_f32(inv_rms);
    i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t vd = vld1q_f32(data + i);
        float32x4_t vw = vld1q_f32(weight + i);
        vst1q_f32(data + i, vmulq_f32(vmulq_f32(vd, vinv), vw));
    }
    for (; i < size; i++) data[i] = data[i] * inv_rms * weight[i];
#else
    float sum_sq = 0.0f;
    for (int i = 0; i < size; i++) sum_sq += data[i] * data[i];
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)size + eps);
    for (int i = 0; i < size; i++) data[i] = data[i] * inv_rms * weight[i];
#endif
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
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    int k = 0;
    const int K32 = K & ~31;
    for (; k < K32; k += 32) {
        __m256i packed = _mm256_loadu_si256((const __m256i *)(packed_row + k));
        __m256i inp = _mm256_loadu_si256((const __m256i *)(input_q + k));

        /* Extract 4 ternary planes: {-1, 0, +1} */
        __m256i t0 = _mm256_sub_epi8(_mm256_and_si256(packed, mask2), ones);
        __m256i t1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 2), mask2), ones);
        __m256i t2 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 4), mask2), ones);
        __m256i t3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 6), mask2), ones);

        /* sign(input, ternary) -> conditional negate, then maddubs sums pairs */
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp, t0)), ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp, t1)), ones16));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp, t2)), ones16));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp, t3)), ones16));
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

    out4[0] = (float)s0 * dequant_scale;
    out4[1] = (float)s1 * dequant_scale;
    out4[2] = (float)s2 * dequant_scale;
    out4[3] = (float)s3 * dequant_scale;
}

#elif defined(USE_NEON)
/*
 * NEON version: process 16 packed bytes (= 16 K elements) per iteration.
 * For each of 4 neurons, extract ternary from packed bytes, multiply with
 * input, accumulate via vmull + vpadalq (int8->int16->int32).
 */

static inline void matmul_4neurons(const int8_t *input_q, const uint8_t *packed_row,
                                    int K, float dequant_scale, float *out4) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    const uint8x16_t mask2 = vdupq_n_u8(0x03);
    const int8x16_t ones = vdupq_n_s8(1);

    int k = 0;
    const int K16 = K & ~15;
    for (; k < K16; k += 16) {
        uint8x16_t packed = vld1q_u8(packed_row + k);
        int8x16_t inp = vld1q_s8(input_q + k);

        /* Extract 4 ternary planes: {0,1,2} -> {-1,0,+1} */
        int8x16_t t0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask2)), ones);
        int8x16_t t1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(packed, 2), mask2)), ones);
        int8x16_t t2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(packed, 4), mask2)), ones);
        int8x16_t t3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 6)), ones);

        /* Accumulate: SDOT (4x faster) or vmull fallback */
#if defined(__ARM_FEATURE_DOTPROD)
        acc0 = vdotq_s32(acc0, inp, t0);
        acc1 = vdotq_s32(acc1, inp, t1);
        acc2 = vdotq_s32(acc2, inp, t2);
        acc3 = vdotq_s32(acc3, inp, t3);
#else
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(inp), vget_low_s8(t0)));
        acc0 = vpadalq_s16(acc0, vmull_high_s8(inp, t0));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(inp), vget_low_s8(t1)));
        acc1 = vpadalq_s16(acc1, vmull_high_s8(inp, t1));
        acc2 = vpadalq_s16(acc2, vmull_s8(vget_low_s8(inp), vget_low_s8(t2)));
        acc2 = vpadalq_s16(acc2, vmull_high_s8(inp, t2));
        acc3 = vpadalq_s16(acc3, vmull_s8(vget_low_s8(inp), vget_low_s8(t3)));
        acc3 = vpadalq_s16(acc3, vmull_high_s8(inp, t3));
#endif
    }

    int32_t s0 = vaddvq_s32(acc0);
    int32_t s1 = vaddvq_s32(acc1);
    int32_t s2 = vaddvq_s32(acc2);
    int32_t s3 = vaddvq_s32(acc3);

    /* Scalar remainder */
    for (; k < K; k++) {
        uint8_t b = packed_row[k];
        int32_t x = input_q[k];
        s0 += x * (int32_t)((int8_t)((b      ) & 3) - 1);
        s1 += x * (int32_t)((int8_t)((b >> 2) & 3) - 1);
        s2 += x * (int32_t)((int8_t)((b >> 4) & 3) - 1);
        s3 += x * (int32_t)((int8_t)((b >> 6)    ) - 1);
    }

    out4[0] = (float)s0 * dequant_scale;
    out4[1] = (float)s1 * dequant_scale;
    out4[2] = (float)s2 * dequant_scale;
    out4[3] = (float)s3 * dequant_scale;
}

#else
/* Scalar fallback */
static inline void matmul_4neurons(const int8_t *input_q, const uint8_t *packed_row,
                                    int K, float dequant_scale, float *out4) {
    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    for (int k = 0; k < K; k++) {
        uint8_t b = packed_row[k];
        int32_t x = (int32_t)input_q[k];
        acc0 += x * (int32_t)((int8_t)((b      ) & 3) - 1);
        acc1 += x * (int32_t)((int8_t)((b >> 2) & 3) - 1);
        acc2 += x * (int32_t)((int8_t)((b >> 4) & 3) - 1);
        acc3 += x * (int32_t)((int8_t)((b >> 6)    ) - 1);
    }

    out4[0] = (float)acc0 * dequant_scale;
    out4[1] = (float)acc1 * dequant_scale;
    out4[2] = (float)acc2 * dequant_scale;
    out4[3] = (float)acc3 * dequant_scale;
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
        /* Prefetch next weight row into L2 (stride too large for HW prefetcher) */
        if (pr + 1 < pr_end) {
            const uint8_t *next = t->weight_packed + (size_t)(pr + 1) * t->K;
            __builtin_prefetch(next, 0, 1);
            __builtin_prefetch(next + 64, 0, 1);
        }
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
    /* Persistent quantization buffer (eliminates 252 malloc/free per token) */
    static int8_t *s_input_q = NULL;
    static int s_input_q_cap = 0;
    if (K > s_input_q_cap) {
        free(s_input_q);
        s_input_q = (int8_t *)malloc((size_t)K * sizeof(int8_t));
        s_input_q_cap = K;
    }
    int8_t *input_q = s_input_q;

    for (int m = 0; m < M; m++) {
        const float *inp_row = input + m * K;

        /* Step 1: Activation quantization — NEON absmax */
#ifdef USE_NEON
        float32x4_t vmax = vdupq_n_f32(0.0f);
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            float32x4_t v = vld1q_f32(inp_row + k);
            vmax = vmaxq_f32(vmax, vabsq_f32(v));
        }
        float abs_max = vmaxvq_f32(vmax);
        for (; k < K; k++) {
            float a = fabsf(inp_row[k]);
            if (a > abs_max) abs_max = a;
        }
#else
        float abs_max = 0.0f;
        for (int k = 0; k < K; k++) {
            float a = fabsf(inp_row[k]);
            if (a > abs_max) abs_max = a;
        }
#endif
        if (abs_max < 1e-5f) abs_max = 1e-5f;
        float input_scale = 127.0f / abs_max;

        /* Pre-quantize: NEON 8-at-a-time */
#ifdef USE_NEON
        {
            float32x4_t vscale = vdupq_n_f32(input_scale);
            float32x4_t vlo = vdupq_n_f32(-128.0f);
            float32x4_t vhi = vdupq_n_f32(127.0f);
            k = 0;
            for (; k + 8 <= K; k += 8) {
                float32x4_t a = vmulq_f32(vld1q_f32(inp_row + k), vscale);
                float32x4_t b = vmulq_f32(vld1q_f32(inp_row + k + 4), vscale);
                a = vminq_f32(vmaxq_f32(vrndnq_f32(a), vlo), vhi);
                b = vminq_f32(vmaxq_f32(vrndnq_f32(b), vlo), vhi);
                int16x4_t sa = vmovn_s32(vcvtq_s32_f32(a));
                int16x4_t sb = vmovn_s32(vcvtq_s32_f32(b));
                vst1_s8(input_q + k, vmovn_s16(vcombine_s16(sa, sb)));
            }
            for (; k < K; k++) {
                float x_q = rintf(inp_row[k] * input_scale);
                if (x_q < -128.0f) x_q = -128.0f;
                if (x_q > 127.0f) x_q = 127.0f;
                input_q[k] = (int8_t)x_q;
            }
        }
#else
        for (int k = 0; k < K; k++) {
            float x_q = rintf(inp_row[k] * input_scale);
            if (x_q < -128.0f) x_q = -128.0f;
            if (x_q > 127.0f) x_q = 127.0f;
            input_q[k] = (int8_t)x_q;
        }
#endif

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

    /* s_input_q persists — no free needed */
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
        output[i] = x / (1.0f + expf(-x));  /* x * sigmoid(x) */
    }
}

void silu_inplace(
    float *data,
    int    size
) {
    for (int i = 0; i < size; i++) {
        float x = data[i];
        data[i] = x / (1.0f + expf(-x));
    }
}

void silu_mul(
    const float *gate,
    const float *up,
    float       *output,
    int          size
) {
    for (int i = 0; i < size; i++) {
        float x = gate[i];
        output[i] = (x / (1.0f + expf(-x))) * up[i];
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
        c[i] = a[i] * b[i];
    }
}

void elemwise_add(
    const float *a,
    const float *b,
    float       *c,
    int          size
) {
    for (int i = 0; i < size; i++) {
        c[i] = a[i] + b[i];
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
    /* Split-half RoPE (Qwen3 rotate_half convention):
     * pairs (dim[i], dim[i+half]) instead of interleaved (2i, 2i+1). */
    int half = head_dim / 2;
    for (int pos = 0; pos < seq_len; pos++) {
        int pos_id = position_ids[pos];
        float *row = data + pos * head_dim;

        for (int i = 0; i < half; i++) {
            float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
            float angle = (float)pos_id * freq;
            float c = cosf(angle);
            float s = sinf(angle);

            float x = row[i];
            float y = row[i + half];
            row[i]        = x * c - y * s;
            row[i + half] = x * s + y * c;
        }
    }
}

/* Pre-computed frequency table (eliminates 92K powf calls per token) */
static float *g_rope_inv_freq = NULL;
static int g_rope_inv_freq_dim = 0;
static float g_rope_inv_freq_theta = 0.0f;

static void rope_ensure_freqs(int head_dim, float theta) {
    if (g_rope_inv_freq && g_rope_inv_freq_dim == head_dim
        && g_rope_inv_freq_theta == theta) return;
    int half = head_dim / 2;
    free(g_rope_inv_freq);
    g_rope_inv_freq = (float *)malloc(half * sizeof(float));
    for (int i = 0; i < half; i++) {
        g_rope_inv_freq[i] = powf(theta, -2.0f * (float)i / (float)head_dim);
    }
    g_rope_inv_freq_dim = head_dim;
    g_rope_inv_freq_theta = theta;
}

static void rope_apply(float *data, const int *position_ids,
                        int seq_len, int num_heads, int head_dim,
                        const float *inv_freq) {
    int half = head_dim / 2;
    for (int h = 0; h < num_heads; h++) {
        for (int pos = 0; pos < seq_len; pos++) {
            float *row = data + pos * num_heads * head_dim + h * head_dim;
            int pos_id = position_ids[pos];
            for (int i = 0; i < half; i++) {
                float angle = (float)pos_id * inv_freq[i];
                float c = cosf(angle);
                float s = sinf(angle);
                float x = row[i];
                float y = row[i + half];
                row[i]        = x * c - y * s;
                row[i + half] = x * s + y * c;
            }
        }
    }
}

void rope(
    float       *q,
    float       *k,
    const int   *position_ids,
    int          seq_len,
    int          num_heads,
    int          head_dim,
    float        theta
) {
    rope_ensure_freqs(head_dim, theta);
    rope_apply(q, position_ids, seq_len, num_heads, head_dim, g_rope_inv_freq);
    if (k != NULL) {
        rope_apply(k, position_ids, seq_len, num_heads, head_dim, g_rope_inv_freq);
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

    /* Persistent scores buffer (eliminates 36 malloc/free per token) */
    static float *s_scores = NULL;
    static int s_scores_cap = 0;
    if (kv_seq_len > s_scores_cap) {
        free(s_scores);
        s_scores = (float *)malloc((size_t)kv_seq_len * sizeof(float));
        s_scores_cap = kv_seq_len;
    }
    float *scores = s_scores;
    int base_pos = kv_seq_len - q_seq_len;

    for (int i = 0; i < q_seq_len; i++) {
        for (int h = 0; h < num_heads; h++) {
            int kv_h = h / kv_groups;

            const float *q_ih = Q + i * num_heads * head_dim + h * head_dim;
            int q_global = base_pos + i;

            /* Compute scores: NEON dot product */
            for (int j = 0; j <= q_global && j < kv_seq_len; j++) {
                const float *k_j = K + j * num_kv_heads * head_dim + kv_h * head_dim;
#ifdef USE_NEON
                float32x4_t vdot = vdupq_n_f32(0.0f);
                int d = 0;
                for (; d + 4 <= head_dim; d += 4) {
                    vdot = vfmaq_f32(vdot, vld1q_f32(q_ih + d), vld1q_f32(k_j + d));
                }
                float dot = vaddvq_f32(vdot);
                for (; d < head_dim; d++) dot += q_ih[d] * k_j[d];
#else
                float dot = 0.0f;
                for (int d = 0; d < head_dim; d++) dot += q_ih[d] * k_j[d];
#endif
                scores[j] = dot * scale;
            }

            for (int j = q_global + 1; j < kv_seq_len; j++) {
                scores[j] = -1e9f;
            }

            softmax_inplace(scores, kv_seq_len);

            /* Weighted sum: NEON fused multiply-add */
            float *out_ih = output + i * num_heads * head_dim + h * head_dim;
#ifdef USE_NEON
            {
                int d = 0;
                for (; d + 4 <= head_dim; d += 4)
                    vst1q_f32(out_ih + d, vdupq_n_f32(0.0f));
                for (; d < head_dim; d++) out_ih[d] = 0.0f;
            }
            for (int j = 0; j <= q_global && j < kv_seq_len; j++) {
                const float *v_j = V + j * num_kv_heads * head_dim + kv_h * head_dim;
                float32x4_t va = vdupq_n_f32(scores[j]);
                int d = 0;
                for (; d + 4 <= head_dim; d += 4) {
                    float32x4_t vo = vld1q_f32(out_ih + d);
                    vst1q_f32(out_ih + d, vfmaq_f32(vo, va, vld1q_f32(v_j + d)));
                }
                for (; d < head_dim; d++) out_ih[d] += scores[j] * v_j[d];
            }
#else
            for (int d = 0; d < head_dim; d++) out_ih[d] = 0.0f;
            for (int j = 0; j <= q_global && j < kv_seq_len; j++) {
                const float *v_j = V + j * num_kv_heads * head_dim + kv_h * head_dim;
                float a = scores[j];
                for (int d = 0; d < head_dim; d++) out_ih[d] += a * v_j[d];
            }
#endif
        }
    }
}
