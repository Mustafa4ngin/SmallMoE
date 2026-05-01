#define _GNU_SOURCE
/*
 * ops.c -- UmAI C inference engine
 *
 * Core mathematical operations implementation.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <dlfcn.h>
#include <stdint.h>
#include "ops.h"
#include "model.h"  /* for GatedDeltaNetLayer definition */

/* ============================================================================
 * OpenCL runtime loader (no hard -lOpenCL link, works on Android NDK + Mali-G610)
 * ============================================================================
 * Uses dlopen + dlsym for libOpenCL.so (or vendor paths on Android).
 * Falls back to CPU NEON if OpenCL init fails or device not found.
 * Targets Mali-G610 MC4 (Dimensity 7200 in Redmi Note 13 Pro 5G).
 */
static void* g_ocl = NULL;

/* Minimal OpenCL type defs (to avoid requiring CL/cl.h at build time) */
typedef struct _cl_platform_id* cl_platform_id;
typedef struct _cl_device_id*   cl_device_id;
typedef struct _cl_context*     cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem*         cl_mem;
typedef struct _cl_program*     cl_program;
typedef struct _cl_kernel*      cl_kernel;
typedef struct _cl_event*       cl_event;
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef cl_bitfield cl_device_type;
#define CL_DEVICE_TYPE_GPU  (1 << 2)
#define CL_DEVICE_VENDOR_ID 0x1004
#define CL_SUCCESS 0
#define CL_MEM_READ_ONLY  (1 << 0)
#define CL_MEM_WRITE_ONLY (1 << 1)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#define CL_QUEUE_PROFILING_ENABLE (1 << 1)
#define CL_TRUE 1

/* Function pointers */
static cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
static cl_int (*clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
static cl_context (*clCreateContext)(const cl_bitfield*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
static cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int*);
static cl_mem (*clCreateBuffer)(cl_context, cl_bitfield, size_t, void*, cl_int*);
static cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
static cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
static cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
static cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
static cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
#define CL_PROGRAM_BUILD_LOG 0x1183
static cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*);
static cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
static cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
static cl_int (*clFinish)(cl_command_queue);
static cl_int (*clReleaseMemObject)(cl_mem);
static cl_int (*clReleaseKernel)(cl_kernel);
static cl_int (*clReleaseProgram)(cl_program);
static cl_int (*clReleaseCommandQueue)(cl_command_queue);
static cl_int (*clReleaseContext)(cl_context);

/* OpenCL state */
static cl_context g_cl_ctx = NULL;
static cl_command_queue g_cl_queue = NULL;
static cl_program g_cl_prog = NULL;
static cl_kernel g_cl_matmul = NULL;
static int g_use_gpu = 0;

/* OpenCL kernel: each work-item processes 4 neurons sharing one packed row.
 * wscale = weight_scale (dequant: output = acc * weight_scale). */
static const char* g_cl_kernel_src =
"__kernel void ternary_matmul(__global const float* input,\n"
"  __global const uchar* wpacked, float wscale,\n"
"  __global float* output, int K, int quarter) {\n"
"  int pr = get_global_id(0);\n"
"  if (pr >= quarter) return;\n"
"  float a0=0,a1=0,a2=0,a3=0;\n"
"  __global const uchar* w = wpacked + pr * K;\n"
"  for (int k = 0; k < K; k++) {\n"
"    float x = input[k];\n"
"    uchar b = w[k];\n"
"    a0 += x * (float)((int)(b     & 3) - 1);\n"
"    a1 += x * (float)((int)(b>>2  & 3) - 1);\n"
"    a2 += x * (float)((int)(b>>4  & 3) - 1);\n"
"    a3 += x * (float)((int)(b>>6      ) - 1);\n"
"  }\n"
"  output[pr]             = a0 * wscale;\n"
"  output[pr + quarter]   = a1 * wscale;\n"
"  output[pr + quarter*2] = a2 * wscale;\n"
"  output[pr + quarter*3] = a3 * wscale;\n"
"}\n";

/* Persistent GPU buffers (grow-only, freed at shutdown) */
static cl_mem g_cl_input_buf = NULL;
static cl_mem g_cl_output_buf = NULL;
static int g_cl_input_cap = 0;
static int g_cl_output_cap = 0;

/* Load OpenCL lib and bind functions */
static int ocl_load(void) {
    const char* paths[] = {
#ifdef __ANDROID__
        "libOpenCL.so",
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
        "/system/lib64/libOpenCL.so",
        "/data/local/tmp/libOpenCL.so",
#else
        "libOpenCL.so.1",
        "libOpenCL.so",
#endif
        NULL
    };
    for (int i=0; paths[i]; i++) {
        g_ocl = dlopen(paths[i], RTLD_LAZY | RTLD_LOCAL);
        if (g_ocl) break;
    }
    if (!g_ocl) {
        fprintf(stderr, "OpenCL: dlopen failed (no libOpenCL.so on this device)\n");
        return -1;
    }
#define LOAD_SYM(name) do { name = dlsym(g_ocl, #name); if (!name) { fprintf(stderr, "OpenCL: missing %s\n", #name); dlclose(g_ocl); g_ocl=NULL; return -1; } } while(0)
    LOAD_SYM(clGetPlatformIDs);
    LOAD_SYM(clGetDeviceIDs);
    LOAD_SYM(clCreateContext);
    LOAD_SYM(clCreateCommandQueue);
    LOAD_SYM(clCreateBuffer);
    LOAD_SYM(clEnqueueWriteBuffer);
    LOAD_SYM(clEnqueueReadBuffer);
    LOAD_SYM(clCreateProgramWithSource);
    LOAD_SYM(clBuildProgram);
    LOAD_SYM(clGetProgramBuildInfo);
    LOAD_SYM(clCreateKernel);
    LOAD_SYM(clSetKernelArg);
    LOAD_SYM(clEnqueueNDRangeKernel);
    LOAD_SYM(clFinish);
    LOAD_SYM(clReleaseMemObject);
    LOAD_SYM(clReleaseKernel);
    LOAD_SYM(clReleaseProgram);
    LOAD_SYM(clReleaseCommandQueue);
    LOAD_SYM(clReleaseContext);
#undef LOAD_SYM
    return 0;
}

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

/* sched_yield() for spin-yield backoff (POSIX) */
#include <sched.h>

/* Thread-to-core pinning (Linux) */
#ifdef __linux__
#include <unistd.h>

/*
 * Detect P-core IDs on Intel hybrid CPUs (Alder Lake / Raptor Lake).
 * P-cores expose 2 hyperthreads and report higher max frequency.
 * Reads /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq.
 * Falls back to sequential IDs if sysfs is unavailable.
 */
static int detect_p_cores(int *core_ids, int max_cores) {
#ifdef __ANDROID__
    int ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus <= 0 || ncpus > 64) ncpus = 8;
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
    if (max_freq == 0) { free(freqs); return 0; }
    int threshold = (int)(max_freq * 0.85);
    int n = 0;
    for (int i = 0; i < ncpus && n < max_cores; i++) {
        if (freqs[i] >= threshold) core_ids[n++] = i;
    }
    free(freqs);
    return n;
#else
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
        free(freqs);
        return 0;  /* sysfs unreadable -- don't pin */
    }

    /* P-cores have the highest max_freq; allow 5% tolerance.
     * Deduplicate HT siblings via topology/core_id so we get one
     * logical CPU per physical core -- prevents two spinning threads
     * from sharing execution resources on the same core. */
    int threshold = (int)(max_freq * 0.95);
    int seen_phys[256];
    int n_seen = 0;
    int count = 0;
    for (int i = 0; i < ncpus && count < max_cores; i++) {
        if (freqs[i] < threshold) continue;

        /* Read physical core id to filter HT siblings */
        int phys_id = -1;
        char path[128];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/topology/core_id", i);
        FILE *f = fopen(path, "r");
        if (f) { int __attribute__((unused)) r_ = fscanf(f, "%d", &phys_id); fclose(f); }

        if (phys_id >= 0) {
            int dup = 0;
            for (int j = 0; j < n_seen; j++) {
                if (seen_phys[j] == phys_id) { dup = 1; break; }
            }
            if (dup) continue;
            if (n_seen < 256) seen_phys[n_seen++] = phys_id;
        }

        core_ids[count++] = i;
    }
    free(freqs);

    if (count == 0) return 0;  /* uniform CPU -- no pinning benefit */
    return count;
#endif
}

static void pin_self_to_core(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) != 0) {
        /* Ignore EPERM on Android (sandbox) or other errors; scheduler will handle */
    }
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

    /* Shared task state (lock-free spinwait) */
    pool_fn            fn;
    void              *fn_arg;
    atomic_int         generation;
    atomic_int         done_count;
    atomic_int         shutdown;

#ifdef __linux__
    int        big_core_ids[64];
    int        n_big_cores;
#endif
} g_pool;

/* Static buffers freed by ops_thread_pool_shutdown. */
static int8_t *s_input_q = NULL;
static int s_input_q_cap = 0;

/* GDN pre-allocated scratch (forward-declared; used by ops_thread_pool_shutdown) */
static struct {
    float *qkv, *z_buf, *a_buf, *b_buf, *tmp, *conv;
    int    cap_qkv, cap_hidden, cap_heads;
} s_gdn = {0};
static float *g_rope_inv_freq = NULL;
static int g_rope_inv_freq_dim = 0;
static float g_rope_inv_freq_theta = 0.0f;
static float *s_attn_scores = NULL;
static int    s_attn_cap    = 0;
static int    s_attn_nth    = 0;

static void *pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    int my_gen = 0;

#ifdef __linux__
    if (g_pool.n_big_cores > 0)
        pin_self_to_core(g_pool.big_core_ids[tid % g_pool.n_big_cores]);
#endif

    while (1) {
        /* Spin-wait for new task with yield backoff.
         * Pure spin for ~0.5μs (fast dispatch response), then
         * sched_yield() to avoid thermal throttling on laptop CPUs. */
        int cur_gen;
        int spins = 0;
        while ((cur_gen = atomic_load_explicit(&g_pool.generation,
                                                memory_order_acquire)) == my_gen) {
            if (atomic_load_explicit(&g_pool.shutdown, memory_order_relaxed))
                return NULL;
            if (spins++ < 256)
                cpu_relax();
            else {
                sched_yield();
                spins = 0;
            }
        }
        /* Re-check shutdown after generation change (shutdown bumps generation
         * to unblock workers; don't execute stale fn in that case) */
        if (atomic_load_explicit(&g_pool.shutdown, memory_order_relaxed))
            return NULL;
        my_gen = cur_gen;

        /* Execute task */
        g_pool.fn(g_pool.fn_arg, tid, g_pool.num_threads + 1);

        /* Signal completion */
        atomic_fetch_add_explicit(&g_pool.done_count, 1, memory_order_release);
    }
    return NULL;
}

void ops_thread_pool_init(int num_threads) {
    if (num_threads <= 1 || g_pool.active) return;
    g_pool.num_threads = num_threads;
    g_pool.threads = (pthread_t *)malloc(num_threads * sizeof(pthread_t));
    atomic_store_explicit(&g_pool.generation, 0, memory_order_relaxed);
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    atomic_store_explicit(&g_pool.shutdown, 0, memory_order_relaxed);
    g_pool.active = 1;

#ifdef __linux__
    g_pool.n_big_cores = detect_p_cores(g_pool.big_core_ids, 64);
#endif

    for (int i = 0; i < num_threads; i++) {
        pthread_create(&g_pool.threads[i], NULL, pool_worker, (void *)(intptr_t)i);
    }
}

void ops_thread_pool_shutdown(void) {
    if (!g_pool.active) return;
    atomic_store_explicit(&g_pool.shutdown, 1, memory_order_release);
    /* Bump generation so spinning workers re-check the shutdown flag */
    atomic_fetch_add_explicit(&g_pool.generation, 1, memory_order_release);
    for (int i = 0; i < g_pool.num_threads; i++)
        pthread_join(g_pool.threads[i], NULL);
    free(g_pool.threads);
    g_pool.active = 0;

    /* Free static buffers */
    free(s_input_q); s_input_q = NULL; s_input_q_cap = 0;
    free(g_rope_inv_freq); g_rope_inv_freq = NULL; g_rope_inv_freq_dim = 0;
    free(s_attn_scores); s_attn_scores = NULL; s_attn_cap = 0;
    free(s_gdn.qkv); free(s_gdn.z_buf); free(s_gdn.a_buf);
    free(s_gdn.b_buf); free(s_gdn.tmp); free(s_gdn.conv);
    memset(&s_gdn, 0, sizeof(s_gdn));
}

/* Dispatch work to thread pool and spin-wait for completion (lock-free) */
static void pool_dispatch(pool_fn fn, void *arg) {
    if (!g_pool.active) {
        fn(arg, 0, 1);
        return;
    }
    g_pool.fn = fn;
    g_pool.fn_arg = arg;
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    /* Release: workers will see fn/fn_arg after they observe new generation */
    atomic_fetch_add_explicit(&g_pool.generation, 1, memory_order_release);
    /* Main thread does its share (work-stealing: grabs chunks; static: gets last partition) */
    fn(arg, g_pool.num_threads, g_pool.num_threads + 1);
    /* Spin until all worker threads signal completion */
    while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire)
           < g_pool.num_threads)
        cpu_relax();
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
#elif defined(USE_AVX2)
    __m256 vsum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 v = _mm256_loadu_ps(input + i);
        vsum = _mm256_fmadd_ps(v, v, vsum);
    }
    __m128 shi = _mm256_extractf128_ps(vsum, 1);
    __m128 slo = _mm256_castps256_ps128(vsum);
    __m128 s4 = _mm_add_ps(shi, slo);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    float sum_sq = _mm_cvtss_f32(s4);
    for (; i < size; i++) sum_sq += input[i] * input[i];
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)size + eps);
    __m256 vinv = _mm256_set1_ps(inv_rms);
    i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 vin = _mm256_loadu_ps(input + i);
        __m256 vw  = _mm256_loadu_ps(weight + i);
        _mm256_storeu_ps(output + i, _mm256_mul_ps(_mm256_mul_ps(vin, vinv), vw));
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
#elif defined(USE_AVX2)
    __m256 vsum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 v = _mm256_loadu_ps(data + i);
        vsum = _mm256_fmadd_ps(v, v, vsum);
    }
    __m128 shi = _mm256_extractf128_ps(vsum, 1);
    __m128 slo = _mm256_castps256_ps128(vsum);
    __m128 s4 = _mm_add_ps(shi, slo);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    float sum_sq = _mm_cvtss_f32(s4);
    for (; i < size; i++) sum_sq += data[i] * data[i];
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)size + eps);
    __m256 vinv = _mm256_set1_ps(inv_rms);
    i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 vd = _mm256_loadu_ps(data + i);
        __m256 vw = _mm256_loadu_ps(weight + i);
        _mm256_storeu_ps(data + i, _mm256_mul_ps(_mm256_mul_ps(vd, vinv), vw));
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
    float          dequant_scale;  /* weight_scale / input_scale */
    const float   *group_scale;    /* per-group scale [N, num_groups], NULL = per-tensor */
    int            K;
    int            N;
    int            num_groups;     /* K / group_size, 0 = per-tensor */
    int            n_start;        /* output neuron range */
    int            n_end;
    atomic_int     next_chunk;     /* work-stealing counter */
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
 * AVX2 ternary matmul kernel: 32 packed bytes (= 32 K elements) per iteration.
 * Supports per-group scale: when group_scale != NULL, accumulates partial sums
 * per group and applies per-group dequant instead of single scale.
 */

static inline int32_t hsum_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}

/* Inner AVX2 loop: accumulate ternary dot product for k_start..k_end */
static inline void avx2_accum(const int8_t *input_q, const uint8_t *packed_row,
                               int k_start, int k_end,
                               int32_t *s0, int32_t *s1, int32_t *s2, int32_t *s3) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    int k = k_start;
    const int kend32 = k_start + ((k_end - k_start) & ~31);
    for (; k < kend32; k += 32) {
        __m256i packed = _mm256_loadu_si256((const __m256i *)(packed_row + k));
        __m256i inp = _mm256_loadu_si256((const __m256i *)(input_q + k));
        __m256i t0 = _mm256_sub_epi8(_mm256_and_si256(packed, mask2), ones);
        __m256i t1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 2), mask2), ones);
        __m256i t2 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 4), mask2), ones);
        __m256i t3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(packed, 6), mask2), ones);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp, t0)), ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp, t1)), ones16));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp, t2)), ones16));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp, t3)), ones16));
    }
    *s0 = hsum_avx2(acc0);
    *s1 = hsum_avx2(acc1);
    *s2 = hsum_avx2(acc2);
    *s3 = hsum_avx2(acc3);
    for (; k < k_end; k++) {
        uint8_t b = packed_row[k];
        int32_t x = input_q[k];
        *s0 += x * (int32_t)((int8_t)((b      ) & 3) - 1);
        *s1 += x * (int32_t)((int8_t)((b >> 2) & 3) - 1);
        *s2 += x * (int32_t)((int8_t)((b >> 4) & 3) - 1);
        *s3 += x * (int32_t)((int8_t)((b >> 6) & 3) - 1);
    }
}

static inline void matmul_4neurons(const int8_t *input_q, const uint8_t *packed_row,
                                    int K, float dequant_scale,
                                    const float *gs0, const float *gs1,
                                    const float *gs2, const float *gs3,
                                    int num_groups, float *out4) {
    if (!gs0) {
        /* Per-tensor scale: single pass over full K */
        int32_t s0, s1, s2, s3;
        avx2_accum(input_q, packed_row, 0, K, &s0, &s1, &s2, &s3);
        out4[0] = (float)s0 * dequant_scale;
        out4[1] = (float)s1 * dequant_scale;
        out4[2] = (float)s2 * dequant_scale;
        out4[3] = (float)s3 * dequant_scale;
    } else {
        /* Per-group scale: accumulate per group then scale */
        int gs_size = K / num_groups;
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int g = 0; g < num_groups; g++) {
            int32_t s0, s1, s2, s3;
            avx2_accum(input_q, packed_row, g * gs_size, (g + 1) * gs_size,
                       &s0, &s1, &s2, &s3);
            t0 += (float)s0 * gs0[g];
            t1 += (float)s1 * gs1[g];
            t2 += (float)s2 * gs2[g];
            t3 += (float)s3 * gs3[g];
        }
        out4[0] = t0 * dequant_scale;
        out4[1] = t1 * dequant_scale;
        out4[2] = t2 * dequant_scale;
        out4[3] = t3 * dequant_scale;
    }
}

#elif defined(USE_NEON)
/*
 * NEON version with per-group scale support.
 */

static inline void neon_accum(const int8_t *input_q, const uint8_t *packed_row,
                               int k_start, int k_end,
                               int32_t *s0, int32_t *s1, int32_t *s2, int32_t *s3) {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
    const uint8x16_t mask2 = vdupq_n_u8(0x03);
    const int8x16_t ones = vdupq_n_s8(1);
    int k = k_start;
    const int kend32 = k_start + ((k_end - k_start) & ~31);
    for (; k < kend32; k += 32) {
        uint8x16_t pa = vld1q_u8(packed_row + k);
        uint8x16_t pb = vld1q_u8(packed_row + k + 16);
        int8x16_t ia = vld1q_s8(input_q + k);
        int8x16_t ib = vld1q_s8(input_q + k + 16);
        int8x16_t t0a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pa, mask2)), ones);
        int8x16_t t1a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pa, 2), mask2)), ones);
        int8x16_t t2a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pa, 4), mask2)), ones);
        int8x16_t t3a = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pa, 6)), ones);
        int8x16_t t0b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pb, mask2)), ones);
        int8x16_t t1b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pb, 2), mask2)), ones);
        int8x16_t t2b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pb, 4), mask2)), ones);
        int8x16_t t3b = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pb, 6)), ones);
#if defined(__ARM_FEATURE_DOTPROD)
        acc0 = vdotq_s32(vdotq_s32(acc0, ia, t0a), ib, t0b);
        acc1 = vdotq_s32(vdotq_s32(acc1, ia, t1a), ib, t1b);
        acc2 = vdotq_s32(vdotq_s32(acc2, ia, t2a), ib, t2b);
        acc3 = vdotq_s32(vdotq_s32(acc3, ia, t3a), ib, t3b);
#else
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(ia), vget_low_s8(t0a)));
        acc0 = vpadalq_s16(acc0, vmull_high_s8(ia, t0a));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(ib), vget_low_s8(t0b)));
        acc0 = vpadalq_s16(acc0, vmull_high_s8(ib, t0b));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(ia), vget_low_s8(t1a)));
        acc1 = vpadalq_s16(acc1, vmull_high_s8(ia, t1a));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(ib), vget_low_s8(t1b)));
        acc1 = vpadalq_s16(acc1, vmull_high_s8(ib, t1b));
        acc2 = vpadalq_s16(acc2, vmull_s8(vget_low_s8(ia), vget_low_s8(t2a)));
        acc2 = vpadalq_s16(acc2, vmull_high_s8(ia, t2a));
        acc2 = vpadalq_s16(acc2, vmull_s8(vget_low_s8(ib), vget_low_s8(t2b)));
        acc2 = vpadalq_s16(acc2, vmull_high_s8(ib, t2b));
        acc3 = vpadalq_s16(acc3, vmull_s8(vget_low_s8(ia), vget_low_s8(t3a)));
        acc3 = vpadalq_s16(acc3, vmull_high_s8(ia, t3a));
        acc3 = vpadalq_s16(acc3, vmull_s8(vget_low_s8(ib), vget_low_s8(t3b)));
        acc3 = vpadalq_s16(acc3, vmull_high_s8(ib, t3b));
#endif
    }
    *s0 = vaddvq_s32(acc0); *s1 = vaddvq_s32(acc1);
    *s2 = vaddvq_s32(acc2); *s3 = vaddvq_s32(acc3);
    for (; k < k_end; k++) {
        uint8_t b = packed_row[k];
        int32_t x = input_q[k];
        *s0 += x * (int32_t)((int8_t)((b      ) & 3) - 1);
        *s1 += x * (int32_t)((int8_t)((b >> 2) & 3) - 1);
        *s2 += x * (int32_t)((int8_t)((b >> 4) & 3) - 1);
        *s3 += x * (int32_t)((int8_t)((b >> 6)    ) - 1);
    }
}

static inline void matmul_4neurons(const int8_t *input_q, const uint8_t *packed_row,
                                    int K, float dequant_scale,
                                    const float *gs0, const float *gs1,
                                    const float *gs2, const float *gs3,
                                    int num_groups, float *out4) {
    if (!gs0) {
        int32_t s0, s1, s2, s3;
        neon_accum(input_q, packed_row, 0, K, &s0, &s1, &s2, &s3);
        out4[0] = (float)s0 * dequant_scale;
        out4[1] = (float)s1 * dequant_scale;
        out4[2] = (float)s2 * dequant_scale;
        out4[3] = (float)s3 * dequant_scale;
    } else {
        int gs_size = K / num_groups;
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int g = 0; g < num_groups; g++) {
            int32_t s0, s1, s2, s3;
            neon_accum(input_q, packed_row, g * gs_size, (g + 1) * gs_size,
                       &s0, &s1, &s2, &s3);
            t0 += (float)s0 * gs0[g]; t1 += (float)s1 * gs1[g];
            t2 += (float)s2 * gs2[g]; t3 += (float)s3 * gs3[g];
        }
        out4[0] = t0 * dequant_scale; out4[1] = t1 * dequant_scale;
        out4[2] = t2 * dequant_scale; out4[3] = t3 * dequant_scale;
    }
}

#else
/* Scalar fallback with per-group scale support */
static inline void scalar_accum(const int8_t *input_q, const uint8_t *packed_row,
                                 int k_start, int k_end,
                                 int32_t *s0, int32_t *s1, int32_t *s2, int32_t *s3) {
    *s0 = 0; *s1 = 0; *s2 = 0; *s3 = 0;
    for (int k = k_start; k < k_end; k++) {
        uint8_t b = packed_row[k];
        int32_t x = (int32_t)input_q[k];
        *s0 += x * (int32_t)((int8_t)((b      ) & 3) - 1);
        *s1 += x * (int32_t)((int8_t)((b >> 2) & 3) - 1);
        *s2 += x * (int32_t)((int8_t)((b >> 4) & 3) - 1);
        *s3 += x * (int32_t)((int8_t)((b >> 6)    ) - 1);
    }
}

static inline void matmul_4neurons(const int8_t *input_q, const uint8_t *packed_row,
                                    int K, float dequant_scale,
                                    const float *gs0, const float *gs1,
                                    const float *gs2, const float *gs3,
                                    int num_groups, float *out4) {
    if (!gs0) {
        int32_t s0, s1, s2, s3;
        scalar_accum(input_q, packed_row, 0, K, &s0, &s1, &s2, &s3);
        out4[0] = (float)s0 * dequant_scale;
        out4[1] = (float)s1 * dequant_scale;
        out4[2] = (float)s2 * dequant_scale;
        out4[3] = (float)s3 * dequant_scale;
    } else {
        int gs_size = K / num_groups;
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int g = 0; g < num_groups; g++) {
            int32_t s0, s1, s2, s3;
            scalar_accum(input_q, packed_row, g * gs_size, (g + 1) * gs_size,
                         &s0, &s1, &s2, &s3);
            t0 += (float)s0 * gs0[g]; t1 += (float)s1 * gs1[g];
            t2 += (float)s2 * gs2[g]; t3 += (float)s3 * gs3[g];
        }
        out4[0] = t0 * dequant_scale; out4[1] = t1 * dequant_scale;
        out4[2] = t2 * dequant_scale; out4[3] = t3 * dequant_scale;
    }
}
#endif

/* Adaptive chunk: ensure at least 4× thread count chunks for load balance */
static inline int steal_chunk_size(int quarter) {
    int nthreads = g_pool.active ? g_pool.num_threads + 1 : 1;
    int target_chunks = nthreads * 4;
    int chunk = quarter / target_chunks;
    if (chunk < 8) chunk = 8;
    if (chunk > 64) chunk = 64;
    return chunk;
}

/* Pool-compatible matmul worker with work-stealing */
static void matmul_pool_fn(void *arg, int thread_id, int num_threads) {
    (void)thread_id; (void)num_threads;
    MatmulTask *t = (MatmulTask *)arg;
    int quarter = t->N / 4;
    int ng = t->num_groups;
    int chunk = steal_chunk_size(quarter);

    int steal_start;
    while ((steal_start = atomic_fetch_add_explicit(&t->next_chunk, chunk,
                                                     memory_order_relaxed)) < quarter) {
        int steal_end = steal_start + chunk;
        if (steal_end > quarter) steal_end = quarter;

        for (int pr = steal_start; pr < steal_end; pr++) {
            if (pr + 1 < steal_end) {
                __builtin_prefetch(t->weight_packed + (size_t)(pr + 1) * t->K, 0, 1);
                __builtin_prefetch(t->weight_packed + (size_t)(pr + 1) * t->K + 64, 0, 1);
            }
            const uint8_t *w_row = t->weight_packed + (size_t)pr * t->K;
            const float *gs0 = NULL, *gs1 = NULL, *gs2 = NULL, *gs3 = NULL;
            if (t->group_scale) {
                gs0 = t->group_scale + (size_t)pr * ng;
                gs1 = t->group_scale + (size_t)(pr + quarter) * ng;
                gs2 = t->group_scale + (size_t)(pr + quarter * 2) * ng;
                gs3 = t->group_scale + (size_t)(pr + quarter * 3) * ng;
            }
            float out4[4];
            matmul_4neurons(t->input_q, w_row, t->K, t->dequant_scale,
                            gs0, gs1, gs2, gs3, ng, out4);

            t->output[pr]               = out4[0];
            t->output[pr + quarter]     = out4[1];
            t->output[pr + quarter * 2] = out4[2];
            t->output[pr + quarter * 3] = out4[3];
        }
    }
}

void ternary_matmul(
    const float   *input,         /* (M, K) */
    const uint8_t *weight_packed, /* (N/4, K) */
    float          scale,
    const float   *group_scale,   /* [N, num_groups] or NULL */
    int            num_groups,    /* K/group_size, 0=per-tensor */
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
     * 4. Single dequant at the end: output = acc * weight_scale / input_scale
     */
    if (K > s_input_q_cap) {
        free(s_input_q);
        s_input_q = (int8_t *)malloc((size_t)K * sizeof(int8_t));
        s_input_q_cap = K;
    }
    int8_t *input_q = s_input_q;

    for (int m = 0; m < M; m++) {
        const float *inp_row = input + m * K;

        /* Step 1: Activation quantization (per-token absmax) */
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
#elif defined(USE_AVX2)
        __m256 vabsmax = _mm256_setzero_ps();
        const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        int k = 0;
        for (; k + 8 <= K; k += 8) {
            __m256 v = _mm256_loadu_ps(inp_row + k);
            vabsmax = _mm256_max_ps(vabsmax, _mm256_and_ps(v, absmask));
        }
        __m128 mhi = _mm256_extractf128_ps(vabsmax, 1);
        __m128 mlo = _mm256_castps256_ps128(vabsmax);
        __m128 m4 = _mm_max_ps(mhi, mlo);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float abs_max = _mm_cvtss_f32(m4);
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

        /* Pre-quantize to int8 */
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
#elif defined(USE_AVX2)
        {
            __m256 vscale = _mm256_set1_ps(input_scale);
            __m256 vlo = _mm256_set1_ps(-128.0f);
            __m256 vhi = _mm256_set1_ps(127.0f);
            k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(inp_row + k), vscale);
                v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                v = _mm256_max_ps(vlo, _mm256_min_ps(v, vhi));
                __m256i i32 = _mm256_cvtps_epi32(v);
                __m256i i16 = _mm256_packs_epi32(i32, _mm256_setzero_si256());
                i16 = _mm256_permute4x64_epi64(i16, 0xD8);
                __m128i i8 = _mm_packs_epi16(_mm256_castsi256_si128(i16),
                                              _mm_setzero_si128());
                _mm_storel_epi64((__m128i *)(input_q + k), i8);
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

        float dequant_scale = scale / input_scale;
        float *out_row = output + m * N;

        /* Dispatch to thread pool (falls back to single-threaded if no pool) */
        MatmulTask task;
        task.input_q = input_q;
        task.weight_packed = weight_packed;
        task.output = out_row;
        task.dequant_scale = dequant_scale;
        task.group_scale = group_scale;
        task.num_groups = num_groups;
        task.K = K;
        task.N = N;
        task.n_start = 0;
        task.n_end = N;
        atomic_store_explicit(&task.next_chunk, 0, memory_order_relaxed);
        pool_dispatch(matmul_pool_fn, &task);
    }

}

/* ============================================================================
 * Base-5 Ternary MatMul
 * ============================================================================
 * 5 ternary values per byte using base-3 positional encoding.
 * Decoded via pre-computed LUT (243 entries, 1.2 KB, L1-resident).
 *
 * Weight layout: flat 1D, row-major. Row n starts at n * packed_K.
 * packed_K = ceil(K / 5). Each byte at position j decodes to 5 values
 * at input positions [5j, 5j+1, 5j+2, 5j+3, 5j+4].
 */

#include "pack.h"

typedef struct {
    const int8_t  *input_q;
    const uint8_t *weight_packed;
    float         *output;
    float          dequant_scale;
    int            K;
    int            N;
    int            packed_K;
    atomic_int     next_chunk;   /* work-stealing row counter */
} Base5MatmulTask;

#define BASE5_STEAL_CHUNK 64

/*
 * Decode one base5 weight row to int8 ternary values via LUT.
 * decoded[] must have room for at least K bytes (padded to SIMD width).
 */
static inline void base5_decode_row(const uint8_t *w_row, int8_t *decoded,
                                     int packed_K, int K) {
    int j_full = packed_K;
    int rem = K % 5;
    if (rem != 0) j_full--;

    int dk = 0;
    for (int j = 0; j < j_full; j++) {
        const int8_t *v = BASE5_LUT[w_row[j]];
        decoded[dk]   = v[0];
        decoded[dk+1] = v[1];
        decoded[dk+2] = v[2];
        decoded[dk+3] = v[3];
        decoded[dk+4] = v[4];
        dk += 5;
    }
    if (rem != 0) {
        const int8_t *v = BASE5_LUT[w_row[j_full]];
        for (int r = 0; r < rem; r++) decoded[dk + r] = v[r];
    }
}

#ifdef USE_AVX2

/* Fused arithmetic base5 decode + dot product.
 * Replaces the LUT-based two-pass approach (decode -> buffer -> dot) with a
 * single-pass that decodes 16 packed bytes at a time using AVX2 integer
 * arithmetic (div-mod-3) and immediately dots with pre-permuted input.
 *
 * Why: the LUT decode has a ~4-cycle dependent-load chain per byte that
 * serialises the inner loop.  Arithmetic decode is fully parallel across
 * all 16 bytes in a SIMD register. */

static void base5_matmul_pool_fn(void *arg, int thread_id, int num_threads) {
    Base5MatmulTask *t = (Base5MatmulTask *)arg;
    (void)thread_id; (void)num_threads;

    /* Pre-permute input_q into 5 sub-sampled buffers (one-time per thread).
     * sub[d][j] = input_q[5*j + d].  Aligns with the arithmetic decode
     * which produces ternary planes v0-v4 for 16 packed bytes at a time. */
    int pK = t->packed_K;
    int8_t sub0[4096], sub1[4096], sub2[4096], sub3[4096], sub4[4096];
    memset(sub0, 0, sizeof(sub0));
    memset(sub1, 0, sizeof(sub1));
    memset(sub2, 0, sizeof(sub2));
    memset(sub3, 0, sizeof(sub3));
    memset(sub4, 0, sizeof(sub4));
    {
        int full = t->K / 5;
        int rem  = t->K % 5;
        const int8_t *iq = t->input_q;
        for (int j = 0; j < full; j++) {
            int b = j * 5;
            sub0[j] = iq[b];     sub1[j] = iq[b + 1];
            sub2[j] = iq[b + 2]; sub3[j] = iq[b + 3];
            sub4[j] = iq[b + 4];
        }
        if (rem > 0) { int b = full * 5; sub0[full] = iq[b]; }
        if (rem > 1) { int b = full * 5; sub1[full] = iq[b + 1]; }
        if (rem > 2) { int b = full * 5; sub2[full] = iq[b + 2]; }
        if (rem > 3) { int b = full * 5; sub3[full] = iq[b + 3]; }
    }

    /* SIMD constants */
    const __m256i c171  = _mm256_set1_epi16(171);
    const __m256i c3    = _mm256_set1_epi16(3);
    const __m256i c1_16 = _mm256_set1_epi16(1);
    const __m256i ones  = _mm256_set1_epi8(1);
    const __m256i ones16= _mm256_set1_epi16(1);
    const __m128i ones_128  = _mm_set1_epi8(1);
    const __m128i ones16_128= _mm_set1_epi16(1);

    int steal_start;
    while ((steal_start = atomic_fetch_add_explicit(&t->next_chunk, BASE5_STEAL_CHUNK,
                                                     memory_order_relaxed)) < t->N) {
    int steal_end = steal_start + BASE5_STEAL_CHUNK;
    if (steal_end > t->N) steal_end = t->N;

    /* ---- 2-row unrolled path: share input loads between row pairs ---- */
    int n = steal_start;
    for (; n + 1 < steal_end; n += 2) {
        const uint8_t *wA = t->weight_packed + (size_t)n * pK;
        const uint8_t *wB = t->weight_packed + (size_t)(n + 1) * pK;

        __builtin_prefetch(wA + 128, 0, 1);
        __builtin_prefetch(wB, 0, 1);
        __builtin_prefetch(wB + 128, 0, 1);

        __m256i acc01A = _mm256_setzero_si256();
        __m256i acc23A = _mm256_setzero_si256();
        __m128i acc4A  = _mm_setzero_si128();
        __m256i acc01B = _mm256_setzero_si256();
        __m256i acc23B = _mm256_setzero_si256();
        __m128i acc4B  = _mm_setzero_si128();

        int j = 0;
        for (; j + 16 <= pK; j += 16) {
            /* Load pre-permuted input ONCE (shared by both rows) */
            __m128i s0 = _mm_loadu_si128((const __m128i *)(sub0 + j));
            __m128i s1 = _mm_loadu_si128((const __m128i *)(sub1 + j));
            __m128i s2 = _mm_loadu_si128((const __m128i *)(sub2 + j));
            __m128i s3 = _mm_loadu_si128((const __m128i *)(sub3 + j));
            __m128i s4 = _mm_loadu_si128((const __m128i *)(sub4 + j));
            __m256i inp01 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_unpacklo_epi64(s0, s1)),
                _mm_unpackhi_epi64(s0, s1), 1);
            __m256i inp23 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_unpacklo_epi64(s2, s3)),
                _mm_unpackhi_epi64(s2, s3), 1);

            /* ---- ROW A: decode + dot ---- */
            {
                __m256i p = _mm256_cvtepu8_epi16(
                                _mm_loadu_si128((const __m128i *)(wA + j)));
                __m256i q, r;
                q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
                r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
                __m256i v0 = _mm256_sub_epi16(r, c1_16);  p = q;
                q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
                r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
                __m256i v1 = _mm256_sub_epi16(r, c1_16);  p = q;
                q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
                r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
                __m256i v2 = _mm256_sub_epi16(r, c1_16);  p = q;
                q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
                r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
                __m256i v3 = _mm256_sub_epi16(r, c1_16);
                __m256i v4 = _mm256_sub_epi16(q, c1_16);
                __m256i w01 = _mm256_packs_epi16(v0, v1);
                __m256i w23 = _mm256_packs_epi16(v2, v3);
                __m128i w4i = _mm_packs_epi16(_mm256_castsi256_si128(v4),
                                              _mm256_extracti128_si256(v4, 1));
                acc01A = _mm256_add_epi32(acc01A, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp01, w01)), ones16));
                acc23A = _mm256_add_epi32(acc23A, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp23, w23)), ones16));
                acc4A  = _mm_add_epi32(acc4A, _mm_madd_epi16(
                    _mm_maddubs_epi16(ones_128, _mm_sign_epi8(s4, w4i)), ones16_128));
            }

            /* ---- ROW B: decode + dot (reuses inp01, inp23, s4) ---- */
            {
                __m256i p = _mm256_cvtepu8_epi16(
                                _mm_loadu_si128((const __m128i *)(wB + j)));
                __m256i q, r;
                q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
                r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
                __m256i v0 = _mm256_sub_epi16(r, c1_16);  p = q;
                q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
                r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
                __m256i v1 = _mm256_sub_epi16(r, c1_16);  p = q;
                q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
                r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
                __m256i v2 = _mm256_sub_epi16(r, c1_16);  p = q;
                q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
                r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
                __m256i v3 = _mm256_sub_epi16(r, c1_16);
                __m256i v4 = _mm256_sub_epi16(q, c1_16);
                __m256i w01 = _mm256_packs_epi16(v0, v1);
                __m256i w23 = _mm256_packs_epi16(v2, v3);
                __m128i w4i = _mm_packs_epi16(_mm256_castsi256_si128(v4),
                                              _mm256_extracti128_si256(v4, 1));
                acc01B = _mm256_add_epi32(acc01B, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp01, w01)), ones16));
                acc23B = _mm256_add_epi32(acc23B, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp23, w23)), ones16));
                acc4B  = _mm_add_epi32(acc4B, _mm_madd_epi16(
                    _mm_maddubs_epi16(ones_128, _mm_sign_epi8(s4, w4i)), ones16_128));
            }
        }

        /* Horizontal sums */
        int32_t totalA = hsum_avx2(_mm256_add_epi32(acc01A, acc23A));
        { __m128i h = _mm_hadd_epi32(acc4A, acc4A);
          h = _mm_hadd_epi32(h, h);
          totalA += _mm_cvtsi128_si32(h); }
        int32_t totalB = hsum_avx2(_mm256_add_epi32(acc01B, acc23B));
        { __m128i h = _mm_hadd_epi32(acc4B, acc4B);
          h = _mm_hadd_epi32(h, h);
          totalB += _mm_cvtsi128_si32(h); }

        /* Scalar tail for remaining packed bytes */
        for (int jt = j; jt < pK; jt++) {
            const int8_t *vA = BASE5_LUT[wA[jt]];
            const int8_t *vB = BASE5_LUT[wB[jt]];
            int base = jt * 5;
            int end = base + 5;
            if (end > t->K) end = t->K;
            for (int d = 0; d < end - base; d++) {
                int8_t inp = t->input_q[base + d];
                totalA += (int32_t)inp * (int32_t)vA[d];
                totalB += (int32_t)inp * (int32_t)vB[d];
            }
        }

        t->output[n]     = (float)totalA * t->dequant_scale;
        t->output[n + 1] = (float)totalB * t->dequant_scale;
    }

    /* Handle odd remaining row */
    for (; n < steal_end; n++) {
        const uint8_t *w_row = t->weight_packed + (size_t)n * pK;
        __m256i acc01 = _mm256_setzero_si256();
        __m256i acc23 = _mm256_setzero_si256();
        __m128i acc4  = _mm_setzero_si128();
        int j = 0;
        for (; j + 16 <= pK; j += 16) {
            __m256i p = _mm256_cvtepu8_epi16(
                            _mm_loadu_si128((const __m128i *)(w_row + j)));
            __m256i q, r, v0, v1x, v2, v3x, v4;
            q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
            r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
            v0 = _mm256_sub_epi16(r, c1_16);  p = q;
            q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
            r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
            v1x = _mm256_sub_epi16(r, c1_16);  p = q;
            q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
            r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
            v2 = _mm256_sub_epi16(r, c1_16);  p = q;
            q = _mm256_srli_epi16(_mm256_mullo_epi16(p, c171), 9);
            r = _mm256_sub_epi16(p, _mm256_mullo_epi16(q, c3));
            v3x = _mm256_sub_epi16(r, c1_16);
            v4 = _mm256_sub_epi16(q, c1_16);
            __m256i w01 = _mm256_packs_epi16(v0, v1x);
            __m256i w23 = _mm256_packs_epi16(v2, v3x);
            __m128i w4i = _mm_packs_epi16(_mm256_castsi256_si128(v4),
                                          _mm256_extracti128_si256(v4, 1));
            __m128i s0 = _mm_loadu_si128((const __m128i *)(sub0 + j));
            __m128i s1 = _mm_loadu_si128((const __m128i *)(sub1 + j));
            __m128i s2 = _mm_loadu_si128((const __m128i *)(sub2 + j));
            __m128i s3 = _mm_loadu_si128((const __m128i *)(sub3 + j));
            __m128i s4 = _mm_loadu_si128((const __m128i *)(sub4 + j));
            __m256i inp01 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_unpacklo_epi64(s0, s1)),
                _mm_unpackhi_epi64(s0, s1), 1);
            __m256i inp23 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_unpacklo_epi64(s2, s3)),
                _mm_unpackhi_epi64(s2, s3), 1);
            acc01 = _mm256_add_epi32(acc01, _mm256_madd_epi16(
                _mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp01, w01)), ones16));
            acc23 = _mm256_add_epi32(acc23, _mm256_madd_epi16(
                _mm256_maddubs_epi16(ones, _mm256_sign_epi8(inp23, w23)), ones16));
            acc4  = _mm_add_epi32(acc4, _mm_madd_epi16(
                _mm_maddubs_epi16(ones_128, _mm_sign_epi8(s4, w4i)), ones16_128));
        }
        int32_t total = hsum_avx2(_mm256_add_epi32(acc01, acc23));
        { __m128i h = _mm_hadd_epi32(acc4, acc4);
          h = _mm_hadd_epi32(h, h);
          total += _mm_cvtsi128_si32(h); }
        for (; j < pK; j++) {
            const int8_t *v = BASE5_LUT[w_row[j]];
            int base = j * 5, end = base + 5;
            if (end > t->K) end = t->K;
            for (int d = 0; d < end - base; d++)
                total += (int32_t)t->input_q[base + d] * (int32_t)v[d];
        }
        t->output[n] = (float)total * t->dequant_scale;
    }

    } /* while steal */
}

#elif defined(USE_NEON)

static void base5_matmul_pool_fn(void *arg, int thread_id, int num_threads) {
    Base5MatmulTask *t = (Base5MatmulTask *)arg;
    (void)thread_id; (void)num_threads;

    int8_t decoded[20480];
    memset(decoded + t->K, 0, (size_t)(((t->K + 15) & ~15) - t->K));

    int steal_start;
    while ((steal_start = atomic_fetch_add_explicit(&t->next_chunk, BASE5_STEAL_CHUNK,
                                                     memory_order_relaxed)) < t->N) {
    int steal_end = steal_start + BASE5_STEAL_CHUNK;
    if (steal_end > t->N) steal_end = t->N;
    for (int n = steal_start; n < steal_end; n++) {
        const uint8_t *w_row = t->weight_packed + (size_t)n * t->packed_K;
        base5_decode_row(w_row, decoded, t->packed_K, t->K);

        int32x4_t vacc = vdupq_n_s32(0);
        int k = 0;
#ifdef __ARM_FEATURE_DOTPROD
        for (; k + 16 <= t->K; k += 16) {
            vacc = vdotq_s32(vacc, vld1q_s8(t->input_q + k),
                                    vld1q_s8(decoded + k));
        }
#else
        for (; k + 16 <= t->K; k += 16) {
            int8x16_t vi = vld1q_s8(t->input_q + k);
            int8x16_t vw = vld1q_s8(decoded + k);
            vacc = vpadalq_s16(vacc, vmull_s8(vget_low_s8(vi), vget_low_s8(vw)));
            vacc = vpadalq_s16(vacc, vmull_s8(vget_high_s8(vi), vget_high_s8(vw)));
        }
#endif
        int32_t total = vaddvq_s32(vacc);
        for (; k < t->K; k++)
            total += (int32_t)t->input_q[k] * (int32_t)decoded[k];
        t->output[n] = (float)total * t->dequant_scale;
    }
    } /* while steal */
}

#else
/* Scalar fallback */

static void base5_matmul_pool_fn(void *arg, int thread_id, int num_threads) {
    Base5MatmulTask *t = (Base5MatmulTask *)arg;
    (void)thread_id; (void)num_threads;

    int steal_start;
    while ((steal_start = atomic_fetch_add_explicit(&t->next_chunk, BASE5_STEAL_CHUNK,
                                                     memory_order_relaxed)) < t->N) {
    int steal_end = steal_start + BASE5_STEAL_CHUNK;
    if (steal_end > t->N) steal_end = t->N;
    for (int n = steal_start; n < steal_end; n++) {
        const uint8_t *w_row = t->weight_packed + (size_t)n * t->packed_K;
        int32_t acc = 0;
        int k = 0;
        int j_end = t->packed_K;
        if (t->K % 5 != 0) j_end--;
        for (int j = 0; j < j_end; j++) {
            const int8_t *vals = BASE5_LUT[w_row[j]];
            acc += t->input_q[k]   * (int32_t)vals[0];
            acc += t->input_q[k+1] * (int32_t)vals[1];
            acc += t->input_q[k+2] * (int32_t)vals[2];
            acc += t->input_q[k+3] * (int32_t)vals[3];
            acc += t->input_q[k+4] * (int32_t)vals[4];
            k += 5;
        }
        if (t->K % 5 != 0) {
            const int8_t *vals = BASE5_LUT[w_row[j_end]];
            int rem = t->K - k;
            for (int r = 0; r < rem; r++)
                acc += t->input_q[k + r] * (int32_t)vals[r];
        }
        t->output[n] = (float)acc * t->dequant_scale;
    }
    } /* while steal */
}

#endif

void ternary_matmul_base5(
    const float   *input,
    const uint8_t *weight_packed,
    float          scale,
    float         *output,
    int            M,
    int            K,
    int            N
) {
    int packed_K = (K + 4) / 5;

    if (K > s_input_q_cap) {
        free(s_input_q);
        s_input_q = (int8_t *)malloc((size_t)K * sizeof(int8_t));
        s_input_q_cap = K;
    }
    int8_t *input_q = s_input_q;

    for (int m = 0; m < M; m++) {
        const float *inp_row = input + m * K;

        /* Step 1: Activation quantization (SIMD-accelerated, same as 2-bit) */
#ifdef USE_AVX2
        __m256 vabsmax = _mm256_setzero_ps();
        const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        int k = 0;
        for (; k + 8 <= K; k += 8) {
            __m256 v = _mm256_loadu_ps(inp_row + k);
            vabsmax = _mm256_max_ps(vabsmax, _mm256_and_ps(v, absmask));
        }
        __m128 mhi = _mm256_extractf128_ps(vabsmax, 1);
        __m128 mlo = _mm256_castps256_ps128(vabsmax);
        __m128 m4 = _mm_max_ps(mhi, mlo);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float abs_max = _mm_cvtss_f32(m4);
        for (; k < K; k++) {
            float a = fabsf(inp_row[k]);
            if (a > abs_max) abs_max = a;
        }
#elif defined(USE_NEON)
        float32x4_t vmax = vdupq_n_f32(0.0f);
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(inp_row + k)));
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

#ifdef USE_AVX2
        {
            __m256 vscale = _mm256_set1_ps(input_scale);
            __m256 vlo = _mm256_set1_ps(-128.0f);
            __m256 vhi = _mm256_set1_ps(127.0f);
            k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(inp_row + k), vscale);
                v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                v = _mm256_max_ps(vlo, _mm256_min_ps(v, vhi));
                __m256i i32 = _mm256_cvtps_epi32(v);
                __m256i i16 = _mm256_packs_epi32(i32, _mm256_setzero_si256());
                i16 = _mm256_permute4x64_epi64(i16, 0xD8);
                __m128i i8 = _mm_packs_epi16(_mm256_castsi256_si128(i16),
                                              _mm_setzero_si128());
                _mm_storel_epi64((__m128i *)(input_q + k), i8);
            }
            for (; k < K; k++) {
                float x_q = rintf(inp_row[k] * input_scale);
                if (x_q < -128.0f) x_q = -128.0f;
                if (x_q > 127.0f) x_q = 127.0f;
                input_q[k] = (int8_t)x_q;
            }
        }
#elif defined(USE_NEON)
        {
            float32x4_t vscale = vdupq_n_f32(input_scale);
            float32x4_t vnlo = vdupq_n_f32(-128.0f);
            float32x4_t vnhi = vdupq_n_f32(127.0f);
            k = 0;
            for (; k + 8 <= K; k += 8) {
                float32x4_t a = vmulq_f32(vld1q_f32(inp_row + k), vscale);
                float32x4_t b = vmulq_f32(vld1q_f32(inp_row + k + 4), vscale);
                a = vminq_f32(vmaxq_f32(vrndnq_f32(a), vnlo), vnhi);
                b = vminq_f32(vmaxq_f32(vrndnq_f32(b), vnlo), vnhi);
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

        float dequant_scale = scale / input_scale;
        float *out_row = output + m * N;

        Base5MatmulTask task;
        task.input_q = input_q;
        task.weight_packed = weight_packed;
        task.output = out_row;
        task.dequant_scale = dequant_scale;
        task.K = K;
        task.N = N;
        task.packed_K = packed_K;
        atomic_store_explicit(&task.next_chunk, 0, memory_order_relaxed);
        pool_dispatch(base5_matmul_pool_fn, &task);
    }
}

/* ============================================================================
 * BF16 MatMul (for non-quantized layers like lm_head)
 * ============================================================================
 * output = input_f32 @ weight_bf16^T
 * weight is [N, K] stored as bf16 (uint16), row-major.
 */

typedef struct {
    const float    *input;
    const uint16_t *weight;
    float          *output;
    int             K;
    int             N;
    atomic_int      next_chunk;
} BF16MatmulTask;

#define BF16_STEAL_CHUNK 64

#ifdef USE_AVX2
static void bf16_matmul_pool_fn(void *arg, int thread_id, int num_threads) {
    BF16MatmulTask *t = (BF16MatmulTask *)arg;
    (void)thread_id; (void)num_threads;

    int steal_start;
    while ((steal_start = atomic_fetch_add_explicit(&t->next_chunk, BF16_STEAL_CHUNK,
                                                     memory_order_relaxed)) < t->N) {
    int steal_end = steal_start + BF16_STEAL_CHUNK;
    if (steal_end > t->N) steal_end = t->N;
    for (int n = steal_start; n < steal_end; n++) {
        const uint16_t *w_row = t->weight + (size_t)n * t->K;

        if (n + 1 < steal_end) {
            __builtin_prefetch(t->weight + (size_t)(n + 1) * t->K, 0, 1);
        }

        __m256 acc = _mm256_setzero_ps();
        int k = 0;
        for (; k + 8 <= t->K; k += 8) {
            __m128i bf16_vals = _mm_loadu_si128((const __m128i *)(w_row + k));
            __m256i i32 = _mm256_cvtepu16_epi32(bf16_vals);
            __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(i32, 16));
            __m256 inp = _mm256_loadu_ps(t->input + k);
            acc = _mm256_fmadd_ps(wf, inp, acc);
        }
        /* Horizontal sum */
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 s4 = _mm_add_ps(hi, lo);
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        float sum = _mm_cvtss_f32(s4);
        /* Scalar tail */
        for (; k < t->K; k++) {
            uint32_t f32 = (uint32_t)w_row[k] << 16;
            float wf;
            memcpy(&wf, &f32, 4);
            sum += t->input[k] * wf;
        }
        t->output[n] = sum;
    }
    } /* while steal */
}
#else
static void bf16_matmul_pool_fn(void *arg, int thread_id, int num_threads) {
    BF16MatmulTask *t = (BF16MatmulTask *)arg;
    (void)thread_id; (void)num_threads;

    int steal_start;
    while ((steal_start = atomic_fetch_add_explicit(&t->next_chunk, BF16_STEAL_CHUNK,
                                                     memory_order_relaxed)) < t->N) {
    int steal_end = steal_start + BF16_STEAL_CHUNK;
    if (steal_end > t->N) steal_end = t->N;
    for (int n = steal_start; n < steal_end; n++) {
        const uint16_t *w_row = t->weight + (size_t)n * t->K;
        float sum = 0.0f;
        for (int k = 0; k < t->K; k++) {
            uint32_t f32 = (uint32_t)w_row[k] << 16;
            float wf;
            memcpy(&wf, &f32, 4);
            sum += t->input[k] * wf;
        }
        t->output[n] = sum;
    }
    } /* while steal */
}
#endif

void matmul_bf16(
    const float    *input,   /* (M, K) */
    const uint16_t *weight,  /* (N, K) bf16 */
    float          *output,  /* (M, N) */
    int             M,
    int             K,
    int             N
) {
    for (int m = 0; m < M; m++) {
        BF16MatmulTask task;
        task.input  = input + m * K;
        task.weight = weight;
        task.output = output + m * N;
        task.K = K;
        task.N = N;
        atomic_store_explicit(&task.next_chunk, 0, memory_order_relaxed);
        pool_dispatch(bf16_matmul_pool_fn, &task);
    }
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
#ifdef USE_NEON
    /* Pass 1: find max */
    float32x4_t vmx = vdupq_n_f32(-1e30f);
    int i = 0;
    for (; i + 4 <= size; i += 4)
        vmx = vmaxq_f32(vmx, vld1q_f32(data + i));
    float max_val = vmaxvq_f32(vmx);
    for (; i < size; i++)
        if (data[i] > max_val) max_val = data[i];

    /* Pass 2: exp + sum (scalar expf — no approximation) */
    float sum = 0.0f;
    for (i = 0; i < size; i++) {
        data[i] = expf(data[i] - max_val);
        sum += data[i];
    }

    /* Pass 3: normalize */
    float inv_sum = 1.0f / sum;
    float32x4_t vinv = vdupq_n_f32(inv_sum);
    i = 0;
    for (; i + 4 <= size; i += 4)
        vst1q_f32(data + i, vmulq_f32(vld1q_f32(data + i), vinv));
    for (; i < size; i++)
        data[i] *= inv_sum;
#else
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
#endif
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

/* Fast SIMD exp(x) -- Cephes-derived minimax polynomial, ~1 ULP accuracy.
 * Valid for x in [-87, 88]. Sufficient for SiLU/sigmoid activations. */
#ifdef USE_AVX2
static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 exp_hi  = _mm256_set1_ps(88.3762626647949f);
    const __m256 exp_lo  = _mm256_set1_ps(-87.3365447504f);
    const __m256 log2ef  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 exp_C1  = _mm256_set1_ps(0.693359375f);
    const __m256 exp_C2  = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p0      = _mm256_set1_ps(1.9875691500E-4f);
    const __m256 p1      = _mm256_set1_ps(1.3981999507E-3f);
    const __m256 p2      = _mm256_set1_ps(8.3334519073E-3f);
    const __m256 p3      = _mm256_set1_ps(4.1665795894E-2f);
    const __m256 p4      = _mm256_set1_ps(1.6666665459E-1f);
    const __m256 p5      = _mm256_set1_ps(5.0000001201E-1f);
    const __m256 one     = _mm256_set1_ps(1.0f);

    x = _mm256_min_ps(x, exp_hi);
    x = _mm256_max_ps(x, exp_lo);

    __m256 fx = _mm256_round_ps(
        _mm256_mul_ps(x, log2ef),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    __m256 f = _mm256_sub_ps(x, _mm256_mul_ps(fx, exp_C1));
    f = _mm256_sub_ps(f, _mm256_mul_ps(fx, exp_C2));

    __m256 y = _mm256_fmadd_ps(p0, f, p1);
    y = _mm256_fmadd_ps(y, f, p2);
    y = _mm256_fmadd_ps(y, f, p3);
    y = _mm256_fmadd_ps(y, f, p4);
    y = _mm256_fmadd_ps(y, f, p5);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(f, f), _mm256_add_ps(f, one));

    __m256i n = _mm256_cvtps_epi32(fx);
    n = _mm256_add_epi32(n, _mm256_set1_epi32(0x7f));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(n, 23)));
}
#endif

static void silu_mul_range(const float *gate, const float *up,
                           float *output, int size) {
#ifdef USE_AVX2
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vneg = _mm256_set1_ps(-1.0f);
    int i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 vg = _mm256_loadu_ps(gate + i);
        __m256 vu = _mm256_loadu_ps(up + i);
        __m256 vexp = fast_exp_avx2(_mm256_mul_ps(vg, vneg));
        __m256 vsig = _mm256_div_ps(vone, _mm256_add_ps(vone, vexp));
        _mm256_storeu_ps(output + i, _mm256_mul_ps(_mm256_mul_ps(vg, vsig), vu));
    }
    for (; i < size; i++) {
        float x = gate[i];
        output[i] = (x / (1.0f + expf(-x))) * up[i];
    }
#elif defined(USE_NEON)
    float32x4_t vone = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t vg = vld1q_f32(gate + i);
        float32x4_t vu = vld1q_f32(up + i);
        float e[4];
        e[0] = expf(-vgetq_lane_f32(vg, 0));
        e[1] = expf(-vgetq_lane_f32(vg, 1));
        e[2] = expf(-vgetq_lane_f32(vg, 2));
        e[3] = expf(-vgetq_lane_f32(vg, 3));
        float32x4_t vexp = vld1q_f32(e);
        float32x4_t vsilu = vdivq_f32(vg, vaddq_f32(vone, vexp));
        vst1q_f32(output + i, vmulq_f32(vsilu, vu));
    }
    for (; i < size; i++) {
        float x = gate[i];
        output[i] = (x / (1.0f + expf(-x))) * up[i];
    }
#else
    for (int i = 0; i < size; i++) {
        float x = gate[i];
        output[i] = (x / (1.0f + expf(-x))) * up[i];
    }
#endif
}

typedef struct {
    const float *gate;
    const float *up;
    float       *output;
    int          size;
} SiluMulTask;

static void silu_mul_pool_fn(void *arg, int thread_id, int num_threads) {
    SiluMulTask *t = (SiluMulTask *)arg;
    int chunk = (t->size + num_threads - 1) / num_threads;
    int start = thread_id * chunk;
    int end = start + chunk;
    if (end > t->size) end = t->size;
    if (start >= end) return;
    silu_mul_range(t->gate + start, t->up + start, t->output + start, end - start);
}

void silu_mul(
    const float *gate,
    const float *up,
    float       *output,
    int          size
) {
    if (!g_pool.active || size < 2048) {
        silu_mul_range(gate, up, output, size);
        return;
    }
    SiluMulTask task = { gate, up, output, size };
    pool_dispatch(silu_mul_pool_fn, &task);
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
#ifdef USE_AVX2
    int i = 0;
    for (; i + 8 <= size; i += 8) {
        _mm256_storeu_ps(c + i, _mm256_add_ps(_mm256_loadu_ps(a + i),
                                               _mm256_loadu_ps(b + i)));
    }
    for (; i < size; i++) c[i] = a[i] + b[i];
#elif defined(USE_NEON)
    int i = 0;
    for (; i + 4 <= size; i += 4) {
        vst1q_f32(c + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < size; i++) c[i] = a[i] + b[i];
#else
    for (int i = 0; i < size; i++) {
        c[i] = a[i] + b[i];
    }
#endif
}

void sigmoid_mul_inplace(
    float       *data,
    const float *gate,
    int          size
) {
#ifdef USE_AVX2
    /* Use exact expf() for bit-exact results, AVX2 for surrounding arithmetic */
    const __m256 vone = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= size; i += 8) {
        float e[8];
        e[0] = expf(-gate[i+0]); e[1] = expf(-gate[i+1]);
        e[2] = expf(-gate[i+2]); e[3] = expf(-gate[i+3]);
        e[4] = expf(-gate[i+4]); e[5] = expf(-gate[i+5]);
        e[6] = expf(-gate[i+6]); e[7] = expf(-gate[i+7]);
        __m256 vd = _mm256_loadu_ps(data + i);
        __m256 vexp = _mm256_loadu_ps(e);
        __m256 vsig = _mm256_div_ps(vone, _mm256_add_ps(vone, vexp));
        _mm256_storeu_ps(data + i, _mm256_mul_ps(vd, vsig));
    }
    for (; i < size; i++) {
        data[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }
#elif defined(USE_NEON)
    int i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t vd = vld1q_f32(data + i);
        float32x4_t vg = vld1q_f32(gate + i);
        float e[4];
        e[0] = expf(-vgetq_lane_f32(vg, 0));
        e[1] = expf(-vgetq_lane_f32(vg, 1));
        e[2] = expf(-vgetq_lane_f32(vg, 2));
        e[3] = expf(-vgetq_lane_f32(vg, 3));
        float32x4_t vexp = vld1q_f32(e);
        float32x4_t vsig = vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), vexp));
        vst1q_f32(data + i, vmulq_f32(vd, vsig));
    }
    for (; i < size; i++) {
        data[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }
#else
    for (int i = 0; i < size; i++) {
        data[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }
#endif
}

void bf16_to_float_vec(const uint16_t *src, float *dst, int n) {
#ifdef USE_NEON
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        uint16x4_t bf = vld1_u16(src + i);
        uint32x4_t f32 = vshll_n_u16(bf, 16);
        vst1q_u32((uint32_t *)(dst + i), f32);
    }
    for (; i < n; i++) {
        uint32_t f32 = (uint32_t)src[i] << 16;
        memcpy(&dst[i], &f32, 4);
    }
#else
    for (int i = 0; i < n; i++) {
        uint32_t f32 = (uint32_t)src[i] << 16;
        memcpy(&dst[i], &f32, 4);
    }
#endif
}

/* ============================================================================
 * Float vector helpers (SIMD-accelerated)
 * ============================================================================ */

float vec_dot_f32(const float *a, const float *b, int n) {
#ifdef USE_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                              _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    float sum = _mm_cvtss_f32(s4);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
#elif defined(USE_NEON)
    float32x4_t vacc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4)
        vacc = vfmaq_f32(vacc, vld1q_f32(a + i), vld1q_f32(b + i));
    float sum = vaddvq_f32(vacc);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
#endif
}

void vec_fma_f32(float *dst, const float *src, float alpha, int n) {
#ifdef USE_AVX2
    __m256 va = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 s = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, s, d));
    }
    for (; i < n; i++) dst[i] += alpha * src[i];
#elif defined(USE_NEON)
    float32x4_t va = vdupq_n_f32(alpha);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vld1q_f32(dst + i);
        vst1q_f32(dst + i, vfmaq_f32(d, va, vld1q_f32(src + i)));
    }
    for (; i < n; i++) dst[i] += alpha * src[i];
#else
    for (int i = 0; i < n; i++) dst[i] += alpha * src[i];
#endif
}

/* ============================================================================
 * RoPE
 * ============================================================================ */

/* Pre-computed inv_freq table (eliminates 92K powf calls per token) */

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
                        int rotary_dim, const float *inv_freq) {
    /* rotary_dim: how many dims to rotate (must be even).
     * For Qwen3.5: rotary_dim=64 out of head_dim=256.
     * Dims [0..rotary_dim) get rotated, [rotary_dim..head_dim) are untouched. */
    int half = rotary_dim / 2;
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

void rope_per_head(
    float       *data,
    const int   *position_ids,
    int          seq_len,
    int          head_dim,
    float        theta
) {
    rope_ensure_freqs(head_dim, theta);
    rope_apply(data, position_ids, seq_len, 1, head_dim, head_dim, g_rope_inv_freq);
}

void rope(
    float       *q,
    float       *k,
    const int   *position_ids,
    int          seq_len,
    int          num_heads,
    int          head_dim,
    float        theta,
    int          rotary_dim
) {
    int rdim = (rotary_dim > 0 && rotary_dim <= head_dim) ? rotary_dim : head_dim;
    rope_ensure_freqs(rdim, theta);
    rope_apply(q, position_ids, seq_len, num_heads, head_dim, rdim, g_rope_inv_freq);
    if (k != NULL) {
        rope_apply(k, position_ids, seq_len, num_heads, head_dim, rdim, g_rope_inv_freq);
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

/* Per-thread scores for multi-threaded attention (grow-only) */
typedef struct {
    const float *Q, *K, *V;
    float       *output;
    float       *scores_pool;
    int          q_seq_len, kv_seq_len;
    int          num_heads, num_kv_heads, head_dim;
    int          kv_groups;
    float        scale;
    int          base_pos;
} AttnTask;

static void attn_pool_fn(void *arg, int thread_id, int num_threads) {
    AttnTask *t = (AttnTask *)arg;
    int hpt = (t->num_heads + num_threads - 1) / num_threads;
    int h0  = thread_id * hpt;
    int h1  = h0 + hpt;
    if (h1 > t->num_heads) h1 = t->num_heads;
    if (h0 >= t->num_heads) return;

    float *scores = t->scores_pool + (size_t)thread_id * t->kv_seq_len;

    for (int i = 0; i < t->q_seq_len; i++) {
        for (int h = h0; h < h1; h++) {
            int kv_h = h / t->kv_groups;
            const float *q_ih = t->Q + i * t->num_heads * t->head_dim + h * t->head_dim;
            int q_global = t->base_pos + i;

            for (int j = 0; j <= q_global && j < t->kv_seq_len; j++) {
                const float *k_j = t->K + j * t->num_kv_heads * t->head_dim + kv_h * t->head_dim;
#ifdef USE_NEON
                float32x4_t vd = vdupq_n_f32(0.0f);
                int d = 0;
                for (; d + 4 <= t->head_dim; d += 4)
                    vd = vfmaq_f32(vd, vld1q_f32(q_ih + d), vld1q_f32(k_j + d));
                float dot = vaddvq_f32(vd);
                for (; d < t->head_dim; d++) dot += q_ih[d] * k_j[d];
#else
                float dot = 0.0f;
                for (int d = 0; d < t->head_dim; d++) dot += q_ih[d] * k_j[d];
#endif
                scores[j] = dot * t->scale;
            }

            for (int j = q_global + 1; j < t->kv_seq_len; j++)
                scores[j] = -1e9f;

            softmax_inplace(scores, t->kv_seq_len);

            float *out_ih = t->output + i * t->num_heads * t->head_dim + h * t->head_dim;
#ifdef USE_NEON
            {
                int d = 0;
                for (; d + 4 <= t->head_dim; d += 4)
                    vst1q_f32(out_ih + d, vdupq_n_f32(0.0f));
                for (; d < t->head_dim; d++) out_ih[d] = 0.0f;
            }
            for (int j = 0; j <= q_global && j < t->kv_seq_len; j++) {
                const float *v_j = t->V + j * t->num_kv_heads * t->head_dim + kv_h * t->head_dim;
                float32x4_t vs = vdupq_n_f32(scores[j]);
                int d = 0;
                for (; d + 4 <= t->head_dim; d += 4) {
                    float32x4_t vo = vld1q_f32(out_ih + d);
                    vst1q_f32(out_ih + d, vfmaq_f32(vo, vs, vld1q_f32(v_j + d)));
                }
                for (; d < t->head_dim; d++) out_ih[d] += scores[j] * v_j[d];
            }
#else
            for (int d = 0; d < t->head_dim; d++) out_ih[d] = 0.0f;
            for (int j = 0; j <= q_global && j < t->kv_seq_len; j++) {
                const float *v_j = t->V + j * t->num_kv_heads * t->head_dim + kv_h * t->head_dim;
                float a = scores[j];
                for (int d = 0; d < t->head_dim; d++) out_ih[d] += a * v_j[d];
            }
#endif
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

    int nth = g_pool.active ? g_pool.num_threads + 1 : 1;  /* +1 for main thread */
    if (kv_seq_len > s_attn_cap || nth > s_attn_nth) {
        free(s_attn_scores);
        s_attn_cap = kv_seq_len;
        s_attn_nth = nth;
        size_t total_bytes = (size_t)nth * kv_seq_len * sizeof(float);
        if (total_bytes / sizeof(float) != (size_t)nth * kv_seq_len)
            return;
        s_attn_scores = (float *)malloc(total_bytes);
    }
    int base_pos = kv_seq_len - q_seq_len;

    AttnTask task;
    task.Q = Q; task.K = K; task.V = V;
    task.output = output;
    task.scores_pool = s_attn_scores;
    task.q_seq_len = q_seq_len;
    task.kv_seq_len = kv_seq_len;
    task.num_heads = num_heads;
    task.num_kv_heads = num_kv_heads;
    task.head_dim = head_dim;
    task.kv_groups = kv_groups;
    task.scale = scale;
    task.base_pos = base_pos;

    pool_dispatch(attn_pool_fn, &task);
}

/* ============================================================================
 * Real OpenCL GPU path (dynamic dlopen, works on Redmi Note 13 Pro 5G Mali-G610)
 * ============================================================================ */
static cl_device_id g_cl_device = NULL;

int ops_opencl_init(void) {
    if (g_use_gpu) return 0;
    if (ocl_load() != 0) return -1;

    cl_int err = 0;
    cl_platform_id plats[4]; cl_uint nplat = 0;
    if (clGetPlatformIDs(4, plats, &nplat) != CL_SUCCESS || nplat == 0) {
        fprintf(stderr, "OpenCL: no platforms\n"); return -1;
    }
    cl_device_id devs[4]; cl_uint ndev = 0;
    for (cl_uint p = 0; p < nplat; p++) {
        if (clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 4, devs, &ndev) == CL_SUCCESS && ndev > 0) {
            g_cl_device = devs[0]; break;
        }
    }
    if (!g_cl_device) { fprintf(stderr, "OpenCL: no GPU device (Mali?)\n"); return -1; }

    g_cl_ctx = clCreateContext(NULL, 1, &g_cl_device, NULL, NULL, &err);
    if (err != CL_SUCCESS || !g_cl_ctx) { fprintf(stderr, "OpenCL: ctx fail %d\n", err); return -1; }

    g_cl_queue = clCreateCommandQueue(g_cl_ctx, g_cl_device, 0, &err);
    if (err != CL_SUCCESS) { fprintf(stderr, "OpenCL: queue fail\n"); return -1; }

    const char* src = g_cl_kernel_src;
    g_cl_prog = clCreateProgramWithSource(g_cl_ctx, 1, &src, NULL, &err);
    if (err != CL_SUCCESS) return -1;

    err = clBuildProgram(g_cl_prog, 1, &g_cl_device, "-cl-fast-relaxed-math -cl-mad-enable", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[2048]; size_t logsz;
        clGetProgramBuildInfo(g_cl_prog, g_cl_device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, &logsz);
        fprintf(stderr, "OpenCL build log: %s\n", log);
        return -1;
    }
    g_cl_matmul = clCreateKernel(g_cl_prog, "ternary_matmul", &err);
    if (err != CL_SUCCESS) return -1;

    g_use_gpu = 1;
    fprintf(stderr, "OpenCL GPU accel ENABLED (Mali-G610 on Dimensity 7200)\n");
    return 0;
}

void ops_opencl_shutdown(void) {
    if (g_cl_input_buf) { clReleaseMemObject(g_cl_input_buf); g_cl_input_buf = NULL; }
    if (g_cl_output_buf) { clReleaseMemObject(g_cl_output_buf); g_cl_output_buf = NULL; }
    g_cl_input_cap = g_cl_output_cap = 0;
    if (g_cl_matmul) clReleaseKernel(g_cl_matmul);
    if (g_cl_prog) clReleaseProgram(g_cl_prog);
    if (g_cl_queue) clReleaseCommandQueue(g_cl_queue);
    if (g_cl_ctx) clReleaseContext(g_cl_ctx);
    if (g_ocl) dlclose(g_ocl);
    g_use_gpu = 0;
}

/* Global packing flag: set by model_load when base-5 format detected */
static int g_packing_base5 = 0;
void ops_set_packing_base5(int flag) { g_packing_base5 = flag; }

static _Atomic int g_2bit_calls = 0;
static _Atomic int g_b5_calls = 0;
static void __attribute__((destructor)) print_matmul_stats(void) {
    int b5 = atomic_load(&g_b5_calls);
    int b2 = atomic_load(&g_2bit_calls);
    if (b5 || b2) fprintf(stderr, "[MATMUL STATS] base5=%d  2bit=%d\n", b5, b2);
}

int ternary_matmul_cl(const float *input, const uint8_t *weight_packed, float scale,
                      const float *group_scale, int num_groups,
                      float *output, int M, int K, int N) {
    /* Base-5 format: always CPU (no GPU kernel yet) */
    if (g_packing_base5) {
        atomic_fetch_add(&g_b5_calls, 1);
        ternary_matmul_base5(input, weight_packed, scale, output, M, K, N);
        return 0;
    }
    /* GPU only for decode (M=1); batch/prefill uses CPU thread pool */
    atomic_fetch_add(&g_2bit_calls, 1);
    if (!g_use_gpu || M != 1) {
        ternary_matmul(input, weight_packed, scale, group_scale, num_groups,
                       output, M, K, N);
        return 0;
    }
    cl_int err = 0;
    int quarter = N / 4;
    size_t w_bytes = (size_t)quarter * K;
    cl_mem cl_w = NULL;

    /* Grow-only persistent input buffer */
    if (K > g_cl_input_cap) {
        if (g_cl_input_buf) { clReleaseMemObject(g_cl_input_buf); g_cl_input_buf = NULL; }
        g_cl_input_buf = clCreateBuffer(g_cl_ctx, CL_MEM_READ_ONLY, K * sizeof(float), NULL, &err);
        if (err != CL_SUCCESS) { g_cl_input_buf = NULL; g_cl_input_cap = 0; goto cpu_fallback; }
        g_cl_input_cap = K;
    }
    /* Grow-only persistent output buffer */
    if (N > g_cl_output_cap) {
        if (g_cl_output_buf) { clReleaseMemObject(g_cl_output_buf); g_cl_output_buf = NULL; }
        g_cl_output_buf = clCreateBuffer(g_cl_ctx, CL_MEM_WRITE_ONLY, N * sizeof(float), NULL, &err);
        if (err != CL_SUCCESS) { g_cl_output_buf = NULL; g_cl_output_cap = 0; goto cpu_fallback; }
        g_cl_output_cap = N;
    }

    /* Weight buffer: CL_MEM_USE_HOST_PTR avoids copy on UMA (shared memory) */
    cl_w = clCreateBuffer(g_cl_ctx, CL_MEM_READ_ONLY | 0x8 /*CL_MEM_USE_HOST_PTR*/,
                                  w_bytes, (void*)weight_packed, &err);
    if (err != CL_SUCCESS) goto cpu_fallback;

    /* Upload input (small: 4096 floats = 16 KB) */
    clEnqueueWriteBuffer(g_cl_queue, g_cl_input_buf, 0, 0, K * sizeof(float), input, 0, NULL, NULL);

    /* GPU kernel uses wscale = weight_scale for dequantization */
    float wscale = scale;
    clSetKernelArg(g_cl_matmul, 0, sizeof(cl_mem), &g_cl_input_buf);
    clSetKernelArg(g_cl_matmul, 1, sizeof(cl_mem), &cl_w);
    clSetKernelArg(g_cl_matmul, 2, sizeof(float), &wscale);
    clSetKernelArg(g_cl_matmul, 3, sizeof(cl_mem), &g_cl_output_buf);
    clSetKernelArg(g_cl_matmul, 4, sizeof(int), &K);
    clSetKernelArg(g_cl_matmul, 5, sizeof(int), &quarter);

    size_t global = (size_t)quarter;
    clEnqueueNDRangeKernel(g_cl_queue, g_cl_matmul, 1, NULL, &global, NULL, 0, NULL, NULL);
    clEnqueueReadBuffer(g_cl_queue, g_cl_output_buf, CL_TRUE, 0, N * sizeof(float), output, 0, NULL, NULL);

    clReleaseMemObject(cl_w);
    return 0;

cpu_fallback:
    ternary_matmul(input, weight_packed, scale, group_scale, num_groups, output, 1, K, N);
    return 0;
}

/* ============================================================================
 * Gated DeltaNet: pre-allocated scratch buffers (avoids malloc/free per call)
 * ============================================================================ */

static int s_gdn_cap_seq = 0;

static int gdn_bufs_ensure(int seq_len, int qkv_dim, int hidden_size, int num_heads) {
    if (seq_len <= s_gdn_cap_seq && qkv_dim <= s_gdn.cap_qkv &&
        hidden_size <= s_gdn.cap_hidden && num_heads <= s_gdn.cap_heads) return 0;
    int S = seq_len > s_gdn_cap_seq ? seq_len : s_gdn_cap_seq;
    int Q = qkv_dim > s_gdn.cap_qkv ? qkv_dim : s_gdn.cap_qkv;
    int H = hidden_size > s_gdn.cap_hidden ? hidden_size : s_gdn.cap_hidden;
    int N = num_heads > s_gdn.cap_heads ? num_heads : s_gdn.cap_heads;
    free(s_gdn.qkv); free(s_gdn.z_buf);
    free(s_gdn.a_buf); free(s_gdn.b_buf); free(s_gdn.tmp); free(s_gdn.conv);
    s_gdn.qkv   = (float *)malloc((size_t)S * Q * sizeof(float));
    s_gdn.z_buf = (float *)malloc((size_t)S * H * sizeof(float));
    s_gdn.a_buf = (float *)malloc((size_t)S * N * sizeof(float));
    s_gdn.b_buf = (float *)malloc((size_t)S * N * sizeof(float));
    s_gdn.tmp   = (float *)malloc((size_t)H * sizeof(float));
    s_gdn.conv  = (float *)malloc((size_t)S * Q * sizeof(float));
    if (!s_gdn.qkv || !s_gdn.z_buf || !s_gdn.a_buf || !s_gdn.b_buf || !s_gdn.tmp || !s_gdn.conv)
        return -1;
    s_gdn_cap_seq = S; s_gdn.cap_qkv = Q;
    s_gdn.cap_hidden = H; s_gdn.cap_heads = N;
    return 0;
}

/* ============================================================================
 * Gated DeltaNet: threaded per-head recurrence
 * ============================================================================ */

typedef struct {
    struct GatedDeltaNetLayer *gdn;
    const float *q_s, *k_s, *v_s;
    const float *a_buf, *b_buf;
    float *out_s;
    int H, KH, D, state_stride;
} GDNRecurTask;

static void gdn_recur_pool_fn(void *arg, int tid, int nthreads) {
    GDNRecurTask *t = arg;
    int per_thread = (t->H + nthreads - 1) / nthreads;
    int h_start = tid * per_thread;
    int h_end = h_start + per_thread;
    if (h_end > t->H) h_end = t->H;
    int D = t->D;

    for (int h = h_start; h < h_end; h++) {
        int ki = h * t->KH / t->H;
        float alog = t->gdn->A_log[h];
        float dtb  = t->gdn->dt_bias[h];
        float at   = t->a_buf[h];
        float bt   = t->b_buf[h];
        float sp = logf(1.0f + expf(at + dtb));
        float g = expf(-expf(alog) * sp);
        float beta = 1.0f / (1.0f + expf(-bt));

        float *S  = t->gdn->state + h * t->state_stride;
        const float *kp = t->k_s + ki * D;
        const float *vh = t->v_s + h * D;
        const float *qh = t->q_s + ki * D;

        /* State decay: S *= g */
#ifdef USE_AVX2
        {
            __m256 vg = _mm256_set1_ps(g);
            int i = 0;
            for (; i + 8 <= t->state_stride; i += 8) {
                __m256 vs = _mm256_loadu_ps(S + i);
                _mm256_storeu_ps(S + i, _mm256_mul_ps(vs, vg));
            }
            for (; i < t->state_stride; i++) S[i] *= g;
        }
#elif defined(USE_NEON)
        {
            float32x4_t vg = vdupq_n_f32(g);
            int i = 0;
            for (; i + 4 <= t->state_stride; i += 4) {
                float32x4_t vs = vld1q_f32(S + i);
                vst1q_f32(S + i, vmulq_f32(vs, vg));
            }
            for (; i < t->state_stride; i++) S[i] *= g;
        }
#else
        for (int i = 0; i < t->state_stride; i++) S[i] *= g;
#endif

        /* kv_mem = S @ k (matrix-vector: each row of S dot k) */
        float kv_mem[256];
#ifdef USE_AVX2
        for (int i = 0; i < D; i++) {
            const float *Si = S + i * D;
            __m256 vsum = _mm256_setzero_ps();
            int j = 0;
            for (; j + 8 <= D; j += 8) {
                vsum = _mm256_fmadd_ps(_mm256_loadu_ps(Si + j),
                                       _mm256_loadu_ps(kp + j), vsum);
            }
            __m128 hi = _mm256_extractf128_ps(vsum, 1);
            __m128 lo = _mm256_castps256_ps128(vsum);
            __m128 s4 = _mm_add_ps(hi, lo);
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
            float sum = _mm_cvtss_f32(s4);
            for (; j < D; j++) sum += Si[j] * kp[j];
            kv_mem[i] = sum;
        }
#elif defined(USE_NEON)
        for (int i = 0; i < D; i++) {
            const float *Si = S + i * D;
            float32x4_t vsum = vdupq_n_f32(0.0f);
            int j = 0;
            for (; j + 4 <= D; j += 4)
                vsum = vmlaq_f32(vsum, vld1q_f32(Si + j), vld1q_f32(kp + j));
            kv_mem[i] = vaddvq_f32(vsum);
            for (; j < D; j++) kv_mem[i] += Si[j] * kp[j];
        }
#else
        for (int i = 0; i < D; i++) {
            float sum = 0.0f;
            for (int j = 0; j < D; j++) sum += S[i * D + j] * kp[j];
            kv_mem[i] = sum;
        }
#endif

        /* State update: S += outer(k*beta, v - kv_mem) */
#ifdef USE_AVX2
        {
            __m256 vkvm[32]; /* D/8 vectors for (v - kv_mem), max D=256 */
            int j = 0;
            for (; j + 8 <= D; j += 8) {
                vkvm[j / 8] = _mm256_sub_ps(_mm256_loadu_ps(vh + j),
                                             _mm256_loadu_ps(kv_mem + j));
            }
            __m256 vbeta = _mm256_set1_ps(beta);
            for (int i = 0; i < D; i++) {
                __m256 vds = _mm256_mul_ps(_mm256_set1_ps(kp[i]), vbeta);
                float *Si = S + i * D;
                int jj = 0;
                for (; jj + 8 <= D; jj += 8) {
                    __m256 vs = _mm256_loadu_ps(Si + jj);
                    _mm256_storeu_ps(Si + jj, _mm256_fmadd_ps(vds, vkvm[jj / 8], vs));
                }
                float ds_s = kp[i] * beta;
                for (; jj < D; jj++) Si[jj] += ds_s * (vh[jj] - kv_mem[jj]);
            }
        }
#elif defined(USE_NEON)
        {
            float diff_buf[256];
            int j = 0;
            for (; j + 4 <= D; j += 4) {
                vst1q_f32(diff_buf + j,
                    vsubq_f32(vld1q_f32(vh + j), vld1q_f32(kv_mem + j)));
            }
            for (; j < D; j++) diff_buf[j] = vh[j] - kv_mem[j];
            for (int i = 0; i < D; i++) {
                float32x4_t vds = vdupq_n_f32(kp[i] * beta);
                float *Si = S + i * D;
                int jj = 0;
                for (; jj + 4 <= D; jj += 4) {
                    vst1q_f32(Si + jj,
                        vmlaq_f32(vld1q_f32(Si + jj), vds, vld1q_f32(diff_buf + jj)));
                }
                float ds_s = kp[i] * beta;
                for (; jj < D; jj++) Si[jj] += ds_s * diff_buf[jj];
            }
        }
#else
        for (int i = 0; i < D; i++) {
            float ds = kp[i] * beta;
            for (int j = 0; j < D; j++) {
                S[i * D + j] += ds * (vh[j] - kv_mem[j]);
            }
        }
#endif

        /* Output: o = (q^T @ S) / sqrt(D) -- row-wise accumulation (cache-friendly) */
        float *oh = t->out_s + h * D;
        float inv_sqrt_d = 1.0f / sqrtf((float)D);
#ifdef USE_AVX2
        {
            /* Zero output */
            int j = 0;
            for (; j + 8 <= D; j += 8)
                _mm256_storeu_ps(oh + j, _mm256_setzero_ps());
            for (; j < D; j++) oh[j] = 0.0f;
            /* Accumulate: oh += q[i] * S[i,:] */
            for (int i = 0; i < D; i++) {
                __m256 vqi = _mm256_set1_ps(qh[i]);
                const float *Si = S + i * D;
                j = 0;
                for (; j + 8 <= D; j += 8) {
                    __m256 vo = _mm256_loadu_ps(oh + j);
                    _mm256_storeu_ps(oh + j, _mm256_fmadd_ps(vqi, _mm256_loadu_ps(Si + j), vo));
                }
                for (; j < D; j++) oh[j] += qh[i] * Si[j];
            }
            /* Scale by inv_sqrt_d */
            __m256 vscale = _mm256_set1_ps(inv_sqrt_d);
            j = 0;
            for (; j + 8 <= D; j += 8) {
                _mm256_storeu_ps(oh + j, _mm256_mul_ps(_mm256_loadu_ps(oh + j), vscale));
            }
            for (; j < D; j++) oh[j] *= inv_sqrt_d;
        }
#elif defined(USE_NEON)
        {
            int j = 0;
            for (; j + 4 <= D; j += 4)
                vst1q_f32(oh + j, vdupq_n_f32(0.0f));
            for (; j < D; j++) oh[j] = 0.0f;
            for (int i = 0; i < D; i++) {
                float32x4_t vqi = vdupq_n_f32(qh[i]);
                const float *Si = S + i * D;
                j = 0;
                for (; j + 4 <= D; j += 4) {
                    vst1q_f32(oh + j,
                        vmlaq_f32(vld1q_f32(oh + j), vqi, vld1q_f32(Si + j)));
                }
                for (; j < D; j++) oh[j] += qh[i] * Si[j];
            }
            float32x4_t vscale = vdupq_n_f32(inv_sqrt_d);
            j = 0;
            for (; j + 4 <= D; j += 4)
                vst1q_f32(oh + j, vmulq_f32(vld1q_f32(oh + j), vscale));
            for (; j < D; j++) oh[j] *= inv_sqrt_d;
        }
#else
        memset(oh, 0, D * sizeof(float));
        for (int i = 0; i < D; i++) {
            float qi = qh[i];
            for (int j = 0; j < D; j++) oh[j] += qi * S[i * D + j];
        }
        for (int j = 0; j < D; j++) oh[j] *= inv_sqrt_d;
#endif

        if (t->gdn->norm.weight) {
            rms_norm_inplace(oh, t->gdn->norm.weight, D, 1e-6f);
        }
    }
}

/* ============================================================================
 * Gated DeltaNet (linear_attention) recurrent kernel
 * ============================================================================
 * Qwen3.5-2B hybrid architecture: 18 GDN layers + 6 full attention layers.
 * GDN uses recurrent state (D x D matrix per head) for O(1) per-token decode.
 *
 * Pipeline per token:
 *   1. Pre-norm (RMSNorm, dim=hidden_size on input_layernorm — done by caller)
 *   2. in_proj_qkv: hidden -> 3*hidden (Q, K, V combined)
 *   3. conv1d: depthwise [channels, 1, 4] on QKV (short-range context)
 *   4. Split QKV, L2-normalize Q and K per head
 *   5. in_proj_a -> alpha (decay), in_proj_b -> beta (update gate)
 *   6. in_proj_z -> z (output gate)
 *   7. Recurrent state update: S = g*S + outer(k, beta*(v - S@k))
 *   8. Output: o = (q^T @ S) / sqrt(D)
 *   9. z-gate: o = o * sigmoid(z)
 *  10. out_proj: hidden -> hidden
 */
void gated_delta_net_reset_state(GatedDeltaNetLayer *gdn) {
    if (gdn && gdn->state) {
        memset(gdn->state, 0, (size_t)gdn->state_size * sizeof(float));
    }
}

/* Helper: ternary or bf16 matmul dispatch based on PackedLinear dtype */
static void gdn_matmul(const float *input, const PackedLinear *pl,
                        float *output, int M, int K, int N) {
    if (pl->dtype == 0) {
        /* Packed ternary uint8 — dispatch via ternary_matmul_cl
         * which selects base-5 or 2-bit decode based on g_packing_base5 */
        ternary_matmul_cl(input, pl->weight, pl->scale,
                         pl->group_scale, pl->num_groups, output, M, K, N);
    } else {
        /* bf16 or f32 fallback: naive matmul (slow but correct) */
        const uint16_t *w_bf16 = (const uint16_t *)pl->weight;
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    float w;
                    if (pl->dtype == 1) { /* bf16 */
                        uint32_t f32 = (uint32_t)w_bf16[n * K + k] << 16;
                        memcpy(&w, &f32, 4);
                    } else { /* f32 */
                        w = ((const float *)pl->weight)[n * K + k];
                    }
                    sum += input[m * K + k] * w;
                }
                output[m * N + n] = sum;
            }
        }
    }
}

int gated_delta_net_forward(const float *x, struct GatedDeltaNetLayer *gdn,
                            float *out, int seq_len, int hidden_size) {
    if (!x || !gdn || !out || seq_len <= 0 || hidden_size <= 0) return -1;
    if (!gdn->in_proj_qkv.weight || !gdn->out_proj.weight) {
        memcpy(out, x, (size_t)seq_len * hidden_size * sizeof(float));
        return 0;
    }

    int H   = gdn->num_heads;
    int KH  = gdn->num_key_heads;
    int D   = gdn->head_dim;
    int Q_dim = KH * D;
    int K_dim = KH * D;
    int V_dim = H * D;
    int qkv_dim = Q_dim + K_dim + V_dim;
    int state_stride = D * D;

    /* Use pre-allocated scratch */
    if (gdn_bufs_ensure(seq_len, qkv_dim, hidden_size, H) != 0) return -1;
    float *qkv   = s_gdn.qkv;
    float *z_buf = s_gdn.z_buf;
    float *a_buf = s_gdn.a_buf;
    float *b_buf = s_gdn.b_buf;
    float *tmp   = s_gdn.tmp;

    /* x is already normed by caller (input_layernorm in forward.c) */

    /* in_proj_qkv: [hidden] -> [qkv_dim] */
    gdn_matmul(x, &gdn->in_proj_qkv, qkv, seq_len, hidden_size, qkv_dim);

    /* conv1d (prefill only, decode seq_len=1 skips) */
    if (gdn->conv1d_weight && gdn->conv_kernel_size > 0 && seq_len > 1) {
        int K_conv = gdn->conv_kernel_size;
        float *conv_out = s_gdn.conv;
        for (int ch = 0; ch < qkv_dim; ch++) {
            const float *w = gdn->conv1d_weight + ch * K_conv;
            for (int t = 0; t < seq_len; t++) {
                float sum = 0.0f;
                for (int k = 0; k < K_conv; k++) {
                    int src_t = t - k;
                    if (src_t >= 0) sum += qkv[src_t * qkv_dim + ch] * w[k];
                }
                conv_out[t * qkv_dim + ch] = sum;
            }
        }
        memcpy(qkv, conv_out, (size_t)seq_len * qkv_dim * sizeof(float));
    }

    /* in_proj_z: [hidden] -> [hidden] (output gate) */
    gdn_matmul(x, &gdn->in_proj_z, z_buf, seq_len, hidden_size, hidden_size);

    /* in_proj_a, in_proj_b: [hidden] -> [num_heads] */
    gdn_matmul(x, &gdn->in_proj_a, a_buf, seq_len, hidden_size, H);
    gdn_matmul(x, &gdn->in_proj_b, b_buf, seq_len, hidden_size, H);

    /* Per-token recurrent processing */
    for (int s = 0; s < seq_len; s++) {
        float *q_s = qkv + s * qkv_dim;
        float *k_s = q_s + Q_dim;
        float *v_s = k_s + K_dim;
        float *out_s = out + s * hidden_size;

        /* L2 normalize Q and K per KEY head */
        for (int kh = 0; kh < KH; kh++) {
            float *qh = q_s + kh * D;
            float *kp = k_s + kh * D;
            float nq = 0.0f, nk = 0.0f;
            for (int d = 0; d < D; d++) { nq += qh[d] * qh[d]; nk += kp[d] * kp[d]; }
            nq = 1.0f / sqrtf(nq + 1e-8f);
            nk = 1.0f / sqrtf(nk + 1e-8f);
            for (int d = 0; d < D; d++) { qh[d] *= nq; kp[d] *= nk; }
        }

        /* Threaded recurrence: dispatch heads to pool */
        GDNRecurTask rtask;
        rtask.gdn = gdn;
        rtask.q_s = q_s; rtask.k_s = k_s; rtask.v_s = v_s;
        rtask.a_buf = a_buf + s * H; rtask.b_buf = b_buf + s * H;
        rtask.out_s = out_s;
        rtask.H = H; rtask.KH = KH; rtask.D = D;
        rtask.state_stride = state_stride;
        pool_dispatch(gdn_recur_pool_fn, &rtask);

        /* z-gate: output = recurrence_output * sigmoid(z) */
        const float *z_s = z_buf + s * hidden_size;
        sigmoid_mul_inplace(out_s, z_s, hidden_size);

        /* out_proj: [hidden] -> [hidden] */
        gdn_matmul(out_s, &gdn->out_proj, tmp, 1, hidden_size, hidden_size);
        memcpy(out_s, tmp, (size_t)hidden_size * sizeof(float));
    }

    return 0;
}

