/*
 * ops.h -- UmAI C inference engine
 *
 * Core mathematical operations — all with explicit size parameters.
 * No struct dependencies. In-place or output-buffer variants.
 */

#ifndef OPS_H
#define OPS_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* Thread pool init/shutdown (call once at program start/end) */
void ops_thread_pool_init(int num_threads);
void ops_thread_pool_shutdown(void);

/* All ops run in full f32 precision. No bf16 truncation in inference. */

/* ============================================================================
 * RMSNorm
 * ============================================================================
 * output[i] = (input[i] / sqrt(mean(input^2) + eps)) * weight[i]
 */

void rms_norm(
    const float *input,
    const float *weight,
    float       *output,
    int          size,
    float        eps
);

/* In-place variant */
void rms_norm_inplace(
    float *data,
    const float *weight,
    int    size,
    float  eps
);

/* ============================================================================
 * Ternary MatMul
 * ============================================================================
 * output = (input @ ternary(weight_packed)) * scale
 *
 * weight_packed: (out_features/4, in_features) uint8
 *   Each byte encodes 4 ternary values {-1, 0, +1}
 *   Bit pair (b1,b0): 00→-1, 01→0, 10→+1
 *
 * input:  (M, in_features) float
 * output: (M, out_features) float
 */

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
);

/* Base-5 ternary matmul: 5 values per byte, LUT decode.
 *
 * weight_packed: 1D uint8 array, length = N * ceil(K/5)
 *   Row-major: row i starts at offset i * packed_K
 *   Each byte encodes 5 consecutive ternary values via base-3:
 *     byte = v0 + v1*3 + v2*9 + v3*27 + v4*81
 *
 * Must call base5_init_lut() once before first use.
 */
void ternary_matmul_base5(
    const float   *input,         /* (M, K) */
    const uint8_t *weight_packed, /* (N * packed_K) flat */
    float          scale,
    float         *output,        /* (M, N) */
    int            M,
    int            K,
    int            N
);

/* ============================================================================
 * Rotary Position Embedding (RoPE)
 * ============================================================================
 * Applies rotation to query/key tensors.
 *
 * input: (seq_len, num_heads, head_dim) or (seq_len, head_dim) per head
 * position_ids: (seq_len) int
 * theta: rope_theta (e.g. 1000000.0)
 * head_dim must be even
 */

void rope(
    float       *q,             /* (seq_len, num_heads * head_dim) — in-place */
    float       *k,             /* (seq_len, num_kv_heads * head_dim) — in-place, can be NULL */
    const int   *position_ids,  /* (seq_len) */
    int          seq_len,
    int          num_heads,     /* for Q (or num_kv_heads for K) */
    int          head_dim,
    float        theta,
    int          rotary_dim     /* dims to rotate (0 = all). Qwen3.5: head_dim*0.25=64 */
);

/* Per-head variant (for GQA: q has more heads than k) */
void rope_per_head(
    float       *data,          /* (seq_len, head_dim) */
    const int   *position_ids,  /* (seq_len) */
    int          seq_len,
    int          head_dim,
    float        theta
);

/* ============================================================================
 * Softmax
 * ============================================================================
 * output[i] = exp(input[i] - max) / sum(exp(input - max))
 */

void softmax(
    const float *input,
    float       *output,
    int          size
);

/* In-place */
void softmax_inplace(
    float *data,
    int    size
);

/* Softmax over last dim of 2D tensor: (rows, cols) */
void softmax_2d(
    float *data,  /* (rows, cols) — in-place */
    int    rows,
    int    cols
);

/* ============================================================================
 * SiLU (Swish)
 * ============================================================================
 * output[i] = input[i] * sigmoid(input[i])
 *           = input[i] / (1 + exp(-input[i]))
 */

void silu(
    const float *input,
    float       *output,
    int          size
);

/* In-place */
void silu_inplace(
    float *data,
    int    size
);

/* Fused SiLU(gate) * up in a single pass (saves one loop over intermediate_size) */
void silu_mul(
    const float *gate,
    const float *up,
    float       *output,
    int          size
);

/* ============================================================================
 * Element-wise operations
 * ============================================================================ */

void elemwise_mul(
    const float *a,
    const float *b,
    float       *c,
    int          size
);

void elemwise_add(
    const float *a,
    const float *b,
    float       *c,
    int          size
);

/* Sigmoid-gated multiply: data[i] *= sigmoid(gate[i]) */
void sigmoid_mul_inplace(
    float       *data,
    const float *gate,
    int          size
);

/* BF16 -> float vector conversion (NEON-accelerated on AArch64) */
void bf16_to_float_vec(const uint16_t *src, float *dst, int n);

/* SIMD-accelerated float dot product: sum(a[i]*b[i]) */
float vec_dot_f32(const float *a, const float *b, int n);

/* SIMD-accelerated fused multiply-add: dst[i] += alpha * src[i] */
void vec_fma_f32(float *dst, const float *src, float alpha, int n);

/* ============================================================================
 * Reshape / Transpose helpers
 * ============================================================================
 * For attention: (seq, heads, head_dim) <-> (seq, hidden)
 */

void reshape_3d_to_2d(
    const float *input,   /* (seq, heads, head_dim) */
    float       *output,  /* (seq, hidden) — hidden = heads * head_dim */
    int          seq_len,
    int          heads,
    int          head_dim
);

void reshape_2d_to_3d(
    const float *input,   /* (seq, hidden) */
    float       *output,  /* (seq, heads, head_dim) */
    int          seq_len,
    int          heads,
    int          head_dim
);

/* Transpose (seq, heads, head_dim) -> (heads, seq, head_dim) for attention */
void transpose_0213(
    const float *input,   /* (seq, heads, head_dim) */
    float       *output,  /* (heads, seq, head_dim) */
    int          seq_len,
    int          heads,
    int          head_dim
);

/* ============================================================================
 * GQA Attention (Grouped Query Attention)
 * ============================================================================
 * Q: (seq, num_heads, head_dim)
 * K/V: (seq, num_kv_heads, head_dim) — repeated num_heads/num_kv_heads times
 * Output: (seq, num_heads, head_dim)
 */

void gqa_attention(
    const float *Q,              /* (seq, num_heads, head_dim) */
    const float *K,              /* (seq, num_kv_heads, head_dim) */
    const float *V,              /* (seq, num_kv_heads, head_dim) */
    float       *output,         /* (seq, num_heads, head_dim) */
    int          seq_len,
    int          num_heads,
    int          num_kv_heads,
    int          head_dim
);

/* With causal mask */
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
);

/* BF16 matmul: output = input_f32 @ weight_bf16^T (for non-quantized layers) */
void matmul_bf16(
    const float    *input,   /* (M, K) */
    const uint16_t *weight,  /* (N, K) bf16 */
    float          *output,  /* (M, N) */
    int             M,
    int             K,
    int             N
);

/* Global packing format flag (set once at model load) */
void ops_set_packing_base5(int flag);

/* OpenCL GPU acceleration (Mali-G610 MC4 on Dimensity 7200 Ultra for Redmi Note 13 Pro 5G) */
int  ops_opencl_init(void);
void ops_opencl_shutdown(void);
int  ternary_matmul_cl(
    const float   *input,
    const uint8_t *weight_packed,
    float          scale,
    const float   *group_scale,   /* [N, num_groups] or NULL */
    int            num_groups,    /* K/group_size, 0=per-tensor */
    float         *output,
    int            M,
    int            K,
    int            N
);

/* Gated DeltaNet (linear_attention) recurrent kernel */
typedef struct GatedDeltaNetLayer GatedDeltaNetLayer; /* forward declaration */
void gated_delta_net_reset_state(GatedDeltaNetLayer *gdn);
int  gated_delta_net_forward(const float *x, GatedDeltaNetLayer *gdn,
                             float *out, int seq_len, int hidden_size);

#endif /* OPS_H */
