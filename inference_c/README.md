# GwenBitNet C Inference Engine

Qwen3.5 ternary (1.58-bit) modeller icin sifirdan yazilmis pure C inference engine. Harici bagimliligi yok -- sadece libc, libm, pthreads.

## Desteklenen Modeller

| Model | Preset | Katman | Hidden | Decode | RAM |
|-------|--------|--------|--------|--------|-----|
| Qwen3.5-2B | `--preset 2b` (default) | 24 (18 GDN + 6 full attn) | 2048 | ~65 tok/s | 521 MB |
| Qwen3.5-9B | `--preset 9b` | 32 (24 GDN + 8 full attn) | 4096 | ~17 tok/s | 2.0 GB |

*i9-13900H, DDR5-4800, 6 threads, AVX2*

## Build

```bash
# Linux (AVX2)
make NUM_THREADS=6

# Benchmark tool
make bench NUM_THREADS=6

# Android ARM64 (Dimensity 7200 / Snapdragon 8 Gen)
make android NDK=/path/to/ndk NUM_THREADS=6

# Android eski telefon (pre-2019, SDOT yok)
make android-compat NDK=/path/to/ndk NUM_THREADS=6
```

## Kullanim

### Benchmark

```bash
# 2B
./bench --model ../../Qwen3.5-2B/model_ternary.safetensors \
        --tokenizer ../../Qwen3.5-2B/tokenizer.bin \
        --tokens 300

# 9B
./bench --model ../../Qwen3.5-9B/model_ternary.safetensors \
        --tokenizer ../../Qwen3.5-9B/tokenizer.bin \
        --preset 9b --tokens 300
```

### Chat Modu

```bash
./gwen --model ../../Qwen3.5-9B/model_ternary.safetensors \
       --tokenizer ../../Qwen3.5-9B/tokenizer.bin \
       --preset 9b --chat --max-tokens 2048
```

### Think Modu (Reasoning)

```bash
./gwen --model ../../Qwen3.5-9B/model_ternary.safetensors \
       --tokenizer ../../Qwen3.5-9B/tokenizer.bin \
       --preset 9b --chat --think --max-tokens 2048
```

Think modu aktifken model `<think>...</think>` blogu icinde dusunce zinciri uretir, sonra cevap verir. Think icerigi stderr'e yazilir.

### Tek Prompt

```bash
./gwen --model ../../Qwen3.5-9B/model_ternary.safetensors \
       --tokenizer ../../Qwen3.5-9B/tokenizer.bin \
       --preset 9b --prompt "Explain quantum computing" --max-tokens 512
```

### TurboQuant KV Cache

Uzun konusmalarda RAM tasarrufu (~4x):

```bash
./gwen --model ... --tokenizer ... --preset 9b --chat \
       --tq-cache --tq-bits 4 --tq-recent 64
```

## CLI Referansi

```
./gwen --model PATH --tokenizer PATH [options]

Zorunlu:
  --model PATH       model_ternary.safetensors yolu
  --tokenizer PATH   tokenizer.bin yolu

Mod:
  --prompt TEXT       Tek prompt (completion)
  --chat              Interaktif chat

Secenekler:
  --preset NAME       2b (default), 9b, 27b
  --max-tokens N      Max token (default 256)
  --max-context N     Max context (default 2048)
  --temp FLOAT        Temperature (default 0.7, 0=greedy)
  --top-p FLOAT       Top-p (default 0.9)
  --top-k INT         Top-k (default 40)
  --seed INT          Random seed
  --think             Think modu (reasoning)
  --no-chat-template  ChatML wrapping'i kapat
  --tq-cache          TurboQuant KV cache
  --tq-bits N         TQ bit (default 4)
  --tq-recent N       TQ recent tokens (default 64)
  --gpu               OpenCL GPU (experimental)
```

## Mimari

```
src/
├── ops.c          AVX2/NEON SIMD islemleri, lock-free thread pool
│                  - ternary_matmul: sign trick + int8 accumulate
│                  - rms_norm: AVX2 vectorized
│                  - gated_delta_net_forward: AVX2 FMA recurrence
│                  - silu_mul, elemwise_add, sigmoid_mul_inplace
│                  - P-core detection + HT sibling dedup
├── forward.c      Hybrid forward pass (GDN + full attention + FFN)
├── model.c        Safetensors mmap loading, config presets (2b/9b/27b)
├── kv_cache.c     Standard f32 + TurboQuant 4-bit compressed
├── tokenizer.c    BPE tokenizer (248K vocab, special tokens)
├── safetensors.c  JSON header parser + mmap
└── pack.c         Ternary pack/unpack (4 values per byte)
```

### Temel Optimizasyonlar

**Ternary Matmul**: Carpma islemi yok. `_mm256_sign_epi8` ile +1/-1 durumu, 0 maskeleme. int8 accumulate, f32 sadece son reducta.

**Lock-free Thread Pool**: Atomic generation counter ile gorev dagitimi. Mutex yok. Yield backoff (256 spin sonrasi). HT sibling dedup ile fiziksel P-core tespiti.

**AVX2 GDN Recurrence**: State decay, kv_mem dot product, state update hepsi FMA. Output loop row-wise transpose ile cache-friendly.

**Zero-copy mmap**: Model dosyasi dogrudan mmap edilir, ek RAM kullanilmaz. Sadece norm/embedding bf16->f32 cevrimi yapilir.
