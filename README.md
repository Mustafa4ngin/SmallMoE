# GwenBitNet -- Qwen3.5 x BitNet b1.58

Qwen3.5'in hybrid mimarisini (Gated DeltaNet + Full Attention) BitNet b1.58 ternary agirliklarla calistiran, sifirdan yazilmis C inference engine.

**2B, 9B ve Mixtral-8x7B MoE destegi. 1.58-bit ternary. CPU-only.**

| Model | Boyut | Decode | Prefill | RAM |
|-------|-------|--------|---------|-----|
| GwenBitNet-2B | 1.5 GB | 65 tok/s | 115 tok/s | 521 MB |
| GwenBitNet-9B | 3.8 GB | 17 tok/s | 28 tok/s | 2.0 GB |
| Mixtral-8x7B MoE | 9.8 GB | ~1.6 tok/s | - | ~10 GB |

*i9-13900H, DDR5-4800, 6 threads, AVX2*

## Mimari

```
GwenBitNet = Qwen3.5 Backbone + BitNet b1.58 Ternary + Gated DeltaNet Hybrid
```

| Bilesen | Detay |
|---------|-------|
| Backbone | Qwen3.5 (2B / 9B) |
| Attention | Hybrid: GDN (linear) + Full Attention (GQA) |
| FFN | SwiGLU (gate + up -> silu -> down) |
| Agirliklar | BitNet b1.58 ternary {-1, 0, +1}, packed uint8 (base-5: 5 val/byte) |
| Tokenizer | Qwen3.5 BPE, 248,320 vocab |
| RoPE | theta=10M, partial_rotary_factor=0.25 |
| Output Gate | Attention output gate (sigmoid, Qwen3.5 style) |
| KV Cache | f32 standard + TurboQuant compressed (optional) |

### Model Konfigurasyonlari

| Parametre | 2B | 9B |
|-----------|----|----|
| Layers | 24 (18 GDN + 6 full attn) | 32 (24 GDN + 8 full attn) |
| Hidden size | 2048 | 4096 |
| Attention heads (Q/KV) | 8 / 2 | 16 / 4 |
| Head dim | 256 | 256 |
| FFN size | 6144 | 12288 |
| GDN value heads | 16 | 32 |
| GDN key heads | 16 | 16 |
| GDN head dim | 128 | 128 |
| GDN conv1d kernel | 4 | 4 |
| Full attn interval | 4 | 4 |
| Context | 262K max | 262K max |
| Vocab | 248,320 | 248,320 |

## Hizli Baslangic

```bash
cd inference_c
make NUM_THREADS=6
```

### 9B Model

```bash
# Chat modu
./gwen --model ../../Qwen3.5-9B/model_ternary.safetensors \
       --tokenizer ../../Qwen3.5-9B/tokenizer.bin \
       --preset 9b --chat --max-tokens 2048

# Think modu (reasoning)
./gwen --model ../../Qwen3.5-9B/model_ternary.safetensors \
       --tokenizer ../../Qwen3.5-9B/tokenizer.bin \
       --preset 9b --chat --think --max-tokens 2048

# Benchmark
./bench --model ../../Qwen3.5-9B/model_ternary.safetensors \
        --tokenizer ../../Qwen3.5-9B/tokenizer.bin \
        --preset 9b --tokens 300

# Tek prompt
./gwen --model ../../Qwen3.5-9B/model_ternary.safetensors \
       --tokenizer ../../Qwen3.5-9B/tokenizer.bin \
       --preset 9b --prompt "Explain quantum computing" --max-tokens 512
```

### 2B Model

```bash
# Benchmark
./bench --model ../../Qwen3.5-2B/model_ternary.safetensors \
        --tokenizer ../../Qwen3.5-2B/tokenizer.bin \
        --tokens 300

# Tek prompt
./gwen --model ../../Qwen3.5-2B/model_ternary.safetensors \
       --tokenizer ../../Qwen3.5-2B/tokenizer.bin \
       --prompt "Explain quantum computing" --max-tokens 256
```

### Mixtral-8x7B MoE

```bash
# Tek prompt
./gwen --model ../../Mixtral-8x7B/model_ternary_base5.safetensors \
       --tokenizer ../../Mixtral-8x7B/tokenizer.bin \
       --preset mixtral --prompt "Hello, how are you?" --max-tokens 100

# Not: Naive ternary quantization Mixtral icin dusuk kaliteli cikti uretir.
# Calibration-based quantization veya ternary-aware training gereklidir.
```

## Benchmark

**Test ortami:** Intel i9-13900H, 16GB DDR5-4800 dual channel, 6 P-core threads, AVX2.

### GwenBitNet-9B

| Metrik | Deger |
|--------|-------|
| Decode | ~17 tok/s |
| Prefill | ~28 tok/s |
| RAM | 2.0 GB (model) + 512 MB (KV cache) |
| Chat mode | 13.7-14.5 tok/s |
| Model boyutu | 3.8 GB (packed ternary, mmap) |
| Bandwidth kullanimi | %86 (DDR5-4800 dual channel) |

### GwenBitNet-2B

| Metrik | Deger |
|--------|-------|
| Decode | ~65 tok/s |
| Prefill | ~115 tok/s |
| RAM | 521 MB |
| Model boyutu | 1.5 GB (packed ternary, mmap) |

### Optimizasyon Gecmisi

Engine 3 tur optimizasyondan gecti:

| Metrik | Baslangic | Round 1 | Round 2 | Round 3 | Toplam |
|--------|-----------|---------|---------|---------|--------|
| 2B decode | 34 tok/s | 40 tok/s | 61 tok/s | **65 tok/s** | **+92%** |
| 2B prefill | 50 tok/s | 65 tok/s | 81 tok/s | **115 tok/s** | **+132%** |
| 9B decode | 9.8 tok/s | 11.4 tok/s | 16.5 tok/s | **~17 tok/s** | **+73%** |
| 9B prefill | 13.4 tok/s | 14.7 tok/s | 20.1 tok/s | **~28 tok/s** | **+109%** |

## C Inference Engine

Sifirdan yazilmis pure C engine. GPU gerektirmez, sadece CPU + SIMD (AVX2/NEON).

### Engine Ozellikleri

- **Zero-copy mmap**: Packed ternary weight'ler mmap'ten dogrudan okunur, 0 ekstra RAM
- **Lock-free spinwait thread pool**: Atomic generation counter + yield backoff, mutex yok
- **P-core detection**: Intel 12th gen+ hybrid CPU'larda HT sibling dedup ile fiziksel P-core tespiti
- **AVX2 ternary matmul**: `_mm256_sign_epi8` sign trick, int8 accumulate + f32 reduce
- **AVX2 RMSNorm**: Vectorized norm + scale
- **AVX2 GDN recurrence**: State decay, kv_mem dot product, state update hepsi FMA ile
- **AVX2 elemwise_add / silu_mul**: Vectorized activation ve residual
- **Cache-friendly GDN output**: Row-wise transpose ile L1 cache hit orani arttirildi
- **Multi-model preset**: `--preset 2b`, `--preset 9b`, `--preset 27b`, `--preset mixtral`
- **MoE (Mixture of Experts)**: Mixtral-8x7B, 8 expert top-2 routing, per-expert SwiGLU FFN
- **bf16 MatMul**: lm_head gibi non-quantized layer'lar icin AVX2 bf16 matmul
- **Chat modu**: Qwen3.5 ChatML template, multi-turn konuşma
- **Think modu**: `--think` ile `<think>...</think>` reasoning block
- **Streaming callback**: Token-by-token output
- **TurboQuant KV**: Opsiyonel 4-bit KV cache compression
- **OpenCL GPU**: Mali GPU destegi (experimental)
- **Android cross-compile**: NDK ile ARM64 build (Dimensity 7200 optimize)

### CLI Secenekleri

```
./gwen --model PATH --tokenizer PATH [options]

Modlar:
  --prompt TEXT      Tek prompt (completion modu)
  --chat             Interaktif chat modu

Secenekler:
  --preset NAME      Model preset: 2b (default), 9b, 27b, mixtral
  --max-tokens N     Max token sayisi (default 256)
  --max-context N    Max context uzunlugu (default 2048)
  --temp FLOAT       Temperature (default 0.7, 0=greedy)
  --top-p FLOAT      Top-p nucleus sampling (default 0.9)
  --top-k INT        Top-k filter (default 40)
  --seed INT         Random seed (default: time-based)
  --think            Thinking modu (default: off)
  --no-chat-template Raw completion (ChatML yok)
  --tq-cache         TurboQuant compressed KV cache
  --tq-bits N        TQ quantization bits (default 4)
  --tq-recent N      TQ full-precision recent tokens (default 64)
  --gpu              OpenCL GPU (experimental)
```

### Build

```bash
make NUM_THREADS=6                   # standard build
make bench NUM_THREADS=6             # benchmark build
make android NDK=/path/to/ndk NUM_THREADS=6  # Android ARM64 cross-compile
make android-compat NDK=/path/to/ndk         # Eski ARM64 (pre-2019, SDOT yok)
```

## Proje Yapisi

```
gwentobitnet/
├── configs/
│   ├── gwen_bitnet_2b_config.json     # Qwen3.5-2B config
│   ├── gwen_bitnet_8b_config.json     # Qwen3-8B config
│   ├── pretrain_config.json           # Stage 1: Pretraining
│   ├── distill_pretrain_config.json   # Stage 2a: Distill pretrain
│   ├── distill_config.json            # Stage 2b: Knowledge distillation
│   └── sft_config.json               # Stage 3: SFT
├── model/
│   ├── configuration_gwen_bitnet.py   # HuggingFace config
│   ├── bitlinear.py                   # BitLinear + activation quantization
│   ├── modeling_gwen_bitnet.py        # Full model architecture
│   ├── turboquant.py                  # TurboQuant KV cache
│   └── lora.py                        # LoRA adapter
├── training/
│   ├── data.py                        # Multi-dataset mixer
│   ├── distill.py                     # BitDistill KD
│   ├── train.py                       # GPU training script
│   └── train_tpu.py                   # TPU training (FSDP + XLA)
├── inference_c/                       # Pure C inference engine
│   ├── main.c                         # CLI (chat, streaming, think mode)
│   ├── bench.c                        # Benchmark tool
│   ├── Makefile                       # Build system (Linux + Android)
│   └── src/
│       ├── ops.c                      # AVX2/NEON SIMD ops, lock-free thread pool
│       ├── forward.c                  # Hybrid forward pass (GDN + full attn)
│       ├── model.c                    # Safetensors mmap loading, config presets
│       ├── kv_cache.c                 # KV cache + TurboQuant
│       ├── tokenizer.c               # BPE tokenizer (248K vocab)
│       ├── safetensors.c             # Safetensors parser (mmap)
│       └── pack.c                     # Ternary pack/unpack (4/byte + base5 5/byte)
├── conversion/
│   ├── convert_qwen35_2b_full_ternary.py    # Qwen3.5-2B bf16 -> packed ternary
│   ├── convert_qwen35_to_ternary.py         # Qwen3.5 generic -> ternary
│   ├── convert_qwen3_to_gwenbitnet.py       # Qwen3 -> GwenBitNet (training)
│   ├── convert_codys12_to_gwenbitnet.py     # codys12 packed -> GwenBitNet
│   ├── convert_qwen3_bitnet_to_gguf.py      # GGUF export
│   ├── convert_mixtral_to_ternary.py         # Mixtral-8x7B -> packed ternary (base5)
│   ├── requantize_to_safetensors.py         # Re-pack after training
│   └── convert_tokenizer_to_bin.py          # HF tokenizer -> binary
├── TECHNICAL.md                       # Detayli teknik dokumantasyon
├── PATENT_CLAIMS.md                   # Patent talepleri
└── requirements.txt
```

## Egitim (Sonraki Adim)

Mimari ve inference engine tamamlandi. Siradaki adim: sifirdan ternary egitim.

**Hedef: Qwen3.5-27B (bf16 teacher) --> GwenBitNet-9B (ternary student)**

### Stage 1: Continual Pre-training

```bash
python training/train.py --training-config configs/pretrain_config.json
```

### Stage 2: Knowledge Distillation (BitDistill)

```bash
python training/train.py --training-config configs/distill_config.json --wandb
```

### Stage 3: SFT

```bash
python training/train.py --training-config configs/sft_config.json
```

Referans: [BitDistill (arXiv:2510.13998)](https://arxiv.org/abs/2510.13998)

## TurboQuant KV Cache

Opsiyonel KV cache compression (~4x memory reduction). ICLR 2026.

```bash
./gwen --model ... --tokenizer ... --preset 9b --tq-cache --tq-bits 4 --tq-recent 64 --chat
```

## Referanslar

- [BitNet b1.58: The Era of 1-bit LLMs](https://arxiv.org/abs/2402.17764)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Gated DeltaNet](https://arxiv.org/abs/2412.06464)
- [TurboQuant: Online Vector Quantization](https://arxiv.org/abs/2504.19874)
- [BitDistill: KD for 1-bit LLMs](https://arxiv.org/abs/2510.13998)

## Lisans

[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) -- Dual Licensing

Acik kaynak kullanim serbesttir (AGPL-3.0 kosullariyla). Ticari/proprietary kullanim icin ayri lisans gereklidir.

Iletisim: engineermustafa63@gmail.com
