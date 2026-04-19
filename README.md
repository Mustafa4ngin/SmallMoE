# GwenBitNet -- Qwen3.5-2B x BitNet b1.58

Qwen3.5-2B'nin hybrid mimarisini (Gated DeltaNet + Full Attention) BitNet b1.58 ternary agirliklarla calistiran, sifirdan yazilmis C inference engine.

**~2B parametre, 1.58-bit ternary, ~1.5 GB, 45-54 tok/s CPU-only.**

## Mimari

```
GwenBitNet-2B = Qwen3.5-2B Backbone + BitNet b1.58 Ternary + Gated DeltaNet Hybrid
```

| Bilesen | Detay |
|---------|-------|
| Backbone | Qwen3.5-2B text_config (24 layer, 2048 hidden) |
| Attention | Hybrid: 18 GDN (linear) + 6 Full Attention (GQA) |
| FFN | SwiGLU (gate + up -> silu -> down) |
| Agirliklar | BitNet b1.58 ternary {-1, 0, +1}, packed uint8 |
| Tokenizer | Qwen3.5 BPE, 248,320 vocab |
| RoPE | theta=10M, partial_rotary_factor=0.25 |
| KV Cache | f32 standard + TurboQuant compressed (optional) |

### Qwen3.5-2B Config

| Parametre | Deger |
|-----------|-------|
| Layers | 24 (18 GDN + 6 full attention) |
| Hidden size | 2048 |
| Attention heads | 8 (Q) / 2 (KV) -- GQA group_size=4 |
| Head dim | 256 |
| FFN size | 6144 (SwiGLU) |
| Vocab | 248,320 |
| GDN heads | 16, head_dim=128 |
| GDN conv1d | kernel_size=4 |
| Context | 262K max |

## C Inference Engine

Sifirdan yazilmis pure C engine. GPU gerektirmez, sadece CPU + SIMD (AVX2/NEON).

```bash
cd inference_c

# Build
make NUM_THREADS=6

# Benchmark
./bench --model ../../Qwen3.5-2B/model_ternary.safetensors \
        --tokenizer ../../Qwen3.5-2B/tokenizer.bin \
        --tokens 300

# Chat
./gwen --model ../../Qwen3.5-2B/model_ternary.safetensors \
       --tokenizer ../../Qwen3.5-2B/tokenizer.bin \
       --chat

# Single prompt
./gwen --model ../../Qwen3.5-2B/model_ternary.safetensors \
       --tokenizer ../../Qwen3.5-2B/tokenizer.bin \
       --prompt "Explain quantum computing" --max-tokens 256
```

### Benchmark (i9-13900H, 16GB DDR5-4800, 6 threads, AVX2)

| Metrik | 30 tok | 300 tok | 3000 tok |
|--------|--------|---------|----------|
| Decode speed | 54.37 tok/s | 45.20 tok/s | 45.32 tok/s |
| Prefill | 58.8 tok/s | 43.0 tok/s | 58.8 tok/s |
| Peak RAM | 524 MB | 555 MB | 557 MB |

| Genel | Deger |
|-------|-------|
| Model boyutu | 1489.5 MB (packed ternary, mmap) |
| Parametreler | ~2.2B (1.58-bit) |
| SIMD | AVX2 (256-bit) / NEON (128-bit) |
| Thread | P-core pinning (Intel hybrid CPU) |

### Engine Ozellikleri

- **Zero-copy mmap**: Packed ternary weight'ler mmap'ten dogrudan okunur
- **P-core pinning**: Intel 12th gen+ hybrid CPU'larda P-core tespiti
- **Full f32 precision**: Tum intermediate hesaplamalar f32
- **AVX2 sign trick**: ternary matmul, carpma yerine `_mm256_sign_epi8`
- **Thread pool**: Spin-wait (`_mm_pause`) ile dusuk latency
- **OpenCL GPU**: Mali GPU desteyi (experimental)
- **TurboQuant KV**: Opsiyonel 4-bit KV cache compression
- **Streaming callback**: Token-by-token output
- **Thinking mode**: `<think>...</think>` block desteyi

### Build Options

```bash
make NUM_THREADS=6                   # standard build
make bench NUM_THREADS=6             # benchmark build
make pgo-gen NUM_THREADS=6           # PGO: profil toplayan build
./bench --model ... --tokens 50      # PGO: profil uret
make pgo-use NUM_THREADS=6           # PGO: profil ile rebuild
make android NDK=/path/to/ndk NUM_THREADS=6  # Android ARM64 cross-compile
```

## Proje Yapisi

```
gwentobitnet/
├── configs/
│   ├── gwen_bitnet_2b_config.json   # Qwen3.5-2B GwenBitNet config
│   ├── pretrain_config.json         # Stage 1: Pretraining
│   ├── distill_pretrain_config.json # Stage 2a: Distill pretrain
│   ├── distill_config.json          # Stage 2b: Knowledge distillation
│   └── sft_config.json             # Stage 3: SFT
├── model/
│   ├── configuration_gwen_bitnet.py # HuggingFace config
│   ├── bitlinear.py                 # BitLinear + activation quantization
│   ├── modeling_gwen_bitnet.py      # Full model architecture
│   ├── turboquant.py                # TurboQuant KV cache
│   └── lora.py                      # LoRA adapter
├── training/
│   ├── data.py                      # Multi-dataset mixer
│   ├── distill.py                   # BitDistill KD
│   ├── train.py                     # GPU training script
│   └── train_tpu.py                 # TPU training (FSDP + XLA)
├── inference_c/                     # Pure C inference engine
│   ├── main.c                       # CLI (chat, streaming, sampling)
│   ├── bench.c                      # Benchmark tool
│   ├── Makefile                     # Build system
│   └── src/
│       ├── ops.c                    # AVX2/NEON SIMD matmul, thread pool
│       ├── forward.c                # 24-layer hybrid forward pass
│       ├── model.c                  # Safetensors mmap loading
│       ├── kv_cache.c               # KV cache + TurboQuant
│       ├── tokenizer.c              # BPE tokenizer (248K vocab)
│       ├── safetensors.c            # Safetensors parser (mmap)
│       └── pack.c                   # Ternary pack/unpack (4/byte)
├── conversion/
│   ├── convert_qwen35_2b_full_ternary.py  # bf16 GDN -> packed ternary
│   ├── convert_qwen3_to_gwenbitnet.py     # Qwen3 -> GwenBitNet
│   └── requantize_to_safetensors.py       # Re-pack after training
└── requirements.txt
```

## Egitim (Sonraki Adim)

Mimari tamamlandi, C engine calisiyor. Egitim plani:

**Qwen3.5-27B (bf16 teacher) --> GwenBitNet-2B (ternary student)**

### Stage 1: Continual Pre-training

```bash
python training/train.py --training-config configs/distill_pretrain_config.json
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
# C engine ile
./gwen --model ... --tokenizer ... --tq-cache --tq-bits 4 --tq-recent 64
```

```python
# Python ile
model.enable_turboquant_cache()
output = model.generate(input_ids, max_new_tokens=512)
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
