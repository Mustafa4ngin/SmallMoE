# 🧠 GwenBitNet — Qwen3 × BitNet b1.58

**Qwen3'ün düşünme (thinking/reasoning) yetenekli mimarisini BitNet b1.58 (1.58-bit ternary) ağırlıklarla sıfırdan eğitme projesi.**

> Hedef: Qwen3.5-27B'nin bilgisini Knowledge Distillation ile GwenBitNet-4B'ye aktararak, yuksek performansi ternary agirliklarla (1.58-bit) ultra-hizli inference'a tasimak.

## 🏗️ Mimari

```
GwenBitNet = Qwen3 Yapısı + BitNet b1.58 Eğitim + TurboQuant KV Cache
```

| Bileşen | Kaynak | Detay |
|---------|--------|-------|
| Tokenizer | Qwen3 | 151,936 vocab, BPE |
| Attention | Qwen3 GQA | Grouped Query Attention |
| FFN | SwiGLU | gate_proj + up_proj → silu → down_proj |
| Ağırlıklar | BitNet b1.58 | Ternary {-1, 0, +1}, STE ile eğitim |
| Aktivasyonlar | BitNet | 8-bit absmax quantization |
| Sub-norm | BitNet | attn_sub_norm + ffn_sub_norm (RMSNorm) |
| RoPE | Qwen3 | theta=1e6, head_dim=config-dependent |
| KV Cache | TurboQuant | 4-bit compression, ~4x memory reduction |
| Thinking | Qwen3 | `<think>` token desteği |

## 📁 Proje Yapısı

```
gwentobitnet/
├── configs/
│   ├── gwen_bitnet_config.json       # 0.6B model konfigurasyonu
│   ├── gwen_bitnet_1.7b_config.json  # 1.7B model konfigurasyonu
│   ├── gwen_bitnet_4b_config.json    # 4B model konfigurasyonu
│   ├── gwen_bitnet_8b_config.json    # 8B model konfigurasyonu
│   ├── pretrain_config.json          # Stage 1: Pretraining ayarlari
│   ├── distill_pretrain_config.json  # Stage 2a: Distill pretrain ayarlari
│   ├── distill_config.json           # Stage 2b: Knowledge distillation ayarlari
│   └── sft_config.json               # Stage 3: SFT ayarlari
├── model/
│   ├── configuration_gwen_bitnet.py  # HuggingFace config sinifi
│   ├── bitlinear.py                  # BitLinear + aktivasyon quantization
│   ├── turboquant.py                 # TurboQuant KV cache compression
│   ├── lora.py                       # LoRA adapter (BitLinear uyumlu)
│   └── modeling_gwen_bitnet.py       # Tam model mimarisi
├── training/
│   ├── data.py                       # Multi-dataset mixer + SFT formatter
│   ├── distill.py                    # BitDistill knowledge distillation
│   ├── train.py                      # 3-asamali egitim scripti (GPU)
│   ├── train_tpu.py                  # TPU egitim scripti (FSDP + XLA)
│   └── colab_train.ipynb             # Colab Pro+ notebook
├── inference_c/                      # Pure C inference engine
│   ├── main.c                        # CLI (chat, streaming, sampling)
│   ├── bench.c                       # Benchmark tool
│   ├── Makefile                      # Build (-O3 -flto, PGO, thread count)
│   └── src/
│       ├── ops.c                     # AVX2 SIMD matmul, thread pool, P-core pin
│       ├── forward.c                 # 36-layer forward pass + generation
│       ├── model.c                   # Safetensors mmap loading (zero-copy)
│       ├── kv_cache.c                # KV cache + TurboQuant compression
│       ├── tokenizer.c               # Full BPE tokenizer (151K vocab)
│       ├── safetensors.c             # Safetensors parser (mmap)
│       └── pack.c                    # Ternary pack/unpack (4 trit/byte)
├── conversion/
│   ├── convert_to_gguf.py            # GGUF donusturme
│   ├── convert_qwen3_bitnet_to_gguf.py
│   ├── convert_codys12_to_gwenbitnet.py
│   └── requantize_to_safetensors.py
├── inference/
│   └── test_inference.py             # Python test & sanity check
├── scripts/
│   └── setup_tpu.sh                  # TPU VM kurulum scripti
└── requirements.txt
```

## 📊 Eğitim Stratejisi: BitDistill Knowledge Distillation

**Qwen3.5-27B (bf16 teacher) --> GwenBitNet-4B (ternary student)** bilgi aktarimi.

Sifirdan egitim yerine Knowledge Distillation kullanarak Qwen3.5-27B'nin bilgisini
ternary modele aktariyoruz. Bu yaklasim ~10-15x daha az veri ile benzer performans saglar.

Referans: [BitDistill (arXiv:2510.13998)](https://arxiv.org/abs/2510.13998)

### Stage 1: Continual Pre-training (Ternary Weight Warm-up)

Teacher olmadan, sadece causal LM loss ile ternary agirliklari stabilize eder.

```bash
python training/train.py --training-config configs/distill_pretrain_config.json
```

| Parametre | Deger |
|-----------|-------|
| Veri | PRETRAIN_SOURCES (20+ dil + kod + Turkce 100B+) |
| Token | ~65B |
| LR | 1e-3 (cosine decay) |
| Batch | 4 x 16 accum = 64 effective |

### Stage 2: Knowledge Distillation (BitDistill)

Qwen3.5-27B teacher'dan logit KD ile bilgi aktarimi.

```bash
python training/train.py --training-config configs/distill_config.json --wandb
```

| Parametre | Deger |
|-----------|-------|
| Teacher | Qwen3.5-27B (bf16, frozen) |
| Loss | CE + lambda * KL_div(student/T, teacher/T) * T^2 |
| Temperature | 5.0 |
| Lambda (LD) | 1.0 |
| Token | ~105B |
| LR | 5e-4 (cosine decay) |
| VRAM | ~80 GB (A100 80GB veya 2x A100 40GB) |

### Dataset Strategy

KD'de student'a gosterilen verinin kalitesi ve cesitliligi, teacher'in urettigi logit
zenginligini dogrudan etkiler. Zengin logit = derin bilgi transferi = daha zeki student.

| Katman | Kaynak | Amac |
|--------|--------|------|
| **Core Knowledge** | FineWeb-Edu, DCLM | Yuksek kaliteli, filtrelenmis EN web text |
| **Turkish** | Lumees TR 100B, Cosmos TR, CulturaX TR | 120B+ token deduplicated Turkce corpus |
| **Multilingual** | CulturaX, FineWeb-2 | 20+ dil, domain cesitliligi |
| **Code** | GitHub-Code-Clean | Cok dilli kaynak kodu (86 dil, Apache-2.0) |
| **Reasoning** | Nemotron (25M), OpenHermes (1M), Orca-AgentInstruct (1M) | Derin reasoning, math, code, tool-calling |

### Stage 3: SFT (Tool-Calling + Instruction Following + Reasoning)

| Dataset | Boyut | Aciklama |
|---------|-------|----------|
| nvidia/Nemotron-Post-Training | 25M | Math, code, STEM, chat, tool-calling (CC BY 4.0) |
| teknium/OpenHermes-2.5 | 1M+ | GPT-4 generated: code, math, CoT, roleplay |
| microsoft/orca-agentinstruct-1M | 1M | Multi-skill: editing, writing, coding, reading |
| Agent-Ark/Toucan-1.5M | 200K subset | 495 MCP server, gercek tool execution |
| Salesforce/xlam-function-calling-60k | 60K | 3673 API, verified |
| Mustafaege/qwen3.5-toolcalling-v2 | 60K | Qwen3 formatinda tool-calling |
| Bingguang/FunReason-MT | 17K | Multi-turn reasoning + error recovery |
| NousResearch/hermes-function-calling-v1 | 11K | Structured output |
| CohereLabs/aya_dataset | 200K | 65 dilde instruction following |
| atasoglu/turkish-tool-calling-10k | 10K | Turkce tool-calling |
| barandinho/OpenTurkishDiverseReasoning-5k | 5K | Turkce reasoning + `<think>` traces |
| AlicanKiraz0/Turkish-SFT-Dataset-v1.0 | 5.5K | Turkce genel instruction (RAG-destekli) |
| ytu-ce-cosmos/gsm8k_tr | 8K | Turkce matematik reasoning |

```bash
python training/train.py --training-config configs/sft_config.json
```

## 🎯 Model Boyutları

| Model | Layers | Hidden | Heads | KV Heads | Head Dim | FFN | Params |
|-------|--------|--------|-------|----------|----------|-----|--------|
| GwenBitNet-0.6B | 28 | 1024 | 16 | 8 | 64 | 3072 | ~0.6B |
| GwenBitNet-1.7B | 28 | 2048 | 16 | 8 | 128 | 6144 | ~1.7B |
| GwenBitNet-4B | 36 | 2560 | 32 | 8 | 80 | 9728 | ~4B |
| **GwenBitNet-8B** | 36 | 4096 | 32 | 8 | 128 | 12288 | **~8.2B** |

## C Inference Engine

Sifirdan yazilmis, pure C inference engine. GPU gerektirmez, sadece CPU + AVX2.

```bash
cd inference_c

# Build (6 P-core thread, -O3 -flto)
make bench NUM_THREADS=6

# Benchmark
./bench --model ../Qwen3-8B-BitNet/model.safetensors \
        --tokenizer ../Qwen3-8B-BitNet/tokenizer.bin \
        --tokens 50

# Chat
make NUM_THREADS=6
./gwen --model ../Qwen3-8B-BitNet/model.safetensors \
       --tokenizer ../Qwen3-8B-BitNet/tokenizer.bin
```

### Benchmark (i9-13900H, 16GB DDR5-4800)

| Metrik | Deger |
|--------|-------|
| Decode hizi | 17.86 tok/s |
| Prefill | 22.3 tok/s (15 token) |
| Model boyutu | 3140 MB (packed ternary) |
| Peak RAM | 5414 MB |
| Threadler | 6 (P-cores only) |
| SIMD | AVX2 (256-bit) |

### PGO (Profile-Guided Optimization)

```bash
make pgo-gen NUM_THREADS=6          # profil toplayan build
./bench --model ... --tokens 50     # calistir (profil uretir)
make pgo-use NUM_THREADS=6          # profil verisiyle optimize rebuild
```

## Hizli Baslangic

```bash
# 1. Bagimliliklar
pip install -r requirements.txt

# 2. Stage 1: Continual pre-training (ternary warm-up, ~65B tokens)
python training/train.py --training-config configs/distill_pretrain_config.json

# 3. Stage 2: Knowledge distillation (Qwen3.5-27B teacher -> GwenBitNet student)
python training/train.py --training-config configs/distill_config.json --wandb

# 4. Stage 3: SFT (tool-calling + instruction following)
python training/train.py --training-config configs/sft_config.json

# 5. C inference engine ile calistir
cd inference_c && make NUM_THREADS=6
./gwen --model ../Qwen3-8B-BitNet/model.safetensors \
       --tokenizer ../Qwen3-8B-BitNet/tokenizer.bin
```

## ☁️ Google Cloud TPU Egitimi

TPU v4/v5e/v6e pod'larinda egitim icin `train_tpu.py` scripti mevcuttur.

```bash
# 1. TPU VM olustur (v4-32 on-demand)
gcloud compute tpus tpu-vm create gwenbitnet \
    --zone=us-central2-b --accelerator-type=v4-32 \
    --version=tpu-ubuntu2204-base --project=qwen2bitnet

# 2. Setup scriptini calistir
gcloud compute tpus tpu-vm ssh gwenbitnet --zone=us-central2-b \
    --command="bash ~/gwentobitnet/scripts/setup_tpu.sh"

# 3. Egitimi baslat (tum worker'larda)
gcloud compute tpus tpu-vm ssh gwenbitnet --worker=all --zone=us-central2-b \
    --command="cd ~/gwentobitnet && PJRT_DEVICE=TPU python training/train_tpu.py \
    --training-config configs/pretrain_config.json --wandb"
```

| TPU | Chip | ~343B Token Suresi |
|-----|------|--------------------|
| v4-32 (on-demand) | 32 | ~7-10 gun |
| v5e-64 (spot) | 64 | ~4-5 gun |
| v6e-64 (spot) | 64 | ~3-4 gun |

## ⚡ TurboQuant KV Cache Compression

Inference sırasında KV cache'i ~4x sıkıştırarak uzun context'lerde bellek kullanımını dramatik şekilde azaltır. Google'ın TurboQuant algoritmasını (ICLR 2026) kullanır.

```python
from model import GwenBitNetForCausalLM, GwenBitNetConfig

model = GwenBitNetForCausalLM(config)
model.eval()

# TurboQuant'ı etkinleştir (inference öncesi)
model.enable_turboquant_cache()

# Normal generation — KV cache otomatik sıkıştırılır
output = model.generate(input_ids, max_new_tokens=512)

# Bellek bilgisi
print(model.turboquant_memory_info())
# {'compression_ratio': 3.8, 'compressed_size_mb': 12.4, ...}

# Yeni generation öncesi cache'i sıfırla
model.reset_turboquant_cache()
```

| Ayar | Varsayılan | Açıklama |
|------|-----------|----------|
| `kv_cache_bits` | 4 | KV cache bit genişliği (3-4 önerilir) |
| `kv_cache_use_qjl` | False | QJL residual correction (unbiased inner products) |
| `kv_cache_keep_recent` | 64 | Full-precision tutulan son token sayısı |

## 📖 Referanslar

- [BitNet: Scaling 1-bit Transformers](https://arxiv.org/abs/2310.11453)
- [The Era of 1-bit LLMs](https://arxiv.org/abs/2402.17764)
- [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Microsoft BitNet.cpp](https://github.com/microsoft/BitNet)
- [TurboQuant: Online Vector Quantization](https://arxiv.org/abs/2504.19874)
- [BitDistill: Knowledge Distillation for 1-bit LLMs](https://arxiv.org/abs/2510.13998)
- [Llama-Nemotron: Efficient Reasoning Models](https://arxiv.org/abs/2505.00949)
- [AgentInstruct: Toward Generative Teaching](https://arxiv.org/abs/2407.03502)

## 📄 Lisans

[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) — Dual Licensing

Acik kaynak kullanim serbesttir (AGPL-3.0 kosullariyla). Ticari/proprietary kullanim icin ayri lisans gereklidir.

Iletisim: engineermustafa63@gmail.com
