# 🧠 GwenBitNet — Qwen3 × BitNet b1.58

**Qwen3'ün düşünme (thinking/reasoning) yetenekli mimarisini BitNet b1.58 (1.58-bit ternary) ağırlıklarla sıfırdan eğitme projesi.**

> Hedef: Qwen3'ün tokenizer'ını, config yapısını ve thinking mekanizmasını koruyarak, tüm linear katmanları BitNet b1.58 formatına dönüştürmek ve sıfırdan eğitmek.

## 🏗️ Mimari

```
GwenBitNet = Qwen3 Yapısı + BitNet b1.58 Eğitim Teknikleri
```

| Bileşen | Kaynak | Detay |
|---------|--------|-------|
| Tokenizer | Qwen3 | 151,936 vocab, BPE |
| Attention | Qwen3 GQA | Grouped Query Attention |
| FFN | SwiGLU | gate_proj + up_proj → silu → down_proj |
| Ağırlıklar | BitNet b1.58 | Ternary {-1, 0, +1}, STE ile eğitim |
| Aktivasyonlar | BitNet | 8-bit absmax quantization |
| Sub-norm | BitNet | attn_sub_norm + ffn_sub_norm (RMSNorm) |
| RoPE | Qwen3 | theta=1e6, head_dim=128 |
| Thinking | Qwen3 | `<think>` token desteği |

## 📁 Proje Yapısı

```
gwentobitnet/
├── configs/
│   └── gwen_bitnet_config.json      # Model konfigürasyonu
├── model/
│   ├── configuration_gwen_bitnet.py  # HuggingFace config sınıfı
│   ├── bitlinear.py                  # BitLinear + aktivasyon quantization
│   └── modeling_gwen_bitnet.py       # Tam model mimarisi
├── training/
│   ├── train.py                      # Eğitim scripti
│   ├── data.py                       # Dataset hazırlığı
│   └── colab_train.ipynb             # Colab Pro+ notebook
├── conversion/
│   └── convert_to_gguf.py            # GGUF dönüştürme
├── inference/
│   └── test_inference.py             # Test & benchmark
├── scripts/
│   └── download_data.sh              # Veri indirme
└── requirements.txt
```

## 🎯 Model Boyutları

| Model | Layers | Hidden | Heads | KV Heads | FFN | Params |
|-------|--------|--------|-------|----------|-----|--------|
| GwenBitNet-0.6B | 28 | 1024 | 16 | 8 | 3072 | ~0.6B |
| GwenBitNet-1.7B | 28 | 2048 | 16 | 8 | 6144 | ~1.7B |
| GwenBitNet-4B | 36 | 2560 | 32 | 8 | 9728 | ~4B |

## 🚀 Hızlı Başlangıç

```bash
# Bağımlılıkları kur
pip install -r requirements.txt

# Eğitim (Colab A100)
python training/train.py --config configs/gwen_bitnet_config.json

# GGUF'a dönüştür
python conversion/convert_to_gguf.py --model-dir checkpoints/best --outtype tl1

# BitNet.cpp ile inference
python ~/BitNet/run_inference.py -m output/ggml-model-tl1.gguf -p "Merhaba" -cnv
```

## 📖 Referanslar

- [BitNet: Scaling 1-bit Transformers](https://arxiv.org/abs/2310.11453)
- [The Era of 1-bit LLMs](https://arxiv.org/abs/2402.17764)
- [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Microsoft BitNet.cpp](https://github.com/microsoft/BitNet)

## 📄 Lisans

Apache 2.0
