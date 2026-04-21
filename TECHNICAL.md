# GwenBitNet: Technical Deep Dive

## Orijinal Model: Qwen3.5

Qwen3.5, Alibaba'nin gelistirdigi multimodal (text+vision) dil modeli ailesidir. Bu projede yalnizca text backbone kullanilmaktadir. 2B ve 9B varyantlari desteklenir.

### Model Konfigurasyonlari

| Ozellik | 2B | 9B |
|---------|----|----|
| Parametre | ~2.2B | ~9.2B |
| Katman | 24 (18 GDN + 6 Full Attn) | 32 (24 GDN + 8 Full Attn) |
| Hidden size | 2048 | 4096 |
| Attention heads (Q/KV) | 8 / 2 (GQA group=4) | 16 / 4 (GQA group=4) |
| Head dim | 256 | 256 |
| FFN size | 6144 (SwiGLU) | 12288 (SwiGLU) |
| Vocab | 248,320 (BPE) | 248,320 (BPE) |
| Context | 262K | 262K |
| RoPE theta | 10,000,000 | 10,000,000 |
| partial_rotary_factor | 0.25 (rotary_dim=64) | 0.25 (rotary_dim=64) |
| GDN value heads | 16, head_dim=128 | 32, head_dim=128 |
| GDN key heads | 16 | 16 |
| GDN conv1d | kernel_size=4 | kernel_size=4 |
| Attention output gate | Evet (sigmoid) | Evet (sigmoid) |
| Full attention interval | 4 | 4 |

### Hybrid Mimari: Gated DeltaNet + Full Attention

Qwen3.5, standart full-attention yerine hybrid bir yaklasim kullanir:

**2B:** 18 GDN + 6 Full Attention. Full attn layers: 3, 7, 11, 15, 19, 23.
**9B:** 24 GDN + 8 Full Attention. Full attn layers: 3, 7, 11, 15, 19, 23, 27, 31.

Pattern: her 4 katmandan biri full attention (`layer_index % full_attention_interval == full_attention_interval - 1`).

GDN katmanlarinda KV cache gerekmez (recurrent state kullanilir), bu da bellek kullanimini azaltir. Full attention katmanlarinda standart f32 KV cache kullanilir.

### Attention Output Gate (Qwen3.5)

Qwen3.5'te full attention katmanlarinda `q_proj` cikisi 2x genislikte uretilir: ilk yari Q, ikinci yari gate. Attention cikisi `output *= sigmoid(gate)` ile gate'lenir. Bu, modelin hangi attention bilgisini gecirmek istedigine karar vermesini saglar.

---

## BitNet b1.58 Ternary Donusum

### Yontem

Her linear katmanin agirliklari {-1, 0, +1} degerlerine donusturulur:

```python
scale = mean(|W|)                    # per-tensor scale factor
W_ternary = round(W / scale)         # {-1, 0, +1}
W_ternary = clamp(W_ternary, -1, 1)
```

Scale degeri ayri bir float32 tensor olarak saklanir (`.weight_scale`).

### Per-Linear RMSNorm

Her linear katmanin girisine ek bir RMSNorm uygulanir. Bu, ternary quantization'in stabilitesini arttirir:

```
input -> LayerNorm -> RMSNorm -> Q_proj -> ...
                      ^^^^^^^^
                      (per-linear norm)
```

24 katman x (full attention: 7 proj + GDN: 5 proj + FFN: 3 proj) + lm_head = cok sayida ek RMSNorm.

### Packed Uint8 Format (codys12 layout)

4 ternary deger 1 byte'a paketlenir:

```
Byte layout: [v3 v2 v1 v0] (her vi 2 bit)
Encoding: 0b00 -> -1, 0b01 -> 0, 0b10 -> +1

Packed shape: (out_features/4, in_features) uint8
```

Output satirlari 4 esit parcaya bolunur, her parca byte'in farkli 2-bit shift'inde saklanir:
- bits 0-1: rows [0, N/4)
- bits 2-3: rows [N/4, N/2)
- bits 4-5: rows [N/2, 3N/4)
- bits 6-7: rows [3N/4, N)

### Boyut Karsilastirmasi

| Metrik | 2B Orijinal | 2B Ternary | 9B Orijinal | 9B Ternary |
|--------|-------------|------------|-------------|------------|
| Agirlik formati | BFloat16 | 1.58-bit | BFloat16 | 1.58-bit |
| Model boyutu | ~4.4 GB | **~1.5 GB** | ~18 GB | **~3.8 GB** |
| Peak RAM | ~5+ GB | **~521 MB** | ~20+ GB | **~2.0 GB** |
| GPU gerekli mi? | Evet | **Hayir** | Evet | **Hayir** |
| Sikistirma orani | - | 2.9x | - | 4.7x |

---

## C Inference Engine

### Neden Sifirdan Yazdik?

1. **llama.cpp**: Gated DeltaNet destegi yok, farkli pack layout
2. **bitnet.cpp**: Farkli model formati, hybrid mimari destegi yok
3. **Python**: CPU'da cok yavas (weight unpacking overhead)

### Dosya Yapisi

```
inference_c/src/
  ops.c         - AVX2/NEON SIMD ops, lock-free thread pool, P-core detection
  forward.c     - Hybrid forward pass (GDN + full attention + FFN)
  model.c       - Safetensors mmap loading, config presets (2b/9b/27b)
  kv_cache.c    - f32 KV cache + TurboQuant compressed cache
  tokenizer.c   - Full BPE tokenizer (248K vocab, GPT2-style)
  safetensors.c - Safetensors dosya parser (mmap)
  pack.c        - Ternary pack/unpack (4 trit per byte)
```

### Ternary MatMul

```
1. Activation quantization:
   input_scale = 127 / max(|input|)
   input_q = round(input * input_scale)    -> int8

2. Weight unpack (on-the-fly):
   byte'tan 4 ternary deger cikar          -> {-1, 0, +1}

3. Integer dot product:
   acc += input_q[k] * ternary[k]          -> int32 accumulation

4. Dequantize:
   output = acc * weight_scale / input_scale
```

### AVX2 SIMD Kernel

Her iterasyonda 32 element paralel islenir. Anahtar trick: `_mm256_sign_epi8`

```c
// 32 packed byte yukle -> 4 x 32 ternary cikar
packed = _mm256_loadu_si256(weight + k);
t0 = (packed >> 0) & 3 - 1;  // neuron 0

// sign trick: carpma yerine conditional negate
p0 = _mm256_sign_epi8(input, t0);  // +input, 0, -input

// accumulate: int8 -> int16 -> int32
sum0 = _mm256_maddubs_epi16(ones, p0);
acc0 += _mm256_madd_epi16(sum0, ones16);
```

Carpma instruction'i kullanilmiyor -- sadece sign flip. Bu ternary'nin en buyuk avantaji.

### Lock-Free Thread Pool

Round 2 optimizasyonu: pthread mutex yerine lock-free spinwait barrier. Her worker thread P-core'a pin'lenir (HT sibling dedup ile). `sched_getaffinity` + topology detection ile otomatik P-core kesfedilir.

```
Mutex barrier:  ~15 us overhead/sync
Spinwait:       ~0.3 us overhead/sync (50x daha hizli)
```

Bu tek basina %68 hiz artisi sagladi (2B decode: 40 -> 61 tok/s).

### Memory Bandwidth Analizi

| Model | Weight/token | DDR5-4800 BW | Teorik Max | Pratikte | Kullanim |
|-------|-------------|--------------|------------|----------|----------|
| 2B | ~1.5 GB | ~38 GB/s | ~25 tok/s | 65 tok/s | compute-bound |
| 9B | ~3.8 GB | ~38 GB/s | ~10 tok/s | 17 tok/s | **%86** |

2B model tamamen page cache'e sigdigi icin compute-bound. 9B modelde memory bandwidth duvarina (wall) ulasildi -- daha fazla compute optimizasyonu hiz artirmaz.

---

## Tokenizer

Qwen3.5 tokenizer: GPT2-style byte-level BPE, 248,320 vocab.

### Binary Format (tokenizer.bin)

```
Header (32 byte):
  "GWTK" magic
  version (uint32)
  vocab_size (uint32)
  num_merges (uint32)
  num_specials (uint32)
  bos_id, eos_id, pad_id (int32 x 3)

Vocab Section:
  For each token: [2 byte len][UTF-8 string]

Merges Section:
  For each merge: [4 byte a_id][4 byte b_id][4 byte merged_id]

Special Tokens Section:
  For each: [4 byte id][2 byte len][string][1 byte is_special]
```

---

## TurboQuant KV Cache

ICLR 2026 (arXiv:2504.19874). KV cache'i ~4x sikistirir.

```
1. Normalize: x_norm = x / ||x||
2. Rotate: x_rot = R @ x_norm  (random orthogonal matrix)
3. Quantize: en yakin Lloyd-Max centroid
4. Store: indices (uint8) + norm (float32)
```

C implementasyonu hazir (`kv_cache.c`). CLI'dan `--tq-cache --tq-bits 4 --tq-recent 64` ile aktif edilir.

---

## Benchmark Sonuclari

### PC (i9-13900H, 16GB DDR5-4800, 6 P-core thread, AVX2)

**GwenBitNet-2B (24 katman, 1.5 GB):**

| Metrik | Baslangic | Round 1 | Round 2 | Round 3 | Toplam |
|--------|-----------|---------|---------|---------|--------|
| Decode | 34.0 tok/s | 39.8 tok/s | 60.9 tok/s | **65.2 tok/s** | +92% |
| Prefill | 49.7 tok/s | 65.3 tok/s | 80.8 tok/s | **115.4 tok/s** | +132% |
| RAM | 516 MB | 516 MB | 521 MB | 521 MB | - |

**GwenBitNet-9B (32 katman, 3.8 GB):**

| Metrik | Baslangic | Round 1 | Round 2 | Round 3 | Toplam |
|--------|-----------|---------|---------|---------|--------|
| Decode | 9.8 tok/s | 11.4 tok/s | 16.5 tok/s | **17.0 tok/s** | +73% |
| Prefill | 13.4 tok/s | 14.7 tok/s | 20.1 tok/s | **28.0 tok/s** | +109% |
| RAM | 2.0 GB | 2.0 GB | 2.0 GB | 2.0 GB | - |

### Telefon (Redmi Note 13 Pro 5G, Dimensity 7200, 8 GB LPDDR5)

**GwenBitNet-2B (NEON+SDOT, 4 A78 big core):**

| Config | Decode | Prefill | RAM |
|--------|--------|---------|-----|
| 4 thread (optimal) | **5.89 tok/s** | 6.2 tok/s | 515 MB |
| 6 thread | 5.36 tok/s | 6.8 tok/s | 521 MB |
| 8 thread | 3.52 tok/s | 3.2 tok/s | 515 MB |

### Optimizasyon Turlari

- **Round 0 (baseline):** AVX2 matmul + thread pool + P-core pinning (8B engine'den miras)
- **Round 1:** Matmul output transpose (satir-bazli -> kolon-bazli), row-contiguous layout
- **Round 2:** Lock-free spinwait barrier (mutex -> atomic), HT sibling dedup, %68 hiz artisi
- **Round 3:** AVX2 GDN kernel (fused sigmoid_mul + elemwise_add), prefill %43 artis

