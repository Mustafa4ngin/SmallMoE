# Qwen3-8B-BitNet: Technical Deep Dive

## Orijinal Model: Qwen3-8B

Qwen3-8B, Alibaba'nin gelistirdigi 8.2 milyar parametreli bir dil modelidir.


| Ozellik         | Deger                                     |
| --------------- | ----------------------------------------- |
| Parametre       | 8.2B (6.95B non-embedding)                |
| Katman          | 36                                        |
| Hidden size     | 4096                                      |
| Attention heads | 32 (Q) / 8 (KV) - Grouped Query Attention |
| Head dim        | 128                                       |
| FFN size        | 12288 (SwiGLU)                            |
| Vocab           | 151,936 (BPE)                             |
| Context         | 32K (YaRN ile 131K)                       |
| Egitim verisi   | ~4 Trilyon token                          |
| Agirlik formati | BFloat16 (16-bit)                         |
| Model boyutu    | ~16.4 GB                                  |
| RAM gereksinimi | ~20 GB                                    |


Her parametre 16 bit (bfloat16) ile saklanir. Bu, modelin calistirilmasi icin en az 16 GB GPU bellek gerektirir. Telefonda veya GPU'suz bilgisayarda calistirmak pratik olarak mumkun degildir.

---

## BitNet b1.58 Donusumu

### BitNet b1.58 Nedir?

BitNet b1.58, Microsoft Research tarafindan gelistirilen bir quantization yontemidir. Her agirlik degeri sadece uc degerden birini alabilir:

```
Agirlik degerleri: {-1, 0, +1}
Bit genisligi: log2(3) = 1.58 bit
```

Bu, standart 16-bit'e kiyasla **~10x sikistirma** saglar.

### codys12'nin Donusum Yontemi

codys12 (HuggingFace kullanicisi), Qwen3-8B modelini BitNet'e cevirirken su adimlari izlemistir:

**Adim 1: Per-Linear RMSNorm Ekleme**

Orijinal Qwen3-8B'de her transformer katmaninda 2 RMSNorm vardir (input_layernorm, post_attention_layernorm). codys12, **her linear katmanin girisine** ek bir RMSNorm ekledi:

```
Orijinal Qwen3:
  input -> LayerNorm -> Q_proj -> ...

codys12 BitNet:
  input -> LayerNorm -> RMSNorm -> Q_proj -> ...
                        ^^^^^^^^
                        (eklenen)
```

Bu ek normalizasyon, ternary quantization'in stabilitesini arttirir. Toplam eklenen RMSNorm sayisi: 7 per layer (Q, K, V, O, gate, up, down) + 1 lm_head = **36 * 7 + 1 = 253 ek RMSNorm**.

**Adim 2: Q/K Per-Head Normalization**

Her attention head'in Q ve K ciktilarina ayri RMSNorm uygulanir (head_dim=128 boyutunda). Bu, Qwen3'un kendi mimarisinde zaten var.

**Adim 3: Ternary Weight Quantization**

Her linear katmanin agirliklari {-1, 0, +1} degerlerine yuvarlanir:

```python
scale = mean(|W|)                    # per-tensor scale
W_ternary = round(W / scale)         # {-1, 0, +1}
W_ternary = clamp(W_ternary, -1, 1)  # garanti
```

Scale degeri ayri bir float32 olarak saklanir.

**Adim 4: Packed Uint8 Format**

4 ternary deger 1 byte'a paketlenir (2 bit/deger):

```
Byte: [v3 v2 v1 v0] (her vi 2 bit)
Encoding: 0 -> -1, 1 -> 0, 2 -> +1

Ornek: byte = 0b10_01_00_01
  v0 = 01 -> 0
  v1 = 00 -> -1
  v2 = 01 -> 0
  v3 = 10 -> +1
```

Packed shape: `(out_features / 4, in_features)` uint8.

**Adim 5: Fine-tune**

~1B token (Prime Intellect's SYNTHETIC-1 dataset) ile STE (Straight-Through Estimator) kullanilarak fine-tune edildi.

### Sonuc: Boyut Karsilastirmasi


| Metrik                | Qwen3-8B (orijinal) | Qwen3-8B-BitNet    |
| --------------------- | ------------------- | ------------------ |
| Agirlik formati       | BFloat16 (16-bit)   | Ternary (1.58-bit) |
| Model boyutu          | ~16.4 GB            | **~1.6 GB**        |
| RAM gereksinimi       | ~20 GB              | **~2.4 GB**        |
| GPU gerekli mi?       | Evet                | **Hayir**          |
| Telefonda calisir mi? | Hayir               | **Evet**           |


---

## Bizim C Inference Engine'imiz

### Neden Sifirdan Yazdik?

1. **llama.cpp** bu modeli tanimiyor (per-linear RMSNorm, farkli pack layout)
2. **bitnet.cpp** farkli model formati kullaniyor
3. **Python Transformers** CPU'da cok yavas (weight unpacking overhead)

### Mimari

```
inference_c/
  main.c          - CLI (chat, streaming, sampling)
  bench.c         - Benchmark tool
  src/
    ops.c         - AVX2 SIMD ternary matmul kernel
    forward.c     - 36-layer forward pass + generation
    model.c       - Safetensors mmap loading
    kv_cache.c    - KV cache + TurboQuant
    tokenizer.c   - Full BPE tokenizer
    safetensors.c - Safetensors dosya okuyucu
    pack.c        - Ternary pack/unpack
```

### Ternary MatMul: Nasil Calisir

Standart matmul: `output = input @ weight`
BitNet matmul:

```
1. Activation quantization:
   scale = 127 / max(|input|)
   input_q = round(input * scale)    -> int8

2. Weight unpack (on-the-fly):
   byte'tan 4 ternary deger cikar    -> {-1, 0, +1}

3. Integer dot product:
   acc += input_q[k] * ternary[k]    -> int32 accumulation

4. Dequantize:
   output = acc / (input_scale * weight_scale)
```

### AVX2 SIMD Kernel

Her iterasyonda 32 element paralel islenir:

```c
// 32 packed byte yukle -> 4 x 32 ternary cikar
packed = _mm256_loadu_si256(weight + k);
t0 = (packed >> 0) & 3 - 1;  // neuron 0
t1 = (packed >> 2) & 3 - 1;  // neuron 1
t2 = (packed >> 4) & 3 - 1;  // neuron 2
t3 = (packed >> 6) & 3 - 1;  // neuron 3

// sign trick: input * ternary (carpma yok!)
p0 = _mm256_sign_epi8(input, t0);  // +input, 0, -input

// maddubs: adjacent pairs toplama (int8 -> int16)
sum0 = _mm256_maddubs_epi16(ones, p0);

// madd: int16 pairs -> int32
acc0 += _mm256_madd_epi16(sum0, ones16);
```

`_mm256_sign_epi8` trick'i: ternary {-1,0,+1} ile carpma yerine conditional negate. Carpma instruction'i kullanilmiyor - sadece sign flip. Bu ternary'nin en buyuk avantaji.

### Hiz Optimizasyon Gecmisi

```
v1: Naive scalar                  36.00 s/token    0.028 tok/s     1x
v2: Pre-quant + 2 thread          12.97 s/token    0.077 tok/s     2.8x
v3: 4-neuron + thread pool        10.36 s/token    0.096 tok/s     3.5x
v4: AVX2 SIMD (Colab)              1.44 s/token    0.69  tok/s    25x
v5: AVX2 maddubs (lokal)           0.093 s/token   10.7   tok/s   385x
```

### Memory Bandwidth Siniri

8B model icin her token'da ~1.6 GB weight okunur. DDR5 ~50 GB/s bandwidth ile:

```
Minimum sure = 1.6 GB / 50 GB/s = 0.032 s/token
Teorik max = ~31 tok/s
Pratikte (overhead ile) = ~10-11 tok/s
```

Bu fiziksel sinir. Daha hizli kernel, prefetch, unroll - hicbiri fark yaratmiyor. Daha fazla hiz icin ya daha kucuk model ya GPU lazim.

---

## Tokenizer

Qwen3 tokenizer: GPT2-style byte-level BPE.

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

### Encode Pipeline

```
Text -> Special Token Split -> Pre-tokenize -> Byte-encode -> BPE Merge -> Token IDs

1. Special token split:
   "<|im_start|>user\nHello<|im_end|>"
   -> ["<|im_start|>", "user\n", "Hello", "<|im_end|>"]
   -> [151644, encode("user\n"), encode("Hello"), 151645]

2. Pre-tokenize (GPT2 regex):
   "I can't believe it"
   -> ["I", " can", "'t", " believe", " it"]

3. Byte-encode:
   " can" -> [0xC4, 0xA0, 'c', 'a', 'n'] -> GPT2 byte chars

4. BPE merge:
   Iteratively merge highest-priority pair until no more merges
```

---

## TurboQuant KV Cache

ICLR 2026 makalesinden (arXiv:2504.19874). KV cache'i ~4x sikistirir.

### Algoritma

```
1. Normalize: x_norm = x / ||x||
2. Rotate: x_rot = R @ x_norm  (random orthogonal matrix)
3. Quantize: her koordinat icin en yakin Lloyd-Max centroid'i bul
4. Store: indices (uint8) + norm (float32)

Decompress:
1. Centroid lookup: x_rot_q = centroids[indices]
2. Inverse rotate: x_norm_q = R^T @ x_rot_q
3. Scale: x_q = x_norm_q * norm
```

Rotation sonrasi koordinatlar yaklasik N(0, 1/d) dagilimina sahip olur, bu da scalar quantization'i optimal yapar.

C implementasyonu hazir (`kv_cache.c`), forward.c'ye henuz entegre edilmedi.

---

## Egitim Plani

### Mevcut Durum

- codys12 modeli: ~1B token ile fine-tune, kalite dusuk
- Hedef: 75-100B token ile LoRA fine-tune, kaliteyi onemli olcude artirmak

### Yaklasim: LoRA + Re-quantize

1. codys12 weight'lerini float32'ye unpack et
2. LoRA adapter ekle (trainable params ~%1-2)
3. PRETRAIN_SOURCES ile fine-tune (FineWeb-Edu + Turkce + multilingual + kod)
4. LoRA merge: W_new = W_float + A x B
5. Re-quantize: W_ternary = round(clamp(W_new / scale, -1, 1))
6. Pack: uint8 packed format -> C engine ile calisir

### TPU Config

- v4-32 (32 chip, 1 TB HBM)
- batch_size=4, grad_accum=2
- ~75-100B token, ~25 gun
- Checkpoint'lar HuggingFace'e upload

---

## Benchmark Sonuclari

### Lokal (i9-13900H, 16GB DDR5, 8 thread, AVX2)

```
========================================
  SUMMARY
========================================
  Model:        Qwen3-8B-BitNet (ternary)
  Size:         3140.1 MB
  Peak RAM:     5413 MB
  Threads:      8
  SIMD:         AVX2
  Decode speed: 10-12 tok/s
  Prefill:      1.052s (15 tokens)
========================================
```

### Colab (Xeon 2.2GHz, 1 core, AVX2)

```
  Forward pass: 1.44 seconds
  Decode speed: 1.34 tok/s
```

### Karsilastirma


| Platform                   | Decode Hizi | Not            |
| -------------------------- | ----------- | -------------- |
| i9-13900H (8 thread)       | 10.7 tok/s  | Lokal PC       |
| Xeon 2.2GHz (2 thread)     | 1.1 tok/s   | Colab ucretsiz |
| Telefon flagship (tahmini) | 5-8 tok/s   | ARM NEON ile   |
| Telefon orta (tahmini)     | 2-4 tok/s   | ARM NEON ile   |


