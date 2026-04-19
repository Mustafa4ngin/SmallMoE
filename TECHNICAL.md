# GwenBitNet-2B: Technical Deep Dive

## Orijinal Model: Qwen3.5-2B

Qwen3.5-2B, Alibaba'nin gelistirdigi multimodal (text+vision) dil modelidir. Bu projede yalnizca text backbone kullanilmaktadir.

| Ozellik | Deger |
|---------|-------|
| Parametre | ~2.2B (text backbone) |
| Katman | 24 (18 GDN + 6 Full Attention) |
| Hidden size | 2048 |
| Attention heads | 8 (Q) / 2 (KV) -- GQA, group_size=4 |
| Head dim | 256 |
| FFN size | 6144 (SwiGLU) |
| Vocab | 248,320 (BPE) |
| Context | 262K |
| RoPE theta | 10,000,000 |
| partial_rotary_factor | 0.25 (rotary_dim=64) |
| GDN heads | 16 (key/value), head_dim=128 |
| GDN conv1d | kernel_size=4 |

### Hybrid Mimari: Gated DeltaNet + Full Attention

Qwen3.5-2B, standart full-attention yerine hybrid bir yaklasim kullanir:

- **18 GDN katmani** (layer 0,1,2, 4,5,6, 8,9,10, 12,13,14, 16,17,18, 20,21,22): Linear attention + recurrent state + conv1d + delta rule
- **6 Full Attention katmani** (layer 3,7,11,15,19,23): Standart GQA with causal mask

Pattern: her 4 katmandan biri full attention (`layer_index % 4 == 3`).

GDN katmanlarinda KV cache gerekmez (recurrent state kullanilir), bu da bellek kullanimini azaltir. Full attention katmanlarinda standart f32 KV cache kullanilir.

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

| Metrik | Qwen3.5-2B (orijinal) | GwenBitNet-2B |
|--------|----------------------|---------------|
| Agirlik formati | BFloat16 (16-bit) | Ternary (1.58-bit) |
| Model boyutu | ~4.2 GB | **~1.5 GB** |
| Peak RAM | ~5+ GB | **~555 MB** |
| GPU gerekli mi? | Evet (pratik) | **Hayir** |

---

## C Inference Engine

### Neden Sifirdan Yazdik?

1. **llama.cpp**: Gated DeltaNet destegi yok, farkli pack layout
2. **bitnet.cpp**: Farkli model formati, hybrid mimari destegi yok
3. **Python**: CPU'da cok yavas (weight unpacking overhead)

### Dosya Yapisi

```
inference_c/src/
  ops.c         - AVX2/NEON SIMD ternary matmul, thread pool, P-core pinning
  forward.c     - 24-layer hybrid forward pass (GDN + full attention)
  model.c       - Safetensors mmap loading (zero-copy packed weights)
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

### Memory Bandwidth Analizi

2B model icin her token'da ~0.37 GB weight okunur (packed ternary + scale + norm + KV).
DDR5-4800 pratik bandwidth ~30 GB/s:

```
Minimum sure = 0.37 GB / 30 GB/s = 0.012 s/token
Teorik max = ~81 tok/s (DDR5-4800)
Pratikte = ~45-54 tok/s (overhead: RMSNorm, RoPE, GDN state, softmax)
Bandwidth kullanimi = ~55-67%
```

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

### Lokal (i9-13900H, 16GB DDR5-4800, 6 thread, AVX2)

| Test | Decode | Prefill | Peak RAM |
|------|--------|---------|----------|
| 30 token | 54.37 tok/s | 58.8 tok/s | 524 MB |
| 300 token | 45.20 tok/s | 43.0 tok/s | 555 MB |
| 3000 token | 45.32 tok/s | 58.8 tok/s | 557 MB |

```
  Model:        GwenBitNet 24L-2048 (ternary)
  Size:         1489.5 MB
  Peak RAM:     557 MB
  Threads:      6 (P-cores)
  SIMD:         AVX2
  Decode speed: 45-54 tok/s
```


