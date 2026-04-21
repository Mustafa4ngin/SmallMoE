# Patent Başvurusu — Teknik Talep Taslağı

## Buluşun Adı

**"Ternary Ağırlıklı Yapay Sinir Ağlarının Kaynak-Kısıtlı İşlemcilerde Gerçek Zamanlı Çıkarım Yöntemi ve Sistemi"**

*(İngilizce: "Method and System for Real-Time Inference of Ternary-Weighted Neural Networks on Resource-Constrained Processors")*

---

## Buluşun Özeti

Bu buluş, ternary ({-1, 0, +1}) ağırlıklara sahip büyük dil modellerinin (LLM), grafik işlem birimi (GPU) gerektirmeden, yalnızca genel amaçlı merkezi işlem birimi (CPU) kullanılarak mobil telefon, tablet ve masaüstü bilgisayar gibi kaynak-kısıtlı cihazlarda gerçek zamanlı olarak çalıştırılmasını sağlayan bir yöntem ve sistem tanımlar.

Buluş, farklı boyut ve mimarideki ternary dil modellerini (1B-10B+ parametre aralığında) orijinal bf16 hallerinin ~1/10'u boyutunda, GPU gerektirmeksizin CPU üzerinde gerçek zamanlı çalıştıran entegre bir çıkarım (inference) pipeline'ı sunar. Yöntem, hem standart Transformer mimarilerinde (full attention) hem de hibrit mimarilerde (linear attention + full attention) uygulanabilirliğini kanıtlamıştır. Referans implementasyonlarda, 2B parametreli hibrit modelde 65 tok/s, 9B parametreli hibrit modelde 17 tok/s (DDR5 bant genişliğinin %86'sı), 8B parametreli tam-attention modelde 17.9 tok/s hız elde edilmiştir.

---

## Prior Art (Önceki Teknik)

Aşağıdaki bileşenler bu buluşun parçası **değildir** ve üçüncü taraflara aittir:

| Bileşen | Sahibi | Referans |
|---------|--------|----------|
| BitNet b1.58 ternary kuantizasyon algoritması | Microsoft Research | arXiv:2402.17764 |
| Qwen3/Qwen3.5 model mimarileri (GQA, RoPE, SwiGLU, Gated DeltaNet) | Alibaba Cloud | Qwen3 Technical Report |
| Per-linear RMSNorm, packed uint8 ternary format | codys12 (HuggingFace) | codys12/Qwen3-8B-BitNet |
| TurboQuant KV cache sıkıştırma teorisi | ICLR 2026 makalesi | arXiv:2504.19874 |
| Gated DeltaNet linear attention mimarisi | Yang et al. | arXiv:2412.06464 |
| Genel teknikler: mmap, SIMD, BPE, RoPE, GQA, SwiGLU, thread pool | Çeşitli | Akademik literatür |

Bu buluşun talepleri, yukarıdaki önceki tekniğin **spesifik kombinasyonu ve bu kombinasyonla elde edilen, önceki teknikte bulunmayan sonuçlar** üzerinedir.

---

## Bağımsız Talepler

### Talep 1 — Ternary Çıkarım Yöntemi (Ana Talep)

Ternary ağırlıklı ({-1, 0, +1}) bir yapay sinir ağı modelinin, grafik işlem birimi (GPU) gerektirmeden, genel amaçlı merkezi işlem birimi (CPU) üzerinde gerçek zamanlı çıkarım (inference) yapılmasını sağlayan bir yöntem olup, aşağıdaki adımları içerir:

**(a)** Modelin ternary ağırlıklarının, birden fazla ternary değerin tek bir bellek birimine paketlendiği sıkıştırılmış formatta depolanması;

**(b)** Söz konusu sıkıştırılmış ağırlıkların, bir ara tam-hassasiyet temsiline (full-precision representation) dönüştürülmeksizin, hesaplama sırasında doğrudan sıkıştırılmış formattan okunarak işlenmesi; burada ağırlıkların sistem belleğine aktarım yönteminden (bellek eşleme, doğrudan okuma veya başka bir mekanizma) bağımsız olarak, sıkıştırılmış formattan tam-hassasiyet formatına toplu bir çözme (bulk unpack) adımının bulunmaması;

**(c)** Giriş aktivasyonlarının, her giriş satırı için bir kez düşük-bit tamsayı temsiline dönüştürülmesi ve bu dönüştürülmüş temsilin birden fazla çıkış nöronu için tekrar kullanılması;

**(d)** Matris çarpma işleminin, ternary ağırlık değerlerinin üç durumlu ({-1, 0, +1}) yapısından yararlanılarak, genel amaçlı çarpma aritmetik talimatı (multiply instruction) kullanılmaksızın gerçekleştirilmesi; burada her ternary değer için giriş aktivasyonunun ya olduğu gibi alınması (+1 durumu), ya sıfırlanması (0 durumu), ya da aritmetik işaretinin tersine çevrilmesi (-1 durumu) yoluyla eşdeğer sonucun elde edilmesi; söz konusu üç-durumlu işlemin koşullu negasyon, bit düzeyinde işlemler, koşullu seçim, adresleme tablosu (lookup table) veya bunların kombinasyonu dahil ancak bunlarla sınırlı olmamak üzere herhangi bir çarpmasız (multiply-free) teknikle gerçekleştirilmesi;

**(e)** Tamsayı birikimli (integer-accumulation) hesaplamanın yapılması ve dequantizasyonun yalnızca nihai çıkışta tek bir kez uygulanması;

**(f)** Söz konusu adımların, model boyutunun en az 1 milyar parametre olduğu modellerde, saniyede en az 1 token üretim hızına ulaşacak şekilde optimize edilmesi.

---

### Talep 2 — Donanım-Uyarlı İş Parçacığı Yönetimi

Çok çekirdekli heterojen işlemcilerde yapay sinir ağı çıkarımı için bir iş parçacığı (thread) yönetim yöntemi olup, aşağıdaki adımları içerir:

**(a)** Çıkarım işleminin yürütüleceği çok çekirdekli işlemcide, çekirdeklerin göreli performans kapasitelerinin çalışma zamanında (runtime), donanım raporu, işletim sistemi arayüzü, çekirdek frekansı ölçümü, mikro-benchmark veya bunların kombinasyonu dahil ancak bunlarla sınırlı olmamak üzere herhangi bir yöntemle otomatik olarak tespit edilmesi;

**(b)** Tespit edilen performans bilgisine dayanarak, yüksek performanslı çekirdeklerin düşük performanslı çekirdeklerden ayırt edilmesi ve hesaplama iş parçacıklarının tercihen yüksek performanslı çekirdeklere yönlendirilmesi; söz konusu yönlendirmenin çekirdek pinleme (core affinity), işletim sistemi önceliklendirme (priority/QoS), çekirdek maskesi (CPU mask) veya eşdeğer mekanizmalarla gerçekleştirilmesi;

**(c)** İş parçacıklarının kalıcı (persistent) olarak oluşturulması ve görevler arasında sonlandırılmadan yeniden kullanılması;

**(d)** Yeni görevlerin, iş parçacığı oluşturma/sonlandırma maliyeti olmaksızın, bir nesil sayacı (generation counter) veya eşdeğer senkronizasyon mekanizması aracılığıyla dağıtılması;

**(e)** İş parçacıklarının, düşük güç tüketimli bekleme döngüsü (spin-wait) ile görev beklemesi ve görev geldiğinde mikrosaniye-altı gecikmeyle başlatılması; söz konusu bekleme döngüsünün, belirli bir tekrar eşiği aşıldığında (örneğin 256 döngü) işlemci talimatı (yield, pause) veya işletim sistemi çağrısı ile güç tüketimini azaltan bir geri-çekilme (backoff) mekanizması içermesi;

**(f)** Eş-zamanlı çoklu iş parçacığı (Hyper-Threading / SMT) destekleyen işlemcilerde, aynı fiziksel çekirdeği paylaşan mantıksal çekirdeklerin (sibling threads) donanım topoloji bilgisi (core_id, thread_siblings veya eşdeğer) kullanılarak tespit edilmesi ve her fiziksel çekirdekten yalnızca bir mantıksal çekirdeğe iş parçacığı atanması suretiyle, eş-zamanlı çoklu iş parçacığı kaynaklı önbellek ve boru hattı çekişmesinin ortadan kaldırılması.

---

### Talep 3 — Bellek-Optimize Edilmiş Model Yükleme ve Çıkarım

Büyük yapay sinir ağı modellerinin sınırlı bellekli cihazlarda çalıştırılması için bir bellek yönetim yöntemi olup, aşağıdaki adımları içerir:

**(a)** Modelin ternary ağırlıklarının, kalıcı depolama ortamında (disk/flash) bulunduğu sıkıştırılmış biçimden ara bir tam-hassasiyet temsiline (full-precision representation) dönüştürülmeksizin, hesaplama sırasında doğrudan sıkıştırılmış biçimleriyle erişilerek işlenmesi; burada ağırlıkların sistem belleğine aktarım yönteminden (bellek eşleme, doğrudan okuma veya başka bir mekanizma) bağımsız olarak, sıkıştırılmış formattan tam-hassasiyet formatına toplu bir çözme (bulk unpack) adımının bulunmaması;

**(b)** Çıkarım sürecinde kullanılan ara hesaplama tamponlarının (buffer), model yükleme sırasında bir kez tahsis edilmesi ve modelin tüm katmanları boyunca yeniden kullanılması;

**(c)** Ardışık katmanlar arasında veri aktarımının, bellek kopyalama yerine işaretçi (pointer) değiştirme veya eşdeğer sıfır-kopyalama (zero-copy) tekniği yoluyla gerçekleştirilmesi;

**(d)** (a), (b) ve (c) adımlarının kombinasyonu ile, modelin disk üzerindeki boyutunun ötesinde ek bellek tüketiminin minimize edilmesi.

---

## Bağımlı Talepler

### Talep 1'e Bağımlı Talepler

**Talep 4.** Talep 1'e bağımlı olup, adım (a)'daki paketleme formatının, her bellek baytında 4 adet ternary değer barındırdığı ve her değerin 2 bit ile temsil edildiği bir format olduğu yöntem.

**Talep 5.** Talep 1'e bağımlı olup, adım (d)'deki çarpmasız işlemin, SIMD (Single Instruction Multiple Data) vektör talimatları kullanılarak, tek bir talimat döngüsünde birden fazla ternary-giriş çiftinin eşzamanlı işlendiği yöntem.

**Talep 6.** Talep 5'e bağımlı olup, SIMD hesaplamanın şu alt-adımları içerdiği yöntem:

  (i) sıkıştırılmış baytlardan ternary değerlerin bit kaydırma ve maskeleme ile çıkarılması;

  (ii) çıkarılan ternary değerler kullanılarak giriş vektörünün çarpmasız yöntemle işlenmesi;

  (iii) dar tamsayı sonuçlarının komşu çift toplama yoluyla daha geniş tamsayı temsiline genişletilmesi;

  (iv) vektör elemanlarının yatay toplama ile skaler sonuca indirgenmesi.

**Talep 7.** Talep 1'e bağımlı olup, adım (a)'daki sıkıştırılmış formattan tek bir okuma işlemiyle birden fazla çıkış nöronuna ait ternary değerlerin eşzamanlı elde edildiği yöntem.

**Talep 8.** Talep 1'e bağımlı olup, yöntemin ayrıca, her bir doğrusal (linear) katmanın girişine uygulanan ayrı bir normalizasyon katmanı (per-linear normalization) içerdiği ve bu normalizasyonun çıkarım sırasında ternary ağırlıklarla birlikte uygulandığı yöntem.

**Talep 9.** Talep 1'e bağımlı olup, çıkarım sürecindeki ardışık matematiksel işlemlerin (aktivasyon fonksiyonu ve eleman-bazlı çarpma; normalizasyon ve doğrusal dönüşüm dahil) tek bir bellek geçişinde (single memory pass) birleştirilerek (fused) gerçekleştirildiği ve ara sonuçların ayrı bir bellek alanına yazılmadığı yöntem.

**Talep 10.** Talep 1'e bağımlı olup, yöntemin ayrıca, anahtar-değer (key-value) önbelleğindeki geçmiş token bilgilerinin, norma göre normalizasyon, ortogonal rotasyon ve skaler kuantizasyon adımlarıyla sıkıştırıldığı ve son N tokenın sıkıştırılmadan tam hassasiyette tutulduğu bir hibrit önbellek yönetimi içerdiği yöntem.

**Talep 10a.** Talep 1'e bağımlı olup, yöntemin, modelin doğrusal dikkat (linear attention) katmanlarındaki yinelemeli durum güncelleme (recurrent state update) hesaplamalarının vektör talimatları (SIMD) kullanılarak hızlandırıldığı; burada:

  (i) durum bozunması (state decay) işleminin, durum matrisinin her satırının bir bozunma katsayısı vektörü ile eleman-bazlı çarpılması yoluyla gerçekleştirildiği;

  (ii) anahtar-değer bellek hesaplamasının (kv_mem), sorgu vektörü ile durum matrisi arasındaki iç çarpımın birleşik çarpma-toplama (fused multiply-add, FMA) talimatları ile gerçekleştirildiği;

  (iii) çıkış hesaplamasının, sütun-bazlı (column-wise) erişim yerine satır-bazlı (row-wise) erişim düzenine dönüştürülerek önbellek isabet oranının artırıldığı

yöntem.

---

### Talep 2'ye Bağımlı Talepler

**Talep 11.** Talep 2'ye bağımlı olup, adım (a)'daki çekirdek performans tespitinin, işletim sistemi tarafından raporlanan maksimum çekirdek frekanslarının karşılaştırılması yoluyla yapıldığı ve belirli bir eşik değerinin (%90-99 arası) üzerindeki çekirdeklerin yüksek performanslı olarak sınıflandırıldığı yöntem.

**Talep 12.** Talep 2'ye bağımlı olup, adım (d)'deki nesil sayacının atomik tamsayı (atomic integer) olarak gerçekleştirildiği ve iş parçacıklarının sayaç değişimini tespit ederek yeni göreve geçiş yaptığı; söz konusu mekanizmanın kilit tabanlı (mutex/lock) senkronizasyon kullanmaksızın, yalnızca atomik okuma-yazma ve bellek bariyerleri ile gerçekleştirildiği (lock-free) yöntem.

**Talep 12a.** Talep 2'ye bağımlı olup, adım (f)'deki HT sibling tespitinin, işletim sistemi tarafından sağlanan topoloji bilgisinden (sysfs core_id, cpuid, veya eşdeğer arayüz) elde edilen fiziksel çekirdek numaralarının karşılaştırılması yoluyla gerçekleştirildiği yöntem.

---

### Talep 3'e Bağımlı Talepler

**Talep 13.** Talep 3'e bağımlı olup, yalnızca modelin normalizasyon parametreleri ve gömme (embedding) tablosunun düşük-hassasiyet formatından (bf16/f16) tam-hassasiyet formatına (f32) dönüştürüldüğü, ternary ağırlıkların ise modelin tüm çıkarım süreci boyunca sıkıştırılmış formatta kaldığı yöntem.

---

## Sistem Talepleri

**Talep 14.** Ternary ağırlıklı bir yapay sinir ağı modelini gerçek zamanlı çalıştırmak için bir sistem olup:

- GPU içermeyen veya GPU kullanmayan bir işlem cihazı;
- Cihazın kalıcı depolama biriminde saklanan, ternary ağırlıkları sıkıştırılmış formatta barındıran bir model dosyası;
- Talep 1'deki yöntemle ternary matris çarpması gerçekleştiren bir hesaplama bileşeni;
- Talep 2'deki yöntemle iş parçacığı yöneten bir zamanlama bileşeni;
- Talep 3'deki yöntemle bellek yöneten bir yükleme bileşeni

içeren sistem.

**Talep 15.** Talep 14'e bağımlı olup, işlem cihazının bir mobil telefon, tablet veya gömülü sistem olduğu sistem.

---

## Entegre Pipeline Talebi

**Talep 16.** Ternary ağırlıklı bir yapay sinir ağı modelinin kaynak-kısıtlı bir cihazda çalıştırılması için entegre bir çıkarım pipeline'ı olup, aşağıdaki bileşenlerin tek bir süreç (process) içinde birleştirilmesini içerir:

**(a)** Giriş metnini token dizisine dönüştüren, harici kütüphane bağımlılığı olmayan, tümleşik bir tokenizer bileşeni;

**(b)** Talep 1'deki yöntemle ternary matris çarpması gerçekleştiren bir hesaplama bileşeni;

**(c)** Talep 2'deki yöntemle iş parçacığı yöneten bir zamanlama bileşeni;

**(d)** Talep 3'deki yöntemle bellek yöneten bir yükleme bileşeni;

**(e)** Üretilen tokenları gerçek zamanlı olarak akış (streaming) yoluyla çıktılayan bir üretim bileşeni;

**(f)** Söz konusu bileşenlerin, modelin parametre sayısının en az 1 milyar olduğu durumlarda, grafik işlem birimi kullanmaksızın saniyede en az 1 token üretim hızına ulaşacak şekilde entegre edilmesi.

---

## Dolanma Senaryoları Analizi

| Dolanma Girişimi | Hangi Talep Engeller | Açıklama |
|-----------------|---------------------|----------|
| Farklı SIMD ISA (ARM NEON, RISC-V V, SVE) | Talep 1(d), 5 | ISA belirtilmemiş, "SIMD vektör talimatları" genel |
| `read()` ile yükleme, mmap kullanmama | Talep 1(b), 3(a) | "aktarım yönteminden bağımsız" açıkça yazılı |
| XOR/subtract/LUT ile ternary hesaplama | Talep 1(d) | "dahil ancak bunlarla sınırlı olmamak üzere" tüm çarpmasız teknikleri kapsıyor |
| OS-level thread priority (nice/QoS/cgroups) | Talep 2(b) | "önceliklendirme, çekirdek maskesi veya eşdeğer mekanizmalar" |
| Condition variable (mutex/futex) ile dispatch | Talep 2(d) | "nesil sayacı veya eşdeğer senkronizasyon mekanizması" |
| Pointer swap yerine ring buffer | Talep 3(c) | "işaretçi değiştirme veya eşdeğer sıfır-kopyalama tekniği" |
| 3-bit veya 8-bit paketleme (2-bit değil) | Talep 1(a) | "birden fazla ternary değerin tek bellek birimine paketlenmesi" — bit sayısı belirtilmemiş |
| 8 nöron per byte (4 değil) | Talep 1(a), 7 | Talep 1(a) geniş; Talep 4 spesifik ama bağımlı |
| Farklı model (Llama, Mistral, Gemma ternary) | Tüm talepler | Model-agnostik yazım, "ternary ağırlıklı yapay sinir ağı" |
| Fused ops yerine ayrı ayrı hesaplama | Talep 9 | "tek bellek geçişinde birleştirilmiş" |
| Per-linear norm yerine farklı normalizasyon | Talep 8 | Bağımlı talep, Talep 1 bağımsız olarak ayakta |
| Aynı sonuç tamamen farklı bileşenlerle | Talep 16 | Pipeline bütünlüğü korunuyor |
| big.LITTLE (ARM) çekirdek ayrımı | Talep 2(a)(b) | "performans kapasitesi tespiti" big.LITTLE'ı da kapsıyor |
| P-core yerine benchmark ile çekirdek seçimi | Talep 2(a) | "mikro-benchmark" açıkça listeleniyor |

---

## Talep Hiyerarşisi

```
Talep 1 (Ana yöntem — ternary çıkarım)              ← EN KRİTİK
├── Talep 4   (4-per-byte paketleme)
├── Talep 5   (SIMD vektör talimatları)
│   └── Talep 6   (SIMD alt-adımları)
├── Talep 7   (çoklu nöron per okuma)
├── Talep 8   (per-linear normalizasyon)
├── Talep 9   (fused operations)
├── Talep 10  (hibrit KV cache)
└── Talep 10a (SIMD linear attention recurrence)     ← YENİ

Talep 2 (Thread yönetimi)                            ← GÜÇLÜ
├── Talep 11  (frekans-bazlı çekirdek tespiti)
├── Talep 12  (lock-free atomic generation counter)
└── Talep 12a (HT sibling dedup)                     ← YENİ

Talep 3 (Bellek yönetimi)                            ← GÜÇLÜ
└── Talep 13 (seçici format dönüşümü)

Talep 14 (Sistem talebi)                             ← GENİŞ KORUMA
└── Talep 15 (mobil cihaz)

Talep 16 (Entegre pipeline)                          ← YEDEK KORUMA
```

---

## Kanıtlar ve Destekleyici Veriler

### Performans Geçmişi (Non-Obvious Kanıtı)

8B model (Qwen3-8B-BitNet, full attention, 36 katman) ile ilk optimizasyon adimlari:

```
v1: Naive scalar                  36.00  s/token   0.028 tok/s      1x
v2: Pre-quant + 2 thread          12.97  s/token   0.077 tok/s    2.8x
v3: 4-neuron + thread pool        10.36  s/token   0.096 tok/s    3.5x
v4: AVX2 SIMD                      1.44  s/token   0.69  tok/s     25x
v5: AVX2 maddubs                   0.093 s/token  10.7   tok/s    385x
v6: P-core pin + LTO + fuse        0.056 s/token  17.9   tok/s    638x
```

Hibrit model (GwenBitNet-2B, GDN + Full Attn) ile 3 tur optimizasyon:

```
Round 0 (baseline):     34.0 tok/s decode,  50  tok/s prefill    1x
Round 1 (matmul opt):   40.0 tok/s decode,  65  tok/s prefill    1.17x
Round 2 (lock-free):    61.0 tok/s decode,  81  tok/s prefill    1.79x
Round 3 (AVX2 GDN):     65.0 tok/s decode,  115 tok/s prefill    1.91x
```

9B hibrit model (GwenBitNet-9B, GDN + Full Attn, 32 katman):

```
Round 0 (baseline):      9.8 tok/s decode,  13.4 tok/s prefill    1x
Round 1 (matmul opt):    11.4 tok/s decode,  14.7 tok/s prefill    1.16x
Round 2 (lock-free):     16.5 tok/s decode,  20.1 tok/s prefill    1.68x
Round 3 (AVX2 GDN):      17.0 tok/s decode,  28.0 tok/s prefill    1.73x
```

9B modelde DDR5-4800 bant genisliginin %86'si kullanilmakta olup, donanim limiti (memory bandwidth wall) duvarina ulasilmistir.

### Benchmark Sonuclari

Ayni yontem, farkli model boyutlari ve mimarilerde (i9-13900H, 6 P-core, DDR5-4800):

| Model | Mimari | Parametre | Model Boyutu | Decode Hizi | Peak RAM |
|-------|--------|-----------|-------------|-------------|----------|
| GwenBitNet-2B | Hybrid (GDN + Full Attn, 24L) | ~2.2B | 1.5 GB | **65 tok/s** | 521 MB |
| GwenBitNet-9B | Hybrid (GDN + Full Attn, 32L) | ~9.2B | 3.8 GB | **17 tok/s** | 2.0 GB |
| GwenBitNet-8B | Full Attention (36L) | ~8.2B | 3.1 GB | **17.9 tok/s** | 5.4 GB |

### Boyut Karsilastirmasi (Genel)

| Metrik | bf16 Orijinal | Bu Bulusla (Ternary) | Oran |
|--------|--------------|---------------------|------|
| Agirlik formati | BFloat16 (16-bit) | Ternary (1.58-bit) | ~10x |
| Model boyutu | N GB | **~N/10 GB** | ~10x |
| GPU gerekli mi? | Evet (pratik) | **Hayir** | -- |
| Telefonda calisir mi? | Hayir | **Evet** | -- |

Ornek: 2B model (bf16: ~4.2 GB, GPU) -> ternary: 1.5 GB, CPU-only, 521 MB RAM, 65 tok/s.
Ornek: 9B model (bf16: ~18 GB, GPU) -> ternary: 3.8 GB, CPU-only, 2.0 GB RAM, 17 tok/s.
Ornek: 8B model (bf16: ~16.4 GB, GPU) -> ternary: 3.1 GB, CPU-only, 5.4 GB RAM, 17.9 tok/s.

---

## Patent Avukatına Notlar

1. **"Dahil ancak bunlarla sınırlı olmamak üzere" ifadesi:** ABD'de kabul görür, Avrupa'da daha kısıtlı yorumlanabilir. Türkiye genelde ABD'ye yakın ama avukat doğrulamalı.

2. **Non-obvious kanıtı:** 638x hız artışı (8B), 65 tok/s (2B), 17 tok/s (9B, DDR5 %86 utilization). Mevcut araçlar (llama.cpp, bitnet.cpp) bu modelleri hiç çalıştıramıyor (hybrid GDN mimarisi, farklı pack layout, per-linear RMSNorm). Lock-free spinwait pool + HT sibling dedup kombinasyonu tek başına %68 hız artışı sağladı.

3. **Mevcut tekniklerden farkı:** Bireysel teknikler (SIMD, mmap, thread pool) bilinen. Ama spesifik kombinasyonları ve ternary LLM inference'a uygulanması yeni. Yöntem birden fazla model boyutu (2B-9B) ve mimaride (full attention, hybrid GDN+attention) uygulanabilirliğini kanıtlamış durumda. Özellikle GDN recurrence'ın SIMD ile vektörleştirilmesi ve satır-bazlı çıkış transpose'u tamamen yeni.

4. **Kanıt kaynakları:** Git commit geçmişi, v1→v6 optimizasyon adımları, benchmark logları, çalışan kaynak kod.

5. **Acil uyarı:** GitHub repo public ise, başvuru tarihinden önce yayın sayılır. Grace period: TR — yok, US — 12 ay, EP — yok. Başvuruyu en kısa sürede yapın.

6. **PCT başvurusu:** Uluslararası koruma için PCT (Patent Cooperation Treaty) düşünülmeli. Tek başvuruyla 150+ ülkede koruma başlatılabilir.

7. **Talep dili:** Bu taslak Türkçe hazırlanmıştır. PCT/US başvurusu için İngilizce'ye profesyonel çeviri gereklidir. Teknik terimlerin çevirisinde patent çevirmeni kullanılmalıdır.
