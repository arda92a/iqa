# Deney Sırası

Her deney `configs/experiments/expNN_*.yaml` dosyasıdır ve `configs/config.yaml` içindeki
`experiment:` satırıyla (veya `python scripts/04_train.py experiment=...` ile) seçilir.
Tüm sonuçlar W&B'de `jev-iqa` projesinde, her deney kendi `group`'unda toplanır.

| # | Config | Durum | Ne ölçüyor |
|---|---|---|---|
| 0 | `exp00_smoke` | Her sunucu kurulumunda bir kez | Pipeline sağlam mı (3B, 64 örnek, 1 epoch) |
| 1 | `exp01_qalign_baseline` | Bitti | LM-head baseline: doğruluk + latency (AIGIQA-20K) |
| 2 | `exp02_linear_mse` | Bitti | LM head bypass: son gizli durum → Linear → skaler, MSE |
| 3 | `exp03_dist_mlp_l1` | Bitti (test SRCC 0.8515 / PLCC 0.7432) | Faz 2: 2 katmanlı MLP → 5 olasılık, skor = Σ j·p_j, sadece L1 |
| 4 | `exp04_lowres` | Bitti (test SRCC 0.8825 / PLCC 0.9080) | Deney 2, görseller küçültülerek: detay görmek puanı etkiliyor mu |
| 5a | `exp05a_prompt` | Hazır | Prompt'u soruya düz metin olarak eklemenin kazancı (5b'nin kontrolü) |
| 5b | `exp05b_evidence` | **Sıradaki** | Görsel skoru + kelime kanıtıyla prompt düzeltmesi |
| 6+ | (birlikte belirlenecek) | — | Soft label / kalibrasyon kayıpları, çok görev, ablation'lar (`drafts/`) |

> Doğruluk metrikleri (SRCC/PLCC/KRCC/RMSE) her zaman modelin kendi (T=1) tahmininden hesaplanır;
> temperature yalnızca kalibrasyon metriklerini (`calib_T`) etkiler, T'li skor `with_T` altında ayrıca durur.
> Not: bu düzeltmeden önceki Deney 1 test sayıları (0.8790 / 0.9031) T=3.06 uygulanmış tahminden hesaplandı.

---

## Deney 1: Klasik LM-head / logit baseline (Q-Align mantığı)

| | |
|---|---|
| Model | Qwen2.5-VL-7B-Instruct. Ek başlık yok, orijinal LM head (LoRA r=16, sadece LLM katmanları) |
| Prompt | `Rate the overall quality of this image: excellent, good, fair, poor, bad.` |
| Cevap (eğitim) | `The quality of this image is <level>.` (MOS [1,5] → 5 eşit aralık: bad…excellent) |
| Kayıp | Cevap token'larında standart next-token cross-entropy (`qalign.loss_on: answer`) |
| Skor | Prompt + `The quality of this image is` → 5 seviye token'ının logit'leri → softmax → Σ pᵢ·i (1..5) |
| Veri | AIGIQA-20K resmi NTIRE split: train 14k / val 2k / test 4k (`official_seed0`) |
| Kayıt | epoch 0 = **zero-shot** (eğitimsiz), her epoch val, en iyi checkpoint ile test, kalibrasyon, latency (bs 1 ve 8) |

Seviye token'ları Qwen2.5 tokenizer'ında doğrulandı, her biri tek token:
`bad=3873, poor=7852, fair=6624, good=1661, excellent=9073`.

### Çalıştırma

```bash
python scripts/01_download_data.py          # AIGIQA-20K (~17 GB)
python scripts/02_prepare_data.py
python scripts/03_download_models.py
python scripts/04_train.py experiment=exp00_smoke    # smoke test
python scripts/04_train.py                            # Deney 1 (config.yaml -> experiment)
```
Çoklu GPU: `accelerate launch --num_processes 4 --mixed_precision bf16 scripts/04_train.py`

Sadece zero-shot sayısı (eğitimsiz) istenirse: `python scripts/04_train.py train.epochs=0 run_tag=zeroshot`

### W&B'de bakılacaklar
- `val/quality/srcc`, `val/quality/plcc` (x ekseni `epoch`; epoch 0 = zero-shot)
- `epoch/train_loss`, `train/loss`, `train/lr`
- Final: `test/quality/{srcc,plcc,krcc,rmse}`, `test/quality/calib_T/ece`, `latency/bs1/ms_per_image`, `latency/bs8/images_per_s`
- `predictions/test` tablosu ve `scatter/test/quality`

### Makale tablosu için kaydedilecekler
SRCC / PLCC (test, zero-shot ve fine-tuned), ms/görsel (bs=1), görsel/s (bs=8), GPU modeli (`latency/gpu` summary'de).

### Sonuç (L4 24 GB, g6.2xlarge, run `20261201-094938`)

| | val SRCC | val PLCC | test SRCC | test PLCC |
|---|---|---|---|---|
| Zero-shot (epoch 0) | 0.6957 | 0.7066 | – | – |
| Epoch 1 | 0.8680 | 0.9016 | | |
| Epoch 2 (best) | 0.8728 | 0.9036 | **0.8790** | **0.9031** |

Latency (L4): bs1 946 ms/görsel (forward 926), bs8 1063 ms/görsel; peak 16.4 / 18.6 GB. Kalibrasyon T = 3.06.
Not: epoch 2, crash sonrası `best/` (epoch 1 sonu) üzerinden devam ettirildi (AdamW momentleri sıfırlandı).

---

## Deney 2: Ham regresyon başlığı (vanilla linear head + MSE)

| | |
|---|---|
| Model | Qwen2.5-VL-7B-Instruct + LoRA (Deney 1 ile aynı). LM head **kullanılmaz** |
| Başlık | Son LLM katmanında **son token'ın** gizli durumu (3584-d) → `Linear(3584 → 1)` → skaler skor |
| Kayıp | Standart MSE, hedef MOS [1, 5] |
| Prompt | Deney 1 ile birebir aynı soru (cevap prefix'i yok; son token = asistan turunun başı) |
| Başlangıç | Linear ağırlık 0, bias 3.0 (skala ortası). Eğitimsiz model sabit 3.0 verir, bu yüzden zero-shot epoch 0 yok |
| Hiperparametre | Deney 1 ile aynı (bs 2 × accum 8, LoRA lr 1e-4, 2 epoch). Başlık lr 1e-3 |
| Kayıt | Her epoch val, test, latency. Dağılım olmadığı için kalibrasyon/ECE yok |

Deney 1'e göre tek değişken: **kelime-logit + CE** yerine **doğrusal başlık + MSE**.

```bash
python scripts/04_train.py                      # config.yaml -> experiment: exp02_linear_mse
```

### Sonuç (L4, run `20261203-061805`)

| | val SRCC | val PLCC | test SRCC | test PLCC |
|---|---|---|---|---|
| Epoch 2 (best) | 0.8738 | 0.9125 | **0.8808** | **0.9072** |

Latency (L4): bs1 921 ms/görsel, bs8 1059 ms/görsel; peak 16.4 / 18.6 GB.
Deney 1 ile fark (+0.002 SRCC, +0.004 PLCC) tek seed ve 4000 görselde gürültü seviyesinde: **berabere**.
Hız da aynı (ikisi de görev başına tek forward).

---

## Deney 3: Jev-style ayrık olasılık başlığı (MLP → 5 olasılık, sadece L1)

| | |
|---|---|
| Model | Qwen2.5-VL-7B-Instruct + LoRA (Deney 1/2 ile aynı). LM head kullanılmaz |
| Başlık | Son token'ın son katman gizli durumu → `Linear(3584→1024) → GELU → Linear(1024→5)` |
| Çıktı | p = softmax(logits), skor Q̂ = Σ_{j=1..5} j·p_j |
| Kayıp | Sadece **L1(Q̂, MOS)**. Dağılımın şekli denetlenmez (soft label / KL yok) |
| Başlangıç | Son katman sıfır → p uniform → Q̂ = 3.0 (zero-shot epoch 0 yok) |
| Hiperparametre | Deney 2 ile aynı (bs 2 × 8, LoRA lr 1e-4, başlık lr 1e-3, 2 epoch) |
| Kayıt | Her epoch val, test, latency + **kalibrasyon** (val'da T, ECE/NLL/coverage@90, unc–err SRCC) |

Soru: skaler sıkıştırma yerine dağılımın beklenen değerine geçmek ifade gücü katıyor mu (Deney 2 vs 3)?
Not: Deney 2 tek doğrusal katman + MSE, Deney 3 MLP + L1. Farkı yalnızca "dağılım vs skaler"a bağlamak için
kontrol koşusu: `regression.head=mlp regression.loss=l1` (aynı MLP ve kayıp, skaler çıktı).

```bash
python scripts/04_train.py                      # config.yaml -> experiment: exp03_dist_mlp_l1
```

---

## Deney 4: Çözünürlük kontrolü

**Hipotez:** Detay görmek puanı iyileştirir. "Belirsizse yakından bak" yöntemi buna dayanıyor.

> **Düzeltme (2026-12-29).** Deney 1-3'te config'teki `max_pixels: 401408` uygulanmamış: kod sınırı `size={...}` ile
> veriyordu, transformers 5 bunu sessizce yok sayıyor. Yani Deney 1-3 **tam çözünürlükte** koştu (1024x1024 → 1369 token).
> Birbirleriyle karşılaştırmaları geçerli. İlk Deney 4 (`exp04_highres`, run `20261229-091736`) bu yüzden Deney 2'nin
> tekrarıydı ve 930. adımda durduruldu. Artık sınır model yüklenirken ölçülüyor, uygulanmazsa eğitim başlamıyor.

Durdurulan koşunun epoch 1 val sonucu (aynı seed, batch 2×8 yerine 1×16):

| | SRCC | PLCC |
|---|---|---|
| Deney 2 | 0.86800 | 0.90566 |
| `exp04_highres` | 0.86804 | 0.90583 |

| | |
|---|---|
| Tek fark | `model.max_pixels` 12845056 (fiilen sınırsız) → 401408 (en fazla 512 token) |
| Bellek ayarı | batch 2×8 → 1×16, eval batch 1, latency bs 1 ve 2 (sonucu değiştirmediği yukarıda) |
| Diğer her şey | Deney 2 ile aynı |

**Karar kuralı** (ilk halinin aynısı; düşük çözünürlük sonucu görülmeden yazıldı). A = düşük çözünürlük, B = Deney 2.
A'da küçültülen görsellerde B-A test SRCC farkı:
- en az +0.005 ve %95 GA'nın altı 0'ın üstünde → hipotez desteklenir, yöntemi kur.
- aksi halde → bu yönü bırak.

Güven aralığı eğitim seed'i farkını içermez; olumlu sonuç yayından önce en az 3 seed ile doğrulanmalı.

```bash
python scripts/04_train.py                      # config.yaml -> experiment: exp04_lowres
python scripts/compare_runs.py outputs/exp04_lowres/<run> outputs/exp02_linear_mse/20261203-061805
```

### Sonuç (L4, run `20261229-140701`): hipotez desteklenmedi

| | val SRCC | val PLCC | test SRCC | test PLCC |
|---|---|---|---|---|
| Epoch 1 | 0.8677 | 0.9075 | | |
| Epoch 2 | 0.8731 | 0.9119 | **0.8825** | **0.9080** |

Eşleştirilmiş karşılaştırma, test SRCC (A = düşük çözünürlük, B = Deney 2):

| Görseller | n | A | B | B-A | %95 GA |
|---|---|---|---|---|---|
| Hepsi | 4000 | 0.8825 | 0.8808 | -0.0016 | [-0.0037, +0.0004] |
| A'da küçültülen | 1965 | 0.7342 | 0.7381 | +0.0040 | [-0.0042, +0.0127] |
| A'da küçültülmeyen | 2035 | 0.8395 | 0.8344 | -0.0051 | [-0.0084, -0.0021] |

- Karar kuralının iki koşulu da sağlanmadı (+0.0040 < 0.005, GA 0'ı içeriyor) → bu yön bırakıldı.
- Bu, etkinin sıfır olduğunu kanıtlamaz: GA +0.0127'ye kadar bir farkı dışlamıyor, tek seed var.
- Testte iki modelin de aynı boyutta gördüğü görsellerde 0.005'lik ters yönde fark var. Eğitim kaynaklı oynama aranan etki kadar büyük.
- Eğitim ~17.5 yerine ~9 s/adım. Latency bs1 361, bs2 352 ms/görsel (Deney 2'nin 921 ms'si eski kodla ölçüldü, doğrudan kıyaslanmaz).

### Hızlandırma (L4'te gerçek eğitim döngüsüyle ölçüldü, aynı boyutlarda yapay görseller, 4-10 adım)

| Kod / ayar | s/adım (16 görsel) |
|---|---|
| Deney 2 ayarı, eski kod (batch 2x8) | ~38-40 |
| Batch 1x16, eski kod | ~28 |
| Batch 1x16, yeni kod | **~14.5** (gerçek eğitimde ~17.5) |

Üç satır da tam çözünürlükte (yukarıdaki düzeltmeye bak).

- Donmuş vision tower'da boşa yapılan geri yayılım kapatıldı (transformers 5 `enable_input_require_grads` tetikliyordu).
- `model.activation_budget_gb` (3 GB): sığdığı kadar LLM katmanı checkpoint'siz çalışır, yeniden hesaplama azalır.
- Kayıp ve LoRA gradyanlarının değişmediği `tests/test_speedups.py` ile doğrulanır.

---

## Deney 5: Prompt'u modele vermek

**Neden:** AIGIQA-20K puanlayıcıları görseli prompt'uyla birlikte gördü ve kalite ile uyumu tek puanda birleştirdi
([makale](https://arxiv.org/abs/2404.03407)). Deney 1-4 modele prompt'u hiç vermedi. Ön ölçüm (300 val görseli, Deney 4):
dondurulmuş Qwen'in "prompt'a uyuyor mu" sinyali eklenince SRCC 0.868 → 0.879, PLCC 0.932 → 0.938 (5-fold doğrusal füzyon);
sinyal ile artık hata arasında Spearman 0.19, %95 GA [0.08, 0.29].

### 5b: Kelime kanıtıyla füzyon (`method: evidence`)

```
[görsel] soru [Q] prompt: [S] w1 ... wn [E] kapanış sorusu -> [A]

s_img = Linear(h_Q)                                   Q prompt'tan önce: nedensel LLM'de prompt'u göremez
e_i   = log p(w_i | görsel, w_<i) - log p(w_i | w_<i)  dondurulmuş orijinal Qwen, bir kez hesaplanıp saklanır
z     = Σ softmax(attention(v_i)) v_i                 v_i = [kelimenin gizli durumu, e_i özellikleri]
skor  = s_img + MLP([z, h_A])
kayıp = MSE(skor, MOS) + 0.5 · MSE(s_img, MOS)
```

| | |
|---|---|
| Aynı kalan | Backbone, LoRA, çözünürlük, veri, seed, epoch, lr, batch: Deney 4 ile aynı |
| Maliyet | Kanıt için dondurulmuş modelle görsel başına bir ek geçiş. Raporlanan latency bunu **içermez**, süreyi kanıt scripti yazar |
| Yakın işler | Kanıt sinyali: VisualGPTScore (2306.01879), PromptEcho (2604.12652). Prompt füzyonu: IP-IQA, PCQA, MST-CLIPIQA, TSP-MGS |
| Yenilik durumu | Bu birleşim taramada bulunmadı; arXiv taraması eksik (bazı sorgular hata verdi), iddia öncesi tamamlanmalı |

**Karar kuralı (sonuç görülmeden yazıldı).** 5b, 5a'yı test SRCC'de en az +0.005 geçmeli ve %95 GA'nın altı 0'ın üstünde olmalı.
5b'nin yalnızca Deney 4'ü geçmesi prompt'un işe yaradığını gösterir, mimarinin değil. Olumlu sonuçta ayrıca:
`evidence.use_evidence=false` ablation'ı ve en az 3 seed.

```bash
python scripts/prompt_evidence.py experiment=exp05b_evidence   # bir kez; önce kendi kontrolünü yapar, kesilirse devam eder
python scripts/04_train.py experiment=exp05b_evidence
python scripts/04_train.py experiment=exp05a_prompt
python scripts/compare_runs.py outputs/exp05a_prompt/<run> outputs/exp05b_evidence/<run>
```

**Eğitim öncesi ölçüm (2026-12-30, 200 val görseli, gerçek 7B).** İlk kontrol (aynı görsel, doğru/yanlış prompt) %78 ile 0.80
eşiğinin altında kaldı. Bu kontrol farklı metinleri kıyasladığı için aynı prompt, doğru/yanlış görsel olarak düzeltildi: %93.5.
Eşik değişmedi. **Uyarı:** ortalama kelime kanıtının MOS ile SRCC'si 0.315, ama Deney 4'ün artık hatasıyla ilişkisi yok
(-0.016, p=0.83). Yani basit ortalama ek bilgi taşımıyor; kanıtın katkısı öğrenilen ağırlıklandırmaya bağlı ve belirsiz.
