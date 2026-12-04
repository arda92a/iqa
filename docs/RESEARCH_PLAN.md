# Jev-IQA: Araştırma Planı

## 1. Hipotez

> VLM'leri AIGC IQA için metin üretmeye ya da kelime-logit'lerini yorumlamaya zorlamak gereksiz.
> AIGC değerlendirmesini **System-1 kalibre karar problemi** olarak kurarsak, tek prefill pass'te birden çok
> boyutu (quality, alignment) aynı anda, **kalibre belirsizlikle** ve daha düşük gecikmeyle tahmin edebiliriz.

Katkılar (makaledeki iddialar bunlarla sınırlı tutulmalı):
1. **Tek pass, çok başlık**: quality + alignment (+ authenticity) için ortak, paylaşımlı prefill; görev başına ayrı prompt/pass yok.
2. **Dağılım çıkışı + kalibrasyon**: soft-label hedefleri (rater std'si), temperature scaling, ECE/NLL/coverage ve
   belirsizlik–hata korelasyonu ilk sınıf sonuç olarak raporlanır.
3. **Doğruluk–gecikme Pareto'su**: aynı backbone üzerinde Jev vs level-logit (Q-Align tarzı) vs generatif.

## 2. Dikkat edilmesi gereken noktalar (reviewer'ın soracakları)

- **Hız iddiası**: Q-Align / DeQA-Score zaten metin *üretmez*. Çıkarımda tek forward + level-token logit kullanırlar.
  Bunlara karşı gerçek kazanç ≈ *görev sayısı* kadar (2 görev → ~2×) artı batch verimliliği. **5–10× iddiası ancak
  generatif / reasoning tabanlı değerlendiricilere** (CoT açıklama üreten modeller, R1-tarzı IQA) karşı geçerli.
  `scripts/06_benchmark_speed.py` üç modu da ölçüyor. Tabloda hangisine karşı kaç kat olduğunu açıkça yaz.
- **"Halüsinasyonsuz"**: Doğru ifade *deterministik, serbest metin içermeyen çıktı*. Halüsinasyon iddiası yerine
  run-to-run kararlılık (prompt varyasyonu altında skor varyansı) ölçülebilir. Bu, eklenebilecek iyi bir deney.
- **Yenilik riski**: MLLM özelliklerinin üstüne regresyon/MLP başlığı koyan AIGC-IQA çalışmaları var (ör. MLLM
  semantik özelliklerini kullanan MA-AGIQA ve NTIRE 2024 AIGC yarışmasındaki birçok çözüm). Fark yaratan şey
  *kalibrasyon + tek-pass çoklu karar + Pareto analizi* olmalı. Göndermeden önce 2025–2026 literatürünü (özellikle
  "regression head on MLLM", "distribution-based IQA", "calibrated IQA") tekrar tara.
- Jev / Visual-Jev çerçevesine yapılan atıfları kendi kaynaklarınızdan doğrulayıp ekleyin.

## 3. Deneyler

### 3.1 Ana tablo: intra-dataset (SRCC / PLCC, 5 split ortalama ± std)

| Yöntem | AGIQA-3K Q | AGIQA-3K A | AIGCIQA2023 Q | AIGCIQA2023 A | AIGIQA-20K Q |
|---|---|---|---|---|---|
| LM-head level-token, zero-shot + fine-tuned (Deney 1, `exp01_qalign_baseline`) | | | | | 0.879 / 0.903 |
| Linear head + MSE (Deney 2, `exp02_linear_mse`) | | | | | 0.881 / 0.907 |
| MLP → 5 olasılık, L1 (Deney 3, `exp03_dist_mlp_l1`) | | | | | |
| Literatürden: CLIP tabanlı (IPCE, CLIP-AGIQA…), Q-Align, DeQA-Score, MA-AGIQA… | makalelerden | | | | |
| **Jev-IQA (Qwen2.5-VL-7B)** | `drafts/agiqa3k_qwen7b` | | `drafts/aigciqa2023_qwen7b` | | `drafts/aigiqa20k_qwen7b` |
| Jev-IQA joint | `drafts/joint_qwen7b` | | | | |

Not: Literatürdeki split protokolleri farklı (çoğu 80/20, val yok). Karşılaştırmada protokolü belirt. Gerekirse
`configs/data/datasets.yaml` içinde `ratios: [0.8, 0.0, 0.2]` + val'i train'den ayırarak eşleştir.

### 3.2 Cross-dataset genelleme
AGIQA-3K → AIGCIQA2023, AIGCIQA2023 → AGIQA-3K, AIGIQA-20K → ikisi. Bunlar `data.cross_eval` ile otomatik yapılıyor.

### 3.3 Kalibrasyon tablosu
ECE, NLL, %90 coverage, aralık genişliği, unc–err SRCC; *T öncesi ve sonrası*. Karşılaştırma için:
hard-label ablation (`abl_hard_labels`), KL'siz/yalnız-KL (`abl_kl_only`).
Reliability diagram ve "belirsizliğe göre reddet" (selective prediction) eğrisi: `pred_*.csv` içindeki `*_std` ile.

### 3.4 Hız / bellek (aynı GPU, bs=1 ve bs=8)
`scripts/06_benchmark_speed.py` → ms/img, img/s, peak GB, ×(Jev'e göre). Generatif modda ortalama üretilen token sayısı da raporlanır.

### 3.5 Ablation'lar (`configs/experiments/drafts/ablations/`)
| Config | Soru |
|---|---|
| `linear_probe` | Dondurulmuş VLM ne kadarını zaten biliyor? |
| `pooling_last` / `pooling_attn` | Pointer/pooling tasarımı |
| `hard_labels` | Soft-label dağılım modellemesinin kalibrasyona etkisi |
| `kl_only` | PLCC + fidelity ranking loss'ların katkısı |
| `single_task_quality` / `single_task_align` | Çok başlıklı ortak eğitim yardımcı mı? |
| `multilayer` | Ara LLM katmanları (kalite ipuçları orta katmanlarda olabilir) |
| `qwen3b` / `llava_next` | Backbone ölçeği / ailesi |

## 4. Zaman çizelgesi önerisi
1. Hafta 1: veri + smoke test + AGIQA-3K seed0 (hiperparametre taraması: lr, pooling, max_pixels)
2. Hafta 2: 5-split ana sonuçlar (3 veri seti) + zero-shot baseline + hız benchmark
3. Hafta 3: ablation'lar + cross-dataset + kalibrasyon analizleri
4. Hafta 4: literatür karşılaştırması, figürler (Pareto, reliability), yazım

## 5. Olası genişletmeler
- AIGCIQA2023 JSON'undaki insan açıklamaları (`a1`) ile yardımcı açıklama başlığı. System-1 skor kalır, açıklama opsiyonel olur.
- Daha büyük alignment verisi (ör. EvalMuse-40K): registry'ye yeni girdi ekleyerek
- Görüntü-başına adaptif temperature (input-dependent calibration)
- Conformal prediction ile garantili skor aralıkları
