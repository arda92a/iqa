# Deney Sırası

Her deney `configs/experiments/expNN_*.yaml` dosyasıdır ve `configs/config.yaml` içindeki
`experiment:` satırıyla (veya `python scripts/04_train.py experiment=...` ile) seçilir.
Tüm sonuçlar W&B'de `jev-iqa` projesinde, her deney kendi `group`'unda toplanır.

| # | Config | Durum | Ne ölçüyor |
|---|---|---|---|
| 0 | `exp00_smoke` | Her sunucu kurulumunda bir kez | Pipeline sağlam mı (3B, 64 örnek, 1 epoch) |
| 1 | `exp01_qalign_baseline` | Bitti | LM-head baseline: doğruluk + latency (AIGIQA-20K) |
| 2 | `exp02_linear_mse` | **Sıradaki** | LM head bypass: son gizli durum → Linear → skaler, MSE |
| 3+ | (birlikte belirlenecek) | — | Jev karar başlıkları ve ablation'lar (`configs/experiments/drafts/`) |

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
