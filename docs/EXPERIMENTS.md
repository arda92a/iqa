# Deney Sırası

Her deney `configs/experiments/expNN_*.yaml` dosyasıdır ve `configs/config.yaml` içindeki
`experiment:` satırıyla (veya `python scripts/04_train.py experiment=...` ile) seçilir.
Tüm sonuçlar W&B'de `jev-iqa` projesinde, her deney kendi `group`'unda toplanır.

| # | Config | Durum | Ne ölçüyor |
|---|---|---|---|
| 0 | `exp00_smoke` | Her sunucu kurulumunda bir kez | Pipeline sağlam mı (3B, 64 örnek, 1 epoch) |
| 1 | `exp01_qalign_baseline` | **Sıradaki** | LM-head baseline: doğruluk + latency (AIGIQA-20K) |
| 2+ | (birlikte belirlenecek) | — | Jev karar başlıkları ve ablation'lar (`configs/experiments/drafts/`) |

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
