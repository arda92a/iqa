# Jev-IQA

**Calibrated System-1 Decision Heads for Ultra-Fast, Non-Generative AIGC Quality Assessment**

Her şey tek bir merkezi config'ten ([configs/config.yaml](configs/config.yaml)) yönetilir ve sadece Python
scriptleriyle çalıştırılır. Metrikler Weights & Biases'a adım ve epoch bazında gider.

- Deney sırası ve Deney 1'in detayları: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- Araştırma planı: [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md)

## Kurulum (sunucu)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # CUDA sürümüne göre
pip install -e ".[dev,modelscope]"
wandb login
```
İsteğe bağlı: `pip install flash-attn --no-build-isolation` ve config'te `model.attn_implementation: flash_attention_2`.

## Merkezi config

`configs/config.yaml` içinde:

| Bölüm | Ne kontrol eder |
|---|---|
| `experiment:` | Hangi deney koşacak (`configs/experiments/<ad>.yaml`, bu dosyanın üstüne uygulanır) |
| `paths:` | `data_root`, `output_root`, `hf_home`, `hf_endpoint` (sunucudaki büyük disk yolları) |
| `wandb:` | proje, entity, `mode` (online/offline/disabled), tag'ler, log sıklığı, tahmin tabloları |
| `method`, `model`, `qalign`, `head`, `loss`, `data`, `train`, `calibration`, `latency` | Tüm deneylerin varsayılanları |

Öncelik sırası `config.yaml` → `experiments/<ad>.yaml` → komut satırı. Herhangi bir anahtar komut satırından
ezilebilir:

```bash
python scripts/04_train.py experiment=exp00_smoke train.lr=5e-5 wandb.mode=offline
```

## Adımlar

```bash
python scripts/01_download_data.py      # aktif deneyin veri setleri -> <data_root>/raw   (--all, --datasets ..., --list)
python scripts/02_prepare_data.py       # kolon eşleme raporu + annotations.jsonl + split dosyaları
python scripts/03_download_models.py    # aktif deneyin modeli -> HF cache
python scripts/04_train.py              # eğitim + val (epoch 0 = zero-shot) + test + kalibrasyon + latency
python scripts/05_evaluate.py --ckpt <run>/best --eval aigiqa20k:official_seed0:test
python scripts/06_benchmark_speed.py --methods qalign jev generative --data aigiqa20k:official_seed0:test
```
Çoklu GPU: `accelerate launch --num_processes 4 --mixed_precision bf16 scripts/04_train.py`

Crash sonrası devam: her `train.checkpoint_every_steps` (varsayılan 100) adımda `<run>/resume/` güncellenir
(LoRA + optimizer + scheduler + veri konumu). `python scripts/04_train.py train.resume_from=<run_dir>` aynı
adımdan, aynı batch sırasıyla ve aynı W&B run'ına devam eder. `resume/` yoksa `best/` (son epoch sonu) kullanılır.
Uzun koşuları `tmux` içinde başlat.

Yardımcılar: `scripts/inspect_dataset.py <ad>` (tablo/kolon kontrolü), `scripts/predict.py` (CSV'den skor),
`scripts/aggregate_results.py <output_root>/<exp>` (çoklu split için ortalama ± std).

Her run şunu üretir: `<output_root>/<exp_name>/<run_tag>/{train.log, config.yaml, val_history.json, best/}`.
`best/` içinde `trainable.pt` (sadece LoRA ve başlık ağırlıkları), `calibration.json`, `val_metrics.json`,
`test_metrics.json` (latency dahil) ve `pred_*.csv` bulunur.

## W&B'ye ne gidiyor

| Eksen | Anahtarlar |
|---|---|
| `trainer/global_step` | `train/loss`, `train/lr`, `train/grad_norm`, `train/epoch` (+ metoda özel loss parçaları) |
| `epoch` | `epoch/train_loss`, `epoch/minutes`, `val/<task>/{srcc,plcc,krcc,rmse,...}`, `val/<task>/calib_raw/*`, `val/best_score` (epoch 0 = zero-shot) |
| final / summary | `test/<task>/*`, `test/<task>/calib_T/*`, `cross/<ad>/*`, `latency/bs{N}/{ms_per_image,images_per_s,peak_mem_gb}`, `calibration/T_*`, `best/*` |
| media | `predictions/<split>` tablosu, `scatter/<split>/<task>` (MOS ve tahmin) |

## Metotlar

| `method` | Açıklama |
|---|---|
| `qalign` | Orijinal LM head. Cevap token'larında CE ile eğitim; skor 5 seviye kelimesinin logit-softmax'ının beklenen değeri; görev başına bir forward (Deney 1) |
| `jev` | LM head yerine görev başına kalibre edilmiş karar başlığı (attention pooling, 5 bin üzerinde dağılım); tüm görevler tek forward'da |

## Veri setleri ([configs/data/datasets.yaml](configs/data/datasets.yaml))

| Dataset | Görev | Kaynak (2026-12'de doğrulandı) | Boyut |
|---|---|---|---|
| AGIQA-3K | quality + align (+std) | HF `chaofengc/IQA-Toolbox-Datasets` + GitHub `data.csv` | ~100 MB |
| AIGCIQA2023 | quality + align + authenticity | HF `IntMeGroup/AIGCIQA2023` | ~900 MB |
| AIGIQA-20K | quality | ModelScope `lcysyzxdxc/AIGCQA-30K-Image` + HF `strawhat/aigciqa-20k` (MOS + resmi split) | ~17 GB |

## Testler

```bash
pytest -q
```
Testler GPU ya da model gerektirmez.
