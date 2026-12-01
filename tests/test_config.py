from pathlib import Path

from jeviqa.config import EXPERIMENTS_DIR, experiment_name, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_all_experiments_load_on_top_of_central():
    for p in sorted(EXPERIMENTS_DIR.rglob("*.yaml")):
        cfg = load_config([f"experiment={experiment_name(p)}"])
        assert cfg.exp_name and cfg.tasks and cfg.model.name_or_path and cfg.method in ("jev", "qalign"), p
        assert Path(cfg.paths.data_root).is_absolute()


def test_central_default_is_exp01():
    cfg = load_config()
    assert cfg.experiment == "exp01_qalign_baseline" and cfg.exp_name == "exp01_qalign_baseline"
    assert cfg.method == "qalign" and cfg.tasks == ["quality"]
    assert cfg.data.train[0].name == "aigiqa20k" and cfg.wandb.project == "jev-iqa"


def test_overrides_and_chains():
    cfg = load_config(["experiment=exp00_smoke", "train.lr=3e-5", "data.train.0.split=official_seed1"])
    assert cfg.exp_name == "exp00_smoke" and cfg.method == "qalign" and cfg.model.name_or_path.endswith("3B-Instruct")
    assert cfg.train.lr == 3e-5 and cfg.data.train[0].split == "official_seed1"
    cfg = load_config(["experiment=drafts/ablations/qwen3b"])
    assert cfg.method == "jev" and cfg.exp_name == "abl_qwen3b" and cfg.data.cross_eval[0].name == "aigciqa2023"
