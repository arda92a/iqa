from pathlib import Path

from jeviqa.config import EXPERIMENTS_DIR, experiment_name, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_all_experiments_load_on_top_of_central():
    for p in sorted(EXPERIMENTS_DIR.rglob("*.yaml")):
        cfg = load_config([f"experiment={experiment_name(p)}"])
        assert cfg.exp_name and cfg.tasks and cfg.model.name_or_path and cfg.method in ("jev", "qalign", "regression", "dist", "evidence"), p
        assert Path(cfg.paths.data_root).is_absolute()


def test_exp01_qalign_baseline():
    cfg = load_config(["experiment=exp01_qalign_baseline"])
    assert cfg.experiment == "exp01_qalign_baseline" and cfg.exp_name == "exp01_qalign_baseline"
    assert cfg.method == "qalign" and cfg.tasks == ["quality"]
    assert cfg.data.train[0].name == "aigiqa20k" and cfg.wandb.project == "jev-iqa"


def test_overrides_and_chains():
    cfg = load_config(["experiment=exp00_smoke", "train.lr=3e-5", "data.train.0.split=official_seed1"])
    assert cfg.exp_name == "exp00_smoke" and cfg.method == "qalign" and cfg.model.name_or_path.endswith("3B-Instruct")
    assert cfg.train.lr == 3e-5 and cfg.data.train[0].split == "official_seed1"
    cfg = load_config(["experiment=drafts/ablations/qwen3b"])
    assert cfg.method == "jev" and cfg.exp_name == "abl_qwen3b" and cfg.data.cross_eval[0].name == "aigciqa2023"


def test_exp02_inherits_exp01_setup():
    a, b = load_config(["experiment=exp01_qalign_baseline"]), load_config(["experiment=exp02_linear_mse"])
    assert b.method == "regression" and b.calibration.enabled is False
    assert b.regression.prompt == a.qalign.prompts.quality  # same question, only head + loss differ
    for k in ("batch_size", "grad_accum", "lr", "epochs"):
        assert a.train[k] == b.train[k]
    assert a.data.train == b.data.train and a.model.lora == b.model.lora


def test_exp04_changes_only_resolution_and_memory_split():
    a, b = load_config(["experiment=exp02_linear_mse"]), load_config(["experiment=exp04_lowres"])
    assert b.model.max_pixels == 512 * 28 * 28 and a.model.max_pixels > 1036 * 1036  # exp02 = full resolution
    assert a.model.min_pixels == b.model.min_pixels
    assert a.train.batch_size * a.train.grad_accum == b.train.batch_size * b.train.grad_accum
    for k in ("epochs", "lr", "head_lr", "weight_decay", "warmup_ratio"):
        assert a.train[k] == b.train[k]
    assert a.regression == b.regression and a.data == b.data and a.model.lora == b.model.lora and a.seed == b.seed


def test_exp05_differs_from_exp04_only_in_prompt_and_method():
    base = load_config(["experiment=exp04_lowres"])
    for name in ("exp05a_prompt", "exp05b_evidence"):
        c = load_config([f"experiment={name}"])
        assert c.model == base.model and c.data == base.data and c.train == base.train and c.seed == base.seed
    a = load_config(["experiment=exp05a_prompt"])
    assert a.method == "regression" and "a red hat" in a.regression.prompt.format(prompt="a red hat")
