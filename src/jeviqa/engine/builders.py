"""Builders shared by train / evaluate / benchmark: collators, loaders, criteria (dispatch on cfg.method)."""
from __future__ import annotations

from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from ..data.collator import JevCollator, QAlignCollator, TargetBuilder
from ..data.dataset import IQADataset


def entries(cfg: DictConfig, key: str) -> list[dict]:
    e = cfg.data.get(key)
    if e is None:
        e = cfg.data.train
    return OmegaConf.to_container(e, resolve=True)


def num_bins(cfg: DictConfig) -> int:
    if cfg.method == "qalign":
        return len(cfg.qalign.levels)
    if cfg.method == "dist":
        return int(cfg.dist.num_bins)
    return int(cfg.head.num_bins)


def build_collator(cfg: DictConfig, processor, train: bool):
    targets = TargetBuilder(cfg.tasks, num_bins(cfg), float(cfg.labels.default_sigma),
                            bool(cfg.labels.use_rater_std), float(cfg.labels.min_sigma))
    if cfg.method == "qalign":
        return QAlignCollator(processor, cfg.tasks, cfg.qalign, targets, train=train)
    if cfg.method == "evidence":
        from ..data.evidence import EvidenceCollator

        return EvidenceCollator(processor, cfg, targets)
    if cfg.method in ("regression", "dist"):
        return JevCollator(processor, cfg.tasks, cfg[cfg.method].prompt, targets)
    return JevCollator(processor, cfg.tasks, cfg.prompt_template, targets)


def build_dataset(cfg: DictConfig, ents: list[dict], part: str, train: bool) -> IQADataset:
    max_n = cfg.data.max_train_samples if train else cfg.data.max_eval_samples
    return IQADataset(ents, part, cfg.tasks, max_samples=max_n, seed=int(cfg.seed))


def build_loader(cfg: DictConfig, processor, ents: list[dict], part: str, train: bool) -> DataLoader:
    return DataLoader(
        build_dataset(cfg, ents, part, train),
        batch_size=int(cfg.train.batch_size if train else cfg.train.eval_batch_size),
        shuffle=train,
        drop_last=train,
        num_workers=int(cfg.data.num_workers),
        collate_fn=build_collator(cfg, processor, train),
        pin_memory=True,
    )


def build_criterion(cfg: DictConfig):
    from ..losses import EvidenceLoss, JevLoss, LMLoss, RegressionLoss

    if cfg.method == "qalign":
        return LMLoss()
    if cfg.method == "regression":
        return RegressionLoss(cfg.tasks, str(cfg.regression.get("loss", "mse")))
    if cfg.method == "evidence":
        return EvidenceLoss(cfg.tasks, float(cfg.evidence.w_image))
    if cfg.method == "dist":
        return RegressionLoss(cfg.tasks, str(cfg.dist.get("loss", "l1")), int(cfg.dist.num_bins))
    return JevLoss(cfg.tasks, int(cfg.head.num_bins), cfg.loss.w_kl, cfg.loss.w_plcc, cfg.loss.w_rank,
                   OmegaConf.to_container(cfg.loss.task_weights, resolve=True))
