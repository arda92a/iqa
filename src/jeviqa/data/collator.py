"""Batch collation for both methods.

* JevCollator    : one conversation per image (prompt-conditioned), soft-label targets for the heads.
* QAlignCollator : train -> one conversation per (image, labelled task) with the level answer + LM labels;
                   eval  -> per task, prompt + response prefix ("The quality of this image is").
Both return `targets` = {mos (B,T), soft (B,T,K), mask (B,T)} for metrics / calibration.
"""
from __future__ import annotations

import math

import torch

from .soft_labels import gaussian_soft_label


def build_chat_text(processor, user_text: str, assistant_prefix: str | None = None) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text + assistant_prefix if assistant_prefix else text


def build_answer_suffix(processor, user_text: str, answer: str) -> str:
    """Exact text the chat template appends after the generation prompt for `answer` (incl. end-of-turn)."""
    prompt = build_chat_text(processor, user_text)
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]
    full = processor.apply_chat_template(messages, tokenize=False)
    if full.startswith(prompt):
        return full[len(prompt):]
    eos = processor.tokenizer.eos_token or ""
    return answer + eos


class TargetBuilder:
    def __init__(self, tasks, num_bins: int = 5, default_sigma: float = 0.5, use_rater_std: bool = True,
                 min_sigma: float = 0.15):
        self.tasks, self.K = list(tasks), num_bins
        self.default_sigma, self.use_rater_std, self.min_sigma = default_sigma, use_rater_std, min_sigma

    def __call__(self, items: list[dict]) -> dict:
        B, T = len(items), len(self.tasks)
        mos = torch.full((B, T), float("nan"))
        soft = torch.zeros((B, T, self.K))
        for b, it in enumerate(items):
            for ti, t in enumerate(self.tasks):
                v, std = it["labels"].get(t, (float("nan"), None))
                if v is None or math.isnan(v):
                    continue
                sigma = std if (self.use_rater_std and std) else self.default_sigma
                mos[b, ti] = v
                soft[b, ti] = torch.from_numpy(gaussian_soft_label(v, max(float(sigma), self.min_sigma), self.K))
        return {"mos": mos, "soft": soft, "mask": ~torch.isnan(mos)}


class JevCollator:
    def __init__(self, processor, tasks, prompt_template: str, targets: TargetBuilder):
        self.processor, self.tasks, self.template, self.targets = processor, list(tasks), prompt_template, targets

    def text_for(self, prompt: str) -> str:
        return build_chat_text(self.processor, self.template.format(prompt=prompt or "(no prompt available)"))

    def __call__(self, items: list[dict]) -> dict:
        texts = [self.text_for(it["prompt"]) for it in items]
        enc = self.processor(text=texts, images=[it["image"] for it in items], padding=True, return_tensors="pt")
        return {"inputs": dict(enc), "targets": self.targets(items),
                "ids": [it["id"] for it in items], "datasets": [it["dataset"] for it in items]}


def level_index(mos: float, num_levels: int, binning: str = "equal_interval") -> int:
    """MOS in [1, K] -> level index 0..K-1."""
    if binning == "equal_interval":  # Q-Align: K equal-width intervals over [1, K]
        width = (num_levels - 1) / num_levels
        return int(min(max((mos - 1.0) // width, 0), num_levels - 1))
    if binning == "round":
        return int(min(max(round(mos), 1), num_levels)) - 1
    raise ValueError(f"unknown binning {binning}")


class QAlignCollator:
    def __init__(self, processor, tasks, qcfg, targets: TargetBuilder, train: bool):
        self.processor, self.tasks, self.targets, self.train = processor, list(tasks), targets, train
        self.levels = list(qcfg.levels)
        self.prompts = {t: qcfg.prompts[t] for t in self.tasks}
        self.responses = {t: qcfg.responses[t] for t in self.tasks}
        self.prefixes = {t: r.split("{level}")[0].rstrip() for t, r in self.responses.items()}
        self.binning = qcfg.get("binning", "equal_interval")
        self.loss_on = qcfg.get("loss_on", "answer")
        tok = processor.tokenizer
        self.level_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in self.levels]

    def user_text(self, task: str, prompt: str) -> str:
        return self.prompts[task].format(prompt=prompt or "(no prompt available)")

    def __call__(self, items: list[dict]) -> dict:
        meta = {"targets": self.targets(items), "ids": [it["id"] for it in items],
                "datasets": [it["dataset"] for it in items]}
        if self.train:
            return {**meta, **self._train_batch(items)}
        inputs = {}
        for t in self.tasks:
            texts = [build_chat_text(self.processor, self.user_text(t, it["prompt"]), self.prefixes[t])
                     for it in items]
            inputs[t] = dict(self.processor(text=texts, images=[it["image"] for it in items], padding=True,
                                            return_tensors="pt"))
        return {**meta, "inputs": inputs}

    def _train_batch(self, items: list[dict]) -> dict:
        tok = self.processor.tokenizer
        texts, images, answers, lvl = [], [], [], []
        for it in items:
            for t in self.tasks:
                v = it["labels"].get(t, (float("nan"), None))[0]
                if v is None or math.isnan(v):
                    continue
                k = level_index(v, len(self.levels), self.binning)
                user = self.user_text(t, it["prompt"])
                suffix = build_answer_suffix(self.processor, user, self.responses[t].format(level=self.levels[k]))
                texts.append(build_chat_text(self.processor, user) + suffix)
                images.append(it["image"])
                answers.append(tok(suffix, add_special_tokens=False).input_ids)
                lvl.append(k)
        if not texts:
            raise ValueError("batch without any labelled task")
        enc = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        ids = enc["input_ids"]
        labels = torch.full_like(ids, -100)
        for i, ans in enumerate(answers):
            n = len(ans)
            if ids[i, -n:].tolist() != ans:
                raise RuntimeError("answer tokens do not match the end of the sequence (padding side must be left)")
            if self.loss_on == "level":
                pos = [j for j, a in enumerate(ans) if a == self.level_ids[lvl[i]]]
                labels[i, ids.shape[1] - n + pos[0]] = ids[i, ids.shape[1] - n + pos[0]]
            else:
                labels[i, -n:] = ids[i, -n:]
        return {"inputs": dict(enc), "model_kwargs": {"lm_labels": labels}}
