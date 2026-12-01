"""Q-Align-style baseline: the VLM's ORIGINAL LM head, no extra parameters besides (optional) LoRA.

Training : standard next-token cross-entropy on the answer "The quality of this image is <level>."
Inference: prompt + "The quality of this image is" -> next-token logits of the 5 level words
           -> softmax -> expected level (1..5). One forward pass PER TASK.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from ..utils.logging import get_logger
from .backbone import VLMBackbone
from .base import IQAModel

log = get_logger(__name__)


class LevelTokenIQA(IQAModel):
    method = "qalign"

    def __init__(self, cfg: DictConfig, backbone: VLMBackbone | None = None):
        levels = list(cfg.qalign.levels)
        super().__init__(cfg, len(levels))
        self.backbone = backbone or VLMBackbone(cfg.model)
        tok = self.backbone.processor.tokenizer
        ids = []
        for w in levels:
            enc = tok.encode(" " + w, add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError(f"level word '{w}' is not a single token ({enc}); choose other level words")
            ids.append(enc[0])
        self.register_buffer("level_ids", torch.tensor(ids), persistent=False)
        log.info(f"level tokens: {dict(zip(levels, ids))}")

    def forward(self, inputs: dict, lm_labels: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if lm_labels is not None:
            return {"lm_loss": self.lm_loss(inputs, lm_labels)}
        # eval: inputs = {task: processor batch ending with the response prefix}
        out = {}
        for t in self.tasks:
            if t in inputs:
                logits = self.backbone.lm_logits(inputs[t], keep=1)[:, -1]
                out[t] = logits.float()[:, self.level_ids]
        return out

    def lm_loss(self, inputs: dict, labels: torch.Tensor) -> torch.Tensor:
        """CE on labelled (answer) positions. Left padding => answers sit at the end of every row."""
        L = labels.shape[1]
        labelled = (labels != -100).any(0).nonzero()
        start = int(labelled.min())                      # first labelled position over the batch
        keep = L - start + 1                             # logits for positions start-1 .. L-1
        logits = self.backbone.lm_logits(inputs, keep=keep)
        shift_logits = logits[:, :-1].float()            # predict tokens at positions start .. L-1
        shift_labels = labels[:, start:]
        return F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1),
                               ignore_index=-100)
