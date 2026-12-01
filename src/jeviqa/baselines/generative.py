"""Generative (System-2 style) evaluation: free-form explanation + scores via generate(). Latency baseline only."""
from __future__ import annotations

import torch

from ..data.collator import build_chat_text

GEN_PROMPT = ('This image was generated from the prompt: "{prompt}". First describe its visual quality and its '
              "consistency with the prompt, then give a quality score (1-5) and an alignment score (1-5).")


@torch.no_grad()
def generate_explanations(backbone, images, prompts, device, max_new_tokens: int = 256):
    texts = [build_chat_text(backbone.processor, GEN_PROMPT.format(prompt=p)) for p in prompts]
    enc = backbone.processor(text=texts, images=images, padding=True, return_tensors="pt").to(device)
    with backbone._autocast(device):
        out = backbone.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[:, enc["input_ids"].shape[1]:]
    n_tokens = int((new != backbone.processor.tokenizer.pad_token_id).sum())
    return backbone.processor.batch_decode(new, skip_special_tokens=True), n_tokens
