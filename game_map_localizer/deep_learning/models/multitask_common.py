from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MultitaskSegformerOutput:
    semantic_logits: torch.Tensor
    visibility_logits: torch.Tensor


def known_bg_probability(semantic_logits: torch.Tensor, visibility_logits: torch.Tensor) -> torch.Tensor:
    p_bg = torch.softmax(semantic_logits, dim=1)[:, 0]
    p_clear = torch.softmax(visibility_logits, dim=1)[:, 0]
    return p_bg * p_clear
