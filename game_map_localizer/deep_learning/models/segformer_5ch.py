from __future__ import annotations

import torch
from torch import nn
from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerModel


class Segformer5Channel(nn.Module):
    def __init__(self, num_labels: int = 2, pretrained: bool = True, extra_scale: float = 0.1, input_channels: int = 5):
        super().__init__()
        if pretrained:
            try:
                self.model = SegformerForSemanticSegmentation.from_pretrained(
                    "nvidia/mit-b0", num_labels=num_labels, ignore_mismatched_sizes=True
                )
            except Exception:
                self.model = SegformerForSemanticSegmentation(SegformerConfig(num_labels=num_labels))
        else:
            self.model = SegformerForSemanticSegmentation(SegformerConfig(num_labels=num_labels))
        # Transformers 5.x stores the four stages under `segformer.stages`.
        patch = self.model.segformer.stages[0].patch_embeddings.proj
        old = patch.weight.detach().clone()
        if input_channels not in (3, 5):
            raise ValueError("input_channels must be 3 or 5")
        new = nn.Conv2d(input_channels, patch.out_channels, patch.kernel_size, patch.stride, patch.padding, bias=patch.bias is not None)
        with torch.no_grad():
            new.weight[:, :3] = old
            mean = old.mean(dim=1)
            if input_channels == 5:
                new.weight[:, 3] = extra_scale * mean
                new.weight[:, 4] = extra_scale * mean
            if patch.bias is not None:
                new.bias.copy_(patch.bias.detach())
        self.model.segformer.stages[0].patch_embeddings.proj = new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).logits
