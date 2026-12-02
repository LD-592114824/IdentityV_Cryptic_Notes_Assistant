from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from deep_learning.models.multitask_common import MultitaskSegformerOutput, known_bg_probability


class SharedSegformerDecoder(nn.Module):
    def __init__(self, in_channels: list[int], hidden_size: int = 256) -> None:
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv2d(ch, hidden_size, kernel_size=1) for ch in in_channels])
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_size * len(in_channels), hidden_size, kernel_size=1, bias=False),
            nn.GroupNorm(32, hidden_size),
            nn.GELU(),
            nn.Dropout2d(0.1),
        )

    def forward(self, features: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.Tensor:
        target_size = features[0].shape[-2:]
        projected = []
        for feature, projection in zip(features, self.projections):
            x = projection(feature)
            if x.shape[-2:] != target_size:
                x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
            projected.append(x)
        return self.fuse(torch.cat(projected, dim=1))


class ProductionSegformerHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(128, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SegformerB0MultitaskRGB(nn.Module):
    def __init__(
        self,
        backbone: str = "nvidia/mit-b0",
        decoder_hidden_size: int = 256,
        pretrained: bool = True,
        semantic_classes: int = 2,
        visibility_classes: int = 3,
        tiny: bool = False,
        head_style: str = "production",
    ) -> None:
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            wrapper = SegformerForSemanticSegmentation.from_pretrained(
                backbone,
                num_labels=semantic_classes,
                ignore_mismatched_sizes=True,
            )
        else:
            if tiny:
                config = SegformerConfig(
                    num_labels=semantic_classes,
                    depths=[1, 1, 1, 1],
                    hidden_sizes=[16, 32, 64, 128],
                    decoder_hidden_size=decoder_hidden_size,
                )
            else:
                config = SegformerConfig(
                    num_labels=semantic_classes,
                    depths=[2, 2, 2, 2],
                    hidden_sizes=[32, 64, 160, 256],
                    decoder_hidden_size=decoder_hidden_size,
                    sr_ratios=[8, 4, 2, 1],
                    num_attention_heads=[1, 2, 5, 8],
                    mlp_ratios=[4, 4, 4, 4],
                    hidden_act="gelu",
                    hidden_dropout_prob=0.0,
                    attention_probs_dropout_prob=0.0,
                    drop_path_rate=0.10,
                )
            wrapper = SegformerForSemanticSegmentation(config)

        self.segformer = wrapper.segformer
        patch = self.segformer.stages[0].patch_embeddings.proj
        if patch.in_channels != 3:
            raise RuntimeError(f"RGB-only V3 requires a 3-channel patch embedding, got {patch.in_channels}")

        hidden_sizes = list(wrapper.config.hidden_sizes)
        self.decoder = SharedSegformerDecoder(hidden_sizes, decoder_hidden_size)
        if head_style == "legacy":
            self.semantic_head = nn.Conv2d(decoder_hidden_size, semantic_classes, kernel_size=1)
            self.visibility_head = nn.Conv2d(decoder_hidden_size, visibility_classes, kernel_size=1)
        elif head_style == "production":
            self.semantic_head = ProductionSegformerHead(decoder_hidden_size, semantic_classes)
            self.visibility_head = ProductionSegformerHead(decoder_hidden_size, visibility_classes)
        else:
            raise ValueError("head_style must be 'production' or 'legacy'")

    def forward(self, x: torch.Tensor) -> MultitaskSegformerOutput:
        if x.shape[1] != 3:
            raise RuntimeError(f"RGB-only V3 expects [B,3,H,W], got {tuple(x.shape)}")
        h, w = x.shape[-2:]
        outputs = self.segformer(pixel_values=x, output_hidden_states=True, return_dict=True)
        decoded = self.decoder(outputs.hidden_states)
        semantic_logits = F.interpolate(self.semantic_head(decoded), size=(h, w), mode="bilinear", align_corners=False)
        visibility_logits = F.interpolate(self.visibility_head(decoded), size=(h, w), mode="bilinear", align_corners=False)
        return MultitaskSegformerOutput(semantic_logits=semantic_logits, visibility_logits=visibility_logits)


__all__ = ["SegformerB0MultitaskRGB", "known_bg_probability"]
