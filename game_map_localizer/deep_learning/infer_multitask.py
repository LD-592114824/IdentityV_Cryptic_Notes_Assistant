from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from deep_learning.data.multitask_dataset import RGB_MEAN, RGB_STD, build_distance_channel, letterbox_image
from deep_learning.models.segformer_multitask_5ch import SegformerB0Multitask5ch, known_bg_probability


def _prepare_input(
    rgb_roi: np.ndarray,
    structure_mask: np.ndarray,
    size: tuple[int, int] = (576, 960),
    distance_clip: float = 64.0,
) -> tuple[torch.Tensor, tuple[int, int]]:
    if not isinstance(rgb_roi, np.ndarray) or rgb_roi.ndim != 3 or rgb_roi.shape[0] <= 0 or rgb_roi.shape[1] <= 0:
        raise ValueError(f"SegFormer 输入 ROI 为空或格式无效: shape={getattr(rgb_roi, 'shape', None)}")
    if not isinstance(structure_mask, np.ndarray) or structure_mask.ndim < 2 or structure_mask.size == 0:
        raise ValueError(f"SegFormer 结构掩膜为空或格式无效: shape={getattr(structure_mask, 'shape', None)}")
    original_shape = rgb_roi.shape[:2]
    image_bgr = cv2.cvtColor(rgb_roi, cv2.COLOR_RGB2BGR)
    image_bgr = letterbox_image(image_bgr, size, cv2.INTER_LINEAR, (0, 0, 0))
    structure = letterbox_image((structure_mask > 0).astype(np.uint8) * 255, size, cv2.INTER_NEAREST, 0)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - RGB_MEAN) / RGB_STD
    structure_channel = (structure > 0).astype(np.float32)
    distance_channel = build_distance_channel(structure, distance_clip)
    x = np.concatenate([rgb.transpose(2, 0, 1), structure_channel[None], distance_channel[None]], axis=0)
    return torch.from_numpy(x[None].astype(np.float32)), original_shape


def _unletterbox(prob: np.ndarray, original_shape: tuple[int, int]) -> np.ndarray:
    if not isinstance(prob, np.ndarray) or prob.ndim != 2 or prob.size == 0:
        raise ValueError(
            f"SegFormer 输出概率图为空或格式无效: shape={getattr(prob, 'shape', None)}, "
            f"original_shape={original_shape}"
        )
    out_h, out_w = prob.shape[:2]
    h, w = original_shape
    if h <= 0 or w <= 0 or out_h <= 0 or out_w <= 0:
        raise ValueError(f"SegFormer 概率图尺寸非法: output={prob.shape}, original={original_shape}")
    scale = min(out_w / max(w, 1), out_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    new_w = min(out_w, new_w)
    new_h = min(out_h, new_h)
    y0 = (out_h - new_h) // 2
    x0 = (out_w - new_w) // 2
    cropped = prob[y0:y0 + new_h, x0:x0 + new_w]
    if cropped.size == 0:
        raise ValueError(
            f"SegFormer 反 letterbox 得到空 crop: output={prob.shape}, original={original_shape}, "
            f"crop={(x0, y0, new_w, new_h)}"
        )
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def load_multitask_model(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
    backbone: str = "nvidia/mit-b0",
    decoder_hidden_size: int = 256,
) -> SegformerB0Multitask5ch:
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(str(checkpoint_path), map_location="cpu")
    model_state = state.get("model", state)
    head_style = "legacy" if "semantic_head.weight" in model_state else "production"
    model = SegformerB0Multitask5ch(
        backbone=backbone,
        decoder_hidden_size=decoder_hidden_size,
        pretrained=False,
        head_style=head_style,
    )
    model.load_state_dict(model_state, strict=True)
    model.to(resolved_device)
    model.eval()
    return model


@torch.no_grad()
def predict_fog_background_multitask(
    model: SegformerB0Multitask5ch,
    rgb_roi: np.ndarray,
    structure_mask: np.ndarray,
    size: tuple[int, int] = (576, 960),
    threshold: float = 0.5,
    distance_clip: float = 64.0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    resolved_device = torch.device(device or next(model.parameters()).device)
    x, original_shape = _prepare_input(rgb_roi, structure_mask, size=size, distance_clip=distance_clip)
    x = x.to(resolved_device)
    outputs = model(x)
    sem_prob = torch.softmax(outputs.semantic_logits, dim=1)[0].detach().cpu().numpy()
    vis_prob = torch.softmax(outputs.visibility_logits, dim=1)[0].detach().cpu().numpy()
    known_prob = known_bg_probability(outputs.semantic_logits, outputs.visibility_logits)[0].detach().cpu().numpy()

    known_prob = _unletterbox(known_prob, original_shape)
    p_structure = _unletterbox(sem_prob[1], original_shape)
    p_fog = _unletterbox(vis_prob[2], original_shape)
    p_transition = _unletterbox(vis_prob[1], original_shape)
    return {
        "known_bg_probability": known_prob.astype(np.float32),
        "structure_probability": p_structure.astype(np.float32),
        "fog_probability": p_fog.astype(np.float32),
        "transition_probability": p_transition.astype(np.float32),
        "known_bg_mask": (known_prob >= threshold).astype(np.uint8) * 255,
        "fog_mask": (p_fog >= threshold).astype(np.uint8) * 255,
        "transition_mask": (p_transition >= threshold).astype(np.uint8) * 255,
    }
