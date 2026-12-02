from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .infer_multitask import predict_fog_background_multitask
from .models.segformer_5ch import Segformer5Channel
from .models.segformer_multitask_5ch import SegformerB0Multitask5ch


@dataclass(frozen=True)
class SegformerInferenceResult:
    probability: np.ndarray
    background_mask: np.ndarray
    fog_mask: np.ndarray
    model_family: str = "binary"
    model_variant: str = "binary_pilot"
    fog_probability: np.ndarray | None = None
    transition_probability: np.ndarray | None = None
    transition_mask: np.ndarray | None = None
    structure_probability: np.ndarray | None = None
    structure_mask: np.ndarray | None = None


def _normalize_rgb(image_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return (rgb - mean) / std


def _build_input(
    image_bgr: np.ndarray,
    channels: int,
    *,
    structure_mask: np.ndarray | None = None,
    distance_px: float = 32.0,
    input_size: tuple[int, int] = (192, 320),
) -> torch.Tensor:
    rgb = _normalize_rgb(image_bgr)
    if channels == 3:
        array = np.transpose(rgb, (2, 0, 1))
    elif channels == 5:
        if structure_mask is None:
            structure = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
        else:
            structure = np.asarray(structure_mask)
            if structure.shape[:2] != image_bgr.shape[:2]:
                structure = cv2.resize(
                    structure.astype(np.uint8),
                    (image_bgr.shape[1], image_bgr.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            structure = (structure > 0).astype(np.uint8)
        safe = cv2.dilate(structure, np.ones((3, 3), np.uint8), iterations=1)
        distance = cv2.distanceTransform((safe == 0).astype(np.uint8), cv2.DIST_L2, 5)
        array = np.concatenate([
            np.transpose(rgb, (2, 0, 1)),
            structure.astype(np.float32)[None],
            np.clip(distance / max(1e-6, float(distance_px)), 0.0, 1.0).astype(np.float32)[None],
        ], axis=0)
    else:
        raise ValueError("channels must be 3 or 5")
    tensor = torch.from_numpy(array[None].astype(np.float32))
    return torch.nn.functional.interpolate(
        tensor,
        size=input_size,
        mode="bilinear",
        align_corners=False,
    )


def _candidate_model_paths(localizer_root: Path) -> list[Path]:
    return [
        localizer_root / "runs" / "segformer_b0_pilot_full" / "channels_5" / f"fold_{fold}" / "best.pth"
        for fold in range(5)
    ]


def _multitask_model_paths(localizer_root: Path, variant: str) -> list[Path]:
    if variant == "production_148":
        return [
            localizer_root / "runs" / "production_v4_5ch_148" / f"fold_{fold}" / "best_ema.pth"
            for fold in range(5)
        ]
    if variant == "legacy_62":
        return [
            localizer_root / "runs" / "segformer_b0_multitask_5ch" / f"fold_{fold}" / "best.pth"
            for fold in range(5)
        ]
    if variant == "production_88":
        return [
        localizer_root / "runs" / "production_v1_88" / "final" / f"fold_{fold}" / "best_ema.pth"
        for fold in range(5)
        ]
    raise ValueError(f"Unknown multitask model variant: {variant}")


def _resolve_multitask_variant(localizer_root: Path, requested: str) -> str:
    aliases = {
        "148": "production_148",
        "production_148": "production_148",
        "production_v4_5ch_148": "production_148",
        "62": "legacy_62",
        "legacy_62": "legacy_62",
        "segformer_b0_multitask_5ch": "legacy_62",
        "88": "production_88",
        "production_88": "production_88",
        "production_v1_88": "production_88",
    }
    value = str(requested or "auto").strip().lower()
    if value != "auto":
        if value not in aliases:
            raise ValueError(
                "model_variant must be auto, production_148, legacy_62, or production_88"
            )
        variant = aliases[value]
        paths = _multitask_model_paths(localizer_root, variant)
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError(
                f"Incomplete SegFormer checkpoint set for {variant}: "
                + ", ".join(str(path) for path in paths if not path.is_file())
            )
        return variant
    # Preserve the historical auto-selection order for annotation and utility
    # callers. The main localization workflow requests production_148
    # explicitly when it builds the 62-vs-148 comparison.
    for variant in ("production_88", "legacy_62", "production_148"):
        if all(path.is_file() for path in _multitask_model_paths(localizer_root, variant)):
            return variant
    raise FileNotFoundError(f"No complete multitask SegFormer checkpoint set found under {localizer_root / 'runs'}")


def _multitask_head_style(state: dict[str, torch.Tensor]) -> str:
    return "legacy" if "semantic_head.weight" in state else "production"


def _checkpoint_stamp(paths: list[Path]) -> tuple[tuple[str, int, int], ...]:
    stamp = []
    for path in paths:
        if path.is_file():
            stat = path.stat()
            stamp.append((str(path), int(stat.st_mtime_ns), int(stat.st_size)))
    return tuple(stamp)


@lru_cache(maxsize=1)
def _load_models(localizer_root_value: str) -> tuple[list[Segformer5Channel], torch.device, int]:
    localizer_root = Path(localizer_root_value)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models: list[Segformer5Channel] = []
    for path in _candidate_model_paths(localizer_root):
        if not path.is_file():
            continue
        checkpoint = torch.load(path, map_location=device)
        channels = int(checkpoint.get("channels", 5))
        model = Segformer5Channel(pretrained=False, input_channels=channels)
        state = checkpoint.get("model") if isinstance(checkpoint, dict) else None
        if not isinstance(state, dict):
            continue
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        models.append(model)
    if not models:
        raise FileNotFoundError(f"No trained SegFormer checkpoints found under {localizer_root / 'runs' / 'segformer_b0_pilot_full'}")
    return models, device, channels


@lru_cache(maxsize=4)
def _load_multitask_models(
    localizer_root_value: str,
    model_variant: str,
    checkpoint_stamp: tuple[tuple[str, int, int], ...],
) -> tuple[list[SegformerB0Multitask5ch], torch.device]:
    localizer_root = Path(localizer_root_value)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models: list[SegformerB0Multitask5ch] = []
    for path in _multitask_model_paths(localizer_root, model_variant):
        if not path.is_file():
            continue
        checkpoint = torch.load(path, map_location=device)
        state = checkpoint.get("model") if isinstance(checkpoint, dict) else None
        if not isinstance(state, dict):
            continue
        model = SegformerB0Multitask5ch(pretrained=False, head_style=_multitask_head_style(state))
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        models.append(model)
    if not models:
        raise FileNotFoundError(f"No trained multitask SegFormer checkpoints found under {localizer_root / 'runs' / 'segformer_b0_multitask_5ch'}")
    return models, device


def _resolve_model_family(localizer_root: Path, requested: str, model_variant: str) -> str:
    family = str(requested or "auto").strip().lower()
    if str(model_variant or "auto").strip().lower() != "auto":
        return "multitask"
    if family == "auto":
        try:
            _resolve_multitask_variant(localizer_root, "auto")
        except FileNotFoundError:
            return "binary"
        return "multitask"
    if family not in {"binary", "multitask"}:
        raise ValueError("model_family must be auto, binary, or multitask")
    return family


def infer_segformer_background(
    image_bgr: np.ndarray,
    *,
    localizer_root: Path,
    structure_mask: np.ndarray | None = None,
    distance_px: float | None = None,
    threshold: float = 0.5,
    structure_threshold: float | None = None,
    model_family: str = "auto",
    model_variant: str = "auto",
    input_size: tuple[int, int] | None = None,
) -> SegformerInferenceResult:
    family = _resolve_model_family(localizer_root, model_family, model_variant)
    if family == "multitask":
        resolved_variant = _resolve_multitask_variant(localizer_root, model_variant)
        multitask_paths = _multitask_model_paths(localizer_root, resolved_variant)
        models, device = _load_multitask_models(
            str(localizer_root.resolve()),
            resolved_variant,
            _checkpoint_stamp(multitask_paths),
        )
        probs: list[np.ndarray] = []
        fog_probs: list[np.ndarray] = []
        transition_probs: list[np.ndarray] = []
        structure_probs: list[np.ndarray] = []
        structure = structure_mask if structure_mask is not None else np.zeros(image_bgr.shape[:2], dtype=np.uint8)
        size = input_size or (576, 960)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        for model in models:
            pred = predict_fog_background_multitask(
                model,
                image_rgb,
                structure,
                size=size,
                threshold=threshold,
                distance_clip=max(1e-6, float(64.0 if distance_px is None else distance_px)),
                device=device,
            )
            probs.append(pred["known_bg_probability"])
            fog_probs.append(pred["fog_probability"])
            transition_probs.append(pred["transition_probability"])
            structure_probs.append(pred["structure_probability"])
        probability = np.mean(np.stack(probs, axis=0), axis=0).astype(np.float32)
        fog_probability = np.mean(np.stack(fog_probs, axis=0), axis=0).astype(np.float32)
        transition_probability = np.mean(np.stack(transition_probs, axis=0), axis=0).astype(np.float32)
        structure_probability = np.mean(np.stack(structure_probs, axis=0), axis=0).astype(np.float32)
        background = (probability >= float(threshold)).astype(np.uint8) * 255
        fog = (fog_probability >= float(threshold)).astype(np.uint8) * 255
        transition = (transition_probability >= float(threshold)).astype(np.uint8) * 255
        structure_cutoff = float(threshold if structure_threshold is None else structure_threshold)
        structure_output = (structure_probability >= structure_cutoff).astype(np.uint8) * 255
        return SegformerInferenceResult(
            probability=probability,
            background_mask=background,
            fog_mask=fog,
            model_family="multitask",
            model_variant=resolved_variant,
            fog_probability=fog_probability,
            transition_probability=transition_probability,
            transition_mask=transition,
            structure_probability=structure_probability,
            structure_mask=structure_output,
        )

    models, device, channels = _load_models(str(localizer_root.resolve()))
    x = _build_input(
        image_bgr,
        channels,
        structure_mask=structure_mask,
        distance_px=32.0 if distance_px is None else distance_px,
        input_size=input_size or (192, 320),
    ).to(device)
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for model in models:
            logits = model(x)
            logits = torch.nn.functional.interpolate(logits, size=image_bgr.shape[:2], mode="bilinear", align_corners=False)
            probability = torch.softmax(logits, dim=1)[0, 1].detach().cpu().numpy()
            probs.append(probability)
    probability = np.mean(np.stack(probs, axis=0), axis=0)
    background = (probability >= float(threshold)).astype(np.uint8) * 255
    fog = np.where(background > 0, 0, 255).astype(np.uint8)
    fallback_structure = structure_mask if structure_mask is not None else np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    if fallback_structure.shape[:2] != image_bgr.shape[:2]:
        fallback_structure = cv2.resize(
            fallback_structure.astype(np.uint8),
            (image_bgr.shape[1], image_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return SegformerInferenceResult(
        probability=probability.astype(np.float32),
        background_mask=background,
        fog_mask=fog,
        model_family="binary",
        model_variant="binary_pilot",
        structure_mask=(fallback_structure > 0).astype(np.uint8) * 255,
    )
