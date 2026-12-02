from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml


def _mask_red(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    low = cv2.inRange(hsv, (0, 120, 100), (12, 255, 255))
    high = cv2.inRange(hsv, (170, 120, 100), (179, 255, 255))
    return cv2.bitwise_or(low, high)


def _mask_green(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (35, 100, 80), (95, 255, 255))


def _save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"unable to write {path}")


def _blend(base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    out = base.copy()
    tint = np.zeros_like(base)
    tint[:] = color
    selected = mask > 0
    out[selected] = cv2.addWeighted(base[selected], 1.0 - alpha, tint[selected], alpha, 0.0)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Render auditable known-background versus fog layers.")
    parser.add_argument("--clean-map", required=True, type=Path)
    parser.add_argument("--confirmed-background", required=True, type=Path)
    parser.add_argument("--false-positive-fog", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    localizer_root = root / "game_map_localizer"
    sys.path.insert(0, str(localizer_root))
    from src.color_segmenter import known_background_from_dark_rim, segment_map

    clean = cv2.imread(str(args.clean_map), cv2.IMREAD_COLOR)
    truth = cv2.imread(str(args.confirmed_background), cv2.IMREAD_COLOR)
    false_fog = cv2.imread(str(args.false_positive_fog), cv2.IMREAD_COLOR)
    if clean is None or truth is None or false_fog is None:
        raise RuntimeError("all reference images must be readable")
    if truth.shape[:2] != clean.shape[:2]:
        raise ValueError("confirmed-background image must match clean-map dimensions")
    if false_fog.shape[:2] != clean.shape[:2]:
        false_fog = cv2.resize(false_fog, (clean.shape[1], clean.shape[0]), interpolation=cv2.INTER_AREA)

    with args.config.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    segmentation = segment_map(clean, cfg, infer_known_background=True)
    colors = cfg.get("colors", {})
    prep = cfg.get("preprocess", {})
    hsv = cv2.cvtColor(clean, cv2.COLOR_BGR2HSV)
    dark = np.where(hsv[:, :, 2] <= int(colors.get("known_background_v_max", 60)), 255, 0).astype(np.uint8)
    radius = max(1, int(prep.get("known_background_max_distance", 16)))
    near = cv2.dilate(segmentation.map_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
    color_seed = cv2.bitwise_and(dark, near)
    color_seed = cv2.bitwise_and(color_seed, cv2.bitwise_not(segmentation.map_mask))
    confirmed = _mask_red(truth)
    false_annotation = _mask_green(false_fog)

    outputs = {
        "structure_boundary.png": segmentation.edge_mask,
        "background_color_seed.png": color_seed,
        "known_background_mask.png": segmentation.known_background_mask,
        "unknown_mask_fog.png": segmentation.unknown_mask,
        "user_confirmed_background_red.png": confirmed,
        "false_positive_fog_annotation_green.png": false_annotation,
    }
    for name, layer in outputs.items():
        _save(args.output_dir / name, layer)

    review = clean.copy()
    review = _blend(review, segmentation.unknown_mask, (255, 210, 0), 0.28)
    review = _blend(review, segmentation.known_background_mask, (0, 220, 80), 0.45)
    review = _blend(review, false_annotation, (0, 255, 255), 0.75)
    review = _blend(review, confirmed, (0, 0, 255), 0.9)
    _save(args.output_dir / "review_overlay_red_truth_green_candidate_cyan_fog.png", review)

    metadata = {
        "clean_map": str(args.clean_map),
        "confirmed_background": str(args.confirmed_background),
        "false_positive_fog": str(args.false_positive_fog),
        "false_positive_image_resized_to_clean_map": True,
        "shape": [int(clean.shape[1]), int(clean.shape[0])],
        "pixels": {
            "structure_boundary": int(cv2.countNonZero(segmentation.edge_mask)),
            "background_color_seed": int(cv2.countNonZero(color_seed)),
            "known_background": int(cv2.countNonZero(segmentation.known_background_mask)),
            "unknown_fog": int(cv2.countNonZero(segmentation.unknown_mask)),
            "user_confirmed_background": int(cv2.countNonZero(confirmed)),
            "false_positive_fog_annotation": int(cv2.countNonZero(false_annotation)),
        },
        "note": "This is an audit render only; it does not change localization rules.",
    }
    (args.output_dir / "review_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
