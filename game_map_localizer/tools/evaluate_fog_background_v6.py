"""Run V6 fog/background segmentation and export reviewable layers and metrics."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.color_segmenter import segment_fog_background_v6


def _write(path: Path, value: np.ndarray, *, scale: bool = False) -> None:
    array = np.asarray(value)
    if scale:
        finite = np.nan_to_num(array.astype(np.float32), nan=0.0)
        lo, hi = float(finite.min()), float(finite.max())
        array = np.zeros_like(finite, dtype=np.uint8) if hi <= lo else np.clip((finite - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    else:
        array = (array > 0).astype(np.uint8) * 255 if array.dtype != np.uint8 or array.max() <= 1 else array.astype(np.uint8)
    cv2.imwrite(str(path), array)


def _overlay(image: np.ndarray, map_mask: np.ndarray, fog: np.ndarray, bg_full: np.ndarray, bg_hard: np.ndarray) -> np.ndarray:
    out = image.copy()
    structure = map_mask > 0
    out[structure] = (0.55 * out[structure] + 0.45 * np.array([128, 128, 128])).astype(np.uint8)
    out[(fog > 0) & ~structure] = (0.35 * out[(fog > 0) & ~structure] + 0.65 * np.array([220, 180, 0])).astype(np.uint8)
    soft = (bg_full > 0) & ~(bg_hard > 0)
    out[soft] = (0.35 * out[soft] + 0.65 * np.array([0, 165, 255])).astype(np.uint8)
    out[bg_hard > 0] = (0.35 * out[bg_hard > 0] + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--map-mask", required=True, type=Path)
    parser.add_argument("--ignore-mask", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    map_mask = cv2.imread(str(args.map_mask), cv2.IMREAD_GRAYSCALE)
    if image is None or map_mask is None:
        raise SystemExit("image/map-mask could not be read")
    ignore = cv2.imread(str(args.ignore_mask), cv2.IMREAD_GRAYSCALE) if args.ignore_mask else np.zeros(map_mask.shape, np.uint8)
    if map_mask.shape != image.shape[:2]:
        raise SystemExit(
            f"map-mask shape {map_mask.shape} does not match image shape {image.shape[:2]}; "
            "use masks produced in the same ROI coordinate system"
        )
    if ignore is None:
        ignore = np.zeros(map_mask.shape, np.uint8)
    if ignore.shape != map_mask.shape:
        raise SystemExit("ignore-mask shape does not match map-mask")
    cfg = {"fog_background_v6": {"enabled": True}}
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        fog, bg_full, confidence, debug = segment_fog_background_v6(image, map_mask, ignore, cfg)
        timings.append((time.perf_counter() - start) * 1000.0)
    args.output.mkdir(parents=True, exist_ok=True)
    names = {
        "input": image, "room_mask": map_mask, "corridor_mask": np.zeros_like(map_mask),
        "map_mask_repaired": map_mask, "M_safe": debug["M_safe"], "distance_transform": debug["distance_transform"],
        "S5": debug["S5"], "C5": debug["C5"], "Boff5": debug["Boff5"], "Y5": debug["Y5"], "V5": debug["V5"],
        "G1": debug["G1"], "G4": debug["G4"], "Rg": debug["Rg"], "Pg15": debug["Pg15"], "Std11": debug["Std11"],
        "fog_shell_hard": debug["fog_shell_hard"], "fog_shell_soft": debug["fog_shell_soft"], "fog_core_seed": debug["fog_core_seed"],
        "fog_core": debug["fog_core"], "fog_blend_seed": debug["fog_blend_seed"], "fog_blend": debug["fog_blend"],
        "fog_veto": debug["fog_veto"], "bg_anchor_zone": debug["bg_anchor_zone"], "bg_anchor_seed": debug["bg_anchor_seed"],
        "bg_candidate": debug["bg_candidate"], "bg_full": bg_full, "bg_hard": debug["bg_hard"], "bg_confidence": confidence,
        "final_overlay": _overlay(image, map_mask, fog, bg_full, debug["bg_hard"]),
    }
    for key, value in names.items():
        _write(args.output / f"{key}.png", value, scale=key in {"distance_transform", "S5", "C5", "Boff5", "Y5", "V5", "G1", "G4", "Rg", "Pg15", "Std11", "bg_confidence"})
    with (args.output / "fog_background_v6_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        writer.writerow(["fog_pixels", int(np.count_nonzero(fog))])
        writer.writerow(["bg_full_pixels", int(np.count_nonzero(bg_full))])
        writer.writerow(["bg_hard_pixels", int(np.count_nonzero(debug["bg_hard"]))])
        writer.writerow(["mean_ms_warmup_included", round(float(np.mean(timings)), 4)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
