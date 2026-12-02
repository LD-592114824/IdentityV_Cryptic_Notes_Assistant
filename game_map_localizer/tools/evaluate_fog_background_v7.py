from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.color_segmenter import segment_fog_background_v6
from src.fog_background_v7 import segment_fog_background_v7


ORDER = [
    "input", "room_mask", "corridor_mask", "ignore_mask", "map_mask_repaired", "M_safe", "distance_D",
    "S5", "V5", "Y5", "C5", "B5", "G1", "G4", "Rg", "Pg15", "Std11", "fog_core_seed",
    "fog_core", "fog_blend_seed", "fog_blend", "fog_veto", "narrow_edge", "bg_core_seed",
    "bg_color_support", "Pbg_ring", "bg_stable_candidate", "bg_edge_candidate", "BG_full",
    "BG_core_hard", "BG_edge_hard", "BG_hard", "bg_confidence", "final_overlay",
]


def _read(path: Path, flags: int) -> np.ndarray:
    value = cv2.imread(str(path), flags)
    if value is None:
        raise SystemExit(f"cannot read {path}")
    return value


def _display(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3:
        return array
    if array.dtype == np.uint8 and array.max(initial=0) > 1:
        return array
    source = np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    low, high = float(source.min(initial=0)), float(source.max(initial=0))
    return np.zeros(source.shape, np.uint8) if high <= low else np.clip((source - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)


def _overlay(image: np.ndarray, map_mask: np.ndarray, result) -> np.ndarray:
    out = image.copy()
    structure = map_mask > 0
    soft = (result.bg_full_mask > 0) & (result.bg_hard_mask == 0)
    core = result.debug_features["BG_core_hard"] > 0
    edge = result.debug_features["BG_edge_hard"] > 0
    out[structure] = (out[structure] * 0.55 + np.array([128, 128, 128]) * 0.45).astype(np.uint8)
    fog = (result.fog_mask > 0) & ~structure
    out[fog] = (out[fog] * 0.35 + np.array([220, 180, 0]) * 0.65).astype(np.uint8)
    out[soft] = (out[soft] * 0.35 + np.array([0, 210, 255]) * 0.65).astype(np.uint8)
    out[core] = (out[core] * 0.25 + np.array([0, 0, 255]) * 0.75).astype(np.uint8)
    out[edge] = (out[edge] * 0.25 + np.array([0, 100, 255]) * 0.75).astype(np.uint8)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--room-mask", required=True, type=Path)
    parser.add_argument("--corridor-mask", required=True, type=Path)
    parser.add_argument("--ignore-mask", required=True, type=Path)
    parser.add_argument("--config", default=Path(__file__).resolve().parents[1] / "config.yaml", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    image = _read(args.image, cv2.IMREAD_COLOR)
    room = _read(args.room_mask, cv2.IMREAD_GRAYSCALE)
    corridor = _read(args.corridor_mask, cv2.IMREAD_GRAYSCALE)
    ignore = _read(args.ignore_mask, cv2.IMREAD_GRAYSCALE)
    if any(mask.shape != image.shape[:2] for mask in (room, corridor, ignore)):
        raise SystemExit("all masks must use the image coordinate system")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    v7_cfg = cfg.get("fog_background_v7", {})
    for _ in range(3):
        segment_fog_background_v7(image, room, corridor, ignore, v7_cfg)
    timings: list[dict[str, float]] = []
    for _ in range(max(1, args.iterations)):
        result = segment_fog_background_v7(image, room, corridor, ignore, v7_cfg)
        timings.append(result.timings_ms)
    map_mask = cv2.bitwise_or(room, corridor)
    v6_cfg = dict(cfg)
    v6_cfg["enable_fog_background_v6"] = True
    _v6_fog, v6_full, _v6_confidence, v6_debug = segment_fog_background_v6(image, map_mask, ignore, v6_cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    layers = {"input": image, "room_mask": room, "corridor_mask": corridor, "ignore_mask": ignore,
              "map_mask_repaired": map_mask, **result.debug_features,
              "final_overlay": _overlay(image, map_mask, result)}
    for index, name in enumerate(ORDER, 1):
        cv2.imwrite(str(args.output / f"{index:02d}_{name}.png"), _display(layers[name]))
    compare = np.hstack((_overlay(image, map_mask, type("R", (), {
        "bg_full_mask": v6_full, "bg_hard_mask": v6_debug["bg_hard"], "fog_mask": _v6_fog,
        "debug_features": {"BG_core_hard": v6_debug["bg_hard"], "BG_edge_hard": np.zeros_like(map_mask)}})()),
        layers["final_overlay"]))
    cv2.imwrite(str(args.output / "v6_vs_v7.png"), compare)
    keys = list(timings[0])
    with (args.output / "v7_runtime.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stage", "mean_ms", "median_ms", "p95_ms", "max_ms", "runs"])
        for key in keys:
            values = [row[key] for row in timings]
            writer.writerow([key, f"{statistics.mean(values):.4f}", f"{statistics.median(values):.4f}",
                             f"{float(np.percentile(values, 95)):.4f}", f"{max(values):.4f}", len(values)])
    metrics = {"v6_bg_hard_pixels": int(np.count_nonzero(v6_debug["bg_hard"])),
               "v7_bg_full_pixels": int(np.count_nonzero(result.bg_full_mask)),
               "v7_bg_hard_pixels": int(np.count_nonzero(result.bg_hard_mask)),
               "v7_bg_edge_hard_pixels": int(np.count_nonzero(result.debug_features["BG_edge_hard"])),
               "v7_fog_pixels": int(np.count_nonzero(result.fog_mask))}
    (args.output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
