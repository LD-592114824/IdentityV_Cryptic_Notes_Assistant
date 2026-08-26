"""Refit nightmare template-to-route candidates with uniform scale and translation only."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def fit_uniform_scale_translation(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit target = scale * source + translation without rotation or shear."""
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    centered_source = source - source_center
    centered_target = target - target_center
    denominator = float(np.sum(centered_source * centered_source))
    if denominator <= 1e-9:
        raise ValueError("point pairs do not span enough map structure")
    scale = float(np.sum(centered_source * centered_target) / denominator)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("uniform scale fit is invalid")
    translation = target_center - scale * source_center
    matrix = np.array([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]], dtype=np.float64)
    predicted = source * scale + translation
    return matrix, np.linalg.norm(predicted - target, axis=1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Replace affine route candidates with scale-and-translation-only matrices.")
    parser.add_argument(
        "--input",
        default=str(ROOT / "config" / "nightmare_zhanshi_route_map_affines_candidates.json"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "config" / "nightmare_zhanshi_route_map_uniform_scale_candidates.json"),
    )
    args = parser.parse_args()
    source_path, output_path = Path(args.input), Path(args.output)
    payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
    maps = payload.get("maps") if isinstance(payload, dict) else None
    if not isinstance(maps, dict) or not maps:
        raise RuntimeError(f"no affine candidates found: {source_path}")
    output_maps: dict[str, Any] = {}
    failures: list[dict[str, str]] = []
    for map_id, item in sorted(maps.items()):
        try:
            if not isinstance(item, dict):
                raise ValueError("candidate entry is not an object")
            source = np.asarray(item.get("template_points"), dtype=np.float64)
            target = np.asarray(item.get("route_points"), dtype=np.float64)
            if source.ndim != 2 or target.shape != source.shape or source.shape[0] < 3 or source.shape[1] != 2:
                raise ValueError("candidate does not contain compatible point pairs")
            matrix, residuals = fit_uniform_scale_translation(source, target)
            old_matrix = np.asarray(item.get("matrix"), dtype=np.float64)
            old_scale_x = float(np.hypot(old_matrix[0, 0], old_matrix[1, 0])) if old_matrix.shape == (2, 3) else None
            old_scale_y = float(np.hypot(old_matrix[0, 1], old_matrix[1, 1])) if old_matrix.shape == (2, 3) else None
            old_rotation = float(np.degrees(np.arctan2(old_matrix[1, 0], old_matrix[0, 0]))) if old_matrix.shape == (2, 3) else None
            record = dict(item)
            record["matrix"] = matrix.tolist()
            record["source"] = "uniform_scale_translation_refit_from_distributed_structure_point_pairs"
            record["fit_model"] = "uniform_scale_and_translation_no_rotation_no_shear"
            record["metrics"] = {
                **(item.get("metrics") if isinstance(item.get("metrics"), dict) else {}),
                "point_pair_count": int(len(source)),
                "rms_px": float(np.sqrt(np.mean(residuals**2))),
                "median_px": float(np.median(residuals)),
                "max_px": float(np.max(residuals)),
                "uniform_scale": float(matrix[0, 0]),
                "old_affine_scale_x": old_scale_x,
                "old_affine_scale_y": old_scale_y,
                "old_affine_rotation_deg": old_rotation,
            }
            output_maps[map_id] = record
            print(f"{map_id}: scale={matrix[0, 0]:.9f} rms={record['metrics']['rms_px']:.3f}px")
        except Exception as exc:
            failures.append({"map_id": map_id, "error": str(exc)})
            print(f"{map_id}: FAILED: {exc}")
    result = {
        "version": 1,
        "description": "Review-only nightmare clean-template to Zhanshi route transforms constrained to uniform scale plus translation.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": output_maps,
        "failures": failures,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Output: {output_path}")
    print(f"Succeeded: {len(output_maps)} Failed: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
