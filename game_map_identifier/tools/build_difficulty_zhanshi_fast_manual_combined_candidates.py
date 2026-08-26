"""Combine manual map-08 fast-route affines with reviewed refined candidates."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REFINED = ROOT / "config" / "difficulty_zhanshi_fast_similarity_translation_refined_candidates.json"
MANUAL_ROOT = ROOT / "assets" / "debug" / "universal_route_affine_calibration" / "difficulty" / "zhanshi_fast"
OUTPUT = ROOT / "config" / "difficulty_zhanshi_fast_manual_combined_candidates.json"
MANUAL_MAP_IDS = ("map_08_1st", "map_08_2nd")


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return value


def valid_record(record: dict[str, Any], expected_map_id: str) -> bool:
    matrix = np.asarray(record.get("matrix"), dtype=np.float64)
    source = record.get("template_points")
    target = record.get("route_points")
    return (
        record.get("profile") == "difficulty"
        and record.get("route_version") == "zhanshi_fast"
        and record.get("map_id") == expected_map_id
        and matrix.shape == (2, 3)
        and np.isfinite(matrix).all()
        and isinstance(source, list)
        and isinstance(target, list)
        and len(source) == len(target)
        and len(source) >= 3
        and Path(str(record.get("template_image", ""))).is_file()
        and Path(str(record.get("route_image", ""))).is_file()
    )


def pair_metrics(matrix: np.ndarray, source: list, target: list) -> dict[str, float | int]:
    a = np.asarray(source, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    predicted = a @ matrix[:, :2].T + matrix[:, 2]
    residuals = np.linalg.norm(predicted - b, axis=1)
    return {
        "point_pair_count": int(len(a)),
        "rms_px": float(np.sqrt(np.mean(residuals * residuals))),
        "median_px": float(np.median(residuals)),
        "max_px": float(np.max(residuals)),
    }


def main() -> int:
    base = read_json(REFINED)
    maps = base.get("maps")
    if not isinstance(maps, dict) or len(maps) != 56:
        raise RuntimeError("refined candidate file must contain 56 map-floor records")
    combined = {key: dict(value) for key, value in maps.items() if isinstance(value, dict)}
    manual_paths: dict[str, str] = {}
    for map_id in MANUAL_MAP_IDS:
        path = MANUAL_ROOT / map_id / "manual_precise_route_point_pairs.json"
        manual = read_json(path)
        if not valid_record(manual, map_id):
            raise RuntimeError(f"invalid manual point-pair record: {path}")
        matrix = np.asarray(manual["matrix"], dtype=np.float64)
        metrics = pair_metrics(matrix, manual["template_points"], manual["route_points"])
        original = combined[map_id]
        record = dict(original)
        record.update(
            {
                "matrix": matrix.tolist(),
                "template_points": manual["template_points"],
                "route_points": manual["route_points"],
                "template_image": manual["template_image"],
                "route_image": manual["route_image"],
                "regions": manual.get("regions", []),
                "source": "user_manual_precise_difficulty_zhanshi_fast_point_pairs",
                "fit_model": "manual_full_affine_with_optional_local_regions",
                "metrics": {
                    **dict(original.get("metrics", {})),
                    "manual_point_pair_metrics": metrics,
                },
                "selection": {
                    "selected_model": "manual_precise_point_pairs",
                    "reason": "User-completed manual precise point pairs override the similarity-derived fast-route candidate for this floor.",
                },
                "manual_point_pairs_path": str(path),
            }
        )
        record.pop("piecewise", None)
        combined[map_id] = record
        manual_paths[map_id] = str(path)
    output = {
        "version": 1,
        "description": "Review-only Difficulty Zhanshi fast routes: user manual map-08 point pairs plus similarity-and-translation refined candidates for all other floors.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": combined,
        "manual_overrides": manual_paths,
        "source_refined_candidates": str(REFINED),
        "ignored_assets": ["map_29"],
        "runtime_unchanged": True,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "maps": len(combined), "manual_overrides": list(manual_paths)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
