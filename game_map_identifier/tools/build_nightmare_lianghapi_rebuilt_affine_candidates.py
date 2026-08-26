"""Build affine candidates for Lianghapi routes rebuilt on clean templates."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import sys

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import imread_unicode


ROOT = Path(__file__).resolve().parents[1]
SOURCE_AFFINES = ROOT / "config" / "nightmare_lianghapi_route_map_affines.json"
REBUILT_ROOT = ROOT / "assets" / "debug" / "nightmare_lianghapi_rebuild"
OUTPUT = ROOT / "config" / "nightmare_lianghapi_rebuilt_route_map_affines_candidates.json"


def structure_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.inRange(gray, 12, 255)


def residual(template: np.ndarray, route: np.ndarray, matrix: np.ndarray) -> dict[str, float]:
    source = structure_mask(template)
    target = structure_mask(route)
    transformed = cv2.warpAffine(source, matrix.astype(np.float32), (route.shape[1], route.shape[0]), flags=cv2.INTER_NEAREST)
    target_distance = cv2.distanceTransform(cv2.bitwise_not(target), cv2.DIST_L2, 3)
    source_values = target_distance[transformed > 0]
    reverse_distance = cv2.distanceTransform(cv2.bitwise_not(transformed), cv2.DIST_L2, 3)
    target_values = reverse_distance[target > 0]
    if source_values.size == 0 or target_values.size == 0:
        return {"forward_mean_px": float("inf"), "reverse_mean_px": float("inf"), "symmetric_mean_px": float("inf")}
    forward = float(np.mean(np.minimum(source_values, 24.0)))
    reverse = float(np.mean(np.minimum(target_values, 24.0)))
    return {"forward_mean_px": forward, "reverse_mean_px": reverse, "symmetric_mean_px": (forward + reverse) / 2.0}


def main() -> int:
    source = json.loads(SOURCE_AFFINES.read_text(encoding="utf-8-sig"))
    source_maps = source.get("maps") if isinstance(source, dict) else None
    if not isinstance(source_maps, dict):
        raise RuntimeError("source Lianghapi affine configuration has no maps")
    maps: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for layout in range(1, 14):
        rebuilt_route = REBUILT_ROOT / f"map_{layout:02d}" / f"{layout}_rebuilt_clean_geometry.png"
        route = imread_unicode(rebuilt_route)
        if route is None:
            failures.append({"layout": str(layout), "floor": "all", "error": f"missing rebuilt route: {rebuilt_route}"})
            continue
        for floor in ("b1", "1st", "2nd"):
            map_id = f"nightmare_{layout:02d}_{floor}"
            old = source_maps.get(map_id)
            if not isinstance(old, dict):
                failures.append({"map_id": map_id, "error": "missing source affine record"})
                continue
            template_path = Path(str(old.get("template_image", "")))
            template = imread_unicode(template_path)
            matrix = np.asarray(old.get("matrix"), dtype=np.float32)
            if template is None or matrix.shape != (2, 3):
                failures.append({"map_id": map_id, "error": "template or matrix unavailable"})
                continue
            metrics = residual(template, route, matrix)
            maps[map_id] = {
                "route_image": str(rebuilt_route),
                "template_image": str(template_path),
                "matrix": matrix.astype(float).tolist(),
                "template_points": old.get("template_points", []),
                "route_points": old.get("route_points", []),
                "source": "clean_template_rebuild_canvas_placement",
                "fit_model": "rebuild_fixed_template_to_route_canvas_affine",
                "metrics": {
                    **metrics,
                    "rebuild_source_affine": old.get("matrix"),
                },
                "selection": {
                    "selected_model": "clean_template_rebuild_placement",
                    "selected_structure_symmetric_residual_px": metrics["symmetric_mean_px"],
                    "reason": "route image was reconstructed from the same clean-template placement matrix",
                },
            }
    payload = {
        "version": 1,
        "description": "Review-only affine candidates from clean-template-based Lianghapi route reconstruction.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": maps,
        "failures": failures,
        "source_affines": str(SOURCE_AFFINES),
        "rebuild_root": str(REBUILT_ROOT),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "maps": len(maps), "failures": len(failures)}, ensure_ascii=False))
    for map_id, item in sorted(maps.items()):
        print(f"{map_id}: symmetric_residual={item['metrics']['symmetric_mean_px']:.4f}px")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
