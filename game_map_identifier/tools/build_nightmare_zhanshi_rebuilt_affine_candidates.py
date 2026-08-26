"""Build review candidates for Zhanshi routes reconstructed on clean templates."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import imread_unicode


SOURCE_AFFINES = ROOT / "config" / "nightmare_zhanshi_route_map_affines.json"
REBUILT_ROOT = ROOT / "assets" / "debug" / "nightmare_zhanshi_rebuild"
OUTPUT = ROOT / "config" / "nightmare_zhanshi_rebuilt_route_map_affines_candidates.json"


def structure_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.inRange(gray, 12, 255)


def piecewise_matrix_at_y(piecewise: dict[str, Any], y: float) -> np.ndarray:
    upper = np.asarray(piecewise.get("upper_matrix"), dtype=np.float32)
    lower = np.asarray(piecewise.get("lower_matrix"), dtype=np.float32)
    blend = piecewise.get("source_y_blend")
    if upper.shape != (2, 3) or lower.shape != (2, 3) or not isinstance(blend, list) or len(blend) < 2:
        raise ValueError("invalid vertical piecewise matrix")
    start, end = float(blend[0]), float(blend[1])
    weight = 0.0 if y <= start else 1.0 if y >= end else (y - start) / max(1e-6, end - start)
    return upper * (1.0 - weight) + lower * weight


def warp_structure(
    template: np.ndarray,
    route_size: tuple[int, int],
    matrix: np.ndarray,
    piecewise: object,
) -> np.ndarray:
    width, height = route_size
    source = structure_mask(template)
    if not isinstance(piecewise, dict):
        return cv2.warpAffine(source, matrix, (width, height), flags=cv2.INTER_NEAREST)
    combined = np.zeros((height, width), dtype=np.uint8)
    for y0 in range(0, source.shape[0], 6):
        y1 = min(source.shape[0], y0 + 6)
        local = piecewise_matrix_at_y(piecewise, (y0 + y1) / 2.0).copy()
        local[:, 2] += local[:, 1] * y0
        combined = cv2.bitwise_or(
            combined,
            cv2.warpAffine(source[y0:y1], local, (width, height), flags=cv2.INTER_NEAREST),
        )
    return combined


def symmetric_structure_metrics(template: np.ndarray, route: np.ndarray, matrix: np.ndarray, piecewise: object) -> dict[str, float]:
    projected = warp_structure(template, (route.shape[1], route.shape[0]), matrix, piecewise)
    target = structure_mask(route)
    forward = cv2.distanceTransform(cv2.bitwise_not(target), cv2.DIST_L2, 3)[projected > 0]
    reverse = cv2.distanceTransform(cv2.bitwise_not(projected), cv2.DIST_L2, 3)[target > 0]
    if forward.size == 0 or reverse.size == 0:
        return {"forward_mean_px": float("inf"), "reverse_mean_px": float("inf"), "symmetric_mean_px": float("inf")}
    forward_mean = float(np.mean(np.minimum(forward, 24.0)))
    reverse_mean = float(np.mean(np.minimum(reverse, 24.0)))
    return {
        "forward_mean_px": forward_mean,
        "reverse_mean_px": reverse_mean,
        "symmetric_mean_px": (forward_mean + reverse_mean) / 2.0,
    }


def main() -> int:
    source = json.loads(SOURCE_AFFINES.read_text(encoding="utf-8-sig"))
    source_maps = source.get("maps") if isinstance(source, dict) else None
    if not isinstance(source_maps, dict):
        raise RuntimeError("source Zhanshi affine configuration has no maps")
    maps: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for layout in range(1, 14):
        route_path = REBUILT_ROOT / f"map_{layout:02d}" / f"{layout}_rebuilt_clean_geometry.png"
        route = imread_unicode(route_path)
        if route is None:
            failures.append({"layout": str(layout), "floor": "all", "error": f"missing rebuilt route: {route_path}"})
            continue
        for floor in ("b1", "1st", "2nd"):
            map_id = f"nightmare_{layout:02d}_{floor}"
            source_record = source_maps.get(map_id)
            if not isinstance(source_record, dict):
                failures.append({"map_id": map_id, "error": "missing source affine record"})
                continue
            template_path = Path(str(source_record.get("template_image", "")))
            template = imread_unicode(template_path)
            matrix = np.asarray(source_record.get("matrix"), dtype=np.float32)
            piecewise = source_record.get("piecewise")
            if template is None or matrix.shape != (2, 3):
                failures.append({"map_id": map_id, "error": "template or matrix unavailable"})
                continue
            try:
                metrics = symmetric_structure_metrics(template, route, matrix, piecewise)
            except (TypeError, ValueError) as exc:
                failures.append({"map_id": map_id, "error": str(exc)})
                continue
            record: dict[str, Any] = {
                "route_image": str(route_path),
                "template_image": str(template_path),
                "matrix": matrix.astype(float).tolist(),
                "template_points": source_record.get("template_points", []),
                "route_points": source_record.get("route_points", []),
                "source": "reviewed_clean_template_rebuilt_zhanshi_route",
                "fit_model": "fixed_clean_template_to_rebuilt_route_canvas_affine",
                "metrics": {**metrics, "rebuild_source_affine": source_record.get("matrix")},
                "selection": {
                    "selected_model": "clean_template_rebuild_placement",
                    "selected_structure_symmetric_residual_px": metrics["symmetric_mean_px"],
                    "reason": "route image was rebuilt from the same clean-template placement transform",
                },
            }
            if isinstance(piecewise, dict):
                record["piecewise"] = piecewise
                record["fit_model"] = "vertical_piecewise_clean_template_to_rebuilt_route_canvas_affine"
            maps[map_id] = record
    payload = {
        "version": 1,
        "description": "Review-only affine candidates for Zhanshi routes rebuilt on current clean-template geometry.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": maps,
        "failures": failures,
        "source_affines": str(SOURCE_AFFINES),
        "rebuild_root": str(REBUILT_ROOT),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "maps": len(maps), "failures": len(failures)}, ensure_ascii=False))
    for map_id, record in sorted(maps.items()):
        print(f"{map_id}: symmetric_residual={record['metrics']['symmetric_mean_px']:.4f}px piecewise={bool(record.get('piecewise'))}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
