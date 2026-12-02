"""Build review affine matrices for Nightmare 14-18 from distributed point pairs.

The point pairs are sampled inside each clean template's visible structure,
spread across the structure, projected to the rebuilt route sheet, then used to
fit a template-to-route affine matrix.  The output is review-only and is meant
for the HTML high-resolution inspector.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import ensure_dir, imread_unicode


LAYOUTS = range(14, 19)
FLOORS = ("b1", "1st", "2nd")
POINTS_PER_FLOOR = 24
OUTPUT = ROOT / "config" / "nightmare_14_18_point_pair_route_affines_candidates.json"

ROUTE_CONFIGS = {
    "zhanshi_fast": ROOT / "config" / "nightmare_zhanshi_route_map_affines.json",
    "zhanshi_full_coffin": ROOT / "config" / "nightmare_zhanshi_full_coffin_route_map_affines.json",
    "lianghapi": ROOT / "config" / "nightmare_lianghapi_route_map_affines.json",
}


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return value


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def structure_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (gray > 18).astype(np.uint8) * 255
    # Remove thin boundaries so selected points sit inside visible structure,
    # not on outer edges or black background.
    eroded = cv2.erode(mask, np.ones((7, 7), np.uint8), iterations=1)
    return eroded if int((eroded > 0).sum()) > 200 else mask


def normalized_distance(point: np.ndarray, selected: list[np.ndarray], span: np.ndarray) -> float:
    if not selected:
        return 1.0
    deltas = [(point - item) / span for item in selected]
    return min(float(np.linalg.norm(delta)) for delta in deltas)


def pixel_distance(point: np.ndarray, selected: list[np.ndarray]) -> float:
    if not selected:
        return float("inf")
    selected_array = np.asarray(selected, dtype=np.float64)
    return float(np.linalg.norm(selected_array - point[None, :], axis=1).min())


def distributed_points(mask: np.ndarray, count: int) -> list[tuple[float, float]]:
    ys, xs = np.where(mask > 0)
    if len(xs) < count:
        raise RuntimeError("not enough visible structure pixels for point selection")
    coords = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    x0, y0 = coords.min(axis=0)
    x1, y1 = coords.max(axis=0)
    span = np.maximum(np.asarray([x1 - x0, y1 - y0], dtype=np.float64), 1.0)
    min_sep = max(50.0, float(np.linalg.norm(span)) * 0.075)
    distance = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)

    selected: list[np.ndarray] = []
    # Seed across grid cells first so points cannot collapse into one room.
    for gy in range(5):
        for gx in range(5):
            cx0 = x0 + span[0] * gx / 5.0
            cx1 = x0 + span[0] * (gx + 1) / 5.0
            cy0 = y0 + span[1] * gy / 5.0
            cy1 = y0 + span[1] * (gy + 1) / 5.0
            inside = (coords[:, 0] >= cx0) & (coords[:, 0] < cx1) & (coords[:, 1] >= cy0) & (coords[:, 1] < cy1)
            cell = coords[inside]
            if len(cell) == 0:
                continue
            scores = distance[cell[:, 1].astype(int), cell[:, 0].astype(int)]
            order = np.argsort(scores)[::-1]
            for index in order[:20]:
                candidate = cell[int(index)]
                if pixel_distance(candidate, selected) >= min_sep:
                    selected.append(candidate)
                    break
            if len(selected) >= count:
                break
        if len(selected) >= count:
            break

    stride = max(1, len(coords) // 3500)
    candidates = coords[::stride]
    relaxed_sep = min_sep
    while len(selected) < count:
        if len(candidates) == 0:
            if relaxed_sep <= 35.0:
                break
            relaxed_sep *= 0.82
            candidates = coords[::stride]
        selected_array = np.asarray(selected, dtype=np.float64)
        deltas = (candidates[:, None, :] - selected_array[None, :, :]) / span
        pixel_spread = np.linalg.norm(candidates[:, None, :] - selected_array[None, :, :], axis=2).min(axis=1)
        keep = pixel_spread >= relaxed_sep
        if not np.any(keep):
            relaxed_sep *= 0.82
            continue
        candidates = candidates[keep]
        deltas = (candidates[:, None, :] - selected_array[None, :, :]) / span
        spread = np.linalg.norm(deltas, axis=2).min(axis=1)
        interior = distance[candidates[:, 1].astype(int), candidates[:, 0].astype(int)] / max(float(distance.max()), 1.0)
        scores = spread * 0.82 + interior * 0.18
        best_index = int(np.argmax(scores))
        best = candidates[best_index]
        selected.append(best)
        candidates = np.delete(candidates, best_index, axis=0)

    # Sort top-to-bottom then left-to-right for readable point labels in HTML.
    chosen = selected[:count]
    chosen.sort(key=lambda p: (float(p[1]), float(p[0])))
    return [(round(float(p[0]), 3), round(float(p[1]), 3)) for p in chosen]


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]


def fit_scale_translation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fit independent X/Y scales and translation with no rotation or shear."""
    x_design = np.column_stack([source[:, 0], np.ones(len(source))])
    y_design = np.column_stack([source[:, 1], np.ones(len(source))])
    scale_x, translate_x = np.linalg.lstsq(x_design, target[:, 0], rcond=None)[0]
    scale_y, translate_y = np.linalg.lstsq(y_design, target[:, 1], rcond=None)[0]
    matrix = np.asarray(
        [[scale_x, 0.0, translate_x], [0.0, scale_y, translate_y]],
        dtype=np.float64,
    )
    if not np.isfinite(matrix).all() or scale_x <= 0.0 or scale_y <= 0.0:
        raise RuntimeError("scale-and-translation point-pair fitting failed")
    return matrix


def residual_metrics(matrix: np.ndarray, source: np.ndarray, target: np.ndarray) -> dict:
    predicted = project(matrix, source)
    errors = np.linalg.norm(predicted - target, axis=1)
    min_xy = source.min(axis=0)
    max_xy = source.max(axis=0)
    return {
        "rms_px": float(math.sqrt(float(np.mean(errors**2)))),
        "median_px": float(np.median(errors)),
        "max_px": float(np.max(errors)),
        "source_span_fraction": [float(max_xy[0] - min_xy[0]), float(max_xy[1] - min_xy[1])],
    }


def main() -> int:
    records: dict[str, dict] = {}
    failures: list[dict] = []
    for version, config_path in ROUTE_CONFIGS.items():
        config = read_json(config_path)
        maps = config.get("maps")
        if not isinstance(maps, dict):
            raise RuntimeError(f"missing maps section: {config_path}")
        for layout in LAYOUTS:
            for floor in FLOORS:
                map_id = f"nightmare_{layout:02d}_{floor}"
                review_id = f"{version}_{map_id}"
                try:
                    source_record = maps[map_id]
                    template_path = resolve_path(str(source_record["template_image"]))
                    route_path = resolve_path(str(source_record["route_image"]))
                    template = imread_unicode(template_path)
                    route = imread_unicode(route_path)
                    if template is None or route is None:
                        raise RuntimeError("cannot read template or route image")
                    source_matrix = np.asarray(source_record["matrix"], dtype=np.float64)
                    if source_matrix.shape != (2, 3):
                        raise RuntimeError("source matrix is invalid")
                    mask = structure_mask(template)
                    template_points = np.asarray(distributed_points(mask, POINTS_PER_FLOOR), dtype=np.float64)
                    route_points = project(source_matrix, template_points)
                    route_h, route_w = route.shape[:2]
                    inside_route = (
                        (route_points[:, 0] >= 0)
                        & (route_points[:, 0] < route_w)
                        & (route_points[:, 1] >= 0)
                        & (route_points[:, 1] < route_h)
                    )
                    if int(inside_route.sum()) < 8:
                        raise RuntimeError("projected point pairs leave the route canvas")
                    template_points = template_points[inside_route]
                    route_points = route_points[inside_route]
                    fitted = fit_scale_translation(template_points, route_points)
                    metrics = residual_metrics(fitted, template_points, route_points)
                    records[review_id] = {
                        "route_version": version,
                        "runtime_map_id": map_id,
                        "route_image": str(route_path),
                        "template_image": str(template_path),
                        "matrix": fitted.tolist(),
                        "template_points": template_points.round(3).tolist(),
                        "route_points": route_points.round(3).tolist(),
                        "metrics": metrics,
                        "source": "distributed_visible_structure_point_pairs_from_rebuilt_route",
                        "selection": {
                            "selected_model": "distributed_point_pair_scale_xy_translation_fit",
                            "reason": "Point pairs are sampled inside clean-template visible structure and refitted with independent X/Y scale plus translation only; rotation and shear are fixed to zero.",
                            "point_count": int(len(template_points)),
                        },
                    }
                except Exception as exc:  # noqa: BLE001 - batch report should continue.
                    failures.append({"map_id": review_id, "error": str(exc)})

    payload = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Review candidates for Nightmare 14-18 clean-template to rebuilt-route affines fitted from distributed visible-structure point pairs.",
        "point_selection": {
            "points_per_floor_target": POINTS_PER_FLOOR,
            "constraints": "points sampled from eroded visible structure mask and seeded across a 4x4 grid before farthest-point spreading",
        },
        "maps": records,
        "failures": failures,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "records": len(records), "failures": failures}, ensure_ascii=False))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
