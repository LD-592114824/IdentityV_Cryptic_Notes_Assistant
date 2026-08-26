"""Add requested partition and vertical-scale candidates for Difficulty Zhanshi maps."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import calibrate_nightmare_lianghapi_flexible_routes as flexible
from recalibrate_nightmare12_1st_uniform import fit_uniform
from src.utils import imread_unicode


CANDIDATES_PATH = ROOT / "config" / "zhanshi_route_map_affines_candidates.json"
HORIZONTAL_MAPS = {"map_01_2nd", "map_04_2nd", "map_17_2nd"}
VERTICAL_MAPS = {"map_05_1st", "map_16_2nd", "map_18_2nd", "map_28_1st"}
VERTICAL_SCALE_MAP = "map_22_2nd"


def structure_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.morphologyEx(cv2.inRange(gray, 20, 255), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def matrix_at(piecewise: dict[str, Any], coordinate: float) -> np.ndarray:
    first = np.asarray(piecewise["first_matrix"], dtype=np.float64)
    second = np.asarray(piecewise["second_matrix"], dtype=np.float64)
    start, end = (float(value) for value in piecewise["source_blend"])
    weight = 0.0 if coordinate <= start else 1.0 if coordinate >= end else (coordinate - start) / max(1e-6, end - start)
    return first + (second - first) * weight


def piecewise_residual(template: np.ndarray, route: np.ndarray, piecewise: dict[str, Any]) -> float:
    source = structure_mask(template)
    route_distance = cv2.distanceTransform(cv2.bitwise_not(structure_mask(route)), cv2.DIST_L2, 3)
    transformed = np.zeros(route_distance.shape, dtype=np.uint8)
    vertical = piecewise["axis"] == "y"
    strip = 8
    extent = source.shape[0] if vertical else source.shape[1]
    for start in range(0, extent, strip):
        end = min(extent, start + strip)
        local = matrix_at(piecewise, (start + end) / 2.0).copy()
        if vertical:
            local[:, 2] += local[:, 1] * start
            image = source[start:end]
        else:
            local[:, 2] += local[:, 0] * start
            image = source[:, start:end]
        warped = cv2.warpAffine(image, local.astype(np.float32), (route.shape[1], route.shape[0]), flags=cv2.INTER_NEAREST)
        transformed = cv2.bitwise_or(transformed, warped)
    distances = route_distance[transformed > 0]
    return float(np.mean(np.minimum(distances, 24.0))) if distances.size else float("inf")


def fit_partition(source: np.ndarray, target: np.ndarray, template: np.ndarray, axis: str) -> tuple[dict[str, Any], dict[str, Any]]:
    coordinate_index = 0 if axis == "x" else 1
    order = np.argsort(source[:, coordinate_index], kind="stable")
    split = len(order) // 2
    first_indices, second_indices = order[:split], order[split:]
    if len(first_indices) < 3 or len(second_indices) < 3:
        raise RuntimeError("partition has fewer than three anchors on one side")
    first_matrix = flexible.diagonal_fit(source[first_indices], target[first_indices])
    second_matrix = flexible.diagonal_fit(source[second_indices], target[second_indices])
    boundary = (source[first_indices[-1], coordinate_index] + source[second_indices[0], coordinate_index]) / 2.0
    band = max(1.0, template.shape[coordinate_index] * 0.05)
    piecewise = {
        "type": "horizontal_blend_diagonal_affines" if axis == "x" else "vertical_blend_diagonal_affines",
        "axis": axis,
        "first_matrix": first_matrix.tolist(),
        "second_matrix": second_matrix.tolist(),
        "source_blend": [float(boundary - band), float(boundary + band)],
        # Runtime-compatible aliases for vertical candidates.
        "upper_matrix": first_matrix.tolist() if axis == "y" else None,
        "lower_matrix": second_matrix.tolist() if axis == "y" else None,
        "source_y_blend": [float(boundary - band), float(boundary + band)] if axis == "y" else None,
        "first_source": "requested_partition_existing_points_first",
        "second_source": "requested_partition_existing_points_second",
    }
    predicted = np.empty_like(source, dtype=np.float64)
    for index, point in enumerate(source):
        matrix = matrix_at(piecewise, point[coordinate_index])
        predicted[index] = flexible.diagonal_predict(matrix, point.reshape(1, 2))[0]
    residual = np.linalg.norm(predicted - target, axis=1)
    metrics = {
        "point_pair_count": int(len(source)),
        "first_partition_pair_count": int(len(first_indices)),
        "second_partition_pair_count": int(len(second_indices)),
        "rms_px": float(np.sqrt(np.mean(residual**2))),
        "median_px": float(np.median(residual)),
        "max_px": float(np.max(residual)),
        "first_scale_x": float(first_matrix[0, 0]),
        "first_scale_y": float(first_matrix[1, 1]),
        "second_scale_x": float(second_matrix[0, 0]),
        "second_scale_y": float(second_matrix[1, 1]),
    }
    return piecewise, metrics


def select_if_better(record: dict[str, Any], name: str, residual: float, *, piecewise: dict[str, Any] | None = None, matrix: np.ndarray | None = None, metrics: dict[str, Any] | None = None) -> None:
    selected = float(record["selection"]["selected_structure_forward_residual_px"])
    required = max(flexible.PIECEWISE_MIN_IMPROVEMENT_PX, selected * flexible.PIECEWISE_MIN_IMPROVEMENT_RATIO)
    if residual > selected - required:
        return
    if piecewise is not None:
        record["piecewise"] = piecewise
        record["matrix"] = piecewise["second_matrix"]
        record["fit_model"] = "piecewise_diagonal_scale_and_translation_no_rotation_no_shear"
        record["source"] = f"difficulty_zhanshi_requested_{name}_structure_residual_selected"
    elif matrix is not None:
        record["matrix"] = matrix.tolist()
        record["fit_model"] = "independent_x_y_scale_and_translation_no_rotation_no_shear"
        record["source"] = "difficulty_zhanshi_requested_vertical_scale_structure_residual_selected"
    if metrics is not None:
        record["metrics"] = metrics
    record["selection"] = {
        **record["selection"],
        "selected_model": name,
        "selected_structure_forward_residual_px": residual,
    }


def process_partition(record: dict[str, Any], axis: str) -> None:
    source = np.asarray(record["template_points"], dtype=np.float64)
    target = np.asarray(record["route_points"], dtype=np.float64)
    template = imread_unicode(Path(record["template_image"]))
    route = imread_unicode(Path(record["route_image"]))
    if template is None or route is None:
        raise RuntimeError("could not load partition images")
    piecewise, metrics = fit_partition(source, target, template, axis)
    residual = piecewise_residual(template, route, piecewise)
    metrics["structure_forward_residual_px"] = residual
    name = "requested_horizontal_piecewise" if axis == "x" else "requested_vertical_piecewise"
    record.setdefault("model_candidates", {})[name] = {
        "structure_forward_residual_px": residual,
        "metrics": metrics,
        "piecewise": piecewise,
    }
    select_if_better(record, name, residual, piecewise=piecewise, metrics=metrics)


def process_vertical_scale(record: dict[str, Any]) -> None:
    source = np.asarray(record["template_points"], dtype=np.float64)
    target = np.asarray(record["route_points"], dtype=np.float64)
    template = imread_unicode(Path(record["template_image"]))
    route = imread_unicode(Path(record["route_image"]))
    if template is None or route is None:
        raise RuntimeError("could not load vertical-scale images")
    diagonal = flexible.diagonal_fit(source, target)
    uniform = fit_uniform(source, target)
    diagonal_residual = flexible._forward_structure_residual(template, route, matrix=diagonal)
    uniform_residual = flexible._forward_structure_residual(template, route, matrix=uniform)
    metrics = flexible._matrix_metrics(source, target, diagonal, template)
    metrics["structure_forward_residual_px"] = diagonal_residual
    record.setdefault("model_candidates", {})["requested_vertical_axis_scale"] = {
        "matrix": diagonal.tolist(),
        "structure_forward_residual_px": diagonal_residual,
        "uniform_structure_forward_residual_px": uniform_residual,
        "metrics": metrics,
    }
    select_if_better(record, "requested_vertical_axis_scale", diagonal_residual, matrix=diagonal, metrics=metrics)


def main() -> int:
    # Use the same bright-structure mask as the base Difficulty Zhanshi fit.
    flexible.lianghapi_structure_mask = structure_mask
    payload = json.loads(CANDIDATES_PATH.read_text(encoding="utf-8-sig"))
    maps = payload.get("maps")
    if not isinstance(maps, dict):
        raise RuntimeError("candidate file has no maps object")
    for map_id in sorted(HORIZONTAL_MAPS):
        process_partition(maps[map_id], "x")
        print(f"{map_id}: horizontal candidate complete")
    for map_id in sorted(VERTICAL_MAPS):
        process_partition(maps[map_id], "y")
        print(f"{map_id}: vertical candidate complete")
    process_vertical_scale(maps[VERTICAL_SCALE_MAP])
    print(f"{VERTICAL_SCALE_MAP}: vertical-scale candidate complete")
    payload["description"] = (
        "Review-only Difficulty Zhanshi candidates with global X/Y, universal compact vertical piecewise, "
        "and requested horizontal/vertical special-case partition candidates."
    )
    CANDIDATES_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
