"""Expand map_22_2nd anchor coverage with spatially constrained SIFT matches."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import calibrate_nightmare_lianghapi_flexible_routes as flexible
from src.utils import imread_unicode


PATH = ROOT / "config" / "zhanshi_route_map_affines_candidates.json"
MAP_ID = "map_22_2nd"
GATE_RADIUS = 850.0


def structure_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.morphologyEx(cv2.inRange(gray, 20, 255), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def candidate_pairs(template: np.ndarray, route: np.ndarray, initial: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.008, edgeThreshold=12)
    template_keypoints, template_descriptors = sift.detectAndCompute(
        cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), structure_mask(template)
    )
    route_keypoints, route_descriptors = sift.detectAndCompute(
        cv2.cvtColor(route, cv2.COLOR_BGR2GRAY), structure_mask(route)
    )
    if template_descriptors is None or route_descriptors is None:
        raise RuntimeError("could not compute enough structure descriptors")
    source: list[np.ndarray] = []
    target: list[np.ndarray] = []
    descriptor_distances: list[float] = []
    for index, matches in enumerate(cv2.BFMatcher(cv2.NORM_L2).knnMatch(template_descriptors, route_descriptors, k=6)):
        if len(matches) < 2 or matches[0].distance >= 0.84 * matches[1].distance:
            continue
        point = np.asarray(template_keypoints[index].pt, dtype=np.float64)
        predicted = initial[:, :2] @ point + initial[:, 2]
        best: tuple[float, float, int] | None = None
        for match in matches:
            route_point = np.asarray(route_keypoints[match.trainIdx].pt, dtype=np.float64)
            distance = float(np.linalg.norm(route_point - predicted))
            if distance <= GATE_RADIUS and (best is None or (distance, match.distance) < best[:2]):
                best = (distance, float(match.distance), int(match.trainIdx))
        if best is not None:
            source.append(point)
            target.append(np.asarray(route_keypoints[best[2]].pt, dtype=np.float64))
            descriptor_distances.append(best[1])
    if len(source) < 12:
        raise RuntimeError(f"only {len(source)} constrained feature pairs")
    return np.asarray(source), np.asarray(target), np.asarray(descriptor_distances)


def coverage_ransac(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(22)
    best: tuple[tuple[float, float], np.ndarray] | None = None
    for _ in range(150000):
        first, second = rng.choice(len(source), 2, replace=False)
        delta = source[second] - source[first]
        if abs(delta[0]) < 60 or abs(delta[1]) < 60:
            continue
        scale_x = (target[second, 0] - target[first, 0]) / delta[0]
        scale_y = (target[second, 1] - target[first, 1]) / delta[1]
        if not (1.5 < scale_x < 4.5 and 1.5 < scale_y < 4.5):
            continue
        offset_x = float(np.mean(target[[first, second], 0] - scale_x * source[[first, second], 0]))
        offset_y = float(np.mean(target[[first, second], 1] - scale_y * source[[first, second], 1]))
        error = np.linalg.norm(source * np.asarray([scale_x, scale_y]) + [offset_x, offset_y] - target, axis=1)
        keep = error < 25.0
        if not keep.any():
            continue
        cells = {
            (min(3, int(point[0] * 4 / 900)), min(3, int(point[1] * 4 / 900)))
            for point in source[keep]
        }
        rank = (float(len(cells) * 100 + int(keep.sum())), -float(np.median(error[keep])))
        if best is None or rank > best[0]:
            best = (rank, keep)
    if best is None:
        raise RuntimeError("coverage RANSAC found no valid model")
    return best[1]


def select_uniform(source: np.ndarray, target: np.ndarray, distances: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    residual = np.linalg.norm(flexible.diagonal_predict(matrix, source) - target, axis=1)
    ranked = np.argsort(residual + distances * 0.01)
    selected: list[int] = []
    occupied: set[tuple[int, int]] = set()
    for index in ranked:
        point = source[index]
        cell = (min(3, int(point[0] * 4 / 900)), min(3, int(point[1] * 4 / 900)))
        if cell in occupied or any(np.linalg.norm(point - source[other]) < 75 for other in selected):
            continue
        selected.append(int(index))
        occupied.add(cell)
    for index in ranked:
        if int(index) in selected:
            continue
        point = source[index]
        if any(np.linalg.norm(point - source[other]) < 45 for other in selected):
            continue
        selected.append(int(index))
        if len(selected) >= 10:
            break
    if len(selected) < 8:
        raise RuntimeError("coverage filter retained fewer than eight anchors")
    return np.asarray(selected[:10], dtype=np.int32)


def vertical_piecewise_candidate(
    source: np.ndarray,
    target: np.ndarray,
    template: np.ndarray,
    route: np.ndarray,
) -> tuple[dict, dict]:
    order = np.argsort(source[:, 1], kind="stable")
    split = len(order) // 2
    upper_indices, lower_indices = order[:split], order[split:]
    upper = flexible.diagonal_fit(source[upper_indices], target[upper_indices])
    lower = flexible.diagonal_fit(source[lower_indices], target[lower_indices])
    midpoint = float((source[upper_indices[-1], 1] + source[lower_indices[0], 1]) / 2.0)
    piecewise = {
        "type": "vertical_blend_diagonal_affines",
        "upper_matrix": upper.tolist(),
        "lower_matrix": lower.tolist(),
        "source_y_blend": [midpoint - 45.0, midpoint + 45.0],
        "upper_source": "coverage_augmented_upper_anchors",
        "lower_source": "coverage_augmented_lower_anchors",
    }
    predicted = flexible._piecewise_predict(piecewise, source)
    error = np.linalg.norm(predicted - target, axis=1)
    metrics = {
        "point_pair_count": int(len(source)),
        "upper_point_pair_count": int(len(upper_indices)),
        "lower_point_pair_count": int(len(lower_indices)),
        "rms_px": float(np.sqrt(np.mean(error**2))),
        "median_px": float(np.median(error)),
        "max_px": float(np.max(error)),
        "upper_scale_x": float(upper[0, 0]),
        "upper_scale_y": float(upper[1, 1]),
        "lower_scale_x": float(lower[0, 0]),
        "lower_scale_y": float(lower[1, 1]),
        "source_span_fraction": [
            float(np.ptp(source[:, 0]) / template.shape[1]),
            float(np.ptp(source[:, 1]) / template.shape[0]),
        ],
    }
    metrics["structure_forward_residual_px"] = flexible._forward_structure_residual(
        template,
        route,
        piecewise=piecewise,
    )
    return piecewise, metrics


def main() -> int:
    flexible.lianghapi_structure_mask = structure_mask
    payload = json.loads(PATH.read_text(encoding="utf-8-sig"))
    record = payload["maps"][MAP_ID]
    template = imread_unicode(Path(record["template_image"]))
    route = imread_unicode(Path(record["route_image"]))
    if template is None or route is None:
        raise RuntimeError("could not read map_22_2nd images")
    initial = np.asarray(record["matrix"], dtype=np.float64)
    source, target, distances = candidate_pairs(template, route, initial)
    keep = coverage_ransac(source, target)
    source, target, distances = source[keep], target[keep], distances[keep]
    preliminary = flexible.diagonal_fit(source, target)
    selected = select_uniform(source, target, distances, preliminary)
    source, target = source[selected], target[selected]
    matrix = flexible.diagonal_fit(source, target)
    metrics = flexible._matrix_metrics(source, target, matrix, template)
    structure_residual = flexible._forward_structure_residual(template, route, matrix=matrix)
    metrics["structure_forward_residual_px"] = structure_residual
    metrics["template_grid_cells"] = [
        list(cell)
        for cell in sorted({
            (min(3, int(point[0] * 4 / template.shape[1])), min(3, int(point[1] * 4 / template.shape[0])))
            for point in source
        })
    ]
    metrics["candidate_pairs_before_ransac"] = int(len(keep))
    candidate = {
        "matrix": matrix.tolist(),
        "template_points": source.tolist(),
        "route_points": target.tolist(),
        "structure_forward_residual_px": structure_residual,
        "metrics": metrics,
        "pair_source": "spatially_constrained_sift_with_coverage_ransac",
    }
    record.setdefault("model_candidates", {})["coverage_augmented_diagonal"] = candidate
    piecewise, piecewise_metrics = vertical_piecewise_candidate(source, target, template, route)
    record["model_candidates"]["coverage_augmented_vertical_piecewise"] = {
        "structure_forward_residual_px": piecewise_metrics["structure_forward_residual_px"],
        "metrics": piecewise_metrics,
        "piecewise": piecewise,
    }
    record.update(
        {
            "matrix": piecewise["lower_matrix"],
            "template_points": source.tolist(),
            "route_points": target.tolist(),
            "piecewise": piecewise,
            "source": "difficulty_zhanshi_map22_2nd_coverage_augmented_vertical_piecewise",
            "fit_model": "piecewise_diagonal_scale_and_translation_no_rotation_no_shear",
            "metrics": piecewise_metrics,
            "selection": {
                **record["selection"],
                "selected_model": "coverage_augmented_vertical_piecewise",
                "selected_structure_forward_residual_px": piecewise_metrics["structure_forward_residual_px"],
                "reason": "selected for requested vertical partition after broad anchor coverage augmentation",
            },
        }
    )
    PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"map_id": MAP_ID, "metrics": metrics, "matrix": matrix.tolist()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
