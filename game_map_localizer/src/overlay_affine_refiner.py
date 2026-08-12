from __future__ import annotations

import cv2
import numpy as np

from .template_preprocessor import ProcessedTemplate


def _nearest_edge_lookup(edge_mask: np.ndarray) -> tuple[np.ndarray, dict[int, tuple[float, float]]]:
    source = np.where(edge_mask > 0, 0, 255).astype(np.uint8)
    _distance, labels = cv2.distanceTransformWithLabels(
        source,
        cv2.DIST_L2,
        3,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    ys, xs = np.nonzero(edge_mask)
    lookup: dict[int, tuple[float, float]] = {}
    for x, y in zip(xs, ys):
        lookup[int(labels[y, x])] = (float(x), float(y))
    return labels, lookup


def _edge_correspondences(
    roi_points: np.ndarray,
    matrix: np.ndarray,
    labels: np.ndarray,
    lookup: dict[int, tuple[float, float]],
    max_distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    projected = cv2.transform(roi_points.reshape(1, -1, 2), matrix).reshape(-1, 2)
    height, width = labels.shape
    rounded = np.rint(projected).astype(np.int32)
    inside = (
        (rounded[:, 0] >= 0)
        & (rounded[:, 0] < width)
        & (rounded[:, 1] >= 0)
        & (rounded[:, 1] < height)
    )
    source: list[np.ndarray] = []
    target: list[tuple[float, float]] = []
    distances: list[float] = []
    for index in np.flatnonzero(inside):
        x, y = rounded[index]
        nearest = lookup.get(int(labels[y, x]))
        if nearest is None:
            continue
        distance = float(np.linalg.norm(projected[index] - np.float32(nearest)))
        if distance <= max_distance:
            source.append(roi_points[index])
            target.append(nearest)
            distances.append(distance)
    if not source:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty, np.empty(0, dtype=np.float32)
    return np.float32(source), np.float32(target), np.float32(distances)


def refine_overlay_roi_to_template_affine(
    *,
    observation_edge_mask: np.ndarray,
    observation_bbox: tuple[int, int, int, int],
    template: ProcessedTemplate,
    best_position: tuple[float, float],
    best_scale: float,
    cfg: dict,
) -> tuple[np.ndarray | None, dict[str, float | int | bool]]:
    """Refine only the screen overlay transform; localization remains unchanged."""
    diagnostics: dict[str, float | int | bool] = {"accepted": False}
    if not bool(cfg.get("overlay_affine_refine_enabled", True)) or best_scale <= 0:
        return None, diagnostics
    ys, xs = np.nonzero(observation_edge_mask)
    template_edge_count = cv2.countNonZero(template.edge_mask)
    minimum_points = max(20, int(cfg.get("overlay_affine_refine_min_points", 60)))
    if len(xs) < minimum_points or template_edge_count < minimum_points:
        diagnostics["point_count"] = int(len(xs))
        return None, diagnostics

    stride = max(1, int(np.ceil(len(xs) / max(500, int(cfg.get("overlay_affine_refine_max_points", 3000))))))
    ox, oy, _ow, _oh = observation_bbox
    roi_points = np.column_stack((xs[::stride] + ox, ys[::stride] + oy)).astype(np.float32)
    matrix = np.float32(
        [
            [best_scale, 0.0, float(best_position[0]) - best_scale * ox],
            [0.0, best_scale, float(best_position[1]) - best_scale * oy],
        ]
    )
    initial = matrix.copy()
    labels, lookup = _nearest_edge_lookup(template.edge_mask)
    gate = max(2.0, float(cfg.get("overlay_affine_refine_max_edge_distance", 10.0)))
    before_median: float | None = None
    inlier_count = 0
    for _ in range(max(1, int(cfg.get("overlay_affine_refine_iterations", 3)))):
        source, target, distances = _edge_correspondences(roi_points, matrix, labels, lookup, gate)
        if len(source) < minimum_points:
            diagnostics["point_count"] = int(len(source))
            return None, diagnostics
        if before_median is None:
            before_median = float(np.median(distances))
        candidate, inliers = cv2.estimateAffine2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=float(cfg.get("overlay_affine_refine_ransac_threshold", 2.5)),
            maxIters=2000,
            confidence=0.995,
            refineIters=10,
        )
        if candidate is None or not np.isfinite(candidate).all():
            return None, diagnostics
        matrix = candidate.astype(np.float32)
        inlier_count = int(np.count_nonzero(inliers)) if inliers is not None else 0

    source, _target, after_distances = _edge_correspondences(roi_points, matrix, labels, lookup, gate)
    if len(after_distances) < minimum_points or before_median is None:
        return None, diagnostics
    after_median = float(np.median(after_distances))
    relative = matrix[:, :2] @ np.linalg.inv(initial[:, :2])
    singular_values = np.linalg.svd(relative, compute_uv=False)
    max_linear_change = max(0.001, float(cfg.get("overlay_affine_refine_max_linear_change", 0.025)))
    linear_ok = bool(np.all(np.abs(singular_values - 1.0) <= max_linear_change))
    anchor = np.float32([ox, oy])
    initial_anchor = initial[:, :2] @ anchor + initial[:, 2]
    refined_anchor = matrix[:, :2] @ anchor + matrix[:, 2]
    anchor_shift = float(np.linalg.norm(refined_anchor - initial_anchor))
    shift_ok = anchor_shift <= float(cfg.get("overlay_affine_refine_max_anchor_shift", 12.0))
    improvement = before_median - after_median
    accepted = (
        linear_ok
        and shift_ok
        and inlier_count >= minimum_points
        and improvement >= float(cfg.get("overlay_affine_refine_min_improvement", 0.15))
    )
    diagnostics.update(
        {
            "accepted": accepted,
            "point_count": int(len(source)),
            "inlier_count": inlier_count,
            "before_median": before_median,
            "after_median": after_median,
            "improvement": improvement,
            "anchor_shift": anchor_shift,
            "linear_scale_min": float(np.min(singular_values)),
            "linear_scale_max": float(np.max(singular_values)),
        }
    )
    if not accepted:
        return None, diagnostics
    matrix[:, 2] += np.float32(template.crop_offset)
    return matrix, diagnostics
