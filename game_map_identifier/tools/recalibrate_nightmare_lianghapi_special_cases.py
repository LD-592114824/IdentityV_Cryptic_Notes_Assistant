"""Targeted Lianghapi recalibration for the known nightmare 07/12 exceptions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from calibrate_nightmare_lianghapi_uniform_routes import (
    OUT_PATH,
    lianghapi_structure_mask,
    route_path,
)
from calibrate_nightmare_zhanshi_route_affines import (
    DEFAULT_CLEAN_ROOT,
    clean_template_path,
    make_features,
    mutual_matches,
    read_image,
    select_distributed_inliers,
    structure_mask,
)
from recalibrate_nightmare12_1st_uniform import fit_uniform, uniform_ransac


def diagonal_fit(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fit independent X/Y scales plus translation; rotation and shear remain zero."""
    x_design = np.column_stack((source[:, 0], np.ones(len(source))))
    y_design = np.column_stack((source[:, 1], np.ones(len(source))))
    sx, tx = np.linalg.lstsq(x_design, target[:, 0], rcond=None)[0]
    sy, ty = np.linalg.lstsq(y_design, target[:, 1], rcond=None)[0]
    if min(float(sx), float(sy)) <= 0:
        raise RuntimeError("invalid diagonal scale")
    return np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float64)


def diagonal_predict(matrix: np.ndarray, source: np.ndarray) -> np.ndarray:
    return source * np.array([matrix[0, 0], matrix[1, 1]]) + matrix[:, 2]


def diagonal_ransac(source: np.ndarray, target: np.ndarray, *, threshold: float = 7.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1202)
    best: tuple[int, float, np.ndarray] | None = None
    for _ in range(60000):
        indices = rng.choice(len(source), size=2, replace=False)
        dx = source[indices[1], 0] - source[indices[0], 0]
        dy = source[indices[1], 1] - source[indices[0], 1]
        if abs(dx) < 35.0 or abs(dy) < 35.0:
            continue
        sx = (target[indices[1], 0] - target[indices[0], 0]) / dx
        sy = (target[indices[1], 1] - target[indices[0], 1]) / dy
        if not (0.2 <= sx <= 2.5 and 0.2 <= sy <= 2.5):
            continue
        tx = np.mean(target[indices, 0] - sx * source[indices, 0])
        ty = np.mean(target[indices, 1] - sy * source[indices, 1])
        matrix = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float64)
        residual = np.linalg.norm(diagonal_predict(matrix, source) - target, axis=1)
        mask = residual <= threshold
        rank = (int(mask.sum()), -float(np.median(residual[mask])) if mask.any() else float("-inf"))
        if best is None or rank > best[:2]:
            best = (*rank, mask)
    if best is None or int(best[2].sum()) < 8:
        raise RuntimeError("diagonal RANSAC found too few inliers")
    src, dst = source[best[2]], target[best[2]]
    for _ in range(5):
        matrix = diagonal_fit(src, dst)
        residual = np.linalg.norm(diagonal_predict(matrix, src) - dst, axis=1)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        mask = residual <= max(1.5, min(threshold, median + 3.0 * 1.4826 * mad))
        if int(mask.sum()) < 8 or bool(mask.all()):
            break
        src, dst = src[mask], dst[mask]
    return diagonal_fit(src, dst), src, dst


def select_spread(source: np.ndarray, target: np.ndarray, matrix: np.ndarray, source_size: tuple[int, int], limit: int = 12) -> np.ndarray:
    if abs(float(matrix[0, 0]) - float(matrix[1, 1])) < 1e-9:
        return select_distributed_inliers(source, target, matrix, source_size, limit=limit)
    residuals = np.linalg.norm(diagonal_predict(matrix, source) - target, axis=1)
    source_w, source_h = source_size
    selected: list[int] = []
    occupied: set[tuple[int, int]] = set()
    minimum_distance = max(36.0, min(source_w, source_h) * 0.05)
    for index in np.argsort(residuals):
        point = source[index]
        cell = (min(3, int(point[0] * 4 / source_w)), min(3, int(point[1] * 4 / source_h)))
        if cell in occupied or any(np.linalg.norm(point - source[other]) < minimum_distance for other in selected):
            continue
        selected.append(int(index))
        occupied.add(cell)
        if len(selected) >= limit:
            break
    for index in np.argsort(residuals):
        if int(index) in selected:
            continue
        point = source[index]
        if any(np.linalg.norm(point - source[other]) < 24.0 for other in selected):
            continue
        selected.append(int(index))
        if len(selected) >= limit:
            break
    return np.asarray(selected, dtype=np.int32)


def calibration_inputs(layout: int, floor: str, *, crop_top: int = 0):
    route = read_image(route_path(layout))
    route_keypoints, route_descriptors = make_features(route, lianghapi_structure_mask(route))
    template_path = clean_template_path(DEFAULT_CLEAN_ROOT, layout, floor)
    template = read_image(template_path)
    mask = structure_mask(template, threshold=20)
    if crop_top > 0:
        mask[:crop_top] = 0
    source_keypoints, source_descriptors = make_features(template, mask)
    source, target = mutual_matches(source_keypoints, source_descriptors, route_keypoints, route_descriptors, ratio=0.78)
    return template_path, template, source, target


def update_07_1st(records: dict) -> dict:
    template_path, template, source, target = calibration_inputs(7, "1st")
    matrix, src, dst = diagonal_ransac(source, target)
    selected = select_spread(src, dst, matrix, (template.shape[1], template.shape[0]))
    if len(selected) < 6:
        raise RuntimeError("07 1F has too few distributed diagonal-scale points")
    src, dst = src[selected], dst[selected]
    matrix = diagonal_fit(src, dst)
    residual = np.linalg.norm(diagonal_predict(matrix, src) - dst, axis=1)
    record = dict(records["nightmare_07_1st"])
    record.update({
        "template_image": str(template_path),
        "matrix": matrix.tolist(),
        "template_points": src.tolist(),
        "route_points": dst.tolist(),
        "source": "lianghapi_diagonal_scale_ransac_vertical_compression_no_rotation_no_shear",
        "fit_model": "independent_x_y_scale_and_translation_no_rotation_no_shear",
        "metrics": {
            "point_pair_count": int(len(src)),
            "diagonal_ransac_inlier_count": int(len(src)),
            "rms_px": float(np.sqrt(np.mean(residual**2))),
            "median_px": float(np.median(residual)),
            "max_px": float(np.max(residual)),
            "scale_x": float(matrix[0, 0]),
            "scale_y": float(matrix[1, 1]),
            "source_span_fraction": [float(np.ptp(src[:, 0]) / template.shape[1]), float(np.ptp(src[:, 1]) / template.shape[0])],
        },
    })
    return record


def update_12_2nd(records: dict) -> dict:
    template_path, template, source, target = calibration_inputs(12, "2nd")
    matrix, src, dst = diagonal_ransac(source, target)
    selected = select_spread(src, dst, matrix, (template.shape[1], template.shape[0]))
    if len(selected) < 6:
        raise RuntimeError("12 2F has too few distributed diagonal-scale points")
    src, dst = src[selected], dst[selected]
    matrix = diagonal_fit(src, dst)
    residual = np.linalg.norm(diagonal_predict(matrix, src) - dst, axis=1)
    record = dict(records["nightmare_12_2nd"])
    record.update({
        "template_image": str(template_path),
        "matrix": matrix.tolist(),
        "template_points": src.tolist(),
        "route_points": dst.tolist(),
        "source": "lianghapi_diagonal_scale_ransac_vertical_stretch_no_rotation_no_shear",
        "fit_model": "independent_x_y_scale_and_translation_no_rotation_no_shear",
        "metrics": {
            "point_pair_count": int(len(src)),
            "diagonal_ransac_inlier_count": int(len(src)),
            "rms_px": float(np.sqrt(np.mean(residual**2))),
            "median_px": float(np.median(residual)),
            "max_px": float(np.max(residual)),
            "scale_x": float(matrix[0, 0]),
            "scale_y": float(matrix[1, 1]),
            "source_span_fraction": [float(np.ptp(src[:, 0]) / template.shape[1]), float(np.ptp(src[:, 1]) / template.shape[0])],
        },
    })
    return record


def main() -> int:
    payload = json.loads(OUT_PATH.read_text(encoding="utf-8-sig"))
    records = payload["maps"]
    before_07 = dict(records["nightmare_07_1st"])
    before_12 = dict(records["nightmare_12_2nd"])
    records["nightmare_07_1st"] = update_07_1st(records)
    records["nightmare_12_2nd"] = update_12_2nd(records)
    payload["special_case_comparisons"] = {
        "nightmare_07_1st": {"previous": before_07.get("metrics"), "current": records["nightmare_07_1st"].get("metrics")},
        "nightmare_12_2nd": {"previous": before_12.get("metrics"), "current": records["nightmare_12_2nd"].get("metrics")},
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for map_id in ("nightmare_07_1st", "nightmare_12_2nd"):
        print(map_id, json.dumps(records[map_id]["metrics"], ensure_ascii=False))
    print(OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
