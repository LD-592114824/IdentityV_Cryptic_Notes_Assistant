"""Build a review-only piecewise vertical transform for nightmare_05_1st."""

from __future__ import annotations

import json

import cv2
import numpy as np

from calibrate_nightmare_lianghapi_uniform_routes import OUT_PATH, lianghapi_structure_mask, route_path
from calibrate_nightmare_zhanshi_route_affines import (
    DEFAULT_CLEAN_ROOT,
    clean_template_path,
    read_image,
    structure_mask,
)
from recalibrate_nightmare_lianghapi_special_cases import (
    calibration_inputs,
    diagonal_fit,
    diagonal_predict,
    diagonal_ransac,
    select_spread,
)


MAP_ID = "nightmare_05_1st"
TOP_TEMPLATE_RECT = (170, 0, 620, 250)
TOP_ROUTE_SEARCH_RECT = (80, 950, 820, 420)
BLEND_Y = (180, 360)


def top_structure_matrix(template: np.ndarray, route: np.ndarray) -> tuple[np.ndarray, dict]:
    tx, ty, width, height = TOP_TEMPLATE_RECT
    sx0, sy0, search_width, search_height = TOP_ROUTE_SEARCH_RECT
    source = structure_mask(template, threshold=20)[ty : ty + height, tx : tx + width]
    target = lianghapi_structure_mask(route)[sy0 : sy0 + search_height, sx0 : sx0 + search_width]
    best: tuple[float, float, float, tuple[int, int], tuple[int, int]] | None = None
    for scale_x in np.arange(0.82, 0.98, 0.005):
        for scale_y in np.arange(0.78, 0.99, 0.005):
            scaled = cv2.resize(source, (max(1, round(width * scale_x)), max(1, round(height * scale_y))), interpolation=cv2.INTER_NEAREST)
            if scaled.shape[0] >= target.shape[0] or scaled.shape[1] >= target.shape[1]:
                continue
            response = cv2.matchTemplate(target, scaled, cv2.TM_SQDIFF_NORMED)
            value, _unused, location, _unused2 = cv2.minMaxLoc(response)
            candidate = (float(value), float(scale_x), float(scale_y), (location[0] + sx0, location[1] + sy0), (scaled.shape[1], scaled.shape[0]))
            if best is None or candidate[0] < best[0]:
                best = candidate
    if best is None:
        raise RuntimeError("could not match the upper 05 1F structure")
    score, scale_x, scale_y, location, scaled_size = best
    matrix = np.array(
        [[scale_x, 0.0, location[0] - scale_x * tx], [0.0, scale_y, location[1] - scale_y * ty]],
        dtype=np.float64,
    )
    return matrix, {
        "top_template_rect": [tx, ty, width, height],
        "route_search_rect": [sx0, sy0, search_width, search_height],
        "match_score": score,
        "match_location": list(location),
        "scaled_size": list(scaled_size),
    }


def lower_structure_matrix() -> tuple[np.ndarray, dict]:
    _path, template, source, target = calibration_inputs(5, "1st")
    matrix, src, dst = diagonal_ransac(source, target)
    selected = select_spread(src, dst, matrix, (template.shape[1], template.shape[0]))
    if len(selected) < 6:
        raise RuntimeError("05 1F has too few distributed lower-structure anchors")
    src, dst = src[selected], dst[selected]
    matrix = diagonal_fit(src, dst)
    residual = np.linalg.norm(diagonal_predict(matrix, src) - dst, axis=1)
    return matrix, {
        "point_pair_count": int(len(src)),
        "diagonal_ransac_inlier_count": int(len(src)),
        "rms_px": float(np.sqrt(np.mean(residual**2))),
        "median_px": float(np.median(residual)),
        "max_px": float(np.max(residual)),
        "source_span_fraction": [float(np.ptp(src[:, 0]) / template.shape[1]), float(np.ptp(src[:, 1]) / template.shape[0])],
    }


def main() -> int:
    payload = json.loads(OUT_PATH.read_text(encoding="utf-8-sig"))
    record = dict(payload["maps"][MAP_ID])
    template_path = clean_template_path(DEFAULT_CLEAN_ROOT, 5, "1st")
    template = read_image(template_path)
    route = read_image(route_path(5))
    upper_matrix, top_match = top_structure_matrix(template, route)
    lower_matrix, lower_metrics = lower_structure_matrix()
    record["matrix"] = lower_matrix.tolist()
    record["template_image"] = str(template_path)
    record["piecewise"] = {
        "type": "vertical_blend_diagonal_affines",
        "upper_matrix": upper_matrix.tolist(),
        "lower_matrix": lower_matrix.tolist(),
        "source_y_blend": list(BLEND_Y),
        "upper_source": "upper_route_structure_match",
        "lower_source": "distributed_middle_lower_structure_matches",
        "top_match": top_match,
    }
    record["source"] = "lianghapi_piecewise_vertical_blend_upper_structure_plus_lower_diagonal_scale"
    record["fit_model"] = "piecewise_diagonal_scale_and_translation_no_rotation_no_shear"
    record["metrics"] = {**lower_metrics, "upper_scale_x": float(upper_matrix[0, 0]), "upper_scale_y": float(upper_matrix[1, 1]), "lower_scale_x": float(lower_matrix[0, 0]), "lower_scale_y": float(lower_matrix[1, 1])}
    payload["maps"][MAP_ID] = record
    payload.setdefault("special_case_comparisons", {})[MAP_ID] = {"piecewise": record["piecewise"], "reason": "upper route artwork has a different vertical scale from the middle/lower structure"}
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"piecewise": record["piecewise"], "metrics": record["metrics"]}, ensure_ascii=False, indent=2))
    print(OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
