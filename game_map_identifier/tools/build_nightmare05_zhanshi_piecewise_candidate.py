"""Build a review-only piecewise vertical transform for Zhanshi nightmare_05_1st."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from calibrate_nightmare_zhanshi_route_affines import (
    DEFAULT_CLEAN_ROOT,
    clean_template_path,
    make_features,
    mutual_matches,
    read_image,
    structure_mask,
)
from recalibrate_nightmare_lianghapi_special_cases import (
    diagonal_fit,
    diagonal_predict,
    diagonal_ransac,
    select_spread,
)


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PATH = ROOT / "config" / "nightmare_zhanshi_route_map_affines.json"
REVIEW_PATH = ROOT / "config" / "nightmare_zhanshi_route_map_affines_review_candidates.json"
ROUTE_PATH = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\route\zhanshi\5.jpg")
MAP_ID = "nightmare_05_1st"
TOP_TEMPLATE_RECT = (120, 0, 760, 250)
TOP_ROUTE_SEARCH_RECT = (150, 1500, 2300, 950)
BLEND_Y = (180, 360)


def top_matrix(template: np.ndarray, route: np.ndarray) -> tuple[np.ndarray, dict]:
    tx, ty, width, height = TOP_TEMPLATE_RECT
    sx0, sy0, search_width, search_height = TOP_ROUTE_SEARCH_RECT
    source = structure_mask(template, threshold=20)[ty : ty + height, tx : tx + width]
    target = structure_mask(route, threshold=20)[sy0 : sy0 + search_height, sx0 : sx0 + search_width]
    best: tuple[float, float, float, tuple[int, int], tuple[int, int]] | None = None
    for scale_x in np.arange(2.12, 2.205, 0.005):
        for scale_y in np.arange(2.24, 2.365, 0.005):
            scaled = cv2.resize(source, (max(1, round(width * scale_x)), max(1, round(height * scale_y))), interpolation=cv2.INTER_NEAREST)
            if scaled.shape[0] >= target.shape[0] or scaled.shape[1] >= target.shape[1]:
                continue
            response = cv2.matchTemplate(target, scaled, cv2.TM_SQDIFF_NORMED)
            score, _unused, location, _unused2 = cv2.minMaxLoc(response)
            candidate = (float(score), float(scale_x), float(scale_y), (location[0] + sx0, location[1] + sy0), (scaled.shape[1], scaled.shape[0]))
            if best is None or candidate[0] < best[0]:
                best = candidate
    if best is None:
        raise RuntimeError("could not match Zhanshi 05 1F upper structure")
    score, scale_x, scale_y, location, scaled_size = best
    matrix = np.array(
        [[scale_x, 0.0, location[0] - scale_x * tx], [0.0, scale_y, location[1] - scale_y * ty]],
        dtype=np.float64,
    )
    return matrix, {"match_score": score, "match_location": list(location), "scaled_size": list(scaled_size), "top_template_rect": list(TOP_TEMPLATE_RECT), "route_search_rect": list(TOP_ROUTE_SEARCH_RECT)}


def lower_matrix(template: np.ndarray, route: np.ndarray) -> tuple[np.ndarray, dict]:
    route_keypoints, route_descriptors = make_features(route, structure_mask(route, threshold=20))
    source_keypoints, source_descriptors = make_features(template, structure_mask(template, threshold=20))
    source, target = mutual_matches(source_keypoints, source_descriptors, route_keypoints, route_descriptors, ratio=0.76)
    matrix, src, dst = diagonal_ransac(source, target, threshold=8.0)
    selected = select_spread(src, dst, matrix, (template.shape[1], template.shape[0]))
    if len(selected) < 6:
        raise RuntimeError("too few distributed Zhanshi 05 1F lower anchors")
    src, dst = src[selected], dst[selected]
    matrix = diagonal_fit(src, dst)
    residual = np.linalg.norm(diagonal_predict(matrix, src) - dst, axis=1)
    return matrix, {"point_pair_count": int(len(src)), "rms_px": float(np.sqrt(np.mean(residual**2))), "median_px": float(np.median(residual)), "max_px": float(np.max(residual)), "source_span_fraction": [float(np.ptp(src[:, 0]) / template.shape[1]), float(np.ptp(src[:, 1]) / template.shape[0])], "template_points": src.tolist(), "route_points": dst.tolist()}


def main() -> int:
    payload = json.loads(RUNTIME_PATH.read_text(encoding="utf-8-sig"))
    record = dict(payload["maps"][MAP_ID])
    template_path = clean_template_path(DEFAULT_CLEAN_ROOT, 5, "1st")
    template, route = read_image(template_path), read_image(ROUTE_PATH)
    upper, upper_meta = top_matrix(template, route)
    lower, lower_meta = lower_matrix(template, route)
    record.update({
        "matrix": lower.tolist(),
        "template_image": str(template_path),
        "route_image": str(ROUTE_PATH),
        "template_points": lower_meta.pop("template_points"),
        "route_points": lower_meta.pop("route_points"),
        "source": "zhanshi_piecewise_vertical_blend_upper_structure_plus_lower_diagonal_scale",
        "fit_model": "piecewise_diagonal_scale_and_translation_no_rotation_no_shear",
        "piecewise": {"type": "vertical_blend_diagonal_affines", "upper_matrix": upper.tolist(), "lower_matrix": lower.tolist(), "source_y_blend": list(BLEND_Y), "upper_source": "upper_route_structure_match", "lower_source": "distributed_middle_lower_structure_matches", "top_match": upper_meta},
        "metrics": {**lower_meta, "upper_scale_x": float(upper[0, 0]), "upper_scale_y": float(upper[1, 1]), "lower_scale_x": float(lower[0, 0]), "lower_scale_y": float(lower[1, 1])},
    })
    payload["maps"][MAP_ID] = record
    payload["description"] = "Review-only Zhanshi runtime baseline with a piecewise candidate for nightmare_05_1st."
    REVIEW_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"piecewise": record["piecewise"], "metrics": record["metrics"]}, ensure_ascii=False, indent=2))
    print(REVIEW_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
