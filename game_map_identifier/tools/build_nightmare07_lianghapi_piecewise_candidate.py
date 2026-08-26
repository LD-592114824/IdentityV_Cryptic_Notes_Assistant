"""Build a review-only piecewise vertical transform for nightmare_07_1st."""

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


MAP_ID = "nightmare_07_1st"
TOP_TEMPLATE_RECT = (175, 0, 300, 255)
TOP_ROUTE_SEARCH_RECT = (180, 760, 390, 320)
TOP_SCALE_X = (0.70, 0.86, 0.005)
TOP_SCALE_Y = (0.62, 0.80, 0.005)
BLEND_Y = (255, 430)


def top_structure_matrix(template: np.ndarray, route: np.ndarray) -> tuple[np.ndarray, dict]:
    tx, ty, width, height = TOP_TEMPLATE_RECT
    sx0, sy0, search_width, search_height = TOP_ROUTE_SEARCH_RECT
    template_mask = structure_mask(template, threshold=20)[ty : ty + height, tx : tx + width]
    route_mask = lianghapi_structure_mask(route)
    best: tuple[float, float, float, tuple[int, int], tuple[int, int]] | None = None
    for scale_x in np.arange(*TOP_SCALE_X):
        for scale_y in np.arange(*TOP_SCALE_Y):
            scaled = cv2.resize(
                template_mask,
                (max(1, round(width * float(scale_x))), max(1, round(height * float(scale_y)))),
                interpolation=cv2.INTER_NEAREST,
            )
            search = route_mask[sy0 : sy0 + search_height, sx0 : sx0 + search_width]
            if scaled.shape[0] >= search.shape[0] or scaled.shape[1] >= search.shape[1]:
                continue
            response = cv2.matchTemplate(search, scaled, cv2.TM_SQDIFF_NORMED)
            value, _unused, location, _unused2 = cv2.minMaxLoc(response)
            if best is None or value < best[0]:
                best = (
                    float(value),
                    float(scale_x),
                    float(scale_y),
                    (int(location[0] + sx0), int(location[1] + sy0),),
                    (int(scaled.shape[1]), int(scaled.shape[0])),
                )
    if best is None:
        raise RuntimeError("could not match the upper 07 1F structural block")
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


def main() -> int:
    payload = json.loads(OUT_PATH.read_text(encoding="utf-8-sig"))
    record = dict(payload["maps"][MAP_ID])
    template_path = clean_template_path(DEFAULT_CLEAN_ROOT, 7, "1st")
    route = read_image(route_path(7))
    template = read_image(template_path)
    upper_matrix, top_match = top_structure_matrix(template, route)
    lower_matrix = np.asarray(record["matrix"], dtype=np.float64)
    record["piecewise"] = {
        "type": "vertical_blend_diagonal_affines",
        "upper_matrix": upper_matrix.tolist(),
        "lower_matrix": lower_matrix.tolist(),
        "source_y_blend": list(BLEND_Y),
        "upper_source": "top_T_room_and_adjacent_corridor_structure_match",
        "lower_source": "distributed_lower_map_structure_matches",
        "top_match": top_match,
    }
    record["source"] = "lianghapi_piecewise_vertical_blend_top_structure_plus_lower_diagonal_scale"
    record["fit_model"] = "piecewise_diagonal_scale_and_translation_no_rotation_no_shear"
    payload["maps"][MAP_ID] = record
    payload.setdefault("special_case_comparisons", {})[MAP_ID] = {
        "piecewise": record["piecewise"],
        "reason": "upper map structure is locally displaced relative to the lower map structure in the route artwork",
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["piecewise"], ensure_ascii=False, indent=2))
    print(OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
