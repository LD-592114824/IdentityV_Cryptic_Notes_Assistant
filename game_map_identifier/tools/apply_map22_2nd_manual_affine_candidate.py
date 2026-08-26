"""Apply the manually collected map_22_2nd point-pair affine as a review candidate."""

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


MAP_ID = "map_22_2nd"
CANDIDATES_PATH = ROOT / "config" / "zhanshi_route_map_affines_candidates.json"
MANUAL_PATH = ROOT / "assets" / "debug" / "manual_route_affine_calibration" / MAP_ID / "manual_precise_route_point_pairs.json"


def structure_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.morphologyEx(cv2.inRange(gray, 20, 255), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def main() -> int:
    flexible.lianghapi_structure_mask = structure_mask
    manual = json.loads(MANUAL_PATH.read_text(encoding="utf-8-sig"))
    source = np.asarray(manual["template_points"], dtype=np.float64)
    target = np.asarray(manual["route_points"], dtype=np.float64)
    matrix = np.asarray(manual["matrix"], dtype=np.float64)
    if source.shape != target.shape or len(source) < 3 or matrix.shape != (2, 3):
        raise RuntimeError("manual point-pair record is invalid")
    template = imread_unicode(Path(manual["template_image"]))
    route = imread_unicode(Path(manual["route_image"]))
    if template is None or route is None:
        raise RuntimeError("manual calibration images are unavailable")
    predicted = source @ matrix[:, :2].T + matrix[:, 2]
    errors = np.linalg.norm(predicted - target, axis=1)
    structure_residual = flexible._forward_structure_residual(template, route, matrix=matrix)
    span = np.ptp(source, axis=0)
    metrics = {
        "point_pair_count": int(len(source)),
        "rms_px": float(np.sqrt(np.mean(errors**2))),
        "median_px": float(np.median(errors)),
        "max_px": float(np.max(errors)),
        "point_errors_px": [float(value) for value in errors],
        "source_span_fraction": [
            float(span[0] / template.shape[1]),
            float(span[1] / template.shape[0]),
        ],
        "structure_forward_residual_px": structure_residual,
        "matrix_terms": {
            "scale_x": float(matrix[0, 0]),
            "shear_x_from_y": float(matrix[0, 1]),
            "shear_y_from_x": float(matrix[1, 0]),
            "scale_y": float(matrix[1, 1]),
        },
    }
    payload = json.loads(CANDIDATES_PATH.read_text(encoding="utf-8-sig"))
    record = payload["maps"][MAP_ID]
    record.setdefault("model_candidates", {})["manual_precise_affine"] = {
        "matrix": matrix.tolist(),
        "structure_forward_residual_px": structure_residual,
        "metrics": metrics,
        "manual_point_pairs_path": str(MANUAL_PATH),
        "inlier_indices_ransac_4px": [0, 1, 3, 4],
        "note": "All five manually selected points are retained for visual review; point 3 has a larger residual and is reported rather than discarded.",
    }
    # Remove the prior selected partition so the inspector renders the manual
    # full affine matrix instead of taking its piecewise rendering branch.
    record.pop("piecewise", None)
    record.update(
        {
            "matrix": matrix.tolist(),
            "template_points": source.tolist(),
            "route_points": target.tolist(),
            "source": "difficulty_zhanshi_map22_2nd_manual_precise_point_pairs",
            "fit_model": "manual_full_affine_with_small_rotation_shear",
            "metrics": metrics,
            "selection": {
                **record["selection"],
                "selected_model": "manual_precise_affine",
                "selected_structure_forward_residual_px": structure_residual,
                "reason": "manual fine point-pair affine pending visual acceptance",
            },
        }
    )
    CANDIDATES_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"map_id": MAP_ID, "matrix": matrix.tolist(), "metrics": metrics}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
