from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LOCALIZER = ROOT.parent / "game_map_localizer"
if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

from src.color_segmenter import segment_map
from src.ignore_regions import build_static_ignore_mask
from src.utils import imread_unicode


MAP_ID = "nightmare_12_2nd"
SESSION_PREFIX = "20260822_224"
DEBUG_DIR = ROOT / "assets" / "debug" / "nightmare_12_2nd_latest_roi_scale_review"
TEMPLATE_PATH = LOCALIZER / "templates_nightmare_clean" / f"{MAP_ID}.png"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    template = imread_unicode(TEMPLATE_PATH)
    if template is None:
        raise RuntimeError(f"cannot read {TEMPLATE_PATH}")
    candidates = []
    for path in sorted((ROOT / "assets" / "debug" / "semantic_cv_location").glob(f"{SESSION_PREFIX}*_{MAP_ID}")):
        if not (path / "input_roi.png").exists() or not (path / "floor_detection.json").exists():
            continue
        if read_json(path / "floor_detection.json").get("detected_floor") == "2nd":
            candidates.append(path)
    if not candidates:
        raise RuntimeError("no current-session correctly classified second-floor ROIs")
    config = read_json(candidates[-1] / "config_runtime.json")
    template_mask = cv2.dilate(segment_map(template, config).map_mask, np.ones((9, 9), np.uint8))
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.008, edgeThreshold=8)
    key_template, desc_template = sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), template_mask)
    if desc_template is None:
        raise RuntimeError("template has no SIFT descriptors")
    estimates = []
    for session_dir in candidates:
        roi = imread_unicode(session_dir / "input_roi.png")
        if roi is None:
            continue
        roi_mask = cv2.dilate(segment_map(roi, config, ignore_mask=build_static_ignore_mask(roi.shape, config), infer_known_background=False).map_mask, np.ones((9, 9), np.uint8))
        key_roi, desc_roi = sift.detectAndCompute(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), roi_mask)
        if desc_roi is None:
            continue
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_roi, desc_template, k=2)
        good = [first for first, second in pairs if first.distance < 0.74 * second.distance]
        if len(good) < 6:
            continue
        source = np.float32([key_roi[item.queryIdx].pt for item in good])
        target = np.float32([key_template[item.trainIdx].pt for item in good])
        affine, inlier_mask = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=30000, confidence=0.999, refineIters=20)
        if affine is None or inlier_mask is None:
            continue
        keep = inlier_mask.ravel() > 0
        if int(keep.sum()) < 5:
            continue
        source_inliers, target_inliers = source[keep], target[keep]
        predicted = cv2.transform(source_inliers.reshape(1, -1, 2), affine).reshape(-1, 2)
        errors = np.linalg.norm(predicted - target_inliers, axis=1)
        scale = float(math.hypot(float(affine[0, 0]), float(affine[0, 1])))
        angle = float(math.degrees(math.atan2(float(affine[1, 0]), float(affine[0, 0]))))
        span = np.ptp(source_inliers, axis=0)
        hull = float(cv2.contourArea(cv2.convexHull(source_inliers.reshape(-1, 1, 2))))
        median_error = float(np.median(errors))
        reliable = abs(angle) <= 1.0 and float(span.min()) >= 130.0 and hull >= 20000.0 and median_error <= 2.5
        estimates.append({
            "sample_dir": str(session_dir),
            "roi_path": str(session_dir / "input_roi.png"),
            "scale": scale,
            "angle_degrees": angle,
            "good_matches": len(good),
            "inliers": int(keep.sum()),
            "source_span": [float(span[0]), float(span[1])],
            "source_hull_area": hull,
            "median_error": median_error,
            "reliable": reliable,
            "source_inliers": source_inliers.tolist(),
            "target_inliers": target_inliers.tolist(),
        })
    reliable = [item for item in estimates if item["reliable"]]
    if len(reliable) < 2:
        raise RuntimeError(f"only {len(reliable)} reliable second-floor ROI estimates")
    selected_scale = float(np.median([item["scale"] for item in reliable]))
    selected = min(reliable, key=lambda item: (item["median_error"], -item["source_hull_area"]))
    source = np.asarray(selected["source_inliers"], dtype=np.float32)
    target = np.asarray(selected["target_inliers"], dtype=np.float32)
    translation = np.mean(target - selected_scale * source, axis=0)
    recommendation = {
        "layouts": {
            MAP_ID: {
                "status": "reliable",
                "method": "current_session_correct_2nd_floor_masked_sift_ransac_uniform_scale_median",
                "scale": selected_scale,
                "roi_path": selected["roi_path"],
                "sample_dir": selected["sample_dir"],
                "initial_scale_translation_affine": [[selected_scale, 0.0, float(translation[0])], [0.0, selected_scale, float(translation[1])]],
                "reliable_roi_count": len(reliable),
                "scale_values": [float(item["scale"]) for item in reliable],
                "selected_median_error": selected["median_error"],
            }
        }
    }
    (DEBUG_DIR / "recommendations.json").write_text(json.dumps(recommendation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {"version": 1, "map_id": MAP_ID, "selected": recommendation["layouts"][MAP_ID], "estimates": estimates}
    (DEBUG_DIR / "scale_estimation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["selected"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
