"""Create review-only point-pair scale fits for recent 1920x1080 localization ROIs.

The script does not alter either baseline or confirmed scale configuration.
It writes candidate point pairs, scale-only matrices, and alignment images under
assets/debug so a fitted value can be reviewed before it is adopted.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEBUG_ROOT = ROOT / "assets" / "debug" / "scale_calibration_1920_20260805"
LOCATION_ROOT = ROOT / "assets" / "debug" / "semantic_cv_location"


@dataclass(frozen=True)
class CalibrationTarget:
    map_id: str
    roi_folder: str
    template_path: Path


TARGETS = (
    CalibrationTarget(
        "map_01_1st",
        "20260805_211834_395_map_01_1st",
        Path(r"D:/IVH/assets/clean_templates/first_floor/map_01_1st.png"),
    ),
    CalibrationTarget(
        "map_01_2nd",
        "20260805_212042_433_map_01_2nd",
        Path(r"D:/IVH/assets/clean_templates/second_floor/map_01_2nd.png"),
    ),
    CalibrationTarget(
        "map_27_1st",
        "20260805_212448_445_map_27_1st",
        Path(r"D:/IVH/assets/clean_templates/first_floor/map_27_1st(02).jpg"),
    ),
    CalibrationTarget(
        "map_27_2nd",
        "20260805_212702_733_map_27_2nd",
        Path(r"D:/IVH/assets/clean_templates/second_floor/map_27_2nd.jpg"),
    ),
)


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"unable to read image: {path}")
    return image


def _find_structure_pairs(roi: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match map structure while excluding the fixed game HUD regions."""
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    mask[100:800, 100:1000] = 255
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.01, edgeThreshold=8)
    source_keypoints, source_descriptors = sift.detectAndCompute(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), mask)
    target_keypoints, target_descriptors = sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), None)
    if source_descriptors is None or target_descriptors is None:
        raise RuntimeError("not enough map features for point-pair calibration")
    raw_matches = cv2.BFMatcher().knnMatch(source_descriptors, target_descriptors, k=2)
    good_matches = [first for first, second in raw_matches if first.distance < 0.72 * second.distance]
    if len(good_matches) < 3:
        raise RuntimeError("not enough unambiguous point-pair candidates")
    source = np.float32([source_keypoints[item.queryIdx].pt for item in good_matches]).reshape(-1, 1, 2)
    target = np.float32([target_keypoints[item.trainIdx].pt for item in good_matches]).reshape(-1, 1, 2)
    matrix, mask = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=10000,
        confidence=0.999,
    )
    if matrix is None or mask is None or int(mask.sum()) < 3:
        raise RuntimeError("RANSAC could not establish structural point pairs")
    keep = mask.ravel().astype(bool)
    return source.reshape(-1, 2)[keep], target.reshape(-1, 2)[keep]


def _fit_scale_only(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit the runtime-compatible equal-scale, translation-only transform."""
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    centered_source = source - source_center
    centered_target = target - target_center
    denominator = float(np.sum(centered_source * centered_source))
    if denominator <= 1e-6:
        raise RuntimeError("point pairs do not span enough map structure")
    scale = float(np.sum(centered_source * centered_target) / denominator)
    translation = target_center - scale * source_center
    matrix = np.array([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]], dtype=np.float32)
    predicted = source * scale + translation
    return matrix, np.linalg.norm(predicted - target, axis=1)


def _spread_points(source: np.ndarray, target: np.ndarray, limit: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Keep visual annotations sparse while retaining points across the map."""
    selected: list[int] = []
    for index in np.argsort(source[:, 0] + source[:, 1]):
        if all(float(np.linalg.norm(source[index] - source[existing])) >= 24.0 for existing in selected):
            selected.append(int(index))
        if len(selected) >= limit:
            break
    return source[selected], target[selected]


def _resize(image: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    scale = width / image.shape[1]
    return cv2.resize(image, (width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA), scale


def _label(image: np.ndarray, text: str, at: tuple[int, int]) -> None:
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.68, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 20, 20), 1, cv2.LINE_AA)


def _annotate_points(image: np.ndarray, points: np.ndarray, factor: float, color: tuple[int, int, int]) -> np.ndarray:
    output = image.copy()
    for number, point in enumerate(points, start=1):
        x, y = (int(round(point[0] * factor)), int(round(point[1] * factor)))
        cv2.circle(output, (x, y), 5, color, 2, cv2.LINE_AA)
        cv2.putText(output, str(number), (x + 7, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return output


def _alignment_panel(
    map_id: str,
    roi: np.ndarray,
    template: np.ndarray,
    matrix: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    rms: float,
) -> np.ndarray:
    width = 820
    roi_view, roi_factor = _resize(roi, width)
    template_view, template_factor = _resize(template, width)
    display_source, display_target = _spread_points(source, target)
    roi_view = _annotate_points(roi_view, display_source, roi_factor, (80, 235, 100))
    template_view = _annotate_points(template_view, display_target, template_factor, (30, 215, 255))

    warped = cv2.warpAffine(roi, matrix, (template.shape[1], template.shape[0]))
    overlay = cv2.addWeighted(template, 0.50, warped, 0.50, 0.0)
    overlay, _ = _resize(overlay, width)
    header = np.full((52, width * 3, 3), (18, 27, 38), dtype=np.uint8)
    _label(header, f"{map_id}  |  fitted scale {matrix[0, 0]:.9f}  |  point RMS {rms:.3f}px", (16, 33))
    labels = np.full((34, width * 3, 3), (18, 27, 38), dtype=np.uint8)
    _label(labels, "ROI point pairs", (12, 24))
    _label(labels, "clean template point pairs", (width + 12, 24))
    _label(labels, "ROI warped onto template", (width * 2 + 12, 24))
    body_height = max(roi_view.shape[0], template_view.shape[0], overlay.shape[0])
    panels = []
    for panel in (roi_view, template_view, overlay):
        panels.append(cv2.copyMakeBorder(panel, 0, body_height - panel.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(9, 17, 27)))
    return np.vstack((header, labels, np.hstack(panels)))


def _write_json(path: Path, content: object) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    DEBUG_ROOT.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    panels: list[np.ndarray] = []
    for item in TARGETS:
        roi_path = LOCATION_ROOT / item.roi_folder / "input_roi.png"
        roi = _read_image(roi_path)
        template = _read_image(item.template_path)
        source, target = _find_structure_pairs(roi, template)
        matrix, residuals = _fit_scale_only(source, target)
        panel = _alignment_panel(item.map_id, roi, template, matrix, source, target, float(np.sqrt(np.mean(residuals**2))))
        cv2.imwrite(str(DEBUG_ROOT / f"{item.map_id}_alignment_review.png"), panel)
        point_pairs = [
            {"roi": [round(float(a), 3), round(float(b), 3)], "template": [round(float(c), 3), round(float(d), 3)]}
            for (a, b), (c, d) in zip(source, target)
        ]
        summary = {
            "map_id": item.map_id,
            "roi_path": str(roi_path),
            "template_path": str(item.template_path),
            "fit_model": "uniform_scale_and_translation_no_rotation",
            "point_pair_count": len(point_pairs),
            "scale": float(matrix[0, 0]),
            "matrix_roi_to_template": matrix.tolist(),
            "point_rms_px": float(np.sqrt(np.mean(residuals**2))),
            "point_max_error_px": float(np.max(residuals)),
            "point_pairs": point_pairs,
        }
        summaries.append(summary)
        _write_json(DEBUG_ROOT / f"{item.map_id}_point_pairs_fit.json", summary)
        panels.append(panel)

    max_width = max(panel.shape[1] for panel in panels)
    padded = [cv2.copyMakeBorder(panel, 0, 0, 0, max_width - panel.shape[1], cv2.BORDER_CONSTANT, value=(9, 17, 27)) for panel in panels]
    cv2.imwrite(str(DEBUG_ROOT / "all_layouts_alignment_review.png"), np.vstack(padded))
    _write_json(DEBUG_ROOT / "scale_fit_report.json", {"client_resolution": "1920x1080", "fits": summaries})
    for item in summaries:
        print(
            f"{item['map_id']}: scale={item['scale']:.9f}, pairs={item['point_pair_count']}, "
            f"rms={item['point_rms_px']:.3f}px, max={item['point_max_error_px']:.3f}px"
        )
    print(DEBUG_ROOT)


if __name__ == "__main__":
    main()
