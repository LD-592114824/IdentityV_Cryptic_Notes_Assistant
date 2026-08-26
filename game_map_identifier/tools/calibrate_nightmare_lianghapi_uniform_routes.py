"""Create review-only uniform template-to-route transforms for nightmare Lianghapi maps."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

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


ROOT = Path(__file__).resolve().parents[1]
ROUTE_ROOT = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\route\lianghapi")
OUT_PATH = ROOT / "config" / "nightmare_lianghapi_route_map_affines_candidates.json"
REVIEW_DIR = ROOT / "assets" / "debug" / "nightmare_lianghapi_route_affine_uniform_inspector"
FLOORS = ("b1", "1st", "2nd")


def lianghapi_structure_mask(image: np.ndarray) -> np.ndarray:
    """Keep only grey corridors and brown rooms, excluding routes and dark artwork."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    corridor = cv2.inRange(hsv, np.array([85, 5, 60]), np.array([145, 135, 245]))
    room = cv2.inRange(hsv, np.array([3, 25, 45]), np.array([38, 255, 235]))
    mask = cv2.bitwise_or(corridor, room)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def route_path(layout: int) -> Path:
    matches = sorted(
        path
        for path in ROUTE_ROOT.iterdir()
        if path.is_file() and path.stem == str(layout) and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(matches) != 1:
        raise FileNotFoundError(f"unable to resolve Lianghapi route for layout {layout}")
    return matches[0]


def relaxed_distributed_indices(
    source: np.ndarray,
    target: np.ndarray,
    matrix: np.ndarray,
    source_size: tuple[int, int],
    *,
    limit: int = 8,
) -> np.ndarray:
    """Retain a sparse fallback set when a compact floor has few features."""
    source_w, source_h = source_size
    residuals = np.linalg.norm(source * matrix[0, 0] + matrix[:, 2] - target, axis=1)
    selected = [int(np.argmin(residuals))]
    diagonal = max(1.0, float(np.hypot(source_w, source_h)))
    while len(selected) < min(limit, len(source)):
        candidates = [index for index in range(len(source)) if index not in selected]
        candidates = [
            index
            for index in candidates
            if all(float(np.linalg.norm(source[index] - source[other])) >= 18.0 for other in selected)
        ]
        if not candidates:
            break
        # Farthest-point sampling spreads anchors across the actual structure;
        # residual cost breaks ties in favour of the more reliable match.
        next_index = max(
            candidates,
            key=lambda index: (
                min(float(np.linalg.norm(source[index] - source[other])) for other in selected) / diagonal
                - 0.05 * float(residuals[index] / max(1.0, np.max(residuals))),
            ),
        )
        selected.append(int(next_index))
    return np.asarray(selected, dtype=np.int32)


def calibrate_one(
    layout: int,
    floor: str,
    route_features: tuple[list[cv2.KeyPoint], np.ndarray],
    route_image: np.ndarray,
) -> dict[str, Any]:
    map_id = f"nightmare_{layout:02d}_{floor}"
    template_path = clean_template_path(DEFAULT_CLEAN_ROOT, layout, floor)
    template = read_image(template_path)
    source_keypoints, source_descriptors = make_features(template, structure_mask(template, threshold=20))
    source, target = mutual_matches(source_keypoints, source_descriptors, *route_features, ratio=0.76)
    matrix, joined = uniform_ransac(source, target, seed=layout * 10 + FLOORS.index(floor), inlier_threshold=8.0)
    inlier_source, inlier_target = joined[:, :2], joined[:, 2:]
    selected = select_distributed_inliers(
        inlier_source,
        inlier_target,
        matrix,
        (template.shape[1], template.shape[0]),
        limit=12,
    )
    if len(selected) < 6:
        selected = relaxed_distributed_indices(
            inlier_source,
            inlier_target,
            matrix,
            (template.shape[1], template.shape[0]),
        )
    if len(selected) < 6:
        raise RuntimeError("fewer than six distributed structural point pairs")
    selected_source, selected_target = inlier_source[selected], inlier_target[selected]
    matrix = fit_uniform(selected_source, selected_target)
    residuals = np.linalg.norm(selected_source * matrix[0, 0] + matrix[:, 2] - selected_target, axis=1)
    span = np.ptp(selected_source, axis=0)
    if float(span[0] / template.shape[1]) < 0.22 or float(span[1] / template.shape[0]) < 0.18:
        raise RuntimeError(f"distributed pairs do not cover enough structure: {span.tolist()}")
    return {
        "route_image": str(route_path(layout)),
        "template_image": str(template_path),
        "matrix": matrix.tolist(),
        "template_points": selected_source.tolist(),
        "route_points": selected_target.tolist(),
        "source": "lianghapi_structure_mask_uniform_ransac_distributed_points",
        "fit_model": "uniform_scale_and_translation_no_rotation_no_shear",
        "metrics": {
            "point_pair_count": int(len(selected_source)),
            "uniform_ransac_inlier_count": int(len(inlier_source)),
            "rms_px": float(np.sqrt(np.mean(residuals**2))),
            "median_px": float(np.median(residuals)),
            "max_px": float(np.max(residuals)),
            "uniform_scale": float(matrix[0, 0]),
            "source_span_fraction": [float(span[0] / template.shape[1]), float(span[1] / template.shape[0])],
        },
    }


def main() -> int:
    records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for layout in range(1, 14):
        try:
            route = read_image(route_path(layout))
            route_features = make_features(route, lianghapi_structure_mask(route))
        except Exception as exc:
            failures.append({"layout": str(layout), "floor": "all", "error": str(exc)})
            continue
        for floor in FLOORS:
            map_id = f"nightmare_{layout:02d}_{floor}"
            try:
                record = calibrate_one(layout, floor, route_features, route)
                records[map_id] = record
                metrics = record["metrics"]
                print(f"{map_id}: scale={metrics['uniform_scale']:.9f} pairs={metrics['point_pair_count']} rms={metrics['rms_px']:.2f}px")
            except Exception as exc:
                failures.append({"layout": str(layout), "floor": floor, "error": str(exc)})
                print(f"{map_id}: FAILED: {exc}")
    payload = {
        "version": 1,
        "description": "Review-only nightmare clean-template to Lianghapi route transforms, fitted as uniform scale plus translation.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": records,
        "failures": failures,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Candidates: {OUT_PATH}")
    print(f"Succeeded: {len(records)} Failed: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
