"""Rebuild manually numbered Difficulty Zhanshi fast routes on clean templates.

Regular room geometry comes only from the current clean templates.  The source
route's untemplated treasure rooms are retained as a separate structure layer,
anchored by their large yellow treasure markers.
"""

from __future__ import annotations

import copy
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rebuild_nightmare_zhanshi_map01 import annotation_mask, piecewise_matrix_at_y
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


FULL_COFFIN_AFFINES = ROOT / "config" / "zhanshi_route_map_affines.json"
FULL_COFFIN_ROUTES = ROOT / "assets" / "route_maps_zhanshi"
FAST_ROUTES = ROOT / "assets" / "difficulty_zhanshi_fast_routes_numbered"
OUTPUT_ROOT = ROOT / "assets" / "debug" / "difficulty_zhanshi_fast_clean_rebuild"


def route_path(directory: Path, layout: int) -> Path | None:
    for extension in (".jpg", ".png", ".jpeg"):
        candidate = directory / f"map_{layout:02d}{extension}"
        if candidate.is_file():
            return candidate
    return None


def difficulty_structure_mask(image: np.ndarray) -> np.ndarray:
    """Exclude the dark template canvas while retaining walls and rooms."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return (gray > 55).astype(np.uint8) * 255


def remove_large_white_title_fragments(image: np.ndarray, semantics: np.ndarray) -> np.ndarray:
    """Remove source-map title glyph fragments while preserving colored routes."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    chroma = image.max(axis=2) - image.min(axis=2)
    white = ((gray > 180) & (chroma < 35)).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    remove = np.zeros_like(white)
    height = image.shape[0]
    for index in range(1, count):
        x, y, width, component_height, area = (int(item) for item in stats[index])
        if y >= int(height * 0.88):
            continue
        # Large white glyphs (including split anti-aliased fragments) are the
        # title; compact white room icons remain available to the overlay.
        if area >= 700 and (width >= 45 or component_height >= 45):
            remove[labels == index] = 255
    result = semantics.copy()
    result[remove > 0] = 0
    return result


def clean_template_texture(template: np.ndarray, layout: int) -> np.ndarray:
    """Suppress amplified blue texture in the manually supplied map-10 templates."""
    if layout != 10:
        return template
    result = template.copy()
    hue, saturation, value = cv2.split(cv2.cvtColor(result, cv2.COLOR_BGR2HSV))
    wall_mask = (hue >= 95) & (hue <= 120) & (saturation >= 70) & (value >= 60)
    if np.any(wall_mask):
        result[wall_mask] = np.median(result[wall_mask], axis=0).astype(np.uint8)
    return result


def place_difficulty_template(canvas: np.ndarray, template: np.ndarray, matrix: np.ndarray, piecewise: Any) -> None:
    mask = difficulty_structure_mask(template)
    height, width = template.shape[:2]
    if not isinstance(piecewise, dict):
        warped = cv2.warpAffine(template, matrix, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)
        warped_mask = cv2.warpAffine(mask, matrix, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_NEAREST)
        canvas[warped_mask > 0] = warped[warped_mask > 0]
        return
    for y0 in range(0, height, 6):
        y1 = min(height, y0 + 6)
        local = piecewise_matrix_at_y(piecewise, (y0 + y1) / 2.0).copy()
        local[:, 2] += local[:, 1] * y0
        warped = cv2.warpAffine(template[y0:y1], local, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)
        warped_mask = cv2.warpAffine(mask[y0:y1], local, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_NEAREST)
        canvas[warped_mask > 0] = warped[warped_mask > 0]


def compose_affines(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    outer3 = np.vstack((outer, [0.0, 0.0, 1.0]))
    inner3 = np.vstack((inner, [0.0, 0.0, 1.0]))
    return (outer3 @ inner3)[:2].astype(np.float32)


def transform_piecewise(piecewise: Any, canvas_transform: np.ndarray) -> Any:
    if not isinstance(piecewise, dict):
        return piecewise
    result = copy.deepcopy(piecewise)
    for key in ("upper_matrix", "lower_matrix", "first_matrix", "second_matrix"):
        matrix = result.get(key)
        if matrix is not None:
            array = np.asarray(matrix, dtype=np.float32)
            if array.shape == (2, 3):
                result[key] = compose_affines(canvas_transform, array).astype(float).tolist()
    return result


def estimate_template_to_fast(template: np.ndarray, fast: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.025)
    template_keypoints, template_descriptors = sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), None)
    fast_keypoints, fast_descriptors = sift.detectAndCompute(cv2.cvtColor(fast, cv2.COLOR_BGR2GRAY), None)
    if template_descriptors is None or fast_descriptors is None:
        raise RuntimeError("route image has no SIFT descriptors")
    pairs = cv2.BFMatcher().knnMatch(template_descriptors, fast_descriptors, k=2)
    good = [first for first, second in pairs if first.distance < 0.70 * second.distance]
    if len(good) < 8:
        raise RuntimeError(f"only {len(good)} ratio-test route matches")
    source = np.float32([template_keypoints[item.queryIdx].pt for item in good])
    target = np.float32([fast_keypoints[item.trainIdx].pt for item in good])
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=10000,
        confidence=0.999,
        refineIters=20,
    )
    if matrix is None or inlier_mask is None:
        raise RuntimeError("clean-template to fast-route registration failed")
    keep = inlier_mask.ravel() > 0
    if int(keep.sum()) < 10:
        raise RuntimeError(f"only {int(keep.sum())} template-registration inliers")
    errors = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    return matrix.astype(np.float32), {
        "template_to_fast_canvas_matrix": matrix.astype(float).tolist(),
        "good_matches": len(good),
        "inliers": int(keep.sum()),
        "median_residual_px": float(np.median(errors[keep])),
        "p95_residual_px": float(np.percentile(errors[keep], 95)),
        "scale": scale,
    }


def estimate_full_to_fast(full_coffin: np.ndarray, fast: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    matrix, quality = estimate_template_to_fast(full_coffin, fast)
    return matrix, {**quality, "registration_kind": "full_coffin_canvas_fallback"}


def treasure_marker_mask(source: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    yellow = ((hue >= 17) & (hue <= 43) & (saturation >= 165) & (value >= 195)).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(yellow, 8)
    markers = np.zeros_like(yellow)
    for index in range(1, count):
        x, y, width, height, area = (int(item) for item in stats[index])
        # Stars and ordinary room numbers are compact; treasure markers include
        # an octagonal label or attached long neck and occupy a larger extent.
        if area >= 6000 and max(width, height) >= 170:
            markers[labels == index] = 255
    return markers


def treasure_structure_mask(source: np.ndarray, clean_canvas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_mask = difficulty_structure_mask(source)
    clean_mask = difficulty_structure_mask(clean_canvas)
    distance_to_clean = cv2.distanceTransform(cv2.bitwise_not(clean_mask), cv2.DIST_L2, 3)
    outside_clean = (distance_to_clean > 14.0).astype(np.uint8) * 255
    markers = treasure_marker_mask(source)
    near_marker = cv2.dilate(markers, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (241, 241)))
    treasure = cv2.bitwise_and(source_mask, outside_clean)
    treasure = cv2.bitwise_and(treasure, near_marker)
    treasure = cv2.morphologyEx(treasure, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return treasure, markers


def rebuild_layout(layout: int, maps: dict[str, Any]) -> dict[str, Any]:
    fast_path = route_path(FAST_ROUTES, layout)
    if fast_path is None:
        raise RuntimeError(f"missing fast asset for map_{layout:02d}")
    fast = imread_unicode(fast_path)
    if fast is None:
        raise RuntimeError(f"cannot read fast asset for map_{layout:02d}")
    clean_canvas = np.zeros_like(fast)
    full_path = route_path(FULL_COFFIN_ROUTES, layout)
    full = imread_unicode(full_path) if full_path is not None else None
    fallback_transform: np.ndarray | None = None
    fallback_registration: dict[str, Any] | None = None
    placements: dict[str, Any] = {}
    for floor in ("1st", "2nd"):
        map_id = f"map_{layout:02d}_{floor}"
        record = maps.get(map_id)
        if not isinstance(record, dict):
            raise RuntimeError(f"missing full-coffin matrix: {map_id}")
        template = imread_unicode(Path(str(record.get("template_image", ""))))
        if template is None:
            raise RuntimeError(f"invalid template: {map_id}")
        template = clean_template_texture(template, layout)
        try:
            fast_matrix, registration = estimate_template_to_fast(template, fast)
            fast_piecewise = None
            registration["registration_kind"] = "direct_clean_template_to_fast"
        except RuntimeError as direct_error:
            if full is None:
                raise RuntimeError(f"{map_id}: direct registration failed and no full-coffin fallback is available: {direct_error}") from direct_error
            if fallback_transform is None:
                fallback_transform, fallback_registration = estimate_full_to_fast(full, fast)
            full_matrix = np.asarray(record.get("matrix"), dtype=np.float32)
            if full_matrix.shape != (2, 3):
                raise RuntimeError(f"{map_id}: invalid full-coffin fallback matrix")
            fast_matrix = compose_affines(fallback_transform, full_matrix)
            fast_piecewise = transform_piecewise(record.get("piecewise"), fallback_transform)
            registration = {
                **dict(fallback_registration or {}),
                "registration_kind": "full_coffin_canvas_fallback",
                "direct_registration_error": str(direct_error),
            }
        place_difficulty_template(clean_canvas, template, fast_matrix, fast_piecewise)
        placements[map_id] = {
            "template_image": str(record.get("template_image")),
            "fast_canvas_matrix": fast_matrix.astype(float).tolist(),
            "direct_registration": registration,
            "piecewise": fast_piecewise if isinstance(fast_piecewise, dict) else None,
        }
    semantics = annotation_mask(fast)
    semantics = remove_large_white_title_fragments(fast, semantics)
    treasure_mask, treasure_markers = treasure_structure_mask(fast, clean_canvas)
    rebuilt = clean_canvas.copy()
    rebuilt[treasure_mask > 0] = fast[treasure_mask > 0]
    rebuilt[semantics > 0] = fast[semantics > 0]
    output_dir = OUTPUT_ROOT / f"map_{layout:02d}"
    ensure_dir(output_dir)
    output = output_dir / f"map_{layout:02d}_rebuilt_clean_geometry.png"
    imwrite_unicode(output, rebuilt)
    imwrite_unicode(output_dir / "semantic_annotation_mask.png", semantics)
    imwrite_unicode(output_dir / "treasure_structure_mask.png", treasure_mask)
    imwrite_unicode(output_dir / "treasure_marker_mask.png", treasure_markers)
    return {
        "layout": f"map_{layout:02d}",
        "source_fast_route": str(fast_path),
        "output_route": str(output),
        "placements": placements,
        "treasure_structure_pixels": int((treasure_mask > 0).sum()),
        "treasure_marker_pixels": int((treasure_markers > 0).sum()),
    }


def main() -> int:
    payload = json.loads(FULL_COFFIN_AFFINES.read_text(encoding="utf-8-sig"))
    maps = payload.get("maps") if isinstance(payload, dict) else None
    if not isinstance(maps, dict):
        raise RuntimeError("full-coffin affine configuration has no maps object")
    results = []
    for layout in range(1, 29):
        result = rebuild_layout(layout, maps)
        results.append(result)
        print(json.dumps({"layout": result["layout"], "treasure_pixels": result["treasure_structure_pixels"]}, ensure_ascii=False))
    manifest = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "direct per-floor current-clean-template to fast-route registration, plus source-only treasure-room structures attached near large yellow treasure markers.",
        "routes": results,
        "ignored_assets": ["map_29"],
        "runtime_unchanged": True,
    }
    ensure_dir(OUTPUT_ROOT)
    (OUTPUT_ROOT / "rebuild_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"routes": len(results), "manifest": str(OUTPUT_ROOT / "rebuild_manifest.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
