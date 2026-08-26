"""Build a separately reviewable Nightmare Zhanshi full-coffin route set.

The source package contains two alternatives for layout 07.  The first route
is the numbered default; the second is retained as a separately named review
asset so no user-provided route is discarded.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import ensure_dir, imread_unicode, imwrite_unicode
from rebuild_nightmare_zhanshi_map01 import annotation_mask, place_template, structural_mask
from remove_zhanshi_route_titles import find_title_box


SOURCE_DIR = Path(r"C:\Users\LD\Desktop\厄运噩梦（超清4k，全棺路线，展十版）全棺版13.4")
SOURCE_MANIFEST = ROOT / "assets" / "debug" / "nightmare_zhanshi_full_coffin_source_manifest.json"
RAW_ASSET_DIR = ROOT / "assets" / "nightmare_route_maps_zhanshi_full_coffin_source"
REBUILD_ROOT = ROOT / "assets" / "debug" / "nightmare_zhanshi_full_coffin_rebuild"
AFFINES_PATH = ROOT / "config" / "nightmare_zhanshi_route_map_affines.json"
FLOORS = ("b1", "1st", "2nd")

# One-based source indices refer to the immutable inspection manifest created
# from the source package. The SIFT/RANSAC structural verification is recorded
# beside that manifest.
LAYOUT_SOURCE_INDEX = {
    1: 7,
    2: 11,
    3: 2,
    4: 3,
    5: 12,
    6: 1,
    7: 4,
    8: 10,
    9: 9,
    10: 14,
    11: 8,
    12: 6,
    13: 13,
}
LAYOUT_07_ALTERNATE_SOURCE_INDEX = 5


def load_json(path: Path) -> dict | list:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, (dict, list)):
        raise RuntimeError(f"invalid JSON: {path}")
    return value


def source_paths() -> dict[int, Path]:
    manifest = load_json(SOURCE_MANIFEST)
    if not isinstance(manifest, list) or len(manifest) != 14:
        raise RuntimeError("source manifest must contain the 14 source route images")
    paths: dict[int, Path] = {}
    for entry in manifest:
        if not isinstance(entry, dict):
            raise RuntimeError("invalid source manifest entry")
        index = entry.get("index")
        relative = entry.get("source")
        if not isinstance(index, int) or not isinstance(relative, str):
            raise RuntimeError("invalid source manifest fields")
        source = SOURCE_DIR / relative
        if not source.is_file():
            raise RuntimeError(f"source route disappeared: {source}")
        paths[index] = source
    return paths


def estimate_source_to_target_affine(
    source_keypoints: list[cv2.KeyPoint],
    source_descriptors: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, dict]:
    sift = cv2.SIFT_create(nfeatures=7000, contrastThreshold=0.025)
    target_keypoints, target_descriptors = sift.detectAndCompute(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), None)
    if target_descriptors is None:
        raise RuntimeError("target floor has no registration descriptors")
    pairs = cv2.BFMatcher().knnMatch(source_descriptors, target_descriptors, k=2)
    good = [
        first
        for first, second in pairs
        if first.distance < 0.75 * second.distance
        and np.linalg.norm(np.subtract(source_keypoints[first.queryIdx].pt, target_keypoints[first.trainIdx].pt)) < 180.0
    ]
    if len(good) < 8:
        raise RuntimeError(f"only {len(good)} local registration matches")
    source_points = np.float32([source_keypoints[item.queryIdx].pt for item in good])
    target_points = np.float32([target_keypoints[item.trainIdx].pt for item in good])
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        source_points,
        target_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=6000,
        confidence=0.999,
        refineIters=20,
    )
    if matrix is None or inlier_mask is None:
        raise RuntimeError("local registration fitting failed")
    keep = inlier_mask.ravel() > 0
    errors = np.linalg.norm(source_points @ matrix[:, :2].T + matrix[:, 2] - target_points, axis=1)
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    quality = {
        "good_matches": len(good),
        "inliers": int(keep.sum()),
        "median_residual_px": float(np.median(errors[keep])),
        "p95_residual_px": float(np.percentile(errors[keep], 95)),
        "scale": scale,
    }
    if quality["inliers"] < 10 or quality["median_residual_px"] > 5.0 or not 0.95 <= scale <= 1.05:
        raise RuntimeError(f"local registration rejected: {quality}")
    return matrix.astype(np.float32), quality


def reproject_semantics(
    route: np.ndarray,
    semantics: np.ndarray,
    floor_masks: dict[str, np.ndarray],
    matrices: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict]:
    height, width = semantics.shape
    source_distances = []
    for floor, target_mask in floor_masks.items():
        inverse = cv2.invertAffineTransform(matrices[floor])
        source_mask = cv2.warpAffine(target_mask, inverse, (width, height), flags=cv2.INTER_NEAREST)
        source_distances.append(cv2.distanceTransform(255 - source_mask, cv2.DIST_L2, 3))
    distances = np.stack(source_distances, axis=0)
    owners = np.argmin(distances, axis=0)
    nearest = np.min(distances, axis=0)
    assigned = (semantics > 0) & (nearest <= 175.0)
    result = np.zeros_like(route)
    result[~assigned & (semantics > 0)] = route[~assigned & (semantics > 0)]
    moved_pixels = 0
    floors = list(floor_masks)
    for index, floor in enumerate(floors):
        source_layer = np.zeros_like(route)
        selected = assigned & (owners == index)
        source_layer[selected] = route[selected]
        source_layer_mask = (selected.astype(np.uint8) * 255)
        warped_layer = cv2.warpAffine(source_layer, matrices[floor], (width, height), flags=cv2.INTER_LINEAR)
        warped_mask = cv2.warpAffine(source_layer_mask, matrices[floor], (width, height), flags=cv2.INTER_NEAREST)
        result[warped_mask > 0] = warped_layer[warped_mask > 0]
        moved_pixels += int(selected.sum())
    return result, {"reprojected_semantic_pixels": moved_pixels, "unassigned_semantic_pixels": int(((semantics > 0) & ~assigned).sum())}


def rebuild_route(layout: int, route_path: Path, maps: dict, output_suffix: str = "") -> dict:
    route = imread_unicode(route_path)
    if route is None:
        raise RuntimeError(f"cannot read source route: {route_path}")
    canvas = np.zeros_like(route)
    semantics = annotation_mask(route)
    # The source package uses a large, non-route title in otherwise blank
    # canvas space. Excluding it here avoids carrying partial title glyphs
    # into the clean-template reconstruction.
    x0, y0, x1, y1 = find_title_box(route)
    semantics[y0:y1, x0:x1] = 0
    sift = cv2.SIFT_create(nfeatures=7000, contrastThreshold=0.025)
    source_keypoints, source_descriptors = sift.detectAndCompute(cv2.cvtColor(route, cv2.COLOR_BGR2GRAY), None)
    if source_descriptors is None:
        raise RuntimeError(f"no registration descriptors in source route: {route_path}")
    placements: dict[str, dict] = {}
    floor_masks: dict[str, np.ndarray] = {}
    semantic_matrices: dict[str, np.ndarray] = {}
    semantic_alignment: dict[str, dict] = {}
    for floor in FLOORS:
        map_id = f"nightmare_{layout:02d}_{floor}"
        record = maps.get(map_id)
        if not isinstance(record, dict):
            raise RuntimeError(f"missing affine record: {map_id}")
        template_path = Path(str(record.get("template_image", "")))
        template = imread_unicode(template_path)
        matrix = np.asarray(record.get("matrix"), dtype=np.float32)
        if template is None or matrix.shape != (2, 3):
            raise RuntimeError(f"invalid template or placement matrix for {map_id}")
        piecewise = record.get("piecewise")
        place_template(canvas, template, matrix, piecewise)
        floor_canvas = np.zeros_like(route)
        place_template(floor_canvas, template, matrix, piecewise)
        floor_masks[floor] = structural_mask(floor_canvas)
        semantic_matrix, quality = estimate_source_to_target_affine(source_keypoints, source_descriptors, floor_canvas)
        semantic_matrices[floor] = semantic_matrix
        semantic_alignment[map_id] = {"source_to_clean_canvas_matrix": semantic_matrix.astype(float).tolist(), **quality}
        placements[map_id] = {
            "template_image": str(template_path),
            "canvas_matrix": matrix.astype(float).tolist(),
            "placement_kind": "vertical_piecewise_clean_template_canvas_placement" if isinstance(piecewise, dict) else "fixed_clean_template_canvas_placement",
        }
    reprojected_semantics, semantic_counts = reproject_semantics(route, semantics, floor_masks, semantic_matrices)
    canvas[np.any(reprojected_semantics > 0, axis=2)] = reprojected_semantics[np.any(reprojected_semantics > 0, axis=2)]
    output_dir = REBUILD_ROOT / f"map_{layout:02d}{output_suffix}"
    ensure_dir(output_dir)
    output = output_dir / f"{layout}{output_suffix}_rebuilt_clean_geometry.png"
    mask = output_dir / "semantic_annotation_mask.png"
    imwrite_unicode(output, canvas)
    imwrite_unicode(mask, semantics)
    return {
        "layout": layout,
        "source_route": str(route_path),
        "output_route": str(output),
        "semantic_mask": str(mask),
        "placements": placements,
        "semantic_alignment": semantic_alignment,
        "semantic_counts": semantic_counts,
    }


def main() -> int:
    sources = source_paths()
    affine_payload = load_json(AFFINES_PATH)
    if not isinstance(affine_payload, dict) or not isinstance(affine_payload.get("maps"), dict):
        raise RuntimeError("runtime Zhanshi affine configuration is invalid")
    maps = affine_payload["maps"]
    RAW_ASSET_DIR.mkdir(parents=True, exist_ok=True)
    REBUILD_ROOT.mkdir(parents=True, exist_ok=True)
    numbered_sources: dict[int, Path] = {}
    for layout, source_index in LAYOUT_SOURCE_INDEX.items():
        source = sources[source_index]
        target = RAW_ASSET_DIR / f"{layout}.jpg"
        shutil.copy2(source, target)
        numbered_sources[layout] = target
    alternate_source = sources[LAYOUT_07_ALTERNATE_SOURCE_INDEX]
    alternate_target = RAW_ASSET_DIR / "7_二号路线.jpg"
    shutil.copy2(alternate_source, alternate_target)

    results = [rebuild_route(layout, numbered_sources[layout], maps) for layout in range(1, 14)]
    alternate = rebuild_route(7, alternate_target, maps, "_二号路线")
    manifest = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "clean-template structural replacement plus Zhanshi full-coffin semantic annotation reconstruction",
        "source_package": str(SOURCE_DIR),
        "raw_numbered_assets": str(RAW_ASSET_DIR),
        "layout_source_indices": LAYOUT_SOURCE_INDEX,
        "layout_07_alternate_source_index": LAYOUT_07_ALTERNATE_SOURCE_INDEX,
        "routes": results,
        "layout_07_alternate": alternate,
        "runtime_affines_unchanged": str(AFFINES_PATH),
    }
    manifest_path = REBUILD_ROOT / "rebuild_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"numbered_assets": 13, "alternate_assets": 1, "routes": len(results), "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
