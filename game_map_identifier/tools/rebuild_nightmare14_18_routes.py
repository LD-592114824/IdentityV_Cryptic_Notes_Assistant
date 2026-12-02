"""Rebuild Nightmare layouts 14-18 routes on clean-template geometry.

The earlier Nightmare 1-13 workflow replaced old route-sheet map artwork with
current clean templates, then restored route annotations.  Layouts 14-18 arrived
as source route sheets without reviewed per-floor affines, so this script first
fits template-to-route transforms with SIFT/RANSAC and then applies the same
clean-template reconstruction idea.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rebuild_nightmare_lianghapi_map01 import semantic_annotation_mask as lianghapi_annotation_mask
from rebuild_nightmare_zhanshi_map01 import annotation_mask as zhanshi_annotation_mask
from rebuild_nightmare_zhanshi_map01 import place_template
from remove_zhanshi_route_titles import find_title_box
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


LAYOUTS = range(14, 19)
FLOORS = ("b1", "1st", "2nd")
TEMPLATE_ROOT = Path(r"D:\IVH\python-opencv-16-1-16-16\game_map_localizer\templates_nightmare_clean")
DEBUG_ROOT = ROOT / "assets" / "debug" / "nightmare_14_18_clean_route_rebuild"
BACKUP_ROOT = ROOT / "assets" / "debug" / f"nightmare_14_18_route_rebuild_backup_{datetime.now():%Y%m%d_%H%M%S}"


@dataclass(frozen=True)
class RouteSet:
    name: str
    annotation_kind: str
    source_dir: Path
    route_dir: Path
    config_path: Path
    config_version: int
    source_label: str


ROUTE_SETS = (
    RouteSet(
        name="zhanshi_fast",
        annotation_kind="zhanshi",
        source_dir=Path(r"C:\Users\LD\Desktop\09.10噩梦更新\路线图\展十\速刷版"),
        route_dir=ROOT / "assets" / "nightmare_route_maps_zhanshi_rebuilt",
        config_path=ROOT / "config" / "nightmare_zhanshi_route_map_affines.json",
        config_version=3,
        source_label="auto_clean_template_rebuilt_2026_09_10_zhanshi_fast",
    ),
    RouteSet(
        name="zhanshi_full_coffin",
        annotation_kind="zhanshi",
        source_dir=Path(r"C:\Users\LD\Desktop\09.10噩梦更新\路线图\展十\全棺版"),
        route_dir=ROOT / "assets" / "nightmare_route_maps_zhanshi_full_coffin_rebuilt",
        config_path=ROOT / "config" / "nightmare_zhanshi_full_coffin_route_map_affines.json",
        config_version=1,
        source_label="auto_clean_template_rebuilt_2026_09_10_zhanshi_full_coffin",
    ),
    RouteSet(
        name="lianghapi",
        annotation_kind="lianghapi",
        source_dir=Path(r"C:\Users\LD\Desktop\09.10噩梦更新\路线图\凉哈皮"),
        route_dir=ROOT / "assets" / "nightmare_route_maps_lianghapi_rebuilt",
        config_path=ROOT / "config" / "nightmare_lianghapi_route_map_affines.json",
        config_version=2,
        source_label="auto_clean_template_rebuilt_2026_09_10_lianghapi",
    ),
)


def image_path_by_stem(directory: Path, stem: str) -> Path | None:
    for suffix in (".jpg", ".png", ".jpeg"):
        candidate = directory / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def template_path(layout: int, floor: str) -> Path:
    path = TEMPLATE_ROOT / f"nightmare_{layout}_{floor}.png"
    if not path.is_file():
        raise RuntimeError(f"missing clean template: {path}")
    return path


def edge_image(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foreground = (gray > 18).astype(np.uint8) * 255
    edges = cv2.Canny(gray, 40, 120)
    return cv2.bitwise_and(edges, foreground)


def estimate_edge_template_affine(template: np.ndarray, route: np.ndarray) -> tuple[np.ndarray, dict]:
    route_edges = cv2.dilate(edge_image(route), np.ones((3, 3), np.uint8), iterations=1)
    template_edges = edge_image(template)
    best: dict | None = None
    for scale in np.linspace(0.35, 0.95, 61):
        width = max(10, int(round(template.shape[1] * float(scale))))
        height = max(10, int(round(template.shape[0] * float(scale))))
        if width >= route.shape[1] or height >= route.shape[0]:
            continue
        resized = cv2.resize(template_edges, (width, height), interpolation=cv2.INTER_AREA)
        if int((resized > 0).sum()) < 100:
            continue
        response = cv2.matchTemplate(route_edges, resized, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(response)
        if best is None or float(score) > float(best["score"]):
            best = {"scale": float(scale), "score": float(score), "location": location, "size": (width, height)}
    if best is None or float(best["score"]) < 0.14:
        raise RuntimeError(f"edge template fallback failed: {best}")
    x, y = best["location"]
    scale = float(best["scale"])
    matrix = np.asarray([[scale, 0.0, float(x)], [0.0, scale, float(y)]], dtype=np.float32)
    return matrix, {
        "fit_method": "edge_template_match_fallback",
        "edge_match_score": float(best["score"]),
        "scale": scale,
        "median_residual_px": 0.0,
        "p95_residual_px": 0.0,
        "good_matches": 0,
        "inliers": 0,
    }


def lock_existing_matrix_rotation(matrix_value: object, template_shape: tuple[int, ...]) -> tuple[np.ndarray, dict]:
    """Remove rotation from a previously located floor without moving its centre."""
    matrix = np.asarray(matrix_value, dtype=np.float32)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise RuntimeError("existing placement matrix is invalid")
    scale = float(math.hypot(float(matrix[0, 0]), float(matrix[1, 0])))
    if not 0.2 <= scale <= 3.0:
        raise RuntimeError(f"existing placement scale is implausible: {scale}")
    height, width = template_shape[:2]
    center = np.asarray([width / 2.0, height / 2.0], dtype=np.float32)
    placed_center = matrix[:, :2] @ center + matrix[:, 2]
    translation = placed_center - center * scale
    locked = np.asarray([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]], dtype=np.float32)
    old_rotation = float(math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))))
    return locked, {
        "fit_method": "existing_placement_rotation_locked_about_template_center",
        "scale": scale,
        "rotation_deg": 0.0,
        "removed_rotation_deg": old_rotation,
        "median_residual_px": 0.0,
        "p95_residual_px": 0.0,
        "good_matches": 0,
        "inliers": 0,
    }


def fit_axis_aligned_similarity(source_points: np.ndarray, target_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit uniform scale and translation while explicitly forbidding rotation."""
    if len(source_points) < 3:
        raise RuntimeError("too few correspondences for axis-aligned fit")
    generator = np.random.default_rng(20260914)
    best_keep: np.ndarray | None = None
    best_score: tuple[int, float] | None = None
    iterations = min(12000, max(2000, len(source_points) * 100))
    for _ in range(iterations):
        first, second = generator.choice(len(source_points), size=2, replace=False)
        source_delta = source_points[second] - source_points[first]
        target_delta = target_points[second] - target_points[first]
        denominator = float(np.dot(source_delta, source_delta))
        if denominator < 900.0:
            continue
        scale = float(np.dot(source_delta, target_delta) / denominator)
        if not 0.2 <= scale <= 3.0:
            continue
        translation = np.median(target_points - source_points * scale, axis=0)
        residuals = np.linalg.norm(source_points * scale + translation - target_points, axis=1)
        keep = residuals <= 8.0
        if int(keep.sum()) < 3:
            continue
        score = (int(keep.sum()), -float(np.median(residuals[keep])))
        if best_score is None or score > best_score:
            best_score = score
            best_keep = keep
    if best_keep is None or int(best_keep.sum()) < 8:
        raise RuntimeError("axis-aligned RANSAC did not find enough inliers")

    keep = best_keep
    for _ in range(4):
        source_kept = source_points[keep]
        target_kept = target_points[keep]
        source_center = source_kept.mean(axis=0)
        target_center = target_kept.mean(axis=0)
        centered_source = source_kept - source_center
        centered_target = target_kept - target_center
        denominator = float(np.sum(centered_source * centered_source))
        scale = float(np.sum(centered_source * centered_target) / max(denominator, 1e-6))
        translation = target_center - source_center * scale
        residuals = np.linalg.norm(source_points * scale + translation - target_points, axis=1)
        refined_keep = residuals <= 8.0
        if np.array_equal(refined_keep, keep):
            break
        keep = refined_keep
    if int(keep.sum()) < 8 or not 0.2 <= scale <= 3.0:
        raise RuntimeError("refined axis-aligned fit is implausible")
    matrix = np.asarray([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]], dtype=np.float32)
    return matrix, keep


def estimate_template_to_route_affine(template: np.ndarray, route: np.ndarray, route_set: RouteSet) -> tuple[np.ndarray, dict]:
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.02, edgeThreshold=12)
    template_keypoints, template_descriptors = sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), None)
    route_keypoints, route_descriptors = sift.detectAndCompute(cv2.cvtColor(route, cv2.COLOR_BGR2GRAY), None)
    if template_descriptors is None or route_descriptors is None:
        raise RuntimeError("missing SIFT descriptors")
    pairs = cv2.BFMatcher().knnMatch(template_descriptors, route_descriptors, k=2)
    good = [first for first, second in pairs if first.distance < 0.72 * second.distance]
    if len(good) < 8:
        raise RuntimeError(f"only {len(good)} descriptor matches")
    source_points = np.float32([template_keypoints[item.queryIdx].pt for item in good])
    target_points = np.float32([route_keypoints[item.trainIdx].pt for item in good])
    matrix, keep = fit_axis_aligned_similarity(source_points, target_points)
    errors = np.linalg.norm(source_points @ matrix[:, :2].T + matrix[:, 2] - target_points, axis=1)
    scale = float(math.hypot(float(matrix[0, 0]), float(matrix[1, 0])))
    quality = {
        "fit_method": "sift_ransac_axis_aligned_uniform_scale_translation",
        "good_matches": len(good),
        "inliers": int(keep.sum()),
        "median_residual_px": float(np.median(errors[keep])),
        "p95_residual_px": float(np.percentile(errors[keep], 95)),
        "scale": scale,
        "rotation_deg": 0.0,
    }
    if not 0.2 <= scale <= 3.0:
        raise RuntimeError(f"registration scale is implausible: {quality}")
    if quality["median_residual_px"] > 8.0 or quality["p95_residual_px"] > 18.0:
        raise RuntimeError(f"registration residual too high: {quality}")
    return matrix.astype(np.float32), quality


def annotation_mask(route: np.ndarray, route_set: RouteSet) -> np.ndarray:
    mask = lianghapi_annotation_mask(route) if route_set.annotation_kind == "lianghapi" else zhanshi_annotation_mask(route)
    # Recover anti-aliased borders and arrow tips around the strongly coloured
    # semantic seeds. This closes the small gaps left by strict HSV thresholds.
    hsv = cv2.cvtColor(route, cv2.COLOR_BGR2HSV)
    _hue, saturation, value = cv2.split(hsv)
    neighbourhood = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1) > 0
    visible_ink = (value >= 45) & ((saturation >= 28) | (value >= 145))
    mask = ((mask > 0) | (neighbourhood & visible_ink)).astype(np.uint8) * 255
    if route_set.annotation_kind == "zhanshi":
        try:
            x0, y0, x1, y1 = find_title_box(route)
            mask[y0:y1, x0:x1] = 0
        except RuntimeError:
            pass
    return mask


def rebuild_one(route_set: RouteSet, layout: int) -> dict:
    route_path = image_path_by_stem(route_set.source_dir, f"nightmare_{layout}")
    if route_path is None:
        raise RuntimeError(f"missing source route {route_set.name} layout {layout}")
    route = imread_unicode(route_path)
    if route is None:
        raise RuntimeError(f"cannot read route: {route_path}")

    canvas = np.zeros_like(route)
    mask = annotation_mask(route, route_set)
    existing_maps = read_json(route_set.config_path).get("maps", {})
    records: dict[str, dict] = {}
    placements: dict[str, dict] = {}
    for floor in FLOORS:
        map_id = f"nightmare_{layout:02d}_{floor}"
        clean_path = template_path(layout, floor)
        template = imread_unicode(clean_path)
        if template is None:
            raise RuntimeError(f"cannot read template: {clean_path}")
        try:
            matrix, quality = estimate_template_to_route_affine(template, route, route_set)
        except RuntimeError as error:
            existing = existing_maps.get(map_id) if isinstance(existing_maps, dict) else None
            if not isinstance(existing, dict):
                raise RuntimeError(f"registration failed and no existing placement is available for {map_id}") from error
            matrix, quality = lock_existing_matrix_rotation(existing.get("matrix"), template.shape)
            quality["sift_rejection"] = str(error)
        place_template(canvas, template, matrix, None)
        records[map_id] = {
            "route_image": f"assets/{route_set.route_dir.name}/{layout}.jpg",
            "template_image": str(clean_path),
            "matrix": matrix.astype(float).tolist(),
            "fit_model": "rotation_locked_uniform_scale_translation_clean_template_to_rebuilt_route_canvas",
            "source": route_set.source_label,
            "selection": {
                "selected_model": "rotation_locked_clean_template_rebuild",
                "reason": "Layouts 14-18 were reconstructed from new source route sheets by replacing route-sheet structure with clean templates and restoring route annotations.",
                **quality,
            },
        }
        placements[map_id] = {
            "template_image": str(clean_path),
            "canvas_matrix": matrix.astype(float).tolist(),
            "registration_quality": quality,
            "placement_kind": "rotation_locked_clean_template_canvas_placement",
        }
    canvas[mask > 0] = route[mask > 0]

    debug_dir = ensure_dir(DEBUG_ROOT / route_set.name / f"map_{layout:02d}")
    debug_output = debug_dir / f"{layout}_rebuilt_clean_geometry.png"
    debug_mask = debug_dir / "semantic_annotation_mask.png"
    imwrite_unicode(debug_output, canvas)
    imwrite_unicode(debug_mask, mask)

    target = route_set.route_dir / f"{layout}.jpg"
    ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if not ok:
        raise RuntimeError(f"JPEG encode failed: {target}")
    target.write_bytes(encoded.tobytes())
    return {
        "layout": f"nightmare_{layout:02d}",
        "source_route": str(route_path),
        "runtime_route": str(target),
        "debug_route": str(debug_output),
        "semantic_mask": str(debug_mask),
        "placements": placements,
        "records": records,
    }


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return value


def backup_inputs() -> None:
    ensure_dir(BACKUP_ROOT)
    for route_set in ROUTE_SETS:
        ensure_dir(BACKUP_ROOT / route_set.route_dir.name)
        for layout in LAYOUTS:
            source = image_path_by_stem(route_set.route_dir, str(layout))
            if source is not None:
                shutil.copy2(source, BACKUP_ROOT / route_set.route_dir.name / source.name)
        shutil.copy2(route_set.config_path, BACKUP_ROOT / route_set.config_path.name)


def update_runtime_config(route_set: RouteSet, rebuilds: list[dict]) -> None:
    payload = read_json(route_set.config_path)
    maps = payload.setdefault("maps", {})
    if not isinstance(maps, dict):
        raise RuntimeError(f"invalid maps section: {route_set.config_path}")
    for rebuild in rebuilds:
        for map_id, record in rebuild["records"].items():
            maps[map_id] = record
    payload["version"] = route_set.config_version
    payload["description"] = str(payload.get("description") or f"Runtime Nightmare {route_set.name} routes rebuilt on current clean-template geometry.")
    payload["updated_at"] = datetime.now().isoformat(timespec="seconds")
    payload["asset_directory"] = f"assets/{route_set.route_dir.name}"
    route_set.config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ensure_dir(DEBUG_ROOT)
    backup_inputs()
    manifest_routes: dict[str, list[dict]] = {}
    for route_set in ROUTE_SETS:
        rebuilds = [rebuild_one(route_set, layout) for layout in LAYOUTS]
        update_runtime_config(route_set, rebuilds)
        manifest_routes[route_set.name] = rebuilds
    manifest = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "rotation-locked clean-template structural reconstruction plus expanded route annotation restoration for Nightmare 14-18",
        "backup_root": str(BACKUP_ROOT),
        "routes": manifest_routes,
    }
    manifest_path = DEBUG_ROOT / "rebuild_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"layouts": list(LAYOUTS), "route_sets": [item.name for item in ROUTE_SETS], "manifest": str(manifest_path), "backup": str(BACKUP_ROOT)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
