"""Point-pair affine redraw for Lianghapi Nightmare 19-21.

This script deliberately keeps the result separate from the existing redraw
pipeline.  For each floor it:

1. Uses the previous coarse floor placement only to isolate the floor.
2. Finds SIFT point pairs between the isolated source route floor and the clean
   template, constrained to structural masks.
3. Selects spatially distributed inlier pairs.
4. Fits a full affine transform from source route-sheet coordinates to clean
   template coordinates.
5. Uses that transform to redraw route semantics onto the clean template.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rebuild_nightmare_lianghapi_map01 import semantic_annotation_mask
from rebuild_nightmare_zhanshi_map01 import structural_mask
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


UPDATE_ROOT = Path(r"C:\Users\LD\Desktop\09.19噩梦更新")
SOURCE_DIR = UPDATE_ROOT / "凉哈皮"
TEMPLATE_ROOT = UPDATE_ROOT / "干净模板底图"
OUTPUT_ROOT = UPDATE_ROOT / "重建路线图_凉哈皮点对仿射初版"
DEBUG_ROOT = ROOT / "assets" / "debug" / "nightmare_19_21_lianghapi_point_pair_affine_redraw"
COARSE_RECORDS = (
    ROOT
    / "assets"
    / "debug"
    / "nightmare_19_21_lianghapi_structure_registration_review"
    / "lianghapi_19_21_structure_registration_records.json"
)

LAYOUTS = (19, 20, 21)
FLOORS = ("2nd", "1st", "b1")


@dataclass(frozen=True)
class PairSet:
    route_points: np.ndarray
    template_points: np.ndarray
    selected_indices: np.ndarray
    all_inlier_count: int
    candidate_count: int


def image_path_by_stem(directory: Path, stem: str) -> Path | None:
    for suffix in (".png", ".jpg", ".jpeg"):
        candidate = directory / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def template_path(layout: int, floor: str) -> Path:
    path = TEMPLATE_ROOT / f"nightmare_{layout}_{floor}.png"
    if not path.is_file():
        raise RuntimeError(f"missing clean template: {path}")
    return path


def load_coarse_matrices() -> dict[tuple[int, str], np.ndarray]:
    records = json.loads(COARSE_RECORDS.read_text(encoding="utf-8-sig"))
    matrices: dict[tuple[int, str], np.ndarray] = {}
    for record in records:
        layout = int(record["layout"])
        floors = record.get("floors") or {}
        for floor, matrix_value in floors.items():
            matrix = np.asarray(matrix_value, dtype=np.float32)
            if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
                raise RuntimeError(f"invalid coarse matrix: nightmare_{layout}_{floor}")
            matrices[(layout, str(floor))] = matrix
    return matrices


def suppress_annotations(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    annotation = semantic_annotation_mask(image)
    dilated = cv2.dilate(annotation, np.ones((5, 5), np.uint8), iterations=1)
    cleaned = image.copy()
    if np.any(dilated > 0):
        background = np.zeros_like(cleaned)
        background[:] = np.median(cleaned[dilated == 0], axis=0).astype(np.uint8) if np.any(dilated == 0) else (0, 0, 0)
        cleaned[dilated > 0] = background[dilated > 0]
    return cleaned, dilated


def feature_mask(image: np.ndarray, structure_hint: np.ndarray | None = None) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foreground = (gray > 16).astype(np.uint8) * 255
    if structure_hint is not None:
        hint = cv2.dilate(structure_hint, np.ones((9, 9), np.uint8), iterations=2)
        foreground = cv2.bitwise_and(foreground, hint)
    distance = cv2.distanceTransform((foreground > 0).astype(np.uint8), cv2.DIST_L2, 3)
    return (distance >= 3.0).astype(np.uint8) * 255


def fit_affine_lstsq(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    if len(source) < 3:
        raise RuntimeError("need at least 3 point pairs for affine fit")
    design = np.column_stack([source[:, 0], source[:, 1], np.ones(len(source), dtype=np.float32)])
    coeff_x, *_ = np.linalg.lstsq(design, target[:, 0], rcond=None)
    coeff_y, *_ = np.linalg.lstsq(design, target[:, 1], rcond=None)
    matrix = np.asarray([coeff_x, coeff_y], dtype=np.float32)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise RuntimeError("least-squares affine fit failed")
    return matrix


def fit_similarity_ransac(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=13.0,
        maxIters=6000,
        confidence=0.995,
        refineIters=10,
    )
    if matrix is None or inlier_mask is None or int(inlier_mask.sum()) < 3:
        return fit_affine_lstsq(source, target)
    return matrix.astype(np.float32)


def matrix_health(matrix: np.ndarray) -> dict[str, float | bool]:
    linear = matrix[:, :2].astype(np.float64)
    u, singular_values, vt = np.linalg.svd(linear)
    _ = u, vt
    max_sv = float(np.max(singular_values)) if len(singular_values) else 0.0
    min_sv = float(np.min(singular_values)) if len(singular_values) else 0.0
    ratio = max_sv / max(min_sv, 1e-6)
    determinant = float(np.linalg.det(linear))
    return {
        "scale_max": max_sv,
        "scale_min": min_sv,
        "anisotropy_ratio": ratio,
        "determinant": determinant,
        "healthy": bool(0.35 <= min_sv <= 2.6 and 0.35 <= max_sv <= 2.6 and 0.35 <= ratio <= 2.15 and determinant > 0),
    }


def select_spatially_distributed(points: np.ndarray, max_count: int = 14, min_distance: float = 80.0) -> np.ndarray:
    if len(points) == 0:
        return np.asarray([], dtype=np.int32)
    centroid = points.mean(axis=0)
    order = np.argsort(-np.linalg.norm(points - centroid, axis=1))
    selected: list[int] = []
    for index in order:
        point = points[int(index)]
        if all(float(np.linalg.norm(point - points[chosen])) >= min_distance for chosen in selected):
            selected.append(int(index))
        if len(selected) >= max_count:
            break
    return np.asarray(selected, dtype=np.int32)


def point_spread(points: np.ndarray) -> dict[str, float | list[float]]:
    if len(points) == 0:
        return {"bbox": [0.0, 0.0, 0.0, 0.0], "mean_pair_distance": 0.0, "min_pair_distance": 0.0}
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    distances: list[float] = []
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            distances.append(float(np.linalg.norm(points[i] - points[j])))
    return {
        "bbox": [float(x0), float(y0), float(x1), float(y1)],
        "bbox_width": float(x1 - x0),
        "bbox_height": float(y1 - y0),
        "mean_pair_distance": float(np.mean(distances)) if distances else 0.0,
        "min_pair_distance": float(np.min(distances)) if distances else 0.0,
    }


def spread_is_usable(points: np.ndarray, image_shape: tuple[int, int], *, min_points: int = 5) -> bool:
    if len(points) < min_points:
        return False
    spread = point_spread(points)
    height, width = image_shape
    return bool(
        float(spread["bbox_width"]) >= width * 0.26
        and float(spread["bbox_height"]) >= height * 0.20
        and float(spread["min_pair_distance"]) >= max(35.0, min(width, height) * 0.045)
    )


def invert_affine(matrix: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(matrix.astype(np.float32)).astype(np.float32)


def find_point_pairs(route: np.ndarray, template: np.ndarray, coarse_template_to_route: np.ndarray) -> PairSet:
    height, width = template.shape[:2]
    route_to_norm = cv2.invertAffineTransform(coarse_template_to_route)
    normalized_route = cv2.warpAffine(
        route,
        route_to_norm,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    cleaned_route, normalized_annotation = suppress_annotations(normalized_route)
    template_mask = structural_mask(template)
    route_mask = feature_mask(cleaned_route, template_mask)
    template_feature_mask = feature_mask(template, template_mask)
    route_mask = cv2.bitwise_and(route_mask, cv2.bitwise_not(normalized_annotation))

    sift = cv2.SIFT_create(nfeatures=9000, contrastThreshold=0.015, edgeThreshold=14)
    route_kp, route_desc = sift.detectAndCompute(cv2.cvtColor(cleaned_route, cv2.COLOR_BGR2GRAY), route_mask)
    template_kp, template_desc = sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), template_feature_mask)
    if route_desc is None or template_desc is None or len(route_kp) < 8 or len(template_kp) < 8:
        raise RuntimeError(f"not enough SIFT features: route={len(route_kp)}, template={len(template_kp)}")

    matches = cv2.BFMatcher().knnMatch(route_desc, template_desc, k=2)
    good = [first for first, second in matches if first.distance < 0.78 * second.distance]
    if len(good) < 6:
        raise RuntimeError(f"only {len(good)} descriptor matches")

    route_norm_points = np.float32([route_kp[item.queryIdx].pt for item in good])
    template_points = np.float32([template_kp[item.trainIdx].pt for item in good])
    ones = np.ones((len(route_norm_points), 1), dtype=np.float32)
    route_points = np.column_stack([route_norm_points, ones]) @ coarse_template_to_route.T

    matrix, inlier_mask = cv2.estimateAffine2D(
        route_points,
        template_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=11.0,
        maxIters=8000,
        confidence=0.995,
        refineIters=10,
    )
    if matrix is None or inlier_mask is None:
        raise RuntimeError("RANSAC affine did not converge")
    inliers = inlier_mask.reshape(-1).astype(bool)
    if int(inliers.sum()) < 4:
        raise RuntimeError(f"too few affine inliers: {int(inliers.sum())}")

    route_inliers = route_points[inliers].astype(np.float32)
    template_inliers = template_points[inliers].astype(np.float32)
    selected_local = select_spatially_distributed(template_inliers, max_count=14, min_distance=max(55.0, min(width, height) * 0.10))
    if len(selected_local) < 4:
        selected_local = np.arange(len(template_inliers), dtype=np.int32)
    return PairSet(
        route_points=route_inliers,
        template_points=template_inliers,
        selected_indices=selected_local,
        all_inlier_count=int(inliers.sum()),
        candidate_count=len(good),
    )


def draw_pair_review(route: np.ndarray, template: np.ndarray, pair_set: PairSet, path: Path) -> None:
    selected_route = pair_set.route_points[pair_set.selected_indices]
    selected_template = pair_set.template_points[pair_set.selected_indices]
    route_thumb_w = 680
    template_thumb_w = 680
    route_scale = route_thumb_w / route.shape[1]
    template_scale = template_thumb_w / template.shape[1]
    route_thumb_h = int(round(route.shape[0] * route_scale))
    template_thumb_h = int(round(template.shape[0] * template_scale))
    route_thumb = cv2.resize(route, (route_thumb_w, route_thumb_h), interpolation=cv2.INTER_AREA)
    template_thumb = cv2.resize(template, (template_thumb_w, template_thumb_h), interpolation=cv2.INTER_AREA)
    height = max(route_thumb_h, template_thumb_h) + 60
    canvas = np.zeros((height, route_thumb_w + template_thumb_w + 80, 3), dtype=np.uint8)
    canvas[50 : 50 + route_thumb_h, 0:route_thumb_w] = route_thumb
    offset_x = route_thumb_w + 80
    canvas[50 : 50 + template_thumb_h, offset_x : offset_x + template_thumb_w] = template_thumb
    cv2.putText(canvas, "source route sheet points", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, "clean template points", (offset_x + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA)
    palette = [(50, 220, 255), (255, 120, 80), (120, 255, 120), (255, 80, 255), (80, 180, 255), (220, 220, 80)]
    for index, (rp, tp) in enumerate(zip(selected_route, selected_template, strict=True), start=1):
        color = palette[(index - 1) % len(palette)]
        rxy = (int(round(rp[0] * route_scale)), int(round(50 + rp[1] * route_scale)))
        txy = (int(round(offset_x + tp[0] * template_scale)), int(round(50 + tp[1] * template_scale)))
        cv2.circle(canvas, rxy, 8, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, txy, 8, color, -1, cv2.LINE_AA)
        cv2.line(canvas, rxy, txy, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (rxy[0] + 8, rxy[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (txy[0] + 8, txy[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    imwrite_unicode(path, canvas)


def transfer_annotations(
    route: np.ndarray,
    template: np.ndarray,
    route_to_template: np.ndarray,
    coarse_template_to_route: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    annotation = semantic_annotation_mask(route)
    template_mask = structural_mask(template)
    route_footprint = cv2.warpAffine(
        template_mask,
        coarse_template_to_route,
        (route.shape[1], route.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    route_footprint = cv2.dilate(route_footprint, np.ones((5, 5), np.uint8), iterations=12)
    floor_annotation = cv2.bitwise_and(annotation, route_footprint)
    annotation_rgb = np.zeros_like(route)
    annotation_rgb[floor_annotation > 0] = route[floor_annotation > 0]
    warped = cv2.warpAffine(
        annotation_rgb,
        route_to_template,
        (template.shape[1], template.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpAffine(
        floor_annotation,
        route_to_template,
        (template.shape[1], template.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    output = template.copy()
    output[warped_mask > 0] = warped[warped_mask > 0]
    return output, warped_mask, route_footprint


def draw_alignment_overlay(route: np.ndarray, template: np.ndarray, route_to_template: np.ndarray, path: Path) -> None:
    route_gray = cv2.cvtColor(route, cv2.COLOR_BGR2GRAY)
    route_edges = cv2.Canny(route_gray, 45, 135)
    warped_edges = cv2.warpAffine(route_edges, route_to_template, (template.shape[1], template.shape[0]), flags=cv2.INTER_NEAREST)
    overlay = template.copy()
    active = warped_edges > 0
    overlay[active] = (0, 0, 255)
    blended = cv2.addWeighted(template, 0.72, overlay, 0.28, 0)
    imwrite_unicode(path, blended)


def compose_combined(per_floor: dict[str, np.ndarray], layout: int) -> np.ndarray:
    gap = 42
    width = max(image.shape[1] for image in per_floor.values())
    rows: list[np.ndarray] = []
    for floor in FLOORS:
        image = per_floor[floor]
        label = np.zeros((46, width, 3), dtype=np.uint8)
        cv2.putText(label, f"nightmare_{layout:02d} {floor} point-pair affine", (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (235, 235, 235), 2, cv2.LINE_AA)
        canvas = np.zeros((image.shape[0], width, 3), dtype=np.uint8)
        x = (width - image.shape[1]) // 2
        canvas[:, x : x + image.shape[1]] = image
        rows.extend([label, canvas, np.zeros((gap, width, 3), dtype=np.uint8)])
    return np.vstack(rows[:-1])


def process_one(layout: int, floor: str, route: np.ndarray, coarse_matrix: np.ndarray) -> tuple[np.ndarray, dict]:
    template_file = template_path(layout, floor)
    template = imread_unicode(template_file)
    if template is None:
        raise RuntimeError(f"cannot read template: {template_file}")
    pair_set = find_point_pairs(route, template, coarse_matrix)
    selected_route = pair_set.route_points[pair_set.selected_indices].astype(np.float32)
    selected_template = pair_set.template_points[pair_set.selected_indices].astype(np.float32)
    full_affine = fit_affine_lstsq(selected_route, selected_template)
    full_health = matrix_health(full_affine)
    source_usable = spread_is_usable(selected_route, route.shape[:2], min_points=5)
    template_usable = spread_is_usable(selected_template, template.shape[:2], min_points=5)
    fit_model = "full_affine_lstsq_selected_point_pairs"
    route_to_template = full_affine
    if not (source_usable and template_usable and bool(full_health["healthy"])):
        route_to_template = fit_similarity_ransac(pair_set.route_points.astype(np.float32), pair_set.template_points.astype(np.float32))
        fit_model = "similarity_affine_fallback_due_to_sparse_or_unhealthy_point_pairs"
    predicted = selected_route @ route_to_template[:, :2].T + route_to_template[:, 2]
    residuals = np.linalg.norm(predicted - selected_template, axis=1)
    final_health = matrix_health(route_to_template)
    point_pair_matrix_accepted = bool(final_health["healthy"] and np.percentile(residuals, 95) <= 90.0)
    if not point_pair_matrix_accepted:
        route_to_template = invert_affine(coarse_matrix)
        fit_model = "coarse_inverse_fallback_point_pair_matrix_rejected"
        predicted = selected_route @ route_to_template[:, :2].T + route_to_template[:, 2]
        residuals = np.linalg.norm(predicted - selected_template, axis=1)
        final_health = matrix_health(route_to_template)

    debug_dir = ensure_dir(DEBUG_ROOT / f"nightmare_{layout:02d}" / floor)
    redrawn, warped_mask, route_footprint = transfer_annotations(route, template, route_to_template, coarse_matrix)
    draw_pair_review(route, template, pair_set, debug_dir / "selected_point_pairs.png")
    draw_alignment_overlay(route, template, route_to_template, debug_dir / "structure_alignment_overlay.png")
    imwrite_unicode(debug_dir / "redrawn_floor.png", redrawn)
    imwrite_unicode(debug_dir / "warped_annotation_mask.png", warped_mask)
    imwrite_unicode(debug_dir / "source_floor_footprint.png", route_footprint)

    record = {
        "layout": f"nightmare_{layout:02d}",
        "floor": floor,
        "template_image": str(template_file),
        "coarse_template_to_route_matrix": coarse_matrix.astype(float).tolist(),
        "route_to_template_affine_matrix": route_to_template.astype(float).tolist(),
        "full_affine_candidate_matrix": full_affine.astype(float).tolist(),
        "point_pairs": [
            {
                "source_route_xy": [float(source[0]), float(source[1])],
                "target_template_xy": [float(target[0]), float(target[1])],
                "residual_px": float(error),
            }
            for source, target, error in zip(selected_route, selected_template, residuals, strict=True)
        ],
        "quality": {
            "fit_method": fit_model,
            "candidate_matches": pair_set.candidate_count,
            "ransac_inliers_before_distribution": pair_set.all_inlier_count,
            "selected_point_pairs": int(len(selected_route)),
            "source_point_spread_usable": source_usable,
            "template_point_spread_usable": template_usable,
            "point_pair_matrix_accepted_for_redraw": point_pair_matrix_accepted,
            "full_affine_health": full_health,
            "final_affine_health": final_health,
            "median_residual_px": float(np.median(residuals)),
            "p95_residual_px": float(np.percentile(residuals, 95)),
            "template_point_spread": point_spread(selected_template),
            "source_route_point_spread": point_spread(selected_route),
        },
        "debug": {
            "selected_point_pairs": str(debug_dir / "selected_point_pairs.png"),
            "structure_alignment_overlay": str(debug_dir / "structure_alignment_overlay.png"),
            "redrawn_floor": str(debug_dir / "redrawn_floor.png"),
            "warped_annotation_mask": str(debug_dir / "warped_annotation_mask.png"),
            "source_floor_footprint": str(debug_dir / "source_floor_footprint.png"),
        },
    }
    (debug_dir / "affine_point_pairs_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return redrawn, record


def make_contact_sheet(items: list[dict]) -> Path:
    thumbs: list[np.ndarray] = []
    labels: list[str] = []
    for item in items:
        image = imread_unicode(Path(item["combined_debug"]))
        if image is None:
            continue
        width = 500
        height = max(1, int(round(image.shape[0] * width / image.shape[1])))
        thumbs.append(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))
        labels.append(item["layout"])
    columns = 3
    label_h = 38
    cell_w = max(thumb.shape[1] for thumb in thumbs)
    cell_h = max(thumb.shape[0] for thumb in thumbs) + label_h
    sheet = np.zeros((cell_h, columns * cell_w, 3), dtype=np.uint8)
    for index, (thumb, label) in enumerate(zip(thumbs, labels, strict=True)):
        x = index * cell_w
        cv2.putText(sheet, label, (x + 10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2, cv2.LINE_AA)
        sheet[label_h : label_h + thumb.shape[0], x : x + thumb.shape[1]] = thumb
    path = ensure_dir(DEBUG_ROOT) / "lianghapi_19_21_point_pair_affine_contact_sheet.png"
    imwrite_unicode(path, sheet)
    return path


def main() -> int:
    ensure_dir(DEBUG_ROOT)
    ensure_dir(OUTPUT_ROOT)
    coarse_matrices = load_coarse_matrices()
    routes: list[dict] = []
    for layout in LAYOUTS:
        source_path = image_path_by_stem(SOURCE_DIR, f"nightmare_{layout}")
        if source_path is None:
            raise RuntimeError(f"missing source route: nightmare_{layout}")
        route = imread_unicode(source_path)
        if route is None:
            raise RuntimeError(f"cannot read source route: {source_path}")
        per_floor: dict[str, np.ndarray] = {}
        floor_records: dict[str, dict] = {}
        for floor in FLOORS:
            redrawn, record = process_one(layout, floor, route, coarse_matrices[(layout, floor)])
            per_floor[floor] = redrawn
            floor_records[floor] = record
        combined = compose_combined(per_floor, layout)
        combined_debug = ensure_dir(DEBUG_ROOT / f"nightmare_{layout:02d}") / f"nightmare_{layout:02d}_combined.png"
        combined_output = ensure_dir(OUTPUT_ROOT) / f"nightmare_{layout:02d}.png"
        imwrite_unicode(combined_debug, combined)
        imwrite_unicode(combined_output, combined)
        route_record = {
            "layout": f"nightmare_{layout:02d}",
            "source_route": str(source_path),
            "combined_debug": str(combined_debug),
            "combined_output": str(combined_output),
            "floors": floor_records,
        }
        routes.append(route_record)
        print(json.dumps({"layout": layout, "combined": str(combined_debug)}, ensure_ascii=False), flush=True)
    contact_sheet = make_contact_sheet(routes)
    manifest = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Lianghapi source route to clean template, spatially distributed SIFT point-pair full affine per floor.",
        "debug_root": str(DEBUG_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "contact_sheet": str(contact_sheet),
        "routes": routes,
    }
    manifest_path = DEBUG_ROOT / "lianghapi_19_21_point_pair_affine_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed": len(routes), "manifest": str(manifest_path), "contact_sheet": str(contact_sheet)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
