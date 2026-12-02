"""Build review-only point-pair affine candidates for rebuilt Nightmare 19-21 routes.

The input route sheets are the rebuilt route images supplied by the user.  This
script never writes runtime localization matrices.  It finds structural SIFT
correspondences inside the clean map footprint, selects spatially distributed
inliers, fits a full affine transform from clean-template coordinates to the
rebuilt route-sheet coordinates, and creates the existing high-resolution
browser review pages.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import sys
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rebuild_nightmare_lianghapi_map01 import semantic_annotation_mask
from rebuild_nightmare_zhanshi_map01 import annotation_mask, structural_mask
from src.utils import ensure_dir, imread_unicode, imwrite_unicode
from universal_route_affine_calibrator import write_high_resolution_review


UPDATE_ROOT = Path(r"C:\Users\LD\Desktop\09.19噩梦更新")
TEMPLATE_ROOT = UPDATE_ROOT / "干净模板底图"
ZHANSHI_REBUILT_ROOT = UPDATE_ROOT / "重建路线图_参照1-13经验" / "展十"
LIANGHAPI_REBUILT_ROOT = UPDATE_ROOT / "重建路线图_凉哈皮点对仿射初版"
PLACEMENT_MANIFEST = UPDATE_ROOT / "重建路线图_参照1-13经验" / "验收总览" / "rebuild_all_manifest.json"
DEBUG_ROOT = ROOT / "assets" / "debug" / "universal_route_affine_calibration_rebuilt_route_review"
REDRAW_AFFINES_PATH = ROOT / "assets" / "calibration" / "nightmare_19_21_route_redraw_structure_affines.json"
LAYOUTS = (19, 20, 21)
FLOORS = ("2nd", "1st", "b1")


@dataclass(frozen=True)
class RouteSet:
    name: str
    label: str
    root: Path
    annotation_kind: str
    placement_route_set: str | None = None


ROUTE_SETS = (
    RouteSet("zhanshi_fast", "展十速刷", ZHANSHI_REBUILT_ROOT / "速刷版", "zhanshi", "zhanshi_fast"),
    RouteSet("zhanshi_full_coffin", "展十全棺", ZHANSHI_REBUILT_ROOT / "全棺版", "zhanshi", "zhanshi_full_coffin"),
    RouteSet("lianghapi", "凉哈皮", LIANGHAPI_REBUILT_ROOT, "lianghapi", None),
)


def image_path_by_stem(directory: Path, stem: str) -> Path | None:
    for suffix in (".png", ".jpg", ".jpeg"):
        path = directory / f"{stem}{suffix}"
        if path.is_file():
            return path
    return None


def template_path(layout: int, floor: str) -> Path:
    path = TEMPLATE_ROOT / f"nightmare_{layout:02d}_{floor}.png"
    if not path.is_file():
        raise RuntimeError(f"missing clean template: {path}")
    return path


def apply_affine(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]


def read_placement_matrices() -> dict[tuple[str, int, str], np.ndarray]:
    payload = json.loads(PLACEMENT_MANIFEST.read_text(encoding="utf-8-sig"))
    result: dict[tuple[str, int, str], np.ndarray] = {}
    for route in payload.get("routes", []):
        route_set = str(route.get("route_set"))
        layout_text = str(route.get("layout", ""))
        layout = int(layout_text.rsplit("_", 1)[-1])
        for floor, record in (route.get("floors") or {}).items():
            matrix = np.asarray(record.get("template_to_source_route_matrix"), dtype=np.float32)
            if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
                raise RuntimeError(f"invalid placement matrix: {route_set} {layout} {floor}")
            result[(route_set, layout, str(floor))] = matrix
    return result


def lianghapi_layout_matrices(layout: int) -> dict[str, np.ndarray]:
    """Recreate the exact stacked layout used by the rebuilt Lianghapi sheets."""
    templates = {floor: imread_unicode(template_path(layout, floor)) for floor in FLOORS}
    if any(image is None for image in templates.values()):
        raise RuntimeError(f"cannot read templates for Lianghapi nightmare_{layout:02d}")
    width = max(int(templates[floor].shape[1]) for floor in FLOORS if templates[floor] is not None)
    y = 46
    matrices: dict[str, np.ndarray] = {}
    for floor in FLOORS:
        image = templates[floor]
        assert image is not None
        x = (width - image.shape[1]) // 2
        matrices[floor] = np.asarray([[1.0, 0.0, float(x)], [0.0, 1.0, float(y)]], dtype=np.float32)
        y += int(image.shape[0]) + 42 + 46
    return matrices


def initial_matrix(route_set: RouteSet, layout: int, floor: str, placements: dict[tuple[str, int, str], np.ndarray]) -> np.ndarray:
    if route_set.placement_route_set is not None:
        return placements[(route_set.placement_route_set, layout, floor)].copy()
    return lianghapi_layout_matrices(layout)[floor]


def fit_feature_mask(image: np.ndarray, allowed: np.ndarray, annotation: np.ndarray | None = None) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foreground = (gray > 10).astype(np.uint8) * 255
    mask = cv2.bitwise_and(allowed, foreground)
    if annotation is not None:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(cv2.dilate(annotation, np.ones((7, 7), np.uint8), iterations=1)))
    # Keep points in the structural interior, while allowing thin wall lines
    # whose usable width is only a few pixels.
    distance = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    interior = (distance >= 1.0).astype(np.uint8) * 255
    return cv2.bitwise_and(mask, interior)


def route_annotation_mask(route_set: RouteSet, route: np.ndarray) -> np.ndarray:
    if route_set.annotation_kind == "lianghapi":
        return semantic_annotation_mask(route)
    return annotation_mask(route)


def point_spread(points: np.ndarray, structure_bbox: tuple[int, int, int, int]) -> dict[str, Any]:
    if len(points) == 0:
        return {
            "bbox": [0.0, 0.0, 0.0, 0.0],
            "bbox_width": 0.0,
            "bbox_height": 0.0,
            "min_pair_distance": 0.0,
            "mean_pair_distance": 0.0,
            "grid_coverage": 0,
        }
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    distances = [float(np.linalg.norm(points[i] - points[j])) for i in range(len(points)) for j in range(i + 1, len(points))]
    sx, sy, sw, sh = structure_bbox
    gx = np.clip(((points[:, 0] - sx) / max(1.0, sw) * 4).astype(int), 0, 3)
    gy = np.clip(((points[:, 1] - sy) / max(1.0, sh) * 4).astype(int), 0, 3)
    return {
        "bbox": [float(x0), float(y0), float(x1), float(y1)],
        "bbox_width": float(x1 - x0),
        "bbox_height": float(y1 - y0),
        "min_pair_distance": float(min(distances)) if distances else 0.0,
        "mean_pair_distance": float(np.mean(distances)) if distances else 0.0,
        "grid_coverage": int(len(set(zip(gx.tolist(), gy.tolist())))),
    }


def structure_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (0, 0, mask.shape[1], mask.shape[0])
    return (int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min()))


def select_distributed(
    template_points: np.ndarray,
    route_points: np.ndarray,
    residuals: np.ndarray,
    structure_mask_value: np.ndarray,
    max_count: int = 14,
) -> np.ndarray:
    if len(template_points) == 0:
        return np.asarray([], dtype=np.int32)
    bbox = structure_bbox(structure_mask_value)
    x0, y0, width, height = bbox
    good_residual = residuals <= max(3.0, float(np.percentile(residuals, 80)))
    eligible = np.flatnonzero(good_residual)
    if len(eligible) < 6:
        eligible = np.arange(len(template_points), dtype=np.int32)
    # One low-residual point per occupied 4x4 structure cell gives broad
    # coverage before the farthest-point pass fills the remaining slots.
    cells: dict[tuple[int, int], int] = {}
    for index in sorted(eligible.tolist(), key=lambda value: (float(residuals[value]), value)):
        point = template_points[index]
        cell = (
            int(np.clip((point[0] - x0) / max(1.0, width) * 4, 0, 3)),
            int(np.clip((point[1] - y0) / max(1.0, height) * 4, 0, 3)),
        )
        cells.setdefault(cell, index)
    min_distance = max(55.0, min(structure_mask_value.shape[:2]) * 0.06)
    selected: list[int] = []
    # Preserve the broadest possible grid coverage, but reject a cell's best
    # match when it is too close to a point already selected from a neighbor.
    for index in cells.values():
        if all(float(np.linalg.norm(template_points[index] - template_points[chosen])) >= min_distance for chosen in selected):
            selected.append(int(index))
        if len(selected) >= max_count:
            break
    while len(selected) < max_count and len(selected) < len(eligible):
        remaining = [index for index in eligible.tolist() if index not in selected]
        if not remaining:
            break
        if not selected:
            choice = min(remaining, key=lambda value: float(residuals[value]))
        else:
            choice = max(
                remaining,
                key=lambda value: min(float(np.linalg.norm(template_points[value] - template_points[chosen])) for chosen in selected),
            )
        separation = min(float(np.linalg.norm(template_points[choice] - template_points[chosen])) for chosen in selected) if selected else float("inf")
        if separation < min_distance and len(selected) >= 6:
            break
        selected.append(int(choice))
    return np.asarray(selected, dtype=np.int32)


def draw_selected_pairs(
    route: np.ndarray,
    template: np.ndarray,
    template_points: np.ndarray,
    route_points: np.ndarray,
    path: Path,
) -> None:
    route_w = 760
    template_w = 760
    route_scale = route_w / route.shape[1]
    template_scale = template_w / template.shape[1]
    route_h = int(round(route.shape[0] * route_scale))
    template_h = int(round(template.shape[0] * template_scale))
    header = 54
    canvas = np.zeros((max(route_h, template_h) + header + 12, route_w + template_w + 96, 3), dtype=np.uint8)
    template_x = route_w + 96
    canvas[header : header + route_h, :route_w] = cv2.resize(route, (route_w, route_h), interpolation=cv2.INTER_AREA)
    canvas[header : header + template_h, template_x : template_x + template_w] = cv2.resize(template, (template_w, template_h), interpolation=cv2.INTER_AREA)
    cv2.putText(canvas, "rebuilt route-sheet coordinates", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(canvas, "clean template coordinates", (template_x + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 235), 2, cv2.LINE_AA)
    palette = [(50, 220, 255), (255, 120, 80), (120, 255, 120), (255, 80, 255), (80, 180, 255), (220, 220, 80)]
    for index, (tp, rp) in enumerate(zip(template_points, route_points, strict=True), start=1):
        color = palette[(index - 1) % len(palette)]
        rxy = (int(round(rp[0] * route_scale)), int(round(header + rp[1] * route_scale)))
        txy = (int(round(template_x + tp[0] * template_scale)), int(round(header + tp[1] * template_scale)))
        cv2.circle(canvas, rxy, 9, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, txy, 9, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (rxy[0] + 10, rxy[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (txy[0] + 10, txy[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    imwrite_unicode(path, canvas)


def draw_alignment_overlay(route: np.ndarray, template: np.ndarray, matrix: np.ndarray, path: Path) -> None:
    warped = cv2.warpAffine(template, matrix, (route.shape[1], route.shape[0]), flags=cv2.INTER_LINEAR)
    template_edges = cv2.Canny(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 35, 115)
    route_edges = cv2.Canny(cv2.cvtColor(route, cv2.COLOR_BGR2GRAY), 35, 115)
    overlay = route.copy()
    overlay[template_edges > 0] = (255, 60, 40)
    overlay[route_edges > 0] = (40, 230, 255)
    output = cv2.addWeighted(route, 0.55, overlay, 0.45, 0.0)
    imwrite_unicode(path, output)


def find_pairs(
    route_set: RouteSet,
    route: np.ndarray,
    template: np.ndarray,
    coarse_template_to_route: np.ndarray,
) -> dict[str, Any]:
    template_mask = structural_mask(template)
    route_to_template = cv2.invertAffineTransform(coarse_template_to_route)
    normalized_route = cv2.warpAffine(
        route,
        route_to_template,
        (template.shape[1], template.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    normalized_annotations = cv2.warpAffine(
        route_annotation_mask(route_set, route),
        route_to_template,
        (template.shape[1], template.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    template_feature_mask = fit_feature_mask(template, template_mask)
    route_feature_mask = fit_feature_mask(normalized_route, template_mask, normalized_annotations)
    sift = cv2.SIFT_create(nfeatures=9000, contrastThreshold=0.015, edgeThreshold=14)
    route_kp, route_desc = sift.detectAndCompute(cv2.cvtColor(normalized_route, cv2.COLOR_BGR2GRAY), route_feature_mask)
    template_kp, template_desc = sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), template_feature_mask)
    if route_desc is None or template_desc is None or len(route_kp) < 8 or len(template_kp) < 8:
        raise RuntimeError(f"not enough structural SIFT features: route={len(route_kp)}, template={len(template_kp)}")
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(route_desc, template_desc, k=2)
    good = [first for first, second in matches if first.distance < 0.78 * second.distance]
    if len(good) < 6:
        raise RuntimeError(f"only {len(good)} descriptor matches after ratio test")
    route_normalized_points = np.float32([route_kp[item.queryIdx].pt for item in good])
    template_points = np.float32([template_kp[item.trainIdx].pt for item in good])
    route_points = apply_affine(route_normalized_points, coarse_template_to_route)
    matrix, inlier_mask = cv2.estimateAffine2D(
        template_points,
        route_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=8.0,
        maxIters=10000,
        confidence=0.999,
        refineIters=20,
    )
    if matrix is None or inlier_mask is None:
        raise RuntimeError("full affine RANSAC did not converge")
    inliers = inlier_mask.reshape(-1).astype(bool)
    if int(inliers.sum()) < 4:
        raise RuntimeError(f"too few full-affine inliers: {int(inliers.sum())}")
    template_inliers = template_points[inliers]
    route_inliers = route_points[inliers]
    inlier_residuals = np.linalg.norm(apply_affine(template_inliers, matrix) - route_inliers, axis=1)
    selected_indices = select_distributed(template_inliers, route_inliers, inlier_residuals, template_mask)
    if len(selected_indices) < 4:
        raise RuntimeError(f"too few spatially distributed point pairs: {len(selected_indices)}")
    selected_template = template_inliers[selected_indices]
    selected_route = route_inliers[selected_indices]
    selected_matrix, selected_mask = cv2.estimateAffine2D(
        selected_template,
        selected_route,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=10000,
        confidence=0.999,
        refineIters=20,
    )
    if selected_matrix is None or selected_mask is None or int(selected_mask.sum()) < 4:
        selected_matrix = matrix
    selected_matrix = np.asarray(selected_matrix, dtype=np.float32)
    residuals = np.linalg.norm(apply_affine(selected_template, selected_matrix) - selected_route, axis=1)
    return {
        "template_points": selected_template,
        "route_points": selected_route,
        "matrix": selected_matrix,
        "candidate_matches": len(good),
        "ransac_inliers": int(inliers.sum()),
        "all_inlier_template_points": template_inliers,
        "all_inlier_route_points": route_inliers,
        "all_inlier_residuals": inlier_residuals,
        "residuals": residuals,
        "template_feature_count": len(template_kp),
        "route_feature_count": len(route_kp),
        "template_mask": template_mask,
        "route_feature_mask": route_feature_mask,
    }


def affine_health(matrix: np.ndarray) -> dict[str, Any]:
    linear = matrix[:, :2].astype(np.float64)
    singular = np.linalg.svd(linear, compute_uv=False)
    determinant = float(np.linalg.det(linear))
    scale_min = float(np.min(singular))
    scale_max = float(np.max(singular))
    return {
        "scale_min": scale_min,
        "scale_max": scale_max,
        "anisotropy_ratio": scale_max / max(scale_min, 1e-9),
        "determinant": determinant,
        "healthy": bool(scale_min > 0.2 and scale_max < 4.0 and determinant > 0),
    }


def process_one(
    route_set: RouteSet,
    layout: int,
    floor: str,
    route_path: Path,
    placements: dict[tuple[str, int, str], np.ndarray],
) -> tuple[dict[str, Any], Path]:
    template_file = template_path(layout, floor)
    template = imread_unicode(template_file)
    route = imread_unicode(route_path)
    if template is None or route is None:
        raise RuntimeError(f"cannot read images: {template_file} / {route_path}")
    coarse = initial_matrix(route_set, layout, floor, placements)
    pair_data = find_pairs(route_set, route, template, coarse)
    matrix = pair_data["matrix"]
    template_points = pair_data["template_points"]
    route_points = pair_data["route_points"]
    residuals = pair_data["residuals"]
    spread = point_spread(template_points, structure_bbox(pair_data["template_mask"]))
    sx, sy, sw, sh = structure_bbox(pair_data["template_mask"])
    usable = bool(
        len(template_points) >= 6
        and spread["grid_coverage"] >= 4
        and spread["bbox_width"] >= max(1.0, sw * 0.30)
        and spread["bbox_height"] >= max(1.0, sh * 0.22)
        and spread["min_pair_distance"] >= max(30.0, min(template.shape[:2]) * 0.035)
        and float(np.percentile(residuals, 95)) <= 8.0
    )
    quality_status = "accepted_candidate" if usable else "weak_candidate_manual_check_required"
    debug_dir = ensure_dir(DEBUG_ROOT / route_set.name / f"nightmare_{layout:02d}" / floor)
    pair_image = debug_dir / "selected_point_pairs.png"
    overlay_image = debug_dir / "structure_alignment_overlay.png"
    imwrite_unicode(debug_dir / "template_feature_mask.png", pair_data["template_mask"])
    imwrite_unicode(debug_dir / "route_feature_mask_normalized.png", pair_data["route_feature_mask"])
    draw_selected_pairs(route, template, template_points, route_points, pair_image)
    draw_alignment_overlay(route, template, matrix, overlay_image)
    quality = {
        "status": quality_status,
        "candidate_matches": pair_data["candidate_matches"],
        "ransac_inliers": pair_data["ransac_inliers"],
        "selected_point_pairs": int(len(template_points)),
        "template_feature_count": pair_data["template_feature_count"],
        "route_feature_count": pair_data["route_feature_count"],
        "median_residual_px": float(np.median(residuals)),
        "p95_residual_px": float(np.percentile(residuals, 95)),
        "template_structure_bbox": [int(sx), int(sy), int(sw), int(sh)],
        "template_point_spread": spread,
        "affine_health": affine_health(matrix),
        "coarse_template_to_route_matrix": coarse.astype(float).tolist(),
    }
    record = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "profile": "nightmare",
        "route_version": route_set.name,
        "map_id": f"nightmare_{layout:02d}_{floor}",
        "floor": floor,
        "description": "Automatic spatially distributed structural point-pair full affine candidate from rebuilt route sheet to clean template.",
        "template_image": str(template_file),
        "route_image": str(route_path),
        "matrix": matrix.astype(float).tolist(),
        "template_points": [[round(float(x), 3), round(float(y), 3)] for x, y in template_points],
        "route_points": [[round(float(x), 3), round(float(y), 3)] for x, y in route_points],
        "point_pair_residuals_px": [round(float(value), 4) for value in residuals],
        "quality": quality,
        "source": "automatic_rebuilt_route_structural_sift_ransac",
        "runtime_unchanged": True,
        "debug": {
            "selected_point_pairs": str(pair_image),
            "structure_alignment_overlay": str(overlay_image),
            "template_feature_mask": str(debug_dir / "template_feature_mask.png"),
            "route_feature_mask_normalized": str(debug_dir / "route_feature_mask_normalized.png"),
        },
    }
    manifest_path = debug_dir / "affine_point_pairs_manifest.json"
    manifest_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record, manifest_path


def matrix_review_payload(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "profile": record["profile"],
        "route_version": record["route_version"],
        "map_id": record["map_id"],
        "floor": record["floor"],
        "template_image": record["template_image"],
        "route_image": record["route_image"],
        "matrix": record["matrix"],
        "template_points": record["template_points"],
        "route_points": record["route_points"],
        "regions": [],
        "source_record": record["debug"].get("selected_point_pairs"),
    }


def write_index(rows: list[dict[str, Any]], output: Path) -> None:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["route_version"], []).append(row)
    parts = [
        "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\"><title>重建路线图自动仿射标定验收</title>",
        "<style>body{margin:0;background:#11151a;color:#e9eef5;font-family:Segoe UI,Microsoft YaHei,sans-serif}main{max-width:1500px;margin:24px auto;padding:0 22px}h1{font-size:25px;font-weight:600}h2{font-size:19px;border-bottom:1px solid #39424d;padding-bottom:8px;margin-top:28px}table{width:100%;border-collapse:collapse;background:#1b2128}th,td{padding:9px 10px;border-bottom:1px solid #303943;text-align:left;font-size:13px}th{color:#bfc9d5}a{color:#6dd6ff} .ok{color:#70e39c}.weak{color:#ffcc70}.num{text-align:right;white-space:nowrap}.note{color:#aeb8c4;line-height:1.55}</style></head><body><main>",
        "<h1>重建路线图到干净模板底图：自动点对与仿射矩阵验收</h1>",
        "<p class=\"note\">每个候选使用重建后的路线图作为路线侧图像；点对已限制在地图主体结构内部，并按网格分散筛选。矩阵只进入验收候选，不会自动写入主程序。</p>",
    ]
    for version, items in grouped.items():
        label = next((route_set.label for route_set in ROUTE_SETS if route_set.name == version), version)
        parts.append(f"<h2>{html.escape(label)} ({html.escape(version)})</h2><table><thead><tr><th>地图</th><th>楼层</th><th>候选状态</th><th class=\"num\">点对</th><th class=\"num\">RANSAC 内点</th><th class=\"num\">中位残差</th><th class=\"num\">P95 残差</th><th>点对覆盖</th><th>验收页</th><th>点对图</th><th>叠加图</th></tr></thead><tbody>")
        for item in sorted(items, key=lambda value: (value["layout"], FLOORS.index(value["floor"]))):
            quality = item["quality"]
            status_class = "ok" if quality["status"] == "accepted_candidate" else "weak"
            status_text = "可检查" if status_class == "ok" else "覆盖不足，需人工检查"
            parts.append(
                "<tr>"
                f"<td>{html.escape(item['map_id'])}</td><td>{html.escape(item['floor'])}</td>"
                f"<td class=\"{status_class}\">{status_text}</td>"
                f"<td class=\"num\">{quality['selected_point_pairs']}</td>"
                f"<td class=\"num\">{quality['ransac_inliers']}</td>"
                f"<td class=\"num\">{quality['median_residual_px']:.3f}px</td>"
                f"<td class=\"num\">{quality['p95_residual_px']:.3f}px</td>"
                f"<td>{quality['template_point_spread']['grid_coverage']} 格 / {quality['template_point_spread']['bbox_width']:.0f}×{quality['template_point_spread']['bbox_height']:.0f}</td>"
                f"<td><a href=\"{Path(item['review']).resolve().as_uri()}\">打开验收</a></td>"
                f"<td><a href=\"{Path(item['pairs']).resolve().as_uri()}\">查看</a></td>"
                f"<td><a href=\"{Path(item['overlay']).resolve().as_uri()}\">查看</a></td></tr>"
            )
        parts.append("</tbody></table>")
    parts.append("</main></body></html>")
    output.write_text("".join(parts), encoding="utf-8")


class ReviewApprovalServer:
    def __init__(self, records: dict[str, dict[str, Any]], host: str = "127.0.0.1") -> None:
        self.records = records
        self.host = host
        self.httpd: ThreadingHTTPServer | None = None

    def start(self) -> str:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                query = parse_qs(parsed.query)
                token = query.get("token", [""])[0]
                if parsed.path != "/apply-redraw" or token not in owner.records:
                    self.send_response(404)
                    self.end_headers()
                    return
                record = owner.records[token]
                ensure_dir(REDRAW_AFFINES_PATH.parent)
                if REDRAW_AFFINES_PATH.is_file():
                    backup = REDRAW_AFFINES_PATH.with_name(f"{REDRAW_AFFINES_PATH.name}.bak_auto_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                    shutil.copy2(REDRAW_AFFINES_PATH, backup)
                    data = json.loads(REDRAW_AFFINES_PATH.read_text(encoding="utf-8-sig"))
                else:
                    backup = None
                    data = {"version": 1, "description": "Route redraw structure affine candidates approved from visual review.", "maps": {}}
                maps = data.setdefault("maps", {})
                version_maps = maps.setdefault(record["route_version"], {})
                version_maps[record["map_id"]] = {
                    "profile": record["profile"],
                    "route_version": record["route_version"],
                    "floor": record["floor"],
                    "route_image": record["route_image"],
                    "template_image": record["template_image"],
                    "matrix": record["matrix"],
                    "template_points": record["template_points"],
                    "route_points": record["route_points"],
                    "regions": [],
                    "source": "automatic_rebuilt_route_structural_point_pair_visual_approval",
                    "source_record": record["source_record"],
                    "approved_at": datetime.now().isoformat(timespec="seconds"),
                }
                data["updated_at"] = datetime.now().isoformat(timespec="seconds")
                REDRAW_AFFINES_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                body = json.dumps({"ok": True, "map_id": record["map_id"], "target": str(REDRAW_AFFINES_PATH), "backup": str(backup) if backup else None}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer((self.host, 0), Handler)
        thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        thread.start()
        return f"http://{self.host}:{self.httpd.server_port}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true", help="keep a local approval endpoint alive for the review pages")
    args = parser.parse_args()
    placements = read_placement_matrices()
    run_root = ensure_dir(DEBUG_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S"))
    records: list[dict[str, Any]] = []
    review_records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for route_set in ROUTE_SETS:
        for layout in LAYOUTS:
            route_path = image_path_by_stem(route_set.root, f"nightmare_{layout:02d}")
            if route_path is None:
                failures.append({"route_version": route_set.name, "layout": str(layout), "error": f"missing rebuilt route: {route_set.root}"})
                continue
            for floor in FLOORS:
                try:
                    record, manifest_path = process_one(route_set, layout, floor, route_path, placements)
                    record["source_record"] = str(manifest_path)
                    review_path = ensure_dir(run_root / route_set.name / f"nightmare_{layout:02d}") / f"{floor}_review.html"
                    token = uuid.uuid4().hex
                    review_records[token] = matrix_review_payload(record)
                    quality = record["quality"]
                    redraw_url = None
                    if args.serve:
                        # URL is filled after the approval server starts.
                        redraw_url = token
                    write_high_resolution_review(
                        review_path,
                        title=f"automatic rebuilt route affine | {route_set.label} nightmare_{layout:02d} {floor} | {quality['status']}",
                        template_path=Path(record["template_image"]),
                        route_path=Path(record["route_image"]),
                        matrix=np.asarray(record["matrix"], dtype=np.float32),
                        template_points=[tuple(point) for point in record["template_points"]],
                        route_points=[tuple(point) for point in record["route_points"]],
                        regions=[],
                        save_url=None,
                        redraw_save_url=redraw_url,
                    )
                    record["review"] = str(review_path)
                    record["debug"] = {**record["debug"], "review": str(review_path)}
                    review_records[token] = record
                    records.append(record)
                    print(json.dumps({"route_version": route_set.name, "layout": layout, "floor": floor, "status": quality["status"], "pairs": quality["selected_point_pairs"], "p95": quality["p95_residual_px"]}, ensure_ascii=False), flush=True)
                except Exception as exc:  # keep the remaining floors reviewable
                    failures.append({"route_version": route_set.name, "layout": str(layout), "floor": floor, "error": str(exc)})
                    print(json.dumps({"route_version": route_set.name, "layout": layout, "floor": floor, "error": str(exc)}, ensure_ascii=False), flush=True)
    server = ReviewApprovalServer(review_records) if args.serve else None
    base_url = server.start() if server is not None else None
    if base_url is not None:
        # Replace the token placeholders in the already-written pages with the
        # actual local POST endpoint.
        for token, payload in review_records.items():
            review_path = Path(payload["debug"]["review"])
            page = review_path.read_text(encoding="utf-8")
            page = page.replace(token, f"{base_url}/apply-redraw?token={token}")
            review_path.write_text(page, encoding="utf-8")
    index_path = run_root / "index.html"
    index_rows = []
    for record in records:
        index_rows.append(
            {
                "route_version": record["route_version"],
                "layout": int(record["map_id"].split("_")[1]),
                "floor": record["floor"],
                "map_id": record["map_id"],
                "quality": record["quality"],
                "review": record["review"],
                "pairs": record["debug"]["selected_point_pairs"],
                "overlay": record["debug"]["structure_alignment_overlay"],
            }
        )
    write_index(index_rows, index_path)
    manifest = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_templates": str(TEMPLATE_ROOT),
        "route_sets": {route_set.name: str(route_set.root) for route_set in ROUTE_SETS},
        "debug_root": str(run_root),
        "review_index": str(index_path),
        "review_server": base_url,
        "runtime_unchanged": True,
        "records": records,
        "failures": failures,
    }
    manifest_path = run_root / "batch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed": len(records), "failures": len(failures), "index": str(index_path), "manifest": str(manifest_path), "server": base_url}, ensure_ascii=False), flush=True)
    if args.serve:
        try:
            assert server is not None
            while True:
                threading.Event().wait(3600)
        except KeyboardInterrupt:
            if server.httpd is not None:
                server.httpd.shutdown()
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
