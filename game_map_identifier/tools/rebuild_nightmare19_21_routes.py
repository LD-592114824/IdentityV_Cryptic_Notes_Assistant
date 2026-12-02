"""Rebuild Nightmare layouts 19-21 routes on clean-template geometry.

The 2026-09-19 Nightmare update ships clean per-floor templates and combined
route sheets.  This script places each clean template on the combined route
canvas with an axis-aligned scale/translation fit, then restores only the route
annotations from the source sheet.  It deliberately forbids rotation and shear.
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

from rebuild_nightmare14_18_routes import image_path_by_stem
from rebuild_nightmare14_18_routes import annotation_mask as source_annotation_mask
from rebuild_nightmare_zhanshi_map01 import place_template
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


UPDATE_ROOT = Path(r"C:\Users\LD\Desktop\09.19噩梦更新")
TEMPLATE_ROOT = UPDATE_ROOT / "干净模板底图"
LAYOUTS = range(19, 22)
FLOORS = ("b1", "1st", "2nd")
DEBUG_ROOT = ROOT / "assets" / "debug" / "nightmare_19_21_clean_route_rebuild"


@dataclass(frozen=True)
class RouteSet:
    name: str
    annotation_kind: str
    source_dir: Path


ROUTE_SETS = (
    RouteSet(
        name="zhanshi_fast",
        annotation_kind="zhanshi",
        source_dir=UPDATE_ROOT / "展十" / "速刷版",
    ),
    RouteSet(
        name="zhanshi_full_coffin",
        annotation_kind="zhanshi",
        source_dir=UPDATE_ROOT / "展十" / "全棺版",
    ),
    RouteSet(
        name="lianghapi",
        annotation_kind="lianghapi",
        source_dir=UPDATE_ROOT / "凉哈皮",
    ),
)


def template_path(layout: int, floor: str) -> Path:
    path = TEMPLATE_ROOT / f"nightmare_{layout}_{floor}.png"
    if not path.is_file():
        raise RuntimeError(f"missing clean template: {path}")
    return path


def estimate_no_shear_placement(template: np.ndarray, route: np.ndarray, route_set: RouteSet) -> tuple[np.ndarray, dict]:
    matrix, quality = estimate_edge_template_affine_relaxed(template, route)
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise RuntimeError("invalid placement matrix")
    scale_x = float(matrix[0, 0])
    scale_y = float(matrix[1, 1])
    off_axis = max(abs(float(matrix[0, 1])), abs(float(matrix[1, 0])))
    if off_axis > 1e-5:
        raise RuntimeError(f"placement contains rotation/shear: {matrix.tolist()}")
    if not 0.25 <= scale_x <= 3.0 or not 0.25 <= scale_y <= 3.0:
        raise RuntimeError(f"placement scale is implausible: {matrix.tolist()}")
    quality = dict(quality)
    quality["scale_x"] = scale_x
    quality["scale_y"] = scale_y
    quality["rotation_deg"] = 0.0
    quality["shear_forbidden"] = True
    return matrix, quality


def edge_image(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foreground = (gray > 18).astype(np.uint8) * 255
    edges = cv2.Canny(gray, 40, 120)
    return cv2.bitwise_and(edges, foreground)


def estimate_edge_template_affine_relaxed(template: np.ndarray, route: np.ndarray) -> tuple[np.ndarray, dict]:
    route_edges_full = cv2.dilate(edge_image(route), np.ones((3, 3), np.uint8), iterations=1)
    template_edges = edge_image(template)
    coarse_factor = 0.35 if max(route.shape[:2]) > 1800 else 0.65
    route_edges = cv2.resize(
        route_edges_full,
        (max(1, int(round(route.shape[1] * coarse_factor))), max(1, int(round(route.shape[0] * coarse_factor)))),
        interpolation=cv2.INTER_AREA,
    )
    candidates: list[dict] = []
    for scale in np.linspace(0.28, 1.10, 83):
        width = max(10, int(round(template.shape[1] * float(scale))))
        height = max(10, int(round(template.shape[0] * float(scale))))
        coarse_width = max(5, int(round(width * coarse_factor)))
        coarse_height = max(5, int(round(height * coarse_factor)))
        if coarse_width >= route_edges.shape[1] or coarse_height >= route_edges.shape[0]:
            continue
        resized = cv2.resize(template_edges, (coarse_width, coarse_height), interpolation=cv2.INTER_AREA)
        if int((resized > 0).sum()) < 40:
            continue
        response = cv2.matchTemplate(route_edges, resized, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(response)
        x = int(round(location[0] / coarse_factor))
        y = int(round(location[1] / coarse_factor))
        candidates.append({"scale": float(scale), "coarse_score": float(score), "location": (x, y), "size": (width, height)})
    if not candidates:
        raise RuntimeError("edge template fallback found no coarse candidates")

    best: dict | None = None
    for candidate in sorted(candidates, key=lambda item: float(item["coarse_score"]), reverse=True)[:10]:
        scale = float(candidate["scale"])
        width, height = (int(value) for value in candidate["size"])
        resized_full = cv2.resize(template_edges, (width, height), interpolation=cv2.INTER_AREA)
        if width >= route_edges_full.shape[1] or height >= route_edges_full.shape[0]:
            continue
        x, y = (int(value) for value in candidate["location"])
        margin = 36
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(route_edges_full.shape[1], x + width + margin)
        y1 = min(route_edges_full.shape[0], y + height + margin)
        search = route_edges_full[y0:y1, x0:x1]
        if search.shape[1] < width or search.shape[0] < height:
            continue
        response = cv2.matchTemplate(search, resized_full, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(response)
        refined = {
            "scale": scale,
            "score": float(score),
            "coarse_score": float(candidate["coarse_score"]),
            "location": (x0 + location[0], y0 + location[1]),
            "size": (width, height),
        }
        if best is None or float(refined["score"]) > float(best["score"]):
            best = refined
    if best is None or float(best["score"]) < 0.085:
        raise RuntimeError(f"edge template fallback failed: {best}")
    x, y = best["location"]
    scale = float(best["scale"])
    matrix = np.asarray([[scale, 0.0, float(x)], [0.0, scale, float(y)]], dtype=np.float32)
    return matrix, {
        "fit_method": "edge_template_match_relaxed_no_rotation_no_shear",
        "edge_match_score": float(best["score"]),
        "coarse_edge_match_score": float(best.get("coarse_score", 0.0)),
        "scale": scale,
        "median_residual_px": 0.0,
        "p95_residual_px": 0.0,
        "good_matches": 0,
        "inliers": 0,
    }


def make_overlay(route: np.ndarray, rebuilt: np.ndarray) -> np.ndarray:
    route_gray = cv2.cvtColor(route, cv2.COLOR_BGR2GRAY)
    rebuilt_gray = cv2.cvtColor(rebuilt, cv2.COLOR_BGR2GRAY)
    route_edges = cv2.Canny(route_gray, 40, 120)
    rebuilt_edges = cv2.Canny(rebuilt_gray, 40, 120)
    overlay = rebuilt.copy()
    overlay[route_edges > 0] = (0, 0, 255)
    overlay[rebuilt_edges > 0] = (0, 255, 255)
    return overlay


def rebuild_one(route_set: RouteSet, layout: int) -> dict:
    route_path = image_path_by_stem(route_set.source_dir, f"nightmare_{layout}")
    if route_path is None:
        raise RuntimeError(f"missing source route {route_set.name} layout {layout}")
    route = imread_unicode(route_path)
    if route is None:
        raise RuntimeError(f"cannot read route: {route_path}")

    canvas = np.zeros_like(route)
    mask = source_annotation_mask(route, route_set)  # type: ignore[arg-type]
    records: dict[str, dict] = {}
    for floor in FLOORS:
        map_id = f"nightmare_{layout:02d}_{floor}"
        clean_path = template_path(layout, floor)
        template = imread_unicode(clean_path)
        if template is None:
            raise RuntimeError(f"cannot read template: {clean_path}")
        try:
            matrix, quality = estimate_no_shear_placement(template, route, route_set)
        except Exception as error:
            raise RuntimeError(f"failed to place {map_id} on {route_set.name} layout {layout}: {error}") from error
        place_template(canvas, template, matrix, None)
        records[map_id] = {
            "template_image": str(clean_path),
            "canvas_matrix": matrix.astype(float).tolist(),
            "registration_quality": quality,
            "placement_kind": "axis_aligned_clean_template_canvas_placement_no_rotation_no_shear",
        }

    canvas[mask > 0] = route[mask > 0]
    debug_dir = ensure_dir(DEBUG_ROOT / route_set.name / f"map_{layout:02d}")
    rebuilt_path = debug_dir / f"{layout}_rebuilt_clean_geometry.png"
    mask_path = debug_dir / "semantic_annotation_mask.png"
    overlay_path = debug_dir / "source_edges_red_rebuilt_edges_yellow.png"
    manifest_path = debug_dir / "rebuild_manifest.json"
    imwrite_unicode(rebuilt_path, canvas)
    imwrite_unicode(mask_path, mask)
    imwrite_unicode(overlay_path, make_overlay(route, canvas))
    manifest = {
        "version": 1,
        "layout": f"nightmare_{layout:02d}",
        "route_set": route_set.name,
        "source_route": str(route_path),
        "rebuilt_route": str(rebuilt_path),
        "semantic_mask": str(mask_path),
        "edge_overlay": str(overlay_path),
        "method": "clean-template structural replacement; axis-aligned scale/translation only; source route annotations restored",
        "floors": records,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def make_contact_sheet(items: list[dict]) -> Path:
    thumbs: list[np.ndarray] = []
    labels: list[str] = []
    for item in items:
        image = imread_unicode(Path(item["rebuilt_route"]))
        if image is None:
            continue
        thumb_width = 360
        thumb_height = max(1, int(round(image.shape[0] * thumb_width / image.shape[1])))
        thumb = cv2.resize(image, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
        thumbs.append(thumb)
        labels.append(f"{item['route_set']} {item['layout']}")
    if not thumbs:
        raise RuntimeError("no rebuilt images for contact sheet")
    label_height = 30
    columns = 3
    cell_w = max(thumb.shape[1] for thumb in thumbs)
    cell_h = max(thumb.shape[0] for thumb in thumbs) + label_height
    rows = int(math.ceil(len(thumbs) / columns))
    sheet = np.zeros((rows * cell_h, columns * cell_w, 3), dtype=np.uint8)
    for index, (thumb, label) in enumerate(zip(thumbs, labels)):
        row, col = divmod(index, columns)
        x = col * cell_w
        y = row * cell_h
        sheet[y + label_height : y + label_height + thumb.shape[0], x : x + thumb.shape[1]] = thumb
        cv2.putText(sheet, label, (x + 10, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 220, 220), 2, cv2.LINE_AA)
    path = DEBUG_ROOT / "nightmare_19_21_rebuilt_contact_sheet.png"
    imwrite_unicode(path, sheet)
    return path


def main() -> int:
    ensure_dir(DEBUG_ROOT)
    manifests: list[dict] = []
    for route_set in ROUTE_SETS:
        for layout in LAYOUTS:
            result = rebuild_one(route_set, layout)
            manifests.append(result)
            print(json.dumps({"rebuilt": result["rebuilt_route"], "route_set": route_set.name, "layout": layout}, ensure_ascii=False), flush=True)
    contact_sheet = make_contact_sheet(manifests)
    payload = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_root": str(UPDATE_ROOT),
        "method": "Nightmare 19-21 route reconstruction on clean templates without rotation or shear",
        "contact_sheet": str(contact_sheet),
        "routes": manifests,
    }
    manifest_path = DEBUG_ROOT / "rebuild_all_manifest.json"
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed": len(manifests), "manifest": str(manifest_path), "contact_sheet": str(contact_sheet)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
