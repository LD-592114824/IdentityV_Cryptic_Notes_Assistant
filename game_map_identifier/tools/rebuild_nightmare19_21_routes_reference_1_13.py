"""Rebuild Nightmare 19-21 routes using the reviewed 1-13 workflow.

The source route sheet is a three-floor canvas.  The clean floor templates are
placed back onto that canvas with reviewed scale/translation matrices, while
the source is used only for route semantics.  This deliberately keeps the
route-sheet canvas and floor arrangement, but replaces the old map artwork with
the clean template structure.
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
from rebuild_nightmare_zhanshi_map01 import annotation_mask, place_template, structural_mask
from remove_zhanshi_route_titles import find_title_box
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


UPDATE_ROOT = Path(r"C:\Users\LD\Desktop\09.19噩梦更新")
TEMPLATE_ROOT = UPDATE_ROOT / "干净模板底图"
OUTPUT_ROOT = UPDATE_ROOT / "重建路线图_参照1-13经验"
DEBUG_ROOT = ROOT / "assets" / "debug" / "nightmare_19_21_rebuild_reference_1_13"
PLACEMENT_SOURCE = UPDATE_ROOT / "重建路线图_不改变模板结构" / "验收总览" / "rebuild_all_manifest.json"
LAYOUTS = range(19, 22)
FLOORS = ("2nd", "1st", "b1")


@dataclass(frozen=True)
class RouteSet:
    name: str
    annotation_kind: str
    source_dir: Path
    output_parts: tuple[str, ...]
    background_mode: str


ROUTE_SETS = (
    RouteSet("zhanshi_fast", "zhanshi", UPDATE_ROOT / "展十" / "速刷版", ("展十", "速刷版"), "black"),
    RouteSet("zhanshi_full_coffin", "zhanshi", UPDATE_ROOT / "展十" / "全棺版", ("展十", "全棺版"), "black"),
    RouteSet("lianghapi", "lianghapi", UPDATE_ROOT / "凉哈皮", ("凉哈皮",), "source"),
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


def load_placements() -> dict[tuple[str, int, str], dict]:
    """Load the reviewed 19-21 floor placements from the prior calibration pass."""
    if not PLACEMENT_SOURCE.is_file():
        raise RuntimeError(f"missing placement manifest: {PLACEMENT_SOURCE}")
    payload = json.loads(PLACEMENT_SOURCE.read_text(encoding="utf-8-sig"))
    placements: dict[tuple[str, int, str], dict] = {}
    for item in payload.get("routes", []):
        route_set = str(item.get("route_set"))
        layout_text = str(item.get("layout", ""))
        try:
            layout = int(layout_text.rsplit("_", 1)[-1])
        except ValueError as error:
            raise RuntimeError(f"invalid layout in placement manifest: {layout_text}") from error
        for floor, record in (item.get("floors") or {}).items():
            matrix = np.asarray(record.get("template_to_source_route_matrix"), dtype=np.float32)
            if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
                raise RuntimeError(f"invalid placement matrix: {route_set} {layout} {floor}")
            if abs(float(matrix[0, 1])) > 1e-6 or abs(float(matrix[1, 0])) > 1e-6:
                raise RuntimeError(f"placement contains rotation/shear: {route_set} {layout} {floor}")
            if float(matrix[0, 0]) <= 0 or float(matrix[1, 1]) <= 0:
                raise RuntimeError(f"placement scale is invalid: {route_set} {layout} {floor}")
            placements[(route_set, layout, str(floor))] = {
                "matrix": matrix,
                "source_quality": record.get("quality", {}),
                "placement_source": str(PLACEMENT_SOURCE),
            }
    missing = [
        (route_set.name, layout, floor)
        for route_set in ROUTE_SETS
        for layout in LAYOUTS
        for floor in FLOORS
        if (route_set.name, layout, floor) not in placements
    ]
    if missing:
        raise RuntimeError(f"missing floor placements: {missing}")
    return placements


def make_annotation_mask(route: np.ndarray, route_set: RouteSet) -> np.ndarray:
    if route_set.annotation_kind == "lianghapi":
        return semantic_annotation_mask(route)
    mask = annotation_mask(route)
    try:
        x0, y0, x1, y1 = find_title_box(route)
        mask[y0:y1, x0:x1] = 0
    except RuntimeError:
        pass
    return mask


def transformed_corners(template: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    height, width = template.shape[:2]
    corners = np.float32([[[0.0, 0.0], [float(width), 0.0], [float(width), float(height)], [0.0, float(height)]]])
    return cv2.transform(corners, matrix).reshape(-1, 2)


def make_canvas(route: np.ndarray, route_set: RouteSet) -> np.ndarray:
    if route_set.background_mode == "black":
        return np.zeros_like(route)
    return route.copy()


def clear_old_floor_artwork(canvas: np.ndarray, route: np.ndarray, template: np.ndarray, matrix: np.ndarray) -> None:
    """Clear only the old artwork footprint, never a full canvas-sized black layer."""
    polygon = np.rint(transformed_corners(template, matrix)).astype(np.int32).reshape(-1, 1, 2)
    background = tuple(int(value) for value in route[0, 0])
    cv2.fillPoly(canvas, [polygon], background)


def draw_floor_preview(route: np.ndarray, template: np.ndarray, matrix: np.ndarray, floor: str) -> np.ndarray:
    preview = route.copy()
    warped = cv2.warpAffine(template, matrix, (route.shape[1], route.shape[0]), flags=cv2.INTER_LINEAR)
    warped_mask = cv2.warpAffine(structural_mask(template), matrix, (route.shape[1], route.shape[0]), flags=cv2.INTER_NEAREST)
    tint = {"2nd": (255, 0, 255), "1st": (0, 255, 0), "b1": (255, 255, 0)}[floor]
    active = warped_mask > 0
    preview[active] = cv2.addWeighted(preview[active], 0.5, np.full_like(preview[active], tint), 0.5, 0)
    corners = np.rint(transformed_corners(template, matrix)).astype(np.int32)
    cv2.polylines(preview, [corners.reshape(-1, 1, 2)], True, tint, 8, cv2.LINE_AA)
    x, y = int(corners[:, 0].min()), int(corners[:, 1].min())
    cv2.putText(preview, floor, (max(8, x + 16), max(52, y + 64)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, tint, 6, cv2.LINE_AA)
    return preview


def rebuild_one(route_set: RouteSet, layout: int, placements: dict[tuple[str, int, str], dict]) -> dict:
    route_path = image_path_by_stem(route_set.source_dir, f"nightmare_{layout}")
    if route_path is None:
        raise RuntimeError(f"missing route image: {route_set.name} nightmare_{layout}")
    route = imread_unicode(route_path)
    if route is None:
        raise RuntimeError(f"cannot read route image: {route_path}")

    canvas = make_canvas(route, route_set)
    semantics = make_annotation_mask(route, route_set)
    floor_records: dict[str, dict] = {}
    previews: list[np.ndarray] = []

    for floor in FLOORS:
        template_file = template_path(layout, floor)
        template = imread_unicode(template_file)
        if template is None:
            raise RuntimeError(f"cannot read template: {template_file}")
        placement = placements[(route_set.name, layout, floor)]
        matrix = np.asarray(placement["matrix"], dtype=np.float32)
        clear_old_floor_artwork(canvas, route, template, matrix) if route_set.background_mode == "source" else None
        place_template(canvas, template, matrix, None)
        previews.append(draw_floor_preview(route, template, matrix, floor))
        floor_records[floor] = {
            "template_image": str(template_file),
            "template_to_source_route_matrix": matrix.astype(float).tolist(),
            "source_quality": placement["source_quality"],
            "placement_kind": "clean_template_structure_on_original_three_floor_route_canvas",
        }

    canvas[semantics > 0] = route[semantics > 0]

    output_dir = ensure_dir(OUTPUT_ROOT.joinpath(*route_set.output_parts))
    debug_dir = ensure_dir(DEBUG_ROOT / route_set.name / f"nightmare_{layout:02d}")
    output_path = output_dir / f"nightmare_{layout:02d}.png"
    debug_path = debug_dir / f"nightmare_{layout:02d}_rebuilt.png"
    mask_path = debug_dir / "semantic_annotation_mask.png"
    placement_preview_path = debug_dir / "floor_placement_preview.png"
    manifest_path = debug_dir / "rebuild_manifest.json"

    imwrite_unicode(output_path, canvas)
    imwrite_unicode(debug_path, canvas)
    imwrite_unicode(mask_path, semantics)
    preview = previews[0]
    for item in previews[1:]:
        preview = cv2.addWeighted(preview, 0.5, item, 0.5, 0)
    imwrite_unicode(placement_preview_path, preview)
    manifest = {
        "version": 2,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "layout": f"nightmare_{layout:02d}",
        "route_set": route_set.name,
        "source_route": str(route_path),
        "output_route": str(output_path),
        "method": "reference_nightmare_01_13_full_three_floor_canvas_rebuild",
        "description": "Replace old floor artwork with clean templates on the original combined route canvas, then restore route semantics.",
        "placements": floor_records,
        "semantic_mask": str(mask_path),
        "placement_preview": str(placement_preview_path),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "route_set": route_set.name,
        "layout": f"nightmare_{layout:02d}",
        "source_route": str(route_path),
        "output_route": str(output_path),
        "debug_route": str(debug_path),
        "placement_preview": str(placement_preview_path),
        "manifest": str(manifest_path),
        "floors": floor_records,
    }


def make_contact_sheet(items: list[dict]) -> Path:
    thumbs: list[np.ndarray] = []
    labels: list[str] = []
    for item in items:
        image = imread_unicode(Path(item["output_route"]))
        if image is None:
            continue
        width = 520
        height = max(1, int(round(image.shape[0] * width / image.shape[1])))
        thumbs.append(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))
        labels.append(f"{item['route_set']} {item['layout']}")
    if not thumbs:
        raise RuntimeError("no rebuilt images for contact sheet")
    columns = 3
    label_height = 42
    cell_width = max(image.shape[1] for image in thumbs)
    cell_height = max(image.shape[0] for image in thumbs) + label_height
    rows = int(math.ceil(len(thumbs) / columns))
    sheet = np.zeros((rows * cell_height, columns * cell_width, 3), dtype=np.uint8)
    for index, (thumb, label) in enumerate(zip(thumbs, labels)):
        row, column = divmod(index, columns)
        x, y = column * cell_width, row * cell_height
        cv2.putText(sheet, label, (x + 8, y + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2, cv2.LINE_AA)
        sheet[y + label_height : y + label_height + thumb.shape[0], x : x + thumb.shape[1]] = thumb
    path = OUTPUT_ROOT / "验收总览" / "nightmare_19_21_reference_1_13_contact_sheet.png"
    ensure_dir(path.parent)
    imwrite_unicode(path, sheet)
    return path


def main() -> int:
    ensure_dir(OUTPUT_ROOT)
    ensure_dir(DEBUG_ROOT)
    placements = load_placements()
    results: list[dict] = []
    for route_set in ROUTE_SETS:
        for layout in LAYOUTS:
            result = rebuild_one(route_set, layout, placements)
            results.append(result)
            print(json.dumps({"rebuilt": result["output_route"], "route_set": route_set.name, "layout": layout}, ensure_ascii=False), flush=True)
    contact_sheet = make_contact_sheet(results)
    manifest = {
        "version": 2,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "reference_nightmare_01_13_full_three_floor_canvas_rebuild",
        "placement_source": str(PLACEMENT_SOURCE),
        "source_root": str(UPDATE_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "debug_root": str(DEBUG_ROOT),
        "contact_sheet": str(contact_sheet),
        "routes": results,
    }
    manifest_path = OUTPUT_ROOT / "验收总览" / "rebuild_all_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed": len(results), "contact_sheet": str(contact_sheet), "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
