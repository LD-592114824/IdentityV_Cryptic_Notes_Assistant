"""Redraw Nightmare 19-21 route semantics on clean template images.

This is intentionally different from replacing structure inside the original
route sheet.  The clean template remains the base image; only route annotations
from each source route sheet are transferred onto that template coordinate
space.  Combined preview sheets arrange the resulting clean-template images
without resizing the template artwork.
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
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


UPDATE_ROOT = Path(r"C:\Users\LD\Desktop\09.19噩梦更新")
TEMPLATE_ROOT = UPDATE_ROOT / "干净模板底图"
OUTPUT_ROOT = UPDATE_ROOT / "重建路线图_不改变模板结构"
DEBUG_ROOT = ROOT / "assets" / "debug" / "nightmare_19_21_route_redraw_on_clean_templates"
MANUAL_REDRAW_AFFINES_PATH = ROOT / "assets" / "calibration" / "nightmare_19_21_route_redraw_structure_affines.json"
LAYOUTS = range(19, 22)
FLOORS = ("2nd", "1st", "b1")


@dataclass(frozen=True)
class RouteSet:
    name: str
    annotation_kind: str
    source_dir: Path
    output_parts: tuple[str, ...]
    scale_min: float
    scale_max: float
    coarse_factor: float


ROUTE_SETS = (
    RouteSet("zhanshi_fast", "zhanshi", UPDATE_ROOT / "展十" / "速刷版", ("展十", "速刷版"), 0.70, 2.25, 0.24),
    RouteSet("zhanshi_full_coffin", "zhanshi", UPDATE_ROOT / "展十" / "全棺版", ("展十", "全棺版"), 0.70, 2.25, 0.24),
    RouteSet("lianghapi", "lianghapi", UPDATE_ROOT / "凉哈皮", ("凉哈皮",), 0.45, 0.90, 0.55),
)


def template_path(layout: int, floor: str) -> Path:
    path = TEMPLATE_ROOT / f"nightmare_{layout}_{floor}.png"
    if not path.is_file():
        raise RuntimeError(f"missing clean template: {path}")
    return path


def load_manual_redraw_affines() -> dict[str, dict[str, dict]]:
    if not MANUAL_REDRAW_AFFINES_PATH.is_file():
        return {}
    payload = json.loads(MANUAL_REDRAW_AFFINES_PATH.read_text(encoding="utf-8-sig"))
    maps = payload.get("maps") if isinstance(payload, dict) else None
    return maps if isinstance(maps, dict) else {}


def manual_template_to_route_matrix(
    manual_affines: dict[str, dict[str, dict]],
    route_set: RouteSet,
    layout: int,
    floor: str,
    template_file: Path,
    route_file: Path,
) -> tuple[np.ndarray, dict] | None:
    version_records = manual_affines.get(route_set.name)
    if not isinstance(version_records, dict):
        return None
    map_id = f"nightmare_{layout:02d}_{floor}"
    record = version_records.get(map_id)
    if not isinstance(record, dict):
        return None
    if Path(str(record.get("template_image", ""))) != template_file:
        return None
    if Path(str(record.get("route_image", ""))) != route_file:
        return None
    matrix = np.asarray(record.get("matrix"), dtype=np.float32)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        return None
    return matrix, {
        "fit_method": "manual_visual_approval_route_redraw_structure_registration",
        "source": str(MANUAL_REDRAW_AFFINES_PATH),
        "approved_at": record.get("approved_at"),
        "source_record": record.get("source_record"),
        "template_points": len(record.get("template_points") or []),
        "route_points": len(record.get("route_points") or []),
        "regions": len(record.get("regions") or []),
    }


def edge_image(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foreground = (gray > 18).astype(np.uint8) * 255
    edges = cv2.Canny(gray, 40, 120)
    return cv2.bitwise_and(edges, foreground)


def fit_template_to_route(template: np.ndarray, route: np.ndarray, route_set: RouteSet) -> tuple[np.ndarray, dict]:
    route_edges_full = cv2.dilate(edge_image(route), np.ones((3, 3), np.uint8), iterations=1)
    template_edges = edge_image(template)
    factor = route_set.coarse_factor
    route_edges = cv2.resize(
        route_edges_full,
        (max(1, int(round(route.shape[1] * factor))), max(1, int(round(route.shape[0] * factor)))),
        interpolation=cv2.INTER_AREA,
    )
    candidates: list[dict] = []
    for scale in np.linspace(route_set.scale_min, route_set.scale_max, 96):
        width = max(10, int(round(template.shape[1] * float(scale))))
        height = max(10, int(round(template.shape[0] * float(scale))))
        coarse_width = max(5, int(round(width * factor)))
        coarse_height = max(5, int(round(height * factor)))
        if coarse_width >= route_edges.shape[1] or coarse_height >= route_edges.shape[0]:
            continue
        resized = cv2.resize(template_edges, (coarse_width, coarse_height), interpolation=cv2.INTER_AREA)
        if int((resized > 0).sum()) < 50:
            continue
        response = cv2.matchTemplate(route_edges, resized, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(response)
        candidates.append(
            {
                "scale": float(scale),
                "coarse_score": float(score),
                "location": (int(round(location[0] / factor)), int(round(location[1] / factor))),
                "size": (width, height),
            }
        )
    if not candidates:
        raise RuntimeError("no edge candidates")

    best: dict | None = None
    for candidate in sorted(candidates, key=lambda item: float(item["coarse_score"]), reverse=True)[:14]:
        scale = float(candidate["scale"])
        width, height = (int(value) for value in candidate["size"])
        resized_full = cv2.resize(template_edges, (width, height), interpolation=cv2.INTER_AREA)
        if width >= route_edges_full.shape[1] or height >= route_edges_full.shape[0]:
            continue
        x, y = (int(value) for value in candidate["location"])
        margin = 90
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
    if best is None:
        raise RuntimeError("no refined edge candidate")
    scale = float(best["scale"])
    x, y = (float(value) for value in best["location"])
    matrix = np.asarray([[scale, 0.0, x], [0.0, scale, y]], dtype=np.float32)
    return matrix, {
        "fit_method": "edge_match_axis_aligned_scale_translation_for_annotation_transfer",
        "scale": scale,
        "route_location": [x, y],
        "edge_match_score": float(best["score"]),
        "coarse_edge_match_score": float(best["coarse_score"]),
        "rotation_deg": 0.0,
        "shear": 0.0,
    }


def transfer_annotations(route: np.ndarray, template: np.ndarray, template_to_route: np.ndarray, route_set: RouteSet) -> tuple[np.ndarray, np.ndarray]:
    mask = source_annotation_mask(route, route_set)  # type: ignore[arg-type]
    # A combined route sheet contains annotations for all floors. Keep only
    # annotations belonging to the current clean-template footprint before
    # mapping them back. This prevents routes from another floor being painted
    # onto this floor merely because the source canvas overlaps.
    template_structure = (cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) > 12).astype(np.uint8) * 255
    route_structure = cv2.warpAffine(
        template_structure,
        template_to_route,
        (route.shape[1], route.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    scale = max(
        0.25,
        float(math.hypot(float(template_to_route[0, 0]), float(template_to_route[1, 0]))),
    )
    margin_iterations = max(8, min(70, int(round(34.0 * scale))))
    footprint = cv2.dilate(route_structure, np.ones((3, 3), np.uint8), iterations=margin_iterations)
    mask = cv2.bitwise_and(mask, footprint)
    annotation = np.zeros_like(route)
    annotation[mask > 0] = route[mask > 0]
    route_to_template = cv2.invertAffineTransform(template_to_route)
    width, height = template.shape[1], template.shape[0]
    warped_annotation = cv2.warpAffine(
        annotation,
        route_to_template,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpAffine(
        mask,
        route_to_template,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # Thicken transferred guide lines slightly so the semantic route remains
    # visible after coordinate transfer, while keeping the clean structure as-is.
    visible = warped_mask > 0
    output = template.copy()
    output[visible] = warped_annotation[visible]
    return output, warped_mask


def label_strip(width: int, text: str) -> np.ndarray:
    strip = np.zeros((46, width, 3), dtype=np.uint8)
    cv2.putText(strip, text, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (235, 235, 235), 2, cv2.LINE_AA)
    return strip


def compose_combined(per_floor: dict[str, np.ndarray], route_set: RouteSet, layout: int) -> np.ndarray:
    gap = 42
    if route_set.name == "lianghapi":
        width = max(image.shape[1] for image in per_floor.values())
        rows: list[np.ndarray] = []
        for floor in FLOORS:
            image = per_floor[floor]
            canvas = np.zeros((image.shape[0], width, 3), dtype=np.uint8)
            x = (width - image.shape[1]) // 2
            canvas[:, x : x + image.shape[1]] = image
            rows.append(label_strip(width, f"nightmare_{layout:02d} {floor}"))
            rows.append(canvas)
            rows.append(np.zeros((gap, width, 3), dtype=np.uint8))
        return np.vstack(rows[:-1])

    # Zhanshi-style overview: 1st and 2nd on the top row, b1 below.  No floor
    # artwork is resized; only the empty overview canvas changes size.
    top_width = per_floor["1st"].shape[1] + gap + per_floor["2nd"].shape[1]
    bottom_width = per_floor["b1"].shape[1]
    width = max(top_width, bottom_width)
    top_height = max(per_floor["1st"].shape[0], per_floor["2nd"].shape[0])
    height = 46 + top_height + gap + 46 + per_floor["b1"].shape[0]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[0:46, 0:width] = label_strip(width, f"nightmare_{layout:02d} 1st / 2nd")
    x = 0
    y = 46
    canvas[y : y + per_floor["1st"].shape[0], x : x + per_floor["1st"].shape[1]] = per_floor["1st"]
    x = per_floor["1st"].shape[1] + gap
    canvas[y : y + per_floor["2nd"].shape[0], x : x + per_floor["2nd"].shape[1]] = per_floor["2nd"]
    y = 46 + top_height + gap
    canvas[y : y + 46, 0:width] = label_strip(width, f"nightmare_{layout:02d} b1")
    y += 46
    x = (width - per_floor["b1"].shape[1]) // 2
    canvas[y : y + per_floor["b1"].shape[0], x : x + per_floor["b1"].shape[1]] = per_floor["b1"]
    return canvas


def rebuild_one(route_set: RouteSet, layout: int, manual_affines: dict[str, dict[str, dict]]) -> dict:
    route_path = image_path_by_stem(route_set.source_dir, f"nightmare_{layout}")
    if route_path is None:
        raise RuntimeError(f"missing route sheet: {route_set.name} nightmare_{layout}")
    route = imread_unicode(route_path)
    if route is None:
        raise RuntimeError(f"cannot read route sheet: {route_path}")
    per_floor: dict[str, np.ndarray] = {}
    records: dict[str, dict] = {}
    floor_dir = ensure_dir(DEBUG_ROOT / route_set.name / f"nightmare_{layout:02d}" / "floors")
    output_dir = ensure_dir(OUTPUT_ROOT.joinpath(*route_set.output_parts))
    for floor in FLOORS:
        clean_path = template_path(layout, floor)
        template = imread_unicode(clean_path)
        if template is None:
            raise RuntimeError(f"cannot read template nightmare_{layout}_{floor}")
        manual = manual_template_to_route_matrix(manual_affines, route_set, layout, floor, clean_path, route_path)
        if manual is None:
            matrix, quality = fit_template_to_route(template, route, route_set)
        else:
            matrix, quality = manual
        redrawn, mask = transfer_annotations(route, template, matrix, route_set)
        per_floor[floor] = redrawn
        floor_output = floor_dir / f"nightmare_{layout:02d}_{floor}.png"
        mask_output = floor_dir / f"nightmare_{layout:02d}_{floor}_annotation_mask.png"
        imwrite_unicode(floor_output, redrawn)
        imwrite_unicode(mask_output, mask)
        records[floor] = {
            "floor_output": str(floor_output),
            "mask_output": str(mask_output),
            "template_image": str(clean_path),
            "template_to_source_route_matrix": matrix.astype(float).tolist(),
            "quality": quality,
        }
    combined = compose_combined(per_floor, route_set, layout)
    combined_debug = ensure_dir(DEBUG_ROOT / route_set.name / f"nightmare_{layout:02d}") / f"nightmare_{layout:02d}_combined.png"
    combined_output = output_dir / f"nightmare_{layout:02d}.png"
    imwrite_unicode(combined_debug, combined)
    imwrite_unicode(combined_output, combined)
    return {
        "route_set": route_set.name,
        "layout": f"nightmare_{layout:02d}",
        "source_route": str(route_path),
        "combined_output": str(combined_output),
        "combined_debug": str(combined_debug),
        "floors": records,
    }


def make_contact_sheet(items: list[dict]) -> Path:
    thumbs: list[np.ndarray] = []
    labels: list[str] = []
    for item in items:
        image = imread_unicode(Path(item["combined_output"]))
        if image is None:
            continue
        thumb_width = 420
        thumb_height = max(1, int(round(image.shape[0] * thumb_width / image.shape[1])))
        thumb = cv2.resize(image, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
        thumbs.append(thumb)
        labels.append(f"{item['route_set']} {item['layout']}")
    columns = 3
    label_h = 34
    cell_w = max(thumb.shape[1] for thumb in thumbs)
    cell_h = max(thumb.shape[0] for thumb in thumbs) + label_h
    rows = int(math.ceil(len(thumbs) / columns))
    sheet = np.zeros((rows * cell_h, columns * cell_w, 3), dtype=np.uint8)
    for index, (thumb, label) in enumerate(zip(thumbs, labels)):
        row, col = divmod(index, columns)
        x = col * cell_w
        y = row * cell_h
        cv2.putText(sheet, label, (x + 8, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (230, 230, 230), 2, cv2.LINE_AA)
        sheet[y + label_h : y + label_h + thumb.shape[0], x : x + thumb.shape[1]] = thumb
    path = OUTPUT_ROOT / "验收总览" / "nightmare_19_21_route_redraw_contact_sheet.png"
    ensure_dir(path.parent)
    imwrite_unicode(path, sheet)
    return path


def main() -> int:
    ensure_dir(DEBUG_ROOT)
    ensure_dir(OUTPUT_ROOT)
    manual_affines = load_manual_redraw_affines()
    manifests: list[dict] = []
    for route_set in ROUTE_SETS:
        for layout in LAYOUTS:
            item = rebuild_one(route_set, layout, manual_affines)
            manifests.append(item)
            print(json.dumps({"redrawn": item["combined_output"], "route_set": route_set.name, "layout": layout}, ensure_ascii=False), flush=True)
    contact_sheet = make_contact_sheet(manifests)
    manifest = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "routes redrawn onto clean templates; clean template structure is never replaced by source route-sheet structure",
        "source_root": str(UPDATE_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "debug_root": str(DEBUG_ROOT),
        "contact_sheet": str(contact_sheet),
        "routes": manifests,
    }
    manifest_path = OUTPUT_ROOT / "验收总览" / "rebuild_all_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed": len(manifests), "manifest": str(manifest_path), "contact_sheet": str(contact_sheet)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
