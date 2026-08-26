"""Rebuild Nightmare Zhanshi layout 01 on clean-template geometry for review."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import ensure_dir, imread_unicode, imwrite_unicode


ROUTE_DIR = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\route\zhanshi")
AFFINES_PATH = ROOT / "config" / "nightmare_zhanshi_route_map_affines.json"
OUTPUT_ROOT = ROOT / "assets" / "debug" / "nightmare_zhanshi_rebuild"
FLOORS = ("b1", "1st", "2nd")


def structural_mask(image: np.ndarray) -> np.ndarray:
    return (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) > 12).astype(np.uint8) * 255


def annotation_mask(route: np.ndarray) -> np.ndarray:
    """Keep guide colours and compact labels while excluding the old map geometry."""
    hsv = cv2.cvtColor(route, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    # These thresholds intentionally exclude the muted brown/red room fills.
    red = ((hue <= 10) | (hue >= 170)) & (saturation >= 175) & (value >= 185)
    yellow = (hue >= 17) & (hue <= 43) & (saturation >= 165) & (value >= 195)
    green = (hue >= 38) & (hue <= 95) & (saturation >= 145) & (value >= 135)
    cyan = (hue >= 78) & (hue <= 108) & (saturation >= 145) & (value >= 135)
    purple = (hue >= 120) & (hue <= 169) & (saturation >= 150) & (value >= 120)
    coloured = red | yellow | green | cyan | purple
    white_raw = ((saturation < 70) & (value > 170)).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white_raw, 8)
    white = np.zeros_like(white_raw)
    for index in range(1, count):
        _x, _y, width, height, area = (int(item) for item in stats[index])
        if area < 10 or width > 220 or height > 120:
            continue
        if max(width, height) / max(1, min(width, height)) > 11:
            continue
        white[labels == index] = 255
    return ((coloured | (white > 0)).astype(np.uint8) * 255)


def image_path_by_stem(directory: Path, stem: str) -> Path | None:
    for extension in (".jpg", ".png", ".jpeg"):
        candidate = directory / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    return None


def piecewise_matrix_at_y(piecewise: dict, y: float) -> np.ndarray:
    upper = np.asarray(piecewise.get("upper_matrix"), dtype=np.float32)
    lower = np.asarray(piecewise.get("lower_matrix"), dtype=np.float32)
    blend = piecewise.get("source_y_blend")
    if upper.shape != (2, 3) or lower.shape != (2, 3) or not isinstance(blend, list) or len(blend) < 2:
        raise RuntimeError("invalid vertical piecewise matrix")
    start, end = float(blend[0]), float(blend[1])
    weight = 0.0 if y <= start else 1.0 if y >= end else (y - start) / max(1e-6, end - start)
    return upper * (1.0 - weight) + lower * weight


def place_template(
    canvas: np.ndarray,
    template: np.ndarray,
    matrix: np.ndarray,
    piecewise: object,
) -> None:
    """Composite only non-black template structure, including vertical blends."""
    template_mask = structural_mask(template)
    height, width = template.shape[:2]
    if not isinstance(piecewise, dict):
        warped = cv2.warpAffine(template, matrix, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(template_mask, matrix, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_NEAREST)
        canvas[mask > 0] = warped[mask > 0]
        return
    for y0 in range(0, height, 6):
        y1 = min(height, y0 + 6)
        local = piecewise_matrix_at_y(piecewise, (y0 + y1) / 2.0).copy()
        local[:, 2] += local[:, 1] * y0
        warped = cv2.warpAffine(template[y0:y1], local, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(template_mask[y0:y1], local, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_NEAREST)
        canvas[mask > 0] = warped[mask > 0]


def rebuild_layout(layout: int, maps: dict) -> dict:
    route_path = image_path_by_stem(ROUTE_DIR, str(layout))
    if route_path is None:
        raise RuntimeError(f"missing Zhanshi route image: {layout}")
    route = imread_unicode(route_path)
    if route is None:
        raise RuntimeError(f"cannot read source route: {route_path}")
    # Each floor is an alpha-like structural layer.  Starting from black avoids
    # one template's black canvas erasing another floor at an overlapping area.
    canvas = np.zeros_like(route)
    semantics = annotation_mask(route)
    placements: dict[str, dict] = {}
    for floor in FLOORS:
        map_id = f"nightmare_{layout:02d}_{floor}"
        record = maps.get(map_id)
        if not isinstance(record, dict):
            raise RuntimeError(f"missing affine record: {map_id}")
        template_path = Path(str(record["template_image"]))
        template = imread_unicode(template_path)
        matrix = np.asarray(record.get("matrix"), dtype=np.float32)
        if template is None or matrix.shape != (2, 3):
            raise RuntimeError(f"invalid template or matrix for {map_id}")
        piecewise = record.get("piecewise")
        place_template(canvas, template, matrix, piecewise)
        placements[map_id] = {
            "template_image": str(template_path),
            "canvas_matrix": matrix.astype(float).tolist(),
            "placement_kind": "vertical_piecewise_clean_template_canvas_placement" if isinstance(piecewise, dict) else "fixed_clean_template_canvas_placement",
        }
    canvas[semantics > 0] = route[semantics > 0]
    output_dir = OUTPUT_ROOT / f"map_{layout:02d}"
    ensure_dir(output_dir)
    output = output_dir / f"{layout}_rebuilt_clean_geometry.png"
    mask_path = output_dir / "semantic_annotation_mask.png"
    manifest = output_dir / "rebuild_manifest.json"
    imwrite_unicode(output, canvas)
    imwrite_unicode(mask_path, semantics)
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "layout": f"nightmare_{layout:02d}",
                "source_route": str(route_path),
                "output_route": str(output),
                "method": "clean-template structural replacement plus Zhanshi semantic annotation reconstruction",
                "placements": placements,
                "annotation_channels": ["red/cyan/purple route guides", "yellow numbering and star marks", "green entrance labels", "compact white labels"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"route": str(output), "mask": str(mask_path), "manifest": str(manifest)}


def main() -> int:
    payload = json.loads(AFFINES_PATH.read_text(encoding="utf-8-sig"))
    maps = payload.get("maps") if isinstance(payload, dict) else None
    if not isinstance(maps, dict):
        raise RuntimeError("Zhanshi affine configuration has no maps")
    results = []
    for layout in range(1, 14):
        result = rebuild_layout(layout, maps)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))
    ensure_dir(OUTPUT_ROOT)
    manifest = OUTPUT_ROOT / "rebuild_all_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "method": "clean-template structural replacement plus Zhanshi semantic annotation reconstruction",
                "layouts": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"completed": len(results), "manifest": str(manifest)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
