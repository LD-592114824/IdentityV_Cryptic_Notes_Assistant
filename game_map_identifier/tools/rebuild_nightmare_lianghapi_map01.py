"""Rebuild Nightmare Lianghapi layout 01 directly on clean-template geometry.

The original combined route image is used only as an annotation reference.  Each
floor's structural layer is replaced by the current clean template, placed on
the combined canvas with its fixed layout transform.  Red routes and other
high-saturation semantic marks are retained as an independent annotation layer.
"""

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


ROUTE_DIR = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\route\lianghapi")
AFFINES_PATH = ROOT / "config" / "nightmare_lianghapi_route_map_affines.json"
OUTPUT_ROOT = ROOT / "assets" / "debug" / "nightmare_lianghapi_rebuild"
FLOORS = ("b1", "1st", "2nd")


def structural_mask(image: np.ndarray) -> np.ndarray:
    """Keep map structure while treating the clean template's black canvas as transparent."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return (gray > 12).astype(np.uint8) * 255


def semantic_annotation_mask(route: np.ndarray) -> np.ndarray:
    """Extract only route-guide colours; room fills and old geometry are excluded."""
    hsv = cv2.cvtColor(route, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    red = (((hue <= 8) | (hue >= 172)) & (saturation >= 115) & (value >= 115))
    yellow = ((hue >= 17) & (hue <= 43) & (saturation >= 105) & (value >= 190))
    green = ((hue >= 38) & (hue <= 92) & (saturation >= 100) & (value >= 115))
    blue = ((hue >= 88) & (hue <= 130) & (saturation >= 105) & (value >= 135))
    coloured = red | yellow | green | blue
    # Route sheets also contain white room names, start/end captions, and
    # compact guide icons.  Keep compact connected components while excluding
    # the long straight white edges belonging to the old structural drawing.
    white_raw = ((saturation < 65) & (value > 175)).astype(np.uint8) * 255
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(white_raw, 8)
    white = np.zeros_like(white_raw)
    for index in range(1, count):
        _x, _y, width, height, area = (int(value) for value in stats[index])
        if area < 10 or width > 180 or height > 90:
            continue
        if max(width, height) / max(1, min(width, height)) > 10:
            continue
        white[labels == index] = 255
    return ((coloured | (white > 0)).astype(np.uint8) * 255)


def map_template_path(record: dict) -> Path:
    value = record.get("template_image")
    if not isinstance(value, str):
        raise RuntimeError("affine record has no template_image")
    return Path(value)


def map_matrix(record: dict) -> np.ndarray:
    matrix = np.asarray(record.get("matrix"), dtype=np.float32)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise RuntimeError("affine record matrix is invalid")
    return matrix


def image_path_by_stem(directory: Path, stem: str) -> Path | None:
    for extension in (".png", ".jpg", ".jpeg"):
        candidate = directory / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    return None


def rebuild_layout(layout: int, maps: dict) -> dict:
    route_path = image_path_by_stem(ROUTE_DIR, str(layout))
    if route_path is None:
        raise RuntimeError(f"missing Lianghapi route image for layout {layout}")
    route = imread_unicode(route_path)
    if route is None:
        raise RuntimeError(f"cannot read source route image: {route_path}")
    canvas = route.copy()
    annotation_mask = semantic_annotation_mask(route)
    placements: dict[str, dict] = {}
    for floor in FLOORS:
        map_id = f"nightmare_{layout:02d}_{floor}"
        record = maps.get(map_id)
        if not isinstance(record, dict):
            raise RuntimeError(f"missing affine record: {map_id}")
        template_path = map_template_path(record)
        template = imread_unicode(template_path)
        if template is None:
            raise RuntimeError(f"cannot read template: {template_path}")
        matrix = map_matrix(record)
        template_mask = structural_mask(template)
        height, width = template.shape[:2]
        corners = np.float32([[[0.0, 0.0], [float(width), 0.0], [float(width), float(height)], [0.0, float(height)]]])
        destination = cv2.transform(corners, matrix).reshape(-1, 2)
        clear_polygon = np.rint(destination).astype(np.int32).reshape(-1, 1, 2)
        # Clear the old artwork over the whole floor canvas before laying down
        # the clean template structure; annotations are restored afterward.
        # OpenCV stores the source image as BGR.  Preserve the route sheet's
        # dark blue background instead of introducing a brown replacement fill.
        background_color = tuple(int(value) for value in route[0, 0])
        cv2.fillPoly(canvas, [clear_polygon], background_color)
        warped_template = cv2.warpAffine(template, matrix, (route.shape[1], route.shape[0]), flags=cv2.INTER_LINEAR)
        warped_mask = cv2.warpAffine(template_mask, matrix, (route.shape[1], route.shape[0]), flags=cv2.INTER_NEAREST)
        canvas[warped_mask > 0] = warped_template[warped_mask > 0]
        placements[map_id] = {
            "template_image": str(template_path),
            "canvas_matrix": matrix.astype(float).tolist(),
            "placement_kind": "fixed_clean_template_canvas_placement",
        }
    # Restore the route-guide artwork after all structural replacements.  This
    # includes red paths/arrows, yellow chests/room frames, and start/end marks.
    canvas[annotation_mask > 0] = route[annotation_mask > 0]
    output_dir = OUTPUT_ROOT / f"map_{layout:02d}"
    ensure_dir(output_dir)
    output_image = output_dir / f"{layout}_rebuilt_clean_geometry.png"
    output_mask = output_dir / "semantic_annotation_mask.png"
    output_record = output_dir / "rebuild_manifest.json"
    imwrite_unicode(output_image, canvas)
    imwrite_unicode(output_mask, annotation_mask)
    output_record.write_text(
        json.dumps(
            {
                "version": 1,
                "layout": f"nightmare_{layout:02d}",
                "source_route": str(route_path),
                "output_route": str(output_image),
                "method": "clean-template structural replacement plus semantic annotation reconstruction",
                "placements": placements,
                "annotation_channels": ["red routes and arrows", "bright yellow guide markers", "green start/end", "blue guide marks"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"route": str(output_image), "mask": str(output_mask), "manifest": str(output_record)}


def main() -> int:
    source = json.loads(AFFINES_PATH.read_text(encoding="utf-8-sig"))
    maps = source.get("maps") if isinstance(source, dict) else None
    if not isinstance(maps, dict):
        raise RuntimeError("affine configuration has no maps section")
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
                "method": "clean-template structural replacement plus semantic annotation reconstruction",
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
