from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import imread_unicode, imwrite_unicode


SIDE_DOOR_POINTS: dict[str, tuple[int, int]] = {
    "map_01": (816, 579),
    "map_02": (617, 460),
    "map_03": (414, 175),
    "map_04": (103, 115),
    "map_05": (85, 502),
    "map_06": (215, 254),
    "map_07": (602, 477),
    "map_08": (1242, 528),
    "map_09": (474, 217),
    "map_10": (198, 101),
    "map_11": (140, 324),
    "map_12": (523, 475),
    "map_13": (461, 61),
    "map_14": (406, 127),
    "map_15": (821, 439),
    "map_16": (69, 461),
    "map_17": (340, 248),
}


def crop_center_with_padding(image: np.ndarray, center: tuple[int, int], size: int) -> np.ndarray:
    half = size // 2
    cx, cy = center
    h, w = image.shape[:2]
    out = np.zeros((size, size, 3), dtype=image.dtype)

    src_x1 = max(0, cx - half)
    src_y1 = max(0, cy - half)
    src_x2 = min(w, cx + half)
    src_y2 = min(h, cy + half)

    dst_x1 = src_x1 - (cx - half)
    dst_y1 = src_y1 - (cy - half)
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)
    out[dst_y1:dst_y2, dst_x1:dst_x2] = image[src_y1:src_y2, src_x1:src_x2]
    return out


def make_contact_sheet(items: list[tuple[str, np.ndarray]], cell_size: int = 120, cols: int = 6) -> np.ndarray:
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * cell_size, cols * cell_size, 3), (24, 24, 24), dtype=np.uint8)
    for idx, (map_id, crop) in enumerate(items):
        row = idx // cols
        col = idx % cols
        x = col * cell_size
        y = row * cell_size
        preview = cv2.resize(crop, (88, 88), interpolation=cv2.INTER_NEAREST)
        sheet[y + 8 : y + 96, x + 16 : x + 104] = preview
        cv2.drawMarker(sheet, (x + 60, y + 52), (0, 255, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)
        cv2.putText(sheet, map_id, (x + 14, y + 114), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return sheet


def main() -> int:
    template_size = 48
    source_dir = ROOT / "assets" / "maps" / "full"
    output_dir = ROOT / "assets" / "icons" / "side_door_templates"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "template_size": template_size,
        "description": "Side-door icon templates cropped from full map images. Center point is the white door/arrow icon, not the green start marker.",
        "templates": {},
    }
    contact_items: list[tuple[str, np.ndarray]] = []

    for map_id, point in SIDE_DOOR_POINTS.items():
        image_path = source_dir / f"{map_id}.png"
        image = imread_unicode(image_path)
        if image is None:
            raise SystemExit(f"Cannot read map image: {image_path}")

        crop = crop_center_with_padding(image, point, template_size)
        out_path = output_dir / f"{map_id}_side_door.png"
        if not imwrite_unicode(out_path, crop):
            raise SystemExit(f"Cannot write template: {out_path}")

        contact_items.append((map_id, crop))
        manifest["templates"][map_id] = {
            "source_image": str(image_path.relative_to(ROOT)).replace("\\", "/"),
            "template_image": str(out_path.relative_to(ROOT)).replace("\\", "/"),
            "center": [int(point[0]), int(point[1])],
            "crop_size": template_size,
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sheet = make_contact_sheet(contact_items)
    sheet_path = output_dir / "side_door_templates_sheet.png"
    if not imwrite_unicode(sheet_path, sheet):
        raise SystemExit(f"Cannot write contact sheet: {sheet_path}")

    print(f"wrote {len(contact_items)} templates")
    print(f"manifest={manifest_path}")
    print(f"sheet={sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
