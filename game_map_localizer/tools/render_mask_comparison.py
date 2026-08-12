from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.color_segmenter import segment_map
from src.icon_detector import build_dynamic_ignore_mask
from src.ignore_regions import build_static_ignore_mask
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, load_yaml


def _full_canvas(mask: np.ndarray, shape: tuple[int, int], offset: tuple[int, int]) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.uint8)
    x, y = offset
    height = min(mask.shape[0], shape[0] - y)
    width = min(mask.shape[1], shape[1] - x)
    if height > 0 and width > 0:
        canvas[y : y + height, x : x + width] = mask[:height, :width]
    return canvas


def _panel(image: np.ndarray, title: str, size: tuple[int, int] = (400, 400)) -> np.ndarray:
    width, height = size
    canvas = np.full((height + 38, width, 3), 20, dtype=np.uint8)
    source = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    scale = min(width / source.shape[1], height / source.shape[0])
    resized = cv2.resize(source, (max(1, round(source.shape[1] * scale)), max(1, round(source.shape[0] * scale))))
    x = (width - resized.shape[1]) // 2
    y = 38 + (height - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    cv2.putText(canvas, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def _sheet(items: list[tuple[str, np.ndarray]], columns: int = 3) -> np.ndarray:
    panels = [_panel(image, title) for title, image in items]
    rows = (len(panels) + columns - 1) // columns
    blank = np.full_like(panels[0], 20)
    panels.extend([blank] * (rows * columns - len(panels)))
    return np.vstack([np.hstack(panels[row * columns : (row + 1) * columns]) for row in range(rows)])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template")
    parser.add_argument("--processed-template", required=True)
    parser.add_argument("--roi", required=True)
    parser.add_argument("--runtime-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    processed = Path(args.processed_template)
    output = ensure_dir(Path(args.output))
    with (processed / "meta.json").open("r", encoding="utf-8-sig") as handle:
        meta = json.load(handle)
    template = imread_unicode(Path(args.template)) if args.template else None
    if template is None:
        template = imread_unicode(processed / "image.png")
        offset = (0, 0)
    else:
        offset = tuple(int(value) for value in meta.get("crop_offset", [0, 0]))
    if template is None:
        raise RuntimeError("cannot load template")

    template_items: list[tuple[str, np.ndarray]] = [("Original clean template", template)]
    for name, title in (
        ("corridor_mask", "Corridor mask"),
        ("room_mask", "Room mask"),
        ("map_mask", "Combined map mask"),
        ("edge_mask", "Edge mask"),
        ("yellow_door_mask", "Yellow door mask"),
        ("stair_mask", "Stair mask"),
    ):
        mask = imread_unicode(processed / f"{name}.png", cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        full = _full_canvas(mask, template.shape[:2], offset)
        imwrite_unicode(output / f"template_{name}.png", full)
        template_items.append((title, full))
    template_sheet = _sheet(template_items)
    imwrite_unicode(output / "template_masks_overview.png", template_sheet)

    roi = imread_unicode(Path(args.roi))
    if roi is None:
        raise RuntimeError("cannot load ROI")
    cfg = load_yaml(Path(args.runtime_config))
    dynamic_ignore = build_dynamic_ignore_mask(roi, cfg)
    static_ignore = build_static_ignore_mask(roi.shape, cfg)
    ignore = cv2.bitwise_or(dynamic_ignore, static_ignore)
    segmentation = segment_map(roi, cfg, ignore_mask=ignore)
    roi_items: list[tuple[str, np.ndarray]] = [("Original game ROI", roi)]
    for name, title in (
        ("corridor_mask", "Corridor mask"),
        ("room_mask", "Room mask"),
        ("map_mask", "Combined map mask"),
        ("edge_mask", "Edge mask"),
        ("yellow_door_mask", "Yellow door mask"),
        ("stair_mask", "Stair mask"),
        ("visible_mask", "Visible mask"),
        ("valid_mask", "Valid mask"),
        ("known_background_mask", "Known deep background"),
        ("unknown_mask", "Unknown mask"),
        ("ignore_mask", "Ignore mask"),
    ):
        mask = getattr(segmentation, name)
        if mask is None:
            continue
        imwrite_unicode(output / f"roi_{name}.png", mask)
        roi_items.append((title, mask))
    roi_sheet = _sheet(roi_items)
    imwrite_unicode(output / "roi_masks_overview.png", roi_sheet)
    print(output / "template_masks_overview.png")
    print(output / "roi_masks_overview.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
