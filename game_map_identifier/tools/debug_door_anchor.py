from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.capture import capture_from_config
from src.config import load_project_config, load_raw_maps_json
from src.door_anchor_locator import (
    draw_side_door_anchor,
    locate_current_side_door_anchor,
    locate_template_side_door_anchor,
)
from src.preprocess import preprocess_config_from_dict
from src.utils import imread_unicode, imwrite_unicode, timestamp


def _parse_roi(value: object) -> tuple[int, int, int, int]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("ROI must be [x, y, w, h]")
    return tuple(int(v) for v in value)  # type: ignore[return-value]


def _resize_for_debug(image, max_long_side: int = 1200):
    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side <= max_long_side:
        return image
    scale = max_long_side / long_side
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Locate side-door anchors in a full-map template and current screenshot ROI.")
    parser.add_argument("--map", dest="map_id", required=True, help="Map id, for example map_04")
    parser.add_argument("--image", help="Optional current ROI image. If omitted, capture_from_config() is used.")
    parser.add_argument("--roi-key", default="door_1_roi", help="Template ROI key in config/maps.json")
    args = parser.parse_args()

    project = load_project_config()
    preprocess_cfg = preprocess_config_from_dict(project.app.get("preprocess"))
    raw_maps = load_raw_maps_json(project.root_dir, project.maps_config_path)

    if args.map_id not in project.maps:
        raise SystemExit(f"Unknown map id: {args.map_id}")
    map_cfg = project.maps[args.map_id]
    raw_map = raw_maps.get(args.map_id, {})
    if args.roi_key not in raw_map:
        raise SystemExit(f"{args.map_id} has no ROI key: {args.roi_key}")

    full_map = imread_unicode(map_cfg.full_image)
    if full_map is None:
        raise SystemExit(f"Cannot read full map image: {map_cfg.full_image}")

    current = imread_unicode(Path(args.image)) if args.image else capture_from_config(project.app).image
    if current is None:
        raise SystemExit(f"Cannot read current ROI image: {args.image}")

    template_roi = _parse_roi(raw_map[args.roi_key])
    template_anchor = locate_template_side_door_anchor(full_map, template_roi, preprocess_cfg)
    current_anchor = locate_current_side_door_anchor(current, preprocess_cfg)

    print(f"map_id={args.map_id}")
    print(f"template_roi_key={args.roi_key} template_roi={template_roi}")
    print(f"template_anchor={template_anchor}")
    print(f"current_anchor={current_anchor}")

    debug_dir = project.root_dir / "assets" / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp()
    template_debug = draw_side_door_anchor(full_map, template_anchor, label=f"{args.map_id} template")
    current_debug = draw_side_door_anchor(current, current_anchor, label="current ROI")

    template_path = debug_dir / f"door_anchor_{args.map_id}_template_{stamp}.png"
    current_path = debug_dir / f"door_anchor_{args.map_id}_current_{stamp}.png"
    imwrite_unicode(template_path, _resize_for_debug(template_debug))
    imwrite_unicode(current_path, _resize_for_debug(current_debug))
    print(f"saved_template_debug={template_path}")
    print(f"saved_current_debug={current_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
