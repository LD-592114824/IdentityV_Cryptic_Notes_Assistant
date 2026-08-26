from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import imread_unicode
from tools.screen_roi_picker import RoiPicker


DEFAULT_IMAGE = (
    ROOT
    / "assets"
    / "debug"
    / "semantic_cv_location"
    / "20260814_043342_624_map_01_2nd"
    / "input_roi.png"
)
DEFAULT_CONFIG = ROOT / "config" / "config.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Select the shared difficulty/nightmare floor-tab search ROI.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    image = imread_unicode(args.image)
    if image is None:
        raise RuntimeError(f"无法读取原始 ROI：{args.image}")
    height, width = image.shape[:2]
    with args.config.open("r", encoding="utf-8-sig") as handle:
        config = json.load(handle)

    picker = RoiPicker(
        image,
        "Select shared floor-tab search ROI",
        "Select all floor tabs used by both difficulty and nightmare modes",
    )
    existing = config.get("map_floor_detection_search_roi_normalized")
    if (
        isinstance(existing, list)
        and len(existing) >= 4
        and all(isinstance(value, (int, float)) for value in existing[:4])
    ):
        picker.roi = (
            round(width * float(existing[0])),
            round(height * float(existing[1])),
            max(1, round(width * float(existing[2]))),
            max(1, round(height * float(existing[3]))),
        )
    else:
        picker.roi = (round(width * 0.65), 0, width - round(width * 0.65), round(height * 90 / 1332))

    selected = picker.pick()
    if selected is None:
        print("已取消，没有修改配置。")
        return 1
    x, y, roi_width, roi_height = selected
    normalized = [x / width, y / height, roi_width / width, roi_height / height]
    config["map_floor_detection_search_roi_reference_size"] = [width, height]
    config["map_floor_detection_search_roi_reference"] = [x, y, roi_width, roi_height]
    config["map_floor_detection_search_roi_normalized"] = [round(value, 9) for value in normalized]
    config["map_floor_detection_search_roi_profiles"] = ["difficulty", "nightmare"]
    with args.config.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"已保存基准像素框：{[x, y, roi_width, roi_height]}")
    print(f"已保存归一化框：{config['map_floor_detection_search_roi_normalized']}")
    print(f"配置文件：{args.config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
