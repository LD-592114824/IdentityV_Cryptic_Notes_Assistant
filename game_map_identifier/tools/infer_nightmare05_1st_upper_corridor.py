"""Infer the upper-corridor geometry from all recent fixed-scale map_05 ROIs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LOCALIZER = ROOT.parent / "game_map_localizer"
if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

from src.color_segmenter import segment_map
from src.ignore_regions import build_static_ignore_mask
from src.utils import ensure_dir, imread_unicode, imwrite_unicode
from localize_frame import localize_image


MAP_ID = "nightmare_05_1st"
SESSION_ROOT = ROOT / "assets" / "debug" / "semantic_cv_location"
TEMPLATE_PATH = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template\5\1楼.png")
OUTPUT = ROOT / "assets" / "debug" / "nightmare_05_1st_upper_corridor_inference"
SCALE = 0.8899999856948853
TARGET_RECT = (500, 0, 190, 145)


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, dict) else {}


def main() -> int:
    ensure_dir(OUTPUT)
    template = imread_unicode(TEMPLATE_PATH)
    if template is None:
        raise RuntimeError(f"cannot read template: {TEMPLATE_PATH}")
    sessions = sorted(
        (path for path in SESSION_ROOT.glob(f"*_{MAP_ID}") if (path / "input_roi.png").is_file() and (path / "scale_result.json").is_file() and (path / "config_runtime.json").is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:24]
    count = np.zeros(template.shape[:2], dtype=np.uint16)
    accepted: list[dict] = []
    for session in sessions:
        roi = imread_unicode(session / "input_roi.png")
        if roi is None:
            continue
        cfg = read_json(session / "config_runtime.json")
        cfg.update(
            {
                "per_layout_scale_path": "",
                "fixed_scale": SCALE,
                "adaptive_scale_refine_enabled": False,
                "enable_particle_filter": False,
                "save_debug_images": False,
                "save_full_debug_images": False,
            }
        )
        result = localize_image("config.yaml", str(session / "input_roi.png"), MAP_ID, config_data=cfg, write_result=False, emit_console=False)
        position = result.get("best_position")
        bbox = result.get("observation_bbox")
        if not isinstance(position, (list, tuple)) or len(position) < 2 or not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        segmentation = segment_map(roi, cfg, ignore_mask=build_static_ignore_mask(roi.shape, cfg), infer_known_background=False)
        x, y, width, height = (int(value) for value in bbox[:4])
        cropped = segmentation.map_mask[y : y + height, x : x + width]
        matrix = np.float32([[SCALE, 0.0, float(position[0])], [0.0, SCALE, float(position[1])]])
        projected = cv2.warpAffine(cropped, matrix, (template.shape[1], template.shape[0]), flags=cv2.INTER_NEAREST)
        count += (projected > 0).astype(np.uint16)
        accepted.append({"session": session.name, "position": list(position), "bbox": [x, y, width, height]})
    if len(accepted) < 3:
        raise RuntimeError(f"only {len(accepted)} compatible fixed-scale sessions")
    x, y, width, height = TARGET_RECT
    maximum = int(count.max())
    visual = np.zeros((height, width, 3), dtype=np.uint8)
    local = count[y : y + height, x : x + width]
    if maximum > 0:
        visual[..., 1] = np.uint8(np.clip(local * 255 / maximum, 0, 255))
        visual[..., 2] = np.uint8(np.clip(local * 255 / maximum, 0, 255))
    template_crop = template[y : y + height, x : x + width]
    blended = cv2.addWeighted(template_crop, 0.35, visual, 0.65, 0.0)
    imwrite_unicode(OUTPUT / "upper_corridor_support.png", cv2.resize(blended, (950, 725), interpolation=cv2.INTER_NEAREST))
    imwrite_unicode(OUTPUT / "upper_corridor_support_raw.png", visual)
    imwrite_unicode(OUTPUT / "all_projected_support.png", np.uint8(np.clip(count * 255 / max(1, maximum), 0, 255)))
    report = {
        "map_id": MAP_ID,
        "scale": SCALE,
        "session_count": len(accepted),
        "maximum_support": maximum,
        "target_rect": list(TARGET_RECT),
        "sessions": accepted,
    }
    (OUTPUT / "inference_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
