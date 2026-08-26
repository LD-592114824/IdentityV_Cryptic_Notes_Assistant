"""Measure the upper corridor geometry of nightmare_05_1st from a fixed-scale ROI."""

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

from localize_frame import localize_image
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


MAP_ID = "nightmare_05_1st"
SESSION = ROOT / "assets" / "debug" / "semantic_cv_location" / "20260825_013206_211_nightmare_05_1st"
OUTPUT = ROOT / "assets" / "debug" / "nightmare_05_1st_upper_corridor_geometry"
SCALE = 0.8899999856948853


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    ensure_dir(OUTPUT)
    cfg = read_json(SESSION / "config_runtime.json")
    cfg.update(
        {
            "output_dir": str(OUTPUT),
            "output_dir_direct": True,
            "per_layout_scale_path": "",
            "fixed_scale": SCALE,
            "adaptive_scale_refine_enabled": False,
            "enable_particle_filter": False,
            "save_debug_images": True,
            "save_full_debug_images": True,
        }
    )
    result = localize_image("config.yaml", str(SESSION / "input_roi.png"), MAP_ID, config_data=cfg, write_result=True, emit_console=False)
    roi = imread_unicode(SESSION / "input_roi.png")
    candidates = imread_unicode(OUTPUT / "candidates_on_template.png")
    if roi is None or candidates is None:
        raise RuntimeError("expected analysis images were not written")
    result["fixed_scale_geometry_analysis"] = {"scale": SCALE, "source_session": str(SESSION)}
    bbox = result.get("observation_bbox")
    position = result.get("best_position")
    if not isinstance(bbox, (list, tuple)) or not isinstance(position, (list, tuple)) or len(bbox) < 2 or len(position) < 2:
        raise RuntimeError("missing fixed-scale observation coordinates")
    roi_mask = imread_unicode(OUTPUT / "map_mask.png")
    if roi_mask is None:
        raise RuntimeError("missing ROI map mask")
    if roi_mask.ndim == 3:
        roi_mask = cv2.cvtColor(roi_mask, cv2.COLOR_BGR2GRAY)
    processed = imread_unicode(LOCALIZER / "templates_processed" / MAP_ID / "image.png")
    if processed is None:
        raise RuntimeError("missing processed template image")
    matrix = np.float32(
        [[SCALE, 0.0, float(position[0])], [0.0, SCALE, float(position[1])]]
    )
    projected = cv2.warpAffine(roi_mask, matrix, (processed.shape[1], processed.shape[0]), flags=cv2.INTER_NEAREST)
    template_mask = cv2.inRange(cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY), 15, 255)
    comparison = processed.copy()
    comparison[(projected > 0) & (template_mask == 0)] = (0, 0, 255)
    comparison[(projected == 0) & (template_mask > 0)] = (255, 0, 0)
    comparison[(projected > 0) & (template_mask > 0)] = (0, 255, 0)
    imwrite_unicode(OUTPUT / "roi_mask_projected_to_template.png", projected)
    imwrite_unicode(OUTPUT / "template_vs_projected_structure.png", comparison)
    # The user-marked corridor lies in the upper central template segment.
    x0, y0, x1, y1 = 500, 20, 680, 145
    crop = comparison[y0:y1, x0:x1]
    imwrite_unicode(OUTPUT / "upper_corridor_structure_comparison.png", cv2.resize(crop, (900, 625), interpolation=cv2.INTER_NEAREST))
    result["fixed_scale_geometry_analysis"].update({
        "full_roi_to_template_matrix": matrix.astype(float).tolist(),
        "upper_corridor_template_rect": [x0, y0, x1 - x0, y1 - y0],
    })
    (OUTPUT / "analysis_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    imwrite_unicode(OUTPUT / "source_roi.png", roi)
    print(json.dumps({"best_position": result.get("best_position"), "observation_bbox": result.get("observation_bbox"), "scale": result.get("best_scale"), "output": str(OUTPUT)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
