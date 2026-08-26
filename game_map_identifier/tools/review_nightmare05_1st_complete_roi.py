"""Open a high-resolution review for the most structurally complete saved 05/1F ROI."""

from __future__ import annotations

import json
import sys
import webbrowser
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LOCALIZER = ROOT.parent / "game_map_localizer"
if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

from localize_frame import localize_image
from src.template_preprocessor import load_processed_template
from src.utils import ensure_dir, imread_unicode, imwrite_unicode
from review_nightmare13_b1_independent_scale import write_review_html


MAP_ID = "nightmare_05_1st"
SESSION = ROOT / "assets" / "debug" / "semantic_cv_location" / "20260822_152958_253_nightmare_05_1st"
OUTPUT = ROOT / "assets" / "debug" / "nightmare_05_1st_complete_roi_alignment_review"
SCALE = 0.8899999856948853


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, dict) else {}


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
    position = result.get("best_position")
    debug_paths = result.get("debug_paths") if isinstance(result.get("debug_paths"), dict) else {}
    observation = imread_unicode(Path(str(debug_paths.get("roi", ""))))
    mask = imread_unicode(Path(str(debug_paths.get("map_mask", ""))))
    if observation is None or mask is None or not isinstance(position, (list, tuple)):
        raise RuntimeError("review localization did not produce required images")
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    processed = load_processed_template(Path(str(cfg["processed_template_dir"])), MAP_ID)
    matrix = np.float32([[SCALE, 0.0, float(position[0])], [0.0, SCALE, float(position[1])]])
    warped = cv2.warpAffine(observation, matrix, (processed.image.shape[1], processed.image.shape[0]))
    warped_mask = cv2.warpAffine(mask, matrix, (processed.image.shape[1], processed.image.shape[0]), flags=cv2.INTER_NEAREST)
    overlay = processed.image.copy()
    mixed = cv2.addWeighted(processed.image, 0.45, warped, 0.55, 0.0)
    overlay[warped_mask > 0] = mixed[warped_mask > 0]
    cv2.putText(overlay, "largest saved structure ROI / fixed scale=0.89", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
    overlay_path = OUTPUT / "alignment_overlay.png"
    template_path = OUTPUT / "clean_template_current.png"
    observation_path = OUTPUT / "matched_observation_roi.png"
    mask_path = OUTPUT / "processed_map_mask.png"
    imwrite_unicode(overlay_path, overlay)
    imwrite_unicode(template_path, processed.image)
    imwrite_unicode(observation_path, observation)
    imwrite_unicode(mask_path, mask)
    result["complete_roi_review"] = {
        "selected_session": str(SESSION),
        "selection_reason": "largest segmented structure area among all saved nightmare_05_1st ROIs",
        "fixed_scale": SCALE,
        "structure_pixels": 302563,
    }
    (OUTPUT / "review_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    page = write_review_html(
        OUTPUT / "alignment_review.html",
        overlay_path=overlay_path,
        template_path=template_path,
        roi_path=observation_path,
        mask_path=mask_path,
        result=result,
        title="五号一楼完整结构 ROI 对齐检查",
    )
    webbrowser.open_new_tab(page.resolve().as_uri())
    score = result.get("top_k_candidates", [{}])[0].get("score")
    print(json.dumps({"session": str(SESSION), "scale": SCALE, "position": list(position), "score": score, "review": str(page)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
