from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


IDENTIFIER_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = IDENTIFIER_ROOT.parent
LOCALIZER_ROOT = REPO_ROOT / "game_map_localizer"
if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from src.template_preprocessor import preprocess_template
from src.utils import imread_unicode, imwrite_unicode, load_yaml


SOURCE_PATH = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template\7\1楼.jpg")
CACHE_PATH = LOCALIZER_ROOT / "templates_nightmare_clean" / "nightmare_07_1st.png"
PROCESSED_DIR = LOCALIZER_ROOT / "templates_processed"
DEBUG_DIR = IDENTIFIER_ROOT / "assets" / "debug" / "nightmare_07_1st_entrance_repair"

OLD_HEIGHT = 1080
NEW_HEIGHT = 1106
INNER_X0 = 354
INNER_X1 = 400
EXTEND_Y0 = 1080
EXTEND_Y1 = 1089


def _repair(image: np.ndarray) -> np.ndarray:
    if image.shape[:2] != (OLD_HEIGHT, 1080):
        raise RuntimeError(f"unexpected nightmare_07_1st source size: {image.shape[:2]}")
    repaired = np.zeros((NEW_HEIGHT, image.shape[1], 3), dtype=np.uint8)
    repaired[:OLD_HEIGHT] = image

    # The fixed-scale ROI maps the complete entrance interior to y=1059..1088
    # and x=352..401. Continue the clipped corridor with clean in-template
    # texture, then close it with the same light-outline color semantics.
    texture = image[1045:1054, 375:421]
    repaired[EXTEND_Y0:EXTEND_Y1, INNER_X0:INNER_X1] = texture
    repaired[EXTEND_Y0:EXTEND_Y1, 350:354] = image[1070:1079, 350:354]
    repaired[EXTEND_Y0:EXTEND_Y1, 400:404] = image[1070:1079, 400:404]

    repaired[1088, 351:403] = (145, 139, 139)
    repaired[1089, 351:403] = (194, 188, 188)
    repaired[1090, 351:403] = (126, 121, 121)
    repaired[1091, 351:403] = (42, 42, 42)
    return repaired


def _nightmare_preprocess_config() -> dict:
    cfg = copy.deepcopy(load_yaml(LOCALIZER_ROOT / "config.yaml"))
    prep = cfg.setdefault("preprocess", {})
    prep["disable_template_crop"] = True
    prep["edge_mode"] = "semantic_boundary"
    prep["edge_cleanup_open_kernel"] = 3
    prep["edge_cleanup_close_kernel"] = 7
    prep["edge_cleanup_min_component_area"] = 24
    prep["edge_cleanup_max_hole_area"] = 320
    prep["clean_template_semantic_segmentation"] = True
    prep["clean_template_value_min"] = 45
    prep["clean_template_corridor_h_min"] = 80
    prep["clean_template_corridor_h_max"] = 150
    prep["clean_template_room_s_min"] = 25
    prep["clean_template_room_h_max"] = 45
    prep["clean_template_max_hole_area"] = 1200
    prep["clean_template_background_lab_distance"] = 12.0
    return cfg


def main() -> int:
    image = imread_unicode(CACHE_PATH)
    if image is None:
        raise RuntimeError(f"cannot read normalized template: {CACHE_PATH}")

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE_PATH, DEBUG_DIR / "nightmare_07_1st_source_before.jpg")
    shutil.copy2(CACHE_PATH, DEBUG_DIR / "nightmare_07_1st_cache_before.png")
    processed_backup = DEBUG_DIR / "processed_before"
    if processed_backup.exists():
        shutil.rmtree(processed_backup)
    shutil.copytree(PROCESSED_DIR / "nightmare_07_1st", processed_backup)

    repaired = _repair(image)
    if not imwrite_unicode(CACHE_PATH, repaired):
        raise RuntimeError(f"cannot write repaired normalized template: {CACHE_PATH}")
    encoded, jpeg = cv2.imencode(".jpg", repaired, [cv2.IMWRITE_JPEG_QUALITY, 100])
    if not encoded:
        raise RuntimeError(f"cannot encode repaired source template: {SOURCE_PATH}")
    jpeg.tofile(str(SOURCE_PATH))

    preprocess_template(CACHE_PATH, _nightmare_preprocess_config(), PROCESSED_DIR)
    imwrite_unicode(DEBUG_DIR / "nightmare_07_1st_repaired.png", repaired)
    report = {
        "map_id": "nightmare_07_1st",
        "confirmed_scale": 0.8273461397583486,
        "source_roi": str(
            IDENTIFIER_ROOT
            / "assets/debug/semantic_cv_location/20260822_032455_832_nightmare_07_1st/input_roi.png"
        ),
        "old_size": [1080, 1080],
        "new_size": [1080, NEW_HEIGHT],
        "inferred_template_bounds": [351, 1059, 403, 1092],
        "inferred_interior_bottom_y": 1088,
        "black_margin_below_structure": NEW_HEIGHT - 1092,
    }
    (DEBUG_DIR / "repair_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
