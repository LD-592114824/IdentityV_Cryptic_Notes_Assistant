"""Rebuild nightmare_05_1st's full upper corridor/room chain from ROI geometry."""

from __future__ import annotations

import copy
import json
import shutil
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
from src.template_preprocessor import load_processed_template, preprocess_template
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, load_yaml
from review_nightmare13_b1_independent_scale import write_review_html


MAP_ID = "nightmare_05_1st"
SOURCE = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template\5\1楼.png")
CACHE = LOCALIZER / "templates_nightmare_clean" / f"{MAP_ID}.png"
PROCESSED_DIR = LOCALIZER / "templates_processed" / MAP_ID
PREVIOUS = ROOT / "assets" / "debug" / "nightmare_05_1st_upper_corridor_repair"
SESSION = ROOT / "assets" / "debug" / "semantic_cv_location" / "20260825_013206_211_nightmare_05_1st"
DEBUG = ROOT / "assets" / "debug" / "nightmare_05_1st_upper_chain_repair"
SCALE = 0.8899999856948853


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, dict) else {}


def preprocess_config() -> dict:
    config = copy.deepcopy(load_yaml(LOCALIZER / "config.yaml"))
    config.setdefault("preprocess", {}).update(
        {
            "disable_template_crop": True,
            "edge_mode": "semantic_boundary",
            "edge_cleanup_open_kernel": 3,
            "edge_cleanup_close_kernel": 7,
            "edge_cleanup_min_component_area": 24,
            "edge_cleanup_max_hole_area": 320,
            "clean_template_semantic_segmentation": True,
            "clean_template_value_min": 45,
            "clean_template_corridor_h_min": 80,
            "clean_template_corridor_h_max": 150,
            "clean_template_room_s_min": 25,
            "clean_template_room_h_max": 45,
            "clean_template_max_hole_area": 1200,
            "clean_template_background_lab_distance": 12.0,
        }
    )
    return config


def rect_mask(shape: tuple[int, int], rect: tuple[int, int, int, int], image: np.ndarray) -> np.ndarray:
    x, y, width, height = rect
    mask = np.zeros(shape, dtype=np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    area = gray[y : y + height, x : x + width] > 12
    mask[y : y + height, x : x + width][area] = 255
    return mask


def clear_rect(image: np.ndarray, rect: tuple[int, int, int, int]) -> None:
    x, y, width, height = rect
    image[max(0, y - 2) : min(image.shape[0], y + height + 2), max(0, x - 2) : min(image.shape[1], x + width + 2)] = 0


def paste_resized_region(
    target: np.ndarray,
    source: np.ndarray,
    source_rect: tuple[int, int, int, int],
    destination_rect: tuple[int, int, int, int],
) -> np.ndarray:
    sx, sy, sw, sh = source_rect
    dx, dy, dw, dh = destination_rect
    crop = source[sy : sy + sh, sx : sx + sw]
    alpha = rect_mask(source.shape[:2], source_rect, source)[sy : sy + sh, sx : sx + sw]
    resized = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LINEAR)
    resized_alpha = cv2.resize(alpha, (dw, dh), interpolation=cv2.INTER_NEAREST)
    target[dy : dy + dh, dx : dx + dw][resized_alpha > 0] = resized[resized_alpha > 0]
    return resized_alpha


def paste_affine_region(
    target: np.ndarray,
    source: np.ndarray,
    source_rect: tuple[int, int, int, int],
    matrix: np.ndarray,
) -> np.ndarray:
    alpha = rect_mask(source.shape[:2], source_rect, source)
    warped = cv2.warpAffine(source, matrix, (target.shape[1], target.shape[0]), flags=cv2.INTER_LINEAR)
    warped_alpha = cv2.warpAffine(alpha, matrix, (target.shape[1], target.shape[0]), flags=cv2.INTER_NEAREST)
    target[warped_alpha > 0] = warped[warped_alpha > 0]
    return warped_alpha


def draw_outer_outline(image: np.ndarray, mask: np.ndarray) -> None:
    outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    image[outline > 0] = (198, 190, 188)


def main() -> int:
    ensure_dir(DEBUG)
    baseline = PREVIOUS / "clean_template_before.png"
    if not baseline.is_file():
        raise RuntimeError("missing original template backup from the first repair")
    for original, backup in ((SOURCE, "source_before_v2.png"), (CACHE, "cache_before_v2.png")):
        if not (DEBUG / backup).exists():
            shutil.copy2(original, DEBUG / backup)
    if not (DEBUG / "processed_before_v2").exists():
        shutil.copytree(PROCESSED_DIR, DEBUG / "processed_before_v2")
    original = imread_unicode(baseline)
    if original is None:
        raise RuntimeError("cannot read original template backup")
    repaired = original.copy()
    # The five affected blocks are derived from the full-ROI -> template map:
    # x_t=78+.89*(x_r-243), y_t=7+.89*(y_r-478).
    top_corridor_src = (522, 40, 109, 68)
    top_corridor_dst = (520, 21, 113, 71)
    top_room_src = (630, 37, 74, 108)
    top_room_dst = (630, 21, 74, 105)
    vertical_corridor_src = (630, 145, 38, 163)
    vertical_corridor_dst = (628, 126, 40, 182)
    large_room_src = (668, 145, 183, 163)
    large_room_dst = (668, 126, 177, 182)
    # Clear every old component and every new destination before composition.
    for rect in (top_corridor_src, top_corridor_dst, top_room_src, top_room_dst, vertical_corridor_src, vertical_corridor_dst, large_room_src, large_room_dst):
        clear_rect(repaired, rect)
    # Recreate every element from the untouched template.  This removes the
    # previous partial corridor boundary as well as avoiding repeated resamples.
    generated_masks: list[np.ndarray] = []
    generated_masks.append(paste_resized_region(repaired, original, top_corridor_src, top_corridor_dst))
    generated_masks.append(paste_resized_region(repaired, original, top_room_src, top_room_dst))
    generated_masks.append(paste_resized_region(repaired, original, vertical_corridor_src, vertical_corridor_dst))
    generated_masks.append(paste_resized_region(repaired, original, large_room_src, large_room_dst))
    # Each source component includes its own real wall outline.  Do not draw a
    # synthetic outline around the union: that would create a false rectangle
    # around the reverse-Z corridor where its bounding regions meet.
    if not imwrite_unicode(SOURCE, repaired) or not imwrite_unicode(CACHE, repaired):
        raise RuntimeError("cannot write repaired template")
    preprocess_template(CACHE, preprocess_config(), PROCESSED_DIR.parent)
    cfg = read_json(SESSION / "config_runtime.json")
    cfg.update({"output_dir": str(DEBUG), "output_dir_direct": True, "per_layout_scale_path": "", "fixed_scale": SCALE, "adaptive_scale_refine_enabled": False, "enable_particle_filter": False, "save_debug_images": True, "save_full_debug_images": True})
    review = localize_image("config.yaml", str(SESSION / "input_roi.png"), MAP_ID, config_data=cfg, write_result=True, emit_console=False)
    processed = load_processed_template(PROCESSED_DIR.parent, MAP_ID)
    debug_paths = review.get("debug_paths") if isinstance(review.get("debug_paths"), dict) else {}
    observation = imread_unicode(Path(str(debug_paths.get("roi", ""))))
    observation_mask = imread_unicode(Path(str(debug_paths.get("map_mask", ""))))
    position = review.get("best_position")
    if observation is None or observation_mask is None or not isinstance(position, (list, tuple)):
        raise RuntimeError("review did not produce complete alignment data")
    if observation_mask.ndim == 3:
        observation_mask = cv2.cvtColor(observation_mask, cv2.COLOR_BGR2GRAY)
    overlay_matrix = np.float32([[SCALE, 0.0, float(position[0])], [0.0, SCALE, float(position[1])]])
    warped = cv2.warpAffine(observation, overlay_matrix, (processed.image.shape[1], processed.image.shape[0]))
    mask = cv2.warpAffine(observation_mask, overlay_matrix, (processed.image.shape[1], processed.image.shape[0]), flags=cv2.INTER_NEAREST)
    overlay = processed.image.copy()
    blended = cv2.addWeighted(processed.image, 0.45, warped, 0.55, 0.0)
    overlay[mask > 0] = blended[mask > 0]
    cv2.putText(overlay, "upper chain geometry repaired", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    imwrite_unicode(DEBUG / "alignment_overlay.png", overlay)
    imwrite_unicode(DEBUG / "clean_template_after.png", processed.image)
    imwrite_unicode(DEBUG / "matched_observation_roi.png", observation)
    imwrite_unicode(DEBUG / "processed_map_mask.png", observation_mask)
    report = {
        "map_id": MAP_ID,
        "confirmed_scale": SCALE,
        "source_roi": str(SESSION / "input_roi.png"),
        "geometry": {
            "top_corridor": {"source": list(top_corridor_src), "target": list(top_corridor_dst)},
            "top_room": {"source": list(top_room_src), "target": list(top_room_dst)},
            "vertical_corridor": {"source": list(vertical_corridor_src), "target": list(vertical_corridor_dst)},
            "large_room": {"source": list(large_room_src), "target": list(large_room_dst)},
        },
        "review_best_position": list(position),
        "alignment_score": review.get("top_k_candidates", [{}])[0].get("score"),
        "residual_cleanup": "old source and transformed destination bounds were cleared before one-pass reconstruction",
    }
    (DEBUG / "repair_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    page = write_review_html(DEBUG / "alignment_review.html", overlay_path=DEBUG / "alignment_overlay.png", template_path=DEBUG / "clean_template_after.png", roi_path=DEBUG / "matched_observation_roi.png", mask_path=DEBUG / "processed_map_mask.png", result=review, title="五号一楼上方链条几何修复对齐检查")
    webbrowser.open_new_tab(page.resolve().as_uri())
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
