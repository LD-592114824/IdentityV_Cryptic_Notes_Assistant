"""Repair nightmare_05_1st's upper corridor from fixed-scale ROI geometry."""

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
from src.color_segmenter import segment_map
from src.ignore_regions import build_static_ignore_mask
from src.template_preprocessor import load_processed_template, preprocess_template
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, load_yaml
from review_nightmare13_b1_independent_scale import write_review_html


MAP_ID = "nightmare_05_1st"
SOURCE = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template\5\1楼.png")
CACHE = LOCALIZER / "templates_nightmare_clean" / f"{MAP_ID}.png"
PROCESSED_DIR = LOCALIZER / "templates_processed" / MAP_ID
SESSION = ROOT / "assets" / "debug" / "semantic_cv_location" / "20260825_013206_211_nightmare_05_1st"
DEBUG = ROOT / "assets" / "debug" / "nightmare_05_1st_upper_corridor_repair"
SCALE = 0.8899999856948853
ROI_SEED = (800, 520)
TEMPLATE_SEED = (580, 50)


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


def corridor_mask(image: np.ndarray) -> np.ndarray:
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (80, 10, 45), (150, 120, 225))


def component_at(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    count, labels, _stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    x, y = seed
    label = int(labels[y, x])
    if label <= 0 or label >= count:
        raise RuntimeError(f"seed {seed} is not inside the requested corridor")
    return np.uint8(labels == label) * 255


def filled_component(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("corridor component has no contour")
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    return filled


def best_diagonal_fit(source: np.ndarray, target: np.ndarray) -> tuple[float, float, float, float, float]:
    """Find the geometric transform maximizing ROI/template corridor Dice."""
    source_box = cv2.boundingRect(source)
    target_box = cv2.boundingRect(target)
    sx_seed = target_box[2] / max(1.0, source_box[2])
    sy_seed = target_box[3] / max(1.0, source_box[3])
    tx_seed = target_box[0] - sx_seed * source_box[0]
    ty_seed = target_box[1] - sy_seed * source_box[1]
    best: tuple[float, float, float, float, float] | None = None
    for sx in np.arange(sx_seed - 0.045, sx_seed + 0.046, 0.005):
        for sy in np.arange(sy_seed - 0.060, sy_seed + 0.061, 0.005):
            for tx in np.arange(round(tx_seed) - 5, round(tx_seed) + 6, 1):
                for ty in np.arange(round(ty_seed) - 5, round(ty_seed) + 6, 1):
                    warped = cv2.warpAffine(source, np.float32([[sx, 0.0, tx], [0.0, sy, ty]]), (source.shape[1], source.shape[0]), flags=cv2.INTER_NEAREST)
                    overlap = int(np.count_nonzero((warped > 0) & (target > 0)))
                    dice = 2.0 * overlap / max(1, int(np.count_nonzero(warped)) + int(np.count_nonzero(target)))
                    candidate = (dice, float(sx), float(sy), float(tx), float(ty))
                    if best is None or candidate[0] > best[0]:
                        best = candidate
    if best is None:
        raise RuntimeError("no geometric fit")
    _coarse, sx0, sy0, tx0, ty0 = best
    for sx in np.arange(sx0 - 0.006, sx0 + 0.0061, 0.001):
        for sy in np.arange(sy0 - 0.006, sy0 + 0.0061, 0.001):
            for tx in np.arange(tx0 - 1.0, tx0 + 1.01, 0.25):
                for ty in np.arange(ty0 - 1.0, ty0 + 1.01, 0.25):
                    warped = cv2.warpAffine(source, np.float32([[sx, 0.0, tx], [0.0, sy, ty]]), (source.shape[1], source.shape[0]), flags=cv2.INTER_NEAREST)
                    overlap = int(np.count_nonzero((warped > 0) & (target > 0)))
                    dice = 2.0 * overlap / max(1, int(np.count_nonzero(warped)) + int(np.count_nonzero(target)))
                    candidate = (dice, float(sx), float(sy), float(tx), float(ty))
                    if candidate[0] > best[0]:
                        best = candidate
    return best


def backup_once(path: Path, target: Path) -> None:
    if target.exists():
        return
    if path.is_dir():
        shutil.copytree(path, target)
    else:
        shutil.copy2(path, target)


def main() -> int:
    ensure_dir(DEBUG)
    backup_once(SOURCE, DEBUG / "clean_template_before.png")
    backup_once(CACHE, DEBUG / "cache_before.png")
    backup_once(PROCESSED_DIR, DEBUG / "processed_before")
    template = imread_unicode(CACHE)
    roi = imread_unicode(SESSION / "input_roi.png")
    if template is None or roi is None:
        raise RuntimeError("cannot read current template or source ROI")
    cfg = read_json(SESSION / "config_runtime.json")
    segmentation = segment_map(roi, cfg, ignore_mask=build_static_ignore_mask(roi.shape, cfg), infer_known_background=False)
    roi_component = component_at(segmentation.corridor_mask, ROI_SEED)
    saved = read_json(SESSION / "scale_result.json")
    # Fixed-scale result uses the same observation crop computed below.
    analysis = read_json(ROOT / "assets" / "debug" / "nightmare_05_1st_upper_corridor_geometry" / "analysis_result.json")
    position = analysis.get("best_position")
    bbox = analysis.get("observation_bbox")
    if not isinstance(position, list) or not isinstance(bbox, list) or len(position) < 2 or len(bbox) < 4:
        raise RuntimeError("missing fixed-scale alignment analysis")
    x, y, width, height = (int(value) for value in bbox[:4])
    cropped_component = roi_component[y : y + height, x : x + width]
    observed = cv2.warpAffine(
        filled_component(cropped_component),
        np.float32([[SCALE, 0.0, float(position[0])], [0.0, SCALE, float(position[1])]]),
        (template.shape[1], template.shape[0]),
        flags=cv2.INTER_NEAREST,
    )
    source_component = component_at(corridor_mask(template), TEMPLATE_SEED)
    source_filled = filled_component(source_component)
    dice, sx, sy, tx, ty = best_diagonal_fit(source_filled, observed)
    matrix = np.float32([[sx, 0.0, tx], [0.0, sy, ty]])
    # Preserve the textured interior and its narrow outline by transforming a
    # one-pixel expanded alpha layer, while the fitted component determines the
    # exact new geometry.
    alpha = cv2.dilate(source_component, np.ones((3, 3), np.uint8))
    warped_alpha = cv2.warpAffine(alpha, matrix, (template.shape[1], template.shape[0]), flags=cv2.INTER_NEAREST)
    warped_pixels = cv2.warpAffine(template, matrix, (template.shape[1], template.shape[0]), flags=cv2.INTER_LINEAR)
    repaired = template.copy()
    repaired[alpha > 0] = (0, 0, 0)
    repaired[warped_alpha > 0] = warped_pixels[warped_alpha > 0]
    # Ensure semantic fill and perimeter remain crisp at the fitted contour.
    fitted = cv2.warpAffine(source_filled, matrix, (template.shape[1], template.shape[0]), flags=cv2.INTER_NEAREST)
    new_only = (fitted > 0) & (warped_alpha == 0)
    if np.any(new_only):
        repaired[new_only] = np.median(template[source_component > 0], axis=0).astype(np.uint8)
    outline = cv2.morphologyEx(fitted, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    repaired[outline > 0] = (198, 190, 188)
    if not imwrite_unicode(CACHE, repaired) or not imwrite_unicode(SOURCE, repaired):
        raise RuntimeError("cannot write repaired clean template")
    preprocess_template(CACHE, preprocess_config(), PROCESSED_DIR.parent)
    # Read back through the normal localizer, then generate the review with
    # the repaired processed template and the original recorded ROI.
    review_cfg = dict(cfg)
    review_cfg.update({"output_dir": str(DEBUG), "output_dir_direct": True, "per_layout_scale_path": "", "fixed_scale": SCALE, "adaptive_scale_refine_enabled": False, "enable_particle_filter": False, "save_debug_images": True, "save_full_debug_images": True})
    review = localize_image("config.yaml", str(SESSION / "input_roi.png"), MAP_ID, config_data=review_cfg, write_result=True, emit_console=False)
    processed = load_processed_template(PROCESSED_DIR.parent, MAP_ID)
    debug_paths = review.get("debug_paths") if isinstance(review.get("debug_paths"), dict) else {}
    observation = imread_unicode(Path(str(debug_paths.get("roi", ""))))
    observation_mask = imread_unicode(Path(str(debug_paths.get("map_mask", ""))))
    if observation is None or observation_mask is None:
        raise RuntimeError("review did not produce required masks")
    if observation_mask.ndim == 3:
        observation_mask = cv2.cvtColor(observation_mask, cv2.COLOR_BGR2GRAY)
    review_position = review.get("best_position")
    if not isinstance(review_position, (list, tuple)):
        raise RuntimeError("review did not return an alignment")
    overlay_matrix = np.float32([[SCALE, 0.0, float(review_position[0])], [0.0, SCALE, float(review_position[1])]])
    warped_observation = cv2.warpAffine(observation, overlay_matrix, (processed.image.shape[1], processed.image.shape[0]))
    warped_mask = cv2.warpAffine(observation_mask, overlay_matrix, (processed.image.shape[1], processed.image.shape[0]), flags=cv2.INTER_NEAREST)
    overlay = processed.image.copy()
    mixed = cv2.addWeighted(processed.image, 0.45, warped_observation, 0.55, 0.0)
    overlay[warped_mask > 0] = mixed[warped_mask > 0]
    cv2.putText(overlay, f"repaired corridor sx={sx:.3f} sy={sy:.3f}", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    imwrite_unicode(DEBUG / "alignment_overlay.png", overlay)
    imwrite_unicode(DEBUG / "clean_template_after.png", processed.image)
    imwrite_unicode(DEBUG / "matched_observation_roi.png", observation)
    imwrite_unicode(DEBUG / "processed_map_mask.png", observation_mask)
    comparison = np.zeros_like(template)
    comparison[(observed > 0) & (fitted == 0)] = (0, 0, 255)
    comparison[(observed == 0) & (fitted > 0)] = (255, 0, 0)
    comparison[(observed > 0) & (fitted > 0)] = (0, 255, 0)
    imwrite_unicode(DEBUG / "corridor_geometry_fit.png", cv2.resize(comparison[0:150, 490:700], (1050, 750), interpolation=cv2.INTER_NEAREST))
    report = {
        "map_id": MAP_ID,
        "source_roi": str(SESSION / "input_roi.png"),
        "confirmed_scale": SCALE,
        "fit_matrix": matrix.astype(float).tolist(),
        "scale_x": sx,
        "scale_y": sy,
        "translation": [tx, ty],
        "dice": dice,
        "source_component_bbox": list(cv2.boundingRect(source_filled)),
        "observed_component_bbox": list(cv2.boundingRect(observed)),
        "review_best_position": list(review_position),
        "alignment_score": review.get("top_k_candidates", [{}])[0].get("score"),
    }
    (DEBUG / "repair_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review_payload = dict(review)
    review_payload["corridor_geometry_repair"] = report
    review_page = write_review_html(
        DEBUG / "alignment_review.html",
        overlay_path=DEBUG / "alignment_overlay.png",
        template_path=DEBUG / "clean_template_after.png",
        roi_path=DEBUG / "matched_observation_roi.png",
        mask_path=DEBUG / "processed_map_mask.png",
        result=review_payload,
        title="五号一楼上方走廊几何修复对齐检查",
    )
    webbrowser.open_new_tab(review_page.resolve().as_uri())
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
