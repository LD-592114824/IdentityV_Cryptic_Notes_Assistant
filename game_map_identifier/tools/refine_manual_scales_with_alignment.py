from __future__ import annotations

import copy
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
LOCALIZER_ROOT = REPO_ROOT / "game_map_localizer"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from game_map_localizer.src.color_segmenter import SegmentationResult, segment_map
from game_map_localizer.src.masked_matcher import match_single_frame
from game_map_localizer.src.roi_extractor import component_content_bbox
from game_map_localizer.src.template_preprocessor import load_processed_template
from game_map_localizer.src.utils import imread_unicode, load_yaml

CALIBRATION_ROOT = ROOT / "assets" / "debug" / "manual_scale_calibration"
FIT_REPORT = CALIBRATION_ROOT / "manual_scale_fit_report_20260801.json"
QUEUE_PATH = CALIBRATION_ROOT / "recalibration_queue_20260801.json"
OUTPUT_PATH = CALIBRATION_ROOT / "manual_scale_alignment_refinement_20260801.json"


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def _crop(segmentation: SegmentationResult, bbox: tuple[int, int, int, int]) -> SegmentationResult:
    x, y, width, height = bbox

    def crop(value):
        return value[y : y + height, x : x + width].copy() if value is not None else None

    return SegmentationResult(
        **{name: crop(getattr(segmentation, name)) for name in SegmentationResult.__dataclass_fields__}
    )


def _point_fit(source: np.ndarray, target: np.ndarray, scale: float) -> tuple[float, float]:
    translation = np.mean(target - scale * source, axis=0)
    errors = np.linalg.norm(scale * source + translation - target, axis=1)
    return float(np.sqrt(np.mean(errors**2))), float(np.max(errors))


def _search_one(scale: float, processed, observation, cfg: dict, bbox: tuple[int, int, int, int]) -> dict:
    search_cfg = copy.deepcopy(cfg)
    search_cfg.update(
        {
            "fixed_scale": float(scale),
            "top_k": 8,
            "candidate_pool_size": 16,
            "candidate_border_padding": 256,
            "geometric_review_enabled": True,
            "enable_particle_filter": False,
        }
    )
    result = match_single_frame(template=processed, observation=observation, cfg=search_cfg, player_roi=None)
    if result.best_position is None or not result.top_k_candidates:
        return {"scale": float(scale), "failed": True}
    best = result.top_k_candidates[0]
    runner_up = result.top_k_candidates[1].score if len(result.top_k_candidates) > 1 else 0.0
    x, y, _width, _height = bbox
    crop_x, crop_y = processed.crop_offset
    tx = float(result.best_position[0]) - float(scale) * x + crop_x
    ty = float(result.best_position[1]) - float(scale) * y + crop_y
    return {
        "scale": float(scale),
        "failed": False,
        "alignment_score": float(best.score),
        "stage1_score": float(best.stage1_score) if best.stage1_score is not None else None,
        "review_score": float(best.review_score) if best.review_score is not None else None,
        "alignment_margin": float(best.score - runner_up),
        "best_position_processed_template": [int(result.best_position[0]), int(result.best_position[1])],
        "display_translation": [tx, ty],
    }


def _scale_values(center: float, radius: float, step: float) -> list[float]:
    count = int(round(2.0 * radius / step))
    return [center - radius + index * step for index in range(count + 1)]


def _prepare(map_id: str, queue_item: dict, cfg: dict):
    roi_path = Path(str(queue_item["selected_roi"]))
    roi = imread_unicode(roi_path)
    if roi is None:
        raise RuntimeError(f"cannot read ROI: {roi_path}")
    segmentation = segment_map(roi, cfg)
    bbox = component_content_bbox(segmentation.map_mask, padding=16, min_area=300)
    observation = _crop(segmentation, bbox)
    processed = load_processed_template(LOCALIZER_ROOT / "templates_processed", map_id)
    point_data = _read_json(CALIBRATION_ROOT / map_id / "manual_selected_point_pairs.json")
    transform = point_data["transforms"]["manual_selected_roi"]
    source = np.asarray(transform["unknown_points"], dtype=np.float64)
    target = np.asarray(transform["template_points"], dtype=np.float64)
    return roi_path, bbox, observation, processed, source, target


def _run_scales(scales, processed, observation, cfg, bbox, workers: int = 4) -> list[dict]:
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_search_one, scale, processed, observation, cfg, bbox): scale for scale in scales
        }
        for future in as_completed(futures):
            rows.append(future.result())
    return sorted(rows, key=lambda row: row["scale"])


def main() -> int:
    fits = _read_json(FIT_REPORT)["layouts"]
    queue = _read_json(QUEUE_PATH)["scale_recalibration"]
    cfg = load_yaml(LOCALIZER_ROOT / "config.yaml")
    layouts = {}
    for index, (map_id, fit) in enumerate(fits.items(), 1):
        center = float(fit["scale"])
        roi_path, bbox, observation, processed, source, target = _prepare(map_id, queue[map_id], cfg)
        coarse = _run_scales(_scale_values(center, 0.012, 0.001), processed, observation, cfg, bbox)
        successful = [row for row in coarse if not row["failed"]]
        structure_coarse = max(successful, key=lambda row: row["alignment_score"])
        fine_center = float(structure_coarse["scale"])
        fine = _run_scales(_scale_values(fine_center, 0.001, 0.0002), processed, observation, cfg, bbox)
        candidates_by_scale = {round(row["scale"], 9): row for row in coarse + fine}
        candidates = sorted(candidates_by_scale.values(), key=lambda row: row["scale"])
        for row in candidates:
            row["point_rms_px"], row["point_max_px"] = _point_fit(source, target, float(row["scale"]))
            row["scale_delta_from_point_fit"] = float(row["scale"] - center)
        successful = [row for row in candidates if not row["failed"]]
        structure_best = max(successful, key=lambda row: row["alignment_score"])
        eligible = [
            row
            for row in successful
            if row["point_rms_px"] <= float(fit["rms_residual_px"]) + 0.50
            and row["point_max_px"] <= float(fit["max_residual_px"]) + 0.75
        ]
        constrained = max(eligible, key=lambda row: row["alignment_score"])
        point_row = min(successful, key=lambda row: abs(row["scale"] - center))
        improvement = float(constrained["alignment_score"] - point_row["alignment_score"])
        delta = abs(float(constrained["scale"] - center))
        recommend_adjustment = bool(improvement >= 0.01 and delta >= 0.0004)
        recommended = constrained if recommend_adjustment else point_row
        layouts[map_id] = {
            "roi_path": str(roi_path),
            "point_fit_scale": center,
            "point_fit_rms_px": float(fit["rms_residual_px"]),
            "point_fit_max_px": float(fit["max_residual_px"]),
            "point_scale_alignment": point_row,
            "structure_best": structure_best,
            "anchor_constrained_structure_best": constrained,
            "recommended": recommended,
            "recommend_adjustment": recommend_adjustment,
            "alignment_score_improvement": improvement,
            "constraint": "point RMS <= original + 0.50 px and max <= original + 0.75 px",
            "candidates": candidates,
            "use_calibration_translation": False,
            "use_calibration_rotation": False,
            "use_calibration_affine": False,
        }
        print(
            f"[{index}/9] {map_id}: point={center:.9f} score={point_row['alignment_score']:.4f} "
            f"constrained={constrained['scale']:.9f} score={constrained['alignment_score']:.4f} "
            f"recommended={recommended['scale']:.9f} adjust={recommend_adjustment}",
            flush=True,
        )
    report = {
        "version": 1,
        "description": "Local scale refinement using fresh global translation alignment; scale only is recommended.",
        "coarse_search": {"radius": 0.012, "step": 0.001},
        "fine_search": {"radius": 0.001, "step": 0.0002},
        "layouts": layouts,
    }
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
