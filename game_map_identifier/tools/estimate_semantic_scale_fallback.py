from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from estimate_per_layout_scales import _index_candidates
from src.config import load_project_config
from src.gui import resolve_floor_template_path
from game_map_localizer.src.color_segmenter import SegmentationResult, segment_map
from game_map_localizer.src.masked_matcher import match_single_frame
from game_map_localizer.src.roi_extractor import component_content_bbox
from game_map_localizer.src.template_preprocessor import load_processed_template
from game_map_localizer.src.utils import imread_unicode, imwrite_unicode, load_yaml


@dataclass
class SemanticEstimate:
    map_id: str
    sample_dir: str
    roi_path: str
    scale: float | None
    best_position: list[int] | None
    observation_bbox: list[int]
    score: float
    stage1_score: float | None
    review_score: float | None
    scale_margin: float
    structure_pixels: int
    overlay_path: str | None


def _crop_segmentation(segmentation: SegmentationResult, bbox: tuple[int, int, int, int]) -> SegmentationResult:
    x, y, width, height = bbox

    def crop(value):
        return value[y : y + height, x : x + width].copy() if value is not None else None

    return SegmentationResult(**{name: crop(getattr(segmentation, name)) for name in SegmentationResult.__dataclass_fields__})


def _structure_rank(sample_dir: Path, cfg: dict) -> tuple[float, int, int]:
    roi_path = sample_dir / "original_roi.png"
    if not roi_path.exists():
        roi_path = sample_dir / "input_roi.png"
    roi = imread_unicode(roi_path)
    if roi is None:
        return (-1.0, 0, 0)
    segmentation = segment_map(roi, cfg)
    pixels = int(cv2.countNonZero(segmentation.map_mask))
    x, y, width, height = component_content_bbox(segmentation.map_mask, padding=0, min_area=300)
    coverage = width * height
    # Pixel count measures explored structure; bbox coverage favors observations
    # spanning distant portions of the layout instead of one dense room.
    return (float(pixels + 0.08 * coverage), pixels, coverage)


def _run_search(template, observation, cfg: dict, scale_min: float, scale_max: float, step: float):
    search_cfg = copy.deepcopy(cfg)
    search_cfg.update(
        {
            "fixed_scale": None,
            "scale_min": scale_min,
            "scale_max": scale_max,
            "scale_step": step,
            "top_k": 12,
            "candidate_pool_size": 8,
            "geometric_review_enabled": True,
            "enable_particle_filter": False,
        }
    )
    return match_single_frame(template=template, observation=observation, cfg=search_cfg, player_roi=None)


def _scale_margin(result) -> float:
    if not result.top_k_candidates:
        return 0.0
    best = result.top_k_candidates[0]
    alternatives = [item.score for item in result.top_k_candidates[1:] if abs(item.scale - best.scale) >= 0.004]
    return float(best.score - max(alternatives)) if alternatives else float(best.score)


def _estimate(map_id: str, sample_dir: Path, clean_template: np.ndarray, processed_template, cfg: dict, output_dir: Path, index: int):
    roi_path = sample_dir / "original_roi.png"
    if not roi_path.exists():
        roi_path = sample_dir / "input_roi.png"
    roi = imread_unicode(roi_path)
    if roi is None:
        return SemanticEstimate(map_id, str(sample_dir), str(roi_path), None, None, [0, 0, 0, 0], 0.0, None, None, 0.0, 0, None)
    segmentation = segment_map(roi, cfg)
    bbox = component_content_bbox(segmentation.map_mask, padding=16, min_area=300)
    observation = _crop_segmentation(segmentation, bbox)
    coarse = _run_search(processed_template, observation, cfg, 0.52, 0.90, 0.01)
    if coarse.best_scale is None:
        return SemanticEstimate(map_id, str(sample_dir), str(roi_path), None, None, list(bbox), 0.0, None, None, 0.0, int(cv2.countNonZero(segmentation.map_mask)), None)
    refine_min = max(0.50, float(coarse.best_scale) - 0.015)
    refine_max = min(0.92, float(coarse.best_scale) + 0.015)
    result = _run_search(processed_template, observation, cfg, refine_min, refine_max, 0.001)
    if result.best_scale is None or result.best_position is None or not result.top_k_candidates:
        return SemanticEstimate(map_id, str(sample_dir), str(roi_path), None, None, list(bbox), 0.0, None, None, 0.0, int(cv2.countNonZero(segmentation.map_mask)), None)
    best = result.top_k_candidates[0]
    x, y, _width, _height = bbox
    crop_x, crop_y = processed_template.crop_offset
    matrix = np.float32(
        [
            [result.best_scale, 0.0, result.best_position[0] - result.best_scale * x + crop_x],
            [0.0, result.best_scale, result.best_position[1] - result.best_scale * y + crop_y],
        ]
    )
    size = (clean_template.shape[1], clean_template.shape[0])
    warped = cv2.warpAffine(roi, matrix, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(segmentation.map_mask, matrix, size, flags=cv2.INTER_NEAREST) > 0
    overlay = clean_template.copy()
    mixed = cv2.addWeighted(clean_template, 0.50, warped, 0.50, 0.0)
    overlay[mask] = mixed[mask]
    overlay_path = output_dir / f"{map_id}_candidate_{index}.png"
    imwrite_unicode(overlay_path, overlay)
    return SemanticEstimate(
        map_id=map_id,
        sample_dir=str(sample_dir),
        roi_path=str(roi_path),
        scale=float(result.best_scale),
        best_position=[int(result.best_position[0]), int(result.best_position[1])],
        observation_bbox=list(bbox),
        score=float(best.score),
        stage1_score=float(best.stage1_score) if best.stage1_score is not None else None,
        review_score=float(best.review_score) if best.review_score is not None else None,
        scale_margin=_scale_margin(result),
        structure_pixels=int(cv2.countNonZero(segmentation.map_mask)),
        overlay_path=str(overlay_path),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--output", default=str(ROOT / "assets" / "debug" / "semantic_scale_fallback"))
    parser.add_argument("--map-ids", nargs="+", required=True)
    parser.add_argument("--samples-per-layout", type=int, default=2)
    parser.add_argument("--candidate-offset", type=int, default=0)
    parser.add_argument("--rerank-structure", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    project = load_project_config(app_config_path=Path(args.config))
    cfg = load_yaml(REPO_ROOT / "game_map_localizer" / "config.yaml")
    candidates = _index_candidates(200)
    report: dict[str, list[dict]] = {}
    for map_id in args.map_ids:
        floor = "2nd" if map_id.endswith("_2nd") else "1st"
        template_path = resolve_floor_template_path(project.app, map_id, floor)
        clean_template = imread_unicode(template_path) if template_path is not None else None
        all_sample_dirs = candidates.get(map_id, [])
        if args.rerank_structure:
            ranked = [(_structure_rank(sample_dir, cfg), sample_dir) for sample_dir in all_sample_dirs]
            all_sample_dirs = [sample_dir for _rank, sample_dir in sorted(ranked, key=lambda item: item[0], reverse=True)]
        start = max(0, args.candidate_offset)
        sample_dirs = all_sample_dirs[start : start + max(1, args.samples_per_layout)]
        if clean_template is None or not sample_dirs:
            report[map_id] = []
            print(f"{map_id}: no usable template/ROI", flush=True)
            continue
        processed = load_processed_template(REPO_ROOT / "game_map_localizer" / "templates_processed", map_id)
        estimates = []
        for index, sample_dir in enumerate(sample_dirs, start + 1):
            estimate = _estimate(map_id, sample_dir, clean_template, processed, cfg, output_dir, index)
            estimates.append(asdict(estimate))
            print(
                f"{map_id} candidate {index}: scale={estimate.scale} score={estimate.score:.4f} "
                f"margin={estimate.scale_margin:.4f} sample={sample_dir.name}",
                flush=True,
            )
        report[map_id] = estimates
        with (output_dir / "report.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
