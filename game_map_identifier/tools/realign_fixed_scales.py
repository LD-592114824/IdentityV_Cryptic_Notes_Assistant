from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
LOCALIZER_ROOT = REPO_ROOT / "game_map_localizer"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_roi_to_template_alignment import _recommendation_roi_path
from game_map_localizer.src.color_segmenter import SegmentationResult, segment_map
from game_map_localizer.src.masked_matcher import match_single_frame
from game_map_localizer.src.roi_extractor import component_content_bbox
from game_map_localizer.src.template_preprocessor import load_processed_template
from game_map_localizer.src.utils import imread_unicode, load_yaml


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        value = json.load(file)
    return value if isinstance(value, dict) else {}


def _crop_segmentation(segmentation: SegmentationResult, bbox: tuple[int, int, int, int]) -> SegmentationResult:
    x, y, width, height = bbox

    def crop(value):
        return value[y : y + height, x : x + width].copy() if value is not None else None

    return SegmentationResult(
        **{name: crop(getattr(segmentation, name)) for name in SegmentationResult.__dataclass_fields__}
    )


def _align(map_id: str, item: dict, cfg: dict, processed_dir: Path) -> dict:
    scale = float(item["scale"])
    roi_path = _recommendation_roi_path(item)
    if roi_path is None:
        raise RuntimeError("ROI path cannot be resolved")
    roi = imread_unicode(roi_path)
    if roi is None:
        raise RuntimeError(f"ROI cannot be read: {roi_path}")
    segmentation = segment_map(roi, cfg)
    bbox = component_content_bbox(segmentation.map_mask, padding=16, min_area=300)
    observation = _crop_segmentation(segmentation, bbox)
    processed = load_processed_template(processed_dir, map_id)
    search_cfg = copy.deepcopy(cfg)
    search_cfg.update(
        {
            "fixed_scale": scale,
            "top_k": 8,
            "candidate_pool_size": 48,
            "candidate_border_padding": 256,
            "geometric_review_enabled": True,
            "enable_particle_filter": False,
        }
    )
    result = match_single_frame(
        template=processed,
        observation=observation,
        cfg=search_cfg,
        player_roi=None,
    )
    if result.best_position is None or not result.top_k_candidates:
        raise RuntimeError("global translation search returned no candidate")
    x, y, width, height = bbox
    crop_x, crop_y = processed.crop_offset
    best_x, best_y = result.best_position
    translation_x = float(best_x) - scale * float(x) + float(crop_x)
    translation_y = float(best_y) - scale * float(y) + float(crop_y)
    best = result.top_k_candidates[0]
    runner_up = result.top_k_candidates[1].score if len(result.top_k_candidates) > 1 else 0.0
    return {
        "status": item["status"],
        "scale": scale,
        "method": "fixed_scale_global_semantic_translation_search",
        "scale_source_method": item.get("method"),
        "sample_dir": str(roi_path.parent),
        "roi_path": str(roi_path),
        "observation_bbox": [int(x), int(y), int(width), int(height)],
        "best_position_processed_template": [int(best_x), int(best_y)],
        "processed_template_crop_offset": [int(crop_x), int(crop_y)],
        "alignment_score": float(best.score),
        "alignment_runner_up_score": float(runner_up),
        "alignment_margin": float(best.score - runner_up),
        "initial_scale_translation_affine": [
            [scale, 0.0, translation_x],
            [0.0, scale, translation_y],
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recommendations",
        default=str(ROOT / "assets" / "debug" / "per_layout_scale_recommendations.json"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "assets" / "debug" / "fixed_scale_auto_alignment" / "recommendations.json"),
    )
    args = parser.parse_args()
    source_path = Path(args.recommendations)
    source = _read_json(source_path)
    cfg = load_yaml(LOCALIZER_ROOT / "config.yaml")
    processed_dir = LOCALIZER_ROOT / "templates_processed"
    layouts: dict[str, dict] = {}
    failures: dict[str, str] = {}
    candidates = [
        (map_id, item)
        for map_id, item in source.get("layouts", {}).items()
        if isinstance(item, dict)
        and item.get("status") in {"reliable", "needs_manual_confirmation"}
        and item.get("scale") is not None
    ]
    for index, (map_id, item) in enumerate(candidates, 1):
        try:
            layouts[map_id] = _align(map_id, item, cfg, processed_dir)
            aligned = layouts[map_id]
            print(
                f"[{index:02d}/{len(candidates)}] {map_id} scale={aligned['scale']:.9f} "
                f"score={aligned['alignment_score']:.4f} margin={aligned['alignment_margin']:.4f}",
                flush=True,
            )
        except Exception as exc:
            failures[map_id] = str(exc)
            print(f"[{index:02d}/{len(candidates)}] {map_id} FAILED: {exc}", flush=True)
    output = {
        "version": 1,
        "description": "Fixed per-layout scales with freshly searched translation for visual review only.",
        "scale_source": str(source_path.resolve()),
        "scale_optimization_performed": False,
        "rotation_optimization_performed": False,
        "affine_optimization_performed": False,
        "translation_search_performed": True,
        "layouts": layouts,
        "failures": failures,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
    print(f"aligned={len(layouts)} failed={len(failures)} saved={output_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
