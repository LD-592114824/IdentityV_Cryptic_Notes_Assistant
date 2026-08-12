from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
TOOLS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from game_map_localizer.src.utils import load_yaml
from refine_manual_scales_with_alignment import (
    CALIBRATION_ROOT,
    FIT_REPORT,
    LOCALIZER_ROOT,
    QUEUE_PATH,
    _prepare,
    _read_json,
    _run_scales,
    _scale_values,
)

OUTPUT_PATH = CALIBRATION_ROOT / "manual_scale_structure_only_refinement_20260801.json"
REVIEW_PATH = CALIBRATION_ROOT / "manual_scale_structure_only_review_20260801.json"


def main() -> int:
    scale_hints = _read_json(FIT_REPORT)["layouts"]
    queue = _read_json(QUEUE_PATH)["scale_recalibration"]
    cfg = load_yaml(LOCALIZER_ROOT / "config.yaml")
    layouts = {}
    review_layouts = {}
    for index, (map_id, fit) in enumerate(scale_hints.items(), 1):
        hint = float(fit["scale"])
        roi_path, bbox, observation, processed, _source, _target = _prepare(map_id, queue[map_id], cfg)
        coarse = _run_scales(_scale_values(hint, 0.040, 0.002), processed, observation, cfg, bbox)
        successful = [row for row in coarse if not row["failed"]]
        coarse_best = max(successful, key=lambda row: row["alignment_score"])
        fine = _run_scales(
            _scale_values(float(coarse_best["scale"]), 0.002, 0.0002),
            processed,
            observation,
            cfg,
            bbox,
        )
        candidates_by_scale = {
            round(row["scale"], 9): row for row in coarse + fine if not row["failed"]
        }
        candidates = sorted(candidates_by_scale.values(), key=lambda row: row["scale"])
        best = max(candidates, key=lambda row: row["alignment_score"])
        low = min(row["scale"] for row in coarse if not row["failed"])
        high = max(row["scale"] for row in coarse if not row["failed"])
        boundary_distance = min(float(best["scale"] - low), float(high - best["scale"]))
        layouts[map_id] = {
            "initial_scale_hint": hint,
            "scale_hint_source": "manual point pairs; not used in scoring",
            "search_range": [low, high],
            "coarse_step": 0.002,
            "fine_step": 0.0002,
            "structure_best": best,
            "distance_from_search_boundary": boundary_distance,
            "candidates": candidates,
            "point_error_used": False,
            "use_calibration_translation": False,
            "use_calibration_rotation": False,
            "use_calibration_affine": False,
        }
        scale = float(best["scale"])
        tx, ty = best["display_translation"]
        review_layouts[map_id] = {
            "status": "needs_manual_confirmation",
            "scale": scale,
            "method": "structure_only_global_translation_scale_search",
            "sample_dir": str(roi_path.parent),
            "roi_path": str(roi_path),
            "alignment_score": best["alignment_score"],
            "alignment_margin": best["alignment_margin"],
            "initial_scale_translation_affine": [
                [scale, 0.0, float(tx)],
                [0.0, scale, float(ty)],
            ],
        }
        print(
            f"[{index}/9] {map_id}: hint={hint:.9f} structure={scale:.9f} "
            f"score={best['alignment_score']:.4f} margin={best['alignment_margin']:.4f} "
            f"boundary_distance={boundary_distance:.4f}",
            flush=True,
        )
    report = {
        "version": 1,
        "description": "Scale refinement ranked only by global semantic structure alignment.",
        "point_error_used": False,
        "translation_search_performed": True,
        "rotation_optimization_performed": False,
        "affine_optimization_performed": False,
        "layouts": layouts,
    }
    review = {
        "version": 1,
        "description": "Structure-only scale candidates with fresh display translation for visual review.",
        "layouts": review_layouts,
    }
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REVIEW_PATH.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUTPUT_PATH}")
    print(f"saved: {REVIEW_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
