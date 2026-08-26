"""Search and review nightmare layout 04 scales from the latest three-floor session.

This is review-only: confirmed-scale files are never written by this tool.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LOCALIZER = ROOT.parent / "game_map_localizer"
if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

from localize_frame import localize_image  # noqa: E402
from src.template_preprocessor import load_processed_template  # noqa: E402


SESSION_DIRS = {
    "nightmare_04_2nd": ROOT / "assets" / "debug" / "semantic_cv_location" / "20260823_104801_851_nightmare_04_2nd",
    "nightmare_04_1st": ROOT / "assets" / "debug" / "semantic_cv_location" / "20260823_105217_984_nightmare_04_1st",
    "nightmare_04_b1": ROOT / "assets" / "debug" / "semantic_cv_location" / "20260823_105538_331_nightmare_04_b1",
}
SEARCH_WINDOWS = {
    "nightmare_04_2nd": (0.70, 0.86),
    "nightmare_04_1st": (0.64, 0.81),
    "nightmare_04_b1": (1.88, 2.25),
}
OUT = ROOT / "assets" / "debug" / "nightmare_04_latest_session_scale_review"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    layouts: dict[str, dict] = {}
    for map_id, session_dir in SESSION_DIRS.items():
        roi_path = session_dir / "input_roi.png"
        runtime_path = session_dir / "config_runtime.json"
        if not roi_path.exists() or not runtime_path.exists():
            raise RuntimeError(f"missing current-session ROI/config for {map_id}: {session_dir}")
        cfg = read_json(runtime_path)
        lower, upper = SEARCH_WINDOWS[map_id]
        output_dir = OUT / map_id
        cfg.update(
            {
                "output_dir": str(output_dir),
                "output_dir_direct": True,
                "fixed_scale": None,
                "per_layout_scale_path": "",
                "scale_min": lower,
                "scale_max": upper,
                "scale_step": 0.02,
                "adaptive_scale_refine_enabled": True,
                "adaptive_scale_coarse_fast_mode_enabled": False,
                "adaptive_scale_staged_fine_enabled": False,
                "adaptive_scale_fine_relative_radius": 0.025,
                "adaptive_scale_fine_step": 0.001,
                "save_debug_images": True,
                "save_full_debug_images": False,
                "enable_particle_filter": False,
            }
        )
        result = localize_image(
            "config.yaml",
            str(roi_path),
            map_id,
            config_data=cfg,
            write_result=True,
            emit_console=False,
        )
        best_position = result.get("best_position")
        observation_bbox = result.get("observation_bbox")
        scale = result.get("best_scale")
        if not (
            isinstance(best_position, (list, tuple))
            and len(best_position) >= 2
            and isinstance(observation_bbox, (list, tuple))
            and len(observation_bbox) >= 2
            and isinstance(scale, (int, float))
            and float(scale) > 0
        ):
            raise RuntimeError(f"scale search did not produce an aligned candidate for {map_id}")
        processed = load_processed_template(Path(str(cfg["processed_template_dir"])), map_id)
        value = float(scale)
        matrix = [
            [value, 0.0, float(best_position[0]) - value * float(observation_bbox[0]) + float(processed.crop_offset[0])],
            [0.0, value, float(best_position[1]) - value * float(observation_bbox[1]) + float(processed.crop_offset[1])],
        ]
        candidates = result.get("top_k_candidates") if isinstance(result.get("top_k_candidates"), list) else []
        best_score = candidates[0].get("score") if candidates and isinstance(candidates[0], dict) else None
        layouts[map_id] = {
            "status": "reliable",
            "method": "latest_session_semantic_cv_coarse_fine_scale_search",
            "scale": value,
            "roi_path": str(roi_path),
            "sample_dir": str(output_dir),
            "source_session_dir": str(session_dir),
            "initial_scale_translation_affine": matrix,
            "score": best_score,
            "search_window": [lower, upper],
            "top_candidates": candidates[:4],
        }
        print(f"{map_id}: scale={value:.9f} score={best_score}")
    recommendation = {
        "version": 1,
        "description": "Review-only scale candidates from the latest nightmare_04 three-floor localization session.",
        "layouts": layouts,
    }
    recommendations_path = OUT / "recommendations.json"
    recommendations_path.write_text(json.dumps(recommendation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(recommendations_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
