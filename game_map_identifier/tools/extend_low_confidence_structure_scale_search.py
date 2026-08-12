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
    LOCALIZER_ROOT,
    QUEUE_PATH,
    _prepare,
    _read_json,
    _run_scales,
)

OUTPUT_PATH = CALIBRATION_ROOT / "low_confidence_structure_scale_extension_20260801.json"
SEARCHES = {
    "map_19_2nd": (0.50, 0.66, 0.002),
    "map_21_1st": (0.55, 0.70, 0.002),
    "map_26_2nd": (0.50, 0.70, 0.002),
}


def values(start: float, stop: float, step: float) -> list[float]:
    return [start + index * step for index in range(int(round((stop - start) / step)) + 1)]


def main() -> int:
    queue = _read_json(QUEUE_PATH)["scale_recalibration"]
    cfg = load_yaml(LOCALIZER_ROOT / "config.yaml")
    layouts = {}
    for index, (map_id, (start, stop, step)) in enumerate(SEARCHES.items(), 1):
        roi_path, bbox, observation, processed, _source, _target = _prepare(map_id, queue[map_id], cfg)
        coarse = _run_scales(values(start, stop, step), processed, observation, cfg, bbox)
        successful = [row for row in coarse if not row["failed"]]
        best = max(successful, key=lambda row: row["alignment_score"])
        fine_scales = values(max(start, best["scale"] - 0.002), min(stop, best["scale"] + 0.002), 0.0002)
        fine = _run_scales(fine_scales, processed, observation, cfg, bbox)
        combined = {round(row["scale"], 9): row for row in coarse + fine if not row["failed"]}
        candidates = sorted(combined.values(), key=lambda row: row["scale"])
        best = max(candidates, key=lambda row: row["alignment_score"])
        layouts[map_id] = {
            "roi_path": str(roi_path),
            "search_range": [start, stop],
            "coarse_step": step,
            "fine_step": 0.0002,
            "structure_best": best,
            "candidates": candidates,
            "point_error_used": False,
        }
        print(
            f"[{index}/3] {map_id}: scale={best['scale']:.9f} score={best['alignment_score']:.4f} "
            f"margin={best['alignment_margin']:.4f}",
            flush=True,
        )
    OUTPUT_PATH.write_text(
        json.dumps({"version": 1, "point_error_used": False, "layouts": layouts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
