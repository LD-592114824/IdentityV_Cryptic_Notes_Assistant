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
from realign_fixed_scales import _align


BASE = ROOT / "assets" / "debug" / "manual_scale_calibration"
FIT_REPORT = BASE / "precise_manual_scale_fit_report_20260801.json"
QUEUE_PATH = BASE / "recalibration_queue_20260801.json"
OUTPUT = BASE / "precise_manual_scale_review_20260801.json"
LOCALIZER_ROOT = REPO_ROOT / "game_map_localizer"


def read(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def main() -> int:
    fits = read(FIT_REPORT)["layouts"]
    queue = read(QUEUE_PATH)["scale_recalibration"]
    cfg = load_yaml(LOCALIZER_ROOT / "config.yaml")
    layouts = {}
    failures = {}
    for map_id, fit in fits.items():
        item = {
            "status": "needs_manual_confirmation",
            "scale": fit["scale"],
            "method": "precise_manual_point_pairs_scale_only",
            "roi_path": queue[map_id]["selected_roi"],
        }
        try:
            aligned = _align(map_id, item, cfg, LOCALIZER_ROOT / "templates_processed")
            aligned["point_fit_rms_residual_px"] = fit["rms_residual_px"]
            aligned["point_fit_max_residual_px"] = fit["max_residual_px"]
            aligned["use_calibration_translation"] = False
            aligned["use_calibration_rotation"] = False
            aligned["use_calibration_affine"] = False
            layouts[map_id] = aligned
            print(
                f"{map_id}: scale={aligned['scale']:.12f} score={aligned['alignment_score']:.4f} "
                f"margin={aligned['alignment_margin']:.4f}"
            )
        except Exception as exc:
            failures[map_id] = str(exc)
            print(f"{map_id}: FAILED {exc}")
    OUTPUT.write_text(
        json.dumps(
            {
                "version": 1,
                "description": "Precise manual scale with freshly searched translation for visual review.",
                "layouts": layouts,
                "failures": failures,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved: {OUTPUT}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
