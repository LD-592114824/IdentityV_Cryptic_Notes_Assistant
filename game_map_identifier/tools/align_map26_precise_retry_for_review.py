from __future__ import annotations

import argparse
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
FIT_PATH = BASE / "map_26_2nd" / "manual_precise_retry_scale_fit.json"
SELECTION_PATH = BASE / "map_26_2nd" / "manual_roi_selection.json"
OUTPUT_PATH = BASE / "map_26_2nd" / "manual_precise_retry_scale_review.json"
LOCALIZER_ROOT = REPO_ROOT / "game_map_localizer"


def read(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def main() -> int:
    parser = argparse.ArgumentParser(description="Search a scale-only map_26_2nd review translation.")
    parser.add_argument("--fit", default=str(FIT_PATH))
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    parser.add_argument("--scale-source-method", default="precise_retry_manual_point_pairs_scale_only")
    args = parser.parse_args()
    fit = read(Path(args.fit))
    selection = read(SELECTION_PATH)
    cfg = load_yaml(LOCALIZER_ROOT / "config.yaml")
    source = {
        "status": "needs_manual_confirmation",
        "scale": fit["scale"],
        "method": args.scale_source_method,
        "roi_path": selection["roi_path"],
    }
    aligned = _align("map_26_2nd", source, cfg, LOCALIZER_ROOT / "templates_processed")
    aligned["point_fit_rms_residual_px"] = fit["rms_residual_px"]
    aligned["point_fit_max_residual_px"] = fit["max_residual_px"]
    aligned["use_calibration_translation"] = False
    aligned["use_calibration_rotation"] = False
    aligned["use_calibration_affine"] = False
    report = {
        "version": 1,
        "description": "map_26_2nd scale with freshly searched translation for review.",
        "layouts": {"map_26_2nd": aligned},
        "failures": {},
    }
    output_path = Path(args.output)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(aligned, ensure_ascii=False, indent=2))
    print(f"saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
