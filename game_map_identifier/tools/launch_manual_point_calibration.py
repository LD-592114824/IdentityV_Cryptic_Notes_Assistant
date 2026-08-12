from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from calibrate_roi_to_template_transform import main
from src.config import load_project_config
from src.gui import resolve_floor_template_path


def run() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map-id", required=True)
    parser.add_argument("--output-name", default="manual_selected_point_pairs.json")
    parser.add_argument("--save-key", default="manual_selected_roi")
    parser.add_argument("--window-title-suffix", default="manual_scale_calibration")
    args = parser.parse_args()

    selection_path = ROOT / "assets" / "debug" / "manual_scale_calibration" / args.map_id / "manual_roi_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8-sig"))
    map_id = str(selection["map_id"])
    if map_id != args.map_id:
        raise RuntimeError(f"Selection map mismatch: expected {args.map_id}, got {map_id}")

    unknown_path = Path(str(selection["roi_path"]))
    floor = "2nd" if map_id.endswith("_2nd") else "1st"
    project = load_project_config(app_config_path=ROOT / "config" / "config.json")
    template_path = resolve_floor_template_path(project.app, map_id, floor)
    output_path = ROOT / "assets" / "debug" / "manual_scale_calibration" / map_id / args.output_name

    if not unknown_path.is_file():
        raise RuntimeError(f"Selected ROI is unavailable: {unknown_path}")
    if template_path is None or not template_path.is_file():
        raise RuntimeError(f"Clean collection template is unavailable: {template_path}")

    sys.argv = [
        "calibrate_roi_to_template_transform.py",
        "--map-id",
        map_id,
        "--unknown-image",
        str(unknown_path),
        "--template",
        str(template_path),
        "--output",
        str(output_path),
        "--per-map",
        "--save-key",
        args.save_key,
        "--window-title",
        f"{map_id}_{args.window_title_suffix}",
    ]
    return main()


if __name__ == "__main__":
    raise SystemExit(run())
