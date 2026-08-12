from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = ROOT / "assets" / "debug" / "manual_scale_calibration" / "recalibration_queue_20260801.json"
LAUNCHER = Path(__file__).resolve().parent / "launch_manual_point_calibration.py"


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def main() -> int:
    queue = _read_json(QUEUE_PATH)
    layouts = queue["scale_recalibration"]
    for index, map_id in enumerate(layouts, 1):
        output_path = (
            ROOT / "assets" / "debug" / "manual_scale_calibration" / map_id / "manual_selected_point_pairs.json"
        )
        if output_path.is_file():
            layouts[map_id]["status"] = "point_pairs_saved"
            print(f"[{index}/{len(layouts)}] {map_id}: already saved", flush=True)
            continue
        print(f"[{index}/{len(layouts)}] {map_id}: opening calibration window", flush=True)
        completed = subprocess.run(
            [sys.executable, str(LAUNCHER), "--map-id", map_id],
            cwd=ROOT.parent,
            check=False,
        )
        if completed.returncode != 0 or not output_path.is_file():
            layouts[map_id]["status"] = "point_calibration_paused"
            QUEUE_PATH.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{map_id}: calibration cancelled; queue paused", flush=True)
            return 1
        layouts[map_id]["status"] = "point_pairs_saved"
        layouts[map_id]["point_pairs_path"] = str(output_path)
        QUEUE_PATH.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    print("all point calibrations completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
