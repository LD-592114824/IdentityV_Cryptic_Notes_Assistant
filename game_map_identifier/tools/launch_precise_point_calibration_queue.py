from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = Path(__file__).resolve().parent / "launch_manual_point_calibration.py"
MAP_IDS = ["map_19_2nd", "map_20_2nd", "map_21_1st", "map_26_2nd"]
STATUS_PATH = (
    ROOT / "assets" / "debug" / "manual_scale_calibration" / "precise_point_queue_20260801.json"
)


def save_status(status: dict) -> None:
    STATUS_PATH.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    status = {
        "version": 1,
        "description": "Precise zoomable point-pair recalibration. Derived translation/rotation/affine are not used.",
        "layouts": {map_id: {"status": "pending"} for map_id in MAP_IDS},
    }
    save_status(status)
    for index, map_id in enumerate(MAP_IDS, 1):
        output = (
            ROOT / "assets" / "debug" / "manual_scale_calibration" / map_id / "manual_precise_point_pairs.json"
        )
        print(f"[{index}/{len(MAP_IDS)}] {map_id}: opening precise calibration", flush=True)
        completed = subprocess.run(
            [
                sys.executable,
                str(LAUNCHER),
                "--map-id",
                map_id,
                "--output-name",
                output.name,
                "--save-key",
                "manual_precise_roi",
                "--window-title-suffix",
                "precise_scale_calibration",
            ],
            cwd=ROOT.parent,
            check=False,
        )
        if completed.returncode != 0 or not output.is_file():
            status["layouts"][map_id]["status"] = "paused"
            save_status(status)
            print(f"{map_id}: cancelled; queue paused", flush=True)
            return 1
        status["layouts"][map_id] = {"status": "saved", "point_pairs_path": str(output)}
        save_status(status)
    print("all precise calibrations completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
