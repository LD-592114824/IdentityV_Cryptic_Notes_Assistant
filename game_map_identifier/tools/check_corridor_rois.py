from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_raw_maps_json


def main() -> int:
    maps = load_raw_maps_json(ROOT)
    missing: list[str] = []
    present: list[str] = []
    for map_id in sorted(maps):
        item = maps[map_id]
        if item.get("door_1_corridor_roi") is None:
            missing.append(map_id)
        else:
            present.append(map_id)

    print(f"door_1_corridor_roi 已标注：{len(present)} / {len(maps)}")
    if present:
        print("已标注：", ", ".join(present))
    if missing:
        print("未标注：", ", ".join(missing))
        print("\n标注命令：")
        print("python tools/roi_annotator.py --roi-key door_1_corridor_roi")
        return 1
    print("全部地图都已标注 door_1_corridor_roi。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
