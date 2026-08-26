"""Apply reviewed Difficulty Zhanshi full-coffin affines to numbered fast routes."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FULL_COFFIN_AFFINES = ROOT / "config" / "zhanshi_route_map_affines.json"
FAST_ROUTES = ROOT / "assets" / "difficulty_zhanshi_fast_routes_numbered"
OUTPUT = ROOT / "config" / "difficulty_zhanshi_fast_route_map_affines_candidates.json"


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read route image: {path}")
    return image


def numbered_route_path(layout: int) -> Path | None:
    for extension in (".jpg", ".png", ".jpeg"):
        candidate = FAST_ROUTES / f"map_{layout:02d}{extension}"
        if candidate.is_file():
            return candidate
    return None


def main() -> int:
    source = json.loads(FULL_COFFIN_AFFINES.read_text(encoding="utf-8-sig"))
    source_maps = source.get("maps") if isinstance(source, dict) else None
    if not isinstance(source_maps, dict):
        raise RuntimeError("current full-coffin affine configuration has no maps object")
    maps: dict[str, dict] = {}
    failures: list[dict[str, str]] = []
    for layout in range(1, 29):
        route_path = numbered_route_path(layout)
        if route_path is None:
            failures.append({"layout": f"map_{layout:02d}", "error": "numbered fast route is missing"})
            continue
        image = read_image(route_path)
        for floor in ("1st", "2nd"):
            map_id = f"map_{layout:02d}_{floor}"
            source_record = source_maps.get(map_id)
            if not isinstance(source_record, dict):
                failures.append({"map_id": map_id, "error": "full-coffin affine is missing"})
                continue
            record = dict(source_record)
            record["route_image"] = str(route_path)
            record["source"] = "manual_numbered_difficulty_zhanshi_fast_route_with_full_coffin_affine"
            record["fit_model"] = "reused_reviewed_full_coffin_template_to_route_affine_for_fast_route_visual_review"
            metrics = dict(record.get("metrics", {}))
            metrics["full_coffin_route_image"] = source_record.get("route_image")
            metrics["fast_route_size"] = [int(image.shape[1]), int(image.shape[0])]
            record["metrics"] = metrics
            record["selection"] = {
                "selected_model": "reused_full_coffin_affine_for_fast_route_review",
                "reason": "user requested visual review of the manually numbered fast route using the reviewed full-coffin matrix without recalibration.",
            }
            maps[map_id] = record
    payload = {
        "version": 1,
        "description": "Review-only Difficulty Zhanshi fast-route candidates using current full-coffin matrices.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": maps,
        "failures": failures,
        "source_full_coffin_affines": str(FULL_COFFIN_AFFINES),
        "fast_route_directory": str(FAST_ROUTES),
        "ignored_assets": ["map_29"],
        "runtime_unchanged": True,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "maps": len(maps), "failures": len(failures), "ignored": "map_29"}, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
