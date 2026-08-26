"""Publish reviewed full-coffin Zhanshi routes without replacing the fast set."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REBUILD_ROOT = ROOT / "assets" / "debug" / "nightmare_zhanshi_full_coffin_rebuild"
CANDIDATES = ROOT / "config" / "nightmare_zhanshi_full_coffin_route_map_affines_candidates.json"
ASSET_DIR = ROOT / "assets" / "nightmare_route_maps_zhanshi_full_coffin_rebuilt"
RUNTIME = ROOT / "config" / "nightmare_zhanshi_full_coffin_route_map_affines.json"
APP_CONFIG = ROOT / "config" / "config.json"


def image_size(path: Path) -> tuple[int, int]:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read image: {path}")
    return image.shape[1], image.shape[0]


def main() -> int:
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8-sig"))
    maps = candidates.get("maps") if isinstance(candidates, dict) else None
    if not isinstance(maps, dict) or len(maps) != 39 or candidates.get("failures"):
        raise RuntimeError("full-coffin candidates must contain 39 successful floor records")
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    for layout in range(1, 14):
        source = REBUILD_ROOT / f"map_{layout:02d}" / f"{layout}_rebuilt_clean_geometry.png"
        target = ASSET_DIR / f"{layout}.png"
        if not source.is_file():
            raise RuntimeError(f"missing full-coffin rebuilt route: {source}")
        original_size = image_size(source)
        shutil.copy2(source, target)
        if image_size(target) != original_size:
            raise RuntimeError(f"asset copy verification failed: {target}")

    deployed_maps: dict[str, dict] = {}
    for map_id, record in maps.items():
        if not isinstance(record, dict):
            raise RuntimeError(f"invalid candidate record: {map_id}")
        layout = int(map_id.split("_")[1])
        deployed = dict(record)
        deployed["route_image"] = f"assets/nightmare_route_maps_zhanshi_full_coffin_rebuilt/{layout}.png"
        deployed["source"] = "reviewed_full_coffin_clean_template_rebuild"
        deployed["selection"] = {
            **dict(record.get("selection", {})),
            "selected_model": "reviewed_full_coffin_clean_template_rebuild",
            "reason": "visual-acceptance candidate for full-coffin routes; per-floor route semantics were locally reprojected onto current clean-template geometry.",
        }
        deployed_maps[map_id] = deployed
    RUNTIME.write_text(
        json.dumps(
            {
                "version": 1,
                "description": "Runtime Nightmare Zhanshi full-coffin routes rebuilt on current clean-template geometry.",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "maps": deployed_maps,
                "source_candidates": str(CANDIDATES),
                "asset_directory": "assets/nightmare_route_maps_zhanshi_full_coffin_rebuilt",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    app = json.loads(APP_CONFIG.read_text(encoding="utf-8-sig"))
    app.setdefault("nightmare_zhanshi_fast_route_maps_dir", app.get("nightmare_zhanshi_route_maps_dir", "assets/nightmare_route_maps_zhanshi_rebuilt"))
    app.setdefault("nightmare_zhanshi_fast_route_affine_path", app.get("nightmare_zhanshi_route_affine_path", "config/nightmare_zhanshi_route_map_affines.json"))
    app.setdefault("nightmare_zhanshi_route_variant", "fast")
    app["nightmare_zhanshi_full_coffin_route_maps_dir"] = "assets/nightmare_route_maps_zhanshi_full_coffin_rebuilt"
    app["nightmare_zhanshi_full_coffin_route_affine_path"] = "config/nightmare_zhanshi_full_coffin_route_map_affines.json"
    APP_CONFIG.write_text(json.dumps(app, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"assets": str(ASSET_DIR), "asset_count": 13, "runtime_config": str(RUNTIME), "map_count": len(deployed_maps)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
