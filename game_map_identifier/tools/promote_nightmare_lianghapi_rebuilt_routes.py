"""Promote reviewed rebuilt Nightmare Lianghapi routes into the development app."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REBUILD_ROOT = ROOT / "assets" / "debug" / "nightmare_lianghapi_rebuild"
ASSET_DIR = ROOT / "assets" / "nightmare_route_maps_lianghapi_rebuilt"
CANDIDATES = ROOT / "config" / "nightmare_lianghapi_rebuilt_route_map_affines_candidates.json"
RUNTIME = ROOT / "config" / "nightmare_lianghapi_route_map_affines.json"
APP_CONFIG = ROOT / "config" / "config.json"


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return data


def read_image_size(path: Path) -> tuple[int, int]:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read image: {path}")
    return image.shape[1], image.shape[0]


def main() -> int:
    candidates = read_json(CANDIDATES)
    maps = candidates.get("maps")
    if not isinstance(maps, dict) or len(maps) != 39:
        raise RuntimeError("rebuilt candidate configuration must contain all 39 nightmare floor records")
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    for layout in range(1, 14):
        source = REBUILD_ROOT / f"map_{layout:02d}" / f"{layout}_rebuilt_clean_geometry.png"
        target = ASSET_DIR / f"{layout}.png"
        if not source.is_file():
            raise RuntimeError(f"missing rebuilt route: {source}")
        source_size = read_image_size(source)
        shutil.copy2(source, target)
        if read_image_size(target) != source_size:
            raise RuntimeError(f"asset copy verification failed: {target}")
    deployed_maps: dict[str, dict] = {}
    for map_id, record in maps.items():
        if not isinstance(record, dict):
            raise RuntimeError(f"invalid record: {map_id}")
        layout = int(map_id.split("_")[1])
        deployed = dict(record)
        deployed["route_image"] = f"assets/nightmare_route_maps_lianghapi_rebuilt/{layout}.png"
        deployed["source"] = "reviewed_clean_template_rebuilt_lianghapi_route"
        deployed["fit_model"] = "fixed_clean_template_to_rebuilt_route_canvas_affine"
        deployed["selection"] = {
            **dict(record.get("selection", {})),
            "selected_model": "reviewed_clean_template_rebuild",
            "reason": "visual acceptance of clean-template structural reconstruction",
        }
        deployed_maps[map_id] = deployed
    backup_dir = ROOT / "config" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"nightmare_lianghapi_route_map_affines_before_rebuild_{datetime.now():%Y%m%d_%H%M%S}.json"
    if RUNTIME.is_file():
        shutil.copy2(RUNTIME, backup)
    runtime = {
        "version": 2,
        "description": "Runtime Nightmare Lianghapi routes rebuilt on current clean-template geometry.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": deployed_maps,
        "source_candidates": str(CANDIDATES),
        "asset_directory": "assets/nightmare_route_maps_lianghapi_rebuilt",
    }
    RUNTIME.write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    config = read_json(APP_CONFIG)
    config["nightmare_lianghapi_route_maps_dir"] = "assets/nightmare_route_maps_lianghapi_rebuilt"
    config["nightmare_lianghapi_route_affine_path"] = "config/nightmare_lianghapi_route_map_affines.json"
    APP_CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "assets": str(ASSET_DIR),
                "asset_count": 13,
                "runtime_config": str(RUNTIME),
                "map_count": len(deployed_maps),
                "config_backup": str(backup) if backup.exists() else None,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
