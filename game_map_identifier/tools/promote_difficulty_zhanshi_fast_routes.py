"""Publish manually numbered Difficulty Zhanshi fast routes and affine overrides."""

from __future__ import annotations

import copy
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ASSETS = ROOT / "assets" / "difficulty_zhanshi_fast_routes_numbered"
ASSET_DIR = ROOT / "assets" / "route_maps_zhanshi_fast"
REFINED_CANDIDATES = ROOT / "config" / "difficulty_zhanshi_fast_similarity_translation_refined_candidates.json"
RUNTIME = ROOT / "config" / "zhanshi_fast_route_map_affines.json"
APP_CONFIG = ROOT / "config" / "config.json"
MANUAL_ROOT = ROOT / "assets" / "debug" / "universal_route_affine_calibration" / "difficulty" / "zhanshi_fast"


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return data


def route_path(directory: Path, layout: int) -> Path | None:
    for suffix in (".jpg", ".png", ".jpeg"):
        path = directory / f"map_{layout:02d}{suffix}"
        if path.is_file():
            return path
    return None


def valid_manual(data: dict[str, Any], map_id: str) -> bool:
    matrix = np.asarray(data.get("matrix"), dtype=np.float64)
    source, target = data.get("template_points"), data.get("route_points")
    return (
        data.get("profile") == "difficulty"
        and data.get("route_version") == "zhanshi_fast"
        and data.get("map_id") == map_id
        and matrix.shape == (2, 3)
        and np.isfinite(matrix).all()
        and isinstance(source, list)
        and isinstance(target, list)
        and len(source) == len(target)
        and len(source) >= 3
        and Path(str(data.get("template_image", ""))).is_file()
        and Path(str(data.get("route_image", ""))).is_file()
    )


def main() -> int:
    candidates = read_json(REFINED_CANDIDATES)
    maps = candidates.get("maps")
    if not isinstance(maps, dict) or len(maps) != 56 or candidates.get("failures"):
        raise RuntimeError("refined candidate file must contain 56 successful map-floor records")
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    deployed_paths: dict[int, Path] = {}
    for layout in range(1, 29):
        source = route_path(SOURCE_ASSETS, layout)
        if source is None:
            raise RuntimeError(f"missing numbered fast route for map_{layout:02d}")
        target = ASSET_DIR / f"map_{layout:02d}{source.suffix.lower()}"
        shutil.copy2(source, target)
        image = cv2.imdecode(np.fromfile(str(target), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"copied route cannot be read: {target}")
        deployed_paths[layout] = target

    deployed: dict[str, dict[str, Any]] = {}
    manual_overrides: dict[str, str] = {}
    for map_id, candidate in maps.items():
        if not isinstance(candidate, dict):
            raise RuntimeError(f"invalid candidate record: {map_id}")
        layout = int(map_id.split("_")[1])
        record = copy.deepcopy(candidate)
        record["route_image"] = f"assets/route_maps_zhanshi_fast/{deployed_paths[layout].name}"
        record["source"] = "difficulty_zhanshi_fast_similarity_translation_refined"
        manual_path = MANUAL_ROOT / map_id / "manual_precise_route_point_pairs.json"
        if manual_path.is_file():
            manual = read_json(manual_path)
            if not valid_manual(manual, map_id):
                raise RuntimeError(f"invalid manual calibration: {manual_path}")
            record.update(
                {
                    "matrix": manual["matrix"],
                    "template_points": manual["template_points"],
                    "route_points": manual["route_points"],
                    "template_image": manual["template_image"],
                    "route_image": f"assets/route_maps_zhanshi_fast/{deployed_paths[layout].name}",
                    "regions": manual.get("regions", []),
                    "source": "difficulty_zhanshi_fast_user_manual_precise_point_pairs",
                    "fit_model": "manual_full_affine_with_optional_local_regions",
                    "selection": {
                        "selected_model": "manual_precise_point_pairs",
                        "reason": "User-completed manual point pairs override similarity-and-translation candidates for this floor.",
                    },
                    "manual_point_pairs_path": str(manual_path),
                }
            )
            record.pop("piecewise", None)
            manual_overrides[map_id] = str(manual_path)
        deployed[map_id] = record

    RUNTIME.write_text(
        json.dumps(
            {
                "version": 1,
                "description": "Runtime Difficulty Zhanshi fast routes. User manual point pairs override similarity-and-translation derived matrices.",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "maps": deployed,
                "manual_overrides": manual_overrides,
                "source_candidates": str(REFINED_CANDIDATES),
                "asset_directory": "assets/route_maps_zhanshi_fast",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    app = read_json(APP_CONFIG)
    app.setdefault("difficulty_zhanshi_route_variant", "full_coffin")
    app["difficulty_zhanshi_full_coffin_route_maps_dir"] = "assets/route_maps_zhanshi"
    app["difficulty_zhanshi_full_coffin_route_affine_path"] = "config/zhanshi_route_map_affines.json"
    app["difficulty_zhanshi_fast_route_maps_dir"] = "assets/route_maps_zhanshi_fast"
    app["difficulty_zhanshi_fast_route_affine_path"] = "config/zhanshi_fast_route_map_affines.json"
    app["difficulty_zhanshi_fast_routes_dir"] = "assets/difficulty_zhanshi_fast_routes_numbered"
    APP_CONFIG.write_text(json.dumps(app, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"assets": str(ASSET_DIR), "asset_count": 28, "runtime": str(RUNTIME), "maps": len(deployed), "manual_overrides": sorted(manual_overrides)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
