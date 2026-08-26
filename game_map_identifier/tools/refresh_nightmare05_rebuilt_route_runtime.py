"""Refresh only layout 05 rebuilt route assets and runtime transforms."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAP_ID = "nightmare_05_1st"
SPECS = (
    {
        "version": "lianghapi",
        "source": ROOT / "assets" / "debug" / "nightmare_lianghapi_rebuild" / "map_05" / "5_rebuilt_clean_geometry.png",
        "asset": ROOT / "assets" / "nightmare_route_maps_lianghapi_rebuilt" / "5.png",
        "candidate": ROOT / "config" / "nightmare_lianghapi_rebuilt_route_map_affines_candidates.json",
        "runtime": ROOT / "config" / "nightmare_lianghapi_route_map_affines.json",
        "runtime_route": "assets/nightmare_route_maps_lianghapi_rebuilt/5.png",
    },
    {
        "version": "zhanshi",
        "source": ROOT / "assets" / "debug" / "nightmare_zhanshi_rebuild" / "map_05" / "5_rebuilt_clean_geometry.png",
        "asset": ROOT / "assets" / "nightmare_route_maps_zhanshi_rebuilt" / "5.png",
        "candidate": ROOT / "config" / "nightmare_zhanshi_rebuilt_route_map_affines_candidates.json",
        "runtime": ROOT / "config" / "nightmare_zhanshi_route_map_affines.json",
        "runtime_route": "assets/nightmare_route_maps_zhanshi_rebuilt/5.png",
    },
)


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return data


def main() -> int:
    backup_dir = ROOT / "config" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary: list[dict] = []
    for spec in SPECS:
        source = Path(spec["source"])
        asset = Path(spec["asset"])
        candidate = read_json(Path(spec["candidate"]))
        record = candidate.get("maps", {}).get(MAP_ID)
        if not source.is_file() or not isinstance(record, dict):
            raise RuntimeError(f"missing rebuilt source or candidate record for {spec['version']}")
        asset.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, asset)
        if asset.stat().st_size != source.stat().st_size:
            raise RuntimeError(f"route asset copy verification failed for {spec['version']}")
        runtime_path = Path(spec["runtime"])
        backup = backup_dir / f"{runtime_path.stem}_before_map05_template_refresh_{timestamp}{runtime_path.suffix}"
        shutil.copy2(runtime_path, backup)
        runtime = read_json(runtime_path)
        maps = runtime.get("maps")
        if not isinstance(maps, dict):
            raise RuntimeError(f"runtime config has no maps: {runtime_path}")
        deployed = dict(record)
        deployed["route_image"] = str(spec["runtime_route"])
        deployed["source"] = f"current_clean_template_rebuilt_{spec['version']}_map05"
        deployed["selection"] = {
            **dict(record.get("selection", {})),
            "selected_model": "current_clean_template_map05_rebuild",
            "reason": "five first-floor clean-template geometry refreshed and visually pending final review",
        }
        maps[MAP_ID] = deployed
        runtime["updated_at"] = datetime.now().isoformat(timespec="seconds")
        runtime_path.write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary.append(
            {
                "version": spec["version"],
                "asset": str(asset),
                "runtime": str(runtime_path),
                "backup": str(backup),
                "matrix": deployed.get("matrix"),
                "piecewise": bool(deployed.get("piecewise")),
            }
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
