from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


MAP_ID_PATTERN = re.compile(r"map_\d{2}_(?:1st|2nd)", re.IGNORECASE)


def _map_template_path(value: str, key_path: tuple[str, ...]) -> str | None:
    candidates = [value, *reversed(key_path)]
    for candidate in candidates:
        match = MAP_ID_PATTERN.search(str(candidate))
        if match:
            map_id = match.group(0).lower()
            floor = "second_floor" if map_id.endswith("_2nd") else "first_floor"
            return f"data/templates/{floor}/{map_id}.png"
    return None


def _rewrite_paths(value: Any, key_path: tuple[str, ...] = ()) -> Any:
    if isinstance(value, list):
        return [_rewrite_paths(item, (*key_path, str(index))) for index, item in enumerate(value)]
    if not isinstance(value, dict):
        return value

    rewritten: dict[str, Any] = {}
    for key, item in value.items():
        path = (*key_path, key)
        if key == "app_config" and isinstance(item, str):
            rewritten[key] = "config/config.json"
        elif key == "unknown_image" and isinstance(item, str):
            rewritten[key] = None
        elif key in {"full_image", "template_image"} and isinstance(item, str):
            rewritten[key] = _map_template_path(item, path) or item
        else:
            rewritten[key] = _rewrite_paths(item, path)
    return rewritten


def sanitize(package_root: Path) -> None:
    config_dir = package_root / "config"
    topology_path = config_dir / "config_topology.json"
    if topology_path.exists():
        topology = json.loads(topology_path.read_text(encoding="utf-8-sig"))
        topology["structure_registration_templates_dir"] = "data/templates/first_floor"
        topology["floor_template_maps_dir"] = "data/templates/first_floor"
        topology_path.write_text(json.dumps(topology, ensure_ascii=False, indent=2), encoding="utf-8")

    for path in config_dir.glob("*.json"):
        if path.name in {"config.json", "config_topology.json", "maps.json"}:
            continue
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rewritten = _rewrite_paths(data)
        path.write_text(json.dumps(rewritten, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: sanitize_user_package_paths.py PACKAGE_ROOT")
    sanitize(Path(sys.argv[1]).resolve())
