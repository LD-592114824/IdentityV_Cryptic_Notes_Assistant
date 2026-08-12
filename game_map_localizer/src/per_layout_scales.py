from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=8)
def _load_scales(path_text: str) -> dict[str, float]:
    path = Path(path_text)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    layouts = data.get("layouts", {}) if isinstance(data, dict) else {}
    if not isinstance(layouts, dict):
        return {}
    scales: dict[str, float] = {}
    for map_id, item in layouts.items():
        value = item.get("scale") if isinstance(item, dict) else item
        try:
            scale = float(value)
        except (TypeError, ValueError):
            continue
        if scale > 0:
            scales[str(map_id).strip().lower()] = scale
    return scales


def fixed_scale_for_map(scale_path: Path, map_id: str) -> float | None:
    return _load_scales(str(scale_path.resolve())).get(str(map_id).strip().lower())
