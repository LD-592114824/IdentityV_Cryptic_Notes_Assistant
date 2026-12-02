from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.color_segmenter import fast_monster_chest_ignore_mask, fast_player_marker_ignore_mask, fast_yellow_door_ignore_mask, segment_map, semantic_component_counts


def parse_map_floor(sample_name: str) -> tuple[str, str]:
    match = re.search(r"((?:nightmare_)?(?:map_)?\d+)_(b1|1st|2nd)$", sample_name)
    if not match:
        return "unknown", "unknown"
    return match.group(1), match.group(2)


def build_sample_index(samples: list[Path], config_path: Path, cache_path: Path) -> list[dict]:
    cached = {}
    if cache_path.exists():
        try:
            cached = {item["name"]: item for item in json.loads(cache_path.read_text(encoding="utf-8"))}
        except (OSError, json.JSONDecodeError, KeyError):
            cached = {}
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rows = []
    changed = False
    for sample in samples:
        roi_path = sample / "roi.png"
        stamp = int(roi_path.stat().st_mtime_ns)
        old = cached.get(sample.name)
        if old and int(old.get("stamp", -1)) == stamp:
            rows.append(old); continue
            image = cv2.imread(str(roi_path), cv2.IMREAD_COLOR)
            map_id, floor = parse_map_floor(sample.name)
            total = -1
            if image is not None:
                player = fast_player_marker_ignore_mask(image, cfg)
                door = fast_yellow_door_ignore_mask(image, cfg)
                monster = fast_monster_chest_ignore_mask(image, cfg)
                ignore = cv2.bitwise_or(cv2.bitwise_or(player, door), monster)
                segmentation = segment_map(image, cfg, ignore_mask=ignore, semantic_fill_mask=ignore,
                                           infer_known_background=False, include_stairs=False)
            counts = semantic_component_counts(segmentation, min_area=60)
            total = int(counts["total_components"])
        row = {"name": sample.name, "map_id": map_id, "floor": floor,
               "semantic_components": total, "stamp": stamp}
        rows.append(row); changed = True
    if changed or len(rows) != len(cached):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows
