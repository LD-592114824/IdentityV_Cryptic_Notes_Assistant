from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.color_segmenter import fast_monster_chest_ignore_mask, fast_player_marker_ignore_mask, fast_yellow_door_ignore_mask, segment_map
from src.ignore_regions import build_static_ignore_mask
from src.roi_extractor import component_content_bbox


def main() -> int:
    parser = argparse.ArgumentParser(description="Create annotation-ready main-program pre-cropped ROI cache")
    parser.add_argument("--samples-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prep = cfg.get("preprocess", {})
    padding = int(prep.get("crop_padding", 16))
    min_area = int(prep.get("min_map_area", 300))
    candidates = sorted(p for p in args.samples_root.iterdir() if p.is_dir() and (p / "input_roi.png").exists())
    if args.limit > 0:
        candidates = candidates[: args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, source in enumerate(candidates, 1):
        target = args.output_root / source.name
        required = [target / name for name in ("roi.png", "meta.json")]
        if all(path.exists() for path in required):
            manifest.append(source.name)
            continue
        image = cv2.imread(str(source / "input_roi.png"), cv2.IMREAD_COLOR)
        if image is None:
            continue
        runtime_cfg = dict(cfg)
        runtime_cfg["map_roi"] = [0, 0, int(image.shape[1]), int(image.shape[0])]
        static_ignore = build_static_ignore_mask(image.shape, runtime_cfg)
        player_ignore = fast_player_marker_ignore_mask(image, runtime_cfg)
        yellow_ignore = fast_yellow_door_ignore_mask(image, runtime_cfg)
        monster_chest_ignore = fast_monster_chest_ignore_mask(image, runtime_cfg)
        semantic_ignore = cv2.bitwise_or(cv2.bitwise_or(player_ignore, yellow_ignore), monster_chest_ignore)
        base_ignore = cv2.bitwise_or(static_ignore, semantic_ignore)
        segmentation = segment_map(
            image,
            runtime_cfg,
            ignore_mask=base_ignore,
            semantic_fill_mask=semantic_ignore,
            infer_known_background=False,
            include_stairs=float(runtime_cfg.get("stair_weight", 0.0)) > 0.0,
            exclude_unknown_edges=True,
        )
        bbox = component_content_bbox(segmentation.map_mask, padding=padding, min_area=min_area)
        x, y, width, height = bbox
        target.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target / "roi.png"), image[y:y + height, x:x + width])
        (target / "meta.json").write_text(json.dumps({"source": str(source / "input_roi.png"), "bbox": [x, y, width, height], "preprocessed_by": "main_program_component_content_bbox"}, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest.append(source.name)
        if index % 100 == 0:
            print(f"processed={index}/{len(candidates)}", flush=True)
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"completed={len(manifest)} output={args.output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
