from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .color_segmenter import SegmentationResult, segment_map
from .roi_extractor import component_content_bbox
from .stair_semantics import restrict_template_stair_mask
from .utils import ensure_dir, imread_unicode, imwrite_unicode, load_json, save_json


_PROCESSED_TEMPLATE_CACHE: dict[tuple[str, str], "ProcessedTemplate"] = {}


@dataclass
class ProcessedTemplate:
    map_id: str
    image: np.ndarray
    corridor_mask: np.ndarray
    room_mask: np.ndarray
    map_mask: np.ndarray
    edge_mask: np.ndarray
    yellow_door_mask: np.ndarray
    stair_mask: np.ndarray
    distance_transform: np.ndarray
    crop_offset: tuple[int, int]
    raw_path: str
    corridor_float: np.ndarray | None = None
    room_float: np.ndarray | None = None
    door_float: np.ndarray | None = None


def _apply_bbox(image: np.ndarray, masks: SegmentationResult, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, SegmentationResult]:
    x, y, w, h = bbox
    cropped = image[y : y + h, x : x + w].copy()
    return cropped, SegmentationResult(
        corridor_mask=masks.corridor_mask[y : y + h, x : x + w].copy(),
        room_mask=masks.room_mask[y : y + h, x : x + w].copy(),
        map_mask=masks.map_mask[y : y + h, x : x + w].copy(),
        edge_mask=masks.edge_mask[y : y + h, x : x + w].copy(),
        yellow_door_mask=masks.yellow_door_mask[y : y + h, x : x + w].copy(),
        stair_mask=masks.stair_mask[y : y + h, x : x + w].copy(),
        visible_mask=masks.visible_mask[y : y + h, x : x + w].copy(),
        valid_mask=masks.valid_mask[y : y + h, x : x + w].copy() if masks.valid_mask is not None else None,
        unknown_mask=masks.unknown_mask[y : y + h, x : x + w].copy() if masks.unknown_mask is not None else None,
        ignore_mask=masks.ignore_mask[y : y + h, x : x + w].copy() if masks.ignore_mask is not None else None,
        known_background_mask=(
            masks.known_background_mask[y : y + h, x : x + w].copy()
            if masks.known_background_mask is not None
            else None
        ),
    )


def preprocess_template(path: Path, cfg: dict, output_dir: Path) -> ProcessedTemplate:
    image = imread_unicode(path)
    if image is None:
        raise RuntimeError(f"无法读取模板图: {path}")
    # Clean templates contain complete structure but no game-side known
    # background. That negative evidence exists only in a captured ROI.
    masks = segment_map(image, cfg, infer_known_background=False)
    prep = cfg.get("preprocess", {})
    if bool(prep.get("disable_template_crop", False)):
        bbox = (0, 0, image.shape[1], image.shape[0])
    else:
        padding = int(prep.get("crop_padding", 16))
        min_area = int(prep.get("min_map_area", 300))
        bbox = component_content_bbox(masks.map_mask, padding=padding, min_area=min_area)
    image, masks = _apply_bbox(image, masks, bbox)
    masks.stair_mask = restrict_template_stair_mask(
        masks.stair_mask,
        map_id=path.stem,
        cfg=cfg,
        crop_offset=(bbox[0], bbox[1]),
    )
    dist = cv2.distanceTransform(cv2.bitwise_not(masks.edge_mask), cv2.DIST_L2, 3)
    map_id = path.stem
    target = ensure_dir(output_dir / map_id)
    imwrite_unicode(target / "image.png", image)
    imwrite_unicode(target / "corridor_mask.png", masks.corridor_mask)
    imwrite_unicode(target / "room_mask.png", masks.room_mask)
    imwrite_unicode(target / "map_mask.png", masks.map_mask)
    imwrite_unicode(target / "edge_mask.png", masks.edge_mask)
    imwrite_unicode(target / "yellow_door_mask.png", masks.yellow_door_mask)
    imwrite_unicode(target / "stair_mask.png", masks.stair_mask)
    np.save(target / "distance_transform.npy", dist.astype(np.float32))
    save_json(
        target / "meta.json",
        {
            "map_id": map_id,
            "raw_path": str(path),
            "crop_offset": [int(bbox[0]), int(bbox[1])],
            "shape": [int(image.shape[0]), int(image.shape[1])],
        },
    )
    return load_processed_template(output_dir, map_id)


def load_processed_template(processed_dir: Path, map_id: str) -> ProcessedTemplate:
    resolved_dir = processed_dir.resolve()
    cache_key = (str(resolved_dir), str(map_id))
    cached = _PROCESSED_TEMPLATE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    target = resolved_dir / map_id
    meta = load_json(target / "meta.json")
    image = imread_unicode(target / "image.png")
    corridor = imread_unicode(target / "corridor_mask.png", cv2.IMREAD_GRAYSCALE)
    room = imread_unicode(target / "room_mask.png", cv2.IMREAD_GRAYSCALE)
    map_mask = imread_unicode(target / "map_mask.png", cv2.IMREAD_GRAYSCALE)
    edge = imread_unicode(target / "edge_mask.png", cv2.IMREAD_GRAYSCALE)
    door = imread_unicode(target / "yellow_door_mask.png", cv2.IMREAD_GRAYSCALE)
    stairs = imread_unicode(target / "stair_mask.png", cv2.IMREAD_GRAYSCALE)
    dist = np.load(target / "distance_transform.npy").astype(np.float32)
    if any(v is None for v in (image, corridor, room, map_mask, edge, door, stairs)):
        raise RuntimeError(f"预处理模板不完整: {target}")
    offset = meta.get("crop_offset", [0, 0])
    template = ProcessedTemplate(
        map_id=str(meta.get("map_id", map_id)),
        image=image,
        corridor_mask=corridor,
        room_mask=room,
        map_mask=map_mask,
        edge_mask=edge,
        yellow_door_mask=door,
        stair_mask=stairs,
        distance_transform=dist,
        crop_offset=(int(offset[0]), int(offset[1])),
        raw_path=str(meta.get("raw_path", "")),
        corridor_float=corridor.astype(np.float32) / 255.0,
        room_float=room.astype(np.float32) / 255.0,
        door_float=door.astype(np.float32) / 255.0,
    )
    _PROCESSED_TEMPLATE_CACHE[cache_key] = template
    return template


def preprocess_template_dir(template_dir: Path, processed_dir: Path, cfg: dict) -> list[str]:
    ensure_dir(processed_dir)
    prefixes_raw = cfg.get("include_map_prefixes") or []
    include_prefixes = {str(item) for item in prefixes_raw} if isinstance(prefixes_raw, list) else set()
    map_ids: list[str] = []
    for path in sorted(template_dir.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue
        if include_prefixes and not any(path.stem.startswith(prefix) for prefix in include_prefixes):
            continue
        preprocess_template(path, cfg, processed_dir)
        map_ids.append(path.stem)
    return map_ids
