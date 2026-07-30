from __future__ import annotations

import argparse
import base64
import json
import traceback
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from src.color_segmenter import SegmentationResult
from src.color_segmenter import segment_map
from src.coordinate_mapper import map_roi_point_to_template
from src.icon_detector import (
    PlayerDetection,
    build_dynamic_ignore_mask,
    detect_player_icon,
    preload_opencv_dnn,
)
from src.ignore_regions import build_static_ignore_mask
from src.masked_matcher import match_single_frame
from src.roi_extractor import component_content_bbox, extract_map_roi
from src.realtime_tracker import RealtimeTrackerSession
from src.template_preprocessor import ProcessedTemplate, load_processed_template
from src.utils import ensure_dir, imread_unicode, load_yaml, project_root, resolve_path, save_json, timestamp
from src.visualization import save_debug_images


def _crop_segmentation(segmentation: SegmentationResult, bbox: tuple[int, int, int, int]) -> SegmentationResult:
    x, y, w, h = bbox
    return SegmentationResult(
        corridor_mask=segmentation.corridor_mask[y : y + h, x : x + w].copy(),
        room_mask=segmentation.room_mask[y : y + h, x : x + w].copy(),
        map_mask=segmentation.map_mask[y : y + h, x : x + w].copy(),
        edge_mask=segmentation.edge_mask[y : y + h, x : x + w].copy(),
        yellow_door_mask=segmentation.yellow_door_mask[y : y + h, x : x + w].copy(),
        stair_mask=segmentation.stair_mask[y : y + h, x : x + w].copy(),
        visible_mask=segmentation.visible_mask[y : y + h, x : x + w].copy(),
    )


def _map_detected_players(player_detection, result, obs_bbox: tuple[int, int, int, int], template) -> list[dict]:
    ox, oy, ow, oh = obs_bbox
    players: list[dict] = []
    for player_id, marker in player_detection.markers.items():
        if marker.center is None:
            continue
        px, py = marker.center
        if not (ox <= px < ox + ow and oy <= py < oy + oh):
            continue
        item = {
            "player_id": str(player_id),
            "roi_original": [float(px), float(py)],
            "color_bgr": [int(channel) for channel in marker.color_bgr],
            "score": float(marker.candidates[0][4]) if marker.candidates else None,
            "roi": None,
            "template": None,
            "template_crop": None,
        }
        if result.best_position is not None and result.best_scale is not None:
            roi_point = (float(px - ox), float(py - oy))
            item["roi"] = [roi_point[0], roi_point[1]]
            crop_point = map_roi_point_to_template(
                roi_point,
                top_left=result.best_position,
                scale=result.best_scale,
                template_crop_offset=(0, 0),
            )
            full_point = map_roi_point_to_template(
                roi_point,
                top_left=result.best_position,
                scale=result.best_scale,
                template_crop_offset=template.crop_offset,
            )
            item["template_crop"] = [crop_point[0], crop_point[1]]
            item["template"] = [full_point[0], full_point[1]]
        players.append(item)
    return players


def localize_array(
    cfg: Mapping,
    screenshot: np.ndarray,
    map_id: str,
    *,
    template: ProcessedTemplate | None = None,
    save_debug: bool = False,
    output_dir: Path | None = None,
    scale_candidates: Sequence[float] | None = None,
    search_window: tuple[int, int, int, int] | None = None,
    search_anchor: Mapping | None = None,
) -> dict:
    """Localize an in-memory BGR screenshot without mandatory filesystem I/O."""

    if not isinstance(cfg, Mapping):
        raise TypeError("cfg must be a mapping")
    if not isinstance(screenshot, np.ndarray) or screenshot.size == 0:
        raise ValueError("screenshot must be a non-empty numpy array")
    if screenshot.ndim not in (2, 3):
        raise ValueError("screenshot must be a grayscale or BGR image")
    if not str(map_id).strip():
        raise ValueError("map_id must not be empty")

    cfg_dict = dict(cfg)
    roi, roi_rect = extract_map_roi(screenshot, cfg)
    if bool(cfg.get("realtime_skip_dynamic_ignore", False)):
        player = PlayerDetection(
            center=None,
            mask=np.zeros(roi.shape[:2], dtype=np.uint8),
            candidates=[],
            markers={},
        )
        ignore_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    else:
        player = detect_player_icon(roi, cfg)
        ignore_mask = build_dynamic_ignore_mask(roi, cfg, player_detection=player)
    static_ignore_mask = build_static_ignore_mask(roi.shape, cfg)
    ignore_mask = ignore_mask | static_ignore_mask
    segmentation = segment_map(roi, cfg, ignore_mask=ignore_mask)
    padding = int(cfg.get("preprocess", {}).get("crop_padding", 16))
    min_area = int(cfg.get("preprocess", {}).get("min_map_area", 300))
    obs_bbox = component_content_bbox(segmentation.map_mask, padding=padding, min_area=min_area)
    ox, oy, ow, oh = obs_bbox
    match_roi = roi[oy : oy + oh, ox : ox + ow].copy()
    match_ignore_mask = ignore_mask[oy : oy + oh, ox : ox + ow].copy()
    match_segmentation = _crop_segmentation(segmentation, obs_bbox)
    match_player_center = None
    if player.center is not None:
        px, py = player.center
        if ox <= px < ox + ow and oy <= py < oy + oh:
            match_player_center = (float(px - ox), float(py - oy))
    if template is None:
        processed_dir = cfg.get("processed_template_dir")
        if not processed_dir:
            raise ValueError("processed_template_dir is required when template is not supplied")
        template = load_processed_template(resolve_path(project_root(), str(processed_dir)), map_id)
    elif template.map_id != map_id:
        raise ValueError(f"template map_id mismatch: expected {map_id}, got {template.map_id}")
    anchor_position = None
    if search_window is None and search_anchor is not None:
        anchor_position = _template_anchor_position(
            search_anchor,
            roi_rect=roi_rect,
            observation_bbox=obs_bbox,
            template_crop_offset=template.crop_offset,
        )
        if anchor_position is not None:
            radius = max(1, int(search_anchor.get("position_radius", 50)))
            search_window = (
                int(round(anchor_position[0])) - radius,
                int(round(anchor_position[1])) - radius,
                radius * 2 + 1,
                radius * 2 + 1,
            )
    result = match_single_frame(
        template=template,
        observation=match_segmentation,
        cfg=cfg,
        player_roi=match_player_center,
        scale_candidates=scale_candidates,
        search_window=search_window,
    )
    payload = result.to_dict()
    payload["players"] = _map_detected_players(player, result, obs_bbox, template)
    payload["roi_rect"] = list(roi_rect)
    payload["observation_bbox"] = [int(v) for v in obs_bbox]
    payload["template_crop_offset"] = [int(template.crop_offset[0]), int(template.crop_offset[1])]
    payload["visible_pixels"] = int(np.count_nonzero(match_segmentation.map_mask))
    payload["match_score"] = (
        float(result.top_k_candidates[0].score) if result.top_k_candidates else 0.0
    )
    payload["search_anchor_position"] = (
        [float(anchor_position[0]), float(anchor_position[1])]
        if anchor_position is not None
        else None
    )
    payload["player_roi_original"] = list(player.center) if player.center is not None else None
    payload["debug_paths"] = {}

    if save_debug:
        if output_dir is None:
            output_base = resolve_path(project_root(), str(cfg_dict.get("output_dir", "outputs")))
            if bool(cfg_dict.get("output_dir_direct", False)):
                output_dir = output_base
            else:
                output_dir = output_base / f"{timestamp()}_{map_id}"
        out_dir = ensure_dir(Path(output_dir))
        payload["debug_paths"] = save_debug_images(
            out_dir,
            roi=match_roi,
            original_roi=roi,
            segmentation=match_segmentation,
            ignore_mask=match_ignore_mask,
            player_detection=player,
            template_image=template.image,
            result=result,
        )
        save_json(out_dir / "result.json", payload)

    return payload


def _template_anchor_position(
    anchor: Mapping,
    *,
    roi_rect: tuple[int, int, int, int],
    observation_bbox: tuple[int, int, int, int],
    template_crop_offset: tuple[int, int],
) -> tuple[float, float] | None:
    """Project the current visible-bbox origin into cropped-template coordinates."""

    if not isinstance(anchor, Mapping):
        return None
    try:
        matrix = np.asarray(anchor.get("template_from_screen"), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    screen_origin = anchor.get("screen_origin")
    if (
        matrix.shape != (2, 3)
        or not np.isfinite(matrix).all()
        or not isinstance(screen_origin, (list, tuple))
        or len(screen_origin) < 2
    ):
        return None
    try:
        screen_x = float(screen_origin[0]) + float(roi_rect[0]) + float(observation_bbox[0])
        screen_y = float(screen_origin[1]) + float(roi_rect[1]) + float(observation_bbox[1])
    except (TypeError, ValueError):
        return None
    full = matrix @ np.array([screen_x, screen_y, 1.0], dtype=np.float64)
    position = (
        float(full[0] - template_crop_offset[0]),
        float(full[1] - template_crop_offset[1]),
    )
    return position if np.isfinite(position).all() else None


def localize_image(config_path: str, image_path: str, map_id: str, *, emit_console: bool = True) -> dict:
    root = project_root()
    cfg = load_yaml(resolve_path(root, config_path))
    screenshot = imread_unicode(resolve_path(root, image_path))
    if screenshot is None:
        raise RuntimeError(f"无法读取截图: {image_path}")
    output_base = resolve_path(root, str(cfg.get("output_dir", "outputs")))
    if bool(cfg.get("output_dir_direct", False)):
        out_dir = output_base
    else:
        out_dir = output_base / f"{timestamp()}_{map_id}"
    payload = localize_array(
        cfg,
        screenshot,
        map_id,
        save_debug=True,
        output_dir=out_dir,
    )
    if emit_console:
        print(f"saved: {out_dir}")
        print(payload)
    return payload


@dataclass
class WorkerState:
    tracking_session_id: str | None = None
    tracking_session: RealtimeTrackerSession | None = None


def _decode_png_frame(encoded_value: object) -> np.ndarray:
    if not isinstance(encoded_value, str) or not encoded_value:
        raise ValueError("image_png_base64 must contain a PNG frame")
    try:
        raw = base64.b64decode(encoded_value, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid base64 PNG frame") from exc
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("unable to decode PNG frame")
    return frame


def _decode_shared_frame(value: object) -> np.ndarray:
    if not isinstance(value, Mapping):
        raise ValueError("image_shared_memory must describe a frame")
    name = str(value.get("name", "")).strip()
    raw_shape = value.get("shape")
    try:
        dtype = np.dtype(str(value.get("dtype", "")))
    except TypeError as exc:
        raise ValueError("invalid shared frame dtype") from exc
    if (
        not name
        or not isinstance(raw_shape, (list, tuple))
        or len(raw_shape) not in (2, 3)
    ):
        raise ValueError("invalid shared frame metadata")
    shape = tuple(int(item) for item in raw_shape)
    if any(item <= 0 for item in shape) or dtype != np.dtype(np.uint8):
        raise ValueError("shared frame must contain a non-empty uint8 image")
    required = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if required <= 0 or required > 128 * 1024 * 1024:
        raise ValueError("shared frame size is invalid")
    advertised = int(value.get("nbytes", required))
    if advertised < required:
        raise ValueError("shared frame buffer is smaller than its shape")
    segment = shared_memory.SharedMemory(name=name, create=False)
    try:
        if segment.size < required:
            raise ValueError("shared frame segment is too small")
        return np.ndarray(shape, dtype=dtype, buffer=segment.buf).copy()
    finally:
        segment.close()


def handle_worker_request(
    request: Mapping,
    state: WorkerState,
    *,
    root: Path | None = None,
) -> dict:
    if not isinstance(request, Mapping):
        raise TypeError("worker request must be an object")
    root = root or project_root()
    operation = str(request.get("operation", "localize"))

    if operation == "shutdown":
        state.tracking_session_id = None
        state.tracking_session = None
        return {"shutdown": True}
    if operation == "warmup":
        config_path = resolve_path(root, str(request.get("config", "config.yaml")))
        preload_opencv_dnn(load_yaml(config_path))
        return {"warmed": True}
    if operation == "localize":
        result = localize_image(
            str(request["config"]),
            str(request["image"]),
            str(request["map_id"]),
            emit_console=False,
        )
        return {"result": result}
    if operation == "track_start":
        session_id = str(request.get("session_id", "")).strip()
        map_id = str(request.get("map_id", "")).strip()
        if not session_id or not map_id:
            raise ValueError("track_start requires session_id and map_id")
        raw_config = request.get("config", {})
        if isinstance(raw_config, Mapping):
            cfg = dict(raw_config)
        elif isinstance(raw_config, str):
            cfg = load_yaml(resolve_path(root, raw_config))
        else:
            raise TypeError("track_start config must be an object or path")
        state.tracking_session = RealtimeTrackerSession(
            cfg,
            map_id,
            localize_fn=localize_array,
        )
        state.tracking_session_id = session_id
        return {"session_id": session_id, "started": True}
    if operation == "track_frame":
        session_id = str(request.get("session_id", ""))
        if (
            state.tracking_session is None
            or state.tracking_session_id is None
            or session_id != state.tracking_session_id
        ):
            raise ValueError(f"unknown realtime session: {session_id}")
        frame_id = int(request["frame_id"])
        if request.get("image_shared_memory") is not None:
            frame = _decode_shared_frame(request.get("image_shared_memory"))
        else:
            frame = _decode_png_frame(request.get("image_png_base64"))
        result = state.tracking_session.track(
            frame,
            hint_override=request.get("tracking_hint"),
            search_mode=str(request.get("search_mode", "auto")),
        )
        return {
            "session_id": session_id,
            "frame_id": frame_id,
            "result": asdict(result),
        }
    if operation == "track_stop":
        session_id = str(request.get("session_id", ""))
        if session_id != state.tracking_session_id:
            raise ValueError(f"unknown realtime session: {session_id}")
        state.tracking_session_id = None
        state.tracking_session = None
        return {"session_id": session_id, "stopped": True}
    raise ValueError(f"unsupported operation: {operation}")


def run_worker() -> int:
    root = project_root()
    state = WorkerState()
    while True:
        try:
            raw_line = input()
        except EOFError:
            return 0
        try:
            request = json.loads(raw_line)
            response = handle_worker_request(request, state, root=root)
            print(json.dumps({"ok": True, **response}, ensure_ascii=False), flush=True)
            if bool(response.get("shutdown", False)):
                return 0
        except Exception as exc:
            print(
                json.dumps({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, ensure_ascii=False),
                flush=True,
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="对单张游戏地图截图进行定位。")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image")
    parser.add_argument("--map-id")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return run_worker()
    if not args.image or not args.map_id:
        parser.error("--image and --map-id are required unless --worker is used")
    localize_image(args.config, args.image, args.map_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
