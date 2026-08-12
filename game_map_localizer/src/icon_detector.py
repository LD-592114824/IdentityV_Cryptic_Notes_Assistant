from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import base64
import json
import socket
import subprocess
import sys
import time

import cv2
import numpy as np

from .color_segmenter import mask_from_hsv_ranges


_YOLO_MODELS: dict[str, object] = {}
_OPENCV_DNN_MODELS: dict[str, cv2.dnn.Net] = {}


def _localizer_root() -> Path:
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]


@dataclass
class PlayerMarkerDetection:
    player_id: str
    center: tuple[float, float] | None
    mask: np.ndarray
    candidates: list[tuple[float, float, float, tuple[int, int, int, int], float]]
    color_bgr: tuple[int, int, int]


@dataclass
class PlayerDetection:
    center: tuple[float, float] | None
    mask: np.ndarray
    candidates: list[tuple[float, float, float, tuple[int, int, int, int], float]]
    markers: dict[str, PlayerMarkerDetection]


def _filter_small_components(mask: np.ndarray, min_area: int, max_area: int) -> np.ndarray:
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    out = np.zeros(mask.shape, dtype=np.uint8)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area < min_area or area > max_area:
            continue
        if w > 90 or h > 90:
            continue
        out[labels == label] = 255
    return out


def build_dynamic_ignore_mask(
    image_bgr: np.ndarray,
    cfg: dict,
    player_detection: PlayerDetection | None = None,
    *,
    include_player_detection: bool = True,
) -> np.ndarray:
    colors = cfg.get("colors", {})
    icon_cfg = cfg.get("icon_filter", {})
    min_area = int(icon_cfg.get("min_area", 18))
    max_area = int(icon_cfg.get("max_area", 700))
    detection = player_detection
    if detection is None and include_player_detection:
        detection = detect_player_icons(image_bgr, cfg)
    player_masks = [marker.mask for marker in detection.markers.values()] if detection is not None else []
    masks = [
        mask_from_hsv_ranges(image_bgr, colors.get("red_icon_hsv", [])),
        mask_from_hsv_ranges(image_bgr, colors.get("purple_white_icon_hsv", [])),
        *player_masks,
    ]
    ignore = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    for mask in masks:
        ignore = cv2.bitwise_or(ignore, _filter_small_components(mask, min_area, max_area))
    dilate = int(icon_cfg.get("dilate", 5))
    if dilate > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
        ignore = cv2.dilate(ignore, kernel, iterations=1)
    return ignore


def _marker_ranges(colors: dict) -> list[tuple[str, list]]:
    configured = colors.get("player_markers_hsv")
    if isinstance(configured, dict):
        ranges = [(str(player_id), value) for player_id, value in configured.items() if isinstance(value, list)]
        if ranges:
            return sorted(ranges, key=lambda item: (not item[0].isdigit(), int(item[0]) if item[0].isdigit() else item[0]))
    return [("1", colors.get("player_hsv", []))]


def _marker_color(colors: dict, player_id: str) -> tuple[int, int, int]:
    configured = colors.get("player_markers_bgr", {})
    value = configured.get(player_id) if isinstance(configured, dict) else None
    if isinstance(value, list) and len(value) >= 3:
        return tuple(int(max(0, min(255, channel))) for channel in value[:3])
    defaults = {"1": (0, 255, 255), "2": (255, 160, 0), "3": (80, 220, 80), "4": (0, 140, 255)}
    return defaults.get(player_id, (255, 255, 255))


def _detect_marker(image_bgr: np.ndarray, player_id: str, ranges: list, cfg: dict) -> PlayerMarkerDetection:
    icon_cfg = cfg.get("icon_filter", {})
    colors = cfg.get("colors", {})
    primary_id = str(icon_cfg.get("primary_player_id", "1"))
    is_teammate_marker = player_id != primary_id
    mask = mask_from_hsv_ranges(image_bgr, ranges)
    morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, morph, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, morph, iterations=1)
    min_area = float(icon_cfg.get("player_min_area", 35))
    max_area = float(icon_cfg.get("player_max_area", 450))
    pref_s = float(icon_cfg.get("player_preferred_saturation", 125))
    pref_v = float(icon_cfg.get("player_preferred_value", 180))
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, float, float, tuple[int, int, int, int], float]] = []
    best: tuple[float, float, float] | None = None
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        ratio = w / max(1, h)
        if ratio < 0.35 or ratio > 3.2:
            continue
        moments = cv2.moments(contour)
        if abs(moments["m00"]) < 1e-6:
            cx, cy = x + w / 2.0, y + h / 2.0
        else:
            cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        perimeter = float(cv2.arcLength(contour, True))
        circularity = float(4 * np.pi * area / (perimeter * perimeter + 1e-6))
        extent = float(area / max(1, w * h))
        contour_mask = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(contour_mask, [contour], -1, 255, -1)
        hsv_values = hsv[contour_mask > 0]
        mean_s = float(np.mean(hsv_values[:, 1])) if hsv_values.size else 0.0
        mean_v = float(np.mean(hsv_values[:, 2])) if hsv_values.size else 0.0
        ratio_score = float(np.exp(-abs(np.log(max(1e-6, ratio))) * 1.7))
        score = (
            0.30 * ratio_score
            + 0.25 * min(1.0, circularity / 0.72)
            + 0.15 * min(1.0, extent / 0.58)
            + 0.15 * min(1.0, mean_s / max(1.0, pref_s))
            + 0.10 * min(1.0, mean_v / max(1.0, pref_v))
            + 0.05 * min(1.0, area / max_area)
        )
        if is_teammate_marker:
            # Colored map decorations often overlap teammate hues.  Actual
            # teammate markers are compact, filled, near-circular number dots.
            if area < float(icon_cfg.get("teammate_min_area", min_area)):
                continue
            if not (
                float(icon_cfg.get("teammate_min_aspect", 0.55)) <= ratio
                <= float(icon_cfg.get("teammate_max_aspect", 1.45))
            ):
                continue
            if circularity < float(icon_cfg.get("teammate_min_circularity", 0.55)):
                continue
            if extent < float(icon_cfg.get("teammate_min_extent", 0.50)):
                continue
            if score < float(icon_cfg.get("teammate_min_score", 0.72)):
                continue
        candidates.append((area, float(cx), float(cy), (int(x), int(y), int(w), int(h)), float(score)))
        if best is None or score > best[0]:
            best = (float(score), float(cx), float(cy))
    candidates.sort(key=lambda item: item[4], reverse=True)
    center = (best[1], best[2]) if best is not None else None
    return PlayerMarkerDetection(
        player_id=player_id,
        center=center,
        mask=mask,
        candidates=candidates,
        color_bgr=_marker_color(colors, player_id),
    )


def _yolo_player_id(class_index: int, names: object) -> str | None:
    name = names.get(class_index) if isinstance(names, dict) else None
    name = str(name or "").lower().strip()
    if name.startswith("player_") and name[7:].isdigit():
        player_id = name[7:]
        return player_id if player_id in {"1", "2", "3", "4"} else None
    player_id = str(class_index + 1)
    return player_id if player_id in {"1", "2", "3", "4"} else None


def _detect_player_icons_yolo(image_bgr: np.ndarray, cfg: dict, detector_cfg: dict) -> PlayerDetection:
    if bool(detector_cfg.get("yolo_server_enabled", False)):
        try:
            return _detect_player_icons_yolo_server(image_bgr, cfg, detector_cfg)
        except OSError:
            model_path = Path(str(detector_cfg["yolo_model_path"]))
            if not model_path.is_absolute(): model_path = Path(__file__).resolve().parents[1] / model_path
            subprocess.Popen([sys.executable, str(Path(__file__).resolve().parents[1] / "yolo_player_server.py"), "--model", str(model_path), "--port", str(detector_cfg.get("yolo_server_port", 49285)), "--imgsz", str(detector_cfg.get("yolo_imgsz", 1280)), "--confidence", str(detector_cfg.get("yolo_confidence", 0.25)), "--iou", str(detector_cfg.get("yolo_iou", 0.5))], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for _ in range(30):
                time.sleep(0.1)
                try: return _detect_player_icons_yolo_server(image_bgr, cfg, detector_cfg)
                except OSError: continue
    model_value = str(detector_cfg.get("yolo_model_path", "")).strip()
    if not model_value:
        raise RuntimeError("YOLO player detector is enabled but yolo_model_path is missing")
    model_path = Path(model_value).expanduser()
    if not model_path.is_absolute():
        model_path = _localizer_root() / model_path
    model_path = model_path.resolve()
    if not model_path.exists():
        raise RuntimeError(f"YOLO player model not found: {model_path}")
    model_key = str(model_path)
    model = _YOLO_MODELS.get(model_key)
    if model is None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("YOLO player detector requires the ultralytics package") from exc
        model = YOLO(str(model_path))
        _YOLO_MODELS[model_key] = model

    device = detector_cfg.get("yolo_device", "")
    results = model.predict(
        source=image_bgr,
        conf=float(detector_cfg.get("yolo_confidence", 0.25)),
        iou=float(detector_cfg.get("yolo_iou", 0.5)),
        imgsz=int(detector_cfg.get("yolo_imgsz", 1280)),
        device=device if device is not None else "",
        verbose=False,
    )
    colors = cfg.get("colors", {})
    image_h, image_w = image_bgr.shape[:2]
    detections: dict[str, tuple[float, float, float, tuple[int, int, int, int]]] = {}
    names = results[0].names if results else {}
    if results and results[0].boxes is not None:
        for raw_box in results[0].boxes:
            player_id = _yolo_player_id(int(raw_box.cls[0].item()), names)
            if player_id is None:
                continue
            score = float(raw_box.conf[0].item())
            x1, y1, x2, y2 = (float(value) for value in raw_box.xyxy[0].tolist())
            left = max(0, min(image_w - 1, int(np.floor(x1))))
            top = max(0, min(image_h - 1, int(np.floor(y1))))
            right = max(left + 1, min(image_w, int(np.ceil(x2))))
            bottom = max(top + 1, min(image_h, int(np.ceil(y2))))
            width, height = right - left, bottom - top
            candidate = (score, left + width / 2.0, top + height / 2.0, (left, top, width, height))
            if player_id not in detections or score > detections[player_id][0]:
                detections[player_id] = candidate

    markers: dict[str, PlayerMarkerDetection] = {}
    for player_id, (score, center_x, center_y, rect) in detections.items():
        left, top, width, height = rect
        mask = np.zeros((image_h, image_w), dtype=np.uint8)
        mask[top : top + height, left : left + width] = 255
        area = float(width * height)
        markers[player_id] = PlayerMarkerDetection(
            player_id=player_id,
            center=(center_x, center_y),
            mask=mask,
            candidates=[(area, center_x, center_y, rect, score)],
            color_bgr=_marker_color(colors, player_id),
        )
    primary_id = str(cfg.get("icon_filter", {}).get("primary_player_id", "1"))
    primary = markers.get(primary_id)
    full_mask = np.zeros((image_h, image_w), dtype=np.uint8)
    for marker in markers.values():
        full_mask = cv2.bitwise_or(full_mask, marker.mask)
    return PlayerDetection(
        center=primary.center if primary is not None else None,
        mask=full_mask,
        candidates=primary.candidates if primary is not None else [],
        markers=markers,
    )


def _detect_player_icons_yolo_server(image_bgr: np.ndarray, cfg: dict, detector_cfg: dict) -> PlayerDetection:
    encoded = cv2.imencode(".png", image_bgr)[1].tobytes()
    request = json.dumps({"image": base64.b64encode(encoded).decode("ascii")}).encode("utf-8") + b"\n"
    with socket.create_connection((str(detector_cfg.get("yolo_server_host", "127.0.0.1")), int(detector_cfg.get("yolo_server_port", 49285))), timeout=3) as client:
        client.sendall(request)
        response = b""
        while not response.endswith(b"\n"):
            response += client.recv(65536)
    image_h, image_w = image_bgr.shape[:2]
    colors = cfg.get("colors", {})
    markers = {}
    for item in json.loads(response.decode("utf-8")).get("players", []):
        player_id, score = str(item["id"]), float(item["score"])
        x1, y1, x2, y2 = item["xyxy"]
        x, y = max(0, int(x1)), max(0, int(y1))
        w, h = max(1, min(image_w, int(np.ceil(x2))) - x), max(1, min(image_h, int(np.ceil(y2))) - y)
        mask = np.zeros((image_h, image_w), dtype=np.uint8); mask[y:y+h, x:x+w] = 255
        cx, cy = x + w / 2.0, y + h / 2.0
        marker = PlayerMarkerDetection(player_id, (cx, cy), mask, [(float(w*h), cx, cy, (x, y, w, h), score)], _marker_color(colors, player_id))
        if player_id not in markers or score > markers[player_id].candidates[0][4]: markers[player_id] = marker
    primary = markers.get(str(cfg.get("icon_filter", {}).get("primary_player_id", "1")))
    mask = np.zeros((image_h, image_w), dtype=np.uint8)
    for marker in markers.values(): mask = cv2.bitwise_or(mask, marker.mask)
    return PlayerDetection(primary.center if primary else None, mask, primary.candidates if primary else [], markers)


def _load_opencv_dnn_net(detector_cfg: dict):
    path = Path(str(detector_cfg["yolo_model_path"]))
    if not path.is_absolute():
        path = _localizer_root() / path
    key = str(path.resolve())
    net = _OPENCV_DNN_MODELS.get(key)
    if net is None:
        # OpenCV's filename loader is not Unicode-safe on every Windows build.
        net = cv2.dnn.readNetFromONNX(np.fromfile(path, dtype=np.uint8))
        _OPENCV_DNN_MODELS[key] = net
    return net


def preload_opencv_dnn(cfg: dict) -> bool:
    detector_cfg = cfg.get("player_detector", {})
    if not isinstance(detector_cfg, dict) or str(detector_cfg.get("backend", "")).strip().lower() != "opencv_dnn":
        return False
    _load_opencv_dnn_net(detector_cfg)
    return True


def _detect_player_icons_opencv_dnn(image_bgr: np.ndarray, cfg: dict, detector_cfg: dict) -> PlayerDetection:
    net = _load_opencv_dnn_net(detector_cfg)
    size = int(detector_cfg.get("yolo_imgsz", 1280)); h, w = image_bgr.shape[:2]
    scale = min(size / w, size / h); nw, nh = round(w * scale), round(h * scale)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8); canvas[pad_y:pad_y+nh, pad_x:pad_x+nw] = cv2.resize(image_bgr, (nw, nh))
    net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True)); output = net.forward()[0].T
    boxes, scores, classes = [], [], []
    for row in output:
        class_id = int(np.argmax(row[4:])); score = float(row[4 + class_id])
        if score < float(detector_cfg.get("yolo_confidence", .25)): continue
        cx, cy, bw, bh = row[:4]; boxes.append([int((cx-bw/2-pad_x)/scale), int((cy-bh/2-pad_y)/scale), int(bw/scale), int(bh/scale)]); scores.append(score); classes.append(class_id)
    keep = cv2.dnn.NMSBoxes(boxes, scores, float(detector_cfg.get("yolo_confidence", .25)), float(detector_cfg.get("yolo_iou", .5)))
    colors = cfg.get("colors", {}); markers = {}; full = np.zeros((h,w), np.uint8)
    for index in np.array(keep).reshape(-1) if len(keep) else []:
        cls, x, y, bw, bh, score = classes[index] + 1, *boxes[index], scores[index]
        x, y = max(0,x), max(0,y); bw, bh = min(w-x,bw), min(h-y,bh)
        pid=str(cls); mask=np.zeros((h,w),np.uint8); mask[y:y+bh,x:x+bw]=255; full=cv2.bitwise_or(full,mask); cx,cy=x+bw/2,y+bh/2
        item=PlayerMarkerDetection(pid,(cx,cy),mask,[(float(bw*bh),cx,cy,(x,y,bw,bh),score)],_marker_color(colors,pid))
        if pid not in markers or score>markers[pid].candidates[0][4]: markers[pid]=item
    primary=markers.get(str(cfg.get("icon_filter",{}).get("primary_player_id","1")))
    return PlayerDetection(primary.center if primary else None,full,primary.candidates if primary else [],markers)


def detect_player_icons(image_bgr: np.ndarray, cfg: dict) -> PlayerDetection:
    detector_cfg = cfg.get("player_detector", {})
    if isinstance(detector_cfg, dict) and str(detector_cfg.get("backend", "hsv")).strip().lower() == "opencv_dnn":
        return _detect_player_icons_opencv_dnn(image_bgr, cfg, detector_cfg)
    if isinstance(detector_cfg, dict) and str(detector_cfg.get("backend", "hsv")).strip().lower() == "yolo":
        return _detect_player_icons_yolo(image_bgr, cfg, detector_cfg)
    colors = cfg.get("colors", {})
    icon_cfg = cfg.get("icon_filter", {})
    markers = {
        player_id: _detect_marker(image_bgr, player_id, ranges, cfg)
        for player_id, ranges in _marker_ranges(colors)
    }
    primary_id = str(icon_cfg.get("primary_player_id", "1"))
    primary = markers.get(primary_id)
    mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    for marker in markers.values():
        mask = cv2.bitwise_or(mask, marker.mask)
    return PlayerDetection(
        center=primary.center if primary is not None else None,
        mask=mask,
        candidates=primary.candidates if primary is not None else [],
        markers=markers,
    )


def detect_player_icon(image_bgr: np.ndarray, cfg: dict) -> PlayerDetection:
    """Backward-compatible single-player view centered on the primary marker."""
    return detect_player_icons(image_bgr, cfg)
