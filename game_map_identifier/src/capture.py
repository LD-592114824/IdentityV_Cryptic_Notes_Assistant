from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import cv2
import mss
import numpy as np

from .config import roi_from_app

ROI = Tuple[int, int, int, int]


class CaptureError(RuntimeError):
    """Raised when screen capture cannot be completed."""


@dataclass(frozen=True)
class CaptureInfo:
    image: np.ndarray
    roi: ROI
    mode: str
    window_title: str = ""
    message: str = ""


def _screen_size() -> Tuple[int, int]:
    with mss.mss() as sct:
        monitor = sct.monitors[0]
        return int(monitor["width"]), int(monitor["height"])


def primary_screen_bounds() -> ROI:
    """Return the primary monitor bounds used by fullscreen game capture."""
    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        return (
            int(monitor["left"]),
            int(monitor["top"]),
            int(monitor["width"]),
            int(monitor["height"]),
        )


def validate_screen_roi(roi: ROI) -> None:
    screen_w, screen_h = _screen_size()
    x, y, w, h = roi
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise CaptureError(f"截图区域非法：{roi}")
    if x + w > screen_w or y + h > screen_h:
        raise CaptureError(f"截图区域超出屏幕：{roi}，屏幕尺寸={screen_w}x{screen_h}")


def grab_screen_roi(roi: ROI) -> np.ndarray:
    validate_screen_roi(roi)
    x, y, w, h = roi
    with mss.mss() as sct:
        shot = sct.grab({"left": x, "top": y, "width": w, "height": h})
        frame = np.array(shot, dtype=np.uint8)
    # mss returns BGRA; OpenCV convention here is BGR.
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)


def capture_fixed_roi(app_config: Mapping[str, Any], roi_key: str, message: str = "") -> CaptureInfo:
    roi = roi_from_app(app_config, roi_key)
    return CaptureInfo(
        image=grab_screen_roi(roi),
        roi=roi,
        mode=f"fixed_screen_roi:{roi_key}",
        message=message or f"固定屏幕区域截图成功：{roi_key}",
    )


def find_window(title_keyword: str):
    if not title_keyword:
        raise CaptureError("game_window_title 为空，无法按窗口模式截图")
    try:
        import pygetwindow as gw
    except Exception as exc:  # pragma: no cover - depends on desktop package.
        raise CaptureError("未安装或无法导入 pygetwindow，请安装依赖或改用固定截图区域模式") from exc

    windows = gw.getWindowsWithTitle(title_keyword)
    windows = [w for w in windows if getattr(w, "width", 0) > 0 and getattr(w, "height", 0) > 0]
    if not windows:
        raise CaptureError(f"找不到标题包含“{title_keyword}”的游戏窗口")
    # Prefer the largest matching window; titles can match launchers or overlays.
    return max(windows, key=lambda w: int(w.width) * int(w.height))


def capture_from_config(app_config: Mapping[str, Any], allow_fallback: bool = True) -> CaptureInfo:
    mode = str(app_config.get("capture_mode", "fixed_screen_roi"))
    fixed_roi = roi_from_app(app_config, "screen_capture_roi")

    if mode == "fixed_screen_roi":
        return CaptureInfo(
            image=grab_screen_roi(fixed_roi),
            roi=fixed_roi,
            mode=mode,
            message="固定屏幕区域截图成功",
        )

    if mode != "window_relative":
        raise CaptureError(f"未知截图模式：{mode}")

    try:
        title = str(app_config.get("game_window_title", ""))
        rel = roi_from_app(app_config, "window_relative_map_roi")
        win = find_window(title)
        abs_roi = (int(win.left) + rel[0], int(win.top) + rel[1], rel[2], rel[3])
        return CaptureInfo(
            image=grab_screen_roi(abs_roi),
            roi=abs_roi,
            mode=mode,
            window_title=getattr(win, "title", title),
            message=f"窗口模式截图成功：{getattr(win, 'title', title)}",
        )
    except CaptureError as exc:
        if not allow_fallback:
            raise
        try:
            image = grab_screen_roi(fixed_roi)
        except CaptureError:
            raise exc
        return CaptureInfo(
            image=image,
            roi=fixed_roi,
            mode="fixed_screen_roi",
            message=f"窗口定位失败，已退回固定截图区域：{exc}",
        )
