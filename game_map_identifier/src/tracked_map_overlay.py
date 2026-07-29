from __future__ import annotations

import ctypes
import math
import sys
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .route_transform import transform_points, validate_invertible_matrix


class OverlayCompatibilityError(RuntimeError):
    """Raised when Windows cannot provide a safe, capture-excluded overlay."""


@dataclass(frozen=True)
class OverlayFrame:
    origin: tuple[int, int]
    bgra: np.ndarray


class OverlayFrameComposer:
    """Warp a route image into the smallest screen-space premultiplied BGRA frame."""

    def compose(
        self,
        route_image: np.ndarray,
        screen_from_route: np.ndarray,
        *,
        opacity: float = 0.62,
        screen_bounds: tuple[int, int, int, int] | None = None,
    ) -> OverlayFrame | None:
        if not isinstance(route_image, np.ndarray) or route_image.size == 0:
            return None
        if route_image.ndim != 3 or route_image.shape[2] not in (3, 4):
            raise ValueError("route image must be BGR or BGRA")
        matrix = validate_invertible_matrix(screen_from_route)
        height, width = route_image.shape[:2]
        corners = transform_points(
            matrix,
            [(0, 0), (width, 0), (width, height), (0, height)],
        )
        left = int(math.floor(float(corners[:, 0].min())))
        top = int(math.floor(float(corners[:, 1].min())))
        right = int(math.ceil(float(corners[:, 0].max())))
        bottom = int(math.ceil(float(corners[:, 1].max())))

        if screen_bounds is not None:
            screen_left, screen_top, screen_width, screen_height = screen_bounds
            left = max(left, int(screen_left))
            top = max(top, int(screen_top))
            right = min(right, int(screen_left + screen_width))
            bottom = min(bottom, int(screen_top + screen_height))
        if right <= left or bottom <= top:
            return None

        if route_image.shape[2] == 3:
            alpha = np.full((height, width), 255, dtype=np.uint8)
            source = np.dstack([route_image, alpha])
        else:
            source = route_image
        local_matrix = np.array(
            [[1.0, 0.0, -left], [0.0, 1.0, -top], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ) @ matrix
        warped = cv2.warpPerspective(
            source,
            local_matrix,
            (right - left, bottom - top),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        opacity = min(1.0, max(0.0, float(opacity)))
        alpha_f = warped[:, :, 3].astype(np.float32) * opacity / 255.0
        premultiplied = warped.copy()
        premultiplied[:, :, :3] = np.clip(
            warped[:, :, :3].astype(np.float32) * alpha_f[:, :, None],
            0,
            255,
        ).astype(np.uint8)
        premultiplied[:, :, 3] = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
        return OverlayFrame((left, top), np.ascontiguousarray(premultiplied))


class OverlayBackend(Protocol):
    def update(self, frame: OverlayFrame) -> None: ...

    def move(self, origin: tuple[int, int]) -> None: ...

    def hide(self) -> None: ...

    def destroy(self) -> None: ...


class Win32LayeredOverlay:
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_LAYERED = 0x00080000
    WS_EX_NOACTIVATE = 0x08000000
    EX_STYLE = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW

    def __init__(self) -> None:
        if not sys.platform.startswith("win"):
            raise OverlayCompatibilityError("native overlay is available only on Windows")
        self._hwnd: int | None = None
        self._class_name = f"GameMapTrackedOverlay_{id(self):x}"
        self._wndproc = None
        self._instance = None
        self._memory_dc = None
        self._bitmap = None
        self._old_bitmap = None
        self._bits = ctypes.c_void_p()
        self._bitmap_size = (0, 0)
        self._create_window()

    def _create_window(self) -> None:
        from ctypes import wintypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        user32.DefWindowProcW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.DefWindowProcW.restype = ctypes.c_ssize_t
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            wintypes.HMENU,
            wintypes.HINSTANCE,
            ctypes.c_void_p,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        wndproc_type = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t,
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        )

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [
                ("style", wintypes.UINT),
                ("lpfnWndProc", wndproc_type),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
            ]

        user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
        user32.RegisterClassW.restype = wintypes.ATOM

        @wndproc_type
        def wndproc(hwnd, message, wparam, lparam):
            if message == 0x0084:  # WM_NCHITTEST
                return -1  # HTTRANSPARENT
            return user32.DefWindowProcW(hwnd, message, wparam, lparam)

        self._wndproc = wndproc
        instance = kernel32.GetModuleHandleW(None)
        self._instance = instance
        window_class = WNDCLASSW(
            0,
            wndproc,
            0,
            0,
            instance,
            None,
            None,
            None,
            None,
            self._class_name,
        )
        atom = user32.RegisterClassW(ctypes.byref(window_class))
        if not atom and ctypes.get_last_error() not in (0, 1410):
            raise OverlayCompatibilityError("unable to register overlay window class")
        hwnd = user32.CreateWindowExW(
            self.EX_STYLE,
            self._class_name,
            "",
            0x80000000,  # WS_POPUP
            0,
            0,
            1,
            1,
            None,
            None,
            instance,
            None,
        )
        if not hwnd:
            raise OverlayCompatibilityError("unable to create overlay window")
        self._hwnd = int(hwnd)
        # WDA_EXCLUDEFROMCAPTURE is mandatory: without it the next captured frame
        # would contain this overlay and corrupt tracking.
        if not user32.SetWindowDisplayAffinity(hwnd, 0x00000011):
            self.destroy()
            raise OverlayCompatibilityError(
                "Windows does not support capture exclusion for the realtime overlay"
            )

    def update(self, frame: OverlayFrame) -> None:
        if self._hwnd is None:
            raise OverlayCompatibilityError("overlay window has been destroyed")
        image = frame.bgra
        if image.size == 0:
            self.hide()
            return
        from ctypes import wintypes

        class POINT(ctypes.Structure):
            _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

        class SIZE(ctypes.Structure):
            _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]

        class BLENDFUNCTION(ctypes.Structure):
            _fields_ = [
                ("BlendOp", ctypes.c_ubyte),
                ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte),
                ("AlphaFormat", ctypes.c_ubyte),
            ]

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        class BITMAPINFO(ctypes.Structure):
            _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]
        user32.GetDC.argtypes = [wintypes.HWND]
        user32.GetDC.restype = wintypes.HDC
        user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        gdi32.CreateCompatibleDC.restype = wintypes.HDC
        gdi32.CreateDIBSection.argtypes = [
            wintypes.HDC,
            ctypes.POINTER(BITMAPINFO),
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.HANDLE,
            wintypes.DWORD,
        ]
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP
        gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        gdi32.SelectObject.restype = wintypes.HANDLE
        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi32.DeleteDC.argtypes = [wintypes.HDC]
        user32.UpdateLayeredWindow.argtypes = [
            wintypes.HWND,
            wintypes.HDC,
            ctypes.POINTER(POINT),
            ctypes.POINTER(SIZE),
            wintypes.HDC,
            ctypes.POINTER(POINT),
            wintypes.COLORREF,
            ctypes.POINTER(BLENDFUNCTION),
            wintypes.DWORD,
        ]
        user32.UpdateLayeredWindow.restype = wintypes.BOOL
        user32.SetWindowPos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        height, width = image.shape[:2]
        info = BITMAPINFO()
        info.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        info.bmiHeader.biWidth = width
        info.bmiHeader.biHeight = -height
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        info.bmiHeader.biCompression = 0
        screen_dc = user32.GetDC(None)
        if self._bitmap_size != (width, height) or not self._bitmap or not self._memory_dc:
            self._release_bitmap()
            self._memory_dc = gdi32.CreateCompatibleDC(screen_dc)
            self._bitmap = gdi32.CreateDIBSection(
                self._memory_dc,
                ctypes.byref(info),
                0,
                ctypes.byref(self._bits),
                None,
                0,
            )
            if not self._bitmap or not self._bits.value:
                self._release_bitmap()
                if screen_dc:
                    user32.ReleaseDC(None, screen_dc)
                raise OverlayCompatibilityError("unable to allocate overlay bitmap")
            self._old_bitmap = gdi32.SelectObject(self._memory_dc, self._bitmap)
            self._bitmap_size = (width, height)
        try:
            ctypes.memmove(self._bits.value, image.ctypes.data, image.nbytes)
            destination = POINT(*frame.origin)
            size = SIZE(width, height)
            source = POINT(0, 0)
            blend = BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, AC_SRC_ALPHA
            if not user32.UpdateLayeredWindow(
                self._hwnd,
                screen_dc,
                ctypes.byref(destination),
                ctypes.byref(size),
                self._memory_dc,
                ctypes.byref(source),
                0,
                ctypes.byref(blend),
                0x00000002,
            ):
                raise OverlayCompatibilityError("UpdateLayeredWindow failed")
            user32.SetWindowPos(
                self._hwnd,
                ctypes.c_void_p(-1),
                frame.origin[0],
                frame.origin[1],
                width,
                height,
                0x0010 | 0x0040,  # SWP_NOACTIVATE | SWP_SHOWWINDOW
            )
            user32.ShowWindow(self._hwnd, 4)  # SW_SHOWNOACTIVATE
        finally:
            user32.ReleaseDC(None, screen_dc)

    def move(self, origin: tuple[int, int]) -> None:
        if self._hwnd is None:
            raise OverlayCompatibilityError("overlay window has been destroyed")
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        user32.SetWindowPos(
            self._hwnd,
            ctypes.c_void_p(-1),
            int(origin[0]),
            int(origin[1]),
            0,
            0,
            0x0001 | 0x0010 | 0x0040,  # SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW
        )

    def _release_bitmap(self) -> None:
        if self._memory_dc:
            gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]
            if self._old_bitmap:
                gdi32.SelectObject(self._memory_dc, self._old_bitmap)
            if self._bitmap:
                gdi32.DeleteObject(self._bitmap)
            gdi32.DeleteDC(self._memory_dc)
        self._memory_dc = None
        self._bitmap = None
        self._old_bitmap = None
        self._bits = ctypes.c_void_p()
        self._bitmap_size = (0, 0)

    def hide(self) -> None:
        if self._hwnd is not None:
            ctypes.windll.user32.ShowWindow(self._hwnd, 0)  # type: ignore[attr-defined]

    def destroy(self) -> None:
        self._release_bitmap()
        hwnd, self._hwnd = self._hwnd, None
        if hwnd is not None:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            user32.DestroyWindow(hwnd)
            if self._instance is not None:
                user32.UnregisterClassW(self._class_name, self._instance)
        self._instance = None


class TrackedMapOverlay:
    def __init__(
        self,
        route_image: np.ndarray,
        *,
        backend: OverlayBackend | None = None,
        composer: OverlayFrameComposer | None = None,
        screen_bounds: tuple[int, int, int, int] | None = None,
    ) -> None:
        if not isinstance(route_image, np.ndarray) or route_image.size == 0:
            raise ValueError("route_image must not be empty")
        self._route_image = route_image.copy()
        self._backend = backend or Win32LayeredOverlay()
        self._composer = composer or OverlayFrameComposer()
        self._screen_bounds = screen_bounds
        self._destroyed = False
        self._base_matrix: np.ndarray | None = None
        self._base_frame: OverlayFrame | None = None
        self._base_opacity: float | None = None
        self._cached_scale_key: int | None = None
        self._cached_scaled: np.ndarray | None = None
        self._last_content_token: tuple | None = None
        self._base_revision = 0

    @staticmethod
    def _similarity_ratio(
        current: np.ndarray,
        base: np.ndarray,
    ) -> np.ndarray | None:
        try:
            ratio = current @ np.linalg.inv(base)
        except np.linalg.LinAlgError:
            return None
        if (
            not np.isfinite(ratio).all()
            or abs(float(ratio[2, 0])) > 1e-8
            or abs(float(ratio[2, 1])) > 1e-8
            or abs(float(ratio[2, 2] - 1.0)) > 1e-8
            or abs(float(ratio[0, 1])) > 1e-5
            or abs(float(ratio[1, 0])) > 1e-5
            or abs(float(ratio[0, 0] - ratio[1, 1])) > 1e-5
            or float(ratio[0, 0]) <= 0
        ):
            return None
        return ratio

    def _clip_cached_frame(
        self,
        origin: tuple[int, int],
        image: np.ndarray,
        *,
        scale_key: int,
    ) -> tuple[OverlayFrame | None, tuple]:
        left, top = int(origin[0]), int(origin[1])
        height, width = image.shape[:2]
        crop_left = crop_top = 0
        crop_right, crop_bottom = width, height
        if self._screen_bounds is not None:
            bound_left, bound_top, bound_width, bound_height = self._screen_bounds
            crop_left = max(0, int(bound_left) - left)
            crop_top = max(0, int(bound_top) - top)
            crop_right = min(width, int(bound_left + bound_width) - left)
            crop_bottom = min(height, int(bound_top + bound_height) - top)
        token = (
            self._base_revision,
            scale_key,
            crop_left,
            crop_top,
            crop_right,
            crop_bottom,
        )
        if crop_right <= crop_left or crop_bottom <= crop_top:
            return None, token
        clipped = image[crop_top:crop_bottom, crop_left:crop_right]
        return (
            OverlayFrame(
                (left + crop_left, top + crop_top),
                np.ascontiguousarray(clipped),
            ),
            token,
        )

    def _compose_fast(
        self,
        matrix: np.ndarray,
        opacity: float,
    ) -> tuple[OverlayFrame | None, tuple | None]:
        if (
            self._base_matrix is None
            or self._base_frame is None
            or self._base_opacity is None
            or abs(self._base_opacity - opacity) > 1e-6
        ):
            self._base_matrix = matrix.copy()
            self._base_opacity = opacity
            self._base_frame = self._composer.compose(
                self._route_image,
                matrix,
                opacity=opacity,
                screen_bounds=None,
            )
            self._base_revision += 1
            self._cached_scale_key = None
            self._cached_scaled = None
        if self._base_frame is None or self._base_matrix is None:
            return None, None
        ratio = self._similarity_ratio(matrix, self._base_matrix)
        if ratio is None:
            self._base_matrix = None
            return self._compose_fast(matrix, opacity)
        scale = float(ratio[0, 0])
        scale_key = max(1, int(round(scale * 2048.0)))
        quantized_scale = scale_key / 2048.0
        if self._cached_scale_key != scale_key or self._cached_scaled is None:
            base_image = self._base_frame.bgra
            width = max(1, int(round(base_image.shape[1] * quantized_scale)))
            height = max(1, int(round(base_image.shape[0] * quantized_scale)))
            if width == base_image.shape[1] and height == base_image.shape[0]:
                self._cached_scaled = base_image
            else:
                self._cached_scaled = cv2.resize(
                    base_image,
                    (width, height),
                    interpolation=cv2.INTER_LINEAR,
                )
            self._cached_scale_key = scale_key
        base_x, base_y = self._base_frame.origin
        origin = (
            int(round(quantized_scale * base_x + float(ratio[0, 2]))),
            int(round(quantized_scale * base_y + float(ratio[1, 2]))),
        )
        return self._clip_cached_frame(
            origin,
            self._cached_scaled,
            scale_key=scale_key,
        )

    def update(self, screen_from_route: np.ndarray, *, opacity: float = 0.62) -> bool:
        if self._destroyed:
            return False
        matrix = validate_invertible_matrix(screen_from_route)
        opacity = min(1.0, max(0.0, float(opacity)))
        frame, content_token = self._compose_fast(matrix, opacity)
        if frame is None:
            self.hide()
            return False
        mover = getattr(self._backend, "move", None)
        if content_token == self._last_content_token and callable(mover):
            mover(frame.origin)
        else:
            self._backend.update(frame)
            self._last_content_token = content_token
        return True

    def hide(self) -> None:
        if not self._destroyed:
            self._backend.hide()

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self._base_frame = None
        self._cached_scaled = None
        self._backend.destroy()
