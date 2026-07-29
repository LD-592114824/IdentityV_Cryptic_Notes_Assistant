from __future__ import annotations

import numpy as np

from src.tracked_map_overlay import (
    OverlayFrameComposer,
    TrackedMapOverlay,
    Win32LayeredOverlay,
)


def _route_image() -> np.ndarray:
    image = np.zeros((4, 6, 4), dtype=np.uint8)
    image[1:3, 1:5, :3] = (100, 150, 200)
    image[1:3, 1:5, 3] = 255
    return image


def test_composer_projects_only_the_minimum_bounding_rectangle() -> None:
    matrix = np.array([[2.0, 0.0, 10.0], [0.0, 2.0, 20.0], [0.0, 0.0, 1.0]])

    frame = OverlayFrameComposer().compose(_route_image(), matrix, opacity=1.0)

    assert frame.origin == (10, 20)
    assert frame.bgra.shape == (8, 12, 4)
    assert frame.bgra[0, 0, 3] == 0
    assert frame.bgra[3, 3, 3] > 0


def test_composer_premultiplies_alpha_and_opacity() -> None:
    frame = OverlayFrameComposer().compose(_route_image(), np.eye(3), opacity=0.5)
    pixel = frame.bgra[1, 1]

    assert 126 <= int(pixel[3]) <= 128
    np.testing.assert_allclose(pixel[:3], [50, 75, 100], atol=1)


def test_composer_clips_to_screen_bounds() -> None:
    matrix = np.array([[1.0, 0.0, -2.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])

    frame = OverlayFrameComposer().compose(
        _route_image(),
        matrix,
        opacity=1.0,
        screen_bounds=(0, 0, 100, 100),
    )

    assert frame.origin == (0, 0)
    assert frame.bgra.shape[:2] == (3, 4)


def test_empty_or_offscreen_projection_returns_none() -> None:
    composer = OverlayFrameComposer()

    assert composer.compose(np.zeros((0, 0, 4), dtype=np.uint8), np.eye(3)) is None
    assert (
        composer.compose(
            _route_image(),
            np.array([[1, 0, 500], [0, 1, 500], [0, 0, 1]], dtype=float),
            screen_bounds=(0, 0, 100, 100),
        )
        is None
    )


def test_win32_styles_are_topmost_noactivate_and_clickthrough() -> None:
    expected = (
        Win32LayeredOverlay.WS_EX_LAYERED
        | Win32LayeredOverlay.WS_EX_TRANSPARENT
        | Win32LayeredOverlay.WS_EX_NOACTIVATE
        | Win32LayeredOverlay.WS_EX_TOOLWINDOW
    )
    assert Win32LayeredOverlay.EX_STYLE == expected


class _FakeBackend:
    def __init__(self):
        self.updates = []
        self.moves = []
        self.hides = 0
        self.destroyed = 0

    def update(self, frame):
        self.updates.append(frame)

    def move(self, origin):
        self.moves.append(origin)

    def hide(self):
        self.hides += 1

    def destroy(self):
        self.destroyed += 1


def test_overlay_lifecycle_is_repeatable_and_idempotent() -> None:
    backend = _FakeBackend()
    overlay = TrackedMapOverlay(_route_image(), backend=backend)

    overlay.update(np.eye(3), opacity=0.6)
    overlay.update(np.eye(3), opacity=0.7)
    overlay.hide()
    overlay.hide()
    overlay.destroy()
    overlay.destroy()

    assert len(backend.updates) == 2
    assert backend.hides == 2
    assert backend.destroyed == 1


def test_translation_reuses_bitmap_while_zoom_uploads_new_content() -> None:
    backend = _FakeBackend()
    overlay = TrackedMapOverlay(
        _route_image(),
        backend=backend,
        screen_bounds=(0, 0, 200, 200),
    )

    overlay.update(np.eye(3), opacity=0.6)
    overlay.update(
        np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 12.0], [0.0, 0.0, 1.0]]),
        opacity=0.6,
    )
    overlay.update(
        np.array([[1.1, 0.0, 10.0], [0.0, 1.1, 12.0], [0.0, 0.0, 1.0]]),
        opacity=0.6,
    )

    assert len(backend.moves) == 1
    assert len(backend.updates) == 2
