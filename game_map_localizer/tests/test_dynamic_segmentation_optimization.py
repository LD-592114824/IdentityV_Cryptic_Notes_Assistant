import cv2
import numpy as np
import pytest

from src.color_segmenter import (
    _compact_icon_components, _paint_component, _fill_semantic_marker_holes,
    mask_from_hsv_ranges, suppress_fog_like_corridor_components,
)


@pytest.mark.parametrize("radius", [0, 1, 3, 20, 48])
@pytest.mark.parametrize("position", ["empty", "center", "corner", "edges", "full", "scattered"])
def test_local_fill_equals_full_canvas_closing_even_at_borders(radius, position):
    rng = np.random.default_rng(18)
    mask = (rng.random((97, 131)) > .92).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    marker = np.zeros_like(mask)
    if position == "center": marker[40:48, 60:66] = 255
    elif position == "corner": marker[:8, :9] = 255
    elif position == "edges": marker[-8:, -11:] = 255
    elif position == "full": marker[:] = 255
    elif position == "scattered": marker[::25, ::37] = 255
    mask[marker > 0] = 0
    # Include negative strides and a non-binary ignore value.
    mask, marker = mask[::-1, ::-1], marker[::-1, ::-1]
    marker[marker > 0] = 127
    saved, saved_marker = mask.copy(), marker.copy()
    r = max(1, radius)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1)))
    expected = cv2.bitwise_or(mask, cv2.bitwise_and(closed, marker))
    for bbox in (None, cv2.boundingRect(marker)):
        actual = _fill_semantic_marker_holes(mask, marker, radius=radius, marker_bbox=bbox)
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(mask, saved)
    np.testing.assert_array_equal(marker, saved_marker)


@pytest.mark.parametrize("seed", range(8))
def test_compact_labels_preserve_component_geometry_holes_and_global_mask(seed):
    rng = np.random.default_rng(seed)
    raw = np.zeros((211, 307), np.uint8)
    for _ in range(30):
        center = tuple(int(v) for v in rng.integers([0, 0], [307, 211]))
        cv2.circle(raw, center, int(rng.integers(1, 12)), 255, -1)
    cv2.circle(raw, (150, 100), 20, 255, 2)
    if seed == 0: raw.fill(0)
    raw = raw[::2, ::-1]
    saved = raw.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    expected = np.zeros_like(raw)
    for label in range(1, count):
        if 3 <= stats[label, 4] <= 250:
            expected[labels == label] = 255
    region, local_count, local_labels, local_stats = _compact_icon_components(raw)
    actual = np.zeros_like(raw)
    for label in range(1, local_count):
        if 3 <= local_stats[label, 4] <= 250:
            _paint_component(actual[region], local_labels, label, local_stats[label])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(raw, saved)


@pytest.mark.parametrize("ranges", [[], [[1,2]], [[0,0,0,179,255,255]], [[0,0,0,20,200,180], [10,15,20,35,255,255]]])
def test_hsv_union_remains_independent_and_exact(ranges):
    hsv = np.random.default_rng(1).integers(0, 256, (43, 59, 3), dtype=np.uint8)
    image = np.zeros_like(hsv)
    saved = hsv.copy()
    expected = np.zeros(hsv.shape[:2], np.uint8)
    for limits in ranges:
        if len(limits) == 6:
            expected |= cv2.inRange(hsv, np.array(limits[:3], np.uint8), np.array(limits[3:], np.uint8))
    actual = mask_from_hsv_ranges(image, ranges, hsv=hsv)
    np.testing.assert_array_equal(actual, expected)
    actual.fill(0)
    np.testing.assert_array_equal(hsv, saved)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32])
def test_fog_component_local_statistics_preserve_room_overlap_and_value_order(dtype):
    rng = np.random.default_rng(23)
    corridor = np.zeros((120, 180), np.uint8)
    corridor[5:40, 5:40] = 255
    corridor[50:100, 10:60] = 255
    corridor[20:100, 100:170] = 255
    corridor = corridor.astype(dtype)
    room = np.zeros_like(corridor);room[10, 10] = 255
    hsv = np.zeros((*corridor.shape, 3), np.uint8)
    hsv[:, :, 2] = 70
    hsv[20:100, 100:170, 2] = rng.integers(50, 150, (80, 70), dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((corridor > 0).astype(np.uint8), 8)
    expected = corridor.copy()
    for label in range(1, count):
        component = labels == label
        values = hsv[:, :, 2][component].astype(np.float32)
        if stats[label, 4] >= 500 and not np.any((room > 0) & component) and np.median(values) <= 85 and np.std(values) <= 8:
            expected[component] = 0
    actual = suppress_fog_like_corridor_components(corridor, room, np.zeros_like(hsv), {}, hsv=hsv)
    np.testing.assert_array_equal(actual, expected)
