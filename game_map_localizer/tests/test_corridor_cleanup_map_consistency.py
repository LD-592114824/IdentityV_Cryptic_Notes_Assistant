from dataclasses import fields

import cv2
import numpy as np

from localize_frame import _synchronize_corridor_cleanup
from src.color_segmenter import SegmentationResult


def _evidence():
    shape = (20, 30)
    corridor = np.zeros(shape, np.uint8)
    corridor[3:8, 4:10] = 255
    corridor[12:17, 18:25] = 255
    room = np.zeros(shape, np.uint8)
    room[3:5, 4:7] = 255  # Independently classified room must survive.
    edge = np.zeros(shape, np.uint8)
    edge[7, 4:10] = 255  # Independent wall evidence must survive.
    structure = corridor | room
    ignored = np.zeros(shape, np.uint8)
    ignored[6, 4] = 255
    background = np.zeros(shape, np.uint8)
    background[3:8, 4:10] = 255
    background[0, :] = 255
    valid = structure | background
    return SegmentationResult(
        corridor, room, structure, edge, np.zeros(shape, np.uint8),
        np.full(shape, 255, np.uint8), valid, cv2.bitwise_not(valid | ignored),
        ignored, background, background.copy(), (background / 255).astype(np.float32),
    )


def test_rejected_corridor_becomes_unknown_without_erasing_room_or_wall():
    before = _evidence()
    filtered = before.corridor_mask.copy()
    filtered[3:8, 4:10] = 0
    cleaned, stats = _synchronize_corridor_cleanup(before, filtered)
    removed = (before.corridor_mask > 0) & (filtered == 0) & (before.room_mask == 0)
    assert stats['map_removed_pixels'] == stats['cleanup_unknown_pixels'] == 24
    for name in ('map_mask', 'valid_mask', 'known_background_mask', 'bg_full_mask', 'bg_confidence_map'):
        assert np.count_nonzero(getattr(cleaned, name)[removed]) == 0
    assert np.all(cleaned.unknown_mask[removed & (before.ignore_mask == 0)] == 255)
    assert np.count_nonzero(cleaned.unknown_mask[before.ignore_mask > 0]) == 0
    assert np.all(cleaned.map_mask[before.room_mask > 0] == 255)
    assert np.array_equal(cleaned.edge_mask, before.edge_mask)
    assert np.array_equal(cleaned.visible_mask, before.visible_mask)
    assert cleaned.map_mask.shape == before.map_mask.shape
    assert np.all(cleaned.corridor_mask[12:17, 18:25] == 255)
    # Nothing outside rejected pixels changes in the matching evidence.
    for name in ('map_mask', 'valid_mask', 'known_background_mask', 'bg_full_mask'):
        assert np.array_equal(getattr(cleaned, name)[~removed], getattr(before, name)[~removed])


def test_cleanup_does_not_mutate_original_observation_and_is_idempotent():
    original = _evidence()
    snapshots = {f.name: getattr(original, f.name).copy() for f in fields(original)
                 if isinstance(getattr(original, f.name), np.ndarray)}
    filtered = original.corridor_mask.copy()
    filtered[3:8, 4:10] = 0
    cleaned, _ = _synchronize_corridor_cleanup(original, filtered)
    for name, value in snapshots.items():
        assert np.array_equal(getattr(original, name), value)
    again, stats = _synchronize_corridor_cleanup(cleaned, filtered)
    assert stats['map_removed_pixels'] == stats['cleanup_unknown_pixels'] == 0
    for name in snapshots:
        assert np.array_equal(getattr(cleaned, name), getattr(again, name))


def test_no_corridor_rejection_preserves_all_masks():
    original = _evidence()
    cleaned, stats = _synchronize_corridor_cleanup(original, original.corridor_mask)
    assert stats['map_removed_pixels'] == stats['cleanup_unknown_pixels'] == 0
    for f in fields(original):
        value = getattr(original, f.name)
        if isinstance(value, np.ndarray):
            assert np.array_equal(getattr(cleaned, f.name), value)
