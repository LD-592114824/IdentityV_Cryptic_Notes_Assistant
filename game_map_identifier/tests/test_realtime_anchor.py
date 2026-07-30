from __future__ import annotations

import numpy as np

from src.location_capture import CaptureGeometry
from src.realtime_anchor import RealtimeLocalizationAnchor
from src.structure_registration import StructureRegistrationResult, StructureTransform


def test_anchor_is_saved_in_full_template_coordinates() -> None:
    geometry = CaptureGeometry(
        capture_rect=(700, 200, 600, 500),
        map_roi=(100, 40, 400, 300),
        reference_size=(2560, 1600),
        target_size=(2560, 1600),
    )
    anchor = RealtimeLocalizationAnchor.from_localizer_result(
        map_id="map_01_1st",
        floor="1st",
        result={
            "best_position": [30, 50],
            "best_scale": 0.7,
            "confidence": 0.18,
            "observation_bbox": [100, 60, 200, 120],
            "template_crop_offset": [11, 13],
            "roi_rect": [0, 0, 400, 300],
        },
        geometry=geometry,
        captured_at=123.0,
    )

    assert anchor.template_position == (41.0, 63.0)
    assert anchor.visible_template_bbox == (41.0, 63.0, 140.0, 84.0)
    assert anchor.screenshot_region == (800, 240, 400, 300)
    mapped = np.asarray(anchor.template_from_screen) @ np.array([900.0, 300.0, 1.0])
    np.testing.assert_allclose(mapped, [41.0, 63.0])


def test_anchor_hint_keeps_template_transform_when_capture_roi_changes() -> None:
    anchor = RealtimeLocalizationAnchor(
        map_id="map_01_1st",
        floor="1st",
        template_position=(41.0, 63.0),
        scale=0.7,
        visible_template_bbox=(41.0, 63.0, 140.0, 84.0),
        observation_bbox=(100, 60, 200, 120),
        screenshot_region=(800, 240, 400, 300),
        template_crop_offset=(11, 13),
        template_from_screen=((0.7, 0.0, -589.0), (0.0, 0.7, -147.0)),
        confidence=0.18,
        captured_at=123.0,
    )
    realtime_geometry = CaptureGeometry(
        capture_rect=(850, 250, 400, 300),
        map_roi=(0, 0, 400, 300),
        reference_size=(2560, 1600),
        target_size=(2560, 1600),
    )

    hint = anchor.tracking_hint(
        realtime_geometry,
        position_radius=50,
        scale_radius=0.03,
        scale_step=0.01,
    )

    assert hint["screen_origin"] == [850, 250]
    assert hint["position"] == [30.0, 50.0]
    assert hint["position_radius"] == 50
    assert hint["scale_radius"] == 0.03


def test_legacy_structure_registration_also_produces_full_template_anchor() -> None:
    transform = StructureTransform(
        map_id="map_01",
        scale=0.7,
        top_left=(30.0, 50.0),
        template_crop_offset=(11, 13),
        unknown_crop_offset=(100, 60),
        score=0.8,
        second_score=0.6,
    )
    zeros = np.zeros((10, 20, 3), dtype=np.uint8)
    masks = np.zeros((10, 20), dtype=np.uint8)
    result = StructureRegistrationResult(
        transform=transform,
        full_map=zeros,
        template_crop=zeros,
        unknown_crop=zeros,
        overlay=zeros,
        unknown_edges=masks,
        template_edges=masks,
        unknown_skeleton=masks,
        template_skeleton=masks,
        candidates=[],
    )
    geometry = CaptureGeometry(
        capture_rect=(700, 200, 600, 500),
        map_roi=(100, 40, 400, 300),
        reference_size=(2560, 1600),
        target_size=(2560, 1600),
    )

    anchor = RealtimeLocalizationAnchor.from_structure_result(
        map_id="map_01_1st",
        floor="1st",
        result=result,
        geometry=geometry,
        captured_at=123.0,
    )

    assert anchor.template_position == (41.0, 63.0)
    assert anchor.observation_bbox == (100, 60, 20, 10)
    assert abs(anchor.confidence - 0.2) < 1e-9
