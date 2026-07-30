from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np

from .location_capture import CaptureGeometry
from .structure_registration import StructureRegistrationResult


@dataclass(frozen=True)
class RealtimeLocalizationAnchor:
    """A validated localization pose expressed in full-template coordinates."""

    map_id: str
    floor: str
    template_position: tuple[float, float]
    scale: float
    visible_template_bbox: tuple[float, float, float, float]
    observation_bbox: tuple[int, int, int, int]
    screenshot_region: tuple[int, int, int, int]
    template_crop_offset: tuple[int, int]
    template_from_screen: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    confidence: float
    captured_at: float

    @classmethod
    def from_localizer_result(
        cls,
        *,
        map_id: str,
        floor: str,
        result: Mapping,
        geometry: CaptureGeometry,
        captured_at: float,
    ) -> "RealtimeLocalizationAnchor":
        position = _tuple(result.get("best_position"), 2, float)
        observation_bbox = _tuple(result.get("observation_bbox"), 4, int)
        template_crop_offset = _tuple(result.get("template_crop_offset"), 2, int)
        roi_rect = _tuple(result.get("roi_rect", (0, 0, *geometry.map_roi[2:])), 4, int)
        if position is None or observation_bbox is None or template_crop_offset is None or roi_rect is None:
            raise ValueError("localizer result does not contain a reusable structure pose")
        scale = float(result.get("best_scale", 0.0))
        confidence = float(result.get("confidence", 0.0))
        if scale <= 0 or not np.isfinite([*position, scale, confidence]).all():
            raise ValueError("localizer result contains an invalid structure pose")

        full_position = (
            float(template_crop_offset[0] + position[0]),
            float(template_crop_offset[1] + position[1]),
        )
        screen_x = (
            geometry.map_screen_origin[0]
            + roi_rect[0]
            + observation_bbox[0]
        )
        screen_y = (
            geometry.map_screen_origin[1]
            + roi_rect[1]
            + observation_bbox[1]
        )
        translate_x = full_position[0] - scale * screen_x
        translate_y = full_position[1] - scale * screen_y
        visible_template_bbox = (
            full_position[0],
            full_position[1],
            float(observation_bbox[2] * scale),
            float(observation_bbox[3] * scale),
        )
        return cls(
            map_id=str(map_id),
            floor=str(floor),
            template_position=full_position,
            scale=scale,
            visible_template_bbox=visible_template_bbox,
            observation_bbox=observation_bbox,
            screenshot_region=geometry.map_screen_rect,
            template_crop_offset=template_crop_offset,
            template_from_screen=(
                (scale, 0.0, float(translate_x)),
                (0.0, scale, float(translate_y)),
            ),
            confidence=confidence,
            captured_at=float(captured_at),
        )

    @classmethod
    def from_structure_result(
        cls,
        *,
        map_id: str,
        floor: str,
        result: StructureRegistrationResult,
        geometry: CaptureGeometry,
        captured_at: float,
    ) -> "RealtimeLocalizationAnchor":
        transform = result.transform
        scale = float(transform.scale)
        full_position = (
            float(transform.template_crop_offset[0] + transform.top_left[0]),
            float(transform.template_crop_offset[1] + transform.top_left[1]),
        )
        crop_h, crop_w = result.unknown_crop.shape[:2]
        observation_bbox = (
            int(transform.unknown_crop_offset[0]),
            int(transform.unknown_crop_offset[1]),
            int(crop_w),
            int(crop_h),
        )
        screen_x = geometry.map_screen_origin[0] + observation_bbox[0]
        screen_y = geometry.map_screen_origin[1] + observation_bbox[1]
        translate_x = full_position[0] - scale * screen_x
        translate_y = full_position[1] - scale * screen_y
        confidence = max(0.0, float(transform.score - transform.second_score))
        return cls(
            map_id=str(map_id),
            floor=str(floor),
            template_position=full_position,
            scale=scale,
            visible_template_bbox=(
                full_position[0],
                full_position[1],
                float(crop_w * scale),
                float(crop_h * scale),
            ),
            observation_bbox=observation_bbox,
            screenshot_region=geometry.map_screen_rect,
            template_crop_offset=(
                int(transform.template_crop_offset[0]),
                int(transform.template_crop_offset[1]),
            ),
            template_from_screen=(
                (scale, 0.0, float(translate_x)),
                (0.0, scale, float(translate_y)),
            ),
            confidence=confidence,
            captured_at=float(captured_at),
        )

    def compatible_with(self, map_id: str) -> bool:
        return self.map_id == str(map_id)

    def tracking_hint(
        self,
        geometry: CaptureGeometry,
        *,
        position_radius: int,
        scale_radius: float,
        scale_step: float,
    ) -> dict:
        """Build a hint while retaining the full-template coordinate basis."""

        return {
            # Position is a compatibility fallback for older workers. New workers
            # derive it from template_from_screen after observing the new bbox.
            "position": [
                self.template_position[0] - self.template_crop_offset[0],
                self.template_position[1] - self.template_crop_offset[1],
            ],
            "position_full": list(self.template_position),
            "scale": self.scale,
            "position_radius": max(1, int(position_radius)),
            "scale_radius": max(0.0, float(scale_radius)),
            "scale_step": max(0.001, float(scale_step)),
            "template_from_screen": [list(row) for row in self.template_from_screen],
            "screen_origin": list(geometry.map_screen_origin),
            "anchor_confidence": self.confidence,
            "anchor_captured_at": self.captured_at,
        }

    def to_dict(self) -> dict:
        return asdict(self)


def _tuple(value, length: int, caster):
    if not isinstance(value, (list, tuple)) or len(value) < length:
        return None
    try:
        return tuple(caster(item) for item in value[:length])
    except (TypeError, ValueError):
        return None
