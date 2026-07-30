from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .template_preprocessor import ProcessedTemplate, load_processed_template
from .utils import project_root, resolve_path


TrackingStatus = Literal["acquired", "tracked", "lost", "not_visible"]


@dataclass(frozen=True)
class TrackingHint:
    position: tuple[float, float]
    scale: float
    position_radius: int
    scale_radius: float
    scale_step: float
    template_anchor: dict | None = None


@dataclass(frozen=True)
class TrackingResult:
    status: TrackingStatus
    position: tuple[float, float] | None
    scale: float | None
    score: float
    score_gap: float
    visible_pixels: int
    observation_bbox: tuple[int, int, int, int] | None
    template_crop_offset: tuple[int, int] | None


def _float_range(start: float, stop: float, step: float) -> list[float]:
    if not np.isfinite([start, stop, step]).all() or start <= 0 or stop < start or step <= 0:
        raise ValueError("invalid realtime scale range")
    count = int(np.floor((stop - start) / step + 1e-9))
    values = [start + index * step for index in range(count + 1)]
    if not values or values[-1] < stop - step * 0.25:
        values.append(stop)
    return [round(value, 6) for value in values]


class RealtimeTrackerSession:
    """Stateful global-acquisition/local-tracking policy around ``localize_array``."""

    def __init__(
        self,
        cfg: Mapping,
        map_id: str,
        *,
        template: ProcessedTemplate | None = None,
        localize_fn: Callable | None = None,
    ) -> None:
        if not isinstance(cfg, Mapping):
            raise TypeError("cfg must be a mapping")
        self._config = deepcopy(dict(cfg))
        # Existing one-shot calibration remains untouched in the caller. Realtime
        # matching must search scale, so its private copy ignores fixed_scale.
        self._config.pop("fixed_scale", None)
        self._tracking_config = deepcopy(dict(self._config.get("realtime_tracking", {})))
        self._localize_fn = localize_fn
        self._map_id = ""
        self._template: ProcessedTemplate | None = None
        self._last_result: TrackingResult | None = None
        self._needs_global = True
        self.reset(map_id, template=template)

    @property
    def config(self) -> dict:
        return deepcopy(self._config)

    @property
    def map_id(self) -> str:
        return self._map_id

    @property
    def last_result(self) -> TrackingResult | None:
        return self._last_result

    @property
    def needs_global(self) -> bool:
        return self._needs_global

    def _load_template(self, map_id: str) -> ProcessedTemplate:
        processed_dir = self._config.get("processed_template_dir")
        if not processed_dir:
            raise ValueError("processed_template_dir is required")
        return load_processed_template(resolve_path(project_root(), str(processed_dir)), map_id)

    def reset(self, map_id: str | None = None, *, template: ProcessedTemplate | None = None) -> None:
        target_map_id = str(map_id or self._map_id).strip()
        if not target_map_id:
            raise ValueError("map_id must not be empty")
        self._map_id = target_map_id
        self._template = template if template is not None else self._load_template(target_map_id)
        if self._template.map_id != target_map_id:
            raise ValueError("template map_id does not match realtime session")
        self._last_result = None
        self._needs_global = True

    def request_global(self) -> None:
        self._needs_global = True

    def _global_scales(self) -> list[float]:
        cfg = self._tracking_config
        return _float_range(
            float(cfg.get("global_scale_min", self._config.get("scale_min", 0.55))),
            float(cfg.get("global_scale_max", self._config.get("scale_max", 0.90))),
            float(cfg.get("global_scale_step", self._config.get("scale_step", 0.02))),
        )

    def _hint(self, override: Mapping | None = None) -> TrackingHint | None:
        if override is not None:
            if not isinstance(override, Mapping):
                return None
            position = self._tuple_or_none(override.get("position"), 2, float)
            try:
                scale = float(override.get("scale"))
            except (TypeError, ValueError):
                scale = 0.0
            if position is None or scale <= 0 or not np.isfinite([*position, scale]).all():
                return None
            template_anchor = None
            try:
                matrix = np.asarray(
                    override.get("template_from_screen"),
                    dtype=np.float64,
                )
            except (TypeError, ValueError):
                matrix = np.empty((0, 0), dtype=np.float64)
            screen_origin = override.get("screen_origin")
            if (
                matrix.shape == (2, 3)
                and np.isfinite(matrix).all()
                and isinstance(screen_origin, (list, tuple))
                and len(screen_origin) >= 2
            ):
                template_anchor = dict(override)
            return TrackingHint(
                position=position,
                scale=scale,
                position_radius=max(
                    1,
                    int(
                        override.get(
                            "position_radius",
                            self._tracking_config.get("micro_position_radius", 44),
                        )
                    ),
                ),
                scale_radius=max(
                    0.0,
                    float(
                        override.get(
                            "scale_radius",
                            self._tracking_config.get("scale_radius", 0.02),
                        )
                    ),
                ),
                scale_step=max(
                    0.001,
                    float(
                        override.get(
                            "scale_step",
                            self._tracking_config.get("scale_step", 0.02),
                        )
                    ),
                ),
                template_anchor=template_anchor,
            )
        if self._needs_global or self._last_result is None:
            return None
        return TrackingHint(
            position=self._last_result.position or (0.0, 0.0),
            scale=float(self._last_result.scale or 1.0),
            position_radius=max(1, int(self._tracking_config.get("position_radius", 90))),
            scale_radius=max(0.0, float(self._tracking_config.get("scale_radius", 0.035))),
            scale_step=max(0.001, float(self._tracking_config.get("scale_step", 0.01))),
        )

    @staticmethod
    def _tuple_or_none(value, length: int, caster):
        if not isinstance(value, (list, tuple)) or len(value) < length:
            return None
        try:
            return tuple(caster(item) for item in value[:length])
        except (TypeError, ValueError):
            return None

    def _lost(self, *, status: TrackingStatus, payload: Mapping | None = None) -> TrackingResult:
        self._needs_global = True
        data = payload or {}
        return TrackingResult(
            status=status,
            position=None,
            scale=None,
            score=float(data.get("match_score", 0.0)),
            score_gap=float(data.get("confidence", 0.0)),
            visible_pixels=int(data.get("visible_pixels", 0)),
            observation_bbox=self._tuple_or_none(data.get("observation_bbox"), 4, int),
            template_crop_offset=self._tuple_or_none(data.get("template_crop_offset"), 2, int),
        )

    def track(
        self,
        screenshot: np.ndarray,
        *,
        hint_override: Mapping | None = None,
        search_mode: str = "auto",
    ) -> TrackingResult:
        if self._localize_fn is None:
            # Delayed import avoids a module cycle when localize_frame imports this
            # class for the persistent worker.
            from localize_frame import localize_array

            localize_fn = localize_array
        else:
            localize_fn = self._localize_fn

        mode = str(search_mode).strip().lower()
        if mode not in {"auto", "micro", "wide", "global"}:
            raise ValueError(f"unsupported realtime search mode: {search_mode}")
        locked_scale = None
        if isinstance(hint_override, Mapping):
            try:
                candidate = float(hint_override.get("locked_scale", 0.0))
            except (TypeError, ValueError):
                candidate = 0.0
            if candidate > 0 and np.isfinite(candidate):
                locked_scale = candidate
        hint = None if mode == "global" else self._hint(hint_override)
        if hint is None and locked_scale is not None and mode != "global":
            hint = self._hint()
        if locked_scale is not None:
            scale_candidates = [locked_scale]
            search_window = None
            if hint is not None:
                x, y = hint.position
                radius = hint.position_radius
                search_window = (
                    int(round(x)) - radius,
                    int(round(y)) - radius,
                    radius * 2 + 1,
                    radius * 2 + 1,
                )
                if hint.template_anchor is not None:
                    search_window = None
        elif hint is None:
            scale_candidates: Sequence[float] = self._global_scales()
            search_window = None
        else:
            scale_candidates = _float_range(
                max(0.01, hint.scale - hint.scale_radius),
                hint.scale + hint.scale_radius,
                hint.scale_step,
            )
            x, y = hint.position
            radius = hint.position_radius
            search_window = None
            if hint.template_anchor is None:
                search_window = (
                    int(round(x)) - radius,
                    int(round(y)) - radius,
                    radius * 2 + 1,
                    radius * 2 + 1,
                )

        try:
            localize_kwargs = {
                "template": self._template,
                "save_debug": False,
                "scale_candidates": scale_candidates,
                "search_window": search_window,
            }
            if hint is not None and hint.template_anchor is not None:
                localize_kwargs["search_anchor"] = hint.template_anchor
            payload = localize_fn(
                self._config,
                screenshot,
                self._map_id,
                **localize_kwargs,
            )
        except Exception:
            return self._lost(status="lost" if self._last_result is not None else "not_visible")

        visible = int(payload.get("visible_pixels", 0))
        if visible < int(self._tracking_config.get("min_visible_pixels", 300)):
            return self._lost(status="not_visible", payload=payload)

        position = self._tuple_or_none(payload.get("best_position"), 2, float)
        scale_value = payload.get("best_scale")
        try:
            scale = float(scale_value)
        except (TypeError, ValueError):
            scale = 0.0
        score = float(payload.get("match_score", 0.0))
        gap = float(payload.get("confidence", 0.0))
        if (
            position is None
            or not np.isfinite([*position, scale, score, gap]).all()
            or scale <= 0
            or score < float(self._tracking_config.get("min_score", 0.30))
            or gap < float(self._tracking_config.get("min_score_gap", 0.01))
        ):
            return self._lost(status="lost", payload=payload)

        if hint is not None:
            expected_position = self._tuple_or_none(
                payload.get("search_anchor_position"),
                2,
                float,
            )
            if expected_position is None:
                expected_position = hint.position
            distance = float(
                np.hypot(
                    position[0] - expected_position[0],
                    position[1] - expected_position[1],
                )
            )
            scale_jump = abs(scale / hint.scale - 1.0)
            if (
                distance > float(self._tracking_config.get("max_position_jump", hint.position_radius * 1.5))
                or scale_jump > float(self._tracking_config.get("max_scale_jump_ratio", 0.18))
            ):
                return self._lost(status="lost", payload=payload)

        result = TrackingResult(
            status="acquired" if self._last_result is None or mode == "global" else "tracked",
            position=position,
            scale=scale,
            score=score,
            score_gap=gap,
            visible_pixels=visible,
            observation_bbox=self._tuple_or_none(payload.get("observation_bbox"), 4, int),
            template_crop_offset=self._tuple_or_none(payload.get("template_crop_offset"), 2, int),
        )
        self._last_result = result
        self._needs_global = False
        return result
