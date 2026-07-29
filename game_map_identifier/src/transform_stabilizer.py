from __future__ import annotations

from dataclasses import dataclass
from math import exp, hypot, isfinite

import numpy as np


@dataclass(frozen=True)
class StabilizedTransform:
    position: tuple[float, float]
    scale: float
    reacquire: bool = False

    @property
    def live_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.scale, 0.0, self.position[0]],
                [0.0, self.scale, self.position[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


class TransformStabilizer:
    """Time-based smoothing and outlier rejection for live translation/scale."""

    def __init__(
        self,
        *,
        translation_tau: float = 0.18,
        scale_tau: float = 0.28,
        acquired_alpha: float = 0.8,
        max_translation_jump: float = 160.0,
        max_scale_jump_ratio: float = 0.22,
        min_confidence: float = 0.0,
    ) -> None:
        self.translation_tau = max(1e-6, float(translation_tau))
        self.scale_tau = max(1e-6, float(scale_tau))
        self.acquired_alpha = min(1.0, max(0.0, float(acquired_alpha)))
        self.max_translation_jump = max(0.0, float(max_translation_jump))
        self.max_scale_jump_ratio = max(0.0, float(max_scale_jump_ratio))
        self.min_confidence = float(min_confidence)
        self._last: StabilizedTransform | None = None
        self._timestamp: float | None = None

    @property
    def last(self) -> StabilizedTransform | None:
        return self._last

    def reset(self) -> None:
        self._last = None
        self._timestamp = None

    @staticmethod
    def _alpha(delta_seconds: float, tau: float) -> float:
        return 1.0 - exp(-max(0.0, delta_seconds) / tau)

    def update(
        self,
        position: tuple[float, float],
        scale: float,
        *,
        timestamp: float,
        confidence: float = 1.0,
        acquired: bool = False,
    ) -> StabilizedTransform:
        x, y = float(position[0]), float(position[1])
        scale = float(scale)
        timestamp = float(timestamp)
        confidence = float(confidence)
        if not all(isfinite(value) for value in (x, y, scale, timestamp, confidence)) or scale <= 0:
            raise ValueError("transform values must be finite and scale must be positive")

        if self._last is None:
            result = StabilizedTransform((x, y), scale)
            self._last = result
            self._timestamp = timestamp
            return result

        if confidence < self.min_confidence:
            return self._last

        previous = self._last
        distance = hypot(x - previous.position[0], y - previous.position[1])
        scale_jump = abs(scale / previous.scale - 1.0)
        if not acquired and (
            distance > self.max_translation_jump
            or scale_jump > self.max_scale_jump_ratio
        ):
            return StabilizedTransform(previous.position, previous.scale, reacquire=True)

        previous_timestamp = timestamp if self._timestamp is None else self._timestamp
        delta = max(0.0, timestamp - previous_timestamp)
        translation_alpha = self._alpha(delta, self.translation_tau)
        scale_alpha = self._alpha(delta, self.scale_tau)
        if acquired:
            translation_alpha = max(translation_alpha, self.acquired_alpha)
            scale_alpha = max(scale_alpha, self.acquired_alpha)
        result = StabilizedTransform(
            (
                previous.position[0] + translation_alpha * (x - previous.position[0]),
                previous.position[1] + translation_alpha * (y - previous.position[1]),
            ),
            previous.scale + scale_alpha * (scale - previous.scale),
        )
        self._last = result
        self._timestamp = timestamp
        return result
