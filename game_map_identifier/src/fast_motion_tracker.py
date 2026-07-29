from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees

import cv2
import numpy as np


@dataclass(frozen=True)
class MotionEstimate:
    """A frame-to-frame, no-rotation similarity estimate in source pixels."""

    trusted: bool
    delta: np.ndarray
    cumulative: np.ndarray
    epoch: int
    tracked_points: int
    inliers: int
    residual: float


class FastMotionTracker:
    """Track map motion using sparse optical flow without allowing rotation."""

    def __init__(
        self,
        *,
        downscale: float = 0.40,
        max_features: int = 420,
        min_points: int = 24,
        refresh_frames: int = 12,
        ransac_threshold: float = 2.5,
        max_rotation_degrees: float = 1.5,
        min_frame_scale: float = 0.88,
        max_frame_scale: float = 1.14,
        max_translation: float = 180.0,
    ) -> None:
        self.downscale = min(1.0, max(0.15, float(downscale)))
        self.max_features = max(80, int(max_features))
        self.min_points = max(8, int(min_points))
        self.refresh_frames = max(1, int(refresh_frames))
        self.ransac_threshold = max(0.5, float(ransac_threshold))
        self.max_rotation_degrees = max(0.0, float(max_rotation_degrees))
        self.min_frame_scale = max(0.01, float(min_frame_scale))
        self.max_frame_scale = max(self.min_frame_scale, float(max_frame_scale))
        self.max_translation = max(1.0, float(max_translation))
        self._previous_gray: np.ndarray | None = None
        self._points: np.ndarray | None = None
        self._cumulative = np.eye(3, dtype=np.float64)
        self._epoch = 0
        self._frame_count = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def cumulative(self) -> np.ndarray:
        return self._cumulative.copy()

    def reset(self) -> None:
        self._previous_gray = None
        self._points = None
        self._cumulative = np.eye(3, dtype=np.float64)
        self._epoch += 1
        self._frame_count = 0

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty numpy image")
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif frame.ndim == 2:
            gray = frame
        else:
            raise ValueError("frame must be grayscale or BGR")
        if self.downscale < 0.999:
            gray = cv2.resize(
                gray,
                None,
                fx=self.downscale,
                fy=self.downscale,
                interpolation=cv2.INTER_AREA,
            )
        return cv2.GaussianBlur(gray, (3, 3), 0)

    def _detect(self, gray: np.ndarray) -> np.ndarray | None:
        edges = cv2.Canny(gray, 45, 130)
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_features,
            qualityLevel=0.008,
            minDistance=7,
            blockSize=5,
            mask=edges,
        )

    def _restart_from(self, gray: np.ndarray) -> MotionEstimate:
        self._previous_gray = gray
        self._points = self._detect(gray)
        self._cumulative = np.eye(3, dtype=np.float64)
        self._epoch += 1
        self._frame_count = 0
        return MotionEstimate(
            trusted=False,
            delta=np.eye(3, dtype=np.float64),
            cumulative=self._cumulative.copy(),
            epoch=self._epoch,
            tracked_points=0,
            inliers=0,
            residual=float("inf"),
        )

    @staticmethod
    def _fit_no_rotation(
        source: np.ndarray,
        target: np.ndarray,
        inlier_mask: np.ndarray,
    ) -> tuple[float, float, float, float]:
        selected = inlier_mask.reshape(-1).astype(bool)
        p = source[selected].reshape(-1, 2).astype(np.float64)
        q = target[selected].reshape(-1, 2).astype(np.float64)
        p_mean = p.mean(axis=0)
        q_mean = q.mean(axis=0)
        centered = p - p_mean
        denominator = float(np.sum(centered * centered))
        if denominator <= 1e-9:
            raise ValueError("degenerate optical-flow points")
        scale = float(np.sum(centered * (q - q_mean)) / denominator)
        translation = q_mean - scale * p_mean
        predicted = scale * p + translation
        residual = float(np.sqrt(np.mean(np.sum((predicted - q) ** 2, axis=1))))
        return scale, float(translation[0]), float(translation[1]), residual

    def update(self, frame: np.ndarray) -> MotionEstimate:
        gray = self._prepare(frame)
        if self._previous_gray is None:
            self._previous_gray = gray
            self._points = self._detect(gray)
            return MotionEstimate(
                trusted=False,
                delta=np.eye(3, dtype=np.float64),
                cumulative=self._cumulative.copy(),
                epoch=self._epoch,
                tracked_points=0,
                inliers=0,
                residual=float("inf"),
            )

        if self._points is None or len(self._points) < self.min_points:
            return self._restart_from(gray)

        next_points, status, _errors = cv2.calcOpticalFlowPyrLK(
            self._previous_gray,
            gray,
            self._points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
        if next_points is None or status is None:
            return self._restart_from(gray)
        valid = status.reshape(-1).astype(bool)
        source = self._points[valid]
        target = next_points[valid]
        finite = np.isfinite(source.reshape(-1, 2)).all(axis=1) & np.isfinite(
            target.reshape(-1, 2)
        ).all(axis=1)
        source = source[finite]
        target = target[finite]
        tracked = int(len(source))
        if tracked < self.min_points:
            return self._restart_from(gray)

        affine, inliers = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
            maxIters=700,
            confidence=0.995,
            refineIters=10,
        )
        if affine is None or inliers is None or int(inliers.sum()) < self.min_points:
            return self._restart_from(gray)

        rotation = abs(degrees(atan2(float(affine[1, 0]), float(affine[0, 0]))))
        try:
            scale, tx_small, ty_small, residual_small = self._fit_no_rotation(
                source,
                target,
                inliers,
            )
        except ValueError:
            return self._restart_from(gray)
        tx = tx_small / self.downscale
        ty = ty_small / self.downscale
        residual = residual_small / self.downscale
        if (
            not np.isfinite([scale, tx, ty, residual]).all()
            or rotation > self.max_rotation_degrees
            or scale < self.min_frame_scale
            or scale > self.max_frame_scale
            or float(np.hypot(tx, ty)) > self.max_translation
        ):
            return self._restart_from(gray)

        delta = np.array(
            [[scale, 0.0, tx], [0.0, scale, ty], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._cumulative = delta @ self._cumulative
        self._previous_gray = gray
        self._frame_count += 1
        inlier_points = target[inliers.reshape(-1).astype(bool)]
        if self._frame_count % self.refresh_frames == 0 or len(inlier_points) < self.min_points * 2:
            self._points = self._detect(gray)
        else:
            self._points = inlier_points.reshape(-1, 1, 2)
        return MotionEstimate(
            trusted=True,
            delta=delta,
            cumulative=self._cumulative.copy(),
            epoch=self._epoch,
            tracked_points=tracked,
            inliers=int(inliers.sum()),
            residual=residual,
        )
