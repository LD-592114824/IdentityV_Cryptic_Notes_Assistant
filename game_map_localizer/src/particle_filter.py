from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ParticleState:
    x: float
    y: float
    scale: float
    weight: float
    floor: str = "1st"


class ParticleFilterLocalizer:
    def __init__(self, count: int = 800, motion_noise: float = 18.0, scale_noise: float = 0.006, observation_noise: float = 45.0) -> None:
        self.count = int(count)
        self.motion_noise = float(motion_noise)
        self.scale_noise = float(scale_noise)
        self.observation_noise = float(observation_noise)
        self.particles = np.zeros((self.count, 5), dtype=np.float64)
        self._floor_to_code = {"b1": -1.0, "1st": 0.0, "2nd": 1.0}
        self._code_to_floor = {-1: "b1", 0: "1st", 1: "2nd"}
        self._walkable_masks: dict[float, np.ndarray] = {}
        self._walkable_points: dict[float, np.ndarray] = {}
        self._walkable_local_radius: float | None = None
        self._walkable_attempts = 12
        self._walkable_step_size = 6.0
        self._walkable_turn_attempts = 10
        self._walkable_liveliness = 1.0
        self._walkable_lookahead_steps = 3
        self._walkable_direction_jitter = 0.0
        self._walkable_radius_tolerance = 10.0
        self._walkable_radius_weight = 2.0
        self.initialized = False

    def set_walkable_constraint_options(
        self,
        local_radius: float | None = None,
        attempts: int = 12,
        step_size: float = 6.0,
        turn_attempts: int = 10,
        liveliness: float = 1.0,
        lookahead_steps: int = 3,
        direction_jitter_degrees: float = 0.0,
        radius_tolerance: float = 10.0,
        radius_weight: float = 2.0,
    ) -> None:
        self._walkable_local_radius = None if local_radius is None else max(1.0, float(local_radius))
        self._walkable_attempts = max(1, int(attempts))
        self._walkable_step_size = max(1.0, float(step_size))
        self._walkable_turn_attempts = max(1, int(turn_attempts))
        self._walkable_liveliness = max(0.0, float(liveliness))
        self._walkable_lookahead_steps = max(0, int(lookahead_steps))
        self._walkable_direction_jitter = max(0.0, float(np.deg2rad(direction_jitter_degrees)))
        self._walkable_radius_tolerance = max(1.0, float(radius_tolerance))
        self._walkable_radius_weight = max(0.0, float(radius_weight))

    def set_walkable_mask(self, mask: np.ndarray | None, floor: str = "1st") -> None:
        code = self._floor_code(floor)
        if mask is None:
            self._walkable_masks.pop(code, None)
            self._walkable_points.pop(code, None)
            return
        walkable = np.asarray(mask)
        if walkable.ndim == 3:
            walkable = walkable.max(axis=2)
        walkable = walkable > 0
        points = np.column_stack(np.nonzero(walkable))
        if points.size == 0:
            self._walkable_masks.pop(code, None)
            self._walkable_points.pop(code, None)
            return
        self._walkable_masks[code] = walkable
        self._walkable_points[code] = points.astype(np.int32, copy=False)

    def reset(self, x: float, y: float, scale: float = 1.0, spread: float = 35.0, floor: str = "1st") -> None:
        self.particles[:, 0] = np.random.normal(x, spread, self.count)
        self.particles[:, 1] = np.random.normal(y, spread, self.count)
        self.particles[:, 2] = np.random.normal(scale, self.scale_noise, self.count)
        self.particles[:, 3] = 1.0 / self.count
        self.particles[:, 4] = self._floor_code(floor)
        self.initialized = True
        self._constrain_current_walkable(floor=floor)

    def predict_without_observation(self, dt: float = 1.0, floor: str | None = None) -> None:
        if not self.initialized:
            return
        centers = self._floor_centers(floor)
        spread = self.motion_noise * max(0.2, float(dt))
        dx = np.random.normal(0.0, spread, self.count)
        dy = np.random.normal(0.0, spread, self.count)
        self.particles[:, 0] += dx
        self.particles[:, 1] += dy
        self.particles[:, 2] += np.random.normal(0.0, self.scale_noise * max(0.2, float(dt)), self.count)
        if floor is not None:
            self._prefer_floor(floor)
        self._constrain_current_walkable(floor=floor, centers=centers, original_points=self.particles[:, :2].copy())
        self._normalize()

    def predict(self, dx: float = 0.0, dy: float = 0.0, dt: float = 1.0, floor: str | None = None) -> None:
        if not self.initialized:
            return
        centers = self._floor_centers(floor)
        self.particles[:, 0] += dx
        self.particles[:, 1] += dy
        self._constrain_current_walkable(floor=floor, centers=centers, original_points=self.particles[:, :2].copy())
        self.predict_without_observation(dt, floor=floor)

    def update_by_observation(self, x: float, y: float, scale: float | None = None, confidence: float = 1.0, floor: str | None = None) -> None:
        if not self.initialized:
            self.reset(x, y, scale or 1.0, floor=floor or "1st")
            return
        dx = self.particles[:, 0] - x
        dy = self.particles[:, 1] - y
        dist2 = dx * dx + dy * dy
        sigma = max(5.0, self.observation_noise / max(0.15, confidence))
        likelihood = np.exp(-dist2 / (2 * sigma * sigma))
        if scale is not None:
            ds = self.particles[:, 2] - scale
            likelihood *= np.exp(-(ds * ds) / (2 * max(1e-4, self.scale_noise * 8) ** 2))
        if floor is not None:
            likelihood *= self._floor_likelihood(floor)
        self.particles[:, 3] *= likelihood + 1e-12
        self._constrain_current_walkable(floor=floor)
        self._normalize()
        if self.effective_sample_size() < self.count * 0.45:
            self.resample()
            self._constrain_current_walkable(floor=floor)

    def update_by_observations(
        self,
        observations: list[tuple[float, float, float, float]],
        confidence: float = 1.0,
        floor: str | None = None,
    ) -> None:
        if not observations:
            return
        if not self.initialized:
            self.relocalize(observations, floor=floor or "1st")
            return
        scores = np.array([max(1e-6, item[3]) for item in observations], dtype=np.float64)
        scores /= max(1e-12, float(scores.sum()))
        sigma = max(8.0, self.observation_noise / max(0.15, float(confidence)))
        likelihood = np.zeros(self.count, dtype=np.float64)
        for obs_weight, (x, y, scale, _score) in zip(scores, observations):
            dx = self.particles[:, 0] - float(x)
            dy = self.particles[:, 1] - float(y)
            dist2 = dx * dx + dy * dy
            item_likelihood = np.exp(-dist2 / (2 * sigma * sigma))
            ds = self.particles[:, 2] - float(scale)
            item_likelihood *= np.exp(-(ds * ds) / (2 * max(1e-4, self.scale_noise * 8) ** 2))
            likelihood += float(obs_weight) * item_likelihood
        if floor is not None:
            likelihood *= self._floor_likelihood(floor)
        self.particles[:, 3] *= likelihood + 1e-12
        self._constrain_current_walkable(floor=floor)
        self._normalize()
        if self.effective_sample_size() < self.count * 0.45:
            self.resample()
            self._constrain_current_walkable(floor=floor)

    def relocalize(self, observations: list[tuple[float, float, float, float]], floor: str = "1st") -> None:
        if not observations:
            self.initialized = False
            return
        weights = np.array([max(1e-6, item[3]) for item in observations], dtype=np.float64)
        weights /= weights.sum()
        choices = np.random.choice(len(observations), size=self.count, p=weights)
        for idx, choice in enumerate(choices):
            x, y, scale, _score = observations[choice]
            self.particles[idx, 0] = np.random.normal(x, self.observation_noise)
            self.particles[idx, 1] = np.random.normal(y, self.observation_noise)
            self.particles[idx, 2] = np.random.normal(scale, self.scale_noise)
            self.particles[idx, 3] = 1.0 / self.count
            self.particles[idx, 4] = self._floor_code(floor)
        self.initialized = True
        self._constrain_current_walkable(floor=floor)

    def apply_motion_hint(
        self,
        dx: float,
        dy: float,
        *,
        floor: str | None = None,
        strength: float = 1.0,
        noise: float = 0.0,
    ) -> None:
        if not self.initialized:
            return
        centers = self._floor_centers(floor)
        move_x = np.full(self.count, float(dx) * float(strength), dtype=np.float64)
        move_y = np.full(self.count, float(dy) * float(strength), dtype=np.float64)
        if noise > 0:
            move_x += np.random.normal(0.0, float(noise), self.count)
            move_y += np.random.normal(0.0, float(noise), self.count)
        self.particles[:, 0] += move_x
        self.particles[:, 1] += move_y
        if floor is not None:
            self._prefer_floor(floor)
        self._constrain_current_walkable(floor=floor, centers=centers, original_points=self.particles[:, :2].copy())
        self._normalize()

    def apply_motion_diffusion(
        self,
        speed_modes: list[dict],
        dt: float,
        *,
        floor: str | None = None,
        direction_bias: tuple[float, float] | None = None,
        direction_bias_strength: float = 0.0,
        noise: float = 0.0,
    ) -> tuple[float, float]:
        if not self.initialized:
            return 0.0, 0.0
        modes = self._normalize_speed_modes(speed_modes)
        if not modes:
            return 0.0, 0.0
        dt = max(0.0, float(dt))
        if dt <= 0:
            return 0.0, 0.0
        weights = np.array([mode[0] for mode in modes], dtype=np.float64)
        weights /= max(1e-12, float(weights.sum()))
        choices = np.random.choice(len(modes), size=self.count, p=weights)
        speeds = np.zeros(self.count, dtype=np.float64)
        for idx, (_weight, min_speed, max_speed) in enumerate(modes):
            mask = choices == idx
            if not bool(mask.any()):
                continue
            low = min(float(min_speed), float(max_speed))
            high = max(float(min_speed), float(max_speed))
            speeds[mask] = np.random.uniform(low, high, int(mask.sum()))
        distances = speeds * dt
        angles = np.random.uniform(-np.pi, np.pi, self.count)
        if direction_bias is not None and direction_bias_strength > 0:
            bx, by = float(direction_bias[0]), float(direction_bias[1])
            norm = float(np.hypot(bx, by))
            if norm > 1e-6:
                bias_angle = float(np.arctan2(by, bx))
                strength = max(0.0, min(1.0, float(direction_bias_strength)))
                biased = np.random.vonmises(bias_angle, 3.0, self.count)
                use_bias = np.random.random(self.count) < strength
                angles[use_bias] = biased[use_bias]
        move_x = np.cos(angles) * distances
        move_y = np.sin(angles) * distances
        if noise > 0:
            move_x += np.random.normal(0.0, float(noise), self.count)
            move_y += np.random.normal(0.0, float(noise), self.count)
        centers = self._floor_centers(floor)
        self.particles[:, 0] += move_x
        self.particles[:, 1] += move_y
        if floor is not None:
            self._prefer_floor(floor)
        self._constrain_current_walkable(floor=floor, centers=centers, original_points=self.particles[:, :2].copy())
        self._normalize()
        return float(np.mean(distances)), float(np.max(distances))

    def diffuse_via_transitions(
        self,
        transitions: list[dict],
        *,
        probability: float = 0.08,
        radius: float = 42.0,
        noise: float = 16.0,
    ) -> None:
        if not self.initialized or not transitions:
            return
        probability = max(0.0, min(1.0, float(probability)))
        if probability <= 0:
            return
        radius = max(1.0, float(radius))
        radius2 = radius * radius
        # A particle may cross at most one bound passage per diffusion step.
        # Otherwise a zero-noise A->B transfer can immediately be sampled by
        # the B->A pass and turn a requested 50% chance into about 25%.
        transferred = np.zeros(self.count, dtype=bool)
        for item in transitions:
            floor_pairs = (("b1", "1st"), ("1st", "2nd"))
            for source_floor, target_floor in floor_pairs:
                source = item.get(source_floor)
                target = item.get(target_floor)
                if not self._valid_point(source) or not self._valid_point(target):
                    continue
                self._diffuse_one_transition(
                    source, target, source_floor, target_floor, probability, radius2, noise, transferred
                )
                self._diffuse_one_transition(
                    target, source, target_floor, source_floor, probability, radius2, noise, transferred
                )
                break
        self._constrain_current_walkable(floor=None)
        self._normalize()

    def inject_observations(
        self,
        observations: list[tuple[float, float, float, float]],
        *,
        floor: str,
        fraction: float = 0.04,
        spread: float | None = None,
    ) -> None:
        if not self.initialized or not observations:
            return
        fraction = max(0.0, min(1.0, float(fraction)))
        inject_count = int(round(self.count * fraction))
        if inject_count <= 0:
            return
        weights = np.array([max(1e-6, item[3]) for item in observations], dtype=np.float64)
        weights /= weights.sum()
        choices = np.random.choice(len(observations), size=inject_count, p=weights)
        particle_indices = np.random.choice(self.count, size=inject_count, replace=False, p=self.particles[:, 3])
        sigma = float(spread) if spread is not None else self.observation_noise
        for idx, choice in zip(particle_indices, choices):
            x, y, scale, _score = observations[choice]
            self.particles[idx, 0] = np.random.normal(float(x), sigma)
            self.particles[idx, 1] = np.random.normal(float(y), sigma)
            self.particles[idx, 2] = np.random.normal(float(scale), self.scale_noise)
            self.particles[idx, 3] = 1.0 / self.count
            self.particles[idx, 4] = self._floor_code(floor)
        self._constrain_current_walkable(floor=floor)
        self._normalize()

    def estimate(self) -> ParticleState | None:
        if not self.initialized:
            return None
        self._normalize()
        w = self.particles[:, 3]
        floor = self._estimate_floor()
        mask = self.particles[:, 4] == self._floor_code(floor)
        if bool(mask.any()):
            floor_weights = w[mask]
            floor_total = float(floor_weights.sum())
            if floor_total > 1e-12:
                return ParticleState(
                    x=float(np.sum(self.particles[mask, 0] * floor_weights) / floor_total),
                    y=float(np.sum(self.particles[mask, 1] * floor_weights) / floor_total),
                    scale=float(np.sum(self.particles[mask, 2] * floor_weights) / floor_total),
                    weight=float(w.max()),
                    floor=floor,
                )
        return ParticleState(
            x=float(np.sum(self.particles[:, 0] * w)),
            y=float(np.sum(self.particles[:, 1] * w)),
            scale=float(np.sum(self.particles[:, 2] * w)),
            weight=float(w.max()),
            floor=floor,
        )

    def effective_sample_size(self) -> float:
        w = self.particles[:, 3]
        return float(1.0 / np.sum(w * w))

    def resample(self) -> None:
        w = self.particles[:, 3]
        indices = np.random.choice(self.count, size=self.count, p=w)
        self.particles = self.particles[indices].copy()
        self.particles[:, 3] = 1.0 / self.count

    def _constrain_current_walkable(
        self,
        floor: str | None = None,
        centers: dict[float, tuple[float, float]] | None = None,
        original_points: np.ndarray | None = None,
    ) -> int:
        return self.constrain_to_walkable(
            floor=floor,
            local_radius=self._walkable_local_radius,
            attempts=self._walkable_attempts,
            centers=centers,
            original_points=original_points,
        )

    def _floor_centers(self, floor: str | None = None) -> dict[float, tuple[float, float]]:
        if not self.initialized:
            return {}
        self._normalize()
        target_codes = [self._floor_code(floor)] if floor is not None else list(self._code_to_floor.keys())
        centers: dict[float, tuple[float, float]] = {}
        for raw_code in target_codes:
            code = float(raw_code)
            mask = self.particles[:, 4] == code
            if not bool(mask.any()):
                continue
            weights = self.particles[mask, 3]
            total = float(weights.sum())
            if total <= 1e-12:
                centers[code] = (float(np.mean(self.particles[mask, 0])), float(np.mean(self.particles[mask, 1])))
            else:
                centers[code] = (
                    float(np.sum(self.particles[mask, 0] * weights) / total),
                    float(np.sum(self.particles[mask, 1] * weights) / total),
                )
        return centers

    def _has_walkable_motion(self, floor: str | None = None) -> bool:
        if not self._walkable_masks:
            return False
        if floor is None:
            return True
        return self._floor_code(floor) in self._walkable_masks

    def _move_particles_on_walkable(
        self,
        distances: np.ndarray,
        angles: np.ndarray,
        *,
        floor: str | None = None,
    ) -> None:
        distances = np.asarray(distances, dtype=np.float64)
        angles = np.asarray(angles, dtype=np.float64)
        if distances.shape[0] != self.count or angles.shape[0] != self.count:
            raise ValueError("distances and angles must match particle count")
        moved_by_mask = np.zeros(self.count, dtype=bool)
        target_codes = [self._floor_code(floor)] if floor is not None else list(self._walkable_masks.keys())
        for code in target_codes:
            mask = self._walkable_masks.get(code)
            if mask is None:
                continue
            indices = np.flatnonzero((self.particles[:, 4] == code) & (distances > 1e-6))
            for idx in indices:
                self._walk_particle_on_mask(idx, mask, float(distances[idx]), float(angles[idx]))
            moved_by_mask[indices] = True
        fallback = ~moved_by_mask
        if bool(fallback.any()):
            self.particles[fallback, 0] += np.cos(angles[fallback]) * distances[fallback]
            self.particles[fallback, 1] += np.sin(angles[fallback]) * distances[fallback]

    def _walk_particle_on_mask(self, idx: int, mask: np.ndarray, distance: float, angle: float) -> None:
        if distance <= 1e-6:
            return
        if not self._is_walkable(mask, self.particles[idx, 0], self.particles[idx, 1]):
            self._move_particle_to_local_walkable(
                idx,
                mask,
                self._walkable_local_radius or max(12.0, float(self.motion_noise) * 1.5),
                self._walkable_attempts,
            )
        remaining = max(0.0, float(distance))
        step_size = max(1.0, float(self._walkable_step_size))
        turn_attempts = max(1, int(self._walkable_turn_attempts))
        guard = 0
        while remaining > 1e-6 and guard < 4096:
            guard += 1
            step = min(step_size, remaining)
            if self._walkable_direction_jitter > 0:
                angle += float(np.random.normal(0.0, self._walkable_direction_jitter))
            moved, angle, used_step = self._try_walk_step(idx, mask, angle, step, turn_attempts)
            if not moved:
                break
            remaining -= used_step

    def _try_walk_step(
        self,
        idx: int,
        mask: np.ndarray,
        angle: float,
        step: float,
        turn_attempts: int,
    ) -> tuple[bool, float, float]:
        x = float(self.particles[idx, 0])
        y = float(self.particles[idx, 1])
        for scale in (1.0, 0.5, 0.25):
            used_step = max(1e-6, float(step) * scale)
            nx = x + np.cos(angle) * used_step
            ny = y + np.sin(angle) * used_step
            if self._is_walkable(mask, nx, ny):
                self.particles[idx, 0] = nx
                self.particles[idx, 1] = ny
                return True, angle, used_step
        candidates: list[tuple[float, float, float, float, float]] = []
        for next_angle, turn_abs in self._turn_candidate_angles(angle, turn_attempts):
            for scale in (1.0, 0.75, 0.5, 0.25):
                used_step = max(1e-6, float(step) * scale)
                nx = x + np.cos(next_angle) * used_step
                ny = y + np.sin(next_angle) * used_step
                if not self._is_walkable(mask, nx, ny):
                    continue
                clearance = self._walkable_clearance_steps(mask, nx, ny, next_angle, used_step)
                forward = max(0.0, float(np.cos(turn_abs)))
                lateral = max(0.0, float(np.sin(turn_abs)))
                reverse_penalty = 0.0 if turn_abs <= np.deg2rad(135.0) else 2.0
                lively = self._walkable_liveliness
                score = (
                    float(clearance) * (1.0 + 0.8 * lively)
                    + float(scale) * (1.0 + 0.25 * lively)
                    + forward * 0.35
                    + lateral * 0.35 * lively
                    - reverse_penalty
                    + np.random.random() * 0.08 * max(1.0, lively)
                )
                candidates.append((score, nx, ny, next_angle, used_step))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            top = candidates[: min(len(candidates), max(2, int(2 + self._walkable_liveliness * 3)))]
            scores = np.array([max(1e-6, item[0] - top[-1][0] + 1e-6) for item in top], dtype=np.float64)
            scores /= max(1e-12, float(scores.sum()))
            selected = top[int(np.random.choice(len(top), p=scores))]
            _score, nx, ny, next_angle, used_step = selected
            self.particles[idx, 0] = nx
            self.particles[idx, 1] = ny
            return True, next_angle, used_step
        return False, angle, 0.0

    def _turn_candidate_angles(self, angle: float, turn_attempts: int) -> list[tuple[float, float]]:
        base_degrees = [15, 30, 45, 60, 90, 120, 150, 180]
        candidates: list[tuple[float, float]] = []
        for degree in base_degrees:
            radians = float(np.deg2rad(degree))
            candidates.append((angle + radians, radians))
            candidates.append((angle - radians, radians))
        random_count = max(0, int(turn_attempts) - len(candidates))
        for _ in range(random_count):
            degree = np.random.uniform(12.0, 180.0)
            radians = float(np.deg2rad(degree))
            if np.random.random() < 0.5:
                candidates.append((angle + radians, radians))
            else:
                candidates.append((angle - radians, radians))
        return candidates

    def _walkable_clearance_steps(self, mask: np.ndarray, x: float, y: float, angle: float, step: float) -> int:
        clear = 0
        probe_step = max(1.0, float(step))
        for lookahead in range(1, int(self._walkable_lookahead_steps) + 1):
            nx = float(x) + np.cos(angle) * probe_step * lookahead
            ny = float(y) + np.sin(angle) * probe_step * lookahead
            if not self._is_walkable(mask, nx, ny):
                break
            clear += 1
        return clear

    @staticmethod
    def _is_walkable(mask: np.ndarray, x: float, y: float) -> bool:
        h, w = mask.shape[:2]
        xi = int(round(float(x)))
        yi = int(round(float(y)))
        return 0 <= xi < w and 0 <= yi < h and bool(mask[yi, xi])

    def constrain_to_walkable(
        self,
        *,
        floor: str | None = None,
        local_radius: float | None = None,
        attempts: int = 12,
        centers: dict[float, tuple[float, float]] | None = None,
        original_points: np.ndarray | None = None,
    ) -> int:
        if not self.initialized or not self._walkable_masks:
            return 0
        target_codes = [self._floor_code(floor)] if floor is not None else list(self._walkable_masks.keys())
        moved = 0
        radius = float(local_radius) if local_radius is not None else max(12.0, float(self.motion_noise) * 1.5)
        attempts = max(1, int(attempts))
        for code in target_codes:
            mask = self._walkable_masks.get(code)
            points = self._walkable_points.get(code)
            if mask is None or points is None or len(points) == 0:
                continue
            floor_mask = self.particles[:, 4] == code
            if not bool(floor_mask.any()):
                continue
            h, w = mask.shape[:2]
            xs = np.rint(self.particles[:, 0]).astype(np.int64)
            ys = np.rint(self.particles[:, 1]).astype(np.int64)
            inside = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
            valid = np.zeros(self.count, dtype=bool)
            valid[inside] = mask[ys[inside], xs[inside]]
            invalid_indices = np.flatnonzero(floor_mask & ~valid)
            for idx in invalid_indices:
                center = centers.get(code) if centers is not None else None
                original_point = None
                if original_points is not None and idx < len(original_points):
                    original_point = (float(original_points[idx, 0]), float(original_points[idx, 1]))
                if (
                    center is not None
                    and original_point is not None
                    and self._move_particle_to_radius_preserving_walkable(idx, mask, center, original_point, radius, attempts)
                ):
                    moved += 1
                    continue
                if self._move_particle_to_local_walkable(idx, mask, radius, attempts):
                    moved += 1
                    continue
                choice = points[np.random.randint(0, len(points))]
                self.particles[idx, 0] = float(choice[1])
                self.particles[idx, 1] = float(choice[0])
                moved += 1
        return moved

    def _move_particle_to_radius_preserving_walkable(
        self,
        idx: int,
        mask: np.ndarray,
        center: tuple[float, float],
        original_point: tuple[float, float],
        local_radius: float,
        attempts: int,
    ) -> bool:
        h, w = mask.shape[:2]
        cx, cy = float(center[0]), float(center[1])
        ox, oy = float(original_point[0]), float(original_point[1])
        target_radius = float(np.hypot(ox - cx, oy - cy))
        if target_radius <= 1e-6:
            return self._move_particle_to_local_walkable(idx, mask, local_radius, attempts)
        local_radius = max(1.0, float(local_radius))
        tolerance = max(1.0, float(self._walkable_radius_tolerance))
        attempts = max(1, int(attempts))
        candidates: list[tuple[float, float, float]] = []

        def add_candidate(x: float, y: float) -> None:
            xi = int(round(x))
            yi = int(round(y))
            if xi < 0 or yi < 0 or xi >= w or yi >= h or not bool(mask[yi, xi]):
                return
            local_dist = float(np.hypot(float(xi) - ox, float(yi) - oy))
            if local_dist > local_radius:
                return
            radius_error = abs(float(np.hypot(float(xi) - cx, float(yi) - cy)) - target_radius)
            score = local_dist + self._walkable_radius_weight * radius_error
            candidates.append((score, float(xi), float(yi)))

        base_angle = float(np.arctan2(oy - cy, ox - cx))
        for delta in np.linspace(-np.pi / 2.0, np.pi / 2.0, max(9, attempts)):
            for radius_delta in (0.0, -tolerance * 0.5, tolerance * 0.5, -tolerance, tolerance):
                radius = max(0.0, target_radius + float(radius_delta))
                add_candidate(cx + np.cos(base_angle + float(delta)) * radius, cy + np.sin(base_angle + float(delta)) * radius)
        for _ in range(attempts * 4):
            angle = base_angle + np.random.uniform(-np.pi / 2.0, np.pi / 2.0)
            radius = max(0.0, np.random.normal(target_radius, tolerance))
            add_candidate(cx + np.cos(angle) * radius, cy + np.sin(angle) * radius)
        for _ in range(attempts * 4):
            angle = np.random.uniform(-np.pi, np.pi)
            dist = np.random.uniform(0.0, local_radius)
            add_candidate(ox + np.cos(angle) * dist, oy + np.sin(angle) * dist)

        if not candidates:
            return False
        _score, x, y = min(candidates, key=lambda item: item[0])
        self.particles[idx, 0] = x
        self.particles[idx, 1] = y
        return True

    def _move_particle_to_local_walkable(self, idx: int, mask: np.ndarray, radius: float, attempts: int) -> bool:
        h, w = mask.shape[:2]
        base_x = float(self.particles[idx, 0])
        base_y = float(self.particles[idx, 1])
        for _ in range(attempts):
            angle = np.random.uniform(-np.pi, np.pi)
            dist = np.random.uniform(0.0, max(1.0, radius))
            x = int(round(base_x + np.cos(angle) * dist))
            y = int(round(base_y + np.sin(angle) * dist))
            if 0 <= x < w and 0 <= y < h and bool(mask[y, x]):
                self.particles[idx, 0] = float(x)
                self.particles[idx, 1] = float(y)
                return True
        return False

    def _normalize(self) -> None:
        total = float(self.particles[:, 3].sum())
        if total <= 1e-12:
            self.particles[:, 3] = 1.0 / self.count
        else:
            self.particles[:, 3] /= total

    def _floor_code(self, floor: str) -> float:
        return self._floor_to_code.get(str(floor).strip().lower(), 0.0)

    def _estimate_floor(self) -> str:
        w = self.particles[:, 3]
        scores: dict[str, float] = {}
        for code, floor in self._code_to_floor.items():
            scores[floor] = float(w[self.particles[:, 4] == float(code)].sum())
        if not scores:
            return "1st"
        return max(scores.items(), key=lambda item: item[1])[0]

    def _prefer_floor(self, floor: str) -> None:
        target = self._floor_code(floor)
        self.particles[self.particles[:, 4] != target, 3] *= 0.35

    def _floor_likelihood(self, floor: str) -> np.ndarray:
        target = self._floor_code(floor)
        return np.where(self.particles[:, 4] == target, 1.0, 0.08)

    def _diffuse_one_transition(
        self,
        source: list[float],
        target: list[float],
        source_floor: str,
        target_floor: str,
        probability: float,
        radius2: float,
        noise: float,
        transferred: np.ndarray,
    ) -> None:
        source_code = self._floor_code(source_floor)
        mask = (self.particles[:, 4] == source_code) & ~transferred
        if not bool(mask.any()):
            return
        dx = self.particles[:, 0] - float(source[0])
        dy = self.particles[:, 1] - float(source[1])
        near = mask & ((dx * dx + dy * dy) <= radius2)
        indices = np.flatnonzero(near)
        if len(indices) == 0:
            return
        selected = indices[np.random.random(len(indices)) < probability]
        if len(selected) == 0:
            return
        self.particles[selected, 0] = np.random.normal(float(target[0]), max(0.0, float(noise)), len(selected))
        self.particles[selected, 1] = np.random.normal(float(target[1]), max(0.0, float(noise)), len(selected))
        self.particles[selected, 4] = self._floor_code(target_floor)
        transferred[selected] = True

    @staticmethod
    def _valid_point(value: object) -> bool:
        return (
            isinstance(value, list)
            and len(value) >= 2
            and isinstance(value[0], (int, float))
            and isinstance(value[1], (int, float))
        )

    @staticmethod
    def _normalize_speed_modes(value: object) -> list[tuple[float, float, float]]:
        if not isinstance(value, list):
            return []
        modes: list[tuple[float, float, float]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            weight = float(item.get("weight", 0.0) or 0.0)
            min_speed = float(item.get("min", item.get("min_speed", 0.0)) or 0.0)
            max_speed = float(item.get("max", item.get("max_speed", min_speed)) or min_speed)
            if weight <= 0:
                continue
            modes.append((weight, max(0.0, min_speed), max(0.0, max_speed)))
        return modes
