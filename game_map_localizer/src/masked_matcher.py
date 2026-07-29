from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import cv2
import numpy as np

from .chamfer_matcher import chamfer_score
from .color_segmenter import SegmentationResult
from .coordinate_mapper import map_roi_point_to_template
from .template_preprocessor import ProcessedTemplate


@dataclass
class MatchCandidate:
    top_left: tuple[int, int]
    scale: float
    score: float
    corridor_score: float
    room_score: float
    edge_score: float
    door_score: float
    stair_score: float


@dataclass
class LocalizationResult:
    map_id: str
    best_position: tuple[int, int] | None
    best_scale: float | None
    confidence: float
    low_confidence: bool
    top_k_candidates: list[MatchCandidate]
    player_roi: tuple[float, float] | None
    player_position_in_template: tuple[float, float] | None
    player_position_in_template_crop: tuple[float, float] | None = None
    observation_shape: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["top_k_candidates"] = [asdict(c) for c in self.top_k_candidates]
        return data


def _scale_mask(mask: np.ndarray, scale: float) -> np.ndarray:
    return cv2.resize(
        mask,
        (max(1, int(round(mask.shape[1] * scale))), max(1, int(round(mask.shape[0] * scale)))),
        interpolation=cv2.INTER_NEAREST,
    )


def _safe_match(template: np.ndarray, patch: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray | None:
    if template.shape[0] < patch.shape[0] or template.shape[1] < patch.shape[1]:
        return None
    patch_f = (patch.astype(np.float32) / 255.0)
    template_f = (template.astype(np.float32) / 255.0)
    if mask is not None and cv2.countNonZero(mask) >= 20:
        return cv2.matchTemplate(template_f, patch_f, cv2.TM_CCORR_NORMED, mask=mask)
    return cv2.matchTemplate(template_f, patch_f, cv2.TM_CCORR_NORMED)


def _score_at_response(response: np.ndarray | None, x: int, y: int) -> float:
    if response is None or y < 0 or x < 0 or y >= response.shape[0] or x >= response.shape[1]:
        return 0.0
    value = float(response[y, x])
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _top_locations(response: np.ndarray, top_k: int, suppress_radius: int) -> list[tuple[float, tuple[int, int]]]:
    local = np.nan_to_num(response.copy(), nan=-1.0, posinf=-1.0, neginf=-1.0)
    found: list[tuple[float, tuple[int, int]]] = []
    for _ in range(max(top_k * 3, top_k)):
        _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(local)
        if max_val < 0:
            break
        found.append((float(max_val), (int(max_loc[0]), int(max_loc[1]))))
        x, y = max_loc
        r = max(8, suppress_radius)
        local[max(0, y - r) : min(local.shape[0], y + r + 1), max(0, x - r) : min(local.shape[1], x + r + 1)] = -1.0
        if len(found) >= top_k:
            break
    return found


def _allowed_player_points(cfg: dict) -> list[tuple[float, float]]:
    value = cfg.get("allowed_player_template_points")
    if not isinstance(value, list):
        return []
    points: list[tuple[float, float]] = []
    for item in value:
        if (
            isinstance(item, list)
            and len(item) >= 2
            and isinstance(item[0], (int, float))
            and isinstance(item[1], (int, float))
        ):
            points.append((float(item[0]), float(item[1])))
    return points


def _restrict_response_to_player_points(
    response: np.ndarray,
    *,
    player_roi: tuple[float, float] | None,
    scale: float,
    allowed_points: list[tuple[float, float]],
    radius: float,
) -> np.ndarray:
    if player_roi is None or not allowed_points:
        return response
    radius = max(1.0, float(radius))
    radius2 = radius * radius
    local = np.full(response.shape, -1.0, dtype=response.dtype)
    player_x = float(player_roi[0]) * float(scale)
    player_y = float(player_roi[1]) * float(scale)
    height, width = response.shape[:2]
    for point_x, point_y in allowed_points:
        center_x = float(point_x) - player_x
        center_y = float(point_y) - player_y
        x0 = max(0, int(np.floor(center_x - radius)))
        x1 = min(width - 1, int(np.ceil(center_x + radius)))
        y0 = max(0, int(np.floor(center_y - radius)))
        y1 = min(height - 1, int(np.ceil(center_y + radius)))
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
        mask = ((xx - center_x) * (xx - center_x) + (yy - center_y) * (yy - center_y)) <= radius2
        patch = local[y0 : y1 + 1, x0 : x1 + 1]
        source = response[y0 : y1 + 1, x0 : x1 + 1]
        patch[mask] = source[mask]
    return local


def _candidate_seed_response(
    template: ProcessedTemplate,
    obs: SegmentationResult,
    scale: float,
    *,
    stair_seed_weight: float = 0.0,
    stair_min_score: float = 0.0,
    search_window: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray | None, dict[str, np.ndarray | None]]:
    scaled_corridor = _scale_mask(obs.corridor_mask, scale)
    scaled_room = _scale_mask(obs.room_mask, scale)
    scaled_map = _scale_mask(obs.map_mask, scale)
    patch_h, patch_w = scaled_map.shape[:2]
    response_w = template.map_mask.shape[1] - patch_w + 1
    response_h = template.map_mask.shape[0] - patch_h + 1
    origin_x = origin_y = 0
    end_x, end_y = response_w, response_h
    if search_window is not None:
        sx, sy, sw, sh = (int(value) for value in search_window)
        origin_x, origin_y = max(0, sx), max(0, sy)
        end_x = min(response_w, sx + max(0, sw))
        end_y = min(response_h, sy + max(0, sh))
    if response_w <= 0 or response_h <= 0 or end_x <= origin_x or end_y <= origin_y:
        return None, {}

    def local_template(mask: np.ndarray) -> np.ndarray:
        return mask[
            origin_y : end_y + patch_h - 1,
            origin_x : end_x + patch_w - 1,
        ]

    # 只用当前已观测到的语义结构作为 match mask，避免迷雾/背景参与匹配。
    corridor_resp = _safe_match(local_template(template.corridor_mask), scaled_corridor, scaled_corridor)
    room_resp = _safe_match(local_template(template.room_mask), scaled_room, scaled_room)
    stair_resp = None
    if stair_seed_weight > 0 and cv2.countNonZero(obs.stair_mask) >= 12:
        scaled_stairs = _scale_mask(obs.stair_mask, scale)
        stair_resp = _safe_match(local_template(template.stair_mask), scaled_stairs)
    if corridor_resp is None and room_resp is None:
        return None, {}
    if corridor_resp is None:
        seed = room_resp
    elif room_resp is None:
        seed = corridor_resp
    else:
        seed = 0.6 * corridor_resp + 0.4 * room_resp
    if stair_resp is not None:
        weight = max(0.0, min(0.35, float(stair_seed_weight)))
        # A staircase can be outside the current map viewport. It is positive
        # evidence when present, but its absence must not suppress a good map match.
        stair_evidence = np.maximum(0.0, stair_resp - float(stair_min_score))
        seed = np.minimum(1.0, seed + weight * stair_evidence)
    return seed, {
        "corridor": corridor_resp,
        "room": room_resp,
        "stairs": stair_resp,
        "scaled_map": scaled_map,
        "_origin": (origin_x, origin_y),
    }


def match_single_frame(
    *,
    template: ProcessedTemplate,
    observation: SegmentationResult,
    cfg: dict,
    player_roi: tuple[float, float] | None,
    scale_candidates: Sequence[float] | None = None,
    search_window: tuple[int, int, int, int] | None = None,
) -> LocalizationResult:
    fixed_scale = cfg.get("fixed_scale")
    scale_min = float(cfg.get("scale_min", 0.85))
    scale_max = float(cfg.get("scale_max", 1.15))
    scale_step = float(cfg.get("scale_step", 0.05))
    top_k = int(cfg.get("top_k", 8))
    weights = {
        "corridor": float(cfg.get("corridor_weight", 0.45)),
        "room": float(cfg.get("room_weight", 0.30)),
        "edge": float(cfg.get("edge_weight", 0.20)),
        "door": float(cfg.get("door_weight", 0.05)),
        "stairs": float(cfg.get("stair_weight", 0.0)),
    }
    if cv2.countNonZero(observation.yellow_door_mask) < 12:
        weights["door"] = 0.0
    if cv2.countNonZero(observation.stair_mask) < 12:
        weights["stairs"] = 0.0
    base_total = max(1e-6, sum(weight for name, weight in weights.items() if name != "stairs"))
    stair_min_score = max(0.0, min(0.95, float(cfg.get("stair_min_score", 0.10))))
    if scale_candidates is not None:
        scales = np.asarray(
            sorted({float(value) for value in scale_candidates if np.isfinite(value) and float(value) > 0}),
            dtype=np.float32,
        )
    elif fixed_scale is not None:
        scales = np.array([float(fixed_scale)], dtype=np.float32)
    else:
        scales = np.arange(scale_min, scale_max + 1e-9, scale_step)
    allowed_points = _allowed_player_points(cfg)
    # Bindings are stored in full-template coordinates. Match responses use the
    # processed template crop, so shift the allowed centers into that space.
    crop_x, crop_y = template.crop_offset
    allowed_points = [(x - float(crop_x), y - float(crop_y)) for x, y in allowed_points]
    allowed_radius = float(cfg.get("allowed_player_template_radius", 160.0))
    seeds: list[tuple[float, float, tuple[int, int], dict[str, np.ndarray | None]]] = []
    for scale in scales:
        response, responses = _candidate_seed_response(
            template,
            observation,
            float(scale),
            stair_seed_weight=weights["stairs"],
            stair_min_score=stair_min_score,
            search_window=search_window,
        )
        if response is None:
            continue
        response_origin = responses.get("_origin", (0, 0))
        origin_x, origin_y = int(response_origin[0]), int(response_origin[1])
        response = _restrict_response_to_player_points(
            response,
            player_roi=player_roi,
            scale=float(scale),
            allowed_points=[
                (point_x - origin_x, point_y - origin_y)
                for point_x, point_y in allowed_points
            ],
            radius=allowed_radius,
        )
        patch_w = int(round(observation.map_mask.shape[1] * scale))
        patch_h = int(round(observation.map_mask.shape[0] * scale))
        suppress = max(12, min(patch_w, patch_h) // 6)
        for seed_score, local_loc in _top_locations(response, top_k, suppress):
            top_left = (local_loc[0] + origin_x, local_loc[1] + origin_y)
            responses_with_local = dict(responses)
            responses_with_local["_local_top_left"] = local_loc
            seeds.append((seed_score, float(scale), top_left, responses_with_local))
    candidates: list[MatchCandidate] = []
    for _seed, scale, top_left, responses in seeds:
        x, y = top_left
        local_x, local_y = responses.get("_local_top_left", top_left)
        corridor_score = _score_at_response(responses.get("corridor"), int(local_x), int(local_y))
        room_score = _score_at_response(responses.get("room"), int(local_x), int(local_y))
        edge = chamfer_score(template.distance_transform, observation.edge_mask, top_left, scale)
        door_score = 0.0
        stair_score = _score_at_response(responses.get("stairs"), int(local_x), int(local_y))
        if weights["door"] > 0:
            scaled_door = _scale_mask(observation.yellow_door_mask, scale)
            origin = responses.get("_origin", (0, 0))
            door_template = template.yellow_door_mask
            if search_window is not None:
                scaled_h, scaled_w = scaled_door.shape[:2]
                local_response = responses.get("corridor")
                if local_response is None:
                    local_response = responses.get("room")
                if local_response is not None:
                    local_height, local_width = local_response.shape[:2]
                    ox, oy = int(origin[0]), int(origin[1])
                    door_template = door_template[
                        oy : oy + local_height + scaled_h - 1,
                        ox : ox + local_width + scaled_w - 1,
                    ]
            door_resp = _safe_match(door_template, scaled_door, scaled_door)
            door_score = _score_at_response(door_resp, int(local_x), int(local_y))
        base_score = (
            weights["corridor"] * corridor_score
            + weights["room"] * room_score
            + weights["edge"] * edge
            + weights["door"] * door_score
        ) / base_total
        stair_evidence = max(0.0, stair_score - stair_min_score) / max(1e-6, 1.0 - stair_min_score)
        score = min(1.0, base_score + weights["stairs"] * stair_evidence)
        candidates.append(
            MatchCandidate(
                top_left=top_left,
                scale=scale,
                score=float(score),
                corridor_score=corridor_score,
                room_score=room_score,
                edge_score=edge,
                door_score=door_score,
                stair_score=stair_score,
            )
        )
    candidates.sort(key=lambda c: c.score, reverse=True)
    unique: list[MatchCandidate] = []
    for candidate in candidates:
        if any(abs(candidate.scale - old.scale) < 1e-6 and abs(candidate.top_left[0] - old.top_left[0]) + abs(candidate.top_left[1] - old.top_left[1]) < 24 for old in unique):
            continue
        unique.append(candidate)
        if len(unique) >= top_k:
            break
    if not unique:
        return LocalizationResult(template.map_id, None, None, 0.0, True, [], player_roi, None, None, observation.map_mask.shape)
    best = unique[0]
    second_score = unique[1].score if len(unique) > 1 else 0.0
    confidence = float(max(0.0, best.score - second_score))
    low_conf = confidence < float(cfg.get("confidence_threshold", 0.08))
    player_template = None
    player_template_crop = None
    if player_roi is not None:
        player_template_crop = map_roi_point_to_template(player_roi, top_left=best.top_left, scale=best.scale, template_crop_offset=(0, 0))
        player_template = map_roi_point_to_template(player_roi, top_left=best.top_left, scale=best.scale, template_crop_offset=template.crop_offset)
    elif bool(cfg.get("player_is_map_center", False)):
        center = (observation.map_mask.shape[1] / 2.0, observation.map_mask.shape[0] / 2.0)
        player_template_crop = map_roi_point_to_template(center, top_left=best.top_left, scale=best.scale, template_crop_offset=(0, 0))
        player_template = map_roi_point_to_template(center, top_left=best.top_left, scale=best.scale, template_crop_offset=template.crop_offset)
    return LocalizationResult(template.map_id, best.top_left, best.scale, confidence, low_conf, unique, player_roi, player_template, player_template_crop, observation.map_mask.shape)
