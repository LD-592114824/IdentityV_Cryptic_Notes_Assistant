from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .color_segmenter import SegmentationResult
from .coordinate_mapper import map_roi_point_to_template
from .template_preprocessor import ProcessedTemplate


_TEMPLATE_DIRECTIONAL_CACHE: dict[
    tuple[int, str, tuple[int, int], tuple[int, int]],
    tuple[list[np.ndarray], list[np.ndarray | None]],
] = {}
_PADDED_TEMPLATE_CACHE: dict[tuple[int, int], ProcessedTemplate] = {}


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
    semantic_consistency: float | None = None
    semantic_extra_structure_rate: float | None = None
    directional_chamfer_score: float | None = None
    edge_precision: float | None = None
    edge_recall: float | None = None
    review_score: float | None = None
    stage1_score: float | None = None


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


def _safe_match(
    template: np.ndarray,
    patch: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    template_float: np.ndarray | None = None,
) -> np.ndarray | None:
    if template.shape[0] < patch.shape[0] or template.shape[1] < patch.shape[1]:
        return None
    patch_f = (patch.astype(np.float32) / 255.0)
    template_f = template_float if template_float is not None else (template.astype(np.float32) / 255.0)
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


def _chamfer_response(template_distance: np.ndarray, unknown_edge: np.ndarray, scale: float) -> np.ndarray | None:
    """Return a dense Chamfer score so edge evidence participates in candidate generation."""
    scaled_edge = _scale_mask(unknown_edge, scale)
    if template_distance.shape[0] < scaled_edge.shape[0] or template_distance.shape[1] < scaled_edge.shape[1]:
        return None
    edge = (scaled_edge > 0).astype(np.float32)
    edge_count = int(edge.sum())
    if edge_count < 20:
        return None
    clipped_distance = np.clip(template_distance, 0.0, 30.0).astype(np.float32)
    distance_sum = cv2.matchTemplate(clipped_distance, edge, cv2.TM_CCORR)
    mean_distance = np.maximum(0.0, distance_sum / float(edge_count))
    return np.exp(-mean_distance / 8.0).astype(np.float32)


def _orientation_masks(edge_mask: np.ndarray) -> list[np.ndarray]:
    """Split edge normals into four unoriented 45-degree bins."""
    binary = (edge_mask > 0).astype(np.uint8)
    if cv2.countNonZero(binary) == 0:
        return [np.zeros_like(edge_mask) for _ in range(4)]
    gx = cv2.Sobel(binary.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(binary.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    bins = np.mod(np.rint(angle / (np.pi / 4.0)).astype(np.int32), 4)
    return [np.where((binary > 0) & (bins == idx), 255, 0).astype(np.uint8) for idx in range(4)]


def _trimmed_mean(values: np.ndarray, trim_ratio: float) -> float:
    if values.size == 0:
        return 0.0
    values = np.sort(values.astype(np.float32, copy=False).reshape(-1))
    trim = min(values.size // 2, int(values.size * max(0.0, min(0.45, trim_ratio))))
    if trim:
        values = values[: values.size - trim]
    return float(values.mean()) if values.size else 0.0


def _directional_distance_fields(edge_mask: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
    masks = _orientation_masks(edge_mask)
    distances: list[np.ndarray | None] = []
    for mask in masks:
        if cv2.countNonZero(mask) < 4:
            distances.append(None)
        else:
            distances.append(cv2.distanceTransform(cv2.bitwise_not(mask), cv2.DIST_L2, 3))
    return masks, distances


def _template_directional_distance_fields(
    template: ProcessedTemplate,
) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
    key = (
        id(template.edge_mask),
        template.map_id,
        template.edge_mask.shape,
        template.crop_offset,
    )
    cached = _TEMPLATE_DIRECTIONAL_CACHE.get(key)
    if cached is None:
        cached = _directional_distance_fields(template.edge_mask)
        _TEMPLATE_DIRECTIONAL_CACHE[key] = cached
    return cached


def _semantic_consistency(
    *,
    template: ProcessedTemplate,
    observation: SegmentationResult,
    scale: float,
    top_left: tuple[int, int],
    valid_mask: np.ndarray,
) -> tuple[float | None, float | None]:
    """Compare complete template structure against known ROI evidence.

    ROI known-background pixels carry label 0. Template structure covering
    those pixels is therefore penalized; template blank space is neutral. The
    template itself has no known-background channel.
    """
    scaled_corridor = _scale_mask(observation.corridor_mask, scale) > 0
    scaled_room = _scale_mask(observation.room_mask, scale) > 0
    height, width = scaled_corridor.shape
    x, y = top_left
    template_corridor = template.corridor_mask[y : y + height, x : x + width] > 0
    template_room = template.room_mask[y : y + height, x : x + width] > 0
    if template_corridor.shape != scaled_corridor.shape or template_room.shape != scaled_room.shape:
        return None, None
    valid = valid_mask > 0
    observed_label = np.where(scaled_room, 2, np.where(scaled_corridor, 1, 0))
    template_label = np.where(template_room, 2, np.where(template_corridor, 1, 0))
    observed_structure = (observed_label > 0) & valid
    template_structure = (template_label > 0) & valid
    observed_count = int(observed_structure.sum())
    template_count = int(template_structure.sum())
    if observed_count < 20:
        return None, None
    exact_structure = int(((observed_label == template_label) & observed_structure).sum())
    denominator = observed_count + template_count
    consistency = (2.0 * exact_structure / denominator) if denominator else None
    extra = int((template_structure & ~observed_structure).sum())
    extra_rate = extra / float(max(1, template_count))
    return consistency, extra_rate


def _directional_chamfer_review(
    *,
    template_edge_masks: list[np.ndarray],
    template_distance_fields: list[np.ndarray | None],
    observation_edge_masks: list[np.ndarray],
    observation_distance_fields: list[np.ndarray | None],
    valid_interior: np.ndarray,
    top_left: tuple[int, int],
    cfg: dict,
) -> tuple[float | None, float | None, float | None]:
    """Bidirectional, orientation-aware Chamfer inside the reliable viewport."""
    x, y = top_left
    height, width = valid_interior.shape
    max_distance = max(1.0, float(cfg.get("geometric_review_max_distance", 20.0)))
    trim_ratio = float(cfg.get("geometric_review_trim_ratio", 0.15))
    hit_distance = max(0.5, float(cfg.get("geometric_review_hit_distance", 3.0)))
    forward_values: list[np.ndarray] = []
    reverse_values: list[np.ndarray] = []
    forward_hits = 0
    forward_total = 0
    reverse_hits = 0
    reverse_total = 0
    for idx in range(4):
        obs_edge = observation_edge_masks[idx] > 0
        template_mask = template_edge_masks[idx][y : y + height, x : x + width] > 0
        if template_mask.shape != obs_edge.shape:
            return None, None, None
        template_distance = template_distance_fields[idx]
        if obs_edge.any():
            forward_total += int(obs_edge.sum())
            if template_distance is None:
                values = np.full(int(obs_edge.sum()), max_distance, dtype=np.float32)
            else:
                values = template_distance[y : y + height, x : x + width][obs_edge]
                values = np.minimum(values, max_distance)
            forward_values.append(values)
            forward_hits += int((values <= hit_distance).sum())
        reverse_points = template_mask & (valid_interior > 0)
        if reverse_points.any():
            reverse_total += int(reverse_points.sum())
            observation_distance = observation_distance_fields[idx]
            if observation_distance is None:
                values = np.full(int(reverse_points.sum()), max_distance, dtype=np.float32)
            else:
                values = np.minimum(observation_distance[reverse_points], max_distance)
            reverse_values.append(values)
            reverse_hits += int((values <= hit_distance).sum())
    if forward_total < 20 or reverse_total < 20:
        return None, None, None
    forward = _trimmed_mean(np.concatenate(forward_values), trim_ratio)
    reverse = _trimmed_mean(np.concatenate(reverse_values), trim_ratio)
    precision = forward_hits / float(forward_total)
    recall = reverse_hits / float(reverse_total)
    f1 = 2.0 * precision * recall / max(1e-6, precision + recall)
    alpha = max(0.0, min(1.0, float(cfg.get("geometric_review_forward_weight", 0.60))))
    score = f1 * float(np.exp(-(alpha * forward + (1.0 - alpha) * reverse) / max_distance))
    return score, precision, recall


def _build_geometric_review_context(
    template: ProcessedTemplate,
    observation: SegmentationResult,
    scale: float,
    cfg: dict,
) -> dict[str, object]:
    valid = observation.valid_mask if observation.valid_mask is not None else observation.visible_mask
    scaled_valid = _scale_mask(valid, scale)
    scaled_structure = _scale_mask(observation.map_mask, scale)
    support_radius = max(0, int(cfg.get("geometric_review_edge_support_radius", 4)))
    if support_radius:
        support_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (support_radius * 2 + 1, support_radius * 2 + 1),
        )
        edge_support = cv2.dilate(scaled_structure, support_kernel)
    else:
        edge_support = scaled_structure
    erosion = max(0, int(cfg.get("geometric_review_valid_erosion", 3)))
    if erosion:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion * 2 + 1, erosion * 2 + 1))
        valid_interior = cv2.erode(edge_support, kernel)
    else:
        valid_interior = edge_support
    scaled_edge = _scale_mask(observation.edge_mask, scale)
    scaled_edge = cv2.bitwise_and(scaled_edge, scaled_valid)
    template_edge_masks, template_distance_fields = _template_directional_distance_fields(template)
    observation_edge_masks, observation_distance_fields = _directional_distance_fields(scaled_edge)
    return {
        "valid": scaled_valid,
        "valid_interior": valid_interior,
        "template_edge_masks": template_edge_masks,
        "template_distance_fields": template_distance_fields,
        "observation_edge_masks": observation_edge_masks,
        "observation_distance_fields": observation_distance_fields,
    }


def _geometric_review(
    *,
    template: ProcessedTemplate,
    observation: SegmentationResult,
    scale: float,
    top_left: tuple[int, int],
    context: dict[str, object],
    cfg: dict,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    chamfer_only = bool(cfg.get("geometric_review_chamfer_only", False))
    if chamfer_only:
        directional, precision, recall = _directional_chamfer_review(
            template_edge_masks=context["template_edge_masks"],  # type: ignore[arg-type]
            template_distance_fields=context["template_distance_fields"],  # type: ignore[arg-type]
            observation_edge_masks=context["observation_edge_masks"],  # type: ignore[arg-type]
            observation_distance_fields=context["observation_distance_fields"],  # type: ignore[arg-type]
            valid_interior=context["valid_interior"],  # type: ignore[arg-type]
            top_left=top_left,
            cfg=cfg,
        )
        return directional, None, None, directional, precision, recall

    semantic, extra_rate = _semantic_consistency(
        template=template,
        observation=observation,
        scale=scale,
        top_left=top_left,
        valid_mask=context["valid"],  # type: ignore[arg-type]
    )
    directional, precision, recall = _directional_chamfer_review(
        template_edge_masks=context["template_edge_masks"],  # type: ignore[arg-type]
        template_distance_fields=context["template_distance_fields"],  # type: ignore[arg-type]
        observation_edge_masks=context["observation_edge_masks"],  # type: ignore[arg-type]
        observation_distance_fields=context["observation_distance_fields"],  # type: ignore[arg-type]
        valid_interior=context["valid_interior"],  # type: ignore[arg-type]
        top_left=top_left,
        cfg=cfg,
    )
    if semantic is None and directional is None:
        return None, semantic, extra_rate, directional, precision, recall
    semantic_weight = max(0.0, float(cfg.get("geometric_review_semantic_weight", 0.55)))
    directional_weight = max(0.0, float(cfg.get("geometric_review_directional_weight", 0.45)))
    total = semantic_weight + directional_weight
    review = 0.0
    if semantic is not None and semantic_weight:
        review += semantic * semantic_weight
    if directional is not None and directional_weight:
        review += directional * directional_weight
    if total:
        review /= total
    return review, semantic, extra_rate, directional, precision, recall


def _pad_template_for_matching(template: ProcessedTemplate, padding: int) -> ProcessedTemplate:
    """Add a search-only border without changing reported template coordinates."""
    padding = max(0, int(padding))
    if padding == 0:
        return template
    cache_key = (id(template), padding)
    cached = _PADDED_TEMPLATE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    def pad(image: np.ndarray) -> np.ndarray:
        return cv2.copyMakeBorder(image, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=0)

    edge_mask = pad(template.edge_mask)
    distance_transform = cv2.distanceTransform(cv2.bitwise_not(edge_mask), cv2.DIST_L2, 3)
    corridor_mask = pad(template.corridor_mask)
    room_mask = pad(template.room_mask)
    door_mask = pad(template.yellow_door_mask)
    padded = ProcessedTemplate(
        map_id=template.map_id,
        image=pad(template.image),
        corridor_mask=corridor_mask,
        room_mask=room_mask,
        map_mask=pad(template.map_mask),
        edge_mask=edge_mask,
        yellow_door_mask=door_mask,
        stair_mask=pad(template.stair_mask),
        distance_transform=distance_transform,
        crop_offset=template.crop_offset,
        raw_path=template.raw_path,
        corridor_float=corridor_mask.astype(np.float32) / 255.0,
        room_float=room_mask.astype(np.float32) / 255.0,
        door_float=door_mask.astype(np.float32) / 255.0,
    )
    _PADDED_TEMPLATE_CACHE[cache_key] = padded
    return padded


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
    geometry_only: bool = False,
) -> tuple[np.ndarray | None, dict[str, np.ndarray | None]]:
    scaled_corridor = _scale_mask(obs.corridor_mask, scale)
    scaled_room = _scale_mask(obs.room_mask, scale)
    scaled_map = _scale_mask(obs.map_mask, scale)
    # 只用当前已观测到的语义结构作为 match mask，避免迷雾/背景参与匹配。
    corridor_resp = (
        _safe_match(template.corridor_mask, scaled_corridor, scaled_corridor, template_float=template.corridor_float)
        if cv2.countNonZero(scaled_corridor) >= 20
        else None
    ) if not geometry_only else None
    room_resp = (
        _safe_match(template.room_mask, scaled_room, scaled_room, template_float=template.room_float)
        if cv2.countNonZero(scaled_room) >= 20
        else None
    ) if not geometry_only else None
    stair_resp = None
    if stair_seed_weight > 0 and cv2.countNonZero(obs.stair_mask) >= 12:
        scaled_stairs = _scale_mask(obs.stair_mask, scale)
        stair_resp = _safe_match(template.stair_mask, scaled_stairs)
    patch_h, patch_w = scaled_map.shape
    response_h = template.map_mask.shape[0] - patch_h + 1
    response_w = template.map_mask.shape[1] - patch_w + 1
    if response_h <= 0 or response_w <= 0:
        return None, {}
    # Candidate ranking is assembled later from the configured fixed weights.
    # This array supplies only the response shape; absent semantic channels do
    # not transfer their weight to the channel that happened to be detected.
    seed = np.zeros((response_h, response_w), dtype=np.float32)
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
    }


def _configured_scales(cfg: dict) -> np.ndarray:
    """Return either explicit scale hypotheses or the configured regular grid."""
    explicit = cfg.get("scale_values")
    if isinstance(explicit, (list, tuple)):
        values: list[float] = []
        for raw in explicit:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value) and value > 0 and not any(abs(value - old) < 1e-7 for old in values):
                values.append(value)
        if values:
            return np.asarray(values, dtype=np.float32)
    fixed_scale = cfg.get("fixed_scale")
    if fixed_scale is not None:
        return np.array([float(fixed_scale)], dtype=np.float32)
    scale_min = float(cfg.get("scale_min", 0.85))
    scale_max = float(cfg.get("scale_max", 1.15))
    scale_step = max(1e-4, float(cfg.get("scale_step", 0.05)))
    return np.arange(scale_min, scale_max + 1e-9, scale_step, dtype=np.float32)


def match_single_frame(
    *,
    template: ProcessedTemplate,
    observation: SegmentationResult,
    cfg: dict,
    player_roi: tuple[float, float] | None,
) -> LocalizationResult:
    top_k = int(cfg.get("top_k", 8))
    candidate_pool_size = max(top_k, int(cfg.get("candidate_pool_size", top_k)))
    candidate_border_padding = max(0, int(cfg.get("candidate_border_padding", 0)))
    chamfer_only = bool(cfg.get("geometric_review_chamfer_only", False))
    geometric_review_enabled = bool(cfg.get("geometric_review_enabled", False)) or chamfer_only
    geometric_review_strength = max(0.0, min(1.0, float(cfg.get("geometric_review_strength", 0.50))))
    if chamfer_only:
        geometric_review_strength = 1.0
    matching_template = _pad_template_for_matching(template, candidate_border_padding)
    weights = {
        "corridor": 0.0 if chamfer_only else float(cfg.get("corridor_weight", 0.45)),
        "room": 0.0 if chamfer_only else float(cfg.get("room_weight", 0.30)),
        "edge": 1.0 if chamfer_only else float(cfg.get("edge_weight", 0.20)),
        "door": 0.0 if chamfer_only else float(cfg.get("door_weight", 0.05)),
        "stairs": 0.0 if chamfer_only else float(cfg.get("stair_weight", 0.0)),
    }
    # Keep configured weights fixed for every observation. Missing evidence
    # contributes zero instead of redistributing its weight to another channel.
    base_total = max(1e-6, sum(weight for name, weight in weights.items() if name != "stairs"))
    stair_min_score = max(0.0, min(0.95, float(cfg.get("stair_min_score", 0.10))))
    scales = _configured_scales(cfg)
    allowed_points = _allowed_player_points(cfg)
    # Bindings are stored in full-template coordinates. Match responses use the
    # processed template crop, so shift the allowed centers into that space.
    crop_x, crop_y = template.crop_offset
    allowed_points = [
        (x - float(crop_x) + candidate_border_padding, y - float(crop_y) + candidate_border_padding)
        for x, y in allowed_points
    ]
    allowed_radius = float(cfg.get("allowed_player_template_radius", 160.0))
    seeds: list[tuple[float, float, tuple[int, int], dict[str, object]]] = []
    for scale in scales:
        semantic_seed, responses = _candidate_seed_response(
            matching_template,
            observation,
            float(scale),
            stair_seed_weight=weights["stairs"],
            stair_min_score=stair_min_score,
            geometry_only=chamfer_only,
        )
        if semantic_seed is None:
            continue
        responses["edge"] = _chamfer_response(matching_template.distance_transform, observation.edge_mask, float(scale))
        if weights["door"] > 0:
            scaled_door = _scale_mask(observation.yellow_door_mask, float(scale))
            responses["door"] = (
                _safe_match(
                    matching_template.yellow_door_mask,
                    scaled_door,
                    scaled_door,
                    template_float=matching_template.door_float,
                )
                if cv2.countNonZero(scaled_door) >= 12
                else None
            )
        else:
            responses["door"] = None
        combined = np.zeros_like(semantic_seed, dtype=np.float32)
        for name in ("corridor", "room", "edge", "door"):
            component = responses.get(name)
            if component is not None and weights[name] > 0:
                combined += float(weights[name] / base_total) * component
        stair_response = responses.get("stairs")
        if stair_response is not None and weights["stairs"] > 0:
            stair_evidence = np.maximum(0.0, stair_response - stair_min_score) / max(1e-6, 1.0 - stair_min_score)
            combined += float(weights["stairs"]) * stair_evidence
        combined = np.clip(combined, 0.0, 1.0)
        combined = _restrict_response_to_player_points(
            combined,
            player_roi=player_roi,
            scale=float(scale),
            allowed_points=allowed_points,
            radius=allowed_radius,
        )
        patch_w = int(round(observation.map_mask.shape[1] * scale))
        patch_h = int(round(observation.map_mask.shape[0] * scale))
        suppress = max(12, min(patch_w, patch_h) // 6)
        responses["combined"] = combined
        if geometric_review_enabled:
            responses["geometric_context"] = _build_geometric_review_context(
                matching_template,
                observation,
                float(scale),
                cfg,
            )
        for seed_score, loc in _top_locations(combined, candidate_pool_size, suppress):
            seeds.append((seed_score, float(scale), loc, responses))
    candidates: list[MatchCandidate] = []
    for _seed, scale, top_left, responses in seeds:
        x, y = top_left
        corridor_score = _score_at_response(responses.get("corridor"), x, y)
        room_score = _score_at_response(responses.get("room"), x, y)
        edge = _score_at_response(responses.get("edge"), x, y)
        door_score = _score_at_response(responses.get("door"), x, y)
        stair_score = _score_at_response(responses.get("stairs"), x, y)
        stage1_score = _score_at_response(responses.get("combined"), x, y)  # type: ignore[arg-type]
        review_score = None
        semantic_consistency = None
        semantic_extra_structure_rate = None
        directional_chamfer_score = None
        edge_precision = None
        edge_recall = None
        if geometric_review_enabled:
            context = responses.get("geometric_context")
            if isinstance(context, dict):
                (
                    review_score,
                    semantic_consistency,
                    semantic_extra_structure_rate,
                    directional_chamfer_score,
                    edge_precision,
                    edge_recall,
                ) = _geometric_review(
                    template=matching_template,
                    observation=observation,
                    scale=scale,
                    top_left=top_left,
                    context=context,
                    cfg=cfg,
                )
        score = stage1_score if review_score is None else (
            (1.0 - geometric_review_strength) * stage1_score + geometric_review_strength * review_score
        )
        candidates.append(
            MatchCandidate(
                top_left=(top_left[0] - candidate_border_padding, top_left[1] - candidate_border_padding),
                scale=scale,
                score=float(score),
                corridor_score=corridor_score,
                room_score=room_score,
                edge_score=edge,
                door_score=door_score,
                stair_score=stair_score,
                semantic_consistency=semantic_consistency,
                semantic_extra_structure_rate=semantic_extra_structure_rate,
                directional_chamfer_score=directional_chamfer_score,
                edge_precision=edge_precision,
                edge_recall=edge_recall,
                review_score=review_score,
                stage1_score=stage1_score,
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
