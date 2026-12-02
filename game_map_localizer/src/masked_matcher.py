from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import math
from threading import Lock
import time
from typing import TypeAlias
import weakref

import cv2
import numpy as np

from .color_segmenter import SegmentationResult
from .coordinate_mapper import map_roi_point_to_template
from .template_preprocessor import ProcessedTemplate
from .window_correlation import prepare_window_correlation


_TEMPLATE_DIRECTIONAL_CACHE: dict[
    tuple[int, str, tuple[int, int], tuple[int, int]],
    tuple[list[np.ndarray], list[np.ndarray | None]],
] = {}
_PADDED_TEMPLATE_CACHE: dict[tuple[int, int], ProcessedTemplate] = {}
_STRUCTURE_SUPPORT_CACHE: dict[tuple[int, str, tuple[int, int], int], np.ndarray] = {}
_SCALED_TEMPLATE_CACHE: dict[tuple[int, float], ProcessedTemplate] = {}
_MATCH_CHANNEL_EXECUTOR = ThreadPoolExecutor(max_workers=3, thread_name_prefix="cv-match-channel")
_CLIPPED_DISTANCE_CACHE: OrderedDict[tuple, tuple[weakref.ReferenceType, np.ndarray]] = OrderedDict()
_CLIPPED_DISTANCE_CACHE_LOCK = Lock()
_CLIPPED_DISTANCE_CACHE_MAX_BYTES = 64 * 1024 * 1024
_CLIPPED_DISTANCE_CACHE_MAX_ENTRIES = 8


@dataclass
class ResponseBlock:
    x0: int
    y0: int
    data: np.ndarray


@dataclass
class SparseResponse:
    shape: tuple[int, int]
    blocks: list[ResponseBlock]


ResponseLike: TypeAlias = np.ndarray | SparseResponse


@dataclass
class MatchCandidate:
    top_left: tuple[int, int]
    scale: float
    score: float
    corridor_score: float
    room_score: float
    edge_score: float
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
    geometric_review_applied: bool | None = None
    geometric_review_stage1_margin: float | None = None
    match_diagnostics: dict[str, object] = field(default_factory=dict)
    # Candidates evaluated before spatial de-duplication for optional audits,
    # while top_k_candidates remains the compact runtime decision list.
    debug_candidates: list[MatchCandidate] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["top_k_candidates"] = [asdict(c) for c in self.top_k_candidates]
        data["debug_candidates"] = [asdict(c) for c in self.debug_candidates]
        return data


def _scale_mask(mask: np.ndarray, scale: float) -> np.ndarray:
    if not isinstance(mask, np.ndarray) or mask.ndim < 2 or mask.size == 0:
        raise ValueError(f"无法缩放空匹配掩膜: shape={getattr(mask, 'shape', None)}, scale={scale}")
    if abs(float(scale) - 1.0) < 1e-9:
        return mask
    return cv2.resize(
        mask,
        (max(1, int(round(mask.shape[1] * scale))), max(1, int(round(mask.shape[0] * scale)))),
        interpolation=cv2.INTER_NEAREST,
    )


def _scale_masks(masks: list[np.ndarray], scale: float) -> list[np.ndarray]:
    """Resize same-sized binary channels in one OpenCV operation."""
    if not masks:
        return []
    if any(not isinstance(mask, np.ndarray) or mask.ndim < 2 or mask.size == 0 for mask in masks):
        raise ValueError("无法批量缩放空匹配掩膜")
    stacked = np.stack(masks, axis=2)
    scaled = cv2.resize(
        stacked,
        (
            max(1, int(round(stacked.shape[1] * scale))),
            max(1, int(round(stacked.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_NEAREST,
    )
    if scaled.ndim == 2:
        scaled = scaled[:, :, None]
    return [np.ascontiguousarray(scaled[:, :, index]) for index in range(scaled.shape[2])]


def _warp_mask_to_template(
    mask: np.ndarray,
    affine: np.ndarray,
    template_shape: tuple[int, int],
) -> np.ndarray:
    """Warp one cropped observation mask into processed-template coordinates."""
    height, width = int(template_shape[0]), int(template_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("invalid template shape for affine matching")
    matrix = np.asarray(affine, dtype=np.float32)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError("invalid ROI-to-template affine matrix")
    if not isinstance(mask, np.ndarray) or mask.ndim < 2 or mask.size == 0:
        return np.zeros((height, width), dtype=np.uint8)
    return cv2.warpAffine(
        np.ascontiguousarray(mask),
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _affine_channel_score(
    template_mask: np.ndarray,
    warped_observation: np.ndarray,
    warped_valid: np.ndarray,
) -> float:
    """Score observed binary structure against the fixed affine location."""
    observed = (warped_observation > 0) & (warped_valid > 0)
    if int(observed.sum()) < 20:
        return 0.0
    expected = (template_mask > 0) & (warped_valid > 0)
    expected_count = int(expected.sum())
    observed_count = int(observed.sum())
    if expected_count <= 0 or observed_count <= 0:
        return 0.0
    intersection = int(np.count_nonzero(expected & observed))
    return float(intersection / max(1.0, math.sqrt(float(expected_count * observed_count))))


def _affine_edge_score(
    template_distance: np.ndarray,
    warped_edge: np.ndarray,
    warped_valid: np.ndarray,
) -> float:
    """Score warped observation edges with the template distance field."""
    edge = (warped_edge > 0) & (warped_valid > 0)
    if int(edge.sum()) < 20:
        return 0.0
    distances = np.minimum(template_distance[edge].astype(np.float32, copy=False), 30.0)
    return float(np.exp(-float(distances.mean()) / 8.0))


def _affine_semantic_review(
    template: ProcessedTemplate,
    warped_corridor: np.ndarray,
    warped_room: np.ndarray,
    warped_edge: np.ndarray,
    warped_valid: np.ndarray,
    cfg: dict,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    """Run the optional second-stage review on a fixed affine placement."""
    valid = warped_valid > 0
    observed_label = np.where(warped_room > 0, 2, np.where(warped_corridor > 0, 1, 0))
    template_label = np.where(template.room_mask > 0, 2, np.where(template.corridor_mask > 0, 1, 0))
    observed_structure = (observed_label > 0) & valid
    template_structure = (template_label > 0) & valid
    observed_count = int(observed_structure.sum())
    template_count = int(template_structure.sum())
    semantic = None
    extra_rate = None
    if observed_count >= 20:
        exact = int(((observed_label == template_label) & observed_structure).sum())
        denominator = observed_count + template_count
        semantic = float(2.0 * exact / denominator) if denominator else None
        extra_rate = float(int((template_structure & ~observed_structure).sum()) / max(1, template_count))

    valid_interior = warped_valid
    support_radius = max(0, int(cfg.get("geometric_review_edge_support_radius", 4)))
    if support_radius:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (support_radius * 2 + 1, support_radius * 2 + 1),
        )
        valid_interior = cv2.dilate(valid_interior, kernel)
    erosion = max(0, int(cfg.get("geometric_review_valid_erosion", 3)))
    if erosion:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (erosion * 2 + 1, erosion * 2 + 1),
        )
        valid_interior = cv2.erode(valid_interior, kernel)

    template_edge_masks, template_distance_fields = _template_directional_distance_fields(template)
    observation_edge_masks, observation_distance_fields = _directional_distance_fields(
        cv2.bitwise_and(warped_edge, warped_valid)
    )
    directional, precision, recall = _directional_chamfer_review(
        template_edge_masks=template_edge_masks,
        template_distance_fields=template_distance_fields,
        observation_edge_masks=observation_edge_masks,
        observation_distance_fields=observation_distance_fields,
        valid_interior=valid_interior,
        top_left=(0, 0),
        cfg=cfg,
    )
    if semantic is None and directional is None:
        return None, semantic, extra_rate, directional, precision, recall
    semantic_weight = max(0.0, float(cfg.get("geometric_review_semantic_weight", 0.55)))
    directional_weight = max(0.0, float(cfg.get("geometric_review_directional_weight", 0.45)))
    total = (semantic_weight if semantic is not None else 0.0) + (
        directional_weight if directional is not None else 0.0
    )
    review = 0.0
    if semantic is not None and semantic_weight:
        review += semantic * semantic_weight
    if directional is not None and directional_weight:
        review += directional * directional_weight
    if total:
        review /= total
    return review, semantic, extra_rate, directional, precision, recall


def _has_matchable_component(mask: np.ndarray, minimum_area: int) -> bool:
    """Return whether the original observation mask contains a real component.

    This check deliberately runs before scaling. A tiny false-positive island
    must not become a usable semantic channel merely because interpolation
    enlarges its pixel count.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim < 2 or mask.size == 0:
        return False
    minimum = max(1, int(minimum_area))
    binary = (mask > 0).astype(np.uint8)
    if cv2.countNonZero(binary) == 0:
        return False
    _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return bool(stats.shape[0] > 1 and int(stats[1:, cv2.CC_STAT_AREA].max(initial=0)) >= minimum)


def _safe_match(
    template: np.ndarray,
    patch: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    template_float: np.ndarray | None = None,
    binary_semantic: bool = False,
    patch_float: np.ndarray | None = None,
    mask_count: int | None = None,
) -> np.ndarray | None:
    if template.shape[0] < patch.shape[0] or template.shape[1] < patch.shape[1]:
        return None
    patch_f = patch_float if patch_float is not None else (patch.astype(np.float32) / 255.0)
    template_f = template_float if template_float is not None else (template.astype(np.float32) / 255.0)
    if mask_count is None:
        mask_count = cv2.countNonZero(mask) if mask is not None else 0
    if mask is not None and mask_count >= 20:
        if binary_semantic:
            # Corridor and room masks are binary.  The masked normalized
            # correlation below is equivalent to the square root of overlap
            # divided by the observed foreground count.  The mask is the
            # observed binary channel, so both terms outside that mask are
            # zero. This avoids OpenCV's slow masked-template path.
            patch_energy = float(mask_count if mask is patch else cv2.countNonZero(patch))
            overlap = cv2.matchTemplate(template_f, patch_f, cv2.TM_CCORR)
            response = np.sqrt(np.maximum(0.0, overlap) / patch_energy)
            return np.clip(response, 0.0, 1.0).astype(np.float32, copy=False)
        return cv2.matchTemplate(template_f, patch_f, cv2.TM_CCORR_NORMED, mask=mask)
    return cv2.matchTemplate(template_f, patch_f, cv2.TM_CCORR_NORMED)


def _safe_match_in_windows(
    template: np.ndarray,
    patch: np.ndarray,
    windows: list[tuple[int, int, int, int]] | None,
    mask: np.ndarray | None = None,
    *,
    template_float: np.ndarray | None = None,
    sparse: bool = False,
    binary_semantic: bool = False,
) -> ResponseLike | None:
    """Evaluate matchTemplate only inside inclusive response-coordinate windows."""
    if windows is None:
        return _safe_match(
            template,
            patch,
            mask,
            template_float=template_float,
            binary_semantic=binary_semantic,
        )
    response_h = template.shape[0] - patch.shape[0] + 1
    response_w = template.shape[1] - patch.shape[1] + 1
    if response_h <= 0 or response_w <= 0:
        return None
    blocks: list[ResponseBlock] = []
    response = None if sparse else np.zeros((response_h, response_w), dtype=np.float32)
    template_f = template_float if template_float is not None else (template.astype(np.float32) / 255.0)
    patch_energy = None
    mask_count = cv2.countNonZero(mask) if mask is not None else 0
    if binary_semantic and mask is not None and mask_count >= 20:
        patch_energy = float(mask_count if mask is patch else cv2.countNonZero(patch))
    patch_f = patch.astype(np.float32) / 255.0
    correlate = prepare_window_correlation(patch_f, windows) if patch_energy is not None else None
    for x0, y0, x1, y1 in windows:
        template_region = template[y0 : y1 + patch.shape[0], x0 : x1 + patch.shape[1]]
        float_region = template_f[y0 : y1 + patch.shape[0], x0 : x1 + patch.shape[1]]
        if patch_energy is not None:
            local_overlap = (correlate(float_region) if correlate is not None
                             else cv2.matchTemplate(float_region, patch_f, cv2.TM_CCORR))
            local = np.sqrt(np.maximum(0.0, local_overlap) / patch_energy)
            local = np.clip(local, 0.0, 1.0).astype(np.float32, copy=False)
        else:
            local = _safe_match(
                template_region,
                patch,
                mask,
                template_float=float_region,
                binary_semantic=binary_semantic,
                patch_float=patch_f,
                mask_count=mask_count,
            )
        if local is not None:
            local = np.ascontiguousarray(local.astype(np.float32, copy=False))
            if sparse:
                blocks.append(ResponseBlock(int(x0), int(y0), local))
            else:
                assert response is not None
                response[y0 : y1 + 1, x0 : x1 + 1] = local
    return SparseResponse((response_h, response_w), blocks) if sparse else response


def _score_at_response(response: ResponseLike | None, x: int, y: int) -> float:
    if response is None:
        return 0.0
    if isinstance(response, SparseResponse):
        if y < 0 or x < 0 or y >= response.shape[0] or x >= response.shape[1]:
            return 0.0
        for block in response.blocks:
            height, width = block.data.shape[:2]
            if block.x0 <= x < block.x0 + width and block.y0 <= y < block.y0 + height:
                value = float(block.data[y - block.y0, x - block.x0])
                break
        else:
            return 0.0
    else:
        if y < 0 or x < 0 or y >= response.shape[0] or x >= response.shape[1]:
            return 0.0
        value = float(response[y, x])
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _clipped_template_distance(distance: np.ndarray) -> np.ndarray:
    """Reuse the fixed Chamfer field only for owned, read-only template data.

    Writable inputs are recomputed, so direct callers can update their arrays.
    Padding/coarse-template construction publishes its new distance fields as
    immutable. Weak identity checks prevent stale hits after object-id reuse;
    shape/strides/dtype are included, and retained outputs have a byte budget.
    """
    key = (id(distance), distance.shape, distance.strides, distance.dtype.str)
    cacheable = not distance.flags.writeable and distance.flags.owndata
    with _CLIPPED_DISTANCE_CACHE_LOCK:
        entry = _CLIPPED_DISTANCE_CACHE.get(key)
        if cacheable and entry is not None and entry[0]() is distance:
            _CLIPPED_DISTANCE_CACHE.move_to_end(key)
            return entry[1]
        _CLIPPED_DISTANCE_CACHE.pop(key, None)
    clipped = np.clip(distance, 0.0, 30.0).astype(np.float32, copy=False)
    if cacheable and clipped.nbytes <= _CLIPPED_DISTANCE_CACHE_MAX_BYTES:
        clipped.setflags(write=False)
        with _CLIPPED_DISTANCE_CACHE_LOCK:
            _CLIPPED_DISTANCE_CACHE[key] = (weakref.ref(distance), clipped)
            _CLIPPED_DISTANCE_CACHE.move_to_end(key)
            while (len(_CLIPPED_DISTANCE_CACHE) > _CLIPPED_DISTANCE_CACHE_MAX_ENTRIES
                   or sum(value[1].nbytes for value in _CLIPPED_DISTANCE_CACHE.values()) > _CLIPPED_DISTANCE_CACHE_MAX_BYTES):
                _CLIPPED_DISTANCE_CACHE.popitem(last=False)
    return clipped


def _chamfer_response(
    template_distance: np.ndarray,
    unknown_edge: np.ndarray,
    scale: float,
    *,
    windows: list[tuple[int, int, int, int]] | None = None,
    sparse: bool = False,
    clip_single_window: bool = False,
) -> ResponseLike | None:
    """Return a dense Chamfer score so edge evidence participates in candidate generation."""
    scaled_edge = _scale_mask(unknown_edge, scale)
    if template_distance.shape[0] < scaled_edge.shape[0] or template_distance.shape[1] < scaled_edge.shape[1]:
        return None
    edge = (scaled_edge > 0).astype(np.float32)
    edge_count = int(edge.sum())
    if edge_count < 20:
        return None
    clip_locally = clip_single_window and sparse and windows is not None and len(windows) == 1
    clipped_distance = template_distance if clip_locally else _clipped_template_distance(template_distance)
    if windows is None:
        distance_sum = cv2.matchTemplate(clipped_distance, edge, cv2.TM_CCORR)
        mean_distance = np.maximum(0.0, distance_sum / float(edge_count))
        return np.exp(-mean_distance / 8.0).astype(np.float32)
    response_h = clipped_distance.shape[0] - edge.shape[0] + 1
    response_w = clipped_distance.shape[1] - edge.shape[1] + 1
    if response_h <= 0 or response_w <= 0:
        return None
    correlate = prepare_window_correlation(edge, windows)
    if sparse:
        blocks: list[ResponseBlock] = []
        for x0, y0, x1, y1 in windows:
            region = clipped_distance[y0 : y1 + edge.shape[0], x0 : x1 + edge.shape[1]]
            if clip_locally:
                # Clipping is pointwise; only this window plus the patch extent is read.
                region = np.clip(region, 0.0, 30.0).astype(np.float32, copy=False)
            local_sum = correlate(region) if correlate is not None else cv2.matchTemplate(region, edge, cv2.TM_CCORR)
            local_mean = np.maximum(0.0, local_sum / float(edge_count))
            blocks.append(ResponseBlock(int(x0), int(y0), np.exp(-local_mean / 8.0).astype(np.float32)))
        return SparseResponse((response_h, response_w), blocks)
    distance_sum = np.zeros((response_h, response_w), dtype=np.float32)
    for x0, y0, x1, y1 in windows:
        region = clipped_distance[y0 : y1 + edge.shape[0], x0 : x1 + edge.shape[1]]
        distance_sum[y0 : y1 + 1, x0 : x1 + 1] = (
            correlate(region) if correlate is not None else cv2.matchTemplate(region, edge, cv2.TM_CCORR)
        )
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
    """Compare observed corridor/room labels with the template patch."""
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
    """Run bidirectional, orientation-aware Chamfer on one candidate."""
    x, y = top_left
    height, width = valid_interior.shape
    max_distance = max(1.0, float(cfg.get("geometric_review_max_distance", 20.0)))
    trim_ratio = float(cfg.get("geometric_review_trim_ratio", 0.15))
    hit_distance = max(0.5, float(cfg.get("geometric_review_hit_distance", 3.0)))
    forward_values: list[np.ndarray] = []
    reverse_values: list[np.ndarray] = []
    forward_hits = forward_total = reverse_hits = reverse_total = 0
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
    scaled_edge = cv2.bitwise_and(_scale_mask(observation.edge_mask, scale), scaled_valid)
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
    total = (semantic_weight if semantic is not None else 0.0) + (directional_weight if directional is not None else 0.0)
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
    distance_transform.setflags(write=False)
    corridor_mask = pad(template.corridor_mask)
    room_mask = pad(template.room_mask)
    padded = ProcessedTemplate(
        map_id=template.map_id,
        image=pad(template.image),
        corridor_mask=corridor_mask,
        room_mask=room_mask,
        map_mask=pad(template.map_mask),
        edge_mask=edge_mask,
        stair_mask=pad(template.stair_mask),
        distance_transform=distance_transform,
        crop_offset=template.crop_offset,
        raw_path=template.raw_path,
        corridor_float=corridor_mask.astype(np.float32) / 255.0,
        room_float=room_mask.astype(np.float32) / 255.0,
    )
    _PADDED_TEMPLATE_CACHE[cache_key] = padded
    return padded


def _scaled_template_for_coarse(template: ProcessedTemplate, factor: float) -> ProcessedTemplate:
    factor = float(factor)
    if factor >= 0.999:
        return template
    cache_key = (id(template), round(factor, 4))
    cached = _SCALED_TEMPLATE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    def resize_mask(mask: np.ndarray) -> np.ndarray:
        return cv2.resize(
            mask,
            (max(1, int(round(mask.shape[1] * factor))), max(1, int(round(mask.shape[0] * factor)))),
            interpolation=cv2.INTER_NEAREST,
        )

    def resize_image(image: np.ndarray) -> np.ndarray:
        return cv2.resize(
            image,
            (max(1, int(round(image.shape[1] * factor))), max(1, int(round(image.shape[0] * factor)))),
            interpolation=cv2.INTER_AREA,
        )

    edge_mask = resize_mask(template.edge_mask)
    distance_transform = cv2.distanceTransform(cv2.bitwise_not(edge_mask), cv2.DIST_L2, 3)
    distance_transform.setflags(write=False)
    corridor_mask = resize_mask(template.corridor_mask)
    room_mask = resize_mask(template.room_mask)
    scaled = ProcessedTemplate(
        map_id=template.map_id,
        image=resize_image(template.image),
        corridor_mask=corridor_mask,
        room_mask=room_mask,
        map_mask=resize_mask(template.map_mask),
        edge_mask=edge_mask,
        stair_mask=resize_mask(template.stair_mask),
        distance_transform=distance_transform,
        crop_offset=(int(round(template.crop_offset[0] * factor)), int(round(template.crop_offset[1] * factor))),
        raw_path=template.raw_path,
        corridor_float=corridor_mask.astype(np.float32) / 255.0,
        room_float=room_mask.astype(np.float32) / 255.0,
    )
    _SCALED_TEMPLATE_CACHE[cache_key] = scaled
    return scaled


def _top_locations(response: ResponseLike, top_k: int, suppress_radius: int) -> list[tuple[float, tuple[int, int]]]:
    if isinstance(response, SparseResponse):
        locals_by_block = [np.nan_to_num(block.data.copy(), copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0) for block in response.blocks]
        found: list[tuple[float, tuple[int, int]]] = []
        for _ in range(max(top_k * 3, top_k)):
            best_value = -1.0
            best_block_index = -1
            best_local = (0, 0)
            for index, local in enumerate(locals_by_block):
                if local.size == 0:
                    continue
                _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(local)
                if float(max_val) > best_value:
                    best_value = float(max_val)
                    best_block_index = index
                    best_local = (int(max_loc[0]), int(max_loc[1]))
            if best_block_index < 0 or best_value < 0:
                break
            block = response.blocks[best_block_index]
            x = block.x0 + best_local[0]
            y = block.y0 + best_local[1]
            found.append((best_value, (int(x), int(y))))
            radius = max(8, suppress_radius)
            for index, other in enumerate(response.blocks):
                local = locals_by_block[index]
                x0 = max(0, x - radius - other.x0)
                x1 = min(local.shape[1] - 1, x + radius - other.x0)
                y0 = max(0, y - radius - other.y0)
                y1 = min(local.shape[0] - 1, y + radius - other.y0)
                if x0 <= x1 and y0 <= y1:
                    local[y0 : y1 + 1, x0 : x1 + 1] = -1.0
            if len(found) >= top_k:
                break
        return found

    local = np.nan_to_num(response.copy(), copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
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


def _response_window_area(windows: list[tuple[int, int, int, int]]) -> int:
    return int(sum(max(0, x1 - x0 + 1) * max(0, y1 - y0 + 1) for x0, y0, x1, y1 in windows))


def _empty_response(shape: tuple[int, int], windows: list[tuple[int, int, int, int]] | None, *, sparse: bool) -> ResponseLike:
    if sparse and windows is not None:
        return SparseResponse(shape, [ResponseBlock(x0, y0, np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.float32)) for x0, y0, x1, y1 in windows])
    return np.zeros(shape, dtype=np.float32)


def _response_slice(response: ResponseLike, x0: int, y0: int, width: int, height: int) -> np.ndarray:
    if isinstance(response, SparseResponse):
        local = np.zeros((height, width), dtype=np.float32)
        x1 = x0 + width
        y1 = y0 + height
        for block in response.blocks:
            bh, bw = block.data.shape[:2]
            bx1 = block.x0 + bw
            by1 = block.y0 + bh
            ix0 = max(x0, block.x0)
            iy0 = max(y0, block.y0)
            ix1 = min(x1, bx1)
            iy1 = min(y1, by1)
            if ix0 < ix1 and iy0 < iy1:
                local[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = block.data[
                    iy0 - block.y0 : iy1 - block.y0,
                    ix0 - block.x0 : ix1 - block.x0,
                ]
        return local
    return response[y0 : y0 + height, x0 : x0 + width]


def _add_weighted_response_in_place(accumulator: np.ndarray, component: np.ndarray, weight: float) -> None:
    source = component if component.dtype == np.float32 else component.astype(np.float32, copy=False)
    if weight == 1.0:
        cv2.add(accumulator, source, dst=accumulator)
    else:
        cv2.addWeighted(accumulator, 1.0, source, weight, 0.0, dst=accumulator)


def _combine_stage1_responses(
    responses: dict[str, object],
    *,
    response_shape: tuple[int, int],
    channel_names: tuple[str, ...],
    weights: dict[str, float],
    base_total: float,
) -> ResponseLike:
    weighted_channels = [
        (name, float(weights[name] / base_total))
        for name in channel_names
        if responses.get(name) is not None and weights[name] > 0
    ]

    first_sparse = next((item for item in responses.values() if isinstance(item, SparseResponse)), None)
    if isinstance(first_sparse, SparseResponse):
        blocks: list[ResponseBlock] = []
        for block in first_sparse.blocks:
            height, width = block.data.shape[:2]
            combined: np.ndarray | None = None
            for name, weight in weighted_channels:
                component = responses[name]
                response_slice = _response_slice(component, block.x0, block.y0, width, height)  # type: ignore[arg-type]
                if combined is None:
                    combined = response_slice.astype(np.float32, copy=True)
                    if weight != 1.0:
                        combined *= weight
                else:
                    _add_weighted_response_in_place(combined, response_slice, weight)
            if combined is None:
                combined = np.zeros((height, width), dtype=np.float32)
            blocks.append(ResponseBlock(block.x0, block.y0, combined))
        return SparseResponse(response_shape, blocks)

    combined: np.ndarray | None = None
    for name, weight in weighted_channels:
        component = responses[name]
        if combined is None:
            combined = np.asarray(component, dtype=np.float32).copy()
            if weight != 1.0:
                combined *= weight
        else:
            _add_weighted_response_in_place(combined, np.asarray(component), weight)
    if combined is None:
        return np.zeros(response_shape, dtype=np.float32)
    return combined


def _clip_response(response: ResponseLike, min_value: float, max_value: float) -> ResponseLike:
    if isinstance(response, SparseResponse):
        return SparseResponse(
            response.shape,
            [ResponseBlock(block.x0, block.y0, np.clip(block.data, min_value, max_value)) for block in response.blocks],
        )
    return np.clip(response, min_value, max_value)


def _select_geometric_review_seeds(
    seeds: list[tuple[float, float, tuple[int, int], dict[str, object]]],
    *,
    review_count: int,
    spatial_separation: int = 24,
) -> list[tuple[float, float, tuple[int, int], dict[str, object]]]:
    """Keep distinct high-confidence first-stage peaks for review."""
    selected: list[tuple[float, float, tuple[int, int], dict[str, object]]] = []
    for seed in sorted(seeds, key=lambda item: item[0], reverse=True):
        _score, scale, top_left, _responses = seed
        if any(
            abs(scale - old_scale) < 1e-6
            and abs(top_left[0] - old_top_left[0]) + abs(top_left[1] - old_top_left[1]) < spatial_separation
            for _old_score, old_scale, old_top_left, _old_responses in selected
        ):
            continue
        selected.append(seed)
        if len(selected) >= max(1, int(review_count)):
            break
    return selected


def _stage1_margin_from_seeds(
    seeds: list[tuple[float, float, tuple[int, int], dict[str, object]]],
    *,
    spatial_separation: int = 24,
) -> float | None:
    distinct = _select_geometric_review_seeds(
        sorted(seeds, key=lambda item: item[0], reverse=True),
        review_count=2,
        spatial_separation=spatial_separation,
    )
    if len(distinct) < 2:
        return None
    return max(0.0, float(distinct[0][0] - distinct[1][0]))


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


def _allowed_player_point_radii(cfg: dict) -> list[float | None]:
    value = cfg.get("allowed_player_template_radii")
    if not isinstance(value, list):
        return []
    radii: list[float | None] = []
    for item in value:
        if isinstance(item, (int, float)):
            radii.append(float(item))
        else:
            radii.append(None)
    return radii


def _allowed_player_regions(cfg: dict) -> list[tuple[float, float, float, float]]:
    value = cfg.get("allowed_player_template_regions")
    if not isinstance(value, list):
        return []
    regions: list[tuple[float, float, float, float]] = []
    for item in value:
        center: object = None
        width: object = None
        height: object = None
        if isinstance(item, dict):
            center = item.get("center") or item.get("point") or item.get("xy")
            width = item.get("width", item.get("w"))
            height = item.get("height", item.get("h"))
            if center is None and all(key in item for key in ("x", "y", "width", "height")):
                try:
                    width_f = float(item["width"])
                    height_f = float(item["height"])
                    center = [float(item["x"]) + width_f / 2.0, float(item["y"]) + height_f / 2.0]
                    width = width_f
                    height = height_f
                except (TypeError, ValueError):
                    center = None
        elif isinstance(item, list) and len(item) >= 4:
            center = [item[0], item[1]]
            width = item[2]
            height = item[3]
        if (
            isinstance(center, list)
            and len(center) >= 2
            and isinstance(center[0], (int, float))
            and isinstance(center[1], (int, float))
            and isinstance(width, (int, float))
            and isinstance(height, (int, float))
        ):
            regions.append((float(center[0]), float(center[1]), max(1.0, float(width)), max(1.0, float(height))))
    return regions


def _restrict_response_to_player_points(
    response: ResponseLike,
    *,
    player_roi: tuple[float, float] | None,
    scale: float,
    allowed_points: list[tuple[float, float]],
    radius: float,
    allowed_radii: list[float | None] | None = None,
    allowed_regions: list[tuple[float, float, float, float]] | None = None,
) -> ResponseLike:
    if player_roi is None or (not allowed_points and not allowed_regions):
        return response
    radius = max(1.0, float(radius))
    player_x = float(player_roi[0]) * float(scale)
    player_y = float(player_roi[1]) * float(scale)
    if isinstance(response, SparseResponse):
        sparse_blocks: list[ResponseBlock] = []
        for block in response.blocks:
            height, width = block.data.shape[:2]
            restricted = np.full((height, width), -1.0, dtype=block.data.dtype)
            block_x1 = block.x0 + width - 1
            block_y1 = block.y0 + height - 1
            for index, (point_x, point_y) in enumerate(allowed_points):
                point_radius = radius
                if allowed_radii is not None and index < len(allowed_radii) and allowed_radii[index] is not None:
                    point_radius = max(1.0, float(allowed_radii[index]))
                point_radius2 = point_radius * point_radius
                center_x = float(point_x) - player_x
                center_y = float(point_y) - player_y
                x0 = max(block.x0, int(np.floor(center_x - point_radius)))
                x1 = min(block_x1, int(np.ceil(center_x + point_radius)))
                y0 = max(block.y0, int(np.floor(center_y - point_radius)))
                y1 = min(block_y1, int(np.ceil(center_y + point_radius)))
                if x0 > x1 or y0 > y1:
                    continue
                yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
                mask = ((xx - center_x) * (xx - center_x) + (yy - center_y) * (yy - center_y)) <= point_radius2
                patch = restricted[y0 - block.y0 : y1 - block.y0 + 1, x0 - block.x0 : x1 - block.x0 + 1]
                source = block.data[y0 - block.y0 : y1 - block.y0 + 1, x0 - block.x0 : x1 - block.x0 + 1]
                patch[mask] = source[mask]
            for center_x_raw, center_y_raw, region_width, region_height in allowed_regions or []:
                center_x = float(center_x_raw) - player_x
                center_y = float(center_y_raw) - player_y
                half_width = max(0.5, float(region_width) / 2.0)
                half_height = max(0.5, float(region_height) / 2.0)
                x0 = max(block.x0, int(np.floor(center_x - half_width)))
                x1 = min(block_x1, int(np.ceil(center_x + half_width)))
                y0 = max(block.y0, int(np.floor(center_y - half_height)))
                y1 = min(block_y1, int(np.ceil(center_y + half_height)))
                if x0 <= x1 and y0 <= y1:
                    restricted[y0 - block.y0 : y1 - block.y0 + 1, x0 - block.x0 : x1 - block.x0 + 1] = block.data[
                        y0 - block.y0 : y1 - block.y0 + 1,
                        x0 - block.x0 : x1 - block.x0 + 1,
                    ]
            sparse_blocks.append(ResponseBlock(block.x0, block.y0, restricted))
        return SparseResponse(response.shape, sparse_blocks)

    local = np.full(response.shape, -1.0, dtype=response.dtype)
    height, width = response.shape[:2]
    for index, (point_x, point_y) in enumerate(allowed_points):
        point_radius = radius
        if allowed_radii is not None and index < len(allowed_radii) and allowed_radii[index] is not None:
            point_radius = max(1.0, float(allowed_radii[index]))
        point_radius2 = point_radius * point_radius
        center_x = float(point_x) - player_x
        center_y = float(point_y) - player_y
        x0 = max(0, int(np.floor(center_x - point_radius)))
        x1 = min(width - 1, int(np.ceil(center_x + point_radius)))
        y0 = max(0, int(np.floor(center_y - point_radius)))
        y1 = min(height - 1, int(np.ceil(center_y + point_radius)))
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
        mask = ((xx - center_x) * (xx - center_x) + (yy - center_y) * (yy - center_y)) <= point_radius2
        patch = local[y0 : y1 + 1, x0 : x1 + 1]
        source = response[y0 : y1 + 1, x0 : x1 + 1]
        patch[mask] = source[mask]
    for center_x_raw, center_y_raw, region_width, region_height in allowed_regions or []:
        center_x = float(center_x_raw) - player_x
        center_y = float(center_y_raw) - player_y
        half_width = max(0.5, float(region_width) / 2.0)
        half_height = max(0.5, float(region_height) / 2.0)
        x0 = max(0, int(np.floor(center_x - half_width)))
        x1 = min(width - 1, int(np.ceil(center_x + half_width)))
        y0 = max(0, int(np.floor(center_y - half_height)))
        y1 = min(height - 1, int(np.ceil(center_y + half_height)))
        if x0 > x1 or y0 > y1:
            continue
        local[y0 : y1 + 1, x0 : x1 + 1] = response[y0 : y1 + 1, x0 : x1 + 1]
    return local


def _merge_response_windows(
    windows: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    merged: list[tuple[int, int, int, int]] = []
    for candidate in windows:
        x0, y0, x1, y1 = candidate
        changed = True
        while changed:
            changed = False
            remaining: list[tuple[int, int, int, int]] = []
            for old_x0, old_y0, old_x1, old_y1 in merged:
                if x0 <= old_x1 + 1 and old_x0 <= x1 + 1 and y0 <= old_y1 + 1 and old_y0 <= y1 + 1:
                    x0 = min(x0, old_x0)
                    y0 = min(y0, old_y0)
                    x1 = max(x1, old_x1)
                    y1 = max(y1, old_y1)
                    changed = True
                else:
                    remaining.append((old_x0, old_y0, old_x1, old_y1))
            merged = remaining
        merged.append((x0, y0, x1, y1))
    return merged


def _intersect_response_windows(
    first: list[tuple[int, int, int, int]] | None,
    second: list[tuple[int, int, int, int]] | None,
) -> list[tuple[int, int, int, int]] | None:
    if first is None:
        return second
    if second is None:
        return first
    intersections: list[tuple[int, int, int, int]] = []
    for ax0, ay0, ax1, ay1 in first:
        for bx0, by0, bx1, by1 in second:
            x0 = max(ax0, bx0)
            y0 = max(ay0, by0)
            x1 = min(ax1, bx1)
            y1 = min(ay1, by1)
            if x0 <= x1 and y0 <= y1:
                intersections.append((x0, y0, x1, y1))
    return _merge_response_windows(intersections) if intersections else []


def _structure_support_mask(template: ProcessedTemplate, padding: int) -> np.ndarray:
    padding = max(0, int(padding))
    map_id = str(template.map_id)
    cache_key = (id(template.map_mask), map_id, template.map_mask.shape[:2], padding)
    cached = _STRUCTURE_SUPPORT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    support = np.zeros(template.map_mask.shape[:2], dtype=np.uint8)
    if map_id.startswith("nightmare_"):
        ys, xs = np.where(template.map_mask > 0)
        if len(xs) > 0 and len(ys) > 0:
            support[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1] = 255
    else:
        support = np.where(template.map_mask > 0, 255, 0).astype(np.uint8)
    if padding > 0 and not map_id.startswith("nightmare_"):
        distance = cv2.distanceTransform(cv2.bitwise_not(support), cv2.DIST_L2, 3)
        support = np.where(distance <= float(padding), 255, support).astype(np.uint8)
    _STRUCTURE_SUPPORT_CACHE[cache_key] = support
    return support


def _mask_to_tile_windows(mask: np.ndarray, tile_size: int) -> list[tuple[int, int, int, int]]:
    tile_size = max(8, int(tile_size))
    height, width = mask.shape[:2]
    windows: list[tuple[int, int, int, int]] = []
    for y0 in range(0, height, tile_size):
        y1 = min(height, y0 + tile_size) - 1
        run_start: int | None = None
        run_end: int | None = None
        for x0 in range(0, width, tile_size):
            x1 = min(width, x0 + tile_size) - 1
            has_support = cv2.countNonZero(mask[y0 : y1 + 1, x0 : x1 + 1]) > 0
            if has_support:
                if run_start is None:
                    run_start = x0
                run_end = x1
            elif run_start is not None and run_end is not None:
                windows.append((run_start, y0, run_end, y1))
                run_start = None
                run_end = None
        if run_start is not None and run_end is not None:
            windows.append((run_start, y0, run_end, y1))
    return _merge_response_windows(windows)


def _structure_response_windows(
    template: ProcessedTemplate,
    response_shape: tuple[int, int],
    patch_shape: tuple[int, int],
    cfg: dict,
    *,
    player_roi: tuple[float, float] | None = None,
    scale: float = 1.0,
) -> tuple[list[tuple[int, int, int, int]] | None, dict[str, object]]:
    requested = bool(cfg.get("template_structure_response_windows_enabled", False))
    diagnostics: dict[str, object] = {
        "template_structure_window_requested": requested,
        "template_structure_window_applied": False,
        "template_structure_window_rect_count": 0,
        "template_structure_window_area": 0,
        "template_structure_window_coverage_ratio": None,
        "low_resolution_coarse_requested": bool(cfg.get("low_resolution_coarse_enabled", False)),
        "low_resolution_coarse_applied_scales": 0,
        "low_resolution_coarse_factor": None,
        "low_resolution_coarse_review_candidate_count": 0,
        "low_resolution_coarse_review_window_radius_px": None,
        "low_resolution_coarse_review_window_count": 0,
        "low_resolution_coarse_fallback_scales": 0,
        "low_resolution_coarse_candidate_points": [],
        "low_resolution_coarse_min_response_area": int(cfg.get("low_resolution_coarse_min_response_area", 1500000)),
        "low_resolution_coarse_result_fallback_enabled": bool(cfg.get("low_resolution_coarse_result_fallback_enabled", True)),
        "low_resolution_coarse_result_fallback_performed": False,
        "low_resolution_coarse_result_fallback_reason": None,
        "low_resolution_full_match_requested": bool(cfg.get("low_resolution_full_match_enabled", False)),
        "low_resolution_full_match_applied_scales": 0,
        "low_resolution_full_match_factor": None,
        "low_resolution_full_match_candidate_count": 0,
    }
    if not requested:
        return None, diagnostics
    is_nightmare_template = str(template.map_id).startswith("nightmare_")
    diagnostics["template_structure_window_policy"] = (
        "nightmare_bbox" if is_nightmare_template else "non_nightmare_disabled"
    )
    if not is_nightmare_template:
        diagnostics["template_structure_window_disabled_reason"] = "non_nightmare_template"
        return None, diagnostics
    response_h, response_w = response_shape
    patch_h, patch_w = patch_shape
    if response_h <= 0 or response_w <= 0:
        return [], diagnostics
    padding = max(0, int(cfg.get("template_structure_response_window_padding_px", 96)))
    tile_size = max(8, int(cfg.get("template_structure_response_window_tile_px", 64)))
    anchor_source = "patch_center"
    if player_roi is not None:
        center_x = int(round(float(player_roi[0]) * float(scale)))
        center_y = int(round(float(player_roi[1]) * float(scale)))
        anchor_source = "viewport_center"
    else:
        center_x = int(round(patch_w / 2.0))
        center_y = int(round(patch_h / 2.0))
    support = _structure_support_mask(template, padding)
    valid = support[center_y : center_y + response_h, center_x : center_x + response_w]
    if valid.shape[:2] != response_shape:
        return [], diagnostics
    windows = _mask_to_tile_windows(valid, tile_size)
    full_area = max(1, int(response_h) * int(response_w))
    window_area = _response_window_area(windows)
    coverage = window_area / float(full_area)
    max_coverage = float(cfg.get("template_structure_response_window_max_coverage_ratio", 0.98))
    diagnostics.update(
        {
            "template_structure_window_padding_px": padding,
            "template_structure_window_tile_px": tile_size,
            "template_structure_window_anchor_source": anchor_source,
            "template_structure_window_anchor": [int(center_x), int(center_y)],
            "template_structure_window_rect_count": len(windows),
            "template_structure_window_area": int(window_area),
            "template_structure_window_coverage_ratio": float(coverage),
            "template_structure_window_max_coverage_ratio": max_coverage,
        }
    )
    if not windows:
        return [], diagnostics
    if max_coverage > 0 and coverage >= max_coverage:
        diagnostics["template_structure_window_disabled_by_coverage"] = True
        return None, diagnostics
    diagnostics["template_structure_window_applied"] = True
    return windows, diagnostics


def _scale_response_windows(
    windows: list[tuple[int, int, int, int]] | None,
    factor: float,
    response_shape: tuple[int, int],
) -> list[tuple[int, int, int, int]] | None:
    if windows is None:
        return None
    height, width = response_shape
    scaled: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in windows:
        sx0 = max(0, int(np.floor(float(x0) * factor)))
        sy0 = max(0, int(np.floor(float(y0) * factor)))
        sx1 = min(width - 1, int(np.ceil(float(x1) * factor)))
        sy1 = min(height - 1, int(np.ceil(float(y1) * factor)))
        if sx0 <= sx1 and sy0 <= sy1:
            scaled.append((sx0, sy0, sx1, sy1))
    return _merge_response_windows(scaled) if scaled else []


def _review_windows_from_coarse_locations(
    locations: list[tuple[float, tuple[int, int]]],
    factor: float,
    response_shape: tuple[int, int],
    radius: int,
) -> list[tuple[int, int, int, int]]:
    height, width = response_shape
    radius = max(0, int(radius))
    windows: list[tuple[int, int, int, int]] = []
    for _score, (x, y) in locations:
        full_x = int(round(float(x) / max(1e-6, factor)))
        full_y = int(round(float(y) / max(1e-6, factor)))
        x0 = max(0, full_x - radius)
        y0 = max(0, full_y - radius)
        x1 = min(width - 1, full_x + radius)
        y1 = min(height - 1, full_y + radius)
        if x0 <= x1 and y0 <= y1:
            windows.append((x0, y0, x1, y1))
    return _merge_response_windows(windows)


def _allowed_response_windows(
    response_shape: tuple[int, int],
    *,
    player_roi: tuple[float, float] | None,
    scale: float,
    allowed_points: list[tuple[float, float]],
    radius: float,
    allowed_radii: list[float | None] | None = None,
    allowed_regions: list[tuple[float, float, float, float]] | None = None,
    margin: int = 0,
) -> list[tuple[int, int, int, int]] | None:
    """Return response-coordinate bounds enclosing player/viewport-center constraints."""
    if player_roi is None or (not allowed_points and not allowed_regions):
        return None
    height, width = response_shape
    radius = max(1.0, float(radius))
    margin = max(0, int(margin))
    player_x = float(player_roi[0]) * float(scale)
    player_y = float(player_roi[1]) * float(scale)
    windows: list[tuple[int, int, int, int]] = []
    for index, (point_x, point_y) in enumerate(allowed_points):
        point_radius = radius
        if allowed_radii is not None and index < len(allowed_radii) and allowed_radii[index] is not None:
            point_radius = max(1.0, float(allowed_radii[index]))
        center_x = float(point_x) - player_x
        center_y = float(point_y) - player_y
        x0 = max(0, int(np.floor(center_x - point_radius)) - margin)
        x1 = min(width - 1, int(np.ceil(center_x + point_radius)) + margin)
        y0 = max(0, int(np.floor(center_y - point_radius)) - margin)
        y1 = min(height - 1, int(np.ceil(center_y + point_radius)) + margin)
        if x0 <= x1 and y0 <= y1:
            windows.append((x0, y0, x1, y1))
    for center_x_raw, center_y_raw, region_width, region_height in allowed_regions or []:
        center_x = float(center_x_raw) - player_x
        center_y = float(center_y_raw) - player_y
        half_width = max(0.5, float(region_width) / 2.0)
        half_height = max(0.5, float(region_height) / 2.0)
        x0 = max(0, int(np.floor(center_x - half_width)) - margin)
        x1 = min(width - 1, int(np.ceil(center_x + half_width)) + margin)
        y0 = max(0, int(np.floor(center_y - half_height)) - margin)
        y1 = min(height - 1, int(np.ceil(center_y + half_height)) + margin)
        if x0 <= x1 and y0 <= y1:
            windows.append((x0, y0, x1, y1))
    if not windows:
        return []
    return _merge_response_windows(windows)


def _candidate_seed_response(
    template: ProcessedTemplate,
    obs: SegmentationResult,
    scale: float,
    *,
    scaled_corridor: np.ndarray | None = None,
    scaled_room: np.ndarray | None = None,
    scaled_edge: np.ndarray | None = None,
    parallel_channels: bool = True,
    stair_seed_weight: float = 0.0,
    stair_min_score: float = 0.0,
    scaled_stairs: np.ndarray | None = None,
    response_windows: list[tuple[int, int, int, int]] | None = None,
    sparse_response: bool = False,
    semantic_match_min_component_area: int = 200,
    stage1_semantic_channels_enabled: bool = True,
    binary_semantic_match_enabled: bool = True,
    semantic_channel_eligibility: tuple[bool, bool] | None = None,
    clip_single_window: bool = False,
) -> tuple[ResponseLike | None, dict[str, object]]:
    if stage1_semantic_channels_enabled and scaled_corridor is None:
        scaled_corridor = _scale_mask(obs.corridor_mask, scale)
    if stage1_semantic_channels_enabled and scaled_room is None:
        scaled_room = _scale_mask(obs.room_mask, scale)
    if scaled_edge is None:
        scaled_edge = _scale_mask(obs.edge_mask, scale)
    # 只用当前已观测到的语义结构作为 match mask，避免迷雾/背景参与匹配。
    jobs = {}
    # Check the original cropped ROI masks before scaling. Otherwise a tiny
    # noise island can cross the post-scale pixel threshold and create a
    # spurious semantic response.
    if semantic_channel_eligibility is None:
        semantic_channel_eligibility = (
            stage1_semantic_channels_enabled and _has_matchable_component(obs.corridor_mask, semantic_match_min_component_area),
            stage1_semantic_channels_enabled and _has_matchable_component(obs.room_mask, semantic_match_min_component_area),
        )
    corridor_enabled = stage1_semantic_channels_enabled and semantic_channel_eligibility[0]
    room_enabled = stage1_semantic_channels_enabled and semantic_channel_eligibility[1]
    if corridor_enabled and scaled_corridor is not None:
        jobs["corridor"] = lambda: _safe_match_in_windows(
            template.corridor_mask,
            scaled_corridor,
            response_windows,
            scaled_corridor,
            template_float=template.corridor_float,
            sparse=sparse_response,
            binary_semantic=binary_semantic_match_enabled,
        )
    if room_enabled and scaled_room is not None:
        jobs["room"] = lambda: _safe_match_in_windows(
            template.room_mask,
            scaled_room,
            response_windows,
            scaled_room,
            template_float=template.room_float,
            sparse=sparse_response,
            binary_semantic=binary_semantic_match_enabled,
        )
    jobs["edge"] = lambda: _chamfer_response(
        template.distance_transform,
        scaled_edge,
        1.0,
        windows=response_windows,
        sparse=sparse_response,
        clip_single_window=clip_single_window,
    )
    if parallel_channels and len(jobs) > 1:
        futures = {name: _MATCH_CHANNEL_EXECUTOR.submit(job) for name, job in jobs.items()}
        matched = {name: future.result() for name, future in futures.items()}
    else:
        matched = {name: job() for name, job in jobs.items()}
    stair_resp = None
    if stair_seed_weight > 0 and cv2.countNonZero(obs.stair_mask) >= 12:
        if scaled_stairs is None:
            scaled_stairs = _scale_mask(obs.stair_mask, scale)
        stair_resp = _safe_match(template.stair_mask, scaled_stairs)
    patch_h, patch_w = scaled_edge.shape
    response_h = template.map_mask.shape[0] - patch_h + 1
    response_w = template.map_mask.shape[1] - patch_w + 1
    if response_h <= 0 or response_w <= 0:
        return None, {}
    # Candidate ranking is assembled later from the configured fixed weights.
    # This array supplies only the response shape; absent semantic channels do
    # not transfer their weight to the channel that happened to be detected.
    seed = _empty_response((response_h, response_w), response_windows, sparse=sparse_response)
    if stair_resp is not None:
        weight = max(0.0, min(0.35, float(stair_seed_weight)))
        # A staircase can be outside the current map viewport. It is positive
        # evidence when present, but its absence must not suppress a good map match.
        stair_evidence = np.maximum(0.0, stair_resp - float(stair_min_score))
        if isinstance(seed, SparseResponse):
            seed = SparseResponse(
                seed.shape,
                [
                    ResponseBlock(
                        block.x0,
                        block.y0,
                        np.minimum(
                            1.0,
                            block.data + weight * _response_slice(stair_evidence, block.x0, block.y0, block.data.shape[1], block.data.shape[0]),
                        ),
                    )
                    for block in seed.blocks
                ],
            )
        else:
            seed = np.minimum(1.0, seed + weight * stair_evidence)
    return seed, {
        "corridor": matched.get("corridor"),
        "room": matched.get("room"),
        "edge": matched.get("edge"),
        "stairs": stair_resp,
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


def _candidate_touches_window_border(
    candidate: MatchCandidate,
    *,
    windows_by_scale: list[tuple[float, list[tuple[int, int, int, int]]]],
    candidate_border_padding: int,
    margin: int,
) -> bool:
    x = int(round(candidate.top_left[0] + candidate_border_padding))
    y = int(round(candidate.top_left[1] + candidate_border_padding))
    margin = max(0, int(margin))
    for scale, windows in windows_by_scale:
        if abs(float(candidate.scale) - float(scale)) > 1e-6:
            continue
        for x0, y0, x1, y1 in windows:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return x <= x0 + margin or x >= x1 - margin or y <= y0 + margin or y >= y1 - margin
    return False


def _pre_match_window_fallback_reason(
    result: LocalizationResult,
    cfg: dict,
    *,
    windows_by_scale: list[tuple[float, list[tuple[int, int, int, int]]]],
    candidate_border_padding: int,
) -> str | None:
    diagnostics = result.match_diagnostics
    if not diagnostics.get("pre_match_window_applied"):
        return None
    if result.best_position is None or result.best_scale is None or not result.top_k_candidates:
        return "no_candidate"
    minimum_score = float(cfg.get("pre_match_window_fallback_min_score", 0.10))
    if result.top_k_candidates[0].score < minimum_score:
        return "low_score"
    minimum_confidence = float(cfg.get("pre_match_window_fallback_min_confidence", cfg.get("confidence_threshold", 0.08)))
    if minimum_confidence > 0 and result.confidence < minimum_confidence:
        return "low_confidence"
    border_margin = int(cfg.get("pre_match_window_fallback_border_margin_px", 3))
    if border_margin >= 0 and _candidate_touches_window_border(
        result.top_k_candidates[0],
        windows_by_scale=windows_by_scale,
        candidate_border_padding=candidate_border_padding,
        margin=border_margin,
    ):
        return "window_border"
    return None


def _low_resolution_coarse_fallback_reason(result: LocalizationResult, cfg: dict, top_k: int) -> str | None:
    diagnostics = result.match_diagnostics
    if int(diagnostics.get("low_resolution_coarse_applied_scales", 0)) <= 0:
        return None
    if result.best_position is None or result.best_scale is None:
        return "no_candidate"
    minimum_review_candidates = min(max(1, int(top_k)), 2)
    if len(result.top_k_candidates) < minimum_review_candidates:
        return "insufficient_review_candidates"
    minimum_score = float(cfg.get("low_resolution_coarse_fallback_min_score", 0.10))
    if result.top_k_candidates[0].score < minimum_score:
        return "low_score"
    minimum_confidence = float(
        cfg.get(
            "low_resolution_coarse_fallback_min_confidence",
            cfg.get("confidence_threshold", 0.08),
        )
    )
    if minimum_confidence > 0 and result.confidence < minimum_confidence:
        return "low_confidence"
    return None


def match_single_frame_affine(
    *,
    template: ProcessedTemplate,
    observation: SegmentationResult,
    cfg: dict,
    affine_matrix: np.ndarray,
    player_roi: tuple[float, float] | None,
) -> LocalizationResult:
    """Evaluate a segmentation at a calibrated ROI-to-template affine.

    The matrix is already composed for the cropped observation and the
    processed-template coordinate system.  This path intentionally has no
    scale hypotheses or positional response map: the manual calibration is
    the mapping decision, while the normal stage-1 weights and sparse
    geometric review still score that fixed placement.
    """
    matrix = np.asarray(affine_matrix, dtype=np.float32)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError("invalid ROI-to-template affine matrix")
    template_shape = template.map_mask.shape[:2]
    warped_valid = _warp_mask_to_template(observation.map_mask, matrix, template_shape)
    warped_corridor = _warp_mask_to_template(observation.corridor_mask, matrix, template_shape)
    warped_room = _warp_mask_to_template(observation.room_mask, matrix, template_shape)
    warped_edge = _warp_mask_to_template(observation.edge_mask, matrix, template_shape)
    warped_stairs = _warp_mask_to_template(observation.stair_mask, matrix, template_shape)

    weights = {
        "corridor": float(cfg.get("corridor_weight", 0.30)),
        "room": float(cfg.get("room_weight", 0.30)),
        "edge": float(cfg.get("edge_weight", 0.40)),
        "stairs": float(cfg.get("stair_weight", 0.0)),
    }
    semantic_enabled = bool(cfg.get("stage1_semantic_channels_enabled", True))
    channel_names = ("corridor", "room", "edge") if semantic_enabled else ("edge",)
    base_total = max(1e-6, sum(max(0.0, weights[name]) for name in channel_names))
    corridor_score = _affine_channel_score(template.corridor_mask, warped_corridor, warped_valid) if semantic_enabled else 0.0
    room_score = _affine_channel_score(template.room_mask, warped_room, warped_valid) if semantic_enabled else 0.0
    edge_score = _affine_edge_score(template.distance_transform, warped_edge, warped_valid)
    stair_score = _affine_channel_score(template.stair_mask, warped_stairs, warped_valid) if weights["stairs"] > 0 else 0.0
    stage1_score = (
        weights["corridor"] * corridor_score
        + weights["room"] * room_score
        + weights["edge"] * edge_score
    ) / base_total
    if weights["stairs"] > 0:
        stair_min_score = max(0.0, min(0.95, float(cfg.get("stair_min_score", 0.10))))
        stage1_score += weights["stairs"] * max(0.0, stair_score - stair_min_score) / max(1e-6, 1.0 - stair_min_score)
    stage1_score = float(max(0.0, min(1.0, stage1_score)))

    review_score = None
    semantic_consistency = None
    semantic_extra_structure_rate = None
    directional_chamfer_score = None
    edge_precision = None
    edge_recall = None
    review_applied = bool(cfg.get("geometric_review_enabled", False))
    if review_applied:
        (
            review_score,
            semantic_consistency,
            semantic_extra_structure_rate,
            directional_chamfer_score,
            edge_precision,
            edge_recall,
        ) = _affine_semantic_review(
            template,
            warped_corridor,
            warped_room,
            warped_edge,
            warped_valid,
            cfg,
        )
    strength = max(0.0, min(1.0, float(cfg.get("geometric_review_strength", 0.50))))
    score = stage1_score if review_score is None else (1.0 - strength) * stage1_score + strength * review_score
    candidate = MatchCandidate(
        top_left=(0, 0),
        scale=1.0,
        score=float(score),
        corridor_score=float(corridor_score),
        room_score=float(room_score),
        edge_score=float(edge_score),
        stair_score=float(stair_score),
        semantic_consistency=semantic_consistency,
        semantic_extra_structure_rate=semantic_extra_structure_rate,
        directional_chamfer_score=directional_chamfer_score,
        edge_precision=edge_precision,
        edge_recall=edge_recall,
        review_score=review_score,
        stage1_score=float(stage1_score),
    )
    player_template = None
    player_template_crop = None
    if player_roi is not None:
        point = np.asarray([[player_roi]], dtype=np.float32)
        mapped = cv2.transform(point, matrix)[0, 0]
        player_template_crop = (float(mapped[0]), float(mapped[1]))
        player_template = (
            float(mapped[0] + template.crop_offset[0]),
            float(mapped[1] + template.crop_offset[1]),
        )
    diagnostics = {
        "mapping_mode": "affine",
        "affine_matrix_processed_template": matrix.tolist(),
        "affine_valid_pixels": int(cv2.countNonZero(warped_valid)),
        "affine_warped_edge_pixels": int(cv2.countNonZero(warped_edge)),
        "geometric_review_requested": bool(cfg.get("geometric_review_enabled", False)),
        "geometric_review_applied": bool(review_score is not None),
        "scale_search_bypassed": True,
    }
    return LocalizationResult(
        template.map_id,
        (0, 0),
        1.0,
        float(max(0.0, score)),
        bool(score < float(cfg.get("confidence_threshold", 0.08))),
        [candidate],
        player_roi,
        player_template,
        player_template_crop,
        observation.map_mask.shape,
        geometric_review_applied=bool(review_score is not None),
        geometric_review_stage1_margin=None,
        match_diagnostics=diagnostics,
        debug_candidates=[candidate],
    )


def _prepare_observation_masks(observation, masks, names, scale, semantic_minimum,
                               semantic_enabled, eligibility, cache):
    # Only the observation is shared. Template channels, scores, and search
    # windows are always map-specific. Verify the final masks after cleanup.
    key = (tuple(names), scale, semantic_minimum, semantic_enabled)
    entry = cache.get(key) if cache is not None else None
    if entry is not None:
        previous, scaled, previous_eligibility = entry
        if all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(previous, masks)):
            return scaled, previous_eligibility, True
    if eligibility is None:
        eligibility = (
            semantic_enabled and _has_matchable_component(observation.corridor_mask, semantic_minimum),
            semantic_enabled and _has_matchable_component(observation.room_mask, semantic_minimum),
        )
    scaled = dict(zip(names, _scale_masks(masks, scale)))
    if cache is not None:
        cache[key] = (tuple(mask.copy() for mask in masks), scaled, eligibility)
    return scaled, eligibility, False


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
    geometric_review_enabled = bool(cfg.get("geometric_review_enabled", False))
    review_skip_margin = max(0.0, float(cfg.get("geometric_review_skip_if_stage1_margin_at_least", 0.0)))
    configured_review_count = int(cfg.get("geometric_review_candidate_count", top_k))
    geometric_review_candidate_count = (
        max(top_k, configured_review_count) if configured_review_count > 0 else None
    )
    geometric_review_strength = max(0.0, min(1.0, float(cfg.get("geometric_review_strength", 0.50))))
    matching_template = _pad_template_for_matching(template, candidate_border_padding)
    is_nightmare_template = str(template.map_id).startswith("nightmare_")
    pre_match_windows_requested = bool(cfg.get("pre_match_search_windows_enabled", True))
    # Windowed pre-match is now a nightmare-only optimization.  Difficulty
    # layouts keep the previous full-response path, while nightmare layouts
    # trust transition/TP/side-door constraints whenever localize_frame keeps
    # them after the sparse-component gate.
    pre_match_windows_enabled = pre_match_windows_requested and is_nightmare_template
    sparse_response_enabled = bool(cfg.get("pre_match_sparse_response_enabled", True))
    window_margin = max(0, int(cfg.get("pre_match_window_margin_px", 12)))
    configured_max_window_coverage_ratio = float(cfg.get("pre_match_window_max_coverage_ratio", 0.35))
    max_window_coverage_ratio = 0.0 if is_nightmare_template else configured_max_window_coverage_ratio
    pre_match_window_fallback_enabled = bool(cfg.get("pre_match_window_fallback_enabled", True)) and not is_nightmare_template
    window_diagnostics: dict[str, object] = {
        "geometric_review_requested": geometric_review_enabled,
        "geometric_review_applied": False,
        "pre_match_search_windows_requested": pre_match_windows_requested,
        "pre_match_search_windows_enabled": pre_match_windows_enabled,
        "pre_match_window_policy": "nightmare_forced" if is_nightmare_template else "non_nightmare_disabled",
        "pre_match_sparse_response_enabled": sparse_response_enabled,
        "pre_match_window_margin_px": window_margin,
        "pre_match_window_configured_max_coverage_ratio": configured_max_window_coverage_ratio,
        "pre_match_window_max_coverage_ratio": max_window_coverage_ratio,
        "pre_match_window_applied": False,
        "pre_match_window_scales": 0,
        "pre_match_window_empty_scales": 0,
        "pre_match_window_disabled_by_coverage_scales": 0,
        "pre_match_sparse_response_scales": 0,
        "pre_match_window_total_area": 0,
        "pre_match_full_response_total_area": 0,
        "pre_match_window_coverage_ratio": None,
        "pre_match_match_template_ms": 0.0,
        "pre_match_response_postprocess_ms": 0.0,
        "pre_match_stage1_seed_count": 0,
        "pre_match_debug_candidate_count": 0,
        "pre_match_unique_candidate_count": 0,
        "pre_match_window_fallback_enabled": pre_match_window_fallback_enabled,
        "pre_match_window_fallback_performed": False,
        "pre_match_window_fallback_reason": None,
        "template_structure_window_requested": bool(cfg.get("template_structure_response_windows_enabled", False)),
        "template_structure_window_applied": False,
        "template_structure_window_scales": 0,
        "template_structure_window_rect_count": 0,
            "template_structure_window_area": 0,
            "template_structure_window_coverage_ratio": None,
            "low_resolution_coarse_requested": bool(cfg.get("low_resolution_coarse_enabled", False)),
            "low_resolution_coarse_applied_scales": 0,
            "low_resolution_coarse_factor": None,
            "low_resolution_coarse_review_candidate_count": 0,
            "low_resolution_coarse_review_window_radius_px": None,
            "low_resolution_coarse_review_window_count": 0,
            "low_resolution_coarse_fallback_scales": 0,
            "low_resolution_coarse_candidate_points": [],
            "low_resolution_coarse_min_response_area": int(cfg.get("low_resolution_coarse_min_response_area", 1500000)),
        }
    windows_by_scale: list[tuple[float, list[tuple[int, int, int, int]]]] = []
    weights = {
        "corridor": float(cfg.get("corridor_weight", 0.30)),
        "room": float(cfg.get("room_weight", 0.30)),
        "edge": float(cfg.get("edge_weight", 0.40)),
        "stairs": float(cfg.get("stair_weight", 0.0)),
    }
    stage1_semantic_channels_enabled = bool(cfg.get("stage1_semantic_channels_enabled", True))
    window_diagnostics["stage1_semantic_channels_enabled"] = stage1_semantic_channels_enabled
    stage1_channel_names = (
        ("corridor", "room", "edge")
        if stage1_semantic_channels_enabled
        else ("edge",)
    )
    # Keep configured weights fixed for every observation. Missing evidence
    # contributes zero instead of redistributing its weight to another channel.
    base_total = max(1e-6, sum(max(0.0, weights[name]) for name in stage1_channel_names))
    stair_min_score = max(0.0, min(0.95, float(cfg.get("stair_min_score", 0.10))))
    scales = _configured_scales(cfg)
    allowed_points = _allowed_player_points(cfg)
    allowed_radii = _allowed_player_point_radii(cfg)
    allowed_regions = _allowed_player_regions(cfg)
    # Bindings are stored in full-template coordinates. Match responses use the
    # processed template crop, so shift the allowed centers into that space.
    crop_x, crop_y = template.crop_offset
    allowed_points = [
        (x - float(crop_x) + candidate_border_padding, y - float(crop_y) + candidate_border_padding)
        for x, y in allowed_points
    ]
    allowed_regions = [
        (
            x - float(crop_x) + candidate_border_padding,
            y - float(crop_y) + candidate_border_padding,
            region_width,
            region_height,
        )
        for x, y, region_width, region_height in allowed_regions
    ]
    allowed_radius = float(cfg.get("allowed_player_template_radius", 160.0))
    seeds: list[tuple[float, float, tuple[int, int], dict[str, object]]] = []
    # Eligibility is defined on the original observation, independent of scale
    # or search window. Keep it local to this invocation; never reuse it for a
    # later frame or a different component threshold.
    semantic_minimum = max(1, int(cfg.get("semantic_match_min_component_area", 200)))
    semantic_channel_eligibility = None
    for scale in scales:
        scale_value = float(scale)
        if stage1_semantic_channels_enabled:
            mask_names = ["corridor", "room", "edge"]
            masks = [observation.corridor_mask, observation.room_mask, observation.edge_mask]
        else:
            mask_names = ["edge"]
            masks = [observation.edge_mask]
        if weights["stairs"] > 0:
            mask_names.append("stairs")
            masks.append(observation.stair_mask)
        # Same dimensions passed to cv2.resize in _scale_masks. Determine the
        # legal window before doing any pixel work.
        scaled_height, scaled_width = (max(1, int(round(n * scale_value))) for n in observation.edge_mask.shape)
        response_shape = (
            matching_template.map_mask.shape[0] - scaled_height + 1,
            matching_template.map_mask.shape[1] - scaled_width + 1,
        )
        full_area = max(0, int(response_shape[0])) * max(0, int(response_shape[1]))
        window_diagnostics["pre_match_full_response_total_area"] = int(window_diagnostics["pre_match_full_response_total_area"]) + full_area
        response_windows = None
        sparse_response = False
        explicit_window = cfg.get("translation_search_window")
        temporal_window = explicit_window if explicit_window is not None else cfg.get("temporal_alignment_window")
        if isinstance(temporal_window, dict) and response_shape[0] > 0 and response_shape[1] > 0:
            predicted = temporal_window.get("predicted_top_left")
            if isinstance(predicted, (list, tuple)) and len(predicted) >= 2:
                radius = max(1, int(temporal_window.get("radius_px", 36)))
                center_x = int(round(float(predicted[0]) + candidate_border_padding))
                center_y = int(round(float(predicted[1]) + candidate_border_padding))
                response_windows = [
                    (
                        max(0, center_x - radius),
                        max(0, center_y - radius),
                        min(response_shape[1] - 1, center_x + radius),
                        min(response_shape[0] - 1, center_y + radius),
                    )
                ]
                response_windows = [window for window in response_windows if window[0] <= window[2] and window[1] <= window[3]]
                sparse_response = bool(cfg.get("pre_match_sparse_response_enabled", True))
                window_key = "translation_search_window" if explicit_window is not None else "temporal_alignment_window"
                window_diagnostics[window_key + "_applied"] = bool(response_windows)
                window_diagnostics[window_key] = response_windows
        if pre_match_windows_enabled and response_shape[0] > 0 and response_shape[1] > 0:
            allowed_response_windows = _allowed_response_windows(
                response_shape,
                player_roi=player_roi,
                scale=scale_value,
                allowed_points=allowed_points,
                radius=allowed_radius,
                allowed_radii=allowed_radii,
                allowed_regions=allowed_regions,
                margin=window_margin,
            )
            response_windows = _intersect_response_windows(response_windows, allowed_response_windows)
            if response_windows is not None:
                if not response_windows:
                    window_diagnostics["pre_match_window_empty_scales"] = int(window_diagnostics["pre_match_window_empty_scales"]) + 1
                else:
                    window_area = _response_window_area(response_windows)
                    coverage = window_area / max(1.0, float(full_area))
                    if max_window_coverage_ratio > 0 and coverage > max_window_coverage_ratio:
                        window_diagnostics["pre_match_window_disabled_by_coverage_scales"] = int(window_diagnostics["pre_match_window_disabled_by_coverage_scales"]) + 1
                        response_windows = None
                    else:
                        window_diagnostics["pre_match_window_applied"] = True
                        window_diagnostics["pre_match_window_scales"] = int(window_diagnostics["pre_match_window_scales"]) + 1
                        window_diagnostics["pre_match_window_total_area"] = int(window_diagnostics["pre_match_window_total_area"]) + window_area
                        windows_by_scale.append((scale_value, response_windows))
                        sparse_response = sparse_response_enabled
                        if sparse_response:
                            window_diagnostics["pre_match_sparse_response_scales"] = int(window_diagnostics["pre_match_sparse_response_scales"]) + 1
        if pre_match_windows_enabled and response_shape[0] > 0 and response_shape[1] > 0:
            structure_windows, structure_diagnostics = _structure_response_windows(
                matching_template,
                response_shape,
                (scaled_height, scaled_width),
                cfg,
                player_roi=player_roi,
                scale=scale_value,
            )
            window_diagnostics.update(structure_diagnostics)
            if structure_windows is not None:
                response_windows = _intersect_response_windows(response_windows, structure_windows)
                if response_windows is not None:
                    if not response_windows:
                        window_diagnostics["pre_match_window_empty_scales"] = int(window_diagnostics["pre_match_window_empty_scales"]) + 1
                    else:
                        window_area = _response_window_area(response_windows)
                        window_diagnostics["pre_match_window_applied"] = True
                        window_diagnostics["pre_match_window_scales"] = int(window_diagnostics["pre_match_window_scales"]) + 1
                        window_diagnostics["pre_match_window_total_area"] = int(window_diagnostics["pre_match_window_total_area"]) + window_area
                        window_diagnostics["template_structure_window_applied"] = True
                        window_diagnostics["template_structure_window_scales"] = int(window_diagnostics["template_structure_window_scales"]) + 1
                        window_diagnostics["template_structure_window_rect_count"] = int(window_diagnostics["template_structure_window_rect_count"]) + len(response_windows)
                        window_diagnostics["template_structure_window_area"] = int(window_diagnostics["template_structure_window_area"]) + window_area
                        windows_by_scale.append((scale_value, response_windows))
                        sparse_response = sparse_response_enabled
                        if sparse_response:
                            window_diagnostics["pre_match_sparse_response_scales"] = int(window_diagnostics["pre_match_sparse_response_scales"]) + 1
        effective_response_windows = response_windows
        if explicit_window is not None and (full_area == 0 or effective_response_windows == []):
            window_diagnostics["translation_empty_scales_skipped"] = int(window_diagnostics.get("translation_empty_scales_skipped", 0)) + 1
            continue
        scaled_masks, semantic_channel_eligibility, reused = _prepare_observation_masks(
            observation, masks, mask_names, scale_value, semantic_minimum,
            stage1_semantic_channels_enabled, semantic_channel_eligibility,
            cfg.get("_translation_mask_cache") if explicit_window is not None else None,
        )
        if explicit_window is not None:
            window_diagnostics["translation_observation_masks_reused"] = reused
        low_resolution_applied = False
        low_resolution_full_match = bool(cfg.get("low_resolution_full_match_enabled", False)) and is_nightmare_template
        match_started = time.perf_counter()
        if low_resolution_full_match and response_shape[0] > 0 and response_shape[1] > 0:
            low_factor = max(0.20, min(0.90, float(cfg.get("low_resolution_full_match_factor", cfg.get("low_resolution_coarse_factor", 0.5)))))
            window_diagnostics["low_resolution_full_match_factor"] = low_factor
            low_template = _scaled_template_for_coarse(matching_template, low_factor)
            low_scale_value = scale_value * low_factor
            low_scaled_masks = dict(zip(mask_names, _scale_masks(masks, low_scale_value)))
            low_height, low_width = low_scaled_masks["edge"].shape
            low_response_shape = (
                low_template.map_mask.shape[0] - low_height + 1,
                low_template.map_mask.shape[1] - low_width + 1,
            )
            if low_response_shape[0] > 0 and low_response_shape[1] > 0:
                low_windows = _scale_response_windows(response_windows, low_factor, low_response_shape)
                low_seed, low_responses = _candidate_seed_response(
                    low_template,
                    observation,
                    low_scale_value,
                    scaled_corridor=low_scaled_masks.get("corridor"),
                    scaled_room=low_scaled_masks.get("room"),
                    scaled_edge=low_scaled_masks["edge"],
                    parallel_channels=bool(cfg.get("parallel_match_channels_enabled", True)),
                    stair_seed_weight=weights["stairs"],
                    stair_min_score=stair_min_score,
                    scaled_stairs=low_scaled_masks.get("stairs"),
                    response_windows=low_windows,
                    sparse_response=sparse_response_enabled if low_windows is not None else False,
                    semantic_match_min_component_area=max(
                        1,
                        int(cfg.get("semantic_match_min_component_area", 200)),
                    ),
                    stage1_semantic_channels_enabled=stage1_semantic_channels_enabled,
                    binary_semantic_match_enabled=bool(cfg.get("binary_semantic_match_enabled", True)),
                    semantic_channel_eligibility=semantic_channel_eligibility,
                )
                window_diagnostics["pre_match_match_template_ms"] = float(window_diagnostics["pre_match_match_template_ms"]) + (time.perf_counter() - match_started) * 1000.0
                if low_seed is not None:
                    postprocess_started = time.perf_counter()
                    low_combined = _combine_stage1_responses(
                        low_responses,
                        response_shape=low_seed.shape if isinstance(low_seed, SparseResponse) else low_seed.shape[:2],
                        channel_names=stage1_channel_names,
                        weights=weights,
                        base_total=base_total,
                    )
                    stair_response = low_responses.get("stairs")
                    if stair_response is not None and weights["stairs"] > 0:
                        stair_evidence = np.maximum(0.0, stair_response - stair_min_score) / max(1e-6, 1.0 - stair_min_score)
                        if isinstance(low_combined, SparseResponse):
                            low_combined = SparseResponse(
                                low_combined.shape,
                                [
                                    ResponseBlock(
                                        block.x0,
                                        block.y0,
                                        block.data + float(weights["stairs"]) * _response_slice(stair_evidence, block.x0, block.y0, block.data.shape[1], block.data.shape[0]),
                                    )
                                    for block in low_combined.blocks
                                ],
                            )
                        else:
                            low_combined += float(weights["stairs"]) * stair_evidence  # type: ignore[operator]
                    low_combined = _clip_response(low_combined, 0.0, 1.0)
                    low_allowed_points = [(x * low_factor, y * low_factor) for x, y in allowed_points]
                    low_allowed_regions = [
                        (x * low_factor, y * low_factor, w * low_factor, h * low_factor)
                        for x, y, w, h in allowed_regions
                    ]
                    low_combined = _restrict_response_to_player_points(
                        low_combined,
                        player_roi=player_roi,
                        scale=low_scale_value,
                        allowed_points=low_allowed_points,
                        radius=allowed_radius * low_factor,
                        allowed_radii=([r * low_factor if r is not None else None for r in allowed_radii] if allowed_radii is not None else None),
                        allowed_regions=low_allowed_regions,
                    )
                    low_patch_w = int(round(observation.map_mask.shape[1] * low_scale_value))
                    low_patch_h = int(round(observation.map_mask.shape[0] * low_scale_value))
                    low_suppress = max(6, min(low_patch_w, low_patch_h) // 6)
                    low_responses["combined"] = low_combined
                    low_responses["_low_resolution_full_factor"] = low_factor
                    low_responses["_low_resolution_full"] = True
                    low_locations = _top_locations(low_combined, candidate_pool_size, low_suppress)
                    for seed_score, loc in low_locations:
                        seeds.append((seed_score, scale_value, loc, low_responses))
                    window_diagnostics["low_resolution_full_match_applied_scales"] = int(window_diagnostics["low_resolution_full_match_applied_scales"]) + 1
                    window_diagnostics["low_resolution_full_match_candidate_count"] = int(window_diagnostics["low_resolution_full_match_candidate_count"]) + len(low_locations)
                    window_diagnostics["pre_match_response_postprocess_ms"] = float(window_diagnostics["pre_match_response_postprocess_ms"]) + (time.perf_counter() - postprocess_started) * 1000.0
                continue
        low_resolution_requested = (
            bool(cfg.get("low_resolution_coarse_enabled", False))
            and is_nightmare_template
            and not low_resolution_full_match
            and response_shape[0] > 0
            and response_shape[1] > 0
            and full_area >= int(cfg.get("low_resolution_coarse_min_response_area", 1500000))
        )
        if low_resolution_requested:
            coarse_factor = max(0.20, min(0.90, float(cfg.get("low_resolution_coarse_factor", 0.5))))
            review_count = max(1, int(cfg.get("low_resolution_coarse_review_candidate_count", 8)))
            review_radius = max(0, int(cfg.get("low_resolution_coarse_review_radius_px", 8)))
            window_diagnostics["low_resolution_coarse_factor"] = coarse_factor
            window_diagnostics["low_resolution_coarse_review_candidate_count"] = review_count
            window_diagnostics["low_resolution_coarse_review_window_radius_px"] = review_radius
            coarse_scale_value = scale_value * coarse_factor
            coarse_template = _scaled_template_for_coarse(matching_template, coarse_factor)
            coarse_scaled_masks = dict(zip(mask_names, _scale_masks(masks, coarse_scale_value)))
            coarse_height, coarse_width = coarse_scaled_masks["edge"].shape
            coarse_response_shape = (
                coarse_template.map_mask.shape[0] - coarse_height + 1,
                coarse_template.map_mask.shape[1] - coarse_width + 1,
            )
            if coarse_response_shape[0] > 0 and coarse_response_shape[1] > 0:
                coarse_windows = _scale_response_windows(response_windows, coarse_factor, coarse_response_shape)
                coarse_seed, coarse_responses = _candidate_seed_response(
                    coarse_template,
                    observation,
                    coarse_scale_value,
                    scaled_corridor=coarse_scaled_masks.get("corridor"),
                    scaled_room=coarse_scaled_masks.get("room"),
                    scaled_edge=coarse_scaled_masks["edge"],
                    parallel_channels=bool(cfg.get("parallel_match_channels_enabled", True)),
                    stair_seed_weight=weights["stairs"],
                    stair_min_score=stair_min_score,
                    scaled_stairs=coarse_scaled_masks.get("stairs"),
                    response_windows=coarse_windows,
                    sparse_response=sparse_response_enabled if coarse_windows is not None else False,
                    semantic_match_min_component_area=max(
                        1,
                        int(cfg.get("semantic_match_min_component_area", 200)),
                    ),
                    stage1_semantic_channels_enabled=stage1_semantic_channels_enabled,
                    binary_semantic_match_enabled=bool(cfg.get("binary_semantic_match_enabled", True)),
                    semantic_channel_eligibility=semantic_channel_eligibility,
                )
                if coarse_seed is not None:
                    coarse_combined = _combine_stage1_responses(
                        coarse_responses,
                        response_shape=coarse_seed.shape if isinstance(coarse_seed, SparseResponse) else coarse_seed.shape[:2],
                        channel_names=stage1_channel_names,
                        weights=weights,
                        base_total=base_total,
                    )
                    coarse_combined = _clip_response(coarse_combined, 0.0, 1.0)
                    coarse_patch_w = int(round(observation.map_mask.shape[1] * coarse_scale_value))
                    coarse_patch_h = int(round(observation.map_mask.shape[0] * coarse_scale_value))
                    coarse_suppress = max(6, min(coarse_patch_w, coarse_patch_h) // 6)
                    coarse_locations = _top_locations(coarse_combined, review_count, coarse_suppress)
                    low_res_points = list(window_diagnostics.get("low_resolution_coarse_candidate_points", []))
                    for coarse_score, (coarse_x, coarse_y) in coarse_locations:
                        low_res_points.append(
                            {
                                "scale": float(scale_value),
                                "coarse_score": float(coarse_score),
                                "coarse_top_left": [int(coarse_x), int(coarse_y)],
                                "mapped_top_left": [
                                    int(round(float(coarse_x) / max(1e-6, coarse_factor))),
                                    int(round(float(coarse_y) / max(1e-6, coarse_factor))),
                                ],
                            }
                        )
                    window_diagnostics["low_resolution_coarse_candidate_points"] = low_res_points
                    review_windows = _review_windows_from_coarse_locations(
                        coarse_locations,
                        coarse_factor,
                        response_shape,
                        review_radius,
                    )
                    review_windows = _intersect_response_windows(review_windows, response_windows)
                    if review_windows:
                        effective_response_windows = review_windows
                        sparse_response = True
                        low_resolution_applied = True
                        window_diagnostics["low_resolution_coarse_applied_scales"] = int(window_diagnostics["low_resolution_coarse_applied_scales"]) + 1
                        window_diagnostics["low_resolution_coarse_review_window_count"] = int(window_diagnostics["low_resolution_coarse_review_window_count"]) + len(review_windows)
        if low_resolution_requested and not low_resolution_applied:
            window_diagnostics["low_resolution_coarse_fallback_scales"] = int(window_diagnostics["low_resolution_coarse_fallback_scales"]) + 1
        semantic_seed, responses = _candidate_seed_response(
            matching_template,
            observation,
            scale_value,
            scaled_corridor=scaled_masks.get("corridor"),
            scaled_room=scaled_masks.get("room"),
            scaled_edge=scaled_masks["edge"],
            parallel_channels=bool(cfg.get("parallel_match_channels_enabled", True)),
            stair_seed_weight=weights["stairs"],
            stair_min_score=stair_min_score,
            scaled_stairs=scaled_masks.get("stairs"),
            response_windows=effective_response_windows,
            sparse_response=sparse_response,
            semantic_match_min_component_area=max(
                1,
                int(cfg.get("semantic_match_min_component_area", 200)),
            ),
            stage1_semantic_channels_enabled=stage1_semantic_channels_enabled,
            binary_semantic_match_enabled=bool(cfg.get("binary_semantic_match_enabled", True)),
            semantic_channel_eligibility=semantic_channel_eligibility,
            clip_single_window=explicit_window is not None,
        )
        window_diagnostics["pre_match_match_template_ms"] = float(window_diagnostics["pre_match_match_template_ms"]) + (time.perf_counter() - match_started) * 1000.0
        if semantic_seed is None:
            continue
        postprocess_started = time.perf_counter()
        combined = _combine_stage1_responses(
            responses,
            response_shape=semantic_seed.shape if isinstance(semantic_seed, SparseResponse) else semantic_seed.shape[:2],
            channel_names=stage1_channel_names,
            weights=weights,
            base_total=base_total,
        )
        stair_response = responses.get("stairs")
        if stair_response is not None and weights["stairs"] > 0:
            stair_evidence = np.maximum(0.0, stair_response - stair_min_score) / max(1e-6, 1.0 - stair_min_score)
            if isinstance(combined, SparseResponse):
                combined = SparseResponse(
                    combined.shape,
                    [
                        ResponseBlock(
                            block.x0,
                            block.y0,
                            block.data + float(weights["stairs"]) * _response_slice(stair_evidence, block.x0, block.y0, block.data.shape[1], block.data.shape[0]),
                        )
                        for block in combined.blocks
                    ],
                )
            else:
                combined += float(weights["stairs"]) * stair_evidence  # type: ignore[operator]
        combined = _clip_response(combined, 0.0, 1.0)
        combined = _restrict_response_to_player_points(
            combined,
            player_roi=player_roi,
            scale=scale_value,
            allowed_points=allowed_points,
            radius=allowed_radius,
            allowed_radii=allowed_radii,
            allowed_regions=allowed_regions,
        )
        patch_w = int(round(observation.map_mask.shape[1] * scale))
        patch_h = int(round(observation.map_mask.shape[0] * scale))
        suppress = max(12, min(patch_w, patch_h) // 6)
        responses["combined"] = combined
        for seed_score, loc in _top_locations(combined, candidate_pool_size, suppress):
            seeds.append((seed_score, scale_value, loc, responses))
        window_diagnostics["pre_match_response_postprocess_ms"] = float(window_diagnostics["pre_match_response_postprocess_ms"]) + (time.perf_counter() - postprocess_started) * 1000.0
    if int(window_diagnostics["pre_match_full_response_total_area"]) > 0 and int(window_diagnostics["pre_match_window_total_area"]) > 0:
        window_diagnostics["pre_match_window_coverage_ratio"] = float(
            int(window_diagnostics["pre_match_window_total_area"]) /
            max(1.0, float(int(window_diagnostics["pre_match_full_response_total_area"])))
        )
    window_diagnostics["pre_match_stage1_seed_count"] = len(seeds)
    stage1_margin = None
    if geometric_review_enabled and review_skip_margin > 0.0:
        stage1_margin = _stage1_margin_from_seeds(seeds)
        if stage1_margin is not None and stage1_margin >= review_skip_margin:
            geometric_review_enabled = False
            window_diagnostics["geometric_review_skip_reason"] = "stage1_margin"
    if geometric_review_enabled and geometric_review_candidate_count is not None:
        seeds = _select_geometric_review_seeds(
            seeds,
            review_count=geometric_review_candidate_count,
        )
    if geometric_review_enabled:
        window_diagnostics["geometric_review_applied"] = True
        for _seed, scale, _top_left, responses in seeds:
            if "geometric_context" not in responses:
                responses["geometric_context"] = _build_geometric_review_context(
                    matching_template,
                    observation,
                    scale,
                    cfg,
                )
    candidates: list[MatchCandidate] = []
    for _seed, scale, top_left, responses in seeds:
        low_full_factor_raw = responses.get("_low_resolution_full_factor") if isinstance(responses, dict) else None
        low_full_factor = float(low_full_factor_raw) if low_full_factor_raw is not None else None
        x, y = top_left
        candidate_top_left = top_left
        if low_full_factor is not None and low_full_factor > 0:
            candidate_top_left = (
                int(round(float(top_left[0]) / low_full_factor)),
                int(round(float(top_left[1]) / low_full_factor)),
            )
        corridor_score = _score_at_response(responses.get("corridor"), x, y)
        room_score = _score_at_response(responses.get("room"), x, y)
        edge = _score_at_response(responses.get("edge"), x, y)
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
                    top_left=candidate_top_left,
                    context=context,
                    cfg=cfg,
                )
        score = stage1_score if review_score is None else (
            (1.0 - geometric_review_strength) * stage1_score + geometric_review_strength * review_score
        )
        candidates.append(
            MatchCandidate(
                top_left=(candidate_top_left[0] - candidate_border_padding, candidate_top_left[1] - candidate_border_padding),
                scale=scale,
                score=float(score),
                corridor_score=corridor_score,
                room_score=room_score,
                edge_score=edge,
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
    debug_candidates = list(candidates)
    unique: list[MatchCandidate] = []
    for candidate in candidates:
        if any(abs(candidate.scale - old.scale) < 1e-6 and abs(candidate.top_left[0] - old.top_left[0]) + abs(candidate.top_left[1] - old.top_left[1]) < 24 for old in unique):
            continue
        unique.append(candidate)
        if len(unique) >= top_k:
            break
    window_diagnostics["pre_match_debug_candidate_count"] = len(debug_candidates)
    window_diagnostics["pre_match_unique_candidate_count"] = len(unique)
    if not unique:
        result = LocalizationResult(
            template.map_id,
            None,
            None,
            0.0,
            True,
            [],
            player_roi,
            None,
            None,
            observation.map_mask.shape,
            match_diagnostics=window_diagnostics,
        )
        low_res_fallback_reason = _low_resolution_coarse_fallback_reason(result, cfg, top_k)
        if low_res_fallback_reason is not None and bool(cfg.get("low_resolution_coarse_result_fallback_enabled", True)):
            fallback_cfg = dict(cfg)
            fallback_cfg["low_resolution_coarse_enabled"] = False
            fallback = match_single_frame(template=template, observation=observation, cfg=fallback_cfg, player_roi=player_roi)
            fallback.match_diagnostics.update(
                {
                    "low_resolution_coarse_result_fallback_performed": True,
                    "low_resolution_coarse_result_fallback_reason": low_res_fallback_reason,
                    "low_resolution_coarse_initial": window_diagnostics,
                }
            )
            return fallback
        fallback_reason = _pre_match_window_fallback_reason(
            result,
            cfg,
            windows_by_scale=windows_by_scale,
            candidate_border_padding=candidate_border_padding,
        )
        if fallback_reason is not None and pre_match_window_fallback_enabled:
            fallback_cfg = dict(cfg)
            fallback_cfg["pre_match_search_windows_enabled"] = False
            fallback_cfg["pre_match_window_fallback_enabled"] = False
            if bool(cfg.get("pre_match_window_fallback_clear_constraints", True)):
                fallback_cfg.pop("allowed_player_template_points", None)
                fallback_cfg.pop("allowed_player_template_radius", None)
                fallback_cfg.pop("allowed_player_template_radii", None)
                fallback_cfg.pop("allowed_player_template_regions", None)
            fallback = match_single_frame(template=template, observation=observation, cfg=fallback_cfg, player_roi=player_roi)
            fallback.match_diagnostics.update(
                {
                    "pre_match_window_fallback_performed": True,
                    "pre_match_window_fallback_reason": fallback_reason,
                    "pre_match_window_initial": window_diagnostics,
                }
            )
            return fallback
        return result
    best = unique[0]
    local_domain = (isinstance(cfg.get("temporal_alignment_window"), dict)
                    or isinstance(cfg.get("translation_search_window"), dict))
    # A missing runner-up inside a restricted domain is not zero evidence.
    second_score = unique[1].score if len(unique) > 1 else (best.score if local_domain else 0.0)
    window_diagnostics["candidate_margin_known"] = len(unique) > 1
    window_diagnostics["confidence_domain"] = "local" if local_domain else "full_legal_domain"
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
    result = LocalizationResult(
        template.map_id,
        best.top_left,
        best.scale,
        confidence,
        low_conf,
        unique,
        player_roi,
        player_template,
        player_template_crop,
        observation.map_mask.shape,
        geometric_review_applied=geometric_review_enabled,
        geometric_review_stage1_margin=stage1_margin,
        match_diagnostics=window_diagnostics,
        debug_candidates=debug_candidates,
    )
    low_res_fallback_reason = _low_resolution_coarse_fallback_reason(result, cfg, top_k)
    if low_res_fallback_reason is not None and bool(cfg.get("low_resolution_coarse_result_fallback_enabled", True)):
        fallback_cfg = dict(cfg)
        fallback_cfg["low_resolution_coarse_enabled"] = False
        fallback = match_single_frame(template=template, observation=observation, cfg=fallback_cfg, player_roi=player_roi)
        fallback.match_diagnostics.update(
            {
                "low_resolution_coarse_result_fallback_performed": True,
                "low_resolution_coarse_result_fallback_reason": low_res_fallback_reason,
                "low_resolution_coarse_initial": window_diagnostics,
            }
        )
        return fallback
    fallback_reason = _pre_match_window_fallback_reason(
        result,
        cfg,
        windows_by_scale=windows_by_scale,
        candidate_border_padding=candidate_border_padding,
    )
    if fallback_reason is not None and pre_match_window_fallback_enabled:
        fallback_cfg = dict(cfg)
        fallback_cfg["pre_match_search_windows_enabled"] = False
        fallback_cfg["pre_match_window_fallback_enabled"] = False
        if bool(cfg.get("pre_match_window_fallback_clear_constraints", True)):
            fallback_cfg.pop("allowed_player_template_points", None)
            fallback_cfg.pop("allowed_player_template_radius", None)
            fallback_cfg.pop("allowed_player_template_radii", None)
            fallback_cfg.pop("allowed_player_template_regions", None)
        fallback = match_single_frame(template=template, observation=observation, cfg=fallback_cfg, player_roi=player_roi)
        fallback.match_diagnostics.update(
            {
                "pre_match_window_fallback_performed": True,
                "pre_match_window_fallback_reason": fallback_reason,
                "pre_match_window_initial": window_diagnostics,
            }
        )
        return fallback
    return result
