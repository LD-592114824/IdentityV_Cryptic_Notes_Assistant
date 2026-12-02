from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .fog_background_v7 import segment_fog_background_v7
from .icon_edge_suppression import expand_icon_edge_footprints


@dataclass
class SegmentationResult:
    corridor_mask: np.ndarray
    room_mask: np.ndarray
    map_mask: np.ndarray
    edge_mask: np.ndarray
    stair_mask: np.ndarray
    visible_mask: np.ndarray
    # Three-state ROI evidence for geometric verification. valid_mask contains
    # visible structure plus reliable known-negative background. Everything
    # else outside ignore_mask remains unknown fog.
    valid_mask: np.ndarray | None = None
    unknown_mask: np.ndarray | None = None
    ignore_mask: np.ndarray | None = None
    known_background_mask: np.ndarray | None = None
    # Optional V6 structure-anchored fog/background diagnostics.
    bg_full_mask: np.ndarray | None = None
    bg_confidence_map: np.ndarray | None = None
    v6_debug: dict[str, np.ndarray] | None = None


def mask_from_hsv_ranges(
    image_bgr: np.ndarray,
    ranges: list[list[int]],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    out = None
    for item in ranges or []:
        if len(item) != 6:
            continue
        lo = np.array(item[:3], dtype=np.uint8)
        hi = np.array(item[3:], dtype=np.uint8)
        current = cv2.inRange(hsv, lo, hi)
        if out is None:
            out = current
        else:
            cv2.bitwise_or(out, current, dst=out)
    return out if out is not None else np.zeros(image_bgr.shape[:2], dtype=np.uint8)


def cleanup_mask(mask: np.ndarray, kernel_size: int = 3, close_iter: int = 1, open_iter: int = 1) -> np.ndarray:
    if kernel_size <= 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    out = mask
    if close_iter:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    if open_iter:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    return out


def suppress_fog_like_corridor_components(
    corridor_mask: np.ndarray,
    room_mask: np.ndarray,
    image_bgr: np.ndarray,
    preprocess_cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Drop large uniform blue-gray components that are visually fog, not corridors."""
    if cv2.countNonZero(corridor_mask) == 0:
        return corridor_mask
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    value_max = float(preprocess_cfg.get("corridor_fog_like_v_max", 85.0))
    value_std_max = float(preprocess_cfg.get("corridor_fog_like_v_std_max", 8.0))
    min_area = max(1, int(preprocess_cfg.get("corridor_fog_like_min_component_area", 500)))
    binary = corridor_mask if corridor_mask.dtype == np.uint8 else (corridor_mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    filtered = corridor_mask.copy()
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, width, height = (int(value) for value in stats[label, :4])
        region = np.s_[y:y+height, x:x+width]
        component = labels[region] == label
        # Any room overlap preserves this component; avoid collecting and
        # sorting its values when that decision is already known.
        if np.any(room_mask[region][component] > 0):
            continue
        values = hsv[region][:, :, 2][component].astype(np.float32)
        if values.size == 0:
            continue
        # A real corridor component may touch a room; an exterior fog island
        # with a flat dark-blue appearance generally has no room support.
        if float(np.median(values)) <= value_max and float(np.std(values)) <= value_std_max:
            filtered[region][component] = 0
    return filtered


def _room_fog_blend_evidence(
    image_bgr: np.ndarray,
    hsv: np.ndarray,
    room_mask: np.ndarray,
    corridor_mask: np.ndarray,
    ignore_mask: np.ndarray | None,
    preprocess_cfg: dict[str, Any],
) -> np.ndarray:
    """Find locally supported warm-room / blue-fog mixtures, not just low S."""
    hue, saturation, value = cv2.split(hsv)
    warm = (room_mask > 0) & (hue >= 6) & (hue <= 28) & (saturation >= 40) & (value >= 45)
    fog = ((room_mask == 0) & (corridor_mask == 0) & (hue >= 95) & (hue <= 128)
           & (saturation >= 60) & (value < 72))
    if ignore_mask is not None:
        warm &= ignore_mask == 0
        fog &= ignore_mask == 0
    if not warm.any() or not fog.any():
        return np.zeros(room_mask.shape, np.uint8)
    target = (corridor_mask > 0) & (saturation <= 50) & (value <= 90)
    if not target.any():
        return np.zeros(room_mask.shape, np.uint8)
    radius = min(64, max(4, int(preprocess_cfg.get("sparse_room_corridor_blend_radius", 32))))
    window = (radius * 2 + 1, radius * 2 + 1)
    image = image_bgr.astype(np.float32)

    def local_mean(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        weights = mask.astype(np.float32)
        count = cv2.boxFilter(weights, -1, window, normalize=False, borderType=cv2.BORDER_CONSTANT)
        summed = cv2.boxFilter(image * weights[:, :, None], -1, window, normalize=False,
                              borderType=cv2.BORDER_CONSTANT)
        # Only possible mixture pixels need color projection. Avoid allocating
        # several full-ROI float color/residual arrays for an isolated band.
        count_at_target = count[target]
        return summed[target] / np.maximum(count_at_target[:, None], 1.0), count_at_target

    warm_mean, warm_count = local_mean(warm)
    fog_mean, fog_count = local_mean(fog)
    direction = warm_mean - fog_mean
    norm_squared = np.sum(direction * direction, axis=1)
    relative = image[target] - fog_mean
    alpha = np.sum(relative * direction, axis=1) / np.maximum(norm_squared, 1.0)
    residual = relative - alpha[:, None] * direction
    error_squared = np.sum(residual * residual, axis=1)
    max_error = max(0.0, float(preprocess_cfg.get("sparse_room_corridor_blend_max_color_error", 12.0)))
    evidence = ((warm_count >= 20) & (fog_count >= 30) & (norm_squared >= 100)
                & (alpha >= 0.10) & (alpha <= 0.90) & (error_squared <= max_error * max_error))
    output = np.zeros(room_mask.shape, np.uint8)
    output[target] = evidence.astype(np.uint8) * 255
    return output


def filter_sparse_room_corridor(
    corridor_mask: np.ndarray,
    room_mask: np.ndarray,
    image_bgr: np.ndarray,
    preprocess_cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
    ignore_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Limit weak corridor evidence only in sparse, room-dominant observations.

    Call after fixing the observation crop, before sparse structural priors. The returned
    mask is matching evidence; it must not redefine map bounds, wall edges or
    known-negative background. Missing seeds alone never justify deletion.
    """
    enabled = bool(preprocess_cfg.get("sparse_room_corridor_enabled", False))
    review: dict[str, Any] = {"enabled": enabled, "applied": False, "reason": "disabled"}
    if not enabled:
        return corridor_mask, review
    corridor_pixels = cv2.countNonZero(corridor_mask)
    room_pixels = cv2.countNonZero(room_mask)
    min_area = max(1, int(preprocess_cfg.get("sparse_room_corridor_component_min_area", 60)))
    maximum_components = max(1, int(preprocess_cfg.get("sparse_room_corridor_max_components", 2)))
    minimum_room_fraction = float(preprocess_cfg.get("sparse_room_corridor_room_fraction_min", 0.65))
    room_fraction = room_pixels / max(1, room_pixels + corridor_pixels)
    review.update(
        corridor_pixels_before=corridor_pixels,
        room_pixels=room_pixels,
        room_fraction=room_fraction,
        minimum_room_fraction=minimum_room_fraction,
        maximum_components=maximum_components,
    )
    if room_pixels < min_area:
        review["reason"] = "no_meaningful_room"
        return corridor_mask, review
    if corridor_pixels == 0:
        review["reason"] = "no_corridor"
        return corridor_mask, review
    if room_fraction < minimum_room_fraction:
        review["reason"] = "room_fraction_below_threshold"
        return corridor_mask, review

    _, _, room_stats, _ = cv2.connectedComponentsWithStats(room_mask, 8)
    corridor_count, corridor_labels, corridor_stats, _ = cv2.connectedComponentsWithStats(corridor_mask, 8)
    room_components = int(np.count_nonzero(room_stats[1:, cv2.CC_STAT_AREA] >= min_area))
    corridor_components = int(np.count_nonzero(corridor_stats[1:, cv2.CC_STAT_AREA] >= min_area))
    total_components = room_components + corridor_components
    review.update(room_components=room_components, corridor_components=corridor_components,
                  total_components=total_components)
    original_sparse_scene = room_components > 0 and total_components <= maximum_components
    core_scene_enabled = bool(preprocess_cfg.get("sparse_room_corridor_core_scene_enabled", False))
    if room_components == 0 or (not original_sparse_scene and (not core_scene_enabled or room_components != 1)):
        review["reason"] = "semantic_components_outside_scope"
        return corridor_mask, review
    review["scene_triggered"] = original_sparse_scene
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    seed = cv2.inRange(hsv, np.array([95, 55, 85], np.uint8), np.array([128, 255, 255], np.uint8))
    seed = cv2.bitwise_and(seed, corridor_mask)
    if ignore_mask is not None:
        seed = cv2.bitwise_and(seed, cv2.bitwise_not(ignore_mask))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed, 8)
    minimum_seed_area = max(1, int(preprocess_cfg.get("sparse_room_corridor_seed_min_area", 10)))
    keep = np.zeros(count, np.uint8)
    keep[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] >= minimum_seed_area, 255, 0)
    supported = keep[labels]
    seed_pixels = cv2.countNonZero(supported)
    review["seed_pixels"] = seed_pixels
    if seed_pixels == 0:
        review["reason"] = "no_reliable_seed_preserve_corridor"
        return corridor_mask, review
    # A dim chest stroke can satisfy the blue corridor HSV range. Reject that
    # support only with independent room/fog mixture AND local glyph evidence;
    # never reject a corridor merely for having a small or narrow color core.
    if original_sparse_scene and bool(preprocess_cfg.get("sparse_room_corridor_icon_seed_guard_enabled", True)):
        suspect_labels = []
        for corridor_label in np.unique(corridor_labels[supported > 0]):
            seed_labels = np.unique(labels[(corridor_labels == corridor_label) & (supported > 0)])
            local_stats = stats[seed_labels]
            if (int(np.sum(local_stats[:, cv2.CC_STAT_AREA])) <= 32
                    and np.all(np.minimum(local_stats[:, cv2.CC_STAT_WIDTH],
                                          local_stats[:, cv2.CC_STAT_HEIGHT]) <= 2)):
                suspect_labels.append(int(corridor_label))
        if suspect_labels:
            blend = _room_fog_blend_evidence(image_bgr, hsv, room_mask, corridor_mask, ignore_mask, preprocess_cfg)
            minimum_fraction = float(preprocess_cfg.get("sparse_room_corridor_blend_component_fraction_min", 0.65))
            removed_labels = []
            for corridor_label in suspect_labels:
                component = corridor_labels == corridor_label
                fraction = np.count_nonzero((blend > 0) & component) / max(1, np.count_nonzero(component))
                if fraction < minimum_fraction:
                    continue
                ys, xs = np.where(component & (supported > 0))
                x0, x1 = max(0, int(xs.min()) - 12), min(hsv.shape[1], int(xs.max()) + 13)
                y0, y1 = max(0, int(ys.min()) - 12), min(hsv.shape[0], int(ys.max()) + 13)
                patch = hsv[y0:y1, x0:x1]
                bright = ((patch[:, :, 0] >= 95) & (patch[:, :, 0] <= 150)
                          & (patch[:, :, 1] <= 100) & (patch[:, :, 2] >= 100))
                if ignore_mask is not None:
                    bright &= ignore_mask[y0:y1, x0:x1] == 0
                bright = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                _, glyph_labels, glyph_stats, _ = cv2.connectedComponentsWithStats(bright, 8)
                near_seed = cv2.dilate(supported[y0:y1, x0:x1], np.ones((7, 7), np.uint8)) > 0
                glyph_found = False
                for glyph_label, (gx, gy, gw, gh, ga) in enumerate(glyph_stats[1:], 1):
                    glyph = glyph_labels == glyph_label
                    if (8 <= gw <= 32 and 5 <= gh <= 30 and 20 <= ga <= 240
                            and 0.18 <= ga / (gw * gh) <= 0.80
                            and np.any(glyph & near_seed)
                            and int(np.max(patch[:, :, 2][glyph])) >= 125):
                        glyph_found = True
                        break
                if glyph_found:
                    removed_labels.append(corridor_label)
            review.update(icon_seed_suspect_components=len(suspect_labels),
                          icon_seed_rejected_components=len(removed_labels))
            if removed_labels:
                corridor_mask = corridor_mask.copy()
                rejected = np.isin(corridor_labels, removed_labels)
                corridor_mask[rejected] = 0
                supported[rejected] = 0
                remaining = cv2.countNonZero(corridor_mask)
                if cv2.countNonZero(supported) == 0:
                    review.update(applied=True, reason="icon_seed_room_fog_blend_removed",
                                  seed_pixels_after_icon_guard=0, corridor_pixels_after=remaining,
                                  removed_pixels=corridor_pixels - remaining)
                    return corridor_mask, review
    if not original_sparse_scene:
        # Suspicious fragments must not veto a simple scene, but a missing
        # core alone must never erase a genuine weak/gray corridor.
        core_labels = np.unique(corridor_labels[supported > 0])
        core_labels = core_labels[core_labels > 0]
        max_core_components = max(1, int(preprocess_cfg.get("sparse_room_corridor_core_max_components", 2)))
        review.update(core_corridor_components=int(core_labels.size), maximum_core_components=max_core_components)
        if core_labels.size > max_core_components:
            review["reason"] = "reliable_corridor_components_outside_scope"
            return corridor_mask, review
        candidates = [label for label in range(1, corridor_count)
                      if label not in core_labels and int(corridor_stats[label, cv2.CC_STAT_AREA]) >= min_area]
        if not candidates:
            review["reason"] = "all_meaningful_corridor_components_supported"
            return corridor_mask, review
        evidence = _room_fog_blend_evidence(image_bgr, hsv, room_mask, corridor_mask, ignore_mask, preprocess_cfg)
        minimum_blend_fraction = min(1.0, max(0.0, float(preprocess_cfg.get(
            "sparse_room_corridor_blend_component_fraction_min", 0.65))))
        evidence_counts = np.bincount(corridor_labels[evidence > 0], minlength=corridor_count)
        remove_labels = [label for label in candidates
                         if evidence_counts[label] / max(1, int(corridor_stats[label, cv2.CC_STAT_AREA])) >= minimum_blend_fraction]
        review.update(scene_triggered=True, strategy="isolated_blend_components",
                      protected_core_components=int(core_labels.size), confirmed_blend_components=len(remove_labels))
        if not remove_labels:
            review["reason"] = "no_confirmed_room_fog_blend_preserve_corridor"
            return corridor_mask, review
        keep_components = np.full(corridor_count, 255, np.uint8)
        keep_components[0] = 0
        keep_components[remove_labels] = 0
        filtered = keep_components[corridor_labels]
        remaining = cv2.countNonZero(filtered)
        review.update(corridor_pixels_after=remaining, removed_pixels=corridor_pixels - remaining,
                      applied=True, reason="confirmed_room_fog_blend_removed")
        return filtered, review
    # The original sparse branch still handles transition bands connected
    # to a true corridor. Do not retain that entire contaminated component.
    radius = min(32, max(0, int(preprocess_cfg.get("sparse_room_corridor_support_radius", 8))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(radius):
        supported = cv2.bitwise_and(cv2.dilate(supported, kernel), corridor_mask)
    remaining = cv2.countNonZero(supported)
    review.update(support_radius=radius, corridor_pixels_after=remaining,
                  removed_pixels=corridor_pixels - remaining,
                  applied=remaining < corridor_pixels,
                  reason="bounded_seed_support" if remaining < corridor_pixels else "all_corridor_supported")
    return (supported if remaining < corridor_pixels else corridor_mask), review


def visible_mask(
    image_bgr: np.ndarray,
    colors_cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    dark_v = int(colors_cfg.get("dark_background_v_max", 38))
    s_min = int(colors_cfg.get("visible_s_min", 14))
    v_min = int(colors_cfg.get("visible_v_min", 42))
    bright = cv2.compare(val, v_min, cv2.CMP_GT)
    saturated = cv2.compare(sat, s_min, cv2.CMP_GT)
    clearly_bright = cv2.compare(val, dark_v + 35, cv2.CMP_GT)
    mask = cv2.bitwise_and(bright, cv2.bitwise_or(saturated, clearly_bright))
    return cleanup_mask(mask, 3, close_iter=1, open_iter=1)


def edges_from_map_mask(
    map_mask: np.ndarray,
    canny1: int,
    canny2: int,
    *,
    mode: str = "canny",
    cleanup_open_kernel: int = 3,
    cleanup_close_kernel: int = 5,
    semantic_masks: tuple[np.ndarray, ...] | None = None,
    cleanup_min_component_area: int = 24,
    cleanup_max_hole_area: int = 320,
) -> np.ndarray:
    if str(mode).strip().lower() in {"semantic_boundary", "boundary", "clean_boundary"}:
        open_size = max(1, int(cleanup_open_kernel)) | 1
        close_size = max(1, int(cleanup_close_kernel)) | 1
        masks = semantic_masks if semantic_masks else (map_mask,)
        combined_edges = np.zeros_like(map_mask)
        for source_mask in masks:
            cleaned = cv2.morphologyEx(
                source_mask,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size)),
            )
            cleaned = cv2.morphologyEx(
                cleaned,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size)),
            )
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                (cleaned > 0).astype(np.uint8), connectivity=8
            )
            filtered = np.zeros_like(cleaned)
            minimum_area = max(1, int(cleanup_min_component_area))
            for label in range(1, count):
                if int(stats[label, cv2.CC_STAT_AREA]) >= minimum_area:
                    filtered[labels == label] = 255

            inverse = cv2.bitwise_not(filtered)
            hole_count, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(
                (inverse > 0).astype(np.uint8), connectivity=8
            )
            max_hole_area = max(0, int(cleanup_max_hole_area))
            height, width = filtered.shape[:2]
            for label in range(1, hole_count):
                x, y, component_width, component_height, area = hole_stats[label]
                touches_border = x == 0 or y == 0 or x + component_width >= width or y + component_height >= height
                if not touches_border and int(area) <= max_hole_area:
                    filtered[hole_labels == label] = 255
            edges = cv2.morphologyEx(
                filtered,
                cv2.MORPH_GRADIENT,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            )
            combined_edges = cv2.bitwise_or(combined_edges, edges)
        return combined_edges
    x, y, width, height = cv2.boundingRect(map_mask)
    if width <= 0 or height <= 0:
        return np.zeros_like(map_mask)
    # Gaussian, Canny, and the closing operation have a combined finite
    # support smaller than this halo, so the cropped result is pixel-identical.
    halo = 4
    x0 = max(0, x - halo)
    y0 = max(0, y - halo)
    x1 = min(map_mask.shape[1], x + width + halo)
    y1 = min(map_mask.shape[0], y + height + halo)
    local_mask = map_mask[y0:y1, x0:x1]
    blurred = cv2.GaussianBlur(local_mask, (3, 3), 0)
    local_edges = cv2.Canny(blurred, int(canny1), int(canny2))
    local_edges = cleanup_mask(local_edges, 3, close_iter=1, open_iter=0)
    edges = np.zeros_like(map_mask)
    edges[y0:y1, x0:x1] = local_edges
    return edges


def edges_from_structure_background_boundary(
    structure_mask: np.ndarray,
    background_mask: np.ndarray,
) -> np.ndarray:
    """Return only the interface between model Structure and model BG.

    The returned edge contains the one-pixel interface on both sides of the
    boundary. Pixels that touch Fog, Transition, Unknown, or Ignore do not
    become edges unless they are also adjacent to Background.
    """
    if not isinstance(structure_mask, np.ndarray) or structure_mask.ndim < 2:
        raise ValueError(f"Structure mask 为空或格式无效: shape={getattr(structure_mask, 'shape', None)}")
    if not isinstance(background_mask, np.ndarray) or background_mask.ndim < 2:
        raise ValueError(f"Background mask 为空或格式无效: shape={getattr(background_mask, 'shape', None)}")
    structure = (np.asarray(structure_mask) > 0).astype(np.uint8) * 255
    background = np.asarray(background_mask)
    if background.shape[:2] != structure.shape[:2]:
        background = cv2.resize(
            background.astype(np.uint8),
            (structure.shape[1], structure.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    background = (background > 0).astype(np.uint8) * 255
    # A BG pixel overlapping Structure is not a BG-side interface.
    background = cv2.bitwise_and(background, cv2.bitwise_not(structure))
    if cv2.countNonZero(structure) == 0 or cv2.countNonZero(background) == 0:
        return np.zeros_like(structure)
    kernel = np.ones((3, 3), dtype=np.uint8)
    structure_boundary = cv2.morphologyEx(structure, cv2.MORPH_GRADIENT, kernel)
    background_boundary = cv2.morphologyEx(background, cv2.MORPH_GRADIENT, kernel)
    touching = cv2.bitwise_and(
        cv2.dilate(structure, kernel, iterations=1),
        cv2.dilate(background, kernel, iterations=1),
    )
    return cv2.bitwise_and(
        touching,
        cv2.bitwise_or(structure_boundary, background_boundary),
    )


def semantic_component_counts(
    segmentation: SegmentationResult,
    *,
    min_area: int = 60,
) -> dict[str, int]:
    """Count meaningful room and corridor regions in a cropped observation."""
    minimum = max(1, int(min_area))

    def count(mask: np.ndarray) -> int:
        _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            (mask > 0).astype(np.uint8),
            connectivity=8,
        )
        return int(sum(area >= minimum for area in stats[1:, cv2.CC_STAT_AREA]))

    rooms = count(segmentation.room_mask)
    corridors = count(segmentation.corridor_mask)
    return {
        "room_components": rooms,
        "corridor_components": corridors,
        "total_components": rooms + corridors,
        "min_component_area": minimum,
    }


def _paint_component(target: np.ndarray, labels: np.ndarray, label: int, stat: np.ndarray) -> None:
    """Copy one accepted component using its already-known local extent."""
    x, y, width, height = (int(value) for value in stat[:4])
    local_target = target[y:y+height, x:x+width]
    local_target[labels[y:y+height, x:x+width] == label] = 255


def _compact_icon_components(
    mask: np.ndarray,
) -> tuple[tuple[slice, slice], int, np.ndarray, np.ndarray]:
    """Label all foreground, omitting only the surrounding all-zero canvas.

    Morphology must run BEFORE this crop, preserving the original image-border
    behavior. Labels/stats are local to region; only unordered mask unions use
    this helper. Ordered gold seed candidates retain full-canvas labeling.
    """
    x, y, width, height = cv2.boundingRect(mask)
    region = np.s_[y:y+height, x:x+width]
    if width == 0 or height == 0:
        return region, 1, np.empty((0, 0), np.int32), np.zeros((1, 5), np.int32)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask[region], connectivity=8)
    return region, count, labels, stats


def fast_player_marker_ignore_mask(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Find compact primary-player color blobs before semantic segmentation.

    This deliberately uses only the configured primary marker color and
    conservative connected-component geometry. It is a pre-localization
    exclusion, not a player-position detector; uncertain blobs are ignored.
    """
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    colors = cfg.get("colors", {})
    icon_cfg = cfg.get("icon_filter", {})
    marker_ranges = colors.get("player_markers_hsv")
    ranges = None
    if isinstance(marker_ranges, dict):
        ranges = marker_ranges.get(str(icon_cfg.get("primary_player_id", "1")))
    if not isinstance(ranges, list) or not ranges:
        ranges = colors.get("player_hsv", [])
    if not isinstance(ranges, list) or not ranges:
        return np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    mask = mask_from_hsv_ranges(image_bgr, ranges, hsv=hsv)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    min_area = max(8, int(icon_cfg.get("player_min_area", 35)))
    max_area = max(min_area, int(icon_cfg.get("player_max_area", 450)))
    min_circularity = float(cfg.get("preprocess", {}).get("player_marker_ignore_min_circularity", 0.50))
    min_extent = float(cfg.get("preprocess", {}).get("player_marker_ignore_min_extent", 0.40))
    region, count, labels, stats = _compact_icon_components(mask)
    filtered = np.zeros_like(mask)
    filtered_region = filtered[region]
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        ratio = float(width) / max(1.0, float(height))
        if not (min_area <= int(area) <= max_area and 0.35 <= ratio <= 3.2 and width <= 90 and height <= 90):
            continue
        component = (labels[y:y+height, x:x+width] == label).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        perimeter = float(cv2.arcLength(contour, True))
        circularity = float(4.0 * np.pi * cv2.contourArea(contour) / (perimeter * perimeter + 1e-6))
        extent = float(cv2.contourArea(contour) / max(1, int(width) * int(height)))
        if (
            min_area <= int(area) <= max_area
            and 0.35 <= ratio <= 3.2
            and width <= 90
            and height <= 90
            and circularity >= min_circularity
            and extent >= min_extent
        ):
            _paint_component(filtered_region, labels, label, stats[label])
    dilate = max(1, int(cfg.get("preprocess", {}).get("player_marker_ignore_dilate", 5)))
    return cv2.dilate(filtered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)), iterations=1)


def _teammate_marker_seed_mask(image_bgr: np.ndarray, hsv: np.ndarray, player_id: str) -> np.ndarray:
    b, g, r = cv2.split(image_bgr)
    h, s, v = cv2.split(hsv)
    if player_id == "2":
        seed = (
            (h >= 98) & (h <= 110)
            & (s >= 45) & (s <= 150)
            & (v >= 105) & (v <= 245)
            & (b.astype(np.int16) >= g.astype(np.int16) - 12)
            & (b.astype(np.int16) >= r.astype(np.int16) + 18)
        )
    elif player_id == "3":
        seed = (
            (h >= 58) & (h <= 82)
            & (s >= 34) & (s <= 125)
            & (v >= 95) & (v <= 220)
            & (g.astype(np.int16) >= r.astype(np.int16) + 8)
            & (g.astype(np.int16) >= b.astype(np.int16) - 6)
        )
    elif player_id == "4":
        seed = (
            (h >= 3) & (h <= 22)
            & (s >= 68) & (s <= 195)
            & (v >= 120) & (v <= 245)
            & (r.astype(np.int16) >= b.astype(np.int16) + 24)
            & (r.astype(np.int16) >= g.astype(np.int16) + 8)
        )
    else:
        return np.zeros(hsv.shape[:2], dtype=np.uint8)
    return seed.astype(np.uint8) * 255


def _has_marker_highlight(hsv: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> bool:
    patch = hsv[y0:y1, x0:x1]
    if patch.size == 0:
        return False
    bright_neutral = (patch[:, :, 1] <= 95) & (patch[:, :, 2] >= 135)
    return int(np.count_nonzero(bright_neutral)) >= 3


def fast_teammate_player_marker_ignore_mask(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Detect teammate player markers with learned color and geometry rules.

    The thresholds are derived from the labelled YOLO marker dataset. This is
    intentionally independent from YOLO so sparse-ROI icon masking remains a
    fast preprocessing step.
    """
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    prep = cfg.get("preprocess", {})
    ids = prep.get("sparse_teammate_player_marker_ignore_ids", ["2", "3", "4"])
    if not isinstance(ids, list):
        ids = ["2", "3", "4"]
    target_ids = [str(value) for value in ids if str(value) in {"2", "3", "4"}]
    height, width = image_bgr.shape[:2]
    out = np.zeros((height, width), dtype=np.uint8)
    detected: set[str] = set()
    min_area = int(prep.get("teammate_marker_cv_min_seed_area", 18))
    max_area = int(prep.get("teammate_marker_cv_max_seed_area", 360))
    min_side = int(prep.get("teammate_marker_cv_min_side", 5))
    max_side = int(prep.get("teammate_marker_cv_max_side", 38))
    min_ratio = float(prep.get("teammate_marker_cv_min_aspect", 0.45))
    max_ratio = float(prep.get("teammate_marker_cv_max_aspect", 2.2))
    pad = max(0, int(prep.get("sparse_teammate_player_marker_ignore_padding", 1)))
    core_dilate = max(0, int(prep.get("teammate_marker_cv_core_dilate", 1)))
    highlight_distance = max(0, int(prep.get("teammate_marker_cv_highlight_distance", 2)))

    for player_id in target_ids:
        raw = _teammate_marker_seed_mask(image_bgr, hsv, player_id)
        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        grouped = cv2.dilate(raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats((grouped > 0).astype(np.uint8), 8)
        for label in range(1, count):
            x, y, w, h, grouped_area = [int(value) for value in stats[label]]
            if w < min_side or h < min_side or w > max_side or h > max_side:
                continue
            ratio = float(w) / max(1.0, float(h))
            if ratio < min_ratio or ratio > max_ratio:
                continue
            component = (labels == label).astype(np.uint8)
            seed_pixels = int(cv2.countNonZero(cv2.bitwise_and(raw, raw, mask=component)))
            if seed_pixels < min_area or seed_pixels > max_area:
                continue
            density = float(seed_pixels) / max(1.0, float(w * h))
            if density < 0.035 or density > 0.85:
                continue
            vx0 = max(0, x - 3)
            vy0 = max(0, y - 3)
            vx1 = min(width, x + w + 3)
            vy1 = min(height, y + h + 3)
            if not _has_marker_highlight(hsv, vx0, vy0, vx1, vy1):
                continue
            local_component = (labels == label).astype(np.uint8) * 255
            if core_dilate > 0:
                local_component = cv2.dilate(
                    local_component,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (core_dilate * 2 + 1, core_dilate * 2 + 1)),
                    iterations=1,
                )
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(width, x + w + pad)
            y1 = min(height, y + h + pad)
            if x1 <= x0 or y1 <= y0:
                continue
            local_out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            crop_component = local_component[y0:y1, x0:x1]
            if crop_component.size == 0:
                continue
            local_out[crop_component > 0] = 255
            if highlight_distance > 0:
                white = (hsv[y0:y1, x0:x1, 1] <= 90) & (hsv[y0:y1, x0:x1, 2] >= 155)
                if np.any(white):
                    distance = cv2.distanceTransform((crop_component == 0).astype(np.uint8), cv2.DIST_L2, 3)
                    white = white & (distance <= float(highlight_distance))
                    local_out[white] = 255
            out[y0:y1, x0:x1] = cv2.bitwise_or(out[y0:y1, x0:x1], local_out)
            detected.add(player_id)
    dilate = max(0, int(prep.get("sparse_teammate_player_marker_ignore_dilate", 3)))
    if dilate > 0 and cv2.countNonZero(out) > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1, dilate * 2 + 1))
        out = cv2.dilate(out, kernel, iterations=1)
    return out, sorted(detected)


def fast_yellow_door_ignore_mask(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Find compact yellow door annotations that are not map geometry."""
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    colors = cfg.get("colors", {})
    prep = cfg.get("preprocess", {})
    ranges = colors.get("yellow_door_hsv", [[18, 85, 95, 38, 255, 255]])
    if not isinstance(ranges, list) or not ranges:
        return np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    raw = mask_from_hsv_ranges(image_bgr, ranges, hsv=hsv)
    region, count, labels, stats = _compact_icon_components(raw)
    minimum = max(3, int(prep.get("yellow_door_ignore_min_area", 6)))
    maximum = max(minimum, int(prep.get("yellow_door_ignore_max_area", 600)))
    filtered = np.zeros_like(raw)
    filtered_region = filtered[region]
    for label in range(1, count):
        _x, _y, width, height, area = stats[label]
        ratio = float(width) / max(1.0, float(height))
        if minimum <= int(area) <= maximum and 0.08 <= ratio <= 12.0 and width <= 100 and height <= 100:
            _paint_component(filtered_region, labels, label, stats[label])
    dilate = max(1, int(prep.get("yellow_door_ignore_dilate", 5)))
    return cv2.dilate(filtered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)), iterations=1)


def fast_exit_icon_ignore_mask(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Find compact bright neutral exit/entrance glyphs before segmentation."""
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    prep = cfg.get("preprocess", {})
    colors = cfg.get("colors", {})
    ranges = colors.get("exit_icon_hsv", [[0, 0, 145, 179, 85, 255]])
    raw = mask_from_hsv_ranges(image_bgr, ranges, hsv=hsv)
    # Preserve the fragmented highlights of scaled glyphs; closing joins the
    # icon body without eroding its thin red/gold strokes.
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    region, count, labels, stats = _compact_icon_components(raw)
    minimum = max(8, int(prep.get("exit_icon_ignore_min_area", 18)))
    maximum = max(minimum, int(prep.get("exit_icon_ignore_max_area", 500)))
    max_side = max(12, int(prep.get("exit_icon_ignore_max_side", 56)))
    filtered = np.zeros_like(raw)
    filtered_region = filtered[region]
    for label in range(1, count):
        _x, _y, width, height, area = stats[label]
        ratio = float(width) / max(1.0, float(height))
        if minimum <= int(area) <= maximum and 0.35 <= ratio <= 2.8 and width <= max_side and height <= max_side:
            # Exit glyphs are compact bright neutral blocks, unlike long wall
            # highlights or stair runs.
            _paint_component(filtered_region, labels, label, stats[label])
    dilate = max(1, int(prep.get("exit_icon_ignore_dilate", 3)))
    return cv2.dilate(filtered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)), iterations=1)


def fast_monster_chest_ignore_mask(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
    gold_seed_candidates: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Ignore compact red monster and gold chest/map interaction glyphs."""
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    colors = cfg.get("colors", {})
    prep = cfg.get("preprocess", {})
    configured = colors.get("monster_chest_icon_hsv")
    ranges = configured if isinstance(configured, list) and configured else [
        [0, 80, 60, 10, 255, 255], [170, 80, 60, 179, 255, 255],
        [15, 80, 100, 40, 255, 255],
    ]
    minimum = max(8, int(prep.get("monster_chest_ignore_min_area", 18)))
    maximum = max(minimum, int(prep.get("monster_chest_ignore_max_area", 600)))
    filtered = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for hsv_range in ranges:
        raw = cv2.inRange(hsv, np.array(hsv_range[:3], np.uint8), np.array(hsv_range[3:], np.uint8))
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        region, count, labels, stats = _compact_icon_components(raw)
        filtered_region = filtered[region]
        for label in range(1, count):
            _x, _y, width, height, area = stats[label]
            ratio = float(width) / max(1.0, float(height))
            if minimum <= int(area) <= maximum and 0.25 <= ratio <= 4.0 and width <= 80 and height <= 80:
                _paint_component(filtered_region, labels, label, stats[label])

    # Nightmare chest glyphs are pale purple-gray rather than red or gold.
    # Require compact geometry so the low-saturation room background is not
    # removed together with the icon.
    pale_configured = colors.get("pale_chest_icon_hsv")
    pale_ranges = pale_configured if isinstance(pale_configured, list) and pale_configured else [
        [115, 15, 130, 150, 90, 255],
    ]
    pale_min_area = max(20, int(prep.get("pale_chest_ignore_min_area", 180)))
    pale_max_area = max(pale_min_area, int(prep.get("pale_chest_ignore_max_area", 900)))
    pale_min_width = max(8, int(prep.get("pale_chest_ignore_min_width", 18)))
    pale_max_width = max(pale_min_width, int(prep.get("pale_chest_ignore_max_width", 50)))
    pale_min_height = max(8, int(prep.get("pale_chest_ignore_min_height", 14)))
    pale_max_height = max(pale_min_height, int(prep.get("pale_chest_ignore_max_height", 45)))
    pale_min_aspect = float(prep.get("pale_chest_ignore_min_aspect", 0.70))
    pale_max_aspect = float(prep.get("pale_chest_ignore_max_aspect", 2.00))
    pale_min_density = float(prep.get("pale_chest_ignore_min_density", 0.25))
    for hsv_range in pale_ranges:
        raw = cv2.inRange(hsv, np.array(hsv_range[:3], np.uint8), np.array(hsv_range[3:], np.uint8))
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        region, count, labels, stats = _compact_icon_components(raw)
        filtered_region = filtered[region]
        for label in range(1, count):
            _x, _y, width, height, area = stats[label]
            if width <= 0 or height <= 0:
                continue
            ratio = float(width) / max(1.0, float(height))
            density = float(area) / max(1.0, float(width * height))
            if (
                pale_min_area <= int(area) <= pale_max_area
                and pale_min_width <= width <= pale_max_width
                and pale_min_height <= height <= pale_max_height
                and pale_min_aspect <= ratio <= pale_max_aspect
                and density >= pale_min_density
            ):
                _paint_component(filtered_region, labels, label, stats[label])

    gold_ranges = colors.get("gold_chest_icon_hsv")
    if not isinstance(gold_ranges, list) or not gold_ranges:
        gold_ranges = [[8, 18, 102, 34, 205, 255]]
    gold_min_area = max(12, int(prep.get("gold_chest_ignore_min_area", 24)))
    gold_max_area = max(gold_min_area, int(prep.get("gold_chest_ignore_max_area", 700)))
    gold_min_width = max(5, int(prep.get("gold_chest_ignore_min_width", 10)))
    gold_min_height = max(4, int(prep.get("gold_chest_ignore_min_height", 7)))
    gold_max_side = max(12, int(prep.get("gold_chest_ignore_max_side", 60)))
    gold_min_aspect = float(prep.get("gold_chest_ignore_min_aspect", 1.0))
    gold_max_aspect = float(prep.get("gold_chest_ignore_max_aspect", 2.8))
    gold_min_density = float(prep.get("gold_chest_ignore_min_density", 0.18))
    for hsv_range in gold_ranges:
        raw = cv2.inRange(hsv, np.array(hsv_range[:3], np.uint8), np.array(hsv_range[3:], np.uint8))
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
        for label in range(1, count):
            _x, _y, width, height, area = stats[label]
            if width <= 0 or height <= 0:
                continue
            ratio = float(width) / max(1.0, float(height))
            density = float(area) / max(1.0, float(width * height))
            # Reuse rejected compact gold fragments for edge-only local
            # verification. This does not relax semantic icon segmentation.
            if (gold_seed_candidates is not None
                    and prep.get("edge_gold_chest_weak_seed_enabled", True)
                    and 3 <= int(area) <= gold_max_area
                    and 1 <= width <= gold_max_side and 2 <= height <= gold_max_side):
                gold_seed_candidates.append((int(_x), int(_y), int(width), int(height)))
            if (
                gold_min_area <= int(area) <= gold_max_area
                and gold_min_width <= width <= gold_max_side
                and gold_min_height <= height <= gold_max_side
                and gold_min_aspect <= ratio <= gold_max_aspect
                and density >= gold_min_density
            ):
                _paint_component(filtered, labels, label, stats[label])
    dilate = max(1, int(prep.get("monster_chest_ignore_dilate", 4)))
    return cv2.dilate(filtered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)), iterations=1)


def build_icon_ignore_mask(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Build the union of map-icon ignore regions used before edge extraction."""
    prep = cfg.get("preprocess", {})
    if not bool(prep.get("edge_ignore_icons_enabled", True)):
        return np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    masks = [
        fast_player_marker_ignore_mask(image_bgr, cfg, hsv=hsv),
        fast_yellow_door_ignore_mask(image_bgr, cfg, hsv=hsv),
        fast_monster_chest_ignore_mask(image_bgr, cfg, hsv=hsv),
    ]
    combined = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    for mask in masks:
        if mask.shape[:2] != combined.shape:
            continue
        combined = cv2.bitwise_or(combined, mask)
    if cv2.countNonZero(combined) == 0:
        return combined
    guard = max(0, int(prep.get("edge_ignore_guard_dilate", 1)))
    if guard > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (guard * 2 + 1, guard * 2 + 1))
        combined = cv2.dilate(combined, kernel, iterations=1)
    return combined


def _structure_edge_hsv_gate(hsv: np.ndarray, preprocess_cfg: dict[str, Any]) -> np.ndarray:
    """Return HSV candidates for wall strokes before V-channel Canny."""
    if hsv.size == 0:
        return np.zeros(hsv.shape[:2], dtype=np.uint8)
    neutral = cv2.inRange(
        hsv,
        np.array([
            0,
            0,
            int(preprocess_cfg.get("edge_gate_neutral_v_min", 66)),
        ], dtype=np.uint8),
        np.array([
            179,
            int(preprocess_cfg.get("edge_gate_neutral_s_max", 88)),
            255,
        ], dtype=np.uint8),
    )
    gate = neutral
    if bool(preprocess_cfg.get("edge_gate_warm_enabled", False)):
        warm = cv2.inRange(
            hsv,
            np.array([
                int(preprocess_cfg.get("edge_gate_warm_h_min", 5)),
                int(preprocess_cfg.get("edge_gate_warm_s_min", 28)),
                int(preprocess_cfg.get("edge_gate_warm_v_min", 72)),
            ], dtype=np.uint8),
            np.array([
                int(preprocess_cfg.get("edge_gate_warm_h_max", 26)),
                int(preprocess_cfg.get("edge_gate_warm_s_max", 155)),
                255,
            ], dtype=np.uint8),
        )
        gate = cv2.bitwise_or(gate, warm)
    close_kernel = max(1, int(preprocess_cfg.get("edge_gate_close_kernel", 3))) | 1
    if close_kernel > 1:
        gate = cv2.morphologyEx(
            gate,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel)),
            iterations=1,
        )
    return gate


def build_edge_only_icon_ignore_mask(image_bgr: np.ndarray, cfg: dict[str, Any], *, hsv=None,
                                     player_marker_mask=None, chest_icon_mask=None,
                                     gold_seed_candidates=None) -> np.ndarray:
    """Expand icon footprints without changing semantic masks or counts."""
    prep = cfg.get("preprocess", {})
    if not prep.get("edge_ignore_icons_enabled", True) or not prep.get("edge_icon_local_expansion_enabled", True):
        return np.zeros(image_bgr.shape[:2], np.uint8)
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    if player_marker_mask is None:
        player_marker_mask = fast_player_marker_ignore_mask(image_bgr, cfg, hsv=hsv)
    if gold_seed_candidates is None:
        gold_seed_candidates = []
        detected_chest = fast_monster_chest_ignore_mask(
            image_bgr, cfg, hsv=hsv, gold_seed_candidates=gold_seed_candidates
        )
        if chest_icon_mask is None:
            chest_icon_mask = detected_chest
    elif chest_icon_mask is None:
        chest_icon_mask = fast_monster_chest_ignore_mask(image_bgr, cfg, hsv=hsv)
    return expand_icon_edge_footprints(image_bgr, hsv, player_marker_mask, chest_icon_mask, cfg,
                                       gold_seed_candidates=gold_seed_candidates)


def build_structure_edge_mask(
    image_bgr: np.ndarray,
    map_mask: np.ndarray,
    ignore_mask: np.ndarray | None,
    cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
    icon_ignore_mask: np.ndarray | None = None,
    edge_only_ignore_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Generate the final wall/structure edge after icon suppression."""
    prep = cfg.get("preprocess", {})
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    icon_ignore = (
        icon_ignore_mask
        if icon_ignore_mask is not None
        else build_icon_ignore_mask(image_bgr, cfg, hsv=hsv)
    )
    combined_ignore = icon_ignore if ignore_mask is None else cv2.bitwise_or(ignore_mask, icon_ignore)
    if edge_only_ignore_mask is None:
        edge_only_ignore_mask = build_edge_only_icon_ignore_mask(image_bgr, cfg, hsv=hsv)
    combined_ignore = cv2.bitwise_or(combined_ignore, edge_only_ignore_mask)
    working = image_bgr
    edge_exclusion = combined_ignore
    output_guard = max(0, int(prep.get("edge_output_guard_dilate", 0)))
    if output_guard > 0 and cv2.countNonZero(edge_exclusion) > 0:
        edge_exclusion = cv2.dilate(
            edge_exclusion,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (output_guard * 2 + 1, output_guard * 2 + 1)),
            iterations=1,
        )
    if cv2.countNonZero(combined_ignore) > 0:
        guard = max(0, int(prep.get("edge_inpaint_guard_dilate", 2)))
        if guard > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (guard * 2 + 1, guard * 2 + 1))
            combined_ignore = cv2.dilate(combined_ignore, kernel, iterations=1)
        working = cv2.inpaint(
            image_bgr,
            combined_ignore,
            max(1, int(prep.get("edge_inpaint_radius", 3))),
            cv2.INPAINT_TELEA,
        )
    # Edge generation is image-driven, not a map-mask boundary operation.
    working_hsv = cv2.cvtColor(working, cv2.COLOR_BGR2HSV)
    wall_gate = _structure_edge_hsv_gate(working_hsv, prep)
    content_support = None
    if bool(
        prep.get("edge_clean_template_content_support", False)
        or prep.get("edge_roi_content_support", False)
    ):
        grayscale = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
        saturation = working_hsv[:, :, 1]
        value = working_hsv[:, :, 2]
        content_support = np.where(
            (grayscale >= int(prep.get("edge_content_gray_min", 32)))
            | (
                (value >= int(prep.get("edge_content_v_min", 35)))
                & (saturation >= int(prep.get("edge_content_s_min", 8)))
            ),
            255,
            0,
        ).astype(np.uint8)
        open_kernel = max(1, int(prep.get("edge_content_open_kernel", 1)))
        if open_kernel > 1:
            content_support = cv2.morphologyEx(
                content_support,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel)),
                iterations=max(1, int(prep.get("edge_content_open_iterations", 1))),
            )
        close_kernel = max(1, int(prep.get("edge_content_close_kernel", 5)))
        if close_kernel > 1:
            content_support = cv2.morphologyEx(
                content_support,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel)),
                iterations=max(1, int(prep.get("edge_content_close_iterations", 2))),
            )
        dilate_kernel = max(1, int(prep.get("edge_content_dilate_kernel", 3)))
        if dilate_kernel > 1:
            content_support = cv2.dilate(
                content_support,
                cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_kernel, dilate_kernel)),
                iterations=1,
            )
        wall_gate = cv2.bitwise_and(wall_gate, content_support)
    if bool(prep.get("edge_gate_exclude_strong_yellow", False)):
        hue, saturation, value = cv2.split(working_hsv)
        strong_yellow = (
            (hue >= int(prep.get("edge_gate_yellow_h_min", 12)))
            & (hue <= int(prep.get("edge_gate_yellow_h_max", 35)))
            & (saturation >= int(prep.get("edge_gate_yellow_s_min", 80)))
            & (value >= int(prep.get("edge_gate_yellow_v_min", 100)))
        )
        wall_gate = cv2.bitwise_and(wall_gate, np.where(strong_yellow, 0, 255).astype(np.uint8))
    value_channel = cv2.GaussianBlur(working_hsv[:, :, 2], (3, 3), 0)
    edge = cv2.Canny(
        value_channel,
        int(prep.get("edge_canny1", 22)),
        int(prep.get("edge_canny2", 72)),
    )
    # Canny samples the intensity transition on either side of a wall stroke.
    # Dilating the HSV candidate by one pixel restores the matching edge-side
    # sample and is part of the validated HSV + V-Canny procedure.
    gate_kernel = max(1, int(prep.get("edge_gate_dilate_kernel", 3))) | 1
    if gate_kernel > 1:
        wall_gate = cv2.dilate(
            wall_gate,
            cv2.getStructuringElement(cv2.MORPH_RECT, (gate_kernel, gate_kernel)),
            iterations=1,
        )
    edge = cv2.bitwise_and(edge, wall_gate)
    if content_support is None and map_mask.size > 0 and cv2.countNonZero(map_mask) > 0:
        band_radius = max(1, int(prep.get("edge_candidate_band_radius", 4)))
        band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_radius * 2 + 1, band_radius * 2 + 1))
        support = cv2.dilate(map_mask, band_kernel, iterations=1)
        edge = cv2.bitwise_and(edge, support)
    if bool(prep.get("edge_suppress_strong_yellow", False)):
        hue, saturation, value = cv2.split(working_hsv)
        yellow = np.where(
            (hue >= int(prep.get("edge_strong_yellow_h_min", 17)))
            & (hue <= int(prep.get("edge_strong_yellow_h_max", 35)))
            & (saturation >= int(prep.get("edge_strong_yellow_s_min", 125)))
            & (value >= int(prep.get("edge_strong_yellow_v_min", 135))),
            255,
            0,
        ).astype(np.uint8)
        yellow = cv2.morphologyEx(
            yellow,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
            iterations=1,
        )
        yellow = cv2.dilate(
            yellow,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        edge = cv2.bitwise_and(edge, cv2.bitwise_not(yellow))
    edge = cv2.bitwise_and(edge, cv2.bitwise_not(edge_exclusion))
    edge = cleanup_mask(
        edge,
        kernel_size=max(1, int(prep.get("edge_cleanup_kernel", 1))),
        close_iter=0,
        open_iter=0,
    )
    minimum_area = max(1, int(prep.get("edge_cleanup_min_component_area", 4)))
    minimum_span = max(0, int(prep.get("edge_cleanup_min_component_span", 0)))
    if minimum_span <= 1:
        edge = _filter_components(edge, minimum_area)
    else:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(edge, 8)
        filtered = np.zeros_like(edge)
        for label in range(1, count):
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= minimum_area and max(width, height) >= minimum_span:
                _paint_component(filtered, labels, label, stats[label])
        edge = filtered
    return cv2.bitwise_and(edge, cv2.bitwise_not(edge_exclusion))


def _semantic_marker_fill_regions(marker_mask, radius, marker_bbox, *, tile_size=128):
    """Bound occupied tiles, without excluding any marker pixels.

    Closing needs two radii of source halo. The caller always reads the original
    semantic mask, so adjacent tiles cannot propagate another tile's edits.
    Dense masks retain the single-box path to avoid redundant halos.
    """
    x, y, width, height = marker_bbox
    if width <= 0 or height <= 0:
        return ()
    if width <= tile_size and height <= tile_size:
        return (marker_bbox,)
    if cv2.countNonZero(marker_mask[y:y+height, x:x+width]) > 16384:
        return (marker_bbox,)
    points = cv2.findNonZero(marker_mask[y:y+height, x:x+width])
    if points is None:
        return ()
    points = points.reshape(-1, 2)
    columns = (width + tile_size - 1) // tile_size
    keys = (points[:, 1] // tile_size) * columns + points[:, 0] // tile_size
    regions = []
    for key in np.unique(keys):
        local = points[keys == key]
        left, top = local.min(axis=0)
        right, bottom = local.max(axis=0)
        regions.append((x+int(left), y+int(top), int(right-left+1), int(bottom-top+1)))
    halo = 2 * max(1, int(radius))
    h, w = marker_mask.shape
    def work(rect):
        rx, ry, rw, rh = rect
        return (min(w, rx+rw+halo)-max(0, rx-halo)) * (min(h, ry+rh+halo)-max(0, ry-halo))
    if sum(work(rect) for rect in regions) >= .85 * work(marker_bbox):
        return (marker_bbox,)
    return tuple(regions)


def _fill_semantic_marker_holes(
    masked_clean_mask: np.ndarray,
    player_marker_mask: np.ndarray,
    *,
    radius: int,
    marker_bbox: tuple[int, int, int, int] | None = None,
    regions: tuple[tuple[int, int, int, int], ...] | None = None,
) -> np.ndarray:
    """Restore only holes whose cleaned semantic neighborhood surrounds them."""
    x, y, width, height = marker_bbox if marker_bbox is not None else cv2.boundingRect(player_marker_mask)
    if width == 0 or height == 0:
        return masked_clean_mask
    radius = max(1, int(radius))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    # Only marker pixels can change. Closing reads through dilation and
    # erosion, so retain TWO kernel radii around their bounding rectangle.
    # Clipping at the original image edge retains OpenCV's border behavior.
    halo = 2 * radius
    # This is a geometry-only restoration: the marker color never acts as a
    # room/corridor cue. Only a hole fully surrounded by the same cleaned
    # semantic mask can be restored.
    result = masked_clean_mask.copy()
    for x, y, width, height in (regions if regions is not None else ((x,y,width,height),)):
        x0, y0 = max(0, x-halo), max(0, y-halo)
        x1 = min(masked_clean_mask.shape[1], x+width+halo)
        y1 = min(masked_clean_mask.shape[0], y+height+halo)
        source = masked_clean_mask[y0:y1, x0:x1]
        if regions is not None:
            if cv2.countNonZero(source) == 0:
                continue
            # Only erosion outputs inside the target are consumed. Its input
            # needs one radius; dilation's original input needs two radii.
            dilated = cv2.dilate(source, kernel)
            ex0, ey0 = max(0, x-radius), max(0, y-radius)
            ex1 = min(masked_clean_mask.shape[1], x+width+radius)
            ey1 = min(masked_clean_mask.shape[0], y+height+radius)
            surrounded = cv2.erode(dilated[ey0-y0:ey1-y0, ex0-x0:ex1-x0], kernel)
            x0, y0 = ex0, ey0
        else:
            surrounded = cv2.morphologyEx(source, cv2.MORPH_CLOSE, kernel, iterations=1)
        target = np.s_[y:y+height, x:x+width]
        candidate = cv2.bitwise_and(
            surrounded[y-y0:y-y0+height, x-x0:x-x0+width], player_marker_mask[target])
        cv2.bitwise_or(result[target], candidate, dst=result[target])
    return result


def remove_unreliable_edge_boundaries(
    edge_mask: np.ndarray,
    uncertain_mask: np.ndarray,
    *,
    guard_radius: int = 1,
    trusted_support_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Discard edges that touch fog or deliberately ignored map annotations."""
    if cv2.countNonZero(edge_mask) == 0 or cv2.countNonZero(uncertain_mask) == 0:
        return edge_mask
    radius = max(0, int(guard_radius))
    if radius:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        uncertain_mask = cv2.dilate(uncertain_mask, kernel, iterations=1)
    filtered = cv2.bitwise_and(edge_mask, cv2.bitwise_not(uncertain_mask))
    if trusted_support_mask is not None and cv2.countNonZero(trusted_support_mask) > 0:
        trusted = trusted_support_mask
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
            trusted = cv2.dilate(trusted, kernel, iterations=1)
        filtered = cv2.bitwise_or(filtered, cv2.bitwise_and(edge_mask, trusted))
    return filtered


def conservative_edge_background_support(
    hsv: np.ndarray,
    map_mask: np.ndarray,
    ignore_mask: np.ndarray,
    preprocess_cfg: dict[str, Any],
) -> np.ndarray:
    """Find only deep, stable exterior pixels allowed to retain map outlines.

    This support is intentionally weaker than known_background_mask: it is
    used solely to retain a true map/background edge during matching and never
    becomes negative semantic evidence.
    """
    if cv2.countNonZero(map_mask) == 0:
        return np.zeros_like(map_mask)
    value = hsv[:, :, 2]
    maximum = int(preprocess_cfg.get("edge_background_v_max", 55))
    saturation_maximum = int(preprocess_cfg.get("edge_background_s_max", 88))
    radius = max(1, int(preprocess_cfg.get("edge_background_max_distance", 4)))
    candidate = np.where(
        (value <= maximum) & (hsv[:, :, 1] <= saturation_maximum),
        255,
        0,
    ).astype(np.uint8)
    near_structure = cv2.dilate(
        map_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)),
    )
    candidate = cv2.bitwise_and(candidate, near_structure)
    candidate = cv2.bitwise_and(candidate, cv2.bitwise_not(map_mask))
    candidate = cv2.bitwise_and(candidate, cv2.bitwise_not(ignore_mask))
    minimum_area = max(1, int(preprocess_cfg.get("edge_background_min_area", 24)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((candidate > 0).astype(np.uint8), connectivity=8)
    support = np.zeros_like(candidate)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= minimum_area:
            support[labels == label] = 255
    return support


def known_background_from_dark_rim(
    image_bgr: np.ndarray,
    map_mask: np.ndarray,
    ignore_mask: np.ndarray,
    colors_cfg: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Return only the deep background rim immediately outside visible structure."""
    if cv2.countNonZero(map_mask) == 0:
        return np.zeros_like(map_mask)
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    dark_max = int(colors_cfg.get("known_background_v_max", colors_cfg.get("dark_background_v_max", 45)))
    dark = np.where(value <= dark_max, 255, 0).astype(np.uint8)
    radius = max(1, int(preprocess_cfg.get("known_background_max_distance", 16)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    near_structure = cv2.dilate(map_mask, kernel)
    rim = cv2.bitwise_and(dark, near_structure)
    rim = cv2.bitwise_and(rim, cv2.bitwise_not(map_mask))
    rim = cv2.bitwise_and(rim, cv2.bitwise_not(ignore_mask))
    return cleanup_mask(rim, 3, close_iter=1, open_iter=0)


def compute_photometric_features(image_bgr: np.ndarray, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute the vectorized V6 appearance and multi-scale gradient features."""
    v6 = cfg.get("fog_background_v6", cfg.get("preprocess", {}).get("fog_background_v6", {}))
    if not isinstance(v6, dict):
        v6 = {}
    rgb_kernel = max(1, int(v6.get("rgb_median_kernel", 3))) | 1
    feature_kernel = max(1, int(v6.get("feature_median_kernel", 5))) | 1
    smooth = cv2.medianBlur(image_bgr, rgb_kernel) if rgb_kernel > 1 else image_bgr
    rgb = cv2.cvtColor(smooth, cv2.COLOR_BGR2RGB).astype(np.float32)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
    r, g, b = (rgb[:, :, i] for i in range(3))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    boff = b - (r + g) * 0.5
    med = lambda x: cv2.medianBlur(x.astype(np.float32), feature_kernel) if feature_kernel > 1 else x.astype(np.float32)
    y5, c5, b5 = med(y), med(chroma), med(boff)
    s5, v5 = med(hsv[:, :, 1]), med(hsv[:, :, 2])
    small_sigma = float(v6.get("gradient_small_sigma", 1.2))
    large_sigma = float(v6.get("gradient_large_sigma", 4.0))
    sobel_kernel = int(v6.get("sobel_kernel", 3))
    sobel_scale = float(v6.get("sobel_scale", 0.125))
    ys = cv2.GaussianBlur(y, (0, 0), small_sigma)
    yl = cv2.GaussianBlur(y, (0, 0), large_sigma)
    def grad(src: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=sobel_kernel, scale=sobel_scale)
        gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=sobel_kernel, scale=sobel_scale)
        return cv2.magnitude(gx, gy)
    g1, g4 = grad(ys), grad(yl)
    eps = float(v6.get("gradient_ratio_epsilon", 0.5))
    rg = g4 / (g1 + eps)
    active = (g1 >= float(v6.get("gradient_active_threshold", 1.5))).astype(np.float32)
    occupancy_window = max(1, int(v6.get("gradient_occupancy_window", 15))) | 1
    pg15 = cv2.boxFilter(active, cv2.CV_32F, (occupancy_window, occupancy_window), normalize=True)
    std_window = max(1, int(v6.get("local_std_window", 11))) | 1
    mean = cv2.boxFilter(y, cv2.CV_32F, (std_window, std_window), normalize=True)
    mean2 = cv2.boxFilter(y * y, cv2.CV_32F, (std_window, std_window), normalize=True)
    std11 = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    return {"S5": s5, "V5": v5, "Y5": y5, "C5": c5, "Boff5": b5,
            "G1": g1, "G4": g4, "Rg": rg, "Pg15": pg15, "Std11": std11}


def _masked_reconstruction(seed: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Binary geodesic reconstruction by dilation, with no per-pixel Python loop."""
    current = cv2.bitwise_and(seed, candidate)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    while True:
        grown = cv2.bitwise_and(cv2.dilate(current, kernel), candidate)
        if np.array_equal(grown, current):
            return current
        current = grown


def _filter_components(mask: np.ndarray, min_area: int, *, anchor: np.ndarray | None = None,
                       min_anchor: int = 0) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    out = np.zeros_like(mask)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        anchors = int(np.count_nonzero(anchor[labels == label])) if anchor is not None else min_anchor
        if area >= min_area and anchors >= min_anchor:
            out[labels == label] = 255
    return out


def segment_fog_background_v6(image_bgr: np.ndarray, map_mask: np.ndarray,
                              ignore_mask: np.ndarray | None, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """V6 structure-anchored photometric fog/background segmentation."""
    v6 = cfg.get("fog_background_v6", cfg.get("preprocess", {}).get("fog_background_v6", {}))
    if not isinstance(v6, dict):
        v6 = {}
    shape = map_mask.shape
    ignore = ignore_mask if ignore_mask is not None else np.zeros(shape, np.uint8)
    safe_k = max(1, int(v6.get("structure_safe_dilate_kernel", 3))) | 1
    safe = cv2.dilate(map_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (safe_k, safe_k)),
                      iterations=max(1, int(v6.get("structure_safe_dilate_iterations", 1))))
    domain = cv2.bitwise_not(cv2.bitwise_or(safe, ignore))
    d = cv2.distanceTransform((safe == 0).astype(np.uint8), cv2.DIST_L2, 5)
    f = compute_photometric_features(image_bgr, cfg)
    S, V, Y, C, B = (f[k] for k in ("S5", "V5", "Y5", "C5", "Boff5"))
    G1, Rg, Pg, Std = f["G1"], f["Rg"], f["Pg15"], f["Std11"]
    dom = domain > 0
    shell_hard = dom & (d > 0) & (d <= float(v6.get("fog_shell_hard_distance_max", 2.0)))
    shell_soft = dom & (d > float(v6.get("fog_shell_soft_distance_min", 2.0))) & (d <= float(v6.get("fog_shell_soft_distance_max", 5.0))) & (
        (G1 >= float(v6.get("fog_shell_G1_min", 1.2))) | (Std >= float(v6.get("fog_shell_Std11_min", 0.8))) |
        (S >= float(v6.get("fog_shell_S_min", 82))) | (C >= float(v6.get("fog_shell_C_min", 17.0))) | (B >= float(v6.get("fog_shell_Boff_min", 13.5))))
    core_seed = dom & (
        (S >= float(v6.get("fog_core_S_direct_min", 92)))
        | ((S >= float(v6.get("fog_core_S_joint_min", 88)))
           & (C >= float(v6.get("fog_core_C_min", 19.0)))
           & (B >= float(v6.get("fog_core_Boff_min", 14.5))))
    )
    core_candidate = dom & (S >= float(v6.get("fog_core_candidate_S_min", 84))) & ((C >= float(v6.get("fog_core_candidate_C_min", 17.5))) | (B >= float(v6.get("fog_core_candidate_Boff_min", 13.5))))
    fog_core = _masked_reconstruction(core_seed.astype(np.uint8) * 255, core_candidate.astype(np.uint8) * 255)
    core_k = max(1, int(v6.get("fog_core_dilate_kernel", 3))) | 1
    fog_core = cv2.dilate(fog_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (core_k, core_k)), iterations=max(1, int(v6.get("fog_core_dilate_iterations", 1))))
    blend_seed = dom & (
        ((Y >= float(v6.get("fog_blend_seed_Y_min", 50))) | (V >= float(v6.get("fog_blend_seed_V_min", 62))))
        & ((C >= float(v6.get("fog_blend_seed_C_min", 18.5))) | (B >= float(v6.get("fog_blend_seed_Boff_min", 14.5))))
        & (G1 >= float(v6.get("fog_blend_seed_G1_min", 2.2)))
        & ((Rg >= float(v6.get("fog_blend_seed_Rg_min", 0.45))) | (Pg >= float(v6.get("fog_blend_seed_Pg15_min", 0.28))))
    )
    blend_candidate = dom & (
        ((Y >= float(v6.get("fog_blend_candidate_Y_min", 47))) | (V >= float(v6.get("fog_blend_candidate_V_min", 59))))
        & ((C >= float(v6.get("fog_blend_candidate_C_min", 17.0))) | (B >= float(v6.get("fog_blend_candidate_Boff_min", 13.5))))
        & (G1 >= float(v6.get("fog_blend_candidate_G1_min", 1.4)))
        & ((Rg >= float(v6.get("fog_blend_candidate_Rg_min", 0.36))) | (Pg >= float(v6.get("fog_blend_candidate_Pg15_min", 0.18))))
    )
    fog_blend = _masked_reconstruction(blend_seed.astype(np.uint8) * 255, blend_candidate.astype(np.uint8) * 255)
    fog_veto = np.where(shell_hard | shell_soft | (fog_core > 0) | (fog_blend > 0), 255, 0).astype(np.uint8)
    anchor_zone = dom & (d >= float(v6.get("bg_anchor_distance_min", 4.0))) & (d <= float(v6.get("bg_anchor_distance_max", 16.0)))
    anchor_seed = anchor_zone & (fog_veto == 0) & (S <= float(v6.get("bg_anchor_S_max", 89))) & (Y <= float(v6.get("bg_anchor_Y_max", 49))) & (V <= float(v6.get("bg_anchor_V_max", 61))) & (C <= float(v6.get("bg_anchor_C_max", 20.0))) & (B <= float(v6.get("bg_anchor_Boff_max", 16.0))) & (G1 <= float(v6.get("bg_anchor_G1_max", 2.4))) & (Std <= float(v6.get("bg_anchor_Std11_max", 1.3)))
    anchor_seed_u8 = _filter_components(anchor_seed.astype(np.uint8) * 255, int(v6.get("bg_anchor_min_component_area", 12)))
    bg_candidate = dom & (fog_veto == 0) & (d >= float(v6.get("bg_candidate_distance_min", 3.0)))
    bg_candidate &= (S <= float(v6.get("bg_candidate_S_max", 92))) & (Y <= float(v6.get("bg_candidate_Y_max", 52)))
    bg_candidate &= (V <= float(v6.get("bg_candidate_V_max", 64))) & (C <= float(v6.get("bg_candidate_C_max", 21.0)))
    bg_candidate &= (B <= float(v6.get("bg_candidate_Boff_max", 16.5)))
    narrow = (Rg <= float(v6.get("bg_candidate_narrow_edge_Rg_max", 0.40))) & (Pg <= float(v6.get("bg_candidate_narrow_edge_Pg15_max", 0.22)))
    bg_candidate &= (G1 <= float(v6.get("bg_candidate_G1_max", 3.2))) | narrow
    bg_full = _masked_reconstruction(anchor_seed_u8, bg_candidate.astype(np.uint8) * 255)
    bg_full = _filter_components(bg_full, int(v6.get("bg_component_min_area", 24)), anchor=anchor_seed_u8 > 0, min_anchor=int(v6.get("bg_component_min_anchor_pixels", 12)))
    bg_hard = (bg_full > 0) & (d >= float(v6.get("bg_hard_distance_min", 5.0))) & (S <= float(v6.get("bg_hard_S_max", 90))) & (C <= float(v6.get("bg_hard_C_max", 20.0))) & (B <= float(v6.get("bg_hard_Boff_max", 16.0)))
    conf = np.clip((d - float(v6.get("bg_conf_distance_zero", 3.0))) / max(1e-6, float(v6.get("bg_conf_distance_full", 8.0)) - float(v6.get("bg_conf_distance_zero", 3.0))), 0, 1).astype(np.float32)
    conf *= (bg_full > 0).astype(np.float32)
    fog = np.where(dom & ~bg_hard, 255, 0).astype(np.uint8)
    debug = {"M_safe": safe, "distance_transform": d, "fog_shell_hard": shell_hard.astype(np.uint8)*255, "fog_shell_soft": shell_soft.astype(np.uint8)*255, "fog_core_seed": core_seed.astype(np.uint8)*255, "fog_core": fog_core, "fog_blend_seed": blend_seed.astype(np.uint8)*255, "fog_blend": fog_blend, "fog_veto": fog_veto, "bg_anchor_zone": anchor_zone.astype(np.uint8)*255, "bg_anchor_seed": anchor_seed_u8, "bg_candidate": bg_candidate.astype(np.uint8)*255, "bg_full": bg_full, "bg_hard": bg_hard.astype(np.uint8)*255, "bg_confidence": conf, **f}
    return fog, bg_full, conf, debug


def _fog_background_mode(cfg: dict[str, Any]) -> str:
    mode = str(cfg.get("segmentation_mode", "")).strip().lower()
    if mode in {"legacy", "v6", "v7"}:
        return mode
    v7_cfg = cfg.get("fog_background_v7", {})
    if bool(cfg.get("enable_fog_background_v7", False) or (isinstance(v7_cfg, dict) and v7_cfg.get("enabled", False))):
        return "v7"
    v6_cfg = cfg.get("fog_background_v6", cfg.get("preprocess", {}).get("fog_background_v6", {}))
    if bool(cfg.get("enable_fog_background_v6", False) or (isinstance(v6_cfg, dict) and v6_cfg.get("enabled", False))):
        return "v6"
    return "legacy"


def _infer_fog_background(
    image_bgr: np.ndarray,
    room_mask: np.ndarray,
    corridor_mask: np.ndarray,
    ignore_mask: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, np.ndarray] | None]:
    mode = _fog_background_mode(cfg)
    map_mask = cv2.bitwise_or(room_mask, corridor_mask)
    if mode == "v7":
        result = segment_fog_background_v7(
            image_bgr, room_mask, corridor_mask, ignore_mask, cfg.get("fog_background_v7", {})
        )
        # Keep the main program consistent with the annotation pre-label:
        # validated BG plus wall-edge recovery are accepted as the displayed
        # and matching background proposal. Weak Fog outside this proposal is
        # not promoted to BG.
        edge_candidate = result.debug_features.get("bg_edge_candidate", np.zeros_like(result.bg_full_mask))
        annotation_bg = cv2.bitwise_or(result.bg_full_mask, edge_candidate)
        annotation_bg = cv2.bitwise_and(annotation_bg, cv2.bitwise_not(result.fog_mask))
        annotation_bg = cv2.bitwise_and(annotation_bg, cv2.bitwise_not(ignore_mask))
        debug = dict(result.debug_features)
        debug["annotation_bg_proposal"] = annotation_bg
        debug["known_background_mask"] = annotation_bg
        debug["fog_mask_strong"] = result.fog_mask
        return annotation_bg, result.bg_full_mask, result.bg_confidence_map, debug
    if mode == "v6":
        _fog, bg_full, confidence, debug = segment_fog_background_v6(image_bgr, map_mask, ignore_mask, cfg)
        return debug["bg_hard"], bg_full, confidence, debug
    known = known_background_from_dark_rim(
        image_bgr, map_mask, ignore_mask, cfg.get("colors", {}), cfg.get("preprocess", {})
    )
    return known, None, None, None


def stair_mask_from_stripes(image_bgr: np.ndarray, prep: dict[str, Any]) -> np.ndarray:
    """Extract neutral horizontal and vertical stripe evidence from a map ROI."""
    cfg = prep.get("stairs", {})
    out = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    if not isinstance(cfg, dict) or not bool(cfg.get("enabled", False)):
        return out

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(
        cv2.GaussianBlur(gray, (3, 3), 0),
        int(cfg.get("edge_canny1", 50)),
        int(cfg.get("edge_canny2", 120)),
    )
    line_length = max(2, int(cfg.get("line_min_length", 3)))
    horizontal = cv2.morphologyEx(
        edges,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (line_length, 1)),
    )
    vertical = cv2.morphologyEx(
        edges,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_length)),
    )
    return cv2.bitwise_or(horizontal, vertical)


def segment_map(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    *,
    ignore_mask: np.ndarray | None = None,
    semantic_fill_mask: np.ndarray | None = None,
    infer_known_background: bool = True,
    structure_only: bool = False,
    include_stairs: bool | None = None,
    exclude_unknown_edges: bool = False,
    hsv: np.ndarray | None = None,
    icon_ignore_mask: np.ndarray | None = None,
    edge_only_ignore_mask: np.ndarray | None = None,
) -> SegmentationResult:
    colors = cfg.get("colors", {})
    prep = cfg.get("preprocess", {})
    kernel_size = int(prep.get("morph_kernel", 3))
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    if icon_ignore_mask is None:
        icon_ignore_mask = build_icon_ignore_mask(image_bgr, cfg, hsv=hsv)
    if edge_only_ignore_mask is None:
        edge_only_ignore_mask = build_edge_only_icon_ignore_mask(image_bgr, cfg, hsv=hsv)
    if cv2.countNonZero(icon_ignore_mask) > 0:
        ignore_mask = icon_ignore_mask if ignore_mask is None else cv2.bitwise_or(ignore_mask, icon_ignore_mask)
    corridor = mask_from_hsv_ranges(image_bgr, colors.get("corridor_hsv", []), hsv=hsv)
    room = mask_from_hsv_ranges(image_bgr, colors.get("room_hsv", []), hsv=hsv)
    should_extract_stairs = not structure_only and (include_stairs is None or include_stairs)
    processing_bbox: tuple[int, int, int, int] | None = None
    can_crop = (
        ignore_mask is not None
        and not should_extract_stairs
        and bool(cfg.get("local_segmentation_static_ignore_crop_enabled", True))
    )
    if can_crop:
        raw_structure = cv2.bitwise_or(corridor, room)
        raw_structure = cv2.bitwise_and(raw_structure, cv2.bitwise_not(ignore_mask))
        x, y, width, height = cv2.boundingRect(raw_structure)
        if width > 0 and height > 0:
            background_radius = (
                max(1, int(prep.get("known_background_max_distance", 16)))
                if infer_known_background and not structure_only
                else 0
            )
            halo = max(8, background_radius + 4, 4 * (kernel_size // 2))
            x0 = max(0, x - halo)
            y0 = max(0, y - halo)
            x1 = min(image_bgr.shape[1], x + width + halo)
            y1 = min(image_bgr.shape[0], y + height + halo)
            processing_bbox = (x0, y0, x1, y1)
            corridor = corridor[y0:y1, x0:x1]
            room = room[y0:y1, x0:x1]
            image_bgr = image_bgr[y0:y1, x0:x1]
            hsv = hsv[y0:y1, x0:x1]
            ignore_mask_local = ignore_mask[y0:y1, x0:x1]
            semantic_fill_mask_local = (
                semantic_fill_mask[y0:y1, x0:x1] if semantic_fill_mask is not None else None
            )
        else:
            ignore_mask_local = ignore_mask
            semantic_fill_mask_local = semantic_fill_mask
    else:
        ignore_mask_local = ignore_mask
        semantic_fill_mask_local = semantic_fill_mask
    stairs = stair_mask_from_stripes(image_bgr, prep) if should_extract_stairs else np.zeros(
        image_bgr.shape[:2], dtype=np.uint8
    )
    corridor = cleanup_mask(corridor, kernel_size)
    room = cleanup_mask(room, kernel_size)
    if bool(prep.get("suppress_fog_like_corridor_enabled", True)):
        corridor = suppress_fog_like_corridor_components(corridor, room, image_bgr, prep, hsv=hsv)
    vis = visible_mask(image_bgr, colors, hsv=hsv)
    if ignore_mask_local is not None:
        inv_ignore = cv2.bitwise_not(ignore_mask_local)
        corridor = cv2.bitwise_and(corridor, inv_ignore)
        room = cv2.bitwise_and(room, inv_ignore)
        stairs = cv2.bitwise_and(stairs, inv_ignore)
        vis = cv2.bitwise_and(vis, inv_ignore)
    else:
        ignore_mask_local = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    if semantic_fill_mask_local is None:
        semantic_fill_mask_local = np.zeros_like(ignore_mask_local)
    else:
        semantic_fill_mask_local = cv2.bitwise_and(semantic_fill_mask_local, ignore_mask_local)
    fill_enabled = bool(prep.get("semantic_player_marker_fill_enabled", True))
    marker_bbox = cv2.boundingRect(semantic_fill_mask_local) if fill_enabled else (0, 0, 0, 0)
    if marker_bbox[2] > 0 and marker_bbox[3] > 0:
        fill_radius = max(1, int(prep.get("semantic_player_marker_fill_max_distance", 20)))
        fill_regions = (_semantic_marker_fill_regions(semantic_fill_mask_local, fill_radius, marker_bbox)
                        if prep.get("semantic_marker_fill_tiles_enabled", False) else None)
        corridor = _fill_semantic_marker_holes(
            corridor,
            semantic_fill_mask_local,
            radius=fill_radius,
            marker_bbox=marker_bbox,
            regions=fill_regions,
        )
        room = _fill_semantic_marker_holes(
            room,
            semantic_fill_mask_local,
            radius=fill_radius,
            marker_bbox=marker_bbox,
            regions=fill_regions,
        )
        overlap = cv2.bitwise_and(corridor, room)
        corridor = cv2.bitwise_and(corridor, cv2.bitwise_not(overlap))
        room = cv2.bitwise_and(room, cv2.bitwise_not(overlap))
        # The ignore operation cleared visibility before semantic recovery.
        # Restore visibility only where one unambiguous semantic class was
        # recovered, otherwise map_mask would punch the same hole back out.
        vis = cv2.bitwise_or(vis, cv2.bitwise_and(cv2.bitwise_or(corridor, room), semantic_fill_mask_local))
    map_mask = cv2.bitwise_or(corridor, room)
    map_mask = cv2.bitwise_and(map_mask, vis)
    edge = build_structure_edge_mask(
        image_bgr,
        map_mask,
        ignore_mask_local,
        cfg,
        hsv=hsv,
        icon_ignore_mask=(
            icon_ignore_mask[y0:y1, x0:x1]
            if processing_bbox is not None
            else icon_ignore_mask
        ),
        edge_only_ignore_mask=(
            edge_only_ignore_mask[y0:y1, x0:x1]
            if processing_bbox is not None else edge_only_ignore_mask
        ),
    )
    bg_full = None
    bg_confidence = None
    v6_debug = None
    if infer_known_background and not structure_only and _fog_background_mode(cfg) in {"v6", "v7"}:
        known_background, bg_full, bg_confidence, v6_debug = _infer_fog_background(
            image_bgr, room, corridor, ignore_mask_local, cfg
        )
    # known_background is observation-side negative evidence. A clean template
    # is complete structure and must never infer this channel from its colors.
    elif infer_known_background and not structure_only:
        known_background = known_background_from_dark_rim(
            image_bgr,
            map_mask,
            ignore_mask_local,
            colors,
            prep,
            hsv=hsv,
        )
    else:
        known_background = np.zeros_like(map_mask)
    valid = cv2.bitwise_or(map_mask, known_background)
    unknown = cv2.bitwise_not(cv2.bitwise_or(valid, ignore_mask_local))
    if exclude_unknown_edges and bool(prep.get("edge_filter_unknown_boundaries", False)):
        unreliable = cv2.bitwise_or(unknown, ignore_mask_local)
        edge_background = conservative_edge_background_support(hsv, map_mask, ignore_mask_local, prep)
        edge = remove_unreliable_edge_boundaries(
            edge,
            unreliable,
            guard_radius=int(prep.get("edge_unknown_boundary_guard", 2)),
            trusted_support_mask=cv2.bitwise_or(known_background, edge_background),
        )
    if processing_bbox is not None:
        x0, y0, x1, y1 = processing_bbox
        full_shape = ignore_mask.shape

        def expand(mask: np.ndarray) -> np.ndarray:
            out = np.zeros(full_shape, dtype=mask.dtype)
            out[y0:y1, x0:x1] = mask
            return out

        corridor = expand(corridor)
        room = expand(room)
        map_mask = expand(map_mask)
        edge = expand(edge)
        stairs = expand(stairs)
        vis = expand(vis)
        known_background = expand(known_background)
        if bg_full is not None:
            bg_full = expand(bg_full)
        if bg_confidence is not None:
            bg_confidence = expand(bg_confidence)
        if v6_debug is not None:
            local_shape = (y1 - y0, x1 - x0)
            v6_debug = {key: expand(value) if isinstance(value, np.ndarray) and value.shape == local_shape else value for key, value in v6_debug.items()}
        valid = cv2.bitwise_or(map_mask, known_background)
        unknown = cv2.bitwise_not(cv2.bitwise_or(valid, ignore_mask))
    elif ignore_mask is None:
        ignore_mask = ignore_mask_local
    return SegmentationResult(
        corridor,
        room,
        map_mask,
        edge,
        stairs,
        vis,
        valid,
        unknown,
        ignore_mask,
        known_background,
        bg_full,
        bg_confidence,
        v6_debug,
    )


def apply_additional_ignore_mask(
    image_bgr: np.ndarray,
    segmentation: SegmentationResult,
    ignore_mask: np.ndarray,
    cfg: dict[str, Any],
    *,
    infer_known_background: bool = True,
    edge_only_ignore_mask: np.ndarray | None = None,
) -> SegmentationResult:
    """Apply a late-arriving ignore mask without repeating HSV segmentation."""
    colors = cfg.get("colors", {})
    prep = cfg.get("preprocess", {})
    inv_ignore = cv2.bitwise_not(ignore_mask)
    corridor = cv2.bitwise_and(segmentation.corridor_mask, inv_ignore)
    room = cv2.bitwise_and(segmentation.room_mask, inv_ignore)
    stairs = cv2.bitwise_and(segmentation.stair_mask, inv_ignore)
    vis = cv2.bitwise_and(segmentation.visible_mask, inv_ignore)
    map_mask = cv2.bitwise_and(cv2.bitwise_or(corridor, room), vis)
    edge = build_structure_edge_mask(image_bgr, map_mask, ignore_mask, cfg,
                                     edge_only_ignore_mask=edge_only_ignore_mask)
    bg_full = None
    bg_confidence = None
    v6_debug = None
    if infer_known_background and _fog_background_mode(cfg) in {"v6", "v7"}:
        known_background, bg_full, bg_confidence, v6_debug = _infer_fog_background(
            image_bgr, room, corridor, ignore_mask, cfg
        )
    else:
        known_background = known_background_from_dark_rim(image_bgr, map_mask, ignore_mask, colors, prep) if infer_known_background else np.zeros_like(map_mask)
    valid = cv2.bitwise_or(map_mask, known_background)
    unknown = cv2.bitwise_not(cv2.bitwise_or(valid, ignore_mask))
    return SegmentationResult(
        corridor, room, map_mask, edge, stairs, vis, valid, unknown, ignore_mask, known_background,
        bg_full, bg_confidence, v6_debug
    )


def add_known_background_evidence(
    image_bgr: np.ndarray,
    segmentation: SegmentationResult,
    cfg: dict[str, Any],
) -> SegmentationResult:
    """Add the negative-evidence channel only when geometric review needs it."""
    ignore_mask = segmentation.ignore_mask
    if ignore_mask is None:
        ignore_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    bg_full = None
    bg_confidence = None
    v6_debug = None
    if _fog_background_mode(cfg) in {"v6", "v7"}:
        known_background, bg_full, bg_confidence, v6_debug = _infer_fog_background(
            image_bgr, segmentation.room_mask, segmentation.corridor_mask, ignore_mask, cfg
        )
    else:
        known_background = known_background_from_dark_rim(image_bgr, segmentation.map_mask, ignore_mask, cfg.get("colors", {}), cfg.get("preprocess", {}))
    valid = cv2.bitwise_or(segmentation.map_mask, known_background)
    unknown = cv2.bitwise_not(cv2.bitwise_or(valid, ignore_mask))
    return SegmentationResult(
        segmentation.corridor_mask,
        segmentation.room_mask,
        segmentation.map_mask,
        segmentation.edge_mask,
        segmentation.stair_mask,
        segmentation.visible_mask,
        valid,
        unknown,
        ignore_mask,
        known_background,
        bg_full,
        bg_confidence,
        v6_debug,
    )
