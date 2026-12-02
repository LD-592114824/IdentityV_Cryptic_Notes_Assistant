from __future__ import annotations

import cv2
import numpy as np

from .masked_matcher import LocalizationResult
from .utils import draw_label, imwrite_unicode, to_bgr


# OpenCV images use BGR. These values exactly match the viewer toolbar's RGB
# colors: Fog #37aa37, Known BG #aa419e, Structure #d2912d, Transition #1eaade.
FOG_OVERLAY_BGR = (55, 170, 55)
KNOWN_BG_OVERLAY_BGR = (158, 65, 170)
STRUCTURE_OVERLAY_BGR = (45, 145, 210)
TRANSITION_OVERLAY_BGR = (222, 170, 30)


def draw_candidates(template_image: np.ndarray, result: LocalizationResult) -> np.ndarray:
    out = template_image.copy()
    for idx, candidate in enumerate(result.top_k_candidates, 1):
        x, y = candidate.top_left
        color = (0, 255, 255) if idx == 1 else (0, 160, 255)
        if result.observation_shape is not None:
            obs_h, obs_w = result.observation_shape
            rw = int(round(obs_w * candidate.scale))
            rh = int(round(obs_h * candidate.scale))
            cv2.rectangle(out, (int(x), int(y)), (int(x + rw), int(y + rh)), color, 2, cv2.LINE_AA)
        cv2.circle(out, (int(x), int(y)), 8, color, -1, cv2.LINE_AA)
        draw_label(out, f"{idx}:{candidate.score:.3f}", (int(x) + 10, int(y) - 6), color)
    display_player = result.player_position_in_template_crop or result.player_position_in_template
    if display_player is not None:
        px, py = display_player
        cv2.circle(out, (int(round(px)), int(round(py))), 12, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (int(round(px)), int(round(py))), 18, (0, 0, 255), 2, cv2.LINE_AA)
        draw_label(out, "player", (int(px) + 16, int(py) - 10), (0, 255, 255))
    return out


def draw_player_candidates(roi: np.ndarray, candidates: list[tuple[float, float, float, tuple[int, int, int, int], float]]) -> np.ndarray:
    out = roi.copy()
    for idx, (area, cx, cy, rect, score) in enumerate(candidates[:12], 1):
        x, y, w, h = rect
        color = (0, 255, 0) if idx == 1 else (0, 200, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.circle(out, (int(round(cx)), int(round(cy))), 5, color, -1, cv2.LINE_AA)
        draw_label(out, f"{idx}:{area:.0f}/{score:.2f}", (x, max(18, y - 4)), color)
    return out


def _candidate_score_lines(candidate, rank: int) -> list[str]:
    value = lambda name: getattr(candidate, name, None)
    fmt = lambda item: "-" if item is None else f"{float(item):.3f}"
    x, y = candidate.top_left
    lines = [
        f"#{rank:02d} final={candidate.score:.3f}",
        f"pos=({x},{y}) scale={candidate.scale:.4f}",
        f"corr={candidate.corridor_score:.3f} room={candidate.room_score:.3f}",
        f"edge={candidate.edge_score:.3f} stair={candidate.stair_score:.3f}",
        f"stage1={fmt(value('stage1_score'))} review={fmt(value('review_score'))}",
    ]
    if value("semantic_consistency") is not None:
        lines.append(
            "sem={} dir={} p={} r={}".format(
                fmt(value("semantic_consistency")),
                fmt(value("directional_chamfer_score")),
                fmt(value("edge_precision")),
                fmt(value("edge_recall")),
            )
        )
    return lines


def draw_candidate_cards(
    template_image: np.ndarray,
    result: LocalizationResult,
    *,
    columns: int = 4,
    card_size: tuple[int, int] = (360, 330),
    candidates: list | None = None,
    rejected: set[tuple[int, int, int]] | None = None,
    conflict_by_identity: dict[tuple[int, int, int], int] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Render one inspectable score card per localization candidate."""
    card_width, card_height = card_size
    candidates = result.top_k_candidates if candidates is None else candidates
    if not candidates:
        return np.zeros((card_height, card_width, 3), dtype=np.uint8), []
    observation_shape = result.observation_shape or (1, 1)
    obs_h, obs_w = observation_shape
    cards: list[np.ndarray] = []
    for rank, candidate in enumerate(candidates, 1):
        x, y = (int(candidate.top_left[0]), int(candidate.top_left[1]))
        patch_w = max(1, int(round(obs_w * candidate.scale)))
        patch_h = max(1, int(round(obs_h * candidate.scale)))
        padding = max(24, int(round(min(patch_w, patch_h) * 0.08)))
        left = max(0, x - padding)
        top = max(0, y - padding)
        right = min(template_image.shape[1], x + patch_w + padding)
        bottom = min(template_image.shape[0], y + patch_h + padding)
        crop = template_image[top:bottom, left:right].copy()
        if crop.size == 0:
            crop = np.zeros((1, 1, 3), dtype=np.uint8)
        identity = (int(candidate.top_left[0]), int(candidate.top_left[1]), int(round(float(candidate.scale) * 1000000)))
        is_rejected = rejected is not None and identity in rejected
        color = (0, 0, 255) if is_rejected else ((0, 255, 255) if rank == 1 else (0, 190, 255))
        cv2.rectangle(crop, (x - left, y - top), (x - left + patch_w, y - top + patch_h), color, 2, cv2.LINE_AA)
        preview_height = 210
        scale = min((card_width - 12) / crop.shape[1], preview_height / crop.shape[0])
        preview = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        card = np.full((card_height, card_width, 3), (17, 24, 32), dtype=np.uint8)
        px = (card_width - preview.shape[1]) // 2
        py = max(4, (preview_height - preview.shape[0]) // 2 + 4)
        card[py : py + preview.shape[0], px : px + preview.shape[1]] = preview
        for line_index, line in enumerate(_candidate_score_lines(candidate, rank)):
            cv2.putText(card, line, (8, 232 + line_index * 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1, cv2.LINE_AA)
        if is_rejected:
            pixels = int((conflict_by_identity or {}).get(identity, 0))
            cv2.putText(card, f"REJECTED: BG conflict ({pixels}px)", (8, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (50, 80, 255), 1, cv2.LINE_AA)
        cards.append(card)
    rows = int(np.ceil(len(cards) / max(1, columns)))
    grid = np.full((rows * card_height, columns * card_width, 3), (8, 12, 18), dtype=np.uint8)
    for index, card in enumerate(cards):
        row, column = divmod(index, columns)
        grid[row * card_height : (row + 1) * card_height, column * card_width : (column + 1) * card_width] = card
    return grid, cards


def _shift_player_candidates(candidates, offset: tuple[int, int], shape: tuple[int, int]):
    ox, oy = offset
    h, w = shape
    shifted = []
    for area, cx, cy, rect, score in candidates:
        x, y, rw, rh = rect
        sx, sy = x - ox, y - oy
        scx, scy = cx - ox, cy - oy
        if sx + rw < 0 or sy + rh < 0 or sx >= w or sy >= h:
            continue
        shifted.append((area, scx, scy, (int(sx), int(sy), int(rw), int(rh)), score))
    return shifted


def _mask_on_canvas(
    mask: np.ndarray | None,
    canvas_shape: tuple[int, int],
    offset: tuple[int, int],
) -> np.ndarray:
    canvas = np.zeros(canvas_shape, dtype=np.uint8)
    if mask is None or mask.size == 0:
        return canvas
    if mask.shape[:2] == canvas_shape:
        return mask.copy()
    x, y = (int(offset[0]), int(offset[1]))
    x0, y0 = max(0, x), max(0, y)
    x1 = min(canvas_shape[1], x + mask.shape[1])
    y1 = min(canvas_shape[0], y + mask.shape[0])
    if x1 <= x0 or y1 <= y0:
        return canvas
    source_x, source_y = x0 - x, y0 - y
    canvas[y0:y1, x0:x1] = mask[
        source_y : source_y + (y1 - y0),
        source_x : source_x + (x1 - x0),
    ]
    return canvas


def draw_fog_background_overlay(
    original_roi: np.ndarray,
    fog_mask: np.ndarray,
    known_background_mask: np.ndarray,
    *,
    map_mask: np.ndarray | None = None,
    transition_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Overlay the final fog/background split, including transition pixels."""
    tint = original_roi.copy()
    fog = fog_mask > 0
    background = known_background_mask > 0
    if map_mask is not None:
        tint[map_mask > 0] = STRUCTURE_OVERLAY_BGR
    tint[fog] = FOG_OVERLAY_BGR
    tint[background] = KNOWN_BG_OVERLAY_BGR
    if transition_mask is not None:
        # Transition is a first-class visibility state. Draw it last so it
        # remains visible even when the independent Fog/BG heads overlap it.
        tint[np.asarray(transition_mask) > 0] = TRANSITION_OVERLAY_BGR
    out = cv2.addWeighted(original_roi, 0.58, tint, 0.42, 0.0)
    # The viewer renders the legend in its fixed toolbar, outside this image.
    # Keep saved overlays exactly the ROI dimensions for coordinate alignment.
    return out


def save_debug_images(
    output_dir,
    *,
    roi,
    original_roi=None,
    segmentation,
    ignore_mask,
    player_detection,
    template_image,
    result,
    full: bool = True,
    player_marker_ignore_mask=None,
    teammate_player_marker_ignore_mask=None,
    yellow_door_ignore_mask=None,
    monster_chest_ignore_mask=None,
    edge_only_icon_ignore_mask=None,
    mask_offset: tuple[int, int] = (0, 0),
    preprocess_cfg: dict | None = None,
    candidate_rejections: list[dict] | None = None,
    candidate_background_mask: np.ndarray | None = None,
    candidate_template_mask: np.ndarray | None = None,
    candidate_border_padding: int = 0,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if result.player_roi is not None and player_detection.center is not None:
        ox = int(round(player_detection.center[0] - result.player_roi[0]))
        oy = int(round(player_detection.center[1] - result.player_roi[1]))
    else:
        ox = 0
        oy = 0
    shifted_candidates = _shift_player_candidates(player_detection.candidates, (ox, oy), roi.shape[:2])
    strong_fog = (
        segmentation.v6_debug.get("fog_mask_strong")
        if segmentation.v6_debug and isinstance(segmentation.v6_debug.get("fog_mask_strong"), np.ndarray)
        else None
    )
    display_fog = strong_fog if strong_fog is not None else (
        segmentation.unknown_mask if segmentation.unknown_mask is not None else np.zeros_like(segmentation.visible_mask)
    )
    images = {
        "roi": roi,
        "corridor_mask": segmentation.corridor_mask,
        "room_mask": segmentation.room_mask,
        "map_mask": segmentation.map_mask,
        "visible_mask": segmentation.visible_mask,
        "valid_mask": segmentation.valid_mask if segmentation.valid_mask is not None else segmentation.visible_mask,
        # For the user-facing debug viewer, keep Unknown/Fog consistent with
        # the conservative production display: only strong Fog evidence is
        # rendered. The full internal unknown mask remains available to the
        # matcher through SegmentationResult.
        "unknown_mask": display_fog,
        "fog_mask": display_fog,
        "known_background_mask": (
            segmentation.known_background_mask
            if segmentation.known_background_mask is not None
            else np.zeros_like(segmentation.visible_mask)
        ),
        "edge_mask": segmentation.edge_mask,
        "edge_after_ignore_mask": segmentation.edge_mask,
        "stair_mask": segmentation.stair_mask,
        "ignore_mask": ignore_mask,
        "player_candidates": draw_player_candidates(roi, shifted_candidates),
        "candidates_on_template": draw_candidates(template_image, result),
    }
    if segmentation.bg_full_mask is not None:
        images["BG_full"] = segmentation.bg_full_mask
    if segmentation.bg_confidence_map is not None:
        images["bg_confidence"] = np.clip(segmentation.bg_confidence_map * 255.0, 0, 255).astype(np.uint8)
    if segmentation.v6_debug:
        for name, value in segmentation.v6_debug.items():
            if not isinstance(value, np.ndarray) or value.shape[:2] != segmentation.map_mask.shape[:2]:
                continue
            if value.dtype == np.uint8:
                images[name] = value
            else:
                finite = np.nan_to_num(value.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                low, high = float(finite.min(initial=0)), float(finite.max(initial=0))
                images[name] = np.zeros(finite.shape, np.uint8) if high <= low else np.clip(
                    (finite - low) * 255.0 / (high - low), 0, 255
                ).astype(np.uint8)
    if player_marker_ignore_mask is not None:
        images["player_marker_ignore_mask"] = player_marker_ignore_mask
    if teammate_player_marker_ignore_mask is not None:
        images["teammate_player_marker_ignore_mask"] = teammate_player_marker_ignore_mask
    if yellow_door_ignore_mask is not None:
        images["yellow_door_ignore_mask"] = yellow_door_ignore_mask
    if monster_chest_ignore_mask is not None:
        images["monster_chest_ignore_mask"] = monster_chest_ignore_mask
    if edge_only_icon_ignore_mask is not None:
        images["edge_only_icon_ignore_mask"] = edge_only_icon_ignore_mask
    if original_roi is not None:
        images["original_roi"] = original_roi
        canvas_shape = original_roi.shape[:2]
        full_fog = _mask_on_canvas(display_fog, canvas_shape, mask_offset)
        full_background = _mask_on_canvas(segmentation.known_background_mask, canvas_shape, mask_offset)
        full_map = _mask_on_canvas(segmentation.map_mask, canvas_shape, mask_offset)
        images["fog_background_on_original_roi"] = draw_fog_background_overlay(
            original_roi,
            full_fog,
            full_background,
        )
        images["three_state_on_original_roi"] = draw_fog_background_overlay(
            original_roi,
            full_fog,
            full_background,
            map_mask=full_map,
        )
    if not full:
        # Keep the two requested segmentation results available even when a
        # caller asks for the lightweight debug set.
        keep = {
            "candidates_on_template",
            "fog_background_on_original_roi",
            "three_state_on_original_roi",
            "edge_after_ignore_mask",
        }
        images = {name: image for name, image in images.items() if name in keep}
    paths: dict[str, str] = {}
    for name, image in images.items():
        path = output_dir / f"{name}.png"
        imwrite_unicode(path, to_bgr(image))
        paths[name] = str(path)
    if full:
        rejected = {
            (int(item.get("top_left", [0, 0])[0]), int(item.get("top_left", [0, 0])[1]), int(round(float(item.get("scale", 0.0)) * 1000000)))
            for item in (candidate_rejections or [])
        }
        all_candidates = result.debug_candidates or result.top_k_candidates
        conflict_counts = {
            (int(item.get("top_left", [0, 0])[0]), int(item.get("top_left", [0, 0])[1]), int(round(float(item.get("scale", 0.0)) * 1000000))): int(item.get("conflict_pixels", 0))
            for item in (candidate_rejections or [])
        }
        candidate_grid, candidate_cards = draw_candidate_cards(
            template_image, result, candidates=all_candidates, rejected=rejected,
            conflict_by_identity=conflict_counts,
        )
        grid_path = output_dir / "candidate_score_grid.png"
        imwrite_unicode(grid_path, to_bgr(candidate_grid))
        paths["candidate_score_grid"] = str(grid_path)
        # A direct replay/debug rerun may reuse an output directory. Remove
        # stale cards from an earlier run so the viewer never shows candidates
        # that are not present in this result.
        for stale in output_dir.glob("candidate_[0-9][0-9]*.png"):
            try:
                stale.unlink()
            except OSError:
                pass
        for index, card in enumerate(candidate_cards, 1):
            candidate = all_candidates[index - 1]
            identity = (int(candidate.top_left[0]), int(candidate.top_left[1]), int(round(float(candidate.scale) * 1000000)))
            suffix = "_rejected" if identity in rejected else ""
            card_path = output_dir / f"candidate_{index:02d}{suffix}.png"
            imwrite_unicode(card_path, to_bgr(card))
            paths[f"candidate_{index:02d}"] = str(card_path)
            if candidate_background_mask is not None and identity in conflict_counts:
                conflict_image = _candidate_conflict_image(
                    template_image, candidate, candidate_template_mask, candidate_background_mask, candidate_border_padding
                )
                conflict_path = output_dir / f"candidate_{index:02d}_bg_conflict.png"
                imwrite_unicode(conflict_path, to_bgr(conflict_image))
                paths[f"candidate_{index:02d}_bg_conflict"] = str(conflict_path)
    return paths


def _candidate_conflict_image(template_image: np.ndarray, candidate, template_mask: np.ndarray | None, background_mask: np.ndarray, padding: int) -> np.ndarray:
    """Render template structure and the exact ROI BG overlap for one candidate."""
    out = template_image.copy()
    # The candidate's template structure is the full template canvas mask; the
    # overlap is placed at candidate top_left against the scaled observation.
    x, y = int(candidate.top_left[0]) + int(padding), int(candidate.top_left[1]) + int(padding)
    scaled_bg = cv2.resize(background_mask, None, fx=float(candidate.scale), fy=float(candidate.scale), interpolation=cv2.INTER_NEAREST)
    h = min(scaled_bg.shape[0], out.shape[0] - max(0, y))
    w = min(scaled_bg.shape[1], out.shape[1] - max(0, x))
    if h <= 0 or w <= 0:
        return out
    sx, sy = max(0, -x), max(0, -y)
    dx, dy = max(0, x), max(0, y)
    h = min(h, scaled_bg.shape[0] - sy)
    w = min(w, scaled_bg.shape[1] - sx)
    conflict = scaled_bg[sy:sy+h, sx:sx+w] > 0
    if template_mask is not None:
        local_template = template_mask[dy:dy+h, dx:dx+w] > 0
        conflict &= local_template
    # Use a visible red box/overlay for the candidate's BG-overlap footprint.
    roi = out[dy:dy+h, dx:dx+w]
    roi[conflict] = (0.25 * roi[conflict] + 0.75 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.rectangle(out, (dx, dy), (dx + w - 1, dy + h - 1), (0, 0, 255), 2, cv2.LINE_AA)
    return out
