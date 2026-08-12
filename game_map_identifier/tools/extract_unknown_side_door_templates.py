from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import imread_unicode, imwrite_unicode


@dataclass(frozen=True)
class Candidate:
    score: float
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    marker_center: tuple[float, float] | None
    marker_distance: float | None


def prepare_door_match_image(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Neutralize saturated route/player overlays so the door's white/gray glyph
    # dominates the match.
    saturated = (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 100)
    cleaned = gray.copy()
    cleaned[saturated] = 20
    cleaned = cv2.GaussianBlur(cleaned, (3, 3), 0)
    bright = cv2.threshold(cleaned, max(80, int(np.percentile(cleaned, 88))), 255, cv2.THRESH_BINARY)[1]
    edges = cv2.Canny(cleaned, 45, 135)
    return cv2.bitwise_or(bright, edges)


def load_known_templates() -> dict[str, list[tuple[str, np.ndarray]]]:
    template_dir = ROOT / "assets" / "icons" / "side_door_templates"
    templates: dict[str, list[tuple[str, np.ndarray]]] = {}
    for path in sorted(template_dir.glob("*_side_door.png")):
        image = imread_unicode(path)
        if image is None:
            continue
        prepared = prepare_door_match_image(image)
        # Crop a little tighter than 48x48 for matching so background/route
        # differences do not dominate.
        prepared = prepared[8:40, 8:40]
        map_id = path.name[:6]
        if prepared.size > 0:
            templates.setdefault(map_id, []).append((path.stem, prepared))
    return templates


def crop_center_with_padding(image: np.ndarray, center: tuple[float, float], size: int) -> np.ndarray:
    half = size // 2
    cx, cy = int(round(center[0])), int(round(center[1]))
    h, w = image.shape[:2]
    out = np.zeros((size, size, 3), dtype=image.dtype)

    src_x1 = max(0, cx - half)
    src_y1 = max(0, cy - half)
    src_x2 = min(w, cx + half)
    src_y2 = min(h, cy + half)
    dst_x1 = src_x1 - (cx - half)
    dst_y1 = src_y1 - (cy - half)
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)
    out[dst_y1:dst_y2, dst_x1:dst_x2] = image[src_y1:src_y2, src_x1:src_x2]
    return out


def map_id_from_name(path: Path) -> str | None:
    match = re.match(r"^(map_\d+)", path.stem)
    return match.group(1) if match else None


def find_player_marker_centers(image: np.ndarray) -> list[tuple[float, float, float]]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (45, 80, 80), (90, 255, 255))
    yellow = cv2.inRange(hsv, (15, 80, 100), (45, 255, 255))
    mask = cv2.bitwise_or(green, yellow)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    h, w = image.shape[:2]
    out: list[tuple[float, float, float]] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 20 or area > max(2500, w * h * 0.015):
            continue
        if bw < 5 or bh < 5 or bw > 90 or bh > 90:
            continue
        cx, cy = cents[i]
        out.append((float(cx), float(cy), float(area)))
    return out


def find_side_door_candidates(
    image: np.ndarray,
    known_templates: dict[str, list[tuple[str, np.ndarray]]] | None = None,
    map_id: str | None = None,
) -> list[Candidate]:
    if known_templates:
        selected_templates = list(known_templates.get(map_id or "", []))
        # Include a few common orientations as fallback without exploding cost.
        for fallback_id in ("map_01", "map_03", "map_10", "map_13"):
            selected_templates.extend(known_templates.get(fallback_id, []))
        template_candidates = find_template_match_candidates(image, selected_templates[:5])
        if template_candidates:
            return template_candidates

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    markers = find_player_marker_centers(image)

    low_sat = hsv[:, :, 1] <= 105
    bright = gray >= 105
    white_mask = np.where(low_sat & bright, 255, 0).astype(np.uint8)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(white_mask, 8)

    h, w = image.shape[:2]
    candidates: list[Candidate] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 10 or area > 1100:
            continue
        if bw < 3 or bh < 3 or bw > 55 or bh > 55:
            continue
        aspect = bw / max(bh, 1)
        if aspect < 0.18 or aspect > 5.5:
            continue

        cx, cy = cents[i]
        patch_gray = gray[y : y + bh, x : x + bw]
        if patch_gray.size == 0:
            continue
        contrast = float(patch_gray.max() - patch_gray.min())
        density = float(area / max(bw * bh, 1))
        compact = max(0.0, 1.0 - abs(math.log(max(aspect, 1e-3))) / 2.5)
        edge_near = 1.0 - min(1.0, min(cx, cy, w - cx, h - cy) / max(min(w, h) * 0.45, 1.0))

        marker_center: tuple[float, float] | None = None
        marker_distance: float | None = None
        marker_score = 0.0
        if markers:
            distances = [(math.hypot(cx - mx, cy - my), mx, my, area_m) for mx, my, area_m in markers]
            dist, mx, my, _area_m = min(distances, key=lambda t: t[0])
            marker_center = (float(mx), float(my))
            marker_distance = float(dist)
            if 8 <= dist <= 95:
                marker_score = math.exp(-((dist - 35.0) / 35.0) ** 2)

        # Door icons are compact white/gray glyphs near the player/start marker.
        score = (
            0.28 * density
            + 0.18 * compact
            + 0.18 * min(1.0, contrast / 100.0)
            + 0.14 * edge_near
            + 0.22 * marker_score
        )
        if marker_score <= 0 and score < 0.58:
            continue
        if score < 0.42:
            continue
        candidates.append(
            Candidate(
                score=float(score),
                center=(float(cx), float(cy)),
                bbox=(int(x), int(y), int(bw), int(bh)),
                marker_center=marker_center,
                marker_distance=marker_distance,
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def find_template_match_candidates(image: np.ndarray, known_templates: list[tuple[str, np.ndarray]]) -> list[Candidate]:
    search = prepare_door_match_image(image)
    markers = find_player_marker_centers(image)
    h, w = search.shape[:2]
    candidates: list[Candidate] = []
    if not markers:
        return candidates

    search_windows: list[tuple[int, int, int, int]] = []
    for mx, my, _area in markers[:6]:
        radius = 120
        x1 = max(0, int(round(mx - radius)))
        y1 = max(0, int(round(my - radius)))
        x2 = min(w, int(round(mx + radius)))
        y2 = min(h, int(round(my + radius)))
        if x2 - x1 >= 32 and y2 - y1 >= 32:
            search_windows.append((x1, y1, x2 - x1, y2 - y1))

    for _name, template in known_templates:
        for scale in (0.65, 0.8, 1.0, 1.2):
            tpl = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            th, tw = tpl.shape[:2]
            if th < 10 or tw < 10:
                continue
            for win_x, win_y, win_w, win_h in search_windows:
                if th > win_h or tw > win_w:
                    continue
                roi = search[win_y : win_y + win_h, win_x : win_x + win_w]
                try:
                    res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                except cv2.error:
                    continue
                for _ in range(2):
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val < 0.22:
                        break
                    x, y = int(max_loc[0] + win_x), int(max_loc[1] + win_y)
                    cx = x + tw / 2
                    cy = y + th / 2

                    marker_center: tuple[float, float] | None = None
                    marker_distance: float | None = None
                    marker_score = 0.0
                    distances = [(math.hypot(cx - mx, cy - my), mx, my) for mx, my, _area_m in markers]
                    dist, mx, my = min(distances, key=lambda t: t[0])
                    marker_center = (float(mx), float(my))
                    marker_distance = float(dist)
                    if 7 <= dist <= 105:
                        marker_score = math.exp(-((dist - 34.0) / 42.0) ** 2)

                    patch = search[y : y + th, x : x + tw]
                    edge_density = float((patch > 0).mean()) if patch.size else 0.0
                    density_score = math.exp(-abs(edge_density - 0.30) / 0.24)
                    border_score = 1.0 - min(1.0, min(cx, cy, w - cx, h - cy) / max(min(w, h) * 0.45, 1.0))
                    score = 0.62 * max(0.0, float(max_val)) + 0.18 * marker_score + 0.12 * density_score + 0.08 * border_score
                    if marker_score <= 0 and max_val < 0.38:
                        score *= 0.65
                    if score >= 0.33:
                        candidates.append(
                            Candidate(
                                score=float(score),
                                center=(float(cx), float(cy)),
                                bbox=(int(x), int(y), int(tw), int(th)),
                                marker_center=marker_center,
                                marker_distance=marker_distance,
                            )
                        )

                    sx1 = max(0, int(max_loc[0]) - tw // 2)
                    sy1 = max(0, int(max_loc[1]) - th // 2)
                    sx2 = min(res.shape[1], int(max_loc[0]) + tw // 2)
                    sy2 = min(res.shape[0], int(max_loc[1]) + th // 2)
                    res[sy1:sy2, sx1:sx2] = -1

    # Non-maximum suppression by center distance.
    candidates.sort(key=lambda c: c.score, reverse=True)
    kept: list[Candidate] = []
    for candidate in candidates:
        if all(math.hypot(candidate.center[0] - k.center[0], candidate.center[1] - k.center[1]) > 18 for k in kept):
            kept.append(candidate)
        if len(kept) >= 8:
            break
    return kept


def draw_debug(image: np.ndarray, candidate: Candidate | None, source_name: str) -> np.ndarray:
    out = image.copy()
    cv2.putText(out, source_name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    if candidate is None:
        cv2.putText(out, "no candidate", (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
        return out

    x, y, w, h = candidate.bbox
    cx, cy = candidate.center
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.drawMarker(out, (int(round(cx)), int(round(cy))), (0, 0, 255), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
    if candidate.marker_center is not None:
        mx, my = candidate.marker_center
        cv2.circle(out, (int(round(mx)), int(round(my))), 11, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.line(out, (int(round(cx)), int(round(cy))), (int(round(mx)), int(round(my))), (255, 180, 0), 1, cv2.LINE_AA)
    cv2.putText(out, f"score={candidate.score:.2f}", (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def make_contact_sheet(items: list[tuple[str, np.ndarray]], cell_size: int = 112, cols: int = 8) -> np.ndarray:
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * cell_size, cols * cell_size, 3), (24, 24, 24), dtype=np.uint8)
    for idx, (label, crop) in enumerate(items):
        row = idx // cols
        col = idx % cols
        x = col * cell_size
        y = row * cell_size
        preview = cv2.resize(crop, (80, 80), interpolation=cv2.INTER_NEAREST)
        sheet[y + 6 : y + 86, x + 16 : x + 96] = preview
        cv2.drawMarker(sheet, (x + 56, y + 46), (0, 255, 255), cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
        cv2.putText(sheet, label[:15], (x + 4, y + 104), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
    return sheet


def main() -> int:
    sample_dir = ROOT / "assets" / "samples" / "game_roi"
    output_dir = ROOT / "assets" / "icons" / "unknown_side_door_templates"
    debug_dir = output_dir / "debug"
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    crop_size = 48
    max_per_map = 8
    per_map: dict[str, list[dict[str, object]]] = {}
    contact_items: list[tuple[str, np.ndarray]] = []
    known_templates = load_known_templates()

    samples = sorted(sample_dir.glob("*.png"))
    detections: dict[str, list[tuple[Candidate, Path, np.ndarray]]] = {}
    processed_per_map: dict[str, int] = {}
    for sample_path in samples:
        map_id = map_id_from_name(sample_path)
        if map_id is None:
            continue
        if len(detections.get(map_id, [])) >= max_per_map * 2 and processed_per_map.get(map_id, 0) >= 18:
            continue
        processed_per_map[map_id] = processed_per_map.get(map_id, 0) + 1
        image = imread_unicode(sample_path)
        if image is None:
            continue
        candidates = find_side_door_candidates(image, known_templates, map_id)
        if not candidates:
            continue
        detections.setdefault(map_id, []).append((candidates[0], sample_path, image))

    for map_id, items in sorted(detections.items()):
        items.sort(key=lambda t: t[0].score, reverse=True)
        kept: list[dict[str, object]] = []
        for idx, (candidate, sample_path, image) in enumerate(items[:max_per_map], start=1):
            crop = crop_center_with_padding(image, candidate.center, crop_size)
            out_name = f"{map_id}_unknown_{idx:02d}.png"
            out_path = output_dir / out_name
            imwrite_unicode(out_path, crop)

            debug = draw_debug(image, candidate, sample_path.name)
            debug_path = debug_dir / f"{map_id}_unknown_{idx:02d}_debug.png"
            imwrite_unicode(debug_path, debug)

            contact_items.append((f"{map_id}_{idx:02d}", crop))
            kept.append(
                {
                    "template_image": str(out_path.relative_to(ROOT)).replace("\\", "/"),
                    "source_image": str(sample_path.relative_to(ROOT)).replace("\\", "/"),
                    "debug_image": str(debug_path.relative_to(ROOT)).replace("\\", "/"),
                    "center": [round(candidate.center[0], 2), round(candidate.center[1], 2)],
                    "bbox": list(candidate.bbox),
                    "score": round(candidate.score, 4),
                    "marker_center": None
                    if candidate.marker_center is None
                    else [round(candidate.marker_center[0], 2), round(candidate.marker_center[1], 2)],
                    "marker_distance": None if candidate.marker_distance is None else round(candidate.marker_distance, 2),
                }
            )
        per_map[map_id] = kept

    manifest = {
        "template_size": crop_size,
        "max_per_map": max_per_map,
        "description": "Unknown side-door icon templates extracted from real game ROI screenshots. These are candidate crops and should be reviewed.",
        "templates": per_map,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sheet = make_contact_sheet(contact_items)
    sheet_path = output_dir / "unknown_side_door_templates_sheet.png"
    imwrite_unicode(sheet_path, sheet)

    print(f"samples={len(samples)}")
    print(f"maps={len(per_map)}")
    print(f"templates={len(contact_items)}")
    print(f"manifest={manifest_path}")
    print(f"sheet={sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
