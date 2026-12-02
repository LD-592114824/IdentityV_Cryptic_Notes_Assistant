from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
LOCALIZER_ROOT = REPO_ROOT / "game_map_localizer"
DEBUG_ROOT = PROJECT_ROOT / "assets" / "debug" / "semantic_cv_location"
OUTPUT_ROOT = PROJECT_ROOT / "assets" / "debug" / "semantic_cv_one_vs_two_pass_segmentation"

if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from src.color_segmenter import (  # noqa: E402
    SegmentationResult,
    fast_monster_chest_ignore_mask,
    fast_player_marker_ignore_mask,
    fast_yellow_door_ignore_mask,
    segment_map,
)
from src.ignore_regions import build_static_ignore_mask  # noqa: E402
from src.roi_extractor import component_content_bbox  # noqa: E402
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, timestamp  # noqa: E402


SESSION_RE = re.compile(r"(?P<map>(?:nightmare|map)_\d{2})_(?P<floor>1st|2nd|b1)$")


@dataclass(frozen=True)
class SessionInfo:
    path: Path
    profile: str
    map_id: str
    floor: str
    roi_size: tuple[int, int]
    area_ratio: float
    bbox: tuple[int, int, int, int]


def _crop_segmentation(segmentation: SegmentationResult, bbox: tuple[int, int, int, int]) -> SegmentationResult:
    x, y, w, h = bbox
    region = np.s_[y : y + h, x : x + w]
    return SegmentationResult(
        corridor_mask=segmentation.corridor_mask[region],
        room_mask=segmentation.room_mask[region],
        map_mask=segmentation.map_mask[region],
        edge_mask=segmentation.edge_mask[region],
        stair_mask=segmentation.stair_mask[region],
        visible_mask=segmentation.visible_mask[region],
        valid_mask=segmentation.valid_mask[region] if segmentation.valid_mask is not None else None,
        unknown_mask=segmentation.unknown_mask[region] if segmentation.unknown_mask is not None else None,
        ignore_mask=segmentation.ignore_mask[region] if segmentation.ignore_mask is not None else None,
        known_background_mask=(
            segmentation.known_background_mask[region]
            if segmentation.known_background_mask is not None
            else None
        ),
        bg_full_mask=segmentation.bg_full_mask[region] if segmentation.bg_full_mask is not None else None,
        bg_confidence_map=(
            segmentation.bg_confidence_map[region]
            if segmentation.bg_confidence_map is not None
            else None
        ),
        v6_debug=None,
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _parse_session(path: Path) -> tuple[str, str] | None:
    match = SESSION_RE.search(path.name)
    if not match:
        return None
    return match.group("map"), match.group("floor")


def collect_sessions(debug_root: Path) -> list[SessionInfo]:
    sessions: list[SessionInfo] = []
    for path in debug_root.iterdir():
        if (
            not path.is_dir()
            or not (path / "input_roi.png").exists()
            or not (path / "config_runtime.json").exists()
        ):
            continue
        parsed = _parse_session(path)
        if parsed is None:
            continue
        map_id, floor = parsed
        if map_id.startswith("nightmare_"):
            profile = "nightmare"
        elif map_id.startswith("map_"):
            profile = "difficulty"
        else:
            continue
        result = _read_json(path / "result.json")
        runtime = _read_json(path / "config_runtime.json")
        raw_size = result.get("roi_rect") or runtime.get("map_roi") or []
        try:
            w, h = int(raw_size[2]), int(raw_size[3])
        except Exception:
            image = imread_unicode(path / "input_roi.png")
            if image is None:
                continue
            h, w = image.shape[:2]
        raw_bbox = result.get("observation_bbox") or result.get("roi_pre_crop_bbox") or [0, 0, w, h]
        try:
            x, y, bw, bh = [int(v) for v in raw_bbox[:4]]
        except Exception:
            x, y, bw, bh = 0, 0, w, h
        area_ratio = max(0.0, min(1.0, (bw * bh) / max(1.0, float(w * h))))
        sessions.append(
            SessionInfo(
                path=path,
                profile=profile,
                map_id=map_id,
                floor=floor,
                roi_size=(w, h),
                area_ratio=area_ratio,
                bbox=(x, y, bw, bh),
            )
        )
    return sessions


def choose_diverse(candidates: list[SessionInfo], count: int) -> list[SessionInfo]:
    if len(candidates) <= count:
        return sorted(candidates, key=lambda item: item.area_ratio)
    ordered = sorted(candidates, key=lambda item: item.area_ratio)
    chosen: list[SessionInfo] = []
    used_paths: set[Path] = set()
    used_map_floor: set[tuple[str, str]] = set()
    used_maps: set[str] = set()
    targets = [i / max(1, count - 1) for i in range(count)]
    for target in targets:
        target_index = int(round(target * (len(ordered) - 1)))
        target_ratio = ordered[target_index].area_ratio
        ranked = sorted(
            ordered,
            key=lambda item: (
                abs(item.area_ratio - target_ratio)
                + (0.25 if (item.map_id, item.floor) in used_map_floor else 0.0)
                + (0.10 if item.map_id in used_maps else 0.0),
                item.path.stat().st_mtime * -1.0,
            ),
        )
        for item in ranked:
            if item.path in used_paths:
                continue
            chosen.append(item)
            used_paths.add(item.path)
            used_map_floor.add((item.map_id, item.floor))
            used_maps.add(item.map_id)
            break
    return sorted(chosen, key=lambda item: item.area_ratio)


def _segmentation_inputs(roi: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    static_ignore = build_static_ignore_mask(roi.shape, cfg)
    player_marker_ignore = fast_player_marker_ignore_mask(roi, cfg)
    yellow_door_ignore = fast_yellow_door_ignore_mask(roi, cfg)
    monster_chest_ignore = fast_monster_chest_ignore_mask(roi, cfg)
    semantic_annotation_ignore = cv2.bitwise_or(
        cv2.bitwise_or(player_marker_ignore, yellow_door_ignore),
        monster_chest_ignore,
    )
    base_ignore = cv2.bitwise_or(static_ignore, semantic_annotation_ignore)
    return semantic_annotation_ignore, base_ignore


def _segment(roi: np.ndarray, cfg: dict[str, Any], semantic_fill_mask: np.ndarray, ignore_mask: np.ndarray) -> SegmentationResult:
    return segment_map(
        roi,
        cfg,
        ignore_mask=ignore_mask,
        semantic_fill_mask=semantic_fill_mask,
        infer_known_background=False,
        structure_only=False,
        include_stairs=float(cfg.get("stair_weight", 0.0)) > 0.0,
        exclude_unknown_edges=True,
    )


def run_one_vs_two(session: SessionInfo, out_dir: Path) -> dict[str, Any]:
    roi = imread_unicode(session.path / "input_roi.png")
    if roi is None:
        raise RuntimeError(f"cannot read ROI: {session.path / 'input_roi.png'}")
    cfg = _read_json(session.path / "config_runtime.json")
    if not cfg:
        raise RuntimeError(f"missing config_runtime.json: {session.path}")
    cfg.setdefault("preprocess", {})["roi_pre_crop_resegment_enabled"] = False
    semantic_fill, ignore = _segmentation_inputs(roi, cfg)
    padding = int(cfg.get("preprocess", {}).get("crop_padding", 16))
    min_area = int(cfg.get("preprocess", {}).get("min_map_area", 300))
    pre_crop_padding = int(cfg.get("preprocess", {}).get("roi_pre_crop_padding", 16))
    pre_crop_min_area = int(cfg.get("preprocess", {}).get("roi_pre_crop_min_area", min_area))
    pre_crop_keep_area_ratio = float(cfg.get("preprocess", {}).get("roi_pre_crop_keep_area_ratio", 0.08))

    first_started = time.perf_counter()
    first_full = _segment(roi, cfg, semantic_fill, ignore)
    first_ms = (time.perf_counter() - first_started) * 1000.0

    pre_bbox = component_content_bbox(
        first_full.map_mask,
        padding=pre_crop_padding,
        min_area=pre_crop_min_area,
        keep_area_ratio=pre_crop_keep_area_ratio,
    )
    px, py, pw, ph = pre_bbox
    cropped_roi = roi[py : py + ph, px : px + pw].copy()
    one_seg = _crop_segmentation(first_full, pre_bbox)
    one_bbox = component_content_bbox(one_seg.map_mask, padding=padding, min_area=min_area)
    one_final = _crop_segmentation(one_seg, one_bbox)

    second_semantic_fill = semantic_fill[py : py + ph, px : px + pw].copy()
    second_ignore = ignore[py : py + ph, px : px + pw].copy()
    second_started = time.perf_counter()
    two_seg = _segment(cropped_roi, cfg, second_semantic_fill, second_ignore)
    second_ms = (time.perf_counter() - second_started) * 1000.0
    two_bbox = component_content_bbox(two_seg.map_mask, padding=padding, min_area=min_area)
    two_final = _crop_segmentation(two_seg, two_bbox)

    sample_dir = ensure_dir(out_dir / session.path.name)
    imwrite_unicode(sample_dir / "roi_pre_crop.jpg", cropped_roi)
    one_overlay = render_overlay(cropped_roi, one_seg, one_bbox)
    two_overlay = render_overlay(cropped_roi, two_seg, two_bbox)
    diff = render_diff(cropped_roi, one_seg.map_mask, two_seg.map_mask)
    final_diff = render_resized_final_diff(one_final.map_mask, two_final.map_mask)
    imwrite_unicode(sample_dir / "one_pass_overlay.jpg", one_overlay)
    imwrite_unicode(sample_dir / "two_pass_overlay.jpg", two_overlay)
    imwrite_unicode(sample_dir / "mask_diff.jpg", diff)
    imwrite_unicode(sample_dir / "final_mask_diff.jpg", final_diff)

    one_pixels = int(cv2.countNonZero(one_seg.map_mask))
    two_pixels = int(cv2.countNonZero(two_seg.map_mask))
    xor_pixels = int(cv2.countNonZero(cv2.bitwise_xor(one_seg.map_mask, two_seg.map_mask)))
    union_pixels = int(cv2.countNonZero(cv2.bitwise_or(one_seg.map_mask, two_seg.map_mask)))
    diff_ratio = xor_pixels / max(1, union_pixels)
    return {
        "name": session.path.name,
        "profile": session.profile,
        "map_id": session.map_id,
        "floor": session.floor,
        "source": str(session.path),
        "area_ratio_source": session.area_ratio,
        "pre_crop_bbox": list(pre_bbox),
        "one_pass_bbox": list(one_bbox),
        "two_pass_bbox": list(two_bbox),
        "one_pass_pixels": one_pixels,
        "two_pass_pixels": two_pixels,
        "xor_pixels": xor_pixels,
        "union_pixels": union_pixels,
        "diff_ratio": diff_ratio,
        "first_segmentation_ms": first_ms,
        "second_segmentation_ms": second_ms,
        "one_pass_total_segmentation_ms": first_ms,
        "two_pass_total_segmentation_ms": first_ms + second_ms,
        "images": {
            "roi": f"{session.path.name}/roi_pre_crop.jpg",
            "one": f"{session.path.name}/one_pass_overlay.jpg",
            "two": f"{session.path.name}/two_pass_overlay.jpg",
            "diff": f"{session.path.name}/mask_diff.jpg",
            "final_diff": f"{session.path.name}/final_mask_diff.jpg",
        },
    }


def render_overlay(roi: np.ndarray, seg: SegmentationResult, bbox: tuple[int, int, int, int]) -> np.ndarray:
    out = roi.copy()
    layers = [
        (seg.room_mask, (235, 120, 40)),
        (seg.corridor_mask, (80, 210, 90)),
        (seg.edge_mask, (40, 210, 255)),
    ]
    for mask, color in layers:
        colored = np.zeros_like(out)
        colored[:, :] = color
        alpha = (mask > 0).astype(np.float32)[:, :, None] * 0.45
        out = (out.astype(np.float32) * (1.0 - alpha) + colored.astype(np.float32) * alpha).astype(np.uint8)
    x, y, w, h = bbox
    cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (255, 255, 255), 2)
    return out


def render_diff(roi: np.ndarray, one_mask: np.ndarray, two_mask: np.ndarray) -> np.ndarray:
    out = roi.copy()
    only_one = cv2.bitwise_and(one_mask, cv2.bitwise_not(two_mask)) > 0
    only_two = cv2.bitwise_and(two_mask, cv2.bitwise_not(one_mask)) > 0
    both = cv2.bitwise_and(one_mask, two_mask) > 0
    tint = np.zeros_like(out)
    tint[both] = (80, 80, 80)
    tint[only_one] = (30, 30, 255)
    tint[only_two] = (255, 220, 40)
    active = (only_one | only_two | both).astype(np.float32)[:, :, None]
    return (out.astype(np.float32) * (1.0 - active * 0.55) + tint.astype(np.float32) * active * 0.55).astype(np.uint8)


def render_resized_final_diff(one_mask: np.ndarray, two_mask: np.ndarray) -> np.ndarray:
    h = max(one_mask.shape[0], two_mask.shape[0])
    w = max(one_mask.shape[1], two_mask.shape[1])
    one = np.zeros((h, w), dtype=np.uint8)
    two = np.zeros((h, w), dtype=np.uint8)
    one[: one_mask.shape[0], : one_mask.shape[1]] = one_mask
    two[: two_mask.shape[0], : two_mask.shape[1]] = two_mask
    base = np.zeros((h, w, 3), dtype=np.uint8)
    return render_diff(base, one, two)


def write_html(out_dir: Path, rows: list[dict[str, Any]]) -> Path:
    summary = summarize(rows)
    body_rows = []
    for row in rows:
        imgs = row["images"]
        body_rows.append(
            f"""
            <section class=\"sample\">
              <h2>{html.escape(row['profile'])} / {html.escape(row['map_id'])} / {html.escape(row['floor'])}</h2>
              <p class=\"meta\">{html.escape(row['name'])} | diff {row['diff_ratio']:.3%} | first {row['first_segmentation_ms']:.1f} ms | second extra {row['second_segmentation_ms']:.1f} ms | pre bbox {row['pre_crop_bbox']} | one bbox {row['one_pass_bbox']} | two bbox {row['two_pass_bbox']}</p>
              <div class=\"grid\">
                <figure><img src=\"{imgs['roi']}\"><figcaption>pre-cropped ROI</figcaption></figure>
                <figure><img src=\"{imgs['one']}\"><figcaption>one pass: crop first segmentation</figcaption></figure>
                <figure><img src=\"{imgs['two']}\"><figcaption>two pass: resegment after crop</figcaption></figure>
                <figure><img src=\"{imgs['diff']}\"><figcaption>diff: red only-one, cyan only-two</figcaption></figure>
              </div>
            </section>
            """
        )
    html_text = f"""<!doctype html>
<html lang=\"zh-CN\">
<head>
  <meta charset=\"utf-8\">
  <title>One-pass vs two-pass segmentation replay</title>
  <style>
    body {{ margin: 0; font-family: Segoe UI, Microsoft YaHei, Arial, sans-serif; background: #101214; color: #e8ecef; }}
    header {{ position: sticky; top: 0; z-index: 2; background: #171b1f; border-bottom: 1px solid #30363d; padding: 14px 18px; }}
    h1 {{ margin: 0 0 8px; font-size: 20px; }}
    h2 {{ margin: 0 0 6px; font-size: 16px; }}
    p {{ margin: 0; }}
    .summary {{ display: flex; gap: 18px; flex-wrap: wrap; color: #b7c0c8; font-size: 13px; }}
    .sample {{ padding: 18px; border-bottom: 1px solid #252b31; }}
    .meta {{ color: #aeb7bf; font-size: 12px; margin-bottom: 10px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(220px, 1fr)); gap: 12px; align-items: start; }}
    figure {{ margin: 0; background: #171b1f; border: 1px solid #30363d; border-radius: 6px; overflow: hidden; }}
    img {{ display: block; width: 100%; height: auto; image-rendering: auto; }}
    figcaption {{ padding: 7px 9px; color: #c7d0d8; font-size: 12px; }}
    @media (max-width: 1200px) {{ .grid {{ grid-template-columns: repeat(2, minmax(220px, 1fr)); }} }}
  </style>
</head>
<body>
  <header>
    <h1>一次分割裁剪 vs 二次完整分割</h1>
    <div class=\"summary\">
      <span>difficulty: {summary['difficulty_count']} samples</span>
      <span>nightmare: {summary['nightmare_count']} samples</span>
      <span>median saved by skipping second segmentation: {summary['median_second_ms']:.1f} ms</span>
      <span>median mask diff: {summary['median_diff_ratio']:.3%}</span>
    </div>
  </header>
  {''.join(body_rows)}
</body>
</html>
"""
    index = out_dir / "index.html"
    index.write_text(html_text, encoding="utf-8")
    return index


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    second = sorted(float(row["second_segmentation_ms"]) for row in rows)
    diffs = sorted(float(row["diff_ratio"]) for row in rows)
    return {
        "difficulty_count": sum(1 for row in rows if row["profile"] == "difficulty"),
        "nightmare_count": sum(1 for row in rows if row["profile"] == "nightmare"),
        "median_second_ms": median(second),
        "median_diff_ratio": median(diffs),
    }


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    n = len(values)
    mid = n // 2
    if n % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug-root", type=Path, default=DEBUG_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()

    sessions = collect_sessions(args.debug_root)
    selected: list[SessionInfo] = []
    for profile in ("difficulty", "nightmare"):
        group = [item for item in sessions if item.profile == profile]
        selected.extend(choose_diverse(group, args.count))
    if len(selected) < args.count * 2:
        raise RuntimeError(f"not enough sessions: selected {len(selected)} from {len(sessions)}")

    out_dir = ensure_dir(args.output_root / timestamp())
    rows = []
    for index, session in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {session.profile} {session.path.name}", flush=True)
        rows.append(run_one_vs_two(session, out_dir))
    report = {
        "selected": [str(item.path) for item in selected],
        "summary": summarize(rows),
        "rows": rows,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    index = write_html(out_dir, rows)
    print(index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
