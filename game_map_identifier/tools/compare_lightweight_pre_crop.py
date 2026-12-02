from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
LOCALIZER_ROOT = REPO_ROOT / "game_map_localizer"
DEBUG_ROOT = PROJECT_ROOT / "assets" / "debug" / "semantic_cv_location"
OUTPUT_ROOT = PROJECT_ROOT / "assets" / "debug" / "semantic_cv_lightweight_pre_crop"

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from compare_one_vs_two_pass_segmentation import (  # noqa: E402
    SessionInfo,
    _crop_segmentation,
    _read_json,
    _segmentation_inputs,
    _segment,
    choose_diverse,
    collect_sessions,
    median,
    render_diff,
    render_overlay,
)
from localize_frame import _lightweight_roi_pre_crop_bbox  # noqa: E402
from src.roi_extractor import component_content_bbox  # noqa: E402
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, timestamp  # noqa: E402


Color = tuple[int, int, int]


def _combine_bbox(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        int(outer[0] + inner[0]),
        int(outer[1] + inner[1]),
        int(inner[2]),
        int(inner[3]),
    )


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    return max(0, int(bbox[2])) * max(0, int(bbox[3]))


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / max(1, union)


def _draw_box(image: np.ndarray, bbox: tuple[int, int, int, int], color: Color, label: str) -> None:
    x, y, w, h = bbox
    cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, 3)
    y_text = max(18, y - 8)
    cv2.putText(image, label, (x + 4, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)


def _crop_image(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = bbox
    return image[y : y + h, x : x + w].copy()


def _embed_mask(shape: tuple[int, int], mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.uint8)
    x, y, w, h = bbox
    canvas[y : y + h, x : x + w] = mask[:h, :w]
    return canvas


def run_comparison(session: SessionInfo, out_dir: Path) -> dict[str, Any]:
    roi = imread_unicode(session.path / "input_roi.png")
    if roi is None:
        raise RuntimeError(f"cannot read ROI: {session.path / 'input_roi.png'}")
    cfg = _read_json(session.path / "config_runtime.json")
    if not cfg:
        raise RuntimeError(f"missing config_runtime.json: {session.path}")
    prep = cfg.setdefault("preprocess", {})
    prep["roi_pre_crop_resegment_enabled"] = False
    prep["lightweight_roi_pre_crop_enabled"] = True
    semantic_fill, ignore = _segmentation_inputs(roi, cfg)

    padding = int(prep.get("crop_padding", 16))
    min_area = int(prep.get("min_map_area", 300))
    pre_crop_padding = int(prep.get("roi_pre_crop_padding", 16))
    pre_crop_min_area = int(prep.get("roi_pre_crop_min_area", min_area))
    pre_crop_keep_area_ratio = float(prep.get("roi_pre_crop_keep_area_ratio", 0.08))

    old_started = time.perf_counter()
    old_full = _segment(roi, cfg, semantic_fill, ignore)
    old_seg_ms = (time.perf_counter() - old_started) * 1000.0
    old_pre_bbox = component_content_bbox(
        old_full.map_mask,
        padding=pre_crop_padding,
        min_area=pre_crop_min_area,
        keep_area_ratio=pre_crop_keep_area_ratio,
    )
    old_pre_seg = _crop_segmentation(old_full, old_pre_bbox)
    old_obs_bbox_local = component_content_bbox(old_pre_seg.map_mask, padding=padding, min_area=min_area)
    old_obs_bbox = _combine_bbox(old_pre_bbox, old_obs_bbox_local)
    old_obs_seg = _crop_segmentation(old_pre_seg, old_obs_bbox_local)

    light_started = time.perf_counter()
    light_bbox = _lightweight_roi_pre_crop_bbox(roi, cfg, ignore)
    light_ms = (time.perf_counter() - light_started) * 1000.0
    lx, ly, lw, lh = light_bbox
    light_roi = roi[ly : ly + lh, lx : lx + lw].copy()
    light_fill = semantic_fill[ly : ly + lh, lx : lx + lw].copy()
    light_ignore = ignore[ly : ly + lh, lx : lx + lw].copy()
    new_started = time.perf_counter()
    new_light_seg = _segment(light_roi, cfg, light_fill, light_ignore)
    new_seg_ms = (time.perf_counter() - new_started) * 1000.0
    new_pre_bbox_local = component_content_bbox(
        new_light_seg.map_mask,
        padding=pre_crop_padding,
        min_area=pre_crop_min_area,
        keep_area_ratio=pre_crop_keep_area_ratio,
    )
    new_pre_bbox = _combine_bbox(light_bbox, new_pre_bbox_local)
    new_pre_seg = _crop_segmentation(new_light_seg, new_pre_bbox_local)
    new_obs_bbox_local = component_content_bbox(new_pre_seg.map_mask, padding=padding, min_area=min_area)
    new_obs_bbox = _combine_bbox(new_pre_bbox, new_obs_bbox_local)
    new_obs_seg = _crop_segmentation(new_pre_seg, new_obs_bbox_local)

    old_canvas = _embed_mask(roi.shape[:2], old_obs_seg.map_mask, old_obs_bbox)
    new_canvas = _embed_mask(roi.shape[:2], new_obs_seg.map_mask, new_obs_bbox)
    xor_pixels = int(cv2.countNonZero(cv2.bitwise_xor(old_canvas, new_canvas)))
    union_pixels = int(cv2.countNonZero(cv2.bitwise_or(old_canvas, new_canvas)))
    diff_ratio = xor_pixels / max(1, union_pixels)

    sample_dir = ensure_dir(out_dir / session.path.name)
    boxes = roi.copy()
    _draw_box(boxes, light_bbox, (255, 0, 255), "light initial")
    _draw_box(boxes, old_pre_bbox, (40, 220, 40), "old semantic")
    _draw_box(boxes, new_pre_bbox, (255, 220, 40), "new final")
    imwrite_unicode(sample_dir / "full_roi_boxes.jpg", boxes)
    imwrite_unicode(sample_dir / "old_pre_crop_overlay.jpg", render_overlay(_crop_image(roi, old_pre_bbox), old_pre_seg, old_obs_bbox_local))
    imwrite_unicode(sample_dir / "light_initial_crop.jpg", _crop_image(roi, light_bbox))
    imwrite_unicode(sample_dir / "new_pre_crop_overlay.jpg", render_overlay(_crop_image(roi, new_pre_bbox), new_pre_seg, new_obs_bbox_local))
    imwrite_unicode(sample_dir / "final_mask_diff.jpg", render_diff(roi, old_canvas, new_canvas))

    old_area_ratio = _bbox_area(old_pre_bbox) / max(1.0, float(roi.shape[0] * roi.shape[1]))
    light_area_ratio = _bbox_area(light_bbox) / max(1.0, float(roi.shape[0] * roi.shape[1]))
    new_area_ratio = _bbox_area(new_pre_bbox) / max(1.0, float(roi.shape[0] * roi.shape[1]))
    return {
        "name": session.path.name,
        "profile": session.profile,
        "map_id": session.map_id,
        "floor": session.floor,
        "source": str(session.path),
        "old_pre_bbox": list(old_pre_bbox),
        "light_initial_bbox": list(light_bbox),
        "new_pre_bbox": list(new_pre_bbox),
        "old_obs_bbox": list(old_obs_bbox),
        "new_obs_bbox": list(new_obs_bbox),
        "old_pre_area_ratio": old_area_ratio,
        "light_initial_area_ratio": light_area_ratio,
        "new_pre_area_ratio": new_area_ratio,
        "pre_bbox_iou": _bbox_iou(old_pre_bbox, new_pre_bbox),
        "obs_bbox_iou": _bbox_iou(old_obs_bbox, new_obs_bbox),
        "diff_ratio": diff_ratio,
        "old_full_segmentation_ms": old_seg_ms,
        "lightweight_pre_crop_ms": light_ms,
        "new_cropped_segmentation_ms": new_seg_ms,
        "new_total_preprocess_ms": light_ms + new_seg_ms,
        "saved_segmentation_ms": old_seg_ms - (light_ms + new_seg_ms),
        "images": {
            "boxes": f"{session.path.name}/full_roi_boxes.jpg",
            "old": f"{session.path.name}/old_pre_crop_overlay.jpg",
            "light": f"{session.path.name}/light_initial_crop.jpg",
            "new": f"{session.path.name}/new_pre_crop_overlay.jpg",
            "diff": f"{session.path.name}/final_mask_diff.jpg",
        },
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "difficulty_count": sum(1 for row in rows if row["profile"] == "difficulty"),
        "nightmare_count": sum(1 for row in rows if row["profile"] == "nightmare"),
        "median_saved_segmentation_ms": median(sorted(float(row["saved_segmentation_ms"]) for row in rows)),
        "median_light_area_ratio": median(sorted(float(row["light_initial_area_ratio"]) for row in rows)),
        "median_new_area_ratio": median(sorted(float(row["new_pre_area_ratio"]) for row in rows)),
        "median_pre_bbox_iou": median(sorted(float(row["pre_bbox_iou"]) for row in rows)),
        "median_obs_bbox_iou": median(sorted(float(row["obs_bbox_iou"]) for row in rows)),
        "median_diff_ratio": median(sorted(float(row["diff_ratio"]) for row in rows)),
        "max_diff_ratio": max((float(row["diff_ratio"]) for row in rows), default=0.0),
    }


def write_html(out_dir: Path, rows: list[dict[str, Any]]) -> Path:
    summary = summarize(rows)
    sections: list[str] = []
    for row in rows:
        imgs = row["images"]
        sections.append(
            f"""
            <section class=\"sample\">
              <h2>{html.escape(row['profile'])} / {html.escape(row['map_id'])} / {html.escape(row['floor'])}</h2>
              <p class=\"meta\">{html.escape(row['name'])} | saved {row['saved_segmentation_ms']:.1f} ms | mask diff {row['diff_ratio']:.3%} | pre IoU {row['pre_bbox_iou']:.3f} | obs IoU {row['obs_bbox_iou']:.3f}</p>
              <p class=\"meta\">old full seg {row['old_full_segmentation_ms']:.1f} ms | light bbox {row['lightweight_pre_crop_ms']:.1f} ms | new cropped seg {row['new_cropped_segmentation_ms']:.1f} ms | old bbox {row['old_pre_bbox']} | light bbox {row['light_initial_bbox']} | new bbox {row['new_pre_bbox']}</p>
              <div class=\"grid\">
                <figure><img src=\"{imgs['boxes']}\"><figcaption>full ROI boxes: magenta light, green old, yellow new</figcaption></figure>
                <figure><img src=\"{imgs['old']}\"><figcaption>old: full segmentation then crop</figcaption></figure>
                <figure><img src=\"{imgs['light']}\"><figcaption>new: lightweight initial crop</figcaption></figure>
                <figure><img src=\"{imgs['new']}\"><figcaption>new: cropped segmentation then semantic crop</figcaption></figure>
                <figure><img src=\"{imgs['diff']}\"><figcaption>final mask diff: red old-only, cyan new-only</figcaption></figure>
              </div>
            </section>
            """
        )
    text = f"""<!doctype html>
<html lang=\"zh-CN\">
<head>
  <meta charset=\"utf-8\">
  <title>Lightweight pre-crop replay</title>
  <style>
    body {{ margin: 0; font-family: Segoe UI, Microsoft YaHei, Arial, sans-serif; background: #101214; color: #e9edf1; }}
    header {{ position: sticky; top: 0; z-index: 2; padding: 14px 18px; background: #171b1f; border-bottom: 1px solid #30363d; }}
    h1 {{ margin: 0 0 8px; font-size: 20px; }}
    h2 {{ margin: 0 0 6px; font-size: 16px; }}
    p {{ margin: 0; }}
    .summary {{ display: flex; gap: 18px; flex-wrap: wrap; color: #b7c0c8; font-size: 13px; }}
    .sample {{ padding: 18px; border-bottom: 1px solid #252b31; }}
    .meta {{ color: #aeb7bf; font-size: 12px; margin-bottom: 8px; }}
    .grid {{ display: grid; grid-template-columns: repeat(5, minmax(210px, 1fr)); gap: 12px; align-items: start; }}
    figure {{ margin: 0; background: #171b1f; border: 1px solid #30363d; border-radius: 6px; overflow: hidden; }}
    img {{ display: block; width: 100%; height: auto; }}
    figcaption {{ padding: 7px 9px; color: #c7d0d8; font-size: 12px; }}
    @media (max-width: 1400px) {{ .grid {{ grid-template-columns: repeat(2, minmax(220px, 1fr)); }} }}
  </style>
</head>
<body>
  <header>
    <h1>轻量预裁剪 vs 原完整分割裁剪</h1>
    <div class=\"summary\">
      <span>difficulty: {summary['difficulty_count']} samples</span>
      <span>nightmare: {summary['nightmare_count']} samples</span>
      <span>median saved: {summary['median_saved_segmentation_ms']:.1f} ms</span>
      <span>median final mask diff: {summary['median_diff_ratio']:.3%}</span>
      <span>max final mask diff: {summary['max_diff_ratio']:.3%}</span>
      <span>median obs IoU: {summary['median_obs_bbox_iou']:.3f}</span>
    </div>
  </header>
  {''.join(sections)}
</body>
</html>
"""
    index = out_dir / "index.html"
    index.write_text(text, encoding="utf-8")
    return index


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug-root", type=Path, default=DEBUG_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--min-source-area-ratio", type=float, default=0.02)
    args = parser.parse_args()
    sessions = [
        item for item in collect_sessions(args.debug_root)
        if item.area_ratio >= float(args.min_source_area_ratio)
    ]
    selected: list[SessionInfo] = []
    for profile in ("difficulty", "nightmare"):
        selected.extend(choose_diverse([item for item in sessions if item.profile == profile], args.count))
    if len(selected) < args.count * 2:
        raise RuntimeError(f"not enough sessions: selected {len(selected)} from {len(sessions)}")

    out_dir = ensure_dir(args.output_root / timestamp())
    rows: list[dict[str, Any]] = []
    for index, session in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {session.profile} {session.path.name}", flush=True)
        rows.append(run_comparison(session, out_dir))
    report = {"selected": [str(item.path) for item in selected], "summary": summarize(rows), "rows": rows}
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    index = write_html(out_dir, rows)
    print(index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
