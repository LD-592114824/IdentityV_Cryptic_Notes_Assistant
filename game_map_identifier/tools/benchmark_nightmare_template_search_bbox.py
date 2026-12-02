from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IDENTIFIER_ROOT = PROJECT_ROOT / "game_map_identifier"
LOCALIZER_ROOT = PROJECT_ROOT / "game_map_localizer"
SEMANTIC_DEBUG_ROOT = IDENTIFIER_ROOT / "assets" / "debug" / "semantic_cv_location"
DEFAULT_PROCESSED_TEMPLATE_DIR = LOCALIZER_ROOT / "templates_processed"

if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from localize_frame import localize_image  # noqa: E402
from src.utils import imread_unicode, imwrite_unicode  # noqa: E402

CASE_RE = re.compile(r"_(nightmare)_([0-9]+)_(1st|2nd|b1)$")
NIGHTMARE_ID_RE = re.compile(r"^nightmare_([0-9]{2})_(1st|2nd|b1)$")
TEMPLATE_FILES = (
    "image.png",
    "corridor_mask.png",
    "room_mask.png",
    "map_mask.png",
    "edge_mask.png",
    "stair_mask.png",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _round(value: Any, digits: int = 3) -> Any:
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    return value


def _pct(delta: float | None, baseline: float | None) -> float | None:
    if delta is None or baseline is None or baseline <= 0:
        return None
    return delta / baseline * 100.0


def _is_target_nightmare_id(map_id: str) -> bool:
    match = NIGHTMARE_ID_RE.match(map_id)
    return bool(match and 1 <= int(match.group(1)) <= 13)


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    points = cv2.findNonZero((mask > 0).astype(np.uint8))
    if points is None:
        return (0, 0, int(mask.shape[1]), int(mask.shape[0]))
    x, y, w, h = cv2.boundingRect(points)
    return int(x), int(y), int(w), int(h)


def _expand_bbox(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    padding: int,
) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    height, width = image_shape
    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(width, x + w + padding)
    y1 = min(height, y + h + padding)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def _draw_bbox_visual(
    image: np.ndarray,
    map_id: str,
    tight_bbox: tuple[int, int, int, int],
    search_bbox: tuple[int, int, int, int],
    area_ratio: float,
) -> np.ndarray:
    visual = image.copy()
    x, y, w, h = tight_bbox
    sx, sy, sw, sh = search_bbox
    cv2.rectangle(visual, (sx, sy), (sx + sw - 1, sy + sh - 1), (0, 128, 255), 4)
    cv2.rectangle(visual, (x, y), (x + w - 1, y + h - 1), (0, 255, 255), 3)
    label = f"{map_id} tight=cyan search=orange search_area={area_ratio:.3f}"
    cv2.rectangle(visual, (8, 8), (min(visual.shape[1] - 1, 8 + 16 * len(label)), 46), (0, 0, 0), -1)
    cv2.putText(visual, label, (14, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return visual


def _crop_template_dir(src_dir: Path, dst_dir: Path, map_id: str, search_bbox: tuple[int, int, int, int]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    x, y, w, h = search_bbox
    for filename in TEMPLATE_FILES:
        flags = cv2.IMREAD_GRAYSCALE if filename.endswith("_mask.png") else cv2.IMREAD_COLOR
        image = imread_unicode(src_dir / filename, flags)
        if image is None:
            raise RuntimeError(f"missing template file: {src_dir / filename}")
        cropped = image[y : y + h, x : x + w].copy()
        if not imwrite_unicode(dst_dir / filename, cropped):
            raise RuntimeError(f"failed writing template file: {dst_dir / filename}")
    edge = imread_unicode(dst_dir / "edge_mask.png", cv2.IMREAD_GRAYSCALE)
    if edge is None:
        raise RuntimeError(f"failed reading cropped edge mask: {dst_dir / 'edge_mask.png'}")
    dist = cv2.distanceTransform(cv2.bitwise_not(edge), cv2.DIST_L2, 3)
    np.save(dst_dir / "distance_transform.npy", dist.astype(np.float32))
    meta = _read_json(src_dir / "meta.json")
    offset = meta.get("crop_offset", [0, 0])
    meta["map_id"] = map_id
    meta["crop_offset"] = [int(offset[0]) + int(x), int(offset[1]) + int(y)]
    meta["shape"] = [int(h), int(w)]
    meta["search_bbox_source"] = "map_mask_nonzero_bbox"
    meta["search_bbox_in_previous_processed_template"] = [int(v) for v in search_bbox]
    _write_json(dst_dir / "meta.json", meta)


def _copy_template_dir(src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)


def build_cropped_templates(output_root: Path, *, padding: int) -> tuple[Path, list[dict[str, Any]]]:
    cropped_root = output_root / "templates_processed_search_bbox"
    visual_root = output_root / "bbox_visuals"
    cropped_root.mkdir(parents=True, exist_ok=True)
    visual_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for src_dir in sorted(DEFAULT_PROCESSED_TEMPLATE_DIR.iterdir()):
        if not src_dir.is_dir():
            continue
        map_id = src_dir.name
        dst_dir = cropped_root / map_id
        if _is_target_nightmare_id(map_id):
            image = imread_unicode(src_dir / "image.png")
            mask = imread_unicode(src_dir / "map_mask.png", cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                raise RuntimeError(f"incomplete template: {src_dir}")
            tight_bbox = _bbox_from_mask(mask)
            search_bbox = _expand_bbox(tight_bbox, mask.shape[:2], padding)
            _crop_template_dir(src_dir, dst_dir, map_id, search_bbox)
            full_area = float(mask.shape[0] * mask.shape[1])
            tight_area = float(tight_bbox[2] * tight_bbox[3])
            search_area = float(search_bbox[2] * search_bbox[3])
            visual = _draw_bbox_visual(image, map_id, tight_bbox, search_bbox, search_area / max(1.0, full_area))
            visual_path = visual_root / f"{map_id}.png"
            imwrite_unicode(visual_path, visual)
            records.append(
                {
                    "map_id": map_id,
                    "image_width": int(mask.shape[1]),
                    "image_height": int(mask.shape[0]),
                    "tight_bbox": [int(v) for v in tight_bbox],
                    "search_bbox": [int(v) for v in search_bbox],
                    "tight_area_ratio": tight_area / max(1.0, full_area),
                    "search_area_ratio": search_area / max(1.0, full_area),
                    "visual_path": str(visual_path),
                }
            )
        else:
            _copy_template_dir(src_dir, dst_dir)
    records.sort(key=lambda item: item["map_id"])
    _write_json(output_root / "bbox_summary.json", records)
    _write_bbox_html(output_root, records)
    return cropped_root, records


def _write_bbox_html(output_root: Path, records: list[dict[str, Any]]) -> None:
    cards = []
    for record in records:
        rel = Path(record["visual_path"]).relative_to(output_root).as_posix()
        cards.append(
            f"""
            <article class="card">
              <h2>{record['map_id']}</h2>
              <p>原图 {record['image_width']} x {record['image_height']} | tight {record['tight_bbox']} | search {record['search_bbox']} | search area {record['search_area_ratio']:.3f}</p>
              <img src="{rel}" alt="{record['map_id']} bbox">
            </article>
            """
        )
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Nightmare 01-13 Template Search BBox</title>
<style>
body {{ margin: 0; font-family: Arial, sans-serif; background: #111; color: #eee; }}
header {{ position: sticky; top: 0; background: #181818; padding: 14px 20px; border-bottom: 1px solid #333; }}
main {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; padding: 16px; }}
.card {{ background: #1c1c1c; border: 1px solid #333; border-radius: 6px; padding: 12px; }}
h1 {{ font-size: 20px; margin: 0 0 6px; }}
h2 {{ font-size: 16px; margin: 0 0 6px; }}
p {{ margin: 0 0 10px; color: #ccc; font-size: 13px; }}
img {{ width: 100%; height: auto; display: block; background: #000; }}
.legend {{ color: #ccc; font-size: 13px; }}
</style>
</head>
<body>
<header>
  <h1>噩梦 01-13 结构包围盒与实际搜索裁剪框</h1>
  <div class="legend">青色：结构 tight bbox；橙色：本次 A/B 使用的搜索画布 bbox。</div>
</header>
<main>
{''.join(cards)}
</main>
</body>
</html>
"""
    (output_root / "index.html").write_text(html, encoding="utf-8")


def _case_identity(path: Path) -> tuple[int, str, str] | None:
    match = CASE_RE.search(path.name)
    if not match:
        return None
    number = int(match.group(2))
    floor = match.group(3)
    if not 1 <= number <= 13:
        return None
    return number, floor, f"nightmare_{number:02d}_{floor}"


def _fixed_scale(cfg: dict[str, Any]) -> float | None:
    value = cfg.get("fixed_scale")
    if value is None:
        return None
    try:
        scale = float(value)
    except (TypeError, ValueError):
        return None
    return scale if scale > 0 else None


def collect_latest_fixed_scale_cases(limit: int | None = None) -> list[dict[str, Any]]:
    grouped: dict[str, list[Path]] = {}
    for case_dir in SEMANTIC_DEBUG_ROOT.iterdir():
        if not case_dir.is_dir() or case_dir.name.startswith("_"):
            continue
        if not (case_dir / "config_runtime.json").exists() or not (case_dir / "input_roi.png").exists():
            continue
        ident = _case_identity(case_dir)
        if ident is None:
            continue
        try:
            cfg = _read_json(case_dir / "config_runtime.json")
        except Exception:
            continue
        if _fixed_scale(cfg) is None:
            continue
        grouped.setdefault(ident[2], []).append(case_dir)
    selected: list[dict[str, Any]] = []
    for map_id, paths in sorted(grouped.items()):
        case_dir = max(paths, key=lambda path: path.stat().st_mtime)
        cfg = _read_json(case_dir / "config_runtime.json")
        selected.append({"name": case_dir.name, "map_id": map_id, "path": case_dir, "fixed_scale": _fixed_scale(cfg)})
    selected.sort(key=lambda item: item["map_id"])
    return selected[:limit] if limit is not None else selected


def _runtime_cfg(base_cfg: dict[str, Any], output_dir: Path, template_dir: Path) -> dict[str, Any]:
    cfg = deepcopy(base_cfg)
    cfg["processed_template_dir"] = str(template_dir)
    cfg["output_dir"] = str(output_dir)
    cfg["output_dir_direct"] = True
    cfg["save_debug_images"] = False
    cfg["save_full_debug_images"] = False
    cfg["opencv_threads"] = "auto"
    cfg["opencv_threads_max"] = 4
    cfg["semantic_cv_candidate_pool_size"] = 48
    cfg["semantic_cv_adaptive_scale_parallel_structure_coarse_enabled"] = False
    cfg["known_background_evidence_enabled"] = False
    cfg["semantic_bg_candidate_filter_enabled"] = False
    return cfg


def _load_crop_offset(template_dir: Path, map_id: str) -> list[int]:
    meta = _read_json(template_dir / map_id / "meta.json")
    offset = meta.get("crop_offset", [0, 0])
    return [int(offset[0]), int(offset[1])]


def _global_top_left(payload: dict[str, Any], template_dir: Path, map_id: str) -> list[float] | None:
    pos = payload.get("best_position")
    if not isinstance(pos, (list, tuple)) or len(pos) < 2:
        return None
    offset = _load_crop_offset(template_dir, map_id)
    return [float(pos[0]) + float(offset[0]), float(pos[1]) + float(offset[1])]


def run_once(case: dict[str, Any], mode: str, template_dir: Path, output_root: Path, run_index: int) -> dict[str, Any]:
    config_path = case["path"] / "config_runtime.json"
    image_path = case["path"] / "input_roi.png"
    cfg = _runtime_cfg(
        _read_json(config_path),
        output_root / "runs" / case["name"] / mode / f"run_{run_index:02d}",
        template_dir,
    )
    started = time.perf_counter()
    payload = localize_image(
        str(config_path),
        str(image_path),
        case["map_id"],
        config_data=cfg,
        write_result=False,
        emit_console=False,
    )
    wall_ms = (time.perf_counter() - started) * 1000.0
    timings = payload.get("timings") or {}
    return {
        "mode": mode,
        "run_index": run_index,
        "wall_ms": wall_ms,
        "alignment_before_player_detection_ms": timings.get("alignment_before_player_detection_ms"),
        "parallel_preprocess_wall_ms": timings.get("parallel_preprocess_wall_ms"),
        "segmentation_ms": timings.get("segmentation_ms"),
        "coarse_match_ms": timings.get("coarse_match_ms"),
        "scale_search_ms": timings.get("scale_search_ms"),
        "best_position": payload.get("best_position"),
        "global_top_left": _global_top_left(payload, template_dir, case["map_id"]),
        "player_position_in_template": payload.get("player_position_in_template"),
        "best_scale": payload.get("best_scale"),
        "confidence": payload.get("confidence"),
        "low_confidence": payload.get("low_confidence"),
        "match_diagnostics": payload.get("match_diagnostics"),
    }


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _median_field(runs: list[dict[str, Any]], field: str) -> float | None:
    values = [_as_float(run.get(field)) for run in runs]
    return _median([value for value in values if value is not None])


def _point_delta(a: Any, b: Any) -> float | None:
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)) or len(a) < 2 or len(b) < 2:
        return None
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def benchmark_cases(output_root: Path, cropped_template_dir: Path, *, repeats: int, limit: int | None) -> list[dict[str, Any]]:
    cases = collect_latest_fixed_scale_cases(limit)
    rows: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['name']} {case['map_id']}", flush=True)
        try:
            baseline_runs = [run_once(case, "baseline", DEFAULT_PROCESSED_TEMPLATE_DIR, output_root, i) for i in range(repeats)]
            cropped_runs = [run_once(case, "search_bbox", cropped_template_dir, output_root, i) for i in range(repeats)]
        except Exception as exc:
            rows.append(
                {
                    "case": case["name"],
                    "map_id": case["map_id"],
                    "fixed_scale": case["fixed_scale"],
                    "error": f"{type(exc).__name__}: {exc}",
                    "result_changed": None,
                    "baseline_runs": [],
                    "search_bbox_runs": [],
                }
            )
            print(f"  skipped: {type(exc).__name__}: {exc}", flush=True)
            continue
        baseline_last = baseline_runs[-1]
        cropped_last = cropped_runs[-1]
        baseline_coarse = _median_field(baseline_runs, "coarse_match_ms")
        cropped_coarse = _median_field(cropped_runs, "coarse_match_ms")
        baseline_alignment = _median_field(baseline_runs, "alignment_before_player_detection_ms")
        cropped_alignment = _median_field(cropped_runs, "alignment_before_player_detection_ms")
        global_delta = _point_delta(baseline_last.get("global_top_left"), cropped_last.get("global_top_left"))
        player_delta = _point_delta(baseline_last.get("player_position_in_template"), cropped_last.get("player_position_in_template"))
        row = {
            "case": case["name"],
            "map_id": case["map_id"],
            "fixed_scale": case["fixed_scale"],
            "baseline_coarse_match_ms": baseline_coarse,
            "search_bbox_coarse_match_ms": cropped_coarse,
            "coarse_delta_ms": None if baseline_coarse is None or cropped_coarse is None else cropped_coarse - baseline_coarse,
            "coarse_delta_pct": _pct(None if baseline_coarse is None or cropped_coarse is None else cropped_coarse - baseline_coarse, baseline_coarse),
            "baseline_alignment_ms": baseline_alignment,
            "search_bbox_alignment_ms": cropped_alignment,
            "alignment_delta_ms": None if baseline_alignment is None or cropped_alignment is None else cropped_alignment - baseline_alignment,
            "alignment_delta_pct": _pct(None if baseline_alignment is None or cropped_alignment is None else cropped_alignment - baseline_alignment, baseline_alignment),
            "baseline_global_top_left": baseline_last.get("global_top_left"),
            "search_bbox_global_top_left": cropped_last.get("global_top_left"),
            "global_top_left_delta_px": global_delta,
            "baseline_player_position_in_template": baseline_last.get("player_position_in_template"),
            "search_bbox_player_position_in_template": cropped_last.get("player_position_in_template"),
            "player_position_delta_px": player_delta,
            "baseline_best_scale": baseline_last.get("best_scale"),
            "search_bbox_best_scale": cropped_last.get("best_scale"),
            "baseline_confidence": baseline_last.get("confidence"),
            "search_bbox_confidence": cropped_last.get("confidence"),
            "result_changed": bool((global_delta is not None and global_delta > 1.0) or (player_delta is not None and player_delta > 1.0)),
            "baseline_runs": baseline_runs,
            "search_bbox_runs": cropped_runs,
        }
        rows.append(row)
    _write_json(output_root / "benchmark_summary.json", rows)
    hidden_fields = {"baseline_runs", "search_bbox_runs"}
    preferred_fields = [
        "case",
        "map_id",
        "fixed_scale",
        "error",
        "baseline_coarse_match_ms",
        "search_bbox_coarse_match_ms",
        "coarse_delta_ms",
        "coarse_delta_pct",
        "baseline_alignment_ms",
        "search_bbox_alignment_ms",
        "alignment_delta_ms",
        "alignment_delta_pct",
        "global_top_left_delta_px",
        "player_position_delta_px",
        "result_changed",
    ]
    extras = sorted({key for row in rows for key in row.keys() if key not in hidden_fields and key not in preferred_fields})
    fieldnames = [key for key in preferred_fields if any(key in row for row in rows)] + extras
    with (output_root / "benchmark_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _round(row.get(key)) for key in fieldnames})
    _write_benchmark_html(output_root, rows)
    return rows


def _write_benchmark_html(output_root: Path, rows: list[dict[str, Any]]) -> None:
    def fmt(value: Any) -> str:
        value = _round(value)
        return "" if value is None else str(value)

    body = []
    for row in rows:
        changed = "失败" if row.get("error") else "是" if row.get("result_changed") else "否"
        body.append(
            "<tr>"
            f"<td>{row['map_id']}</td>"
            f"<td>{row['case']}</td>"
            f"<td>{fmt(row.get('baseline_coarse_match_ms'))}</td>"
            f"<td>{fmt(row.get('search_bbox_coarse_match_ms'))}</td>"
            f"<td>{fmt(row.get('coarse_delta_ms'))}</td>"
            f"<td>{fmt(row.get('coarse_delta_pct'))}%</td>"
            f"<td>{fmt(row.get('baseline_alignment_ms'))}</td>"
            f"<td>{fmt(row.get('search_bbox_alignment_ms'))}</td>"
            f"<td>{fmt(row.get('alignment_delta_ms'))}</td>"
            f"<td>{fmt(row.get('player_position_delta_px'))}</td>"
            f"<td>{changed}</td>"
            f"<td>{row.get('error', '')}</td>"
            "</tr>"
        )
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Nightmare Search BBox Benchmark</title>
<style>
body {{ margin: 0; font-family: Arial, sans-serif; background: #f6f7f8; color: #111; }}
header {{ padding: 16px 20px; background: #fff; border-bottom: 1px solid #ddd; }}
main {{ padding: 16px 20px; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 13px; }}
th, td {{ border: 1px solid #ddd; padding: 7px 8px; text-align: right; }}
th:nth-child(1), th:nth-child(2), td:nth-child(1), td:nth-child(2) {{ text-align: left; }}
th {{ position: sticky; top: 0; background: #eee; }}
</style>
</head>
<body>
<header><h1>噩梦 01-13 结构包围盒搜索画布 A/B 测试</h1></header>
<main>
<table>
<thead><tr><th>map_id</th><th>case</th><th>原 coarse</th><th>bbox coarse</th><th>coarse Δms</th><th>coarse Δ%</th><th>原 alignment</th><th>bbox alignment</th><th>alignment Δms</th><th>玩家点 Δpx</th><th>结果变化</th><th>错误</th></tr></thead>
<tbody>{''.join(body)}</tbody>
</table>
</main>
</body>
</html>
"""
    (output_root / "benchmark.html").write_text(html, encoding="utf-8")


def summarize(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    coarse_base = [value for value in (_as_float(row.get("baseline_coarse_match_ms")) for row in rows) if value is not None]
    coarse_bbox = [value for value in (_as_float(row.get("search_bbox_coarse_match_ms")) for row in rows) if value is not None]
    align_base = [value for value in (_as_float(row.get("baseline_alignment_ms")) for row in rows) if value is not None]
    align_bbox = [value for value in (_as_float(row.get("search_bbox_alignment_ms")) for row in rows) if value is not None]
    area_ratios = [float(record["search_area_ratio"]) for record in records]
    valid_rows = [row for row in rows if not row.get("error")]
    changed = [row for row in valid_rows if row.get("result_changed")]
    errors = [row for row in rows if row.get("error")]
    coarse_delta = None if not coarse_base or not coarse_bbox else _median(coarse_bbox) - _median(coarse_base)
    align_delta = None if not align_base or not align_bbox else _median(align_bbox) - _median(align_base)
    return {
        "template_count": len(records),
        "case_count": len(rows),
        "valid_case_count": len(valid_rows),
        "error_count": len(errors),
        "median_search_area_ratio": _median(area_ratios),
        "median_baseline_coarse_match_ms": _median(coarse_base),
        "median_search_bbox_coarse_match_ms": _median(coarse_bbox),
        "median_coarse_delta_ms": coarse_delta,
        "median_coarse_delta_pct": _pct(coarse_delta, _median(coarse_base) if coarse_base else None),
        "median_baseline_alignment_ms": _median(align_base),
        "median_search_bbox_alignment_ms": _median(align_bbox),
        "median_alignment_delta_ms": align_delta,
        "median_alignment_delta_pct": _pct(align_delta, _median(align_base) if align_base else None),
        "changed_count": len(changed),
        "changed_cases": [row["case"] for row in changed],
        "error_cases": [{"case": row["case"], "map_id": row["map_id"], "error": row["error"]} for row in errors],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--padding", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = IDENTIFIER_ROOT / "assets" / "debug" / f"nightmare_01_13_template_search_bbox_{stamp}"
    output_root.mkdir(parents=True, exist_ok=True)
    cropped_template_dir, records = build_cropped_templates(output_root, padding=max(0, int(args.padding)))
    rows = benchmark_cases(output_root, cropped_template_dir, repeats=max(1, int(args.repeats)), limit=args.limit)
    summary = summarize(rows, records)
    summary.update(
        {
            "output_root": str(output_root),
            "bbox_html": str(output_root / "index.html"),
            "benchmark_html": str(output_root / "benchmark.html"),
            "cropped_template_dir": str(cropped_template_dir),
            "padding": int(args.padding),
        }
    )
    _write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
