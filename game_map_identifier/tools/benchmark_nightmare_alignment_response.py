from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
import traceback
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any
import re


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IDENTIFIER_ROOT = PROJECT_ROOT / "game_map_identifier"
LOCALIZER_ROOT = PROJECT_ROOT / "game_map_localizer"
SEMANTIC_DEBUG_ROOT = IDENTIFIER_ROOT / "assets" / "debug" / "semantic_cv_location"
CONFIRMED_SCALES_PATH = IDENTIFIER_ROOT / "config" / "nightmare_confirmed_semantic_cv_scales.json"
PER_LAYOUT_SCALES_PATH = IDENTIFIER_ROOT / "config" / "nightmare_per_layout_semantic_cv_scales.json"
DEFAULT_PROCESSED_TEMPLATE_DIR = LOCALIZER_ROOT / "templates_processed"

if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from localize_frame import localize_image  # noqa: E402


STAGE_FIELDS = [
    "shared_preprocess_features_ms",
    "icon_ignore_masks_ms",
    "lightweight_roi_pre_crop_ms",
    "segmentation_ms",
    "parallel_structure_coarse_ms",
    "parallel_preprocess_wall_ms",
    "known_background_fallback_ms",
    "semantic_structure_constraint_ms",
    "coarse_match_ms",
    "scale_search_ms",
    "semantic_bg_candidate_filter_ms",
    "alignment_before_player_detection_ms",
    "aligned_publish_ms",
    "player_detection_ms",
    "total_before_result_write_ms",
]
CASE_NAME_RE = re.compile(r"_nightmare_(\d+)_(b1|1st|2nd)$")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - rank) + ordered[high] * (rank - low)


def round_value(value: Any, digits: int = 3) -> Any:
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    return value


def summarize_values(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "mean_ms": mean(values),
        "median_ms": median(values),
        "p90_ms": percentile(values, 0.9),
        "p95_ms": percentile(values, 0.95),
        "min_ms": min(values) if values else None,
        "max_ms": max(values) if values else None,
    }


def map_id_from_case_name(name: str) -> str | None:
    match = CASE_NAME_RE.search(name)
    if match is None:
        return None
    number = int(match.group(1))
    floor = match.group(2)
    return f"nightmare_{number:02d}_{floor}"


def load_scale_maps() -> tuple[dict[str, Any], dict[str, Any]]:
    confirmed = read_json(CONFIRMED_SCALES_PATH).get("layouts", {})
    per_layout = read_json(PER_LAYOUT_SCALES_PATH).get("layouts", {})
    return confirmed if isinstance(confirmed, dict) else {}, per_layout if isinstance(per_layout, dict) else {}


def fixed_scale_from_cfg(cfg: dict[str, Any]) -> float | None:
    scale = as_float(cfg.get("fixed_scale"))
    if scale and scale > 0:
        return scale
    runtime = cfg.get("scale_runtime")
    if isinstance(runtime, dict):
        scale = as_float(runtime.get("cached_scale") or runtime.get("fixed_scale") or runtime.get("base_scale"))
        if scale and scale > 0:
            return scale
    return None


def scale_source_for_case(map_id: str, cfg: dict[str, Any], confirmed: dict[str, Any], per_layout: dict[str, Any]) -> str | None:
    runtime = cfg.get("scale_runtime")
    if isinstance(runtime, dict) and str(runtime.get("mode", "")).strip() == "scale_manager_fixed":
        return f"runtime:{runtime.get('scale_manager_kind', 'fixed')}"
    if map_id in confirmed:
        return "confirmed_semantic_cv_scales"
    if map_id in per_layout:
        return "per_layout_semantic_cv_scales"
    return None


def historical_pipeline(case_dir: Path) -> dict[str, Any]:
    path = case_dir / "pipeline_timing.json"
    if not path.exists():
        return {}
    try:
        payload = read_json(path)
    except Exception:
        return {}
    early = payload.get("early_overlay_runtime")
    localizer = payload.get("localizer_timings")
    return {
        "historical_aligned_response_ms": as_float(early.get("aligned_response_ms")) if isinstance(early, dict) else None,
        "historical_overlay_visible_ms": as_float(early.get("aligned_overlay_visible_ms")) if isinstance(early, dict) else None,
        "historical_first_overlay_visible_ms": as_float(early.get("first_overlay_visible_ms")) if isinstance(early, dict) else None,
        "historical_alignment_before_player_detection_ms": (
            as_float(localizer.get("alignment_before_player_detection_ms")) if isinstance(localizer, dict) else None
        ),
        "historical_player_detection_ms": as_float(localizer.get("player_detection_ms")) if isinstance(localizer, dict) else None,
        "historical_total_before_result_write_ms": (
            as_float(localizer.get("total_before_result_write_ms")) if isinstance(localizer, dict) else None
        ),
    }


def collect_cases(limit: int | None, include_maps: set[str] | None) -> list[dict[str, Any]]:
    confirmed, per_layout = load_scale_maps()
    grouped: dict[str, list[Path]] = {}
    for case_dir in SEMANTIC_DEBUG_ROOT.iterdir():
        if not case_dir.is_dir() or case_dir.name.startswith("_"):
            continue
        map_id = map_id_from_case_name(case_dir.name)
        if map_id is None:
            continue
        if include_maps and map_id not in include_maps:
            continue
        config_path = case_dir / "config_runtime.json"
        image_path = case_dir / "input_roi.png"
        if not config_path.exists() or not image_path.exists():
            continue
        try:
            cfg = read_json(config_path)
        except Exception:
            continue
        if fixed_scale_from_cfg(cfg) is None:
            continue
        scale_source = scale_source_for_case(map_id, cfg, confirmed, per_layout)
        if scale_source is None:
            continue
        grouped.setdefault(map_id, []).append(case_dir)

    selected: list[dict[str, Any]] = []
    for map_id, paths in sorted(grouped.items()):
        latest = max(paths, key=lambda item: item.stat().st_mtime)
        cfg = read_json(latest / "config_runtime.json")
        selected.append(
            {
                "map_id": map_id,
                "case": latest.name,
                "path": latest,
                "fixed_scale": fixed_scale_from_cfg(cfg),
                "scale_source": scale_source_for_case(map_id, cfg, confirmed, per_layout),
                "sample_count_for_group": len(paths),
                **historical_pipeline(latest),
            }
        )
    selected.sort(key=lambda item: item["map_id"])
    return selected[:limit] if limit else selected


def runtime_cfg(
    base_cfg: dict[str, Any],
    output_dir: Path,
    fast_fixed_scale: bool | None,
    binary_semantic_match: bool | None,
    shared_preprocess_features: bool | None,
) -> dict[str, Any]:
    cfg = deepcopy(base_cfg)
    cfg["processed_template_dir"] = str(DEFAULT_PROCESSED_TEMPLATE_DIR)
    cfg["output_dir"] = str(output_dir)
    cfg["output_dir_direct"] = True
    cfg["save_debug_images"] = False
    cfg["save_full_debug_images"] = False
    cfg["opencv_threads"] = "auto"
    cfg["opencv_threads_max"] = 4
    cfg["enable_particle_filter"] = False
    cfg["temporal_alignment_enabled"] = False
    if fast_fixed_scale is not None:
        cfg["semantic_cv_fast_fixed_scale_mode"] = bool(fast_fixed_scale)
    if binary_semantic_match is not None:
        cfg["binary_semantic_match_enabled"] = bool(binary_semantic_match)
    if shared_preprocess_features is not None:
        cfg["shared_preprocess_features_enabled"] = bool(shared_preprocess_features)
    return cfg


def run_once(
    case: dict[str, Any],
    output_root: Path,
    run_index: int,
    fast_fixed_scale: bool | None,
    binary_semantic_match: bool | None,
    shared_preprocess_features: bool | None,
) -> dict[str, Any]:
    case_dir = Path(case["path"])
    cfg = runtime_cfg(
        read_json(case_dir / "config_runtime.json"),
        output_root / "runs" / case["case"] / f"run_{run_index:02d}",
        fast_fixed_scale,
        binary_semantic_match,
        shared_preprocess_features,
    )
    started = time.perf_counter()
    payload = localize_image(
        str(case_dir / "config_runtime.json"),
        str(case_dir / "input_roi.png"),
        str(case["map_id"]),
        config_data=cfg,
        write_result=False,
        emit_console=False,
    )
    wall_ms = (time.perf_counter() - started) * 1000.0
    timings = payload.get("timings") if isinstance(payload, dict) else {}
    if not isinstance(timings, dict):
        timings = {}
    diagnostics = payload.get("match_diagnostics") if isinstance(payload, dict) else {}
    if not isinstance(diagnostics, dict):
        diagnostics = {}
    return {
        "wall_ms": wall_ms,
        "best_position": payload.get("best_position") if isinstance(payload, dict) else None,
        "best_scale": payload.get("best_scale") if isinstance(payload, dict) else None,
        "confidence": payload.get("confidence") if isinstance(payload, dict) else None,
        "low_confidence": payload.get("low_confidence") if isinstance(payload, dict) else None,
        "coarse_source": diagnostics.get("coarse_source"),
        "pre_match_window_applied": diagnostics.get("pre_match_window_applied"),
        **{field: as_float(timings.get(field)) for field in STAGE_FIELDS},
    }


def aggregate_runs(case: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    row = {
        "map_id": case["map_id"],
        "case": case["case"],
        "fixed_scale": case["fixed_scale"],
        "scale_source": case["scale_source"],
        "sample_count_for_group": case["sample_count_for_group"],
        "repeat_count": len(runs),
        "historical_aligned_response_ms": case.get("historical_aligned_response_ms"),
        "historical_overlay_visible_ms": case.get("historical_overlay_visible_ms"),
        "historical_alignment_before_player_detection_ms": case.get("historical_alignment_before_player_detection_ms"),
    }
    for field in ["wall_ms", *STAGE_FIELDS]:
        values = [value for value in (as_float(run.get(field)) for run in runs) if value is not None]
        row[f"{field}_median"] = median(values)
        row[f"{field}_mean"] = mean(values)
    latest = runs[-1] if runs else {}
    row.update(
        {
            "best_position": latest.get("best_position"),
            "best_scale": latest.get("best_scale"),
            "confidence": latest.get("confidence"),
            "low_confidence": latest.get("low_confidence"),
            "coarse_source": latest.get("coarse_source"),
            "pre_match_window_applied": latest.get("pre_match_window_applied"),
        }
    )
    return row


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        "case_count": len(rows),
        "map_groups": sorted(row["map_id"] for row in rows),
        "total_source_samples_for_selected_groups": sum(int(row.get("sample_count_for_group") or 0) for row in rows),
    }
    for field in ["historical_aligned_response_ms", "historical_overlay_visible_ms"]:
        values = [value for value in (as_float(row.get(field)) for row in rows) if value is not None]
        summary[field] = summarize_values(values)
    for field in ["wall_ms", *STAGE_FIELDS]:
        values = [value for value in (as_float(row.get(f"{field}_median")) for row in rows) if value is not None]
        summary[field] = summarize_values(values)
    align_values = [
        value for value in (as_float(row.get("alignment_before_player_detection_ms_median")) for row in rows) if value is not None
    ]
    if align_values:
        median_alignment = median(align_values)
        stage_share: dict[str, Any] = {}
        for field in STAGE_FIELDS:
            if field == "alignment_before_player_detection_ms":
                continue
            values = [value for value in (as_float(row.get(f"{field}_median")) for row in rows) if value is not None]
            stage_median = median(values)
            stage_share[field] = None if stage_median is None or median_alignment is None else stage_median / median_alignment * 100.0
        summary["median_stage_share_of_alignment_pct"] = stage_share
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: round_value(value) for key, value in row.items()})


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Nightmare virtual-image alignment response on fixed-scale samples.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--maps", default="", help="Comma separated map ids, e.g. nightmare_05_1st,nightmare_05_2nd")
    parser.add_argument(
        "--fast-fixed-scale",
        choices=["preserve", "on", "off"],
        default="preserve",
        help="Override semantic_cv_fast_fixed_scale_mode for experiment.",
    )
    parser.add_argument(
        "--binary-semantic-match",
        choices=["preserve", "on", "off"],
        default="preserve",
        help="Override binary corridor/room match optimization for experiment.",
    )
    parser.add_argument(
        "--shared-preprocess-features",
        choices=["preserve", "on", "off"],
        default="preserve",
        help="Override per-frame HSV/icon-mask feature sharing.",
    )
    args = parser.parse_args()

    fast_fixed_scale = None
    if args.fast_fixed_scale == "on":
        fast_fixed_scale = True
    elif args.fast_fixed_scale == "off":
        fast_fixed_scale = False

    binary_semantic_match = None
    if args.binary_semantic_match == "on":
        binary_semantic_match = True
    elif args.binary_semantic_match == "off":
        binary_semantic_match = False
    shared_preprocess_features = (
        None
        if args.shared_preprocess_features == "preserve"
        else args.shared_preprocess_features == "on"
    )
    include_maps = {item.strip() for item in args.maps.split(",") if item.strip()} or None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = IDENTIFIER_ROOT / "assets" / "debug" / f"nightmare_alignment_response_benchmark_{stamp}"
    output_root.mkdir(parents=True, exist_ok=True)
    cases = collect_cases(args.limit, include_maps)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    print(f"selected_cases={len(cases)} output={output_root}", flush=True)
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['case']} scale={case['fixed_scale']}", flush=True)
        try:
            for warmup_index in range(max(0, int(args.warmup))):
                run_once(
                    case,
                    output_root,
                    -(warmup_index + 1),
                    fast_fixed_scale,
                    binary_semantic_match,
                    shared_preprocess_features,
                )
            runs = [
                run_once(
                    case,
                    output_root,
                    run_index,
                    fast_fixed_scale,
                    binary_semantic_match,
                    shared_preprocess_features,
                )
                for run_index in range(max(1, int(args.repeats)))
            ]
            row = aggregate_runs(case, runs)
            rows.append(row)
            align = row.get("alignment_before_player_detection_ms_median") or 0.0
            overlay = row.get("historical_overlay_visible_ms") or row.get("historical_aligned_response_ms") or 0.0
            coarse = row.get("coarse_match_ms_median") or 0.0
            print(f"  align={align:.1f}ms coarse={coarse:.1f}ms historical_ui={overlay:.1f}ms", flush=True)
        except Exception as exc:
            errors.append({"case": case["case"], "map_id": case["map_id"], "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"  ERROR {exc!r}", flush=True)

    summary = {
        "created_at": stamp,
        "arguments": vars(args),
        "selection": "latest Nightmare semantic_cv_location sample per map/floor group with confirmed or fixed scale",
        "output_root": str(output_root),
        "rows": rows,
        "summary": summarize_rows(rows),
        "errors": errors,
    }
    write_json(output_root / "report.json", summary)
    write_csv(output_root / "summary.csv", rows)
    print(json.dumps(summary["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"report={output_root / 'report.json'}", flush=True)
    print(f"csv={output_root / 'summary.csv'}", flush=True)
    if errors:
        print(f"errors={len(errors)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
