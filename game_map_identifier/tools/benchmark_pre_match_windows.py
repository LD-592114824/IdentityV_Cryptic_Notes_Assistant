from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
import traceback
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IDENTIFIER_ROOT = PROJECT_ROOT / "game_map_identifier"
LOCALIZER_ROOT = PROJECT_ROOT / "game_map_localizer"
SEMANTIC_DEBUG_ROOT = IDENTIFIER_ROOT / "assets" / "debug" / "semantic_cv_location"
DEFAULT_PROCESSED_TEMPLATE_DIR = LOCALIZER_ROOT / "templates_processed"

if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from localize_frame import localize_image  # noqa: E402


CASE_RE = re.compile(r"_(nightmare|map)_([0-9]+)_(1st|2nd|b1)$")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _pct(saved: float | None, baseline: float | None) -> float | None:
    if saved is None or baseline is None or baseline <= 0:
        return None
    return saved / baseline * 100.0


def _round(value: Any, digits: int = 3) -> Any:
    if isinstance(value, float):
        if math.isfinite(value):
            return round(value, digits)
        return None
    return value


def _case_identity(path: Path) -> tuple[str, str, str, str] | None:
    match = CASE_RE.search(path.name)
    if not match:
        return None
    kind, number, floor = match.group(1), match.group(2), match.group(3)
    return kind, number, floor, f"{kind}_{number}_{floor}"


def _historical_component_count(case_dir: Path) -> int | None:
    result_path = case_dir / "result.json"
    if not result_path.exists():
        return None
    try:
        payload = _read_json(result_path)
    except Exception:
        return None
    review = payload.get("semantic_component_review")
    if not isinstance(review, dict):
        return None
    value = review.get("total_components")
    if value is None:
        return None
    return int(value)


def _collect_cases(
    limit_per_kind: int,
    *,
    kinds: set[str] | None = None,
    component_max: int | None = None,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Path]] = {}
    for case_dir in SEMANTIC_DEBUG_ROOT.iterdir():
        if not case_dir.is_dir() or case_dir.name.startswith("_"):
            continue
        config_path = case_dir / "config_runtime.json"
        image_path = case_dir / "input_roi.png"
        if not config_path.exists() or not image_path.exists():
            continue
        ident = _case_identity(case_dir)
        if ident is None:
            continue
        if kinds is not None and ident[0] not in kinds:
            continue
        component_count = _historical_component_count(case_dir)
        if component_max is not None and (component_count is None or component_count > component_max):
            continue
        try:
            cfg = _read_json(config_path)
        except Exception:
            continue
        points = cfg.get("allowed_player_template_points") or []
        regions = cfg.get("allowed_player_template_regions") or []
        if not (points or regions):
            continue
        grouped.setdefault(ident, []).append(case_dir)

    selected: list[dict[str, Any]] = []
    for kind in ("nightmare", "map"):
        if kinds is not None and kind not in kinds:
            continue
        kind_groups = [
            (key, max(paths, key=lambda path: path.stat().st_mtime))
            for key, paths in grouped.items()
            if key[0] == kind
        ]
        kind_groups.sort(key=lambda item: item[1].stat().st_mtime, reverse=True)
        for key, case_dir in kind_groups[:limit_per_kind]:
            cfg = _read_json(case_dir / "config_runtime.json")
            points = cfg.get("allowed_player_template_points") or []
            regions = cfg.get("allowed_player_template_regions") or []
            component_count = _historical_component_count(case_dir)
            selected.append(
                {
                    "name": case_dir.name,
                    "kind": key[0],
                    "map_number": key[1],
                    "floor": key[2],
                    "map_id": key[3],
                    "path": case_dir,
                    "points": len(points),
                    "regions": len(regions),
                    "historical_component_count": component_count,
                }
            )
    return selected


def _runtime_cfg(base_cfg: dict[str, Any], output_dir: Path, *, enabled: bool) -> dict[str, Any]:
    cfg = deepcopy(base_cfg)
    cfg["processed_template_dir"] = str(DEFAULT_PROCESSED_TEMPLATE_DIR)
    cfg["output_dir"] = str(output_dir)
    cfg["output_dir_direct"] = True
    cfg["save_debug_images"] = False
    cfg["save_full_debug_images"] = False
    cfg["pre_match_search_windows_enabled"] = enabled
    cfg["pre_match_sparse_response_enabled"] = enabled
    cfg["pre_match_window_fallback_enabled"] = enabled
    cfg["opencv_threads"] = "auto"
    cfg["opencv_threads_max"] = 4
    return cfg


def _run_once(case: dict[str, Any], mode: str, run_index: int, output_root: Path) -> dict[str, Any]:
    config_path = case["path"] / "config_runtime.json"
    image_path = case["path"] / "input_roi.png"
    cfg = _runtime_cfg(
        _read_json(config_path),
        output_root / "runs" / case["name"] / mode / f"run_{run_index:02d}",
        enabled=(mode == "window_on"),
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
    diagnostics = payload.get("match_diagnostics") or {}
    initial_diagnostics = diagnostics.get("pre_match_window_initial")
    if not isinstance(initial_diagnostics, dict):
        initial_diagnostics = None
    window_diagnostics = initial_diagnostics or diagnostics
    return {
        "mode": mode,
        "run_index": run_index,
        "wall_ms": wall_ms,
        "coarse_match_ms": timings.get("coarse_match_ms"),
        "alignment_before_player_detection_ms": timings.get("alignment_before_player_detection_ms"),
        "parallel_preprocess_wall_ms": timings.get("parallel_preprocess_wall_ms"),
        "best_position": payload.get("best_position"),
        "best_scale": payload.get("best_scale"),
        "confidence": payload.get("confidence"),
        "low_confidence": payload.get("low_confidence"),
        "pre_match_window_applied": window_diagnostics.get("pre_match_window_applied"),
        "pre_match_sparse_response_scales": window_diagnostics.get("pre_match_sparse_response_scales"),
        "pre_match_window_coverage_ratio": window_diagnostics.get("pre_match_window_coverage_ratio"),
        "pre_match_window_fallback_performed": diagnostics.get("pre_match_window_fallback_performed"),
        "pre_match_window_fallback_reason": diagnostics.get("pre_match_window_fallback_reason"),
        "pre_match_match_template_ms": window_diagnostics.get("pre_match_match_template_ms"),
        "pre_match_response_postprocess_ms": window_diagnostics.get("pre_match_response_postprocess_ms"),
        "pre_match_window_total_area": window_diagnostics.get("pre_match_window_total_area"),
        "pre_match_full_response_total_area": window_diagnostics.get("pre_match_full_response_total_area"),
        "pre_match_window_scales": window_diagnostics.get("pre_match_window_scales"),
        "pre_match_window_empty_scales": window_diagnostics.get("pre_match_window_empty_scales"),
        "pre_match_window_disabled_by_coverage_scales": window_diagnostics.get("pre_match_window_disabled_by_coverage_scales"),
    }


def _same_result(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("best_position") != right.get("best_position"):
        return False
    left_scale = left.get("best_scale")
    right_scale = right.get("best_scale")
    if left_scale is None or right_scale is None:
        return left_scale == right_scale
    return abs(float(left_scale) - float(right_scale)) <= 1e-6


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    off_coarse = [float(row["off_coarse_median_ms"]) for row in rows if row.get("off_coarse_median_ms") is not None]
    on_coarse = [float(row["on_coarse_median_ms"]) for row in rows if row.get("on_coarse_median_ms") is not None]
    off_align = [float(row["off_alignment_median_ms"]) for row in rows if row.get("off_alignment_median_ms") is not None]
    on_align = [float(row["on_alignment_median_ms"]) for row in rows if row.get("on_alignment_median_ms") is not None]
    coarse_savings = [float(row["coarse_saved_ms"]) for row in rows if row.get("coarse_saved_ms") is not None]
    align_savings = [float(row["alignment_saved_ms"]) for row in rows if row.get("alignment_saved_ms") is not None]
    applied_rows = [row for row in rows if row.get("window_applied")]
    clean_applied_rows = [row for row in applied_rows if not row.get("fallback_performed")]
    applied_off_coarse = [float(row["off_coarse_median_ms"]) for row in applied_rows if row.get("off_coarse_median_ms") is not None]
    applied_on_coarse = [float(row["on_coarse_median_ms"]) for row in applied_rows if row.get("on_coarse_median_ms") is not None]
    applied_savings = [float(row["coarse_saved_ms"]) for row in applied_rows if row.get("coarse_saved_ms") is not None]
    clean_off_coarse = [float(row["off_coarse_median_ms"]) for row in clean_applied_rows if row.get("off_coarse_median_ms") is not None]
    clean_on_coarse = [float(row["on_coarse_median_ms"]) for row in clean_applied_rows if row.get("on_coarse_median_ms") is not None]
    clean_savings = [float(row["coarse_saved_ms"]) for row in clean_applied_rows if row.get("coarse_saved_ms") is not None]
    return {
        "case_count": len(rows),
        "window_applied_cases": sum(1 for row in rows if row.get("window_applied")),
        "fallback_cases": sum(1 for row in rows if row.get("fallback_performed")),
        "same_result_cases": sum(1 for row in rows if row.get("same_result")),
        "off_coarse_median_ms": _median(off_coarse),
        "on_coarse_median_ms": _median(on_coarse),
        "coarse_saved_median_ms": _median(coarse_savings),
        "coarse_saved_mean_ms": _mean(coarse_savings),
        "coarse_saved_pct_vs_median_baseline": _pct(
            (_median(off_coarse) - _median(on_coarse)) if off_coarse and on_coarse else None,
            _median(off_coarse),
        ),
        "off_alignment_median_ms": _median(off_align),
        "on_alignment_median_ms": _median(on_align),
        "alignment_saved_median_ms": _median(align_savings),
        "alignment_saved_mean_ms": _mean(align_savings),
        "alignment_saved_pct_vs_median_baseline": _pct(
            (_median(off_align) - _median(on_align)) if off_align and on_align else None,
            _median(off_align),
        ),
        "applied_only_off_coarse_median_ms": _median(applied_off_coarse),
        "applied_only_on_coarse_median_ms": _median(applied_on_coarse),
        "applied_only_coarse_saved_median_ms": _median(applied_savings),
        "applied_only_coarse_saved_pct_vs_median_baseline": _pct(
            (_median(applied_off_coarse) - _median(applied_on_coarse))
            if applied_off_coarse and applied_on_coarse else None,
            _median(applied_off_coarse),
        ),
        "clean_applied_case_count": len(clean_applied_rows),
        "clean_applied_off_coarse_median_ms": _median(clean_off_coarse),
        "clean_applied_on_coarse_median_ms": _median(clean_on_coarse),
        "clean_applied_coarse_saved_median_ms": _median(clean_savings),
        "clean_applied_coarse_saved_pct_vs_median_baseline": _pct(
            (_median(clean_off_coarse) - _median(clean_on_coarse))
            if clean_off_coarse and clean_on_coarse else None,
            _median(clean_off_coarse),
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark pre-match search windows against full-response matching.")
    parser.add_argument("--limit-per-kind", type=int, default=6)
    parser.add_argument("--kinds", default="nightmare,map", help="Comma-separated kinds to include: nightmare,map")
    parser.add_argument("--component-max", type=int, default=None, help="Filter by historical semantic_component_review.total_components")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = IDENTIFIER_ROOT / "assets" / "debug" / f"pre_match_window_benchmark_{stamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    kinds = {item.strip() for item in str(args.kinds).split(",") if item.strip()}
    cases = _collect_cases(args.limit_per_kind, kinds=kinds or None, component_max=args.component_max)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    print(f"selected_cases={len(cases)} output={output_root}", flush=True)

    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['name']}", flush=True)
        runs: dict[str, list[dict[str, Any]]] = {"window_off": [], "window_on": []}
        try:
            for mode in ("window_off", "window_on"):
                for warmup_index in range(args.warmup):
                    _run_once(case, mode, -(warmup_index + 1), output_root)
            for run_index in range(args.repeats):
                mode_order = ("window_on", "window_off") if run_index % 2 == 0 else ("window_off", "window_on")
                for mode in mode_order:
                    runs[mode].append(_run_once(case, mode, run_index, output_root))
        except Exception as exc:
            errors.append({"case": case["name"], "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"  ERROR {exc!r}\n{traceback.format_exc()}", flush=True)
            continue

        off = runs["window_off"]
        on = runs["window_on"]
        off_coarse = [float(run["coarse_match_ms"]) for run in off if run.get("coarse_match_ms") is not None]
        on_coarse = [float(run["coarse_match_ms"]) for run in on if run.get("coarse_match_ms") is not None]
        off_align = [float(run["alignment_before_player_detection_ms"]) for run in off if run.get("alignment_before_player_detection_ms") is not None]
        on_align = [float(run["alignment_before_player_detection_ms"]) for run in on if run.get("alignment_before_player_detection_ms") is not None]
        off_med = _median(off_coarse)
        on_med = _median(on_coarse)
        off_align_med = _median(off_align)
        on_align_med = _median(on_align)
        saved = (off_med - on_med) if off_med is not None and on_med is not None else None
        align_saved = (off_align_med - on_align_med) if off_align_med is not None and on_align_med is not None else None
        row = {
            **{key: value for key, value in case.items() if key != "path"},
            "off_coarse_median_ms": off_med,
            "on_coarse_median_ms": on_med,
            "coarse_saved_ms": saved,
            "coarse_saved_pct": _pct(saved, off_med),
            "off_alignment_median_ms": off_align_med,
            "on_alignment_median_ms": on_align_med,
            "alignment_saved_ms": align_saved,
            "alignment_saved_pct": _pct(align_saved, off_align_med),
            "window_applied": any(run.get("pre_match_window_applied") for run in on),
            "fallback_performed": any(run.get("pre_match_window_fallback_performed") for run in on),
            "coverage_ratio_median": _median([
                float(run["pre_match_window_coverage_ratio"])
                for run in on
                if run.get("pre_match_window_coverage_ratio") is not None
            ]),
            "same_result": _same_result(off[-1], on[-1]) if off and on else False,
            "off_best_position": off[-1].get("best_position") if off else None,
            "on_best_position": on[-1].get("best_position") if on else None,
            "off_best_scale": off[-1].get("best_scale") if off else None,
            "on_best_scale": on[-1].get("best_scale") if on else None,
            "on_fallback_reason": on[-1].get("pre_match_window_fallback_reason") if on else None,
            "on_window_scales": on[-1].get("pre_match_window_scales") if on else None,
            "on_window_disabled_by_coverage_scales": on[-1].get("pre_match_window_disabled_by_coverage_scales") if on else None,
            "on_window_empty_scales": on[-1].get("pre_match_window_empty_scales") if on else None,
        }
        rows.append(row)
        print(
            "  coarse_off={:.3f}ms coarse_on={:.3f}ms saved={:.3f}ms ({:.1f}%) applied={} fallback={} same={}".format(
                off_med or 0.0,
                on_med or 0.0,
                saved or 0.0,
                _pct(saved, off_med) or 0.0,
                row["window_applied"],
                row["fallback_performed"],
                row["same_result"],
            ),
            flush=True,
        )

    summary = {
        "created_at": stamp,
        "arguments": vars(args),
        "output_root": str(output_root),
        "overall": _summarize_rows(rows),
        "by_kind": {
            kind: _summarize_rows([row for row in rows if row.get("kind") == kind])
            for kind in ("nightmare", "map")
        },
        "errors": errors,
        "rows": rows,
    }
    (output_root / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output_root / "summary.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _round(value) for key, value in row.items()})

    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(summary["by_kind"], ensure_ascii=False, indent=2), flush=True)
    print(f"report={output_root / 'report.json'}", flush=True)
    print(f"csv={csv_path}", flush=True)
    if errors:
        print(f"errors={len(errors)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
