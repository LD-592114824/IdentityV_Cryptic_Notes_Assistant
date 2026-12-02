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


def _round(value: Any, digits: int = 3) -> Any:
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    return value


def _pct(delta: float | None, baseline: float | None) -> float | None:
    if delta is None or baseline is None or baseline <= 0:
        return None
    return delta / baseline * 100.0


def _case_identity(path: Path) -> tuple[str, int, str, str] | None:
    match = CASE_RE.search(path.name)
    if not match:
        return None
    kind = match.group(1)
    number = int(match.group(2))
    floor = match.group(3)
    return kind, number, floor, f"{kind}_{number:02d}_{floor}"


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
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _fixed_scale(cfg: dict[str, Any]) -> float | None:
    value = cfg.get("fixed_scale")
    if value is None:
        return None
    try:
        scale = float(value)
    except (TypeError, ValueError):
        return None
    return scale if scale > 0 else None


def _case_record(case_dir: Path) -> dict[str, Any] | None:
    ident = _case_identity(case_dir)
    if ident is None:
        return None
    cfg = _read_json(case_dir / "config_runtime.json")
    return {
        "name": case_dir.name,
        "kind": ident[0],
        "map_number": ident[1],
        "floor": ident[2],
        "map_id": ident[3],
        "path": case_dir,
        "fixed_scale": _fixed_scale(cfg),
        "historical_component_count": _historical_component_count(case_dir),
    }


def _collect_named_cases(case_names: list[str]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for raw_name in case_names:
        name = raw_name.strip()
        if not name:
            continue
        matches = sorted(SEMANTIC_DEBUG_ROOT.glob(f"{name}*"))
        if not matches:
            raise FileNotFoundError(f"case not found: {name}")
        if len(matches) > 1:
            raise ValueError(f"case name is ambiguous: {name} -> {[path.name for path in matches]}")
        case_dir = matches[0]
        record = _case_record(case_dir)
        if record is None:
            raise ValueError(f"case name has unsupported format: {case_dir.name}")
        selected.append(record)
    return selected


def _collect_cases(limit_per_kind: int, component_max: int) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str, str], list[Path]] = {}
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
        kind, number, _floor, _map_id = ident
        if kind == "nightmare" and number >= 14:
            continue
        component_count = _historical_component_count(case_dir)
        if component_count is None or component_count > component_max:
            continue
        try:
            cfg = _read_json(config_path)
        except Exception:
            continue
        scale = _fixed_scale(cfg)
        if scale is None:
            continue
        grouped.setdefault(ident, []).append(case_dir)

    selected: list[dict[str, Any]] = []
    for kind in ("nightmare", "map"):
        kind_groups = [
            (key, max(paths, key=lambda path: path.stat().st_mtime))
            for key, paths in grouped.items()
            if key[0] == kind
        ]
        kind_groups.sort(key=lambda item: item[1].stat().st_mtime, reverse=True)
        for key, case_dir in kind_groups[:limit_per_kind]:
            record = _case_record(case_dir)
            if record is not None:
                selected.append(record)
    return selected


def _runtime_cfg(base_cfg: dict[str, Any], output_dir: Path, *, segformer_enabled: bool) -> dict[str, Any]:
    cfg = deepcopy(base_cfg)
    cfg["processed_template_dir"] = str(DEFAULT_PROCESSED_TEMPLATE_DIR)
    cfg["output_dir"] = str(output_dir)
    cfg["output_dir_direct"] = True
    cfg["save_debug_images"] = False
    cfg["save_full_debug_images"] = False
    cfg["opencv_threads"] = "auto"
    cfg["opencv_threads_max"] = 4
    cfg["semantic_cv_candidate_pool_size"] = 48
    cfg["semantic_cv_adaptive_scale_parallel_structure_coarse_enabled"] = False
    cfg["semantic_cv_deep_learning_compare_62_148_enabled"] = False
    cfg["deep_learning_model_enabled"] = bool(segformer_enabled)
    cfg["deep_learning_model_semantic_component_max"] = 2
    return cfg


def _run_once(case: dict[str, Any], mode: str, run_index: int, output_root: Path) -> dict[str, Any]:
    config_path = case["path"] / "config_runtime.json"
    image_path = case["path"] / "input_roi.png"
    segformer_enabled = mode == "segformer_on"
    cfg = _runtime_cfg(
        _read_json(config_path),
        output_root / "runs" / case["name"] / mode / f"run_{run_index:02d}",
        segformer_enabled=segformer_enabled,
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
    segformer = payload.get("segformer_inference") or {}
    gate = segformer.get("component_gate") if isinstance(segformer, dict) else None
    if not isinstance(gate, dict):
        gate = {}
    diagnostics = payload.get("match_diagnostics") or {}
    return {
        "mode": mode,
        "run_index": run_index,
        "wall_ms": wall_ms,
        "alignment_before_player_detection_ms": timings.get("alignment_before_player_detection_ms"),
        "total_before_result_write_ms": timings.get("total_before_result_write_ms"),
        "player_detection_ms": timings.get("player_detection_ms"),
        "parallel_preprocess_wall_ms": timings.get("parallel_preprocess_wall_ms"),
        "segmentation_ms": timings.get("segmentation_ms"),
        "segformer_gate_ms": timings.get("segformer_gate_ms"),
        "segformer_148_inference_ms": timings.get("segformer_148_inference_ms"),
        "segformer_workflow_ms": timings.get("segformer_workflow_ms"),
        "known_background_fallback_ms": timings.get("known_background_fallback_ms"),
        "semantic_component_review_ms": timings.get("semantic_component_review_ms"),
        "coarse_match_ms": timings.get("coarse_match_ms"),
        "semantic_bg_candidate_filter_ms": timings.get("semantic_bg_candidate_filter_ms"),
        "best_position": payload.get("best_position"),
        "best_scale": payload.get("best_scale"),
        "confidence": payload.get("confidence"),
        "low_confidence": payload.get("low_confidence"),
        "coarse_source": diagnostics.get("coarse_source"),
        "segformer_enabled": segformer.get("enabled") if isinstance(segformer, dict) else None,
        "segformer_status": segformer.get("status") if isinstance(segformer, dict) else None,
        "segformer_skip_reason": gate.get("skip_reason"),
        "segformer_component_count": gate.get("total_components"),
        "window_applied": diagnostics.get("pre_match_window_applied"),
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


def _same_result(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("best_position") != right.get("best_position"):
        return False
    left_scale = _as_float(left.get("best_scale"))
    right_scale = _as_float(right.get("best_scale"))
    if left_scale is None or right_scale is None:
        return left.get("best_scale") == right.get("best_scale")
    return abs(left_scale - right_scale) <= 1e-6


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    enabled_align = [float(row["enabled_alignment_median_ms"]) for row in rows if row.get("enabled_alignment_median_ms") is not None]
    disabled_align = [float(row["disabled_alignment_median_ms"]) for row in rows if row.get("disabled_alignment_median_ms") is not None]
    saved_align = [float(row["disable_saved_alignment_ms"]) for row in rows if row.get("disable_saved_alignment_ms") is not None]
    enabled_total = [float(row["enabled_total_median_ms"]) for row in rows if row.get("enabled_total_median_ms") is not None]
    disabled_total = [float(row["disabled_total_median_ms"]) for row in rows if row.get("disabled_total_median_ms") is not None]
    saved_total = [float(row["disable_saved_total_ms"]) for row in rows if row.get("disable_saved_total_ms") is not None]
    return {
        "case_count": len(rows),
        "same_result_cases": sum(1 for row in rows if row.get("same_result")),
        "changed_result_cases": sum(1 for row in rows if not row.get("same_result")),
        "enabled_alignment_median_ms": _median(enabled_align),
        "disabled_alignment_median_ms": _median(disabled_align),
        "disable_saved_alignment_median_ms": _median(saved_align),
        "disable_saved_alignment_mean_ms": _mean(saved_align),
        "disable_saved_alignment_pct_vs_enabled_median": _pct(
            (_median(enabled_align) - _median(disabled_align)) if enabled_align and disabled_align else None,
            _median(enabled_align),
        ),
        "enabled_total_median_ms": _median(enabled_total),
        "disabled_total_median_ms": _median(disabled_total),
        "disable_saved_total_median_ms": _median(saved_total),
        "disable_saved_total_mean_ms": _mean(saved_total),
        "disable_saved_total_pct_vs_enabled_median": _pct(
            (_median(enabled_total) - _median(disabled_total)) if enabled_total and disabled_total else None,
            _median(enabled_total),
        ),
        "enabled_segformer_workflow_median_ms": _median([
            float(row["enabled_segformer_workflow_median_ms"])
            for row in rows
            if row.get("enabled_segformer_workflow_median_ms") is not None
        ]),
        "disabled_known_background_fallback_median_ms": _median([
            float(row["disabled_known_background_fallback_median_ms"])
            for row in rows
            if row.get("disabled_known_background_fallback_median_ms") is not None
        ]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="A/B benchmark SegFormer enabled vs disabled on sparse fixed-scale samples.")
    parser.add_argument("--limit-per-kind", type=int, default=12)
    parser.add_argument("--component-max", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--cases", default="", help="Comma-separated exact or prefix case names to test.")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = IDENTIFIER_ROOT / "assets" / "debug" / f"segformer_ab_fixed_sparse_{stamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    case_names = [item.strip() for item in str(args.cases).split(",") if item.strip()]
    cases = _collect_named_cases(case_names) if case_names else _collect_cases(args.limit_per_kind, args.component_max)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    print(f"selected_cases={len(cases)} output={output_root}", flush=True)

    for case_index, case in enumerate(cases, start=1):
        print(f"[{case_index}/{len(cases)}] {case['name']}", flush=True)
        runs: dict[str, list[dict[str, Any]]] = {"segformer_on": [], "segformer_off": []}
        try:
            for mode in ("segformer_on", "segformer_off"):
                for warmup_index in range(args.warmup):
                    _run_once(case, mode, -(warmup_index + 1), output_root)
            for run_index in range(args.repeats):
                mode_order = ("segformer_on", "segformer_off") if run_index % 2 == 0 else ("segformer_off", "segformer_on")
                for mode in mode_order:
                    runs[mode].append(_run_once(case, mode, run_index, output_root))
        except Exception as exc:
            errors.append({"case": case["name"], "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"  ERROR {exc!r}\n{traceback.format_exc()}", flush=True)
            continue

        on_runs = runs["segformer_on"]
        off_runs = runs["segformer_off"]
        enabled_align = _median_field(on_runs, "alignment_before_player_detection_ms")
        disabled_align = _median_field(off_runs, "alignment_before_player_detection_ms")
        enabled_total = _median_field(on_runs, "total_before_result_write_ms")
        disabled_total = _median_field(off_runs, "total_before_result_write_ms")
        row = {
            **{key: value for key, value in case.items() if key != "path"},
            "enabled_alignment_median_ms": enabled_align,
            "disabled_alignment_median_ms": disabled_align,
            "disable_saved_alignment_ms": (enabled_align - disabled_align) if enabled_align is not None and disabled_align is not None else None,
            "disable_saved_alignment_pct": _pct((enabled_align - disabled_align) if enabled_align is not None and disabled_align is not None else None, enabled_align),
            "enabled_total_median_ms": enabled_total,
            "disabled_total_median_ms": disabled_total,
            "disable_saved_total_ms": (enabled_total - disabled_total) if enabled_total is not None and disabled_total is not None else None,
            "disable_saved_total_pct": _pct((enabled_total - disabled_total) if enabled_total is not None and disabled_total is not None else None, enabled_total),
            "enabled_parallel_preprocess_median_ms": _median_field(on_runs, "parallel_preprocess_wall_ms"),
            "disabled_parallel_preprocess_median_ms": _median_field(off_runs, "parallel_preprocess_wall_ms"),
            "enabled_segformer_workflow_median_ms": _median_field(on_runs, "segformer_workflow_ms"),
            "enabled_segformer_148_inference_median_ms": _median_field(on_runs, "segformer_148_inference_ms"),
            "disabled_known_background_fallback_median_ms": _median_field(off_runs, "known_background_fallback_ms"),
            "enabled_coarse_median_ms": _median_field(on_runs, "coarse_match_ms"),
            "disabled_coarse_median_ms": _median_field(off_runs, "coarse_match_ms"),
            "same_result": _same_result(on_runs[-1], off_runs[-1]) if on_runs and off_runs else False,
            "enabled_best_position": on_runs[-1].get("best_position") if on_runs else None,
            "disabled_best_position": off_runs[-1].get("best_position") if off_runs else None,
            "enabled_best_scale": on_runs[-1].get("best_scale") if on_runs else None,
            "disabled_best_scale": off_runs[-1].get("best_scale") if off_runs else None,
            "enabled_confidence": on_runs[-1].get("confidence") if on_runs else None,
            "disabled_confidence": off_runs[-1].get("confidence") if off_runs else None,
            "enabled_segformer_component_count": on_runs[-1].get("segformer_component_count") if on_runs else None,
            "disabled_segformer_status": off_runs[-1].get("segformer_status") if off_runs else None,
        }
        rows.append(row)
        print(
            "  align_on={:.1f}ms align_off={:.1f}ms saved={:.1f}ms ({:.1f}%) same={}".format(
                enabled_align or 0.0,
                disabled_align or 0.0,
                row["disable_saved_alignment_ms"] or 0.0,
                row["disable_saved_alignment_pct"] or 0.0,
                row["same_result"],
            ),
            flush=True,
        )

    summary = {
        "created_at": stamp,
        "arguments": vars(args),
        "selection": (
            "explicit case list" if case_names else
            "fixed_scale samples only; nightmare_14_18 excluded; historical semantic_component_review.total_components <= component_max; latest sample per map/floor group"
        ),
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
