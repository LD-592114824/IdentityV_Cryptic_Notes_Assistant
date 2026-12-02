from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
IDENTIFIER = ROOT / "game_map_identifier"
LOCALIZER = ROOT / "game_map_localizer"
SAMPLES = IDENTIFIER / "assets" / "debug" / "semantic_cv_location"
if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

import localize_frame  # noqa: E402
from localize_frame import localize_image  # noqa: E402

CASE_RE = re.compile(r"^(?P<stamp>\d{8}_\d{6}_\d{3})_(?P<kind>nightmare|map)_(?P<num>\d{2})_(?P<floor>1st|2nd|b1)$")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stamp_seconds(value: str) -> float:
    return datetime.strptime(value, "%Y%m%d_%H%M%S_%f").timestamp()


def samples() -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = {}
    for path in SAMPLES.iterdir():
        match = CASE_RE.match(path.name)
        if not match or not (path / "input_roi.png").exists() or not (path / "config_runtime.json").exists():
            continue
        if match.group("kind") != "nightmare":
            continue
        map_id = f"nightmare_{int(match.group('num')):02d}_{match.group('floor')}"
        grouped.setdefault(map_id, []).append(path)
    for values in grouped.values():
        values.sort(key=lambda item: stamp_seconds(CASE_RE.match(item.name).group("stamp")))
    return grouped


def sequences(grouped: dict[str, list[Path]], max_gap_seconds: float, min_length: int) -> list[tuple[str, list[Path]]]:
    selected: list[tuple[str, list[Path]]] = []
    for map_id, values in grouped.items():
        current: list[Path] = []
        previous_time: float | None = None
        for value in values:
            stamp = CASE_RE.match(value.name).group("stamp")
            current_time = stamp_seconds(stamp)
            if previous_time is None or current_time - previous_time <= max_gap_seconds:
                current.append(value)
            else:
                if len(current) >= min_length:
                    selected.append((map_id, current))
                current = [value]
            previous_time = current_time
        if len(current) >= min_length:
            selected.append((map_id, current))
    return selected


def run_case(case: Path, map_id: str, cfg: dict[str, Any], temporal: bool) -> dict[str, Any]:
    if not temporal:
        cfg["temporal_alignment_enabled"] = False
    started = time.perf_counter()
    payload = localize_image(
        str(case / "config_runtime.json"),
        str(case / "input_roi.png"),
        map_id,
        config_data=cfg,
        write_result=False,
        emit_console=False,
    )
    wall = (time.perf_counter() - started) * 1000.0
    timings = payload.get("timings") or {}
    temporal_result = payload.get("temporal_alignment") or {}
    return {
        "case": case.name,
        "wall_ms": wall,
        "alignment_ms": timings.get("alignment_before_player_detection_ms"),
        "coarse_ms": timings.get("coarse_match_ms"),
        "position": payload.get("best_position"),
        "scale": payload.get("best_scale"),
        "score": (payload.get("top_k_candidates") or [{}])[0].get("score"),
        "temporal_used": temporal_result.get("temporal_alignment_used", False),
        "temporal_fallback": temporal_result.get("temporal_alignment_fallback", False),
        "dx": temporal_result.get("temporal_alignment_dx"),
        "dy": temporal_result.get("temporal_alignment_dy"),
    }


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-gap-seconds", type=float, default=45.0)
    parser.add_argument("--min-length", type=int, default=3)
    parser.add_argument("--max-sequences", type=int, default=12)
    parser.add_argument("--max-frames-per-sequence", type=int, default=12)
    args = parser.parse_args()
    grouped = samples()
    selected = sequences(grouped, args.max_gap_seconds, args.min_length)
    selected.sort(key=lambda item: len(item[1]), reverse=True)
    selected = selected[: max(1, args.max_sequences)]
    selected = [(map_id, cases[: max(args.min_length, args.max_frames_per_sequence)]) for map_id, cases in selected]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = IDENTIFIER / "assets" / "debug" / f"temporal_alignment_sequence_benchmark_{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"created_at": stamp, "settings": vars(args), "sequences": [], "errors": []}
    for map_id, cases in selected:
        baseline: list[dict[str, Any]] = []
        temporal: list[dict[str, Any]] = []
        try:
            localize_frame._TEMPORAL_ALIGNMENT_STATE.clear()
            for case in cases:
                cfg = deepcopy(read_json(case / "config_runtime.json"))
                baseline.append(run_case(case, map_id, cfg, False))
            localize_frame._TEMPORAL_ALIGNMENT_STATE.clear()
            for case in cases:
                cfg = deepcopy(read_json(case / "config_runtime.json"))
                temporal.append(run_case(case, map_id, cfg, True))
            changed = sum(
                1
                for left, right in zip(baseline, temporal)
                if left["position"] != right["position"]
                or (left["scale"] is not None and right["scale"] is not None and abs(float(left["scale"]) - float(right["scale"])) > 1e-6)
            )
            report["sequences"].append(
                {
                    "map_id": map_id,
                    "cases": [case.name for case in cases],
                    "baseline": baseline,
                    "temporal": temporal,
                    "baseline_alignment_median_ms": median([float(row["alignment_ms"]) for row in baseline if row["alignment_ms"] is not None]),
                    "temporal_alignment_median_ms": median([float(row["alignment_ms"]) for row in temporal if row["alignment_ms"] is not None]),
                    "baseline_wall_median_ms": median([float(row["wall_ms"]) for row in baseline]),
                    "temporal_wall_median_ms": median([float(row["wall_ms"]) for row in temporal]),
                    "temporal_used_count": sum(1 for row in temporal if row["temporal_used"]),
                    "temporal_fallback_count": sum(1 for row in temporal if row["temporal_fallback"]),
                    "result_changed_count": changed,
                }
            )
            print(f"{map_id}: n={len(cases)} used={report['sequences'][-1]['temporal_used_count']} baseline={report['sequences'][-1]['baseline_alignment_median_ms']:.1f}ms temporal={report['sequences'][-1]['temporal_alignment_median_ms']:.1f}ms", flush=True)
        except Exception as exc:
            report["errors"].append({"map_id": map_id, "error": repr(exc)})
    report["summary"] = {
        "sequence_count": len(report["sequences"]),
        "sample_count": sum(len(item["cases"]) for item in report["sequences"]),
        "temporal_used_count": sum(item["temporal_used_count"] for item in report["sequences"]),
        "temporal_fallback_count": sum(item["temporal_fallback_count"] for item in report["sequences"]),
        "result_changed_count": sum(item["result_changed_count"] for item in report["sequences"]),
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report={output / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
