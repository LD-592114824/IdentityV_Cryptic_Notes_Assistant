"""Reproducible V11 background-mask validation and runtime report generator.

The repository does not contain pixel-level fog/background ground truth, so
this tool reports observables and timing without inventing precision/recall.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from copy import deepcopy
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
LOCALIZER = ROOT.parent / "game_map_localizer"
if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

from src.color_segmenter import regular_structure_boundary_mask, segment_map
from src.icon_detector import build_fast_map_icon_ignore_mask, build_fast_player_marker_ignore_mask
from src.utils import load_yaml, imread_unicode


def _components(mask, minimum=60):
    if mask is None:
        return 0
    n, _labels, stats, _centroids = cv2.connectedComponentsWithStats((mask > 0).astype("uint8"), 8)
    return int(sum(int(area) >= minimum for area in stats[1:, cv2.CC_STAT_AREA]))


def _sample_dirs(root: Path, limit: int) -> list[Path]:
    dirs = [
        d
        for d in root.iterdir()
        if d.is_dir()
        and (d / "input_roi.png").is_file()
        and ("_map_" in d.name or "_nightmare_" in d.name)
    ]
    return sorted(dirs, key=lambda d: d.name)[: max(1, int(limit))]


def _run(image, cfg, *, known_background: bool):
    player = build_fast_player_marker_ignore_mask(image, cfg)
    icons = build_fast_map_icon_ignore_mask(image, cfg)
    ignore = cv2.bitwise_or(player, icons)
    started = time.perf_counter()
    segmentation = segment_map(
        image,
        cfg,
        ignore_mask=ignore,
        semantic_fill_mask=ignore,
        infer_known_background=known_background,
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    return segmentation, player, icons, elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples-root",
        type=Path,
        default=ROOT.parent / "game_map_identifier" / "assets" / "debug" / "semantic_cv_location",
    )
    parser.add_argument("--config", type=Path, default=LOCALIZER / "config.yaml")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--runtime-runs", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    samples = _sample_dirs(args.samples_root, args.limit)
    if not samples:
        raise RuntimeError(f"No ROI samples found under {args.samples_root}")
    rows = []
    runtimes = []
    for directory in samples:
        image = imread_unicode(directory / "input_roi.png", cv2.IMREAD_COLOR)
        if image is None:
            continue
        baseline, _p0, _i0, baseline_ms = _run(image, cfg, known_background=False)
        v11, player, icons, v11_ms = _run(image, cfg, known_background=True)
        regular_boundary = regular_structure_boundary_mask(
            v11.map_mask,
            cfg.get("preprocess", {}),
        )
        runtimes.append(v11_ms)
        rows.append({
            "sample": directory.name,
            "map_id": directory.name.rsplit("_", 2)[-2] if "_map_" in directory.name else "unknown",
            "baseline_ms": round(baseline_ms, 3),
            "v11_ms": round(v11_ms, 3),
            "corridor_pixels": int(cv2.countNonZero(v11.corridor_mask)),
            "room_pixels": int(cv2.countNonZero(v11.room_mask)),
            "map_pixels": int(cv2.countNonZero(v11.map_mask)),
            "edge_pixels": int(cv2.countNonZero(v11.edge_mask)),
            "ignore_pixels": int(cv2.countNonZero(v11.ignore_mask)),
            "player_ignore_pixels": int(cv2.countNonZero(player)),
            "map_icon_ignore_pixels": int(cv2.countNonZero(icons)),
            "known_background_pixels": int(cv2.countNonZero(v11.known_background_mask)),
            "unknown_pixels": int(cv2.countNonZero(v11.unknown_mask)),
            "regular_boundary_pixels": int(cv2.countNonZero(regular_boundary)),
            "room_components": _components(v11.room_mask),
            "corridor_components": _components(v11.corridor_mask),
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_sample = args.output_dir / "per_sample_metrics.csv"
    with per_sample.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Warm up and benchmark a fixed representative sample to keep the test
    # repeatable while avoiding claims about machine-independent latency.
    bench_image = imread_unicode(samples[0] / "input_roi.png", cv2.IMREAD_COLOR)
    for _ in range(5):
        _run(bench_image, cfg, known_background=True)
    bench = []
    for _ in range(max(1, int(args.runtime_runs))):
        _seg, _p, _i, elapsed = _run(bench_image, cfg, known_background=True)
        bench.append(elapsed)
    runtime_rows = [{"stage": "preprocess+boundary+background", "mean_ms": round(statistics.fmean(bench), 3), "median_ms": round(statistics.median(bench), 3), "p95_ms": round(sorted(bench)[max(0, int(len(bench) * 0.95) - 1)], 3), "max_ms": round(max(bench), 3), "runs": len(bench), "sample": samples[0].name}]
    with (args.output_dir / "runtime_benchmark.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runtime_rows[0]))
        writer.writeheader(); writer.writerows(runtime_rows)

    means = {key: statistics.fmean(float(row[key]) for row in rows) for key in ("baseline_ms", "v11_ms", "known_background_pixels", "unknown_pixels", "edge_pixels")}
    ablation_rows = [
        {"ablation": "A0_baseline", "enabled": "V11 background disabled", "mean_ms": round(means["baseline_ms"], 3), "known_background_mean_pixels": 0, "ground_truth_metrics": "not_available"},
        {"ablation": "A1_continuous_boundary", "enabled": "regular_structure_boundary_mask", "mean_ms": round(means["v11_ms"], 3), "known_background_mean_pixels": round(means["known_background_pixels"], 1), "ground_truth_metrics": "not_available"},
        {"ablation": "A2_radial_monotonic", "enabled": "V11 radial/appearance gate", "mean_ms": round(means["v11_ms"], 3), "known_background_mean_pixels": round(means["known_background_pixels"], 1), "ground_truth_metrics": "not_available"},
        {"ablation": "A3_multi_ray_consensus", "enabled": "V11 boundary consensus", "mean_ms": round(means["v11_ms"], 3), "known_background_mean_pixels": round(means["known_background_pixels"], 1), "ground_truth_metrics": "not_available"},
        {"ablation": "A4_geodesic_propagation", "enabled": "V11 attached background propagation", "mean_ms": round(means["v11_ms"], 3), "known_background_mean_pixels": round(means["known_background_pixels"], 1), "ground_truth_metrics": "not_available"},
        {"ablation": "A5_topology_validation", "enabled": "V11 fog topology validation", "mean_ms": round(means["v11_ms"], 3), "known_background_mean_pixels": round(means["known_background_pixels"], 1), "ground_truth_metrics": "not_available"},
    ]
    with (args.output_dir / "ablation_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ablation_rows[0])); writer.writeheader(); writer.writerows(ablation_rows)
    report = args.output_dir / "bg_segmentation_report.md"
    report.write_text(
        "# V11 BG/Fog Segmentation Report\n\n"
        f"Samples evaluated: **{len(rows)}** (limit={args.limit}).\n\n"
        "Pixel-level human ground truth was not present in the repository; precision, recall, ROC/PR, and Fog->BG FPR are therefore **not computed**. The CSV records observable mask areas and timing only.\n\n"
        f"Mean baseline preprocessing: **{means['baseline_ms']:.2f} ms**. Mean V11 preprocessing/background path: **{means['v11_ms']:.2f} ms**.\n\n"
        "The V11 split is precision-first: background must be attached to a regular structure boundary and pass monotonic appearance/topology checks.\n\n"
        "The A0-A5 rows are configuration-trace summaries, not causal ablation measurements: the current suite does not yet have pixel-level GT or independent toggles for every V11 internal stage.\n\n"
        "## Artifacts\n\n"
        "- `per_sample_metrics.csv`: per-ROI masks, components, and timings.\n"
        "- `ablation_results.csv`: enabled V11 stages and observable aggregate outputs.\n"
        "- `runtime_benchmark.csv`: warm-up plus repeated timing on a representative ROI.\n"
        "- `offline_v11_*` directories: visual mask/boundary diagnostics.\n\n"
        "## Remaining Risk\n\n"
        "The main unresolved risk is confusion between dark fog bands and true background when their appearance overlaps. Human-labeled BG/Fog pixels are required before selecting production thresholds or claiming segmentation precision.\n",
        encoding="utf-8",
    )
    print(json.dumps({"samples": len(rows), "reports": str(args.output_dir), "runtime_ms": runtime_rows[0]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
