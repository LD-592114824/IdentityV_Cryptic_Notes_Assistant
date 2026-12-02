from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from argparse import Namespace
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_learning.tools.analyze_v3_knownbg_risk import analyze


SEEDS = (42, 3407, 2026)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _selected_threshold(summary: dict) -> tuple[str | None, dict | None]:
    candidates = [
        (method, summary.get(f"selected_{method}"))
        for method in ("joint", "dual")
        if summary.get(f"selected_{method}") is not None
    ]
    if not candidates:
        return None, None
    best_recall = max(row["known_bg_recall"] for _, row in candidates)
    near_best = [(method, row) for method, row in candidates if row["known_bg_recall"] >= best_recall - 1e-4]
    return max(
        near_best,
        key=lambda item: (
            item[1]["known_bg_precision"],
            -item[1]["structure_to_known_bg_fpr"],
            -item[1]["fog_to_known_bg_fpr"],
            -item[1]["transition_to_known_bg_fpr"],
        ),
    )


def _summary_row(label: str, summary: dict) -> dict:
    method, threshold = _selected_threshold(summary)
    threshold = threshold or {}
    return {
        "label": label,
        "seeds": ",".join(map(str, summary["seeds"])),
        "evaluated_samples": summary["evaluated_samples"],
        "structure_recall": summary["semantic"]["structure_recall"],
        "structure_iou": summary["semantic"]["structure_iou"],
        "fog_recall": summary["visibility"]["fog_recall"],
        "transition_recall": summary["visibility"]["transition_recall"],
        "transition_f1": summary["visibility"]["transition_f1"],
        "threshold_method": method or "",
        "known_bg_precision": threshold.get("known_bg_precision", 0.0),
        "known_bg_recall": threshold.get("known_bg_recall", 0.0),
        "structure_to_known_bg_fpr": threshold.get("structure_to_known_bg_fpr", 1.0),
        "fog_to_known_bg_fpr": threshold.get("fog_to_known_bg_fpr", 1.0),
        "transition_to_known_bg_fpr": threshold.get("transition_to_known_bg_fpr", 1.0),
        "gate_pass": summary["gate_pass"],
    }


def _epoch_stats(run_root: Path) -> dict:
    rows = []
    for seed in SEEDS:
        for fold in range(5):
            path = run_root / f"seed_{seed}" / f"fold_{fold}" / "best_ema.pth"
            checkpoint = torch.load(path, map_location="cpu")
            rows.append({"seed": seed, "fold": fold, "epoch": int(checkpoint["epoch"]), "checkpoint": str(path)})
    epochs = [row["epoch"] for row in rows]
    return {
        "selected_epoch": int(statistics.median(epochs)),
        "median": float(statistics.median(epochs)),
        "mean": float(statistics.mean(epochs)),
        "min": int(min(epochs)),
        "max": int(max(epochs)),
        "folds": rows,
    }


def _analysis_args(args: argparse.Namespace, seeds: list[int], label: str, prefix: str) -> Namespace:
    return Namespace(
        config=args.config,
        run_root=args.run_root,
        reports_dir=args.reports_dir,
        dataset_root=None,
        manifest=None,
        split_csv=None,
        folds_csv=None,
        seeds=seeds,
        label=label,
        prefix=prefix,
        fit_temperature=True,
        temperature_sample_pixels=args.temperature_sample_pixels,
        max_threshold_pixels=args.max_threshold_pixels,
        seed=20260903,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze V3-R1 OOF calibration, thresholds, stability, and epochs.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_rgb_multitask_production_v3_r1_152.yaml"),
    )
    parser.add_argument("--run-root", default=str(ROOT / "runs" / "production_v3_rgb152_r1"))
    parser.add_argument("--r0-run-root", default=str(ROOT / "runs" / "production_v3_rgb152"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports" / "production_v3_rgb152"))
    parser.add_argument("--final-run-dir", default=str(ROOT / "runs" / "production_v3_r1_final"))
    parser.add_argument("--temperature-sample-pixels", type=int, default=600_000)
    parser.add_argument("--max-threshold-pixels", type=int, default=3_000_000)
    args = parser.parse_args(argv)

    reports_dir = Path(args.reports_dir)
    final_run_dir = Path(args.final_run_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    final_run_dir.mkdir(parents=True, exist_ok=True)

    seed_summaries: dict[int, dict] = {}
    for seed in SEEDS:
        seed_summaries[seed] = analyze(
            _analysis_args(args, [seed], f"V3-R1 seed{seed}", f"v3_r1_seed{seed}")
        )
    multiseed = analyze(
        _analysis_args(args, list(SEEDS), "V3-R1 calibrated three-seed ensemble", "v3_r1_multiseed")
    )

    summary_rows = [_summary_row(f"seed{seed}", seed_summaries[seed]) for seed in SEEDS]
    summary_rows.append(_summary_row("three_seed_ensemble", multiseed))
    _write_csv(reports_dir / "v3_r1_multiseed_oof_summary.csv", summary_rows)
    _write_csv(reports_dir / "v3_r1_seed_stability.csv", summary_rows[:3])

    metric_keys = (
        "structure_recall",
        "fog_recall",
        "transition_f1",
        "known_bg_precision",
        "known_bg_recall",
        "structure_to_known_bg_fpr",
        "fog_to_known_bg_fpr",
        "transition_to_known_bg_fpr",
    )
    spreads = {
        key: float(max(row[key] for row in summary_rows[:3]) - min(row[key] for row in summary_rows[:3]))
        for key in metric_keys
    }
    stability_pass = bool(
        max(spreads["structure_recall"], spreads["fog_recall"], spreads["transition_f1"], spreads["known_bg_recall"])
        <= 0.15
        and all(row["gate_pass"] for row in summary_rows[:3])
    )

    r0_epochs = _epoch_stats(Path(args.r0_run_root))
    r1_epochs = _epoch_stats(Path(args.run_root))
    epoch_selection = {
        "source": "best EMA checkpoint epochs from 3 seeds x 5 folds",
        "development_samples_actual": 124,
        "prompt_development_samples": 128,
        "dataset_count_note": "The frozen split artifact contains 124 Development and 24 Frozen Test samples.",
        "E_R0": r0_epochs["selected_epoch"],
        "E_R1": r1_epochs["selected_epoch"],
        "R0": r0_epochs,
        "R1": r1_epochs,
    }
    (reports_dir / "final_epoch_selection.json").write_text(
        json.dumps(epoch_selection, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    production_summary = seed_summaries[42]
    production_method, production_threshold = _selected_threshold(production_summary)
    ensemble_method, ensemble_threshold = _selected_threshold(multiseed)
    calibration = {
        "source": "Development OOF only",
        "production_seed": 42,
        "production": production_summary["temperature"]["per_seed"]["42"],
        "per_seed": multiseed["temperature"]["per_seed"],
        "ensemble_method": multiseed["temperature"]["ensemble"],
    }
    thresholds = {
        "source": "Development OOF only",
        "production_seed": 42,
        "production_method": production_method,
        "production": production_threshold,
        "three_seed_ensemble_method": ensemble_method,
        "three_seed_ensemble": ensemble_threshold,
        "risk_constraints": {
            "structure_to_known_bg_fpr_max": 0.003,
            "fog_to_known_bg_fpr_max": 0.005,
            "transition_to_known_bg_fpr_max": 0.008,
            "known_bg_precision_min": 0.990,
        },
    }
    (final_run_dir / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (final_run_dir / "thresholds.json").write_text(
        json.dumps(thresholds, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with Path(args.config).open("r", encoding="utf-8") as f:
        final_cfg = yaml.safe_load(f)
    final_cfg["final_training"] = {
        "seed": 42,
        "development_samples": 124,
        "E_R0": epoch_selection["E_R0"],
        "E_R1": epoch_selection["E_R1"],
        "early_stopping": False,
        "frozen_test_used_for_selection": False,
    }
    final_cfg.setdefault("inference", {})
    final_cfg["inference"].update(
        {
            "rgb_only": True,
            "input": "RGB ROI",
            "room_mask": False,
            "corridor_mask": False,
            "structure_prior": False,
            "distance_prior": False,
            "calibration": "calibration.json",
            "thresholds": "thresholds.json",
        }
    )
    with (final_run_dir / "final_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(final_cfg, f, sort_keys=False, allow_unicode=True)

    lines = [
        "# V3-R1 multi-seed OOF summary",
        "",
        "| Model | Structure Recall | Structure IoU | Fog Recall | Transition F1 | KnownBG Precision | KnownBG Recall | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['label']} | {row['structure_recall']:.4f} | {row['structure_iou']:.4f} | "
            f"{row['fog_recall']:.4f} | {row['transition_f1']:.4f} | "
            f"{row['known_bg_precision']:.4f} | {row['known_bg_recall']:.4f} | {row['gate_pass']} |"
        )
    lines.extend(
        [
            "",
            f"- Seed stability pass: {stability_pass}",
            f"- E_R0: {epoch_selection['E_R0']}",
            f"- E_R1: {epoch_selection['E_R1']}",
            "- Calibration and thresholds were fitted on Development OOF only.",
            "- Production calibration/threshold selection is fixed from seed42 OOF because the production candidate seed is fixed to 42.",
        ]
    )
    (reports_dir / "v3_r1_multiseed_oof_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    stability_report = {
        "pass": stability_pass,
        "metric_spreads": spreads,
        "rule": "Core recall/F1 spreads <= 0.15 and every seed has a feasible KnownBG threshold.",
    }
    (reports_dir / "v3_r1_seed_stability.json").write_text(
        json.dumps(stability_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "stability": stability_report,
                "epochs": {"E_R0": epoch_selection["E_R0"], "E_R1": epoch_selection["E_R1"]},
                "production_threshold_method": production_method,
                "production_threshold": production_threshold,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0 if stability_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
