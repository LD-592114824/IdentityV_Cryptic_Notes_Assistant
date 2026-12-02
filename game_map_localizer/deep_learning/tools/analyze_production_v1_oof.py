from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists() or yaml is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _binary_counts(prob: np.ndarray, target: np.ndarray, valid: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    pred = prob >= threshold
    tp = int((pred & target & valid).sum())
    fp = int((pred & ~target & valid).sum())
    fn = int((~pred & target & valid).sum())
    tn = int((~pred & ~target & valid).sum())
    return tp, fp, fn, tn


def _metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    return {
        "iou": float(tp / max(tp + fp + fn, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "fpr": float(fp / max(fp + tn, 1)),
    }


def analyze(args: argparse.Namespace) -> int:
    cfg = _load_yaml(Path(args.config))
    dataset_cfg = cfg.get("dataset", {})
    calib_cfg = cfg.get("calibration", {})
    dataset_root = Path(args.dataset_root or dataset_cfg.get("output_root"))
    reports_dir = Path(args.reports_dir or dataset_cfg.get("reports_dir"))
    run_root = Path(args.run_root or cfg.get("train", {}).get("output_dir"))
    folds_csv = Path(args.folds_csv or dataset_cfg.get("folds_csv"))
    thresholds = [float(x) for x in (args.thresholds or calib_cfg.get("known_bg_thresholds", [0.5]))]

    fold_rows = _read_csv(folds_csv)
    per_sample: list[dict[str, Any]] = []
    overall_by_threshold: dict[float, list[tuple[int, int, int, int]]] = {threshold: [] for threshold in thresholds}

    for row in fold_rows:
        sid = row["sample_id"]
        fold = int(row["fold"])
        candidates = sorted(run_root.glob(f"seed_*/fold_{fold}/oof/{sid}.npy"))
        if not candidates:
            candidates = sorted((run_root / "final" / f"fold_{fold}" / "oof").glob(f"{sid}.npy"))
        if not candidates:
            continue
        probs = [np.load(str(path)).astype(np.float32) for path in candidates]
        prob = np.mean(np.stack(probs, axis=0), axis=0)
        semantic = cv2.imread(str(dataset_root / "semantic_labels" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        semantic_w = cv2.imread(str(dataset_root / "semantic_weights" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        visibility = cv2.imread(str(dataset_root / "visibility_labels" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        visibility_w = cv2.imread(str(dataset_root / "visibility_weights" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        if semantic is None or semantic_w is None or visibility is None or visibility_w is None:
            continue
        if prob.shape != semantic.shape:
            prob = cv2.resize(prob, (semantic.shape[1], semantic.shape[0]), interpolation=cv2.INTER_LINEAR)
        valid = (semantic != 255) & (visibility != 255) & (semantic_w > 0) & (visibility_w > 0)
        target = (semantic == 0) & (visibility == 0)
        for threshold in thresholds:
            counts = _binary_counts(prob, target, valid, threshold)
            overall_by_threshold[threshold].append(counts)
            metrics = _metrics(*counts)
            per_sample.append({"sample_id": sid, "fold": fold, "threshold": threshold, **metrics, "tp": counts[0], "fp": counts[1], "fn": counts[2], "tn": counts[3]})

    sweep_rows: list[dict[str, Any]] = []
    for threshold, count_rows in overall_by_threshold.items():
        if not count_rows:
            continue
        totals = tuple(sum(count[i] for count in count_rows) for i in range(4))
        sweep_rows.append({"threshold": threshold, **_metrics(*totals), "tp": totals[0], "fp": totals[1], "fn": totals[2], "tn": totals[3]})

    target_fpr = float(calib_cfg.get("target_known_bg_fpr", 0.05))
    eligible = [row for row in sweep_rows if row["fpr"] <= target_fpr]
    selected = max(eligible or sweep_rows, key=lambda row: (row["iou"], row["recall"])) if sweep_rows else {}

    _write_csv(reports_dir / "threshold_sweep.csv", sweep_rows)
    _write_csv(reports_dir / "per_sample_oof_metrics.csv", per_sample)
    failures = sorted(per_sample, key=lambda row: (float(row["fp"]) + float(row["fn"]), -float(row["iou"])), reverse=True)[:20]
    _write_csv(reports_dir / "failure_cases.csv", failures)
    (reports_dir / "failure_cases").mkdir(parents=True, exist_ok=True)

    lines = [
        "# Production V1 OOF Risk Report",
        "",
        f"- OOF samples analyzed: {len({row['sample_id'] for row in per_sample})}",
        f"- Thresholds swept: {len(thresholds)}",
        f"- Target KnownBG FPR: {target_fpr:.4f}",
    ]
    if selected:
        lines.extend([
            f"- Selected threshold: {selected['threshold']}",
            f"- Selected IoU: {selected['iou']:.4f}",
            f"- Selected precision: {selected['precision']:.4f}",
            f"- Selected recall: {selected['recall']:.4f}",
            f"- Selected FPR: {selected['fpr']:.4f}",
        ])
    lines.extend(["", "## Highest-Risk Samples", ""])
    for row in failures[:10]:
        lines.append(f"- {row['sample_id']} @ {row['threshold']}: fp={row['fp']}, fn={row['fn']}, iou={row['iou']:.4f}")
    (reports_dir / "risk_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, "samples": len({row["sample_id"] for row in per_sample})}, indent=2))
    return 0 if sweep_rows else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Production V1 OOF known-background probabilities.")
    parser.add_argument("--config", default="D:/IVH/python-opencv-16-1-16-16/game_map_localizer/deep_learning/configs/segformer_b0_multitask_5ch_production_v1_88.yaml")
    parser.add_argument("--dataset-root")
    parser.add_argument("--reports-dir")
    parser.add_argument("--run-root")
    parser.add_argument("--folds-csv")
    parser.add_argument("--thresholds", type=float, nargs="+")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(analyze(parse_args()))
