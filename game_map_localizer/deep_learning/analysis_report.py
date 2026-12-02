from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
RUN = ROOT / "runs" / "segformer_b0_pilot"
DATA = Path(r"D:\IVH\fog_background_annotation_dataset")


def metric(probability: np.ndarray, label: np.ndarray, threshold: float) -> tuple[float, float, float]:
    if label.shape != probability.shape:
        label = cv2.resize(label, (probability.shape[1], probability.shape[0]), interpolation=cv2.INTER_NEAREST)
    valid = label != 255
    truth_bg = (label == 1) & valid
    pred_bg = (probability >= threshold) & valid
    tp = np.count_nonzero(truth_bg & pred_bg)
    fp = np.count_nonzero((~truth_bg) & pred_bg)
    fn = np.count_nonzero(truth_bg & ~pred_bg)
    fog = (~truth_bg) & valid
    return tp / max(1, tp + fp), tp / max(1, tp + fn), fp / max(1, np.count_nonzero(fog))


def main() -> int:
    with (REPORT / "dataset_manifest.csv").open(encoding="utf-8") as handle:
        sample_ids = [row["sample_id"] for row in csv.DictReader(handle) if row.get("status") == "completed"]
    summary = []
    for channels in (3, 5):
        values = []
        for sample_id in sample_ids:
            probability = np.load(RUN / f"channels_{channels}" / f"{sample_id}_oof_probability.npy")
            label = cv2.imread(str(DATA / "labels" / f"{sample_id}_label.png"), cv2.IMREAD_GRAYSCALE)
            values.append(metric(probability, label, 0.95))
        summary.append([channels, float(np.mean([v[0] for v in values])), float(np.mean([v[1] for v in values])), float(np.mean([v[2] for v in values]))])
    with (REPORT / "rgb_vs_5channel_ablation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["channels", "mean_bg_precision", "mean_bg_recall", "mean_fog_to_bg_fpr"]); writer.writerows(summary)
    rows = []
    probabilities = [np.load(RUN / "channels_5" / f"{sid}_oof_probability.npy").ravel() for sid in sample_ids]
    labels = []
    for sid, probability_item in zip(sample_ids, probabilities):
        original = cv2.imread(str(DATA / "labels" / f"{sid}_label.png"), cv2.IMREAD_GRAYSCALE)
        labels.append(cv2.resize(original, (320, 192), interpolation=cv2.INTER_NEAREST).ravel())
    probability = np.concatenate(probabilities); label = np.concatenate(labels)
    for threshold in np.arange(0.5, 0.996, 0.005):
        precision, recall, fpr = metric(probability, label, float(threshold)); rows.append([f"{threshold:.3f}", precision, recall, fpr])
    with (REPORT / "oof_threshold_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["threshold", "bg_precision", "bg_recall", "fog_to_bg_fpr"]); writer.writerows(rows)
    payload = {"completed_samples": len(sample_ids), "folds": 5, "epochs_per_fold": 3, "device": "cuda RTX 5070", "status": "pilot_complete", "temperature_calibration": "not_fitted", "final_pilot": "not_trained"}
    (REPORT / "segformer_b0_52sample_pilot_report.md").write_text("# SegFormer-B0 52-sample Pilot\n\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n\nThe 5-fold RGB-only and 5-channel OOF pilot completed. Metrics are in `rgb_vs_5channel_ablation.csv`; threshold results are in `oof_threshold_sweep.csv`. This was a 3-epoch feasibility run, not the final 100-epoch model.\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
