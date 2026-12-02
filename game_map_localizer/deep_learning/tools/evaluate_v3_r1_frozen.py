from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_learning.data.multitask_rgb_dataset import MultitaskFogRGBDataset, read_manifest
from deep_learning.models.segformer_multitask_rgb import SegformerB0MultitaskRGB
from deep_learning.tools.analyze_v3_knownbg_risk import _binary_row, _class_metrics, _confusion


SEM_BG = 0
SEM_STRUCTURE = 1
VIS_CLEAR = 0
VIS_TRANSITION = 1
VIS_FOG = 2
IGNORE = 255


def _read_frozen_ids(split_csv: Path, manifest: Path) -> list[str]:
    with split_csv.open("r", newline="", encoding="utf-8") as f:
        frozen = {row["sample_id"] for row in csv.DictReader(f) if row.get("split") == "test"}
    return [sample_id for sample_id in read_manifest(manifest) if sample_id in frozen]


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _per_image_class_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    classes: int,
    names: list[str],
) -> dict[str, float]:
    return _class_metrics(_confusion(pred, target, valid, classes), names)


def _distribution(rows: list[dict], key: str, higher_is_better: bool) -> dict[str, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "worst": float(np.min(values) if higher_is_better else np.max(values)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the one-time frozen V3-R1 acceptance evaluation.")
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "runs" / "production_v3_r1_final" / "final_v3_r1_ema.pth"),
    )
    parser.add_argument(
        "--calibration",
        default=str(ROOT / "runs" / "production_v3_r1_final" / "calibration.json"),
    )
    parser.add_argument(
        "--thresholds",
        default=str(ROOT / "runs" / "production_v3_r1_final" / "thresholds.json"),
    )
    parser.add_argument("--dataset-root", default="D:/IVH/multitask_dataset_v3_rgb152")
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "reports" / "production_v3_rgb152" / "dataset_manifest.csv"),
    )
    parser.add_argument(
        "--split-csv",
        default=str(ROOT / "reports" / "production_v3_rgb152" / "development_test_split.csv"),
    )
    parser.add_argument("--reports-dir", default=str(ROOT / "reports" / "production_v3_rgb152"))
    parser.add_argument("--device")
    args = parser.parse_args(argv)

    reports_dir = Path(args.reports_dir)
    metrics_path = reports_dir / "frozen_test_metrics.csv"
    per_image_path = reports_dir / "frozen_test_per_image.csv"
    if metrics_path.exists() or per_image_path.exists():
        raise RuntimeError("Frozen Test has already been evaluated; refusing to run it again.")

    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    temperature = calibration["production"]
    threshold_method = thresholds["production_method"]
    threshold = thresholds["production"]
    if threshold_method not in {"joint", "dual"} or not threshold:
        raise RuntimeError("No feasible frozen production threshold is available")

    frozen_ids = _read_frozen_ids(Path(args.split_csv), Path(args.manifest))
    if len(frozen_ids) != 24:
        raise RuntimeError(f"Expected 24 Frozen Test samples, found {len(frozen_ids)}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = SegformerB0MultitaskRGB(pretrained=False, head_style="production")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    model.eval()

    dataset = MultitaskFogRGBDataset(args.dataset_root, frozen_ids, size=(576, 960), augment=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    sem_conf = np.zeros((2, 2), dtype=np.int64)
    vis_conf = np.zeros((3, 3), dtype=np.int64)
    known_totals = {"tp": 0, "fp": 0, "fn": 0}
    known_negative_totals = {"structure": 0, "fog": 0, "transition": 0}
    known_negative_fp = {"structure": 0, "fog": 0, "transition": 0}
    per_image: list[dict] = []

    with torch.no_grad():
        for batch in loader:
            sample_id = batch["id"][0]
            image = batch["image"].to(device, non_blocking=True)
            outputs = model(image)
            sem_prob = torch.softmax(outputs.semantic_logits / float(temperature["semantic"]), dim=1)[0]
            vis_prob = torch.softmax(outputs.visibility_logits / float(temperature["visibility"]), dim=1)[0]
            p_bg = sem_prob[SEM_BG].cpu().numpy()
            p_clear = vis_prob[VIS_CLEAR].cpu().numpy()
            sem_pred = sem_prob.argmax(dim=0).cpu().numpy().astype(np.uint8)
            vis_pred = vis_prob.argmax(dim=0).cpu().numpy().astype(np.uint8)

            sem = batch["semantic_label"][0].numpy()
            sem_w = batch["semantic_weight"][0].numpy()
            vis = batch["visibility_label"][0].numpy()
            vis_w = batch["visibility_weight"][0].numpy()
            sem_valid = (sem != IGNORE) & (sem_w > 0)
            vis_valid = (vis != IGNORE) & (vis_w > 0)
            sem_conf += _confusion(sem_pred, sem, sem_valid, 2)
            vis_conf += _confusion(vis_pred, vis, vis_valid, 3)

            pos = (sem == SEM_BG) & (vis == VIS_CLEAR) & (sem_w > 0) & (vis_w > 0)
            structure = (sem == SEM_STRUCTURE) & (sem_w > 0)
            fog = (vis == VIS_FOG) & (vis_w > 0)
            transition = (vis == VIS_TRANSITION) & (vis_w > 0)
            if threshold_method == "dual":
                known_pred = (p_bg >= float(threshold["bg_threshold"])) & (
                    p_clear >= float(threshold["clear_threshold"])
                )
            else:
                known_pred = (p_bg * p_clear) >= float(threshold["threshold"])

            known = _binary_row(known_pred, pos, structure, fog, transition)
            known_totals["tp"] += int(known["tp"])
            known_totals["fp"] += int(known["fp"])
            known_totals["fn"] += int(known["fn"])
            for name, mask in (("structure", structure), ("fog", fog), ("transition", transition)):
                known_negative_totals[name] += int(mask.sum())
                known_negative_fp[name] += int((known_pred & mask).sum())

            sem_row = _per_image_class_metrics(
                sem_pred,
                sem,
                sem_valid,
                2,
                ["background", "structure"],
            )
            vis_row = _per_image_class_metrics(
                vis_pred,
                vis,
                vis_valid,
                3,
                ["clear", "transition", "fog"],
            )
            per_image.append(
                {
                    "sample_id": sample_id,
                    "structure_precision": sem_row["structure_precision"],
                    "structure_recall": sem_row["structure_recall"],
                    "structure_iou": sem_row["structure_iou"],
                    "fog_precision": vis_row["fog_precision"],
                    "fog_recall": vis_row["fog_recall"],
                    "fog_f1": vis_row["fog_f1"],
                    "transition_precision": vis_row["transition_precision"],
                    "transition_recall": vis_row["transition_recall"],
                    "transition_f1": vis_row["transition_f1"],
                    "known_bg_precision": known["known_bg_precision"],
                    "known_bg_recall": known["known_bg_recall"],
                    "structure_to_known_bg_fpr": known["structure_to_known_bg_fpr"],
                    "fog_to_known_bg_fpr": known["fog_to_known_bg_fpr"],
                    "transition_to_known_bg_fpr": known["transition_to_known_bg_fpr"],
                }
            )

    semantic = _class_metrics(sem_conf, ["background", "structure"])
    visibility = _class_metrics(vis_conf, ["clear", "transition", "fog"])
    tp, fp, fn = known_totals["tp"], known_totals["fp"], known_totals["fn"]
    known_precision = tp / max(tp + fp, 1)
    known_recall = tp / max(tp + fn, 1)
    aggregate = {
        "structure_precision": semantic["structure_precision"],
        "structure_recall": semantic["structure_recall"],
        "structure_iou": semantic["structure_iou"],
        "fog_precision": visibility["fog_precision"],
        "fog_recall": visibility["fog_recall"],
        "fog_f1": visibility["fog_f1"],
        "transition_precision": visibility["transition_precision"],
        "transition_recall": visibility["transition_recall"],
        "transition_f1": visibility["transition_f1"],
        "known_bg_precision": known_precision,
        "known_bg_recall": known_recall,
        "structure_to_known_bg_fpr": known_negative_fp["structure"] / max(known_negative_totals["structure"], 1),
        "fog_to_known_bg_fpr": known_negative_fp["fog"] / max(known_negative_totals["fog"], 1),
        "transition_to_known_bg_fpr": known_negative_fp["transition"] / max(
            known_negative_totals["transition"],
            1,
        ),
    }
    higher_is_better = {
        key: not key.endswith("_fpr")
        for key in aggregate
    }
    distributions = {
        key: _distribution(per_image, key, higher_is_better[key])
        for key in aggregate
    }
    metric_rows = [
        {
            "metric": key,
            "aggregate": aggregate[key],
            **distributions[key],
        }
        for key in aggregate
    ]
    _write_csv(metrics_path, metric_rows)
    _write_csv(per_image_path, per_image)

    primary_gate = bool(
        aggregate["structure_to_known_bg_fpr"] <= 0.003
        and aggregate["fog_to_known_bg_fpr"] <= 0.005
        and aggregate["transition_to_known_bg_fpr"] <= 0.008
        and aggregate["known_bg_precision"] >= 0.990
    )
    acceptance = {
        "status": "accepted" if primary_gate else "rejected",
        "primary_gate_pass": primary_gate,
        "frozen_samples": len(frozen_ids),
        "checkpoint": str(Path(args.checkpoint)),
        "temperature": temperature,
        "threshold_method": threshold_method,
        "threshold": threshold,
        "aggregate": aggregate,
        "per_image_distribution": distributions,
    }
    (reports_dir / "frozen_test_acceptance.json").write_text(
        json.dumps(acceptance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(acceptance, ensure_ascii=False, indent=2), flush=True)
    return 0 if primary_gate else 2


if __name__ == "__main__":
    raise SystemExit(main())
