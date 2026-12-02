from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from deep_learning.data.multitask_dataset import letterbox_image
from deep_learning.data.multitask_rgb_dataset import read_fold_assignments, read_manifest


SEM_BG = 0
SEM_STRUCTURE = 1
VIS_CLEAR = 0
VIS_TRANSITION = 1
VIS_FOG = 2
IGNORE = 255


def _load_yaml(path: Path) -> dict:
    if not path.exists() or yaml is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _read_split(path: Path) -> set[str]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return {row["sample_id"] for row in csv.DictReader(f) if row.get("split") == "development"}


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = logits.astype(np.float32) / float(temperature)
    x -= x.max(axis=0, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=0, keepdims=True).clip(min=1e-12)


def _load_label(root: Path, folder: str, sample_id: str, size: tuple[int, int]) -> np.ndarray:
    arr = cv2.imread(str(root / folder / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise RuntimeError(f"Failed to read {root / folder / (sample_id + '.png')}")
    return letterbox_image(arr, size, cv2.INTER_NEAREST, 255 if folder.endswith("labels") else 0)


def _find_oof(run_root: Path, seed: int, fold: int, sample_id: str, suffix: str) -> Path:
    path = run_root / "oof" / f"seed_{seed}" / f"fold_{fold}" / f"{sample_id}_{suffix}.npy"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _fit_temperature(samples: list[tuple[np.ndarray, np.ndarray]], classes: int) -> tuple[float, float]:
    if not samples:
        return 1.0, float("nan")
    logits = np.concatenate([x for x, _ in samples], axis=1).astype(np.float32)
    labels = np.concatenate([y for _, y in samples]).astype(np.int64)
    best_temp = 1.0
    best_nll = float("inf")
    for temp in np.round(np.arange(0.70, 3.001, 0.05), 3):
        prob = _softmax(logits.reshape(classes, -1), float(temp))
        nll = -np.log(prob[labels, np.arange(labels.size)].clip(min=1e-12)).mean()
        if nll < best_nll:
            best_nll = float(nll)
            best_temp = float(temp)
    return best_temp, best_nll


def _confusion(pred: np.ndarray, target: np.ndarray, valid: np.ndarray, classes: int) -> np.ndarray:
    conf = np.zeros((classes, classes), dtype=np.int64)
    if valid.any():
        encoded = target[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
        conf += np.bincount(encoded, minlength=classes * classes).reshape(classes, classes)
    return conf


def _class_metrics(conf: np.ndarray, names: list[str]) -> dict[str, float]:
    tp = np.diag(conf).astype(np.float64)
    pred = conf.sum(axis=0).astype(np.float64)
    target = conf.sum(axis=1).astype(np.float64)
    denom_iou = pred + target - tp
    iou = np.divide(tp, denom_iou, out=np.zeros_like(tp), where=denom_iou > 0)
    recall = np.divide(tp, target, out=np.zeros_like(tp), where=target > 0)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    out = {"miou": float(iou.mean())}
    for idx, name in enumerate(names):
        out[f"{name}_iou"] = float(iou[idx])
        out[f"{name}_recall"] = float(recall[idx])
        out[f"{name}_precision"] = float(precision[idx])
        out[f"{name}_f1"] = float(2 * precision[idx] * recall[idx] / max(precision[idx] + recall[idx], 1e-12))
    return out


def _binary_row(pred: np.ndarray, pos: np.ndarray, structure: np.ndarray, fog: np.ndarray, transition: np.ndarray) -> dict[str, float | int]:
    neg = structure | fog | transition
    tp = int((pred & pos).sum())
    fp = int((pred & neg).sum())
    fn = int((~pred & pos).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "known_bg_precision": float(precision),
        "known_bg_recall": float(recall),
        "structure_to_known_bg_fpr": float((pred & structure).sum() / max(structure.sum(), 1)),
        "fog_to_known_bg_fpr": float((pred & fog).sum() / max(fog.sum(), 1)),
        "transition_to_known_bg_fpr": float((pred & transition).sum() / max(transition.sum(), 1)),
        "pred_pixels": int(pred.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _maybe_sample(mask: np.ndarray, rng: np.random.Generator, max_count: int) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if idx.size <= max_count:
        return idx
    return rng.choice(idx, size=max_count, replace=False)


def _threshold_grid(start: float, end: float, step: float) -> list[float]:
    n = int(round((end - start) / step)) + 1
    return [round(start + i * step, 6) for i in range(n)]


def analyze(args: argparse.Namespace) -> dict:
    cfg = _load_yaml(Path(args.config))
    input_cfg = cfg.get("input", {})
    size = (int(input_cfg.get("height", 576)), int(input_cfg.get("width", 960)))
    data_cfg = cfg.get("data", {})
    dataset_root = Path(args.dataset_root or data_cfg.get("output_root", "D:/IVH/multitask_dataset_v3_rgb152"))
    manifest = Path(args.manifest or data_cfg.get("manifest", ROOT / "reports" / "production_v3_rgb152" / "dataset_manifest.csv"))
    split_csv = Path(args.split_csv or data_cfg.get("split_csv", ROOT / "reports" / "production_v3_rgb152" / "development_test_split.csv"))
    folds_csv = Path(args.folds_csv or data_cfg.get("folds_csv", ROOT / "reports" / "production_v3_rgb152" / "fold_assignments.csv"))
    run_root = Path(args.run_root)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    folds = read_fold_assignments(folds_csv)
    dev = _read_split(split_csv)
    sample_ids = [sid for sid in read_manifest(manifest) if sid in dev and sid in folds]
    sem_temp_samples: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {seed: [] for seed in args.seeds}
    vis_temp_samples: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {seed: [] for seed in args.seeds}
    per_head_sample = max(1, args.temperature_sample_pixels // max(len(sample_ids), 1))

    if args.fit_temperature:
        for sid in sample_ids:
            fold = folds[sid]
            sem = _load_label(dataset_root, "semantic_labels", sid, size)
            sem_w = _load_label(dataset_root, "semantic_weights", sid, size)
            vis = _load_label(dataset_root, "visibility_labels", sid, size)
            vis_w = _load_label(dataset_root, "visibility_weights", sid, size)
            sem_valid = (sem != IGNORE) & (sem_w > 0)
            vis_valid = (vis != IGNORE) & (vis_w > 0)
            sem_idx = _maybe_sample(sem_valid, rng, per_head_sample)
            vis_idx = _maybe_sample(vis_valid, rng, per_head_sample)
            for seed in args.seeds:
                sem_logits = np.load(_find_oof(run_root, seed, fold, sid, "semantic_logits"))
                vis_logits = np.load(_find_oof(run_root, seed, fold, sid, "visibility_logits"))
                if sem_idx.size:
                    sem_temp_samples[seed].append((sem_logits.reshape(2, -1)[:, sem_idx], sem.reshape(-1)[sem_idx]))
                if vis_idx.size:
                    vis_temp_samples[seed].append((vis_logits.reshape(3, -1)[:, vis_idx], vis.reshape(-1)[vis_idx]))

    temperatures: dict[int, dict[str, float]] = {}
    for seed in args.seeds:
        t_sem, sem_nll = _fit_temperature(sem_temp_samples[seed], 2) if args.fit_temperature else (1.0, float("nan"))
        t_vis, vis_nll = _fit_temperature(vis_temp_samples[seed], 3) if args.fit_temperature else (1.0, float("nan"))
        temperatures[seed] = {
            "semantic": t_sem,
            "semantic_nll": sem_nll,
            "visibility": t_vis,
            "visibility_nll": vis_nll,
        }

    sem_conf = np.zeros((2, 2), dtype=np.int64)
    vis_conf = np.zeros((3, 3), dtype=np.int64)
    per_image: list[dict] = []
    threshold_chunks: list[dict[str, np.ndarray]] = []
    p_clear_fog: list[np.ndarray] = []
    p_clear_transition: list[np.ndarray] = []
    threshold_per_class = max(1, args.max_threshold_pixels // max(len(sample_ids), 1) // 4)
    missing: list[str] = []

    for sid in sample_ids:
        fold = folds[sid]
        sem = _load_label(dataset_root, "semantic_labels", sid, size)
        sem_w = _load_label(dataset_root, "semantic_weights", sid, size)
        vis = _load_label(dataset_root, "visibility_labels", sid, size)
        vis_w = _load_label(dataset_root, "visibility_weights", sid, size)
        sem_probs = []
        vis_probs = []
        try:
            for seed in args.seeds:
                seed_temperature = temperatures[seed]
                sem_probs.append(
                    _softmax(
                        np.load(_find_oof(run_root, seed, fold, sid, "semantic_logits")),
                        seed_temperature["semantic"],
                    )
                )
                vis_probs.append(
                    _softmax(
                        np.load(_find_oof(run_root, seed, fold, sid, "visibility_logits")),
                        seed_temperature["visibility"],
                    )
                )
        except FileNotFoundError as exc:
            missing.append(str(exc))
            continue
        sem_prob = np.mean(sem_probs, axis=0)
        vis_prob = np.mean(vis_probs, axis=0)
        p_bg = sem_prob[SEM_BG]
        p_clear = vis_prob[VIS_CLEAR]
        p_known = p_bg * p_clear
        sem_pred = sem_prob.argmax(axis=0).astype(np.uint8)
        vis_pred = vis_prob.argmax(axis=0).astype(np.uint8)

        sem_valid = (sem != IGNORE) & (sem_w > 0)
        vis_valid = (vis != IGNORE) & (vis_w > 0)
        sem_conf += _confusion(sem_pred, sem, sem_valid, 2)
        vis_conf += _confusion(vis_pred, vis, vis_valid, 3)

        pos = (sem == SEM_BG) & (vis == VIS_CLEAR) & (sem_w > 0) & (vis_w > 0)
        structure = (sem == SEM_STRUCTURE) & (sem_w > 0)
        fog = (vis == VIS_FOG) & (vis_w > 0)
        transition = (vis == VIS_TRANSITION) & (vis_w > 0)
        pred05 = p_known >= 0.5
        img_row = {"sample_id": sid, "fold": fold, **_binary_row(pred05, pos, structure, fog, transition)}
        img_row["fog_to_clear_fpr_at_0_5"] = float(((p_clear >= 0.5) & fog).sum() / max(fog.sum(), 1))
        img_row["transition_to_clear_fpr_at_0_5"] = float(((p_clear >= 0.5) & transition).sum() / max(transition.sum(), 1))
        img_row["structure_recall"] = float(((sem_pred == SEM_STRUCTURE) & structure).sum() / max(structure.sum(), 1))
        img_row["transition_recall"] = float(((vis_pred == VIS_TRANSITION) & transition).sum() / max(transition.sum(), 1))
        per_image.append(img_row)

        if fog.any():
            p_clear_fog.append(p_clear[fog].astype(np.float32))
        if transition.any():
            p_clear_transition.append(p_clear[transition].astype(np.float32))

        idx = np.unique(
            np.concatenate(
                [
                    _maybe_sample(pos, rng, threshold_per_class),
                    _maybe_sample(structure, rng, threshold_per_class),
                    _maybe_sample(fog, rng, threshold_per_class),
                    _maybe_sample(transition, rng, threshold_per_class),
                ]
            )
        )
        flat = slice(None)
        threshold_chunks.append(
            {
                "p_bg": p_bg.reshape(-1)[idx if idx.size else flat].astype(np.float32),
                "p_clear": p_clear.reshape(-1)[idx if idx.size else flat].astype(np.float32),
                "pos": pos.reshape(-1)[idx if idx.size else flat],
                "structure": structure.reshape(-1)[idx if idx.size else flat],
                "fog": fog.reshape(-1)[idx if idx.size else flat],
                "transition": transition.reshape(-1)[idx if idx.size else flat],
            }
        )

    if not threshold_chunks:
        raise RuntimeError("No OOF predictions were evaluated")

    p_bg_scan = np.concatenate([c["p_bg"] for c in threshold_chunks])
    p_clear_scan = np.concatenate([c["p_clear"] for c in threshold_chunks])
    p_known_scan = p_bg_scan * p_clear_scan
    pos_scan = np.concatenate([c["pos"] for c in threshold_chunks])
    structure_scan = np.concatenate([c["structure"] for c in threshold_chunks])
    fog_scan = np.concatenate([c["fog"] for c in threshold_chunks])
    transition_scan = np.concatenate([c["transition"] for c in threshold_chunks])

    cal_cfg = cfg.get("calibration", {})
    joint_cfg = cal_cfg.get("joint_known_bg_search", {})
    dual_cfg = cal_cfg.get("dual_threshold_search", {})
    joint_rows = []
    for t in _threshold_grid(float(joint_cfg.get("min", 0.70)), float(joint_cfg.get("max", 0.995)), float(joint_cfg.get("step", 0.005))):
        joint_rows.append({"threshold": t, **_binary_row(p_known_scan >= t, pos_scan, structure_scan, fog_scan, transition_scan)})

    dual_rows = []
    bg_grid = _threshold_grid(float(dual_cfg.get("bg_min", 0.85)), float(dual_cfg.get("bg_max", 0.995)), float(dual_cfg.get("step", 0.005)))
    clear_grid = _threshold_grid(float(dual_cfg.get("clear_min", 0.85)), float(dual_cfg.get("clear_max", 0.995)), float(dual_cfg.get("step", 0.005)))
    for t_bg in bg_grid:
        bg_ok = p_bg_scan >= t_bg
        for t_clear in clear_grid:
            row = _binary_row(bg_ok & (p_clear_scan >= t_clear), pos_scan, structure_scan, fog_scan, transition_scan)
            dual_rows.append({"bg_threshold": t_bg, "clear_threshold": t_clear, **row})

    risk_cfg = cfg.get("evaluation", {}).get("risk_targets", {})
    targets = {
        "structure_to_known_bg_fpr": float(risk_cfg.get("structure_to_known_bg_fpr_max", 0.003)),
        "fog_to_known_bg_fpr": float(risk_cfg.get("fog_to_known_bg_fpr_max", 0.005)),
        "transition_to_known_bg_fpr": float(risk_cfg.get("transition_to_known_bg_fpr_max", 0.008)),
        "known_bg_precision": float(risk_cfg.get("known_bg_precision_min", 0.990)),
    }

    def feasible(row: dict) -> bool:
        return (
            row["structure_to_known_bg_fpr"] <= targets["structure_to_known_bg_fpr"]
            and row["fog_to_known_bg_fpr"] <= targets["fog_to_known_bg_fpr"]
            and row["transition_to_known_bg_fpr"] <= targets["transition_to_known_bg_fpr"]
            and row["known_bg_precision"] >= targets["known_bg_precision"]
        )

    def select_conservative(rows: list[dict], threshold_keys: tuple[str, ...]) -> dict | None:
        feasible_rows = [row for row in rows if feasible(row)]
        if not feasible_rows:
            return None
        best_recall = max(row["known_bg_recall"] for row in feasible_rows)
        near_best = [row for row in feasible_rows if row["known_bg_recall"] >= best_recall - 1e-4]
        return max(
            near_best,
            key=lambda row: (
                sum(float(row[key]) for key in threshold_keys),
                row["known_bg_precision"],
                *(float(row[key]) for key in threshold_keys),
            ),
        )

    selected_joint = select_conservative(joint_rows, ("threshold",))
    selected_dual = select_conservative(dual_rows, ("bg_threshold", "clear_threshold"))
    sem_metrics = _class_metrics(sem_conf, ["background", "structure"])
    vis_metrics = _class_metrics(vis_conf, ["clear", "transition", "fog"])

    def stats(values: list[np.ndarray]) -> dict[str, float]:
        if not values:
            return {"mean": 0.0, "p90": 0.0, "p95": 0.0}
        arr = np.concatenate(values)
        return {"mean": float(arr.mean()), "p90": float(np.quantile(arr, 0.90)), "p95": float(np.quantile(arr, 0.95))}

    summary = {
        "label": args.label,
        "run_root": str(run_root),
        "seeds": args.seeds,
        "samples": len(sample_ids),
        "evaluated_samples": len(per_image),
        "missing_oof": missing[:20],
        "temperature": {
            "per_seed": {str(seed): temperatures[seed] for seed in args.seeds},
            "ensemble": "mean_of_per_seed_calibrated_probabilities",
        },
        "semantic": sem_metrics,
        "visibility": vis_metrics,
        "p_clear_on_fog": stats(p_clear_fog),
        "p_clear_on_transition": stats(p_clear_transition),
        "threshold_scan_pixels": int(p_known_scan.size),
        "selected_joint": selected_joint,
        "selected_dual": selected_dual,
        "gate_pass": bool(selected_joint or selected_dual),
    }

    prefix = args.prefix
    _write_csv(reports_dir / f"{prefix}_per_image_metrics.csv", per_image)
    _write_csv(reports_dir / f"{prefix}_knownbg_joint_threshold_search.csv", joint_rows)
    _write_csv(reports_dir / f"{prefix}_knownbg_dual_threshold_search.csv", dual_rows)
    (reports_dir / f"{prefix}_corrected_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / f"{prefix}_calibration.json").write_text(json.dumps(summary["temperature"], ensure_ascii=False, indent=2), encoding="utf-8")

    temperature_text = ", ".join(
        f"seed{seed}: semantic={temperatures[seed]['semantic']:.3f}, visibility={temperatures[seed]['visibility']:.3f}"
        for seed in args.seeds
    )
    report = [
        f"# {args.label} corrected KnownBG risk",
        "",
        f"- Evaluated samples: {summary['evaluated_samples']}",
        f"- Seeds: {', '.join(map(str, args.seeds))}",
        f"- Per-seed temperature: {temperature_text}",
        f"- Structure IoU / Recall: {sem_metrics['structure_iou']:.4f} / {sem_metrics['structure_recall']:.4f}",
        f"- Fog Recall: {vis_metrics['fog_recall']:.4f}",
        f"- Transition Recall / F1: {vis_metrics['transition_recall']:.4f} / {vis_metrics['transition_f1']:.4f}",
        f"- P_Clear on Fog mean/p90/p95: {summary['p_clear_on_fog']['mean']:.4f} / {summary['p_clear_on_fog']['p90']:.4f} / {summary['p_clear_on_fog']['p95']:.4f}",
        f"- P_Clear on Transition mean/p90/p95: {summary['p_clear_on_transition']['mean']:.4f} / {summary['p_clear_on_transition']['p90']:.4f} / {summary['p_clear_on_transition']['p95']:.4f}",
        f"- Selected joint: {selected_joint}",
        f"- Selected dual: {selected_dual}",
        f"- Gate pass: {summary['gate_pass']}",
        "",
        "Fog and Transition are counted as KnownBG negatives even when semantic labels are ignore.",
    ]
    (reports_dir / f"{prefix}_corrected_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Corrected V3 KnownBG risk analysis.")
    parser.add_argument("--config", default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_rgb_multitask_production_v3_152.yaml"))
    parser.add_argument("--run-root", default=str(ROOT / "runs" / "production_v3_rgb152"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports" / "production_v3_rgb152"))
    parser.add_argument("--dataset-root")
    parser.add_argument("--manifest")
    parser.add_argument("--split-csv")
    parser.add_argument("--folds-csv")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--label", default="V3-R0")
    parser.add_argument("--prefix", default="v3_r0_seed42")
    parser.add_argument("--fit-temperature", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature-sample-pixels", type=int, default=600_000)
    parser.add_argument("--max-threshold-pixels", type=int, default=3_000_000)
    parser.add_argument("--seed", type=int, default=20260903)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    summary = analyze(parse_args(argv))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
