from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from deep_learning.train_multitask_cv import train_one_fold


def _load_yaml(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to run the production trainer.")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _as_train_args(args: argparse.Namespace, cfg: dict[str, Any], seed: int, output_dir: Path) -> SimpleNamespace:
    dataset_cfg = cfg.get("dataset", {})
    train_cfg = cfg.get("train", {})
    input_cfg = cfg.get("input", {})
    epochs = int(args.epochs or train_cfg.get("epochs", 120))
    return SimpleNamespace(
        config=str(args.config),
        dataset_root=str(args.dataset_root or dataset_cfg.get("output_root")),
        manifest=str(args.manifest or Path(dataset_cfg.get("reports_dir", ROOT / "reports" / "production_v1_88")) / "dataset_manifest.csv"),
        folds_csv=str(args.folds_csv or dataset_cfg.get("folds_csv")),
        output_dir=str(output_dir),
        fold="all",
        epochs=epochs,
        batch_size=args.batch_size,
        num_workers=int(args.num_workers if args.num_workers is not None else train_cfg.get("num_workers", 0)),
        input_width=args.input_width or input_cfg.get("width"),
        input_height=args.input_height or input_cfg.get("height"),
        lr_encoder=args.lr_encoder,
        lr_decoder=args.lr_decoder,
        device=args.device,
        limit_samples=args.limit_samples,
        no_aug=args.no_aug,
        pretrained=args.pretrained,
        seed=seed,
    )


def _finalize_best_seed(run_root: Path, rows: list[dict[str, Any]], folds: int) -> dict[str, Any]:
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), []).append(row)
    seed_scores = []
    for seed, seed_rows in by_seed.items():
        losses = [float(row.get("best_ema_loss", row.get("best_loss", 1e9))) for row in seed_rows]
        seed_scores.append((sum(losses) / max(len(losses), 1), seed))
    if not seed_scores:
        return {}
    _, best_seed = min(seed_scores)
    final_dir = run_root / "final"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(folds):
        src = run_root / f"seed_{best_seed}" / f"fold_{fold}"
        dst = final_dir / f"fold_{fold}"
        if src.exists():
            shutil.copytree(src, dst)
    summary = {
        "selected_seed": best_seed,
        "folds": folds,
        "checkpoint": "best_ema.pth",
        "source": str(run_root / f"seed_{best_seed}"),
    }
    with (final_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run(args: argparse.Namespace) -> int:
    cfg = _load_yaml(Path(args.config))
    dataset_cfg = cfg.get("dataset", {})
    train_cfg = cfg.get("train", {})
    run_root = Path(args.output_dir or train_cfg.get("output_dir", ROOT / "runs" / "production_v1_88"))
    folds = int(args.folds or dataset_cfg.get("folds", 5))
    seeds = [int(seed) for seed in (args.seeds or dataset_cfg.get("train_seeds", [20260831, 20260832, 20260833]))]

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        seed_output = run_root / f"seed_{seed}"
        train_args = _as_train_args(args, cfg, seed, seed_output)
        for fold in range(folds):
            print(f"[production_v1_88] seed={seed} fold={fold}", flush=True)
            summary = train_one_fold(train_args, cfg, fold)
            row = {"seed": seed, **summary}
            rows.append(row)
            _write_csv(run_root / "cv_summary.csv", rows)
            with (run_root / "summary.json").open("w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2)

    final_summary = _finalize_best_seed(run_root, rows, folds)
    print(json.dumps({"cv_rows": len(rows), "final": final_summary}, indent=2), flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SegFormer-B0 88-sample Production V1 CV.")
    parser.add_argument("--config", default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_multitask_5ch_production_v1_88.yaml"))
    parser.add_argument("--dataset-root")
    parser.add_argument("--manifest")
    parser.add_argument("--folds-csv")
    parser.add_argument("--output-dir")
    parser.add_argument("--folds", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--input-width", type=int)
    parser.add_argument("--input-height", type=int)
    parser.add_argument("--lr-encoder", type=float)
    parser.add_argument("--lr-decoder", type=float)
    parser.add_argument("--device")
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
