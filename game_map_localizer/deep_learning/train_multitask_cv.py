from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from deep_learning.data.multitask_dataset import MultitaskFogDataset, read_fold_assignments, read_manifest
from deep_learning.models.segformer_multitask_5ch import SegformerB0Multitask5ch, known_bg_probability
from deep_learning.multitask_losses import multitask_loss
from deep_learning.multitask_metrics import class_metrics_from_confusion, known_bg_binary_metrics, update_multitask_confusions


LOSS_KEYS = {
    "semantic_class_weights",
    "visibility_class_weights",
    "semantic_focal_gamma",
    "visibility_focal_gamma",
    "semantic_loss_weight",
    "visibility_loss_weight",
    "known_bg_weight",
    "known_bg_tversky_alpha",
    "known_bg_tversky_beta",
    "ignore_index",
}


def _load_yaml(path: Path) -> dict:
    if not path.exists() or yaml is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


def _mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def _set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_ema(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if torch.is_floating_point(value)
    }


def _update_ema(model: torch.nn.Module, ema: dict[str, torch.Tensor], decay: float) -> None:
    state = model.state_dict()
    for name, value in state.items():
        if name in ema:
            ema[name].mul_(decay).add_(value.detach(), alpha=1.0 - decay)


def _evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    loss_cfg: dict,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    model.eval()
    val_parts = []
    sem_conf = np.zeros((2, 2), dtype=np.int64)
    vis_conf = np.zeros((3, 3), dtype=np.int64)
    known_metrics_rows = []
    with torch.no_grad():
        for batch in val_loader:
            batch = _to_device(batch, device)
            outputs = model(batch["image"])
            _, parts = multitask_loss(outputs, batch, **loss_cfg)
            val_parts.append(parts)
            update_multitask_confusions(outputs, batch, sem_conf, vis_conf)
            known_metrics_rows.append(known_bg_binary_metrics(outputs, batch))
    return (
        _mean_dict(val_parts),
        {f"semantic_{k}": v for k, v in class_metrics_from_confusion(sem_conf).items()},
        {f"visibility_{k}": v for k, v in class_metrics_from_confusion(vis_conf).items()},
        _mean_dict(known_metrics_rows),
    )


def _evaluate_ema(
    model: torch.nn.Module,
    ema: dict[str, torch.Tensor],
    val_loader: DataLoader,
    device: torch.device,
    loss_cfg: dict,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    backup = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if name in ema
    }
    model.load_state_dict(ema, strict=False)
    try:
        return _evaluate(model, val_loader, device, loss_cfg)
    finally:
        model.load_state_dict(backup, strict=False)


def train_one_fold(args: argparse.Namespace, cfg: dict, fold: int) -> dict[str, float]:
    _set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    input_cfg = cfg.get("input", {})
    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    loss_cfg = {key: value for key, value in cfg.get("loss", {}).items() if key in LOSS_KEYS}

    size = (int(args.input_height or input_cfg.get("height", 576)), int(args.input_width or input_cfg.get("width", 960)))
    assignments = read_fold_assignments(args.folds_csv)
    sample_ids = [sid for sid in read_manifest(args.manifest) if sid in assignments]
    train_ids = [sid for sid in sample_ids if assignments.get(sid) != fold]
    val_ids = [sid for sid in sample_ids if assignments.get(sid) == fold]
    if args.limit_samples:
        train_ids = train_ids[: args.limit_samples]
        val_ids = val_ids[: max(1, min(args.limit_samples // 4, len(val_ids)))]

    dataset_kwargs = {
        "distance_clip": float(input_cfg.get("distance_clip", 32.0)),
        "safe_dilate_iterations": int(input_cfg.get("safe_dilate_iterations", 1)),
    }
    train_ds = MultitaskFogDataset(
        args.dataset_root,
        train_ids,
        size=size,
        augment=not args.no_aug,
        structure_corruption_prob=float(input_cfg.get("structure_corruption_prob", 0.0)),
        **dataset_kwargs,
    )
    val_ds = MultitaskFogDataset(args.dataset_root, val_ids, size=size, augment=False, **dataset_kwargs)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size or int(train_cfg.get("batch_size", 2)), shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = SegformerB0Multitask5ch(
        backbone=str(model_cfg.get("backbone", "nvidia/mit-b0")),
        decoder_hidden_size=int(model_cfg.get("decoder_hidden_size", 256)),
        pretrained=bool(args.pretrained),
        head_style=str(model_cfg.get("head_style", "production")),
    ).to(device)

    encoder_params = list(model.segformer.parameters())
    head_params = [p for name, p in model.named_parameters() if not name.startswith("segformer.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": float(args.lr_encoder or train_cfg.get("lr_encoder", 6e-6))},
            {"params": head_params, "lr": float(args.lr_decoder or train_cfg.get("lr_decoder", 6e-5))},
        ],
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    epochs = int(args.epochs or train_cfg.get("epochs", 80))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and bool(train_cfg.get("amp", True)))
    out_dir = Path(args.output_dir) / f"fold_{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    best_ema_loss = float("inf")
    best_monitor_loss = float("inf")
    best_metrics: dict[str, float] = {}
    best_ema_metrics: dict[str, float] = {}
    history: list[dict[str, float | int]] = []
    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    ema_decay = float(train_cfg.get("ema_decay", 0.0))
    ema_state = _init_ema(model) if ema_decay > 0.0 else None
    ema_updates = 0
    patience = int(train_cfg.get("patience", 0) or 0)
    min_delta = float(train_cfg.get("min_delta", 0.0))
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_parts = []
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, 1):
            batch = _to_device(batch, device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda" and bool(train_cfg.get("amp", True))):
                outputs = model(batch["image"])
                loss, parts = multitask_loss(outputs, batch, **loss_cfg)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("max_grad_norm", 1.0)))
                scaler.step(optimizer)
                scaler.update()
                if ema_state is not None:
                    ema_updates += 1
                    warmup_decay = (1.0 + ema_updates) / (10.0 + ema_updates)
                    _update_ema(model, ema_state, min(ema_decay, warmup_decay))
                optimizer.zero_grad(set_to_none=True)
            train_parts.append(parts)

        val_mean, sem_metrics, vis_metrics, known_metrics = _evaluate(model, val_loader, device, loss_cfg)
        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in _mean_dict(train_parts).items()},
            **{f"val_{k}": v for k, v in val_mean.items()},
            **sem_metrics,
            **vis_metrics,
            **known_metrics,
        }
        if ema_state is not None:
            ema_val_mean, ema_sem_metrics, ema_vis_metrics, ema_known_metrics = _evaluate_ema(model, ema_state, val_loader, device, loss_cfg)
            row.update({
                **{f"ema_val_{k}": v for k, v in ema_val_mean.items()},
                **{f"ema_{k}": v for k, v in ema_sem_metrics.items()},
                **{f"ema_{k}": v for k, v in ema_vis_metrics.items()},
                **{f"ema_{k}": v for k, v in ema_known_metrics.items()},
            })
        history.append(row)
        print(json.dumps(row, ensure_ascii=True))
        if val_mean.get("loss", float("inf")) < best_loss:
            best_loss = val_mean["loss"]
            best_metrics = {k: float(v) for k, v in row.items() if k != "epoch"}
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": best_metrics}, out_dir / "best.pth")
        if ema_state is not None and row.get("ema_val_loss", float("inf")) < best_ema_loss:
            best_ema_loss = float(row["ema_val_loss"])
            best_ema_metrics = {k: float(v) for k, v in row.items() if k != "epoch"}
            torch.save({"model": ema_state, "epoch": epoch, "metrics": best_ema_metrics, "ema_decay": ema_decay}, out_dir / "best_ema.pth")
        monitor_loss = float(row.get("ema_val_loss", val_mean.get("loss", float("inf"))))
        if monitor_loss < best_monitor_loss - min_delta:
            best_monitor_loss = monitor_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= patience:
                print(json.dumps({"early_stop": True, "epoch": epoch, "best_monitor_loss": best_monitor_loss}, ensure_ascii=True))
                break

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({key for row in history for key in row.keys()}))
        writer.writeheader()
        writer.writerows(history)

    model.eval()
    checkpoint_path = out_dir / "best_ema.pth" if (out_dir / "best_ema.pth").is_file() else out_dir / "best.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model") if isinstance(checkpoint, dict) else checkpoint
    if isinstance(state, dict):
        model.load_state_dict(state, strict=False)
    oof_dir = out_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for batch in val_loader:
            sample_id = batch["id"][0]
            batch = _to_device(batch, device)
            outputs = model(batch["image"])
            prob = known_bg_probability(outputs.semantic_logits, outputs.visibility_logits)[0].detach().cpu().numpy().astype(np.float32)
            np.save(str(oof_dir / f"{sample_id}.npy"), prob)

    summary = {"fold": float(fold), "best_loss": float(best_loss), **best_metrics}
    if ema_state is not None:
        summary.update({"best_ema_loss": float(best_ema_loss), **{f"best_ema_{k}": v for k, v in best_ema_metrics.items()}})
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multitask SegFormer-B0 5ch fog/background model.")
    parser.add_argument("--config", default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_multitask_5ch_pilot.yaml"))
    parser.add_argument("--dataset-root", default="D:/IVH/fog_background_multitask_dataset")
    parser.add_argument("--manifest", default=str(ROOT / "reports" / "multitask_dataset_manifest.csv"))
    parser.add_argument("--folds-csv", default=str(ROOT / "reports" / "multitask_fold_assignments.csv"))
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "segformer_b0_multitask_5ch"))
    parser.add_argument("--fold", default="0", help="Fold index or all")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--input-width", type=int)
    parser.add_argument("--input-height", type=int)
    parser.add_argument("--lr-encoder", type=float)
    parser.add_argument("--lr-decoder", type=float)
    parser.add_argument("--device")
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = _load_yaml(Path(args.config))
    folds = range(5) if args.fold == "all" else [int(args.fold)]
    summaries = [train_one_fold(args, cfg, fold) for fold in folds]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"Wrote summary to {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
