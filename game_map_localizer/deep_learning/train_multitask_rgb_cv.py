from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from deep_learning.data.multitask_rgb_dataset import MultitaskFogRGBDataset, read_fold_assignments, read_manifest
from deep_learning.models.segformer_multitask_rgb import SegformerB0MultitaskRGB, known_bg_probability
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
    "known_bg_loss_type",
    "known_bg_negative_gamma",
    "clear_nonclear_loss_weight",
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
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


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
    return {name: value.detach().clone() for name, value in model.state_dict().items() if torch.is_floating_point(value)}


def _update_ema(model: torch.nn.Module, ema: dict[str, torch.Tensor], decay: float) -> None:
    state = model.state_dict()
    for name, value in state.items():
        if name in ema:
            ema[name].mul_(decay).add_(value.detach(), alpha=1.0 - decay)


def _evaluate(model: torch.nn.Module, val_loader: DataLoader, device: torch.device, loss_cfg: dict) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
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


def _evaluate_ema(model: torch.nn.Module, ema: dict[str, torch.Tensor], val_loader: DataLoader, device: torch.device, loss_cfg: dict) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    backup = {name: value.detach().clone() for name, value in model.state_dict().items() if name in ema}
    model.load_state_dict(ema, strict=False)
    try:
        return _evaluate(model, val_loader, device, loss_cfg)
    finally:
        model.load_state_dict(backup, strict=False)


def _filter_development_ids(manifest_ids: list[str], split_csv: Path | None) -> list[str]:
    if split_csv is None or not split_csv.exists():
        return manifest_ids
    with split_csv.open("r", newline="", encoding="utf-8") as f:
        dev = {row["sample_id"] for row in csv.DictReader(f) if row.get("split") == "development"}
    return [sid for sid in manifest_ids if sid in dev]


def _load_model_weights(model: torch.nn.Module, checkpoint_path: str | None, device: torch.device) -> None:
    if not checkpoint_path:
        return
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model") if isinstance(checkpoint, dict) else checkpoint
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(
        json.dumps(
            {
                "loaded_model_weights": str(path),
                "missing_keys": len(missing),
                "unexpected_keys": len(unexpected),
            },
            ensure_ascii=True,
        ),
        flush=True,
    )


def _lr_multiplier(epoch: int, total_epochs: int, warmup_epochs: int) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return max(epoch / float(warmup_epochs), 1e-6)
    if total_epochs <= warmup_epochs:
        return 1.0
    progress = (epoch - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
    return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def _apply_epoch_lrs(optimizer: torch.optim.Optimizer, epoch: int, epochs: int, train_cfg: dict) -> None:
    if not bool(train_cfg.get("use_scheduler", False)):
        return
    mult = _lr_multiplier(epoch, epochs, int(train_cfg.get("warmup_epochs", 0) or 0))
    sem_warmup_epochs = int(train_cfg.get("semantic_head_warmup_epochs", 0) or 0)
    sem_warmup_lr = train_cfg.get("semantic_head_warmup_lr")
    for group in optimizer.param_groups:
        base_lr = float(group.get("base_lr", group["lr"]))
        if group.get("name") == "semantic_head" and sem_warmup_lr is not None and epoch <= sem_warmup_epochs:
            group["lr"] = float(sem_warmup_lr)
        else:
            group["lr"] = base_lr * mult


def _apply_encoder_freeze(model: torch.nn.Module, epoch: int, train_cfg: dict) -> bool:
    freeze_epochs = int(train_cfg.get("freeze_encoder_epochs", 0) or 0)
    frozen = epoch <= freeze_epochs
    for parameter in model.segformer.parameters():
        parameter.requires_grad = not frozen
    return frozen


def _sampling_weights(dataset_root: Path, sample_ids: list[str]) -> tuple[list[float], dict[str, int]]:
    categories = {"fog": 0, "transition": 0, "boundary": 0, "random": 0}
    labels: list[str] = []
    for sample_id in sample_ids:
        vis = cv2.imread(str(dataset_root / "visibility_labels" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
        sem = cv2.imread(str(dataset_root / "semantic_labels" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
        if vis is None or sem is None:
            raise RuntimeError(f"Failed to read sampling labels for {sample_id}")
        valid_vis = vis != 255
        fog_fraction = float(((vis == 2) & valid_vis).sum() / max(valid_vis.sum(), 1))
        transition_fraction = float(((vis == 1) & valid_vis).sum() / max(valid_vis.sum(), 1))
        structure = (sem == 1).astype("uint8")
        boundary = cv2.morphologyEx(structure, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8"))
        boundary_fraction = float((boundary > 0).sum() / max((sem != 255).sum(), 1))
        if fog_fraction >= 0.005:
            category = "fog"
        elif transition_fraction >= 0.02:
            category = "transition"
        elif boundary_fraction >= 0.005:
            category = "boundary"
        else:
            category = "random"
        labels.append(category)
        categories[category] += 1
    target = {"fog": 0.40, "transition": 0.30, "boundary": 0.20, "random": 0.10}
    weights = [target[label] / max(categories[label], 1) for label in labels]
    return weights, categories


def train_one_fold(args: argparse.Namespace, cfg: dict, fold: int) -> dict[str, float]:
    _set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    input_cfg = cfg.get("input", {})
    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    loss_cfg = {key: value for key, value in cfg.get("loss", {}).items() if key in LOSS_KEYS}
    size = (int(args.input_height or input_cfg.get("height", 576)), int(args.input_width or input_cfg.get("width", 960)))

    assignments = read_fold_assignments(args.folds_csv)
    sample_ids = _filter_development_ids(read_manifest(args.manifest), Path(data_cfg.get("split_csv", "")))
    sample_ids = [sid for sid in sample_ids if sid in assignments]
    train_ids = [sid for sid in sample_ids if assignments.get(sid) != fold]
    val_ids = [sid for sid in sample_ids if assignments.get(sid) == fold]
    if args.limit_samples:
        train_ids = train_ids[: args.limit_samples]
        val_ids = val_ids[: max(1, min(args.limit_samples // 4, len(val_ids)))]

    train_ds = MultitaskFogRGBDataset(args.dataset_root, train_ids, size=size, augment=not args.no_aug)
    val_ds = MultitaskFogRGBDataset(args.dataset_root, val_ids, size=size, augment=False)
    batch_size = int(args.batch_size or train_cfg.get("batch_size", 4))
    if bool(cfg.get("sampling", {}).get("fog_rich", False)):
        sample_weights, category_counts = _sampling_weights(Path(args.dataset_root), train_ids)
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_ids),
            replacement=True,
        )
        print(json.dumps({"fog_rich_sampling": True, "category_counts": category_counts}, ensure_ascii=True), flush=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = SegformerB0MultitaskRGB(
        backbone=str(model_cfg.get("backbone", "nvidia/mit-b0")),
        decoder_hidden_size=int(model_cfg.get("decoder_hidden_size", 256)),
        pretrained=bool(args.pretrained),
        tiny=bool(args.tiny),
        head_style=str(model_cfg.get("head_style", "production")),
    ).to(device)
    resume_model = args.resume_model.format(fold=fold, seed=args.seed) if args.resume_model else None
    _load_model_weights(model, resume_model, device)

    encoder_params = list(model.segformer.parameters())
    decoder_params = list(model.decoder.parameters())
    semantic_head_params = list(model.semantic_head.parameters())
    visibility_head_params = list(model.visibility_head.parameters())
    lr_encoder = float(args.lr_encoder or train_cfg.get("lr_encoder", 6e-5))
    lr_decoder = float(args.lr_decoder or train_cfg.get("lr_decoder", 2e-4))
    lr_semantic_head = float(
        args.lr_semantic_head
        or train_cfg.get("lr_semantic_head", train_cfg.get("semantic_head_lr", args.lr_head or train_cfg.get("lr_head", 3e-4)))
    )
    lr_visibility_head = float(
        args.lr_visibility_head
        or train_cfg.get("lr_visibility_head", train_cfg.get("visibility_head_lr", args.lr_head or train_cfg.get("lr_head", 3e-4)))
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr_encoder, "base_lr": lr_encoder, "name": "encoder"},
            {"params": decoder_params, "lr": lr_decoder, "base_lr": lr_decoder, "name": "decoder"},
            {"params": semantic_head_params, "lr": lr_semantic_head, "base_lr": lr_semantic_head, "name": "semantic_head"},
            {"params": visibility_head_params, "lr": lr_visibility_head, "base_lr": lr_visibility_head, "name": "visibility_head"},
        ],
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    epochs = int(args.epochs or train_cfg.get("epochs", 120))
    amp_enabled = device.type == "cuda" and bool(train_cfg.get("amp", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    out_dir = Path(args.output_dir) / f"seed_{args.seed}" / f"fold_{fold}"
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
    stale_epochs = 0
    min_delta = float(train_cfg.get("min_delta", 0.0))

    for epoch in range(1, epochs + 1):
        _apply_epoch_lrs(optimizer, epoch, epochs, train_cfg)
        encoder_frozen = _apply_encoder_freeze(model, epoch, train_cfg)
        model.train()
        train_parts = []
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, 1):
            batch = _to_device(batch, device)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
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
            "seed": int(args.seed or 0),
            "fold": fold,
            "lr_encoder": float(optimizer.param_groups[0]["lr"]),
            "lr_decoder": float(optimizer.param_groups[1]["lr"]),
            "lr_semantic_head": float(optimizer.param_groups[2]["lr"]),
            "lr_visibility_head": float(optimizer.param_groups[3]["lr"]),
            "encoder_frozen": float(encoder_frozen),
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
        print(json.dumps(row, ensure_ascii=True), flush=True)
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
                print(json.dumps({"early_stop": True, "epoch": epoch, "best_monitor_loss": best_monitor_loss}, ensure_ascii=True), flush=True)
                break

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({key for row in history for key in row.keys()}))
        writer.writeheader()
        writer.writerows(history)

    checkpoint_path = out_dir / "best_ema.pth" if (out_dir / "best_ema.pth").is_file() else out_dir / "best.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model") if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=False)
    model.eval()
    oof_dir = Path(args.output_dir) / "oof" / f"seed_{args.seed}" / f"fold_{fold}"
    oof_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for batch in val_loader:
            sample_id = batch["id"][0]
            batch = _to_device(batch, device)
            outputs = model(batch["image"])
            np.save(str(oof_dir / f"{sample_id}_p_known_bg.npy"), known_bg_probability(outputs.semantic_logits, outputs.visibility_logits)[0].detach().cpu().numpy().astype(np.float32))
            np.save(str(oof_dir / f"{sample_id}_semantic_logits.npy"), outputs.semantic_logits[0].detach().cpu().numpy().astype(np.float16))
            np.save(str(oof_dir / f"{sample_id}_visibility_logits.npy"), outputs.visibility_logits[0].detach().cpu().numpy().astype(np.float16))

    summary = {"seed": float(args.seed or 0), "fold": float(fold), "best_loss": float(best_loss), **best_metrics}
    if ema_state is not None:
        summary.update({"best_ema_loss": float(best_ema_loss), **{f"best_ema_{k}": v for k, v in best_ema_metrics.items()}})
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RGB-only multitask SegFormer-B0 fog/background model.")
    parser.add_argument("--config", default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_rgb_multitask_production_v3_152.yaml"))
    parser.add_argument("--dataset-root", default="D:/IVH/multitask_dataset_v3_rgb152")
    parser.add_argument("--manifest", default=str(ROOT / "reports" / "production_v3_rgb152" / "dataset_manifest.csv"))
    parser.add_argument("--folds-csv", default=str(ROOT / "reports" / "production_v3_rgb152" / "fold_assignments.csv"))
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "production_v3_rgb152"))
    parser.add_argument("--fold", default="0", help="Fold index or all")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--input-width", type=int)
    parser.add_argument("--input-height", type=int)
    parser.add_argument("--lr-encoder", type=float)
    parser.add_argument("--lr-decoder", type=float)
    parser.add_argument("--lr-head", type=float)
    parser.add_argument("--lr-semantic-head", type=float)
    parser.add_argument("--lr-visibility-head", type=float)
    parser.add_argument("--resume-model")
    parser.add_argument("--device")
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = _load_yaml(Path(args.config))
    folds = range(int(cfg.get("data", {}).get("num_folds", 5))) if args.fold == "all" else [int(args.fold)]
    summaries = [train_one_fold(args, cfg, fold) for fold in folds]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"summary_seed_{args.seed}_fold_{args.fold}.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"Wrote summary to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
