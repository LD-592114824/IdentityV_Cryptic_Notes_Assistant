from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_learning.data.multitask_rgb_dataset import MultitaskFogRGBDataset, read_manifest
from deep_learning.models.segformer_multitask_rgb import SegformerB0MultitaskRGB
from deep_learning.multitask_losses import multitask_loss
from deep_learning.train_multitask_rgb_cv import (
    LOSS_KEYS,
    _apply_encoder_freeze,
    _apply_epoch_lrs,
    _filter_development_ids,
    _init_ema,
    _load_model_weights,
    _load_yaml,
    _mean_dict,
    _set_seed,
    _to_device,
    _update_ema,
)


def train_final(args: argparse.Namespace) -> dict:
    cfg = _load_yaml(Path(args.config))
    input_cfg = cfg.get("input", {})
    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    loss_cfg = {key: value for key, value in cfg.get("loss", {}).items() if key in LOSS_KEYS}
    size = (int(input_cfg.get("height", 576)), int(input_cfg.get("width", 960)))
    epochs = int(args.epochs)

    _set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    manifest_ids = read_manifest(args.manifest)
    sample_ids = _filter_development_ids(manifest_ids, Path(args.split_csv))
    if not sample_ids:
        raise RuntimeError("No Development samples were selected for final training")

    dataset = MultitaskFogRGBDataset(args.dataset_root, sample_ids, size=size, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size or train_cfg.get("batch_size", 4)),
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = SegformerB0MultitaskRGB(
        backbone=str(model_cfg.get("backbone", "nvidia/mit-b0")),
        decoder_hidden_size=int(model_cfg.get("decoder_hidden_size", 256)),
        pretrained=bool(args.pretrained),
        head_style=str(model_cfg.get("head_style", "production")),
    ).to(device)
    _load_model_weights(model, args.resume_model, device)

    lr_encoder = float(train_cfg.get("lr_encoder", 6e-5))
    lr_decoder = float(train_cfg.get("lr_decoder", 2e-4))
    lr_semantic_head = float(
        train_cfg.get("lr_semantic_head", train_cfg.get("semantic_head_lr", train_cfg.get("lr_head", 3e-4)))
    )
    lr_visibility_head = float(
        train_cfg.get("lr_visibility_head", train_cfg.get("visibility_head_lr", train_cfg.get("lr_head", 3e-4)))
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.segformer.parameters(), "lr": lr_encoder, "base_lr": lr_encoder, "name": "encoder"},
            {"params": model.decoder.parameters(), "lr": lr_decoder, "base_lr": lr_decoder, "name": "decoder"},
            {
                "params": model.semantic_head.parameters(),
                "lr": lr_semantic_head,
                "base_lr": lr_semantic_head,
                "name": "semantic_head",
            },
            {
                "params": model.visibility_head.parameters(),
                "lr": lr_visibility_head,
                "base_lr": lr_visibility_head,
                "name": "visibility_head",
            },
        ],
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    amp_enabled = device.type == "cuda" and bool(train_cfg.get("amp", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    ema_decay = float(train_cfg.get("ema_decay", 0.0))
    ema_state = _init_ema(model) if ema_decay > 0.0 else None
    ema_updates = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        _apply_epoch_lrs(optimizer, epoch, epochs, train_cfg)
        encoder_frozen = _apply_encoder_freeze(model, epoch, train_cfg)
        model.train()
        train_parts: list[dict[str, float]] = []
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, 1):
            batch = _to_device(batch, device)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                outputs = model(batch["image"])
                loss, parts = multitask_loss(outputs, batch, **loss_cfg)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == len(loader):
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

        row = {
            "epoch": epoch,
            "seed": args.seed,
            "samples": len(sample_ids),
            "lr_encoder": float(optimizer.param_groups[0]["lr"]),
            "lr_decoder": float(optimizer.param_groups[1]["lr"]),
            "lr_semantic_head": float(optimizer.param_groups[2]["lr"]),
            "lr_visibility_head": float(optimizer.param_groups[3]["lr"]),
            "encoder_frozen": float(encoder_frozen),
            **{f"train_{key}": value for key, value in _mean_dict(train_parts).items()},
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=True), flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / args.output_name
    final_state = ema_state if ema_state is not None else model.state_dict()
    torch.save(
        {
            "model": final_state,
            "epoch": epochs,
            "seed": args.seed,
            "samples": len(sample_ids),
            "sample_ids": sample_ids,
            "config": str(Path(args.config).resolve()),
            "resume_model": str(Path(args.resume_model).resolve()) if args.resume_model else None,
            "ema_decay": ema_decay,
            "rgb_only": True,
        },
        checkpoint_path,
    )
    history_path = output_dir / f"{checkpoint_path.stem}_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({key for row in history for key in row}))
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "epochs": epochs,
        "seed": args.seed,
        "development_samples": len(sample_ids),
        "device": str(device),
        "final_train_loss": float(history[-1]["train_loss"]),
        "loss_mean": float(np.mean([float(row["train_loss"]) for row in history])),
    }
    (output_dir / f"{checkpoint_path.stem}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the RGB-only final model on all Development samples.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-root", default="D:/IVH/multitask_dataset_v3_rgb152")
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "reports" / "production_v3_rgb152" / "dataset_manifest.csv"),
    )
    parser.add_argument(
        "--split-csv",
        default=str(ROOT / "reports" / "production_v3_rgb152" / "development_test_split.csv"),
    )
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "production_v3_r1_final"))
    parser.add_argument("--output-name", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--resume-model")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    train_final(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
