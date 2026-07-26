from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cnn_classifier import (
    DEFAULT_CNN_IMAGE_SIZE,
    DEFAULT_CNN_ARCHITECTURE,
    CNNModelInfo,
    create_cnn_model,
    read_labelled_samples,
    save_cnn_info,
)
from src.utils import imread_unicode


CNN_TRAINING_MAP_IDS = frozenset(f"map_{index:02d}" for index in range(1, 23))


def stratified_split(samples: list[tuple[str, Path]], val_ratio: float, seed: int) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    rng = random.Random(seed)
    by_label: dict[str, list[Path]] = defaultdict(list)
    for label, path in samples:
        by_label[label].append(path)
    train: list[tuple[str, Path]] = []
    val: list[tuple[str, Path]] = []
    for label, paths in sorted(by_label.items()):
        paths = list(paths)
        rng.shuffle(paths)
        val_n = max(1, int(round(len(paths) * val_ratio)))
        if len(paths) - val_n < 2 and len(paths) > 2:
            val_n = len(paths) - 2
        val.extend((label, path) for path in paths[:val_n])
        train.extend((label, path) for path in paths[val_n:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def augment_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    scale = float(rng.uniform(0.94, 1.06))
    tx = float(rng.uniform(-w * 0.018, w * 0.018))
    ty = float(rng.uniform(-h * 0.018, h * 0.018))
    mat = np.array([[scale, 0.0, tx + (1.0 - scale) * w / 2.0], [0.0, scale, ty + (1.0 - scale) * h / 2.0]], dtype=np.float32)
    out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    alpha = float(rng.uniform(0.90, 1.10))
    beta = float(rng.uniform(-10.0, 10.0))
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.20:
        noise = rng.normal(0, 3.0, out.shape).astype(np.int16)
        out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return out


def image_to_tensor(image: np.ndarray, image_size: tuple[int, int], mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    resized = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    arr = np.transpose(rgb, (2, 0, 1))
    arr = (arr - mean.reshape(3, 1, 1)) / np.maximum(std.reshape(3, 1, 1), 1e-6)
    return torch.from_numpy(arr.astype(np.float32))


class MapROIDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[str, Path]],
        label_to_idx: dict[str, int],
        image_size: tuple[int, int],
        mean: np.ndarray,
        std: np.ndarray,
        augment: bool,
        seed: int,
    ) -> None:
        self.samples = samples
        self.label_to_idx = label_to_idx
        self.image_size = image_size
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        label, path = self.samples[index]
        image = imread_unicode(path)
        if image is None:
            raise RuntimeError(f"failed to read image: {path}")
        if self.augment:
            image = augment_image(image, self.rng)
        return image_to_tensor(image, self.image_size, self.mean, self.std), self.label_to_idx[label]


def compute_channel_stats(samples: list[tuple[str, Path]], image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    sums = np.zeros(3, dtype=np.float64)
    sq_sums = np.zeros(3, dtype=np.float64)
    count = 0
    for _label, path in samples:
        image = imread_unicode(path)
        if image is None:
            continue
        resized = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        pixels = rgb.reshape(-1, 3)
        sums += pixels.sum(axis=0)
        sq_sums += (pixels * pixels).sum(axis=0)
        count += pixels.shape[0]
    mean = sums / max(count, 1)
    var = sq_sums / max(count, 1) - mean * mean
    std = np.sqrt(np.maximum(var, 1e-6))
    return mean.astype(np.float32), std.astype(np.float32)


def evaluate(model: nn.Module, loader: DataLoader, labels: list[str], device: torch.device) -> dict:
    model.eval()
    correct = 0
    top3_correct = 0
    total = 0
    per_total = np.zeros(len(labels), dtype=np.int32)
    per_correct = np.zeros(len(labels), dtype=np.int32)
    losses: list[float] = []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(float(loss.detach().cpu()))
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            top3 = logits.topk(k=min(3, len(labels)), dim=1).indices
            top3_correct += int((top3 == y.unsqueeze(1)).any(dim=1).sum().item())
            for label_idx in y.detach().cpu().numpy():
                per_total[label_idx] += 1
            for label_idx in y[pred == y].detach().cpu().numpy():
                per_correct[label_idx] += 1
            total += int(y.numel())
    per_label = {
        label: float(per_correct[idx] / per_total[idx]) if per_total[idx] else 0.0
        for idx, label in enumerate(labels)
    }
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": correct / max(total, 1),
        "top3_accuracy": top3_correct / max(total, 1),
        "per_label": per_label,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a lightweight CNN map classifier.")
    parser.add_argument("--manifest", default=str(ROOT / "config" / "screenshot_samples.json"))
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "map_cnn.pt"))
    parser.add_argument("--info", default=str(ROOT / "models" / "map_cnn_info.json"))
    parser.add_argument("--width", type=int, default=DEFAULT_CNN_IMAGE_SIZE[0])
    parser.add_argument("--height", type=int, default=DEFAULT_CNN_IMAGE_SIZE[1])
    parser.add_argument("--arch", default=DEFAULT_CNN_ARCHITECTURE, choices=["small_cnn", "resnet18"])
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights when the selected architecture supports it.")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4 if torch.cuda.is_available() else 0,
        help="DataLoader worker count; use 0 for single-process loading.",
    )
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    all_samples = read_labelled_samples(ROOT, Path(args.manifest))
    samples = [(label, path) for label, path in all_samples if label in CNN_TRAINING_MAP_IDS]
    excluded_count = len(all_samples) - len(samples)
    if not samples:
        raise RuntimeError("no CNN training samples found for map_01 through map_22")
    labels = sorted({label for label, _path in samples})
    if labels != sorted(CNN_TRAINING_MAP_IDS):
        missing = sorted(CNN_TRAINING_MAP_IDS - set(labels))
        raise RuntimeError(f"missing CNN training labels: {missing}")
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    counts = Counter(label for label, _path in samples)
    print(f"Samples: {len(samples)} (excluded extended-layout samples: {excluded_count})")
    for label in labels:
        print(f"  {label}: {counts[label]}")

    train_samples, val_samples = stratified_split(samples, args.val_ratio, args.seed)
    image_size = (args.width, args.height)
    mean, std = compute_channel_stats(train_samples, image_size)
    print("mean:", mean.round(4).tolist(), "std:", std.round(4).tolist())

    train_ds = MapROIDataset(train_samples, label_to_idx, image_size, mean, std, augment=True, seed=args.seed)
    val_ds = MapROIDataset(val_samples, label_to_idx, image_size, mean, std, augment=False, seed=args.seed + 1)
    loader_kwargs = {
        "num_workers": max(0, int(args.num_workers)),
        "pin_memory": torch.cuda.is_available(),
    }
    if loader_kwargs["num_workers"]:
        loader_kwargs["persistent_workers"] = True
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    device = torch.device(args.device)
    model = create_cnn_model(len(labels), args.arch, pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)

    best = {"accuracy": -1.0, "top3_accuracy": 0.0, "loss": 0.0, "per_label": {}}
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: list[float] = []
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for x, y in progress:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
            progress.set_postfix(loss=f"{np.mean(train_losses):.4f}")
        scheduler.step()

        val_eval = evaluate(model, val_loader, labels, device)
        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        print(
            f"epoch {epoch:02d}: train_loss={train_loss:.4f} "
            f"val_loss={val_eval['loss']:.4f} val_acc={val_eval['accuracy']:.3f} "
            f"val_top3={val_eval['top3_accuracy']:.3f}"
        )
        is_better = (val_eval["accuracy"], val_eval["top3_accuracy"]) > (best["accuracy"], best["top3_accuracy"])
        if is_better:
            best = val_eval
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "labels": labels,
                    "image_size": image_size,
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                    "architecture": args.arch,
                    "pretrained": bool(args.pretrained),
                    "epoch": epoch,
                    "val_accuracy": val_eval["accuracy"],
                    "val_top3_accuracy": val_eval["top3_accuracy"],
                },
                checkpoint_path,
            )

    print(f"Best val accuracy: {best['accuracy']:.3f}, top3: {best['top3_accuracy']:.3f}")
    print("Best val per label:")
    for label in labels:
        print(f"  {label}: {best['per_label'].get(label, 0.0):.3f}")

    save_cnn_info(
        Path(args.info),
        CNNModelInfo(labels=labels, image_size=image_size, mean=mean.tolist(), std=std.tolist(), architecture=args.arch),
        extra={
            "best_val_accuracy": best["accuracy"],
            "best_val_top3_accuracy": best["top3_accuracy"],
            "best_val_per_label": best["per_label"],
            "sample_count": len(samples),
            "epochs": args.epochs,
            "pretrained": bool(args.pretrained),
        },
    )
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved info:       {Path(args.info)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
