from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mlp_classifier import (
    DEFAULT_IMAGE_SIZE,
    MLPModelInfo,
    augment_image,
    extract_mlp_features,
    read_labelled_samples,
    save_model_info,
    standardize_features,
)
from src.utils import imread_unicode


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
        for path in paths[:val_n]:
            val.append((label, path))
        for path in paths[val_n:]:
            train.append((label, path))
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def build_dataset(
    samples: list[tuple[str, Path]],
    labels: list[str],
    image_size: tuple[int, int],
    augment_count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    features: list[np.ndarray] = []
    targets: list[int] = []
    for label, path in samples:
        image = imread_unicode(path)
        if image is None:
            continue
        variants = [image]
        for _ in range(augment_count):
            variants.append(augment_image(image, rng))
        for variant in variants:
            features.append(extract_mlp_features(variant, image_size))
            targets.append(label_to_idx[label])
    if not features:
        raise RuntimeError("no training features were built")
    return np.vstack(features).astype(np.float32), np.asarray(targets, dtype=np.int32)


def one_hot(y: np.ndarray, class_count: int) -> np.ndarray:
    out = np.zeros((len(y), class_count), dtype=np.float32)
    out[np.arange(len(y)), y] = 1.0
    return out


def evaluate(model: cv2.ml_ANN_MLP, x: np.ndarray, y: np.ndarray, labels: list[str]) -> dict:
    _ret, response = model.predict(x)
    pred = np.argmax(response, axis=1).astype(np.int32)
    acc = float((pred == y).mean()) if len(y) else 0.0
    top3 = np.argsort(response, axis=1)[:, -3:]
    top3_acc = float(np.mean([int(y[i] in top3[i]) for i in range(len(y))])) if len(y) else 0.0
    per_label = {}
    for idx, label in enumerate(labels):
        mask = y == idx
        per_label[label] = float((pred[mask] == idx).mean()) if np.any(mask) else 0.0
    return {"accuracy": acc, "top3_accuracy": top3_acc, "per_label": per_label, "pred": pred.tolist()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train first-version OpenCV MLP map classifier.")
    parser.add_argument("--manifest", default=str(ROOT / "config" / "screenshot_samples.json"))
    parser.add_argument("--model", default=str(ROOT / "models" / "map_mlp.xml"))
    parser.add_argument("--info", default=str(ROOT / "models" / "map_mlp_info.json"))
    parser.add_argument("--width", type=int, default=DEFAULT_IMAGE_SIZE[0])
    parser.add_argument("--height", type=int, default=DEFAULT_IMAGE_SIZE[1])
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--augment", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260627)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    samples = read_labelled_samples(ROOT, manifest_path)
    labels = sorted({label for label, _path in samples})
    if len(labels) < 2:
        raise RuntimeError("need at least two labels to train")

    counts = Counter(label for label, _path in samples)
    print(f"Samples: {len(samples)}")
    for label in labels:
        print(f"  {label}: {counts[label]}")

    train_samples, val_samples = stratified_split(samples, args.val_ratio, args.seed)
    image_size = (args.width, args.height)
    x_train_raw, y_train = build_dataset(train_samples, labels, image_size, args.augment, args.seed)
    x_val_raw, y_val = build_dataset(val_samples, labels, image_size, 0, args.seed + 1)

    mean = x_train_raw.mean(axis=0, keepdims=True).astype(np.float32)
    std = x_train_raw.std(axis=0, keepdims=True).astype(np.float32)
    x_train = standardize_features(x_train_raw, mean, std)
    x_val = standardize_features(x_val_raw, mean, std)
    y_train_oh = one_hot(y_train, len(labels))

    feature_count = x_train.shape[1]
    hidden1 = 96
    hidden2 = 32
    model = cv2.ml.ANN_MLP_create()
    model.setLayerSizes(np.asarray([feature_count, hidden1, hidden2, len(labels)], dtype=np.int32))
    model.setActivationFunction(cv2.ml.ANN_MLP_SIGMOID_SYM, 1.0, 1.0)
    model.setTrainMethod(cv2.ml.ANN_MLP_BACKPROP, 0.001, 0.1)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 320, 1e-5))

    print(f"Training features: {x_train.shape}, validation: {x_val.shape}")
    ok = model.train(x_train, cv2.ml.ROW_SAMPLE, y_train_oh)
    if not ok:
        raise RuntimeError("OpenCV MLP training failed")

    train_eval = evaluate(model, x_train, y_train, labels)
    val_eval = evaluate(model, x_val, y_val, labels)
    print(f"Train accuracy: {train_eval['accuracy']:.3f}, top3: {train_eval['top3_accuracy']:.3f}")
    print(f"Val accuracy:   {val_eval['accuracy']:.3f}, top3: {val_eval['top3_accuracy']:.3f}")
    print("Val per label:")
    for label in labels:
        print(f"  {label}: {val_eval['per_label'][label]:.3f}")

    model_path = Path(args.model)
    info_path = Path(args.info)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    save_model_info(
        info_path,
        MLPModelInfo(labels=labels, image_size=image_size, mean=mean.reshape(-1).tolist(), std=std.reshape(-1).tolist()),
        extra={
            "train_accuracy": train_eval["accuracy"],
            "train_top3_accuracy": train_eval["top3_accuracy"],
            "val_accuracy": val_eval["accuracy"],
            "val_top3_accuracy": val_eval["top3_accuracy"],
            "val_per_label": val_eval["per_label"],
            "sample_count": len(samples),
            "augment_count": args.augment,
        },
    )
    print(f"Saved model: {model_path}")
    print(f"Saved info:  {info_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
