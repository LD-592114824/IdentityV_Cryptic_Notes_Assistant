from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["player_1", "player_2", "player_3", "player_4"]


def read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    labels: list[tuple[int, float, float, float, float]] = []
    seen: set[tuple[int, float, float, float, float]] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid label at {path}:{line_number}")
        label = (int(parts[0]), *(float(value) for value in parts[1:]))
        class_id, x, y, w, h = label
        if class_id not in range(len(CLASS_NAMES)) or not (0 < x < 1 and 0 < y < 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Out-of-range label at {path}:{line_number}")
        if label not in seen:
            seen.add(label)
            labels.append(label)
    return labels


def choose_validation(images: list[tuple[str, list[tuple[int, float, float, float, float]]]], count: int, seed: int) -> set[str]:
    rng = random.Random(seed)
    shuffled = list(images)
    rng.shuffle(shuffled)
    selected: set[str] = set()
    total_counts = Counter(label[0] for _, labels in images for label in labels)
    targets = {class_id: max(1, round(total_counts[class_id] * count / len(images))) for class_id in range(len(CLASS_NAMES))}
    class_counts = Counter()
    while len(selected) < count:
        candidates = [item for item in shuffled if item[0] not in selected]
        if not candidates:
            break
        def score(item: tuple[str, list[tuple[int, float, float, float, float]]]) -> float:
            candidate_counts = Counter(label[0] for label in item[1])
            return sum((class_counts[class_id] + candidate_counts[class_id] - targets[class_id]) ** 2 for class_id in range(len(CLASS_NAMES)))

        name, labels = min(candidates, key=score)
        selected.add(name)
        class_counts.update(label[0] for label in labels)
    return selected


def write_labels(path: Path, labels: list[tuple[int, float, float, float, float]]) -> None:
    path.write_text("".join(f"{class_id} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for class_id, x, y, w, h in labels), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a deduplicated train/validation YOLO dataset from player-marker annotations.")
    parser.add_argument("--source", type=Path, default=ROOT / "player_marker_yolo_dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "player_marker_yolo_dataset_prepared")
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_images = args.source / "images"
    source_labels = args.source / "labels"
    items: list[tuple[str, list[tuple[int, float, float, float, float]]]] = []
    raw_box_count = 0
    for image_path in sorted(source_images.glob("*.png")):
        label_path = source_labels / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        raw_box_count += sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())
        labels = read_labels(label_path)
        if labels:
            items.append((image_path.stem, labels))
    if len(items) < 8:
        raise RuntimeError(f"Need at least 8 labelled images, found {len(items)}")

    val_count = max(4, min(len(items) - 4, round(len(items) * args.val_fraction)))
    validation = choose_validation(items, val_count, args.seed)
    if args.output.exists():
        shutil.rmtree(args.output)
    for split in ("train", "val"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_counts: dict[str, Counter[int]] = {"train": Counter(), "val": Counter()}
    for stem, labels in items:
        split = "val" if stem in validation else "train"
        shutil.copy2(source_images / f"{stem}.png", args.output / "images" / split / f"{stem}.png")
        write_labels(args.output / "labels" / split / f"{stem}.txt", labels)
        split_counts[split].update(label[0] for label in labels)

    data_yaml = {
        "path": str(args.output),
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    with (args.output / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, allow_unicode=False, sort_keys=False)
    report = [
        f"raw_boxes={raw_box_count}",
        f"deduplicated_boxes={sum(sum(counter.values()) for counter in split_counts.values())}",
        f"train_images={len(items) - len(validation)}",
        f"val_images={len(validation)}",
    ]
    for split in ("train", "val"):
        for class_id, name in enumerate(CLASS_NAMES):
            report.append(f"{split}_{name}={split_counts[split][class_id]}")
    (args.output / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"data_yaml={args.output / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
