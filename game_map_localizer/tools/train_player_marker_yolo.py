from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer

ROOT = Path(__file__).resolve().parents[1]


def _read_results_csv_without_polars(self: BaseTrainer) -> dict[str, list[float]]:
    """Keep checkpoint metadata available when the optional polars package is absent."""
    if not self.csv.exists():
        return {}
    with self.csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    values: dict[str, list[float]] = {}
    for row in rows:
        for key, value in row.items():
            if value is None:
                continue
            try:
                values.setdefault(key.strip(), []).append(float(value))
            except ValueError:
                continue
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a YOLO model for player-marker detection.")
    parser.add_argument("--data", type=Path, default=ROOT / "player_marker_yolo_dataset_prepared" / "data.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", type=Path, default=ROOT / "player_marker_yolo_runs")
    parser.add_argument("--name", default="yolo11n_15x18_v2")
    args = parser.parse_args()

    BaseTrainer.read_results_csv = _read_results_csv_without_polars
    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        patience=35,
        optimizer="auto",
        cos_lr=True,
        close_mosaic=15,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        fliplr=0.5,
        plots=False,
        seed=42,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
