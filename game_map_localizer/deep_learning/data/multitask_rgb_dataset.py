from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from deep_learning.data.multitask_dataset import RGB_MEAN, RGB_STD, letterbox_image


def read_manifest(manifest_path: str | Path) -> list[str]:
    with Path(manifest_path).open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [row["sample_id"] for row in rows if row.get("status") == "ok"]


def read_fold_assignments(path: str | Path) -> dict[str, int]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return {row["sample_id"]: int(row["fold"]) for row in csv.DictReader(f)}


class MultitaskFogRGBDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        sample_ids: list[str],
        size: tuple[int, int] = (576, 960),
        augment: bool = False,
    ) -> None:
        self.root = Path(root)
        self.sample_ids = list(sample_ids)
        self.size = size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _read_gray(self, folder: str, sample_id: str) -> np.ndarray:
        path = self.root / folder / f"{sample_id}.png"
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Failed to read {path}")
        return img

    def _read_color(self, folder: str, sample_id: str) -> np.ndarray:
        path = self.root / folder / f"{sample_id}.png"
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read {path}")
        return img

    def _augment(self, arrays: list[np.ndarray]) -> list[np.ndarray]:
        if not self.augment:
            return arrays
        out = arrays
        if random.random() < 0.5:
            out = [np.ascontiguousarray(np.flip(a, axis=1)) for a in out]
        if random.random() < 0.2:
            out = [np.ascontiguousarray(np.flip(a, axis=0)) for a in out]
        if random.random() < 0.30:
            k = random.randint(1, 3)
            out = [np.ascontiguousarray(np.rot90(a, k=k)) for a in out]
        if random.random() < 0.35:
            image = out[0].astype(np.float32)
            alpha = random.uniform(0.90, 1.10)
            beta = random.uniform(-12.0, 12.0)
            out[0] = np.clip(image * alpha + beta, 0, 255).astype(np.uint8)
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample_id = self.sample_ids[idx]
        image_bgr = self._read_color("images", sample_id)
        sem = self._read_gray("semantic_labels", sample_id)
        sem_w = self._read_gray("semantic_weights", sample_id)
        vis = self._read_gray("visibility_labels", sample_id)
        vis_w = self._read_gray("visibility_weights", sample_id)

        image_bgr, sem, sem_w, vis, vis_w = self._augment([image_bgr, sem, sem_w, vis, vis_w])

        image_bgr = letterbox_image(image_bgr, self.size, cv2.INTER_LINEAR, (0, 0, 0))
        sem = letterbox_image(sem, self.size, cv2.INTER_NEAREST, 255)
        sem_w = letterbox_image(sem_w, self.size, cv2.INTER_NEAREST, 0)
        vis = letterbox_image(vis, self.size, cv2.INTER_NEAREST, 255)
        vis_w = letterbox_image(vis_w, self.size, cv2.INTER_NEAREST, 0)

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - RGB_MEAN) / RGB_STD
        x = rgb.transpose(2, 0, 1).astype(np.float32)

        return {
            "id": sample_id,
            "image": torch.from_numpy(x),
            "semantic_label": torch.from_numpy(sem.astype(np.int64)),
            "semantic_weight": torch.from_numpy(sem_w.astype(np.float32)),
            "visibility_label": torch.from_numpy(vis.astype(np.int64)),
            "visibility_weight": torch.from_numpy(vis_w.astype(np.float32)),
        }
