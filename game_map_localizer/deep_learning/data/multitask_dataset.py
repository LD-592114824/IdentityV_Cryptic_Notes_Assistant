from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_manifest(manifest_path: str | Path) -> list[str]:
    with Path(manifest_path).open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [row["sample_id"] for row in rows if row.get("status") == "ok"]


def read_fold_assignments(path: str | Path) -> dict[str, int]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return {row["sample_id"]: int(row["fold"]) for row in csv.DictReader(f)}


def letterbox_image(image: np.ndarray, size: tuple[int, int], interpolation: int, fill: int | tuple[int, int, int]) -> np.ndarray:
    out_h, out_w = size
    h, w = image.shape[:2]
    scale = min(out_w / max(w, 1), out_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    if image.ndim == 2:
        canvas = np.full((out_h, out_w), fill, dtype=image.dtype)
    else:
        canvas = np.full((out_h, out_w, image.shape[2]), fill, dtype=image.dtype)
    y0 = (out_h - new_h) // 2
    x0 = (out_w - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def build_distance_channel(structure_mask: np.ndarray, clip: float = 32.0, safe_dilate_iterations: int = 1) -> np.ndarray:
    structure = (structure_mask > 0).astype(np.uint8)
    if safe_dilate_iterations > 0:
        structure = cv2.dilate(structure, np.ones((3, 3), np.uint8), iterations=int(safe_dilate_iterations))
    if structure.max() == 0:
        return np.ones(structure.shape, dtype=np.float32)
    distance = cv2.distanceTransform((1 - structure).astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(distance / float(clip), 0.0, 1.0).astype(np.float32)


def corrupt_structure_prior(structure_mask: np.ndarray, rng: random.Random | None = None) -> np.ndarray:
    rng = rng or random
    structure = (structure_mask > 0).astype(np.uint8) * 255
    choice = rng.choice(("erode", "dilate", "shift", "local_dropout"))
    if choice == "erode":
        return cv2.erode(structure, np.ones((3, 3), np.uint8), iterations=1)
    if choice == "dilate":
        return cv2.dilate(structure, np.ones((3, 3), np.uint8), iterations=1)
    if choice == "shift":
        dx = rng.randint(-2, 2)
        dy = rng.randint(-2, 2)
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(structure, matrix, (structure.shape[1], structure.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)

    dropout = structure.copy()
    h, w = dropout.shape[:2]
    for _ in range(max(1, (h * w) // 25000)):
        box_w = rng.randint(max(3, w // 80), max(4, w // 28))
        box_h = rng.randint(max(3, h // 80), max(4, h // 28))
        x0 = rng.randint(0, max(0, w - box_w))
        y0 = rng.randint(0, max(0, h - box_h))
        dropout[y0:y0 + box_h, x0:x0 + box_w] = 0
    return dropout


class MultitaskFogDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        sample_ids: list[str],
        size: tuple[int, int] = (576, 960),
        augment: bool = False,
        distance_clip: float = 32.0,
        safe_dilate_iterations: int = 1,
        structure_corruption_prob: float = 0.0,
    ) -> None:
        self.root = Path(root)
        self.sample_ids = list(sample_ids)
        self.size = size
        self.augment = augment
        self.distance_clip = distance_clip
        self.safe_dilate_iterations = safe_dilate_iterations
        self.structure_corruption_prob = structure_corruption_prob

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
        if random.random() < 0.25:
            out = [np.ascontiguousarray(np.flip(a, axis=0)) for a in out]
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample_id = self.sample_ids[idx]
        image_bgr = self._read_color("images", sample_id)
        sem = self._read_gray("semantic_labels", sample_id)
        sem_w = self._read_gray("semantic_weights", sample_id)
        vis = self._read_gray("visibility_labels", sample_id)
        vis_w = self._read_gray("visibility_weights", sample_id)
        structure = self._read_gray("masks/structure", sample_id)

        image_bgr, sem, sem_w, vis, vis_w, structure = self._augment([image_bgr, sem, sem_w, vis, vis_w, structure])

        image_bgr = letterbox_image(image_bgr, self.size, cv2.INTER_LINEAR, (0, 0, 0))
        sem = letterbox_image(sem, self.size, cv2.INTER_NEAREST, 255)
        sem_w = letterbox_image(sem_w, self.size, cv2.INTER_NEAREST, 0)
        vis = letterbox_image(vis, self.size, cv2.INTER_NEAREST, 255)
        vis_w = letterbox_image(vis_w, self.size, cv2.INTER_NEAREST, 0)
        structure = letterbox_image(structure, self.size, cv2.INTER_NEAREST, 0)

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - RGB_MEAN) / RGB_STD
        structure_input = structure
        if self.augment and random.random() < float(self.structure_corruption_prob):
            structure_input = corrupt_structure_prior(structure)
        structure_channel = (structure_input > 0).astype(np.float32)
        distance_channel = build_distance_channel(structure_input, self.distance_clip, self.safe_dilate_iterations)
        x = np.concatenate(
            [
                rgb.transpose(2, 0, 1),
                structure_channel[None, :, :],
                distance_channel[None, :, :],
            ],
            axis=0,
        ).astype(np.float32)

        return {
            "id": sample_id,
            "image": torch.from_numpy(x),
            "semantic_label": torch.from_numpy(sem.astype(np.int64)),
            "semantic_weight": torch.from_numpy(sem_w.astype(np.float32)),
            "visibility_label": torch.from_numpy(vis.astype(np.int64)),
            "visibility_weight": torch.from_numpy(vis_w.astype(np.float32)),
            "structure": torch.from_numpy(structure_channel.astype(np.float32)),
        }
