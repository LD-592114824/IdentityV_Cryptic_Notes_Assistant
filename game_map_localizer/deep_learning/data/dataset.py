from __future__ import annotations

from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.color_segmenter import fast_exit_icon_ignore_mask, fast_monster_chest_ignore_mask, fast_player_marker_ignore_mask, fast_yellow_door_ignore_mask, segment_map


class FogBackgroundDataset:
    """Lazy loader for completed hard labels and 5-channel model inputs."""
    def __init__(self, dataset_root: Path, sample_ids: list[str], distance_px: float = 32.0, samples_root: Path | None = None, config: dict | None = None):
        self.root, self.sample_ids, self.distance_px = Path(dataset_root), sample_ids, float(distance_px)
        self.samples_root, self.config = Path(samples_root) if samples_root else None, config or {}

    def __len__(self): return len(self.sample_ids)

    def load(self, sample_id: str) -> dict[str, np.ndarray]:
        image_path = self.root / "images" / f"{sample_id}.png"
        if not image_path.exists() and self.samples_root is not None:
            image_path = self.samples_root / sample_id / "roi.png"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        label = cv2.imread(str(self.root / "labels" / f"{sample_id}_label.png"), cv2.IMREAD_GRAYSCALE)
        weight = cv2.imread(str(self.root / "weights" / f"{sample_id}_weight.png"), cv2.IMREAD_GRAYSCALE)
        structure = cv2.imread(str(self.root / "masks" / "structure" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
        ignore = cv2.imread(str(self.root / "masks" / "ignore" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or label is None or weight is None:
            raise FileNotFoundError(sample_id)
        if structure is None:
            if self.samples_root is None:
                raise FileNotFoundError(f"missing structure mask: {sample_id}")
            structure = cv2.imread(str(self.samples_root / sample_id / "roi.png"), cv2.IMREAD_COLOR)
            if structure is None:
                structure = image
            player = fast_player_marker_ignore_mask(structure, self.config)
            door = fast_yellow_door_ignore_mask(structure, self.config)
            exit_icon = fast_exit_icon_ignore_mask(structure, self.config)
            monster = fast_monster_chest_ignore_mask(structure, self.config)
            semantic = cv2.bitwise_or(cv2.bitwise_or(player, door), cv2.bitwise_or(exit_icon, monster))
            generated = segment_map(structure, self.config, ignore_mask=semantic, semantic_fill_mask=semantic, infer_known_background=False, include_stairs=False)
            structure = generated.map_mask
        if ignore is None:
            ignore = np.zeros(image.shape[:2], np.uint8)
        structure_binary = (structure > 0).astype(np.uint8)
        safe = cv2.dilate(structure_binary, np.ones((3, 3), np.uint8), iterations=1)
        distance = cv2.distanceTransform((safe == 0).astype(np.uint8), cv2.DIST_L2, 5)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        return {"image": np.transpose(rgb, (2, 0, 1)), "structure": structure_binary.astype(np.float32)[None],
                "distance": np.clip(distance / self.distance_px, 0, 1).astype(np.float32)[None],
                "label": label, "weight": np.where(label == 255, 0, weight).astype(np.float32) / 255.0,
                "ignore": ignore}
