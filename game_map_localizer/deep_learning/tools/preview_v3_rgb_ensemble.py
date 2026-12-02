from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_learning.data.multitask_dataset import RGB_MEAN, RGB_STD, letterbox_image
from deep_learning.models.segformer_multitask_rgb import SegformerB0MultitaskRGB


PALETTE = {
    "fog": np.array([50, 180, 70], dtype=np.uint8),
    "known_bg": np.array([170, 45, 170], dtype=np.uint8),
    "structure": np.array([225, 150, 40], dtype=np.uint8),
    "transition": np.array([40, 170, 225], dtype=np.uint8),
}


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(str(path), map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"]
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        return checkpoint["model_state"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise RuntimeError(f"Unsupported checkpoint format: {path}")


def _letterbox_meta(shape: tuple[int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    out_h, out_w = size
    h, w = shape
    scale = min(out_w / max(w, 1), out_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    x0 = (out_w - new_w) // 2
    y0 = (out_h - new_h) // 2
    return x0, y0, new_w, new_h


def _unletterbox(prob: np.ndarray, original_shape: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    x0, y0, new_w, new_h = _letterbox_meta(original_shape, size)
    crop = prob[y0 : y0 + new_h, x0 : x0 + new_w]
    return cv2.resize(crop, (original_shape[1], original_shape[0]), interpolation=cv2.INTER_LINEAR)


def _normalize(image_bgr: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    boxed = letterbox_image(image_bgr, size, cv2.INTER_LINEAR, (0, 0, 0))
    rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - RGB_MEAN) / RGB_STD
    return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0)


def _overlay(base_bgr: np.ndarray, mask_rgb: np.ndarray, alpha: float = 0.58) -> np.ndarray:
    color_bgr = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(base_bgr, 1.0 - alpha, color_bgr, alpha, 0.0)


def _colorize_four_state(
    sem_prob: np.ndarray,
    vis_prob: np.ndarray,
    known_bg_prob: np.ndarray,
    hard_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sem = sem_prob.argmax(axis=0)
    vis = vis_prob.argmax(axis=0)
    h, w = sem.shape
    four = np.zeros((h, w, 3), dtype=np.uint8)
    four[:] = PALETTE["known_bg"]
    four[vis == 2] = PALETTE["fog"]
    four[vis == 1] = PALETTE["transition"]
    four[sem == 1] = PALETTE["structure"]

    structure = ((sem == 1).astype(np.uint8) * 255)
    known_bg_hard = ((known_bg_prob >= hard_threshold).astype(np.uint8) * 255)
    known_bg_prob_u8 = np.clip(known_bg_prob * 255.0, 0, 255).astype(np.uint8)
    return four, structure, known_bg_hard, known_bg_prob_u8


def _tile(title: str, image: np.ndarray, width: int = 360) -> np.ndarray:
    h, w = image.shape[:2]
    scale = width / max(w, 1)
    resized = cv2.resize(image, (width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    if resized.ndim == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    header = np.full((34, width, 3), (24, 31, 38), dtype=np.uint8)
    cv2.putText(header, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 240, 245), 1, cv2.LINE_AA)
    return np.vstack([header, resized])


def _contact_sheet(tiles: list[np.ndarray], columns: int = 3) -> np.ndarray:
    rows = []
    for i in range(0, len(tiles), columns):
        row_tiles = tiles[i : i + columns]
        max_h = max(tile.shape[0] for tile in row_tiles)
        padded = []
        for tile in row_tiles:
            if tile.shape[0] < max_h:
                pad = np.zeros((max_h - tile.shape[0], tile.shape[1], 3), dtype=np.uint8)
                tile = np.vstack([tile, pad])
            padded.append(tile)
        while len(padded) < columns:
            padded.append(np.zeros((max_h, row_tiles[0].shape[1], 3), dtype=np.uint8))
        rows.append(np.hstack(padded))
    return np.vstack(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview RGB-only V3 multitask ensemble on one ROI.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--temperature-json")
    parser.add_argument("--bg-threshold", type=float, default=0.5)
    parser.add_argument("--size", default="576,960")
    args = parser.parse_args()

    size = tuple(int(x) for x in args.size.split(",", 1))
    if len(size) != 2:
        raise ValueError("--size must be H,W")

    image_path = Path(args.image)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read {image_path}")

    t_sem = 1.0
    t_vis = 1.0
    if args.temperature_json:
        calibration = json.loads(Path(args.temperature_json).read_text(encoding="utf-8"))
        per_seed = calibration.get("per_seed", {})
        if per_seed:
            first = next(iter(per_seed.values()))
            t_sem = float(first.get("semantic", 1.0))
            t_vis = float(first.get("visibility", 1.0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = _normalize(image, size).to(device)

    sem_acc = None
    vis_acc = None
    with torch.inference_mode():
        for checkpoint in args.checkpoints:
            model = SegformerB0MultitaskRGB(pretrained=False, head_style="production").to(device)
            model.load_state_dict(_load_state(Path(checkpoint)), strict=True)
            model.eval()
            outputs = model(x)
            sem = torch.softmax(outputs.semantic_logits / t_sem, dim=1)[0].detach().cpu().numpy()
            vis = torch.softmax(outputs.visibility_logits / t_vis, dim=1)[0].detach().cpu().numpy()
            sem_acc = sem if sem_acc is None else sem_acc + sem
            vis_acc = vis if vis_acc is None else vis_acc + vis
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    sem_prob_boxed = sem_acc / len(args.checkpoints)
    vis_prob_boxed = vis_acc / len(args.checkpoints)
    original_shape = image.shape[:2]
    sem_prob = np.stack([_unletterbox(ch, original_shape, size) for ch in sem_prob_boxed], axis=0)
    vis_prob = np.stack([_unletterbox(ch, original_shape, size) for ch in vis_prob_boxed], axis=0)
    sem_prob /= np.maximum(sem_prob.sum(axis=0, keepdims=True), 1e-6)
    vis_prob /= np.maximum(vis_prob.sum(axis=0, keepdims=True), 1e-6)
    known_bg_prob = sem_prob[0] * vis_prob[0]

    four_rgb, structure, hard_bg, known_bg_prob_u8 = _colorize_four_state(
        sem_prob,
        vis_prob,
        known_bg_prob,
        args.bg_threshold,
    )
    four_overlay = _overlay(image, four_rgb)
    structure_bgr = cv2.cvtColor(structure, cv2.COLOR_GRAY2BGR)
    hard_bgr = cv2.cvtColor(hard_bg, cv2.COLOR_GRAY2BGR)
    prob_bgr = cv2.applyColorMap(known_bg_prob_u8, cv2.COLORMAP_VIRIDIS)

    legend = np.full((70, 1080, 3), (24, 31, 38), dtype=np.uint8)
    x0 = 12
    for name, color_rgb in [
        ("Fog", PALETTE["fog"]),
        ("KnownBG", PALETTE["known_bg"]),
        ("Structure", PALETTE["structure"]),
        ("Transition", PALETTE["transition"]),
    ]:
        color_bgr = tuple(int(v) for v in color_rgb[::-1])
        cv2.rectangle(legend, (x0, 16), (x0 + 28, 44), color_bgr, -1)
        cv2.putText(legend, name, (x0 + 36, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 245), 1, cv2.LINE_AA)
        x0 += 250
    cv2.putText(legend, f"KnownBG hard threshold={args.bg_threshold:g}", (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 210, 235), 1, cv2.LINE_AA)

    sheet = _contact_sheet(
        [
            _tile("original ROI", image),
            _tile("four-state argmax overlay", four_overlay),
            _tile("four-state mask", cv2.cvtColor(four_rgb, cv2.COLOR_RGB2BGR)),
            _tile("semantic structure/map", structure_bgr),
            _tile("KnownBG probability", prob_bgr),
            _tile("KnownBG hard mask", hard_bgr),
        ],
        columns=3,
    )
    if legend.shape[1] != sheet.shape[1]:
        legend = cv2.resize(legend, (sheet.shape[1], legend.shape[0]), interpolation=cv2.INTER_AREA)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), np.vstack([legend, sheet]))
    print(str(output))


if __name__ == "__main__":
    main()
