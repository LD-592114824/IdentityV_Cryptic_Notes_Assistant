from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _dirs(root: Path) -> dict[str, Path]:
    names = ("images", "labels", "weights", "probabilities", "metadata", "masks", "previews", "autosave", "logs")
    result = {name: root / name for name in names}
    for path in result.values():
        path.mkdir(parents=True, exist_ok=True)
    (result["masks"] / "structure").mkdir(exist_ok=True)
    (result["masks"] / "ignore").mkdir(exist_ok=True)
    return result


def save_annotation(root: Path, sample_id: str, state, *, autosave: bool = False) -> dict[str, str]:
    paths = _dirs(root)
    target = paths["autosave"] if autosave else root
    if autosave:
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target / f"{sample_id}_state.npz", manual_fog=state.manual_fog,
                           manual_bg=state.manual_bg, transition=state.transition,
                           auto_transition=state.auto_transition,
                           auto_fog=state.auto_fog, auto_bg=state.auto_bg, auto_erase=state.auto_erase,
                           probability=state.probability_bg, label=state.label, weight=state.weight)
    cv2.imwrite(str(paths["labels"] / f"{sample_id}_label.png"), state.label)
    cv2.imwrite(str(paths["weights"] / f"{sample_id}_weight.png"), state.weight)
    np.save(paths["probabilities"] / f"{sample_id}_probability.npy", state.probability_bg.astype(np.float32))
    np.savez_compressed(paths["metadata"] / f"{sample_id}_scribbles.npz",
                       manual_fog=state.manual_fog, manual_bg=state.manual_bg,
                       transition=state.transition, auto_transition=state.auto_transition,
                       auto_fog=state.auto_fog, auto_bg=state.auto_bg,
                       auto_erase=state.auto_erase)
    metadata = {"sample_id": sample_id, "status": state.status,
                "manual_fog_pixels": int(np.count_nonzero(state.manual_fog)),
                "manual_bg_pixels": int(np.count_nonzero(state.manual_bg)),
                "transition_pixels": int(np.count_nonzero(state.transition)),
                "auto_transition_pixels": int(np.count_nonzero(state.auto_transition))}
    if getattr(state, "transition_hole_repair", None):
        metadata["transition_hole_repair"] = state.transition_hole_repair
    (paths["metadata"] / f"{sample_id}_meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"label": str(paths["labels"] / f"{sample_id}_label.png"),
            "weight": str(paths["weights"] / f"{sample_id}_weight.png"),
            "probability": str(paths["probabilities"] / f"{sample_id}_probability.npy")}


def load_annotation(root: Path, sample_id: str, state) -> bool:
    paths = _dirs(root)
    label = cv2.imread(str(paths["labels"] / f"{sample_id}_label.png"), cv2.IMREAD_GRAYSCALE)
    weight = cv2.imread(str(paths["weights"] / f"{sample_id}_weight.png"), cv2.IMREAD_GRAYSCALE)
    probability_path = paths["probabilities"] / f"{sample_id}_probability.npy"
    if label is None or weight is None or not probability_path.exists():
        return False
    state.label, state.weight = label, weight
    state.probability_bg = np.load(probability_path).astype(np.float32)
    scribbles_path = paths["metadata"] / f"{sample_id}_scribbles.npz"
    if scribbles_path.exists():
        with np.load(scribbles_path) as values:
            for name in ("manual_fog", "manual_bg", "transition", "auto_transition", "auto_fog", "auto_bg", "auto_erase"):
                if name in values:
                    setattr(state, name, values[name].copy())
    metadata_path = paths["metadata"] / f"{sample_id}_meta.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        state.status = metadata.get("status", "in_progress")
        state.transition_hole_repair = metadata.get("transition_hole_repair")
    return True


def annotation_status(root: Path, sample_id: str) -> str:
    metadata_path = root / "metadata" / f"{sample_id}_meta.json"
    if not metadata_path.exists():
        return "unlabelled"
    try:
        value = json.loads(metadata_path.read_text(encoding="utf-8")).get("status", "unlabelled")
    except (OSError, json.JSONDecodeError):
        return "unlabelled"
    return value if value in {"unlabelled", "in_progress", "review", "completed"} else "unlabelled"
