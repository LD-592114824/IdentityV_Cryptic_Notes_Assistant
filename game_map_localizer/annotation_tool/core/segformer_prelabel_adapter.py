from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import cv2
import numpy as np


LOCALIZER_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SegformerPrelabelResult:
    background_mask: np.ndarray
    fog_mask: np.ndarray
    transition_mask: np.ndarray
    probability_bg: np.ndarray
    fog_probability: np.ndarray | None
    transition_probability: np.ndarray | None
    model_family: str
    debug_features: dict[str, np.ndarray]


def _as_u8_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.zeros(shape, np.uint8)
    array = np.asarray(mask)
    if array.shape[:2] != shape:
        array = cv2.resize(array.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.where(array > 0, 255, 0).astype(np.uint8)


def _infer_segformer_background(*args: Any, **kwargs: Any):
    try:
        from deep_learning.segformer_inference import infer_segformer_background
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        return _infer_segformer_background_in_venv(*args, **kwargs)

    return infer_segformer_background(*args, **kwargs)


class _SubprocessPrediction:
    def __init__(self, data: np.lib.npyio.NpzFile) -> None:
        self.probability = data["probability"]
        self.background_mask = data["background_mask"]
        self.fog_mask = data["fog_mask"]
        self.transition_mask = data["transition_mask"]
        self.fog_probability = data["fog_probability"] if bool(data["has_fog_probability"][0]) else None
        self.transition_probability = data["transition_probability"] if bool(data["has_transition_probability"][0]) else None
        self.model_family = str(data["model_family"][0])


def _project_venv_python(localizer_root: Path) -> Path:
    return localizer_root.parents[1] / ".venv" / "Scripts" / "python.exe"


def _infer_segformer_background_in_venv(
    image_bgr: np.ndarray,
    *,
    localizer_root: Path,
    structure_mask: np.ndarray | None = None,
    threshold: float = 0.5,
    model_family: str = "multitask",
    input_size: tuple[int, int] | None = None,
    distance_px: float | None = None,
) -> _SubprocessPrediction:
    root = Path(localizer_root)
    python = _project_venv_python(root)
    if not python.is_file() or Path(sys.executable).resolve() == python.resolve():
        raise ModuleNotFoundError(
            "No module named 'torch'. Install torch in the current Python or launch the annotation tool with D:\\IVH\\.venv."
        )
    with tempfile.TemporaryDirectory(prefix="segformer_pilot_") as tmp:
        temp_dir = Path(tmp)
        input_path = temp_dir / "input.npz"
        output_path = temp_dir / "output.npz"
        np.savez_compressed(
            input_path,
            image_bgr=image_bgr,
            structure_mask=(
                np.zeros(image_bgr.shape[:2], np.uint8)
                if structure_mask is None else np.asarray(structure_mask, dtype=np.uint8)
            ),
        )
        size_literal = "None" if input_size is None else repr((int(input_size[0]), int(input_size[1])))
        distance_literal = "None" if distance_px is None else repr(float(distance_px))
        script = f"""
from pathlib import Path
import sys
import numpy as np
root = Path(r"{str(root)}")
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
from deep_learning.segformer_inference import infer_segformer_background
data = np.load(r"{str(input_path)}")
pred = infer_segformer_background(
    data["image_bgr"],
    localizer_root=root,
    structure_mask=data["structure_mask"],
    threshold={float(threshold)!r},
    model_family={str(model_family)!r},
    input_size={size_literal},
    distance_px={distance_literal},
)
fog_probability = pred.fog_probability if pred.fog_probability is not None else np.zeros_like(pred.probability, dtype=np.float32)
transition_probability = pred.transition_probability if pred.transition_probability is not None else np.zeros_like(pred.probability, dtype=np.float32)
np.savez_compressed(
    r"{str(output_path)}",
    probability=pred.probability,
    background_mask=pred.background_mask,
    fog_mask=pred.fog_mask,
    transition_mask=pred.transition_mask if pred.transition_mask is not None else np.zeros_like(pred.probability, dtype=np.uint8),
    fog_probability=fog_probability,
    transition_probability=transition_probability,
    has_fog_probability=np.array([pred.fog_probability is not None]),
    has_transition_probability=np.array([pred.transition_probability is not None]),
    model_family=np.array([pred.model_family]),
)
"""
        completed = subprocess.run(
            [str(python), "-c", script],
            cwd=str(root),
            text=True,
            capture_output=True,
            timeout=300,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(f"SegFormer pilot venv inference failed: {detail[-2000:]}")
        with np.load(output_path) as data:
            return _SubprocessPrediction(data)


def run_segformer_pilot_prelabel(
    image: np.ndarray,
    room: np.ndarray,
    corridor: np.ndarray,
    ignore: np.ndarray | None,
    *,
    localizer_root: Path | None = None,
    threshold: float = 0.5,
    model_family: str = "multitask",
    input_size: tuple[int, int] | None = None,
) -> SegformerPrelabelResult:
    """Run the SegFormer pilot and remove all predicted labels on structure."""
    shape = image.shape[:2]
    room_mask = _as_u8_mask(room, shape)
    corridor_mask = _as_u8_mask(corridor, shape)
    structure = cv2.bitwise_or(room_mask, corridor_mask)
    effective_ignore = cv2.bitwise_or(_as_u8_mask(ignore, shape), structure)

    prediction = _infer_segformer_background(
        image,
        localizer_root=localizer_root or LOCALIZER_ROOT,
        structure_mask=structure,
        threshold=threshold,
        model_family=model_family,
        input_size=input_size,
    )

    raw_bg = _as_u8_mask(prediction.background_mask, shape)
    raw_fog = _as_u8_mask(prediction.fog_mask, shape)
    raw_transition = _as_u8_mask(getattr(prediction, "transition_mask", None), shape)
    editable = cv2.bitwise_not(effective_ignore)
    background = cv2.bitwise_and(raw_bg, editable)
    transition = cv2.bitwise_and(raw_transition, editable)
    fog = cv2.bitwise_and(raw_fog, editable)
    background = cv2.bitwise_and(background, cv2.bitwise_not(transition))
    fog = cv2.bitwise_and(fog, cv2.bitwise_not(background))
    fog = cv2.bitwise_and(fog, cv2.bitwise_not(transition))

    probability = np.asarray(prediction.probability, dtype=np.float32)
    if probability.shape[:2] != shape:
        probability = cv2.resize(probability, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    probability = np.clip(probability, 0.0, 1.0).astype(np.float32)
    probability[effective_ignore > 0] = 0.5

    fog_probability = getattr(prediction, "fog_probability", None)
    if isinstance(fog_probability, np.ndarray) and fog_probability.shape[:2] != shape:
        fog_probability = cv2.resize(fog_probability.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    transition_probability = getattr(prediction, "transition_probability", None)
    if isinstance(transition_probability, np.ndarray) and transition_probability.shape[:2] != shape:
        transition_probability = cv2.resize(transition_probability.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)

    return SegformerPrelabelResult(
        background_mask=background,
        fog_mask=fog,
        transition_mask=transition,
        probability_bg=probability,
        fog_probability=fog_probability.astype(np.float32) if isinstance(fog_probability, np.ndarray) else None,
        transition_probability=transition_probability.astype(np.float32) if isinstance(transition_probability, np.ndarray) else None,
        model_family=str(getattr(prediction, "model_family", model_family)),
        debug_features={
            "room_mask": room_mask,
            "corridor_mask": corridor_mask,
            "structure_mask": structure,
            "effective_ignore_mask": effective_ignore,
            "raw_background_mask": raw_bg,
            "raw_fog_mask": raw_fog,
            "raw_transition_mask": raw_transition,
        },
    )


def _protected_user_mask(state) -> np.ndarray:
    painted = cv2.bitwise_or(cv2.bitwise_or(state.manual_fog, state.manual_bg), state.transition)
    return cv2.bitwise_or(painted, state.auto_erase) > 0


def accept_segformer_pilot_seeds(state, result: SegformerPrelabelResult) -> None:
    """Import model pre-labels into editable auto layers."""
    protected = _protected_user_mask(state)
    background = _as_u8_mask(result.background_mask, state.image.shape[:2])
    fog = _as_u8_mask(result.fog_mask, state.image.shape[:2])
    transition = _as_u8_mask(result.transition_mask, state.image.shape[:2])
    ignore = state.ignore > 0
    background[ignore] = 0
    fog[ignore] = 0
    transition[ignore] = 0
    background[transition > 0] = 0
    fog[background > 0] = 0
    fog[transition > 0] = 0

    editable = ~protected
    state.auto_fog[editable] = fog[editable]
    state.auto_bg[editable] = background[editable]
    state.auto_transition[editable] = transition[editable]
    state.probability_bg[editable] = 0.5
    state.probability_bg[(background > 0) & editable] = 1.0
    state.probability_bg[(fog > 0) & editable] = 0.0
