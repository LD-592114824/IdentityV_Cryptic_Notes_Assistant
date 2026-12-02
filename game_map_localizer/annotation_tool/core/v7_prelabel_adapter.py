from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

LOCALIZER_ROOT = Path(__file__).resolve().parents[2]
if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from src.fog_background_v7 import FogBackgroundV7Result, segment_fog_background_v7
from src.color_segmenter import (
    fast_monster_chest_ignore_mask,
    fast_player_marker_ignore_mask,
    fast_yellow_door_ignore_mask,
)


def _load_config(config_path: Path | None) -> dict:
    path = config_path or LOCALIZER_ROOT / "config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_runtime_icon_ignore_mask(image: np.ndarray, config: dict) -> np.ndarray:
    player_ignore = fast_player_marker_ignore_mask(image, config)
    yellow_ignore = fast_yellow_door_ignore_mask(image, config)
    monster_chest_ignore = fast_monster_chest_ignore_mask(image, config)
    return cv2.bitwise_or(
        cv2.bitwise_or(player_ignore, yellow_ignore),
        monster_chest_ignore,
    )


def run_v7(image: np.ndarray, room: np.ndarray, corridor: np.ndarray, ignore: np.ndarray,
           config_path: Path | None = None) -> FogBackgroundV7Result:
    config = _load_config(config_path)
    if "fog_background_v7" not in config:
        raise RuntimeError("V7 pre-label module is not configured")
    base_ignore = ignore if ignore is not None else np.zeros(image.shape[:2], np.uint8)
    runtime_icon_ignore = build_runtime_icon_ignore_mask(image, config)
    effective_ignore = cv2.bitwise_or(base_ignore, runtime_icon_ignore)
    result = segment_fog_background_v7(image, room, corridor, effective_ignore, config["fog_background_v7"])
    result.debug_features["runtime_icon_ignore_mask"] = runtime_icon_ignore
    result.debug_features["v7_effective_ignore_mask"] = effective_ignore
    return result


def _protected_user_mask(state) -> np.ndarray:
    painted = cv2.bitwise_or(cv2.bitwise_or(state.manual_fog, state.manual_bg), state.transition)
    return cv2.bitwise_or(painted, state.auto_erase) > 0


def accept_v7_seeds(state, result: FogBackgroundV7Result) -> None:
    protected = _protected_user_mask(state)
    strong_fog = np.where((result.fog_core > 0) | (result.fog_blend > 0), 255, 0).astype(np.uint8)
    # Annotation BG proposal stays conservative: retain V7's validated
    # background plus only the explicit wall-edge recovery band. Other weak
    # Fog/uncertain domain pixels remain neutral for manual review.
    edge_candidate = result.debug_features.get("bg_edge_candidate", np.zeros_like(result.fog_mask))
    effective_ignore = state.ignore
    result_ignore = result.debug_features.get("v7_effective_ignore_mask")
    if isinstance(result_ignore, np.ndarray) and result_ignore.shape == effective_ignore.shape:
        effective_ignore = cv2.bitwise_or(effective_ignore, result_ignore.astype(np.uint8))
    auto_bg = cv2.bitwise_or(result.bg_full_mask, edge_candidate)
    auto_bg = cv2.bitwise_and(auto_bg, cv2.bitwise_not(strong_fog))
    auto_bg = cv2.bitwise_and(auto_bg, cv2.bitwise_not(effective_ignore))
    strong_fog[effective_ignore > 0] = 0
    auto_bg[effective_ignore > 0] = 0

    editable = ~protected
    state.auto_fog[editable] = strong_fog[editable]
    state.auto_bg[editable] = auto_bg[editable]
    if hasattr(state, "auto_transition"):
        state.auto_transition[editable] = 0
    state.probability_bg[editable] = 0.5
    state.probability_bg[(auto_bg > 0) & editable] = 1.0
    state.probability_bg[(strong_fog > 0) & editable] = 0.0
