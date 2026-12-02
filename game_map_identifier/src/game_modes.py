"""Mode catalog: legacy CNN profiles and an independent joint geometry runtime."""
from __future__ import annotations

from dataclasses import dataclass

from .recognition_profiles import RecognitionProfile, get_recognition_profile


class ModeNotReadyError(ValueError):
    """A catalog entry exists but its recognition backend is not available."""


@dataclass(frozen=True)
class ModeOption:
    game_mode: str
    mode_name: str
    difficulty: str
    difficulty_name: str
    availability: str
    legacy_profile: str | None

    @property
    def recognition_strategy(self) -> str:
        return "joint_geometry" if self.game_mode == "phosphorosis" else "entry_cnn"

    @property
    def workflow(self) -> str:
        return "joint_recognition_localization" if self.game_mode == "phosphorosis" else "recognize_confirm_localize"

    @property
    def primary_action_label(self) -> str:
        return "识别并定位" if self.game_mode == "phosphorosis" else "识别地图"

    @property
    def key(self) -> str:
        return f"{self.game_mode}/{self.difficulty}"

    @property
    def display_name(self) -> str:
        return f"{self.mode_name} · {self.difficulty_name}"

    @property
    def resource_namespace(self) -> str:
        """Mode identity below assets; old mode resources remain in legacy paths."""
        return f"modes/{self.game_mode}/{self.difficulty}"

    @property
    def recognition_available(self) -> bool:
        return self.availability == "ready"

    def require_runtime_profile(self) -> RecognitionProfile:
        if self.legacy_profile is None:
            raise ModeNotReadyError(f'{self.display_name}使用联合几何识别定位，不使用旧模式资源。')
        if not self.recognition_available:
            raise ModeNotReadyError(f"{self.display_name}尚未开放识别，当前模式保持不变。")
        return get_recognition_profile(self.legacy_profile)


MODE_CATALOG = tuple(
    ModeOption(mode, name, difficulty, label, availability,
               difficulty if mode == "misfortune" else None)
    for mode, name, availability in (
        ("misfortune", "厄运之女", "ready"),
        ("phosphorosis", "磷光症", "ready"),
    )
    for difficulty, label in (("difficulty", "困难"), ("nightmare", "噩梦"))
)


def get_mode_option(game_mode: str, difficulty: str) -> ModeOption:
    """Strict identifiers prevent typos from silently selecting the old mode."""
    for option in MODE_CATALOG:
        if (option.game_mode, option.difficulty) == (game_mode, difficulty):
            return option
    raise ValueError(f"未知模式或难度：{game_mode!r} / {difficulty!r}")


def legacy_mode_option(profile: str | None) -> ModeOption:
    """Project the existing runtime without rewriting any saved configuration."""
    return get_mode_option("misfortune", get_recognition_profile(profile).key)
