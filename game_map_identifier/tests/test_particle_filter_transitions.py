import importlib.util
from pathlib import Path
import sys

import numpy as np


LOCALIZER_ROOT = Path(__file__).resolve().parents[2] / "game_map_localizer"
MODULE_PATH = LOCALIZER_ROOT / "src" / "particle_filter.py"
SPEC = importlib.util.spec_from_file_location("game_map_localizer_particle_filter", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

ParticleFilterLocalizer = MODULE.ParticleFilterLocalizer


def _floor_count(particle_filter, floor: str) -> int:
    return int(np.sum(particle_filter.particles[:, 4] == particle_filter._floor_code(floor)))


def test_transition_probability_is_half_and_filters_are_independent() -> None:
    np.random.seed(7)
    transition = {"1st": [100.0, 100.0], "2nd": [300.0, 300.0]}
    first_player = ParticleFilterLocalizer(count=400)
    second_player = ParticleFilterLocalizer(count=400)
    first_player.reset(100.0, 100.0, spread=0.0, floor="1st")
    second_player.reset(20.0, 20.0, spread=0.0, floor="1st")

    first_player.diffuse_via_transitions([transition], probability=0.5, radius=5.0, noise=0.0)
    second_player.diffuse_via_transitions([transition], probability=0.5, radius=5.0, noise=0.0)

    transferred = _floor_count(first_player, "2nd")
    assert 160 <= transferred <= 240
    assert _floor_count(second_player, "2nd") == 0


def test_transition_diffusion_supports_basement_and_first_floor() -> None:
    particle_filter = ParticleFilterLocalizer(count=200, motion_noise=0.0, scale_noise=0.0)
    particle_filter.reset(50.0, 60.0, spread=0.0, floor="b1")
    particle_filter.diffuse_via_transitions(
        [{"b1": [50.0, 60.0], "1st": [150.0, 160.0]}],
        probability=1.0,
        radius=10.0,
        noise=0.0,
    )

    assert _floor_count(particle_filter, "b1") == 0
    assert _floor_count(particle_filter, "1st") == 200
