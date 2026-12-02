from __future__ import annotations

from pathlib import Path

from tools.run_f2_f5_roi_replay import ReplaySample, group_samples


def test_group_samples_keeps_map_and_floor_assignment() -> None:
    samples = [
        ReplaySample("b_map_02_2nd", "map_02", "2nd", Path("b.png")),
        ReplaySample("a_map_01_1st", "map_01", "1st", Path("a.png")),
        ReplaySample("a_map_02_1st", "map_02", "1st", Path("c.png")),
    ]

    groups = group_samples(samples)

    assert list(groups) == ["map_01", "map_02"]
    assert [item.name for item in groups["map_02"]] == ["a_map_02_1st", "b_map_02_2nd"]
    assert [item.floor for item in groups["map_02"]] == ["1st", "2nd"]
