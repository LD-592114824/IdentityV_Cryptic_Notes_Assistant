import pytest
from types import SimpleNamespace

from src.recognition_profiles import DIFFICULTY_PROFILE, NIGHTMARE_PROFILE
from tools.cnn_sample_labeler import (
    CNNSampleLabeler,
    MIN_SAMPLE_INTERVAL_SECONDS,
    normalize_profile_label,
    validate_sample_interval,
)


class _NightmareLabelHarness:
    map_ids = list(NIGHTMARE_PROFILE.labels)


def test_nightmare_quick_labels_use_the_nightmare_namespace() -> None:
    assert normalize_profile_label("1", NIGHTMARE_PROFILE) == "nightmare_01"
    assert normalize_profile_label("12", NIGHTMARE_PROFILE) == "nightmare_12"
    assert normalize_profile_label("13", NIGHTMARE_PROFILE) == "nightmare_13"
    assert normalize_profile_label("nightmare_03 噩梦模式布局 03", NIGHTMARE_PROFILE) == "nightmare_03"


def test_start_sampling_label_validation_accepts_nightmare_labels() -> None:
    harness = _NightmareLabelHarness()
    assert CNNSampleLabeler._is_valid_map_id(harness, "nightmare_02") is True
    assert CNNSampleLabeler._is_valid_map_id(harness, "map_02") is False


def test_confirmed_nightmare_label_can_start_continuous_sampling() -> None:
    values: dict[str, object] = {}
    harness = SimpleNamespace(
        running=False,
        apply_quick_label=lambda: None,
        _selected_map_id=lambda: "nightmare_02",
        _is_valid_map_id=lambda map_id: map_id in NIGHTMARE_PROFILE.labels,
        interval_var=SimpleNamespace(get=lambda: 0.1, set=lambda value: values.update(interval=value)),
        map_combo=SimpleNamespace(configure=lambda **kwargs: values.update(combo_state=kwargs.get("state"))),
        run_var=SimpleNamespace(set=lambda value: values.update(run=value)),
        status_var=SimpleNamespace(set=lambda value: values.update(status=value)),
        _capture_once_for_loop=lambda: values.update(capture_started=True),
    )

    CNNSampleLabeler.start_sampling(harness)

    assert harness.running is True
    assert harness.active_map_id == "nightmare_02"
    assert values["combo_state"] == "disabled"
    assert values["capture_started"] is True


def test_difficulty_quick_labels_keep_the_legacy_namespace() -> None:
    assert normalize_profile_label("2", DIFFICULTY_PROFILE) == "map_02"


def test_sample_interval_accepts_point_one_seconds() -> None:
    assert MIN_SAMPLE_INTERVAL_SECONDS == 0.1
    assert validate_sample_interval("0.1") == pytest.approx(0.1)


def test_sample_interval_rejects_values_below_point_one_seconds() -> None:
    with pytest.raises(ValueError, match="至少 0.1 秒"):
        validate_sample_interval(0.09)
