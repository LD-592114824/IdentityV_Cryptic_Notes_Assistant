import numpy as np

from src.transform_stabilizer import TransformStabilizer


def test_translation_and_scale_are_smoothed_independently() -> None:
    stabilizer = TransformStabilizer(
        translation_tau=1.0,
        scale_tau=2.0,
        max_scale_jump_ratio=2.0,
    )
    stabilizer.update((0, 0), 1.0, timestamp=0.0)

    result = stabilizer.update((10, 20), 2.0, timestamp=1.0)

    assert 6.0 < result.position[0] < 6.5
    assert 12.0 < result.position[1] < 13.0
    assert 1.38 < result.scale < 1.41


def test_time_based_smoothing_is_consistent_across_sample_rates() -> None:
    once = TransformStabilizer(translation_tau=0.5)
    twice = TransformStabilizer(translation_tau=0.5)
    once.update((0, 0), 1.0, timestamp=0.0)
    twice.update((0, 0), 1.0, timestamp=0.0)

    one_result = once.update((10, 0), 1.0, timestamp=1.0)
    twice.update((10, 0), 1.0, timestamp=0.5)
    two_result = twice.update((10, 0), 1.0, timestamp=1.0)

    np.testing.assert_allclose(one_result.position, two_result.position, atol=1e-6)


def test_acquired_global_result_follows_large_real_change_quickly() -> None:
    stabilizer = TransformStabilizer(translation_tau=2.0, acquired_alpha=0.85, max_translation_jump=200)
    stabilizer.update((0, 0), 1.0, timestamp=0.0)

    result = stabilizer.update((100, 50), 1.0, timestamp=0.1, acquired=True)

    assert result.position[0] >= 85
    assert result.position[1] >= 42.5
    assert not result.reacquire


def test_implausible_single_frame_jump_requests_reacquire_without_updating() -> None:
    stabilizer = TransformStabilizer(max_translation_jump=50, max_scale_jump_ratio=0.2)
    original = stabilizer.update((10, 20), 1.0, timestamp=0.0)

    rejected = stabilizer.update((200, 300), 1.0, timestamp=0.1)

    assert rejected.reacquire
    assert rejected.position == original.position
    assert stabilizer.last == original


def test_low_confidence_does_not_change_last_transform() -> None:
    stabilizer = TransformStabilizer(min_confidence=0.1)
    original = stabilizer.update((10, 20), 1.0, timestamp=0.0, confidence=0.5)

    ignored = stabilizer.update((20, 40), 1.2, timestamp=1.0, confidence=0.01)

    assert ignored == original


def test_reset_does_not_leak_previous_map_state() -> None:
    stabilizer = TransformStabilizer()
    stabilizer.update((100, 200), 0.7, timestamp=0.0)
    stabilizer.reset()

    result = stabilizer.update((5, 6), 1.1, timestamp=1.0)

    assert result.position == (5.0, 6.0)
    assert result.scale == 1.1


def test_output_matrix_contains_only_uniform_scale_and_translation() -> None:
    result = TransformStabilizer().update((12, 34), 0.75, timestamp=0.0)

    np.testing.assert_allclose(
        result.live_matrix,
        [[0.75, 0.0, 12.0], [0.0, 0.75, 34.0], [0.0, 0.0, 1.0]],
    )
