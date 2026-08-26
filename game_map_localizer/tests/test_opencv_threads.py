from localize_frame import _resolve_opencv_thread_count


def test_auto_opencv_threads_scale_with_hardware_and_cap_at_four() -> None:
    config = {"opencv_threads": "auto", "opencv_threads_max": 4}

    assert _resolve_opencv_thread_count(config, logical_cpus=2) == 1
    assert _resolve_opencv_thread_count(config, logical_cpus=4) == 2
    assert _resolve_opencv_thread_count(config, logical_cpus=8) == 4
    assert _resolve_opencv_thread_count(config, logical_cpus=20) == 4


def test_explicit_opencv_thread_override_is_preserved() -> None:
    assert _resolve_opencv_thread_count({"opencv_threads": 3}, logical_cpus=20) == 3
