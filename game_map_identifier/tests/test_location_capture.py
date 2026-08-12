from src.location_capture import scale_location_reference_roi


def test_location_roi_keeps_developer_reference_coordinates() -> None:
    roi = (830, 41, 1474, 1332)
    assert scale_location_reference_roi(
        roi,
        reference_size=(2560, 1440),
        target_size=(2560, 1440),
    ) == roi


def test_location_roi_scales_to_fullscreen_target() -> None:
    assert scale_location_reference_roi(
        (830, 41, 1474, 1332),
        reference_size=(2560, 1440),
        target_size=(1920, 1080),
    ) == (622, 31, 1106, 999)
