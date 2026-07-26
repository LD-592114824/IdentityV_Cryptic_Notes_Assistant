from tools.train_cnn_classifier import CNN_TRAINING_MAP_IDS


def test_cnn_training_is_limited_to_base_layouts() -> None:
    assert CNN_TRAINING_MAP_IDS == {f"map_{index:02d}" for index in range(1, 23)}
