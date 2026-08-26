from tools.train_cnn_classifier import CNN_TRAINING_MAP_IDS, NIGHTMARE_CNN_TRAINING_MAP_IDS


def test_cnn_training_is_limited_to_base_layouts() -> None:
    assert CNN_TRAINING_MAP_IDS == {f"map_{index:02d}" for index in range(1, 23)}


def test_nightmare_training_has_its_own_thirteen_labels() -> None:
    assert NIGHTMARE_CNN_TRAINING_MAP_IDS == {f"nightmare_{index:02d}" for index in range(1, 14)}
    assert NIGHTMARE_CNN_TRAINING_MAP_IDS.isdisjoint(CNN_TRAINING_MAP_IDS)
