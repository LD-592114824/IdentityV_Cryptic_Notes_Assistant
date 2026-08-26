from tools.export_cnn_onnx import preserved_training_metadata


def test_export_preserves_training_audit_metadata() -> None:
    existing = {
        "best_val_per_label": {"nightmare_01": 1.0},
        "sample_count": 5493,
        "epochs": 35,
        "checkpoint_epoch": 99,
    }

    assert preserved_training_metadata(existing) == {
        "best_val_per_label": {"nightmare_01": 1.0},
        "sample_count": 5493,
        "epochs": 35,
    }
