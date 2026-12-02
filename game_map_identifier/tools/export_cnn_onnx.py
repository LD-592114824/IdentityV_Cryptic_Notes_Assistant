from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cnn_classifier import DEFAULT_CNN_ARCHITECTURE, CNNModelInfo, create_cnn_model, save_cnn_info
from src.recognition_profiles import get_recognition_profile


def preserved_training_metadata(info: dict) -> dict:
    return {
        key: info[key]
        for key in ("best_val_per_label", "sample_count", "epochs")
        if key in info
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the trained map CNN checkpoint to ONNX.")
    parser.add_argument("--profile", default="difficulty", choices=("difficulty", "nightmare"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--onnx", default=None)
    parser.add_argument("--info", default=None)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    profile = get_recognition_profile(args.profile)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else profile.checkpoint_path(ROOT)
    onnx_path = Path(args.onnx) if args.onnx else profile.onnx_path(ROOT)
    info_path = Path(args.info) if args.info else profile.info_path(ROOT)
    existing_info = {}
    if info_path.exists():
        try:
            with info_path.open("r", encoding="utf-8-sig") as handle:
                loaded_info = json.load(handle)
            if isinstance(loaded_info, dict):
                existing_info = loaded_info
        except (OSError, ValueError, json.JSONDecodeError):
            existing_info = {}
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    labels = [str(v) for v in checkpoint["labels"]]
    missing_profile_labels = [label for label in profile.labels if label not in labels]
    if missing_profile_labels:
        raise RuntimeError(
            f"checkpoint labels do not cover profile {profile.key!r}: missing {missing_profile_labels}"
        )
    image_size = tuple(int(v) for v in checkpoint["image_size"])
    mean = [float(v) for v in checkpoint["mean"]]
    std = [float(v) for v in checkpoint["std"]]
    architecture = str(checkpoint.get("architecture", DEFAULT_CNN_ARCHITECTURE))

    model = create_cnn_model(len(labels), architecture, pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    width, height = image_size
    dummy = torch.zeros(1, 3, height, width, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    save_cnn_info(
        info_path,
        CNNModelInfo(labels=labels, image_size=(width, height), mean=mean, std=std, architecture=architecture),
        extra={
            **preserved_training_metadata(existing_info),
            "best_val_accuracy": float(checkpoint.get("val_accuracy", 0.0)),
            "best_val_top3_accuracy": float(checkpoint.get("val_top3_accuracy", 0.0)),
            "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
            "pretrained": bool(checkpoint.get("pretrained", False)),
            "profile": profile.key,
            "entry_floor": profile.entry_floor,
            "entry_door": profile.entry_door,
            "floors": list(profile.floors),
        },
    )
    print(f"Exported ONNX: {onnx_path}")
    print(f"Saved info:    {info_path}")
    print(f"Labels:        {len(labels)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
