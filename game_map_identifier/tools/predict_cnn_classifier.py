from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cnn_classifier import read_image
from src.cnn_recognition import CNNRecognitionService
from src.recognition_profiles import get_recognition_profile


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict map group with the CNN classifier.")
    parser.add_argument("image", help="Path to a feature ROI image")
    parser.add_argument("--profile", default="difficulty", choices=("difficulty", "nightmare"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--info", default=None)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    profile = get_recognition_profile(args.profile)

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    image = read_image(image_path)
    if args.checkpoint or args.info:
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else profile.checkpoint_path(ROOT)
        info_path = Path(args.info) if args.info else profile.info_path(ROOT)
        from src.cnn_classifier import TorchCNNClassifier

        classifier = TorchCNNClassifier(checkpoint_path, info_path, device=args.device)
        missing_profile_labels = [label for label in profile.labels if label not in classifier.info.labels]
        if missing_profile_labels:
            raise RuntimeError(f"model labels do not cover profile {profile.key!r}: missing {missing_profile_labels}")
    else:
        classifier = CNNRecognitionService(ROOT, profile, device=args.device).classifier
    for rank, (label, prob) in enumerate(classifier.predict_proba(image)[: max(1, args.top)], 1):
        print(f"{rank}. {label} {prob:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
