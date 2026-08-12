from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cnn_classifier import TorchCNNClassifier, read_image


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict map group with the CNN classifier.")
    parser.add_argument("image", help="Path to a feature ROI image")
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "map_cnn.pt"))
    parser.add_argument("--info", default=str(ROOT / "models" / "map_cnn_info.json"))
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    image = read_image(image_path)
    clf = TorchCNNClassifier(Path(args.checkpoint), Path(args.info), device=args.device)
    for rank, (label, prob) in enumerate(clf.predict_proba(image)[: max(1, args.top)], 1):
        print(f"{rank}. {label} {prob:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
