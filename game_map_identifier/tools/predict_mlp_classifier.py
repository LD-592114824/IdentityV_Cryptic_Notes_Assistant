from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mlp_classifier import OpenCVMLPClassifier
from src.utils import imread_unicode


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict map group with the first-version MLP classifier.")
    parser.add_argument("image", help="Path to a feature ROI image")
    parser.add_argument("--model", default=str(ROOT / "models" / "map_mlp.xml"))
    parser.add_argument("--info", default=str(ROOT / "models" / "map_mlp_info.json"))
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    image = imread_unicode(image_path)
    if image is None:
        raise RuntimeError(f"failed to read image: {image_path}")

    clf = OpenCVMLPClassifier(Path(args.model), Path(args.info))
    pairs = clf.predict_proba(image)
    for rank, (label, prob) in enumerate(pairs[: max(1, args.top)], 1):
        print(f"{rank}. {label} {prob:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
