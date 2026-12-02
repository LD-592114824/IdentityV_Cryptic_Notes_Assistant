"""Entry point for the SegFormer pilot; fails clearly until PyTorch stack is installed."""
from __future__ import annotations
import importlib.util
import sys


def main() -> int:
    missing = [name for name in ("torch", "torchvision", "transformers", "sklearn") if importlib.util.find_spec(name) is None]
    if missing:
        print("Missing training dependencies: " + ", ".join(missing), file=sys.stderr)
        print("Install with: python -m pip install -r deep_learning/requirements-pilot.txt", file=sys.stderr)
        return 2
    print("Training implementation scaffold is ready; install dependencies and run train_cv.py.")
    return 0


if __name__ == "__main__": raise SystemExit(main())
