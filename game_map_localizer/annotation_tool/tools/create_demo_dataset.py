from __future__ import annotations

import argparse
from pathlib import Path
import shutil


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    args = parser.parse_args()
    sample_id = args.sample_dir.name
    directories = ["images", "labels", "weights", "probabilities", "metadata",
                   "masks/structure", "masks/ignore", "previews", "autosave", "logs"]
    for name in directories:
        (args.dataset_root / name).mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.sample_dir / "roi.png", args.dataset_root / "images" / f"{sample_id}.png")
    shutil.copy2(args.sample_dir / "map_mask.png", args.dataset_root / "masks" / "structure" / f"{sample_id}.png")
    shutil.copy2(args.sample_dir / "ignore_mask.png", args.dataset_root / "masks" / "ignore" / f"{sample_id}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
