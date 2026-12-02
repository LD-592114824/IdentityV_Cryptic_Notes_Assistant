from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RGB-only pilot-like production multitask SegFormer training.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_rgb_multitask_production_v3_pilotlike_152.yaml"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", default="all")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "production_v3_rgb152_pilotlike"))
    args = parser.parse_args(argv)

    cmd = [
        sys.executable,
        str(ROOT / "deep_learning" / "train_multitask_rgb_cv.py"),
        "--config",
        args.config,
        "--fold",
        args.fold,
        "--seed",
        str(args.seed),
        "--num-workers",
        str(args.num_workers),
        "--output-dir",
        args.output_dir,
    ]
    if args.epochs:
        cmd.extend(["--epochs", str(args.epochs)])
    if args.device:
        cmd.extend(["--device", args.device])
    if args.limit_samples:
        cmd.extend(["--limit-samples", str(args.limit_samples)])
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
