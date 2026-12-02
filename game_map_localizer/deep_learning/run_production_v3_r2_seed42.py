from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run V3-R2 seed42 five-fold fine-tuning from V3-R1 EMA checkpoints.")
    parser.add_argument("--config", default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_rgb_multitask_production_v3_r2_152.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", default="all")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "production_v3_rgb152_r2"))
    parser.add_argument(
        "--resume-template",
        default=str(ROOT / "runs" / "production_v3_rgb152_r1" / "seed_{seed}" / "fold_{fold}" / "best_ema.pth"),
    )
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
        "--resume-model",
        args.resume_template,
    ]
    if args.epochs:
        cmd.extend(["--epochs", str(args.epochs)])
    if args.device:
        cmd.extend(["--device", args.device])
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
