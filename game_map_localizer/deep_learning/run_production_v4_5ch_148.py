from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Production V4 5ch CV training on 148 samples.")
    parser.add_argument("--config", default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_multitask_5ch_production_v4_148.yaml"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 3407, 2026])
    parser.add_argument("--fold", default="all")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "production_v4_5ch_148"))
    args = parser.parse_args(argv)

    for seed in args.seeds:
        cmd = [
            sys.executable,
            str(ROOT / "deep_learning" / "train_multitask_cv.py"),
            "--config",
            args.config,
            "--fold",
            args.fold,
            "--seed",
            str(seed),
            "--num-workers",
            str(args.num_workers),
            "--output-dir",
            args.output_dir,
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
