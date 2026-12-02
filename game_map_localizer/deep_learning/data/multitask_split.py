from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path


def sample_group(sample_id: str) -> str:
    match = re.match(r"(\d{8})_\d+_\d+_(map_\d+_\w+)", sample_id)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    parts = sample_id.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else sample_id


def assign_folds(sample_ids: list[str], folds: int = 5, seed: int = 20260831) -> dict[str, int]:
    groups = sorted({sample_group(sid) for sid in sample_ids})
    group_fold: dict[str, int] = {}
    loads = [0 for _ in range(folds)]
    grouped_ids = {group: [sid for sid in sample_ids if sample_group(sid) == group] for group in groups}
    ordered = sorted(
        groups,
        key=lambda g: hashlib.sha1(f"{seed}:{g}".encode("utf-8")).hexdigest(),
    )
    for group in ordered:
        fold = min(range(folds), key=lambda i: loads[i])
        group_fold[group] = fold
        loads[fold] += len(grouped_ids[group])
    return {sid: group_fold[sample_group(sid)] for sid in sample_ids}


def read_manifest(path: Path) -> list[str]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return [row["sample_id"] for row in csv.DictReader(f) if row.get("status") == "ok"]


def write_assignments(sample_ids: list[str], assignments: dict[str, int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "group", "fold"])
        writer.writeheader()
        for sid in sorted(sample_ids):
            writer.writerow({"sample_id": sid, "group": sample_group(sid), "fold": assignments[sid]})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create grouped folds for multitask fog/background training.")
    parser.add_argument("--manifest", default="D:/IVH/python-opencv-16-1-16-16/game_map_localizer/reports/multitask_dataset_manifest.csv")
    parser.add_argument("--output", default="D:/IVH/python-opencv-16-1-16-16/game_map_localizer/reports/multitask_fold_assignments.csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260831)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sample_ids = read_manifest(Path(args.manifest))
    assignments = assign_folds(sample_ids, args.folds, args.seed)
    write_assignments(sample_ids, assignments, Path(args.output))
    print(f"Wrote {len(assignments)} fold assignments to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
