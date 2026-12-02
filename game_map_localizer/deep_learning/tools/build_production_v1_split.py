from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists() or yaml is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row.get("status") == "ok"]


def source_group(sample_id: str) -> str:
    match = re.match(r"^(\d{8})_\d{6}_\d+_((?:map|nightmare)_\d+_[A-Za-z0-9]+)$", sample_id)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    return sample_id


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key) or 0.0)
    except ValueError:
        return 0.0


def _group_score(rows: list[dict[str, str]]) -> float:
    score = 0.0
    for row in rows:
        score += min(_float(row, "transition_pixels") / 1000.0, 10.0)
        score += min(_float(row, "fog_inside_structure_prior") / 1000.0, 10.0)
        score += min(_float(row, "bg_overlapping_structure_prior") / 1000.0, 10.0)
        score += 0.25 if "nightmare" in row["sample_id"] else 0.0
    return score


def _select_test_groups(groups: dict[str, list[dict[str, str]]], test_samples: int) -> set[str]:
    items = sorted(
        ((gid, len(rows), _group_score(rows)) for gid, rows in groups.items()),
        key=lambda item: (item[1], item[0]),
    )
    dp: dict[int, tuple[float, tuple[str, ...]]] = {0: (0.0, tuple())}
    for gid, size, score in items:
        for count, (old_score, picked) in list(dp.items())[::-1]:
            new_count = count + size
            if new_count > test_samples:
                continue
            candidate = (old_score + score, picked + (gid,))
            if new_count not in dp or candidate[0] > dp[new_count][0]:
                dp[new_count] = candidate
    if test_samples not in dp:
        raise RuntimeError(f"Could not build an exact {test_samples}-sample group-safe frozen test split.")
    return set(dp[test_samples][1])


def _assign_folds(dev_groups: dict[str, list[dict[str, str]]], folds: int) -> dict[str, int]:
    fold_counts = [0 for _ in range(folds)]
    fold_scores = [0.0 for _ in range(folds)]
    assignments: dict[str, int] = {}
    ordered = sorted(
        dev_groups.items(),
        key=lambda item: (len(item[1]), _group_score(item[1]), item[0]),
        reverse=True,
    )
    for gid, rows in ordered:
        target = min(range(folds), key=lambda f: (fold_counts[f], fold_scores[f], f))
        assignments[gid] = target
        fold_counts[target] += len(rows)
        fold_scores[target] += _group_score(rows)
    return assignments


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_split(args: argparse.Namespace) -> int:
    cfg = _load_yaml(Path(args.config)) if args.config else {}
    dataset_cfg = cfg.get("dataset", {})
    manifest = Path(args.manifest or Path(dataset_cfg.get("reports_dir", ROOT / "reports")) / "dataset_manifest.csv")
    output_dir = Path(args.output_dir or dataset_cfg.get("reports_dir", ROOT / "reports" / "production_v1_88"))
    folds = int(args.folds or dataset_cfg.get("folds", 5))
    test_samples = int(args.test_samples or dataset_cfg.get("test_samples", 16))

    rows = _read_rows(manifest)
    if len(rows) != int(args.expected_samples):
        raise RuntimeError(f"Expected {args.expected_samples} ok samples, found {len(rows)} in {manifest}")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[source_group(row["sample_id"])].append(row)

    test_groups = _select_test_groups(grouped, test_samples)
    dev_groups = {gid: grows for gid, grows in grouped.items() if gid not in test_groups}
    fold_by_group = _assign_folds(dev_groups, folds)

    split_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        gid = source_group(row["sample_id"])
        split = "test" if gid in test_groups else "development"
        split_rows.append({"sample_id": row["sample_id"], "source_group": gid, "split": split})
        if split == "development":
            fold_rows.append({"sample_id": row["sample_id"], "source_group": gid, "fold": fold_by_group[gid]})

    dev_count = sum(row["split"] == "development" for row in split_rows)
    test_count = sum(row["split"] == "test" for row in split_rows)
    if dev_count + test_count != len(rows) or test_count != test_samples:
        raise RuntimeError("Invalid split counts generated.")

    _write_csv(output_dir / "development_test_split.csv", split_rows, ["sample_id", "source_group", "split"])
    _write_csv(output_dir / "fold_assignments.csv", fold_rows, ["sample_id", "source_group", "fold"])

    fold_counts = defaultdict(int)
    for row in fold_rows:
        fold_counts[int(row["fold"])] += 1
    composition = [
        "# Production V1 Frozen Test Composition",
        "",
        f"- Total ok samples: {len(rows)}",
        f"- Development samples: {dev_count}",
        f"- Frozen test samples: {test_count}",
        f"- Source groups: {len(grouped)}",
        f"- Test source groups: {len(test_groups)}",
        "",
        "## Development Fold Counts",
        "",
    ]
    for fold in range(folds):
        composition.append(f"- Fold {fold}: {fold_counts[fold]} samples")
    composition.extend(["", "## Frozen Test Groups", ""])
    for gid in sorted(test_groups):
        composition.append(f"- {gid}: {len(grouped[gid])} samples")
    (output_dir / "test_set_composition.md").write_text("\n".join(composition) + "\n", encoding="utf-8")

    print(f"Wrote split: {output_dir / 'development_test_split.csv'}")
    print(f"Wrote folds: {output_dir / 'fold_assignments.csv'}")
    print(f"Development/Test: {dev_count}/{test_count}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build group-safe Production V1 72/16 split and 5-fold assignments.")
    parser.add_argument("--config", default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_multitask_5ch_production_v1_88.yaml"))
    parser.add_argument("--manifest")
    parser.add_argument("--output-dir")
    parser.add_argument("--folds", type=int)
    parser.add_argument("--test-samples", type=int)
    parser.add_argument("--expected-samples", type=int, default=88)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(build_split(parse_args()))
