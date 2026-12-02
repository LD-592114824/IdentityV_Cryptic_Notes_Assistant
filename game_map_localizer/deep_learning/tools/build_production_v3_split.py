from __future__ import annotations

import argparse
import csv
import hashlib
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


def source_group(sample_id: str) -> str:
    match = re.match(r"^(\d{8})_\d{6}_\d+_((?:map|nightmare)_\d+_[A-Za-z0-9]+)$", sample_id)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    return sample_id


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row.get("status") == "ok"]


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key) or 0.0)
    except ValueError:
        return 0.0


def _group_score(rows: list[dict[str, str]]) -> float:
    score = 0.0
    for row in rows:
        score += min(_float(row, "transition_pixels") / 1000.0, 10.0)
        score += min(_float(row, "fog_pixels") / 3000.0, 10.0)
        score += min(_float(row, "structure_pixels") / 20000.0, 8.0)
        score += 0.25 if "nightmare" in row["sample_id"] else 0.0
    return score


def _select_test_groups(groups: dict[str, list[dict[str, str]]], test_samples: int) -> set[str]:
    items = sorted(((gid, len(rows), _group_score(rows)) for gid, rows in groups.items()), key=lambda item: (item[1], item[0]))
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
        best = max(dp, key=lambda count: (count <= test_samples, count))
        return set(dp[best][1])
    return set(dp[test_samples][1])


def _assign_folds(dev_groups: dict[str, list[dict[str, str]]], folds: int, seed: int) -> dict[str, int]:
    fold_counts = [0 for _ in range(folds)]
    fold_scores = [0.0 for _ in range(folds)]
    assignments: dict[str, int] = {}
    ordered = sorted(
        dev_groups.items(),
        key=lambda item: (-len(item[1]), -_group_score(item[1]), hashlib.sha1(f"{seed}:{item[0]}".encode("utf-8")).hexdigest()),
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
    data_cfg = cfg.get("data", {})
    manifest = Path(args.manifest or data_cfg.get("manifest", ROOT / "reports" / "production_v3_rgb152" / "dataset_manifest.csv"))
    output_dir = Path(args.output_dir or data_cfg.get("reports_dir", ROOT / "reports" / "production_v3_rgb152"))
    folds = int(args.folds or data_cfg.get("num_folds", 5))
    test_samples = int(args.test_samples or data_cfg.get("frozen_test_samples", 24))
    seed = int(args.seed or data_cfg.get("split_seed", 20260902))

    rows = _read_rows(manifest)
    expected = args.expected_samples or data_cfg.get("expected_total_samples")
    if expected is not None and len(rows) != int(expected):
        raise RuntimeError(f"Expected {expected} ok samples, found {len(rows)} in {manifest}")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[source_group(row["sample_id"])].append(row)

    test_groups = _select_test_groups(grouped, test_samples)
    dev_groups = {gid: grows for gid, grows in grouped.items() if gid not in test_groups}
    fold_by_group = _assign_folds(dev_groups, folds, seed)

    split_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        gid = source_group(row["sample_id"])
        split = "test" if gid in test_groups else "development"
        split_rows.append({"sample_id": row["sample_id"], "source_group": gid, "split": split})
        if split == "development":
            fold_rows.append({"sample_id": row["sample_id"], "source_group": gid, "fold": fold_by_group[gid]})

    _write_csv(output_dir / "development_test_split.csv", split_rows, ["sample_id", "source_group", "split"])
    _write_csv(output_dir / "fold_assignments.csv", fold_rows, ["sample_id", "source_group", "fold"])

    fold_counts = defaultdict(int)
    for row in fold_rows:
        fold_counts[int(row["fold"])] += 1
    lines = [
        "# Production V3 RGB-only Split Composition",
        "",
        f"- Total ok samples: {len(rows)}",
        f"- Development samples: {len(fold_rows)}",
        f"- Frozen test samples: {sum(row['split'] == 'test' for row in split_rows)}",
        f"- Source groups: {len(grouped)}",
        f"- Test source groups: {len(test_groups)}",
        "",
        "## Development Fold Counts",
        "",
    ]
    for fold in range(folds):
        lines.append(f"- Fold {fold}: {fold_counts[fold]} samples")
    lines.extend(["", "## Frozen Test Groups", ""])
    for gid in sorted(test_groups):
        lines.append(f"- {gid}: {len(grouped[gid])} samples")
    (output_dir / "test_set_composition.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote split: {output_dir / 'development_test_split.csv'}")
    print(f"Wrote folds: {output_dir / 'fold_assignments.csv'}")
    print(f"Development/Test: {len(fold_rows)}/{sum(row['split'] == 'test' for row in split_rows)}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build group-safe Production V3 RGB-only split and fold assignments.")
    parser.add_argument("--config", default=str(ROOT / "deep_learning" / "configs" / "segformer_b0_rgb_multitask_production_v3_152.yaml"))
    parser.add_argument("--manifest")
    parser.add_argument("--output-dir")
    parser.add_argument("--folds", type=int)
    parser.add_argument("--test-samples", type=int)
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--seed", type=int)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(build_split(parse_args()))
