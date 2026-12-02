from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METRICS = [
    ("Structure Recall", ("semantic", "structure_recall")),
    ("Structure IoU", ("semantic", "structure_iou")),
    ("Fog Recall", ("visibility", "fog_recall")),
    ("Fog -> Clear FPR", ("derived", "fog_to_clear_fpr_at_0_5")),
    ("Transition Recall", ("visibility", "transition_recall")),
    ("Transition F1", ("visibility", "transition_f1")),
    ("Structure -> KnownBG FPR", ("selected", "structure_to_known_bg_fpr")),
    ("Fog -> KnownBG FPR", ("selected", "fog_to_known_bg_fpr")),
    ("Transition -> KnownBG FPR", ("selected", "transition_to_known_bg_fpr")),
    ("KnownBG Precision", ("selected", "known_bg_precision")),
    ("KnownBG Recall", ("selected", "known_bg_recall")),
]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _selected(summary: dict) -> dict:
    candidates = [x for x in (summary.get("selected_dual"), summary.get("selected_joint")) if x]
    if not candidates:
        return {}
    return max(candidates, key=lambda row: row.get("known_bg_recall", 0.0))


def _per_image_mean(path: Path, key: str) -> float:
    if not path.is_file():
        return float("nan")
    with path.open("r", newline="", encoding="utf-8") as f:
        values = [float(row[key]) for row in csv.DictReader(f) if row.get(key) not in ("", None)]
    return sum(values) / max(len(values), 1)


def _value(summary: dict, per_image_csv: Path, metric_path: tuple[str, str]) -> float:
    section, key = metric_path
    if section == "selected":
        return float(_selected(summary).get(key, 0.0))
    if section == "derived":
        return _per_image_mean(per_image_csv, key)
    return float(summary.get(section, {}).get(key, 0.0))


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare V3-R0 and V3-R1 corrected KnownBG risk summaries.")
    parser.add_argument("--left-label", default="V3-R0")
    parser.add_argument("--right-label", default="V3-R1")
    parser.add_argument("--r0-summary", required=True)
    parser.add_argument("--r1-summary", required=True)
    parser.add_argument("--r0-per-image", required=True)
    parser.add_argument("--r1-per-image", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    r0 = _load(Path(args.r0_summary))
    r1 = _load(Path(args.r1_summary))
    rows = []
    for name, path in METRICS:
        rows.append(
            {
                "metric": name,
                "v3_r0": _value(r0, Path(args.r0_per_image), path),
                "v3_r1": _value(r1, Path(args.r1_per_image), path),
            }
        )

    r0_structure_recall = _value(r0, Path(args.r0_per_image), ("semantic", "structure_recall"))
    r1_structure_recall = _value(r1, Path(args.r1_per_image), ("semantic", "structure_recall"))
    r0_known_recall = _value(r0, Path(args.r0_per_image), ("selected", "known_bg_recall"))
    r1_known_recall = _value(r1, Path(args.r1_per_image), ("selected", "known_bg_recall"))
    r1_gate = bool(
        r1.get("gate_pass", False)
        and (r0_structure_recall - r1_structure_recall) < 0.01
        and r1_known_recall >= r0_known_recall * 0.75
    )

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "v3_r0", "v3_r1"])
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"# {args.left_label} vs {args.right_label} corrected KnownBG risk",
        "",
        f"| Metric | {args.left_label} | {args.right_label} |",
        "|---|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['metric']} | {row['v3_r0']:.6f} | {row['v3_r1']:.6f} |")
    lines.extend(
        [
            "",
            f"- {args.left_label} risk gate pass: {r0.get('gate_pass')}",
            f"- {args.right_label} risk gate pass: {r1.get('gate_pass')}",
            f"- Structure Recall delta ({args.right_label}-{args.left_label}): {r1_structure_recall - r0_structure_recall:.6f}",
            f"- KnownBG Recall ratio ({args.right_label}/{args.left_label}): {r1_known_recall / max(r0_known_recall, 1e-12):.6f}",
            f"- {args.right_label} full gate pass: {r1_gate}",
        ]
    )
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_csv} and {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
