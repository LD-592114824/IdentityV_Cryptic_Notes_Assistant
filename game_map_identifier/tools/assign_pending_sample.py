from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_project_config
from src.utils import ensure_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Assign a pending screenshot sample to a confirmed map id.")
    parser.add_argument("sample_id", help="Pending sample id, for example pending_20260625_180000_000")
    parser.add_argument("map_id", help="Target map id, for example map_15")
    parser.add_argument("--note", default="", help="Optional note saved with the assigned sample")
    args = parser.parse_args()

    project = load_project_config(ROOT)
    if args.map_id not in project.maps:
        print(f"unknown map_id: {args.map_id}", file=sys.stderr)
        return 2

    pending_path = ROOT / "config" / "pending_samples.json"
    sample_path = ROOT / "config" / "screenshot_samples.json"
    if not pending_path.exists():
        print("no pending_samples.json", file=sys.stderr)
        return 2

    with pending_path.open("r", encoding="utf-8") as f:
        pending_manifest = json.load(f)
    pending_items = pending_manifest.get("pending_samples", [])
    selected = None
    remaining = []
    for item in pending_items:
        if item.get("sample_id") == args.sample_id:
            selected = item
        else:
            remaining.append(item)
    if selected is None:
        print(f"pending sample not found: {args.sample_id}", file=sys.stderr)
        return 2

    src = ROOT / selected["image"]
    if not src.exists():
        print(f"pending image missing: {src}", file=sys.stderr)
        return 2

    target_dir = ensure_dir(ROOT / "assets" / "samples" / "game_roi")
    new_sample_id = f"{args.map_id}_{args.sample_id.removeprefix('pending_')}"
    dst = target_dir / f"{new_sample_id}.png"
    shutil.copy2(src, dst)

    if sample_path.exists():
        with sample_path.open("r", encoding="utf-8") as f:
            sample_manifest = json.load(f)
        if not isinstance(sample_manifest, dict):
            sample_manifest = {"version": 1, "samples": []}
    else:
        sample_manifest = {"version": 1, "samples": []}
    if not isinstance(sample_manifest.get("samples"), list):
        sample_manifest["samples"] = []

    sample_manifest["samples"].append(
        {
            "sample_id": new_sample_id,
            "map_id": args.map_id,
            "map_name": project.maps[args.map_id].name,
            "image": dst.relative_to(ROOT).as_posix(),
            "created_at": selected.get("created_at", ""),
            "note": args.note or selected.get("note", ""),
            "roi_version": selected.get("roi_version", "legacy"),
            "source_pending_sample_id": args.sample_id,
        }
    )
    with sample_path.open("w", encoding="utf-8") as f:
        json.dump(sample_manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")

    selected["status"] = "assigned"
    selected["assigned_map_id"] = args.map_id
    selected["assigned_sample_id"] = new_sample_id
    assigned = pending_manifest.get("assigned_samples", [])
    if not isinstance(assigned, list):
        assigned = []
    assigned.append(selected)
    pending_manifest["pending_samples"] = remaining
    pending_manifest["assigned_samples"] = assigned
    with pending_path.open("w", encoding="utf-8") as f:
        json.dump(pending_manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"assigned {args.sample_id} -> {args.map_id} as {new_sample_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
