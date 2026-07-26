from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_groups(path: Path) -> list[tuple[str, str]]:
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    pairs: list[tuple[str, str]] = []
    for group in data.get("groups", []):
        if not isinstance(group, dict):
            continue
        source = str(group.get("structure_map_id", ""))
        layouts = group.get("layouts", [])
        if not source or not isinstance(layouts, list):
            continue
        for layout in layouts:
            target = str(layout)
            if target and target != source:
                pairs.append((source, target))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description="Clone shared side-door samples into derived layout labels.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "config" / "screenshot_samples.json")
    parser.add_argument("--groups", type=Path, default=ROOT / "config" / "side_door_layout_variants.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8-sig") as f:
        manifest = json.load(f)
    samples = manifest.get("samples", []) if isinstance(manifest, dict) else []
    if not isinstance(samples, list):
        raise RuntimeError("samples manifest is invalid")

    pairs = load_groups(args.groups)
    generated_prefix = "shared_structure::"
    source_samples = [item for item in samples if isinstance(item, dict) and not str(item.get("sample_id", "")).startswith(generated_prefix)]
    generated: list[dict] = []
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    for source_map_id, target_map_id in pairs:
        for item in source_samples:
            if str(item.get("map_id", "")) != source_map_id:
                continue
            image = str(item.get("image", ""))
            if not image:
                continue
            source_id = str(item.get("sample_id") or Path(image).stem)
            generated.append(
                {
                    "sample_id": f"{generated_prefix}{target_map_id}::{source_id}",
                    "map_id": target_map_id,
                    "map_name": f"Layout {target_map_id.split('_')[-1]}",
                    "image": image,
                    "created_at": now,
                    "note": f"derived from {source_map_id}; identical side-door structure",
                    "roi_version": item.get("roi_version", "legacy"),
                }
            )

    retained = [item for item in source_samples]
    print(f"source samples: {len(source_samples)}")
    print(f"derived samples: {len(generated)}")
    for source_map_id, target_map_id in pairs:
        count = sum(1 for item in generated if item["map_id"] == target_map_id)
        print(f"  {target_map_id} <- {source_map_id}: {count}")
    if args.dry_run:
        return 0

    manifest["version"] = int(manifest.get("version", 1) or 1)
    manifest["samples"] = retained + generated
    with args.manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"updated manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
