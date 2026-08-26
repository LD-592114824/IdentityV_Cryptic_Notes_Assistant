from __future__ import annotations

import argparse
import json
from pathlib import Path


def relabel_latest_batch(
    root: Path,
    manifest_path: Path,
    *,
    source_label: str,
    target_label: str,
    count: int,
) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    samples = payload.get("samples")
    labels = payload.get("labels")
    if not isinstance(samples, list) or not isinstance(labels, list):
        raise RuntimeError("manifest must contain list fields: labels and samples")
    if count <= 0 or len(samples) < count:
        raise RuntimeError(f"invalid batch count {count} for {len(samples)} samples")
    batch = samples[-count:]
    if any(item.get("map_id") != source_label for item in batch):
        raise RuntimeError(f"latest {count} samples are not all labelled {source_label}")
    if target_label in labels or any(item.get("map_id") == target_label for item in samples[:-count]):
        raise RuntimeError(f"target label already exists: {target_label}")

    moves: list[tuple[Path, Path]] = []
    for item in batch:
        sample_id = str(item.get("sample_id", ""))
        relative_image = Path(str(item.get("image", "")))
        if not sample_id.startswith(f"{source_label}_") or not relative_image.name.startswith(f"{source_label}_"):
            raise RuntimeError(f"sample naming does not match {source_label}: {sample_id}")
        source_path = root / relative_image
        target_name = relative_image.name.replace(f"{source_label}_", f"{target_label}_", 1)
        target_path = source_path.with_name(target_name)
        if not source_path.is_file():
            raise RuntimeError(f"missing source image: {source_path}")
        if target_path.exists():
            raise RuntimeError(f"target image already exists: {target_path}")
        moves.append((source_path, target_path))

    completed: list[tuple[Path, Path]] = []
    try:
        for source_path, target_path in moves:
            source_path.rename(target_path)
            completed.append((source_path, target_path))
        for item, (_source_path, target_path) in zip(batch, moves):
            item["sample_id"] = str(item["sample_id"]).replace(f"{source_label}_", f"{target_label}_", 1)
            item["map_id"] = target_label
            item["map_name"] = f"噩梦模式布局 {int(target_label.rsplit('_', 1)[1]):02d}"
            item["image"] = target_path.relative_to(root).as_posix()
        labels.append(target_label)
        temporary_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(manifest_path)
    except Exception:
        for source_path, target_path in reversed(completed):
            if target_path.exists() and not source_path.exists():
                target_path.rename(source_path)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Relabel the latest contiguous profile sample batch.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", type=Path, default=Path("config/nightmare_screenshot_samples.json"))
    parser.add_argument("--source-label", required=True)
    parser.add_argument("--target-label", required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else root / args.manifest
    relabel_latest_batch(
        root,
        manifest_path,
        source_label=args.source_label,
        target_label=args.target_label,
        count=args.count,
    )
    print(f"Relabelled latest {args.count} samples: {args.source_label} -> {args.target_label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
