from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import deque
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_learning.tools.convert_annotations_to_multitask import (
    AnnotationArrays,
    _annotation_artifact_paths,
    _file_sha256,
    _first_existing,
    _load_completed_sample_ids,
    _load_mask_from_sources,
    _load_original_sample_ids,
    _sample_identity,
    load_annotation_arrays,
    load_roi,
    resolve_roi_path,
)

IGNORE = 255
SEM_BG = 0
SEM_STRUCTURE = 1
VIS_CLEAR = 0
VIS_TRANSITION = 1
VIS_FOG = 2


def _binary(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.zeros(shape, dtype=np.uint8)
    if mask.shape[:2] != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8) * 255


def _load_optional_valid_mask(annotation_root: Path, sample_roots: list[Path], sample_id: str, shape: tuple[int, int]) -> np.ndarray:
    candidates = [
        annotation_root / "masks" / "valid" / f"{sample_id}.png",
        annotation_root / "masks" / f"{sample_id}_valid_mask.png",
    ]
    for root in sample_roots:
        folder = root / sample_id
        candidates.extend([folder / "valid_mask.png", folder / "valid.png"])
    valid = _first_existing(candidates)
    if valid is None:
        return np.full(shape, 255, dtype=np.uint8)
    img = cv2.imread(str(valid), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.full(shape, 255, dtype=np.uint8)
    return _binary(img, shape)


def _load_optional_ignore_mask(annotation_root: Path, sample_roots: list[Path], sample_id: str, shape: tuple[int, int]) -> np.ndarray:
    mask = _load_mask_from_sources(annotation_root, sample_roots, sample_id, ["ignore", "ignore_mask"], shape)
    return _binary(mask, shape)


def build_rgb_only_multitask_labels(
    arrays: AnnotationArrays,
    valid_roi_mask: np.ndarray | None = None,
    ignore_mask: np.ndarray | None = None,
    transition_weight: int = 180,
    auto_repaired_transition_weight: int = 160,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    shape = arrays.label.shape
    valid = _binary(valid_roi_mask, shape) > 0 if valid_roi_mask is not None else np.ones(shape, dtype=bool)
    ignore = (_binary(ignore_mask, shape) > 0) | (arrays.auto_erase > 0)

    manual_bg = (arrays.manual_bg > 0) & valid & ~ignore
    manual_fog = (arrays.manual_fog > 0) & valid & ~ignore
    transition = (arrays.transition > 0) & valid & ~ignore

    # Later classes win in the few pixels where old scribbles overlap.
    manual_bg &= ~(manual_fog | transition)
    manual_fog &= ~transition

    painted_or_ignored = manual_bg | manual_fog | transition | ignore | ~valid
    clean_unpainted_valid = ~painted_or_ignored

    semantic = np.full(shape, IGNORE, dtype=np.uint8)
    semantic_weight = np.zeros(shape, dtype=np.uint8)
    visibility = np.full(shape, IGNORE, dtype=np.uint8)
    visibility_weight = np.zeros(shape, dtype=np.uint8)

    semantic[manual_bg] = SEM_BG
    semantic_weight[manual_bg] = 255
    visibility[manual_bg] = VIS_CLEAR
    visibility_weight[manual_bg] = 255

    semantic[transition] = SEM_BG
    semantic_weight[transition] = np.uint8(np.clip(transition_weight, 0, 255))

    semantic[manual_fog] = SEM_BG
    semantic_weight[manual_fog] = 255

    semantic[clean_unpainted_valid] = SEM_STRUCTURE
    semantic_weight[clean_unpainted_valid] = 255
    visibility[clean_unpainted_valid] = VIS_CLEAR
    visibility_weight[clean_unpainted_valid] = 255

    visibility[transition] = VIS_TRANSITION
    visibility_weight[transition] = np.uint8(np.clip(transition_weight, 0, 255))

    visibility[manual_fog] = VIS_FOG
    visibility_weight[manual_fog] = 255

    structure_mask = clean_unpainted_valid.astype(np.uint8) * 255
    known_bg = (manual_bg & (visibility == VIS_CLEAR)).astype(np.uint8) * 255
    audit = {
        "pixels": int(shape[0] * shape[1]),
        "valid_roi_pixels": int(valid.sum()),
        "ignore_pixels": int(ignore.sum()),
        "manual_bg_pixels": int(manual_bg.sum()),
        "manual_fog_pixels": int(manual_fog.sum()),
        "transition_pixels": int(transition.sum()),
        "auto_erase_pixels": int(np.count_nonzero(arrays.auto_erase)),
        "auto_repaired_transition_pixels": int(0),
        "clean_unpainted_valid_pixels": int(clean_unpainted_valid.sum()),
        "background_pixels": int((manual_bg | manual_fog | transition).sum()),
        "structure_pixels": int(clean_unpainted_valid.sum()),
        "fog_pixels": int(manual_fog.sum()),
        "semantic_supervised_pixels": int((semantic_weight > 0).sum()),
        "visibility_supervised_pixels": int((visibility_weight > 0).sum()),
        "known_bg_pixels": int(np.count_nonzero(known_bg)),
    }
    return semantic, semantic_weight, visibility, visibility_weight, structure_mask, audit


def _colorize_semantic(label: np.ndarray, weight: np.ndarray) -> np.ndarray:
    out = np.zeros((*label.shape, 3), dtype=np.uint8)
    valid = weight > 0
    out[(label == SEM_BG) & valid] = (185, 65, 185)
    out[(label == SEM_STRUCTURE) & valid] = (35, 165, 215)
    return out


def _colorize_visibility(label: np.ndarray, weight: np.ndarray) -> np.ndarray:
    out = np.zeros((*label.shape, 3), dtype=np.uint8)
    valid = weight > 0
    out[(label == VIS_CLEAR) & valid] = (185, 65, 185)
    out[(label == VIS_TRANSITION) & valid] = (35, 180, 230)
    out[(label == VIS_FOG) & valid] = (45, 185, 45)
    return out


def _write_sanity(path: Path, image: np.ndarray, semantic: np.ndarray, sem_w: np.ndarray, visibility: np.ndarray, vis_w: np.ndarray, structure: np.ndarray) -> None:
    sem_rgb = _colorize_semantic(semantic, sem_w)
    vis_rgb = _colorize_visibility(visibility, vis_w)
    known_bg = (((semantic == SEM_BG) & (visibility == VIS_CLEAR) & (sem_w > 0) & (vis_w > 0)).astype(np.uint8) * 255)
    structure_rgb = cv2.cvtColor(structure, cv2.COLOR_GRAY2BGR)
    known_bg_rgb = cv2.cvtColor(known_bg, cv2.COLOR_GRAY2BGR)
    grid = np.concatenate([image, sem_rgb, structure_rgb, vis_rgb, known_bg_rgb], axis=1)
    max_w = 1800
    if grid.shape[1] > max_w:
        scale = max_w / grid.shape[1]
        grid = cv2.resize(grid, (max_w, max(1, int(grid.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), grid)


def _component_islands(mask: np.ndarray, max_area: int = 4) -> list[dict[str, int | str]]:
    binary = (mask > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    rows: list[dict[str, int | str]] = []
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area > max_area:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        rows.append({"x": x, "y": y, "width": w, "height": h, "area": area, "flag": "REVIEW_CANDIDATE"})
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_audit(path: Path, rows: list[dict[str, object]]) -> None:
    ok = [row for row in rows if row.get("status") == "ok"]
    sums = {key: sum(int(row.get(key, 0) or 0) for row in ok) for key in [
        "background_pixels", "structure_pixels", "fog_pixels", "transition_pixels", "ignore_pixels",
        "clean_unpainted_valid_pixels", "valid_roi_pixels",
    ]}
    valid = max(1, sums["valid_roi_pixels"])
    lines = [
        "# Production V3 RGB-only Dataset Audit",
        "",
        f"- Samples converted: {len(ok)}/{len(rows)}",
        f"- Background pixels: {sums['background_pixels']} ({sums['background_pixels'] / valid:.4f})",
        f"- Structure pixels: {sums['structure_pixels']} ({sums['structure_pixels'] / valid:.4f})",
        f"- Fog pixels: {sums['fog_pixels']} ({sums['fog_pixels'] / valid:.4f})",
        f"- Transition pixels: {sums['transition_pixels']} ({sums['transition_pixels'] / valid:.4f})",
        f"- Ignore pixels: {sums['ignore_pixels']}",
        f"- Clean unpainted valid pixels promoted to Structure: {sums['clean_unpainted_valid_pixels']}",
        "",
        "Structure GT is generated from clean unpainted valid ROI pixels only. Room/corridor masks are not used.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_resource_audit(path: Path, sample_count: int) -> None:
    lines = [
        "# Production V3 RGB-only Existing Resource Audit",
        "",
        f"- Completed samples after duplicate archival: {sample_count}",
        "- Reused: annotation metadata/scribbles, existing multitask loss, EMA training loop, group split utilities.",
        "- New V3 path: RGB-only conversion, RGB-only dataset, RGB-only SegFormer model.",
        "- Disabled for V3 GT/input/inference: room_mask, corridor_mask, structure prior, distance transform, structure corruption, structure safety veto.",
        "- Old V1/V2 outputs remain available only as baseline/debug resources.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert(args: argparse.Namespace) -> int:
    annotation_root = Path(args.annotation_root)
    output_root = Path(args.output_root)
    reports_dir = Path(args.reports_dir)
    sample_roots = [Path(p) for p in args.samples_root]
    original_sample_ids = _load_original_sample_ids(args.original_manifest)

    for sub in ("images", "semantic_labels", "semantic_weights", "visibility_labels", "visibility_weights", "masks/structure", "masks/known_bg"):
        (output_root / sub).mkdir(parents=True, exist_ok=True)
    sanity_dir = reports_dir / "data_sanity"
    sanity_dir.mkdir(parents=True, exist_ok=True)

    sample_ids = _load_completed_sample_ids(annotation_root)
    if args.expected_samples is not None and len(sample_ids) != int(args.expected_samples):
        raise RuntimeError(f"Expected {args.expected_samples} completed samples, found {len(sample_ids)} under {annotation_root}")

    rows: list[dict[str, object]] = []
    island_rows: list[dict[str, object]] = []
    sanity_left = int(args.sanity_count)
    for sample_id in sample_ids:
        artifact_paths = _annotation_artifact_paths(annotation_root, sample_id)
        image_path = resolve_roi_path(annotation_root, sample_roots, sample_id)
        row: dict[str, object] = {
            "sample_id": sample_id,
            "image_path": str(image_path or ""),
            "annotation_path": str(artifact_paths["label"] or ""),
            "metadata_path": str(artifact_paths["metadata"] or ""),
            "annotation_batch": "repaired_old88" if sample_id in original_sample_ids else "new_samples",
            "image_hash": _file_sha256(image_path),
            "annotation_hash": _file_sha256(artifact_paths["label"]),
            **_sample_identity(sample_id),
        }
        try:
            arrays = load_annotation_arrays(annotation_root, sample_id)
            image = load_roi(annotation_root, sample_roots, sample_id, arrays.label.shape)[0]
            valid = _load_optional_valid_mask(annotation_root, sample_roots, sample_id, arrays.label.shape)
            ignore = _load_optional_ignore_mask(annotation_root, sample_roots, sample_id, arrays.label.shape)
            semantic, sem_w, visibility, vis_w, structure, audit = build_rgb_only_multitask_labels(
                arrays,
                valid,
                ignore,
                args.transition_weight,
                args.auto_repaired_transition_weight,
            )

            cv2.imwrite(str(output_root / "images" / f"{sample_id}.png"), image)
            cv2.imwrite(str(output_root / "semantic_labels" / f"{sample_id}.png"), semantic)
            cv2.imwrite(str(output_root / "semantic_weights" / f"{sample_id}.png"), sem_w)
            cv2.imwrite(str(output_root / "visibility_labels" / f"{sample_id}.png"), visibility)
            cv2.imwrite(str(output_root / "visibility_weights" / f"{sample_id}.png"), vis_w)
            cv2.imwrite(str(output_root / "masks" / "structure" / f"{sample_id}.png"), structure)
            known_bg = (((semantic == SEM_BG) & (visibility == VIS_CLEAR) & (sem_w > 0) & (vis_w > 0)).astype(np.uint8) * 255)
            cv2.imwrite(str(output_root / "masks" / "known_bg" / f"{sample_id}.png"), known_bg)

            for island in _component_islands(structure, max_area=4):
                island_rows.append({"sample_id": sample_id, **island})
            if sanity_left > 0:
                _write_sanity(sanity_dir / f"{sample_id}.png", image, semantic, sem_w, visibility, vis_w, structure)
                sanity_left -= 1
            row.update(audit)
            row.update({"status": "ok", "height": arrays.label.shape[0], "width": arrays.label.shape[1]})
        except Exception as exc:
            row.update({"status": "error", "error": str(exc)})
        rows.append(row)

    _write_csv(reports_dir / "dataset_manifest.csv", rows)
    _write_csv(reports_dir / "residual_structure_islands.csv", island_rows, ["sample_id", "x", "y", "width", "height", "area", "flag"])
    _write_audit(reports_dir / "dataset_audit.md", rows)
    _write_resource_audit(reports_dir / "existing_resource_audit.md", sum(row.get("status") == "ok" for row in rows))

    converted = sum(row.get("status") == "ok" for row in rows)
    print(f"Converted {converted}/{len(rows)} samples")
    print(f"Manifest: {reports_dir / 'dataset_manifest.csv'}")
    print(f"Audit: {reports_dir / 'dataset_audit.md'}")
    return 0 if converted == len(rows) else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build RGB-only Production V3 multitask labels from manual annotations.")
    parser.add_argument("--annotation-root", default="D:/IVH/fog_background_annotation_dataset")
    parser.add_argument("--output-root", default="D:/IVH/multitask_dataset_v3_rgb152")
    parser.add_argument("--samples-root", action="append", default=[
        "D:/IVH/fog_background_annotation_precropped_crop_only",
        "D:/IVH/fog_background_annotation_precropped_samples",
    ])
    parser.add_argument("--reports-dir", default=str(ROOT / "reports" / "production_v3_rgb152"))
    parser.add_argument("--transition-weight", type=int, default=180)
    parser.add_argument("--auto-repaired-transition-weight", type=int, default=160)
    parser.add_argument("--sanity-count", type=int, default=16)
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--original-manifest")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(convert(parse_args()))
