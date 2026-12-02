from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_learning.tools.convert_annotations_to_multitask import (
    _file_sha256,
    _load_completed_sample_ids,
    load_annotation_arrays,
    load_roi,
    resolve_roi_path,
)
from deep_learning.tools.convert_annotations_to_rgb_multitask_v3 import (
    SEM_BG,
    SEM_STRUCTURE,
    _load_optional_ignore_mask,
    _load_optional_valid_mask,
    build_rgb_only_multitask_labels,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract BG-to-unpainted-structure edge truth from completed V7 annotations."
    )
    parser.add_argument(
        "--annotation-root",
        type=Path,
        default=Path(r"D:\IVH\fog_background_annotation_dataset"),
    )
    parser.add_argument(
        "--samples-root",
        type=Path,
        action="append",
        default=None,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(r"D:\IVH\v7_completed_edge_truth_148"),
    )
    parser.add_argument("--band-radius", type=int, default=2)
    parser.add_argument("--soft-radius", type=float, default=4.0)
    parser.add_argument(
        "--dedupe-by-roi-hash",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def _ensure_dirs(root: Path) -> dict[str, Path]:
    names = (
        "images",
        "bg_masks",
        "structure_masks",
        "edge_contact",
        "edge_band",
        "edge_soft",
        "edge_weights",
        "previews",
    )
    paths = {name: root / name for name in names}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _choose_unique_completed_ids(
    annotation_root: Path,
    sample_roots: list[Path],
    dedupe_by_roi_hash: bool,
) -> tuple[list[str], list[dict[str, str]]]:
    completed_ids = _load_completed_sample_ids(annotation_root)
    if not dedupe_by_roi_hash:
        return completed_ids, []

    groups: dict[str, list[str]] = {}
    missing: list[dict[str, str]] = []
    for sample_id in completed_ids:
        roi_path = resolve_roi_path(annotation_root, sample_roots, sample_id)
        digest = _file_sha256(roi_path)
        if not digest:
            missing.append({"sample_id": sample_id, "reason": "missing_roi"})
            digest = f"missing:{sample_id}"
        groups.setdefault(digest, []).append(sample_id)

    selected: list[str] = []
    duplicates: list[dict[str, str]] = []
    for digest, ids in groups.items():
        keep = sorted(ids)[-1]
        selected.append(keep)
        for sample_id in sorted(ids):
            if sample_id != keep:
                duplicates.append({"sample_id": sample_id, "kept_sample_id": keep, "roi_sha256": digest})
    selected.sort()
    return selected, duplicates + missing


def _edge_masks(bg: np.ndarray, structure: np.ndarray, band_radius: int, soft_radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kernel = np.ones((3, 3), dtype=np.uint8)
    bg_u8 = bg.astype(np.uint8)
    structure_u8 = structure.astype(np.uint8)
    bg_side = bg & (cv2.dilate(structure_u8, kernel, iterations=1) > 0)
    structure_side = structure & (cv2.dilate(bg_u8, kernel, iterations=1) > 0)
    contact = (bg_side | structure_side).astype(np.uint8) * 255

    if band_radius > 0 and cv2.countNonZero(contact) > 0:
        size = band_radius * 2 + 1
        band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        band = cv2.dilate(contact, band_kernel, iterations=1)
    else:
        band = contact.copy()
    valid_known = (bg | structure).astype(np.uint8) * 255
    band = cv2.bitwise_and(band, valid_known)

    if cv2.countNonZero(contact) == 0:
        soft = np.zeros(contact.shape, dtype=np.uint8)
    else:
        outside = (contact == 0).astype(np.uint8)
        distance = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
        soft_f = np.clip(1.0 - distance / max(1e-6, float(soft_radius)), 0.0, 1.0)
        soft = np.rint(soft_f * 255.0).astype(np.uint8)
        soft = cv2.bitwise_and(soft, valid_known)
    return contact, band, soft


def _preview(image: np.ndarray, bg: np.ndarray, structure: np.ndarray, contact: np.ndarray, band: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    overlay[bg] = (overlay[bg].astype(np.float32) * 0.45 + np.array([0, 0, 255]) * 0.55).astype(np.uint8)
    overlay[structure] = (
        overlay[structure].astype(np.float32) * 0.45 + np.array([255, 180, 40]) * 0.55
    ).astype(np.uint8)
    band_bool = band > 0
    overlay[band_bool] = (
        overlay[band_bool].astype(np.float32) * 0.25 + np.array([0, 180, 255]) * 0.75
    ).astype(np.uint8)
    contact_bool = contact > 0
    overlay[contact_bool] = (0, 255, 0)

    bg_rgb = cv2.cvtColor(bg.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    structure_rgb = cv2.cvtColor(structure.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    edge_rgb = np.zeros_like(image)
    edge_rgb[band_bool] = (0, 180, 255)
    edge_rgb[contact_bool] = (0, 255, 0)
    grid = np.concatenate([image, overlay, bg_rgb, structure_rgb, edge_rgb], axis=1)
    max_width = 2200
    if grid.shape[1] > max_width:
        scale = max_width / grid.shape[1]
        grid = cv2.resize(
            grid,
            (max_width, max(1, int(round(grid.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return grid


def extract_edges(args: argparse.Namespace) -> int:
    annotation_root = args.annotation_root
    sample_roots = [Path(path) for path in (args.samples_root or [Path(r"D:\IVH\fog_background_annotation_precropped_crop_only")])]
    output_root = args.output_root
    paths = _ensure_dirs(output_root)
    selected_ids, duplicate_rows = _choose_unique_completed_ids(
        annotation_root,
        sample_roots,
        bool(args.dedupe_by_roi_hash),
    )

    rows: list[dict[str, object]] = []
    for sample_id in selected_ids:
        arrays = load_annotation_arrays(annotation_root, sample_id)
        shape = arrays.label.shape
        image, _tried = load_roi(annotation_root, sample_roots, sample_id, shape)
        roi_path = resolve_roi_path(annotation_root, sample_roots, sample_id)
        valid_roi_mask = _load_optional_valid_mask(annotation_root, sample_roots, sample_id, shape)
        ignore_mask = _load_optional_ignore_mask(annotation_root, sample_roots, sample_id, shape)
        semantic, semantic_weight, _visibility, _visibility_weight, structure_mask, audit = (
            build_rgb_only_multitask_labels(
                arrays,
                valid_roi_mask=valid_roi_mask,
                ignore_mask=ignore_mask,
            )
        )
        supervised = semantic_weight > 0
        bg = (semantic == SEM_BG) & supervised
        structure = (semantic == SEM_STRUCTURE) & supervised & (structure_mask > 0)

        contact, band, soft = _edge_masks(bg, structure, int(args.band_radius), float(args.soft_radius))
        edge_weight = ((bg | structure).astype(np.uint8) * 255)

        cv2.imwrite(str(paths["images"] / f"{sample_id}.png"), image)
        cv2.imwrite(str(paths["bg_masks"] / f"{sample_id}.png"), bg.astype(np.uint8) * 255)
        cv2.imwrite(str(paths["structure_masks"] / f"{sample_id}.png"), structure.astype(np.uint8) * 255)
        cv2.imwrite(str(paths["edge_contact"] / f"{sample_id}.png"), contact)
        cv2.imwrite(str(paths["edge_band"] / f"{sample_id}.png"), band)
        cv2.imwrite(str(paths["edge_soft"] / f"{sample_id}.png"), soft)
        cv2.imwrite(str(paths["edge_weights"] / f"{sample_id}.png"), edge_weight)
        cv2.imwrite(str(paths["previews"] / f"{sample_id}.png"), _preview(image, bg, structure, contact, band))

        rows.append(
            {
                "sample_id": sample_id,
                "roi_sha256": _file_sha256(roi_path),
                "height": int(shape[0]),
                "width": int(shape[1]),
                "bg_pixels": int(bg.sum()),
                "structure_pixels": int(structure.sum()),
                "manual_bg_pixels": int(audit.get("manual_bg_pixels", 0)),
                "manual_fog_pixels": int(audit.get("manual_fog_pixels", 0)),
                "transition_pixels": int(audit.get("transition_pixels", 0)),
                "edge_contact_pixels": int(cv2.countNonZero(contact)),
                "edge_band_pixels": int(cv2.countNonZero(band)),
                "edge_soft_nonzero_pixels": int(cv2.countNonZero(soft)),
                "edge_weight_pixels": int(cv2.countNonZero(edge_weight)),
            }
        )

    with (output_root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["sample_id"])
        writer.writeheader()
        writer.writerows(rows)

    with (output_root / "dedupe_report.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["sample_id", "kept_sample_id", "roi_sha256", "reason"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in duplicate_rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})

    summary = {
        "annotation_root": str(annotation_root),
        "sample_roots": [str(path) for path in sample_roots],
        "output_root": str(output_root),
        "completed_unique_samples": len(rows),
        "dedupe_rows": len(duplicate_rows),
        "band_radius": int(args.band_radius),
        "soft_radius": float(args.soft_radius),
        "total_bg_pixels": int(sum(int(row["bg_pixels"]) for row in rows)),
        "total_structure_pixels": int(sum(int(row["structure_pixels"]) for row in rows)),
        "total_edge_contact_pixels": int(sum(int(row["edge_contact_pixels"]) for row in rows)),
        "total_edge_band_pixels": int(sum(int(row["edge_band_pixels"]) for row in rows)),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    return extract_edges(_parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
