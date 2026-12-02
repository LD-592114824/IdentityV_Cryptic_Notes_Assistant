from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

OLD_FOG = 0
OLD_BG = 1
IGNORE = 255

SEM_BG = 0
SEM_STRUCTURE = 1

VIS_CLEAR = 0
VIS_TRANSITION = 1
VIS_FOG = 2


@dataclass(frozen=True)
class AnnotationArrays:
    label: np.ndarray
    weight: np.ndarray
    probability: np.ndarray | None
    manual_fog: np.ndarray
    manual_bg: np.ndarray
    transition: np.ndarray
    auto_fog: np.ndarray
    auto_bg: np.ndarray
    auto_erase: np.ndarray


def _read_gray(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _file_sha256(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resize_nearest(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape[:2] == shape:
        return mask
    return cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def _resize_linear(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if image.shape[:2] == shape:
        return image
    return cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def _binary(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.zeros(shape, dtype=np.uint8)
    return (_resize_nearest(mask, shape) > 0).astype(np.uint8) * 255


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(str(path), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _load_completed_sample_ids(annotation_root: Path) -> list[str]:
    rows: list[tuple[str, float]] = []
    for meta_path in sorted((annotation_root / "metadata").glob("*_meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("status") != "completed":
            continue
        sid = meta_path.name.removesuffix("_meta.json")
        updated = float(meta.get("updated_at") or meta.get("saved_at") or 0.0)
        rows.append((sid, updated))
    rows.sort(key=lambda item: (item[1], item[0]))
    return [sid for sid, _ in rows]


def _zeros_like(label: np.ndarray) -> np.ndarray:
    return np.zeros(label.shape, dtype=np.uint8)


def load_annotation_arrays(annotation_root: Path, sample_id: str) -> AnnotationArrays:
    label_path = _first_existing([
        annotation_root / "labels" / f"{sample_id}_label.png",
        annotation_root / "labels" / f"{sample_id}.png",
    ])
    weight_path = _first_existing([
        annotation_root / "weights" / f"{sample_id}_weight.png",
        annotation_root / "weights" / f"{sample_id}.png",
    ])
    probability_path = _first_existing([
        annotation_root / "probabilities" / f"{sample_id}_probability.npy",
        annotation_root / "probabilities" / f"{sample_id}.npy",
    ])
    label = _read_gray(label_path) if label_path is not None else None
    weight = _read_gray(weight_path) if weight_path is not None else None
    probability = np.load(str(probability_path)) if probability_path is not None and probability_path.exists() else None

    state: dict[str, np.ndarray] = {}
    scribbles_path = annotation_root / "metadata" / f"{sample_id}_scribbles.npz"
    autosave_path = annotation_root / "autosave" / f"{sample_id}_state.npz"
    if scribbles_path.exists():
        state.update(_load_npz(scribbles_path))
    if autosave_path.exists():
        autosave = _load_npz(autosave_path)
        for key in ("label", "weight", "probability"):
            if key not in state and key in autosave:
                state[key] = autosave[key]
        for key in ("manual_fog", "manual_bg", "transition", "auto_fog", "auto_bg", "auto_erase"):
            state.setdefault(key, autosave.get(key, state.get(key)))

    if label is None:
        label = state.get("label")
    if weight is None:
        weight = state.get("weight")
    if probability is None:
        probability = state.get("probability")
    if label is None or weight is None:
        raise RuntimeError(f"Missing label/weight for completed sample: {sample_id}")

    label = label.astype(np.uint8, copy=False)
    weight = _resize_nearest(weight.astype(np.uint8, copy=False), label.shape)

    def state_mask(name: str) -> np.ndarray:
        value = state.get(name)
        if value is None:
            return _zeros_like(label)
        return _binary(value.astype(np.uint8, copy=False), label.shape)

    if probability is not None:
        probability = _resize_linear(probability.astype(np.float32, copy=False), label.shape)

    return AnnotationArrays(
        label=label,
        weight=weight,
        probability=probability,
        manual_fog=state_mask("manual_fog"),
        manual_bg=state_mask("manual_bg"),
        transition=state_mask("transition"),
        auto_fog=state_mask("auto_fog"),
        auto_bg=state_mask("auto_bg"),
        auto_erase=state_mask("auto_erase"),
    )


def _candidate_sample_dirs(annotation_root: Path, sample_roots: Iterable[Path], sample_id: str) -> list[Path]:
    dirs = [annotation_root / "samples" / sample_id]
    dirs.extend(root / sample_id for root in sample_roots)
    return dirs


def resolve_roi_path(annotation_root: Path, sample_roots: list[Path], sample_id: str) -> Path | None:
    candidates = [
        annotation_root / "images" / f"{sample_id}.png",
        annotation_root / "images" / f"{sample_id}.jpg",
    ]
    for folder in _candidate_sample_dirs(annotation_root, sample_roots, sample_id):
        candidates.extend([folder / "roi.png", folder / "original_roi.png", folder / "input_roi.png"])
    return _first_existing(candidates)


def load_roi(annotation_root: Path, sample_roots: list[Path], sample_id: str, target_shape: tuple[int, int]) -> tuple[np.ndarray, list[Path]]:
    candidates = [path for path in [
        annotation_root / "images" / f"{sample_id}.png",
        annotation_root / "images" / f"{sample_id}.jpg",
    ]]
    for folder in _candidate_sample_dirs(annotation_root, sample_roots, sample_id):
        candidates.extend([folder / "roi.png", folder / "original_roi.png", folder / "input_roi.png"])
    tried: list[Path] = []
    for path in candidates:
        tried.append(path)
        if not path.exists():
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        return _resize_linear(image, target_shape), tried
    raise RuntimeError(f"Missing ROI for {sample_id}. Tried: {tried}")


def _annotation_artifact_paths(annotation_root: Path, sample_id: str) -> dict[str, Path | None]:
    return {
        "label": _first_existing([
            annotation_root / "labels" / f"{sample_id}_label.png",
            annotation_root / "labels" / f"{sample_id}.png",
        ]),
        "weight": _first_existing([
            annotation_root / "weights" / f"{sample_id}_weight.png",
            annotation_root / "weights" / f"{sample_id}.png",
        ]),
        "probability": _first_existing([
            annotation_root / "probabilities" / f"{sample_id}_probability.npy",
            annotation_root / "probabilities" / f"{sample_id}.npy",
        ]),
        "metadata": annotation_root / "metadata" / f"{sample_id}_meta.json",
        "scribbles": annotation_root / "metadata" / f"{sample_id}_scribbles.npz",
    }


def _load_original_sample_ids(path: str | None) -> set[str]:
    if not path:
        return set()
    source = Path(path)
    if not source.exists():
        return set()
    with source.open("r", newline="", encoding="utf-8") as f:
        return {row["sample_id"] for row in csv.DictReader(f) if row.get("sample_id")}


def _sample_identity(sample_id: str) -> dict[str, str]:
    match = re.match(r"^(?P<date>\d{8})_(?P<time>\d{6})_(?P<ms>\d+)_(?P<game>(?:map|nightmare)_\d+)_(?P<floor>[A-Za-z0-9]+)$", sample_id)
    if match is None:
        return {
            "source_video": "",
            "session_id": sample_id,
            "game_id": "",
            "recording_id": "",
            "capture_batch": "",
        }
    date = match.group("date")
    game_id = match.group("game")
    return {
        "source_video": f"{date}_{game_id}",
        "session_id": f"{date}_{match.group('time')}_{match.group('ms')}",
        "game_id": game_id,
        "recording_id": date,
        "capture_batch": f"{date}_{game_id}_{match.group('floor')}",
    }


def _load_mask_from_sources(
    annotation_root: Path,
    sample_roots: list[Path],
    sample_id: str,
    names: Iterable[str],
    target_shape: tuple[int, int],
) -> np.ndarray | None:
    candidates: list[Path] = []
    for name in names:
        candidates.append(annotation_root / "masks" / name / f"{sample_id}.png")
        candidates.append(annotation_root / "masks" / f"{sample_id}_{name}.png")
    for folder in _candidate_sample_dirs(annotation_root, sample_roots, sample_id):
        for name in names:
            candidates.append(folder / f"{name}.png")
            candidates.append(folder / f"{name}_mask.png")
    for path in candidates:
        mask = _read_gray(path)
        if mask is not None:
            return _binary(mask, target_shape)
    return None


def load_or_generate_semantic_masks(
    image_bgr: np.ndarray,
    annotation_root: Path,
    sample_roots: list[Path],
    sample_id: str,
    config_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    shape = image_bgr.shape[:2]
    room = _load_mask_from_sources(annotation_root, sample_roots, sample_id, ["room", "room_mask"], shape)
    corridor = _load_mask_from_sources(annotation_root, sample_roots, sample_id, ["corridor", "corridor_mask"], shape)
    ignore = _load_mask_from_sources(annotation_root, sample_roots, sample_id, ["ignore", "ignore_mask"], shape)

    generated = False
    if room is None or corridor is None or ignore is None:
        from src.color_segmenter import (
            fast_exit_icon_ignore_mask,
            fast_monster_chest_ignore_mask,
            fast_player_marker_ignore_mask,
            fast_yellow_door_ignore_mask,
            segment_map,
        )
        from src.utils import load_yaml

        cfg = load_yaml(str(config_path))
        player_ignore = fast_player_marker_ignore_mask(image_bgr, cfg)
        yellow_ignore = fast_yellow_door_ignore_mask(image_bgr, cfg)
        exit_ignore = fast_exit_icon_ignore_mask(image_bgr, cfg)
        monster_chest_ignore = fast_monster_chest_ignore_mask(image_bgr, cfg)
        semantic_ignore = cv2.bitwise_or(cv2.bitwise_or(player_ignore, yellow_ignore), cv2.bitwise_or(exit_ignore, monster_chest_ignore))
        seg = segment_map(
            image_bgr,
            cfg,
            ignore_mask=semantic_ignore,
            semantic_fill_mask=semantic_ignore,
            infer_known_background=False,
            include_stairs=float(cfg.get("stair_weight", 0.0)) > 0.0,
            exclude_unknown_edges=True,
        )
        if room is None:
            room = _binary(seg.room_mask, shape)
        if corridor is None:
            corridor = _binary(seg.corridor_mask, shape)
        if ignore is None:
            ignore = _binary(semantic_ignore, shape)
        generated = True

    return room, corridor, ignore, "generated_missing" if generated else "source_masks"


def build_multitask_labels(
    arrays: AnnotationArrays,
    structure_prior: np.ndarray,
    ignore_mask: np.ndarray,
    transition_weight: int = 180,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    shape = arrays.label.shape
    structure = _binary(structure_prior, shape) > 0
    ignore = _binary(ignore_mask, shape) > 0
    erased = arrays.auto_erase > 0
    transition = (arrays.transition > 0) & ~erased

    trained = arrays.weight > 0
    old_bg = (arrays.label == OLD_BG) & trained & ~transition & ~erased
    old_fog = (arrays.label == OLD_FOG) & trained & ~transition & ~erased

    semantic = np.full(shape, IGNORE, dtype=np.uint8)
    semantic_weight = np.zeros(shape, dtype=np.uint8)
    visibility = np.full(shape, IGNORE, dtype=np.uint8)
    visibility_weight = np.zeros(shape, dtype=np.uint8)

    semantic[old_bg] = SEM_BG
    semantic_weight[old_bg] = 255
    visibility[old_bg] = VIS_CLEAR
    visibility_weight[old_bg] = 255

    fog_structure = old_fog & structure
    semantic[fog_structure] = SEM_STRUCTURE
    semantic_weight[fog_structure] = 255
    visibility[old_fog] = VIS_FOG
    visibility_weight[old_fog] = 255

    transition_structure = transition & structure
    semantic[transition_structure] = SEM_STRUCTURE
    semantic_weight[transition_structure] = 255
    visibility[transition] = VIS_TRANSITION
    visibility_weight[transition] = np.uint8(np.clip(transition_weight, 0, 255))

    labeled = old_bg | old_fog | transition | erased | ignore
    unpainted = ~labeled
    unpainted_structure = unpainted & structure
    semantic[unpainted_structure] = SEM_STRUCTURE
    semantic_weight[unpainted_structure] = 255
    visibility[unpainted_structure] = VIS_CLEAR
    visibility_weight[unpainted_structure] = 255

    audit = {
        "pixels": int(shape[0] * shape[1]),
        "old_bg_pixels": int(old_bg.sum()),
        "old_fog_pixels": int(old_fog.sum()),
        "transition_pixels": int(transition.sum()),
        "ignore_pixels": int(ignore.sum()),
        "auto_erase_pixels": int(erased.sum()),
        "structure_prior_pixels": int(structure.sum()),
        "bg_overlapping_structure_prior": int((old_bg & structure).sum()),
        "fog_inside_structure_prior": int((old_fog & structure).sum()),
        "transition_inside_structure_prior": int((transition & structure).sum()),
        "unpainted_structure_promoted": int(unpainted_structure.sum()),
        "unpainted_without_structure_prior": int((unpainted & ~structure).sum()),
        "semantic_supervised_pixels": int((semantic_weight > 0).sum()),
        "visibility_supervised_pixels": int((visibility_weight > 0).sum()),
    }
    return semantic, semantic_weight, visibility, visibility_weight, audit


def _colorize_semantic(label: np.ndarray, weight: np.ndarray) -> np.ndarray:
    out = np.zeros((*label.shape, 3), dtype=np.uint8)
    valid = weight > 0
    out[(label == SEM_BG) & valid] = (180, 80, 180)
    out[(label == SEM_STRUCTURE) & valid] = (20, 170, 220)
    return out


def _colorize_visibility(label: np.ndarray, weight: np.ndarray) -> np.ndarray:
    out = np.zeros((*label.shape, 3), dtype=np.uint8)
    valid = weight > 0
    out[(label == VIS_CLEAR) & valid] = (180, 80, 180)
    out[(label == VIS_TRANSITION) & valid] = (30, 170, 230)
    out[(label == VIS_FOG) & valid] = (40, 180, 40)
    return out


def _write_sanity(path: Path, image: np.ndarray, structure: np.ndarray, semantic: np.ndarray, semantic_w: np.ndarray, visibility: np.ndarray, visibility_w: np.ndarray) -> None:
    h, w = image.shape[:2]
    structure_rgb = cv2.cvtColor(structure, cv2.COLOR_GRAY2BGR)
    sem_rgb = _colorize_semantic(semantic, semantic_w)
    vis_rgb = _colorize_visibility(visibility, visibility_w)
    grid = np.concatenate([image, structure_rgb, sem_rgb, vis_rgb], axis=1)
    grid = cv2.resize(grid, (min(w * 4, 1600), int(h * min(w * 4, 1600) / (w * 4))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), grid)


def _write_audit_md(path: Path, rows: list[dict[str, object]]) -> None:
    total = len(rows)
    completed = sum(1 for row in rows if row.get("status") == "ok")
    bg_conflict = sum(int(row.get("bg_overlapping_structure_prior", 0)) for row in rows)
    unpainted_unknown = sum(int(row.get("unpainted_without_structure_prior", 0)) for row in rows)
    lines = [
        "# Multitask annotation audit",
        "",
        f"- Samples converted: {completed}/{total}",
        f"- BG pixels overlapping structure prior: {bg_conflict}",
        f"- Unpainted pixels without structure prior kept ignored: {unpainted_unknown}",
        "",
        "Transition pixels are exported as visibility class `Transition`, not ignore.",
        "Unpainted pixels only become supervised Structure/Clear when they intersect the structure prior.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert_annotations(args: argparse.Namespace) -> int:
    annotation_root = Path(args.annotation_root)
    output_root = Path(args.output_root)
    reports_dir = Path(args.reports_dir)
    sample_roots = [Path(p) for p in args.samples_root]
    config_path = Path(args.config)
    sanity_dir_name = "data_sanity" if args.production_names else "multitask_data_sanity"
    manifest_name = "dataset_manifest.csv" if args.production_names else "multitask_dataset_manifest.csv"
    conflicts_name = "annotation_conflicts.csv" if args.production_names else "multitask_annotation_conflicts.csv"
    audit_name = "dataset_audit.md" if args.production_names else "multitask_dataset_audit.md"
    original_sample_ids = _load_original_sample_ids(args.original_manifest)

    for sub in ("images", "semantic_labels", "semantic_weights", "visibility_labels", "visibility_weights", "masks/structure", "masks/ignore"):
        (output_root / sub).mkdir(parents=True, exist_ok=True)
    (reports_dir / sanity_dir_name).mkdir(parents=True, exist_ok=True)

    sample_ids = _load_completed_sample_ids(annotation_root)
    if args.expected_samples is not None and len(sample_ids) != int(args.expected_samples):
        raise RuntimeError(
            f"Expected {args.expected_samples} completed samples, found {len(sample_ids)} under {annotation_root}"
        )
    rows: list[dict[str, object]] = []
    sanity_left = int(args.sanity_count)

    for sample_id in sample_ids:
        artifact_paths = _annotation_artifact_paths(annotation_root, sample_id)
        image_path = resolve_roi_path(annotation_root, sample_roots, sample_id)
        in_original = sample_id in original_sample_ids
        row: dict[str, object] = {
            "sample_id": sample_id,
            "image_path": str(image_path or ""),
            "annotation_path": str(artifact_paths["label"] or ""),
            "metadata_path": str(artifact_paths["metadata"] or ""),
            "annotation_batch": "repaired_old88" if in_original else "new_samples",
            "annotation_version": str(int((artifact_paths["metadata"].stat().st_mtime if artifact_paths["metadata"] and artifact_paths["metadata"].exists() else 0))),
            "is_from_original_88": int(in_original),
            "is_new_sample": int(not in_original),
            "image_hash": _file_sha256(image_path),
            "annotation_hash": _file_sha256(artifact_paths["label"]),
            **_sample_identity(sample_id),
        }
        try:
            arrays = load_annotation_arrays(annotation_root, sample_id)
            image = load_roi(annotation_root, sample_roots, sample_id, arrays.label.shape)[0]
            room, corridor, ignore, mask_source = load_or_generate_semantic_masks(image, annotation_root, sample_roots, sample_id, config_path)
            structure = cv2.bitwise_or(room, corridor)
            semantic, semantic_w, visibility, visibility_w, audit = build_multitask_labels(arrays, structure, ignore, args.transition_weight)

            cv2.imwrite(str(output_root / "images" / f"{sample_id}.png"), image)
            cv2.imwrite(str(output_root / "semantic_labels" / f"{sample_id}.png"), semantic)
            cv2.imwrite(str(output_root / "semantic_weights" / f"{sample_id}.png"), semantic_w)
            cv2.imwrite(str(output_root / "visibility_labels" / f"{sample_id}.png"), visibility)
            cv2.imwrite(str(output_root / "visibility_weights" / f"{sample_id}.png"), visibility_w)
            cv2.imwrite(str(output_root / "masks" / "structure" / f"{sample_id}.png"), structure)
            cv2.imwrite(str(output_root / "masks" / "ignore" / f"{sample_id}.png"), ignore)

            if sanity_left > 0:
                _write_sanity(reports_dir / sanity_dir_name / f"{sample_id}.png", image, structure, semantic, semantic_w, visibility, visibility_w)
                sanity_left -= 1

            row.update(audit)
            row.update({"status": "ok", "mask_source": mask_source, "height": arrays.label.shape[0], "width": arrays.label.shape[1]})
        except Exception as exc:
            row.update({"status": "error", "error": str(exc)})
        rows.append(row)

    manifest_path = reports_dir / manifest_name
    conflicts_path = reports_dir / conflicts_name
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    conflict_rows = [
        row for row in rows
        if row.get("status") != "ok"
        or int(row.get("bg_overlapping_structure_prior", 0)) > 0
        or int(row.get("unpainted_without_structure_prior", 0)) > 0
    ]
    with conflicts_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(conflict_rows)
    _write_audit_md(reports_dir / audit_name, rows)
    print(f"Converted {sum(row.get('status') == 'ok' for row in rows)}/{len(rows)} samples")
    print(f"Manifest: {manifest_path}")
    print(f"Audit: {reports_dir / audit_name}")
    return 0 if all(row.get("status") == "ok" for row in rows) else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert binary fog/background annotations into multitask semantic/visibility labels.")
    parser.add_argument("--annotation-root", default="D:/IVH/fog_background_annotation_dataset")
    parser.add_argument("--output-root", default="D:/IVH/fog_background_multitask_dataset")
    parser.add_argument("--samples-root", action="append", default=[
        "D:/IVH/fog_background_annotation_precropped_crop_only",
        "D:/IVH/fog_background_annotation_precropped_samples",
    ])
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--transition-weight", type=int, default=180)
    parser.add_argument("--sanity-count", type=int, default=10)
    parser.add_argument("--production-names", action="store_true")
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--original-manifest")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(convert_annotations(parse_args()))
