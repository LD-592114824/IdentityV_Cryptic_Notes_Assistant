"""Recalibrate nightmare_12_1st under a strict uniform-scale-plus-translation model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from calibrate_nightmare_zhanshi_route_affines import (
    DEFAULT_CLEAN_ROOT,
    DEFAULT_ROUTE_ROOT,
    calibrate,
    clean_template_path,
    make_features,
    predict,
    read_image,
    select_distributed_inliers,
    structure_mask,
)


ROOT = Path(__file__).resolve().parents[1]


def fit_uniform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    centered_source = source - source_center
    denominator = float(np.sum(centered_source * centered_source))
    if denominator <= 1e-8:
        raise RuntimeError("degenerate point-pair sample")
    scale = float(np.sum(centered_source * (target - target_center)) / denominator)
    translation = target_center - scale * source_center
    return np.array([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]], dtype=np.float64)


def uniform_ransac(
    source: np.ndarray,
    target: np.ndarray,
    *,
    seed: int = 1201,
    inlier_threshold: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC that only admits scale + translation, never rotation or shear."""
    if len(source) < 8:
        raise RuntimeError("not enough mutual matches for uniform RANSAC")
    rng = np.random.default_rng(seed)
    best_mask: np.ndarray | None = None
    best_rank = (-1, float("inf"))
    for _ in range(50000):
        indices = rng.choice(len(source), size=2, replace=False)
        delta_source = source[indices[1]] - source[indices[0]]
        denominator = float(np.dot(delta_source, delta_source))
        if denominator <= 64.0:
            continue
        delta_target = target[indices[1]] - target[indices[0]]
        scale = float(np.dot(delta_source, delta_target) / denominator)
        if not 0.3 <= scale <= 4.0:
            continue
        translation = np.mean(target[indices] - scale * source[indices], axis=0)
        matrix = np.array([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]], dtype=np.float64)
        residuals = np.linalg.norm(predict(matrix, source) - target, axis=1)
        mask = residuals <= inlier_threshold
        rank = (int(mask.sum()), -float(np.median(residuals[mask])) if mask.any() else float("-inf"))
        if rank > best_rank:
            best_mask, best_rank = mask, rank
    if best_mask is None or int(best_mask.sum()) < 8:
        raise RuntimeError("uniform RANSAC found too few inliers")
    kept_source, kept_target = source[best_mask], target[best_mask]
    for _ in range(5):
        matrix = fit_uniform(kept_source, kept_target)
        residuals = np.linalg.norm(predict(matrix, kept_source) - kept_target, axis=1)
        median = float(np.median(residuals))
        mad = float(np.median(np.abs(residuals - median)))
        limit = max(1.5, min(inlier_threshold, median + 3.0 * 1.4826 * mad))
        keep = residuals <= limit
        if int(keep.sum()) < 8 or bool(keep.all()):
            break
        kept_source, kept_target = kept_source[keep], kept_target[keep]
    return fit_uniform(kept_source, kept_target), np.column_stack((kept_source, kept_target))


def recalibrate_map(
    map_id: str,
    *,
    route_cache: dict[int, tuple[Path, np.ndarray, tuple]],
    ratio: float,
    inlier_threshold: float,
) -> dict:
    match = re.fullmatch(r"nightmare_(\d+)_(b1|1st|2nd)", map_id)
    if match is None:
        raise ValueError(f"unsupported nightmare map id: {map_id}")
    layout, floor = int(match.group(1)), match.group(2)
    template_path = clean_template_path(DEFAULT_CLEAN_ROOT, layout, floor)
    if layout not in route_cache:
        route_path = DEFAULT_ROUTE_ROOT / f"{layout}.jpg"
        route = read_image(route_path)
        route_cache[layout] = (route_path, route, make_features(route, structure_mask(route, threshold=24)))
    route_path, route, route_features = route_cache[layout]
    template = read_image(template_path)
    # Reuse feature extraction only; discard its full-affine result and fit the
    # mutual matches with the constrained model below.
    from calibrate_nightmare_zhanshi_route_affines import mutual_matches

    source_keypoints, source_descriptors = make_features(template, structure_mask(template, threshold=20))
    source, target = mutual_matches(source_keypoints, source_descriptors, *route_features, ratio=ratio)
    matrix, pairs = uniform_ransac(source, target, inlier_threshold=inlier_threshold)
    inlier_source, inlier_target = pairs[:, :2], pairs[:, 2:]
    selected = select_distributed_inliers(
        inlier_source, inlier_target, matrix, (template.shape[1], template.shape[0]), limit=12
    )
    if len(selected) < 6:
        raise RuntimeError("uniform model does not have six distributed structure points")
    selected_source, selected_target = inlier_source[selected], inlier_target[selected]
    matrix = fit_uniform(selected_source, selected_target)
    residuals = np.linalg.norm(predict(matrix, selected_source) - selected_target, axis=1)
    return {
        "matrix": matrix.tolist(),
        "template_image": str(template_path),
        "route_image": str(route_path),
        "template_points": selected_source.tolist(),
        "route_points": selected_target.tolist(),
        "source": "uniform_ransac_recalibration_from_distributed_structure_point_pairs",
        "fit_model": "uniform_scale_and_translation_no_rotation_no_shear",
        "metrics": {
            "mutual_match_count": int(len(source)),
            "uniform_ransac_inlier_count": int(len(inlier_source)),
            "point_pair_count": int(len(selected_source)),
            "rms_px": float(np.sqrt(np.mean(residuals**2))),
            "median_px": float(np.median(residuals)),
            "max_px": float(np.max(residuals)),
            "uniform_scale": float(matrix[0, 0]),
            "source_span_fraction": [
                float(np.ptp(selected_source[:, 0]) / template.shape[1]),
                float(np.ptp(selected_source[:, 1]) / template.shape[0]),
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Recalibrate nightmare Zhanshi candidates with uniform-model RANSAC.")
    parser.add_argument("--map-ids", default="", help="Comma-separated map ids; empty recalibrates every candidate.")
    parser.add_argument("--ratio", type=float, default=0.76, help="Mutual SIFT Lowe-ratio threshold.")
    parser.add_argument("--inlier-threshold", type=float, default=5.0, help="Uniform-model RANSAC inlier threshold in route pixels.")
    parser.add_argument(
        "--output",
        default=str(ROOT / "config" / "nightmare_zhanshi_route_map_uniform_scale_candidates.json"),
    )
    args = parser.parse_args()
    output_path = Path(args.output)
    payload = json.loads(output_path.read_text(encoding="utf-8-sig"))
    maps = payload.get("maps") if isinstance(payload, dict) else None
    if not isinstance(maps, dict) or not maps:
        raise RuntimeError(f"no candidate maps found: {output_path}")
    map_ids = (
        [item.strip() for item in args.map_ids.split(",") if item.strip()]
        if args.map_ids.strip()
        else sorted(maps)
    )
    route_cache: dict[int, tuple[Path, np.ndarray, tuple]] = {}
    failures: list[dict[str, str]] = []
    for index, map_id in enumerate(map_ids, 1):
        try:
            record = recalibrate_map(
                map_id,
                route_cache=route_cache,
                ratio=float(args.ratio),
                inlier_threshold=float(args.inlier_threshold),
            )
            maps[map_id] = record
            print(f"[{index:02d}/{len(map_ids):02d}] {map_id}: scale={record['metrics']['uniform_scale']:.9f} rms={record['metrics']['rms_px']:.3f}px")
        except Exception as exc:
            failures.append({"map_id": map_id, "error": str(exc)})
            print(f"[{index:02d}/{len(map_ids):02d}] {map_id}: FAILED: {exc}")
    payload["description"] = "Review-only nightmare clean-template to Zhanshi transforms from uniform-model RANSAC; strictly uniform scale plus translation."
    payload["failures"] = failures
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Output: {output_path}")
    print(f"Succeeded: {len(map_ids) - len(failures)} Failed: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
