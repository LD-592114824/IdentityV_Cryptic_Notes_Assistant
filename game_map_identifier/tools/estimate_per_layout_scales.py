from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
LOCALIZER_ROOT = REPO_ROOT / "game_map_localizer"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_project_config
from src.gui import resolve_floor_template_path
from game_map_localizer.src.color_segmenter import segment_map
from game_map_localizer.src.utils import imread_unicode, imwrite_unicode, load_yaml


@dataclass
class Estimate:
    map_id: str
    sample_dir: str
    roi_path: str
    scale: float | None
    angle_deg: float | None
    good_matches: int
    inliers: int
    inlier_ratio: float
    source_span: list[float]
    template_span: list[float]
    source_hull_area: float
    template_hull_area: float
    median_error: float | None
    quality: float
    accepted: bool
    rejection_reason: str | None
    affine: list[list[float]] | None


def _read_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8-sig") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _sample_score(sample_dir: Path) -> int:
    for name in ("edge_mask.png", "map_mask.png"):
        image = imread_unicode(sample_dir / name, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            return int(cv2.countNonZero(image))
    for name in ("original_roi.png", "input_roi.png"):
        image = imread_unicode(sample_dir / name)
        if image is not None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return int(cv2.countNonZero(cv2.Canny(gray, 45, 135)))
    return -1


def _candidate_roots() -> list[Path]:
    desktop = Path.home() / "Desktop" / "摸金工具"
    return [
        ROOT / "assets" / "debug" / "semantic_cv_location",
        desktop / "IdentityV_Cryptic_Notes_Assistant_V3" / "assets" / "debug" / "semantic_cv_location",
        desktop / "GameMapIdentifier_Windows_Portable_20260726" / "assets" / "debug" / "semantic_cv_location",
    ]


def _index_candidates(limit: int) -> dict[str, list[Path]]:
    grouped: dict[str, list[tuple[int, Path]]] = {}
    seen: set[tuple[str, bytes]] = set()
    for root in _candidate_roots():
        if not root.exists():
            continue
        for result_path in root.glob("*/result.json"):
            data = _read_json(result_path)
            map_id = str(data.get("map_id", ""))
            sample_dir = result_path.parent
            roi_path = sample_dir / "original_roi.png"
            if not roi_path.exists():
                roi_path = sample_dir / "input_roi.png"
            if not map_id or not roi_path.exists():
                continue
            try:
                digest = hashlib.sha1(roi_path.read_bytes()).digest()
            except OSError:
                continue
            key = (map_id, digest)
            if key in seen:
                continue
            seen.add(key)
            grouped.setdefault(map_id, []).append((_sample_score(sample_dir), sample_dir))
    return {
        map_id: [path for _score, path in sorted(items, key=lambda item: item[0], reverse=True)[:limit]]
        for map_id, items in grouped.items()
    }


def _mutual_ratio_matches(desc_a: np.ndarray, desc_b: np.ndarray, ratio: float = 0.78):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = {
        pair[0].queryIdx: pair[0]
        for pair in matcher.knnMatch(desc_a, desc_b, k=2)
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    }
    reverse = {
        pair[0].queryIdx: pair[0]
        for pair in matcher.knnMatch(desc_b, desc_a, k=2)
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    }
    return [
        match
        for query_idx, match in forward.items()
        if match.trainIdx in reverse and reverse[match.trainIdx].trainIdx == query_idx
    ]


def _hull_area(points: np.ndarray) -> float:
    return float(cv2.contourArea(cv2.convexHull(points.reshape(-1, 1, 2)))) if len(points) >= 3 else 0.0


def _reject_reason(
    scale: float,
    angle: float,
    inliers: int,
    ratio: float,
    source_span: tuple[float, float],
    source_hull: float,
    median_error: float,
) -> str | None:
    if not 0.52 <= scale <= 0.90:
        return "scale_out_of_range"
    if abs(angle) > 1.0:
        return "rotation_too_large"
    if inliers < 12:
        return "too_few_inliers"
    if ratio < 0.20:
        return "low_inlier_ratio"
    if max(source_span) < 260 or min(source_span) < 140 or source_hull < 10000:
        return "matches_too_concentrated"
    if median_error > 2.5:
        return "high_reprojection_error"
    return None


def _estimate_one(map_id: str, sample_dir: Path, template: np.ndarray, cfg: dict) -> Estimate:
    roi_path = sample_dir / "original_roi.png"
    if not roi_path.exists():
        roi_path = sample_dir / "input_roi.png"
    roi = imread_unicode(roi_path)
    empty = Estimate(map_id, str(sample_dir), str(roi_path), None, None, 0, 0, 0.0, [0, 0], [0, 0], 0.0, 0.0, None, 0.0, False, "image_read_failed", None)
    if roi is None:
        return empty
    roi_mask = cv2.dilate(segment_map(roi, cfg).map_mask, np.ones((9, 9), np.uint8))
    template_mask = cv2.dilate(segment_map(template, cfg).map_mask, np.ones((9, 9), np.uint8))
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.015, edgeThreshold=15)
    key_a, desc_a = sift.detectAndCompute(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), roi_mask)
    key_b, desc_b = sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), template_mask)
    if desc_a is None or desc_b is None:
        empty.rejection_reason = "no_descriptors"
        return empty
    matches = _mutual_ratio_matches(desc_a, desc_b)
    empty.good_matches = len(matches)
    if len(matches) < 6:
        empty.rejection_reason = "too_few_matches"
        return empty
    source = np.float32([key_a[match.queryIdx].pt for match in matches])
    target = np.float32([key_b[match.trainIdx].pt for match in matches])
    affine, inlier_mask = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=5000,
        confidence=0.999,
        refineIters=20,
    )
    if affine is None or inlier_mask is None:
        empty.rejection_reason = "ransac_failed"
        return empty
    selected = inlier_mask.ravel() > 0
    source_inliers = source[selected]
    target_inliers = target[selected]
    predicted = cv2.transform(source_inliers.reshape(1, -1, 2), affine).reshape(-1, 2)
    errors = np.linalg.norm(predicted - target_inliers, axis=1)
    scale = float(math.hypot(float(affine[0, 0]), float(affine[0, 1])))
    angle = float(math.degrees(math.atan2(float(affine[1, 0]), float(affine[0, 0]))))
    inliers = int(selected.sum())
    inlier_ratio = inliers / max(1, len(matches))
    source_span = (float(np.ptp(source_inliers[:, 0])), float(np.ptp(source_inliers[:, 1])))
    template_span = (float(np.ptp(target_inliers[:, 0])), float(np.ptp(target_inliers[:, 1])))
    source_hull = _hull_area(source_inliers)
    template_hull = _hull_area(target_inliers)
    median_error = float(np.median(errors))
    rejection = _reject_reason(scale, angle, inliers, inlier_ratio, source_span, source_hull, median_error)
    quality = float(inliers * math.sqrt(max(1.0, source_hull)) * inlier_ratio / (1.0 + median_error))
    return Estimate(
        map_id=map_id,
        sample_dir=str(sample_dir),
        roi_path=str(roi_path),
        scale=scale,
        angle_deg=angle,
        good_matches=len(matches),
        inliers=inliers,
        inlier_ratio=inlier_ratio,
        source_span=[source_span[0], source_span[1]],
        template_span=[template_span[0], template_span[1]],
        source_hull_area=source_hull,
        template_hull_area=template_hull,
        median_error=median_error,
        quality=quality,
        accepted=rejection is None,
        rejection_reason=rejection,
        affine=affine.tolist(),
    )


def _save_preview(output_dir: Path, estimate: Estimate, template: np.ndarray, cfg: dict) -> None:
    if not estimate.accepted or estimate.affine is None:
        return
    roi = imread_unicode(estimate.roi_path)
    if roi is None:
        return
    affine = np.float32(estimate.affine)
    size = (template.shape[1], template.shape[0])
    warped = cv2.warpAffine(roi, affine, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(segment_map(roi, cfg).map_mask, affine, size, flags=cv2.INTER_NEAREST) > 0
    preview = template.copy()
    mixed = cv2.addWeighted(template, 0.50, warped, 0.50, 0.0)
    preview[mask] = mixed[mask]
    imwrite_unicode(output_dir / f"{estimate.map_id}_overlay.png", preview)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--candidate-limit", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--map-ids", nargs="*", default=[])
    parser.add_argument("--output", default=str(ROOT / "assets" / "debug" / "per_layout_scale_calibration"))
    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    project = load_project_config(app_config_path=Path(args.config))
    cfg = load_yaml(LOCALIZER_ROOT / "config.yaml")
    candidates = _index_candidates(max(1, args.candidate_limit))
    if args.map_ids:
        requested = set(args.map_ids)
        candidates = {map_id: paths for map_id, paths in candidates.items() if map_id in requested}
    templates: dict[str, np.ndarray] = {}
    for map_id in candidates:
        floor = "2nd" if map_id.endswith("_2nd") else "1st"
        template_path = resolve_floor_template_path(project.app, map_id, floor)
        template = imread_unicode(template_path) if template_path is not None else None
        if template is not None:
            templates[map_id] = template
    all_estimates: dict[str, list[Estimate]] = {map_id: [] for map_id in templates}
    futures = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for map_id, sample_dirs in candidates.items():
            if map_id not in templates:
                continue
            for sample_dir in sample_dirs:
                future = executor.submit(_estimate_one, map_id, sample_dir, templates[map_id], cfg)
                futures[future] = map_id
        completed = 0
        for future in as_completed(futures):
            estimate = future.result()
            all_estimates[estimate.map_id].append(estimate)
            completed += 1
            if completed % 25 == 0 or completed == len(futures):
                print(f"processed {completed}/{len(futures)}", flush=True)
    selected: dict[str, Estimate] = {}
    missing: dict[str, str] = {}
    for map_id, estimates in all_estimates.items():
        accepted = [item for item in estimates if item.accepted]
        estimates.sort(key=lambda item: item.quality, reverse=True)
        if accepted:
            selected[map_id] = max(accepted, key=lambda item: item.quality)
            _save_preview(output_dir, selected[map_id], templates[map_id], cfg)
        else:
            missing[map_id] = "no_reliable_historical_roi"
    expected = [f"map_{number:02d}_{floor}" for number in range(1, 29) for floor in ("1st", "2nd")]
    for map_id in expected:
        if map_id not in selected:
            missing.setdefault(map_id, "no_historical_roi" if map_id not in candidates else "no_reliable_historical_roi")
    report = {
        "method": "masked_mutual_sift_affine_partial_2d_ransac",
        "selected": {map_id: asdict(item) for map_id, item in sorted(selected.items())},
        "missing": dict(sorted(missing.items())),
        "candidates": {
            map_id: [asdict(item) for item in estimates]
            for map_id, estimates in sorted(all_estimates.items())
        },
    }
    with (output_dir / "report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"selected {len(selected)}/56")
    print(f"missing: {', '.join(report['missing'])}")
    print(f"saved: {output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
