"""Adapt Difficulty Zhanshi full-coffin affines to fast routes by translation only."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FULL_COFFIN_AFFINES = ROOT / "config" / "zhanshi_route_map_affines.json"
FULL_COFFIN_ROUTES = ROOT / "assets" / "route_maps_zhanshi"
FAST_ROUTES = ROOT / "assets" / "difficulty_zhanshi_fast_routes_numbered"
OUTPUT = ROOT / "config" / "difficulty_zhanshi_fast_translation_only_affines_candidates.json"


def route_path(directory: Path, layout: int) -> Path | None:
    for extension in (".jpg", ".png", ".jpeg"):
        candidate = directory / f"map_{layout:02d}{extension}"
        if candidate.is_file():
            return candidate
    return None


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot decode: {path}")
    return image


def estimate_translation(full_coffin: np.ndarray, fast: np.ndarray) -> dict[str, Any]:
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.025)
    full_keypoints, full_descriptors = sift.detectAndCompute(cv2.cvtColor(full_coffin, cv2.COLOR_BGR2GRAY), None)
    fast_keypoints, fast_descriptors = sift.detectAndCompute(cv2.cvtColor(fast, cv2.COLOR_BGR2GRAY), None)
    if full_descriptors is None or fast_descriptors is None:
        raise RuntimeError("image has no SIFT descriptors")
    pairs = cv2.BFMatcher().knnMatch(full_descriptors, fast_descriptors, k=2)
    good = [first for first, second in pairs if first.distance < 0.70 * second.distance]
    if len(good) < 8:
        raise RuntimeError(f"only {len(good)} ratio-test matches")
    full_points = np.float32([full_keypoints[item.queryIdx].pt for item in good])
    fast_points = np.float32([fast_keypoints[item.trainIdx].pt for item in good])
    similarity, inlier_mask = cv2.estimateAffinePartial2D(
        full_points,
        fast_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=10000,
        confidence=0.999,
        refineIters=20,
    )
    if similarity is None or inlier_mask is None:
        raise RuntimeError("similarity fit failed")
    keep = inlier_mask.ravel() > 0
    if int(keep.sum()) < 10:
        raise RuntimeError(f"only {int(keep.sum())} RANSAC inliers")
    offsets = fast_points[keep] - full_points[keep]
    translation = np.median(offsets, axis=0)
    residuals = np.linalg.norm(offsets - translation, axis=1)
    scale = float(np.hypot(similarity[0, 0], similarity[1, 0]))
    return {
        "dx": float(translation[0]),
        "dy": float(translation[1]),
        "good_matches": len(good),
        "inliers": int(keep.sum()),
        "median_translation_residual_px": float(np.median(residuals)),
        "p95_translation_residual_px": float(np.percentile(residuals, 95)),
        "observed_similarity_scale": scale,
        "observed_similarity_matrix": similarity.astype(float).tolist(),
        "full_coffin_size": [int(full_coffin.shape[1]), int(full_coffin.shape[0])],
        "fast_route_size": [int(fast.shape[1]), int(fast.shape[0])],
    }


def translate_matrix(matrix: Any, dx: float, dy: float) -> Any:
    result = np.asarray(matrix, dtype=np.float64)
    if result.shape != (2, 3):
        return matrix
    result = result.copy()
    result[0, 2] += dx
    result[1, 2] += dy
    return result.tolist()


def translate_piecewise(value: Any, dx: float, dy: float) -> Any:
    if not isinstance(value, dict):
        return value
    result = copy.deepcopy(value)
    for key in ("upper_matrix", "lower_matrix", "first_matrix", "second_matrix"):
        if result.get(key) is not None:
            result[key] = translate_matrix(result[key], dx, dy)
    return result


def translate_regions(value: Any, dx: float, dy: float) -> Any:
    if not isinstance(value, list):
        return value
    result = copy.deepcopy(value)
    for item in result:
        if isinstance(item, dict) and item.get("matrix") is not None:
            item["matrix"] = translate_matrix(item["matrix"], dx, dy)
    return result


def main() -> int:
    source = json.loads(FULL_COFFIN_AFFINES.read_text(encoding="utf-8-sig"))
    source_maps = source.get("maps") if isinstance(source, dict) else None
    if not isinstance(source_maps, dict):
        raise RuntimeError("full-coffin affine configuration has no maps object")
    maps: dict[str, dict[str, Any]] = {}
    translations: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for layout in range(1, 29):
        full_path = route_path(FULL_COFFIN_ROUTES, layout)
        fast_path = route_path(FAST_ROUTES, layout)
        if full_path is None or fast_path is None:
            failures.append({"layout": f"map_{layout:02d}", "error": "full-coffin or fast route image is missing"})
            continue
        try:
            translation = estimate_translation(read_image(full_path), read_image(fast_path))
        except RuntimeError as exc:
            failures.append({"layout": f"map_{layout:02d}", "error": str(exc)})
            continue
        translations[f"map_{layout:02d}"] = translation
        dx, dy = translation["dx"], translation["dy"]
        for floor in ("1st", "2nd"):
            map_id = f"map_{layout:02d}_{floor}"
            source_record = source_maps.get(map_id)
            if not isinstance(source_record, dict):
                failures.append({"map_id": map_id, "error": "full-coffin affine is missing"})
                continue
            record = copy.deepcopy(source_record)
            record["route_image"] = str(fast_path)
            record["matrix"] = translate_matrix(record.get("matrix"), dx, dy)
            if record.get("piecewise") is not None:
                record["piecewise"] = translate_piecewise(record["piecewise"], dx, dy)
            if record.get("regions") is not None:
                record["regions"] = translate_regions(record["regions"], dx, dy)
            record["source"] = "full_coffin_affine_translation_only_adapted_to_manually_numbered_fast_route"
            record["fit_model"] = "full_coffin_affine_plus_route_canvas_translation_only"
            metrics = dict(record.get("metrics", {}))
            metrics["translation_only_adaptation"] = translation
            record["metrics"] = metrics
            record["selection"] = {
                "selected_model": "full_coffin_matrix_plus_translation_only",
                "reason": "Preserves the reviewed full-coffin matrix coefficients and adjusts only dx/dy from robust full-coffin-to-fast canvas feature matches.",
            }
            maps[map_id] = record
    payload = {
        "version": 1,
        "description": "Review-only Difficulty Zhanshi fast-route candidates: current full-coffin matrices with translation-only canvas adaptation.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": maps,
        "layout_translations": translations,
        "failures": failures,
        "source_full_coffin_affines": str(FULL_COFFIN_AFFINES),
        "full_coffin_route_directory": str(FULL_COFFIN_ROUTES),
        "fast_route_directory": str(FAST_ROUTES),
        "ignored_assets": ["map_29"],
        "runtime_unchanged": True,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "maps": len(maps), "translations": len(translations), "failures": len(failures)}, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
