"""Derive Difficulty Zhanshi fast-route affines from reviewed full-coffin affines.

For each layout, a robust similarity transform maps the original full-coffin
route canvas to the manually numbered fast-route canvas.  That transform is
left-composed with every existing template-to-full-coffin affine, preserving
the established global, piecewise, and local-region relationships.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FULL_AFFINES = ROOT / "config" / "zhanshi_route_map_affines.json"
FULL_ROUTES = ROOT / "assets" / "route_maps_zhanshi"
FAST_ROUTES = ROOT / "assets" / "difficulty_zhanshi_fast_routes_numbered"
OUTPUT = ROOT / "config" / "difficulty_zhanshi_fast_similarity_affines_candidates.json"


def route_path(directory: Path, layout: int) -> Path | None:
    for suffix in (".jpg", ".png", ".jpeg"):
        path = directory / f"map_{layout:02d}{suffix}"
        if path.is_file():
            return path
    return None


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read image: {path}")
    return image


def compose_affines(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    outer3 = np.vstack((outer, [0.0, 0.0, 1.0]))
    inner3 = np.vstack((inner, [0.0, 0.0, 1.0]))
    return (outer3 @ inner3)[:2]


def estimate_similarity(full: np.ndarray, fast: np.ndarray) -> dict[str, Any]:
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.02)
    full_keys, full_desc = sift.detectAndCompute(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY), None)
    fast_keys, fast_desc = sift.detectAndCompute(cv2.cvtColor(fast, cv2.COLOR_BGR2GRAY), None)
    if full_desc is None or fast_desc is None:
        raise RuntimeError("missing SIFT descriptors")
    pairs = cv2.BFMatcher().knnMatch(full_desc, fast_desc, k=2)
    good = [first for first, second in pairs if first.distance < 0.70 * second.distance]
    if len(good) < 12:
        raise RuntimeError(f"only {len(good)} ratio-test matches")
    source = np.float32([full_keys[item.queryIdx].pt for item in good])
    target = np.float32([fast_keys[item.trainIdx].pt for item in good])
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=15000,
        confidence=0.999,
        refineIters=30,
    )
    if matrix is None or inlier_mask is None:
        raise RuntimeError("similarity RANSAC failed")
    keep = inlier_mask.ravel() > 0
    if int(keep.sum()) < 10:
        raise RuntimeError(f"only {int(keep.sum())} similarity inliers")
    errors = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    return {
        "matrix": matrix.astype(np.float64),
        "good_matches": len(good),
        "inliers": int(keep.sum()),
        "median_residual_px": float(np.median(errors[keep])),
        "p95_residual_px": float(np.percentile(errors[keep], 95)),
        "scale": scale,
        "full_route_size": [int(full.shape[1]), int(full.shape[0])],
        "fast_route_size": [int(fast.shape[1]), int(fast.shape[0])],
    }


def transform_matrix(value: Any, similarity: np.ndarray) -> Any:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (2, 3):
        return value
    return compose_affines(similarity, matrix).tolist()


def transform_piecewise(value: Any, similarity: np.ndarray) -> Any:
    if not isinstance(value, dict):
        return value
    transformed = copy.deepcopy(value)
    for key in ("upper_matrix", "lower_matrix", "first_matrix", "second_matrix"):
        if transformed.get(key) is not None:
            transformed[key] = transform_matrix(transformed[key], similarity)
    return transformed


def transform_regions(value: Any, similarity: np.ndarray) -> Any:
    if not isinstance(value, list):
        return value
    transformed = copy.deepcopy(value)
    for region in transformed:
        if isinstance(region, dict) and region.get("matrix") is not None:
            region["matrix"] = transform_matrix(region["matrix"], similarity)
    return transformed


def main() -> int:
    source = json.loads(FULL_AFFINES.read_text(encoding="utf-8-sig"))
    source_maps = source.get("maps") if isinstance(source, dict) else None
    if not isinstance(source_maps, dict) or len(source_maps) != 56:
        raise RuntimeError("full-coffin configuration must contain 56 map-floor records")
    maps: dict[str, dict[str, Any]] = {}
    layout_transforms: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for layout in range(1, 29):
        full_path = route_path(FULL_ROUTES, layout)
        fast_path = route_path(FAST_ROUTES, layout)
        if full_path is None or fast_path is None:
            failures.append({"layout": f"map_{layout:02d}", "error": "missing full-coffin or fast route asset"})
            continue
        try:
            transform = estimate_similarity(read_image(full_path), read_image(fast_path))
        except RuntimeError as exc:
            failures.append({"layout": f"map_{layout:02d}", "error": str(exc)})
            continue
        similarity = np.asarray(transform.pop("matrix"), dtype=np.float64)
        layout_transforms[f"map_{layout:02d}"] = {
            "full_to_fast_similarity_matrix": similarity.tolist(),
            **transform,
        }
        for floor in ("1st", "2nd"):
            map_id = f"map_{layout:02d}_{floor}"
            original = source_maps.get(map_id)
            if not isinstance(original, dict):
                failures.append({"map_id": map_id, "error": "missing full-coffin affine"})
                continue
            record = copy.deepcopy(original)
            record["route_image"] = str(fast_path)
            record["matrix"] = transform_matrix(original.get("matrix"), similarity)
            if original.get("piecewise") is not None:
                record["piecewise"] = transform_piecewise(original["piecewise"], similarity)
            if original.get("regions") is not None:
                record["regions"] = transform_regions(original["regions"], similarity)
            record["source"] = "full_coffin_affine_composed_with_full_to_fast_similarity"
            record["fit_model"] = "template_to_full_coffin_affine_then_full_to_fast_similarity"
            metrics = dict(record.get("metrics", {}))
            metrics["full_to_fast_similarity"] = layout_transforms[f"map_{layout:02d}"]
            record["metrics"] = metrics
            record["selection"] = {
                "selected_model": "full_coffin_affine_plus_similarity_to_fast_route",
                "reason": "Existing reviewed template-to-full-coffin transform is left-composed with a robust per-layout full-coffin-to-fast similarity transform.",
            }
            maps[map_id] = record
    payload = {
        "version": 1,
        "description": "Review-only Difficulty Zhanshi fast-route affines derived from current full-coffin affines via per-layout similarity transforms.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": maps,
        "layout_similarity_transforms": layout_transforms,
        "failures": failures,
        "source_full_coffin_affines": str(FULL_AFFINES),
        "full_coffin_route_directory": str(FULL_ROUTES),
        "fast_route_directory": str(FAST_ROUTES),
        "ignored_assets": ["map_29"],
        "runtime_unchanged": True,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "maps": len(maps), "similarities": len(layout_transforms), "failures": len(failures)}, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
