"""Add verified per-floor translations to similarity-derived fast-route affines."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FULL_AFFINES = ROOT / "config" / "zhanshi_route_map_affines.json"
SIMILARITY_CANDIDATES = ROOT / "config" / "difficulty_zhanshi_fast_similarity_affines_candidates.json"
OUTPUT = ROOT / "config" / "difficulty_zhanshi_fast_similarity_translation_refined_candidates.json"


def translate_matrix(value: Any, dx: float, dy: float) -> Any:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (2, 3):
        return value
    result = matrix.copy()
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
    for region in result:
        if isinstance(region, dict) and region.get("matrix") is not None:
            region["matrix"] = translate_matrix(region["matrix"], dx, dy)
    return result


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]


def direct_template_to_fast(template_path: Path, fast_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    import cv2

    template = cv2.imdecode(np.fromfile(str(template_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    fast = cv2.imdecode(np.fromfile(str(fast_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if template is None or fast is None:
        raise RuntimeError("cannot read template or fast route")
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.02)
    keys_a, desc_a = sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), None)
    keys_b, desc_b = sift.detectAndCompute(cv2.cvtColor(fast, cv2.COLOR_BGR2GRAY), None)
    if desc_a is None or desc_b is None:
        raise RuntimeError("missing descriptors")
    pairs = cv2.BFMatcher().knnMatch(desc_a, desc_b, k=2)
    good = [first for first, second in pairs if first.distance < 0.70 * second.distance]
    if len(good) < 12:
        raise RuntimeError(f"only {len(good)} ratio-test matches")
    source = np.float32([keys_a[item.queryIdx].pt for item in good])
    target = np.float32([keys_b[item.trainIdx].pt for item in good])
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=5.0,
        maxIters=15000, confidence=0.999, refineIters=30,
    )
    if matrix is None or inlier_mask is None:
        raise RuntimeError("direct registration failed")
    keep = inlier_mask.ravel() > 0
    if int(keep.sum()) < 10:
        raise RuntimeError(f"only {int(keep.sum())} direct-registration inliers")
    error = np.linalg.norm(project(matrix, source) - target, axis=1)
    return matrix.astype(np.float64), {
        "inliers": int(keep.sum()),
        "median_direct_residual_px": float(np.median(error[keep])),
        "p95_direct_residual_px": float(np.percentile(error[keep], 95)),
    }


def main() -> int:
    full = json.loads(FULL_AFFINES.read_text(encoding="utf-8-sig"))
    similarity = json.loads(SIMILARITY_CANDIDATES.read_text(encoding="utf-8-sig"))
    full_maps = full.get("maps") if isinstance(full, dict) else None
    base_maps = similarity.get("maps") if isinstance(similarity, dict) else None
    if not isinstance(full_maps, dict) or not isinstance(base_maps, dict) or len(base_maps) != 56:
        raise RuntimeError("expected full 56-map source and similarity candidate data")
    maps: dict[str, dict[str, Any]] = {}
    corrections: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for map_id, base in sorted(base_maps.items()):
        original = full_maps.get(map_id)
        if not isinstance(base, dict) or not isinstance(original, dict):
            failures.append({"map_id": map_id, "error": "missing source record"})
            continue
        template_path = Path(str(original.get("template_image", "")))
        fast_path = Path(str(base.get("route_image", "")))
        similarity_matrix = np.asarray(base.get("matrix"), dtype=np.float64)
        points = np.asarray(original.get("template_points", []), dtype=np.float64)
        if similarity_matrix.shape != (2, 3) or points.ndim != 2 or points.shape[0] < 3:
            failures.append({"map_id": map_id, "error": "missing matrix or sufficient source point pairs"})
            continue
        try:
            direct_matrix, direct_quality = direct_template_to_fast(template_path, fast_path)
        except RuntimeError as exc:
            direct_matrix = None
            direct_quality = {"direct_registration_error": str(exc)}
        candidate_points = project(similarity_matrix, points)
        if direct_matrix is None:
            dx, dy = 0.0, 0.0
            translation_residuals = np.array([1_000_000_000.0])
            p95 = 1_000_000_000.0
            apply = False
        else:
            direct_points = project(direct_matrix, points)
            deltas = direct_points - candidate_points
            dx, dy = np.median(deltas, axis=0)
            translation_residuals = np.linalg.norm(deltas - np.array([dx, dy]), axis=1)
            p95 = float(np.percentile(translation_residuals, 95))
            apply = p95 <= 25.0
        record = copy.deepcopy(base)
        if apply:
            record["matrix"] = translate_matrix(base.get("matrix"), float(dx), float(dy))
            if base.get("piecewise") is not None:
                record["piecewise"] = translate_piecewise(base["piecewise"], float(dx), float(dy))
            if base.get("regions") is not None:
                record["regions"] = translate_regions(base["regions"], float(dx), float(dy))
        # The original points live in the full-coffin route canvas. Transform
        # them into the fast canvas so the inspector's yellow circles are valid.
        layout = "_".join(map_id.split("_")[:2])
        canvas_similarity = np.asarray(
            similarity["layout_similarity_transforms"][layout]["full_to_fast_similarity_matrix"],
            dtype=np.float64,
        )
        original_route_points = np.asarray(original.get("route_points", []), dtype=np.float64)
        if original_route_points.ndim == 2 and original_route_points.shape[1] == 2:
            transformed_route_points = project(canvas_similarity, original_route_points)
            if apply:
                transformed_route_points += np.array([dx, dy])
            record["route_points"] = transformed_route_points.tolist()
        record["source"] = "similarity_candidate_with_direct_template_to_fast_translation_refinement"
        record["fit_model"] = "template_to_full_coffin_then_similarity_then_per_floor_translation"
        detail = {
            "dx": float(dx), "dy": float(dy), "p95_translation_residual_px": p95,
            "median_translation_residual_px": float(np.median(translation_residuals)),
            "applied": apply, **direct_quality,
        }
        metrics = dict(record.get("metrics", {}))
        metrics["per_floor_translation_refinement"] = detail
        record["metrics"] = metrics
        record["selection"] = {
            "selected_model": "similarity_plus_verified_per_floor_translation" if apply else "similarity_without_translation_due_to_non_translation_residual",
            "reason": "Direct clean-template-to-fast registration supplies a translation refinement only where its residual is consistent with a pure shift.",
        }
        corrections[map_id] = detail
        maps[map_id] = record
    payload = {
        "version": 1,
        "description": "Review-only Difficulty Zhanshi fast routes: similarity-derived affines plus verified per-floor translation refinement.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": maps,
        "per_floor_translation_refinements": corrections,
        "failures": failures,
        "source_similarity_candidates": str(SIMILARITY_CANDIDATES),
        "ignored_assets": ["map_29"],
        "runtime_unchanged": True,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "maps": len(maps), "applied": sum(1 for item in corrections.values() if item["applied"]), "failures": len(failures)}, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
