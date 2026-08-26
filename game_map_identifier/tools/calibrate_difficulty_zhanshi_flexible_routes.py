"""Create review-only flexible Difficulty Zhanshi route-map candidates."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import calibrate_nightmare_lianghapi_flexible_routes as flexible
from auto_calibrate_template_to_route_affine import calibrate_pair
from src.config import load_project_config
from src.gui import resolve_floor_template_path
from src.utils import imread_unicode


RUNTIME_PATH = ROOT / "config" / "zhanshi_route_map_affines.json"
OUT_PATH = ROOT / "config" / "zhanshi_route_map_affines_candidates.json"


def route_structure_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 20, 255)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def load_images(app: dict[str, Any], map_id: str, record: dict[str, Any]) -> tuple[Path, np.ndarray, Path, np.ndarray]:
    floor = "2nd" if map_id.endswith("_2nd") else "1st"
    template_path = resolve_floor_template_path(app, map_id, floor)
    if template_path is None:
        raise FileNotFoundError(f"missing clean template: {map_id}")
    route_path = ROOT / str(record["route_image"])
    template = imread_unicode(template_path)
    route = imread_unicode(route_path)
    if template is None or route is None:
        raise RuntimeError(f"failed to read images for {map_id}")
    return template_path, template, route_path, route


def fit_compact_piecewise(
    source: np.ndarray,
    target: np.ndarray,
    template: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any]]:
    """Build an upper/lower candidate from compact, already-reviewed point sets."""
    if len(source) < 6:
        raise RuntimeError("fewer than six points cannot support a compact piecewise fit")
    order = np.argsort(source[:, 1], kind="stable")
    split_index = len(order) // 2
    upper_indices, lower_indices = order[:split_index], order[split_index:]
    if len(upper_indices) < 3 or len(lower_indices) < 3:
        raise RuntimeError("upper/lower split has fewer than three point pairs")
    upper_source, upper_target = source[upper_indices], target[upper_indices]
    lower_source, lower_target = source[lower_indices], target[lower_indices]
    upper_matrix = flexible.diagonal_fit(upper_source, upper_target)
    lower_matrix = flexible.diagonal_fit(lower_source, lower_target)
    blend_start = int(round((source[upper_indices[-1], 1] + source[lower_indices[0], 1]) / 2.0))
    blend_end = blend_start + max(1, int(round(template.shape[0] * 0.10)))
    piecewise = {
        "type": "vertical_blend_diagonal_affines",
        "upper_matrix": upper_matrix.tolist(),
        "lower_matrix": lower_matrix.tolist(),
        "source_y_blend": [blend_start, blend_end],
        "upper_source": "compact_existing_point_pairs_upper",
        "lower_source": "compact_existing_point_pairs_lower",
    }
    predicted = flexible._piecewise_predict(piecewise, source)
    residual = np.linalg.norm(predicted - target, axis=1)
    span = np.ptp(source, axis=0)
    metrics = {
        "point_pair_count": int(len(source)),
        "upper_point_pair_count": int(len(upper_source)),
        "lower_point_pair_count": int(len(lower_source)),
        "rms_px": float(np.sqrt(np.mean(residual**2))),
        "median_px": float(np.median(residual)),
        "max_px": float(np.max(residual)),
        "upper_scale_x": float(upper_matrix[0, 0]),
        "upper_scale_y": float(upper_matrix[1, 1]),
        "lower_scale_x": float(lower_matrix[0, 0]),
        "lower_scale_y": float(lower_matrix[1, 1]),
        "source_span_fraction": [
            float(span[0] / template.shape[1]),
            float(span[1] / template.shape[0]),
        ],
    }
    return piecewise, source, target, metrics


def build_record(
    map_id: str,
    record: dict[str, Any],
    app: dict[str, Any],
) -> dict[str, Any]:
    template_path, template, route_path, route = load_images(app, map_id, record)
    source = np.asarray(record.get("template_points"), dtype=np.float64)
    target = np.asarray(record.get("route_points"), dtype=np.float64)
    point_source = "existing_runtime_distributed_pairs"
    if source.ndim != 2 or target.shape != source.shape or len(source) < 6:
        layout = int(map_id.split("_")[1])
        _affine, source, target, _metrics = calibrate_pair(
            template,
            route,
            seed=20260824 + layout,
            ratio_threshold=0.72,
            ransac_threshold=5.0,
        )
        if len(source) < 6:
            raise RuntimeError("automatic matching yielded fewer than six distributed point pairs")
        point_source = "automatic_sift_ransac_distributed_pairs"
    global_matrix = flexible.diagonal_fit(source, target)
    global_metrics = flexible._matrix_metrics(source, target, global_matrix, template)
    global_residual = flexible._forward_structure_residual(template, route, matrix=global_matrix)
    global_metrics["structure_forward_residual_px"] = global_residual
    result: dict[str, Any] = {
        "route_image": str(route_path),
        "template_image": str(template_path),
        "matrix": global_matrix.tolist(),
        "template_points": source.tolist(),
        "route_points": target.tolist(),
        "source": "difficulty_zhanshi_diagonal_scale_from_existing_distributed_pairs",
        "fit_model": "independent_x_y_scale_and_translation_no_rotation_no_shear",
        "metrics": global_metrics,
        "model_candidates": {
            "global_diagonal": {
                "structure_forward_residual_px": global_residual,
                "metrics": global_metrics,
                "pair_source": point_source,
            }
        },
    }
    selected_kind = "global_diagonal"
    selected_residual = global_residual
    try:
        piecewise, piece_source, piece_target, piece_metrics = fit_compact_piecewise(source, target, template)
        piece_residual = flexible._forward_structure_residual(template, route, piecewise=piecewise)
        piece_metrics["structure_forward_residual_px"] = piece_residual
        result["model_candidates"]["automatic_piecewise"] = {
            "structure_forward_residual_px": piece_residual,
            "metrics": piece_metrics,
            "piecewise": piecewise,
        }
        needed = max(
            flexible.PIECEWISE_MIN_IMPROVEMENT_PX,
            global_residual * flexible.PIECEWISE_MIN_IMPROVEMENT_RATIO,
        )
        if piece_residual <= global_residual - needed:
            result.update(
                {
                    "matrix": piecewise["lower_matrix"],
                    "template_points": piece_source.tolist(),
                    "route_points": piece_target.tolist(),
                    "piecewise": piecewise,
                    "source": "difficulty_zhanshi_auto_piecewise_structure_residual_selected",
                    "fit_model": "piecewise_diagonal_scale_and_translation_no_rotation_no_shear",
                    "metrics": piece_metrics,
                }
            )
            selected_kind = "automatic_piecewise"
            selected_residual = piece_residual
    except Exception as exc:
        result["model_candidates"]["automatic_piecewise"] = {"unavailable": str(exc)}
    result["selection"] = {
        "selected_model": selected_kind,
        "selected_structure_forward_residual_px": selected_residual,
        "minimum_piecewise_improvement_px": flexible.PIECEWISE_MIN_IMPROVEMENT_PX,
        "minimum_piecewise_improvement_ratio": flexible.PIECEWISE_MIN_IMPROVEMENT_RATIO,
    }
    return result


def main() -> int:
    flexible.lianghapi_structure_mask = route_structure_mask
    project = load_project_config(app_config_path=ROOT / "config" / "config.json")
    runtime = json.loads(RUNTIME_PATH.read_text(encoding="utf-8-sig"))
    maps = runtime.get("maps") if isinstance(runtime, dict) else {}
    if not isinstance(maps, dict):
        raise RuntimeError("runtime Zhanshi affine configuration has no maps object")
    records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for map_id, record in sorted(maps.items()):
        if not isinstance(record, dict) or not map_id.endswith(("_1st", "_2nd")):
            continue
        try:
            candidate = build_record(map_id, record, project.app)
            records[map_id] = candidate
            print(f"{map_id}: selected={candidate['selection']['selected_model']}")
        except Exception as exc:
            failures.append({"map_id": map_id, "error": str(exc)})
            print(f"{map_id}: FAILED: {exc}")
    payload = {
        "version": 1,
        "description": (
            "Review-only Difficulty Zhanshi template-to-route candidates. "
            "Every route uses global independent X/Y scaling plus translation and "
            "an attempted vertical piecewise candidate, selected by structure residual."
        ),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": records,
        "failures": failures,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Candidates: {OUT_PATH}")
    print(f"Succeeded: {len(records)} Failed: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
