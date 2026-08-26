"""Create review-only Nightmare Lianghapi route transforms with X/Y scaling."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibrate_nightmare_lianghapi_uniform_routes import (
    FLOORS,
    OUT_PATH,
    lianghapi_structure_mask,
    route_path,
)
from calibrate_nightmare_zhanshi_route_affines import (
    DEFAULT_CLEAN_ROOT,
    clean_template_path,
    make_features,
    mutual_matches,
    read_image,
)
from recalibrate_nightmare_lianghapi_special_cases import (
    diagonal_fit,
    diagonal_predict,
    diagonal_ransac,
    select_spread,
)
from recalibrate_nightmare12_1st_uniform import uniform_ransac
from calibrate_nightmare_zhanshi_route_affines import structure_mask


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PATH = ROOT / "config" / "nightmare_lianghapi_route_map_affines.json"
PIECEWISE_MIN_IMPROVEMENT_PX = 0.01
PIECEWISE_MIN_IMPROVEMENT_RATIO = 0.03


def _matrix_metrics(
    source: np.ndarray,
    target: np.ndarray,
    matrix: np.ndarray,
    template: np.ndarray,
) -> dict[str, Any]:
    residuals = np.linalg.norm(diagonal_predict(matrix, source) - target, axis=1)
    span = np.ptp(source, axis=0)
    return {
        "point_pair_count": int(len(source)),
        "rms_px": float(np.sqrt(np.mean(residuals**2))),
        "median_px": float(np.median(residuals)),
        "max_px": float(np.max(residuals)),
        "scale_x": float(matrix[0, 0]),
        "scale_y": float(matrix[1, 1]),
        "source_span_fraction": [
            float(span[0] / template.shape[1]),
            float(span[1] / template.shape[0]),
        ],
    }


def _piecewise_matrix_at_y(piecewise: dict[str, Any], y: float) -> np.ndarray:
    upper = np.asarray(piecewise["upper_matrix"], dtype=np.float64)
    lower = np.asarray(piecewise["lower_matrix"], dtype=np.float64)
    start, end = (float(value) for value in piecewise["source_y_blend"])
    weight = 0.0 if y <= start else 1.0 if y >= end else (y - start) / max(1e-6, end - start)
    return upper + (lower - upper) * weight


def _piecewise_predict(piecewise: dict[str, Any], source: np.ndarray) -> np.ndarray:
    output = np.empty_like(source, dtype=np.float64)
    for index, point in enumerate(source):
        matrix = _piecewise_matrix_at_y(piecewise, float(point[1]))
        output[index] = diagonal_predict(matrix, point.reshape(1, 2))[0]
    return output


def _forward_structure_residual(
    template: np.ndarray,
    route: np.ndarray,
    matrix: np.ndarray | None = None,
    piecewise: dict[str, Any] | None = None,
) -> float:
    """Measure how closely transformed template structure lands on route structure."""
    source_mask = structure_mask(template, threshold=20)
    route_mask = lianghapi_structure_mask(route)
    route_distance = cv2.distanceTransform(cv2.bitwise_not(route_mask), cv2.DIST_L2, 3)
    if piecewise is None:
        assert matrix is not None
        transformed = cv2.warpAffine(
            source_mask,
            matrix.astype(np.float32),
            (route.shape[1], route.shape[0]),
            flags=cv2.INTER_NEAREST,
        )
    else:
        transformed = np.zeros(route_mask.shape, dtype=np.uint8)
        strip_height = 8
        for y0 in range(0, source_mask.shape[0], strip_height):
            y1 = min(source_mask.shape[0], y0 + strip_height)
            strip = source_mask[y0:y1]
            local = _piecewise_matrix_at_y(piecewise, (y0 + y1) / 2.0).copy()
            # The strip starts at y0 in template space, while warpAffine sees y=0.
            local[:, 2] += local[:, 1] * y0
            warped = cv2.warpAffine(
                strip,
                local.astype(np.float32),
                (route.shape[1], route.shape[0]),
                flags=cv2.INTER_NEAREST,
            )
            transformed = cv2.bitwise_or(transformed, warped)
    values = route_distance[transformed > 0]
    if values.size == 0:
        return float("inf")
    return float(np.mean(np.minimum(values, 24.0)))


def _fit_auto_piecewise(
    source: np.ndarray,
    target: np.ndarray,
    template: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any]]:
    split = float(np.median(source[:, 1]))
    upper_mask = source[:, 1] <= split
    lower_mask = source[:, 1] > split
    if int(upper_mask.sum()) < 8 or int(lower_mask.sum()) < 8:
        raise RuntimeError("insufficient upper/lower structural matches")
    upper_matrix, upper_source, upper_target = diagonal_ransac(
        source[upper_mask], target[upper_mask], threshold=8.0
    )
    lower_matrix, lower_source, lower_target = diagonal_ransac(
        source[lower_mask], target[lower_mask], threshold=8.0
    )
    upper_selected = select_spread(
        upper_source,
        upper_target,
        upper_matrix,
        (template.shape[1], template.shape[0]),
        limit=6,
    )
    lower_selected = select_spread(
        lower_source,
        lower_target,
        lower_matrix,
        (template.shape[1], template.shape[0]),
        limit=6,
    )
    if len(upper_selected) < 4 or len(lower_selected) < 4:
        raise RuntimeError("upper/lower fits lack distributed structural anchors")
    upper_source, upper_target = upper_source[upper_selected], upper_target[upper_selected]
    lower_source, lower_target = lower_source[lower_selected], lower_target[lower_selected]
    upper_matrix = diagonal_fit(upper_source, upper_target)
    lower_matrix = diagonal_fit(lower_source, lower_target)
    blend = [
        int(round(np.quantile(source[:, 1], 0.42))),
        int(round(np.quantile(source[:, 1], 0.58))),
    ]
    if blend[1] <= blend[0]:
        blend[1] = blend[0] + 1
    piecewise = {
        "type": "vertical_blend_diagonal_affines",
        "upper_matrix": upper_matrix.tolist(),
        "lower_matrix": lower_matrix.tolist(),
        "source_y_blend": blend,
        "upper_source": "automatic_upper_distributed_structure_matches",
        "lower_source": "automatic_lower_distributed_structure_matches",
    }
    selected_source = np.vstack((upper_source, lower_source))
    selected_target = np.vstack((upper_target, lower_target))
    residual = np.linalg.norm(_piecewise_predict(piecewise, selected_source) - selected_target, axis=1)
    span = np.ptp(selected_source, axis=0)
    metrics = {
        "point_pair_count": int(len(selected_source)),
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
    return piecewise, selected_source, selected_target, metrics


def _global_diagonal_with_uniform_inlier_fallback(
    source: np.ndarray,
    target: np.ndarray,
    template: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fit X/Y scaling, using uniform inliers only when diagonal RANSAC is sparse."""
    try:
        matrix, inlier_source, inlier_target = diagonal_ransac(source, target, threshold=7.0)
        return matrix, inlier_source, inlier_target, 0
    except RuntimeError as diagonal_error:
        _uniform_matrix, joined = uniform_ransac(
            source,
            target,
            seed=seed,
            inlier_threshold=8.0,
        )
        inlier_source, inlier_target = joined[:, :2], joined[:, 2:]
        selected = select_spread(
            inlier_source,
            inlier_target,
            _uniform_matrix,
            (template.shape[1], template.shape[0]),
            limit=12,
        )
        if len(selected) < 6:
            raise RuntimeError(f"{diagonal_error}; uniform inliers lack six distributed anchors")
        inlier_source, inlier_target = inlier_source[selected], inlier_target[selected]
        matrix = diagonal_fit(inlier_source, inlier_target)
        return matrix, inlier_source, inlier_target, int(len(joined))


def calibrate_one(
    layout: int,
    floor: str,
    route_features: tuple[list[cv2.KeyPoint], np.ndarray],
    route_image: np.ndarray,
    runtime_record: dict[str, Any] | None,
) -> dict[str, Any]:
    map_id = f"nightmare_{layout:02d}_{floor}"
    template_path = clean_template_path(DEFAULT_CLEAN_ROOT, layout, floor)
    template = read_image(template_path)
    source_keypoints, source_descriptors = make_features(template, structure_mask(template, threshold=20))
    source, target = mutual_matches(source_keypoints, source_descriptors, *route_features, ratio=0.78)
    matrix, inlier_source, inlier_target, uniform_fallback_inliers = _global_diagonal_with_uniform_inlier_fallback(
        source,
        target,
        template,
        seed=layout * 10 + FLOORS.index(floor),
    )
    selected = select_spread(
        inlier_source,
        inlier_target,
        matrix,
        (template.shape[1], template.shape[0]),
        limit=12,
    )
    if len(selected) < 6:
        raise RuntimeError("fewer than six distributed structural point pairs")
    selected_source, selected_target = inlier_source[selected], inlier_target[selected]
    matrix = diagonal_fit(selected_source, selected_target)
    global_metrics = _matrix_metrics(selected_source, selected_target, matrix, template)
    span = global_metrics["source_span_fraction"]
    if float(span[0]) < 0.22 or float(span[1]) < 0.18:
        raise RuntimeError(f"distributed pairs do not cover enough structure: {span}")
    global_structure_residual = _forward_structure_residual(template, route_image, matrix=matrix)
    global_metrics["structure_forward_residual_px"] = global_structure_residual
    record = {
        "route_image": str(route_path(layout)),
        "template_image": str(template_path),
        "matrix": matrix.tolist(),
        "template_points": selected_source.tolist(),
        "route_points": selected_target.tolist(),
        "source": "lianghapi_diagonal_scale_ransac_distributed_points",
        "fit_model": "independent_x_y_scale_and_translation_no_rotation_no_shear",
        "metrics": {
            **global_metrics,
            "diagonal_ransac_inlier_count": int(len(inlier_source)),
            "uniform_inlier_seed_count": uniform_fallback_inliers or None,
        },
        "model_candidates": {
            "global_diagonal": {
                "structure_forward_residual_px": global_structure_residual,
                "metrics": global_metrics,
            }
        },
    }
    selected_kind = "global_diagonal"
    selected_residual = global_structure_residual
    try:
        piecewise, piecewise_source, piecewise_target, piecewise_metrics = _fit_auto_piecewise(
            inlier_source,
            inlier_target,
            template,
        )
        piecewise_structure_residual = _forward_structure_residual(
            template,
            route_image,
            piecewise=piecewise,
        )
        piecewise_metrics["structure_forward_residual_px"] = piecewise_structure_residual
        record["model_candidates"]["automatic_piecewise"] = {
            "structure_forward_residual_px": piecewise_structure_residual,
            "metrics": piecewise_metrics,
            "piecewise": piecewise,
        }
        required = max(
            PIECEWISE_MIN_IMPROVEMENT_PX,
            global_structure_residual * PIECEWISE_MIN_IMPROVEMENT_RATIO,
        )
        if piecewise_structure_residual <= global_structure_residual - required:
            record.update(
                {
                    "matrix": piecewise["lower_matrix"],
                    "template_points": piecewise_source.tolist(),
                    "route_points": piecewise_target.tolist(),
                    "piecewise": piecewise,
                    "source": "lianghapi_auto_piecewise_vertical_structure_residual_selected",
                    "fit_model": "piecewise_diagonal_scale_and_translation_no_rotation_no_shear",
                    "metrics": piecewise_metrics,
                }
            )
            selected_kind = "automatic_piecewise"
            selected_residual = piecewise_structure_residual
    except Exception as exc:
        record["model_candidates"]["automatic_piecewise"] = {"unavailable": str(exc)}
    runtime_piecewise = runtime_record.get("piecewise") if isinstance(runtime_record, dict) else None
    if isinstance(runtime_piecewise, dict):
        try:
            manual_structure_residual = _forward_structure_residual(
                template,
                route_image,
                piecewise=runtime_piecewise,
            )
            record["model_candidates"]["existing_manual_piecewise"] = {
                "structure_forward_residual_px": manual_structure_residual,
                "metrics": runtime_record.get("metrics", {}),
                "piecewise": runtime_piecewise,
            }
            required = max(
                PIECEWISE_MIN_IMPROVEMENT_PX,
                selected_residual * PIECEWISE_MIN_IMPROVEMENT_RATIO,
            )
            if manual_structure_residual <= selected_residual - required:
                record.update(
                    {
                        "matrix": runtime_piecewise.get("lower_matrix", runtime_record.get("matrix")),
                        "template_points": runtime_record.get("template_points", []),
                        "route_points": runtime_record.get("route_points", []),
                        "piecewise": runtime_piecewise,
                        "source": "lianghapi_existing_manual_piecewise_structure_residual_selected",
                        "fit_model": "piecewise_diagonal_scale_and_translation_no_rotation_no_shear",
                        "metrics": {
                            **dict(runtime_record.get("metrics", {})),
                            "structure_forward_residual_px": manual_structure_residual,
                        },
                    }
                )
                selected_kind = "existing_manual_piecewise"
                selected_residual = manual_structure_residual
        except Exception as exc:
            record["model_candidates"]["existing_manual_piecewise"] = {"unavailable": str(exc)}
    record["selection"] = {
        "selected_model": selected_kind,
        "selected_structure_forward_residual_px": selected_residual,
        "minimum_piecewise_improvement_px": PIECEWISE_MIN_IMPROVEMENT_PX,
        "minimum_piecewise_improvement_ratio": PIECEWISE_MIN_IMPROVEMENT_RATIO,
    }
    return record


def main() -> int:
    records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    runtime_payload = json.loads(RUNTIME_PATH.read_text(encoding="utf-8-sig"))
    runtime_maps = runtime_payload.get("maps") if isinstance(runtime_payload, dict) else {}
    for layout in range(1, 14):
        try:
            route = read_image(route_path(layout))
            route_features = make_features(route, lianghapi_structure_mask(route))
        except Exception as exc:
            failures.append({"layout": str(layout), "floor": "all", "error": str(exc)})
            continue
        for floor in FLOORS:
            map_id = f"nightmare_{layout:02d}_{floor}"
            first_error: Exception | None = None
            try:
                record = calibrate_one(
                    layout,
                    floor,
                    route_features,
                    route,
                    runtime_maps.get(map_id) if isinstance(runtime_maps, dict) else None,
                )
            except Exception as exc:
                first_error = exc
                try:
                    # Rebuild both feature sets before retrying. SIFT feature
                    # ordering can otherwise repeat the same sparse match set.
                    retry_route = read_image(route_path(layout))
                    retry_features = make_features(retry_route, lianghapi_structure_mask(retry_route))
                    record = calibrate_one(
                        layout,
                        floor,
                        retry_features,
                        retry_route,
                        runtime_maps.get(map_id) if isinstance(runtime_maps, dict) else None,
                    )
                except Exception as retry_exc:
                    failures.append({"layout": str(layout), "floor": floor, "error": str(retry_exc)})
                    print(f"{map_id}: FAILED after retry: {first_error}; {retry_exc}")
                    continue
            try:
                records[map_id] = record
                metrics = record["metrics"]
                print(
                    f"{map_id}: sx={metrics['scale_x']:.8f} sy={metrics['scale_y']:.8f} "
                    f"pairs={metrics['point_pair_count']} rms={metrics['rms_px']:.2f}px "
                    f"selected={record['selection']['selected_model']}"
                )
            except Exception as exc:
                failures.append({"layout": str(layout), "floor": floor, "error": str(exc)})
                print(f"{map_id}: FAILED: {exc}")
    if failures:
        recovered: list[dict[str, str]] = []
        still_failed: list[dict[str, str]] = []
        for failure in failures:
            if failure["floor"] not in FLOORS:
                still_failed.append(failure)
                continue
            layout = int(failure["layout"])
            floor = failure["floor"]
            map_id = f"nightmare_{layout:02d}_{floor}"
            last_error = failure["error"]
            for _attempt in range(6):
                try:
                    retry_route = read_image(route_path(layout))
                    retry_features = make_features(retry_route, lianghapi_structure_mask(retry_route))
                    records[map_id] = calibrate_one(
                        layout,
                        floor,
                        retry_features,
                        retry_route,
                        runtime_maps.get(map_id) if isinstance(runtime_maps, dict) else None,
                    )
                    recovered.append(failure)
                    break
                except Exception as exc:
                    last_error = str(exc)
            else:
                still_failed.append({**failure, "error": last_error})
        failures = still_failed
        for failure in recovered:
            print(f"nightmare_{int(failure['layout']):02d}_{failure['floor']}: recovered after fresh feature retry")
    if failures:
        retained: list[dict[str, str]] = []
        unresolved: list[dict[str, str]] = []
        for failure in failures:
            map_id = f"nightmare_{int(failure['layout']):02d}_{failure['floor']}"
            fallback = runtime_maps.get(map_id) if isinstance(runtime_maps, dict) else None
            if not isinstance(fallback, dict):
                unresolved.append(failure)
                continue
            record = dict(fallback)
            record["source"] = "retained_runtime_uniform_fallback_after_insufficient_diagonal_inliers"
            record["fit_model"] = "uniform_scale_and_translation_fallback"
            record["candidate_note"] = "Retained after the diagonal fit lacked enough reliable structural matches."
            record["selection"] = {
                "selected_model": "retained_uniform_fallback",
                "selected_structure_forward_residual_px": None,
                "reason": "insufficient reliable structural matches for diagonal or piecewise fitting",
            }
            records[map_id] = record
            retained.append(failure)
        failures = unresolved
        for failure in retained:
            print(f"nightmare_{int(failure['layout']):02d}_{failure['floor']}: retained runtime fallback")
    payload = {
        "version": 1,
        "description": (
            "Review-only Nightmare clean-template to Lianghapi route transforms. "
            "All floors use independent X/Y scaling plus translation; selected "
            "layouts may subsequently carry a vertically blended piecewise candidate."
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
