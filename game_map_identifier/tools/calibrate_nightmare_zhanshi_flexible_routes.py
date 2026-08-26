"""Create review-only flexible Nightmare Zhanshi template-to-route candidates."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import calibrate_nightmare_lianghapi_flexible_routes as flexible
from calibrate_nightmare_zhanshi_route_affines import (
    DEFAULT_CLEAN_ROOT,
    FLOORS,
    make_features,
    read_image,
    structure_mask,
)


ROOT = Path(__file__).resolve().parents[1]
ROUTE_ROOT = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\route\zhanshi")
OUT_PATH = ROOT / "config" / "nightmare_zhanshi_route_map_affines_candidates.json"
RUNTIME_PATH = ROOT / "config" / "nightmare_zhanshi_route_map_affines.json"


def route_path(layout: int) -> Path:
    path = ROUTE_ROOT / f"{layout}.jpg"
    if not path.is_file():
        raise FileNotFoundError(f"missing Zhanshi route map: {path}")
    return path


def route_structure_mask(image):
    return structure_mask(image, threshold=20)


def calibrate_with_retries(
    layout: int,
    floor: str,
    runtime_record: dict[str, Any] | None,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for _attempt in range(7):
        try:
            route = read_image(route_path(layout))
            features = make_features(route, route_structure_mask(route))
            return flexible.calibrate_one(layout, floor, features, route, runtime_record)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"could not calibrate after fresh feature retries: {last_error}")


def fallback_from_existing_pairs(
    layout: int,
    floor: str,
    runtime_record: dict[str, Any],
    failure_reason: str,
) -> dict[str, Any]:
    """Upgrade an established distributed-pair record to a global X/Y model."""
    source = np.asarray(runtime_record.get("template_points"), dtype=np.float64)
    target = np.asarray(runtime_record.get("route_points"), dtype=np.float64)
    if source.ndim != 2 or target.shape != source.shape or len(source) < 6:
        raise RuntimeError("runtime fallback has no distributed point pairs")
    template_path = Path(str(runtime_record["template_image"]))
    template = read_image(template_path)
    route = read_image(route_path(layout))
    matrix = flexible.diagonal_fit(source, target)
    metrics = flexible._matrix_metrics(source, target, matrix, template)
    residual = flexible._forward_structure_residual(template, route, matrix=matrix)
    metrics["structure_forward_residual_px"] = residual
    return {
        "route_image": str(route_path(layout)),
        "template_image": str(template_path),
        "matrix": matrix.tolist(),
        "template_points": source.tolist(),
        "route_points": target.tolist(),
        "source": "zhanshi_diagonal_scale_from_existing_distributed_pairs",
        "fit_model": "independent_x_y_scale_and_translation_no_rotation_no_shear",
        "metrics": metrics,
        "model_candidates": {
            "global_diagonal": {
                "structure_forward_residual_px": residual,
                "metrics": metrics,
                "pair_source": "existing_runtime_distributed_pairs",
            },
            "automatic_piecewise": {
                "unavailable": "new structural matching had insufficient distributed points for separate upper/lower fits",
            },
        },
        "selection": {
            "selected_model": "global_diagonal",
            "selected_structure_forward_residual_px": residual,
            "reason": "global X/Y refit from existing distributed points after fresh SIFT matching remained sparse",
        },
        "candidate_note": failure_reason,
    }


def main() -> int:
    # Reuse the model fitting implementation while replacing only its route
    # source and structure mask for the combined Zhanshi artwork.
    flexible.route_path = route_path
    flexible.lianghapi_structure_mask = route_structure_mask
    flexible.RUNTIME_PATH = RUNTIME_PATH
    runtime_payload = json.loads(RUNTIME_PATH.read_text(encoding="utf-8-sig"))
    runtime_maps = runtime_payload.get("maps") if isinstance(runtime_payload, dict) else {}
    records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for layout in range(1, 14):
        for floor in FLOORS:
            map_id = f"nightmare_{layout:02d}_{floor}"
            try:
                record = calibrate_with_retries(
                    layout,
                    floor,
                    runtime_maps.get(map_id) if isinstance(runtime_maps, dict) else None,
                )
                records[map_id] = record
                metrics = record["metrics"]
                print(
                    f"{map_id}: rms={metrics['rms_px']:.2f}px "
                    f"selected={record['selection']['selected_model']}"
                )
            except Exception as exc:
                failures.append({"layout": str(layout), "floor": floor, "error": str(exc)})
                print(f"{map_id}: FAILED: {exc}")
    if failures:
        recovered: list[dict[str, str]] = []
        unresolved: list[dict[str, str]] = []
        for failure in failures:
            layout = int(failure["layout"])
            floor = failure["floor"]
            map_id = f"nightmare_{layout:02d}_{floor}"
            existing = runtime_maps.get(map_id) if isinstance(runtime_maps, dict) else None
            if not isinstance(existing, dict):
                unresolved.append(failure)
                continue
            try:
                records[map_id] = fallback_from_existing_pairs(layout, floor, existing, failure["error"])
                recovered.append(failure)
            except Exception as exc:
                unresolved.append({**failure, "error": f"{failure['error']}; fallback: {exc}"})
        failures = unresolved
        for failure in recovered:
            print(f"nightmare_{int(failure['layout']):02d}_{failure['floor']}: recovered from existing distributed pairs")
    payload = {
        "version": 1,
        "description": (
            "Review-only Nightmare clean-template to Zhanshi route transforms. "
            "Every floor evaluates a global independent-X/Y-scale transform and "
            "a vertically blended piecewise candidate; structure residual selects the result."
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
