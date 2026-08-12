from __future__ import annotations

import json
import math
import re
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_ROOT = ROOT / "assets" / "debug" / "manual_scale_calibration"
QUEUE_PATH = CALIBRATION_ROOT / "recalibration_queue_20260801.json"
REPORT_PATH = CALIBRATION_ROOT / "manual_scale_fit_report_20260801.json"


def _read_json(path: Path) -> tuple[dict, bool]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(text), False
    except json.JSONDecodeError:
        # Historical mojibake can leave a single backslash before map_... in metadata paths.
        repaired = re.sub(r"(?<!\\)\\(?=map_[0-9]{2}_(?:1st|2nd)\.png)", r"\\\\", text)
        return json.loads(repaired), True


def _fit_no_rotation(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    centered_source = source - source_center
    centered_target = target - target_center
    denominator = float(np.sum(centered_source * centered_source))
    if denominator <= 1e-9:
        raise RuntimeError("source points do not span enough distance")
    scale = float(np.sum(centered_source * centered_target) / denominator)
    translation = target_center - scale * source_center
    residual_vectors = scale * source + translation - target
    return scale, translation, residual_vectors


def _fit_similarity(source: np.ndarray, target: np.ndarray) -> dict:
    matrix, _inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
    if matrix is None:
        return {}
    predicted = cv2.transform(source.reshape(1, -1, 2).astype(np.float64), matrix).reshape(-1, 2)
    errors = np.linalg.norm(predicted - target, axis=1)
    a = float(matrix[0, 0])
    b = float(matrix[1, 0])
    return {
        "scale": float(math.hypot(a, b)),
        "rotation_degrees": float(math.degrees(math.atan2(b, a))),
        "rms_residual_px": float(np.sqrt(np.mean(errors**2))),
        "max_residual_px": float(np.max(errors)),
    }


def _fit_one(map_id: str, path: Path) -> dict:
    data, repaired_metadata_escape = _read_json(path)
    transform = data["transforms"]["manual_selected_roi"]
    source = np.asarray(transform["unknown_points"], dtype=np.float64)
    target = np.asarray(transform["template_points"], dtype=np.float64)
    if len(source) != len(target) or len(source) < 3:
        raise RuntimeError(f"invalid point pairs: source={len(source)} target={len(target)}")
    scale, translation, residual_vectors = _fit_no_rotation(source, target)
    errors = np.linalg.norm(residual_vectors, axis=1)
    leave_one_out = []
    for omitted in range(len(source)):
        selected = np.arange(len(source)) != omitted
        loo_scale, _loo_translation, _loo_residuals = _fit_no_rotation(source[selected], target[selected])
        leave_one_out.append(loo_scale)
    source_span = np.ptp(source, axis=0)
    target_span = np.ptp(target, axis=0)
    similarity = _fit_similarity(source, target)
    loo_range = float(max(leave_one_out) - min(leave_one_out))
    rms = float(np.sqrt(np.mean(errors**2)))
    maximum = float(np.max(errors))
    rotation = abs(float(similarity.get("rotation_degrees", 0.0)))
    if rms <= 1.5 and maximum <= 2.5 and rotation <= 0.5 and loo_range <= 0.003:
        quality = "good"
    elif rms <= 3.0 and maximum <= 5.0 and rotation <= 1.0 and loo_range <= 0.008:
        quality = "review"
    else:
        quality = "recalibrate_points"
    return {
        "map_id": map_id,
        "source_point_pairs": str(path),
        "point_count": int(len(source)),
        "model": "isotropic_scale_translation_no_rotation",
        "scale": scale,
        "translation_diagnostic_only": translation.tolist(),
        "rms_residual_px": rms,
        "max_residual_px": maximum,
        "residuals_px": errors.tolist(),
        "residual_vectors_px": residual_vectors.tolist(),
        "source_point_span_px": source_span.tolist(),
        "template_point_span_px": target_span.tolist(),
        "leave_one_out_scales": leave_one_out,
        "leave_one_out_scale_range": loo_range,
        "diagnostic_similarity": similarity,
        "metadata_escape_repaired_for_read": repaired_metadata_escape,
        "quality": quality,
        "use_calibration_translation": False,
        "use_calibration_rotation": False,
        "use_calibration_affine": False,
    }


def main() -> int:
    queue, _repaired = _read_json(QUEUE_PATH)
    layouts = {}
    failures = {}
    for map_id in queue["scale_recalibration"]:
        path = CALIBRATION_ROOT / map_id / "manual_selected_point_pairs.json"
        try:
            layouts[map_id] = _fit_one(map_id, path)
            item = layouts[map_id]
            print(
                f"{map_id}: scale={item['scale']:.12f} rms={item['rms_residual_px']:.3f} "
                f"max={item['max_residual_px']:.3f} rotation={item['diagnostic_similarity'].get('rotation_degrees', 0.0):.3f} "
                f"loo_range={item['leave_one_out_scale_range']:.6f} quality={item['quality']}"
            )
        except Exception as exc:
            failures[map_id] = str(exc)
            print(f"{map_id}: FAILED {exc}")
    report = {
        "version": 1,
        "description": "Manual point-pair scale fits. Translation, rotation, and affine terms are diagnostics only.",
        "layouts": layouts,
        "failures": failures,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {REPORT_PATH}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
