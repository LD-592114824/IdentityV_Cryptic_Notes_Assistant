from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fit_manual_scale_queue import _fit_no_rotation, _fit_similarity


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "assets" / "debug" / "manual_scale_calibration" / "map_26_2nd"
SOURCE = BASE / "manual_precise_retry_point_pairs.json"
OUTPUT = BASE / "manual_precise_retry_scale_fit.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit a scale-only map_26_2nd point-pair calibration.")
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--transform-key", default="manual_precise_retry_roi")
    args = parser.parse_args()
    source_path = Path(args.source)
    output_path = Path(args.output)
    with source_path.open("r", encoding="utf-8-sig") as file:
        transform = json.load(file)["transforms"][args.transform_key]
    source = np.asarray(transform["unknown_points"], dtype=np.float64)
    target = np.asarray(transform["template_points"], dtype=np.float64)
    scale, translation, residual_vectors = _fit_no_rotation(source, target)
    errors = np.linalg.norm(residual_vectors, axis=1)
    leave_one_out = []
    for omitted in range(len(source)):
        selected = np.arange(len(source)) != omitted
        value, _translation, _residuals = _fit_no_rotation(source[selected], target[selected])
        leave_one_out.append(value)
    result = {
        "layout": "map_26_2nd",
        "source_point_pairs": str(source_path),
        "model": "isotropic_scale_translation_no_rotation",
        "scale": scale,
        "point_count": int(len(source)),
        "rms_residual_px": float(np.sqrt(np.mean(errors**2))),
        "max_residual_px": float(np.max(errors)),
        "residuals_px": errors.tolist(),
        "residual_vectors_px": residual_vectors.tolist(),
        "source_point_span_px": np.ptp(source, axis=0).tolist(),
        "template_point_span_px": np.ptp(target, axis=0).tolist(),
        "leave_one_out_scales": leave_one_out,
        "leave_one_out_scale_range": float(max(leave_one_out) - min(leave_one_out)),
        "diagnostic_similarity": _fit_similarity(source, target),
        "translation_diagnostic_only": translation.tolist(),
        "use_calibration_translation": False,
        "use_calibration_rotation": False,
        "use_calibration_affine": False,
    }
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
