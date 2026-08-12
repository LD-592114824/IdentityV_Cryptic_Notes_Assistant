from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fit_manual_scale_queue import _fit_no_rotation, _fit_similarity


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "assets" / "debug" / "manual_scale_calibration"
MAP_IDS = ["map_19_2nd", "map_20_2nd", "map_21_1st", "map_26_2nd"]
OUTPUT = BASE / "precise_manual_scale_fit_report_20260801.json"


def read(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def main() -> int:
    layouts = {}
    for map_id in MAP_IDS:
        path = BASE / map_id / "manual_precise_point_pairs.json"
        transform = read(path)["transforms"]["manual_precise_roi"]
        source = np.asarray(transform["unknown_points"], dtype=np.float64)
        target = np.asarray(transform["template_points"], dtype=np.float64)
        scale, translation, residual_vectors = _fit_no_rotation(source, target)
        errors = np.linalg.norm(residual_vectors, axis=1)
        leave_one_out = []
        for omitted in range(len(source)):
            selected = np.arange(len(source)) != omitted
            loo_scale, _translation, _residuals = _fit_no_rotation(source[selected], target[selected])
            leave_one_out.append(loo_scale)
        layouts[map_id] = {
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
            "source_point_pairs": str(path),
            "use_calibration_translation": False,
            "use_calibration_rotation": False,
            "use_calibration_affine": False,
        }
        item = layouts[map_id]
        print(
            f"{map_id}: scale={scale:.12f} rms={item['rms_residual_px']:.3f} "
            f"max={item['max_residual_px']:.3f} residuals="
            + ",".join(f"{value:.3f}" for value in item["residuals_px"])
        )
    OUTPUT.write_text(
        json.dumps(
            {
                "version": 1,
                "description": "Precise zoom-assisted point-pair scale fits; non-scale transform terms are diagnostics only.",
                "layouts": layouts,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
