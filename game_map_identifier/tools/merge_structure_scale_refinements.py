from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "assets" / "debug" / "manual_scale_calibration"
INPUTS = [
    BASE / "manual_scale_alignment_refinement_20260801.json",
    BASE / "manual_scale_structure_only_refinement_20260801.json",
    BASE / "low_confidence_structure_scale_extension_20260801.json",
]
OUTPUT = BASE / "manual_scale_structure_only_final_20260801.json"
REVIEW = BASE / "manual_scale_structure_only_final_review_20260801.json"


def read(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def main() -> int:
    reports = [read(path) for path in INPUTS]
    map_ids = list(reports[0]["layouts"])
    layouts = {}
    review = {}
    for map_id in map_ids:
        rows = {}
        roi_path = None
        for report in reports:
            item = report.get("layouts", {}).get(map_id)
            if not item:
                continue
            roi_path = item.get("roi_path") or roi_path
            for row in item.get("candidates", []):
                if row.get("failed"):
                    continue
                key = round(float(row["scale"]), 9)
                existing = rows.get(key)
                if existing is None or float(row["alignment_score"]) > float(existing["alignment_score"]):
                    rows[key] = row
        candidates = sorted(rows.values(), key=lambda row: row["scale"])
        best = max(candidates, key=lambda row: row["alignment_score"])
        ranked = sorted(candidates, key=lambda row: row["alignment_score"], reverse=True)
        separated = []
        for row in ranked:
            if all(abs(float(row["scale"]) - float(old["scale"])) >= 0.003 for old in separated):
                separated.append(row)
            if len(separated) >= 5:
                break
        layouts[map_id] = {
            "scale": float(best["scale"]),
            "alignment_score": float(best["alignment_score"]),
            "alignment_margin": float(best["alignment_margin"]),
            "best_position_processed_template": best["best_position_processed_template"],
            "display_translation": best["display_translation"],
            "alternative_structure_peaks": separated,
            "point_error_used": False,
            "use_calibration_translation": False,
            "use_calibration_rotation": False,
            "use_calibration_affine": False,
        }
        if roi_path is None:
            raise RuntimeError(f"missing ROI path: {map_id}")
        scale = float(best["scale"])
        tx, ty = best["display_translation"]
        review[map_id] = {
            "status": "needs_manual_confirmation",
            "scale": scale,
            "method": "structure_only_multi_range_global_scale_translation_search",
            "sample_dir": str(Path(roi_path).parent),
            "roi_path": roi_path,
            "alignment_score": float(best["alignment_score"]),
            "alignment_margin": float(best["alignment_margin"]),
            "initial_scale_translation_affine": [[scale, 0.0, float(tx)], [0.0, scale, float(ty)]],
        }
        print(
            f"{map_id}: scale={scale:.9f} score={best['alignment_score']:.4f} "
            f"margin={best['alignment_margin']:.4f}"
        )
    OUTPUT.write_text(
        json.dumps(
            {
                "version": 1,
                "description": "Final candidates selected only by map structure alignment across all search ranges.",
                "point_error_used": False,
                "layouts": layouts,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    REVIEW.write_text(
        json.dumps(
            {
                "version": 1,
                "description": "Visual review only; translation is freshly searched for each structure-selected scale.",
                "layouts": review,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved: {OUTPUT}")
    print(f"saved: {REVIEW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
