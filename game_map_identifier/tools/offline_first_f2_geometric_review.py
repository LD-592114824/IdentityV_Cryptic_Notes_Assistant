from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


PACKAGE = Path(r"C:\Users\LD\Desktop\摸金工具\IdentityV_Cryptic_Notes_Assistant_V4.3")
LOCATION_ROOT = PACKAGE / "assets" / "debug" / "semantic_cv_location"
LOCALIZER = PACKAGE / "game_map_localizer" / "GameMapLocalizer.exe"
CASES = {
    "after_f8_first_f2": "20260809_131017_616_map_09_1st",
    "after_f5_first_f2": "20260809_131254_784_map_09_1st",
}
OUT = PACKAGE / "assets" / "debug" / "first_f2_geometric_review_offline"


def run(case: str, source_name: str, review: bool) -> dict:
    source = LOCATION_ROOT / source_name
    runtime = json.loads((source / "config_runtime.json").read_text(encoding="utf-8-sig"))
    runtime["fixed_scale"] = float(json.loads((source / "result.json").read_text(encoding="utf-8-sig")).get("best_scale") or 0.8344938755)
    runtime["geometric_review_enabled"] = review
    runtime["enable_particle_filter"] = False
    runtime["save_debug_images"] = False
    runtime["save_full_debug_images"] = False
    output = OUT / case / ("review" if review else "fast")
    output.mkdir(parents=True, exist_ok=True)
    runtime["output_dir"] = str(output)
    runtime["output_dir_direct"] = True
    config_path = output / "config.json"
    config_path.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
    image_path = source / "input_roi.png"
    subprocess.run(
        [str(LOCALIZER), "--config", str(config_path), "--image", str(image_path), "--map-id", "map_14_1st"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    result_path = output / "result.json"
    return json.loads(result_path.read_text(encoding="utf-8-sig"))


def render(case: str, source_name: str, fast: dict, review: dict) -> Path:
    source = LOCATION_ROOT / source_name
    roi = cv2.imdecode(np.fromfile(source / "input_roi.png", dtype=np.uint8), cv2.IMREAD_COLOR)
    template_path = PACKAGE / "assets" / "clean_templates" / "first_floor" / "map_09_1st.png"
    template = cv2.imdecode(np.fromfile(template_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    panels = []
    for label, result, color in (("FAST FIXED-SCALE", fast, (40, 170, 255)), ("BIDIRECTIONAL CHAMFER + PENALTY", review, (70, 220, 120))):
        position = result["best_position"]
        scale = float(result["best_scale"])
        bbox = result.get("observation_bbox", [0, 0, roi.shape[1], roi.shape[0]])
        crop = result.get("crop_offset", [0, 0])
        matrix = np.float32([[scale, 0, float(position[0]) - scale * float(bbox[0]) + float(crop[0])], [0, scale, float(position[1]) - scale * float(bbox[1]) + float(crop[1])]])
        warped = cv2.warpAffine(roi, matrix, (template.shape[1], template.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpAffine(np.full(roi.shape[:2], 255, np.uint8), matrix, (template.shape[1], template.shape[0]), flags=cv2.INTER_NEAREST) > 0
        panel = template.copy()
        blended = cv2.addWeighted(template, 0.48, warped, 0.52, 0)
        panel[mask] = blended[mask]
        cv2.putText(panel, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.82, color, 2, cv2.LINE_AA)
        cv2.putText(panel, f"position={position} scale={scale:.6f} score={float(result.get('top_k_candidates',[{}])[0].get('score', 0.0)):.4f}", (18, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 250), 1, cv2.LINE_AA)
        panels.append(cv2.resize(panel, (700, 700), interpolation=cv2.INTER_AREA))
    comparison = np.hstack(panels)
    out = OUT / f"{case}_alignment_comparison.png"
    cv2.imencode(".png", comparison)[1].tofile(str(out))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for case, source_name in CASES.items():
        fast = run(case, source_name, False)
        review = run(case, source_name, True)
        report[case] = {"source": source_name, "fast": fast, "review": review, "visualization": str(render(case, source_name, fast, review))}
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for case, item in report.items():
        print(case, item["visualization"])
        print("fast", item["fast"].get("best_position"), item["fast"].get("best_scale"), item["fast"].get("top_k_candidates", [{}])[0].get("score"))
        print("review", item["review"].get("best_position"), item["review"].get("best_scale"), item["review"].get("top_k_candidates", [{}])[0].get("score"))


if __name__ == "__main__":
    main()
