from __future__ import annotations

import html
import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IDENTIFIER_ROOT = PROJECT_ROOT / "game_map_identifier"
LOCALIZER_ROOT = PROJECT_ROOT / "game_map_localizer"
SEMANTIC_DEBUG_ROOT = IDENTIFIER_ROOT / "assets" / "debug" / "semantic_cv_location"
DEFAULT_PROCESSED_TEMPLATE_DIR = LOCALIZER_ROOT / "templates_processed"

if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from localize_frame import localize_image  # noqa: E402


DEFAULT_CASES = [
    "20260907_123045_263_map_26_1st",
    "20260907_123027_381_map_22_2nd",
]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _imread(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to read image: {path}")
    return image


def _imwrite(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, data = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"failed to encode image: {path}")
    data.tofile(str(path))


def _runtime_cfg(base_cfg: dict[str, Any], output_dir: Path, *, segformer_enabled: bool) -> dict[str, Any]:
    cfg = deepcopy(base_cfg)
    cfg["processed_template_dir"] = str(DEFAULT_PROCESSED_TEMPLATE_DIR)
    cfg["output_dir"] = str(output_dir)
    cfg["output_dir_direct"] = True
    cfg["save_debug_images"] = True
    cfg["save_full_debug_images"] = True
    cfg["opencv_threads"] = "auto"
    cfg["opencv_threads_max"] = 4
    cfg["semantic_cv_candidate_pool_size"] = 48
    cfg["semantic_cv_adaptive_scale_parallel_structure_coarse_enabled"] = False
    cfg["semantic_cv_deep_learning_compare_62_148_enabled"] = False
    cfg["deep_learning_model_enabled"] = bool(segformer_enabled)
    cfg["deep_learning_model_semantic_component_max"] = 2
    return cfg


def _panel(image: np.ndarray, title: str, lines: list[str], target_width: int = 980) -> np.ndarray:
    scale = min(1.0, target_width / max(1, image.shape[1]))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    header_h = 34 + 24 * len(lines)
    out = np.full((header_h + image.shape[0], image.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(out, title, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    for index, line in enumerate(lines):
        cv2.putText(out, line, (14, 55 + index * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (50, 50, 50), 1, cv2.LINE_AA)
    out[header_h:, :] = image
    return out


def _hstack(left: np.ndarray, right: np.ndarray, gap: int = 16) -> np.ndarray:
    height = max(left.shape[0], right.shape[0])
    width = left.shape[1] + gap + right.shape[1]
    out = np.full((height, width, 3), 235, dtype=np.uint8)
    out[: left.shape[0], : left.shape[1]] = left
    out[: right.shape[0], left.shape[1] + gap :] = right
    return out


def _run_case(case_name: str, mode: str, output_root: Path) -> dict[str, Any]:
    matches = sorted(SEMANTIC_DEBUG_ROOT.glob(f"{case_name}*"))
    if not matches:
        raise FileNotFoundError(f"case not found: {case_name}")
    if len(matches) > 1:
        raise ValueError(f"case name is ambiguous: {case_name} -> {[path.name for path in matches]}")
    case_dir = matches[0]
    config_path = case_dir / "config_runtime.json"
    image_path = case_dir / "input_roi.png"
    map_id = "_".join(case_dir.name.split("_")[-3:])
    if not config_path.exists() or not image_path.exists():
        raise FileNotFoundError(case_dir)
    cfg = _runtime_cfg(
        _read_json(config_path),
        output_root / case_name / mode,
        segformer_enabled=(mode == "segformer_on"),
    )
    payload = localize_image(
        str(config_path),
        str(image_path),
        map_id,
        config_data=cfg,
        write_result=True,
        emit_console=False,
    )
    return payload


def _result_lines(payload: dict[str, Any]) -> list[str]:
    timings = payload.get("timings") or {}
    segformer = payload.get("segformer_inference") or {}
    return [
        f"best={payload.get('best_position')} scale={payload.get('best_scale'):.6f} conf={payload.get('confidence'):.6f}",
        f"align={timings.get('alignment_before_player_detection_ms'):.1f}ms coarse={timings.get('coarse_match_ms'):.1f}ms total={timings.get('total_before_result_write_ms'):.1f}ms",
        f"segformer={segformer.get('status')} workflow={timings.get('segformer_workflow_ms') or 0:.1f}ms",
    ]


def _make_comparison(case_name: str, on_payload: dict[str, Any], off_payload: dict[str, Any], output_root: Path) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for key, filename in (
        ("candidates_on_template", "cv_match_candidates_comparison.png"),
        ("candidate_score_grid", "cv_match_candidate_score_grid_comparison.png"),
        ("three_state_on_original_roi", "segmentation_three_state_comparison.png"),
    ):
        on_path = Path((on_payload.get("debug_paths") or {}).get(key, ""))
        off_path = Path((off_payload.get("debug_paths") or {}).get(key, ""))
        if not on_path.exists() or not off_path.exists():
            continue
        left = _panel(_imread(on_path), "SegFormer ON", _result_lines(on_payload))
        right = _panel(_imread(off_path), "SegFormer OFF", _result_lines(off_payload))
        combined = _hstack(left, right)
        out_path = output_root / case_name / filename
        _imwrite(out_path, combined)
        outputs[key] = str(out_path)
    return outputs


def _write_html(output_root: Path, summary: dict[str, Any]) -> Path:
    rows = []
    for case_name, item in summary["cases"].items():
        rows.append(f"<h2>{html.escape(case_name)}</h2>")
        rows.append("<table><tr><th>Mode</th><th>Best</th><th>Confidence</th><th>Align ms</th><th>Coarse ms</th><th>SegFormer ms</th></tr>")
        for mode in ("segformer_on", "segformer_off"):
            payload = item[mode]
            timings = payload["timings"]
            rows.append(
                "<tr>"
                f"<td>{mode}</td>"
                f"<td>{html.escape(str(payload['best_position']))}</td>"
                f"<td>{payload['confidence']:.6f}</td>"
                f"<td>{timings.get('alignment_before_player_detection_ms', 0):.1f}</td>"
                f"<td>{timings.get('coarse_match_ms', 0):.1f}</td>"
                f"<td>{timings.get('segformer_workflow_ms') or 0:.1f}</td>"
                "</tr>"
            )
        rows.append("</table>")
        for label, path in item["comparisons"].items():
            rel = Path(path).relative_to(output_root).as_posix()
            rows.append(f"<h3>{html.escape(label)}</h3><img src='{html.escape(rel)}'>")
    page = """<!doctype html>
<html><head><meta charset="utf-8"><title>SegFormer CV Match Comparison</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#f4f5f7;color:#20242a}
h1{font-size:22px} h2{margin-top:32px} h3{margin:20px 0 8px}
table{border-collapse:collapse;background:white;margin:10px 0 18px} th,td{border:1px solid #ccd2da;padding:6px 10px;font-size:13px}
img{max-width:100%%;height:auto;border:1px solid #ccd2da;background:white;display:block;margin-bottom:18px}
</style></head><body>
<h1>SegFormer ON/OFF CV Match Comparison</h1>
%s
</body></html>""" % "\n".join(rows)
    path = output_root / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render SegFormer ON/OFF CV match comparisons for selected cases.")
    parser.add_argument("--cases", default=",".join(DEFAULT_CASES), help="Comma-separated exact or prefix case names.")
    args = parser.parse_args()
    case_names = [item.strip() for item in str(args.cases).split(",") if item.strip()]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = IDENTIFIER_ROOT / "assets" / "debug" / f"segformer_changed_cv_match_review_{stamp}"
    output_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"output_root": str(output_root), "cases": {}}
    for case_name in case_names:
        on_payload = _run_case(case_name, "segformer_on", output_root)
        off_payload = _run_case(case_name, "segformer_off", output_root)
        comparisons = _make_comparison(case_name, on_payload, off_payload, output_root)
        summary["cases"][case_name] = {
            "segformer_on": {
                "best_position": on_payload.get("best_position"),
                "best_scale": on_payload.get("best_scale"),
                "confidence": on_payload.get("confidence"),
                "timings": on_payload.get("timings") or {},
                "debug_paths": on_payload.get("debug_paths") or {},
            },
            "segformer_off": {
                "best_position": off_payload.get("best_position"),
                "best_scale": off_payload.get("best_scale"),
                "confidence": off_payload.get("confidence"),
                "timings": off_payload.get("timings") or {},
                "debug_paths": off_payload.get("debug_paths") or {},
            },
            "comparisons": comparisons,
        }
    html_path = _write_html(output_root, summary)
    summary["html"] = str(html_path)
    (output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
