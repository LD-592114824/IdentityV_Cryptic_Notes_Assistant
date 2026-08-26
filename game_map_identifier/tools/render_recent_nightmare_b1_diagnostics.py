from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


IDENTIFIER_ROOT = Path(__file__).resolve().parents[1]
LOCALIZER_ROOT = IDENTIFIER_ROOT.parent / "game_map_localizer"
if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from localize_frame import localize_image


DEFAULT_CAPTURE_ROOT = IDENTIFIER_ROOT / "assets" / "debug" / "semantic_cv_location"
DEFAULT_OUTPUT_ROOT = IDENTIFIER_ROOT / "assets" / "debug" / "b1_visual_review"
TOP_RIGHT_TAB_IGNORE = [0.71, 0.0, 0.29, 0.13]


def recorded_score(run: Path) -> float:
    path = run / "scale_result.json"
    if not path.exists():
        return float("inf")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        candidates = data.get("top_k_candidates") or []
        return float(candidates[0].get("score")) if candidates else float("inf")
    except (OSError, ValueError, TypeError, IndexError):
        return float("inf")


def selected_b1_runs(root: Path, count: int) -> list[Path]:
    runs = [
        path
        for path in root.iterdir()
        if path.is_dir()
        and path.name.endswith("_b1")
        and (path / "input_roi.png").is_file()
        and (path / "scale_result.json").is_file()
    ]
    if len(runs) <= count:
        return sorted(runs, key=lambda path: path.stat().st_mtime, reverse=True)

    # Keep the current session visible, but deliberately stratify the balance
    # over recorded quality so failures are not hidden by many recent high-score runs.
    newest = sorted(runs, key=lambda path: path.stat().st_mtime, reverse=True)
    by_score = sorted(runs, key=recorded_score)
    selected: list[Path] = []

    def add(items: list[Path]) -> None:
        for item in items:
            if item not in selected and len(selected) < count:
                selected.append(item)

    latest_count = min(8, count)
    add(newest[:latest_count])
    remaining = count - len(selected)
    low_count = min(max(1, remaining // 2), len(by_score))
    add(by_score[:low_count])
    remaining = count - len(selected)
    if remaining > 0:
        # Evenly cover the remaining score distribution, including middle
        # quality and otherwise under-represented layouts.
        indices = np.linspace(0, len(by_score) - 1, num=max(remaining * 3, 1), dtype=int)
        add([by_score[int(index)] for index in indices])
    if len(selected) < count:
        add(newest)
    return selected[:count]


def fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), (20, 27, 36), dtype=np.uint8)
    if image.size == 0:
        return canvas
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def mask_preview(corridor: np.ndarray, room: np.ndarray, edge: np.ndarray) -> np.ndarray:
    preview = np.full((*corridor.shape, 3), (16, 22, 31), dtype=np.uint8)
    preview[corridor > 0] = (176, 151, 91)
    preview[room > 0] = (94, 133, 176)
    preview[edge > 0] = (80, 225, 245)
    return preview


def label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int] = (235, 235, 235),
) -> None:
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def metric_text(serial: int, run: Path, result: dict) -> list[str]:
    candidates = result.get("top_k_candidates") or []
    best = candidates[0] if candidates else {}
    review = result.get("semantic_component_review") or {}
    player = result.get("player_roi_original")
    position = best.get("top_left") or [None, None]
    return [
        f"#{serial:02d}  {run.name}",
        f"score {float(best.get('score') or 0):.3f}  conf {float(result.get('confidence') or 0):.3f}",
        f"C {float(best.get('corridor_score') or 0):.3f}  R {float(best.get('room_score') or 0):.3f}  E {float(best.get('edge_score') or 0):.3f}",
        f"scale {float(result.get('best_scale') or 0):.4f}  xy {position[0]},{position[1]}",
        f"components {review.get('total_components', '?')}  player {'yes' if player else 'no'}",
    ]


def render_run(serial: int, run: Path, output_root: Path) -> tuple[np.ndarray, dict]:
    runtime = json.loads((run / "config_runtime.json").read_text(encoding="utf-8-sig"))
    runtime["output_dir"] = str((output_root / run.name).resolve())
    runtime["output_dir_direct"] = True
    runtime["save_debug_images"] = True
    runtime["save_full_debug_images"] = True
    runtime["early_structure_overlay_enabled"] = False
    # Replay the current production UI exclusion rather than the historical
    # run configuration, which began too far right and left part of the B1 tab.
    runtime["static_ignore_rois"] = [TOP_RIGHT_TAB_IGNORE, [0.0, 0.86, 1.0, 0.14]]
    image_path = run / "input_roi.png"
    map_id = run.name.split("_")[-3] if False else "_".join(run.name.split("_")[-3:])
    # Directory names begin with a timestamp and end in the concrete floor map id.
    marker = "_nightmare_"
    map_id = "nightmare_" + run.name.split(marker, 1)[1]
    result = localize_image(
        config_path="",
        image_path=str(image_path),
        map_id=map_id,
        config_data=runtime,
        write_result=True,
        emit_console=False,
    )
    debug = result.get("debug_paths") or {}
    roi = cv2.imread(debug["roi"], cv2.IMREAD_COLOR)
    corridor = cv2.imread(debug["corridor_mask"], cv2.IMREAD_GRAYSCALE)
    room = cv2.imread(debug["room_mask"], cv2.IMREAD_GRAYSCALE)
    edge = cv2.imread(debug["edge_mask"], cv2.IMREAD_GRAYSCALE)
    aligned = cv2.imread(debug["candidates_on_template"], cv2.IMREAD_COLOR)
    if any(value is None for value in (roi, corridor, room, edge, aligned)):
        raise RuntimeError(f"missing diagnostic image for {run.name}")
    tile_width, tile_height, header_height = 340, 236, 102
    row = np.full((header_height + tile_height, tile_width * 3, 3), (11, 16, 24), dtype=np.uint8)
    for index, source in enumerate((roi, mask_preview(corridor, room, edge), aligned)):
        row[header_height:, index * tile_width : (index + 1) * tile_width] = fit(source, tile_width, tile_height)
    labels = metric_text(serial, run, result)
    for index, value in enumerate(labels):
        label(row, value, 10, 20 + index * 17, (80, 225, 245) if index == 0 else (235, 235, 235))
    label(row, "ROI", 10, header_height + 20)
    label(row, "MASK  corridor / room / edge", tile_width + 10, header_height + 20)
    label(row, "ALIGNMENT  top candidates", tile_width * 2 + 10, header_height + 20)
    return row, result


def main() -> int:
    parser = argparse.ArgumentParser(description="Render recent Nightmare basement localization diagnostics.")
    parser.add_argument("--capture-root", type=Path, default=DEFAULT_CAPTURE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument(
        "--input-manifest",
        type=Path,
        help="Replay the exact source ROI sequence from a prior diagnostic manifest.",
    )
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    if args.input_manifest:
        prior = json.loads(args.input_manifest.read_text(encoding="utf-8-sig"))
        runs = [Path(item["source"]) for item in prior if isinstance(item, dict) and item.get("source")]
    else:
        runs = selected_b1_runs(args.capture_root, max(1, args.count))
    if not runs:
        raise RuntimeError(f"no B1 captures under {args.capture_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows: list[np.ndarray] = []
    manifest: list[dict] = []
    for serial, run in enumerate(runs, 1):
        row, result = render_run(serial, run, args.output_root)
        rows.append(row)
        manifest.append({"serial": serial, "source": str(run), "recorded_score": recorded_score(run), "result": result})
    outputs: list[str] = []
    rows_per_page = 6
    for page, start in enumerate(range(0, len(rows), rows_per_page), 1):
        sheet = np.vstack(rows[start : start + rows_per_page])
        output = args.output_root / f"nightmare_b1_diagnostic_{page:02d}.png"
        if not cv2.imwrite(str(output), sheet):
            raise RuntimeError(f"failed to write {output}")
        outputs.append(str(output))
    (args.output_root / "recent_nightmare_b1_diagnostic.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n".join(outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
