from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alignment import resolve_config_path
from src.config import load_project_config
from src.gui import resolve_floor_template_path
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


def transition_points(data: dict, map_id: str) -> list[tuple[float, float]]:
    maps = data.get("maps") if isinstance(data, dict) else None
    values = maps.get(map_id, []) if isinstance(maps, dict) else []
    points: list[tuple[float, float]] = []
    if not isinstance(values, list):
        return points
    for item in values:
        value = item.get("2nd") if isinstance(item, dict) else None
        if (
            isinstance(value, list)
            and len(value) >= 2
            and isinstance(value[0], (int, float))
            and isinstance(value[1], (int, float))
        ):
            points.append((float(value[0]), float(value[1])))
    return points


def render_preview(image: np.ndarray, map_id: str, points: list[tuple[float, float]], radius: int) -> np.ndarray:
    overlay = image.copy()
    for x, y in points:
        center = (int(round(x)), int(round(y)))
        cv2.circle(overlay, center, radius, (0, 220, 255), -1, cv2.LINE_AA)
    out = cv2.addWeighted(overlay, 0.28, image, 0.72, 0.0)
    for index, (x, y) in enumerate(points, 1):
        center = (int(round(x)), int(round(y)))
        cv2.circle(out, center, radius, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.circle(out, center, 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(out, center, 8, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, str(index), (center[0] + 10, center[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, str(index), (center[0] + 10, center[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 255), 1, cv2.LINE_AA)
    header = f"{map_id}_2nd  F5 allowed area: {radius}px  links: {len(points)}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (12, 18, 28), -1)
    cv2.putText(out, header, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_contact_sheet(previews: list[tuple[str, np.ndarray]]) -> np.ndarray:
    tile_w, tile_h = 300, 236
    columns = 4
    rows = int(np.ceil(len(previews) / columns))
    sheet = np.full((rows * tile_h, columns * tile_w, 3), 24, dtype=np.uint8)
    for index, (_map_id, image) in enumerate(previews):
        scale = min(tile_w / image.shape[1], tile_h / image.shape[0])
        resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        row, column = divmod(index, columns)
        x = column * tile_w + (tile_w - resized.shape[1]) // 2
        y = row * tile_h + (tile_h - resized.shape[0]) // 2
        sheet[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return sheet


def main() -> int:
    parser = argparse.ArgumentParser(description="Render F5 second-floor transition constraint areas.")
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--output", default="assets/calibration/f5_transition_constraint_previews")
    parser.add_argument("--radius", type=int, default=None, help="Preview-only radius override; does not edit config.json.")
    args = parser.parse_args()

    config_path = Path(args.config)
    project = load_project_config(app_config_path=config_path)
    links_path = resolve_config_path(
        project.root_dir,
        str(project.app.get("floor_transition_links_path", "config/floor_transition_links.json")),
    )
    with links_path.open("r", encoding="utf-8-sig") as f:
        links = json.load(f)
    configured_radius = int(round(float(project.app.get("semantic_cv_first_second_floor_match_radius", 110.0))))
    radius = int(args.radius) if args.radius is not None else configured_radius
    if radius <= 0:
        raise ValueError("radius must be positive")
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = project.root_dir / output_dir
    ensure_dir(output_dir)

    previews: list[tuple[str, np.ndarray]] = []
    for number in range(1, 29):
        map_id = f"map_{number:02d}"
        path = resolve_floor_template_path(project.app, map_id, "2nd")
        if path is None:
            raise FileNotFoundError(f"missing second-floor template: {map_id}")
        image = imread_unicode(path)
        if image is None:
            raise RuntimeError(f"failed to read template: {path}")
        preview = render_preview(image, map_id, transition_points(links, map_id), radius)
        imwrite_unicode(output_dir / f"{map_id}_2nd_f5_radius_{radius}.png", preview)
        previews.append((map_id, preview))
    imwrite_unicode(output_dir / f"all_maps_f5_radius_{radius}.png", make_contact_sheet(previews))
    print(f"saved {len(previews)} previews to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
