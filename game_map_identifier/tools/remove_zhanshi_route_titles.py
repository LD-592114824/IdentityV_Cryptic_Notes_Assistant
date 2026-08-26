from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "assets" / "nightmare_route_maps_zhanshi_rebuilt"
BACKUP_ROOT = ROOT / "assets" / "debug" / "zhanshi_route_title_removal_backups"


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"cannot encode image: {path}")
    encoded.tofile(str(path))


def find_title_box(image: np.ndarray) -> tuple[int, int, int, int]:
    # The title is white on the black annotation canvas. Map geometry is gray,
    # while room labels and symbols are substantially smaller than the title glyphs.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    chroma = image.max(axis=2) - image.min(axis=2)
    mask = ((gray >= 220) & (chroma <= 20)).astype(np.uint8) * 255
    mask[3500:, :] = 0  # leave the independent bottom caption untouched
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    candidates: list[tuple[int, int, int, int, int]] = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if 4500 <= area <= 10000 and 80 <= h <= 130 and 80 <= w <= 160:
            candidates.append((x, y, w, h, area))
    if len(candidates) < 4:
        raise RuntimeError(f"title candidates are incomplete: {candidates}")

    # The four title glyph groups form the only dense cluster of these large
    # components. Select the tightest four-component cluster.
    best: tuple[float, list[tuple[int, int, int, int, int]]] | None = None
    for anchor in candidates:
        ax, ay = anchor[0] + anchor[2] / 2, anchor[1] + anchor[3] / 2
        nearby = sorted(
            candidates,
            key=lambda item: ((item[0] + item[2] / 2 - ax) ** 2 + (item[1] + item[3] / 2 - ay) ** 2),
        )[:4]
        x0 = min(item[0] for item in nearby)
        y0 = min(item[1] for item in nearby)
        x1 = max(item[0] + item[2] for item in nearby)
        y1 = max(item[1] + item[3] for item in nearby)
        score = (x1 - x0) * (y1 - y0)
        if best is None or score < best[0]:
            best = (score, nearby)
    assert best is not None
    selected = best[1]
    x0 = min(item[0] for item in selected)
    y0 = min(item[1] for item in selected)
    x1 = max(item[0] + item[2] for item in selected)
    y1 = max(item[1] + item[3] for item in selected)
    margin = 120
    return max(0, x0 - margin), max(0, y0 - margin), min(image.shape[1], x1 + margin), min(image.shape[0], y1 + margin)


def main() -> None:
    files = sorted(ASSET_DIR.glob("*.png"), key=lambda path: int(path.stem))
    if len(files) != 13:
        raise RuntimeError(f"expected 13 route maps, found {len(files)}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = BACKUP_ROOT / stamp
    backup_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for source in files:
        shutil.copy2(source, backup_dir / source.name)
        image = read_image(source)
        x0, y0, x1, y1 = find_title_box(image)
        image[y0:y1, x0:x1] = 0
        write_image(source, image)
        records.append({"map": source.stem, "title_box": [x0, y0, x1, y1]})
    (backup_dir / "removal_manifest.json").write_text(
        json.dumps({"backup_dir": str(backup_dir), "maps": records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"backup_dir": str(backup_dir), "maps": records}, ensure_ascii=False))


if __name__ == "__main__":
    main()
