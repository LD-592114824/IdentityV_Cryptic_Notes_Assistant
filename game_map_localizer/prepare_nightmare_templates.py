from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path

from src.template_preprocessor import preprocess_template
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, load_yaml, project_root, resolve_path


DEFAULT_SOURCE = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template")


def floor_rank(stem: str, floor: str) -> int | None:
    normalized = stem.strip().lower().replace(" ", "")
    patterns = {
        "b1": ((r"^负一楼$", 0), (r"^f-?1$", 1), (r"^b1$", 2)),
        "1st": ((r"^1楼$", 0), (r"^f1$", 1), (r".*1楼$", 2)),
        "2nd": ((r"^2楼$", 0), (r"^f2$", 1), (r".*2楼$", 2)),
    }
    for pattern, rank in patterns[floor]:
        if re.fullmatch(pattern, normalized):
            return rank
    return None


def resolve_floor_image(directory: Path, floor: str) -> Path | None:
    candidates: list[tuple[int, str, Path]] = []
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        rank = floor_rank(path.stem, floor)
        if rank is not None:
            candidates.append((rank, path.name.lower(), path))
    return min(candidates)[2] if candidates else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare nightmare B1/1F/2F clean templates for CV localization.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    root = project_root()
    cfg = load_yaml(resolve_path(root, args.config))
    # Nightmare clean templates are authoritative full-canvas references. Keep
    # every room/corridor pixel and generate masks without content cropping.
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("preprocess", {})["disable_template_crop"] = True
    cfg["preprocess"]["edge_mode"] = "semantic_boundary"
    cfg["preprocess"]["edge_cleanup_open_kernel"] = 3
    cfg["preprocess"]["edge_cleanup_close_kernel"] = 7
    cfg["preprocess"]["edge_cleanup_min_component_area"] = 24
    cfg["preprocess"]["edge_cleanup_max_hole_area"] = 320
    cfg["preprocess"]["clean_template_semantic_segmentation"] = True
    cfg["preprocess"]["clean_template_value_min"] = 45
    cfg["preprocess"]["clean_template_corridor_h_min"] = 80
    cfg["preprocess"]["clean_template_corridor_h_max"] = 150
    cfg["preprocess"]["clean_template_room_s_min"] = 25
    cfg["preprocess"]["clean_template_room_h_max"] = 45
    cfg["preprocess"]["clean_template_max_hole_area"] = 1200
    cfg["preprocess"]["clean_template_background_lab_distance"] = 12.0
    processed_dir = resolve_path(root, cfg["processed_template_dir"])
    source_cache = ensure_dir(root / "templates_nightmare_clean")
    processed_ids: list[str] = []
    # The production classifier exposes 13 nightmare labels. The removed
    # layout-13 template is replaced by layout 14, prepared under ID 13.
    for number in range(1, 14):
        source_number = 14 if number == 13 else number
        directory = args.source / f"{source_number}_TBD"
        if not directory.exists():
            directory = args.source / str(source_number)
        if not directory.exists():
            raise RuntimeError(f"Missing nightmare layout directory: {number}")
        for floor in ("b1", "1st", "2nd"):
            source_path = resolve_floor_image(directory, floor)
            if source_path is None:
                raise RuntimeError(f"Missing nightmare template: layout={number} floor={floor}")
            image = imread_unicode(source_path)
            if image is None:
                raise RuntimeError(f"Cannot read nightmare template: {source_path}")
            map_id = f"nightmare_{number:02d}_{floor}"
            cached_path = source_cache / f"{map_id}.png"
            if not imwrite_unicode(cached_path, image):
                raise RuntimeError(f"Cannot write normalized nightmare template: {cached_path}")
            preprocess_template(cached_path, cfg, processed_dir)
            processed_ids.append(map_id)
            print(map_id)
    print(f"processed={len(processed_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
