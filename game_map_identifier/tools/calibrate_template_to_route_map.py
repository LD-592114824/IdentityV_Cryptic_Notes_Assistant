from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from calibrate_roi_to_template_transform import PointPairCalibrator
from calibrate_route_map_transform import available_map_ids, resolve_route_template_path
from src.config import load_project_config
from src.gui import resolve_floor_template_path
from src.utils import imread_unicode, timestamp


def calibration_output_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def save_calibration_record(
    path: Path,
    *,
    map_id: str,
    matrix: np.ndarray,
    source_path: Path,
    route_path: Path,
    source_shape: tuple[int, int],
    route_shape: tuple[int, int],
    source_points: list[tuple[float, float]],
    route_points: list[tuple[float, float]],
) -> None:
    data = read_json(path)
    data["version"] = 1
    data["description"] = "Per-map affine transforms from localization templates to route maps."
    transforms = data.setdefault("transforms", {})
    pair_count = min(len(source_points), len(route_points))
    transforms[map_id] = {
        "type": "affine_2x3",
        "matrix": [[float(value) for value in row] for row in matrix],
        "source_map_id": map_id,
        "source_template": str(source_path),
        "route_map": str(route_path),
        "source_size": [int(source_shape[1]), int(source_shape[0])],
        "route_size": [int(route_shape[1]), int(route_shape[0])],
        "source_points": [[round(float(x), 3), round(float(y), 3)] for x, y in source_points[:pair_count]],
        "route_points": [[round(float(x), 3), round(float(y), 3)] for x, y in route_points[:pair_count]],
        "created_at": timestamp(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def update_app_config(config_path: Path, *, map_id: str, matrix: np.ndarray, source_shape: tuple[int, int], route_shape: tuple[int, int]) -> None:
    data = read_json(config_path)
    overrides = data.setdefault("new_layout_route_map_affine_overrides", {})
    if not isinstance(overrides, dict):
        raise RuntimeError("config.json 的 new_layout_route_map_affine_overrides 不是对象")
    overrides[map_id] = {
        "source_size": [int(source_shape[1]), int(source_shape[0])],
        "route_size": [int(route_shape[1]), int(route_shape[0])],
        "matrix": [[float(value) for value in row] for row in matrix],
    }
    config_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_images(app: dict[str, Any], map_id: str) -> tuple[Path, np.ndarray, Path, np.ndarray]:
    floor = "2nd" if map_id.endswith("_2nd") else "1st"
    source_path = resolve_floor_template_path(app, map_id, floor)
    if source_path is None:
        raise FileNotFoundError(f"找不到定位模板：{map_id}")
    route_path = resolve_route_template_path(app, map_id)
    source = imread_unicode(source_path)
    route = imread_unicode(route_path)
    if source is None or route is None:
        raise RuntimeError(f"读取地图图片失败：{map_id}")
    return source_path, source, route_path, route


def main() -> int:
    parser = argparse.ArgumentParser(description="逐图标定定位模板到路线图的仿射矩阵。")
    parser.add_argument("--map-id", default="map_01_1st", help="开始的地图编号，例如 map_01_1st")
    parser.add_argument("--all", action="store_true", help="依次标定从开始地图到最后一张的全部一、二楼路线图")
    parser.add_argument("--map-ids", default="", help="逗号分隔的指定地图列表；与 --all 互斥")
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--records", default="assets/calibration/template_to_route_affine_points.json")
    args = parser.parse_args()

    config_path = Path(args.config)
    project = load_project_config(app_config_path=config_path)
    map_ids = available_map_ids(project.app)
    if args.map_id not in map_ids:
        raise RuntimeError(f"地图不在可标定列表中：{args.map_id}")
    requested_ids = [value.strip() for value in args.map_ids.split(",") if value.strip()]
    if requested_ids and args.all:
        raise RuntimeError("--map-ids 与 --all 不能同时使用")
    if requested_ids:
        unknown_ids = [map_id for map_id in requested_ids if map_id not in map_ids]
        if unknown_ids:
            raise RuntimeError(f"地图不在可标定列表中：{unknown_ids}")
        selected_ids = requested_ids
    elif args.all:
        selected_ids = map_ids[map_ids.index(args.map_id) :]
    else:
        selected_ids = [args.map_id]
    records_path = calibration_output_path(args.records)

    print("左图为定位模板，右图为路线图。每一对点请先点左图再点右图；至少标 3 对，建议 5-8 对且分布在全图。")
    for index, map_id in enumerate(selected_ids, 1):
        source_path, source, route_path, route = load_images(project.app, map_id)
        calibrator = PointPairCalibrator(source, route, f"{map_id} ({index}/{len(selected_ids)})")
        matrix = calibrator.run()
        if matrix is None:
            print(f"已停止。此前保存的 {index - 1} 张地图矩阵仍已写入配置。")
            return 0
        save_calibration_record(
            records_path,
            map_id=map_id,
            matrix=matrix,
            source_path=source_path,
            route_path=route_path,
            source_shape=source.shape[:2],
            route_shape=route.shape[:2],
            source_points=calibrator.unknown_points,
            route_points=calibrator.template_points,
        )
        update_app_config(
            config_path,
            map_id=map_id,
            matrix=matrix,
            source_shape=source.shape[:2],
            route_shape=route.shape[:2],
        )
        print(f"已保存并接入主程序：{map_id}")
    print(f"完成：{len(selected_ids)} 张地图。点对记录：{records_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
