"""Promote accepted rebuilt Nightmare route maps into the runtime configuration."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    PROJECT_ROOT
    / "assets"
    / "debug"
    / "universal_route_affine_calibration_rebuilt_route_review"
    / "20260921_212337"
    / "batch_manifest.json"
)
DEFAULT_TEMPLATE_ROOT = Path(
    r"D:\IVH\python-opencv-16-1-16-16\game_map_localizer\templates_nightmare_clean"
)

ROUTE_PROFILES = {
    "zhanshi_fast": {
        "asset_dir": "assets/nightmare_route_maps_zhanshi_rebuilt",
        "config_name": "nightmare_zhanshi_route_map_affines.json",
    },
    "zhanshi_full_coffin": {
        "asset_dir": "assets/nightmare_route_maps_zhanshi_full_coffin_rebuilt",
        "config_name": "nightmare_zhanshi_full_coffin_route_map_affines.json",
    },
    "lianghapi": {
        "asset_dir": "assets/nightmare_route_maps_lianghapi_rebuilt",
        "config_name": "nightmare_lianghapi_route_map_affines.json",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--template-root", type=Path, default=DEFAULT_TEMPLATE_ROOT)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="game_map_identifier project root",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def backup_existing(path: Path, backup_root: Path, label: str) -> None:
    if not path.exists():
        return
    destination = backup_root / label / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)


def copy_with_backup(source: Path, destination: Path, backup_root: Path, label: str) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    backup_existing(destination, backup_root, label)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def as_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(item) for item in value]
    return value


def build_runtime_record(
    source_record: dict[str, Any],
    route_asset_dir: str,
    template_path: Path,
) -> dict[str, Any]:
    map_id = str(source_record["map_id"])
    map_number = map_id.removeprefix("nightmare_").split("_", 1)[0]
    route_version = str(source_record["route_version"])
    quality = source_record.get("quality")
    selection = {
        "selected_model": "accepted_automatic_rebuilt_route_structural_affine",
        "reason": "Visual acceptance completed before runtime integration.",
        "route_version": route_version,
        "review": source_record.get("review"),
    }
    if isinstance(quality, dict):
        selection.update(
            {
                "status": quality.get("status"),
                "median_residual_px": quality.get("median_residual_px"),
                "p95_residual_px": quality.get("p95_residual_px"),
                "selected_point_pairs": quality.get("selected_point_pairs"),
            }
        )
    record = {
        "route_image": f"{route_asset_dir}/{int(map_number)}.png",
        "template_image": str(template_path),
        "matrix": as_jsonable(source_record["matrix"]),
        "template_points": as_jsonable(source_record.get("template_points", [])),
        "route_points": as_jsonable(source_record.get("route_points", [])),
        "point_pair_residuals_px": as_jsonable(source_record.get("point_pair_residuals_px", [])),
        "source": "accepted_automatic_rebuilt_route_structural_sift_ransac",
        "fit_model": "full_affine_clean_template_to_rebuilt_route",
        "selection": selection,
    }
    if isinstance(quality, dict):
        record["quality"] = as_jsonable(quality)
    return record


def validate_source_records(records: list[dict[str, Any]]) -> None:
    expected_profiles = set(ROUTE_PROFILES)
    actual_profiles = {str(record.get("route_version")) for record in records}
    if actual_profiles != expected_profiles:
        raise ValueError(f"Unexpected route profiles: {sorted(actual_profiles)}")
    if len(records) != 27:
        raise ValueError(f"Expected 27 accepted records, found {len(records)}")
    for profile in expected_profiles:
        subset = [record for record in records if record.get("route_version") == profile]
        expected_ids = {
            f"nightmare_{number}_{floor}"
            for number in ("19", "20", "21")
            for floor in ("b1", "1st", "2nd")
        }
        actual_ids = {str(record.get("map_id")) for record in subset}
        if actual_ids != expected_ids:
            raise ValueError(f"{profile} records do not cover exactly 19-21: {sorted(actual_ids)}")
        for record in subset:
            matrix = record.get("matrix")
            if not isinstance(matrix, list) or len(matrix) != 2 or any(
                not isinstance(row, list) or len(row) != 3 for row in matrix
            ):
                raise ValueError(f"Invalid affine matrix for {record.get('map_id')}")


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    manifest_path = args.manifest.resolve()
    template_root = args.template_root.resolve()
    manifest = load_json(manifest_path)
    records = [item for item in manifest.get("records", []) if isinstance(item, dict)]
    validate_source_records(records)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = project_root / "backups" / f"nightmare_rebuilt_route_integration_{timestamp}"
    backup_root.mkdir(parents=True, exist_ok=False)

    config_dir = project_root / "config"
    config_path = config_dir / "config.json"
    backup_existing(config_path, backup_root, "config")
    config = load_json(config_path)
    config["nightmare_clean_template_dir"] = str(template_root)

    for profile, profile_info in ROUTE_PROFILES.items():
        runtime_path = config_dir / profile_info["config_name"]
        backup_existing(runtime_path, backup_root, "runtime")
        runtime = load_json(runtime_path)
        maps = runtime.get("maps")
        if not isinstance(maps, dict):
            raise ValueError(f"Missing maps object: {runtime_path}")

        route_asset_dir = profile_info["asset_dir"]
        route_destination_dir = project_root / Path(route_asset_dir)
        profile_records = [record for record in records if record["route_version"] == profile]
        source_route_root = Path(str(manifest["route_sets"][profile])).resolve()

        for source_record in profile_records:
            map_id = str(source_record["map_id"])
            number, floor = map_id.removeprefix("nightmare_").split("_", 1)
            route_source = source_route_root / f"nightmare_{number}.png"
            route_destination = route_destination_dir / f"{int(number)}.png"
            copy_with_backup(route_source, route_destination, backup_root, "route_assets")

            template_source = Path(str(source_record["template_image"])).resolve()
            template_destination = template_root / f"nightmare_{number}_{floor}.png"
            copy_with_backup(template_source, template_destination, backup_root, "templates")

            maps[map_id] = build_runtime_record(source_record, route_asset_dir, template_destination)

        runtime["updated_at"] = datetime.now().isoformat(timespec="seconds")
        runtime["integration"] = {
            "source_manifest": str(manifest_path),
            "accepted_route_version": profile,
            "integrated_map_ids": sorted(
                map_id for map_id in maps if map_id.startswith("nightmare_") and any(
                    map_id == f"nightmare_{number}_{floor}"
                    for number in ("19", "20", "21")
                    for floor in ("b1", "1st", "2nd")
                )
            ),
        }
        write_json(runtime_path, runtime)

    write_json(config_path, config)
    print(json.dumps({"backup_root": str(backup_root), "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
