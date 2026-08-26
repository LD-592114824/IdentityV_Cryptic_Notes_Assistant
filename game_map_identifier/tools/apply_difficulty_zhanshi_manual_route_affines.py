"""Promote reviewed Difficulty Zhanshi candidates, preferring manual calibrations."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_PATH = ROOT / "config" / "zhanshi_route_map_affines_candidates.json"
RUNTIME_PATH = ROOT / "config" / "zhanshi_route_map_affines.json"
MANUAL_ROOT = ROOT / "assets" / "debug" / "universal_route_affine_calibration" / "difficulty" / "zhanshi"


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return data


def valid_manual_record(data: object) -> bool:
    if not isinstance(data, dict):
        return False
    matrix = data.get("matrix")
    source, target = data.get("template_points"), data.get("route_points")
    return (
        isinstance(matrix, list)
        and len(matrix) == 2
        and all(isinstance(row, list) and len(row) == 3 for row in matrix)
        and isinstance(source, list)
        and isinstance(target, list)
        and len(source) == len(target)
        and len(source) >= 3
    )


def main() -> int:
    candidates = read_json(CANDIDATES_PATH)
    candidate_maps = candidates.get("maps")
    if not isinstance(candidate_maps, dict) or not candidate_maps:
        raise RuntimeError("candidate configuration has no maps")
    previous = read_json(RUNTIME_PATH) if RUNTIME_PATH.is_file() else {"version": 3, "maps": {}}
    previous_maps = previous.get("maps") if isinstance(previous.get("maps"), dict) else {}
    applied: dict[str, dict] = {}
    manual_ids: list[str] = []
    for map_id, candidate in sorted(candidate_maps.items()):
        if not isinstance(candidate, dict):
            continue
        record = dict(candidate)
        manual_path = MANUAL_ROOT / map_id / "manual_precise_route_point_pairs.json"
        if manual_path.is_file():
            manual = read_json(manual_path)
            if valid_manual_record(manual):
                old = previous_maps.get(map_id) if isinstance(previous_maps, dict) else None
                record.update(
                    {
                        "matrix": manual["matrix"],
                        "template_points": manual["template_points"],
                        "route_points": manual["route_points"],
                        "route_image": str(old.get("route_image")) if isinstance(old, dict) and old.get("route_image") else manual["route_image"],
                        "template_image": manual["template_image"],
                        "regions": manual.get("regions", []),
                        "source": "difficulty_zhanshi_manual_precise_point_pairs",
                        "fit_model": "manual_full_affine_with_optional_local_regions",
                        "selection": {
                            "selected_model": "manual_precise_point_pairs",
                            "reason": "user-reviewed manual point pairs take precedence over automatic candidate",
                        },
                        "manual_point_pairs_path": str(manual_path),
                    }
                )
                # A prior automatic strip blend must not supersede the manual transform.
                record.pop("piecewise", None)
                manual_ids.append(map_id)
        applied[map_id] = record
    payload = {
        "version": 3,
        "description": (
            "Runtime Difficulty Zhanshi template-to-route transforms. Manual precise point-pair "
            "calibrations (including arbitrary local regions) override reviewed automatic candidates."
        ),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": applied,
        "manual_overrides": manual_ids,
        "candidate_source": str(CANDIDATES_PATH),
    }
    RUNTIME_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runtime": str(RUNTIME_PATH), "maps": len(applied), "manual_overrides": manual_ids}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
