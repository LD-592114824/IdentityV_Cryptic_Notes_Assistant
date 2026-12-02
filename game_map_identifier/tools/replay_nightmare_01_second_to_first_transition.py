from __future__ import annotations

import json
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
IDENTIFIER = ROOT / "game_map_identifier"
LOCALIZER = ROOT / "game_map_localizer"
SAMPLES_ROOT = IDENTIFIER / "assets" / "debug" / "semantic_cv_location"
SAMPLE_NAMES = (
    "20260924_145516_602_nightmare_01_1st",
    "20260924_145517_963_nightmare_01_1st",
)
MAP_ID = "nightmare_01_1st"
BASE_MAP_ID = "nightmare_01"

if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

import localize_frame  # noqa: E402
from localize_frame import localize_image  # noqa: E402


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def point_and_radius(entry: dict[str, Any], floor: str | None = None) -> tuple[list[float], float]:
    point_value = entry.get(floor) if floor else entry.get("point")
    radius_value = entry.get("radius", 75.0)
    if floor and isinstance(radius_value, dict):
        radius_value = radius_value.get(floor, 75.0)
    if not isinstance(point_value, list) or len(point_value) < 2:
        raise ValueError(f"Invalid transition point for {floor or 'entry'}: {point_value!r}")
    return [float(point_value[0]), float(point_value[1])], float(radius_value)


def transition_constraints() -> dict[str, Any]:
    transition_data = read_json(IDENTIFIER / "config" / "nightmare_floor_transition_links.json")
    front_door_data = read_json(
        IDENTIFIER / "config" / "nightmare_first_floor_front_door_entry_points.json"
    )
    map_transitions = transition_data["maps"][BASE_MAP_ID]["1st_2nd"]
    front_doors = front_door_data["maps"][BASE_MAP_ID]

    points: list[list[float]] = []
    radii: list[float] = []
    regions: list[dict[str, Any]] = []
    sources: list[str] = []

    for index, entry in enumerate(map_transitions, start=1):
        point, radius = point_and_radius(entry, "1st")
        points.append(point)
        radii.append(radius)
        regions.extend(deepcopy(entry.get("regions", {}).get("1st", [])))
        sources.append(f"1st_2nd_transition_{index}")

    for index, entry in enumerate(front_doors, start=1):
        point, radius = point_and_radius(entry)
        points.append(point)
        radii.append(radius)
        regions.extend(deepcopy(entry.get("regions", [])))
        sources.append(f"first_floor_front_door_{index}")

    return {
        "source_floor": "2nd",
        "target_floor": "1st",
        "transition_key": "1st_2nd",
        "points": points,
        "radii": radii,
        "regions": regions,
        "sources": sources,
        "semantic_component_max": 2,
        "top_k": 6,
        # This is the live runtime's last scalar radius assignment. Per-point
        # radii above take precedence in the matcher.
        "default_radius": 110.0,
    }


def injected_config(case: Path, output_dir: Path, constraints: dict[str, Any], temporal: bool) -> dict[str, Any]:
    cfg = deepcopy(read_json(case / "config_runtime.json"))
    for key in (
        "allowed_player_template_points",
        "allowed_player_template_radius",
        "allowed_player_template_radii",
        "allowed_player_template_regions",
        "allowed_player_constraint_semantic_component_max",
        "allowed_player_constraint_top_k",
    ):
        cfg.pop(key, None)

    cfg.update(
        {
            "allowed_player_template_points": deepcopy(constraints["points"]),
            "allowed_player_template_radius": float(constraints["default_radius"]),
            "allowed_player_template_radii": deepcopy(constraints["radii"]),
            "allowed_player_template_regions": deepcopy(constraints["regions"]),
            "allowed_player_constraint_semantic_component_max": int(
                constraints["semantic_component_max"]
            ),
            "allowed_player_constraint_top_k": int(constraints["top_k"]),
            "temporal_alignment_enabled": bool(temporal),
            "output_dir": str(output_dir),
            "output_dir_direct": True,
            "save_debug_images": True,
            "save_full_debug_images": True,
            "early_structure_overlay_enabled": False,
        }
    )
    cfg["top_k"] = max(int(cfg.get("top_k", 8)), int(constraints["top_k"]))
    cfg["candidate_pool_size"] = max(int(cfg.get("candidate_pool_size", 48)), 48)
    return cfg


def compact_candidate(candidate: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "top_left": candidate.get("top_left"),
        "score": candidate.get("score"),
        "stage1_score": candidate.get("stage1_score"),
        "review_score": candidate.get("review_score"),
    }


def run_case(
    case: Path,
    mode_dir: Path,
    constraints: dict[str, Any],
    *,
    temporal: bool,
) -> dict[str, Any]:
    case_output = mode_dir / case.name
    case_output.mkdir(parents=True, exist_ok=True)
    cfg = injected_config(case, case_output, constraints, temporal)
    write_json(case_output / "config_runtime_injected.json", cfg)

    started = time.perf_counter()
    payload = localize_image(
        str(case / "config_runtime.json"),
        str(case / "input_roi.png"),
        MAP_ID,
        config_data=cfg,
        write_result=True,
        emit_console=False,
    )
    wall_ms = (time.perf_counter() - started) * 1000.0
    injection = {
        "source_floor": constraints["source_floor"],
        "target_floor": constraints["target_floor"],
        "transition_key": constraints["transition_key"],
        "point_count": len(constraints["points"]),
        "region_count": len(constraints["regions"]),
        "points": constraints["points"],
        "radii": constraints["radii"],
        "regions": constraints["regions"],
        "sources": constraints["sources"],
    }
    payload["transition_injection"] = injection
    write_json(case_output / "result.json", payload)

    component_review = payload.get("semantic_component_review") or {}
    temporal_result = payload.get("temporal_alignment") or {}
    candidates = payload.get("top_k_candidates") or []
    return {
        "sample": case.name,
        "best_position": payload.get("best_position"),
        "best_scale": payload.get("best_scale"),
        "score": candidates[0].get("score") if candidates else None,
        "confidence": payload.get("confidence"),
        "low_confidence": payload.get("low_confidence"),
        "player_position_in_template": payload.get("player_position_in_template"),
        "constraint_requested": component_review.get("structure_constraint_requested"),
        "constraint_applied": component_review.get("structure_constraint_applied"),
        "semantic_components": {
            "room": component_review.get("room_components"),
            "corridor": component_review.get("corridor_components"),
            "total": component_review.get("total_components"),
            "maximum": component_review.get("structure_constraint_maximum_components"),
        },
        "temporal": temporal_result,
        "wall_ms": round(wall_ms, 3),
        "alignment_ms": (payload.get("timings") or {}).get("alignment_before_player_detection_ms"),
        "top_candidates": [
            compact_candidate(candidate, rank)
            for rank, candidate in enumerate(candidates[:8], start=1)
        ],
        "output": str(case_output),
    }


def main() -> int:
    constraints = transition_constraints()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = SAMPLES_ROOT / f"replay_second_to_first_transition_{stamp}"
    output_root.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "created_at": stamp,
        "map_id": MAP_ID,
        "purpose": "Replay pale-chest samples with the live 2nd-to-1st constraint set.",
        "constraints": constraints,
        "modes": {},
    }

    cases = [SAMPLES_ROOT / name for name in SAMPLE_NAMES]
    for case in cases:
        if not (case / "input_roi.png").exists() or not (case / "config_runtime.json").exists():
            raise FileNotFoundError(case)

    independent_dir = output_root / "independent"
    independent_dir.mkdir()
    independent_results: list[dict[str, Any]] = []
    for case in cases:
        localize_frame._TEMPORAL_ALIGNMENT_STATE.clear()
        independent_results.append(
            run_case(case, independent_dir, constraints, temporal=False)
        )
    report["modes"]["independent"] = independent_results

    sequential_dir = output_root / "sequential"
    sequential_dir.mkdir()
    localize_frame._TEMPORAL_ALIGNMENT_STATE.clear()
    sequential_results = [
        run_case(case, sequential_dir, constraints, temporal=True) for case in cases
    ]
    report["modes"]["sequential"] = sequential_results

    write_json(output_root / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"report={output_root / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
