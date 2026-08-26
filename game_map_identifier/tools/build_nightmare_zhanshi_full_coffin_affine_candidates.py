"""Create review-only affine candidates for clean-template full-coffin routes."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_nightmare_zhanshi_rebuilt_affine_candidates import symmetric_structure_metrics
from src.utils import imread_unicode


SOURCE_AFFINES = ROOT / "config" / "nightmare_zhanshi_route_map_affines.json"
REBUILD_MANIFEST = ROOT / "assets" / "debug" / "nightmare_zhanshi_full_coffin_rebuild" / "rebuild_manifest.json"
OUTPUT = ROOT / "config" / "nightmare_zhanshi_full_coffin_route_map_affines_candidates.json"
ALTERNATE_OUTPUT = ROOT / "config" / "nightmare_zhanshi_full_coffin_map07_alternate_affines_candidate.json"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return value


def route_records(manifest: dict[str, Any]) -> dict[int, dict[str, Any]]:
    records = manifest.get("routes")
    if not isinstance(records, list) or len(records) != 13:
        raise RuntimeError("full-coffin rebuild manifest must contain 13 routes")
    result: dict[int, dict[str, Any]] = {}
    for item in records:
        if not isinstance(item, dict) or not isinstance(item.get("layout"), int):
            raise RuntimeError("invalid full-coffin rebuild route record")
        result[item["layout"]] = item
    if sorted(result) != list(range(1, 14)):
        raise RuntimeError("full-coffin rebuild layouts are incomplete")
    return result


def build_candidate_maps(source_maps: dict[str, Any], routes: dict[int, dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, str]]]:
    maps: dict[str, Any] = {}
    failures: list[dict[str, str]] = []
    for layout in range(1, 14):
        route_record = routes[layout]
        route_path = Path(str(route_record.get("output_route", "")))
        route = imread_unicode(route_path)
        if route is None:
            failures.append({"layout": str(layout), "floor": "all", "error": f"missing rebuilt route: {route_path}"})
            continue
        semantic_alignment = route_record.get("semantic_alignment") if isinstance(route_record.get("semantic_alignment"), dict) else {}
        for floor in ("b1", "1st", "2nd"):
            map_id = f"nightmare_{layout:02d}_{floor}"
            source = source_maps.get(map_id)
            if not isinstance(source, dict):
                failures.append({"map_id": map_id, "error": "missing source affine"})
                continue
            template_path = Path(str(source.get("template_image", "")))
            template = imread_unicode(template_path)
            matrix = np.asarray(source.get("matrix"), dtype=np.float32)
            piecewise = source.get("piecewise")
            if template is None or matrix.shape != (2, 3):
                failures.append({"map_id": map_id, "error": "missing template or invalid matrix"})
                continue
            try:
                metrics = symmetric_structure_metrics(template, route, matrix, piecewise)
            except (TypeError, ValueError) as exc:
                failures.append({"map_id": map_id, "error": str(exc)})
                continue
            alignment = semantic_alignment.get(map_id) if isinstance(semantic_alignment.get(map_id), dict) else {}
            record: dict[str, Any] = {
                "route_image": str(route_path),
                "template_image": str(template_path),
                "matrix": matrix.astype(float).tolist(),
                "template_points": source.get("template_points", []),
                "route_points": source.get("route_points", []),
                "source": "full_coffin_route_rebuilt_on_current_clean_templates",
                "fit_model": "fixed_clean_template_to_full_coffin_rebuilt_route_canvas_affine",
                "metrics": {
                    **metrics,
                    "rebuild_canvas_matrix": source.get("matrix"),
                    "semantic_local_alignment": alignment,
                },
                "selection": {
                    "selected_model": "clean_template_full_coffin_rebuild_placement",
                    "selected_structure_symmetric_residual_px": metrics["symmetric_mean_px"],
                    "reason": "full-coffin structure was reconstructed directly from the current clean-template placement transform; route semantics were independently reprojected per floor.",
                },
            }
            if isinstance(piecewise, dict):
                record["piecewise"] = piecewise
                record["fit_model"] = "vertical_piecewise_clean_template_to_full_coffin_rebuilt_route_canvas_affine"
            maps[map_id] = record
    return maps, failures


def main() -> int:
    source = read_json(SOURCE_AFFINES)
    source_maps = source.get("maps")
    if not isinstance(source_maps, dict) or len(source_maps) != 39:
        raise RuntimeError("source affine configuration must contain 39 floor records")
    manifest = read_json(REBUILD_MANIFEST)
    routes = route_records(manifest)
    maps, failures = build_candidate_maps(source_maps, routes)
    payload = {
        "version": 1,
        "description": "Review-only clean-template-to-full-coffin reconstructed Zhanshi affine candidates.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": maps,
        "failures": failures,
        "source_affines": str(SOURCE_AFFINES),
        "rebuild_manifest": str(REBUILD_MANIFEST),
        "runtime_unchanged": True,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    alternate = manifest.get("layout_07_alternate")
    if not isinstance(alternate, dict):
        raise RuntimeError("missing layout 07 alternate route")
    alternate_routes = dict(routes)
    alternate_routes[7] = alternate
    alternate_maps, alternate_failures = build_candidate_maps(source_maps, alternate_routes)
    ALTERNATE_OUTPUT.write_text(
        json.dumps(
            {
                **payload,
                "description": "Review-only full-coffin candidate with layout 07 second-route alternative.",
                "maps": alternate_maps,
                "failures": alternate_failures,
                "alternate_layout": 7,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(OUTPUT), "maps": len(maps), "failures": len(failures), "alternate_output": str(ALTERNATE_OUTPUT)}, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
