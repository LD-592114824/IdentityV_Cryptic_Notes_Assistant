from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay saved map_15_2nd ROIs against a repaired template.")
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--debug-root", required=True, type=Path)
    parser.add_argument("--localizer-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(args.localizer_root))
    import yaml

    from localize_frame import localize_image
    from src.template_preprocessor import preprocess_template

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output_dir / "raw"
    processed_dir = args.output_dir / "processed"
    raw_dir.mkdir(exist_ok=True)
    raw_candidate = raw_dir / "map_15_2nd.png"
    shutil.copy2(args.candidate, raw_candidate)
    base_cfg = yaml.safe_load((args.localizer_root / "config.yaml").read_text(encoding="utf-8"))
    preprocess_template(raw_candidate, base_cfg, processed_dir)

    rows: list[dict] = []

    def first_score(result: dict, key: str) -> float | None:
        candidates = result.get("top_k_candidates") or []
        return candidates[0].get(key) if candidates else None

    def point_delta(old_point: list | None, new_point: list | None) -> list[float] | None:
        if not old_point or not new_point:
            return None
        return [round(float(new_point[0] - old_point[0]), 3), round(float(new_point[1] - old_point[1]), 3)]

    samples = sorted(
        path for path in args.debug_root.glob("*map_15_2nd") if (path / "input_roi.png").is_file()
    )
    for index, sample in enumerate(samples, start=1):
        runtime = json.loads((sample / "config_runtime.json").read_text(encoding="utf-8-sig"))
        case_out = args.output_dir / "cases" / sample.name
        runtime["processed_template_dir"] = str(processed_dir)
        runtime["output_dir"] = str(case_out)
        runtime["save_debug_images"] = False
        runtime["save_full_debug_images"] = False
        config_path = args.output_dir / "runtime_configs" / f"{sample.name}.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            localize_image(str(config_path), str(sample / "input_roi.png"), "map_15_2nd")

        old = json.loads((sample / "result.json").read_text(encoding="utf-8-sig"))
        new = json.loads((case_out / "result.json").read_text(encoding="utf-8-sig"))
        old_pos = old.get("best_position")
        new_pos = new.get("best_position")
        delta = None
        if old_pos and new_pos:
            delta = [int(new_pos[0] - old_pos[0]), int(new_pos[1] - old_pos[1])]
        rows.append(
            {
                "sample": sample.name,
                "old_position": old_pos,
                "new_position": new_pos,
                "position_delta": delta,
                "old_player_template": old.get("player_position_in_template"),
                "new_player_template": new.get("player_position_in_template"),
                "player_template_delta": point_delta(
                    old.get("player_position_in_template"), new.get("player_position_in_template")
                ),
                "old_score": first_score(old, "score"),
                "new_score": first_score(new, "score"),
                "old_stage1_score": first_score(old, "stage1_score"),
                "new_stage1_score": first_score(new, "stage1_score"),
                "new_total_ms": new.get("timings", {}).get("total_before_result_write_ms"),
            }
        )
        print(f"[{index:02d}/{len(samples):02d}] {sample.name}: {old_pos} -> {new_pos}", flush=True)

    summary = {
        "sample_count": len(rows),
        "same_position_count": sum(row["position_delta"] == [0, 0] for row in rows),
        "changed_position_count": sum(row["position_delta"] not in (None, [0, 0]) for row in rows),
        "old_no_candidate_count": sum(row["old_position"] is None for row in rows),
        "new_no_candidate_count": sum(row["new_position"] is None for row in rows),
        "rows": rows,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
