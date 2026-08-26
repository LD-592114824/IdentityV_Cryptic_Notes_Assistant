"""Number Difficulty Zhanshi fast routes against the existing full-coffin IDs."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = Path(r"C:\Users\LD\Desktop\厄运困难（超清4k，速刷路线，展十版）速刷版12.9")
SOURCE_MANIFEST = ROOT / "assets" / "debug" / "difficulty_zhanshi_fast_source_manifest.json"
MATCH_REPORT = ROOT / "assets" / "debug" / "difficulty_zhanshi_fast_source_match.json"
OUTPUT_DIR = ROOT / "assets" / "difficulty_zhanshi_fast_routes_numbered"

# Source-manifest index -> established Difficulty Zhanshi map ID. The default
# for each duplicate has the strongest structural inlier count; alternatives
# remain available under an explicit backup filename.
DEFAULT_SOURCE_BY_MAP = {
    2: 3,
    3: 29,
    4: 16,
    5: 15,
    6: 21,
    7: 28,
    8: 9,
    9: 7,
    11: 5,
    12: 25,
    13: 11,
    14: 10,
    15: 14,
    16: 22,
    17: 6,
    18: 13,
    19: 8,
    20: 20,
    21: 19,
    22: 26,
    23: 30,
    24: 4,
    25: 24,
    26: 27,
    27: 2,
    28: 18,
}
ALTERNATE_SOURCE_BY_MAP = {
    2: [1],
    9: [12],
    12: [23],
    17: [17],
}
MISSING_MAP_IDS = [1, 10]


def main() -> int:
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8-sig"))
    matches = json.loads(MATCH_REPORT.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, list) or len(manifest) != 30:
        raise RuntimeError("expected the 30-image fast-route source manifest")
    if not isinstance(matches, list) or len(matches) != len(manifest):
        raise RuntimeError("source match report does not match the source manifest")
    source_by_index = {
        int(item["index"]): SOURCE_DIR / str(item["source"])
        for item in manifest
        if isinstance(item, dict) and isinstance(item.get("index"), int) and isinstance(item.get("source"), str)
    }
    if len(source_by_index) != 30 or not all(path.is_file() for path in source_by_index.values()):
        raise RuntimeError("a source route is missing")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for map_id, source_index in sorted(DEFAULT_SOURCE_BY_MAP.items()):
        source = source_by_index[source_index]
        target = OUTPUT_DIR / f"map_{map_id:02d}{source.suffix.lower()}"
        shutil.copy2(source, target)
        records.append(
            {
                "map_id": f"map_{map_id:02d}",
                "kind": "default",
                "source_index": source_index,
                "source": str(source.relative_to(SOURCE_DIR)),
                "numbered_asset": str(target),
            }
        )
    for map_id, source_indexes in sorted(ALTERNATE_SOURCE_BY_MAP.items()):
        for sequence, source_index in enumerate(source_indexes, start=1):
            source = source_by_index[source_index]
            target = OUTPUT_DIR / f"map_{map_id:02d}_备用路线_{sequence:02d}{source.suffix.lower()}"
            shutil.copy2(source, target)
            records.append(
                {
                    "map_id": f"map_{map_id:02d}",
                    "kind": "alternate_route",
                    "source_index": source_index,
                    "source": str(source.relative_to(SOURCE_DIR)),
                    "numbered_asset": str(target),
                }
            )
    report = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_package": str(SOURCE_DIR),
        "reference_full_coffin_assets": str(ROOT / "assets" / "route_maps_zhanshi"),
        "method": "SIFT/RANSAC structural matching with visual review; duplicate layouts retained as alternates.",
        "numbered_output_dir": str(OUTPUT_DIR),
        "default_map_ids": [f"map_{map_id:02d}" for map_id in sorted(DEFAULT_SOURCE_BY_MAP)],
        "missing_source_map_ids": [f"map_{map_id:02d}" for map_id in MISSING_MAP_IDS],
        "records": records,
    }
    (OUTPUT_DIR / "numbering_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"defaults": len(DEFAULT_SOURCE_BY_MAP), "alternates": sum(len(v) for v in ALTERNATE_SOURCE_BY_MAP.values()), "missing": report["missing_source_map_ids"], "manifest": str(OUTPUT_DIR / "numbering_manifest.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
