from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ConfigError, load_project_config
from src.map_database import MapDatabase, MapDatabaseError, create_orb_from_config
from src.preprocess import preprocess_config_from_dict
from src.utils import ensure_dir, imwrite_unicode


def main() -> int:
    parser = argparse.ArgumentParser(description="加载地图配置，裁剪所有 feature_roi，并导出到 assets/maps/roi 供检查。")
    parser.add_argument("--strict", action="store_true", help="遇到缺图或 ROI 错误时直接失败")
    args = parser.parse_args()

    try:
        project = load_project_config(ROOT)
        preprocess_cfg = preprocess_config_from_dict(project.app.get("preprocess"))
        orb = create_orb_from_config(project.app)
        db = MapDatabase(project.maps, preprocess_cfg, orb).load(strict=args.strict)
    except (ConfigError, MapDatabaseError) as exc:
        print(f"构建失败：{exc}", file=sys.stderr)
        return 2

    roi_dir = ensure_dir(ROOT / "assets" / "maps" / "roi")
    for template in db.templates.values():
        imwrite_unicode(roi_dir / f"{template.map_id}_roi.png", template.template)
        imwrite_unicode(roi_dir / f"{template.map_id}_roi_preprocessed.png", template.preprocessed)
        print(
            f"{template.map_id}: {template.name}, {template.template_roi_key}={template.feature_roi}, "
            f"keypoints={len(template.keypoints)}, saved={roi_dir}"
        )
    print(f"完成：已导出 {len(db.templates)} 张 ROI 模板。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
