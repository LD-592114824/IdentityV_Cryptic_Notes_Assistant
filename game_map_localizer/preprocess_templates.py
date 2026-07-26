from __future__ import annotations

import argparse

from src.template_preprocessor import preprocess_template_dir
from src.utils import load_yaml, project_root, resolve_path


def main() -> int:
    parser = argparse.ArgumentParser(description="预处理完整地图模板，生成语义 mask 和 distance transform。")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    root = project_root()
    cfg = load_yaml(resolve_path(root, args.config))
    template_dir = resolve_path(root, cfg["template_dir"])
    processed_dir = resolve_path(root, cfg["processed_template_dir"])
    map_ids = preprocess_template_dir(template_dir, processed_dir, cfg)
    print(f"processed {len(map_ids)} templates")
    for map_id in map_ids:
        print(map_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

