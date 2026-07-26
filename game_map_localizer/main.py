from __future__ import annotations

import argparse

from localize_frame import localize_image


def main() -> int:
    parser = argparse.ArgumentParser(description="独立传统 CV 游戏地图定位入口。")
    sub = parser.add_subparsers(dest="command", required=True)
    loc = sub.add_parser("localize", help="定位单张截图")
    loc.add_argument("--config", default="config.yaml")
    loc.add_argument("--image", required=True)
    loc.add_argument("--map-id", required=True)
    args = parser.parse_args()
    if args.command == "localize":
        localize_image(args.config, args.image, args.map_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

