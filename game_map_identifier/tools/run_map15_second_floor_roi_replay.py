from __future__ import annotations

import re

import run_f2_f5_roi_replay as replay


LEFT_REPAIR_SAMPLE_TIMESTAMPS = {
    "20260806_122417_320",
    "20260806_122420_125",
    "20260806_122429_557",
    "20260806_122437_898",
    "20260806_122449_684",
    "20260806_122509_157",
    "20260806_122511_400",
}


def main() -> int:
    replay.MAP_ID = "map_15"
    replay.VARIANT_MAP_IDS = ("map_15",)
    replay.SAMPLE_PATTERN = re.compile(r"^.*_map_15_(1st|2nd)$")
    discover_all = replay.discover_samples

    def discover_left_repair_samples() -> list[replay.ReplaySample]:
        return [
            sample
            for sample in discover_all()
            if any(sample.name.startswith(timestamp) for timestamp in LEFT_REPAIR_SAMPLE_TIMESTAMPS)
        ]

    replay.discover_samples = discover_left_repair_samples
    return replay.main()


if __name__ == "__main__":
    raise SystemExit(main())
