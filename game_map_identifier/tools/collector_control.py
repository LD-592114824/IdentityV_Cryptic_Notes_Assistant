from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL_PATH = ROOT / "config" / "collector_control.json"
VALID_COMMANDS = {"pause", "resume", "toggle", "stop"}


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1].lower() not in VALID_COMMANDS:
        print("Usage: python tools\\collector_control.py pause|resume|toggle|stop", file=sys.stderr)
        return 2
    command = argv[1].lower()
    CONTROL_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": command,
        "updated_at": datetime.now().isoformat(timespec="milliseconds"),
    }
    with CONTROL_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"collector command written: {command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
