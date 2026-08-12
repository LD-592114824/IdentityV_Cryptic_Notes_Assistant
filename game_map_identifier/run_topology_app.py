from pathlib import Path

from src.app import main
from src.config import project_root


if __name__ == "__main__":
    raise SystemExit(main(app_config_path=project_root() / "config" / "config_topology.json"))
