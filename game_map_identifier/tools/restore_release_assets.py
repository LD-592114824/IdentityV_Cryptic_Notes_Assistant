"""Restore the official 2.3.0 runtime assets into a source checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(installation):
    identifier = Path(__file__).resolve().parents[1]
    repo = identifier.parent
    manifest = json.loads((identifier / "packaging/runtime-assets-2.3.0.json").read_bytes())
    installed = json.loads((installation / "release.json").read_bytes())
    if (installed["product_id"] != "FeixiaLedi.IdentityVTreasureAssistant"
            or installed["version"] != manifest["version"]):
        raise SystemExit("请选择第五人格摸金助手 2.3.0 的安装目录。")
    copied = 0
    for name, expected in manifest["files"].items():
        rel = Path(name)
        base = repo if rel.parts[0] == "game_map_localizer" else identifier
        source = (installation / rel).resolve()
        target = (base / rel).resolve()
        if not source.is_relative_to(installation) or not target.is_relative_to(base):
            raise ValueError(f"资源路径越界：{name}")
        if target.is_file() and digest(target) == expected:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            shutil.copyfile(source, temporary)
            if digest(temporary) != expected:
                raise ValueError(f"资源校验失败：{name}")
            temporary.replace(target)
            copied += 1
        finally:
            temporary.unlink(missing_ok=True)
    print(f'已校验 {len(manifest["files"])} 个运行资源，本次写入 {copied} 个。')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-install", type=Path,
                        default=Path(os.environ.get("LOCALAPPDATA", ".")) / "Programs/IdentityVTreasureAssistant")
    restore(parser.parse_args().from_install.resolve())
