"""Installed application identity, immutable resources and per-user state."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from .user_package_policy import USER_PACKAGE_DEFAULTS

APP_NAME = "第五人格摸金助手"
PUBLISHER = "飞侠乐迪"
PRODUCT_ID = "FeixiaLedi.IdentityVTreasureAssistant"
VERSION = "2.1.0"
MUTABLE_CONFIGS = {
    "confirmed_semantic_cv_scales.json", "nightmare_confirmed_semantic_cv_scales.json",
    "screenshot_scale_calibration.json", "window_capture_profiles.json",
}


def install_root():
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]


def installed():
    return getattr(sys, "frozen", False) and (install_root() / "release.json").is_file()


def user_root():
    return Path(os.environ.get("IVM_USER_DATA_DIR") or (Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "FeixiaLedi/IdentityVTreasureAssistant"))


def runtime_root():
    return user_root() / "workspace" if installed() else install_root()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _junction(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_junction():
        if target.resolve() == source.resolve():
            return
        # Only replace a directory junction; never remove a user's directory.
        if not target.is_junction():
            raise RuntimeError(f"资源链接位置已被普通文件夹占用：{target}")
        target.rmdir()
    result = subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(target), str(source)], capture_output=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError(f"无法创建资源目录链接：{target}")


def _merge_missing_confirmed_scales(source, target):
    """Import new release defaults while retaining every existing user record."""
    try:
        defaults = json.loads(source.read_text(encoding="utf-8-sig"))
        current = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return
    if not isinstance(defaults, dict) or not isinstance(current, dict):
        return
    layouts = defaults.get("layouts")
    saved = current.get("layouts", {})
    if not isinstance(layouts, dict) or not isinstance(saved, dict):
        return
    changed = False
    # Number 27 was reused for a different layout on 2026-10-29. A one-time
    # migration prevents old user calibrations (including other resolutions)
    # from overriding the replacement. Later user calibrations stay untouched.
    migration = "nightmare_27_replaced_20261029"
    if source.name == "nightmare_confirmed_semantic_cv_scales.json" and not current.get(migration):
        expected = {}
        for floor in ("b1", "1st", "2nd"):
            map_id = f"nightmare_27_{floor}"
            record = layouts.get(map_id, {}).get("1474x1332", {})
            if record.get("source") == "dimension_library_user_reviewed" and record.get("template_sha256"):
                expected[map_id] = record["template_sha256"]
        if len(expected) == 3:
            backup = target.with_name(target.stem + ".pre_nightmare27_20261029.json")
            if not backup.exists():
                # Exclusive creation leaves the original bytes recoverable.
                with backup.open("xb") as stream:
                    stream.write(target.read_bytes())
            for map_id, digest in expected.items():
                if map_id in saved:
                    records = saved[map_id]
                    saved[map_id] = {
                        size: record for size, record in records.items()
                        if isinstance(record, dict) and record.get("template_sha256") == digest
                    } if isinstance(records, dict) else {}
            current[migration] = True
            changed = True
    for map_id, resolutions in layouts.items():
        if not isinstance(resolutions, dict):
            continue
        if map_id not in saved:
            saved[map_id] = resolutions
            changed = True
        elif isinstance(saved[map_id], dict):
            for resolution, record in resolutions.items():
                if resolution not in saved[map_id]:
                    saved[map_id][resolution] = record
                    changed = True
    if changed:
        current["layouts"] = saved
        atomic_json(target, current)


def prepare_user_workspace():
    if not installed():
        return
    root, resource = runtime_root(), install_root()
    for name in ("data", "models", "game_map_localizer"):
        if (resource / name).exists():
            _junction(resource / name, root / name)
    (root / "assets").mkdir(parents=True, exist_ok=True)
    for path in (resource / "assets").iterdir():
        if path.is_dir() and path.name not in {"debug", "samples", "cache", "calibration"}:
            _junction(path, root / "assets" / path.name)
    for name in ("debug", "samples", "cache", "calibration"):
        (root / "assets" / name).mkdir(parents=True, exist_ok=True)
    (root / "config").mkdir(parents=True, exist_ok=True)
    for path in (resource / "config").glob("*.json"):
        if path.name == "config.json":
            continue
        target = root / "config" / path.name
        if path.name not in MUTABLE_CONFIGS or not target.exists():
            shutil.copy2(path, target)
        if path.name in {"confirmed_semantic_cv_scales.json", "nightmare_confirmed_semantic_cv_scales.json"}:
            _merge_missing_confirmed_scales(path, target)
    defaults = json.loads((resource / "config/config.json").read_text(encoding="utf-8-sig"))
    overrides_file = user_root() / "settings.json"
    overrides = json.loads(overrides_file.read_text(encoding="utf-8-sig")) if overrides_file.exists() else {}
    # Resource paths belong to a release; preferences belong to the user.
    defaults.update({k: v for k, v in overrides.items() if k not in resource_keys(defaults)})
    defaults.update(USER_PACKAGE_DEFAULTS)
    atomic_json(root / "config/config.json", defaults)


def resource_keys(defaults):
    return set(USER_PACKAGE_DEFAULTS) | {"nightmare_clean_template_only_layouts"} | {k for k, v in defaults.items() if isinstance(v, str) and (v.startswith(("assets/", "data/", "models/", "game_map_localizer")) or k == "semantic_cv_python")}


def save_preferences(path, config):
    if not installed() or path.resolve() != (runtime_root() / "config/config.json").resolve():
        return False
    defaults = json.loads((install_root() / "config/config.json").read_text(encoding="utf-8-sig"))
    protected = resource_keys(defaults)
    overrides = {k: v for k, v in config.items() if k not in protected and (k not in defaults or defaults[k] != v)}
    atomic_json(user_root() / "settings.json", overrides)
    atomic_json(path, dict(config, **USER_PACKAGE_DEFAULTS))
    return True
