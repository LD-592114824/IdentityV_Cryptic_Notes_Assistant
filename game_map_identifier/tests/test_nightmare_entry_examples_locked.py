from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.recognition_profiles import NIGHTMARE_PROFILE


ROOT = Path(__file__).resolve().parents[1]
ENTRY_DIR = ROOT / "assets" / "entry_templates" / "nightmare"
LOCK_PATH = ROOT / "config" / "nightmare_entry_examples.lock.json"
SELECTION_PATH = ENTRY_DIR / "selection_manifest.json"


def test_locked_nightmare_entry_examples_match_manual_selection() -> None:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8-sig"))
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8-sig"))
    entries = lock["entries"]

    assert lock["profile"] == "nightmare"
    locked_labels = [entry["label"] for entry in entries]
    assert locked_labels == list(selection["entries"])[: len(locked_labels)]
    assert set(locked_labels).issubset(NIGHTMARE_PROFILE.labels)
    assert {
        entry["label"]: entry["source"]
        for entry in entries
    } == {label: selection["entries"][label] for label in locked_labels}
    assert {f"nightmare_{index:02d}" for index in range(14, 19)}.issubset(selection["entries"])

    for entry in entries:
        target = ENTRY_DIR / entry["target"]
        source = ROOT / "assets" / "samples" / "nightmare_game_roi" / entry["source"]
        assert target.is_file()
        assert source.is_file()
        assert hashlib.sha256(target.read_bytes()).hexdigest().upper() == entry["sha256"]
        assert hashlib.sha256(source.read_bytes()).hexdigest().upper() == entry["sha256"]


def test_future_package_build_uses_locked_nightmare_entry_directory() -> None:
    script = (ROOT / "tools" / "build_user_package_v4.ps1").read_text(encoding="utf-8-sig")

    assert "Assert-NightmareEntryExamplesLocked" in script
    assert 'Copy-DirectoryContents $nightmareEntrySource (Join-Path $destination "data\\entry\\nightmare")' in script
    assert '$config.nightmare_recognition_entry_template_dir = "data/entry/nightmare"' in script
