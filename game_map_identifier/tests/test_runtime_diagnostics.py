from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_diagnostic_process(directory: Path, source: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["IDENTITYV_DIAGNOSTIC_DIR"] = str(directory)
    return subprocess.run(
        [sys.executable, "-c", source],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_runtime_diagnostics_marks_clean_exit_and_flushes_events(tmp_path: Path) -> None:
    result = _run_diagnostic_process(
        tmp_path,
        "from src.runtime_diagnostics import initialize_runtime_diagnostics, diagnostic_event, mark_clean_exit; "
        "initialize_runtime_diagnostics(); diagnostic_event('test_checkpoint', value=7); mark_clean_exit('test')",
    )
    assert result.returncode == 0, result.stderr
    latest = json.loads((tmp_path / "latest_session.json").read_text(encoding="utf-8"))
    assert latest["status"] == "clean_exit"
    events = "".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("events_*.jsonl"))
    assert '"event":"test_checkpoint"' in events
    assert '"value":7' in events


def test_runtime_diagnostics_leaves_running_marker_after_abrupt_exit(tmp_path: Path) -> None:
    result = _run_diagnostic_process(
        tmp_path,
        "import os; from src.runtime_diagnostics import initialize_runtime_diagnostics, diagnostic_event; "
        "initialize_runtime_diagnostics(); diagnostic_event('before_native_exit'); os._exit(23)",
    )
    assert result.returncode == 23
    latest = json.loads((tmp_path / "latest_session.json").read_text(encoding="utf-8"))
    assert latest["status"] == "running"
    events = "".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("events_*.jsonl"))
    assert '"event":"before_native_exit"' in events


def test_user_release_keeps_bounded_error_log_without_event_archive(tmp_path):
    result = _run_diagnostic_process(
        tmp_path,
        "import logging; from src import distribution; distribution.installed=lambda: True; "
        "from src.runtime_diagnostics import initialize_runtime_diagnostics, diagnostic_event; "
        "initialize_runtime_diagnostics(); "
        "[diagnostic_event('location', request=i) for i in range(1000)]; "
        "logging.info('ordinary location'); logging.warning('test fault'); "
        "h=logging.getLogger().handlers[0]; assert h.maxBytes==1048576 and h.backupCount==2",
    )
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.glob("events_*.jsonl"))
    text = (tmp_path / "application.log").read_text(encoding="utf-8")
    assert "test fault" in text and "ordinary location" not in text
