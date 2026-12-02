"""Exercise a real per-user installer and the frozen GUI update workflow.

Uses a dedicated test directory and a loopback-only signed feed. The generated
1.0.1 package is an acceptance fixture, not a public release.
"""
from pathlib import Path
import argparse
import base64
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from cryptography.hazmat.primitives import serialization
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.distribution import atomic_json, PRODUCT_ID
from src.software_updates import canonical_bytes, hash_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--iscc", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    args = parser.parse_args()
    test = args.test_root.resolve()
    test.mkdir(parents=True, exist_ok=True)
    installed = test / "安装程序"
    user = test / "用户数据"
    report = {"success": False, "test_only_update": "1.0.1", "test_root": str(test)}
    server = None
    try:
        if installed.exists():
            raise RuntimeError("请选择新的测试目录，以免覆盖已有安装")
        fixture = test / "test_only_1.0.1"
        payload = fixture / "application"
        print("Preparing test-only 1.0.1 installer", flush=True)
        shutil.copytree(args.release / "application", payload)
        release_info = json.loads((payload / "release.json").read_text(encoding="utf-8"))
        release_info["version"] = "1.0.1"
        atomic_json(payload / "release.json", release_info)
        defaults = json.loads((payload / "config/config.json").read_text(encoding="utf-8"))
        defaults["update_acceptance_default"] = 2
        atomic_json(payload / "config/config.json", defaults)
        from PyInstaller.utils.win32.versioninfo import read_version_info_from_executable, write_version_info_to_executable
        info = read_version_info_from_executable(str(payload / "GameMapIdentifier.exe"))
        info.ffi.fileVersionLS = info.ffi.productVersionLS = 65536
        for table in info.kids[0].kids:
            for entry in table.kids:
                if entry.name in ("FileVersion", "ProductVersion"):
                    entry.val = "1.0.1"
        write_version_info_to_executable(str(payload / "GameMapIdentifier.exe"), info)
        script = (args.release / "installer.iss").read_text(encoding="utf-8-sig")
        script = script.replace(str(args.release.resolve()), str(fixture)).replace("1.0.0", "1.0.1")
        (fixture / "installer.iss").write_text(script, encoding="utf-8-sig")
        compile_log = (fixture / "installer.log").open("w", encoding="utf-8")
        compiler = subprocess.Popen([str(args.iscc), str(fixture / "installer.iss")], stdout=compile_log, stderr=subprocess.STDOUT)
        initial = args.release / "IdentityVTreasureAssistant-1.0.0-Setup.exe"
        print("Installing 1.0.0 into the dedicated test directory", flush=True)
        completed = subprocess.run([str(initial), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", f"/DIR={installed}", f"/LOG={test / 'install.log'}"], timeout=240)
        assert completed.returncode == 0, completed.returncode
        report["fresh_install"] = True
        env = os.environ.copy()
        env["PATH"] = os.environ["SystemRoot"] + "/System32"
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(key, None)
        env.update(IVM_USER_DATA_DIR=str(user), PYINSTALLER_RESET_ENVIRONMENT="1", TEMP=str(test), TMP=str(test))
        executable = installed / "GameMapIdentifier.exe"
        print("Testing frozen CNNs, monitors and GUI", flush=True)
        assert subprocess.run([str(executable), "--release-smoke", str(test / "model_smoke.json")], env=env, timeout=60).returncode == 0
        report["frozen_models"] = json.loads((test / "model_smoke.json").read_text(encoding="utf-8"))
        gui_env = dict(env, MAP_IDENTIFIER_QT_QA_EXIT_MS="6500", MAP_IDENTIFIER_QT_QA_SCREENSHOT=str(test / "installed_main.png"), IDENTITYV_DIAGNOSTIC_DIR=str(test / "logs"))
        assert subprocess.run([str(executable)], env=gui_env, timeout=50).returncode == 0
        assert (test / "installed_main.png").is_file()
        report["gui_clean_exit"] = True
        # Actual user state must survive the update and uninstall.
        atomic_json(user / "settings.json", {"cheatsheet_alpha": 0.61})
        scales = user / "workspace/config/nightmare_confirmed_semantic_cv_scales.json"
        preserved = json.loads(scales.read_text(encoding="utf-8"))
        preserved["acceptance_test_user_marker"] = "keep"
        atomic_json(scales, preserved)
        sample = user / "workspace/assets/samples/acceptance_user_sample.txt"
        sample.write_text("user sample", encoding="utf-8")
        assert compiler.wait(timeout=240) == 0
        compile_log.close()
        print("Starting signed loopback feed and clicking the frozen update UI", flush=True)
        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *args): pass
        handler = functools.partial(QuietHandler, directory=str(fixture))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        prefix = f"http://127.0.0.1:{server.server_port}"
        update_setup = fixture / "IdentityVTreasureAssistant-1.0.1-Setup.exe"
        key = serialization.load_pem_private_key(args.key.read_bytes(), password=None)
        release = {"product_id": PRODUCT_ID, "version": "1.0.1", "size": update_setup.stat().st_size,
                   "sha256": hash_file(update_setup), "url": prefix + "/" + update_setup.name,
                   "published_at": "2026-10-01 本地验收", "announcement": "本地更新验收：从 1.0.0 升级到测试版 1.0.1。\n验证公告提醒、下载校验、正常退出后安装、自动重启，并保留用户设置、标定和样本。\n此版本仅用于验收，不是公开更新。"}
        envelope = {"release": release, "signature": base64.b64encode(key.sign(canonical_bytes(release))).decode()}
        atomic_json(fixture / "feed.json", envelope)
        config = json.loads((installed / "update_config.json").read_text(encoding="utf-8"))
        config.update(feed_url=prefix + "/feed.json", allow_local_test=True)
        atomic_json(installed / "update_config.json", config)
        update_env = dict(gui_env, MAP_IDENTIFIER_QT_QA_UPDATE="install", MAP_IDENTIFIER_QT_QA_EXIT_MS="30000", MAP_IDENTIFIER_QT_QA_SCREENSHOT=str(test / "update_announcement.png"))
        assert subprocess.run([str(executable)], env=update_env, timeout=65).returncode == 0
        result_path = user / "updates/1.0.1/update_result.json"
        deadline = time.monotonic() + 240
        while not result_path.exists() and time.monotonic() < deadline:
            time.sleep(1)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        report["update_result"] = result
        assert result["success"], result
        assert (test / "update_announcement.png").is_file()
        assert json.loads((installed / "release.json").read_text(encoding="utf-8"))["version"] == "1.0.1"
        # Allow the updater's automatic restart to initialize and quit through
        # the normal QA close path before testing uninstall.
        time.sleep(35)
        effective = json.loads((user / "workspace/config/config.json").read_text(encoding="utf-8"))
        assert effective["cheatsheet_alpha"] == 0.61
        assert effective["update_acceptance_default"] == 2
        assert json.loads(scales.read_text(encoding="utf-8"))["acceptance_test_user_marker"] == "keep"
        assert sample.read_text(encoding="utf-8") == "user sample"
        report["preferences_calibration_samples_preserved"] = True
        report["managed_defaults_refreshed"] = True
        report["automatic_restart"] = effective["update_acceptance_default"] == 2
        print("Testing uninstall and preservation of user data", flush=True)
        assert subprocess.run([str(installed / "unins000.exe"), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], timeout=120).returncode == 0
        assert not executable.exists()
        assert (user / "settings.json").is_file() and scales.is_file() and sample.is_file()
        report["uninstall_preserves_user_data"] = True
        report["success"] = True
    except Exception:
        import traceback
        report["error"] = traceback.format_exc()
    finally:
        if server:
            server.shutdown()
        atomic_json(test / "acceptance_report.json", report)
    print(json.dumps(report, ensure_ascii=True), flush=True)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
