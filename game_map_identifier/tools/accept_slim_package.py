"""Accept a fresh installer and compare frozen lossless localization outputs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from multiprocessing import shared_memory
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.distribution import atomic_json
from src.user_package_policy import USER_PACKAGE_DEFAULTS


def worker_probe(application, sample, reference, test, env):
    local = application / "game_map_localizer"
    image = cv2.imdecode(np.fromfile(sample / "input_roi.png", np.uint8), cv2.IMREAD_COLOR)
    cfg = json.loads((sample / "config_runtime.json").read_text(encoding="utf-8"))
    # Compare storage formats with the same search window; a preceding request
    # must not enable temporal narrowing for only the second format.
    cfg.update(save_debug_images=False, save_full_debug_images=False, temporal_alignment_enabled=False,
               output_dir=str(test / "unexpected_localization_output"), output_dir_direct=True)
    memory = shared_memory.SharedMemory(create=True, size=image.nbytes)
    np.ndarray(image.shape, image.dtype, buffer=memory.buf)[:] = image
    with (test / "worker_stderr.log").open("w", encoding="utf-8") as error_log:
        worker = subprocess.Popen([str(local / "GameMapLocalizer.exe"), "--worker"], cwd=local,
                                  env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error_log,
                                  text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW)
        responses = queue.Queue()
        def read():
            for line in worker.stdout:
                responses.put(json.loads(line))
        threading.Thread(target=read, daemon=True).start()
        def send(value):
            worker.stdin.write(json.dumps(value, ensure_ascii=True) + "\n")
            worker.stdin.flush()
        runs = []
        try:
            send({"operation": "warmup", "config": str(local / "config.yaml")})
            assert responses.get(timeout=60).get("warmed")
            for directory in (reference, local / "templates_processed", local / "templates_processed"):
                settings = copy.deepcopy(cfg)
                settings["processed_template_dir"] = str(directory)
                started = time.perf_counter()
                send({"operation": "localize", "config_data": settings, "map_id": "nightmare_09_1st",
                      "image_shared_memory": {"name": memory.name, "shape": list(image.shape),
                                              "dtype": image.dtype.str, "nbytes": image.nbytes},
                      "write_result": False, "wait_for_alignment_visible_ack": True})
                phases = []
                while True:
                    response = responses.get(timeout=60)
                    assert response.get("ok"), response
                    phase = response.get("phase")
                    phases.append(phase)
                    if phase == "aligned":
                        send({"operation": "alignment_visible"})
                    if phase == "complete":
                        break
                result = response["result"]
                runs.append({"storage": "npy" if directory == reference else "npz",
                             "elapsed_ms": round((time.perf_counter()-started)*1000, 3),
                             "best_position": result["best_position"], "best_scale": result["best_scale"],
                             "top_k_candidates": result["top_k_candidates"], "phases": phases,
                             "timings": result.get("timings", {})})
            atomic_json(test / "storage_comparison_runs.json", runs)
            for run in runs[1:]:
                assert run["best_position"] == runs[0]["best_position"]
                assert run["best_scale"] == runs[0]["best_scale"]
                assert run["top_k_candidates"] == runs[0]["top_k_candidates"]
            assert not (test / "unexpected_localization_output").exists()
            send({"operation": "shutdown"})
            worker.wait(timeout=10)
            assert worker.returncode == 0
            return {"success": True, "candidate_results_identical": True,
                    "no_roi_masks_result_or_output_directory": True, "runs": runs}
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
            memory.close()
            memory.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--previous-release", type=Path, help="Optional real earlier installer for an upgrade acceptance")
    args = parser.parse_args()
    release, test = args.release.resolve(), args.test_root.resolve()
    test.mkdir(parents=True, exist_ok=True)
    application, user = test / "安装程序", test / "用户数据"
    if application.exists():
        raise RuntimeError("验收必须使用新的目录")
    report = {"success": False}
    try:
        if args.previous_release:
            previous = next(args.previous_release.resolve().glob("*-Setup.exe"))
            print("Installing previous release for real upgrade acceptance", flush=True)
            assert subprocess.run([str(previous), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-",
                                   f"/DIR={application}", f"/LOG={test/'previous_install.log'}"], timeout=240).returncode == 0
            report["upgrade_from"] = json.loads((application / "release.json").read_text(encoding="utf-8"))["version"]
        # A reviewed PNG must replace every previously preferred JPEG. Seed
        # exact obsolete file names, including layouts added after old builds.
        stale_routes = []
        cleanup = release / "reviewed_route_upgrade_cleanup.json"
        if cleanup.exists():
            for relative in json.loads(cleanup.read_text(encoding="utf-8")):
                for suffix in (".jpg", ".jpeg"):
                    path = (application / relative).with_suffix(suffix)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"obsolete pre-PNG reviewed route acceptance marker")
                    stale_routes.append(path)
        obsolete = application / "game_map_localizer/templates_processed/nightmare_09_1st/distance_transform.npy"
        duplicate = application / "assets/difficulty_zhanshi_fast_routes_numbered/obsolete.txt"
        for path in (obsolete, duplicate):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"obsolete release-owned resource")
        calibration = user / "workspace/config/confirmed_semantic_cv_scales.json"
        atomic_json(calibration, {"acceptance_preserve_user_marker": True})
        nightmare_calibration = user / "workspace/config/nightmare_confirmed_semantic_cv_scales.json"
        old_defaults = application / "config/nightmare_confirmed_semantic_cv_scales.json"
        old_scales = json.loads(old_defaults.read_text(encoding="utf-8")) if old_defaults.exists() else {"layouts": {}}
        old_scales["acceptance_preserve_user_marker"] = True
        # A customized existing resolution must survive while missing release
        # defaults (such as the new 21/1F and 21/2F reference scales) are added.
        old_scales.setdefault("layouts", {}).setdefault("nightmare_21_1st", {})["1106x999"] = {
            "scale": 1.31, "roi_size": [1106, 999], "confirmed_at": "acceptance_user_calibration"}
        atomic_json(nightmare_calibration, old_scales)
        saved_sample = user / "workspace/assets/samples/user_created.txt"
        saved_sample.parent.mkdir(parents=True, exist_ok=True)
        saved_sample.write_text("existing user sample", encoding="utf-8")
        installer = next(release.glob("*-Setup.exe"))
        print("Installing into isolated acceptance directory", flush=True)
        assert subprocess.run([str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-",
                               f"/DIR={application}", f"/LOG={test/'install.log'}"], timeout=240).returncode == 0
        assert not obsolete.exists() and not duplicate.parent.exists()
        report["obsolete_release_files_removed"] = True
        assert all(not path.exists() for path in stale_routes)
        report["obsolete_route_jpegs_removed"] = len(stale_routes)
        report["installed_version"] = json.loads((application / "release.json").read_text(encoding="utf-8"))["version"]
        env = os.environ.copy()
        env["PATH"] = os.environ["SystemRoot"] + "/System32"
        for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(key, None)
        env.update(IVM_USER_DATA_DIR=str(user), PYINSTALLER_RESET_ENVIRONMENT="1",
                   TEMP=str(test), TMP=str(test))
        # Simulate settings left by the old package. Release-only switches
        # must override these without erasing the user's ordinary preference.
        atomic_json(user / "settings.json", {"debug_save": True, "semantic_cv_save_timing_metrics": True,
                                             "nightmare_clean_template_only_layouts": [f"nightmare_{n}" for n in range(22, 28)],
                                             "cheatsheet_alpha": 0.61})
        executable = application / "GameMapIdentifier.exe"
        print("Testing frozen classifiers without Python on PATH", flush=True)
        assert subprocess.run([str(executable), "--release-smoke", str(test / "model_smoke.json")], env=env, timeout=60).returncode == 0
        report["models"] = json.loads((test / "model_smoke.json").read_text(encoding="utf-8"))
        assert report["models"]["models"]["nightmare_map_cnn"]["labels"] == 24
        assert report["models"]["models"]["nightmare_map_cnn"]["gui_projection_valid"]
        assert report["models"]["models"]["nightmare_map_cnn"]["gui_classes"] == 24
        print("Testing normal GUI startup and managed debug defaults", flush=True)
        gui_env = dict(env, MAP_IDENTIFIER_QT_QA_EXIT_MS="6500")
        assert subprocess.run([str(executable)], env=gui_env, timeout=50).returncode == 0
        config = json.loads((user / "workspace/config/config.json").read_text(encoding="utf-8"))
        assert all(config[key] == value for key, value in USER_PACKAGE_DEFAULTS.items())
        assert config["cheatsheet_alpha"] == 0.61
        assert config["nightmare_clean_template_only_layouts"] == []
        assert json.loads(calibration.read_text(encoding="utf-8"))["acceptance_preserve_user_marker"]
        merged_scales = json.loads(nightmare_calibration.read_text(encoding="utf-8"))
        assert merged_scales["acceptance_preserve_user_marker"]
        for map_id, resolutions in old_scales["layouts"].items():
            for resolution, record in resolutions.items():
                assert merged_scales["layouts"][map_id][resolution] == record
        release_scales = json.loads((application / "config/nightmare_confirmed_semantic_cv_scales.json").read_text(encoding="utf-8"))
        imported = 0
        for map_id, resolutions in release_scales["layouts"].items():
            for resolution, record in resolutions.items():
                if resolution not in old_scales["layouts"].get(map_id, {}):
                    assert merged_scales["layouts"][map_id][resolution] == record
                    imported += 1
        report["new_scale_defaults_merged_without_overwriting_user"] = {"success": True, "new_records": imported}
        for filename in ("nightmare_floor_transition_links.json", "nightmare_second_floor_side_door_entry_points.json",
                         "nightmare_first_floor_front_door_entry_points.json", "nightmare_basement_tp_points.json",
                         "nightmare_per_layout_semantic_cv_scales.json"):
            assert (user / "workspace/config" / filename).read_bytes() == (application / "config" / filename).read_bytes()
        report["latest_nightmare_constraints_and_baseline_scales_loaded"] = True
        assert saved_sample.read_text(encoding="utf-8") == "existing user sample"
        assert not list((user / "workspace/assets/debug").rglob("events_*.jsonl"))
        report["production_defaults_enforced"] = True
        report["existing_calibration_and_samples_preserved"] = True
        report["gui_started_without_python_on_path"] = True
        from tools.validate_reviewed_route_bundle import verify_routes, verify_hud_choices
        report["reviewed_routes"] = verify_routes(application, user / "workspace")
        print("Testing choice surfaces and callbacks extracted from installed EXE", flush=True)
        report["hud_choices"] = verify_hud_choices(application)
        sample = ROOT / "assets/debug/semantic_cv_location/20260930_164225_730_nightmare_09_1st"
        print("Comparing frozen NPY/NPZ localization and checking zero artifact output", flush=True)
        report["localization"] = worker_probe(application, sample, ROOT.parent / "game_map_localizer/templates_processed", test, env)
        package_files = [f for f in (release / "application").rglob("*") if f.is_file()]
        for file in package_files:
            target = application / file.relative_to(release / "application")
            with file.open("rb") as source_stream, target.open("rb") as target_stream:
                assert hashlib.file_digest(source_stream, "sha256").digest() == hashlib.file_digest(target_stream, "sha256").digest()
        report["installed_files_match_package"] = len(package_files)
        report.update(installer_bytes=installer.stat().st_size,
                      installed_resource_bytes=sum(f.stat().st_size for f in package_files),
                      installer_sha256=hashlib.sha256(installer.read_bytes()).hexdigest())
        assert application.is_relative_to(test)
        assert subprocess.run([str(application / "unins000.exe"), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], timeout=120).returncode == 0
        assert not executable.exists() and calibration.is_file() and saved_sample.is_file()
        report["uninstall_preserves_user_state"] = True
        report["success"] = True
    except Exception:
        import traceback
        report["error"] = traceback.format_exc()
    atomic_json(test / "acceptance_report.json", report)
    print(json.dumps(report, ensure_ascii=True), flush=True)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
