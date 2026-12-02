"""Portable entry point and isolated executable smoke test for the labeler."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import traceback

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cnn_sample_labeler as labeler


def smoke_test(report_path: Path) -> int:
    import numpy as np
    from src.capture import CaptureInfo, grab_screen_roi, primary_screen_bounds
    from src.recognition_profiles import NIGHTMARE_PROFILE
    from src.utils import imread_unicode

    original_root = labeler.ROOT
    app = None
    report = {"frozen": bool(getattr(sys, "frozen", False)), "executable": sys.executable,
              "runtime_root": str(original_root), "python_version": sys.version, "checks": {}}
    try:
        with tempfile.TemporaryDirectory(prefix="labeler_smoke_") as temp:
            labeler.ROOT = Path(temp)
            (labeler.ROOT / "config").mkdir()
            for name in ("config.json", "maps.json", "nightmare_sample_label_groups.json"):
                source = original_root / "config" / name
                if source.exists():
                    shutil.copy2(source, labeler.ROOT / "config" / name)
            app = labeler.CNNSampleLabeler(NIGHTMARE_PROFILE)
            app.update()
            app._poll_global_hotkeys = lambda: None
            if app._hotkey_job:
                app.after_cancel(app._hotkey_job)
                app._hotkey_job = None
            checks = report["checks"]
            checks["startup_stopped"] = "已停止" in app.monitor_state_var.get()
            app.map_combo.set(app._label_text("nightmare_09"))
            checks["selected_group_tracks"] = "nightmare_09" in app.monitor_group_var.get()
            arr = np.full((48, 64, 3), 100, np.uint8)
            app._capture_roi = lambda: (CaptureInfo(arr, (0, 0, 64, 48), "smoke_test"), arr)
            app.start_sampling()
            checks["sampling_saves_png_and_manifest"] = (len(app.samples) == 1 and app.group_counts["nightmare_09"] == 1 and imread_unicode(app._sample_path(app.samples[0])).shape == arr.shape)
            checks["sampling_state"] = "采集中" in app.monitor_state_var.get()
            app.toggle_pause()
            app.map_var.set(app._label_text("nightmare_03"))
            checks["pause_keeps_actual_destination"] = ("已暂停" in app.monitor_state_var.get() and "nightmare_09" in app.monitor_group_var.get() and "1 张" in app.monitor_count_var.get())
            app.iconify()
            app.update()
            checks["monitor_visible_with_main_minimized"] = bool(app.monitor_window.winfo_viewable())
            app.toggle_pause()
            checks["resume_state"] = "采集中" in app.monitor_state_var.get()
            app.stop_sampling()
            checks["stop_cancels_capture"] = ("已停止" in app.monitor_state_var.get() and app._capture_job is None)
            # Exercise existing relabel/delete flows against isolated samples.
            labeler.messagebox.askyesno = lambda *args, **kwargs: True
            app.tree.selection_set(app.tree.get_children()[0])
            app.relabel_selected()
            checks["relabel_updates_group_count"] = (app.group_counts["nightmare_03"] == 1 and app.group_counts["nightmare_09"] == 0 and "1 张" in app.monitor_count_var.get())
            app.tree.selection_set(app.tree.get_children()[0])
            app.delete_selected()
            checks["delete_updates_group_count"] = app.group_counts["nightmare_03"] == 0
            app.monitor_window.withdraw()
            app.show_monitor()
            app.update()
            checks["monitor_reopens"] = bool(app.monitor_window.winfo_viewable())
            # Real capture verifies mss/DLLs in the bundle without creating training data.
            left, top, width, height = primary_screen_bounds()
            screen = grab_screen_roi((left, top, min(32, width), min(24, height)))
            checks["real_screen_capture"] = screen.shape[:2] == (min(24, height), min(32, width))
            report["monitor_capture_excluded"] = getattr(app, "monitor_capture_excluded", False)
            report["monitor_size"] = [app.monitor_window.winfo_width(), app.monitor_window.winfo_height()]
            report["passed"] = all(checks.values())
            app.on_close()
            app = None
    except Exception:
        report["passed"] = False
        report["error"] = traceback.format_exc()
    finally:
        if app is not None:
            app.destroy()
        labeler.ROOT = original_root
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["passed"] else 1


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke-test":
        return smoke_test(Path(sys.argv[2]))
    try:
        return labeler.main(["--profile", "nightmare"])
    except Exception:
        details = traceback.format_exc()
        log = labeler.ROOT / "logs" / "startup_error.txt"
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(details, encoding="utf-8")
        except OSError:
            pass
        labeler.messagebox.showerror("启动失败", f"{details.splitlines()[-1]}\n\n诊断日志：{log}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
