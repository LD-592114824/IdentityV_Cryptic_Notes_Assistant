"""Wait for application shutdown, install, and restore files on failure."""
from pathlib import Path
import ctypes
from ctypes import wintypes
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.software_updates import verify_release, hash_file, version_tuple
from src.distribution import atomic_json, PRODUCT_ID


def wait_for_exit(pids, timeout=45):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    deadline = time.monotonic() + timeout
    for pid in pids:
        handle = kernel.OpenProcess(0x00100000, False, int(pid))
        if handle:
            try:
                if kernel.WaitForSingleObject(handle, max(0, int((deadline-time.monotonic())*1000))) != 0:
                    raise RuntimeError("主程序尚未正常退出，更新已取消")
            finally:
                kernel.CloseHandle(handle)


def uninstall_registry_snapshot():
    import winreg
    path = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{93BD9E30-4563-4A3E-A3CD-40C763698F51}_is1"
    values = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
            for index in range(winreg.QueryInfoKey(key)[1]):
                values.append(winreg.EnumValue(key, index))
    except FileNotFoundError:
        return None
    return path, values


def restore_uninstall_registry(snapshot):
    if snapshot:
        import winreg
        path, values = snapshot
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, path) as key:
            for name, data, kind in values:
                winreg.SetValueEx(key, name, 0, kind, data)


def apply(job_path):
    job = json.loads(job_path.read_text(encoding="utf-8"))
    result_path = job_path.parent / "update_result.json"
    report = {"success": False, "rollback_restored": False}
    root = Path(job["install_root"]).resolve()
    backup = job_path.parent / f"rollback_{time.time_ns()}"
    report["backup_dir"] = str(backup)
    backup_complete = False
    registry = None
    environment = os.environ.copy()
    environment["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    try:
        release = verify_release(job["envelope"], job["config"]["public_key"])
        current = json.loads((root / "release.json").read_text(encoding="utf-8"))
        if current["product_id"] != PRODUCT_ID:
            raise ValueError("安装目录不属于本软件")
        if version_tuple(release["version"]) <= version_tuple(current["version"]):
            raise ValueError("更新版本必须高于当前版本")
        installer = Path(job["installer"])
        if installer.stat().st_size != release["size"] or hash_file(installer) != release["sha256"]:
            raise ValueError("安装包再次验证失败")
        wait_for_exit(job["pids"])
        required = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        if shutil.disk_usage(backup.parent).free < required * 2 + release["size"]:
            raise RuntimeError("磁盘空间不足以备份及更新")
        shutil.copytree(root, backup)
        backup_complete = True
        registry = uninstall_registry_snapshot()
        ctypes.windll.kernel32.SetDllDirectoryW(None)
        completed = subprocess.run([str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", f"/DIR={root}"], env=environment, timeout=600)
        if completed.returncode != 0:
            raise RuntimeError(f"安装器失败，代码 {completed.returncode}")
        updated = json.loads((root / "release.json").read_text(encoding="utf-8"))
        if updated["version"] != release["version"] or updated["product_id"] != PRODUCT_ID:
            raise RuntimeError("安装后版本检查失败")
        report["success"] = True
    except Exception:
        report["error"] = traceback.format_exc()
        if backup_complete:
            try:
                shutil.copytree(backup, root, dirs_exist_ok=True)
                restore_uninstall_registry(registry)
                report["rollback_restored"] = True
            except Exception:
                report["rollback_error"] = traceback.format_exc()
    atomic_json(result_path, report)
    if report["success"] or report["rollback_restored"]:
        subprocess.Popen([str(root / "GameMapIdentifier.exe")], env=environment)
    elif not report["success"]:
        ctypes.windll.user32.MessageBoxW(None, f"更新未完成，旧版本保留。\n诊断文件：{result_path}", "第五人格摸金助手", 0x10)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(apply(Path(sys.argv[1])))
