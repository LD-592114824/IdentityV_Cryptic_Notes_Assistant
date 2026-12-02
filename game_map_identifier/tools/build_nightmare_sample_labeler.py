"""Build a relocatable Windows executable and a separate verified sample archive."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = ("torch", "torchvision", "PySide6", "matplotlib", "scipy", "pandas", "transformers", "pytest")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dist", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    package = out / "NightmareSampleLabeler"
    if package.exists():
        raise RuntimeError(f"Output package already exists; choose a new output directory: {package}")
    dist = args.dist
    if dist is None:
        work = out / "build"
        command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed", "--name", "NightmareSampleLabeler",
                   "--distpath", str(work / "dist"), "--workpath", str(work / "work"), "--specpath", str(work), "--paths", str(ROOT)]
        for name in EXCLUDED:
            command += ["--exclude-module", name]
        command.append(str(ROOT / "tools/nightmare_sample_labeler_portable.py"))
        subprocess.run(command, cwd=ROOT, check=True)
        dist = work / "dist/NightmareSampleLabeler"
    shutil.copytree(dist, package)
    # The labeler needs names and ROI validation, not the recognition models
    # or absolute template/model/debug paths from the developer's full config.
    original_config = read(ROOT / "config/config.json")
    keys = ("capture_mode", "screen_capture_roi", "window_relative_map_roi", "current_map_feature_roi", "template_roi_key", "template_roi_fallback_keys")
    write(package / "config/config.json", {k: original_config[k] for k in keys if k in original_config})
    maps = read(ROOT / "config/maps.json")
    map_config = {}
    for key, value in maps.items():
        map_config[key] = {k: v for k, v in value.items() if k == "name" or k.endswith("roi")}
        map_config[key]["full_image"] = f"assets/map_placeholders/{key}.png"
    write(package / "config/maps.json", map_config)
    for name in ("nightmare_sample_label_groups.json", "nightmare_sample_labeler.json"):
        if (ROOT / "config" / name).exists():
            shutil.copy2(ROOT / "config" / name, package / "config" / name)
    manifest_source = ROOT / "config/nightmare_screenshot_samples.json"
    manifest_hash = sha256(manifest_source)
    manifest = read(manifest_source)
    empty = dict(manifest, samples=[])
    write(package / "config/nightmare_screenshot_samples.json", empty)
    (package / "assets/samples/nightmare_game_roi").mkdir(parents=True)
    (package / "启动工具.cmd").write_text('@echo off\r\nstart "" "%~dp0NightmareSampleLabeler.exe"\r\n', encoding="gbk")
    (package / "以管理员身份启动.cmd").write_text('@echo off\r\nset "NIGHTMARE_LABELER_EXE=%~dp0NightmareSampleLabeler.exe"\r\npowershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command "Start-Process -FilePath $env:NIGHTMARE_LABELER_EXE -WorkingDirectory (Split-Path -LiteralPath $env:NIGHTMARE_LABELER_EXE) -Verb RunAs"\r\n', encoding="gbk")
    readme = """噩梦模式样本采集标注工具 · Windows 10/11 64 位迁移包

一、安装与启动
1. 把 程序包.zip 解压到一个可写目录，例如 D:\\NightmareTools。不要直接在压缩包内启动。
2. 打开 NightmareSampleLabeler 文件夹，双击 NightmareSampleLabeler.exe。无需安装 Python，程序运行不需要联网。
3. 保留 _internal 文件夹及 config、assets 文件夹，不能只复制 exe。
4. 如游戏以管理员权限运行，可使用“以管理员身份启动.cmd”。

二、迁移历史样本
本程序包已保留分类组定义，初始图片数为 0。历史样本包保存本次打包时的全部在用噩梦样本及对应清单。
关闭工具，把 历史样本包.zip 解压到程序包的同一个上级目录，让两个 NightmareSampleLabeler 文件夹合并；确认覆盖其中的样本清单。
应得到同一个 NightmareSampleLabeler/config/nightmare_screenshot_samples.json 和 assets/samples/nightmare_game_roi。
请在首次采集前恢复历史数据；历史样本清单会替换程序包中的清单。
迁移完成后，工具显示的历史数量应与迁移清单中的样本总数一致。删除区、其他模式数据及识别模型不包含在本样本包中。

三、采集操作
选择组别后 F6 开始，F7 暂停/继续，F8 停止，F10 单张采样。先确认分组，再开始采集。
监控小窗默认置顶，显示实际保存的分组、组内样本总数和采集状态。主窗口最小化后小窗仍显示。
小窗提供暂停/继续、停止、主窗口按钮，可拖动标题栏。关闭小窗只隐藏它，可从主窗口“显示监控小窗”重新打开。
系统支持时小窗会从屏幕采集中排除；仍建议放在采集区域外。

四、新电脑必须检查采集区域
旧工具默认固定区域是屏幕物理像素 [1037, 430, 963, 714]，不会自动随新电脑分辨率或游戏窗口变化。
先停止采集，通过“设置采集区域”填写新电脑游戏小地图的左上角 X/Y 和宽/高；设置保存到 config/nightmare_sample_labeler.json。
用 F10 保存一张检查预览，再开始批量采集。为延续现有训练数据规格，尽量维持同一游戏界面比例和 963×714 的采样尺寸。
自定义尺寸会记录新的 roi_version 及实际采集区域，不能把任意桌面区域当作训练小地图。

五、保存与备份
新图片在 assets/samples/nightmare_game_roi；标注清单在 config/nightmare_screenshot_samples.json；分类组在 config/nightmare_sample_label_groups.json。
迁移或备份时关闭工具，整体复制以上目录。可为 exe 创建新电脑的桌面快捷方式；不要复制原电脑指向 D:\\IVH 的旧快捷方式。
启动异常记录在 logs/startup_error.txt。验证报告在迁移包上级目录，--smoke-test 报告路径 可执行不改动真实样本的诊断。

打包方式：PyInstaller 单目录包，包含 Python、Tk、OpenCV、NumPy、Pillow、mss。
参考：https://pyinstaller.org/en/stable/operating-mode.html
"""
    (out / "迁移使用说明.txt").write_text(readme, encoding="utf-8-sig")
    (package / "使用说明.txt").write_text(readme, encoding="utf-8-sig")
    # Confirm the frozen binary loads Tk and captures the screen before shipping.
    report_path = out / "打包程序验证.json"
    subprocess.run([str(package / "NightmareSampleLabeler.exe"), "--smoke-test", str(report_path)], check=True, timeout=45)
    assert read(report_path)["passed"]
    samples_archive = out / "历史样本包.zip"
    sample_inventory = []
    seen = set()
    normalized = dict(manifest, samples=[dict(s) for s in manifest["samples"]])
    with zipfile.ZipFile(samples_archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for index, item in enumerate(normalized["samples"]):
            source = Path(item["image"])
            source = source if source.is_absolute() else ROOT / source
            if not source.is_file():
                raise FileNotFoundError(source)
            relative = Path("assets/samples/nightmare_game_roi") / source.name
            item["image"] = relative.as_posix()
            if relative.as_posix() not in seen:
                seen.add(relative.as_posix())
                z.write(source, (Path("NightmareSampleLabeler") / relative).as_posix())
                sample_inventory.append({"path": relative.as_posix(), "bytes": source.stat().st_size, "sha256": sha256(source)})
            if (index + 1) % 1000 == 0:
                print(f"Archived {index+1}/{len(normalized['samples'])} samples", flush=True)
        z.writestr("NightmareSampleLabeler/config/nightmare_screenshot_samples.json", json.dumps(normalized, ensure_ascii=False, indent=2))
        if (ROOT / "config/nightmare_sample_label_groups.json").exists():
            z.write(ROOT / "config/nightmare_sample_label_groups.json", "NightmareSampleLabeler/config/nightmare_sample_label_groups.json")
    if sha256(manifest_source) != manifest_hash:
        raise RuntimeError("Source manifest changed while packaging; rebuild after stopping collection.")
    write(out / "历史样本文件校验.json", sample_inventory)
    program_archive = out / "程序包.zip"
    with zipfile.ZipFile(program_archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(out).as_posix())
    for archive in (program_archive, samples_archive):
        with zipfile.ZipFile(archive) as z:
            bad = z.testzip()
            if bad:
                raise RuntimeError(f"Archive CRC failed: {bad}")
    write(out / "迁移清单.json", {"platform": "Windows 10/11 x64", "requires_python_install": False,
          "sample_count": len(normalized["samples"]), "image_file_count": len(sample_inventory),
          "sample_image_bytes": sum(x["bytes"] for x in sample_inventory), "source_manifest_sha256": manifest_hash,
          "archives": [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for p in (program_archive, samples_archive)]})
    (out / "SHA256SUMS.txt").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in (program_archive, samples_archive)), encoding="utf-8")
    print(f"DONE: {out}", flush=True)


if __name__ == "__main__":
    main()
