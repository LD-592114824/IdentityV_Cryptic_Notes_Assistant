"""Build the main application, CV worker, updater and an Inno Setup installer."""
from pathlib import Path
import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT.parent / "game_map_localizer"
sys.path.insert(0, str(ROOT))
from src.distribution import APP_NAME, PUBLISHER, PRODUCT_ID
from src.user_package_policy import USER_PACKAGE_DEFAULTS
from tools.user_package_resources import route_directories, copy_processed_template, obsolete_resource_deletions, installer_file_entries, copy_phosphorosis_routes


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def build_exe(entry, name, cwd, work, windowed=True, qt=False, datas=(), version="1.0.0"):
    from PyInstaller.utils.win32.versioninfo import VSVersionInfo, FixedFileInfo, StringFileInfo, StringTable, StringStruct, VarFileInfo, VarStruct
    numbers = tuple(map(int, version.split("."))) + (0,)
    metadata = VSVersionInfo(ffi=FixedFileInfo(filevers=numbers, prodvers=numbers, mask=0x3f, flags=0, OS=0x40004, fileType=1, subtype=0, date=(0, 0)),
        kids=[StringFileInfo([StringTable("080404b0", [StringStruct("CompanyName", PUBLISHER), StringStruct("ProductName", APP_NAME),
            StringStruct("FileDescription", APP_NAME if name == "GameMapIdentifier" else APP_NAME + " " + name),
            StringStruct("FileVersion", version), StringStruct("ProductVersion", version), StringStruct("OriginalFilename", name + ".exe")])]),
            VarFileInfo([VarStruct("Translation", [2052, 1200])])])
    version_file = work / (name + "_version.txt")
    version_file.write_text(str(metadata), encoding="utf-8")
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--name", name,
               "--distpath", str(work / "dist"), "--workpath", str(work / "work"), "--specpath", str(work), "--paths", str(cwd), "--version-file", str(version_file)]
    if windowed:
        command.append("--windowed")
    if name == "GameMapIdentifier":
        command += ["--icon", str(ROOT / "assets/ui/app_icon.ico")]
    excluded = ["torch", "torchvision", "torchaudio", "ultralytics", "onnx", "onnxruntime", "onnxscript", "onnxslim", "matplotlib", "scipy", "sklearn", "pandas", "pytest", "transformers"]
    if not qt:
        excluded.append("PySide6")
    for module in excluded:
        command += ["--exclude-module", module]
    for source, destination in datas:
        command += ["--add-data", f"{source};{destination}"]
    command.append(str(entry))
    with (work / f"{name}.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)
    target = work / "dist" / name
    bundle_vc_runtime(target)
    return target


def bundle_vc_runtime(target):
    # ICU/OpenCV can import unversioned MSVC C++ runtime DLLs before PySide6
    # adds its own subdirectory. Include app-local copies in every worker.
    source = Path(sys.prefix) / "Lib/site-packages/PySide6"
    for pattern in ("MSVCP140*.dll", "VCRUNTIME140*.dll"):
        for dll in source.glob(pattern):
            shutil.copy2(dll, target / "_internal" / dll.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iscc", type=Path, required=True)
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--signing-key", type=Path, required=True, help="发布者私钥，必须位于输出目录之外")
    parser.add_argument("--feed-url", default="", help="正式 HTTPS 更新公告地址")
    parser.add_argument("--allowed-host", action="append", default=[], help="额外安装包/CDN 域名，可重复")
    parser.add_argument("--skip-exe", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    private_path = args.signing_key.resolve()
    if private_path.is_relative_to(out):
        parser.error("发布私钥必须保存在发布输出目录之外")
    from urllib.parse import urlsplit
    from src.software_updates import check_url, version_tuple
    version_tuple(args.version)
    allowed_hosts = sorted(set(args.allowed_host + ([urlsplit(args.feed_url).hostname] if args.feed_url else [])))
    if args.feed_url:
        check_url(args.feed_url, {"allowed_hosts": allowed_hosts})
    work = out / "build"
    work.mkdir(parents=True, exist_ok=True)
    if not args.skip_exe:
        print("Building main application", flush=True)
        build_exe(ROOT / "run_app.py", "GameMapIdentifier", ROOT, work, qt=True,
                  datas=[(ROOT / "src/presentation/qt/assets", "src/presentation/qt/assets")], version=args.version)
        print("Building localization worker", flush=True)
        build_exe(LOCAL / "localize_frame.py", "GameMapLocalizer", LOCAL, work, windowed=False, version=args.version)
        print("Building updater", flush=True)
        build_exe(ROOT / "tools/update_helper.py", "UpdateHelper", ROOT, work, version=args.version)
    package = out / "application"
    if package.exists():
        raise RuntimeError("请使用新的发布目录，避免旧资源混入新用户包")
    package.mkdir()
    shutil.copytree(work / "dist/GameMapIdentifier", package, dirs_exist_ok=True)
    shutil.copytree(work / "dist/GameMapLocalizer", package / "game_map_localizer", dirs_exist_ok=True)
    shutil.copytree(work / "dist/UpdateHelper", package / "update_helper", dirs_exist_ok=True)
    for runtime in (package, package / "game_map_localizer", package / "update_helper"):
        bundle_vc_runtime(runtime)
    mappings = []
    def copy(source, dest, *, exclude=()):
        source = Path(source)
        if not source.is_dir():
            raise FileNotFoundError(source)
        shutil.copytree(source, package / dest, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.bak*", "_backup", "*before*", "*.pt", *exclude))
        mappings.append((str(source).replace("\\", "/"), dest))
    copy(ROOT / "assets/ui", "assets/ui")
    runtime_config = json.loads((ROOT / "config/config.json").read_text(encoding="utf-8-sig"))
    copy(ROOT / "assets/entry_templates", "assets/entry_templates")
    # Only reviewed manifests, four floor images and the NCC entrance assets.
    # Development caches, YOLO training models and archived variants stay out.
    from src.phosphorosis_templates import load_catalog
    for difficulty in ('difficulty', 'nightmare'):
        catalog = load_catalog(ROOT, difficulty, verify_hashes=True)
        manifest = ROOT/f'assets/modes/phosphorosis/{difficulty}/templates.json'
        target_manifest = package/manifest.relative_to(ROOT)
        target_manifest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest, target_manifest)
        for floor in catalog.floors:
            target = package/floor.path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(floor.path, target)
    write(out / "phosphorosis_route_integrity.json", copy_phosphorosis_routes(ROOT, package))
    entrance = package/'assets/modes/phosphorosis/entrance_detector'
    entrance.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT/'assets/modes/phosphorosis/scale_policy.json', entrance.parent/'scale_policy.json')
    for name in ('entrance_ncc.png', 'template_anchors.json'):
        shutil.copy2(ROOT/'assets/modes/phosphorosis/entrance_detector'/name, entrance/name)
    # Joint recognition imports the same localizer into the main process under
    # an isolated namespace. The worker executable alone cannot provide it.
    shutil.copy2(LOCAL/'localize_frame.py', package/'game_map_localizer/localize_frame.py')
    local_sources = package/'game_map_localizer/src'
    local_sources.mkdir(exist_ok=True)
    for path in (LOCAL/'src').glob('*.py'):
        shutil.copy2(path, local_sources/path.name)
    for relative in route_directories(runtime_config):
        copy(ROOT / relative, relative)
    copy(ROOT / "data/templates/first_floor", "data/templates/first_floor")
    copy(ROOT / "data/templates/second_floor", "data/templates/second_floor")
    copy(ROOT / "data/entry", "data/entry")
    copy(ROOT / "data/maps", "data/maps")
    copy(LOCAL / "templates_nightmare_clean", "game_map_localizer/templates_nightmare_clean")
    distance_fields = []
    for directory in (LOCAL / "templates_processed").iterdir():
        if directory.is_dir() and re.fullmatch(r"(?:map|nightmare)_\d{2}_(?:1st|2nd|b1)", directory.name):
            distance_fields.append(copy_processed_template(directory, package / "game_map_localizer/templates_processed" / directory.name))
    write(out / "distance_field_integrity.json", distance_fields)
    for name in ("map_cnn.onnx", "map_cnn_info.json", "nightmare_map_cnn.onnx", "nightmare_map_cnn_info.json"):
        (package / "models").mkdir(exist_ok=True)
        shutil.copy2(ROOT / "models" / name, package / "models" / name)
    weights = "player_marker_yolo_runs/yolo11n_player_markers_v4/weights/best_opset12.onnx"
    target = package / "game_map_localizer" / weights
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LOCAL / weights, target)
    mappings += [(str(ROOT).replace("\\", "/"), ""), (str(LOCAL).replace("\\", "/"), "game_map_localizer")]
    mappings.sort(key=lambda pair: len(pair[0]), reverse=True)
    def portable(value):
        if isinstance(value, list):
            return [portable(v) for v in value]
        if isinstance(value, dict):
            # Calibration provenance can point at a private, temporary capture.
            # It is not a runtime resource and must not enter the public bundle.
            return {portable(k): portable(v) for k, v in value.items()
                    if k not in {"source_screenshot", "prediction_path", "source_manifest", "source_candidates", "review_report", "source_rebuild_index"}}
        if isinstance(value, str):
            normal = value.replace("\\", "/")
            # Developer templates live beside the source application. In the
            # installed bundle the worker/templates live inside the app.
            if normal.startswith("../game_map_localizer/"):
                return normal[3:]
            for source, destination in mappings:
                if normal.lower() == source.lower():
                    return destination
                if normal.lower().startswith(source.lower() + "/"):
                    return (destination + normal[len(source):]).lstrip("/")
            if re.match(r"^[A-Za-z]:/", normal):
                # Older calibration records contain historical project paths.
                # Keep their numeric transforms; make image references portable.
                nightmare = re.search(r"/nightmare_maps/clean_template/(\d+)/([^/]+)$", normal, re.I)
                if nightmare:
                    number, filename = nightmare.groups()
                    floor = "b1" if "负" in filename or "-1" in filename else "2nd" if "2" in filename else "1st"
                    return f"game_map_localizer/templates_nightmare_clean/nightmare_{int(number):02d}_{floor}.png"
                image = re.search(r"/(map_\d{2}_(1st|2nd))(?:\([^/]*\))?\.(?:png|jpg)$", normal, re.I)
                if image:
                    name, floor = image.groups()
                    directory = "data/maps" if "/maps/" in normal.lower() else f"data/templates/{'first_floor' if floor == '1st' else 'second_floor'}"
                    candidates = [f"{directory}/{name}.{suffix}" for suffix in ("png", "jpg")]
                    return next((candidate for candidate in candidates if (package / candidate).exists()), candidates[0])
                for marker, destination in (("/game_map_identifier/", ""), ("/game_map_localizer/", "game_map_localizer/")):
                    if marker in normal:
                        return destination + normal.split(marker, 1)[1]
                if normal.endswith("/maps"):
                    return "data/maps"
                if normal.endswith("/地图合集/一楼"):
                    return "data/templates/first_floor"
                raise ValueError(f"未处理的旧绝对路径：{value}")
        return value
    (package / "config").mkdir(exist_ok=True)
    for path in (ROOT / "config").glob("*.json"):
        # Import/validation provenance is developer-only, never read at runtime.
        if path.name == "nightmare_staged_layouts.json":
            continue
        if any(word in path.name.lower() for word in ("sample", "candidate", "before", "backup", "review", "debug")):
            continue
        raw_data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(raw_data, dict):
            raw_data.pop("semantic_cv_python", None)
        data = portable(raw_data)
        if path.name == "config.json":
            data.pop("semantic_cv_python", None)
            data["semantic_cv_project_dir"] = "game_map_localizer"
            data.update(USER_PACKAGE_DEFAULTS)
            data.pop("difficulty_zhanshi_fast_routes_dir", None)
            data["game_window_title"] = ""
        write(package / "config" / path.name, data)
    # Route metadata may refer to old clean template locations. Runtime
    # transforms use matrices; all actual referenced image paths are packaged.
    config = json.loads((package / "config/config.json").read_text(encoding="utf-8"))
    config["nightmare_clean_template_dir"] = "game_map_localizer/templates_nightmare_clean"
    write(package / "config/config.json", config)
    shutil.copy2(LOCAL / "config.yaml", package / "game_map_localizer/config.yaml")
    yaml_path = package / "game_map_localizer/config.yaml"
    content = yaml_path.read_text(encoding="utf-8-sig")
    content = re.sub(r"(?m)^template_dir:.*$", "template_dir: ../data/templates/second_floor", content)
    content = re.sub(r"(?m)^per_layout_scale_path:.*$", "per_layout_scale_path: ../config/per_layout_semantic_cv_scales.json", content)
    yaml_path.write_text(content, encoding="utf-8")
    print('Preparing portable phosphorosis template caches', flush=True)
    from src.phosphorosis_shared_cv import SharedCVMatcher
    from src.phosphorosis_template_cache import bundled_template_cache_key, load_or_prepare
    engine = SharedCVMatcher(package, config)
    for difficulty in ('difficulty', 'nightmare'):
        for floor in load_catalog(package, difficulty).floors:
            cfg = engine.config_for_template(floor)
            key = bundled_template_cache_key(floor, cfg, engine.template_implementation)
            _, status = load_or_prepare(floor, cfg, engine.templates,
                package/'assets/modes/phosphorosis/bundled_cv_cache', key)
            if status == 'built_uncached':
                raise RuntimeError('Failed to build bundled template cache')
    if not private_path.exists():
        private_path.parent.mkdir(parents=True, exist_ok=True)
        private_path.write_bytes(Ed25519PrivateKey.generate().private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    key = serialization.load_pem_private_key(private_path.read_bytes(), password=None)
    public_key = base64.b64encode(key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode("ascii")
    write(package / "update_config.json", {"feed_url": args.feed_url, "allowed_hosts": allowed_hosts, "public_key": public_key, "allow_local_test": False})
    write(package / "release.json", {"product_id": PRODUCT_ID, "name": APP_NAME, "publisher": PUBLISHER, "version": args.version})
    notices = ROOT / "packaging/third_party_notices"
    if notices.exists():
        shutil.copytree(notices, package / "third_party_notices", dirs_exist_ok=True)
    if (ROOT / "packaging/使用说明.md").exists():
        guide = (ROOT / "packaging/使用说明.md").read_text(encoding="utf-8-sig")
        guide = guide.replace("第五人格摸金助手 1.0.0", f"第五人格摸金助手 {args.version}")
        guide = guide.replace("IdentityVTreasureAssistant-1.0.0-Setup.exe", f"IdentityVTreasureAssistant-{args.version}-Setup.exe")
        if args.feed_url:
            guide = guide.replace("配置正式更新服务后，", "本安装包已配置正式更新服务，")
            guide = guide.replace("目前交付包尚未配置公网下载/更新地址，因此点击更新会提示“正式更新服务尚未配置”。离线识别与定位可以正常使用。更新功能已用本机签名公告和专用测试安装包完成升级验收。",
                                  f"更新公告地址：{args.feed_url}\n\n公告与安装包通过 GitHub 发布。更新时无需登录 GitHub，也无需打开浏览器；需要当前网络能连接发布站点。下载支持断点续传，网络中断时会自动重试。离线时识别与定位仍可正常使用。")
        (package / "使用说明.md").write_text(guide, encoding="utf-8")
    # PyInstaller's Qt hooks collect optional plugins. This Widgets app does
    # not use PDF rendering or a virtual keyboard; omit these GPL-only extras.
    qt_root = package / "_internal/PySide6"
    for relative in ("Qt6Pdf.dll", "Qt6VirtualKeyboard.dll", "plugins/imageformats/qpdf.dll", "plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll"):
        (qt_root / relative).unlink(missing_ok=True)
    update_status = f"联网更新公告地址：{args.feed_url}" if args.feed_url else "正式更新公告地址尚未配置。"
    (package / "关于软件.txt").write_text(f"{APP_NAME}\n发布者：{PUBLISHER}\n版本：{args.version}\n\n本构建尚未进行 Windows Authenticode 签名。\n{update_status}\n程序资源位于安装目录；用户设置、标定、缓存和日志位于 LocalAppData/FeixiaLedi/IdentityVTreasureAssistant。\n更新采用 Ed25519 签名公告和安装包 SHA256 校验，发布私钥不包含在安装包中。\n", encoding="utf-8-sig")
    script = out / "installer.iss"
    file_entries, deduplication = installer_file_entries(package)
    write(out / "installer_deduplication.json", deduplication)
    reviewed_route_pngs = set()
    for name in ("nightmare_lianghapi_route_map_affines.json", "nightmare_zhanshi_route_map_affines.json", "nightmare_zhanshi_full_coffin_route_map_affines.json"):
        records = json.loads((package / "config" / name).read_text(encoding="utf-8"))["maps"]
        for record in records.values():
            if record.get("visual_review_approved") and str(record.get("route_image", "")).endswith(".png"):
                relative = record["route_image"]
                if not (package / relative).is_file():
                    raise FileNotFoundError(relative)
                reviewed_route_pngs.add(relative)
    write(out / "reviewed_route_upgrade_cleanup.json", sorted(reviewed_route_pngs))
    script.write_text(f'''[Setup]
AppId={{{{93BD9E30-4563-4A3E-A3CD-40C763698F51}}
AppName={APP_NAME}
AppVersion={args.version}
AppPublisher={PUBLISHER}
DefaultDirName={{localappdata}}\\Programs\\IdentityVTreasureAssistant
DefaultGroupName={APP_NAME}
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputDir={out}
OutputBaseFilename=IdentityVTreasureAssistant-{args.version}-Setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={{app}}\\GameMapIdentifier.exe
SetupIconFile={ROOT / 'assets/ui/app_icon.ico'}
CloseApplications=yes
RestartApplications=no
SetupLogging=yes
[Languages]
Name: "chinesesimp"; MessagesFile: "compiler:Languages\\ChineseSimplified.isl"
[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; Flags: unchecked
[InstallDelete]
{obsolete_resource_deletions((field['map_id'] for field in distance_fields), reviewed_route_pngs)}
[Files]
{file_entries}
[Icons]
Name: "{{group}}\\{APP_NAME}"; Filename: "{{app}}\\GameMapIdentifier.exe"; IconFilename: "{{app}}\\assets\\ui\\app_icon.ico"
Name: "{{autodesktop}}\\{APP_NAME}"; Filename: "{{app}}\\GameMapIdentifier.exe"; IconFilename: "{{app}}\\assets\\ui\\app_icon.ico"; Tasks: desktopicon
[Run]
Filename: "{{app}}\\GameMapIdentifier.exe"; Description: "启动{APP_NAME}"; Flags: nowait postinstall skipifsilent
''', encoding="utf-8-sig")
    print("Compiling installer", flush=True)
    with (out / "installer.log").open("w", encoding="utf-8") as log:
        subprocess.run([str(args.iscc), str(script)], stdout=log, stderr=subprocess.STDOUT, check=True)
    print("DONE " + str(out), flush=True)


if __name__ == "__main__":
    main()
