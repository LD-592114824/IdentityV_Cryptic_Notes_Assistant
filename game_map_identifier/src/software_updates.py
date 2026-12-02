"""Signed release announcements and bounded, verified installer downloads."""
from pathlib import Path
import base64
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from .distribution import PRODUCT_ID, install_root, user_root


def version_tuple(value):
    parts = str(value).split(".")
    if len(parts) != 3 or any(not p.isdigit() for p in parts):
        raise ValueError("版本号必须为三个非负整数")
    return tuple(int(p) for p in parts)


def canonical_bytes(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def verify_release(envelope, public_key):
    payload = envelope["release"]
    Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key, validate=True)).verify(
        base64.b64decode(envelope["signature"], validate=True), canonical_bytes(payload))
    if payload["product_id"] != PRODUCT_ID:
        raise ValueError("更新包的软件标识不匹配")
    version_tuple(payload["version"])
    digest = payload["sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("无效的安装包摘要")
    if not isinstance(payload["size"], int) or not 0 < payload["size"] <= 4 * 1024 ** 3:
        raise ValueError("无效的安装包大小")
    return payload


def check_url(url, config):
    parsed = urllib.parse.urlsplit(url)
    local = parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"} and config.get("allow_local_test", False)
    if not local and (parsed.scheme != "https" or parsed.hostname not in config.get("allowed_hosts", [])):
        raise ValueError("更新地址不在允许的 HTTPS 发布站点中")
    if parsed.username or parsed.password:
        raise ValueError("更新地址不允许包含凭据")


def fetch_envelope(config):
    url = config.get("feed_url", "")
    if not url:
        return None
    check_url(url, config)
    with trusted_opener(config).open(url, timeout=10) as response:
        check_url(response.geturl(), config)
        data = response.read(256 * 1024 + 1)
    if len(data) > 256 * 1024:
        raise ValueError("更新公告过大")
    envelope = json.loads(data)
    verify_release(envelope, config["public_key"])
    return envelope


def trusted_opener(config):
    class TrustedRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            check_url(newurl, config)
            return super().redirect_request(req, fp, code, msg, headers, newurl)
    return urllib.request.build_opener(TrustedRedirect())


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def download_installer(envelope, config, progress=lambda value: None):
    release = verify_release(envelope, config["public_key"])
    check_url(release["url"], config)
    directory = user_root() / "updates" / release["version"]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "Setup.exe"
    if target.exists() and target.stat().st_size == release["size"] and hash_file(target) == release["sha256"]:
        return target
    partial = directory / "Setup.exe.part"
    # Retain an interrupted download across attempts and application restarts.
    # Every resumed byte is included in the signed release's final SHA256.
    metadata = directory / "download.json"
    identity = {name: release[name] for name in ("url", "size", "sha256")}
    try:
        previous = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = None
    if previous != identity:
        partial.unlink(missing_ok=True)
    from .distribution import atomic_json
    atomic_json(metadata, identity)
    if partial.exists() and partial.stat().st_size >= release["size"]:
        if partial.stat().st_size == release["size"] and hash_file(partial) == release["sha256"]:
            os.replace(partial, target)
            metadata.unlink(missing_ok=True)
            return target
        partial.unlink(missing_ok=True)
    for attempt in range(3):
        digest = hashlib.sha256()
        size = partial.stat().st_size if partial.exists() else 0
        if size:
            with partial.open("rb") as saved:
                for data in iter(lambda: saved.read(1024 * 1024), b""):
                    digest.update(data)
        request = urllib.request.Request(release["url"], headers={
            "User-Agent": "IdentityVTreasureAssistant-Updater",
            "Accept-Encoding": "identity",
        })
        if size:
            request.add_header("Range", f"bytes={size}-")
        try:
            with trusted_opener(config).open(request, timeout=30) as response:
                check_url(response.geturl(), config)
                status = response.getcode()
                if status == 206:
                    import re
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if (not match or int(match[1]) != size or int(match[2]) != release["size"] - 1
                            or int(match[3]) != release["size"]):
                        raise ValueError("续传响应与已签名安装包不匹配")
                elif status == 200:
                    # A server may ignore Range; replace the partial file.
                    size = 0
                    digest = hashlib.sha256()
                else:
                    raise ValueError("安装包下载响应无效")
                progress(int(size * 100 / release["size"]))
                with partial.open("ab" if size else "wb") as stream:
                    while data := response.read(1024 * 1024):
                        size += len(data)
                        if size > release["size"]:
                            raise ValueError("安装包大小超过公告声明")
                        digest.update(data)
                        stream.write(data)
                        progress(int(size * 100 / release["size"]))
            if size < release["size"]:
                raise ConnectionError("下载连接提前结束")
            if digest.hexdigest() != release["sha256"]:
                raise ValueError("安装包完整性验证失败")
            os.replace(partial, target)
            metadata.unlink(missing_ok=True)
            return target
        except ValueError:
            partial.unlink(missing_ok=True)
            metadata.unlink(missing_ok=True)
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                partial.unlink(missing_ok=True)
            elif exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.IncompleteRead):
            if attempt == 2:
                raise
        time.sleep(attempt + 1)


def launch_update(envelope, installer, config, pids):
    import sys
    from .distribution import atomic_json
    release = verify_release(envelope, config["public_key"])
    helper_root = user_root() / "updates" / release["version"] / "helper"
    shutil.copytree(install_root() / "update_helper", helper_root, dirs_exist_ok=True)
    job = helper_root.parent / "job.json"
    atomic_json(job, {"envelope": envelope, "config": config, "installer": str(installer),
                     "install_root": str(install_root()), "pids": pids})
    environment = os.environ.copy()
    environment["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    try:
        subprocess.Popen([str(helper_root / "UpdateHelper.exe"), str(job)], env=environment,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    finally:
        if sys.platform == "win32" and getattr(sys, "frozen", False):
            ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS)
