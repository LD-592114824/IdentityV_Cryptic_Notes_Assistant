"""Publish only the approved website, a signed feed and installer to GitHub.

Requires an authenticated GitHub CLI. The signing key stays on this machine.
The installer is made public before the site advertises its version.
"""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.software_updates import hash_file, verify_release, check_url, version_tuple


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gh", type=Path, required=True)
    parser.add_argument("--git", type=Path, required=True)
    parser.add_argument("--installer", type=Path, required=True)
    parser.add_argument("--patch", type=Path, help="Upgrade installer described by the signed feed")
    parser.add_argument("--feed", type=Path, required=True)
    parser.add_argument("--update-config", type=Path, required=True)
    parser.add_argument("--site-dir", type=Path, required=True)
    parser.add_argument("--repository", default="LD-592114824/identityv-map-assistant")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare public files without contacting GitHub")
    parser.add_argument("--custom-domain", help="Canonical GitHub Pages domain, e.g. feixialedi.com")
    args = parser.parse_args()
    gh, git = str(args.gh.resolve()), str(args.git.resolve())
    site = args.site_dir.resolve()
    config = json.loads(args.update_config.read_text(encoding="utf-8-sig"))
    envelope = json.loads(args.feed.read_text(encoding="utf-8-sig"))
    release = verify_release(envelope, config["public_key"])
    check_url(release["url"], config)
    owner, repository = args.repository.split("/")
    domain = args.custom_domain
    if domain and not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,63}", domain):
        raise ValueError("Custom domain must be a plain lowercase hostname")
    site_url = f"https://{domain}/" if domain else f"https://{owner.lower()}.github.io/{repository}/"
    expected_url = f"https://github.com/{args.repository}/releases/download/v{release['version']}/{args.installer.name}"
    if release["url"] != expected_url:
        raise ValueError("Signed installer URL does not match the selected repository")
    if args.installer.stat().st_size != release["size"] or hash_file(args.installer) != release["sha256"]:
        raise ValueError("Local installer does not match the signed release")
    if release["size"] >= 2 * 1024**3:
        raise ValueError("Installer exceeds GitHub's release asset limit")
    artifacts = {args.installer: release["sha256"]}
    patch = release.get("patch")
    if bool(args.patch) != bool(patch):
        raise ValueError("Patch must match the signed announcement")
    if patch:
        if (patch["to_version"] != release["version"] or
                patch["url"] != expected_url.rsplit("/", 1)[0] + "/" + args.patch.name or
                args.patch.stat().st_size != patch["size"] or hash_file(args.patch) != patch["sha256"]):
            raise ValueError("Patch does not match the signed announcement")
        artifacts[args.patch] = patch["sha256"]
    site.mkdir(parents=True, exist_ok=True)
    previous_feed = site / "updates/stable.json"
    committed_feed = subprocess.run([git, "show", "HEAD:updates/stable.json"], cwd=site,
                                    text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if committed_feed.returncode == 0:
        previous_envelope = json.loads(committed_feed.stdout)
        previous_release = verify_release(previous_envelope, config["public_key"])
        if version_tuple(release["version"]) < version_tuple(previous_release["version"]):
            raise ValueError("Refusing to publish an older update")
        if release["version"] == previous_release["version"] and envelope != previous_envelope:
            raise ValueError("A published version must not be replaced with different content")
    def run(*command, capture=False, check=True):
        result = subprocess.run(command, cwd=site, check=check, text=True, encoding="utf-8",
                                stdout=subprocess.PIPE if capture else None)
        return result.stdout.strip() if capture else result
    # The public repository deliberately contains no development tree or keys.
    source = (ROOT / "website/index.html").read_text(encoding="utf-8")
    # Resolve the website's feed on its own origin (including a custom domain).
    source = re.sub(r"const RELEASE_FEED_URL = '[^']*';", "const RELEASE_FEED_URL = './updates/stable.json';", source, count=1)
    source = source.replace('<meta name="theme-color"', f'<link rel="canonical" href="{site_url}">\n<meta name="theme-color"', 1)
    source = source.replace("正式更新渠道开放后，可从本页下载，也可使用程序中的“更新”入口。程序会核验更新公告签名及安装包完整性，然后退出并安装新版。",
                            "从本页安装最新版本后，软件启动时会后台检查更新，也可点击程序中的“更新”入口。公告、下载和安装都在软件内完成，无需登录 GitHub 或打开浏览器；安装前会核验公告签名和安装包完整性。")
    script_end = source.rfind("</script>")
    if script_end < 0:
        raise ValueError("Website script is missing")
    fallback = "\n// Last published release remains available when the feed is temporarily offline.\napplyRelease(" + json.dumps(envelope, ensure_ascii=False) + ");\n"
    source = source[:script_end] + fallback + source[script_end:]
    (site / "index.html").write_text(source, encoding="utf-8")
    (site / ".nojekyll").write_text("", encoding="utf-8")
    if domain:
        (site / "CNAME").write_text(domain + "\n", encoding="ascii")
    (site / "updates").mkdir(exist_ok=True)
    shutil.copyfile(args.feed, site / "updates/stable.json")
    (site / "README.md").write_text(f"# 第五人格摸金助手\n\n发布者：飞侠乐迪。\n\n[访问官网]({site_url}) · [下载与更新记录](https://github.com/{args.repository}/releases) · [反馈问题](https://github.com/{args.repository}/issues)\n\nWindows 10 1809 及以上 / Windows 11，x64。安装包包含运行环境。首次安装此联网版本后，软件会自动检查公告，可在软件内完成后续更新，无需登录第三方平台。\n\n本仓库存放发布网站与公告，安装包位于 Releases。软件现有版权与开放声明仍适用；组件许可证随安装包提供。\n", encoding="utf-8")
    tag = "v" + release["version"]
    checksum = args.installer.parent / "SHA256SUMS.txt"
    checksum.write_text("".join(f"{digest}  {file.name}\n" for file, digest in artifacts.items()), encoding="ascii")
    artifacts[checksum] = hash_file(checksum)
    notes = args.installer.parent / "release-notes.md"
    notes.write_text(release.get("announcement", ""), encoding="utf-8")
    if args.prepare_only:
        print(f"Prepared public files: {site}", flush=True)
        return
    login = run(gh, "api", "user", "--jq", ".login", capture=True)
    if login.lower() != owner.lower():
        raise ValueError(f"GitHub account {login} does not match publisher {owner}")
    exists = subprocess.run([gh, "repo", "view", args.repository], cwd=site, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL).returncode == 0
    if not exists:
        run(gh, "repo", "create", args.repository, "--public", "--description", "第五人格摸金助手：官网下载、签名更新公告与 Windows 安装包")
    else:
        if run(gh, "repo", "view", args.repository, "--json", "isPrivate", "--jq", ".isPrivate", capture=True) != "false":
            raise ValueError("The release repository must already be public")
    if not (site / ".git").exists():
        run(git, "init", "--initial-branch=main")
        run(git, "remote", "add", "origin", f"https://github.com/{args.repository}.git")
    run(git, "config", "user.name", owner)
    run(git, "config", "user.email", f"{owner}@users.noreply.github.com")
    run(gh, "auth", "setup-git")
    # Initialize an empty repository before creating the first release tag.
    if subprocess.run([git, "rev-parse", "--verify", "HEAD"], cwd=site, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode != 0:
        run(git, "add", "--", "README.md", ".nojekyll")
        run(git, "commit", "-m", "Initialize public release channel")
        run(git, "push", "-u", "origin", "main")
    release_exists = subprocess.run([gh, "release", "view", tag, "--repo", args.repository], cwd=site,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not release_exists:
        run(gh, "release", "create", tag, "--repo", args.repository, "--draft", "--target", "main",
            "--title", f"第五人格摸金助手 {release['version']}", "--notes-file", str(notes))
    existing = json.loads(run(gh, "release", "view", tag, "--repo", args.repository,
                             "--json", "isDraft,assets", capture=True))
    for file, digest in artifacts.items():
        asset = next((a for a in existing["assets"] if a["name"] == file.name), None)
        if asset is None:
            run(gh, "release", "upload", tag, str(file.resolve()), "--repo", args.repository)
            assets = json.loads(run(gh, "release", "view", tag, "--repo", args.repository, "--json", "assets", capture=True))["assets"]
            asset = next(a for a in assets if a["name"] == file.name)
        api_asset = json.loads(run(gh, "api", asset["apiUrl"], capture=True))
        if (api_asset["size"] != file.stat().st_size or api_asset["state"] != "uploaded"
                or api_asset.get("digest") != "sha256:" + digest):
            raise ValueError(f"Published asset does not match local file: {file.name}")
    if existing["isDraft"]:
        run(gh, "release", "edit", tag, "--repo", args.repository, "--draft=false", "--latest")
    public_files = ["index.html", ".nojekyll", "README.md", "updates/stable.json"]
    if domain:
        public_files.append("CNAME")
    run(git, "add", "--", *public_files)
    if subprocess.run([git, "diff", "--cached", "--quiet"], cwd=site).returncode != 0:
        run(git, "commit", "-m", f"Publish website and signed update {release['version']}")
    # Also resume a previously committed publication whose push was interrupted.
    run(git, "push", "origin", "main")
    pages = subprocess.run([gh, "api", f"repos/{args.repository}/pages"], cwd=site,
                           text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    pages_info = json.loads(pages.stdout) if pages.returncode == 0 else {}
    if pages.returncode:
        request = args.installer.parent / "pages-request.json"
        payload = {"build_type": "legacy", "source": {"branch": "main", "path": "/"}}
        request.write_text(json.dumps(payload), encoding="utf-8")
        run(gh, "api", f"repos/{args.repository}/pages", "--method", "POST", "--input", str(request))
    # Preserve an existing binding and its HTTPS certificate on later releases.
    if domain and pages_info.get("cname") != domain:
        request = args.installer.parent / "pages-domain-request.json"
        request.write_text(json.dumps({"cname": domain}), encoding="utf-8")
        run(gh, "api", f"repos/{args.repository}/pages", "--method", "PUT", "--input", str(request))
    print(f"Website: {site_url}", flush=True)
    print(f"Update feed: {config['feed_url']}", flush=True)
    print(f"Installer: {release['url']}", flush=True)


if __name__ == "__main__":
    main()
