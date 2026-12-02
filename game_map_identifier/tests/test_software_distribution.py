import base64
import copy
import json
from pathlib import Path
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature
from src import distribution as dist
from src.software_updates import canonical_bytes, verify_release, check_url, version_tuple


def signed():
    key = Ed25519PrivateKey.generate()
    release = {"product_id": dist.PRODUCT_ID, "version": "1.0.1", "size": 42, "sha256": "a"*64, "url": "https://updates.example/Setup.exe", "announcement": "更新公告"}
    envelope = {"release": release, "signature": base64.b64encode(key.sign(canonical_bytes(release))).decode()}
    public = base64.b64encode(key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()
    return envelope, public


def test_signed_announcement_rejects_changes():
    envelope, public = signed()
    assert verify_release(envelope, public)["version"] == "1.0.1"
    changed = copy.deepcopy(envelope)
    changed["release"]["url"] = "https://attacker.example/Setup.exe"
    with pytest.raises(InvalidSignature):
        verify_release(changed, public)


def test_wrong_publisher_key_is_rejected():
    envelope, _ = signed()
    _, public = signed()
    with pytest.raises(InvalidSignature):
        verify_release(envelope, public)


def test_versions_compare_numerically():
    assert version_tuple("1.10.0") > version_tuple("1.9.0")
    with pytest.raises(ValueError):
        version_tuple("1.0.0;anything")


def test_urls_require_https_and_trusted_host():
    config = {"allowed_hosts": ["updates.example"]}
    check_url("https://updates.example/Setup.exe", config)
    for url in ("http://updates.example/a", "https://attacker.example/a", "file:///C:/a", "https://name:password@updates.example/a", "http://127.0.0.1/a"):
        with pytest.raises(ValueError):
            check_url(url, config)
    check_url("http://127.0.0.1:8888/feed.json", {"allow_local_test": True})


def test_workspace_preserves_preferences_and_calibration_on_upgrade(tmp_path, monkeypatch):
    resource, data = tmp_path / "app", tmp_path / "user"
    (resource / "config").mkdir(parents=True)
    (resource / "assets/ui").mkdir(parents=True)
    (resource / "data").mkdir()
    dist.atomic_json(resource / "config/config.json", {"hotkey": "G", "new_feature": 1, "route_dir": "assets/ui"})
    dist.atomic_json(resource / "config/maps.json", {"version": 1})
    dist.atomic_json(resource / "config/confirmed_semantic_cv_scales.json", {"scale": 1})
    monkeypatch.setattr(dist, "installed", lambda: True)
    monkeypatch.setattr(dist, "install_root", lambda: resource)
    monkeypatch.setattr(dist, "user_root", lambda: data)
    dist.prepare_user_workspace()
    path = data / "workspace/config/config.json"
    dist.save_preferences(path, {"hotkey": "H", "new_feature": 1, "route_dir": "assets/ui"})
    dist.atomic_json(data / "workspace/config/confirmed_semantic_cv_scales.json", {"scale": 1.2})
    dist.atomic_json(resource / "config/config.json", {"hotkey": "Z", "new_feature": 2, "route_dir": "assets/ui"})
    dist.atomic_json(resource / "config/maps.json", {"version": 2})
    dist.prepare_user_workspace()
    assert json.loads(path.read_text())["hotkey"] == "H"
    assert json.loads(path.read_text())["new_feature"] == 2
    assert json.loads((data / "workspace/config/confirmed_semantic_cv_scales.json").read_text())["scale"] == 1.2
    assert json.loads((data / "workspace/config/maps.json").read_text())["version"] == 2


def test_existing_real_directory_is_never_removed(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "user.txt").write_text("data")
    with pytest.raises(RuntimeError):
        dist._junction(tmp_path / "resource", existing)
    assert (existing / "user.txt").read_text() == "data"


@pytest.mark.parametrize("filename", ["confirmed_semantic_cv_scales.json", "nightmare_confirmed_semantic_cv_scales.json"])
def test_upgrade_adds_missing_scale_defaults_without_replacing_user_calibration(tmp_path, monkeypatch, filename):
    resource, user = tmp_path / "app", tmp_path / "user"
    (resource / "assets/ui").mkdir(parents=True)
    dist.atomic_json(resource / "config/config.json", {"hotkey": "G"})
    new = {"layouts": {"nightmare_21_1st": {"1474x1332": {"scale": 0.98}},
                       "nightmare_21_2nd": {"1474x1332": {"scale": 1.06}},
                       "nightmare_24_b1": {"1474x1332": {"scale": 2.38}}}}
    old = {"user_marker": "keep", "layouts": {
        "nightmare_21_1st": {"1474x1332": {"scale": 0.975, "confirmed_at": "user"}, "1106x999": {"scale": 1.3}},
        "nightmare_24_b1": {"1106x999": {"scale": 3.18}},
    }}
    dist.atomic_json(resource / "config" / filename, new)
    path = user / "workspace/config" / filename
    dist.atomic_json(path, old)
    monkeypatch.setattr(dist, "installed", lambda: True)
    monkeypatch.setattr(dist, "install_root", lambda: resource)
    monkeypatch.setattr(dist, "user_root", lambda: user)
    dist.prepare_user_workspace()
    merged = json.loads(path.read_text(encoding="utf-8"))
    assert merged["user_marker"] == "keep"
    assert merged["layouts"]["nightmare_21_1st"] == old["layouts"]["nightmare_21_1st"]
    assert merged["layouts"]["nightmare_21_2nd"] == new["layouts"]["nightmare_21_2nd"]
    assert merged["layouts"]["nightmare_24_b1"] == dict(old["layouts"]["nightmare_24_b1"], **new["layouts"]["nightmare_24_b1"])
    dist.prepare_user_workspace()
    assert json.loads(path.read_text(encoding="utf-8")) == merged


def test_corrupted_download_is_never_promoted(tmp_path, monkeypatch):
    import io
    from src import software_updates as updates
    envelope, public = signed()
    class Response(io.BytesIO):
        def geturl(self): return envelope["release"]["url"]
        def getcode(self): return 200
    class Opener:
        def open(self, url, timeout): return Response(b"x" * envelope["release"]["size"])
    monkeypatch.setattr(updates, "trusted_opener", lambda config: Opener())
    monkeypatch.setattr(updates, "user_root", lambda: tmp_path)
    with pytest.raises(ValueError, match="完整性"):
        updates.download_installer(envelope, {"public_key": public, "allowed_hosts": ["updates.example"]})
    assert not list(tmp_path.rglob("*.exe"))
    assert not list(tmp_path.rglob("*.part"))


def test_redirect_is_checked_before_network_request():
    from src.software_updates import trusted_opener
    import urllib.request
    opener = trusted_opener({"allowed_hosts": ["updates.example"]})
    redirect = next(h for h in opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
    request = urllib.request.Request("https://updates.example/feed.json")
    with pytest.raises(ValueError):
        redirect.redirect_request(request, None, 302, "redirect", {}, "http://untrusted.example/file")


def test_failed_installer_restores_previous_files(tmp_path, monkeypatch):
    import os
    from tools import update_helper as helper
    from src.software_updates import hash_file
    root = tmp_path / "app"
    root.mkdir()
    dist.atomic_json(root / "release.json", {"product_id": dist.PRODUCT_ID, "version": "1.0.0"})
    (root / "GameMapIdentifier.exe").write_bytes(b"old exe")
    installer = tmp_path / "Setup.exe"
    installer.write_bytes(b"signed installer bytes")
    key = Ed25519PrivateKey.generate()
    release = {"product_id": dist.PRODUCT_ID, "version": "1.0.1", "size": installer.stat().st_size, "sha256": hash_file(installer)}
    envelope = {"release": release, "signature": base64.b64encode(key.sign(canonical_bytes(release))).decode()}
    public = base64.b64encode(key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()
    job = tmp_path / "job.json"
    dist.atomic_json(job, {"envelope": envelope, "config": {"public_key": public}, "installer": str(installer), "install_root": str(root), "pids": []})
    def failed_install(*args, **kwargs):
        (root / "GameMapIdentifier.exe").write_bytes(b"partially overwritten exe")
        return type("Completed", (), {"returncode": 1})()
    monkeypatch.setattr(helper.subprocess, "run", failed_install)
    monkeypatch.setattr(helper.subprocess, "Popen", lambda *a, **k: None)
    assert helper.apply(job) == 1
    assert (root / "GameMapIdentifier.exe").read_bytes() == b"old exe"
    result = json.loads((tmp_path / "update_result.json").read_text(encoding="utf-8"))
    assert result["rollback_restored"] and not result["success"]


def test_display_conversion_matches_bgr_and_preserves_alpha():
    import numpy as np
    from src.presentation.qt.image_arrays import display_rgb
    bgr = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    assert display_rgb(bgr).tolist() == [[[30, 20, 10], [60, 50, 40]]]
    bgra = np.array([[[10, 20, 30, 99]]], dtype=np.uint8)
    assert display_rgb(bgra).tolist() == [[[30, 20, 10, 99]]]
    assert display_rgb(np.array([[7]], dtype=np.uint8)).tolist() == [[[7, 7, 7]]]


def test_reinstall_retargets_dangling_resource_junction(tmp_path):
    old = tmp_path / "old_install"
    new = tmp_path / "new_install"
    link = tmp_path / "user/resources"
    old.mkdir()
    new.mkdir()
    dist._junction(old, link)
    old.rmdir()
    assert link.is_junction() and not link.exists()
    dist._junction(new, link)
    assert link.resolve() == new.resolve()


def test_upgrade_cannot_restore_old_debug_preferences(tmp_path, monkeypatch):
    from src.user_package_policy import USER_PACKAGE_DEFAULTS
    resource, data = tmp_path / "app", tmp_path / "user"
    (resource / "assets/ui").mkdir(parents=True)
    dist.atomic_json(resource / "config/config.json", {"debug_save": True, "hotkey": "G"})
    dist.atomic_json(data / "settings.json", {
        **{key: True for key in USER_PACKAGE_DEFAULTS if key not in {
            "semantic_cv_persistent_worker_enabled", "semantic_cv_require_alignment_visible_before_player_detection"}},
        "semantic_cv_debug_candidate_count": 1000, "hotkey": "H"})
    monkeypatch.setattr(dist, "installed", lambda: True)
    monkeypatch.setattr(dist, "install_root", lambda: resource)
    monkeypatch.setattr(dist, "user_root", lambda: data)
    dist.prepare_user_workspace()
    path = data / "workspace/config/config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    assert config["hotkey"] == "H"
    assert all(config[key] == value for key, value in USER_PACKAGE_DEFAULTS.items())
    config["debug_save"] = True
    dist.save_preferences(path, config)
    assert not json.loads(path.read_text(encoding="utf-8"))["debug_save"]
    assert "debug_save" not in json.loads((data / "settings.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("existing", [False, True])
def test_replaced_27_migration_preserves_other_maps_and_later_user_scales(tmp_path, monkeypatch, existing):
    resource, user = tmp_path / "app", tmp_path / "user"
    (resource / "assets/ui").mkdir(parents=True)
    dist.atomic_json(resource / "config/config.json", {})
    filename = "nightmare_confirmed_semantic_cv_scales.json"
    defaults = {"layouts": {f"nightmare_27_{floor}": {"1474x1332": {
        "scale": 1.49, "template_sha256": floor, "source": "dimension_library_user_reviewed"
    }} for floor in ("b1", "1st", "2nd")}}
    dist.atomic_json(resource / "config" / filename, defaults)
    target = user / "workspace/config" / filename
    if existing:
        old = {"layouts": {
            "nightmare_26_b1": {"1474x1332": {"scale": 7.0}},
            "nightmare_27_b1": {"1474x1332": {"scale": 9}, "800x600": {"scale": 10}},
            "nightmare_27_1st": {"1474x1332": {"scale": 1.52, "template_sha256": "1st"}},
        }}
        dist.atomic_json(target, old)
        original = target.read_bytes()
    monkeypatch.setattr(dist, "installed", lambda: True)
    monkeypatch.setattr(dist, "install_root", lambda: resource)
    monkeypatch.setattr(dist, "user_root", lambda: user)
    dist.prepare_user_workspace()
    merged = json.loads(target.read_text(encoding="utf-8"))
    assert merged["layouts"]["nightmare_27_b1"] == defaults["layouts"]["nightmare_27_b1"]
    if existing:
        assert target.with_name(target.stem + ".pre_nightmare27_20261029.json").read_bytes() == original
        assert merged["layouts"]["nightmare_26_b1"] == old["layouts"]["nightmare_26_b1"]
        assert merged["layouts"]["nightmare_27_1st"] == old["layouts"]["nightmare_27_1st"]
    merged["layouts"]["nightmare_27_b1"]["1474x1332"] = {"scale": 1.51}
    dist.atomic_json(target, merged)
    dist.prepare_user_workspace()
    assert json.loads(target.read_text(encoding="utf-8")) == merged


def test_user_debug_actions_do_not_write_images_or_particle_files(tmp_path):
    from types import SimpleNamespace
    from src.gui import GameMapIdentifierGUI
    harness = SimpleNamespace(project_config=SimpleNamespace(app={"debug_artifacts_enabled": False}))
    GameMapIdentifierGUI.save_debug_images(harness)
    GameMapIdentifierGUI._save_semantic_cv_particle_debug(
        harness, call_dir=tmp_path, map_id="nightmare_22", floor_suffix="2nd",
        processed_dir=tmp_path, result_data={}, estimate_point=None,
    )
    assert not list(tmp_path.iterdir())


def test_installer_cleanup_is_scoped_to_obsolete_release_resources():
    from tools.user_package_resources import obsolete_resource_deletions
    directives = obsolete_resource_deletions(["nightmare_22_1st"])
    assert "{app}\\game_map_localizer\\templates_processed\\nightmare_22_1st\\distance_transform.npy" in directives
    assert "{localappdata}" not in directives and "workspace" not in directives
    assert "settings.json" not in directives and "samples" not in directives
    with pytest.raises(ValueError):
        obsolete_resource_deletions(["..\\..\\user-data"])


def test_identical_installer_sources_retain_both_runtime_destinations(tmp_path):
    from tools.user_package_resources import installer_file_entries
    first, second = tmp_path / "_internal/runtime.dll", tmp_path / "game_map_localizer/_internal/runtime.dll"
    for path in (first, second):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"identical runtime bytes")
    entries, report = installer_file_entries(tmp_path)
    assert entries.count(f'Source: "{first}"') == 2
    assert '{app}\\_internal' in entries and '{app}\\game_map_localizer\\_internal' in entries
    assert report["unique_source_count"] == 1
    assert report["duplicate_bytes"] == first.stat().st_size


def test_reviewed_png_upgrade_removes_exact_old_jpeg_sheets_only():
    from tools.user_package_resources import obsolete_resource_deletions
    directives = obsolete_resource_deletions([], ["assets/nightmare_route_maps_lianghapi_rebuilt/14.png"])
    assert 'Name: "{app}\\assets\\nightmare_route_maps_lianghapi_rebuilt\\14.jpg"' in directives
    assert 'Name: "{app}\\assets\\nightmare_route_maps_lianghapi_rebuilt\\14.jpeg"' in directives
    assert "*.jpg" not in directives and "14.png" not in directives
    for unsafe in ("../user.png", "assets/nightmare_route_maps_lianghapi_rebuilt/../14.png", "assets/samples/14.png"):
        with pytest.raises(ValueError):
            obsolete_resource_deletions([], [unsafe])


def test_reviewed_route_release_cannot_restore_old_clean_only_restriction(tmp_path, monkeypatch):
    resource, user = tmp_path / "app", tmp_path / "user"
    (resource / "assets/ui").mkdir(parents=True)
    dist.atomic_json(resource / "config/config.json", {"nightmare_clean_template_only_layouts": [], "hotkey": "G"})
    dist.atomic_json(user / "settings.json", {"nightmare_clean_template_only_layouts": ["nightmare_22"], "hotkey": "H"})
    monkeypatch.setattr(dist, "installed", lambda: True)
    monkeypatch.setattr(dist, "install_root", lambda: resource)
    monkeypatch.setattr(dist, "user_root", lambda: user)
    dist.prepare_user_workspace()
    config = json.loads((user / "workspace/config/config.json").read_text(encoding="utf-8"))
    assert config["nightmare_clean_template_only_layouts"] == [] and config["hotkey"] == "H"
