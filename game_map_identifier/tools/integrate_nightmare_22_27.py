"""Install only the approved ResNet, clean templates and structure mappings."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import imread_unicode, imwrite_unicode
from src.entry_example_selection import EntryExampleSelectionStore
from src.nightmare_layout_catalog import NIGHTMARE_STRUCTURE_LABELS, nightmare_structure_label
from src.distribution import atomic_json
SOURCE = Path(r"C:\Users\LD\Desktop\9.30噩梦更新")
LOCALIZER = ROOT.parent / "game_map_localizer"
STAGE = ROOT / "assets/debug/nightmare_22_27_integration_20261001"
FLOORS = {"b1": "-1楼.jpeg", "1st": "1楼.jpeg", "2nd": "2楼.jpeg"}

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write(path, data):
    atomic_json(Path(path), data)

def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def prepare():
    clean = STAGE / "clean"
    clean.mkdir(parents=True, exist_ok=True)
    inventory = []
    for number in range(22, 28):
        directory = next(p for p in (SOURCE / "干净模板底图").iterdir() if p.name == f"nightmare_{number}" or p.name.startswith(f"nightmare_{number}(") or p.name.startswith(f"nightmare_{number}（"))
        for floor, filename in FLOORS.items():
            source = directory / filename
            image = imread_unicode(source)
            if image is None:
                raise RuntimeError(f"Cannot read {source}")
            output = clean / f"nightmare_{number}_{floor}.png"
            imwrite_unicode(output, image)
            inventory.append({"source": str(source), "source_sha256": digest(source), "stage": str(output), "sha256": digest(output), "size": [image.shape[1], image.shape[0]]})
    write(STAGE / "source_inventory.json", inventory)
    print("CLEAN TEMPLATE STAGE READY; no route resources prepared", flush=True)

def install():
    cfg = read(ROOT / "config/config.json")
    backup = Path((ROOT / "backups/latest_nightmare22_27_backup.txt").read_text(encoding="utf-8-sig").strip())
    copied = []

    def copy(source, target):
        source, target = Path(source), Path(target)
        if target.exists():
            archive = backup / "resources" / target.relative_to(ROOT if target.is_relative_to(ROOT) else LOCALIZER)
            if not archive.exists():
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, archive)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        assert digest(source) == digest(target)
        copied.append({"source": str(source), "target": str(target), "sha256": digest(target)})

    clean_root = Path(cfg["nightmare_clean_template_dir"])
    for file in (STAGE / "clean").glob("*.png"):
        copy(file, clean_root / file.name)
    # User deferred route integration; install no combined or split routes.
    cfg["nightmare_clean_template_only_layouts"] = [f"nightmare_{number}" for number in range(22, 28)]
    app_path = ROOT / "config/config.json"
    if not (backup / "config/config.json").exists():
        shutil.copy2(app_path, backup / "config/config.json")
    write(app_path, cfg)
    variants = read(ROOT / "config/side_door_layout_variants.json")
    variants["groups"] = [item for item in variants["groups"] if str(item.get("structure_map_id", "")) not in {"nightmare_21", "nightmare_23"}]
    variants["groups"] += [{"structure_map_id": "nightmare_23", "layouts": ["nightmare_23", "nightmare_25"]}, {"structure_map_id": "nightmare_21", "layouts": ["nightmare_21", "nightmare_26"]}]
    write(ROOT / "config/side_door_layout_variants.json", variants)
    store = EntryExampleSelectionStore(root=ROOT, labels=NIGHTMARE_STRUCTURE_LABELS, sample_manifest_path=ROOT / "config/nightmare_screenshot_samples.json", output_dir=ROOT / "assets/entry_templates/nightmare", selection_lock_path=ROOT / "config/nightmare_entry_examples.lock.json", label_normalizer=nightmare_structure_label)
    # Seed a real captured example for the new classes; these three stay
    # editable in the selection tool and are not added to the locked baseline.
    selected = {label: store.samples_by_label[label][len(store.samples_by_label[label]) // 2] for label in NIGHTMARE_STRUCTURE_LABELS[-3:] if store.selected_candidate(label) is None}
    store.save(selected)
    training = Path(r"D:\IVH\training_runs\nightmare_resnet18_24groups_20261001_153924")
    acceptance = read(training / "acceptance.json")
    assert acceptance["technical_acceptance_passed"]
    for name in ("nightmare_map_cnn.pt", "nightmare_map_cnn.onnx", "nightmare_map_cnn_info.json"):
        assert digest(training / name) == acceptance["files"][name]["sha256"]
        copy(training / name, ROOT / "models" / name)
    write(STAGE / "installation_report.json", {"installed_at": datetime.now().isoformat(timespec="seconds"), "backup": str(backup), "resources": copied, "active_structures": list(NIGHTMARE_STRUCTURE_LABELS), "variant_groups": variants["groups"][-2:], "layout_27": "clean templates imported; source routes archived; no active recognition or variant mapping"})
    print("INSTALLED; preprocess clean templates with localizer next", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    install() if args.install else prepare()
