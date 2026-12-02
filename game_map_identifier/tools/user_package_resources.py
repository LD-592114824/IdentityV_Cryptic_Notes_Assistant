"""Copy runtime resources only; compress distance fields without changing values."""
from pathlib import Path
import shutil
import re
import hashlib
import json
import numpy as np

PROCESSED_FILES = {
    "image.png", "corridor_mask.png", "room_mask.png", "map_mask.png",
    "edge_mask.png", "stair_mask.png", "meta.json",
}


def obsolete_resource_deletions(map_ids, route_pngs=()):
    # Only release-owned resources below {app}; user settings, calibration
    # and user-created samples live elsewhere and are never removed here.
    lines = ['Type: filesandordirs; Name: "{app}\\assets\\difficulty_zhanshi_fast_routes_numbered"']
    for map_id in sorted(map_ids):
        if not re.fullmatch(r"(?:map|nightmare)_\d{2}_(?:1st|2nd|b1)", map_id):
            raise ValueError(f"Unsafe template identifier: {map_id}")
        for filename in ("distance_transform.npy", "yellow_door_mask.png", "historical_v2_formula_probe.png"):
            lines.append(f'Type: files; Name: "{{app}}\\game_map_localizer\\templates_processed\\{map_id}\\{filename}"')
    # The GUI prefers JPEG over PNG. Remove only exact release-owned old
    # versions of reviewed sheets, so an upgrade cannot shadow the new PNG.
    for relative in sorted(set(route_pngs)):
        normalized = str(relative).replace("\\", "/")
        if not re.fullmatch(r"assets/nightmare_route_maps_(?:lianghapi|zhanshi|zhanshi_full_coffin)_rebuilt(?:_20261108)?/[1-9]\d?\.png", normalized):
            raise ValueError(f"Unsafe reviewed route image: {relative}")
        stem = normalized[:-4].replace("/", "\\")
        for extension in (".jpg", ".jpeg"):
            lines.append(f'Type: files; Name: "{{app}}\\{stem}{extension}"')
    return "\n".join(lines)


def installer_file_entries(package):
    """Reuse the same Inno source for identical bytes at different destinations."""
    sources, lines, duplicates = {}, [], []
    for file in sorted((p for p in package.rglob("*") if p.is_file() and '__pycache__' not in p.parts), key=lambda p: str(p.relative_to(package)).casefold()):
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        key = (file.stat().st_size, digest)
        source = sources.setdefault(key, file)
        relative = file.relative_to(package)
        destination = "{app}" if relative.parent == Path(".") else "{app}\\" + str(relative.parent).replace("/", "\\")
        lines.append(f'Source: "{source}"; DestDir: "{destination}"; DestName: "{file.name}"; Flags: ignoreversion')
        if source != file:
            duplicates.append({"destination": str(relative), "source": str(source.relative_to(package)), "bytes": key[0]})
    return "\n".join(lines), {"file_count": len(lines), "unique_source_count": len(sources),
                               "duplicate_bytes": sum(item["bytes"] for item in duplicates), "duplicates": duplicates}


def route_directories(config):
    # These are the directories actually used by the GUI's version selectors.
    keys = (
        "zhanshi_route_maps_dir", "difficulty_zhanshi_fast_route_maps_dir",
        "difficulty_zhanshi_full_coffin_route_maps_dir",
        "nightmare_zhanshi_route_maps_dir", "nightmare_zhanshi_fast_route_maps_dir",
        "nightmare_zhanshi_full_coffin_route_maps_dir", "nightmare_lianghapi_route_maps_dir",
    )
    return sorted({config[key] for key in keys if config.get(key, "").startswith("assets/")})


def copy_processed_template(source, target):
    target.mkdir(parents=True, exist_ok=True)
    for name in sorted(PROCESSED_FILES):
        shutil.copy2(source / name, target / name)
    raw = source / "distance_transform.npy"
    if raw.is_file():
        original = np.load(raw, allow_pickle=False)
    else:
        with np.load(source / "distance_transform.npz", allow_pickle=False) as archive:
            original = archive["distance_transform"]
    compressed = target / "distance_transform.npz"
    np.savez_compressed(compressed, distance_transform=original)
    with np.load(compressed, allow_pickle=False) as archive:
        restored = archive["distance_transform"]
        if original.dtype != restored.dtype or not np.array_equal(original, restored):
            raise ValueError(f"Distance field changed: {source}")
    return {"map_id": source.name, "original_bytes": original.nbytes,
            "compressed_bytes": compressed.stat().st_size, "values_identical": True}


def copy_phosphorosis_routes(root, package):
    """Ship registered display images only; omit reconstruction diagnostics."""
    from src.phosphorosis_templates import load_catalog, GAME_FLOORS
    from src.phosphorosis_routes import _floor_assets
    records=[]
    for difficulty in ('difficulty','nightmare'):
        relative=Path('assets/modes/phosphorosis')/difficulty
        source=Path(root)/relative;target=Path(package)/relative
        packs=json.loads((source/'routes.json').read_text(encoding='utf-8-sig'))
        catalog=load_catalog(Path(root),difficulty,verify_hashes=True)
        public={}
        for author,maps in packs.items():
            public[author]={}
            for number,floors in maps.items():
                public[author][number]={}
                for floor_id,entry in floors.items():
                    floor=catalog.floor(number,int(floor_id));pair=_floor_assets(source,packs,author,floor)
                    if pair is None:raise ValueError(f'Invalid route geometry: {difficulty}/{author}/{number}/{floor_id}')
                    record={k:v for k,v in entry.items() if k!='annotations'}
                    for kind in ('sheet','overlay'):
                        path=pair[kind];digest=hashlib.sha256(path.read_bytes()).hexdigest()
                        if digest!=record[kind+'_sha256']:raise ValueError(f'Route hash mismatch: {path}')
                        dest=target/record[kind];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
                    public[author][number][floor_id]=record
                    records.append(dict(difficulty=difficulty,source=author,map_id=number,floor=floor_id,verified=True))
        target.mkdir(parents=True,exist_ok=True)
        (target/'routes.json').write_text(json.dumps(public,ensure_ascii=False,indent=2),encoding='utf-8')
    return records
