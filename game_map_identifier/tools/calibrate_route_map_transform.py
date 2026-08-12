from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_project_config, resolve_project_path
from src.gui import floor_template_dir, resolve_floor_template_path
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


def route_template_dir(app: dict) -> Path:
    configured = app.get("route_template_maps_dir")
    if configured:
        return resolve_project_path(ROOT, str(configured))
    return floor_template_dir(app, "1st").parent.parent / "maps"


def resolve_route_template_path(app: dict, map_id: str) -> Path:
    directory = route_template_dir(app)
    for ext in (".jpg", ".png", ".jpeg"):
        path = directory / f"{map_id}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(f"找不到路线图模板：{directory / (map_id + '.*')}")


def load_existing(path: Path, map_id: str) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return None
    transforms = data.get("transforms")
    if isinstance(transforms, dict) and isinstance(transforms.get(map_id), dict):
        return transforms[map_id]
    if isinstance(data.get(map_id), dict):
        return data[map_id]
    return None


def save_transform(path: Path, map_id: str, payload: dict) -> None:
    data: dict = {}
    if path.exists():
        with path.open("r", encoding="utf-8-sig") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            data = loaded
    transforms = data.setdefault("transforms", {})
    transforms[map_id] = payload
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def available_map_ids(app: dict) -> list[str]:
    ids: set[str] = set()
    route_dir = route_template_dir(app)
    for path in route_dir.iterdir():
        if path.suffix.lower() in {".jpg", ".png", ".jpeg"}:
            ids.add(path.stem)
    valid: list[str] = []
    for map_id in sorted(ids):
        floor = "2nd" if map_id.endswith("_2nd") else "1st"
        if resolve_floor_template_path(app, map_id, floor) is not None:
            valid.append(map_id)
    return valid


def compose_matrix(scale_x: float, scale_y: float, angle_deg: float, tx: float, ty: float, center: tuple[float, float]) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    cos_a = float(np.cos(angle))
    sin_a = float(np.sin(angle))
    cx, cy = center
    a = scale_x * cos_a
    b = -scale_y * sin_a
    c = scale_x * sin_a
    d = scale_y * cos_a
    return np.array(
        [
            [a, b, tx + cx - a * cx - b * cy],
            [c, d, ty + cy - c * cx - d * cy],
        ],
        dtype=np.float32,
    )


def warp_template(template: np.ndarray, route_shape: tuple[int, int], matrix: np.ndarray) -> np.ndarray:
    h, w = route_shape
    return cv2.warpAffine(template, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def blend(route: np.ndarray, warped: np.ndarray, alpha: float) -> np.ndarray:
    mask = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 4
    out = route.copy()
    mixed = cv2.addWeighted(route, 1.0 - alpha, warped, alpha, 0.0)
    out[mask] = mixed[mask]
    return out


def draw_help(image: np.ndarray, state: dict) -> np.ndarray:
    out = image.copy()
    lines = [
        f"{state['map_id']}    {state['index'] + 1}/{state['total']}    {'saved' if not state.get('dirty') else 'modified'}",
        "WASD/Arrow: move    +/-: scale    Shift +/-: scale Y    Z/X: rotate",
        "N/P: next/prev map    1/2: switch floor    E/C: alpha    R: reset",
        "Enter: save current    Esc/Q: quit",
        f"scale=({state['scale_x']:.5f},{state['scale_y']:.5f})  angle={state['angle']:.3f}  offset=({state['tx']:.1f},{state['ty']:.1f})  alpha={state['alpha']:.2f}",
    ]
    y = 24
    for line in lines:
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return out


def load_context(app: dict, out_path: Path, map_ids: list[str], index: int) -> dict:
    map_id = map_ids[index]
    floor = "2nd" if map_id.endswith("_2nd") else "1st"
    locate_path = resolve_floor_template_path(app, map_id, floor)
    if locate_path is None:
        raise FileNotFoundError(f"找不到定位模板：{map_id}")
    route_path = resolve_route_template_path(app, map_id)
    locate = imread_unicode(locate_path)
    route = imread_unicode(route_path)
    if locate is None or route is None:
        raise RuntimeError(f"模板读取失败：{map_id}")

    existing = load_existing(out_path, map_id)
    route_h, route_w = route.shape[:2]
    locate_h, locate_w = locate.shape[:2]
    state = {
        "map_id": map_id,
        "index": index,
        "total": len(map_ids),
        "scale_x": route_w / max(1, locate_w),
        "scale_y": route_h / max(1, locate_h),
        "angle": 0.0,
        "tx": 0.0,
        "ty": 0.0,
        "alpha": 0.48,
        "dirty": False,
    }
    if existing and isinstance(existing.get("params"), dict):
        for key in ("scale_x", "scale_y", "angle", "tx", "ty", "alpha"):
            if key in existing["params"]:
                state[key] = float(existing["params"][key])
    return {
        "map_id": map_id,
        "floor": floor,
        "locate_path": locate_path,
        "route_path": route_path,
        "locate": locate,
        "route": route,
        "state": state,
        "center": (locate_w / 2.0, locate_h / 2.0),
    }


def save_context(out_path: Path, context: dict, matrix: np.ndarray, preview: np.ndarray) -> None:
    map_id = context["map_id"]
    locate = context["locate"]
    route = context["route"]
    state = context["state"]
    locate_h, locate_w = locate.shape[:2]
    route_h, route_w = route.shape[:2]
    payload = {
        "map_id": map_id,
        "matrix": matrix.tolist(),
        "params": {k: float(state[k]) for k in ("scale_x", "scale_y", "angle", "tx", "ty", "alpha")},
        "locate_template_path": str(context["locate_path"]),
        "route_template_path": str(context["route_path"]),
        "locate_shape": [int(locate_h), int(locate_w)],
        "route_shape": [int(route_h), int(route_w)],
    }
    save_transform(out_path, map_id, payload)
    saved_preview = ROOT / "assets" / "debug" / "route_transform_calibration" / f"{map_id}_preview.png"
    imwrite_unicode(saved_preview, preview)
    state["dirty"] = False
    print(f"saved transform: {out_path} [{map_id}]")
    print(f"saved preview: {saved_preview}")


def main() -> int:
    parser = argparse.ArgumentParser(description="手动标定定位模板到路线图小抄模板的仿射变换。")
    parser.add_argument("--map-id", default="", help="例如 map_05_1st 或 map_16_2nd；不填则从第一张开始")
    parser.add_argument("--output", default="config/route_map_transforms.json")
    args = parser.parse_args()

    cfg = load_project_config(ROOT)
    out_path = resolve_project_path(ROOT, args.output)
    map_ids = available_map_ids(cfg.app)
    if not map_ids:
        raise RuntimeError("没有找到可标定的地图")
    if args.map_id:
        if args.map_id not in map_ids:
            raise RuntimeError(f"map-id 不在可标定列表中：{args.map_id}")
        index = map_ids.index(args.map_id)
    else:
        index = 0
    context = load_context(cfg.app, out_path, map_ids, index)
    state = context["state"]

    window = "route transform calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    route_h, route_w = context["route"].shape[:2]
    cv2.resizeWindow(window, min(route_w, 1280), min(route_h, 900))
    step_move = 1.0
    step_scale = 0.001
    step_angle = 0.05

    while True:
        route = context["route"]
        locate = context["locate"]
        matrix = compose_matrix(state["scale_x"], state["scale_y"], state["angle"], state["tx"], state["ty"], context["center"])
        warped = warp_template(locate, route.shape[:2], matrix)
        preview = draw_help(blend(route, warped, state["alpha"]), state)
        try:
            cv2.setWindowTitle(window, f"route transform - {state['map_id']}")
        except Exception:
            pass
        cv2.imshow(window, preview)
        key = cv2.waitKeyEx(30)
        if key < 0:
            continue
        if key in (27, ord("q")):
            break
        if key in (13, 10):
            save_context(out_path, context, matrix, preview)
            continue
        if key in (ord("n"), ord("N")):
            if state.get("dirty"):
                print(f"unsaved changes: {state['map_id']}，按 Enter 保存后再切换可避免丢失")
            index = (int(state["index"]) + 1) % len(map_ids)
            context = load_context(cfg.app, out_path, map_ids, index)
            state = context["state"]
            route_h, route_w = context["route"].shape[:2]
            cv2.resizeWindow(window, min(route_w, 1280), min(route_h, 900))
            continue
        if key in (ord("p"), ord("P")):
            if state.get("dirty"):
                print(f"unsaved changes: {state['map_id']}，按 Enter 保存后再切换可避免丢失")
            index = (int(state["index"]) - 1) % len(map_ids)
            context = load_context(cfg.app, out_path, map_ids, index)
            state = context["state"]
            route_h, route_w = context["route"].shape[:2]
            cv2.resizeWindow(window, min(route_w, 1280), min(route_h, 900))
            continue
        if key in (ord("1"), ord("2")):
            suffix = "1st" if key == ord("1") else "2nd"
            base = str(state["map_id"]).rsplit("_", 1)[0]
            target = f"{base}_{suffix}"
            if target in map_ids:
                if state.get("dirty"):
                    print(f"unsaved changes: {state['map_id']}，按 Enter 保存后再切换可避免丢失")
                context = load_context(cfg.app, out_path, map_ids, map_ids.index(target))
                state = context["state"]
                route_h, route_w = context["route"].shape[:2]
                cv2.resizeWindow(window, min(route_w, 1280), min(route_h, 900))
            else:
                print(f"missing target map: {target}")
            continue
        if key in (ord("r"), ord("R")):
            locate_h, locate_w = locate.shape[:2]
            route_h, route_w = route.shape[:2]
            state.update({"scale_x": route_w / max(1, locate_w), "scale_y": route_h / max(1, locate_h), "angle": 0.0, "tx": 0.0, "ty": 0.0, "dirty": True})
            continue
        if key in (ord("a"), 2424832):
            state["tx"] -= step_move
            state["dirty"] = True
        elif key in (ord("d"), 2555904):
            state["tx"] += step_move
            state["dirty"] = True
        elif key in (ord("w"), 2490368):
            state["ty"] -= step_move
            state["dirty"] = True
        elif key in (ord("s"), 2621440):
            state["ty"] += step_move
            state["dirty"] = True
        elif key in (ord("+"), ord("=")):
            state["scale_x"] += step_scale
            state["scale_y"] += step_scale
            state["dirty"] = True
        elif key in (ord("_"), ord("-")):
            state["scale_x"] = max(0.05, state["scale_x"] - step_scale)
            state["scale_y"] = max(0.05, state["scale_y"] - step_scale)
            state["dirty"] = True
        elif key == ord("]"):
            state["scale_y"] += step_scale
            state["dirty"] = True
        elif key == ord("["):
            state["scale_y"] = max(0.05, state["scale_y"] - step_scale)
            state["dirty"] = True
        elif key in (ord("z"), ord("Z")):
            state["angle"] -= step_angle
            state["dirty"] = True
        elif key in (ord("x"), ord("X")):
            state["angle"] += step_angle
            state["dirty"] = True
        elif key in (ord("e"), ord("E")):
            state["alpha"] = min(0.95, state["alpha"] + 0.03)
            state["dirty"] = True
        elif key in (ord("c"), ord("C")):
            state["alpha"] = max(0.05, state["alpha"] - 0.03)
            state["dirty"] = True
    cv2.destroyWindow(window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
