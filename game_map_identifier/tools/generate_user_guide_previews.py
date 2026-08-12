from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_project_config
from src.gui import CheatSheetWindow, GameMapIdentifierGUI
from src.utils import imread_unicode


OUTPUT_DIR = ROOT / "assets" / "user_guide_previews"


class AmbiguousPreviewRenderer:
    _ambiguous_entry_dir = GameMapIdentifierGUI._ambiguous_entry_dir
    _ambiguous_entry_image_path = GameMapIdentifierGUI._ambiguous_entry_image_path
    _make_ambiguous_entry_contact_sheet = GameMapIdentifierGUI._make_ambiguous_entry_contact_sheet

    def __init__(self, project_config, map_ids: tuple[str, ...]) -> None:
        self.project_config = project_config
        self._active_ambiguous_map_ids = map_ids


def entry_image(renderer: AmbiguousPreviewRenderer, map_id: str):
    path = renderer._ambiguous_entry_image_path(map_id)
    image = imread_unicode(path) if path is not None else None
    if image is None:
        raise RuntimeError(f"missing entry image: {map_id}")
    return image


def capture(sheet: CheatSheetWindow, output_name: str) -> Path:
    sheet.window.update_idletasks()
    sheet.window.update()
    time.sleep(0.15)
    output = OUTPUT_DIR / output_name
    if sheet.photo is None:
        raise RuntimeError("cheatsheet has no rendered image")
    sheet.photo._PhotoImage__photo.write(str(output), format="png")
    return output


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    project = load_project_config(app_config_path=ROOT / "config" / "config.json")
    project.app["cheatsheet_x"] = 80
    project.app["cheatsheet_y"] = 80
    project.app["cheatsheet_alpha"] = 1.0

    root = tk.Tk()
    root.withdraw()
    sheet = CheatSheetWindow(root, project)
    sheet.set_alpha(1.0)
    renderer = AmbiguousPreviewRenderer(project, ("map_04", "map_16", "map_20", "map_21"))

    normal = entry_image(renderer, "map_11")
    sheet.clear_temporary_size()
    sheet.show_image_confirmation(
        normal,
        "识别置信度 0.953\n当前侧门结构是否正确？",
        title="确认当前侧门结构：map_11_1st",
        yes_text="是，结构正确",
        no_text="否，重新识别",
        on_yes=lambda: None,
        on_no=lambda: None,
    )
    capture(sheet, "01_structure_confirmation.png")

    choices, regions = renderer._make_ambiguous_entry_contact_sheet()
    detected = entry_image(renderer, "map_04")
    if choices is None:
        raise RuntimeError("failed to build ambiguous choice contact sheet")
    sheet.show_image_confirmation_with_choices(
        detected,
        "识别置信度 0.886\n当前侧门结构是否正确？",
        choices,
        regions,
        title="确认易混淆侧门结构：04 / 16 / 20 / 21",
        yes_text="是，结构正确",
        no_text="否，重新识别",
        on_yes=lambda: None,
        on_no=lambda: None,
        on_choice=lambda _map_id: None,
    )
    capture(sheet, "02_ambiguous_manual_choice.png")

    sheet.clear_temporary_size()
    route = imread_unicode(Path(str(project.app["route_template_maps_dir"])) / "map_04_1st.jpg")
    if route is None:
        raise RuntimeError("missing route map: map_04_1st")
    sheet.show_image(
        route,
        title="路线图：map_04_1st",
        footer="当前侧门结构对应多种布局：按F1切换，按Enter确认并锁定",
        compact_footer=True,
    )
    capture(sheet, "03_variant_before_enter.png")

    sheet.show_action_button(
        "当前侧门结构对应多种布局。\n请先按F1选择布局，再按Enter确认锁定。\n锁定前F2不可用。",
        title="请先锁定布局",
        button_text="返回变体布局（F3）",
        on_click=lambda: None,
    )
    capture(sheet, "04_location_disabled_return.png")

    sheet.show_confirmation(
        "请观察游戏内地图上方的路线图虚像。\n当前虚像是否准确对齐？\n\n选择“是”后，该布局和当前分辨率以后将直接复用此 scale。",
        title="确认虚像对齐 · map_04_1st · scale=0.6662",
        yes_text="是，固定此 SCALE",
        no_text="否，探索后再按 F2",
        on_yes=lambda: None,
        on_no=lambda: None,
    )
    capture(sheet, "05_scale_reuse_confirmation.png")

    sheet.window.destroy()
    sheet.anchor.destroy()
    root.destroy()
    for path in sorted(OUTPUT_DIR.glob("*.png")):
        image = cv2.imread(str(path))
        print(f"{path.name}: {image.shape[1]}x{image.shape[0]}")


if __name__ == "__main__":
    main()
