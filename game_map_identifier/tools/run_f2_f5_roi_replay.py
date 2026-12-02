from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_project_config
from src.gui import GameMapIdentifierGUI
from src.map_database import MapDatabase, create_orb_from_config
from src.preprocess import preprocess_config_from_dict
from src.recognition_profiles import get_recognition_profile
from src.sample_database import ScreenshotSampleDatabase
from src.utils import setup_logging
from src.windows import enable_physical_pixel_coordinates


MAP_ID = "map_02"
VARIANT_MAP_IDS = ("map_02", "map_27")
GAME_CLIENT_SIZE = (2560, 1440)
ALIGNMENT_ROI = (830, 41, 1474, 1332)
SAMPLE_PATTERN = re.compile(r"^.*_((?:map|nightmare)_\d{1,2})_(b1|1st|2nd)$", re.IGNORECASE)


class ReplaySample(NamedTuple):
    name: str
    map_id: str
    floor: str
    image_path: Path


def discover_samples() -> list[ReplaySample]:
    debug_root = PROJECT_ROOT / "assets" / "debug" / "semantic_cv_location"
    samples: list[ReplaySample] = []
    for directory in sorted(debug_root.iterdir()):
        if not directory.is_dir():
            continue
        match = SAMPLE_PATTERN.match(directory.name)
        image_path = directory / "input_roi.png"
        if match and image_path.is_file():
            raw_map_id = match.group(1).lower()
            prefix, number = raw_map_id.rsplit("_", 1)
            samples.append(ReplaySample(directory.name, f"{prefix}_{int(number):02d}", match.group(2).lower(), image_path))
    if not samples:
        raise RuntimeError(f"No assigned ROI replay samples found in {debug_root}")
    return samples


def group_samples(samples: list[ReplaySample]) -> dict[str, list[ReplaySample]]:
    groups: dict[str, list[ReplaySample]] = {}
    for sample in samples:
        groups.setdefault(sample.map_id, []).append(sample)
    for group in groups.values():
        group.sort(key=lambda item: item.name)
    return dict(sorted(groups.items()))


def create_app() -> GameMapIdentifierGUI:
    setup_logging()
    project_config = load_project_config()
    preprocess_config = preprocess_config_from_dict(project_config.app.get("preprocess"))
    orb = create_orb_from_config(project_config.app)
    map_db = MapDatabase(project_config.maps, preprocess_config, orb).load(strict=False)
    sample_db = ScreenshotSampleDatabase(project_config.root_dir, project_config.maps, preprocess_config)
    app = GameMapIdentifierGUI(project_config, preprocess_config, map_db, sample_db)

    # This replay corpus only contains Difficulty-mode map_02 samples. The
    # main development config can currently be set to Nightmare, whose scale
    # store deliberately rejects map_02 ranges.
    app.project_config.app["recognition_profile"] = "difficulty"
    app.recognition_profile = get_recognition_profile("difficulty")

    # Reproduce the state after F8 recognition and side-door confirmation.
    # The current cheatsheet layout remains directly selectable with F1.
    app._side_door_structure_confirmed = True
    app._active_route_layouts = VARIANT_MAP_IDS
    app._active_route_layout_index = 0
    app._active_floor_suffix = "1st"
    app._pending_alignment_map_id = f"{MAP_ID}_1st"
    app._confirmed_alignment_map_id = f"{MAP_ID}_1st"
    app._hotkeys["switch_layout"] = "F1"
    app._hotkeys["locate_current_floor"] = "key:71:G"
    app.result_var.set("ROI replay: side-door variant group map_02 / map_27 is confirmed")
    app.status_var.set("Press F1 to switch the visible variant; G locates the variant shown in the cheatsheet.")
    app.withdraw()
    app._show_active_route_layout()
    return app


class RoiReplayWindow:
    def __init__(self, app: GameMapIdentifierGUI, samples: list[ReplaySample]) -> None:
        import tkinter as tk

        self.app = app
        self.samples = samples
        self.index = 0
        self.photo: ImageTk.PhotoImage | None = None
        self.window = tk.Toplevel(app)
        self.window.title("Identity V ROI Replay")
        self.window.configure(bg="black")
        self.window.geometry(f"{GAME_CLIENT_SIZE[0]}x{GAME_CLIENT_SIZE[1]}+0+0")
        self.window.resizable(False, False)
        self.window.overrideredirect(True)
        self.canvas = tk.Canvas(
            self.window,
            width=GAME_CLIENT_SIZE[0],
            height=GAME_CLIENT_SIZE[1],
            bg="black",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(
            ALIGNMENT_ROI[0], ALIGNMENT_ROI[1], anchor="nw"
        )
        self.heading_item = self.canvas.create_text(
            30,
            42,
            anchor="nw",
            fill="#ffffff",
            font=("Microsoft YaHei UI", 24, "bold"),
            width=740,
        )
        self.detail_item = self.canvas.create_text(
            30,
            105,
            anchor="nw",
            fill="#b8c4cc",
            font=("Microsoft YaHei UI", 15),
            width=740,
        )
        self.window.bind("<Left>", lambda _event: self.show_relative(-1))
        self.window.bind("<Right>", lambda _event: self.show_relative(1))
        self.window.bind("<Home>", lambda _event: self.show(0))
        self.window.bind("<End>", lambda _event: self.show(len(self.samples) - 1))
        self.window.bind("<Escape>", lambda _event: self.close())
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.show(0)
        self.window.after(150, self._focus)

    def _focus(self) -> None:
        self.window.lift()
        self.window.focus_force()

    def show(self, index: int) -> None:
        # A new saved ROI represents a different game-map view. Remove the
        # preceding result before changing pixels so the next hotkey can never
        # expose the previous transform, even during global-hotkey polling.
        cancel_overlay = getattr(self.app, "_cancel_route_overlay_generation", None)
        if callable(cancel_overlay):
            cancel_overlay()
        self.index = index % len(self.samples)
        sample = self.samples[self.index]
        with Image.open(sample.image_path) as source:
            image = source.convert("RGB")
        expected_size = ALIGNMENT_ROI[2:]
        if image.size != expected_size:
            raise RuntimeError(
                f"Unexpected ROI size for {sample.image_path}: {image.size}, expected {expected_size}"
            )
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.itemconfigure(self.image_item, image=self.photo)
        floor_name = "一楼" if sample.floor == "1st" else "二楼"
        self.canvas.itemconfigure(
            self.heading_item,
            text=f"{self.index + 1:02d}/{len(self.samples):02d}  {floor_name}样本  请按 G 自动识别楼层并定位",
        )
        self.canvas.itemconfigure(
            self.detail_item,
            text=(
                f"{sample.name}\n\n"
                "← / →：切换 ROI\n"
                "F1：在 map_02 / map_27 之间切换当前小抄布局\n"
                "G：按当前小抄布局执行自动楼层 CV 定位\n"
                "F3：收起上一张路线图虚像后继续\n"
                "Esc：结束回放测试\n\n"
                "F8 状态：已确认 map_02 / map_27 真实变体组，无需 Enter 锁定"
            ),
        )
        self.window.lift()
        self.window.focus_force()

    def show_relative(self, offset: int) -> None:
        self.show(self.index + offset)

    def close(self) -> None:
        try:
            self.window.destroy()
        finally:
            self.app.destroy()


def main() -> int:
    enable_physical_pixel_coordinates()
    samples = discover_samples()
    app = create_app()
    RoiReplayWindow(app, samples)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
