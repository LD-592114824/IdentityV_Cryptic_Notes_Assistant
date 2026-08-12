import cv2
import json
import numpy as np
from pathlib import Path
from types import SimpleNamespace

from src.gui import (
    CheatSheetWindow,
    enforce_semantic_cv_geometric_review,
    GameMapIdentifierGUI,
    HOTKEY_DEFAULTS,
    RouteMapOverlayWindow,
    game_map_toggle_display_name,
    hotkey_binding_display_name,
    hotkey_binding_identity,
    route_to_screen_roi_affine,
    route_to_screen_roi_from_calibrated_affines,
    semantic_cv_adaptive_scale_window,
    semantic_cv_confirmed_scale_for_map,
    semantic_cv_fixed_scale_for_map,
    semantic_cv_geometric_review_enabled_for_map,
    semantic_cv_resolution_scale_multiplier,
    semantic_cv_requires_initial_scale_confirmation,
    semantic_cv_scale_cache_key,
    semantic_cv_unconfigured_scale_window,
    semantic_cv_uses_reference_screen_base_scale,
    save_semantic_cv_confirmed_scale,
    semantic_cv_weight_overrides_for_map,
    template_to_screen_roi_hybrid_affine,
)


class _FakeOverlayWidget:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def configure(self, **kwargs) -> None:
        self.calls.append(("configure", kwargs))

    def geometry(self, value: str) -> None:
        self.calls.append(("geometry", value))

    def deiconify(self) -> None:
        self.calls.append("deiconify")

    def lift(self) -> None:
        self.calls.append("lift")

    def attributes(self, *args) -> None:
        self.calls.append(("attributes", args))


def test_location_hotkey_defaults() -> None:
    assert HOTKEY_DEFAULTS["locate_first_floor"] == "F2"
    assert HOTKEY_DEFAULTS["locate_second_floor"] == "F5"
    assert HOTKEY_DEFAULTS["switch_layout"] == "F1"
    assert "confirm" not in HOTKEY_DEFAULTS


def test_ambiguous_entry_images_resolve_relative_to_package_root(tmp_path: Path, monkeypatch) -> None:
    entry_dir = tmp_path / "assets" / "entry_templates"
    entry_dir.mkdir(parents=True)
    required_map_ids = ("map_01", "map_18", "map_04", "map_16", "map_20", "map_21")
    for map_id in required_map_ids:
        number = int(map_id.split("_")[-1])
        (entry_dir / f"{number} entry.png").write_bytes(b"placeholder")

    unrelated_cwd = tmp_path / "unrelated"
    unrelated_cwd.mkdir()
    monkeypatch.chdir(unrelated_cwd)
    harness = object.__new__(GameMapIdentifierGUI)
    harness.project_config = SimpleNamespace(
        root_dir=tmp_path,
        app={"ambiguous_map_entry_dir": "assets/entry_templates"},
    )

    assert harness._ambiguous_entry_dir() == entry_dir
    for map_id in required_map_ids:
        path = harness._ambiguous_entry_image_path(map_id)
        assert path is not None
        assert path.parent == entry_dir


def test_game_map_toggle_display_names_support_mouse_and_any_virtual_key() -> None:
    assert game_map_toggle_display_name("right") == "鼠标右键"
    assert game_map_toggle_display_name("x2") == "鼠标侧键2"
    assert game_map_toggle_display_name("key:77:M") == "M"
    assert game_map_toggle_display_name("key:9:Tab") == "Tab"


def test_game_map_keyboard_binding_reports_program_hotkey_conflicts() -> None:
    harness = SimpleNamespace(_hotkeys={"recognize": "F8", "locate_first_floor": "F2"})

    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "F8") is not None
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "F2") is not None
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "F3") == "返回变体布局"
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "Return") == "确认并锁定变体布局"
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "M") is None

    harness._hotkeys["recognize"] = "key:65:A"
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "a", 65) is not None


def test_hotkey_bindings_support_full_keyboard_and_standard_mouse_buttons() -> None:
    assert hotkey_binding_identity("F8") == ("key", 0x77)
    assert hotkey_binding_identity("key:65:A") == ("key", 65)
    assert hotkey_binding_identity("key:9:Tab") == ("key", 9)
    assert hotkey_binding_identity("mouse:left") == ("mouse", "left")
    assert hotkey_binding_identity("mouse:x2") == ("mouse", "x2")
    assert hotkey_binding_display_name("mouse:x1") == "鼠标侧键1"
    assert hotkey_binding_display_name("key:32:Space") == "Space"


def test_custom_keyboard_hotkey_uses_saved_virtual_key() -> None:
    checked = []
    harness = SimpleNamespace(
        _hotkeys={"recognize": "key:65:A"},
        _is_global_key_down=lambda key: checked.append(key) or key == 65,
    )

    assert GameMapIdentifierGUI._is_hotkey_action_down(harness, "recognize")
    assert checked == [65]


def test_custom_mouse_hotkey_uses_saved_mouse_button() -> None:
    checked = []
    harness = SimpleNamespace(
        _hotkeys={"locate_first_floor": "mouse:x2"},
        _is_global_key_down=lambda key: checked.append(key) or key == 0x06,
    )

    assert GameMapIdentifierGUI._is_hotkey_action_down(harness, "locate_first_floor")
    assert checked == [0x06]


def test_custom_keyboard_hotkey_triggers_first_floor_action() -> None:
    actions = []
    harness = SimpleNamespace(
        _hotkeys={"locate_first_floor": "key:65:A"},
        _player_relocate_key_down=False,
        _is_global_key_down=lambda key: key == 65,
        _trigger_hotkey_action=actions.append,
    )
    harness._is_hotkey_action_down = lambda action: GameMapIdentifierGUI._is_hotkey_action_down(
        harness, action
    )

    GameMapIdentifierGUI._poll_player_relocate_key(harness)

    assert actions == ["locate_first_floor"]
    assert harness._player_relocate_key_down


def test_custom_mouse_hotkey_triggers_layout_switch_action() -> None:
    actions = []
    harness = SimpleNamespace(
        _hotkeys={"switch_layout": "mouse:x1"},
        _layout_switch_key_down=False,
        _is_global_key_down=lambda key: key == 0x05,
        _trigger_hotkey_action=actions.append,
    )
    harness._is_hotkey_action_down = lambda action: GameMapIdentifierGUI._is_hotkey_action_down(
        harness, action
    )

    GameMapIdentifierGUI._poll_layout_switch_key(harness)

    assert actions == ["switch_layout"]
    assert harness._layout_switch_key_down


def test_focused_window_dispatches_custom_keyboard_hotkey() -> None:
    actions = []
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _hotkeys={"recognize": "key:65:A"},
        _can_return_to_variant_layout_selection=lambda: False,
        _action_for_hotkey_event=lambda keysym, keycode: GameMapIdentifierGUI._action_for_hotkey_event(
            harness, keysym, keycode
        ),
        _trigger_hotkey_action=actions.append,
    )

    result = GameMapIdentifierGUI._handle_tk_hotkey(
        harness,
        SimpleNamespace(keysym="a", keycode=65),
    )

    assert result == "break"
    assert actions == ["recognize"]


def test_loading_hotkeys_preserves_valid_keyboard_and_mouse_bindings() -> None:
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            app={
                "game_map_toggle_button": "right",
                "hotkeys": {
                    "recognize": "key:65:A",
                    "switch_layout": "mouse:x1",
                    "locate_first_floor": "key:9:Tab",
                    "locate_second_floor": "key:66:B",
                },
            }
        )
    )

    loaded = GameMapIdentifierGUI._load_hotkeys(harness)

    for action, binding in harness.project_config.app["hotkeys"].items():
        assert loaded[action] == binding
    assert loaded["confirm_structure"] == "F4"


def test_loading_hotkeys_does_not_take_f4_from_an_existing_binding() -> None:
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            app={
                "game_map_toggle_button": "right",
                "hotkeys": {
                    "recognize": "F8",
                    "switch_layout": "F1",
                    "locate_first_floor": "F2",
                    "locate_second_floor": "F4",
                },
            }
        )
    )

    loaded = GameMapIdentifierGUI._load_hotkeys(harness)

    assert loaded["locate_second_floor"] == "F4"
    assert loaded["confirm_structure"] != "F4"


def test_loading_hotkeys_allows_structure_confirmation_to_share_enter() -> None:
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            app={
                "game_map_toggle_button": "right",
                "hotkeys": {
                    "recognize": "F8",
                    "confirm_structure": "key:13:Enter",
                    "switch_layout": "F1",
                    "locate_first_floor": "F2",
                    "locate_second_floor": "F5",
                },
            }
        )
    )

    loaded = GameMapIdentifierGUI._load_hotkeys(harness)

    assert loaded["confirm_structure"] == "key:13:Enter"


def test_loading_hotkeys_replaces_conflicts_with_distinct_fallbacks() -> None:
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            app={
                "game_map_toggle_button": "key:65:A",
                "hotkeys": {
                    "recognize": "key:65:A",
                    "switch_layout": "F3",
                    "locate_first_floor": "key:13:Enter",
                    "locate_second_floor": "key:27:Escape",
                },
            }
        )
    )

    loaded = GameMapIdentifierGUI._load_hotkeys(harness)
    identities = [hotkey_binding_identity(binding) for binding in loaded.values()]

    assert len(set(identities)) == len(HOTKEY_DEFAULTS)
    assert ("key", 65) not in identities
    assert ("key", 0x72) not in identities
    assert ("key", 13) not in identities
    assert ("key", 27) not in identities


def test_route_overlay_cached_restore_reuses_last_rendered_geometry() -> None:
    overlay = RouteMapOverlayWindow.__new__(RouteMapOverlayWindow)
    overlay.photo = object()
    overlay._last_screen_roi = (100, 200, 320, 180)
    overlay.window = _FakeOverlayWidget()
    overlay.label = _FakeOverlayWidget()

    assert overlay.show_cached((120, 240, 320, 180))
    assert ("geometry", "320x180+120+240") in overlay.window.calls
    assert ("configure", {"image": overlay.photo}) in overlay.label.calls


def test_route_overlay_cached_restore_rejects_mismatched_size() -> None:
    overlay = RouteMapOverlayWindow.__new__(RouteMapOverlayWindow)
    overlay.photo = object()
    overlay._last_screen_roi = (100, 200, 320, 180)
    overlay.window = _FakeOverlayWidget()
    overlay.label = _FakeOverlayWidget()

    assert not overlay.show_cached((120, 240, 360, 180))
    assert overlay.window.calls == []
    assert overlay.label.calls == []


class _RouteSelectionHarness:
    def __init__(self, layouts: tuple[str, ...]) -> None:
        self._recognition_confirm_pending = True
        self._recognition_loop_active = False
        self._manual_map_select_active = False
        self._side_door_structure_confirmed = False
        self._layout_selection_locked = False
        self._active_route_layouts = layouts
        self._active_route_layout_index = 0
        self._active_floor_suffix = "1st"
        self._pending_alignment_map_id = None
        self._confirmed_alignment_map_id = None
        self.last_summary = SimpleNamespace(best=SimpleNamespace(map_id=layouts[0]))
        self.result_var = SimpleNamespace(set=lambda value: setattr(self, "result", value))
        self.status_var = SimpleNamespace(set=lambda value: setattr(self, "status", value))
        self.cheatsheet = SimpleNamespace(
            clear_click_handler=lambda: None,
            show_message=lambda message, title="": setattr(self, "sheet_message", (title, message)),
        )
        self.shown_layouts: list[str] = []

    def _set_ambiguous_choice_visible(self, _visible: bool) -> None:
        return None

    def _is_global_key_down(self, _key: int) -> bool:
        return False

    def _set_active_route_layouts(self, _map_id: str) -> None:
        return None

    def _active_route_layout_id(self):
        return self._active_route_layouts[self._active_route_layout_index]

    def _floor_map_id(self, map_id: str, floor: str) -> str:
        return f"{map_id}_{floor}"

    def _has_multiple_route_layouts(self) -> bool:
        return len(self._active_route_layouts) > 1

    def _show_active_route_layout(self) -> bool:
        self.shown_layouts.append(self._active_route_layout_id())
        return True


def test_accepting_single_layout_enables_location_without_running_alignment() -> None:
    harness = _RouteSelectionHarness(("map_02",))

    GameMapIdentifierGUI._accept_recognized_side_door_structure(harness)

    assert harness._side_door_structure_confirmed
    assert harness._layout_selection_locked
    assert harness._confirmed_alignment_map_id == "map_02_1st"
    assert harness.shown_layouts == ["map_02"]


def test_multiple_layouts_require_enter_lock_and_stop_f1_after_lock() -> None:
    harness = _RouteSelectionHarness(("map_01", "map_18"))

    GameMapIdentifierGUI._accept_recognized_side_door_structure(harness)
    assert not harness._layout_selection_locked
    assert harness._confirmed_alignment_map_id is None

    harness._active_route_layout_index = 1
    GameMapIdentifierGUI.confirm_active_route_layout(harness)
    assert harness._layout_selection_locked
    assert harness._confirmed_alignment_map_id == "map_18_1st"

    GameMapIdentifierGUI.cycle_side_door_layout(harness)
    assert harness._active_route_layout_index == 1


def test_rejecting_side_door_structure_disables_location_and_requests_f8() -> None:
    harness = _RouteSelectionHarness(("map_02", "map_27"))

    GameMapIdentifierGUI._reject_recognized_side_door_structure(harness)

    assert not harness._side_door_structure_confirmed
    assert not harness._layout_selection_locked
    assert harness._confirmed_alignment_map_id is None
    assert harness._active_route_layouts == ()
    assert "F8" in harness.sheet_message[1]


def test_ambiguous_confirmation_expands_temporarily_and_dispatches_clicked_map() -> None:
    selected = []

    class Master:
        def winfo_screenheight(self):
            return 1440

        def winfo_screenwidth(self):
            return 2560

        def after_idle(self, callback):
            callback()

    class Preview:
        _font = CheatSheetWindow._font
        _draw_fitted_text = CheatSheetWindow._draw_fitted_text
        _wrap_text = CheatSheetWindow._wrap_text
        _text_width = CheatSheetWindow._text_width
        _line_height = CheatSheetWindow._line_height
        master = Master()
        project_config = SimpleNamespace(
            app={
                "cheatsheet_width": 553,
                "cheatsheet_height": 349,
                "cheatsheet_ambiguous_two_choice_height": 680,
            }
        )
        _temporary_size = None

        def set_click_handler(self, handler):
            self.handler = handler

        def clear_click_handler(self):
            self.handler = None

        def _render_image(self, image, title):
            self.rendered = image
            self.title = title

        def _force_interactive_input_mode(self):
            return None

    preview = Preview()
    CheatSheetWindow.show_image_confirmation_with_choices(
        preview,
        np.zeros((100, 100, 3), dtype=np.uint8),
        "structure?",
        np.zeros((100, 100, 3), dtype=np.uint8),
        [("map_16", (0, 0, 100, 100))],
        title="confirm",
        yes_text="yes",
        no_text="no",
        on_yes=lambda: None,
        on_no=lambda: None,
        on_choice=selected.append,
    )

    assert preview._temporary_size[0] == 553
    assert preview._temporary_size[1] == 680
    assert preview.project_config.app["cheatsheet_height"] == 349

    for x1, y1, x2, y2 in ((80, 520, 420, 625), (480, 520, 820, 625)):
        interior = preview.rendered[y1 + 8 : y2 - 8, x1 + 8 : x2 - 8]
        light_pixels = np.all(interior >= 220, axis=2)
        ys, xs = np.where(light_pixels)
        assert xs.size > 0
        assert abs((float(xs.min()) + float(xs.max())) / 2 - (interior.shape[1] - 1) / 2) <= 2
        assert abs((float(ys.min()) + float(ys.max())) / 2 - (interior.shape[0] - 1) / 2) <= 2

    assert preview.handler((450, 770))
    assert selected == ["map_16"]


def test_single_action_button_dispatches_click() -> None:
    clicked = []

    class Master:
        def after_idle(self, callback):
            callback()

    class Preview:
        _font = CheatSheetWindow._font
        _draw_fitted_text = CheatSheetWindow._draw_fitted_text
        _wrap_text = CheatSheetWindow._wrap_text
        _text_width = CheatSheetWindow._text_width
        _line_height = CheatSheetWindow._line_height
        master = Master()

        def set_click_handler(self, handler):
            self.handler = handler

        def clear_click_handler(self):
            self.handler = None

        def _render_image(self, image, title):
            self.rendered = image
            self.title = title

        def _force_interactive_input_mode(self):
            return None

    preview = Preview()
    CheatSheetWindow.show_action_button(
        preview,
        "lock layout first",
        title="location disabled",
        button_text="back",
        on_click=lambda: clicked.append("back"),
    )

    assert preview.handler((450, 405))
    assert clicked == ["back"]


def test_cheatsheet_click_uses_root_coordinates_without_focusing_main_window() -> None:
    handled_points = []
    focused = []

    class Window:
        def attributes(self, *_args):
            return None

        def winfo_rootx(self):
            return 100

        def winfo_rooty(self):
            return 200

    harness = SimpleNamespace(
        window=Window(),
        anchor=SimpleNamespace(attributes=lambda *_args: None),
        master=SimpleNamespace(focus_force=lambda: focused.append(True)),
        _click_handler=lambda point: handled_points.append(point) or True,
        _display_point_to_image_point=lambda x, y: (float(x), float(y)),
    )
    event = SimpleNamespace(x=999, y=999, x_root=130, y_root=245)

    result = CheatSheetWindow._handle_body_click(harness, event)

    assert result == "break"
    assert handled_points == [(30.0, 45.0)]
    assert focused == []


def test_interactive_cheatsheet_miss_does_not_raise_main_window() -> None:
    focused = []
    harness = SimpleNamespace(
        window=SimpleNamespace(
            attributes=lambda *_args: None,
            winfo_rootx=lambda: 100,
            winfo_rooty=lambda: 200,
        ),
        anchor=SimpleNamespace(attributes=lambda *_args: None),
        master=SimpleNamespace(focus_force=lambda: focused.append(True)),
        _click_handler=lambda _point: False,
        _display_point_to_image_point=lambda _x, _y: None,
    )
    event = SimpleNamespace(x=0, y=0, x_root=90, y_root=190)

    assert CheatSheetWindow._handle_body_click(harness, event) == "break"
    assert focused == []


def test_unlocked_variant_location_prompt_has_return_action() -> None:
    shown = {}
    statuses = []
    returned = []
    harness = SimpleNamespace(
        _recognition_confirm_pending=False,
        _side_door_structure_confirmed=True,
        _has_multiple_route_layouts=lambda: True,
        status_var=SimpleNamespace(set=statuses.append),
        cheatsheet=SimpleNamespace(
            show_action_button=lambda message, **kwargs: shown.update(message=message, **kwargs),
            show_message=lambda *args, **kwargs: shown.update(fallback=True),
        ),
        _return_to_variant_layout_selection=lambda: returned.append(True),
    )

    GameMapIdentifierGUI._show_layout_lock_required(harness, "F2")

    assert shown["button_text"] == "返回变体布局（F3）"
    assert "F2" in shown["message"]
    assert "fallback" not in shown
    shown["on_click"]()
    assert returned == [True]


def test_return_action_restores_current_unlocked_variant_route() -> None:
    statuses = []
    shown = []
    harness = SimpleNamespace(
        _side_door_structure_confirmed=True,
        _layout_selection_locked=False,
        _active_floor_suffix="1st",
        _can_return_to_variant_layout_selection=lambda: True,
        _has_multiple_route_layouts=lambda: True,
        _active_route_layout_id=lambda: "map_18",
        _show_active_route_layout=lambda: shown.append("map_18") or True,
        status_var=SimpleNamespace(set=statuses.append),
    )

    GameMapIdentifierGUI._return_to_variant_layout_selection(harness)

    assert shown == ["map_18"]
    assert "F1" in statuses[-1]
    assert "Enter" in statuses[-1]


def test_f3_returns_to_variant_layout_from_focused_window() -> None:
    returned = []
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _can_return_to_variant_layout_selection=lambda: True,
        _return_to_variant_layout_selection=lambda: returned.append(True),
        _action_for_hotkey=lambda _key: None,
    )

    result = GameMapIdentifierGUI._handle_tk_hotkey(harness, SimpleNamespace(keysym="F3"))

    assert result == "break"
    assert returned == [True]


def test_f3_returns_to_scale_research_sheet_from_focused_window() -> None:
    returned = []
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _can_return_to_variant_layout_selection=lambda: False,
        _can_return_to_scale_research_sheet=lambda: True,
        _return_to_scale_research_sheet=lambda: returned.append(True),
    )

    result = GameMapIdentifierGUI._handle_tk_hotkey(harness, SimpleNamespace(keysym="F3"))

    assert result == "break"
    assert returned == [True]


def test_confirm_structure_hotkey_accepts_pending_confirmation() -> None:
    accepted = []
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _hotkey_action_times={},
        _semantic_cv_scale_confirmation_pending=None,
        _recognition_confirm_pending=True,
        _accept_recognized_side_door_structure=lambda: accepted.append(True),
    )

    GameMapIdentifierGUI._trigger_hotkey_action(harness, "confirm_structure")

    assert accepted == [True]


def test_enter_shared_with_structure_confirmation_does_not_lock_layout() -> None:
    events = []
    harness = SimpleNamespace(
        _recognition_confirm_pending=True,
        _hotkeys={"confirm_structure": "key:13:Enter"},
        _trigger_hotkey_action=lambda action: events.append(("structure", action)),
        confirm_active_route_layout=lambda: events.append(("layout", "confirm")),
    )

    result = GameMapIdentifierGUI._handle_return_key(harness, SimpleNamespace())

    assert result == "break"
    assert events == [("structure", "confirm_structure")]


def test_global_f3_returns_once_per_key_press() -> None:
    returned = []
    pressed = [True, True, False]
    harness = SimpleNamespace(
        _variant_return_key_down=False,
        _is_global_key_down=lambda key: pressed.pop(0) if key == 0x72 else False,
        _can_return_to_variant_layout_selection=lambda: True,
        _return_to_variant_layout_selection=lambda: returned.append(True),
    )

    GameMapIdentifierGUI._poll_variant_return_key(harness)
    GameMapIdentifierGUI._poll_variant_return_key(harness)
    GameMapIdentifierGUI._poll_variant_return_key(harness)

    assert returned == [True]
    assert not harness._variant_return_key_down


def test_location_hotkey_toggles_map_then_waits_before_first_floor_location() -> None:
    calls = []

    class Harness:
        _active_route_overlay_request_id = None
        _route_overlay_request_id = 0
        _cancelled_route_overlay_request_id = 0
        _layout_selection_locked = True
        project_config = SimpleNamespace(app={"game_map_open_stable_delay_ms": 100})
        route_overlay = SimpleNamespace(hide=lambda: calls.append("hide"))
        _route_overlay_dismiss_armed = True
        status_var = SimpleNamespace(set=lambda value: calls.append(("status", value)))

        def _send_game_map_toggle(self):
            calls.append("toggle")

        def after(self, delay, callback):
            calls.append(("after", delay, callback))

        def _cancel_route_overlay_generation(self):
            calls.append("cancel")

    harness = Harness()
    GameMapIdentifierGUI._request_map_location_after_toggle(harness, "1st")
    assert calls[0:2] == ["hide", "toggle"]
    assert calls[-1][0:2] == ("after", 100)
    assert harness._active_route_overlay_request_id == 1


def test_game_map_toggle_sends_configured_keyboard_key(monkeypatch) -> None:
    calls = []
    user32 = SimpleNamespace(keybd_event=lambda *args: calls.append(args))
    monkeypatch.setattr("src.gui.sys.platform", "win32")
    monkeypatch.setattr("src.gui.ctypes.windll", SimpleNamespace(user32=user32))
    harness = SimpleNamespace(project_config=SimpleNamespace(app={"game_map_toggle_button": "key:77:M"}))

    GameMapIdentifierGUI._send_game_map_toggle(harness)

    assert calls == [(77, 0, 0, 0), (77, 0, 0x0002, 0)]


def test_game_map_toggle_sends_configured_mouse_side_button(monkeypatch) -> None:
    calls = []
    user32 = SimpleNamespace(mouse_event=lambda *args: calls.append(args))
    monkeypatch.setattr("src.gui.sys.platform", "win32")
    monkeypatch.setattr("src.gui.ctypes.windll", SimpleNamespace(user32=user32))
    harness = SimpleNamespace(project_config=SimpleNamespace(app={"game_map_toggle_button": "x1"}))

    GameMapIdentifierGUI._send_game_map_toggle(harness)

    assert calls == [(0x0080, 0, 0, 1, 0), (0x0100, 0, 0, 1, 0)]


def test_game_map_toggle_down_uses_configured_keyboard_key() -> None:
    checked = []
    harness = SimpleNamespace(
        project_config=SimpleNamespace(app={"game_map_toggle_button": "key:77:M"}),
        _is_global_key_down=lambda key: checked.append(key) or key == 77,
    )

    assert GameMapIdentifierGUI._is_game_map_toggle_down(harness)
    assert checked == [77]


def test_game_map_toggle_down_uses_configured_mouse_side_button() -> None:
    checked = []
    harness = SimpleNamespace(
        project_config=SimpleNamespace(app={"game_map_toggle_button": "x2"}),
        _is_global_key_down=lambda key: checked.append(key) or key == 0x06,
    )

    assert GameMapIdentifierGUI._is_game_map_toggle_down(harness)
    assert checked == [0x06]


def test_overlay_dismiss_uses_configured_map_toggle_edge() -> None:
    cancelled = []
    harness = SimpleNamespace(
        _route_overlay_dismiss_key_down=False,
        _route_overlay_escape_key_down=False,
        _route_overlay_dismiss_armed=True,
        _active_route_overlay_request_id=None,
        _is_game_map_toggle_down=lambda: True,
        _is_global_key_down=lambda key: False,
        _cancel_route_overlay_generation=lambda: cancelled.append(True),
    )

    GameMapIdentifierGUI._poll_route_overlay_dismiss_key(harness)

    assert cancelled == [True]
    assert harness._route_overlay_dismiss_key_down


def test_location_hotkey_is_blocked_before_variant_layout_lock() -> None:
    calls = []
    harness = SimpleNamespace(
        _layout_selection_locked=False,
        _show_layout_lock_required=lambda hotkey: calls.append(("blocked", hotkey)),
        _send_game_map_toggle=lambda: calls.append("toggle"),
    )

    GameMapIdentifierGUI._request_map_location_after_toggle(harness, "1st")

    assert calls == [("blocked", "F2")]


def test_cancelled_delayed_location_never_runs() -> None:
    calls = []
    harness = SimpleNamespace(
        _cancelled_route_overlay_request_id=3,
        _active_route_overlay_request_id=3,
        _request_second_floor_location=lambda: calls.append("second"),
        relocate_player_marker=lambda: calls.append("first"),
        _start_route_overlay_close_monitor=lambda _request_id: calls.append("monitor"),
    )
    GameMapIdentifierGUI._run_delayed_map_location(harness, "1st", 3)
    assert calls == []
    assert harness._active_route_overlay_request_id is None


def test_semantic_cv_fixed_scale_uses_exact_layout_value() -> None:
    app = {
        "semantic_cv_fixed_scale": 0.67,
        "semantic_cv_per_layout_scales": {"map_14_1st": 0.668766},
    }
    assert semantic_cv_fixed_scale_for_map(app, "map_14_1st") == 0.668766
    assert semantic_cv_fixed_scale_for_map(app, "map_24_1st") is None


def test_semantic_cv_fixed_scale_uses_exact_second_floor_value() -> None:
    app = {
        "semantic_cv_per_layout_scales": {"map_22_1st": 0.66, "map_23_1st": 0.64301, "map_28_1st": 0.605314},
    }
    assert semantic_cv_fixed_scale_for_map(app, "map_22_1st") == 0.66
    assert semantic_cv_fixed_scale_for_map(app, "map_23_1st") == 0.64301
    assert semantic_cv_fixed_scale_for_map(app, "map_28_1st") == 0.605314


def test_semantic_cv_fixed_scale_resolves_relative_table_from_runtime_root(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "per_layout_semantic_cv_scales.json").write_text(
        '{"layouts":{"map_07_2nd":{"scale":0.628}}}',
        encoding="utf-8",
    )
    app = {
        "semantic_cv_per_layout_scales": {},
        "semantic_cv_per_layout_scale_path": "config/per_layout_semantic_cv_scales.json",
    }

    assert semantic_cv_fixed_scale_for_map(app, "map_07_2nd", tmp_path) == 0.628


def test_semantic_cv_resolution_multiplier_uses_reference_map_roi_size() -> None:
    app = {
        "alignment_map_roi_key": "alignment_map_roi",
        "alignment_map_roi": [0, 0, 1474, 1332],
    }
    multiplier = semantic_cv_resolution_scale_multiplier(app, (1106, 999))
    assert abs(multiplier - 1.333) < 0.002


def test_reference_screen_uses_available_base_scale_directly() -> None:
    app = {"alignment_reference_capture_size": [2560, 1440]}

    assert semantic_cv_uses_reference_screen_base_scale(app, (2560, 1440), 0.7509118476834682)


def test_reference_screen_still_searches_when_base_scale_is_missing() -> None:
    app = {"alignment_reference_capture_size": [2560, 1440]}

    assert not semantic_cv_uses_reference_screen_base_scale(app, (2560, 1440), None)


def test_non_reference_screen_does_not_use_unscaled_base_scale() -> None:
    app = {"alignment_reference_capture_size": [2560, 1440]}

    assert not semantic_cv_uses_reference_screen_base_scale(app, (1920, 1080), 0.7509118476834682)


def test_scale_confirmation_only_runs_on_initial_floor_location_or_retry() -> None:
    completed = set()
    retry = set()

    assert semantic_cv_requires_initial_scale_confirmation(completed, retry, "1st")
    completed.add("1st")
    assert not semantic_cv_requires_initial_scale_confirmation(completed, retry, "1st")
    assert semantic_cv_requires_initial_scale_confirmation(completed, retry, "2nd")
    retry.add("1st")
    assert semantic_cv_requires_initial_scale_confirmation(completed, retry, "1st")


def test_scale_search_shows_dedicated_stationary_map_progress_sheet() -> None:
    shown: list[tuple[str, str]] = []

    class Status:
        def __init__(self) -> None:
            self.value = ""

        def set(self, value: str) -> None:
            self.value = value

    status = Status()
    harness = SimpleNamespace(
        status_var=status,
        cheatsheet=SimpleNamespace(show_message=lambda message, title: shown.append((message, title))),
    )

    GameMapIdentifierGUI._show_semantic_cv_scale_search_progress(
        harness,
        "map_02_1st",
        "1st",
        "unconfigured_search",
    )

    assert shown
    assert "正在首次搜索 map_02_1st 一楼的 SCALE" in shown[0][0]
    assert "保持游戏地图开启，不要移动地图或玩家" in shown[0][0]
    assert "是否确认保存 SCALE" in shown[0][0]
    assert "正在首次搜索 map_02_1st 一楼 SCALE" in status.value


def test_semantic_cv_adaptive_window_is_centered_on_resolution_prediction() -> None:
    predicted, minimum, maximum = semantic_cv_adaptive_scale_window(0.667558, 4.0 / 3.0, 0.20)
    assert abs(predicted - 0.8900773333333333) < 1e-9
    assert abs(minimum - predicted * 0.8) < 1e-9
    assert abs(maximum - predicted * 1.2) < 1e-9


def test_unconfigured_scale_window_scales_legacy_range_for_current_roi() -> None:
    app = {
        "alignment_map_roi_key": "alignment_map_roi",
        "alignment_map_roi": [0, 0, 1474, 1332],
        "semantic_cv_unconfigured_base_scale_min": 0.5,
        "semantic_cv_unconfigured_base_scale_max": 0.8,
    }
    minimum, maximum, multiplier = semantic_cv_unconfigured_scale_window(app, (1106, 999))

    assert abs(multiplier - 1.333) < 0.002
    assert abs(minimum - 0.5 * multiplier) < 1e-9
    assert abs(maximum - 0.8 * multiplier) < 1e-9


def test_unconfigured_scale_window_keeps_legacy_range_on_reference_roi() -> None:
    app = {
        "alignment_map_roi_key": "alignment_map_roi",
        "alignment_map_roi": [0, 0, 1474, 1332],
    }
    minimum, maximum, multiplier = semantic_cv_unconfigured_scale_window(app, (1474, 1332))

    assert multiplier == 1.0
    assert minimum == 0.5
    assert maximum == 0.8


def test_semantic_cv_scale_cache_is_floor_and_roi_specific() -> None:
    first = semantic_cv_scale_cache_key("map_02_1st", (1106, 999))
    second = semantic_cv_scale_cache_key("map_02_2nd", (1106, 999))
    resized = semantic_cv_scale_cache_key("map_02_1st", (1474, 1332))
    assert first != second
    assert first != resized


def test_confirmed_scale_is_persistent_and_exactly_roi_specific(tmp_path: Path) -> None:
    path = tmp_path / "confirmed_scales.json"
    save_semantic_cv_confirmed_scale(path, "map_02_1st", (1106, 999), 0.8347)
    save_semantic_cv_confirmed_scale(path, "map_02_2nd", (1106, 999), 0.7912)

    assert semantic_cv_confirmed_scale_for_map(path, "MAP_02_1ST", (1106, 999)) == 0.8347
    assert semantic_cv_confirmed_scale_for_map(path, "map_02_2nd", (1106, 999)) == 0.7912
    assert semantic_cv_confirmed_scale_for_map(path, "map_02_1st", (1474, 1332)) is None
    assert semantic_cv_confirmed_scale_for_map(path, "map_03_1st", (1106, 999)) is None


def test_accepting_scale_persists_and_populates_session_cache(tmp_path: Path) -> None:
    path = tmp_path / "confirmed_scales.json"
    pending = {
        "map_id": "map_02_1st",
        "floor": "1st",
        "roi_size": [1106, 999],
        "scale": 0.8347,
        "base_scale": 0.66776,
        "return_content": None,
    }

    class Value:
        def set(self, value):
            self.value = value

    harness = SimpleNamespace(
        _semantic_cv_scale_confirmation_pending=pending,
        _semantic_cv_scale_cache={},
        _semantic_cv_device_multiplier_cache={},
        _semantic_cv_scale_retry_floors={"1st"},
        _confirmed_semantic_cv_scale_path=lambda: path,
        cheatsheet=SimpleNamespace(restore_content=lambda _content: None, show_message=lambda *_args, **_kwargs: None),
        status_var=Value(),
    )
    GameMapIdentifierGUI._accept_semantic_cv_scale_confirmation(harness, pending)

    assert semantic_cv_confirmed_scale_for_map(path, "map_02_1st", (1106, 999)) == 0.8347
    assert harness._semantic_cv_scale_cache[("map_02_1st", 1106, 999)] == 0.8347
    assert "1st" not in harness._semantic_cv_scale_retry_floors
    assert harness._semantic_cv_scale_confirmation_pending is None


def test_rejecting_scale_hides_overlay_and_arms_floor_retry() -> None:
    pending = {
        "map_id": "map_02_2nd",
        "floor": "2nd",
        "roi_size": [1106, 999],
        "scale": 0.7912,
    }
    events = []

    class Value:
        def set(self, value):
            self.value = value

    harness = SimpleNamespace(
        _semantic_cv_scale_confirmation_pending=pending,
        _semantic_cv_scale_cache={("map_02_2nd", 1106, 999): 0.7912},
        _semantic_cv_device_multiplier_cache={("map_02", 1106, 999): 1.2},
        _semantic_cv_scale_retry_floors=set(),
        route_overlay=SimpleNamespace(hide=lambda: events.append("hidden")),
        cheatsheet=SimpleNamespace(show_message=lambda *_args, **_kwargs: events.append("message")),
        status_var=Value(),
        _hotkeys={"locate_second_floor": "F5"},
    )
    GameMapIdentifierGUI._reject_semantic_cv_scale_confirmation(harness, pending)

    assert harness._semantic_cv_scale_cache == {}
    assert harness._semantic_cv_device_multiplier_cache == {("map_02", 1106, 999): 1.2}
    assert harness._semantic_cv_scale_retry_floors == {"2nd"}
    assert harness._semantic_cv_scale_confirmation_pending is None
    assert events == ["hidden", "message"]


def test_rejecting_manual_scale_search_offers_f3_route_return() -> None:
    pending = {
        "map_id": "map_02_1st",
        "floor": "1st",
        "roi_size": [1106, 999],
        "scale": 0.7912,
        "manual_overlay_research": True,
        "manual_research_return_content": ("image_with_bottom_action", ("route",)),
    }
    shown = {}

    class Value:
        def set(self, value):
            self.value = value

    harness = SimpleNamespace(
        _semantic_cv_scale_confirmation_pending=pending,
        _semantic_cv_scale_cache={("map_02_1st", 1106, 999): 0.7912},
        _semantic_cv_device_multiplier_cache={},
        _semantic_cv_scale_retry_floors=set(),
        _scale_research_return_context=None,
        route_overlay=SimpleNamespace(hide=lambda: None),
        cheatsheet=SimpleNamespace(show_action_button=lambda *args, **kwargs: shown.update(args=args, **kwargs)),
        status_var=Value(),
        _hotkeys={"locate_first_floor": "F2"},
        _return_to_scale_research_sheet=lambda: None,
    )

    GameMapIdentifierGUI._reject_semantic_cv_scale_confirmation(harness, pending)

    assert harness._scale_research_return_context["map_id"] == "map_02_1st"
    assert shown["button_text"] == "返回路线图（F3）"


def test_rejecting_initial_scale_search_offers_f3_route_return() -> None:
    pending = {
        "map_id": "map_02_1st",
        "floor": "1st",
        "roi_size": [1106, 999],
        "scale": 0.7912,
        "return_content": ("image_with_message", ("route", "map_02_1st", "footer", True)),
    }
    shown = {}

    class Value:
        def set(self, value):
            self.value = value

    harness = SimpleNamespace(
        _semantic_cv_scale_confirmation_pending=pending,
        _semantic_cv_scale_cache={("map_02_1st", 1106, 999): 0.7912},
        _semantic_cv_device_multiplier_cache={},
        _semantic_cv_scale_retry_floors=set(),
        _scale_research_return_context=None,
        route_overlay=SimpleNamespace(hide=lambda: None),
        cheatsheet=SimpleNamespace(show_action_button=lambda *args, **kwargs: shown.update(args=args, **kwargs)),
        status_var=Value(),
        _hotkeys={"locate_first_floor": "F2"},
        _return_to_scale_research_sheet=lambda: None,
    )

    GameMapIdentifierGUI._reject_semantic_cv_scale_confirmation(harness, pending)

    assert harness._scale_research_return_context["map_id"] == "map_02_1st"
    assert harness._scale_research_return_context["content"] == pending["return_content"]
    assert shown["button_text"] == "返回路线图（F3）"


def test_return_to_scale_research_sheet_restores_route_without_stale_action() -> None:
    restored = []
    statuses = []
    on_click = lambda: None
    content = (
        "image_with_bottom_action",
        ("route", "map_02_1st", "footer", True, "research", on_click),
    )
    harness = SimpleNamespace(
        _scale_research_return_context={
            "map_id": "map_02_1st",
            "floor_suffix": "1st",
            "content": content,
        },
        _route_overlay_dismiss_armed=False,
        _overlay_scale_research_context=None,
        cheatsheet=SimpleNamespace(restore_content=restored.append),
        status_var=SimpleNamespace(set=statuses.append),
        _hotkeys={"locate_first_floor": "F2"},
    )
    harness._can_return_to_scale_research_sheet = lambda: GameMapIdentifierGUI._can_return_to_scale_research_sheet(harness)

    GameMapIdentifierGUI._return_to_scale_research_sheet(harness)

    assert restored == [("image_with_message", ("route", "map_02_1st", "footer", True))]
    assert not harness._route_overlay_dismiss_armed
    assert harness._overlay_scale_research_context is None
    assert harness._scale_research_return_context is None
    assert "F2" in statuses[-1]


def test_f8_starts_a_new_scale_cache_session() -> None:
    calls = []
    harness = SimpleNamespace(
        _confirmed_alignment_map_id="map_02_1st",
        _last_unknown_anchor=(1.0, 2.0),
        _first_floor_side_door_constraint_active=True,
        _semantic_cv_scale_cache={("map_02_1st", 1106, 999): 0.8347},
        _semantic_cv_device_multiplier_cache={("map_02", 1106, 999): 1.25},
        start_recognition_loop=lambda from_hotkey=False: calls.append(from_hotkey),
    )
    GameMapIdentifierGUI.request_recognition_start(harness, from_hotkey=True)
    assert harness._semantic_cv_scale_cache == {}
    assert harness._semantic_cv_device_multiplier_cache == {}
    assert calls == [True]


def test_semantic_cv_weight_overrides_disable_stairs_for_both_map_groups() -> None:
    app = {
        "semantic_cv_weight_groups": [
            {
                "min_map": 1,
                "max_map": 22,
                "corridor_weight": 0.45,
                "room_weight": 0.3,
                "edge_weight": 0.2,
                "door_weight": 0.0,
                "stair_weight": 0.0,
            },
            {
                "min_map": 23,
                "max_map": 28,
                "corridor_weight": 0.45,
                "room_weight": 0.3,
                "edge_weight": 0.2,
                "door_weight": 0.0,
                "stair_weight": 0.0,
            },
        ]
    }
    assert semantic_cv_weight_overrides_for_map(app, "map_10_1st") == {
        "corridor_weight": 0.45,
        "room_weight": 0.3,
        "edge_weight": 0.2,
        "door_weight": 0.0,
        "stair_weight": 0.0,
    }
    assert semantic_cv_weight_overrides_for_map(app, "map_24_1st") == {
        "corridor_weight": 0.45,
        "room_weight": 0.3,
        "edge_weight": 0.2,
        "door_weight": 0.0,
        "stair_weight": 0.0,
    }


def test_geometric_review_is_enabled_for_all_maps() -> None:
    app = {
        "semantic_cv_geometric_review_enabled": True,
        "semantic_cv_geometric_review_groups": [
            {"min_map": 1, "max_map": 28, "enabled": True},
        ],
    }
    assert semantic_cv_geometric_review_enabled_for_map(app, "map_10_1st") is True
    assert semantic_cv_geometric_review_enabled_for_map(app, "map_23_1st") is True
    assert semantic_cv_geometric_review_enabled_for_map(app, "map_28_1st") is True


def test_geometric_review_every_location_disables_unreviewed_shortcuts() -> None:
    cfg = {
        "geometric_review_enabled": False,
        "reuse_early_structure_match_for_fixed_scale": True,
        "semantic_cv_fast_fixed_scale_mode": True,
        "early_structure_overlay_enabled": True,
        "fixed_scale": 0.83,
        "candidate_pool_size": 16,
    }

    enforce_semantic_cv_geometric_review(cfg)

    assert cfg["geometric_review_enabled"] is True
    assert cfg["reuse_early_structure_match_for_fixed_scale"] is False
    assert cfg["semantic_cv_fast_fixed_scale_mode"] is False
    assert cfg["early_structure_overlay_enabled"] is False
    assert cfg["fixed_scale"] == 0.83
    assert cfg["candidate_pool_size"] == 16


def test_route_to_screen_roi_affine_inverts_cv_and_template_route_transforms() -> None:
    template_to_route = np.float32([[2.0, 0.0, 30.0], [0.0, 2.0, 40.0]])
    route_to_roi = route_to_screen_roi_affine(
        best_position=(100.0, 200.0),
        best_scale=0.5,
        roi_size=(400, 300),
        template_to_route=template_to_route,
    )
    roi_points = np.float32([[0.0, 0.0], [400.0, 0.0], [0.0, 300.0]])
    template_points = roi_points * 0.5 + np.float32([100.0, 200.0])
    route_points = cv2.transform(template_points.reshape(1, -1, 2), template_to_route).reshape(-1, 2)
    recovered_roi = cv2.transform(route_points.reshape(1, -1, 2), route_to_roi).reshape(-1, 2)
    assert np.allclose(recovered_roi, roi_points, atol=1e-4)


def test_route_to_screen_roi_affine_accounts_for_auto_cropped_observation() -> None:
    template_to_route = np.float32([[1.5, 0.0, 20.0], [0.0, 1.5, 40.0]])
    observation_offset = (544.0, 380.0)
    route_to_roi = route_to_screen_roi_affine(
        best_position=(229.0, 0.0),
        best_scale=0.67,
        roi_size=(1474, 1332),
        template_to_route=template_to_route,
        observation_offset=observation_offset,
    )
    roi_points = np.float32([[544.0, 380.0], [799.0, 777.0], [618.0, 683.5]])
    template_points = (roi_points - np.float32(observation_offset)) * 0.67 + np.float32([229.0, 0.0])
    route_points = cv2.transform(template_points.reshape(1, -1, 2), template_to_route).reshape(-1, 2)
    recovered_roi = cv2.transform(route_points.reshape(1, -1, 2), route_to_roi).reshape(-1, 2)
    assert np.allclose(recovered_roi, roi_points, atol=1e-4)


def test_calibrated_route_overlay_affine_inverts_roi_template_route_chain() -> None:
    roi_to_template = np.float32([[0.67, 0.0, -20.0], [0.0, 0.67, 6.0]])
    template_to_route = np.float32([[1.2, 0.0, 30.0], [0.0, 1.1, -8.0]])
    route_to_roi = route_to_screen_roi_from_calibrated_affines(
        roi_to_template=roi_to_template,
        template_to_route=template_to_route,
    )
    roi_points = np.float32([[0.0, 0.0], [1474.0, 0.0], [0.0, 1332.0]])
    template_points = cv2.transform(roi_points.reshape(1, -1, 2), roi_to_template).reshape(-1, 2)
    route_points = cv2.transform(template_points.reshape(1, -1, 2), template_to_route).reshape(-1, 2)
    recovered_roi = cv2.transform(route_points.reshape(1, -1, 2), route_to_roi).reshape(-1, 2)
    assert np.allclose(recovered_roi, roi_points, atol=1e-4)


def test_hybrid_overlay_keeps_dynamic_origin_and_calibrated_linear_part() -> None:
    linear = np.float32([[0.6694, -0.0016], [-0.0006, 0.6663]])
    observation_offset = (544.0, 380.0)
    best_position_full = (248.0, 119.0)
    template_to_roi = template_to_screen_roi_hybrid_affine(
        best_position_full=best_position_full,
        observation_offset=observation_offset,
        roi_to_template_linear=linear,
    )
    roi_points = np.float32([[544.0, 380.0], [900.0, 380.0], [544.0, 760.0]])
    template_points = (
        (linear @ (roi_points - np.float32(observation_offset)).T).T
        + np.float32(best_position_full)
    )
    recovered_roi = cv2.transform(template_points.reshape(1, -1, 2), template_to_roi).reshape(-1, 2)
    assert np.allclose(recovered_roi, roi_points, atol=1e-4)
    assert np.allclose(template_points[0], best_position_full, atol=1e-5)


def test_crop_box_overlay_affine_preserves_template_offset() -> None:
    class OverlayMappingHarness:
        project_config = SimpleNamespace(app={"route_map_coordinate_mode": "scale_to_route"})

        @staticmethod
        def _new_layout_route_affine_matrix(_map_id, _route_size):
            return None

        @staticmethod
        def _route_map_coordinate_override(_map_id):
            return {"mode": "crop_box", "crop_box": [4, 62, 896, 832]}

    matrix = GameMapIdentifierGUI._template_to_route_affine(
        OverlayMappingHarness(),
        map_id="map_04_1st",
        locate_size=(900, 900),
        route_size=(896, 832),
    )
    points = np.float32([[4.0, 62.0], [900.0, 894.0], [0.0, 0.0]])
    mapped = cv2.transform(points.reshape(1, -1, 2), matrix).reshape(-1, 2)
    assert np.allclose(mapped[0], (0.0, 0.0))
    assert np.allclose(mapped[1], (896.0, 832.0))
    assert np.all(mapped[2] < 0.0)  # Outside the crop must not be boundary-clamped.


def test_template_to_route_affine_is_cached_and_returned_as_a_copy() -> None:
    class OverlayMappingHarness:
        project_config = SimpleNamespace(app={"route_map_coordinate_mode": "scale_to_route"})
        _semantic_cv_affine_cache = {}

        @staticmethod
        def _new_layout_route_affine_matrix(_map_id, _route_size):
            return None

        @staticmethod
        def _route_map_coordinate_override(_map_id):
            return None

    harness = OverlayMappingHarness()
    first = GameMapIdentifierGUI._template_to_route_affine(
        harness,
        map_id="map_02_1st",
        locate_size=(900, 900),
        route_size=(1800, 900),
    )
    first[0, 0] = 99.0
    second = GameMapIdentifierGUI._template_to_route_affine(
        harness,
        map_id="map_02_1st",
        locate_size=(900, 900),
        route_size=(1800, 900),
    )
    assert len(harness._semantic_cv_affine_cache) == 1
    assert np.allclose(second, np.float32([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))


def test_worker_delivers_structure_phase_before_complete_result() -> None:
    callbacks = []
    writes = []
    responses = iter(
        [
            {"ok": True, "phase": "structure", "result": {"best_position": [1, 2]}},
            {"ok": True, "phase": "matched", "result": {"best_position": [2, 3]}},
            {"ok": True, "phase": "complete", "result": {"best_position": [3, 4]}},
        ]
    )

    class Input:
        def write(self, value):
            writes.append(value)

        def flush(self):
            pass

    worker = SimpleNamespace(stdin=Input())
    harness = SimpleNamespace(
        _semantic_cv_worker_warmup_pending=False,
        _start_semantic_cv_worker=lambda _root: worker,
        _semantic_cv_worker_response=lambda _worker: next(responses),
        _stop_semantic_cv_worker=lambda: None,
    )
    result = GameMapIdentifierGUI._run_semantic_cv_worker(
        harness,
        SimpleNamespace(),
        Path("C:/测试/config.json"),
        Path("C:/测试/input.png"),
        "map_02_1st",
        structure_callback=lambda response: callbacks.append(response),
    )
    assert [item["phase"] for item in callbacks] == ["structure", "matched"]
    assert result["phase"] == "complete"
    assert writes
    request = writes[0]
    assert request.isascii()
    assert json.loads(request)["image"] == str(Path("C:/测试/input.png"))
