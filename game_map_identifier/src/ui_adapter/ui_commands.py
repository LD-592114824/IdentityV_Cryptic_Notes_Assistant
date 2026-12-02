"""Commands forwarded to the existing, verified backend callbacks."""

from __future__ import annotations

import logging
from typing import Any, Callable

from ..runtime_diagnostics import diagnostic_event


class UICommands:
    def __init__(self, backend: Any, on_error: Callable[[str], None]) -> None:
        self.backend = backend
        self.on_error = on_error

    def _call(self, name: str, callback: Callable[..., Any], *args: Any) -> None:
        try:
            if (getattr(self.backend, '_qt_preview_game_mode', 'misfortune') != 'misfortune'
                    and name in {'识别', '定位', '二楼定位', '确认结构', '否认结构', '选择地图', '切换布局', '小抄选择'}):
                raise ValueError('磷光症请使用联合识别定位，不调用厄运之女流程。')
            callback(*args)
        except Exception as exc:
            diagnostic_event("qt_ui_command_failed", command=name, exception=repr(exc))
            logging.exception("Qt UI command failed: %s", name)
            self.on_error(f"{name}失败：{exc}")

    def recognize(self) -> None:
        self._call("识别", self.backend.request_recognition_start, True)

    def locate(self) -> None:
        self._call("定位", self.backend._trigger_hotkey_action, "locate_current_floor")

    def locate_second_floor(self) -> None:
        self._call("二楼定位", self.backend._request_map_location_after_toggle, "2nd")

    def toggle_pause(self) -> None:
        if getattr(self.backend,'_qt_preview_game_mode','misfortune')=='phosphorosis':
            from ..phosphorosis_runtime import controller
            controller(self.backend).cancel()
        self._call("暂停/恢复", self.backend._toggle_program_paused)

    def set_profile(self, profile: str) -> None:
        self._call("切换难度", self.backend._switch_recognition_profile, profile)

    def preview_mode(self, game_mode: str) -> None:
        """Browse a reserved mode without changing the legacy runtime profile."""
        from ..game_modes import get_mode_option
        def apply():
            get_mode_option(game_mode, 'difficulty')
            if (self.backend._recognition_running
                    or self.backend._active_route_overlay_request_id is not None):
                raise ValueError('识别或定位正在进行，请结束后再切换模式。')
            from ..phosphorosis_runtime import controller
            if getattr(self.backend,'_qt_preview_game_mode','misfortune')==game_mode:return
            if game_mode == 'phosphorosis':
                joint=controller(self.backend)
                joint.select_difficulty(joint.difficulty)
                self.backend.route_overlay.hide();self.backend.cheatsheet.hide()
            elif hasattr(self.backend,'_phosphorosis'):
                self.backend._phosphorosis.leave()
            self.backend._qt_preview_game_mode = game_mode
        self._call('切换模式入口', apply)

    def set_mode_selection(self, game_mode: str, difficulty: str) -> None:
        """Reserved frontend command; unimplemented modes cannot reach old CNNs."""
        from ..game_modes import get_mode_option

        def apply() -> None:
            if game_mode=='phosphorosis':
                from ..phosphorosis_runtime import controller
                if getattr(self.backend,'_qt_preview_game_mode','misfortune')!='phosphorosis':
                    raise ValueError('请先切换到磷光症')
                controller(self.backend).select_difficulty(difficulty)
                return
            profile = get_mode_option(game_mode, difficulty).require_runtime_profile()
            if (self.backend._recognition_running
                    or self.backend._active_route_overlay_request_id is not None):
                raise ValueError("识别或定位正在进行，请结束后再切换模式与难度。")
            self.backend._switch_recognition_profile(profile.key)

        self._call("切换模式与难度", apply)

    def observe_and_localize(self, game_mode: str, difficulty: str) -> None:
        """Reserved unified action; deliberately cannot invoke the entry CNN."""
        from ..game_modes import ModeNotReadyError, get_mode_option

        def apply() -> None:
            option = get_mode_option(game_mode, difficulty)
            if option.recognition_strategy != "joint_geometry":
                raise ValueError("厄运之女继续使用识别、确认与定位流程。")
            from ..phosphorosis_runtime import controller
            if getattr(self.backend,'_qt_preview_game_mode','misfortune')!='phosphorosis':
                raise ValueError('请先切换到磷光症')
            joint=controller(self.backend)
            if joint.difficulty!=difficulty:raise ValueError('难度已变化，请重新观察')
            joint.observe()

        self._call("识别并定位", apply)

    def confirm_joint_map(self, token):
        from ..phosphorosis_runtime import controller
        if token is not None:self._call('确定地图',controller(self.backend).confirm,token)

    def new_joint_round(self):
        from ..phosphorosis_runtime import controller
        if getattr(self.backend,'_qt_preview_game_mode','misfortune')=='phosphorosis':
            self._call('新的一局',controller(self.backend).new_round)

    def set_cheatsheet_alpha(self, value: float) -> None:
        def apply() -> None:
            self.backend.cheatsheet_alpha_var.set(value)
            self.backend._on_cheatsheet_alpha_change("")
        self._call("小抄透明度", apply)

    def set_cheatsheet_size(self, value: float) -> None:
        def apply() -> None:
            self.backend.cheatsheet_size_var.set(value)
            self.backend._on_cheatsheet_size_change("")
        self._call("小抄大小", apply)

    def set_route_overlay_alpha(self, value: float) -> None:
        def apply() -> None:
            self.backend.route_overlay_alpha_var.set(value)
            self.backend._on_route_overlay_alpha_change("")
        self._call("路线图透明度", apply)

    def save_display_settings(self) -> None:
        self._call("保存显示设置", self.backend.save_cheatsheet_settings)

    def confirm_structure(self) -> None:
        self._call("确认结构", self.backend._accept_recognized_side_door_structure)

    def reject_structure(self) -> None:
        self._call("否认结构", self.backend._reject_recognized_side_door_structure)

    def choose_ambiguous_map(self, map_id: str) -> None:
        self._call("选择地图", self.backend.confirm_manual_map_choice, map_id)

    def switch_layout(self) -> None:
        self._call("切换布局", self.backend.cycle_side_door_layout)

    def open_settings(self) -> None:
        # Qt mode forwards to the child settings window; legacy keeps its Toplevel.
        self._call("打开设置", self.backend.open_settings_window)

    def open_copyright(self) -> None:
        # MIGRATION TEMPORARY: copyright remains a Tk Toplevel this round.
        self._call("版权与声明", self.backend.open_copyright_statement)

    def settings_focus(self, focused) -> None:
        self.backend._qt_settings_focused = bool(focused)

    def hud_action(self, revision, action) -> None:
        self._call("小抄操作", self.backend.cheatsheet.invoke, revision, action)

    def hud_image_click(self, revision, x, y) -> None:
        self._call("小抄选择", self.backend.cheatsheet.click_image, revision, x, y)

    def hud_position(self, x, y) -> None:
        self._call("移动小抄", self.backend.cheatsheet.set_position, x, y)

    def hud_collapse(self, collapsed) -> None:
        self._call("折叠小抄", self.backend.cheatsheet.set_collapsed, collapsed)

    def shutdown(self) -> None:
        self._call("退出", self.backend._shutdown_application)
