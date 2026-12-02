"""Qt-to-Tk process command channel for the migration period."""

from __future__ import annotations

from multiprocessing.connection import Connection


class RemoteCommands:
    def __init__(self, connection: Connection, on_error) -> None:
        self.connection = connection
        self.on_error = on_error

    def _send(self, command: str, *args) -> None:
        try:
            self.connection.send((command, args))
        except (OSError, EOFError, BrokenPipeError) as exc:
            self.on_error(f"与识别服务的连接已中断：{exc}")

    def recognize(self): self._send("recognize")
    def locate(self): self._send("locate")
    def locate_second_floor(self): self._send("locate_second_floor")
    def toggle_pause(self): self._send("toggle_pause")
    def set_profile(self, profile): self._send("set_profile", profile)
    def preview_mode(self, game_mode): self._send("preview_mode", game_mode)
    def set_mode_selection(self, game_mode, difficulty):
        self._send("set_mode_selection", game_mode, difficulty)
    def observe_and_localize(self, game_mode, difficulty):
        self._send("observe_and_localize", game_mode, difficulty)
    def confirm_joint_map(self, token): self._send('confirm_joint_map',token)
    def new_joint_round(self): self._send('new_joint_round')
    def set_cheatsheet_alpha(self, value): self._send("set_cheatsheet_alpha", value)
    def set_cheatsheet_size(self, value): self._send("set_cheatsheet_size", value)
    def set_route_overlay_alpha(self, value): self._send("set_route_overlay_alpha", value)
    def save_display_settings(self): self._send("save_display_settings")
    def confirm_structure(self): self._send("confirm_structure")
    def reject_structure(self): self._send("reject_structure")
    def choose_ambiguous_map(self, map_id): self._send("choose_ambiguous_map", map_id)
    def switch_layout(self): self._send("switch_layout")
    def open_settings(self): self._send("open_settings")
    def settings_request(self, request_id, action, payload): self._send("settings_request", request_id, action, payload)
    def settings_focus(self, focused): self._send("settings_focus", focused)
    def hud_action(self, revision, action): self._send("hud_action", revision, action)
    def hud_image_click(self, revision, x, y): self._send("hud_image_click", revision, x, y)
    def hud_position(self, x, y): self._send("hud_position", x, y)
    def hud_collapse(self, collapsed): self._send("hud_collapse", collapsed)
    def open_copyright(self): self._send("open_copyright")
    def shutdown(self): self._send("shutdown")
