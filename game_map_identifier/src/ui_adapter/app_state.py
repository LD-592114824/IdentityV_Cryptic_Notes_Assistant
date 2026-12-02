"""Read-only projection of the existing application state.

The Tk-backed backend remains the single source of truth during migration.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any

from ..game_modes import MODE_CATALOG, ModeOption, legacy_mode_option


@dataclass(frozen=True)
class AppState:
    app_status: str
    recognition_profile: str
    recognition_state: str
    recognition_result: str
    recognition_detail: str
    current_map: str | None
    current_layout: str | None
    current_floor: str | None
    structure_confirmation_state: str
    location_state: str
    overlay_state: str
    hud_state: str
    paused: bool
    cheatsheet_alpha: float
    cheatsheet_size: float
    route_overlay_alpha: float
    hotkey_bindings: tuple[tuple[str, str], ...]
    status_message: str
    error_state: str | None
    recognition_roi: Any | None
    alignment_roi: Any | None
    recognition_locked: bool
    alignment_stale: bool
    template_count: int
    cnn_enabled: bool
    can_recognize: bool
    can_locate: bool
    can_confirm: bool
    can_switch_profile: bool
    can_force_second_floor: bool
    can_switch_layout: bool
    # Reserved for the visually approved dual-mode view. Existing widgets ignore
    # these additive fields; the actual runtime still uses legacy profiles.
    game_mode: str = "misfortune"
    game_mode_name: str = "厄运之女"
    difficulty_name: str = "困难"
    mode_options: tuple[ModeOption, ...] = MODE_CATALOG
    preview_game_mode: str = "misfortune"
    joint_state: Any = None
    joint_image: Any = None

    def hotkey(self, action: str) -> str:
        return dict(self.hotkey_bindings).get(action, "")


def snapshot(backend: Any) -> AppState:
    """Call on the Tk/Qt GUI thread after processing Tk events."""
    from ..gui import HOTKEY_DEFAULTS, hotkey_binding_display_name
    paused = bool(backend._program_paused)
    recognizing = bool(backend._recognition_running)
    manual = bool(backend._manual_map_select_active)
    pending = bool(backend._recognition_confirm_pending)
    confirmed = bool(backend._side_door_structure_confirmed)
    locating = backend._active_route_overlay_request_id is not None
    recognition_roi = backend._recognition_preview_roi
    alignment_roi = backend._alignment_preview_roi
    alignment_stale = alignment_roi is not None and bool(getattr(backend, "_alignment_preview_stale", False))
    status = str(backend.status_var.get())
    result = str(backend.result_var.get())
    failed = any(word in status.lower() for word in ("失败", "failed", "error")) or "失败" in result
    if paused:
        app_status = "paused"
    elif recognizing:
        app_status = "recognizing"
    elif manual:
        app_status = "awaiting_manual_choice"
    elif pending:
        app_status = "awaiting_structure_confirmation"
    elif locating:
        app_status = "locating"
    elif failed:
        app_status = "failed"
    elif confirmed and alignment_roi is not None and not alignment_stale:
        app_status = "location_success"
    elif confirmed:
        app_status = "ready_to_locate"
    else:
        app_status = "ready"
    summary = backend.last_summary
    current_map = summary.best.map_id if summary and summary.best else None
    current_layout = backend._active_route_layout_id() if confirmed else None
    result_title = result
    if recognizing:
        result_title = "识别中"
    elif manual:
        result_title = "请选择地图"
    elif current_map and not failed:
        number = re.search(r"(\d{2})$", current_map)
        mode = "噩梦" if backend.recognition_profile.key == "nightmare" else "困难"
        brief = f"{mode} {number.group(1)}" if number else current_map
        if pending:
            result_title = f"{brief} · 待确认"
        elif confirmed:
            layout_index = int(getattr(backend, "_active_route_layout_index", 0)) + 1
            result_title = f"{brief} · 结构 {layout_index:02d}"
    can_locate = confirmed and current_layout is not None and not paused and not locating and not recognizing
    hotkeys = tuple(
        (action, hotkey_binding_display_name(backend._hotkeys.get(action, default)))
        for action, default in HOTKEY_DEFAULTS.items()
    )
    overlay_visible = bool(getattr(backend.route_overlay, "_visible", False))
    hud_visible = bool(backend.cheatsheet.window.winfo_viewable())
    mode_option = legacy_mode_option(backend.recognition_profile.key)
    joint = getattr(backend,'_phosphorosis',None)
    joint_active = joint is not None and getattr(backend,'_qt_preview_game_mode','misfortune')=='phosphorosis'
    state = AppState(
        app_status=app_status,
        recognition_profile=backend.recognition_profile.key,
        recognition_state="running" if recognizing else "manual" if manual else "pending" if pending else "confirmed" if confirmed else "idle",
        recognition_result=result_title,
        recognition_detail=result,
        current_map=current_map,
        current_layout=current_layout,
        current_floor=backend._active_floor_suffix,
        structure_confirmation_state="pending" if pending else "confirmed" if confirmed else "none",
        location_state="running" if locating else "stale" if alignment_stale else "success" if alignment_roi is not None else "idle",
        overlay_state="visible" if overlay_visible else "hidden",
        hud_state="visible" if hud_visible else "hidden",
        paused=paused,
        cheatsheet_alpha=float(backend.cheatsheet_alpha_var.get()),
        cheatsheet_size=float(backend.cheatsheet_size_var.get()),
        route_overlay_alpha=float(backend.route_overlay_alpha_var.get()),
        hotkey_bindings=hotkeys,
        status_message=status,
        error_state=status if failed else None,
        recognition_roi=recognition_roi,
        alignment_roi=alignment_roi,
        recognition_locked=bool(backend._recognition_preview_locked),
        alignment_stale=alignment_stale,
        template_count=len(backend.map_db.templates),
        cnn_enabled=backend.cnn_classifier is not None,
        can_recognize=not paused and not recognizing and not manual and not pending,
        can_locate=can_locate,
        can_confirm=pending and not paused,
        can_switch_profile=not recognizing and not locating and not (joint_active and joint.busy),
        can_force_second_floor=can_locate,
        can_switch_layout=confirmed and backend._has_multiple_route_layouts() and not paused,
        game_mode=mode_option.game_mode,
        game_mode_name=mode_option.mode_name,
        difficulty_name=mode_option.difficulty_name,
        preview_game_mode=getattr(backend, "_qt_preview_game_mode", "misfortune"),
        joint_state=joint.state() if joint_active else None,
        # Monitor the captured input, independent of candidate/route/HUD updates.
        joint_image=joint.roi if joint_active else None,
    )
    if joint_active:
        value=state.joint_state
        phase='paused' if paused else 'recognizing' if value['busy'] else 'failed' if value['phase']=='error' else 'ready_to_locate' if value['locked_map'] else 'awaiting_manual_choice' if value['best_map'] else 'ready'
        state=replace(state,game_mode='phosphorosis',game_mode_name='磷光症',
            difficulty_name='噩梦' if joint.difficulty=='nightmare' else '困难',
            app_status=phase,recognition_result=value['message'],recognition_detail=value['message'],
            current_map=value['best_map'],current_layout=value['locked_map'],
            current_floor=str(value['floor']) if value['floor'] else None,
            status_message=value['message'],cnn_enabled=False,template_count=value['map_count'],
            can_recognize=False,can_locate=False,can_confirm=False,can_switch_layout=False,
            error_state=value['message'] if value['phase']=='error' else None,
            recognition_roi=None,alignment_roi=None,recognition_locked=bool(value['locked_map']),
            recognition_state=value['phase'],structure_confirmation_state='none',
            location_state='running' if value['busy'] else 'success' if value['best_map'] else 'idle')
    return state
