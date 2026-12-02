"""Process boundary that keeps Qt and legacy Tk on separate event loops."""

from __future__ import annotations

from dataclasses import fields
import logging
from queue import SimpleQueue, Empty
from multiprocessing.connection import Connection

from .app_state import snapshot
from .ui_commands import UICommands
from .settings_adapter import SettingsAdapter, cache_stats


def run_backend_bridge(backend, connection: Connection) -> None:
    """Start from Tk's main thread. All backend callbacks stay there."""
    notices = SimpleQueue()
    backend._qt_message_hook = notices.put
    def command_error(message):
        backend.status_var.set(message)
        notices.put(dict(level='error', title='操作未完成', message=str(message)))
    commands = UICommands(backend, command_error)
    settings = SettingsAdapter(backend)
    last_key = None
    last_hud_revision = -1

    def settings_request(request_id, action, payload):
        try:
            profile = payload.get('profile', backend.recognition_profile.key)
            # Future dual-mode views must not read/write legacy resources when
            # explicitly targeting the reserved mode. Unscoped old requests
            # retain their existing behavior until visual approval/integration.
            if 'game_mode' in payload:
                from ..game_modes import get_mode_option
                option=get_mode_option(payload['game_mode'], profile)
                if not (option.game_mode=='phosphorosis' and action in ('hotkeys','validate','route')):
                    option.require_runtime_profile()
            joint_settings=payload.get('game_mode')=='phosphorosis'
            result = {}
            message = ''
            if action == 'snapshot': pass
            elif action == 'custom_routes_refresh':
                settings.refresh_custom_routes()
                message='自定义路线已刷新'
            elif action == 'scale_catalog':
                result['scale_catalog'] = settings.scale_selection_catalog(profile)
            elif action == 'scale_preview':
                result['scale_preview'] = settings.scale_template_preview(profile,payload['map_id'],payload.get('floor'))
            elif action == 'save_client_scale':
                result['selected'] = settings.save_client_scale(profile,payload['map_id'],payload['client_resolution'],payload['scale'],payload.get('identity'))
                message = 'Scale 已保存'
            elif action == 'validate':
                validate=settings.validate_phosphorosis_hotkey if joint_settings else settings.validate_draft
                validate(payload['action'], payload['binding'], payload['hotkeys'], payload['map_binding'])
                result = {'binding': payload['binding'], 'action': payload['action']}
            elif action == 'hotkeys':
                save=settings.save_phosphorosis_hotkeys if joint_settings else settings.save_hotkeys
                save(payload['hotkeys'])
                message = '已保存，新的热键现已生效'
            elif action == 'map_key':
                settings.save_map_key(payload['binding'])
                message = '游戏地图键已保存'
            elif action == 'route':
                if joint_settings:
                    settings.save_phosphorosis_route(profile,payload['changes'])
                else:
                    settings.save_route(payload['changes'])
                message = '已保存并刷新小抄与路线图'
            elif action == 'save_scale':
                result['selected'] = settings.save_scale(profile,payload.get('identity'),payload['map_id'],payload['resolution'],payload['scale'])
                message = 'Scale 已保存'
            elif action == 'delete_scale':
                settings.delete_scale(profile,payload['identity'])
                message = 'Scale 记录已删除'
            elif action == 'clear_cache':
                backend.clear_recognition_cache()
                result['cache'] = cache_stats(backend.project_config.root_dir)
                message = backend.status_var.get()
            elif action == 'cache_stats':
                # File enumeration does not touch Tk. Poll completion on Tk's thread.
                import threading
                from queue import Queue
                queue = Queue()
                def scan():
                    try: queue.put((True, cache_stats(backend.project_config.root_dir)))
                    except Exception as exc: queue.put((False,str(exc)))
                threading.Thread(target=scan,daemon=True,name='settings-cache-stats').start()
                def completed():
                    if queue.empty():
                        backend.after(100,completed)
                        return
                    ok,data=queue.get()
                    connection.send(('settings_result',dict(request_id=request_id,action=action,ok=ok,data={'cache':data} if ok else {},message='' if ok else data)))
                backend.after(100,completed)
                return
            else: raise ValueError('未知设置命令')
            if action not in ('validate','cache_stats','clear_cache','scale_catalog','scale_preview'):
                result['settings'] = settings.snapshot(profile)
            connection.send(('settings_result',dict(request_id=request_id,action=action,ok=True,data=result,message=message)))
        except Exception as exc:
            from ..runtime_diagnostics import diagnostic_event
            diagnostic_event('qt_settings_command_failed',command=action,exception=repr(exc))
            logging.exception('Settings command failed: %s',action)
            connection.send(('settings_result',dict(request_id=request_id,action=action,ok=False,data={},message=str(exc))))

    def publish_now() -> None:
        nonlocal last_key, last_hud_revision
        state = snapshot(backend)
        key = tuple(getattr(state, f.name) for f in fields(state) if f.name not in {"recognition_roi", "alignment_roi", "joint_image"}) + (
            id(state.recognition_roi), id(state.alignment_roi), id(state.joint_image),
        )
        if key != last_key:
            connection.send(("state", state))
            last_key = key
        hud = getattr(backend.cheatsheet, 'state', None)
        if hud is not None and hud.revision != last_hud_revision:
            connection.send(('hud_state', hud))
            last_hud_revision = hud.revision

    backend._presentation_state_hook = publish_now
    backend._phosphorosis_display_receipt = lambda observation_id: connection.send(
        ('phosphorosis_display_receipt', observation_id))
    backend._qt_open_settings_hook = lambda section: connection.send(('open_settings', section))

    def tick() -> None:
        nonlocal last_key
        try:
            while connection.poll():
                name, args = connection.recv()
                if name == 'phosphorosis_hud_displayed':
                    backend._phosphorosis.hud_displayed(*args)
                    continue
                callback = settings_request if name == 'settings_request' else getattr(commands, name, None)
                if callable(callback):
                    callback(*args)
                    if name == "shutdown":
                        return
                else:
                    logging.error("Unknown Qt command: %s", name)
            while True:
                try:payload=notices.get_nowait()
                except Empty:break
                connection.send(('notice',payload))
            publish_now()
        except (EOFError, BrokenPipeError, OSError):
            try:
                if backend.winfo_exists():
                    backend._shutdown_application()
            except Exception:
                logging.exception("Unable to close backend after Qt disconnect")
            return
        except Exception:
            logging.exception("Qt backend bridge failed")
        if backend.winfo_exists():
            backend.after(50, tick)

    backend.after(0, tick)


def run_qt_child(connection: Connection) -> None:
    """Separate process: Qt owns this process's GUI thread."""
    import os
    import sys
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        # Qt uses Windows' unversioned ICU API. The backend's OpenCV bundle
        # carries a different icuuc.dll, so load the system shim by full path
        # before Qt imports. No OpenCV library is loaded in this GUI process.
        import ctypes
        ctypes.WinDLL(os.path.join(os.environ["SystemRoot"], "System32", "icuuc.dll"))
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QFont, QFontDatabase, QIcon
    from PySide6.QtWidgets import QApplication
    from ..presentation.qt.main_window import MainWindow

    app = QApplication(sys.argv)
    from ..distribution import runtime_root
    app.setWindowIcon(QIcon(str(runtime_root() / "assets/ui/app_icon.ico")))
    # Qt's bundled offscreen and some Windows installs do not enumerate CJK
    # system families until a font file is registered explicitly.
    font_id = QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    families = QFontDatabase.applicationFontFamilies(font_id)
    if families:
        app.setFont(QFont("Microsoft YaHei UI" if "Microsoft YaHei UI" in families else families[0], 10))
    window = MainWindow(remote=connection)
    qa_size = os.environ.get("MAP_IDENTIFIER_QT_QA_SIZE", "")
    if "x" in qa_size:
        width, height = qa_size.lower().split("x", 1)
        window.resize(int(width), int(height))
    window.show()
    qa_update = os.environ.get("MAP_IDENTIFIER_QT_QA_UPDATE")
    if qa_update:
        update = window.update_window
        def update_ready(result):
            if update.envelope:
                if screenshot_path:
                    QTimer.singleShot(200, lambda: update.grab().save(screenshot_path))
                if qa_update == "install":
                    QTimer.singleShot(700, update.download)
        update.events.result.connect(update_ready)
        QTimer.singleShot(400, lambda: update.check(True))
    qa_settings = os.environ.get("MAP_IDENTIFIER_QT_QA_SETTINGS")
    if qa_settings:
        QTimer.singleShot(400, lambda: window.open_settings(qa_settings))
    screenshot_path = os.environ.get("MAP_IDENTIFIER_QT_QA_SCREENSHOT")
    if screenshot_path and not qa_update:
        QTimer.singleShot(2500 if qa_settings else 1800, lambda: (window.settings_window if qa_settings else window).grab().save(screenshot_path))
    exit_ms = os.environ.get("MAP_IDENTIFIER_QT_QA_EXIT_MS")
    if exit_ms:
        QTimer.singleShot(max(100, int(exit_ms)), window.close)
    app.exec()
    connection.close()
