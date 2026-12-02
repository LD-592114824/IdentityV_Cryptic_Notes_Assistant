"""Tk-thread coordinator for the independent joint matcher and Qt HUD."""
from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from .phosphorosis_joint import JointMatcher, JointSession, SearchCancelled, CandidateImages, check_cancel
from .phosphorosis_templates import load_catalog

HOTKEY_DEFAULTS = {'observe': 'key:71:G', 'confirm_map': 'key:13:Enter', 'new_round': 'key:90:Z', 'cycle_sheet_floor':'F6'}
HOTKEY_LABELS = {'observe': '识别并定位', 'confirm_map': '锁定地图', 'new_round': '新的一局', 'cycle_sheet_floor':'切换小抄楼层'}


def configured_hotkeys(app):
    values = app.get('phosphorosis_hotkeys', {})
    result={key: str(values.get(key, default)) for key, default in HOTKEY_DEFAULTS.items()}
    if 'cycle_sheet_floor' not in values:
        from .sheet_floor_navigation import suggested_binding
        result['cycle_sheet_floor']=suggested_binding(result,app.get('game_map_toggle_button','right'))
    return result


def hotkey_name(backend,action):
    from .gui import hotkey_binding_display_name
    return hotkey_binding_display_name(configured_hotkeys(backend.project_config.app)[action])


def game_capture_settings(app):
    # The assistant's own title also contains 第五人格; never select it as the game.
    return {**app, 'game_window_excluded_title_fragments': [
        *app.get('game_window_excluded_title_fragments', []), '摸金助手', '摸金工具', 'SampleLabeler',
    ]}


def focus_game(app):
    import ctypes
    from ctypes import wintypes
    from .capture import _find_game_client_window
    target = _find_game_client_window(game_capture_settings(app))
    if target is None or not target.hwnd:
        raise RuntimeError('未找到游戏窗口，请先打开第五人格，再按识别并定位热键。')
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    if user32.GetForegroundWindow() != target.hwnd:
        user32.SetForegroundWindow(wintypes.HWND(target.hwnd))
    if user32.GetForegroundWindow() != target.hwnd:
        raise RuntimeError('请切回游戏窗口后按识别并定位热键。')
    return target.hwnd


def game_has_focus(hwnd):
    import ctypes
    from ctypes import wintypes
    user32=ctypes.windll.user32
    user32.GetForegroundWindow.restype=wintypes.HWND
    return bool(hwnd and user32.GetForegroundWindow()==hwnd)


class JointController:
    def __init__(self, backend):
        self.backend = backend
        self.session = JointSession()
        self.difficulty = 'difficulty'
        self.busy = False
        self.phase = 'idle'
        self.message = '打开地图后开始观察；地图由你确认。'
        self.roi = None
        self.preview = None
        self.hud_image = None
        self._base_images = None
        self._display_notice = ''
        self.screen_roi = None
        self.map_open = False
        self._closed = False
        self._cancel = threading.Event()
        self._queue = queue.Queue()
        self._matcher = ThreadPoolExecutor(max_workers=1, thread_name_prefix='phosphorosis-match')
        self._player_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='phosphorosis-players')
        self._player_key = None
        self._player_future = None
        self._players = []
        self._player_error = ''
        self._choosing = False
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='phosphorosis-save')
        self._round_id = uuid4().hex
        self._alignment_epoch = 0
        self._outstanding = 0
        self._poll_scheduled = False
        self._awaiting_display = {}
        self._engines = {}
        self._keys_down = {}
        self._close_signal = threading.Event()
        self._progress_events = queue.SimpleQueue()
        self._progress = None
        self._capture_receipt = None
        self._game_hwnd = None
        self._first_zoom_pending = True
        self.catalog = None
        self.floor_reading = None
        self.canvas_scale = 1.0
        from .ui_wakeup import make_ui_wakeup
        self._notification_scheduled = False
        self._wakeup = make_ui_wakeup(backend, self._completion_notified)

    @property
    def active(self):
        return getattr(self.backend, '_qt_preview_game_mode', 'misfortune') == 'phosphorosis'

    def select_difficulty(self, difficulty):
        if difficulty not in ('difficulty','nightmare'):
            raise ValueError('未知磷光症难度')
        if difficulty != self.difficulty or self.catalog is None:
            catalog = load_catalog(self.backend.project_config.root_dir, difficulty)
            self.new_round(show=False)
            self.catalog = catalog
            self.difficulty = difficulty

    def cancel(self):
        self._progress = None
        self._capture_receipt = None
        self._reset_players()
        self._choosing = False
        was_busy=self.busy
        if was_busy:
            # An interrupted observation must not seed the next request. Normal
            # map closing / the next G still retains the last completed anchor.
            self._alignment_epoch += 1
        self._cancel.set()
        self.session.generation += 1
        self.busy = False
        self.backend.route_overlay.hide()
        if was_busy:
            self.phase='confirmed' if self.session.locked_map else 'provisional' if self.session.best else 'idle'
            self.message='当前观察已取消；可重新识别并定位。'

    def leave(self):
        self.cancel()
        self.map_open = False
        self.phase = 'confirmed' if self.session.locked_map else 'provisional' if self.session.best else 'idle'
        self.backend.cheatsheet.hide()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._wakeup is not None:
            self._wakeup.close()
        self.cancel()
        self._matcher.shutdown(wait=True)
        self._player_worker.shutdown(wait=True, cancel_futures=True)
        self.drain()  # Archive even completions for which the UI timer never ran.
        for observation_id in tuple(self._awaiting_display):
            self.hud_displayed(observation_id)
        self._writer.shutdown(wait=True)

    def new_round(self, show=True):
        self.cancel()
        self.session.reset()
        self._round_id = uuid4().hex
        self._first_zoom_pending = True
        self._close_signal = threading.Event()
        self.phase = 'idle'
        self.roi = self.preview = self.hud_image = None
        self._base_images=None
        self._display_notice=''
        for method in ('clear_click_handler','clear_temporary_size','expand_on_next_show'):
            reset=getattr(self.backend.cheatsheet,method,None)
            if callable(reset):reset()
        self.screen_roi = None
        self.floor_reading = None
        self.message = '请在 -1 楼识别并定位，首次观察会先将地图缩到最小。'
        if show and self.active:
            self.backend.cheatsheet.show_message(self.message,title='磷光症 · 新的一局')

    def confirm_token(self):
        best=self.session.best
        return f'{self.session.generation}:{self.session.observation.frame_hash}:{best.template.key}' if best else None

    def confirm(self, token=None, map_id=None):
        if not self.active or self.busy or self.backend._program_paused or self.session.locked_map:
            return
        if token is not None and token!=self.confirm_token():return
        selected_images=None
        if map_id is not None:
            if self.catalog is None or map_id not in self.catalog.map_ids:return
            obs=self.session.observation
            chosen=next((c for c in obs.candidates if c.template.map_id==map_id),None) if obs else None
            if chosen is None:
                if not self.session.confirm(map_id,available_maps=self.catalog.map_ids):return
                self._reset_players()
                self.preview = self.hud_image = self._base_images = None
                self.backend.route_overlay.hide()
                self.phase='confirmed'
                self.message=f'已锁定地图 {map_id} · 按 {hotkey_name(self.backend,"observe")} 获取该图的贴合位置'
                self.present_hud()
                return
            if chosen is not self.session.best and self.roi is not None:
                selected_images=CandidateImages(chosen,self.roi.shape)
        elif self.session.best is None:
            self.show_choices(token)
            return
        if self.session.confirm(map_id):
            self.phase = 'confirmed'
            self.message = f'已确定地图 {self.session.locked_map} · {self.session.best.template.floor_label}'
            if self.session.observation.warning:
                self.message += ' · 请留意当前贴合位置'
            if selected_images is not None:self._base_images=selected_images
            self.refresh_display()

    def _reset_players(self):
        if self._player_future is not None:
            self._player_future.cancel()
        self._player_future = None
        self._player_key = None
        self._players = []
        self._player_error = ''

    def _start_players(self, key, best):
        engine = self._engines.get(self.difficulty)
        if engine is None or self.roi is None or self._player_key == key:
            return
        report = engine.last_details.get('shared_results', {}).get(best.template.key)
        if report is None:
            return
        self._player_key = key
        self._player_future = self._player_worker.submit(
            engine.players_after_alignment, self.roi, best, report, self.canvas_scale,
            self.floor_reading.excluded_rect if self.floor_reading else None)
        self._player_future.add_done_callback(lambda _future: self._notify_completion())
        self._schedule_drain()

    def _poll_players(self):
        future = self._player_future
        if future is None or not future.done():
            return
        self._player_future = None
        if self._closed or not self.active or self._player_key != self.confirm_token():
            return
        try:
            self._players = future.result()
        except Exception as exc:
            from .runtime_diagnostics import diagnostic_event
            diagnostic_event('phosphorosis_player_detection_failed', error=str(exc))
            self._player_error = '玩家色标识别失败'
        if self._players or self._player_error:
            self.refresh_display(players_only=True)

    def refresh_display(self, *, players_only=False):
        if not self.active or self._closed or self.busy:return
        if self._base_images is not None and self.session.best is not None:
            from .phosphorosis_routes import _mark_players, display_images
            key = self.confirm_token()
            if self._player_key is not None and self._player_key != key:
                self._reset_players()
            try:
                sheet,overlay,notice=display_images(self.backend.project_config.root_dir,self.catalog,
                    self.session.best,self._base_images,self.backend.project_config.app, self._players,
                    render_overlay=not players_only)
            except (OSError,ValueError,KeyError):
                sheet=self._base_images[0]
                overlay=None if players_only else self._base_images[1]
                sheet = _mark_players(sheet, self._players, self.backend.project_config.app)
                notice='显示素材不可用，已显示当前层干净底图'
            self.hud_image=self.preview=sheet
            self._display_notice=' · '.join(v for v in (notice,self._player_error) if v)
            if not players_only and self.map_open and self.screen_roi:
                if self.backend.project_config.app.get('route_overlay_enabled',True):
                    if self.floor_reading:
                        x,y,w,h=self.floor_reading.excluded_rect
                        overlay[y:y+h,x:x+w]=0
                    self.backend.route_overlay.show_image(overlay,self.screen_roi)
                # The winning pose has been applied and the visible overlay submitted.
                self._start_players(key, self.session.best)
        if not players_only or not self._choosing:
            self.present_hud()

    def show_choices(self, token):
        if self.busy or self.session.locked_map or token!=self.confirm_token() or not self.active:return
        from .phosphorosis_routes import candidate_sheet
        if self.catalog is None:return
        generation=self.session.generation
        def current():
            return self.active and not self.busy and not self.session.locked_map and self.session.generation==generation and token==self.confirm_token()
        obs=self.session.observation
        sheet,regions=candidate_sheet(obs.candidates if obs else (),self.catalog)
        self._choosing = True
        self.backend.cheatsheet.show_manual_maps(sheet,regions,
            lambda mid:self.confirm(token,mid) if current() else None,
            lambda:self.present_hud() if current() else None)

    def observe(self):
        if not self.active or self._closed or self.backend._program_paused:
            return
        if self.busy:
            return
        if self.catalog is None:
            self.select_difficulty(self.difficulty)
        self.cancel()
        self._cancel = threading.Event()
        self._close_signal = threading.Event()
        self.floor_reading = None
        self.busy = True
        self.phase = 'searching'
        # Do not label a previous G's screenshot as the current capture if
        # opening the map or capturing the new ROI fails.
        self.roi = None
        self.message = '正在比对已确定地图的四个楼层…' if self.session.locked_map else '正在联合比对全部地图与楼层…'
        generation = self.session.generation
        self.backend.cheatsheet.hide()  # Never capture our own template sheet.
        replay = callable(getattr(self.backend,'_replay_alignment_roi_provider',None))
        try:
            if not replay:
                self._game_hwnd = focus_game(self.backend.project_config.app)
                self.backend._send_game_map_toggle()
            self.map_open = True
            if not replay:
                self._monitor_close_input()
            if self.session.locked_map is None and getattr(self.catalog,'map_ids',()):
                self._show_progress(0,len(self.catalog.map_ids))
        except Exception as exc:
            self._failed(str(exc))
            return
        def capture_roi():
            if generation != self.session.generation or not self.active or self._closed:
                return
            if self._consume_close():
                return
            try:
                if not replay and not game_has_focus(self._game_hwnd):
                    raise RuntimeError('游戏已失去焦点，请切回游戏重新观察。')
                roi, screen_roi = self._capture_roi()
                self.roi = roi.copy()
                self.screen_roi = screen_roi
                self._start_worker(generation, self.roi, self._cancel)
            except Exception as exc:
                self._failed(f'截图失败：{exc}')
        def capture():
            if generation != self.session.generation or self._closed or not self.busy:return
            if self._progress is None or replay:
                capture_roi()
                return
            # Hide the progress HUD before taking a real screen capture, even
            # if the user positioned their sheet over the map. Qt is a separate process.
            self.backend.cheatsheet.hide()
            self._progress = None
            try:
                request = getattr(self.backend,'_phosphorosis_display_receipt',None)
                if request is not None:
                    key = uuid4().hex
                    self._capture_receipt = (key,capture_roi)
                    self.backend._presentation_state_hook()
                    request(key)
                else:
                    flush = getattr(self.backend,'update_idletasks',None)
                    if callable(flush):flush()
                    capture_roi()
            except (EOFError,OSError) as exc:
                self._capture_receipt = None
                self._failed(f'小抄隐藏失败：{exc}')
        delay = 0 if replay else max(0,int(self.backend.project_config.app.get('game_map_open_stable_delay_ms',25)))
        if replay or not self._first_zoom_pending:
            self.backend.after(delay,capture)
        else:
            steps=max(1,int(self.backend.project_config.app.get('game_map_first_location_zoom_out_steps',6)))
            self.backend.after(delay,lambda:self._zoom_first_view(generation,steps,capture))

    def _zoom_first_view(self, generation, remaining, capture):
        if (generation!=self.session.generation or self._closed or not self.active
                or not self.map_open or not self.busy or self._consume_close()):
            return
        try:
            if self.backend._program_paused or not game_has_focus(self._game_hwnd):
                raise RuntimeError(f'请切回游戏并再次按 {hotkey_name(self.backend,"observe")}')
            self.message='正在将本局地图缩到最小…'
            self.backend._send_game_map_zoom_out_step()
        except Exception as exc:
            self._failed(f'首轮地图缩放未完成：{exc}')
            return
        app=self.backend.project_config.app
        if remaining>1:
            delay=max(0,int(app.get('game_map_first_location_zoom_interval_ms',5)))
            self.backend.after(delay,lambda:self._zoom_first_view(generation,remaining-1,capture))
        else:
            self._first_zoom_pending=False
            self.backend.after(max(0,int(app.get('game_map_first_location_zoom_settle_delay_ms',5))),capture)

    def _monitor_close_input(self):
        # Sample after the synthetic toggle has been released. Like the legacy
        # close monitor, latch short presses even when the UI is drawing.
        signal = self._close_signal = threading.Event()
        stop = self._cancel
        read_toggle = self.backend._is_game_map_toggle_down
        read_key = self.backend._is_global_key_down
        toggle, escape = read_toggle(), read_key(0x1B)
        self._keys_down.update(toggle=toggle,escape=escape)
        def monitor():
            prev_toggle, prev_escape = toggle, escape
            while not stop.wait(.01) and not signal.is_set():
                now_toggle, now_escape = read_toggle(), read_key(0x1B)
                if (now_toggle and not prev_toggle) or (now_escape and not prev_escape):
                    signal.set()
                    self._notify_completion()
                    return
                prev_toggle, prev_escape = now_toggle, now_escape
        threading.Thread(target=monitor,daemon=True,name='phosphorosis-map-close').start()

    def _consume_close(self):
        if not self.map_open or not self._close_signal.is_set():
            return False
        self.map_open = False
        self._keys_down.update(toggle=self.backend._is_game_map_toggle_down(),escape=self.backend._is_global_key_down(0x1B))
        was_busy = self.busy
        if was_busy:
            self.cancel()
        else:
            self.backend.route_overlay.hide()
        self.phase = 'confirmed' if self.session.locked_map else 'provisional' if self.session.best else 'idle'
        if was_busy:self.present_hud()
        return True

    def _capture_roi(self):
        provider = getattr(self.backend,'_replay_alignment_roi_provider',None)
        if callable(provider):
            self.floor_reading = None  # Geometry-only replay images contain no game UI.
            self.canvas_scale = float(getattr(self.backend,'_replay_alignment_canvas_scale',1.0))
            roi = provider()
            if getattr(self.backend, '_replay_alignment_game_view', False):
                from .phosphorosis_floor import read_floor_tabs
                self.floor_reading = read_floor_tabs(roi)
            origin = getattr(self.backend,'_replay_alignment_screen_origin_provider',lambda:(0,0))()
            return roi,(int(origin[0]),int(origin[1]),roi.shape[1],roi.shape[0])
        from .location_capture import capture_location_roi
        app = game_capture_settings(self.backend.project_config.app)
        capture_key=str(app.get('alignment_screen_capture_roi_key','alignment_screen_capture_roi'))
        map_key=str(app.get('alignment_map_roi_key','alignment_map_roi'))
        capture,roi,local = capture_location_roi(app,
            capture_key=capture_key, map_roi_key=map_key,message='磷光症地图观察')
        from .phosphorosis_floor import read_floor_tabs
        cx,cy,_,_=app[capture_key]
        mx,my,mw,mh=app[map_key]
        self.floor_reading=read_floor_tabs(roi,reference_map_roi=(cx+mx,cy+my,mw,mh),
            reference_size=capture.reference_size or (2560,1440),
            minimum_margin=float(app.get('map_floor_detection_minimum_margin',12.0)))
        x,y,w,h = local
        from .capture import reference_canvas_transform, primary_screen_bounds
        target_size = capture.target_size or primary_screen_bounds()[2:]
        self.canvas_scale = reference_canvas_transform(reference_size=(2560,1440),target_size=target_size)[0]
        return roi,(capture.roi[0]+x,capture.roi[1]+y,w,h)

    def _start_worker(self, generation, roi, cancel):
        self.roi = roi
        difficulty, locked_map = self.difficulty, self.session.locked_map
        reading = self.floor_reading
        floor_hint = reading.game_floor if reading else None
        canvas_scale = self.canvas_scale
        alignment_session = f'{self._round_id}:{self._alignment_epoch}'
        trace_metadata = dict(difficulty=difficulty, round_id=self._round_id, generation=generation, locked_map=locked_map,
                              floor=floor_hint, canvas_scale=canvas_scale,
                              screen_roi=list(self.screen_roi) if self.screen_roi else None,
                              floor_detection=reading.details if reading else {})
        save_capture = bool(self.backend.project_config.app.get('semantic_cv_development_roi_capture_enabled', False))
        match_roi = roi.copy()
        if reading:
            x,y,w,h=reading.excluded_rect
            match_roi[y:y+h,x:x+w]=0  # Tabs are UI, never map-geometry evidence.
        from .phosphorosis_diagnostics import ObservationTrace
        trace = ObservationTrace(self.backend.project_config.root_dir, save_capture, roi, **trace_metadata)
        total = len(getattr(self.catalog, 'map_ids', ()))
        progress = None
        if locked_map is None and total:
            # The HUD must not contaminate the game ROI. Show the first frame
            # immediately after capture, before any NCC or candidate matching.
            self._show_progress(0,total)
            def progress(done,count):
                self._progress_events.put((generation,done,count))
                self._notify_completion()

        def worker():
            engine = result = None
            images = (None, None)
            error = None
            try:
                check_cancel(cancel)
                if difficulty not in self._engines:
                    self._engines[difficulty] = JointMatcher(self.backend.project_config.root_dir, difficulty,
                                                             cancel=cancel, app=self.backend.project_config.app)
                engine = self._engines[difficulty]
                # A failure before segmentation must not inherit the previous G's diagnostics.
                engine.last_preprocess = None
                engine.last_details = {}
                game_view = bool(getattr(self.backend, '_replay_alignment_game_view',
                                 not callable(getattr(self.backend, '_replay_alignment_roi_provider', None))))
                result = engine.match(match_roi, locked_map=locked_map, cancel=cancel, floor_hint=floor_hint,
                                      canvas_scale=canvas_scale, game_view=game_view, session_key=alignment_session,
                                      **({'progress':progress} if progress else {}))
                check_cancel(cancel)
                if result.candidates and not result.reason:
                    images = CandidateImages(result.candidates[0], roi.shape)
                check_cancel(cancel)
            except SearchCancelled:
                error = 'cancelled'
            except Exception as exc:
                error = str(exc)
            finally:
                try:
                    trace.snapshot(engine, result, error)
                except Exception as exc:
                    trace.metadata['snapshot_error'] = str(exc)
                    trace.bounds = None
                    trace.masks.clear()
                    trace.snapshot(result=result, error=error)
                self._queue.put((generation, result, images, error, trace))
                self._notify_completion()

        self._matcher.submit(worker)
        self._outstanding += 1
        self._schedule_drain()

    def _notify_completion(self):
        # Called by workers: only a nonblocking Event, never a Tk call.
        if self._wakeup is not None:
            self._wakeup.notify()

    def _completion_notified(self):
        # The virtual event is dispatched on Tk's owner thread. Defer widget
        # work until Tcl resumes its event loop, coalescing progress bursts.
        if self._closed or self._notification_scheduled:
            return
        self._notification_scheduled = True
        def ready():
            self._notification_scheduled = False
            if self._closed:
                return
            self.drain()
            publish = getattr(self.backend, '_presentation_state_hook', None)
            if callable(publish):
                publish()
        self.backend.after_idle(ready)

    def _schedule_drain(self):
        if self._poll_scheduled or self._closed:
            return
        self._poll_scheduled = True
        def poll():
            self._poll_scheduled = False
            self.drain()
        # Virtual events are the primary completion path. The slower timer is
        # only a safety net if a message cannot be posted; headless fallback stays.
        self.backend.after(250 if self._wakeup is not None else 25, poll)

    def _show_progress(self, done, total):
        from .phosphorosis_routes import _progress_art
        if self._progress == (done,total) or self.session.locked_map:return
        self._progress = (done,total)
        self.backend.cheatsheet.show_image(_progress_art(self.difficulty,done,total),'磷光症 · 地图搜索')
        publish = getattr(self.backend,'_presentation_state_hook',None)
        if callable(publish):publish()

    def _drain_progress(self):
        latest = None
        while not self._progress_events.empty():
            gen,done,total = self._progress_events.get_nowait()
            if gen == self.session.generation and self._progress is not None:
                latest = (done,total)
        if latest and self.busy and not self._closed:
            self._show_progress(*latest)

    def drain(self):
        try:
            self._consume_close()
            self._drain_progress()
            while not self._queue.empty():
                generation, result, images, error, trace = self._queue.get_nowait()
                displayed = False
                try:
                    if not self._closed and generation == self.session.generation and self.active:
                        self._drain_progress()
                        self._progress = None
                        self._show_result(generation, result, images, error)
                        publish = getattr(self.backend, '_presentation_state_hook', None)
                        if publish is not None:
                            publish()  # Send the updated HUD to Qt before dispatching disk work.
                        displayed = True
                finally:
                    if trace is not None:
                        self._outstanding -= 1
                        self._archive_after_display(trace, displayed)
        finally:
            self._poll_players()
            if self._outstanding or self._player_future is not None:
                self._schedule_drain()

    def _archive_after_display(self, trace, displayed):
        if trace.directory is None:
            return  # User builds neither copy diagnostic results nor queue disk work.
        request_receipt = getattr(self.backend, '_phosphorosis_display_receipt', None)
        if displayed and trace.directory is not None and request_receipt is not None:
            observation_id = trace.metadata['observation_id']
            self._awaiting_display[observation_id] = trace
            try:
                request_receipt(observation_id)
            except (EOFError, OSError):
                self.hud_displayed(observation_id)
            return
        try:
            if displayed and trace.directory is not None:
                paint = getattr(self.backend, 'update_idletasks', None)
                if callable(paint):
                    paint()  # Legacy Tk frontend has no Qt receipt.
        finally:
            self._writer.submit(trace.save)

    def hud_displayed(self, observation_id):
        if self._capture_receipt is not None and self._capture_receipt[0] == observation_id:
            _, capture = self._capture_receipt
            self._capture_receipt = None
            capture()
            return
        trace = self._awaiting_display.pop(observation_id, None)
        if trace is not None:
            self._writer.submit(trace.save)

    def _show_result(self, generation, result, images, error):
        if error:
            self._failed(error)
            return
        if not self.session.accept(generation, result):
            return
        self.busy = False
        try:
            self.hud_image = images[0]
        except (OSError, ValueError) as exc:
            self._failed(f'显示底图失败：{exc}')
            return
        self._base_images = images if self.hud_image is not None else None
        self._display_notice = ''
        self.preview = self.hud_image
        if self.session.best is None:
            self.phase = 'no_match'
            self.message = result.reason
            if self.floor_reading and self.floor_reading.game_floor is not None:
                self.message = f'已识别 {self.floor_reading.game_floor}楼 · '+self.message
            self.backend.route_overlay.hide()
        else:
            best = self.session.best
            self.phase = 'confirmed' if self.session.locked_map else 'provisional'
            self.message = (f'地图 {best.template.map_id} · {best.template.floor_label} · 匹配度 {best.score:.0%}'
                            + (' · 已由你确定' if self.session.locked_map else ' · 候选预览，尚未确定地图'))
            if result.warning:
                self.message += ' · ' + result.warning
        self.refresh_display()

    def _failed(self, message):
        from .runtime_diagnostics import diagnostic_event
        self._alignment_epoch += 1
        self._progress = None
        self._capture_receipt = None
        diagnostic_event('phosphorosis_observation_error', message=message, difficulty=self.difficulty)
        self.busy = False
        self.phase = 'error'
        self.message = message
        self.preview = self.hud_image = None
        self._base_images=None
        self.session.observation = None
        self.backend.route_overlay.hide()
        self.present_hud()

    def present_hud(self):
        if not self.active or self._closed:
            return
        self._choosing = False
        from .gui import hotkey_binding_display_name
        bindings = configured_hotkeys(self.backend.project_config.app)
        locked = self.session.locked_map is not None
        key = 'new_round' if locked else 'confirm_map'
        label = HOTKEY_LABELS[key]+'  '+hotkey_binding_display_name(bindings[key])
        generation=self.session.generation
        token=self.confirm_token()
        action = (lambda:self.new_round() if self.active and self.session.generation==generation else None) if locked else (lambda:self.confirm(token))
        if self.session.best and self.hud_image is not None:
            best = self.session.best
            title = f'磷光症 · {"困难" if self.difficulty=="difficulty" else "噩梦"} {best.template.map_id} · {best.template.floor_label}'
            footer = self.message
            if self._display_notice:footer+=' · '+self._display_notice
            if not locked and self.session.observation:
                top = self.session.observation.candidates[:3]
                footer = '请锁定本局地图，或手动选图。\n候选：'+' / '.join(f'{c.template.map_id} {c.score:.0%}' for c in top)+'\n'+footer
                self.backend.cheatsheet.show_image_confirmation(self.hud_image,footer,title=title,
                    yes_text=label,no_text='手动选图',on_yes=action,on_no=lambda:self.show_choices(token))
                self._enable_floor_browsing()
                return
            self.backend.cheatsheet.show_image_with_bottom_action(self.hud_image,title,button_text=label,on_click=action,footer=footer)
            self._enable_floor_browsing()
        elif locked:
            self.backend.cheatsheet.show_action_button(self.message,title='磷光症 · 已确定地图 '+self.session.locked_map,button_text=label,on_click=action)
        else:
            self.backend.cheatsheet.show_action_button(self.message+f'\n可继续按 {hotkey_name(self.backend,"observe")} 搜索，或手动锁定本局地图。',
                title='磷光症 · 尚未锁定地图',button_text='手动选图并锁定',
                on_click=lambda:self.show_choices(token) if self.session.generation==generation else None)

    def _enable_floor_browsing(self):
        browse=getattr(self.backend.cheatsheet,'enable_floor_browsing',None)
        if callable(browse) and self.session.best:
            best=self.session.best
            browse('phosphorosis',self.difficulty,best.template.map_id,str(best.template.game_floor),
                self._round_id,self.session.observation_count)

    def poll_hotkeys(self, enabled=True):
        from .gui import hotkey_binding_identity, GAME_MAP_MOUSE_VIRTUAL_KEYS
        bindings = configured_hotkeys(self.backend.project_config.app)
        for action,binding in bindings.items():
            identity = hotkey_binding_identity(binding)
            vk = GAME_MAP_MOUSE_VIRTUAL_KEYS.get(identity[1]) if identity and identity[0]=='mouse' else identity[1] if identity else None
            down = bool(vk is not None and self.backend._is_global_key_down(vk))
            edge = down and not self._keys_down.get(action,False)
            self._keys_down[action] = down
            if edge and enabled and not self.backend._program_paused:
                if action=='cycle_sheet_floor':
                    cycle=getattr(self.backend.cheatsheet,'cycle_floor',None)
                    if callable(cycle):cycle()
                else:{'observe':self.observe,'confirm_map':self.confirm,'new_round':self.new_round}[action]()
        toggle = self.backend._is_game_map_toggle_down()
        escape = self.backend._is_global_key_down(0x1B)
        closing = (toggle and not self._keys_down.get('toggle',False)) or (escape and not self._keys_down.get('escape',False))
        self._keys_down.update(toggle=toggle,escape=escape)
        if enabled and self.map_open:
            if closing:self._close_signal.set()
            self._consume_close()
        elif enabled and closing and toggle:
            self.map_open = True
            self._close_signal = threading.Event()

    def state(self):
        from .gui import hotkey_binding_display_name
        observation = self.session.observation
        best = self.session.best
        detected_floor = self.floor_reading.game_floor if self.floor_reading else None
        return dict(difficulty=self.difficulty, phase=self.phase, busy=self.busy,message=self.message,
            locked_map=self.session.locked_map, can_confirm=bool(best and not self.busy and not self.session.locked_map),
            confirm_token=self.confirm_token(),
            best_map=best.template.map_id if best else None, floor=best.template.game_floor if best else detected_floor,
            detected_floor=detected_floor,
            floor_detection=self.floor_reading.details if self.floor_reading else {},
            candidates=tuple((c.template.map_id,c.template.game_floor,c.score) for c in observation.candidates) if observation else (),
            map_count=len(self.catalog.map_ids) if self.catalog else 0, observations=self.session.observation_count,
            elapsed_ms=observation.elapsed_ms if observation else 0,
            hotkeys={k:hotkey_binding_display_name(v) for k,v in configured_hotkeys(self.backend.project_config.app).items()})


def controller(backend):
    if not hasattr(backend,'_phosphorosis'):
        backend._phosphorosis = JointController(backend)
    return backend._phosphorosis
