"""Phosphorosis uses the misfortune localizer, not a parallel CV algorithm.

Catalog selection, manual map identity, coordinate units and the locked-map
256px motion-prediction policy live here. Segmentation, cropping, edges,
template processing, pose scoring and acceptance gates remain shared.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import copy
import hashlib
import importlib
import json
import sys
import time
import types
import uuid
from threading import RLock

import cv2
import numpy as np
import yaml

from .shared_cv_options import apply_runtime_options
from .phosphorosis_scale import template_scale
from .phosphorosis_templates import NATIVE_VARIANT
from .phosphorosis_template_cache import implementation_fingerprint, template_cache_key, bundled_template_cache_key, load_or_prepare


# The shared matcher caches derived fields by template object identity. Keep
# source templates alive for the same process lifetime, exactly like its worker
# disk-template cache; otherwise reopening a controller can reuse a stale id.
_TEMPLATE_CACHE = {}
_TEMPLATE_LOCK = RLock()
ENTRANCE_SEARCH_RADIUS_PX = 48  # Pixels in the processed template, per axis.


@lru_cache(maxsize=4)
def shared_localizer(root):
    root = Path(root)
    local = next((p for p in (root/'game_map_localizer', root.parent/'game_map_localizer')
                  if (p/'localize_frame.py').is_file()), None)
    if local is None:
        raise RuntimeError('缺少共享定位组件 game_map_localizer')
    name = '_shared_game_cv_' + hashlib.sha256(str(local.resolve()).encode()).hexdigest()[:12]
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(local)]
        sys.modules[name] = package
    module = importlib.import_module(name+'.localize_frame')
    templates = importlib.import_module(name+'.src.template_preprocessor')
    return module, templates, local


class InsufficientStructure(Exception):
    pass


class SharedCVMatcher:
    def __init__(self, root, app=None):
        self.root = Path(root)
        self.localizer, self.templates, self.local_root = shared_localizer(str(root))
        if app is None:
            path = self.root/'config/config.json'
            app = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}
        self.app = app
        config_name = app.get('semantic_cv_config', 'config.yaml')
        self.config = yaml.safe_load((self.local_root/config_name).read_text(encoding='utf-8-sig'))
        apply_runtime_options(self.config, app)
        # Phosphorosis clean exports contain no fog. Keep screenshot processing
        # exactly as the shared legacy config, but never discard flat dark halls
        # from these static references (also used as the ghost's alpha mask).
        self.template_config = copy.deepcopy(self.config)
        self.template_config.setdefault('preprocess', {})['suppress_fog_like_corridor_enabled'] = False
        for profile in self.template_config.get('template_edge_profiles', {}).values():
            profile.setdefault('preprocess', {})['suppress_fog_like_corridor_enabled'] = False
        self.native_template_config = copy.deepcopy(self.template_config)
        for profile in [self.native_template_config, *self.native_template_config.get('template_edge_profiles', {}).values()]:
            profile.setdefault('preprocess', {}).update(clean_template_semantic_segmentation=True, disable_template_crop=True)
        self.prepared = {}
        self.template_cache_status = {}
        self.template_implementation = implementation_fingerprint(self.local_root)
        self.template_cache_root = self.root/'assets/modes/phosphorosis/shared_cv_cache'
        self.session_id = uuid.uuid4().hex
        self.last_lock = None
        from .phosphorosis_entrance_anchor import EntranceAnchors
        self.entrance_anchors = EntranceAnchors(root)

    def config_for_template(self, floor):
        return self.native_template_config if floor.path.parent.name == NATIVE_VARIANT else self.template_config

    def template(self, floor):
        if floor.key not in self.prepared:
            cfg = self.config_for_template(floor)
            key = template_cache_key(floor,cfg,self.template_implementation)
            with _TEMPLATE_LOCK:
                if key not in _TEMPLATE_CACHE:
                    bundled_key = bundled_template_cache_key(floor, cfg, self.template_implementation)
                    bundled_root = self.root/'assets/modes/phosphorosis/bundled_cv_cache'
                    if (bundled_root/(bundled_key+'.npz')).is_file():
                        prepared,status = load_or_prepare(floor,cfg,self.templates,bundled_root,bundled_key)
                        status = 'bundled_'+status
                    elif self.app.get('phosphorosis_disk_template_cache',True):
                        prepared,status = load_or_prepare(floor,cfg,self.templates,self.template_cache_root,key)
                    else:
                        prepared = self.templates.preprocess_template(floor.path,cfg,None)
                        status = 'disabled'
                    _TEMPLATE_CACHE[key] = replace(prepared, map_id=floor.key)
                    self.template_cache_status[floor.key] = status
                else:
                    self.template_cache_status[floor.key] = 'memory_hit'
                self.prepared[floor.key] = _TEMPLATE_CACHE[key]
        return self.prepared[floor.key]

    def match(self, owner, image, *, locked_map, cancel, floor_hint, canvas_scale,
              game_view, session_key=None, progress=None):
        from .phosphorosis_joint import Candidate, Observation, check_cancel
        from .phosphorosis_preprocess import GameObservation

        started = time.perf_counter()
        check_cancel(cancel)
        if not np.isfinite(canvas_scale) or canvas_scale <= 0:
            raise ValueError('无效的画布缩放比例')
        # The old runtime uses reference-resolution ROI pixels. Keep its pixel
        # thresholds intact; convert only the published placement and diagnostics.
        normalized = image if canvas_scale == 1 else cv2.resize(image,
            (round(image.shape[1]/canvas_scale), round(image.shape[0]/canvas_scale)))
        digest = hashlib.sha256(normalized.tobytes()).hexdigest()
        cfg = copy.deepcopy(self.config)
        cfg.update(map_roi=None, per_layout_scale_path='', fixed_scale=owner.scale_policy['scale_roi_to_template'],
                   processed_template_dir=str(self.root/'assets/modes/phosphorosis/shared_cv_cache'),
                   save_debug_images=False, save_full_debug_images=False,
                   temporal_alignment_session_key=f'{self.session_id}:{session_key}')
        # Equivalent morphology on occupied marker tiles; applies only to
        # observations. Do not alter clean-template configuration/cache identity.
        cfg.setdefault('preprocess', {})['semantic_marker_fill_tiles_enabled'] = bool(
            self.app.get('phosphorosis_tiled_marker_fill', True))
        # Synthetic template replays have no game UI. Runtime always keeps the
        # exact old-mode static exclusions (including the bottom 14 percent).
        if not game_view:
            cfg['static_ignore_rois'] = []
        if not locked_map:
            cfg['temporal_alignment_enabled'] = False
        else:
            # Locked-map tracking only. Keep the unconfirmed entrance search
            # and the old mode's predictor defaults unchanged.
            cfg.update(temporal_alignment_strategy='phase',
                       temporal_alignment_fast_prediction=True,
                       temporal_alignment_search_radius_px=48,
                       temporal_alignment_weak_search_radius_px=48)
        if self.last_lock != locked_map:
            self.localizer._TEMPORAL_ALIGNMENT_STATE.clear()
        self.last_lock = locked_map
        owner.last_preprocess = None
        owner.last_details = dict(game_view=game_view, canvas_scale=canvas_scale,
            mask_strategy='misfortune_shared',
            map_confirmed=locked_map is not None, pipeline='misfortune_localize_image',
            edge_source='hsv_v_canny', template_edge_source='hsv_v_canny',
            corridor_algorithm='misfortune', adaptive_corridor_enabled=False)
        strict_anchor = locked_map is None and game_view
        entrance_point = None
        entrance_details = dict(attempted=False, used=False, fallback=False,
            policy='entrance_local_only' if strict_anchor else 'confirmed_or_synthetic',
            skip_reason='ineligible')
        owner.last_details.update(entrance_anchor=entrance_details, shared_results={}, support_pixels=0)
        if strict_anchor:
            # No all-map global search is permitted while identity is unknown.
            # Ineligible/missing anchors stop here rather than silently widening.
            if floor_hint != -1:
                entrance_details['skip_reason'] = 'floor_without_entrance' if floor_hint is not None else 'unknown_floor'
                return Observation((),digest,(time.perf_counter()-started)*1000,
                    '尚未确定地图，请切回-1楼并显示入口后再识别' if floor_hint is not None
                    else '未能识别楼层，请切回-1楼并显示入口后再识别')
            entrance_point, entrance_details = self.entrance_anchors.detect(normalized, lambda:check_cancel(cancel))
            entrance_details.update(policy='entrance_local_only',fallback=False)
            owner.last_details['entrance_anchor'] = entrance_details
            if entrance_point is None:
                messages = dict(no_entrance='未检测到入口，请恢复常规地图缩放并让入口图标完整可见',
                    multiple_entrances='检测到多个入口候选，无法确定锚点，请调整地图视野后重试',
                    detector_unavailable='入口图标模板不可用，请检查程序资源后重试')
                return Observation((),digest,(time.perf_counter()-started)*1000,
                    messages.get(entrance_details.get('skip_reason'),'未获得有效入口坐标，请调整视野后重试'))
            cfg.update(early_structure_overlay_enabled=False,
                adaptive_scale_parallel_structure_coarse_enabled=False,
                pre_match_window_fallback_enabled=False,
                low_resolution_coarse_result_fallback_enabled=False)
        owner.last_details['entrance_anchor'] = entrance_details
        captured = None
        observation_cache = None
        observation_frame_key = None
        if locked_map is None and self.app.get('phosphorosis_reuse_observation', True):
            cache_module = importlib.import_module(self.localizer.__package__+'.src.observation_cache')
            observation_cache = cache_module.ObservationCache(shared_anchor=strict_anchor)
            # All templates in this request read the same normalized ROI.
            observation_frame_key = (digest, normalized.shape, normalized.dtype.str)

        def capture(segmentation, bounds):
            nonlocal captured
            check_cancel(cancel)
            if strict_anchor and captured is not None and captured[0] is segmentation and captured[1] == bounds:
                return
            captured = segmentation, bounds
            # A blank observation has no location. This is a session-level guard,
            # not an alternative segmentation or matching score.
            if not cv2.countNonZero(segmentation.map_mask) or not cv2.countNonZero(segmentation.edge_mask):
                raise InsufficientStructure()

        def publish_capture():
            if captured is None:
                return
            seg, (x,y,w,h) = captured
            px,py = round(x*canvas_scale), round(y*canvas_scale)
            ex,ey = min(image.shape[1],round((x+w)*canvas_scale)), min(image.shape[0],round((y+h)*canvas_scale))
            size = (ex-px,ey-py)
            masks = [cv2.resize(m,size,interpolation=cv2.INTER_NEAREST)
                     for m in (seg.room_mask,seg.corridor_mask,seg.edge_mask)]
            bounds = (px,py,*size)
            owner.last_details.update(match_bounds=list(bounds),
                support_pixels=int(cv2.countNonZero(masks[0]|masks[1])),
                reference_crop=[x,y,w,h], corridor_after=int(cv2.countNonZero(masks[1])))
            owner.last_preprocess = GameObservation(*masks,bounds,dict(owner.last_details))

        by_map = {}
        reports = {}
        windows = {}
        skipped_templates = []
        published_segmentation = None
        def search_floors():
            floors = [f for f in owner.catalog.floors if (locked_map is None or f.map_id == locked_map)
                      and (floor_hint is None or f.game_floor == floor_hint)]
            for done, floor in enumerate(floors, 1):
                yield floor
                if strict_anchor and progress is not None:
                    progress(done, len(floors))

        for floor in search_floors():
            check_cancel(cancel)
            cfg['fixed_scale'] = template_scale(owner.scale_policy, floor)
            if locked_map and floor.path.parent.name == NATIVE_VARIANT:
                # The observation retains a margin around discovered rooms. On
                # transparent exports it can extend outside the template crop.
                # Pad only the search raster; the published origin stays native.
                margin = cfg.get('preprocess', {}).get('crop_padding', 16)
                cfg['candidate_border_padding'] = max(int(cfg.get('candidate_border_padding', 0)),
                    int(np.ceil(margin * cfg['fixed_scale'])) + 2)
            anchor = None
            if entrance_point is not None:
                target = self.entrance_anchors.template_point(floor)
                if target is not None:
                    anchor = dict(roi_point=entrance_point, template_point=target, radius_px=ENTRANCE_SEARCH_RADIUS_PX,
                                  preserve_window_at_template_boundary=True)
                    entrance_details['used'] = True
            if strict_anchor and anchor is None:
                skipped_templates.append(floor.key)
                continue
            template = self.template(floor)
            try:
                result = self.localizer.localize_image('config.yaml','',floor.key,
                    config_data=cfg, image_data=normalized, template_data=template,
                    write_result=False, emit_console=False, detect_players=False,
                    observation_callback=capture, cancel_callback=lambda:check_cancel(cancel),
                    observation_cache=observation_cache, observation_frame_key=observation_frame_key,
                    **({'translation_anchor':anchor} if anchor is not None else {}))
            except InsufficientStructure:
                self.localizer._TEMPORAL_ALIGNMENT_STATE.clear()
                publish_capture()
                return Observation((),digest,(time.perf_counter()-started)*1000,
                                   '尚未获得可靠的地图结构，请探索出一段墙体后再识别')
            check_cancel(cancel)
            if captured is not None and (not strict_anchor or captured[0] is not published_segmentation):
                publish_capture()
                published_segmentation = captured[0]
            reports[floor.key] = result
            if anchor is not None:
                from .phosphorosis_entrance_anchor import search_window
                windows[floor.key] = search_window(anchor,result['observation_bbox'],template.crop_offset,cfg['fixed_scale'])
            if result['best_position'] is None or not result['top_k_candidates']:
                continue
            if result['best_scale'] is None or not np.isfinite([
                    result['best_scale'], *result['best_position'], result['confidence'],
                    result['top_k_candidates'][0]['score']]).all():
                continue
            scale = float(result['best_scale'])
            if abs(scale-cfg['fixed_scale']) > 1e-6:
                raise RuntimeError('共享定位器返回了非指定的磷光症 Scale')
            ox,oy = result['observation_bbox'][:2]
            bx,by = result['best_position']
            cx,cy = template.crop_offset
            candidate = Candidate(floor,float(result['top_k_candidates'][0]['score']),canvas_scale/scale,
                canvas_scale*(ox-(bx+cx)/scale),canvas_scale*(oy-(by+cy)/scale),
                owner.last_details['support_pixels'], prepared=template)
            if floor.map_id not in by_map or candidate.score > by_map[floor.map_id].score:
                by_map[floor.map_id] = candidate
        ranked = tuple(sorted(by_map.values(),key=lambda c:(-c.score,c.template.map_id)))
        owner.last_details['shared_results'] = reports
        owner.last_details['template_cache'] = dict(self.template_cache_status)
        if observation_cache is not None:
            owner.last_details['preprocess_cache'] = dict(hits=observation_cache.hits,misses=observation_cache.misses)
        reason = ''
        warning = ''
        if not ranked:
            self.localizer._TEMPORAL_ALIGNMENT_STATE.clear()
            reason = '当前可见结构不足以匹配，请探索出更多清晰房间或通道后再识别'
        else:
            cfg['fixed_scale'] = template_scale(owner.scale_policy, ranked[0].template)
            owner.last_details['rendering_scale'] = ranked[0].scale
            best = reports[ranked[0].template.key]
            # Use the old localizer's existing quality rule; no phosphorosis
            # custom correlation formula or map-identity auto-lock is involved.
            quality = types.SimpleNamespace(**{k:best[k] for k in
                ('best_position','best_scale','confidence')},
                top_k_candidates=[types.SimpleNamespace(**c) for c in best['top_k_candidates']])
            rejection = self.localizer.score_rejection_reason(quality,cfg,windows.get(ranked[0].template.key))
            owner.last_details['alignment_rejection'] = rejection
            if rejection is not None:
                if strict_anchor:
                    warning = '局部匹配可信度较低，已展示最高分结果，请继续观察后手动确定地图'
                elif locked_map is not None:
                    warning = '定位可信度较低，已展示当前最高匹配结果，仅供参考'
                else:
                    reason = '已提取地图结构，但暂未找到可靠对齐，请增加可见结构后重试'
            owner.last_details['selected_localization'] = best
            if strict_anchor and len(ranked)>1 and abs(ranked[0].score-ranked[1].score)<1e-6:
                warning = '多个地图同分，当前仅作候选预览，请继续观察后手动确定地图'
        entrance_details['windows'] = windows
        entrance_details['skipped_templates'] = skipped_templates
        if strict_anchor and not ranked:
            reason = ('当前模板缺少有效入口坐标，无法进行入口局部搜索' if not reports and skipped_templates
                      else '入口附近未得到有效对齐位置，请调整视野后重试')
        if strict_anchor and ranked and skipped_templates:
            warning += ('；' if warning else '') + f'{len(skipped_templates)}张模板缺少有效入口坐标，未参与本次搜索'
        owner.last_details['display_warning'] = warning
        return Observation(ranked if not reason else (),digest,(time.perf_counter()-started)*1000,reason,warning)
