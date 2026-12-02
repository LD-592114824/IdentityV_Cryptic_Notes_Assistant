"""Manual map selection around the shared misfortune CV localization pipeline.

No classifier, no inferred map lock, and no penalty for unexplored map regions.
Scores are geometric agreement, not calibrated probabilities of map identity.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from threading import Lock
from weakref import ref

import cv2
import numpy as np

from .phosphorosis_templates import FloorTemplate, NATIVE_VARIANT, load_catalog
from .utils import imread_unicode
from .phosphorosis_scale import load_scale_policy


class SearchCancelled(Exception):
    pass


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise SearchCancelled()


@dataclass(frozen=True)
class Candidate:
    template: FloorTemplate
    score: float
    scale: float  # full source pixels -> physical ROI pixels
    tx: float
    ty: float
    support_pixels: int
    prepared: object = field(default=None, repr=False, compare=False)

    @property
    def matrix(self):
        return np.float32([[self.scale, 0, self.tx], [0, self.scale, self.ty]])


@dataclass(frozen=True)
class Observation:
    candidates: tuple[Candidate, ...]  # best floor/pose for each map; no elimination
    frame_hash: str
    elapsed_ms: float
    reason: str = ''
    warning: str = ''  # Displayable placement; quality warning does not hide it.


class JointMatcher:
    """Manual catalog search around the shared misfortune CV localization engine."""
    def __init__(self, root: Path, difficulty: str, *, cancel=None, app=None):
        from .phosphorosis_shared_cv import SharedCVMatcher
        check_cancel(cancel)
        self.root = Path(root)
        self.scale_policy = load_scale_policy(root)
        self.catalog = load_catalog(root, difficulty)
        self.last_preprocess = None
        self.last_details = {}
        self.shared = SharedCVMatcher(root, app)

    def players_after_alignment(self, image, candidate, report, canvas_scale, excluded_rect):
        """Run the legacy player detector on its pre-crop and use the winning CV pose."""
        x, y, w, h = report['roi_pre_crop_bbox']
        if excluded_rect is not None:
            image = image.copy()
            ex, ey, ew, eh = excluded_rect
            image[ey:ey+eh, ex:ex+ew] = 0
        if canvas_scale != 1:
            image = cv2.resize(image, (round(image.shape[1]/canvas_scale), round(image.shape[0]/canvas_scale)))
        crop = image[y:y+h, x:x+w]
        localizer = self.shared.localizer
        config = self.shared.config
        detector = config.get('player_detector', {})
        if detector.get('yolo_model_path'):
            path = self.shared.local_root / detector['yolo_model_path']
            config = dict(config, player_detector=dict(detector, yolo_model_path=str(path.resolve())))
        detected = localizer.detect_player_icon(crop, config)
        pose = SimpleNamespace(best_position=report['best_position'], best_scale=report['best_scale'])
        return localizer._map_detected_players(detected, pose, report['observation_bbox_local'], candidate.prepared)

    def match(self, image, *, locked_map=None, cancel=None, floor_hint=None,
              canvas_scale=1.0, game_view=False, session_key=None, progress=None):
        check_cancel(cancel)
        if floor_hint is not None and floor_hint not in (-1,-2,-3,-4):
            raise ValueError('磷光症楼层必须是 -1 到 -4')
        if image is None or image.ndim != 3 or min(image.shape[:2]) < 24:
            raise ValueError('地图截图无效')
        return self.shared.match(self, image, locked_map=locked_map, cancel=cancel,
            floor_hint=floor_hint, canvas_scale=canvas_scale, game_view=game_view,
            session_key=session_key, progress=progress)


class JointSession:
    """The sole authority for explicit user lock and round invalidation."""
    def __init__(self):
        self.generation = 0
        self.reset()

    def reset(self):
        self.generation += 1
        self.locked_map = None
        self.observation = None
        self.observation_count = 0
        self._last_hash = None

    @property
    def best(self):
        observation = self.observation
        if observation and not observation.reason and observation.candidates:
            if self.locked_map:
                return next((c for c in observation.candidates if c.template.map_id==self.locked_map),None)
            return observation.candidates[0]
        return None

    def accept(self, generation, observation):
        if generation != self.generation:
            return False
        if self.locked_map and any(c.template.map_id != self.locked_map for c in observation.candidates):
            return False
        self.observation = observation
        if observation.frame_hash != self._last_hash:
            self.observation_count += 1
            self._last_hash = observation.frame_hash
        # Repeated observations do not multiply evidence or trigger auto-confirm.
        return True

    def confirm(self,map_id=None,*,available_maps=()):
        if self.locked_map:
            return False
        chosen=map_id or (self.best.template.map_id if self.best else None)
        if not self.observation or not any(c.template.map_id==chosen for c in self.observation.candidates):
            if chosen not in available_maps:return False
            self.observation = None
        self.locked_map = chosen
        return True


_RENDER_CACHE_LIMIT = 96 * 1024 * 1024
_render_cache = OrderedDict()
_render_cache_bytes = 0
_render_lock = Lock()


def _render_layers(path, prepared):
    global _render_cache_bytes
    stat = path.stat()
    key = (path, stat.st_mtime_ns, stat.st_size, prepared.crop_offset, id(prepared.map_mask))
    with _render_lock:
        entry = _render_cache.get(key)
        if entry is not None and entry[0]() is prepared.map_mask:
            _render_cache.move_to_end(key)
            return entry[1], entry[2]
        if path.parent.name == NATIVE_VARIANT:
            # Use the author's alpha for the ghost, including thin outlines
            # that carry no weight in the semantic matching masks.
            raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
                raise ValueError('原生底图缺少透明通道')
            image = (raw[:, :, :3].astype(np.uint16) * raw[:, :, 3:] // 255).astype(np.uint8)
            content = image
        else:
            image = imread_unicode(path)
            if image is None:
                raise ValueError('无法读取当前候选底图')
            content = _render_foreground(image, prepared)
        image.setflags(write=False)
        content.setflags(write=False)
        size = image.nbytes + (0 if content is image else content.nbytes)
        if entry is not None:
            del _render_cache[key]
            _render_cache_bytes -= entry[3]
        if size <= _RENDER_CACHE_LIMIT:
            while _render_cache_bytes + size > _RENDER_CACHE_LIMIT:
                _, evicted = _render_cache.popitem(last=False)
                _render_cache_bytes -= evicted[3]
            _render_cache[key] = (ref(prepared.map_mask), image, content, size)
            _render_cache_bytes += size
        return image, content


def _render_foreground(image, prepared):
    visible = np.zeros(image.shape[:2],np.uint8)
    x,y = prepared.crop_offset
    ph,pw = prepared.map_mask.shape
    visible[y:y+ph,x:x+pw] = prepared.map_mask
    visible = cv2.dilate(visible,np.ones((3,3),np.uint8))
    content = image.copy();content[visible==0]=0
    return content


class CandidateImages:
    """Load clean sheet/ghost only if the selected route actually needs them."""
    def __init__(self, candidate, roi_shape):
        self.candidate = candidate
        self.roi_shape = roi_shape
        self._layers = None
        self._sheet = self._overlay = None

    def __getitem__(self, index):
        if index not in (0, 1):
            raise IndexError(index)
        if self._layers is None:
            candidate = self.candidate
            prepared = candidate.prepared
            if prepared is None:
                from .phosphorosis_shared_cv import SharedCVMatcher
                root = next(p for p in candidate.template.path.parents
                            if (p/'assets/modes/phosphorosis').is_dir())
                prepared = SharedCVMatcher(root).template(candidate.template)
            self._layers = _render_layers(candidate.template.path, prepared)
        if index == 0:
            if self._sheet is None:
                self._sheet = self._layers[0].copy()
            return self._sheet
        if self._overlay is None:
            h, w = self.roi_shape[:2]
            self._overlay = cv2.warpAffine(self._layers[1], self.candidate.matrix, (w,h), flags=cv2.INTER_LINEAR)
        return self._overlay


def render_candidate(candidate, roi_shape):
    """Return BGR HUD image and black-key BGR overlay in physical ROI coordinates."""
    prepared = candidate.prepared
    if prepared is None:
        from .phosphorosis_shared_cv import SharedCVMatcher
        root = next(p for p in candidate.template.path.parents
                    if (p/'assets/modes/phosphorosis').is_dir())
        prepared = SharedCVMatcher(root).template(candidate.template)
    image, content = _render_layers(candidate.template.path, prepared)
    h,w = roi_shape[:2]
    overlay = cv2.warpAffine(content,candidate.matrix,(w,h),flags=cv2.INTER_LINEAR)
    return image.copy(),overlay
