"""Historical phosphorosis preprocessing for offline experiment reproduction.

Not used by G or either map-confirmation state since 2026-11-06. Runtime uses
phosphorosis_shared_cv and the full misfortune localize_image entry instead.

The localizer is loaded under its own package name: both projects have a `src`
package, and modifying sys.path or replacing sys.modules['src'] is unsafe.
Clean template replays deliberately do not use this screenshot-only pipeline.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml


@lru_cache(maxsize=4)
def localizer_modules(root):
    root = Path(root)
    local = next((p for p in (root / 'game_map_localizer', root.parent / 'game_map_localizer')
                  if (p / 'src/color_segmenter.py').is_file()), None)
    if local is None:
        raise RuntimeError('缺少地图预处理组件 game_map_localizer')
    name = '_phosphorosis_cv_' + hashlib.sha256(str(local.resolve()).encode()).hexdigest()[:12]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, local / 'src/__init__.py',
                                                     submodule_search_locations=[str(local / 'src')])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return (importlib.import_module(name + '.color_segmenter'),
            importlib.import_module(name + '.roi_extractor').component_content_bbox,
            importlib.import_module(name + '.ignore_regions').build_static_ignore_mask,
            local)


def lightweight_bbox(image, ignore, prep, component_bbox):
    """Same edge/component pre-crop as localize_frame._lightweight_roi_pre_crop_bbox."""
    full = (0, 0, image.shape[1], image.shape[0])
    if not prep.get('lightweight_roi_pre_crop_enabled', True):
        return full
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    mask = cv2.Canny(gray, int(prep.get('lightweight_roi_pre_crop_canny1', 30)),
                     int(prep.get('lightweight_roi_pre_crop_canny2', 80)))
    mask &= cv2.bitwise_not(ignore)
    for key, default, operation, shape in (
        ('dilate', 7, cv2.MORPH_DILATE, cv2.MORPH_RECT),
        ('open', 3, cv2.MORPH_OPEN, cv2.MORPH_ELLIPSE),
        ('close', 7, cv2.MORPH_CLOSE, cv2.MORPH_RECT),
    ):
        size = max(1, int(prep.get('lightweight_roi_pre_crop_' + key + '_kernel', default))) | 1
        mask = cv2.morphologyEx(mask, operation, cv2.getStructuringElement(shape, (size, size)))
    box = component_bbox(mask, padding=int(prep.get('lightweight_roi_pre_crop_padding', 80)),
                         min_area=int(prep.get('lightweight_roi_pre_crop_min_area', 20)),
                         keep_area_ratio=float(prep.get('lightweight_roi_pre_crop_keep_area_ratio', .02)),
                         max_components=int(prep.get('lightweight_roi_pre_crop_max_components', 16)))
    if box[2] * box[3] < image.shape[0] * image.shape[1] * float(prep.get('lightweight_roi_pre_crop_min_area_ratio', .04)):
        return full
    return box


def reject_corridor_fog(image, corridor, room, rendering_scale):
    """Promote only narrow, observed-wall-supported portions of blue-gray regions.

    Width is a generous 60-template-pixel prior, not a map-specific mask. Opposite
    wall evidence preserves genuine bends attached to a broad unexplored region.
    Pixels can only be removed from the incoming corridor evidence, never added.
    """
    width = 60 * rendering_scale
    dist = cv2.distanceTransform(corridor, cv2.DIST_L2, 5)
    wide = (dist > width * .70).astype(np.uint8) * 255
    radius = max(1, round(width * .70))
    wide = cv2.dilate(wide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2))
    narrow = corridor & cv2.bitwise_not(wide)
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 35, 85)
    border = cv2.morphologyEx(corridor, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    wall = edges & border
    distance = cv2.distanceTransform(255 - wall, cv2.DIST_L2, 5)
    cleaned = np.where((narrow > 0) & (distance <= width * .65), 255, 0).astype(np.uint8)
    wall_all = cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0
    hh, ww = wall_all.shape

    def ray(dx, dy):
        result = np.full((hh, ww), 1000., np.float32)
        length = (dx * dx + dy * dy) ** .5
        for step in range(1, int(width * 1.25 / length) + 1):
            sx, sy = dx * step, dy * step
            x0, x1 = max(0, -sx), min(ww, ww - sx)
            y0, y1 = max(0, -sy), min(hh, hh - sy)
            if x1 <= x0 or y1 <= y0:
                continue
            target = result[y0:y1, x0:x1]
            hit = wall_all[y0+sy:y1+sy, x0+sx:x1+sx]
            target[(target == 1000) & hit] = step * length
        return result

    paired = np.zeros((hh, ww), bool)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        total = ray(dx, dy) + ray(-dx, -dy)
        paired |= (total >= width * .60) & (total <= width * 1.25)
    paired = cv2.dilate(paired.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    cleaned |= corridor & paired
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) & corridor
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
    room_distance = cv2.distanceTransform(255 - room, cv2.DIST_L2, 5)
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        x, y, w, h = stats[label, :4]
        region = np.s_[y:y+h, x:x+w]
        component = labels[region] == label
        glyph = area < width * width * .35 and float(room_distance[region][component].min()) > width * .35
        if area < 80 or glyph:
            cleaned[region][component] = 0
    return cleaned


@dataclass
class GameObservation:
    room: np.ndarray
    corridor: np.ndarray
    edges: np.ndarray
    bounds: tuple[int, int, int, int]
    details: dict
    strong_corridor: np.ndarray | None = None
    weak_corridor: np.ndarray | None = None


class GamePreprocessor:
    def __init__(self, root):
        self.segmenter, self.bbox, self.static_mask, local = localizer_modules(str(root))
        self.config = yaml.safe_load((local / 'config.yaml').read_text(encoding='utf-8-sig'))
        # Preserve the original phosphorosis corridor color range. Reusing the
        # localizer's crop pipeline must not silently narrow the accepted colors.
        # Keep this override local; the older mode owns the shared YAML settings.
        self.config.setdefault('colors', {})['corridor_hsv'] = [[94, 8, 50, 132, 130, 215]]
        app_path = Path(root) / 'config/config.json'
        app = json.loads(app_path.read_text(encoding='utf-8-sig')) if app_path.exists() else {}
        for key in ('roi_pre_crop_resegment_enabled', 'lightweight_roi_pre_crop_enabled'):
            if 'semantic_cv_' + key in app:
                self.config.setdefault('preprocess', {})[key] = app['semantic_cv_' + key]

    def process(self, original, canvas_scale, rendering_scale, *, adaptive=False, cancel=None):
        # Evaluate morphology in reference pixels so 1080p/1440p behave equally.
        source_shape = original.shape[:2]
        size = (round(original.shape[1] / canvas_scale), round(original.shape[0] / canvas_scale))
        image = original.copy() if canvas_scale == 1 else cv2.resize(original, size, interpolation=cv2.INTER_LINEAR)
        seg, cfg = self.segmenter, self.config
        prep = cfg.get('preprocess', {})
        static = self.static_mask(image.shape, cfg)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        player = seg.fast_player_marker_ignore_mask(image, cfg, hsv=hsv)
        door = seg.fast_yellow_door_ignore_mask(image, cfg, hsv=hsv)
        seeds = []
        chest = seg.fast_monster_chest_ignore_mask(image, cfg, hsv=hsv, gold_seed_candidates=seeds)
        icons = player | door | chest
        ignore = static | icons
        lx, ly, lw, lh = lightweight_bbox(image, ignore, prep, self.bbox)
        region = np.s_[ly:ly+lh, lx:lx+lw]
        image, hsv, player, chest, icons, static, ignore = [a[region].copy() for a in (image, hsv, player, chest, icons, static, ignore)]
        seeds = [(x-lx, y-ly, w, h) for x, y, w, h in seeds if x >= lx and y >= ly and x+w <= lx+lw and y+h <= ly+lh]
        edge_ignore = seg.build_edge_only_icon_ignore_mask(image, cfg, hsv=hsv, player_marker_mask=player,
                                                           chest_icon_mask=chest, gold_seed_candidates=seeds)

        def segment():
            return seg.segment_map(image, cfg, ignore_mask=ignore, semantic_fill_mask=icons,
                                   infer_known_background=False, structure_only=False, include_stairs=False,
                                   exclude_unknown_edges=True, hsv=hsv, icon_ignore_mask=icons,
                                   edge_only_ignore_mask=edge_ignore)

        masks = segment()
        px, py, pw, ph = self.bbox(masks.map_mask, padding=int(prep.get('roi_pre_crop_padding', 16)),
                                  min_area=int(prep.get('roi_pre_crop_min_area', 300)),
                                  keep_area_ratio=float(prep.get('roi_pre_crop_keep_area_ratio', .08)))
        region = np.s_[py:py+ph, px:px+pw]
        image, hsv, icons, static, ignore, edge_ignore = [a[region].copy() for a in (image, hsv, icons, static, ignore, edge_ignore)]
        if prep.get('roi_pre_crop_resegment_enabled', False):
            masks = segment()
            room, corridor, map_mask, unknown_ignore = masks.room_mask, masks.corridor_mask, masks.map_mask, masks.ignore_mask
        else:
            room, corridor, map_mask, unknown_ignore = [a[region].copy() for a in (masks.room_mask, masks.corridor_mask, masks.map_mask, masks.ignore_mask)]
        # Sparse teammate icons use the same color/geometry rules as the old CV path.
        count = len([v for v in cv2.connectedComponentsWithStats(map_mask)[2][1:, 4] if v >= 60])
        if prep.get('sparse_teammate_player_marker_ignore_enabled', True) and count <= int(prep.get('sparse_teammate_player_marker_ignore_max_components', 1)):
            teammate, _ = seg.fast_teammate_player_marker_ignore_mask(image, cfg, hsv=hsv)
            if cv2.countNonZero(teammate):
                edge_ignore |= seg.build_edge_only_icon_ignore_mask(image, cfg, hsv=hsv, player_marker_mask=teammate,
                                                                    chest_icon_mask=np.zeros(image.shape[:2], np.uint8), gold_seed_candidates=())
                icons |= teammate
                ignore = static | icons
                masks = segment()
                room, corridor, map_mask, unknown_ignore = masks.room_mask, masks.corridor_mask, masks.map_mask, masks.ignore_mask
        ox, oy, ow, oh = self.bbox(map_mask, padding=int(prep.get('crop_padding', 48)), min_area=int(prep.get('min_map_area', 300)))
        region = np.s_[oy:oy+oh, ox:ox+ow]
        image, hsv, room, corridor, unknown_ignore = [a[region].copy() for a in (image, hsv, room, corridor, unknown_ignore)]
        corridor, _ = seg.filter_sparse_room_corridor(corridor, room, image, prep, hsv=hsv, ignore_mask=unknown_ignore)
        before = cv2.countNonZero(corridor)
        corridor = reject_corridor_fog(image, corridor, room, rendering_scale / canvas_scale)
        details = {'pipeline': 'cv_crops_wall_supported_fog_v2_restored_colors',
                   'corridor_hsv': cfg['colors']['corridor_hsv'],
                   'reference_crop': [lx+px+ox, ly+py+oy, ow, oh],
                   'corridor_before': before, 'corridor_after': cv2.countNonZero(corridor),
                   'room_pixels': cv2.countNonZero(room)}
        if adaptive:
            # The established path supplies reliable seeds, not a hard veto on
            # wide gray regions. Confirmed-map observations never enter here.
            from .phosphorosis_adaptive import prepare_adaptive_observation
            return prepare_adaptive_observation(
                self, original, room, corridor, details, canvas_scale, cancel=cancel)
        # Return masks in physical ROI coordinates. Keep crop offset through all
        # stages, including reference-size normalization and final tight crop.
        x0, y0 = round((lx+px+ox)*canvas_scale), round((ly+py+oy)*canvas_scale)
        x1 = min(source_shape[1], round((lx+px+ox+ow)*canvas_scale))
        y1 = min(source_shape[0], round((ly+py+oy+oh)*canvas_scale))
        room, corridor = [cv2.resize(a, (x1-x0, y1-y0), interpolation=cv2.INTER_NEAREST) for a in (room, corridor)]
        x, y, w, h = cv2.boundingRect(room | corridor)
        if w == 0 or h == 0:
            x, y, w, h = 0, 0, room.shape[1], room.shape[0]
        room, corridor = [a[y:y+h, x:x+w] for a in (room, corridor)]
        edges = cv2.Canny(room, 60, 120) | cv2.Canny(corridor, 60, 120)
        return GameObservation(room, corridor, edges, (x0+x, y0+y, w, h), details)
