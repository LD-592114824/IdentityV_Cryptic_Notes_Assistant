"""Display resources only. Recognition always uses the clean floor catalog."""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from .phosphorosis_templates import GAME_FLOORS, catalog_directory
from .utils import imread_unicode

SOURCES = {'clean_template':'干净底图', 'lianghapi':'凉哈皮', 'zhanshi':'展十'}
# Retain the saved "four" key so existing multi-map preferences migrate in place.
LAYOUTS = {'single':'当前楼层', 'four':'三层纵向总览'}
OVERVIEW_FLOORS = (-1, -2, -3)


def preferences(app, difficulty):
    modes=app.get('phosphorosis_routes', {})
    saved=modes.get(difficulty,{}) if isinstance(modes,dict) else {}
    if not isinstance(saved,dict):saved={}
    source, layout = saved.get('source'), saved.get('layout')
    return (source if source in SOURCES else 'clean_template', layout if layout in LAYOUTS else 'single')


def _packs(root, difficulty):
    path = catalog_directory(root,difficulty)/'routes.json'
    if path.is_file():
        try:
            packs = json.loads(path.read_text(encoding='utf-8-sig'))
            if isinstance(packs,dict):
                return packs
        except (OSError, ValueError):
            pass
    return {}


def _asset(directory, relative):
    if not isinstance(relative,str) or not relative:
        return None
    path = (directory/relative).resolve()
    return path if path.is_relative_to(directory.resolve()) and path.is_file() else None


def _floor_assets(directory, packs, source, floor):
    # Each image declares its own template -> image affine, even for a rebuild
    # on the unchanged template canvas (identity). Never infer it from size.
    entry = packs
    for key in (source,floor.map_id,str(floor.game_floor)):
        entry = entry.get(key) if isinstance(entry,dict) else None
    if not isinstance(entry,dict):return None
    if entry.get('template_sha256') != floor.sha256:
        return None
    sheet = _asset(directory,entry.get('sheet'))
    overlay = _asset(directory,entry.get('overlay'))
    if not sheet or not overlay:return None
    try:
        sheet_matrix = _affine(entry.get('template_to_sheet'))
        overlay_matrix = _affine(entry.get('template_to_overlay'))
    except (TypeError,ValueError):
        return None
    return dict(sheet=sheet,overlay=overlay,sheet_matrix=sheet_matrix,
                overlay_matrix=overlay_matrix,record=entry)


def _affine(value):
    matrix=np.asarray(value,dtype=np.float64)
    if matrix.shape!=(2,3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:,:2]))<1e-8:
        raise ValueError('路线图缺少有效仿射校准')
    return matrix


def route_to_roi(template_to_roi, template_to_route):
    """Route -> template -> captured ROI, same composition as the legacy mode."""
    pose=np.vstack((_affine(template_to_roi),[0.,0.,1.]))
    route=np.vstack((_affine(template_to_route),[0.,0.,1.]))
    return (pose @ np.linalg.inv(route))[:2]


def available_sources(root, catalog):
    directory = catalog_directory(root,catalog.difficulty)
    packs = _packs(root,catalog.difficulty)
    available = ['clean_template']
    for source in SOURCES:
        if source != 'clean_template' and any(all(_floor_assets(directory,packs,source,catalog.floor(map_id,f))
                for f in GAME_FLOORS) for map_id in catalog.map_ids):
            available.append(source)
    return available


def missing_route_maps(root, catalog):
    directory=catalog_directory(root,catalog.difficulty)
    packs=_packs(root,catalog.difficulty)
    return {source:[mid for mid in catalog.map_ids if not all(
        _floor_assets(directory,packs,source,catalog.floor(mid,f)) for f in GAME_FLOORS)]
        for source in SOURCES if source!='clean_template'}


@lru_cache(maxsize=16)
def _read(path, mtime):
    return imread_unicode(path)


def _image(path):
    data = _read(path,path.stat().st_mtime_ns)
    if data is None:
        raise ValueError('路线图读取失败')
    return data


def _registered_image(asset, kind):
    image=_image(asset[kind])
    size=asset['record'].get(kind+'_size')
    if size is not None and list(image.shape[1::-1])!=size:
        raise ValueError('路线图尺寸与仿射校准记录不符')
    return image


def _overview(images, current):
    # Match the legacy vertical sheet; B4 is intentionally absent from this view.
    width,height = 380,284
    canvas = np.full((height*len(OVERVIEW_FLOORS),width,3),(27,24,22),np.uint8)
    by_floor=dict(images)
    for i,floor in enumerate(OVERVIEW_FLOORS):
        image=by_floor[floor]
        x,y = 0,i*height
        active = floor==current
        color = (185,222,167) if active else (163,165,158)
        cv2.rectangle(canvas,(x+3,y+3),(x+width-4,y+height-4),color,2 if active else 1)
        cv2.putText(canvas,f'B{-floor}',(x+14,y+25),cv2.FONT_HERSHEY_SIMPLEX,.63,color,1,cv2.LINE_AA)
        h,w=image.shape[:2]
        factor=min((width-24)/w,(height-47)/h)
        thumb=cv2.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))),
                         interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_LINEAR)
        th,tw=thumb.shape[:2];left=x+(width-tw)//2;top=y+34+(height-43-th)//2
        canvas[top:top+th,left:left+tw]=thumb
    return canvas


def _mark_players(sheet, players, app, template_to_sheet=None):
    if not players:
        return sheet
    from .gui import GameMapIdentifierGUI, semantic_cv_player_marker_scale
    marked = sheet.copy()
    scale = semantic_cv_player_marker_scale(app, (sheet.shape[1], sheet.shape[0]))
    for pid, point, color in GameMapIdentifierGUI._semantic_cv_players({'players': players}):
        if template_to_sheet is not None:
            point=tuple(_affine(template_to_sheet) @ np.array([*point,1.]))
        GameMapIdentifierGUI._draw_semantic_cv_player(marked, point, pid, color, marker_scale=scale)
    return marked


class DeferredOverlay:
    """Keep route precedence unchanged while executing just the winning warp."""
    def __init__(self, shape, render):
        self.shape = shape
        self.render = render

    def with_image(self, image, matrix):
        h,w = self.shape[:2]
        return DeferredOverlay(self.shape, lambda: cv2.warpAffine(image, matrix, (w,h)))


def display_images(root, catalog, candidate, base, app, players=(), *, render_overlay=True):
    source,layout=preferences(app,catalog.difficulty)
    current=candidate.template.game_floor
    active_sheet=base[0]
    shape=base.roi_shape if hasattr(base,'roi_shape') else base[1].shape
    base_overlay=DeferredOverlay(shape, lambda: base[1])
    overlay=base_overlay
    player_matrix=None
    notice=''
    directory=catalog_directory(root,catalog.difficulty)
    if source=='clean_template':
        # Match the legacy nightmare clean-sheet policy: a registered current
        # floor route may back the ghost while the sheet stays clean.
        if catalog.difficulty=='nightmare' and (directory/'routes.json').is_file():
            pair=_floor_assets(directory,_packs(root,catalog.difficulty),'lianghapi',candidate.template)
            if pair:
                try:
                    content=_registered_image(pair,'overlay')
                    overlay=overlay.with_image(content,route_to_roi(candidate.matrix,pair['overlay_matrix']))
                except (ValueError,OSError,cv2.error):
                    notice='当前层路线不可用，显示底图虚像'
        if layout=='single':
            from .custom_routes import apply_phosphorosis
            active_sheet,overlay,_,_=apply_phosphorosis(root,catalog,candidate,active_sheet,overlay)
            return _mark_players(active_sheet,players,app),overlay.render() if render_overlay else None,notice
    floors=[catalog.floor(candidate.template.map_id,f) for f in GAME_FLOORS]
    paths={floor.game_floor:floor.path for floor in floors}
    if source!='clean_template':
        packs=_packs(root,catalog.difficulty)
        try:
            assets={}
            for floor in floors:
                pair=_floor_assets(directory,packs,source,floor)
                if pair is None:
                    raise ValueError('缺少已校准路线')
                assets[floor.game_floor]=pair
            paths={f:pair['sheet'] for f,pair in assets.items()}
            active_sheet=_registered_image(assets[current],'sheet')
            player_matrix=assets[current]['sheet_matrix']
            overlay=overlay.with_image(_registered_image(assets[current],'overlay'),
                route_to_roi(candidate.matrix,assets[current]['overlay_matrix']))
        except (ValueError,OSError,cv2.error):
            notice=f'{SOURCES[source]}本图素材不可用，显示干净底图'
            paths={floor.game_floor:floor.path for floor in floors}
            active_sheet,overlay=base[0],base_overlay
            player_matrix=None
    from .custom_routes import apply_phosphorosis
    active_sheet,overlay,paths,custom_sheet=apply_phosphorosis(root,catalog,candidate,active_sheet,overlay,paths)
    if custom_sheet:player_matrix=None
    active_sheet = _mark_players(active_sheet, players, app, player_matrix)
    if layout=='four' or (source=='zhanshi' and not notice):
        images=[(f,active_sheet if f==current else _image(paths[f])) for f in OVERVIEW_FLOORS]
        active_sheet=_overview(images,current)
    return active_sheet,overlay.render() if render_overlay else None,notice


@lru_cache(maxsize=32)
def _progress_art(difficulty, done, total):
    from PIL import Image, ImageDraw
    from .gui import hud_font as font
    img = Image.new('RGB', (560,142), '#19211e')
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0,0,559,141), radius=14, outline='#34423a')
    draw.text((26,16),'正在比对地图',font=font(21,True),fill='#f0f3ed')
    draw.text((26,53),'磷光症 · '+('噩梦' if difficulty=='nightmare' else '困难'),font=font(13),fill='#b3bdb4')
    draw.text((526,18),f'{done} / {total}',font=font(19,True),anchor='ra',fill='#91dce5')
    end = 34 + round(492*done/max(1,total))
    draw.rounded_rectangle((34,97,526,100),radius=2,fill='#34423a')
    if done:
        draw.rounded_rectangle((34,97,end,100),radius=2,fill='#91dce5')
    with Image.open(Path(__file__).parent/'presentation/qt/assets/modes/phosphorosis-color.png') as src:
        icon=src.convert('RGBA').resize((32,32),Image.Resampling.LANCZOS)
    img.paste(icon,(end-16,83),icon)
    return cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR)


def candidate_sheet(candidates, catalog):
    ranked = {c.template.map_id:c for c in candidates}
    ids = list(ranked) + [mid for mid in catalog.map_ids if mid not in ranked]
    columns=min(4,len(ids))
    width,height=162,118
    canvas=np.full((((len(ids)+columns-1)//columns)*height,columns*width,3),(25,30,32),np.uint8)
    regions=[]
    for i,mid in enumerate(ids):
        candidate = ranked.get(mid)
        x,y=(i%columns)*width,(i//columns)*height
        image=_image((candidate.template if candidate else catalog.floor(mid,-1)).path)
        factor=min((width-10)/image.shape[1],(height-30)/image.shape[0])
        thumb=cv2.resize(image,(max(1,round(image.shape[1]*factor)),max(1,round(image.shape[0]*factor))),interpolation=cv2.INTER_AREA)
        h,w=thumb.shape[:2];left=x+(width-w)//2;top=y+26+(height-28-h)//2
        canvas[top:top+h,left:left+w]=thumb
        label = f'{mid}   {candidate.score:.0%}' if candidate else mid
        cv2.putText(canvas,label,(x+8,y+19),cv2.FONT_HERSHEY_SIMPLEX,.52,(187,222,193),1,cv2.LINE_AA)
        regions.append((mid,(x,y,x+width,y+height)))
    return canvas,regions
