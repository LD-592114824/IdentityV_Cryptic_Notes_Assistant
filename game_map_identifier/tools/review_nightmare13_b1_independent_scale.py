"""Independent, wide-range scale review for the latest nightmare_13 basement ROI."""

from __future__ import annotations

import base64
import json
import sys
import webbrowser
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LOCALIZER = ROOT.parent / "game_map_localizer"
if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

from localize_frame import localize_image
from src.template_preprocessor import load_processed_template
from src.utils import ensure_dir, imread_unicode, imwrite_unicode


MAP_ID = "nightmare_13_b1"
SESSION_ROOT = ROOT / "assets" / "debug" / "semantic_cv_location"
OUTPUT = ROOT / "assets" / "debug" / "nightmare_13_b1_independent_scale_review"


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise RuntimeError(f"invalid JSON object: {path}")
    return data


def latest_session() -> Path:
    sessions = sorted(
        (path for path in SESSION_ROOT.glob(f"*_{MAP_ID}") if (path / "input_roi.png").is_file() and (path / "config_runtime.json").is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not sessions:
        raise RuntimeError(f"no saved ROI session found for {MAP_ID}")
    return sessions[0]


def image_data_url(path: Path) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def write_review_html(
    output: Path,
    *,
    overlay_path: Path,
    template_path: Path,
    roi_path: Path,
    mask_path: Path,
    result: dict,
    title: str = "地下室独立 Scale 对齐检查",
) -> Path:
    data = {
        "overlay": image_data_url(overlay_path),
        "template": image_data_url(template_path),
        "roi": image_data_url(roi_path),
        "mask": image_data_url(mask_path),
        "result": result,
    }
    payload = json.dumps(data, ensure_ascii=False)
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#101216;color:#edf1f6;font-family:Segoe UI,Microsoft YaHei,sans-serif;overflow:hidden}}#bar{{height:64px;display:flex;align-items:center;gap:10px;padding:10px 14px;background:#20242b;border-bottom:1px solid #353b46}}button{{font:14px Segoe UI,Microsoft YaHei,sans-serif;background:#2d333c;color:#edf1f6;border:1px solid #505866;border-radius:4px;padding:7px 10px}}button.active{{background:#176d8a;border-color:#50bde4}}#status{{margin-left:8px;color:#d7dde7;white-space:nowrap}}#stage{{height:calc(100vh - 64px);position:relative;background:#050607}}canvas{{display:block;width:100%;height:100%;cursor:grab}}canvas.drag{{cursor:grabbing}}#help{{position:absolute;right:14px;bottom:12px;padding:8px 10px;background:#111820cc;border:1px solid #3a4555;border-radius:4px;color:#c6d1e0;font-size:12px}}</style>
<body><div id="bar"><button id="overlay" class="active" onclick="setMode('overlay')">结构叠加</button><button id="template" onclick="setMode('template')">干净模板</button><button id="roi" onclick="setMode('roi')">原始 ROI</button><button id="mask" onclick="setMode('mask')">处理后 Mask</button><button id="blink" onclick="setMode('blink')">闪烁比对</button><button onclick="fit()">适配画面</button><span id="status"></span></div><div id="stage"><canvas id="canvas"></canvas><div id="help">滚轮缩放 | 左键拖拽平移 | 双击适配 | 空格闪烁</div></div>
<script>const data={payload},canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),images={{}};let loaded=0,mode='overlay',zoom=1,panX=0,panY=0,drag=false,lastX=0,lastY=0,blink=false,timer=0;for(const key of ['overlay','template','roi','mask']){{images[key]=new Image();images[key].onload=()=>{{if(++loaded===4)fit()}};images[key].src=data[key]}}function resize(){{const r=canvas.getBoundingClientRect(),d=devicePixelRatio||1;canvas.width=Math.round(r.width*d);canvas.height=Math.round(r.height*d);render()}}addEventListener('resize',resize);function img(){{return mode==='blink'?(blink?images.template:images.overlay):images[mode]}}function transform(){{const im=img();return [zoom,0,0,zoom,canvas.width/2-panX*zoom,canvas.height/2-panY*zoom]}}function fit(){{const im=img();if(!im.width)return;zoom=Math.min((canvas.width-72)/im.width,(canvas.height-72)/im.height);panX=im.width/2;panY=im.height/2;render()}}function render(){{ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle='#050607';ctx.fillRect(0,0,canvas.width,canvas.height);const im=img();if(!im.width)return;ctx.setTransform(...transform());ctx.drawImage(im,0,0);const r=data.result,top=r.top_k_candidates?.[0]||{{}};document.getElementById('status').textContent=`${{r.map_id}}  独立搜索  scale=${{Number(r.best_scale).toFixed(6)}}  score=${{Number(top.score||0).toFixed(4)}}  top-left=${{(r.best_position||[]).join(', ')}}`;}}function setMode(next){{mode=next;clearInterval(timer);if(next==='blink')timer=setInterval(()=>{{blink=!blink;render()}},500);document.querySelectorAll('button[id]').forEach(x=>x.classList.toggle('active',x.id===next));fit()}}canvas.onwheel=e=>{{e.preventDefault();const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)*canvas.width/r.width,y=(e.clientY-r.top)*canvas.height/r.height,b=[(x-canvas.width/2)/zoom+panX,(y-canvas.height/2)/zoom+panY];zoom=Math.max(.03,Math.min(20,zoom*(e.deltaY<0?1.15:1/1.15)));panX=b[0]-(x-canvas.width/2)/zoom;panY=b[1]-(y-canvas.height/2)/zoom;render()}};canvas.onpointerdown=e=>{{drag=true;lastX=e.clientX;lastY=e.clientY;canvas.setPointerCapture(e.pointerId);canvas.classList.add('drag')}};canvas.onpointermove=e=>{{if(!drag)return;panX-=(e.clientX-lastX)*canvas.width/canvas.getBoundingClientRect().width/zoom;panY-=(e.clientY-lastY)*canvas.height/canvas.getBoundingClientRect().height/zoom;lastX=e.clientX;lastY=e.clientY;render()}};canvas.onpointerup=()=>{{drag=false;canvas.classList.remove('drag')}};canvas.ondblclick=fit;addEventListener('keydown',e=>{{if(e.code==='Space'){{e.preventDefault();setMode('blink')}}}});resize();</script></body></html>"""
    output.write_text(html, encoding="utf-8")
    return output


def main() -> int:
    session = latest_session()
    roi_path = session / "input_roi.png"
    cfg = read_json(session / "config_runtime.json")
    ensure_dir(OUTPUT)
    cfg.update(
        {
            "output_dir": str(OUTPUT),
            "output_dir_direct": True,
            "per_layout_scale_path": "",
            "fixed_scale": None,
            "scale_min": 0.60,
            "scale_max": 3.80,
            "scale_step": 0.05,
            "adaptive_scale_refine_enabled": True,
            "adaptive_scale_refine_relative_radius": 0.05,
            "adaptive_scale_refine_step": 0.002,
            "adaptive_scale_parallel_structure_coarse_enabled": False,
            "adaptive_scale_coarse_fast_mode_enabled": False,
            "adaptive_scale_staged_fine_enabled": False,
            "adaptive_scale_wide_fallback_enabled": False,
            "pre_match_search_windows_enabled": False,
            "candidate_pool_size": 96,
            "top_k": 12,
            "candidate_border_padding": 16,
            "enable_particle_filter": False,
            "save_debug_images": True,
            "save_full_debug_images": True,
        }
    )
    for key in ("allowed_player_template_points", "allowed_player_template_radius", "allowed_player_constraint_top_k"):
        cfg.pop(key, None)
    result = localize_image("config.yaml", str(roi_path), MAP_ID, config_data=cfg, write_result=True, emit_console=False)
    best_position = result.get("best_position")
    best_scale = result.get("best_scale")
    observation_bbox = result.get("observation_bbox")
    if not (isinstance(best_position, (list, tuple)) and len(best_position) >= 2 and isinstance(best_scale, (float, int)) and float(best_scale) > 0 and isinstance(observation_bbox, (list, tuple)) and len(observation_bbox) >= 2):
        raise RuntimeError("independent search did not return a valid alignment")
    debug_paths = result.get("debug_paths") if isinstance(result.get("debug_paths"), dict) else {}
    processed = load_processed_template(Path(str(cfg["processed_template_dir"])), MAP_ID)
    original_roi = imread_unicode(roi_path)
    if original_roi is None:
        raise RuntimeError(f"cannot read ROI: {roi_path}")
    scale = float(best_scale)
    matrix = np.float32(
        [
            [scale, 0.0, float(best_position[0])],
            [0.0, scale, float(best_position[1])],
        ]
    )
    observation_path = Path(str(debug_paths.get("roi", "")))
    observation = imread_unicode(observation_path)
    if observation is None:
        raise RuntimeError("independent search did not write cropped observation ROI")
    warped = cv2.warpAffine(observation, matrix, (processed.image.shape[1], processed.image.shape[0]))
    observation_mask = imread_unicode(Path(str(debug_paths.get("map_mask", ""))))
    if observation_mask is None:
        raise RuntimeError("independent search did not write map mask")
    if observation_mask.ndim == 3:
        observation_mask = cv2.cvtColor(observation_mask, cv2.COLOR_BGR2GRAY)
    warped_mask = cv2.warpAffine(observation_mask, matrix, (processed.image.shape[1], processed.image.shape[0]), flags=cv2.INTER_NEAREST)
    overlay = processed.image.copy()
    mixed = cv2.addWeighted(processed.image, 0.45, warped, 0.55, 0.0)
    overlay[warped_mask > 0] = mixed[warped_mask > 0]
    cv2.putText(overlay, f"independent scale={scale:.6f}", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
    overlay_path = OUTPUT / "alignment_overlay.png"
    template_path = OUTPUT / "clean_template.png"
    mask_path = OUTPUT / "processed_map_mask.png"
    observation_copy_path = OUTPUT / "matched_observation_roi.png"
    imwrite_unicode(overlay_path, overlay)
    imwrite_unicode(template_path, processed.image)
    imwrite_unicode(mask_path, observation_mask)
    imwrite_unicode(observation_copy_path, observation)
    result["independent_search"] = {
        "source_session": str(session),
        "source_roi": str(roi_path),
        "search_window": [0.60, 3.80],
        "coarse_step": 0.05,
        "fine_relative_radius": 0.05,
        "fine_step": 0.002,
        "runtime_scale_ranges_used": False,
        "stored_scales_used": False,
        "pre_match_windows_used": False,
    }
    (OUTPUT / "independent_scale_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review = write_review_html(OUTPUT / "alignment_review.html", overlay_path=overlay_path, template_path=template_path, roi_path=observation_copy_path, mask_path=mask_path, result=result)
    print(json.dumps({"scale": scale, "position": best_position, "review": str(review), "result": str(OUTPUT / 'independent_scale_result.json')}, ensure_ascii=False))
    webbrowser.open_new_tab(review.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
