"""Manual clean-template to route-map affine calibration across all supported map versions."""

from __future__ import annotations

import json
import re
import sys
import tkinter as tk
import webbrowser
import argparse
import secrets
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibrate_roi_to_template_transform import PointPairCalibrator
from src.alignment import resolve_config_path
from src.config import load_project_config
from src.gui import resolve_floor_template_path
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, timestamp


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
NIGHTMARE_19_21_UPDATE_ROOT = Path(r"C:\Users\LD\Desktop\09.19噩梦更新")
REBUILT_ZHANSHI_ROOT = NIGHTMARE_19_21_UPDATE_ROOT / "重建路线图_参照1-13经验" / "展十"
REBUILT_LIANGHAPI_ROOT = NIGHTMARE_19_21_UPDATE_ROOT / "重建路线图_凉哈皮点对仿射初版"
REDRAW_STRUCTURE_AFFINES_PATH = ROOT / "assets" / "calibration" / "nightmare_19_21_route_redraw_structure_affines.json"
VERSION_LABELS = {
    "clean_template": "干净模板底图",
    "lianghapi": "凉哈皮老师版本",
    "zhanshi": "展十老师版本",
    "zhanshi_fast": "展十老师速刷版",
    "zhanshi_full_coffin": "展十老师全棺版",
}
PROFILE_LABELS = {"difficulty": "困难模式", "nightmare": "噩梦模式"}


@dataclass(frozen=True)
class CalibrationContext:
    profile: str
    version: str
    map_id: str
    floor: str
    template_path: Path
    route_path: Path


def image_path_by_stem(directory: Path, stem: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = directory / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    return None


def nightmare_template_path(app: dict, map_id: str, floor: str) -> Path | None:
    match = re.fullmatch(r"nightmare_(\d+)", map_id)
    if match is None or floor not in {"b1", "1st", "2nd"}:
        return None
    canonical = resolve_floor_template_path(app, f"{map_id}_{floor}", floor)
    if canonical is not None and canonical.is_file():
        return canonical
    number = int(match.group(1))
    updated_template = NIGHTMARE_19_21_UPDATE_ROOT / "干净模板底图" / f"nightmare_{number:02d}_{floor}.png"
    if updated_template.is_file():
        return updated_template
    root = resolve_config_path(
        ROOT,
        str(app.get("nightmare_clean_template_dir", r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template")),
    )
    patterns = {
        "b1": (r"^负一楼$", r"^f-?1$", r"^b1$"),
        "1st": (r"^1楼$", r"^f1$", r".*1楼$"),
        "2nd": (r"^2楼$", r"^f2$", r".*2楼$"),
    }
    for folder in (root / str(number), root / f"{number}_TBD"):
        if not folder.is_dir():
            continue
        candidates: list[tuple[int, Path]] = []
        for path in folder.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            normalized = path.stem.strip().lower().replace(" ", "")
            for rank, pattern in enumerate(patterns[floor]):
                if re.fullmatch(pattern, normalized):
                    candidates.append((rank, path))
                    break
        if candidates:
            return min(candidates, key=lambda item: (item[0], item[1].name.lower()))[1]
    return None


def route_path(app: dict, profile: str, version: str, map_id: str) -> Path | None:
    if version == "clean_template":
        return None
    if profile == "difficulty":
        base = map_id.rsplit("_", 1)[0]
        if version == "zhanshi_fast":
            root = resolve_config_path(ROOT, str(app.get("difficulty_zhanshi_fast_routes_dir", "assets/difficulty_zhanshi_fast_routes_numbered")))
            return image_path_by_stem(root, base)
        if version == "zhanshi":
            root = resolve_config_path(ROOT, str(app.get("zhanshi_route_maps_dir", "assets/route_maps_zhanshi")))
            return image_path_by_stem(root, base)
        root = resolve_config_path(ROOT, str(app.get("route_template_maps_dir", r"D:\IVH\assets\route_maps")))
        return image_path_by_stem(root, map_id)
    number = int(map_id.split("_")[1])
    if 19 <= number <= 21:
        updated_dirs = {
            "lianghapi": REBUILT_LIANGHAPI_ROOT,
            "zhanshi_fast": REBUILT_ZHANSHI_ROOT / "速刷版",
            "zhanshi_full_coffin": REBUILT_ZHANSHI_ROOT / "全棺版",
        }
        updated_root = updated_dirs.get(version)
        if updated_root is not None:
            updated_path = image_path_by_stem(updated_root, f"nightmare_{number:02d}")
            if updated_path is not None:
                return updated_path
    if version in {"zhanshi", "zhanshi_fast"}:
        key = "nightmare_zhanshi_fast_route_maps_dir"
        default = str(app.get("nightmare_zhanshi_route_maps_dir", r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\route\zhanshi"))
    elif version == "zhanshi_full_coffin":
        key = "nightmare_zhanshi_full_coffin_route_maps_dir"
        default = "assets/nightmare_route_maps_zhanshi_full_coffin_rebuilt"
    else:
        key = "nightmare_lianghapi_route_maps_dir"
        default = r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\route\lianghapi"
    root = resolve_config_path(ROOT, str(app.get(key, default)))
    return image_path_by_stem(root, str(number))


def make_overlay(route: np.ndarray, template: np.ndarray, matrix: np.ndarray, alpha: float, checker: bool) -> np.ndarray:
    warped = cv2.warpAffine(template, matrix.astype(np.float32), (route.shape[1], route.shape[0]))
    if checker:
        size = 120
        yy, xx = np.indices(route.shape[:2])
        selector = ((xx // size + yy // size) & 1) == 0
        output = route.copy()
        output[selector] = warped[selector]
        return output
    mask = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 5
    output = route.copy()
    mixed = cv2.addWeighted(route, 1.0 - alpha, warped, alpha, 0.0)
    output[mask] = mixed[mask]
    return output


def make_partitioned_overlay(
    route: np.ndarray,
    template: np.ndarray,
    global_matrix: np.ndarray,
    regions: list[dict],
    alpha: float,
    checker: bool,
) -> np.ndarray:
    """Overlay a global affine, then replace each selected template region with its local affine."""
    output = make_overlay(route, template, global_matrix, alpha, checker)
    for region in regions:
        rect = region.get("template_rect")
        polygon = region.get("template_polygon")
        matrix_value = region.get("matrix")
        if not isinstance(matrix_value, list):
            continue
        try:
            matrix = np.asarray(matrix_value, dtype=np.float32)
        except (TypeError, ValueError):
            continue
        if matrix.shape != (2, 3):
            continue
        source_mask: np.ndarray | None = None
        if isinstance(rect, list) and len(rect) == 4:
            try:
                x, y, width, height = (int(round(float(value))) for value in rect)
            except (TypeError, ValueError):
                continue
        elif isinstance(polygon, list) and len(polygon) >= 3:
            try:
                contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
            except (TypeError, ValueError):
                continue
            x, y, width, height = cv2.boundingRect(contour.reshape(-1, 1, 2))
        else:
            continue
        if width <= 0 or height <= 0:
            continue
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(template.shape[1], x + width), min(template.shape[0], y + height)
        if x1 <= x0 or y1 <= y0:
            continue
        if isinstance(polygon, list):
            source_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            local_contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
            local_contour[:, :, 0] -= x0
            local_contour[:, :, 1] -= y0
            cv2.fillPoly(source_mask, [np.rint(local_contour).astype(np.int32)], 255)
        local = matrix.copy()
        local[:, 2] += local[:, 0] * x0 + local[:, 1] * y0
        warped = cv2.warpAffine(template[y0:y1, x0:x1], local, (route.shape[1], route.shape[0]))
        mask = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 5
        if source_mask is not None:
            warped_region = cv2.warpAffine(source_mask, local, (route.shape[1], route.shape[0]), flags=cv2.INTER_NEAREST)
            mask &= warped_region > 0
        if checker:
            size = 120
            yy, xx = np.indices(route.shape[:2])
            selector = ((xx // size + yy // size) & 1) == 0
            output[mask & selector] = warped[mask & selector]
        else:
            mixed = cv2.addWeighted(route, 1.0 - alpha, warped, alpha, 0.0)
            output[mask] = mixed[mask]
    return output


def write_high_resolution_review(
    output_path: Path,
    *,
    title: str,
    template_path: Path,
    route_path: Path,
    matrix: np.ndarray,
    template_points: list[tuple[float, float]],
    route_points: list[tuple[float, float]],
    regions: list[dict],
    save_url: str | None = None,
    redraw_save_url: str | None = None,
) -> Path:
    """Create a pan/zoom browser review using the same full-resolution model as the affine inspectors."""
    payload = json.dumps(
        {
            "title": title,
            "template": template_path.resolve().as_uri(),
            "route": route_path.resolve().as_uri(),
            "matrix": np.asarray(matrix, dtype=float).tolist(),
            "template_points": template_points,
            "route_points": route_points,
            "regions": regions,
            "save_url": save_url,
            "redraw_save_url": redraw_save_url,
        },
        ensure_ascii=False,
    )
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>路线图高清对齐检查</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#101216;color:#edf1f6;font-family:Segoe UI,Microsoft YaHei,sans-serif;overflow:hidden}}
#bar{{height:76px;display:flex;align-items:center;gap:10px;padding:10px 14px;background:#20242b;border-bottom:1px solid #353b46;flex-wrap:wrap}}
button,input{{font:14px Segoe UI,Microsoft YaHei,sans-serif}}button{{background:#2d333c;color:#edf1f6;border:1px solid #505866;border-radius:4px;padding:7px 10px}}button.active{{background:#176d8a;border-color:#50bde4}}button.primary{{background:#2d6846;border-color:#58b878}}button.primary.saved{{background:#225b74;border-color:#5dc6ee}}button:disabled{{opacity:.45;cursor:not-allowed}}label{{display:flex;align-items:center;gap:5px;color:#c8d0dc}}#status{{margin-left:4px;color:#d7dde7;white-space:nowrap}}#saveStatus{{color:#aedaef;white-space:nowrap}}
#stage{{height:calc(100vh - 76px);position:relative;background:#050607}}canvas{{display:block;width:100%;height:100%;cursor:grab}}canvas.drag{{cursor:grabbing}}#help{{position:absolute;right:14px;bottom:12px;padding:8px 10px;background:#111820cc;border:1px solid #3a4555;border-radius:4px;color:#c6d1e0;font-size:12px;pointer-events:none}}
</style></head><body>
<div id="bar"><button id="overlay" class="active" onclick="setMode('overlay')">透明叠加</button><button id="checker" onclick="setMode('checker')">棋盘格</button><button id="blink" onclick="setMode('blink')">闪烁比对</button><label>模板透明度 <input id="alpha" type="range" min="0" max="100" value="52" oninput="render()"></label><label><input id="points" type="checkbox" checked onchange="render()">显示点对</label><button onclick="fit()">适配画面</button><button id="saveApproved" class="primary" onclick="saveApproved()">验收通过并写入程序</button><button id="saveRedraw" class="primary" onclick="saveRedraw()">应用于路线图重绘配准</button><span id="saveStatus"></span><span id="status"></span></div>
<div id="stage"><canvas id="canvas"></canvas><div id="help">滚轮缩放 | 右键拖拽平移 | 双击适配 | 空格切换闪烁</div></div>
<script>
const data={payload};const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),alpha=document.getElementById('alpha'),points=document.getElementById('points'),status=document.getElementById('status'),saveButton=document.getElementById('saveApproved'),saveRedrawButton=document.getElementById('saveRedraw'),saveStatus=document.getElementById('saveStatus');const routeImage=new Image(),templateImage=new Image();let ready=false,zoom=1,panX=0,panY=0,mode='overlay',blinking=false,timer=0,dragging=false,lastX=0,lastY=0;
if(!data.save_url){{saveButton.disabled=true;saveStatus.textContent='当前目标没有可写入的运行配置';}}
if(!data.redraw_save_url){{saveRedrawButton.disabled=true;}}
function resize(){{const rect=canvas.getBoundingClientRect(),d=Math.max(1,window.devicePixelRatio||1);canvas.width=Math.round(rect.width*d);canvas.height=Math.round(rect.height*d);render()}}window.addEventListener('resize',resize);
function routeTransform(){{return [zoom,0,0,zoom,canvas.width/2-panX*zoom,canvas.height/2-panY*zoom]}}
function drawPart(matrix,crop,opacity){{ctx.save();ctx.setTransform(...routeTransform());ctx.globalAlpha=opacity;ctx.transform(matrix[0][0],matrix[1][0],matrix[0][1],matrix[1][1],matrix[0][2],matrix[1][2]);if(crop)ctx.drawImage(templateImage,crop[0],crop[1],crop[2],crop[3],crop[0],crop[1],crop[2],crop[3]);else ctx.drawImage(templateImage,0,0);ctx.restore()}}
function drawRegion(region,opacity){{if(region.template_rect){{drawPart(region.matrix,region.template_rect,opacity);return}}const polygon=region.template_polygon;if(!polygon||polygon.length<3)return;ctx.save();ctx.setTransform(...routeTransform());ctx.globalAlpha=opacity;const m=region.matrix;ctx.transform(m[0][0],m[1][0],m[0][1],m[1][1],m[0][2],m[1][2]);ctx.beginPath();ctx.moveTo(polygon[0][0],polygon[0][1]);for(let i=1;i<polygon.length;i++)ctx.lineTo(polygon[i][0],polygon[i][1]);ctx.closePath();ctx.clip();ctx.drawImage(templateImage,0,0);ctx.restore()}}
function checkerClip(callback){{const size=Math.max(35,160/zoom),left=Math.floor((panX-canvas.width/(2*zoom))/size)*size,top=Math.floor((panY-canvas.height/(2*zoom))/size)*size,right=panX+canvas.width/(2*zoom),bottom=panY+canvas.height/(2*zoom);ctx.save();ctx.setTransform(...routeTransform());ctx.beginPath();for(let y=top;y<bottom;y+=size)for(let x=left;x<right;x+=size)if(((Math.floor(x/size)+Math.floor(y/size))&1)===0)ctx.rect(x,y,size,size);ctx.clip();callback();ctx.restore()}}
function drawTemplate(opacity){{const draw=()=>{{drawPart(data.matrix,null,opacity);for(const region of data.regions||[])if(region.matrix&&(region.template_rect||region.template_polygon))drawRegion(region,Math.min(1,opacity+0.25))}};if(mode==='checker')checkerClip(draw);else draw()}}
function insidePolygon(point,polygon){{let hit=false;for(let i=0,j=polygon.length-1;i<polygon.length;j=i++){{const a=polygon[i],b=polygon[j];if(((a[1]>point[1])!==(b[1]>point[1]))&&(point[0]<(b[0]-a[0])*(point[1]-a[1])/(b[1]-a[1])+a[0]))hit=!hit}}return hit}}
function pointMatrix(point){{for(let i=(data.regions||[]).length-1;i>=0;i--){{const r=data.regions[i],b=r.template_rect,p=r.template_polygon;if((b&&point[0]>=b[0]&&point[0]<=b[0]+b[2]&&point[1]>=b[1]&&point[1]<=b[1]+b[3])||(p&&insidePolygon(point,p)))return r.matrix}}return data.matrix}}
function drawPoints(){{ctx.save();ctx.setTransform(...routeTransform());ctx.font=`${{Math.max(12,22/zoom)}}px Segoe UI`;ctx.lineWidth=Math.max(.8,2/zoom);for(let i=0;i<data.route_points.length;i++){{const q=data.route_points[i],p=data.template_points[i],m=pointMatrix(p),pred=[m[0][0]*p[0]+m[0][1]*p[1]+m[0][2],m[1][0]*p[0]+m[1][1]*p[1]+m[1][2]],rad=7/zoom;ctx.fillStyle='#111';ctx.beginPath();ctx.arc(q[0],q[1],rad+2/zoom,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#ffe34e';ctx.beginPath();ctx.arc(q[0],q[1],rad,0,Math.PI*2);ctx.stroke();ctx.fillStyle='#ffe34e';ctx.fillText(String(i+1),q[0]+10/zoom,q[1]-9/zoom);ctx.strokeStyle='#36e8ff';ctx.beginPath();ctx.moveTo(pred[0]-rad,pred[1]);ctx.lineTo(pred[0]+rad,pred[1]);ctx.moveTo(pred[0],pred[1]-rad);ctx.lineTo(pred[0],pred[1]+rad);ctx.stroke()}}ctx.restore()}}
function fit(){{if(!ready)return;const pad=36;zoom=Math.min((canvas.width-pad*2)/routeImage.width,(canvas.height-pad*2)/routeImage.height);panX=routeImage.width/2;panY=routeImage.height/2;render()}}
function setMode(next){{mode=next;blinking=false;clearInterval(timer);if(next==='blink'){{blinking=true;timer=setInterval(()=>{{blinking=!blinking;render()}},500)}}document.querySelectorAll('#overlay,#checker,#blink').forEach(e=>e.classList.toggle('active',e.id===next));render()}}
async function saveApproved(){{if(!data.save_url||saveButton.disabled)return;saveButton.disabled=true;saveStatus.textContent='正在写入...';try{{const res=await fetch(data.save_url,{{method:'POST'}});const reply=await res.json();if(!res.ok||!reply.ok)throw new Error(reply.error||`HTTP ${{res.status}}`);saveButton.classList.add('saved');saveButton.textContent='已写入程序';saveStatus.textContent=`已替换 ${{reply.map_id}} -> ${{reply.target}}`}}catch(err){{saveButton.disabled=false;saveStatus.textContent=`写入失败：${{err.message||err}}`}}}}
async function saveRedraw(){{if(!data.redraw_save_url||saveRedrawButton.disabled)return;saveRedrawButton.disabled=true;saveStatus.textContent='正在保存重绘配准矩阵...';try{{const res=await fetch(data.redraw_save_url,{{method:'POST'}});const reply=await res.json();if(!res.ok||!reply.ok)throw new Error(reply.error||`HTTP ${{res.status}}`);saveRedrawButton.classList.add('saved');saveRedrawButton.textContent='已用于重绘配准';saveStatus.textContent=`已保存 ${{reply.map_id}} -> ${{reply.target}}`}}catch(err){{saveRedrawButton.disabled=false;saveStatus.textContent=`重绘配准保存失败：${{err.message||err}}`}}}}
function render(){{ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle='#050607';ctx.fillRect(0,0,canvas.width,canvas.height);if(!ready)return;ctx.setTransform(...routeTransform());ctx.drawImage(routeImage,0,0);if(mode==='blink'){{if(blinking)drawTemplate(1)}}else drawTemplate(Number(alpha.value)/100);if(points.checked)drawPoints();status.textContent=`${{data.title}}  点对=${{data.template_points.length}}  分区=${{(data.regions||[]).length}}  缩放=${{(zoom*100).toFixed(0)}}%`}}
canvas.addEventListener('wheel',event=>{{if(!ready)return;event.preventDefault();const rect=canvas.getBoundingClientRect(),x=(event.clientX-rect.left)*(canvas.width/rect.width),y=(event.clientY-rect.top)*(canvas.height/rect.height),before=[(x-canvas.width/2)/zoom+panX,(y-canvas.height/2)/zoom+panY],factor=event.deltaY<0?1.15:1/1.15;zoom=Math.max(.03,Math.min(20,zoom*factor));panX=before[0]-(x-canvas.width/2)/zoom;panY=before[1]-(y-canvas.height/2)/zoom;render()}},{{passive:false}});
canvas.addEventListener('pointerdown',event=>{{if(event.button!==2)return;dragging=true;lastX=event.clientX;lastY=event.clientY;canvas.setPointerCapture(event.pointerId);canvas.classList.add('drag')}});canvas.addEventListener('pointermove',event=>{{if(!dragging)return;panX-=(event.clientX-lastX)*(canvas.width/canvas.getBoundingClientRect().width)/zoom;panY-=(event.clientY-lastY)*(canvas.height/canvas.getBoundingClientRect().height)/zoom;lastX=event.clientX;lastY=event.clientY;render()}});canvas.addEventListener('pointerup',()=>{{dragging=false;canvas.classList.remove('drag')}});canvas.addEventListener('contextmenu',event=>event.preventDefault());canvas.addEventListener('dblclick',fit);document.addEventListener('keydown',event=>{{if(event.code==='Space'){{event.preventDefault();setMode('blink')}}}});routeImage.onload=()=>{{if(templateImage.complete){{ready=true;fit()}}}};templateImage.onload=()=>{{if(routeImage.complete){{ready=true;fit()}}}};routeImage.src=data.route;templateImage.src=data.template;resize();
</script></body></html>"""
    output_path.write_text(page, encoding="utf-8")
    return output_path


class AffineReviewWindow:
    def __init__(self, title: str, template: np.ndarray, route: np.ndarray, matrix: np.ndarray, regions: list[dict] | None = None) -> None:
        self.title = title
        self.template = template
        self.route = route
        self.matrix = matrix
        self.regions = list(regions or [])
        self.alpha = 0.52
        self.checker = False
        self.zoom = 1.0
        self.center = [route.shape[1] / 2.0, route.shape[0] / 2.0]
        self.drag: tuple[int, int, float, float] | None = None
        self.window = f"{title}_alignment_review"

    def _view(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        view_w, view_h = width / self.zoom, height / self.zoom
        self.center[0] = max(view_w / 2.0, min(width - view_w / 2.0, self.center[0]))
        self.center[1] = max(view_h / 2.0, min(height - view_h / 2.0, self.center[1]))
        x0 = int(max(0, round(self.center[0] - view_w / 2.0)))
        y0 = int(max(0, round(self.center[1] - view_h / 2.0)))
        x1 = int(min(width, round(self.center[0] + view_w / 2.0)))
        y1 = int(min(height, round(self.center[1] + view_h / 2.0)))
        crop = image[y0:y1, x0:x1]
        return cv2.resize(crop, (1400, 850), interpolation=cv2.INTER_AREA if self.zoom < 1.0 else cv2.INTER_LINEAR)

    def _mouse(self, event: int, x: int, y: int, flags: int, _param: object) -> None:
        if event == cv2.EVENT_MOUSEWHEEL:
            self.zoom = max(0.15, min(18.0, self.zoom * (1.25 if flags > 0 else 0.8)))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.drag = (x, y, self.center[0], self.center[1])
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            start_x, start_y, old_x, old_y = self.drag
            self.center = [old_x - (x - start_x) * self.route.shape[1] / (1400 * self.zoom), old_y - (y - start_y) * self.route.shape[0] / (850 * self.zoom)]
        elif event == cv2.EVENT_RBUTTONUP:
            self.drag = None

    def run(self) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 1400, 850)
        cv2.setMouseCallback(self.window, self._mouse)
        try:
            while True:
                canvas = make_partitioned_overlay(self.route, self.template, self.matrix, self.regions, self.alpha, self.checker)
                view = self._view(canvas)
                mode = "棋盘格" if self.checker else f"叠加 alpha={self.alpha:.2f}"
                cv2.putText(view, f"{self.title}  {mode}  regions={len(self.regions)}  zoom={self.zoom:.2f}x", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(view, "Wheel zoom | Right-drag pan | C checker | +/- alpha | 0 fit | Esc close", (16, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(self.window, view)
                key = cv2.waitKeyEx(30)
                if key in (27, ord("q"), ord("Q")):
                    return
                if key in (ord("c"), ord("C")):
                    self.checker = not self.checker
                elif key in (ord("+"), ord("=")):
                    self.alpha = min(0.95, self.alpha + 0.04)
                elif key in (ord("-"), ord("_")):
                    self.alpha = max(0.05, self.alpha - 0.04)
                elif key == ord("0"):
                    self.zoom = 1.0
                    self.center = [self.route.shape[1] / 2.0, self.route.shape[0] / 2.0]
        finally:
            cv2.destroyWindow(self.window)


class UniversalRouteAffineCalibrator(tk.Tk):
    def __init__(
        self,
        *,
        profile: str = "difficulty",
        version: str = "zhanshi",
        map_id: str = "",
        floor: str = "1st",
    ) -> None:
        super().__init__()
        self.title("统一路线图仿射精细标定")
        self.geometry("720x330")
        self.resizable(False, False)
        self.project = load_project_config(app_config_path=ROOT / "config" / "config.json")
        self.profile_var = tk.StringVar(value=profile)
        self.version_var = tk.StringVar(value=version)
        self.layout_var = tk.StringVar(value=map_id.rsplit("_", 1)[0] if map_id else "")
        self.floor_var = tk.StringVar(value=floor)
        self.status_var = tk.StringVar(value="选择目标后打开精细点对标定。")
        self._approval_records: dict[str, dict[str, Any]] = {}
        self._approval_server: ThreadingHTTPServer | None = None
        self._approval_server_thread: threading.Thread | None = None
        self._approval_base_url: str | None = None
        self._build()
        self._refresh_options()
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _close(self) -> None:
        if self._approval_server is not None:
            self._approval_server.shutdown()
            self._approval_server.server_close()
            self._approval_server = None
        self.destroy()

    def _build(self) -> None:
        frame = ttk.Frame(self, padding=18)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="难度").grid(row=0, column=0, sticky="w", pady=6)
        profile = ttk.Combobox(frame, textvariable=self.profile_var, state="readonly", values=list(PROFILE_LABELS), width=22)
        profile.grid(row=0, column=1, sticky="ew", padx=(10, 0))
        profile.bind("<<ComboboxSelected>>", lambda _event: self._refresh_options())
        ttk.Label(frame, text="目标版本").grid(row=1, column=0, sticky="w", pady=6)
        self.version_box = ttk.Combobox(frame, textvariable=self.version_var, state="readonly", width=22)
        self.version_box.grid(row=1, column=1, sticky="ew", padx=(10, 0))
        self.version_box.bind("<<ComboboxSelected>>", lambda _event: self._validate_context())
        ttk.Label(frame, text="布局").grid(row=2, column=0, sticky="w", pady=6)
        self.layout_box = ttk.Combobox(frame, textvariable=self.layout_var, state="readonly", width=22)
        self.layout_box.grid(row=2, column=1, sticky="ew", padx=(10, 0))
        self.layout_box.bind("<<ComboboxSelected>>", lambda _event: self._validate_context())
        ttk.Label(frame, text="楼层").grid(row=3, column=0, sticky="w", pady=6)
        self.floor_box = ttk.Combobox(frame, textvariable=self.floor_var, state="readonly", width=22)
        self.floor_box.grid(row=3, column=1, sticky="ew", padx=(10, 0))
        self.floor_box.bind("<<ComboboxSelected>>", lambda _event: self._validate_context())
        ttk.Button(frame, text="打开精细点对标定", command=self._calibrate).grid(row=4, column=0, columnspan=2, sticky="ew", pady=(18, 8))
        ttk.Label(frame, textvariable=self.status_var, anchor="w", justify="left", wraplength=640).grid(row=5, column=0, columnspan=2, sticky="ew")
        frame.columnconfigure(1, weight=1)

    def _refresh_options(self) -> None:
        profile = self.profile_var.get()
        versions = ["lianghapi", "zhanshi", "zhanshi_fast", "clean_template"] if profile == "difficulty" else ["clean_template", "zhanshi_fast", "zhanshi_full_coffin", "zhanshi", "lianghapi"]
        self.version_box["values"] = versions
        if self.version_var.get() not in versions:
            self.version_var.set(versions[0])
        layouts = [f"map_{number:02d}" for number in range(1, 29)] if profile == "difficulty" else [f"nightmare_{number:02d}" for number in range(1, 22)]
        self.layout_box["values"] = layouts
        if self.layout_var.get() not in layouts:
            self.layout_var.set(layouts[0])
        floors = ["1st", "2nd"] if profile == "difficulty" else ["b1", "1st", "2nd"]
        self.floor_box["values"] = floors
        if self.floor_var.get() not in floors:
            self.floor_var.set(floors[0])
        self._validate_context()

    def _context(self) -> CalibrationContext:
        profile, version, layout, floor = self.profile_var.get(), self.version_var.get(), self.layout_var.get(), self.floor_var.get()
        map_id = f"{layout}_{floor}"
        if profile == "difficulty":
            template_path = resolve_floor_template_path(self.project.app, map_id, floor)
        else:
            template_path = nightmare_template_path(self.project.app, layout, floor)
        if template_path is None:
            raise FileNotFoundError(f"未找到干净模板：{map_id}")
        target_path = route_path(self.project.app, profile, version, map_id)
        return CalibrationContext(profile, version, map_id, floor, template_path, target_path or template_path)

    def _validate_context(self) -> None:
        try:
            context = self._context()
            self.status_var.set(f"{PROFILE_LABELS[context.profile]} / {VERSION_LABELS[context.version]} / {context.map_id}\n模板：{context.template_path.name}    目标：{context.route_path.name}")
        except Exception as exc:
            self.status_var.set(f"素材不可用：{exc}")

    @staticmethod
    def _record_path(context: CalibrationContext) -> Path:
        return (
            ROOT
            / "assets"
            / "debug"
            / "universal_route_affine_calibration"
            / context.profile
            / context.version
            / context.map_id
            / "manual_precise_route_point_pairs.json"
        )

    def _runtime_affine_path(self, context: CalibrationContext) -> Path | None:
        app = self.project.app
        if context.version == "clean_template":
            return None
        if context.profile == "nightmare":
            if context.version == "lianghapi":
                key, default = "nightmare_lianghapi_route_affine_path", "config/nightmare_lianghapi_route_map_affines.json"
            elif context.version == "zhanshi_full_coffin":
                key, default = "nightmare_zhanshi_full_coffin_route_affine_path", "config/nightmare_zhanshi_full_coffin_route_map_affines.json"
            elif context.version in {"zhanshi", "zhanshi_fast"}:
                key = "nightmare_zhanshi_fast_route_affine_path"
                default = str(app.get("nightmare_zhanshi_route_affine_path", "config/nightmare_zhanshi_route_map_affines.json"))
            else:
                return None
            return resolve_config_path(ROOT, str(app.get(key, default)))
        if context.version == "zhanshi_fast":
            return resolve_config_path(ROOT, str(app.get("difficulty_zhanshi_fast_route_affine_path", "config/zhanshi_fast_route_map_affines.json")))
        if context.version in {"zhanshi", "zhanshi_full_coffin"}:
            default = str(app.get("zhanshi_route_affine_path", "config/zhanshi_route_map_affines.json"))
            configured = app.get("difficulty_zhanshi_full_coffin_route_affine_path", default)
            return resolve_config_path(ROOT, str(configured))
        return None

    def _start_approval_server(self) -> None:
        if self._approval_server is not None and self._approval_base_url is not None:
            return
        app = self

        class ApprovalHandler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None:
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self) -> None:
                self._send_json(200, {"ok": True})

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path not in {"/approve", "/apply-redraw"}:
                    self._send_json(404, {"ok": False, "error": "unknown endpoint"})
                    return
                token = parse_qs(parsed.query).get("token", [""])[0]
                record = app._approval_records.get(token)
                if record is None:
                    self._send_json(404, {"ok": False, "error": "approval token expired or invalid"})
                    return
                try:
                    result = app._write_runtime_affine(record) if parsed.path == "/approve" else app._write_redraw_structure_affine(record)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})

        server = ThreadingHTTPServer(("127.0.0.1", 0), ApprovalHandler)
        self._approval_server = server
        self._approval_base_url = f"http://127.0.0.1:{server.server_address[1]}"
        self._approval_server_thread = threading.Thread(
            target=server.serve_forever,
            name="route-affine-approval-server",
            daemon=True,
        )
        self._approval_server_thread.start()

    def _approval_url(self, context: CalibrationContext, payload: dict[str, Any], record_path: Path) -> str | None:
        target_path = self._runtime_affine_path(context)
        if target_path is None:
            return None
        self._start_approval_server()
        if self._approval_base_url is None:
            return None
        token = secrets.token_urlsafe(24)
        self._approval_records[token] = {
            "context": context,
            "payload": payload,
            "record_path": record_path,
            "target_path": target_path,
        }
        return f"{self._approval_base_url}/approve?token={token}"

    def _redraw_approval_url(self, context: CalibrationContext, payload: dict[str, Any], record_path: Path) -> str | None:
        if context.profile != "nightmare":
            return None
        match = re.fullmatch(r"nightmare_(\d+)_(b1|1st|2nd)", context.map_id)
        if match is None or not 19 <= int(match.group(1)) <= 21:
            return None
        self._start_approval_server()
        if self._approval_base_url is None:
            return None
        token = secrets.token_urlsafe(24)
        self._approval_records[token] = {
            "context": context,
            "payload": payload,
            "record_path": record_path,
            "target_path": REDRAW_STRUCTURE_AFFINES_PATH,
        }
        return f"{self._approval_base_url}/apply-redraw?token={token}"

    def _write_runtime_affine(self, record: dict[str, Any]) -> dict[str, Any]:
        context = record["context"]
        payload = record["payload"]
        target_path = Path(record["target_path"])
        ensure_dir(target_path.parent)
        data: dict[str, Any]
        if target_path.is_file():
            data = json.loads(target_path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise RuntimeError(f"运行配置格式无效：{target_path}")
            backup_path = target_path.with_name(f"{target_path.name}.bak_{timestamp()}")
            shutil.copy2(target_path, backup_path)
        else:
            data = {
                "version": 3,
                "description": "Runtime route map affine transforms written from manual visual approval.",
                "created_at": timestamp(),
                "maps": {},
            }
            backup_path = None
        maps = data.get("maps")
        if not isinstance(maps, dict):
            maps = {}
            data["maps"] = maps
        maps[context.map_id] = {
            "route_image": payload["route_image"],
            "template_image": payload["template_image"],
            "matrix": payload["matrix"],
            "template_points": payload["template_points"],
            "route_points": payload["route_points"],
            "regions": payload.get("regions", []),
            "source": "manual_precise_visual_approval",
            "source_record": str(record["record_path"]),
            "approved_at": timestamp(),
        }
        data["updated_at"] = timestamp()
        target_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {
            "map_id": context.map_id,
            "target": str(target_path),
            "backup": str(backup_path) if backup_path is not None else None,
        }

    def _write_redraw_structure_affine(self, record: dict[str, Any]) -> dict[str, Any]:
        context = record["context"]
        payload = record["payload"]
        target_path = Path(record["target_path"])
        ensure_dir(target_path.parent)
        if target_path.is_file():
            data = json.loads(target_path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise RuntimeError(f"重绘配准配置格式无效：{target_path}")
            backup_path = target_path.with_name(f"{target_path.name}.bak_{timestamp()}")
            shutil.copy2(target_path, backup_path)
        else:
            data = {
                "version": 1,
                "description": "Manual template-to-route matrices for Nightmare 19-21 route redraw structure registration. Not used by runtime localization.",
                "created_at": timestamp(),
                "maps": {},
            }
            backup_path = None
        maps = data.get("maps")
        if not isinstance(maps, dict):
            maps = {}
            data["maps"] = maps
        version_maps = maps.get(context.version)
        if not isinstance(version_maps, dict):
            version_maps = {}
            maps[context.version] = version_maps
        version_maps[context.map_id] = {
            "profile": context.profile,
            "route_version": context.version,
            "floor": context.floor,
            "route_image": payload["route_image"],
            "template_image": payload["template_image"],
            "matrix": payload["matrix"],
            "template_points": payload["template_points"],
            "route_points": payload["route_points"],
            "regions": payload.get("regions", []),
            "source": "manual_redraw_structure_registration_approval",
            "source_record": str(record["record_path"]),
            "approved_at": timestamp(),
        }
        data["updated_at"] = timestamp()
        target_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        redraw_record_dir = ensure_dir(ROOT / "assets" / "debug" / "nightmare_19_21_route_redraw_manual_affines" / context.version / context.map_id)
        redraw_record_path = redraw_record_dir / "manual_redraw_structure_affine.json"
        redraw_record_path.write_text(json.dumps(version_maps[context.map_id], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {
            "map_id": context.map_id,
            "route_version": context.version,
            "target": str(target_path),
            "record": str(redraw_record_path),
            "backup": str(backup_path) if backup_path is not None else None,
        }

    def _load_saved_points(self, context: CalibrationContext) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[dict]]:
        path = self._record_path(context)
        if not path.is_file():
            return [], [], []
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if (
                data.get("profile") != context.profile
                or data.get("route_version") != context.version
                or data.get("map_id") != context.map_id
                or data.get("template_image") != str(context.template_path)
                or data.get("route_image") != str(context.route_path)
            ):
                return [], [], []
            template_points = data.get("template_points")
            route_points = data.get("route_points")
            if not isinstance(template_points, list) or not isinstance(route_points, list):
                return [], [], []
            pairs = [
                (tuple(map(float, source[:2])), tuple(map(float, target[:2])))
                for source, target in zip(template_points, route_points)
                if isinstance(source, list) and len(source) >= 2 and isinstance(target, list) and len(target) >= 2
            ]
            regions = data.get("regions")
            valid_regions = [region for region in regions if isinstance(region, dict)] if isinstance(regions, list) else []
            return [pair[0] for pair in pairs], [pair[1] for pair in pairs], valid_regions
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return [], [], []

    def _calibrate(self) -> None:
        try:
            context = self._context()
            template = imread_unicode(context.template_path)
            route = imread_unicode(context.route_path)
            if template is None or route is None:
                raise RuntimeError("无法读取模板或路线图")
        except Exception as exc:
            messagebox.showerror("无法打开", str(exc), parent=self)
            return
        title = f"{context.profile}_{context.version}_{context.map_id}_precise_point_pairs"
        saved_template_points, saved_route_points, saved_regions = self._load_saved_points(context)
        self.withdraw()
        try:
            calibrator = PointPairCalibrator(
                template,
                route,
                context.map_id,
                title,
                unknown_points=saved_template_points,
                template_points=saved_route_points,
                regions=saved_regions,
            )
            matrix = calibrator.run()
        finally:
            self.deiconify()
            self.lift()
        if matrix is None:
            self.status_var.set("点对标定已取消。")
            return
        count = min(len(calibrator.unknown_points), len(calibrator.template_points))
        output_dir = self._record_path(context).parent
        ensure_dir(output_dir)
        regions = calibrator.region_transforms()
        payload = {
            "version": 1,
            "profile": context.profile,
            "route_version": context.version,
            "map_id": context.map_id,
            "floor": context.floor,
            "description": "Manual precise template-to-route affine candidate. Use the visual review approval button to write it to runtime config.",
            "matrix": np.asarray(matrix, dtype=float).tolist(),
            "template_image": str(context.template_path),
            "route_image": str(context.route_path),
            "template_points": [[round(float(x), 3), round(float(y), 3)] for x, y in calibrator.unknown_points[:count]],
            "route_points": [[round(float(x), 3), round(float(y), 3)] for x, y in calibrator.template_points[:count]],
            "regions": regions,
            "created_at": timestamp(),
        }
        record_path = self._record_path(context)
        record_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        save_url = self._approval_url(context, payload, record_path)
        redraw_save_url = self._redraw_approval_url(context, payload, record_path)
        overlay = make_partitioned_overlay(route, template, matrix, regions, 0.52, False)
        imwrite_unicode(output_dir / "alignment_preview.png", overlay)
        review_path = write_high_resolution_review(
            output_dir / "alignment_review.html",
            title=title,
            template_path=context.template_path,
            route_path=context.route_path,
            matrix=matrix,
            template_points=calibrator.unknown_points[:count],
            route_points=calibrator.template_points[:count],
            regions=regions,
            save_url=save_url,
            redraw_save_url=redraw_save_url,
        )
        restored_note = "已恢复并更新" if saved_template_points else "已保存"
        approval_note = "验收页可一键写入主程序矩阵。" if save_url else "当前目标没有对应的主程序仿射配置写入入口。"
        redraw_note = "可另存为路线图重绘配准矩阵。" if redraw_save_url else "当前目标不属于 19-21 重绘配准保存范围。"
        self.status_var.set(f"{restored_note} {count} 组手动点对、{len(regions)} 个有效分区：{record_path.name}\n{approval_note} {redraw_note} 关闭检查页后再次打开同一目标即可继续修改；Ctrl+左键删点对，Shift+右键框选分区。")
        webbrowser.open_new_tab(review_path.resolve().as_uri())


def main() -> int:
    parser = argparse.ArgumentParser(description="Universal manual route affine calibrator.")
    parser.add_argument("--profile", default="difficulty")
    parser.add_argument("--version", default="zhanshi")
    parser.add_argument("--map-id", default="")
    parser.add_argument("--floor", default="1st")
    args = parser.parse_args()
    app = UniversalRouteAffineCalibrator(
        profile=args.profile,
        version=args.version,
        map_id=args.map_id,
        floor=args.floor,
    )
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
