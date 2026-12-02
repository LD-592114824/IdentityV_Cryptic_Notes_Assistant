"""Create a high-resolution interactive review page for runtime route affines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]


def file_url(path: Path) -> str:
    return "file:///" + quote(path.resolve().as_posix())


def record_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a pan/zoom affine review page from runtime or candidate matrices.")
    parser.add_argument(
        "--candidates",
        default=str(ROOT / "config" / "nightmare_zhanshi_route_map_affines_candidates.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "assets" / "debug" / "nightmare_zhanshi_route_affine_inspector"),
    )
    args = parser.parse_args()
    candidates_path = Path(args.candidates)
    payload = json.loads(candidates_path.read_text(encoding="utf-8-sig"))
    maps = payload.get("maps") if isinstance(payload, dict) else None
    if not isinstance(maps, dict) or not maps:
        raise RuntimeError(f"no affine maps found in {candidates_path}")

    def group_key(map_id: str, item: dict) -> tuple[str, str]:
        runtime_map_id = str(item.get("runtime_map_id") or map_id)
        layout_id = runtime_map_id.rsplit("_", 1)[0]
        return str(item.get("route_version") or "default"), layout_id

    groups: dict[tuple[str, str], list[tuple[str, dict]]] = {}
    for map_id, item in maps.items():
        if isinstance(item, dict):
            groups.setdefault(group_key(map_id, item), []).append((map_id, item))

    floor_order = {"b1": 0, "1st": 1, "2nd": 2}
    rows = []
    for map_id, item in sorted(maps.items()):
        if not isinstance(item, dict):
            continue
        matrix = item.get("matrix")
        template = item.get("template_image")
        route = item.get("route_image")
        if not isinstance(matrix, list) or not isinstance(template, str) or not isinstance(route, str):
            continue
        metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
        grouped = groups.get(group_key(map_id, item), [(map_id, item)])
        grouped.sort(key=lambda pair: floor_order.get(str(pair[1].get("runtime_map_id") or pair[0]).rsplit("_", 1)[-1], 99))
        layers = []
        for layer_id, layer in grouped:
            layer_matrix = layer.get("matrix")
            layer_template = layer.get("template_image")
            if not isinstance(layer_matrix, list) or not isinstance(layer_template, str):
                continue
            layers.append(
                {
                    "map_id": layer_id,
                    "template": file_url(record_path(layer_template)),
                    "matrix": layer_matrix,
                    "piecewise": layer.get("piecewise") if isinstance(layer.get("piecewise"), dict) else None,
                    "regions": layer.get("regions") if isinstance(layer.get("regions"), list) else [],
                }
            )
        rows.append(
            {
                "map_id": map_id,
                "template": file_url(record_path(template)),
                "route": file_url(record_path(route)),
                "layers": layers,
                "matrix": matrix,
                "piecewise": item.get("piecewise") if isinstance(item.get("piecewise"), dict) else None,
                "regions": item.get("regions") if isinstance(item.get("regions"), list) else [],
                "template_points": item.get("template_points", []),
                "route_points": item.get("route_points", []),
                "rms": float(metrics.get("rms_px", 0.0)),
                "span": metrics.get("source_span_fraction", []),
                "selected_model": str(item.get("selection", {}).get("selected_model", item.get("fit_model", ""))),
                "structure_residual": item.get("selection", {}).get("selected_structure_forward_residual_px"),
                "global_residual": item.get("model_candidates", {}).get("global_diagonal", {}).get("structure_forward_residual_px", metrics.get("structure_boundary_p95_route_px")),
                "automatic_piecewise_residual": item.get("model_candidates", {}).get("automatic_piecewise", {}).get("structure_forward_residual_px"),
                "manual_piecewise_residual": item.get("model_candidates", {}).get("existing_manual_piecewise", {}).get("structure_forward_residual_px"),
            }
        )
    if not rows:
        raise RuntimeError("no valid affine entries")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(rows, ensure_ascii=False)
    page = f"""<!doctype html>
<html lang=\"zh-CN\"><head><meta charset=\"utf-8\"><title>统一路线图高分辨率对齐检查</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#101216;color:#edf1f6;font-family:Segoe UI,Microsoft YaHei,sans-serif;overflow:hidden}}
#bar{{height:68px;display:flex;align-items:center;gap:10px;padding:10px 14px;background:#20242b;border-bottom:1px solid #353b46;flex-wrap:wrap}}
button,select,input{{font:14px Segoe UI,Microsoft YaHei,sans-serif}} button,select{{background:#2d333c;color:#edf1f6;border:1px solid #505866;border-radius:4px;padding:7px 10px}} button.active{{background:#176d8a;border-color:#50bde4}} label{{display:flex;align-items:center;gap:5px;color:#c8d0dc}} #status{{margin-left:4px;color:#d7dde7;white-space:nowrap}}
#stage{{height:calc(100vh - 68px);position:relative;background:#050607}} canvas{{display:block;width:100%;height:100%;cursor:grab}} canvas.drag{{cursor:grabbing}} #help{{position:absolute;right:14px;bottom:12px;padding:8px 10px;background:#111820cc;border:1px solid #3a4555;border-radius:4px;color:#c6d1e0;font-size:12px;pointer-events:none}}
body{{display:flex;flex-direction:column;height:100vh}}#bar{{height:auto;min-height:68px;flex-shrink:0}}#stage{{height:auto;flex:1;min-height:0}}#status{{white-space:normal;overflow-wrap:anywhere;font-size:12px}}
</style></head><body>
<div id=\"bar\"><button onclick=\"move(-1)\">上一张</button><button onclick=\"move(1)\">下一张</button><select id=\"maps\" onchange=\"choose(this.selectedIndex)\"></select><button id=\"overlay\" class=\"active\" onclick=\"setMode('overlay')\">透明叠加</button><button id=\"checker\" onclick=\"setMode('checker')\">棋盘格</button><button id=\"blink\" onclick=\"setMode('blink')\">闪烁比对</button><label>模板透明度 <input id=\"alpha\" type=\"range\" min=\"0\" max=\"100\" value=\"52\" oninput=\"render()\"></label><label><input id=\"points\" type=\"checkbox\" checked onchange=\"render()\">显示点对</label><button onclick=\"fit()\">适配画面</button><span id=\"status\"></span></div>
<div id=\"stage\"><canvas id=\"canvas\"></canvas><div id=\"help\">滚轮缩放 | 左键拖拽平移 | 双击适配 | ← → 切换布局 | 空格切换闪烁</div></div>
<script>
const rows={data}; let current=0, mode='overlay', blinking=false, timer=0;
const canvas=document.getElementById('canvas'), ctx=canvas.getContext('2d'), select=document.getElementById('maps');
const alpha=document.getElementById('alpha'), points=document.getElementById('points'), status=document.getElementById('status');
const routeImage=new Image(); let templateImage=null, layerImages=[]; let ready=false, zoom=1, panX=0, panY=0, dragging=false, lastX=0,lastY=0;
rows.forEach(r=>{{const o=document.createElement('option');o.textContent=r.map_id;select.appendChild(o)}});
function resize(){{const rect=canvas.getBoundingClientRect(), d=Math.max(1,window.devicePixelRatio||1);canvas.width=Math.round(rect.width*d);canvas.height=Math.round(rect.height*d);render()}}
window.addEventListener('resize',resize);
function setMode(next){{mode=next; blinking=false; clearInterval(timer); if(next==='blink'){{blinking=true;timer=setInterval(()=>{{blinking=!blinking;render()}},500)}};document.querySelectorAll('#overlay,#checker,#blink').forEach(e=>e.classList.toggle('active',e.id===next));render()}}
function transparentTemplate(image){{const surface=document.createElement('canvas');surface.width=image.naturalWidth;surface.height=image.naturalHeight;const context=surface.getContext('2d',{{willReadFrequently:true}});context.drawImage(image,0,0);const pixels=context.getImageData(0,0,surface.width,surface.height),data=pixels.data;for(let i=0;i<data.length;i+=4)if(Math.max(data[i],data[i+1],data[i+2])<=18)data[i+3]=0;context.putImageData(pixels,0,0);return surface}}
function load(){{ready=false;const row=rows[current],layers=row.layers&&row.layers.length?row.layers:[{{map_id:row.map_id,template:row.template,matrix:row.matrix,piecewise:row.piecewise,regions:row.regions}}];let loaded=0;const total=layers.length+1;layerImages=new Array(layers.length);const done=()=>{{if(++loaded===total){{const selected=layers.findIndex(layer=>layer.map_id===row.map_id);templateImage=layerImages[selected>=0?selected:0];ready=true;fit()}}}};routeImage.onload=done;routeImage.src=row.route;layers.forEach((layer,index)=>{{const image=new Image();image.onload=()=>{{layerImages[index]=transparentTemplate(image);done()}};image.src=layer.template}});status.textContent='正在读取三层完整重建图…'}}
function choose(index){{current=(index+rows.length)%rows.length;select.selectedIndex=current;load()}} function move(delta){{choose(current+delta)}}
function fit(){{if(!ready)return;const pad=36;zoom=Math.min((canvas.width-pad*2)/routeImage.width,(canvas.height-pad*2)/routeImage.height);panX=routeImage.width/2;panY=routeImage.height/2;render()}}
function routeTransform(){{return [zoom,0,0,zoom,canvas.width/2-panX*zoom,canvas.height/2-panY*zoom]}}
function drawMatrix(m,crop,opacity,source=templateImage){{ctx.save();ctx.setTransform(...routeTransform());ctx.globalAlpha=opacity;ctx.transform(m[0][0],m[1][0],m[0][1],m[1][1],m[0][2],m[1][2]);if(crop)ctx.drawImage(source,crop[0],crop[1],crop[2],crop[3],crop[0],crop[1],crop[2],crop[3]);else ctx.drawImage(source,0,0);ctx.restore()}}
function drawRegion(region,opacity){{if(region.template_rect){{drawMatrix(region.matrix,region.template_rect,opacity);return}}const p=region.template_polygon;if(!p||p.length<3)return;ctx.save();ctx.setTransform(...routeTransform());ctx.globalAlpha=opacity;const m=region.matrix;ctx.transform(m[0][0],m[1][0],m[0][1],m[1][1],m[0][2],m[1][2]);ctx.beginPath();ctx.moveTo(p[0][0],p[0][1]);for(let i=1;i<p.length;i++)ctx.lineTo(p[i][0],p[i][1]);ctx.closePath();ctx.clip();ctx.drawImage(templateImage,0,0);ctx.restore()}}
function drawTemplate(opacity){{const row=rows[current];if(row.layers&&row.layers.length>1){{row.layers.forEach((layer,index)=>drawMatrix(layer.matrix,null,opacity,layerImages[index]));return}}const piecewise=row.piecewise;if(!piecewise){{drawMatrix(row.matrix,null,opacity);for(const region of row.regions||[])if(region.matrix)drawRegion(region,Math.min(1,opacity+.25));return}}const horizontal=piecewise.axis==='x'||piecewise.type==='horizontal_blend_diagonal_affines';const firstMatrix=piecewise.first_matrix||(horizontal?piecewise.left_matrix:piecewise.upper_matrix),secondMatrix=piecewise.second_matrix||(horizontal?piecewise.right_matrix:piecewise.lower_matrix),blend=piecewise.source_blend||(horizontal?piecewise.source_x_blend:piecewise.source_y_blend),[blendStart,blendEnd]=blend;const strip=2,width=templateImage.width,height=templateImage.height,extent=horizontal?width:height;for(let offset=0;offset<extent;offset+=strip){{const center=offset+strip/2;const weight=center<=blendStart?0:center>=blendEnd?1:(center-blendStart)/(blendEnd-blendStart);const m=[firstMatrix[0].map((v,i)=>v+(secondMatrix[0][i]-v)*weight),firstMatrix[1].map((v,i)=>v+(secondMatrix[1][i]-v)*weight)];drawMatrix(m,horizontal?[offset,0,Math.min(strip,width-offset),height]:[0,offset,width,Math.min(strip,height-offset)],opacity)}}}}
function drawChecker(){{const row=rows[current];if((row.layers&&row.layers.length>1)||row.piecewise||(row.regions||[]).length){{drawTemplate(1);return}}const size=Math.max(35,160/zoom),left=Math.floor((panX-canvas.width/(2*zoom))/size)*size,top=Math.floor((panY-canvas.height/(2*zoom))/size)*size,right=panX+canvas.width/(2*zoom),bottom=panY+canvas.height/(2*zoom);ctx.save();ctx.setTransform(...routeTransform());ctx.beginPath();for(let y=top;y<bottom;y+=size)for(let x=left;x<right;x+=size)if(((Math.floor(x/size)+Math.floor(y/size))&1)===0)ctx.rect(x,y,size,size);ctx.clip();const m=row.matrix;ctx.transform(m[0][0],m[1][0],m[0][1],m[1][1],m[0][2],m[1][2]);ctx.drawImage(templateImage,0,0);ctx.restore()}}
function insidePolygon(point,polygon){{let hit=false;for(let i=0,j=polygon.length-1;i<polygon.length;j=i++){{const a=polygon[i],b=polygon[j];if(((a[1]>point[1])!==(b[1]>point[1]))&&(point[0]<(b[0]-a[0])*(point[1]-a[1])/(b[1]-a[1])+a[0]))hit=!hit}}return hit}}
function matrixForPoint(row,point){{for(let i=(row.regions||[]).length-1;i>=0;i--){{const r=row.regions[i],b=r.template_rect,p=r.template_polygon;if((b&&point[0]>=b[0]&&point[0]<=b[0]+b[2]&&point[1]>=b[1]&&point[1]<=b[1]+b[3])||(p&&insidePolygon(point,p)))return r.matrix}}return row.matrix}}
function drawPoints(){{const row=rows[current];ctx.save();ctx.setTransform(...routeTransform());ctx.font=`${{Math.max(12,22/zoom)}}px Segoe UI`;ctx.lineWidth=Math.max(.8,2/zoom);row.route_points.forEach((p,i)=>{{const r=7/zoom,q=row.template_points[i],m=matrixForPoint(row,q),pred=[m[0][0]*q[0]+m[0][1]*q[1]+m[0][2],m[1][0]*q[0]+m[1][1]*q[1]+m[1][2]];ctx.fillStyle='#111';ctx.beginPath();ctx.arc(p[0],p[1],r+2/zoom,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#ffe34e';ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.stroke();ctx.fillStyle='#ffe34e';ctx.fillText(String(i+1),p[0]+10/zoom,p[1]-9/zoom);ctx.strokeStyle='#36e8ff';ctx.beginPath();ctx.moveTo(pred[0]-r,pred[1]);ctx.lineTo(pred[0]+r,pred[1]);ctx.moveTo(pred[0],pred[1]-r);ctx.lineTo(pred[0],pred[1]+r);ctx.stroke()}});ctx.restore()}}
function residual(value){{return value===null||value===undefined?'-':Number.isFinite(Number(value))?Number(value).toFixed(3):'-'}}
function render(){{const w=canvas.width,h=canvas.height;ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle='#050607';ctx.fillRect(0,0,w,h);if(!ready)return;ctx.setTransform(...routeTransform());ctx.drawImage(routeImage,0,0);if(mode==='checker')drawChecker();else if(mode==='blink'){{if(blinking)drawTemplate(1)}}else drawTemplate(Number(alpha.value)/100);if(points.checked)drawPoints();const row=rows[current];status.textContent=`${{current+1}}/${{rows.length}}  ${{row.map_id}}  最终=${{row.selected_model}}  局部分区=${{(row.regions||[]).length}}  结构残差: 全局=${{residual(row.global_residual)}} 自动分区=${{residual(row.automatic_piecewise_residual)}} 人工分区=${{residual(row.manual_piecewise_residual)}}  缩放=${{(zoom*100).toFixed(0)}}%`;}}
canvas.addEventListener('wheel',event=>{{if(!ready)return;event.preventDefault();const rect=canvas.getBoundingClientRect(),x=(event.clientX-rect.left)*(canvas.width/rect.width),y=(event.clientY-rect.top)*(canvas.height/rect.height),before=[(x-canvas.width/2)/zoom+panX,(y-canvas.height/2)/zoom+panY],factor=event.deltaY<0?1.15:1/1.15;zoom=Math.max(.03,Math.min(20,zoom*factor));panX=before[0]-(x-canvas.width/2)/zoom;panY=before[1]-(y-canvas.height/2)/zoom;render()}},{{passive:false}});
canvas.addEventListener('pointerdown',event=>{{dragging=true;lastX=event.clientX;lastY=event.clientY;canvas.setPointerCapture(event.pointerId);canvas.classList.add('drag')}});canvas.addEventListener('pointermove',event=>{{if(!dragging)return;panX-=(event.clientX-lastX)*(canvas.width/canvas.getBoundingClientRect().width)/zoom;panY-=(event.clientY-lastY)*(canvas.height/canvas.getBoundingClientRect().height)/zoom;lastX=event.clientX;lastY=event.clientY;render()}});canvas.addEventListener('pointerup',()=>{{dragging=false;canvas.classList.remove('drag')}});canvas.addEventListener('dblclick',fit);document.addEventListener('keydown',event=>{{if(event.key==='ArrowLeft')move(-1);if(event.key==='ArrowRight')move(1);if(event.code==='Space'){{event.preventDefault();setMode('blink')}}}});const requested=new URLSearchParams(location.search).get('map');const requestedIndex=rows.findIndex(row=>row.map_id===requested);resize();choose(requestedIndex>=0?requestedIndex:0);
</script></body></html>"""
    output = output_dir / "index.html"
    output.write_text(page, encoding="utf-8")
    print(output)
    print(f"entries={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
