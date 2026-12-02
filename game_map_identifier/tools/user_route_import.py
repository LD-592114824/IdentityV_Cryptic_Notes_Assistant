"""User-facing offline route importer. No arguments starts the file-picker UI."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import queue
import sys
import threading
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.route_reconstruction import (MODES, read_image, template_catalog,
    reconstruct, export_result)


def run(args, progress=print):
    selected_floors = None
    if getattr(args, 'pairing', None):
        from src.route_pairing import confirmed_candidate
        if not getattr(args, 'confirm_pairing', None):
            raise ValueError('请查看配对预览，再用 --confirm-pairing 指定候选。')
        report, candidate = confirmed_candidate(ROOT, args.pairing, args.confirm_pairing)
        if any((args.mode, args.map, args.floor, args.input, args.points)):
            raise ValueError('使用配对报告时无需再指定模式/编号/楼层/原图/对应点，避免混用另一张图。')
        args.mode, args.map, args.input = candidate['mode'], candidate['map_id'], report['source_file']
        selected_floors = [row['floor'] for row in candidate['floors']]
    catalog = template_catalog(ROOT, args.mode)
    number = str(int(args.map)).zfill(2)
    floors = selected_floors if selected_floors is not None else [f for (m, f) in catalog
        if m == number and (args.floor == 'all' or f == args.floor)]
    if not floors:
        raise ValueError('所选地图/楼层没有干净模板（磷光症困难 06 暂缺）。')
    if len(floors) > 1 and any((args.points, args.include_mask, args.exclude_mask)):
        raise ValueError('对应点/修正掩膜仅适用于单楼层任务，请逐层处理。')
    route_path = Path(args.input).resolve()
    route = read_image(route_path)
    points = json.loads(Path(args.points).read_text(encoding='utf-8')) if args.points else None
    masks = [read_image(Path(p))[:, :, 0] if p else None for p in (args.include_mask, args.exclude_mask)]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if selected_floors is not None:
        (output/'confirmed_pairing.json').write_text(json.dumps(dict(source_sha256=report['source_sha256'],
            candidate=candidate, confirmed=True), ensure_ascii=False, indent=2), encoding='utf-8')
    jobs = []
    for index, floor in enumerate(floors):
        progress(f'正在处理 {number} / {floor}（{index+1}/{len(floors)}）…')
        target = output / f'{number}_{floor}'
        try:
            template_path = catalog[(number, floor)]
            if points:
                for field, actual in [('template_file', template_path), ('route_file', route_path)]:
                    if points.get(field) and Path(points[field]).resolve() != actual.resolve():
                        raise ValueError('对应点文件来自另一张图，请重新选择对应点。')
            template = read_image(template_path)
            result = reconstruct(template, route, point_pairs=points, threshold=args.threshold,
                margin=args.margin, include_mask=masks[0], exclude_mask=masks[1])
            manifest = export_result(result, template, template_path, route_path, target,
                dict(mode=args.mode, map_id=number, floor=floor, point_pairs=points,
                     include_mask_file=args.include_mask, exclude_mask_file=args.exclude_mask))
            jobs.append(dict(floor=floor, status=manifest['status'], output=str(target)))
            progress(f'{floor}：已生成待核对预览，匹配内点 {manifest["inliers"]}，标注像素 {manifest["annotation_pixels"]}')
        except Exception as exc:
            jobs.append(dict(floor=floor, status='failed', error=str(exc)))
            progress(f'{floor}：未生成可用结果：{exc}')
    (output/'batch.json').write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding='utf-8')
    import html
    rows = ''.join('<li>' + html.escape(job['floor']) + '：' +
        (f'<a href="{number}_{job["floor"]}/preview.html">查看重建预览（待核对）</a>'
         if job['status'] != 'failed' else html.escape(job['error'])) + '</li>' for job in jobs)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>路线导入结果</title>'
        '<body style="background:#111b25;color:#ddd;font:18px sans-serif;padding:36px">'
        '<style>a{color:#65d9ce}li{margin:20px}</style><h1>路线导入结果</h1>'
        '<p>所有成果须人工核对；未替换程序资源。</p><ul>'+rows+'</ul>', encoding='utf-8')
    return jobs


def parser():
    p = argparse.ArgumentParser(description='将自定义路线图的标注重建到现有干净底图；不安装到程序。')
    p.add_argument('--gui', action='store_true')
    p.add_argument('--auto-match', action='store_true', help='自动搜索地图编号与楼层，只生成原图/配对预览')
    p.add_argument('--pairing', help='已核对的 pairing.json；仅处理报告中识别到的楼层')
    p.add_argument('--confirm-pairing', help='明确选择候选，例如 phosphorosis-nightmare:09')
    p.add_argument('--mode', choices=list(MODES))
    p.add_argument('--map', help='现有模板编号，如 12')
    p.add_argument('--floor', help='厄运之女：b1/1st/2nd；磷光症：-1/-2/-3/-4；合图选 all')
    p.add_argument('--input', help='用户路线图文件')
    p.add_argument('--output', help='新输出目录（必须尚不存在）')
    p.add_argument('--points', help='对应点 JSON：template 和 route 两组原图像素坐标')
    p.add_argument('--include-mask', help='与干净底图等大的修正掩膜，白色强制保留')
    p.add_argument('--exclude-mask', help='与干净底图等大的修正掩膜，白色删除；优先于保留')
    p.add_argument('--threshold', type=float, default=22., help='配色校正后的色差阈值，默认22')
    p.add_argument('--margin', type=int, default=90, help='结构外标注保留距离，模板像素，默认90')
    return p


def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    app = tk.Tk()
    app.title('自定义路线重建 · 离线工具')
    app.geometry('820x670')
    app.minsize(720, 620)
    frame = ttk.Frame(app, padding=24)
    frame.pack(fill='both', expand=True)
    frame.columnconfigure(1, weight=1)
    ttk.Label(frame, text='将喜欢的路线重建到干净底图', font=('Microsoft YaHei UI', 17)).grid(
        row=0, column=0, columnspan=3, sticky='w', pady=(0, 8))
    ttk.Label(frame, text='按地图结构对齐，保留原配色。生成预览后请核对路线；不会直接替换软件资源。',
              wraplength=740).grid(row=1, column=0, columnspan=3, sticky='w', pady=(0, 18))
    mode = tk.StringVar(value=list(MODES.values())[0])
    number = tk.StringVar()
    floor = tk.StringVar()
    source = tk.StringVar()
    destination = tk.StringVar(value=str(Path.home()/'Desktop'/'自定义路线重建'))
    point_file = tk.StringVar()
    threshold = tk.StringVar(value='22')
    margin = tk.StringVar(value='90')
    def combo(row, label, variable, values):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', padx=(0, 12), pady=7)
        item = ttk.Combobox(frame, textvariable=variable, values=values, state='readonly')
        item.grid(row=row, column=1, columnspan=2, sticky='ew')
        return item
    mode_box = combo(2, '模式', mode, list(MODES.values()))
    number_box = combo(3, '地图编号', number, [])
    floor_box = combo(4, '楼层', floor, [])
    def refresh(*_):
        key = next(k for k, v in MODES.items() if v == mode.get())
        catalog = template_catalog(ROOT, key)
        numbers = sorted({m for m, f in catalog})
        number_box['values'] = numbers
        number.set(number.get() if number.get() in numbers else numbers[0] if numbers else '')
        floors = ['all'] + [f for m, f in catalog if m == number.get()]
        floor_box['values'] = floors
        floor.set(floor.get() if floor.get() in floors else floors[1] if len(floors)>1 else 'all')
    mode_box.bind('<<ComboboxSelected>>', refresh)
    number_box.bind('<<ComboboxSelected>>', refresh)
    refresh()
    def path_row(row, label, variable, directory=False):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', padx=(0, 12), pady=7)
        ttk.Entry(frame, textvariable=variable).grid(row=row, column=1, sticky='ew')
        def choose():
            value = (filedialog.askdirectory() if directory else filedialog.askopenfilename(
                filetypes=[('图片或对应点', '*.png *.jpg *.jpeg *.bmp *.webp *.json'), ('所有文件', '*.*')]))
            if value:
                variable.set(value)
        ttk.Button(frame, text='选择…', command=choose).grid(row=row, column=2, padx=(8, 0))
    path_row(5, '路线图', source)
    path_row(6, '保存位置', destination, True)
    path_row(7, '对应点（可选）', point_file)
    tuning = ttk.Frame(frame)
    tuning.grid(row=8, column=0, columnspan=3, sticky='ew', pady=8)
    ttk.Label(tuning, text='色差阈值').pack(side='left')
    ttk.Entry(tuning, textvariable=threshold, width=6).pack(side='left', padx=(8, 24))
    ttk.Label(tuning, text='结构外保留距离').pack(side='left')
    ttk.Entry(tuning, textvariable=margin, width=6).pack(side='left', padx=8)
    def manual_points():
        try:
            if floor.get()=='all':
                raise ValueError('请先选择一个具体楼层。')
            if not Path(source.get()).is_file():
                raise ValueError('请先选择路线图。')
            key=next(k for k,v in MODES.items() if v==mode.get())
            template=template_catalog(ROOT,key)[number.get(),floor.get()]
            from route_point_picker import pick_points
            pick_points(app,template,Path(source.get()),point_file.set)
        except Exception as exc:
            messagebox.showerror('无法选择对应点',str(exc))
    ttk.Button(tuning,text='手动点选对应点…',command=manual_points).pack(side='right')
    ttk.Label(frame, text='all 用于含多个楼层的合图；单层图请选择对应楼层。配准失败可用至少4组对应点辅助。',
              wraplength=740).grid(row=9, column=0, columnspan=3, sticky='w')
    bar = ttk.Progressbar(frame, mode='indeterminate')
    bar.grid(row=10, column=0, columnspan=3, sticky='ew', pady=12)
    log = tk.Text(frame, height=9, wrap='word', state='disabled')
    log.grid(row=11, column=0, columnspan=3, sticky='nsew')
    frame.rowconfigure(11, weight=1)
    events = queue.Queue()
    active = [False]
    def start():
        if active[0]:
            return
        try:
            args = parser().parse_args([])
            args.mode = next(k for k, v in MODES.items() if v == mode.get())
            args.map, args.floor, args.input = number.get(), floor.get(), source.get()
            if not Path(args.input).is_file():
                raise ValueError('请先选择路线图文件。')
            args.threshold, args.margin = float(threshold.get()), int(margin.get())
            args.points = point_file.get() or None
            args.output = str(Path(destination.get()) / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + args.mode))
            active[0] = True
            button.config(state='disabled')
            bar.start()
        except Exception as exc:
            messagebox.showerror('请检查输入', str(exc))
            return
        def worker():
            try:
                jobs = run(args, lambda text: events.put(('log', text)))
                events.put(('done', (args.output, jobs)))
            except Exception as exc:
                events.put(('error', str(exc)))
        threading.Thread(target=worker, daemon=False).start()
    button = ttk.Button(frame, text='生成重建预览', command=start)
    button.grid(row=12, column=0, columnspan=3, sticky='ew', pady=(14, 0))
    def poll():
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == 'log':
                    log.config(state='normal'); log.insert('end', value+'\n'); log.see('end'); log.config(state='disabled')
                else:
                    active[0] = False
                    bar.stop(); button.config(state='normal')
                    if kind == 'error':
                        messagebox.showerror('未完成', value)
                    else:
                        webbrowser.open((Path(value[0])/'index.html').as_uri())
        except queue.Empty:
            pass
        app.after(150, poll)
    def close():
        if active[0]:
            messagebox.showinfo('任务正在运行', '请等待本次处理完成，成果将保存到所选目录。')
        else:
            app.destroy()
    app.protocol('WM_DELETE_WINDOW', close)
    app.after(150, poll)
    app.mainloop()


def main():
    p = parser()
    args = p.parse_args()
    if args.gui or len(sys.argv) == 1:
        gui()
        return 0
    if args.auto_match:
        if not args.input or not args.output or any((args.map, args.floor, args.pairing, args.confirm_pairing, args.points, args.include_mask, args.exclude_mask)):
            p.error('--auto-match 需要 --input 和 --output；可选 --mode，不混用手动编号/楼层/重建参数')
        from src.route_pairing import pair_route, export_pairing
        try:
            if Path(args.output).exists():
                raise ValueError('输出目录已存在，请换一个新目录。')
            report = pair_route(ROOT, args.input, mode=args.mode, progress=print)
            report_path = export_pairing(report, args.output)
            print(f'配对状态：{report["status"]}；预览：{report_path.parent / "index.html"}')
            return 0 if report['candidates'] else 2
        except Exception as exc:
            print(f'配对失败：{exc}', file=sys.stderr)
            return 2
    if args.pairing:
        if not args.confirm_pairing or not args.output:
            p.error('--pairing 需要 --confirm-pairing 与 --output')
    elif args.confirm_pairing:
        p.error('--confirm-pairing 必须和 --pairing 一起使用')
    elif not all((args.mode, args.map, args.floor, args.input, args.output)):
        p.error('命令行模式必须提供 --mode、--map、--floor、--input、--output')
    try:
        jobs = run(args)
    except Exception as exc:
        print(f'导入失败：{exc}', file=sys.stderr)
        return 2
    return 2 if any(j['status'] == 'failed' for j in jobs) else 0


if __name__ == '__main__':
    raise SystemExit(main())
