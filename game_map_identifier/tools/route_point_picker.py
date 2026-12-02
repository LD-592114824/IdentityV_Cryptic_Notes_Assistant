"""Optional point-pair editor for the offline importer (no runtime imports)."""
from pathlib import Path
import json


def pick_points(parent, template_path, route_path, on_saved):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageTk
    window = tk.Toplevel(parent)
    window.title('手动对应点 · 依次点选同一墙角')
    window.geometry('1240x800')
    window.rowconfigure(1, weight=1)
    window.columnconfigure(0, weight=1)
    window.columnconfigure(1, weight=1)
    status = tk.StringVar(value='先点左侧干净底图，再点右侧路线图的同一墙角。至少 4 组，分散在整层四周。')
    ttk.Label(window, textvariable=status).grid(row=0, column=0, columnspan=2, sticky='w', padx=12,pady=12)
    points = [[], []]
    views = []
    for side, path in enumerate((template_path, route_path)):
        frame = ttk.Frame(window)
        frame.grid(row=1,column=side,sticky='nsew',padx=6)
        frame.columnconfigure(0,weight=1);frame.rowconfigure(0,weight=1)
        canvas = tk.Canvas(frame,background='#131c25',highlightthickness=0)
        canvas.grid(row=0,column=0,sticky='nsew')
        xs=ttk.Scrollbar(frame,orient='horizontal',command=canvas.xview)
        ys=ttk.Scrollbar(frame,orient='vertical',command=canvas.yview)
        xs.grid(row=1,column=0,sticky='ew');ys.grid(row=0,column=1,sticky='ns')
        canvas.configure(xscrollcommand=xs.set,yscrollcommand=ys.set)
        original=Image.open(path).convert('RGB')
        scale=min(1.,560/original.width,650/original.height)
        views.append(dict(canvas=canvas,image=original,scale=scale,photo=None))
    def render(side):
        view=views[side];im=view['image'];scale=view['scale'];c=view['canvas']
        thumb=im.resize((round(im.width*scale),round(im.height*scale)))
        view['photo']=ImageTk.PhotoImage(thumb)
        c.delete('all');c.create_image(0,0,anchor='nw',image=view['photo'])
        for i,(x,y) in enumerate(points[side]):
            x*=scale;y*=scale
            c.create_oval(x-5,y-5,x+5,y+5,outline='#55ffbd',width=2)
            c.create_text(x+9,y-10,text=str(i+1),fill='#55ffbd',anchor='w',font=('Arial',13,'bold'))
        c.configure(scrollregion=(0,0,thumb.width,thumb.height))
    def click(event,side):
        if (side==0 and len(points[0])!=len(points[1])) or (side==1 and len(points[0])!=len(points[1])+1):
            status.set('请按左侧 → 右侧的顺序选取一组相同墙角。');return
        view=views[side];c=view['canvas'];scale=view['scale']
        x,y=c.canvasx(event.x)/scale,c.canvasy(event.y)/scale
        if 0<=x<view['image'].width and 0<=y<view['image'].height:
            points[side].append([round(x,3),round(y,3)]);render(side)
            status.set(f'已配对 {len(points[1])} 组。'+('现在点右侧对应墙角。' if side==0 else '继续添加分散墙角，或保存。'))
    def zoom(event,side):
        view=views[side]
        view['scale']=min(3.,max(.08,view['scale']*(1.25 if event.delta>0 else .8)))
        render(side)
    for side in (0,1):
        views[side]['canvas'].bind('<Button-1>',lambda event,s=side:click(event,s))
        views[side]['canvas'].bind('<MouseWheel>',lambda event,s=side:zoom(event,s))
        render(side)
    buttons=ttk.Frame(window);buttons.grid(row=2,column=0,columnspan=2,sticky='ew',padx=12,pady=12)
    ttk.Label(buttons,text='滚轮缩放；滚动条移动。坐标以原图像素保存。').pack(side='left')
    def undo():
        if len(points[0])>len(points[1]):points[0].pop()
        elif points[0]:points[0].pop();points[1].pop()
        render(0);render(1);status.set(f'已配对 {len(points[1])} 组。')
    def save():
        if len(points[0])!=len(points[1]) or len(points[0])<4:
            messagebox.showerror('对应点不足','至少完成 4 组对应点。',parent=window);return
        path=filedialog.asksaveasfilename(parent=window,defaultextension='.json',initialfile='route_points.json',
                                         filetypes=[('对应点','*.json')])
        if path:
            Path(path).write_text(json.dumps(dict(template=points[0],route=points[1],
                template_file=str(template_path),route_file=str(route_path)),ensure_ascii=False,indent=2),encoding='utf-8')
            on_saved(path);window.destroy()
    ttk.Button(buttons,text='保存对应点',command=save).pack(side='right',padx=8)
    ttk.Button(buttons,text='撤销最后一组',command=undo).pack(side='right')
