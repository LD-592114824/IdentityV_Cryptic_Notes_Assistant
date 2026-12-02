from __future__ import annotations

import math
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageOps, ImageTk, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.entry_example_selection import EntryExampleCandidate, EntryExampleSelectionStore
from src.recognition_profiles import NIGHTMARE_PROFILE, canonical_profile_label
from src.nightmare_layout_catalog import NIGHTMARE_STRUCTURE_LABELS, nightmare_structure_label, nightmare_layouts_for_structure
from src.config import load_project_config
from src.gui import resolve_floor_template_path


PAGE_SIZE = 20
THUMBNAIL_SIZE = (154, 114)
PREVIEW_SIZE = (470, 570)
BG = "#121820"
PANEL = "#1b2530"
PANEL_ALT = "#222f3d"
TEXT = "#edf2f7"
MUTED = "#9eabb8"
ACCENT = "#d69e4b"
SELECTED = "#3a86a8"


def fit_image(path: Path, size: tuple[int, int], background: str) -> Image.Image:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, background)
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


class NightmareEntryExampleSelector(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.store = EntryExampleSelectionStore(
            root=ROOT,
            labels=NIGHTMARE_STRUCTURE_LABELS,
            sample_manifest_path=NIGHTMARE_PROFILE.manifest_path(ROOT),
            output_dir=ROOT / "assets" / "entry_templates" / "nightmare",
            selection_lock_path=ROOT / "config" / "nightmare_entry_examples.lock.json",
            label_normalizer=lambda label: nightmare_structure_label(canonical_profile_label(NIGHTMARE_PROFILE, label)),
        )
        self.current_label = NIGHTMARE_STRUCTURE_LABELS[0]
        self.page_index = 0
        self.preview_candidate: EntryExampleCandidate | None = None
        self.pending: dict[str, EntryExampleCandidate] = {}
        self.dirty_labels: set[str] = set()
        for label in NIGHTMARE_STRUCTURE_LABELS:
            candidate = self.store.selected_candidate(label)
            if candidate is not None:
                self.pending[label] = candidate

        self.thumbnail_photos: list[ImageTk.PhotoImage] = []
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.class_row_ids: dict[str, str] = {}
        self.header_var = tk.StringVar()
        self.page_var = tk.StringVar()
        self.detail_var = tk.StringVar(value="请选择一张样本")
        self.status_var = tk.StringVar(value="就绪")

        self.title("噩梦模式侧门确认例图选择器")
        self.geometry("1480x900")
        self.minsize(1220, 720)
        self.configure(bg=BG)
        self._configure_style()
        self._build()
        self._bind_keys()
        self._select_class(self.current_label, reveal_saved=True)

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("App.TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Header.TLabel", background=BG, foreground=TEXT, font=("Microsoft YaHei UI", 18, "bold"))
        style.configure("Sub.TLabel", background=BG, foreground=MUTED, font=("Microsoft YaHei UI", 10))
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT, font=("Microsoft YaHei UI", 10))
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=("Microsoft YaHei UI", 9))
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"), padding=(14, 9))
        style.configure("Tool.TButton", font=("Microsoft YaHei UI", 9), padding=(9, 7))
        style.configure("Classes.Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=36, borderwidth=0, font=("Microsoft YaHei UI", 10))
        style.map("Classes.Treeview", background=[("selected", SELECTED)], foreground=[("selected", "#ffffff")])
        style.configure("Classes.Treeview.Heading", background=PANEL_ALT, foreground=TEXT, font=("Microsoft YaHei UI", 9, "bold"), relief="flat")

    def _build(self) -> None:
        root = ttk.Frame(self, style="App.TFrame", padding=(18, 14))
        root.pack(fill="both", expand=True)

        header = ttk.Frame(root, style="App.TFrame")
        header.pack(fill="x", pady=(0, 12))
        ttk.Label(header, text="侧门确认例图", style="Header.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.header_var, style="Sub.TLabel").pack(side="left", padx=(16, 0), pady=(7, 0))
        self.save_button = ttk.Button(header, text="保存全部更改", style="Accent.TButton", command=self._save_all)
        self.save_button.pack(side="right")
        if self._all_labels_locked():
            self.save_button.configure(text="发布基线已锁定", state="disabled")
        elif self.store.is_locked:
            self.save_button.configure(text="保存未锁定更改")
        ttk.Button(header, text="重新读取样本", style="Tool.TButton", command=self._reload).pack(side="right", padx=(0, 8))

        self.body = ttk.PanedWindow(root, orient="horizontal")
        self.body.pack(fill="both", expand=True)

        left = ttk.Frame(self.body, style="Panel.TFrame", padding=10)
        center = ttk.Frame(self.body, style="Panel.TFrame", padding=10)
        right = ttk.Frame(self.body, style="Panel.TFrame", padding=12)
        self.body.add(left, weight=2)
        self.body.add(center, weight=6)
        self.body.add(right, weight=4)

        ttk.Label(left, text="布局类别", style="Panel.TLabel", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w", pady=(0, 8))
        self.class_tree = ttk.Treeview(
            left,
            columns=("layout", "samples", "state"),
            show="headings",
            selectmode="browse",
            style="Classes.Treeview",
        )
        self.class_tree.heading("layout", text="侧门结构")
        self.class_tree.heading("samples", text="样本")
        self.class_tree.heading("state", text="状态")
        self.class_tree.column("layout", width=108, anchor="w", stretch=True)
        self.class_tree.column("samples", width=58, anchor="center", stretch=False)
        self.class_tree.column("state", width=68, anchor="center", stretch=False)
        self.class_tree.pack(fill="both", expand=True)
        self.class_tree.bind("<<TreeviewSelect>>", self._on_class_selected)
        self._refresh_class_tree()

        center_top = ttk.Frame(center, style="Panel.TFrame")
        center_top.pack(fill="x", pady=(0, 8))
        self.center_title = ttk.Label(center_top, style="Panel.TLabel", font=("Microsoft YaHei UI", 11, "bold"))
        self.center_title.pack(side="left")
        ttk.Button(center_top, text="下一页", style="Tool.TButton", command=self._next_page).pack(side="right", padx=(6, 0))
        ttk.Button(center_top, text="上一页", style="Tool.TButton", command=self._previous_page).pack(side="right", padx=(10, 0))
        ttk.Label(center_top, textvariable=self.page_var, style="Muted.TLabel").pack(side="right")

        self.gallery = tk.Frame(center, bg=PANEL)
        self.gallery.pack(fill="both", expand=True)

        ttk.Label(right, text="大图预览", style="Panel.TLabel", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w")
        self.preview_label = tk.Label(right, bg="#0d1218", fg=MUTED, text="请选择样本", bd=0)
        self.preview_label.pack(fill="both", expand=True, pady=(10, 10))
        ttk.Label(right, textvariable=self.detail_var, style="Muted.TLabel", wraplength=430, justify="left").pack(fill="x")
        self.mark_button = ttk.Button(right, text="设为当前布局例图", style="Accent.TButton", command=self._mark_preview)
        self.mark_button.pack(fill="x", pady=(12, 0))
        ttk.Button(right, text="查看对应地图的三层底图", style="Tool.TButton", command=self._show_map_templates).pack(fill="x", pady=(8, 0))
        self._refresh_mark_button_state()

        status = tk.Label(root, textvariable=self.status_var, bg="#0d1218", fg=MUTED, anchor="w", padx=10, pady=6)
        status.pack(fill="x", pady=(10, 0))

    def _bind_keys(self) -> None:
        self.bind("<Prior>", lambda _event: self._previous_page())
        self.bind("<Next>", lambda _event: self._next_page())
        self.bind("<Left>", lambda _event: self._previous_page())
        self.bind("<Right>", lambda _event: self._next_page())
        self.bind("<MouseWheel>", self._on_mouse_wheel)
        self.bind("<Return>", lambda _event: self._mark_preview())
        self.bind("<Control-s>", lambda _event: self._save_all())
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _show_map_templates(self) -> None:
        app = load_project_config(root_dir=ROOT).app
        layouts = nightmare_layouts_for_structure(self.current_label)
        window = tk.Toplevel(self)
        window.title("侧门结构对应地图：" + " / ".join(layouts))
        window.geometry("1150x720")
        notebook = ttk.Notebook(window)
        notebook.pack(fill="both", expand=True)
        photos = []
        for layout in layouts:
            for floor, title in (("2nd", "二楼"), ("1st", "一楼"), ("b1", "地下室")):
                page = ttk.Frame(notebook)
                notebook.add(page, text=f"{layout[-2:]} · {title}")
                path = resolve_floor_template_path(app, layout, floor)
                if path is None:
                    ttk.Label(page, text="此楼层底图尚未导入").pack(expand=True)
                    continue
                photo = ImageTk.PhotoImage(fit_image(path, (1080, 620), BG), master=window)
                photos.append(photo)
                tk.Label(page, image=photo, bg=BG).pack(fill="both", expand=True)
        window._template_photos = photos

    def _all_labels_locked(self) -> bool:
        locked = self.store.locked_labels
        return bool(locked) and all(label in locked for label in NIGHTMARE_STRUCTURE_LABELS)

    def _refresh_mark_button_state(self) -> None:
        if self.store.is_label_locked(self.current_label):
            self.mark_button.configure(text="该布局发布基线已锁定", state="disabled")
        else:
            self.mark_button.configure(text="设为当前布局例图", state="normal")

    def _refresh_class_tree(self) -> None:
        selected = self.current_label
        for row in self.class_tree.get_children():
            self.class_tree.delete(row)
        self.class_row_ids.clear()
        for label in NIGHTMARE_STRUCTURE_LABELS:
            number = int(label.rsplit("_", 1)[1])
            state = (
                "已锁定"
                if self.store.is_label_locked(label)
                else "已修改"
                if label in self.dirty_labels
                else "已选择"
                if label in self.pending
                else "未选择"
            )
            iid = self.class_tree.insert(
                "",
                "end",
                values=(" / ".join(item[-2:] for item in nightmare_layouts_for_structure(label)), len(self.store.samples_by_label[label]), state),
            )
            self.class_row_ids[label] = iid
        if selected in self.class_row_ids:
            self.class_tree.selection_set(self.class_row_ids[selected])
        self._update_header()

    def _update_header(self) -> None:
        total = len(NIGHTMARE_STRUCTURE_LABELS)
        chosen = len(self.pending)
        dirty = len(self.dirty_labels)
        suffix = f"，待保存 {dirty} 类" if dirty else ""
        locked_count = len(self.store.locked_labels)
        locked = f" · 已锁定 {locked_count} 类" if locked_count else ""
        self.header_var.set(f"噩梦模式 · {total} 种侧门结构 · 已选择 {chosen}/{total}{suffix}{locked} · 25共享23，26共享21")

    def _on_class_selected(self, _event: object) -> None:
        selection = self.class_tree.selection()
        if not selection:
            return
        iid = selection[0]
        for label, row_id in self.class_row_ids.items():
            if row_id == iid and label != self.current_label:
                self._select_class(label, reveal_saved=True)
                return

    def _select_class(self, label: str, reveal_saved: bool) -> None:
        self.current_label = label
        candidates = self.store.samples_by_label[label]
        candidate = self.pending.get(label)
        if reveal_saved and candidate in candidates:
            self.page_index = candidates.index(candidate) // PAGE_SIZE
        else:
            self.page_index = 0
        self.preview_candidate = candidate or (candidates[0] if candidates else None)
        self._refresh_gallery()
        self._show_preview(self.preview_candidate)
        self._refresh_mark_button_state()

    def _refresh_gallery(self) -> None:
        for child in self.gallery.winfo_children():
            child.destroy()
        self.thumbnail_photos.clear()
        candidates = self.store.samples_by_label[self.current_label]
        page_count = max(1, math.ceil(len(candidates) / PAGE_SIZE))
        self.page_index = min(max(self.page_index, 0), page_count - 1)
        start = self.page_index * PAGE_SIZE
        visible = candidates[start : start + PAGE_SIZE]
        number = int(self.current_label.rsplit("_", 1)[1])
        self.center_title.configure(text=f"布局 {number:02d} · 选择样本")
        self.page_var.set(f"第 {self.page_index + 1}/{page_count} 页 · 共 {len(candidates)} 张")
        if not visible:
            tk.Label(self.gallery, text="该类别没有可用样本", bg=PANEL, fg=MUTED).pack(expand=True)
            return
        for column in range(4):
            self.gallery.grid_columnconfigure(column, weight=1, uniform="gallery")
        for row in range(5):
            self.gallery.grid_rowconfigure(row, weight=1, uniform="gallery")
        selected = self.pending.get(self.current_label)
        for offset, candidate in enumerate(visible):
            row, column = divmod(offset, 4)
            border_color = ACCENT if candidate == selected else PANEL_ALT
            tile = tk.Frame(self.gallery, bg=border_color, padx=2, pady=2, cursor="hand2")
            tile.grid(row=row, column=column, sticky="nsew", padx=5, pady=5)
            try:
                photo = ImageTk.PhotoImage(fit_image(candidate.path, THUMBNAIL_SIZE, "#0d1218"))
            except (OSError, UnidentifiedImageError):
                continue
            self.thumbnail_photos.append(photo)
            image_label = tk.Label(tile, image=photo, bg="#0d1218", bd=0, cursor="hand2")
            image_label.pack(fill="both", expand=True)
            short_name = candidate.path.stem[-18:]
            caption = tk.Label(tile, text=short_name, bg=border_color, fg=TEXT, font=("Microsoft YaHei UI", 8), cursor="hand2")
            caption.pack(fill="x", pady=(3, 2))
            for widget in (tile, image_label, caption):
                widget.bind("<Button-1>", lambda _event, item=candidate: self._show_preview(item))
                widget.bind("<Double-Button-1>", lambda _event, item=candidate: self._mark_candidate(item))

    def _show_preview(self, candidate: EntryExampleCandidate | None) -> None:
        self.preview_candidate = candidate
        if candidate is None:
            self.preview_photo = None
            self.preview_label.configure(image="", text="没有可预览的样本")
            self.detail_var.set("")
            return
        try:
            image = fit_image(candidate.path, PREVIEW_SIZE, "#0d1218")
        except (OSError, UnidentifiedImageError) as exc:
            self.preview_photo = None
            self.preview_label.configure(image="", text="图片读取失败")
            self.detail_var.set(str(exc))
            return
        self.preview_photo = ImageTk.PhotoImage(image)
        self.preview_label.configure(image=self.preview_photo, text="")
        state = "当前例图" if self.pending.get(candidate.label) == candidate else "候选样本"
        self.detail_var.set(f"{state}\n{candidate.path.name}\n采集时间：{candidate.created_at or '未知'}")

    def _mark_preview(self) -> None:
        if self.preview_candidate is not None:
            self._mark_candidate(self.preview_candidate)

    def _mark_candidate(self, candidate: EntryExampleCandidate) -> None:
        if self.store.is_label_locked(candidate.label):
            self.status_var.set(f"布局 {candidate.label[-2:]} 的发布基线已锁定，不能修改")
            return
        self.pending[candidate.label] = candidate
        saved = self.store.selected_filenames.get(candidate.label)
        if saved == candidate.path.name:
            self.dirty_labels.discard(candidate.label)
        else:
            self.dirty_labels.add(candidate.label)
        self._refresh_class_tree()
        self._refresh_gallery()
        self._show_preview(candidate)
        self.status_var.set(f"已将 {candidate.path.name} 设为布局 {candidate.label[-2:]} 的待保存例图")

    def _previous_page(self) -> None:
        if self.page_index > 0:
            self.page_index -= 1
            self._refresh_gallery()

    def _next_page(self) -> None:
        candidates = self.store.samples_by_label[self.current_label]
        if (self.page_index + 1) * PAGE_SIZE < len(candidates):
            self.page_index += 1
            self._refresh_gallery()

    def _on_mouse_wheel(self, event: tk.Event) -> str:
        if event.delta < 0:
            self._next_page()
        elif event.delta > 0:
            self._previous_page()
        return "break"

    def _save_all(self) -> None:
        if not self.dirty_labels:
            self.status_var.set("没有待保存的更改")
            return
        selections = {label: self.pending[label] for label in self.dirty_labels}
        try:
            written = self.store.save(selections)
        except (OSError, ValueError) as exc:
            messagebox.showerror("保存失败", str(exc), parent=self)
            return
        saved_count = len(written)
        self.dirty_labels.clear()
        self._refresh_class_tree()
        self._refresh_gallery()
        self._show_preview(self.pending.get(self.current_label))
        self.status_var.set(f"已保存 {saved_count} 类例图，小抄侧门结构确认阶段将直接使用新图片")

    def _reload(self) -> None:
        if self.dirty_labels and not messagebox.askyesno("放弃更改", "存在尚未保存的选择，确定重新读取吗？", parent=self):
            return
        self.store.reload()
        self.pending.clear()
        self.dirty_labels.clear()
        for label in NIGHTMARE_STRUCTURE_LABELS:
            candidate = self.store.selected_candidate(label)
            if candidate is not None:
                self.pending[label] = candidate
        self._refresh_class_tree()
        self._select_class(self.current_label, reveal_saved=True)
        self.status_var.set("样本与已保存例图已重新读取")

    def _close(self) -> None:
        if self.dirty_labels and not messagebox.askyesno("尚未保存", "存在尚未保存的选择，确定退出吗？", parent=self):
            return
        self.destroy()


def main() -> int:
    app = NightmareEntryExampleSelector()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
