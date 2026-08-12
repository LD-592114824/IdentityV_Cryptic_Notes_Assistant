from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(r"C:\Users\LD\Desktop\摸金工具\IdentityV_Cryptic_Notes_Assistant_V4")
OUTPUT = PACKAGE / "玩家使用说明.docx"
PREVIEWS = ROOT / "assets" / "user_guide_previews"

FONT = "Microsoft YaHei UI"
INK = "1F2933"
NAVY = "183B56"
BLUE = "2E74B5"
MUTED = "667785"
LIGHT_BLUE = "EAF3F8"
PALE_GOLD = "FFF4E5"
PALE_RED = "FDECEC"
TABLE_HEAD = "E8EEF5"
WHITE = "FFFFFF"
CONTENT_DXA = 9360


def set_run_font(run, size: float = 11, *, bold: bool = False, color: str = INK) -> None:
    run.font.name = FONT
    rpr = run._element.get_or_add_rPr()
    for key in ("eastAsia", "ascii", "hAnsi"):
        rpr.rFonts.set(qn(f"w:{key}"), FONT)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def set_cell_fill(cell, color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), color)


def set_cell_margins(cell, top: int = 100, start: int = 120, bottom: int = 100, end: int = 120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for name, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: list[int], indent: int = 120) -> None:
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent))
    tbl_ind.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        for index, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(widths[index]))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.extend((fld_char1, instr, fld_char2))
    set_run_font(run, 8.5, color=MUTED)


def configure_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor.from_string(INK)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    tokens = {
        "Heading 1": (16, BLUE, 18, 10),
        "Heading 2": (13, BLUE, 14, 7),
        "Heading 3": (12, NAVY, 10, 5),
    }
    for name, (size, color, before, after) in tokens.items():
        style = doc.styles[name]
        style.font.name = FONT
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = doc.styles[name]
        style.font.name = FONT
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        style.font.size = Pt(11)
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.188)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.25

    caption = doc.styles["Caption"]
    caption.font.name = FONT
    caption._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    caption.font.size = Pt(9)
    caption.font.italic = False
    caption.font.color.rgb = RGBColor.from_string(MUTED)
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(10)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER


def heading(doc: Document, text: str, level: int = 1) -> None:
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    paragraph.add_run(text)


def body(doc: Document, text: str, *, bold_lead: str | None = None) -> None:
    paragraph = doc.add_paragraph()
    if bold_lead and text.startswith(bold_lead):
        lead = paragraph.add_run(bold_lead)
        set_run_font(lead, bold=True, color=NAVY)
        paragraph.add_run(text[len(bold_lead) :])
    else:
        paragraph.add_run(text)


def bullet(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="List Bullet")


def step(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="List Number")


def callout(doc: Document, title: str, text: str, *, kind: str = "info") -> None:
    fill = {"info": LIGHT_BLUE, "warning": PALE_GOLD, "risk": PALE_RED}[kind]
    color = {"info": NAVY, "warning": "7A5A00", "risk": "8B1E1E"}[kind]
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [CONTENT_DXA])
    cell = table.cell(0, 0)
    set_cell_fill(cell, fill)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(title)
    set_run_font(r, 10.5, bold=True, color=color)
    p2 = cell.add_paragraph()
    p2.paragraph_format.space_after = Pt(0)
    r2 = p2.add_run(text)
    set_run_font(r2, 10.5, color=color)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)


def figure(doc: Document, filename: str, caption: str, *, width: float) -> None:
    path = PREVIEWS / filename
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    picture = paragraph.add_run().add_picture(str(path), width=Inches(width))
    picture._inline.docPr.set("descr", caption)
    picture._inline.docPr.set("title", caption)
    cap = doc.add_paragraph(caption, style="Caption")
    cap.paragraph_format.keep_with_next = False


def add_comparison_table(doc: Document) -> None:
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    widths = [1800, 3780, 3780]
    headers = table.rows[0].cells
    for cell, text in zip(headers, ("判断项", "2560×1440 全屏", "其他分辨率全屏")):
        cell.text = text
        set_cell_fill(cell, TABLE_HEAD)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cell.paragraphs[0].runs:
            set_run_font(run, 9.5, bold=True, color=NAVY)
    set_repeat_table_header(table.rows[0])
    rows = [
        ("有基准 scale", "首次 F2/F5 直接使用基准值，不弹复用确认。", "以基准值为中心按分辨率换算并搜索，首次成功后需要确认。"),
        ("无基准 scale", "执行自适应 scale 搜索；首次成功后需要确认。", "执行自适应 scale 搜索；首次成功后需要确认。"),
        ("确认“是”", "保存该布局、楼层与当前 ROI 尺寸的确认值。", "保存该布局、楼层与当前分辨率/ROI 尺寸的确认值，以后直接复用。"),
        ("改变分辨率", "不适用。", "按新的分辨率重新走首次定位和确认流程。"),
    ]
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = value
            cells[index].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if index == 0 else WD_ALIGN_PARAGRAPH.LEFT
            for run in cells[index].paragraphs[0].runs:
                set_run_font(run, 9.2, bold=index == 0)
    set_table_geometry(table, widths)


def add_hotkey_table(doc: Document) -> None:
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    widths = [1600, 2860, 4900]
    for cell, text in zip(table.rows[0].cells, ("默认按键", "使用阶段", "功能与限制")):
        cell.text = text
        set_cell_fill(cell, TABLE_HEAD)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cell.paragraphs[0].runs:
            set_run_font(run, 9.5, bold=True, color=NAVY)
    set_repeat_table_header(table.rows[0])
    rows = [
        ("F8", "识别", "截取当前全屏游戏 ROI 并识别侧门结构。否认结果后再次按 F8。"),
        ("F1", "变体布局", "结构确认后，在同结构对应的多张路线布局之间循环切换。"),
        ("Enter", "变体布局", "锁定当前路线布局；锁定后不再显示 F1 切换提示。"),
        ("F3", "定位禁用提示", "点击/按键返回变体布局选择界面。首次 F3 不负责识别或定位。"),
        ("F2", "定位", "一楼定位。多变体布局在 Enter 锁定前不可使用。"),
        ("F5", "定位", "二楼切换并定位。多变体布局在 Enter 锁定前不可使用。"),
        ("自定义地图键", "定位/关闭虚像", "程序调用玩家设定的游戏内地图打开/关闭键，不固定为鼠标右键。"),
    ]
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = value
            cells[index].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if index < 2 else WD_ALIGN_PARAGRAPH.LEFT
            for run in cells[index].paragraphs[0].runs:
                set_run_font(run, 9.1, bold=index == 0)
    set_table_geometry(table, widths)


def build() -> None:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    configure_styles(doc)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(header.add_run("IdentityV Cryptic Notes Assistant · 玩家操作手册"), 8.5, color=MUTED)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(footer.add_run("免费开源 · 禁止二次贩卖 · B站_飞侠樂迪  |  "), 8.5, color=MUTED)
    add_page_number(footer)

    # Editorial cover.
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(70)
    p.paragraph_format.space_after = Pt(8)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("PLAYER GUIDE / V4"), 10, bold=True, color=BLUE)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    set_run_font(p.add_run("摸金小抄助手"), 28, bold=True, color=NAVY)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(22)
    set_run_font(p.add_run("全屏游戏 · 侧门结构识别 · 变体布局锁定 · 路线图定位"), 12, color=MUTED)
    callout(
        doc,
        "最重要的运行条件",
        "请将第五人格设置为全屏游戏，并保持游戏分辨率、桌面分辨率和显示缩放状态稳定。不要在一次识别与定位流程中途切换窗口模式或分辨率。",
        kind="warning",
    )
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(28)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("适用版本：IdentityV_Cryptic_Notes_Assistant_V4"), 10, color=MUTED)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("创作者：B站_飞侠樂迪"), 10, bold=True, color=NAVY)
    doc.add_page_break()

    heading(doc, "快速上手：一局游戏只看这一页")
    step(doc, "进入游戏前，以管理员身份启动工具；在主窗口设置“游戏地图键”，确保它与游戏内打开/关闭地图的实际键位一致。")
    step(doc, "把游戏切换为全屏，并保持当前分辨率不变。进入地图后，先走到能完整显示侧门结构的位置。")
    step(doc, "按 F8。小抄界面显示识别到的侧门结构图后，点击“是，结构正确”或“否，重新识别”。")
    step(doc, "若出现多个易混淆结构图，直接点击下方与游戏画面一致的结构图；不要只凭局部墙体重合判断。")
    step(doc, "结构确认后查看路线图。若提示存在多种布局，按 F1 切换到正确路线图，再按 Enter 锁定。")
    step(doc, "按 F2 定位一楼，按 F5 定位二楼。程序会自动调用你设置的游戏地图打开/关闭键。")
    step(doc, "若弹出 scale 对齐确认，观察游戏地图上方的路线图虚像：准确就点“是”，不准确就点“否”并继续探索后重试。")
    callout(doc, "不要做的事", "不要在 F8 之后更改分辨率；不要在多变体布局未按 Enter 锁定时强行按 F2/F5；不要把“侧门附近看起来重合”当成整张变体地图正确。", kind="risk")

    heading(doc, "目录", 2)
    for item in (
        "1. 使用前准备与首次设置",
        "2. F8 识别与侧门结构确认",
        "3. 易混淆结构与多变体布局",
        "4. 2560×1440 全屏使用流程",
        "5. 其他分辨率全屏使用流程",
        "6. F2/F5 定位、scale 确认与虚像关闭",
        "7. 按键速查与故障排查",
        "8. 版权、免费开源与付费风险",
    ):
        bullet(doc, item)

    heading(doc, "1. 使用前准备与首次设置")
    heading(doc, "1.1 必须全屏运行游戏", 2)
    body(doc, "识别区域和定位区域以全屏画面为坐标基准。窗口化、拖动游戏窗口、临时改变分辨率或在识别后改变 Windows 显示缩放，都会让 ROI 与实际地图位置不一致。")
    bullet(doc, "推荐：游戏全屏，桌面分辨率与游戏分辨率一致。")
    bullet(doc, "识别期间：不要拖动窗口、切换显示器或改变分辨率。")
    bullet(doc, "多显示器：让游戏始终位于主显示器；若必须换屏，重新启动工具并重新识别。")
    bullet(doc, "首次使用或热键无响应：优先用“以管理员身份启动工具.bat”。")

    heading(doc, "1.2 设置游戏内地图打开/关闭键", 2)
    step(doc, "打开主窗口，点击“游戏地图键”。")
    step(doc, "按下你在游戏内实际用于打开地图的键盘键或鼠标键。该设置同时用于关闭地图和关闭路线图虚像。")
    step(doc, "若与 F8、F1、F2、F5 等程序热键冲突，程序会提示冲突；重新设置为未占用按键。")
    callout(doc, "键位原则", "F2/F5 不再固定发送鼠标右键。玩家把游戏地图键改成 G、Tab、鼠标侧键等之后，程序将自动调用该自定义键。")

    heading(doc, "1.3 自定义热键与显示设置", 2)
    body(doc, "“自定义热键”支持键盘和鼠标按键。主窗口还可调整小抄透明度、小抄大小和路线图虚像透明度。调整后点击“保存显示设置”。")
    bullet(doc, "小抄太暗：提高小抄透明度，但不要让小抄完全遮挡游戏关键区域。")
    bullet(doc, "路线图虚像太显眼：降低虚像透明度；比例和位置由定位流程控制，不要用透明度掩盖布局选错。")
    bullet(doc, "易混淆界面会自动增加纵向高度，以便完整显示可点击结构图。")

    heading(doc, "2. F8 识别与侧门结构确认")
    heading(doc, "2.1 模拟 ROI 输入后的普通确认界面", 2)
    body(doc, "下面的预览由程序读取侧门结构模板，模拟一次 F8 ROI 识别结果，并调用当前 V4 的真实小抄渲染器生成。实际置信度会随游戏画面变化。")
    figure(doc, "01_structure_confirmation.png", "图 1  普通结构确认：先看结构图，再点击“是”或“否”", width=5.6)
    step(doc, "按 F8 后等待小抄出现。首次 F3 不进行识别、确认或定位。")
    step(doc, "逐项比较入口方向、墙体转折、门洞相对位置和附近房间轮廓。")
    step(doc, "确认一致：点击“是，结构正确”。确认不一致：点击“否，重新识别”，回到游戏调整位置后再按 F8。")
    callout(doc, "判断标准", "至少同时核对入口方向、墙体转折和门洞位置。局部一小段墙体重合并不足以证明整张地图布局正确。", kind="warning")

    heading(doc, "2.2 点击“否”之后", 2)
    body(doc, "程序不会继续生成路线图，也不会执行定位。小抄会提示玩家按 F8 重新识别。请先让侧门附近结构完整出现在游戏地图中，再重新按 F8。")

    heading(doc, "3. 易混淆结构与多变体布局")
    heading(doc, "3.1 易混淆结构：直接点击下方结构图", 2)
    body(doc, "当前代码包含两组专门的易混淆识别：01/18 与 04/16/20/21。识别到组内任意一个候选时，小抄会拉长，并在“是/否”按钮下展示多个可点击结构图。")
    figure(doc, "02_ambiguous_manual_choice.png", "图 2  04/16/20/21 四选界面：点击下方最符合游戏画面的侧门结构图", width=3.0)
    bullet(doc, "如果上方识别图本身正确，可点击“是，结构正确”。")
    bullet(doc, "如果知道它属于同组的另一个地图，直接点击下方对应结构图完成手动选择。")
    bullet(doc, "如果四个都不符合，点击“否，重新识别”，不要勉强选一个。")

    heading(doc, "3.2 结构正确后仍可能存在路线图变体", 2)
    body(doc, "“易混淆结构选择”和“同一侧门结构对应多种路线布局”是两个不同阶段。前者决定识别到哪一种侧门结构；后者决定该结构实际对应哪一张路线图。")
    body(doc, "当前路线布局变体配置包括：02/27、03/23、04/28、07/26、10/25、11/24。进入路线图后，按 F1 可在组内布局间切换。")
    figure(doc, "03_variant_before_enter.png", "图 3  变体布局尚未锁定：按 F1 切换，确认正确后按 Enter", width=4.4)
    step(doc, "观察整张路线结构、关键房间相对位置和上下楼连接，不要只看侧门附近。")
    step(doc, "按 F1 循环切换路线图，直到整张布局与游戏一致。")
    step(doc, "按 Enter 锁定。锁定后小抄不再提示 F1 切换，F2/F5 才会启用。")

    heading(doc, "3.3 未锁定时误按 F2/F5", 2)
    figure(doc, "04_location_disabled_return.png", "图 4  定位禁用提示：点击按钮或按 F3 返回变体布局", width=4.4)
    body(doc, "出现此界面说明结构已确认，但路线布局尚未 Enter 锁定。点击“返回变体布局（F3）”或直接按 F3，回到图 3 所示界面继续选择。")

    heading(doc, "4. 不同分辨率的流程差异")
    add_comparison_table(doc)
    callout(doc, "共同前提", "无论使用哪种分辨率，都必须让游戏全屏运行。这里的“其他分辨率”不是窗口化模式，而是 1920×1080、3440×1440 等全屏分辨率。", kind="warning")

    heading(doc, "5. 2560×1440 全屏使用流程")
    body(doc, "2560×1440 是当前基准分辨率。程序在该分辨率下检测到当前布局已有基准 scale 时，会直接使用基准 scale 对齐，不再询问是否复用。")
    step(doc, "确认游戏与桌面均为 2560×1440，并进入全屏。")
    step(doc, "按 F8，确认侧门结构；易混淆结构按图 2 手动选择。")
    step(doc, "若结构对应多种路线布局，按 F1 切换并按 Enter 锁定；单一路线布局会自动锁定。")
    step(doc, "按 F2 定位一楼或按 F5 定位二楼。若该布局存在基准 scale，程序直接定位和对齐。")
    step(doc, "查看小抄路线图与游戏内路线图虚像。需要关闭时，按你设置的游戏地图打开/关闭键。")
    callout(doc, "2560×1440 仍可能弹出确认", "只有当前布局缺少基准 scale 时，首次 F2/F5 才会进行自适应搜索并弹出 scale 对齐确认。当前仍缺少基准值的布局为 map_13_1st、map_16_1st、map_25_1st、map_27_2nd。", kind="warning")

    heading(doc, "6. 其他分辨率全屏使用流程")
    body(doc, "其他分辨率会先根据当前 ROI 像素密度换算基准值，再在附近搜索更合适的 scale。首次进入某个布局并首次使用对应楼层定位时，需要由玩家确认虚像是否准确。")
    step(doc, "把游戏设置为准备长期使用的全屏分辨率；确认后不要在当局中途改变。")
    step(doc, "按 F8 完成结构确认和变体布局锁定。")
    step(doc, "首次按 F2 或 F5。程序自动打开游戏地图、识别玩家位置并搜索当前分辨率下的 scale。")
    step(doc, "观察路线图虚像与游戏地图的整体对齐：重点看远离侧门的房间、长走廊、楼梯/电梯区域和地图边界。")
    step(doc, "准确：点击“是，固定此 SCALE”。以后该布局、楼层与当前 ROI 尺寸会直接复用。")
    step(doc, "不准确：点击“否，探索后再按 F2/F5”。继续移动或打开更完整地图，再次触发定位。")
    figure(doc, "05_scale_reuse_confirmation.png", "图 5  非基准分辨率首次定位后的 scale 确认界面", width=5.6)
    callout(doc, "更换分辨率后要重新确认", "确认记录与布局、楼层及 ROI 尺寸关联。玩家从 1920×1080 改到 2560×1440，或改到另一种全屏分辨率后，应按新分辨率重新执行首次定位流程。", kind="warning")

    heading(doc, "7. F2/F5 定位与虚像操作")
    heading(doc, "7.1 F2 一楼定位", 2)
    bullet(doc, "要求：侧门结构已经确认；多变体路线布局已经 Enter 锁定。")
    bullet(doc, "程序自动调用游戏地图键打开地图，截取定位 ROI，识别玩家标记并生成路线图虚像。")
    bullet(doc, "首次定位会优先利用侧门附近约束，之后随着探索更新玩家位置。")

    heading(doc, "7.2 F5 二楼定位", 2)
    bullet(doc, "F5 用于切换到二楼路线并定位，依然要求布局已锁定。")
    bullet(doc, "一楼与二楼有独立的 layout scale；首次进入对应楼层时可能分别触发确认。")
    bullet(doc, "二楼可能利用一楼已学习的设备分辨率倍率缩小搜索范围，但最终仍以二楼地图匹配结果为准。")

    heading(doc, "7.3 关闭路线图虚像", 2)
    body(doc, "使用主窗口中设置的游戏地图打开/关闭键关闭虚像。程序不会再固定监听鼠标右键。若按键无效，回主窗口重新录入并检查是否与程序热键冲突。")

    heading(doc, "8. 默认按键速查")
    add_hotkey_table(doc)
    body(doc, "除 Enter 和用于返回的 F3 外，主要功能键可在“自定义热键”中改为其他键盘键或鼠标键。文档中的 F8/F1/F2/F5 指默认设置。")

    heading(doc, "9. 常见问题排查")
    heading(doc, "9.1 按“是”或“否”没有反应", 2)
    bullet(doc, "确认使用的是当前 V4 用户包，不要混用旧版 EXE 与新版 config/assets。")
    bullet(doc, "小抄确认界面应接收鼠标点击；若后台主窗口抢焦点，先以管理员身份重启工具。")
    bullet(doc, "不要同时启动多个 GameMapIdentifier.exe 实例。")

    heading(doc, "9.2 结构识别正确，但路线图是另一张", 2)
    bullet(doc, "先判断是否进入易混淆组，使用图 2 下方结构图手动选择。")
    bullet(doc, "再判断是否属于路线布局变体，按 F1 查看整张路线，按 Enter 锁定。")
    bullet(doc, "不要因为侧门附近几段墙体对齐，就直接确认整张变体路线正确。")

    heading(doc, "9.3 虚像比例或位置不正确", 2)
    bullet(doc, "第一检查项是路线布局是否选错；布局错误时不要保存 scale。")
    bullet(doc, "第二检查项是游戏是否仍为全屏、分辨率是否在识别后被改变。")
    bullet(doc, "其他分辨率首次确认时，查看整张地图的多个远距离结构后再点击“是”。")
    bullet(doc, "若当前地图信息太少，点击“否”，继续探索后再次按 F2/F5。")

    heading(doc, "9.4 F2/F5 显示定位禁用", 2)
    body(doc, "多变体布局尚未 Enter 锁定。点击“返回变体布局（F3）”或按 F3，按 F1 选图并按 Enter。若尚未确认侧门结构，则回到 F8 识别流程。")

    heading(doc, "9.5 识别反复失败", 2)
    bullet(doc, "确认游戏全屏，地图没有被聊天框、系统菜单或其他窗口遮挡。")
    bullet(doc, "让侧门结构完整显示，减少角色图标或高亮效果对入口轮廓的遮挡。")
    bullet(doc, "清理识别缓存后重试；不要删除 config、data、models 或 game_map_localizer。")

    heading(doc, "10. 版权、免费开源与付费风险")
    callout(doc, "本软件免费提供并开放源代码", "创作者为 B站_飞侠樂迪。本软件采用作者限制性授权，禁止任何个人或组织二次贩卖、付费激活、捆绑销售、冒充作者发布或以修改包装的方式收费。", kind="info")
    callout(doc, "如果你是购买获得", "请停止继续付款，保留订单、聊天和转账凭证，并联系作者 B站_飞侠樂迪 核实来源。作者未授权任何第三方销售本软件。", kind="risk")
    body(doc, "地图名称、游戏画面及相关素材权利归各自权利人所有。本工具用于学习、研究和玩家辅助说明，不代表游戏官方立场或授权。")

    heading(doc, "附录：用户包中不能删除的目录", 2)
    for item in (
        "config：运行参数、热键、布局关系、基准 scale 与确认记录。",
        "data：路线图、侧门入口图、一楼和二楼模板。",
        "models：地图识别 ONNX 模型。",
        "game_map_localizer：玩家定位程序、定位模型和 56 套预处理模板。",
        "assets 与 _internal：界面资源和程序运行依赖。",
    ):
        bullet(doc, item)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
