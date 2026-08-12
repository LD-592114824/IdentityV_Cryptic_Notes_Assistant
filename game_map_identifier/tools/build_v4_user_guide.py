from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUTPUT = Path(r"C:\Users\LD\Desktop\摸金工具\IdentityV_Cryptic_Notes_Assistant_V4\玩家使用说明.docx")
BLUE = "2E74B5"
DARK_BLUE = "183B56"
LIGHT_BLUE = "EAF3F8"
PALE_GOLD = "FFF4E5"
MUTED = "667785"


def set_run_font(run, size: float = 10.5, *, bold: bool = False, color: str = "1F2933") -> None:
    run.font.name = "Microsoft YaHei UI"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei UI")
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), "Microsoft YaHei UI")
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), "Microsoft YaHei UI")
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


def set_cell_margins(cell, top: int = 110, start: int = 140, bottom: int = 110, end: int = 140) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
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


def set_table_width(table, widths: list[int], indent: int = 120) -> None:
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
            tc_w = cell._tc.get_or_add_tcPr().find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                cell._tc.get_or_add_tcPr().append(tc_w)
            tc_w.set(qn("w:w"), str(widths[index]))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(text)
    run.bold = True


def add_bullet(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph(style="List Bullet")
    paragraph.add_run(text)


def add_step(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph(style="List Number")
    paragraph.add_run(text)


def add_callout(doc: Document, title: str, body: str, *, warning: bool = False) -> None:
    table = doc.add_table(rows=1, cols=1)
    set_table_width(table, [9360])
    cell = table.cell(0, 0)
    set_cell_fill(cell, PALE_GOLD if warning else LIGHT_BLUE)
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(3)
    title_run = paragraph.add_run(title)
    set_run_font(title_run, 10.5, bold=True, color="8A4F08" if warning else DARK_BLUE)
    body_paragraph = cell.add_paragraph()
    body_paragraph.paragraph_format.space_after = Pt(0)
    body_run = body_paragraph.add_run(body)
    set_run_font(body_run, 10, color="55320A" if warning else "304B5C")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def configure_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei UI"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei UI")
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor.from_string("1F2933")
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    heading_tokens = {
        "Heading 1": (16, BLUE, 18, 10),
        "Heading 2": (13, BLUE, 14, 7),
        "Heading 3": (12, DARK_BLUE, 10, 5),
    }
    for name, (size, color, before, after) in heading_tokens.items():
        style = doc.styles[name]
        style.font.name = "Microsoft YaHei UI"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei UI")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    for name in ("List Bullet", "List Number"):
        style = doc.styles[name]
        style.font.name = "Microsoft YaHei UI"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei UI")
        style.font.size = Pt(10.5)
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.188)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.25


def build() -> None:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.78)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    section.header_distance = Inches(0.42)
    section.footer_distance = Inches(0.42)
    configure_styles(doc)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header_run = header.add_run("IdentityV Cryptic Notes Assistant · V4")
    set_run_font(header_run, 8.5, color=MUTED)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_run = footer.add_run("免费提供 · 源代码开放 · 禁止二次贩卖 · 创作者 B站_飞侠樂迪")
    set_run_font(footer_run, 8.5, color=MUTED)

    kicker = doc.add_paragraph()
    kicker.paragraph_format.space_after = Pt(4)
    kicker_run = kicker.add_run("PLAYER GUIDE  /  V4")
    set_run_font(kicker_run, 9.5, bold=True, color=BLUE)

    title = doc.add_paragraph()
    title.paragraph_format.space_after = Pt(5)
    title_run = title.add_run("摸金小抄助手 · 玩家使用说明")
    set_run_font(title_run, 25, bold=True, color=DARK_BLUE)

    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(16)
    subtitle_run = subtitle.add_run("侧门结构识别、变体选择、路线图小抄与玩家定位")
    set_run_font(subtitle_run, 11.5, color=MUTED)

    add_callout(
        doc,
        "使用前确认",
        "推荐以管理员身份启动。进入游戏后，请确保游戏画面和地图缩放状态稳定；首次使用可在主窗口设置游戏内打开/关闭地图的按键。",
    )

    add_heading(doc, "1. 启动与基础设置")
    add_step(doc, "双击“以管理员身份启动工具.bat”；普通启动可使用“启动工具.bat”。")
    add_step(doc, "点击“游戏地图键”，设置游戏内用于打开及关闭地图的键盘键或鼠标键。F2/F5 将自动调用该设置。")
    add_step(doc, "点击“自定义热键”可修改 F8 识别、F1 切换布局、F2 一楼定位及 F5 二楼定位。发生冲突时程序会要求重新设置。")
    add_step(doc, "在“显示设置”中调整小抄透明度、大小及路线图虚像透明度，然后点击“保存显示设置”。")

    add_heading(doc, "2. 标准识别流程")
    add_step(doc, "按 F8 识别当前侧门结构。首次 F3 不再执行定位或确认。")
    add_step(doc, "小抄界面会显示识别到的侧门结构图。确认正确请点击“是”；不正确请点击“否”，然后按 F8 重新识别。")
    add_step(doc, "若一个侧门结构只对应一种布局，点击“是”后即可使用 F2/F5。")
    add_step(doc, "若对应多种变体布局，可在小抄界面点击侧门结构图手动选择；选择完成后按 Enter 锁定布局。锁定前 F2/F5 禁用。")
    add_step(doc, "误入“定位禁用”提示时，点击“返回变体布局（F3）”或按 F3 返回选择界面。")

    add_heading(doc, "3. 定位与路线图虚像")
    add_bullet(doc, "F2：一楼定位；F5：二楼切换并定位。程序会自动调用玩家设置的游戏地图打开/关闭按键。")
    add_bullet(doc, "多变体布局必须先按 Enter 锁定；单一布局在确认侧门结构正确后可直接定位。")
    add_bullet(doc, "玩家屏幕为 2560×1440 且当前布局存在基准 scale 时，程序直接使用基准 scale 对齐，不再弹出复用确认。")
    add_bullet(doc, "分辨率不同或首次进入需要确认的布局时，初次 F2/F5 可能显示 scale 复用确认；请根据虚像对齐效果选择。")
    add_bullet(doc, "关闭路线图虚像时使用已设置的游戏地图打开/关闭按键，不再固定为鼠标右键。")

    add_heading(doc, "4. 常用按键速查")
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    set_table_width(table, [2100, 7260])
    headers = table.rows[0].cells
    headers[0].text = "默认按键"
    headers[1].text = "功能"
    for cell in headers:
        set_cell_fill(cell, "DCEAF3")
        for run in cell.paragraphs[0].runs:
            set_run_font(run, 10, bold=True, color=DARK_BLUE)
    rows = [
        ("F8", "识别当前侧门结构"),
        ("F1", "切换同结构变体布局"),
        ("Enter", "确认并锁定当前变体布局"),
        ("F3", "从定位禁用提示返回变体布局选择"),
        ("F2", "一楼定位"),
        ("F5", "二楼切换并定位"),
        ("Esc", "关闭或取消路线图虚像"),
    ]
    for key, meaning in rows:
        cells = table.add_row().cells
        cells[0].text = key
        cells[1].text = meaning
        for index, cell in enumerate(cells):
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if index == 0 else WD_ALIGN_PARAGRAPH.LEFT
            for run in cell.paragraphs[0].runs:
                set_run_font(run, 9.5, bold=index == 0)
    set_table_width(table, [2100, 7260])

    add_heading(doc, "5. 常见问题")
    add_bullet(doc, "按键没有反应：检查是否与程序固定热键冲突，并尝试以管理员身份启动。")
    add_bullet(doc, "识别结构正确但地图不对：若属于易混淆组，请点击侧门结构图手动选择对应布局，再按 Enter 锁定。")
    add_bullet(doc, "虚像偏移或比例不对：先核对布局是否选择正确，再依据提示决定是否复用 scale；不要仅凭局部结构重合判断布局。")
    add_bullet(doc, "需要重新设置按键：回到主窗口点击“游戏地图键”或“自定义热键”。")

    add_heading(doc, "6. 版权、开放与付费风险")
    add_callout(
        doc,
        "本软件免费提供并开放源代码",
        "创作者为 B站_飞侠樂迪。采用作者限制性授权，严禁任何个人或组织二次贩卖、付费激活、捆绑销售或冒充作者发布。",
        warning=True,
    )
    add_callout(
        doc,
        "如果您是购买获得",
        "请停止继续付款并保留订单、聊天及转账凭证，及时联系作者 B站_飞侠樂迪 核实来源。作者未授权任何第三方销售本软件。",
        warning=True,
    )

    add_heading(doc, "7. 用户包目录")
    add_bullet(doc, "GameMapIdentifier.exe：主程序。")
    add_bullet(doc, "config：运行配置与布局标定数据，请勿随意删除。")
    add_bullet(doc, "data：路线图、入口图及定位模板。")
    add_bullet(doc, "models：地图识别模型。")
    add_bullet(doc, "game_map_localizer：玩家定位程序及定位模型。")
    add_bullet(doc, "assets：界面资源、侧门图标与调试输出目录。")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
