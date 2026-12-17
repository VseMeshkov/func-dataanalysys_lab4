"""Typography, layout and notes shared by the two defense presentations."""

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

LAVENDER = "D6D6F0"
BLUE = "35336D"
INK = "161620"
MUTED = "505063"
FONT = "DejaVu Sans"


def text(
    slide,
    x,
    y,
    w,
    h,
    value,
    size=19,
    *,
    bold=False,
    color=INK,
    center=False,
    serif=False,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = line
        p.font.name = "DejaVu Serif" if serif else FONT
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string(color)
        p.space_after = Pt(5)
        if center:
            p.alignment = PP_ALIGN.CENTER
    return box


def fill(slide, x, y, w, h, color, rounded=False):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(color)
    shape.line.fill.background()
    if rounded:
        shape.adjustments[0] = 0.08
    return shape


def bullets(slide, x, y, w, items, size=18, step=0.60, height=0.53):
    for i, item in enumerate(items):
        top = y + i * step
        text(slide, x, top + 0.02, 0.25, 0.35, "●", 10, color=BLUE)
        text(slide, x + 0.32, top, w - 0.32, height, item, size)


def caption(slide, value, y=6.65, center=False):
    text(slide, 0.36, y, 12.6, 0.43, value, 14, color=MUTED, center=center)


def table(slide, x, y, widths, rows, height=0.36, size=15):
    grid = slide.shapes.add_table(
        len(rows),
        len(widths),
        Inches(x),
        Inches(y),
        Inches(sum(widths)),
        Inches(height * len(rows)),
    ).table
    for column, width in zip(grid.columns, widths):
        column.width = Inches(width)
    for i, row in enumerate(rows):
        for j, content in enumerate(row):
            cell = grid.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(
                "EDECF8" if i == 0 else "FFFFFF"
            )
            cell.margin_top = cell.margin_bottom = 0
            cell.margin_left = cell.margin_right = Inches(0.10)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = content
            p.font.name = FONT
            p.font.size = Pt(size)
            p.font.bold = i == 0
            p.font.color.rgb = RGBColor.from_string(INK)
            if j > 0:
                p.alignment = PP_ALIGN.CENTER


def fmt(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


class DefenseDeck:
    def __init__(self, title, total, assets):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.prs.core_properties.title = title
        self.prs.core_properties.author = "Мешков Владислав"
        self.total = total
        self.assets = assets
        self.notes = []

    def figure(self, slide, name, x, y, w, h):
        path = self.assets / name
        with Image.open(path) as im:
            iw, ih = im.size
        scale = min(w / iw, h / ih)
        width, height = iw * scale, ih * scale
        slide.shapes.add_picture(
            str(path),
            Inches(x + (w - width) / 2),
            Inches(y + (h - height) / 2),
            width=Inches(width),
            height=Inches(height),
        )

    def base(self, title, note, cover=False):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
        if not cover:
            fill(slide, 0, 0, 13.333, 0.81, LAVENDER)
            text(slide, 0.34, 0.19, 12.6, 0.57, title, 28)
        number = len(self.prs.slides)
        number_box = text(
            slide, 11.9, 7.17, 1.21, 0.22, f"{number} / {self.total}", 9, bold=True
        )
        number_box.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
        slide.notes_slide.notes_text_frame.text = note
        self.notes.append(dict(number=number, title=title, note=note))
        return slide


def cover(s, title, subtitle):
    fill(s, 0.23, 1.40, 12.93, 1.94, "DADAE3", rounded=True)
    fill(s, 0.16, 1.31, 12.93, 1.94, LAVENDER, rounded=True)
    text(
        s,
        0.53,
        1.65,
        12.2,
        0.94,
        title,
        26,
        center=True,
    )
    text(
        s,
        0.53,
        2.73,
        12.2,
        0.32,
        subtitle,
        18,
        center=True,
    )
    text(s, 0.53, 3.97, 12.2, 0.42, "Мешков Владислав", 20, center=True)
    text(
        s,
        0.53,
        4.64,
        12.2,
        0.42,
        "Московский физико-технический институт",
        16,
        center=True,
    )
    text(s, 0.53, 5.33, 12.2, 0.37, "2026 г.", 16, center=True)


def heading(slide, y, message, size=20):
    text(slide, 0.42, y, 12.5, 0.7, message, size, bold=True)


def formula(slide, y, message, size=23):
    text(slide, 0.39, y, 12.5, 0.65, message, size, serif=True, center=True)


def centered_table(slide, y, widths, rows, height=0.56, size=16):
    table(slide, (13.333 - sum(widths)) / 2, y, widths, rows, height=height, size=size)
