"""Use Graphviz routing and editable PowerPoint nodes for the equation atlas."""

from functools import lru_cache
import json
import subprocess
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from pptx.oxml.xmlchemy import OxmlElement
from src.graph import NODE_START, WEIGHT_START
from src.more_graphs import OUT
from tools.graph_report import EQ, GROUP, graph, catalogue
from tools.research_sections import EQUATIONS
from tools.defense_style import (
    DefenseDeck,
    LAVENDER,
    BLUE,
    INK,
    MUTED,
    FONT,
    text,
    fmt,
    caption,
    fill,
)

FORMULAS = {k: f for k, _, f in EQUATIONS}
FORMULAS.update(
    {
        "harmonic": "q″ = −kq",
        "simple_pendulum": "q″ = −k sin(q)",
        "driven_drag": "q″ = −dq′ + bF",
        "free_duffing": "q″ = −kq − dq′ − bq³",
        "cubic": "q″ = −bq³",
        "vdp": "q″ = a(1 − q²)q′ − kq",
        "rayleigh": "q″ = aq′ − b(q′)³ − kq",
        "cubic_drag": "q″ = −d(q′)³",
        "string": "uₜₜ = a∂²u/∂x²",
        "membrane": "uₜₜ = a(∂²u/∂x² + ∂²u/∂y²)",
        "axial": "uₜₜ = a(∂²u/∂x² + ∂²u/∂y²) + b∂²u/∂z²",
        "decay": "uₜ = −du",
        "diffusion_decay": "uₜ = νuₓₓ − du",
        "drift_decay": "uₜ = −vuₓ − du",
        "logistic": "uₜ = ru(1 − u)",
        "driven_spring": "q″ = −kq + bF",
        "hardening": "q″ = −kq − bq³",
        "sine_drive": "q″ = −k sin(q) + bF",
        "mass_plane": "uₜₜ = a∂²u/∂x² + b∂²u/∂y² − m²u",
        "quadratic_decay": "uₜ = −du²",
        "drift_diffusion_decay": "uₜ = νuₓₓ − uₓ − du",
    }
)
LABELS = {
    "wave_xx": "∂²u/∂x²",
    "wave_yy": "∂²u/∂y²",
    "wave_zz": "∂²u/∂z²",
    "u_x": "uₓ",
    "u_xx": "uₓₓ",
    "v_x": "vₓ",
    "q_t": "q′",
    "q_tt": "q″",
    "wave_tt": "uₜₜ",
    "u_t": "uₜ",
    "x": "F",
    "one": "1",
    "omega_t": "ωₜ",
    "omega_adv": "A",
    "omega_lap": "Δω",
    "curl_force": "rot F",
    "nu": "ν",
    "cx": "a",
    "cy": "b",
    "cz": "c",
    "c2": "c²",
    "m2": "m²",
}
OPS = {
    "ADD": "+",
    "SUB": "−",
    "SCALE": "×",
    "MUL": "×",
    "NEG": "−1 ×",
    "SIN": "sin",
    "SQUARE": "x²",
    "ID": "=",
    "DIV": "÷",
    "LOG": "log",
}
LEGEND = {
    "wave": "uₜₜ = ∂²u/∂t². В трёх измерениях Δu = ∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z².",
    "ode": "q — координата, q′ — скорость, q″ — ускорение, F — внешняя сила.",
    "vorticity": "A — перенос завихренности потоком, Δω — лапласиан завихренности, rot F — ротор внешней силы.",
    "field": "u — значение поля. Нижние индексы обозначают производные по пространству или времени.",
    "heat": "uₓ и uₓₓ — первая и вторая производные по координате x. Выход графа — скорость изменения поля.",
}
PAIRS = [
    ("Линейные колебания", "harmonic", "spring"),
    ("Внешняя сила и сопротивление", "forced", "driven_drag"),
    ("Маятник с затуханием и без него", "simple_pendulum", "pendulum"),
    ("Законы торможения", "drag", "cubic_drag"),
    ("Осциллятор Дуффинга", "free_duffing", "duffing"),
    ("Автоколебания", "vdp", "rayleigh"),
    ("Нелинейные зависимости", "cubic", "logistic"),
    ("Струна и мембрана", "string", "membrane"),
    ("Изотропная и анизотропная волны", "wave", "anisotropic"),
    ("Волны в трёх измерениях", "axial", "klein_gordon"),
    ("Диффузия и перенос", "heat", "transport"),
    ("Линейный распад и диффузия", "decay", "diffusion_decay"),
    ("Перенос и потери", "drift_decay", "acoustic"),
    ("Волны Максвелла и Альвена", "maxwell", "alfven"),
    ("Динамика завихренности", "navier", "navier_forced"),
    ("Вынужденные колебания маятника", "driven_pendulum", "sine_drive"),
    ("Пружина и нелинейный осциллятор", "driven_spring", "hardening"),
    ("Двумерные волны", "planar", "mass_plane"),
    ("Перенос скалярного поля", "advection", "drift_diffusion_decay"),
    ("Квадратичная нелинейность", "quadratic_decay", "burgers"),
]
ORDER = [key for _, left, right in PAIRS for key in (left, right)]


def role(name):
    return "Вне обучения" if GROUP[name] == "transfer" else "В обучении"


@lru_cache(None)
def layout(name):
    e = EQ[name]
    g = graph(e)
    matrix, labels = g.matrix((e.output,), parameter_names=e.parameters)
    ids = sorted(g.live())
    nodes = []
    subtract = set()
    for idx, label in enumerate(labels):
        if idx == len(ids):
            kind = "output"
        elif ids[idx] < NODE_START:
            kind = "parameter" if ids[idx] >= WEIGHT_START else "input"
        else:
            kind = "op"
            op, a, b = g.nodes[ids[idx] - NODE_START]
            label = "x²" if op == "MUL" and a == b else OPS[op]
            if op == "SUB":
                subtract.add((ids.index(b), idx))
        nodes.append((kind, LABELS.get(label, label)))
    dot = [
        "digraph G {",
        "graph [rankdir=LR, splines=polyline, nodesep=0.21, ranksep=0.44, ordering=in];",
        'node [shape=box, fixedsize=true, width=0.82, height=0.44, label=""];',
    ]
    dot.extend(f"n{i};" for i in range(len(nodes)))
    edges = [
        (j, i) for i, row in enumerate(matrix) for j, value in enumerate(row) if value
    ]
    dot.extend(f"n{a} -> n{b};" for a, b in edges)
    dot.append("}")
    spec = json.loads(
        subprocess.check_output(["dot", "-Tjson"], input="\n".join(dot).encode())
    )
    if len(spec["edges"]) != int(matrix.sum()) or len(spec["objects"]) != len(nodes):
        raise ValueError(name)
    return nodes, subtract, spec


def diagram(slide, name, x, y, width, height, cap=1.5, *, output_label=None):
    nodes, subtract, spec = layout(name)
    _, _, w, h = map(float, spec["bb"].split(","))
    scale = min(width / w, height / h, cap / 72)

    def pt(a, b):
        return (
            x + (width - w * scale) / 2 + a * scale,
            y + (height - h * scale) / 2 + (h - b) * scale,
        )

    for edge in spec["edges"]:
        u, v = edge["tail"], edge["head"]
        color = "B45B35" if (u, v) in subtract else "706D97"
        curve = next(obj["points"] for obj in edge["_draw_"] if obj["op"] == "b")
        tip = next(obj["points"][1] for obj in edge["_hdraw_"] if obj["op"] == "P")
        points = [pt(*p) for p in curve[::3][:-1]] + [pt(*tip)]
        points = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
        for i, (left, right) in enumerate(zip(points, points[1:])):
            conn = slide.shapes.add_connector(
                MSO_CONNECTOR.STRAIGHT, *[Inches(q) for q in (*left, *right)]
            )
            conn.shadow.inherit = False
            conn.line.width = Pt(max(1.1, min(2.0, scale * 94)))
            conn.line.color.rgb = RGBColor.from_string(color)
            if i == len(points) - 2:
                arrow = OxmlElement("a:tailEnd")
                arrow.set("type", "triangle")
                conn.line._get_or_add_ln().append(arrow)
    for obj in spec["objects"]:
        i = int(obj["name"][1:])
        kind, label = nodes[i]
        if kind == "output" and output_label is not None:
            label = output_label
        px, py = pt(*map(float, obj["pos"].split(",")))
        nw, nh = [float(obj[k]) * 72 * scale for k in ("width", "height")]
        node = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            *[Inches(v) for v in (px - nw / 2, py - nh / 2, nw, nh)],
        )
        node.name = f"{name}_{i}_{kind}"
        node.shadow.inherit = False
        node.fill.solid()
        node.fill.fore_color.rgb = RGBColor.from_string(
            {"input": "F4F3FB", "parameter": "E6F1F7", "op": LAVENDER, "output": BLUE}[
                kind
            ]
        )
        node.line.color.rgb = RGBColor.from_string(
            BLUE if kind == "output" else "918DB4"
        )
        node.line.width = Pt(0.9)
        frame = node.text_frame
        frame.word_wrap = False
        frame.margin_top = frame.margin_bottom = frame.margin_left = (
            frame.margin_right
        ) = 0
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.text = label
        p.font.name = FONT
        p.font.size = Pt(min(24, scale * 72 * (14 if len(label) > 4 else 17)))
        p.font.color.rgb = RGBColor.from_string("FFFFFF" if kind == "output" else INK)
        p.font.bold = kind in ("op", "output")


def build(stats):
    deck = DefenseDeck("Графы 40 дифференциальных уравнений", len(PAIRS), OUT)
    sizes = catalogue()
    if set(FORMULAS) != set(ORDER) or len(ORDER) != len(set(ORDER)):
        raise ValueError("Incomplete atlas")
    for title, left, right in PAIRS:
        assert role(left) == role(right)
        detail = LEGEND[EQ[left].group]
        s = deck.base(
            title,
            f"{role(left)}. Слева {FORMULAS[left]}, справа {FORMULAS[right]}. {detail} Светлые узлы обозначают входы, голубые — параметры, сиреневые — операции. Оранжевая стрелка отмечает вычитаемое. DAG — граф вычислений без циклов. Числитель показывает число точных графов. L₂ — относительная ошибка предсказанной производной. Результаты базовой CNN с интервенцией A на 720 обучающих примерах приведены для восьми проверочных реализаций и трёх запусков. S — среднее сходство размеченных вершин и связей по Дайсу, F1 сравнивает слагаемые. При отказе обе оценки равны нулю. Отказ исключается из среднего L₂.",
        )
        fill(s, 6.65, 1.15, 0.014, 5.06, LAVENDER)
        for col, key in enumerate((left, right)):
            x = 0.26 + 6.52 * col
            row = stats["by_family"].loc[("wide24", key)]
            g = sizes.loc[key]
            text(s, x, 1.14, 6.23, 0.79, EQ[key].title, 16.5, bold=True, center=True)
            text(
                s,
                x,
                1.99,
                6.23,
                0.46,
                FORMULAS[key],
                18,
                serif=True,
                center=True,
                color=BLUE,
            )
            diagram(s, key, x + 0.06, 2.61, 6.11, 2.39, cap=1.23)
            text(
                s,
                x,
                5.25,
                6.23,
                0.4,
                f"Вершин — {g.vertices}    Рёбер — {g.edges}    Коэффициентов — {g.coefficients}",
                13.5,
                color=MUTED,
                center=True,
            )
            text(
                s,
                x,
                5.85,
                6.23,
                0.48,
                f"DAG {int(row.correct)}/24    S {fmt(row.similarity,3)}    F1 {fmt(row.f1,3)}    L₂ {fmt(row.l2,4)}",
                14,
                bold=True,
                color=BLUE,
                center=True,
            )
        if (
            stats["by_family"].loc[("wide24", left), "invalid"]
            or stats["by_family"].loc[("wide24", right), "invalid"]
        ):
            failed = (
                "слева"
                if stats["by_family"].loc[("wide24", left), "invalid"]
                else "справа"
            )
            detail = f"Один отказ {failed}. L₂ по 23 прогнозам. q′ — скорость, q″ — ускорение, F — внешняя сила."
        elif EQ[left].group != EQ[right].group:
            detail = "Голубые узлы — параметры, сиреневые — операции. Оранжевая стрелка отмечает вычитаемое."
        caption(s, f"{role(left)}  ·  {detail}")
    deck.prs.save(OUT / "atlas.pptx")
