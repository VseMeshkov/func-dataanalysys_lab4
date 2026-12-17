"""Figures and editable expression graphs for the intervention study."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from src.data import ROOT
from src.graph import Graph, INPUTS, NODE_START, SOURCES
from src.numerics import fit, predict
from tools.defense_style import BLUE, FONT, INK, LAVENDER, fmt
from tools.research_report import OUT, read

ASSETS = OUT / "presentation_assets"
COLORS = ("#4f478c", "#3972a0", "#ba7045")
DATA = ROOT / "data/research"


def example(frame, family):
    name = f"unseen_{family}_00"
    case = next(
        c for c in json.loads((DATA / "cases.json").read_text()) if c["name"] == name
    )
    result = frame[
        (frame.case == name) & (frame.seed == 17) & (frame.method == "111")
    ].iloc[0]
    graph = Graph(tuple(map(tuple, result.nodes)), tuple(result.roots))

    def load(split):
        table = arrays[f"{name}_{split}"]
        x = np.full((len(table), len(INPUTS)), np.nan)
        x[:, [INPUTS.index(k) for k in case["inputs"]]] = table[:, :-1]
        return x, table[:, -1:]

    with np.load(DATA / "observations.npz") as arrays:
        w, _, _ = fit(graph, *load("train"))
        x, y = load("test")
    pred = predict(graph, x, w)
    if not np.isclose(np.linalg.norm(y - pred) / np.linalg.norm(y), result.l2):
        raise ValueError(f"Несогласованная ошибка для {name}")
    return case, result, w, y, pred


def dag(slide, x, y, nodes, output, names):
    """Draw two binary branches feeding a common root in native PowerPoint shapes."""
    left, right, root = nodes
    if tuple(root[1:]) != (NODE_START, NODE_START + 1):
        raise ValueError("Для этой схемы нужны две ветви перед корнем")
    aliases = {
        "wave_xx": "uₓₓ",
        "wave_yy": "uᵧᵧ",
        "u_x": "uₓ",
        "u_xx": "uₓₓ",
        "v_x": "vₓ",
        **names,
    }
    operations = {"SCALE": "×", "MUL": "×", "ADD": "+", "SUB": "−"}
    positions = [
        (0, 0),
        (0, 0.73),
        (0, 1.68),
        (0, 2.41),
        (1.72, 0.365),
        (1.72, 2.045),
        (3.4, 1.205),
        (5.03, 1.205),
    ]
    labels = [
        aliases.get(SOURCES[arg], SOURCES[arg])
        for node in (left, right)
        for arg in node[1:]
    ]
    labels.extend([operations[node[0]] for node in nodes] + [output])
    width, height = 0.89, 0.50
    for src, dst in ((0, 4), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6), (6, 7)):
        sx, sy = positions[src]
        dx, dy = positions[dst]
        line = slide.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT,
            Inches(x + sx + width),
            Inches(y + sy + height / 2),
            Inches(x + dx),
            Inches(y + dy + height / 2),
        )
        line.line.color.rgb = RGBColor.from_string("716E94")
        line.line.width = Pt(1.5)
        arrow = OxmlElement("a:tailEnd")
        arrow.set("type", "triangle")
        line.line._get_or_add_ln().append(arrow)
    for i, ((dx, dy), label) in enumerate(zip(positions, labels)):
        node = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(x + dx),
            Inches(y + dy),
            Inches(width),
            Inches(height),
        )
        node.fill.solid()
        node.fill.fore_color.rgb = RGBColor.from_string(
            LAVENDER if i >= 4 else "F2F1FA"
        )
        node.line.color.rgb = RGBColor.from_string("908BB4")
        node.shadow.inherit = False
        tf = node.text_frame
        tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.text = label
        p.font.name = FONT
        p.font.size = Pt(19 if 4 <= i <= 6 else 16)
        p.font.color.rgb = RGBColor.from_string(BLUE if i >= 4 else INK)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ASSETS / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training():
    fig, ax = plt.subplots(figsize=(8.1, 3.75))
    for seed, color in zip(read("manifest")["model_seeds"], COLORS):
        entry = read(f"cnn_{seed}_0")
        history = entry["history"]
        steps = [r["step"] for r in history]
        values = [r["validation"] for r in history]
        ax.plot(steps, values, color=color, lw=2, label=f"seed {seed}")
        i = steps.index(entry["best_step"])
        ax.scatter(steps[i], values[i], color=color, s=34)
    ax.set(xlabel="Шаг обучения", ylabel="Кросс-энтропия на валидации")
    ax.legend(frameon=False, ncol=3, fontsize=11)
    ax.grid(alpha=0.17)
    save(fig, "training.png")


def scatter(y, pred):
    fig, ax = plt.subplots(figsize=(6.1, 3.75))
    bounds = [min(y.min(), pred.min()), max(y.max(), pred.max())]
    ax.plot(bounds, bounds, color=COLORS[2], lw=1.3, label="Точное совпадение")
    ax.scatter(y, pred, s=20, color=COLORS[0], alpha=0.65)
    ax.set(xlabel="Наблюдаемое ускорение uₜₜ", ylabel="Прогноз uₜₜ")
    ax.legend(frameon=False, fontsize=11)
    ax.grid(alpha=0.17)
    save(fig, "planar.png")


def design_matrices(design):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.25))
    for ax, mode, name in zip(
        axes, ("single", "random", "axes"), ("Одна мода", "Случайный набор", "Три оси")
    ):
        sample = next(
            r
            for r in design
            if r["strategy"] == mode and (mode != "random" or r["rank"] == 2)
        )
        matrix = np.square(sample["modes"])
        ax.imshow(
            matrix,
            cmap=matplotlib.colors.ListedColormap(["#f2f1fa", "#635d98"]),
            vmin=0,
            vmax=1,
        )
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v else "#35336d",
                fontsize=16,
            )
        ax.set_xticks(range(3), ["x", "y", "z"])
        ax.set_yticks(range(3), ["Опыт 1", "Опыт 2", "Опыт 3"])
        ax.tick_params(length=0, pad=6)
        ax.xaxis.tick_top()
        ax.set_title(name, pad=11, fontsize=15)
        ax.set_xlabel(f"Ранг матрицы — {sample['rank']}", labelpad=10, fontsize=13)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig, "directions.png")


def noise_chart(noise):
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 3.7), sharey=True)
    for ax, method in zip(axes, ("CNN", "STLSQ")):
        sub = noise[(noise.method == method) & noise.sigma.notna()]
        for (nx, nt), rows in sub.groupby(["nx", "nt"]):
            data = rows.groupby("sigma").l2.mean()
            ax.plot(
                range(len(data)),
                data,
                lw=2,
                marker="o" if nt == 12 else "s",
                ls="-" if nt == 12 else "--",
                ms=5,
                color=COLORS[0 if nx == 16 else 2],
                label=f"{nx} × {nt}",
            )
        ax.set_xticks(
            range(len(data)), [f"{s*100:g}%".replace(".", ",") for s in data.index]
        )
        ax.set_title(
            "CNN с отбором" if method == "CNN" else "Разреженная регрессия", fontsize=15
        )
        ax.set_xlabel("Уровень шума в поле")
        ax.set_ylim(0, 0.36)
        ax.set_yticks([0, 0.1, 0.2, 0.3])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, i: fmt(v)))
        ax.legend(
            frameon=False,
            ncol=4,
            loc="upper center",
            fontsize=10,
            handlelength=1.65,
            columnspacing=1,
        )
        ax.grid(alpha=0.17)
    axes[0].set_ylabel("Средняя ошибка L₂")
    save(fig, "noise.png")


def build_figures(frame, design, noise):
    ASSETS.mkdir(exist_ok=True)
    planar = example(frame, "planar")
    burgers = example(frame, "burgers")
    with plt.rc_context(
        {
            "font.family": FONT,
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        training()
        scatter(*planar[-2:])
        design_matrices(design)
        noise_chart(noise)
    return planar[:3], burgers[:3]
