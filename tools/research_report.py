"""Reproducible tables and figures for the research notebook and defense."""

from collections import Counter
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT
from tools.report_inputs import verify_inputs
from src.graph import Graph
from src.research_data import ALL, HELD_OUT, study_data
from src.visualization import draw_graph

OUT = ROOT / "outputs/research"
PARTS = {"audit": "Знакомые", "unseen": "Отложенные"}
METHODS = {
    "top": "CNN, первый",
    "111": "CNN + J",
    "hier": "CNN + J, λ₄ = 0,5",
    "catalogue": "Каталог",
    "STLSQ": "STLSQ",
    "NOTEARS": "NOTEARS → МНК",
}
TITLES = {eq.name: eq.title for eq in ALL}
BLUE, TEAL, RUST = "#284a83", "#008677", "#ba5132"


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def verify():
    info = read("manifest")
    verify_inputs(info["sha256"])
    return info["counts"]


def collection_table():
    return pd.DataFrame(
        [
            {
                "Режим": "Отложено" if e in HELD_OUT else "Обучение",
                "Уравнение": e.title,
                "Правая часть": e.output + " = " + e.formula,
            }
            for e in ALL
        ]
    )


def records():
    rows = []
    for seed in read("manifest")["model_seeds"]:
        for lam in ("0", "0.5"):
            for case in read(f"predictions_{seed}_{lam}"):
                for key, result in case["results"].items():
                    if lam == "0.5" and key != "111":
                        continue
                    rows.append(
                        dict(
                            seed=seed,
                            part=case["part"],
                            family=case["family"],
                            case=case["case"],
                            method=key if lam == "0" else "hier",
                            **result,
                        )
                    )
    for row in read("baselines"):
        rows.append(dict(seed=0, **row))
    frame = pd.DataFrame(rows)
    frame["exact"] = frame["exact"].astype(float)
    # A regression readout has no native expression DAG.
    frame.loc[frame.method.isin(["NOTEARS", "STLSQ"]), "exact"] = np.nan
    return frame


def summary(df, methods=METHODS):
    result = []
    for part, title in PARTS.items():
        for key, label in methods.items():
            sub = df[(df.part == part) & (df.method == key)]

            def average(metric, scale=1.0):
                values = sub.groupby("seed")[metric].mean().astype(float) * scale
                if values.isna().all():
                    return "—"
                fmt = ".1f" if scale == 100 else ".3f"
                return format(values.mean(), fmt) + (
                    f" ± {values.std(ddof=0):{fmt}}" if len(values) > 1 else ""
                )

            result.append(
                {
                    "Выборка": title,
                    "Метод": label,
                    "DAG, %": average("exact", 100),
                    "F1": average("f1"),
                    "L₂, медиана": f"{sub.l2.median():.4g}",
                    "L₂, среднее": f"{sub.l2.mean():.4g}",
                    "L₂ после воздействия": f"{sub.do_l2.mean():.4g}",
                    "Отказы": f"{(~sub.valid).sum()}/{len(sub)}",
                }
            )
    return pd.DataFrame(result)


def matches(df):
    rows = []
    for eq in HELD_OUT:
        sub = df[(df.family == eq.name) & (df.method == "111")]
        levels = Counter(sub.level)
        cat = df[(df.family == eq.name) & (df.method == "catalogue")]
        edits = [
            sub[k].mean()
            for k in ("add_vertices", "remove_vertices", "add_edges", "remove_edges")
        ]
        rows.append(
            {
                "Семейство": eq.title,
                "Уровень совпадения": " · ".join(
                    f"{k} × {v}" for k, v in levels.items()
                ),
                "±V, ±E": " / ".join(f"{v:.1f}" for v in edits),
                "F1": round(sub.f1.mean(), 3),
                "L₂ CNN": round(sub.l2.mean(), 4),
                "Ближайший из каталога": TITLES[cat.nearest.mode()[0]],
                "L₂ каталога": round(cat.l2.mean(), 4),
            }
        )
    return pd.DataFrame(rows)


def export(df):
    summary(df).to_csv(OUT / "summary.csv", index=False)
    cols = [
        "case",
        "seed",
        "level",
        "f1",
        "l2",
        "do_l2",
        "add_vertices",
        "remove_vertices",
        "add_edges",
        "remove_edges",
        "formula",
        "valid",
        "reason",
    ]
    df[df.method == "111"][cols].rename(columns={"level": "Уровень совпадения"}).to_csv(
        OUT / "graphs.csv", index=False
    )


def diagnostic_table():
    rows = []
    for method, label in (
        ("zero", "Зануление"),
        ("conditional", "Замена по соседям"),
        ("noise", "Локальный шум"),
    ):
        sample = [r for r in read("ablations") if r["method"] == method]
        rows.append(
            {
                "Абляция": label,
                "Активных входов": sum(r["active"] for r in sample),
                "Найдено": sum(r["active"] and r["impact"] > 0.05 for r in sample),
                "Ложные срабатывания": sum(
                    not r["active"] and r["impact"] > 0.05 for r in sample
                ),
                "Медиана отклика активных": round(
                    np.median([r["impact"] for r in sample if r["active"]]), 3
                ),
            }
        )
    return pd.DataFrame(rows)


def grid_summary():
    noise = pd.DataFrame(read("noise"))
    noise["Шум"] = noise.sigma.map(
        lambda s: "Из симулятора" if pd.isna(s) else f"{100*s:g}%"
    )
    return (
        noise.groupby(["method", "Шум"], sort=False)[["recall", "f1", "l2", "valid"]]
        .mean()
        .round(4)
    )


def save_plot(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


def style(ax):
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


def comparison_plot(df):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.6), layout="constrained")
    for ax, (part, title) in zip(axes, PARTS.items()):
        sub = df[df.part == part]
        scores = [sub[sub.method == k].f1.mean() for k in METHODS]
        y = np.arange(len(scores))
        ax.barh(y, scores, height=0.62, color=[BLUE, TEAL, BLUE, BLUE, RUST, BLUE])
        ax.set_yticks(y, list(METHODS.values()))
        ax.invert_yaxis()
        ax.set_xlim(0, 1.16)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title(title + " структуры", fontweight="bold", pad=14)
        for i, v in enumerate(scores):
            ax.text(v + 0.018, i, f"{v:.3f}", va="center")
        style(ax)
    save_plot(fig, "comparison")


def wave_plot():
    df = pd.DataFrame(read("design"))
    modes = ["single", "random", "axes"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), layout="constrained")
    for ax, key, label in zip(
        axes,
        ["rank", "terms", "l2"],
        ["Полный ранг, %", "Число членов из трёх", "Средняя ошибка L₂"],
    ):
        vals = []
        for mode in modes:
            s = df[df.strategy == mode][key]
            vals.append(100 * (s == 3).mean() if key == "rank" else s.mean())
        ax.bar(range(3), vals, width=0.64, color=[RUST, BLUE, TEAL])
        ax.set_xticks(range(3), ["Одна\nмода", "Случайно", "По осям"])
        for i, v in enumerate(vals):
            ax.text(
                i, v + 0.035 * max(vals), f"{v:.3g}", ha="center", fontweight="bold"
            )
        ax.set_ylim(0, 1.22 * max(vals))
        ax.set_title(label, pad=12, fontweight="bold")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(length=0, pad=7)
    save_plot(fig, "wave_design")


def noise_plot():
    frame = pd.DataFrame(read("noise"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.5), layout="constrained")
    for ax, method in zip(axes, ["CNN", "STLSQ"]):
        data = frame[(frame.method == method) & frame.sigma.notna()]
        grid = data.groupby(["nx", "nt", "sigma"]).l2.mean().unstack()
        ax.imshow(grid.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=0.45)
        for (i, j), v in np.ndenumerate(grid.values):
            ax.text(
                j,
                i,
                f"{v:.3f}",
                ha="center",
                va="center",
                color="white" if v > 0.26 else "#121b32",
            )
        ax.set_xticks(range(len(grid.columns)), [f"{s*100:g}%" for s in grid.columns])
        ax.set_yticks(range(len(grid.index)), [f"{x} × {t}" for x, t in grid.index])
        ax.set_title(method + "   •   средняя L₂", fontweight="bold", pad=12)
        ax.set_xlabel("Шум поля, доля стандартного отклонения")
        ax.set_ylabel("Точки x × t")
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save_plot(fig, "resolution")


def example(df):
    row = df[
        (df.case == "unseen_burgers_00") & (df.method == "111") & (df.seed == 17)
    ].iloc[0]
    case = next(c for c in study_data()["unseen"] if c["name"] == row["case"])
    forecast = Graph(tuple(map(tuple, row.nodes)), tuple(row.roots))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), layout="constrained")
    draw_graph(axes[0], case["reference"], case, "Эталон Бюргерса")
    draw_graph(
        axes[1],
        forecast,
        dict(outputs=case["outputs"], parameter_names=()),
        "CNN после отбора",
    )
    save_plot(fig, "burgers")
    print(row.formula)
    print(f"F1 = {row.f1:.3f}, относительная ошибка = {row.l2:.3f}")
