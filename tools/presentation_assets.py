"""Figures for the differential-equation notebook and defense."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import ROOT
from src.differential import EQUATIONS, load_collection, rk4
from src.graph import Graph, INPUTS, NODE_START
from src.numerics import fit, predict
from src.visualization import draw_graph

ASSETS = ROOT / "outputs/presentation_assets"
RESULTS = ROOT / "outputs/differential/results.json"
COLORS = ("#4f478c", "#3972a0", "#ba7045")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def as_graph(record):
    graph = record["graph"]
    return Graph(tuple(map(tuple, graph["nodes"])), tuple(graph["roots"]))


def forced_rollout(case, graph, fitted, strength):
    """Integrate reference and predicted RHS from the same new initial state."""
    k, d, b = case["true_coefficients"][:3]
    columns = [INPUTS.index(key) for key in case["inputs"]]
    table = np.full((1, len(INPUTS)), np.nan)

    def reference(t, state):
        q, velocity = state
        return np.array([velocity, -k * q - d * velocity + b * strength * np.sin(t)])

    def learned(t, state):
        q, velocity = state
        table[0, columns] = q, velocity, strength * np.sin(t)
        return np.array([velocity, predict(graph, table, fitted)[0, 0]])

    dt = 0.045
    times = np.arange(140) * dt
    trajectories = []
    for rhs in (reference, learned):
        q = np.empty(len(times))
        state = np.array([0.8, -0.3])
        q[0] = state[0]
        for i in range(1, len(times)):
            state = rk4(rhs, state, times[i - 1], dt)
            q[i] = state[0]
        trajectories.append(q)
    return times, *trajectories


def build():
    ASSETS.mkdir(exist_ok=True)
    result = json.loads(RESULTS.read_text())
    groups = load_collection()
    cases = {case["name"]: case for case in groups["audit"]}
    runs = result["runs"]
    records = [row for run in runs for row in run["audit"]]
    valid = [row for row in records if row["valid"]]
    example = next(row for row in records if "decoder_trace" in row)
    failure = next((row for row in valid if not row["exact_graph"]), None)
    case = cases[example["name"]]
    graph = as_graph(example)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    training_examples = {}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 3.6))
    for ax, family, title, aliases in (
        (
            axes[0],
            "forced",
            "Вынужденный осциллятор",
            {"x": "F(t)", "q_t": "q′", "q_tt": "q″"},
        ),
        (
            axes[1],
            "wave",
            "Изотропная волна",
            {"wave_xx": "uₓₓ", "wave_yy": "uᵧᵧ", "wave_zz": "u_zz", "wave_tt": "uₜₜ"},
        ),
    ):
        sample = next(c for c in groups["train"] if c["family"] == family)
        x, y = sample["splits"]["train"]
        columns = [INPUTS.index(name) for name in sample["inputs"]]
        training_examples[family] = dict(
            name=sample["name"],
            columns=[
                aliases.get(name, name)
                for name in (*sample["inputs"], *sample["outputs"])
            ],
            rows=np.column_stack((x[:3, columns], y[:3])).tolist(),
        )
        draw_graph(ax, sample["reference"], sample, title)
        for item in ax.texts:
            item.set_text(aliases.get(item.get_text(), item.get_text()))
            item.set_fontsize(10)
    save(fig, "differential_reference_graphs.png")

    forced = next(
        row
        for row in runs[0]["audit"]
        if row["family"] == "forced" and row["valid"] and row["exact_graph"]
    )
    forced_case = cases[forced["name"]]
    forced_graph = as_graph(forced)
    fitted, _, _ = fit(forced_graph, *forced_case["splits"]["train"])
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    draw_graph(ax, forced_graph, forced_case, "")
    aliases = {"x": "F(t)", "q_t": "q′", "q_tt": "q″"}
    for item in ax.texts:
        item.set_text(aliases.get(item.get_text(), item.get_text()))
        item.set_fontsize(11)
    save(fig, "ode_predicted_graph.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.25), sharey=True)
    rollout_errors = []
    for ax, strength in zip(axes, (1.0, 0.0)):
        t, observed, predicted = forced_rollout(
            forced_case, forced_graph, fitted, strength
        )
        rollout_errors.append(
            float(np.linalg.norm(observed - predicted) / np.linalg.norm(observed))
        )
        ax.plot(t, observed, color=COLORS[1], lw=2, label="Эталонное ОДУ")
        ax.plot(t, predicted, "--", color=COLORS[2], lw=1.6, label="ОДУ из графа CNN")
        ax.set(
            title="F(t) = sin(t)" if strength else "Сила отключена", xlabel="Время t"
        )
        ax.grid(alpha=0.16)
    axes[0].set_ylabel("Координата q(t)")
    axes[0].legend(frameon=False, fontsize=10)
    save(fig, "ode_rollout.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True, sharey=True)
    for ax, (x, y), title in zip(
        axes,
        (case["splits"]["validation"], case["interventions"]["validation"]),
        ("Обычное начальное поле", "Изменены амплитуды мод"),
    ):
        lap = x[:, [INPUTS.index(f"wave_{v}{v}") for v in "xyz"]].sum(1)
        ax.scatter(lap, y[:, 0], s=13, alpha=0.7, c=COLORS[0])
        ax.set(title=title, xlabel="Δu")
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("uₜₜ")
    save(fig, "differential_data.png")

    fig, ax = plt.subplots(figsize=(9, 3.25))
    for run, color in zip(runs, COLORS, strict=False):
        h = run["history"]
        steps, values = [p["epoch"] for p in h], [p["validation"] for p in h]
        ax.plot(steps, values, lw=2, c=color, label=f"seed {run['seed']}")
        i = int(np.argmin(values))
        ax.scatter(steps[i], values[i], c=color)
    ax.set(xlabel="Обновления весов", ylabel="Кросс-энтропия на валидации")
    ax.legend(ncol=3, frameon=False)
    ax.grid(alpha=0.17)
    save(fig, "differential_training.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    steps = (1, 2, len(graph.nodes))
    for ax, step in zip(axes, steps):
        part = (
            graph
            if step == len(graph.nodes)
            else Graph(graph.nodes[:step], (NODE_START + step - 1,))
        )
        draw_graph(
            ax,
            part,
            case if part is graph else dict(case, outputs=("h",)),
            f"Узлов: {step}",
        )
        for item in ax.texts:
            item.set_fontsize(10)
    save(fig, "differential_steps.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    weights, _, _ = fit(graph, *case["splits"]["train"])
    for ax, (x, y), title in zip(
        axes,
        (case["splits"]["test"], case["interventions"]["test"]),
        ("Обычный тест", "Изменённое начальное поле"),
    ):
        predictions = predict(graph, x, weights)
        lo, hi = min(y.min(), predictions.min()), max(y.max(), predictions.max())
        ax.plot([lo, hi], [lo, hi], c=COLORS[2], lw=1.3)
        ax.scatter(y[:, 0], predictions[:, 0], s=13, alpha=0.66, color=COLORS[0])
        ax.set(title=title, xlabel="Наблюдаемый uₜₜ", ylabel="Прогноз uₜₜ")
        ax.grid(alpha=0.15)
    save(fig, "differential_fit.png")

    per_family = []
    for eq in EQUATIONS:
        rows = [row for row in records if row["family"] == eq.name]
        per_family.append((eq.title, sum(r["exact_graph"] for r in rows), len(rows)))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        [name for name, _, _ in per_family],
        [100 * yes / n for _, yes, n in per_family],
        color=COLORS[0],
    )
    ax.set(xlim=(0, 104), xlabel="Точное восстановление графа, %")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.16)
    save(fig, "differential_accuracy.png")

    stats = dict(
        training_examples=training_examples,
        ode_example=forced,
        ode_true=list(forced_case["true_coefficients"][:3]),
        ode_rollout_errors=rollout_errors,
        exact=float(np.mean([row["exact_graph"] for row in records])),
        exact_std=(
            float(
                np.std(
                    [
                        np.mean([row["exact_graph"] for row in run["audit"]])
                        for run in runs
                    ],
                    ddof=1,
                )
            )
            if len(runs) > 1
            else 0.0
        ),
        probability_exact=float(np.mean([row["probability_exact"] for row in records])),
        coverage=float(np.mean([row["coverage"] for row in records])),
        valid=len(valid),
        total=len(records),
        median_error=float(np.median([r["test"]["relative_l2"] for r in valid])),
        median_do_error=float(
            np.median(
                [
                    r["intervention_test"]["scaled_l2"]
                    for r in valid
                    if "intervention_test" in r
                ]
            )
        ),
        per_family=per_family,
        example=example,
        failure=failure,
        true_c2=case["true_coefficients"][0],
    )
    (ASSETS / "differential_metrics.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2)
    )
    return result, stats


if __name__ == "__main__":
    build()
