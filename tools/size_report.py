"""Check the paired CNN study and prepare presentation and notebook tables."""

import json
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data import ROOT
from tools.report_inputs import verify_inputs
from src.graph import Graph
from src.research_data import ALL, HELD_OUT
from tools.research_report import OUT, PARTS, read

SIZE_NAMES = {"small": "Малая", "base": "Базовая", "large": "Большая"}
ARCH_NAMES = {
    "base": "Базовая CNN",
    "deepsets": "Deep Sets",
    "residual": "Остаточная CNN",
    "attention": "CNN с вниманием",
}
MODEL_NAMES = {
    "small": "Малая CNN",
    "base": ARCH_NAMES["base"],
    "large": "Большая CNN",
    **{k: v for k, v in ARCH_NAMES.items() if k != "base"},
}
DIRECTORY = OUT / "sizes"
COLORS = ("#4f478c", "#3972a0", "#ba7045")


def data_inventory():
    """Count archive rows and graph dimensions without using padded node slots."""
    rows = Counter()
    groups = Counter()
    graphs = {}
    for folder in ("differential", "research"):
        path = ROOT / "data" / folder
        with np.load(path / "observations.npz") as tables:
            for case in json.loads((path / "cases.json").read_text()):
                group = case["partition"]
                groups[group] += 1
                for split in (
                    "train",
                    "validation",
                    "test",
                    "do_validation",
                    "do_test",
                ):
                    rows[split] += len(tables[case["name"] + "_" + split])
                g = case["graph"]
                graph = Graph(tuple(map(tuple, g["nodes"])), tuple(g["roots"]))
                if graphs.setdefault(case["family"], graph) != graph:
                    raise ValueError("Inconsistent graph labels")
    records = []
    for eq in ALL:
        g = graphs[eq.name]
        matrix = g.matrix((eq.output,))[0]
        records.append(
            dict(
                family=eq.name,
                title=eq.title,
                unseen=eq in HELD_OUT,
                vertices=len(matrix),
                edges=int(matrix.sum()),
                operations=len(g.nodes),
                coefficients=len(g.coefficient_ids()),
            )
        )
    if len(set(graphs.values())) != len(records):
        raise ValueError("Duplicate graph definitions")
    return pd.DataFrame(records).set_index("family"), dict(rows), dict(groups)


def size_records(architectures=False):
    manifest = read("sizes/architectures" if architectures else "sizes/manifest")
    expected = MODEL_NAMES if architectures else SIZE_NAMES
    if set(manifest["sizes"]) != set(expected):
        raise ValueError("Incomplete model comparison")
    held_out = {}
    verify_inputs(manifest["sha256"])
    results = []
    splits = {}
    for size, architecture in manifest["sizes"].items():
        for budget in manifest["budgets"]:
            for seed in manifest["seeds"]:
                run = read(f"sizes/{size}_{budget}_{seed}")
                train = tuple(run["train_cases"])
                if (
                    len(train) != 15 * budget
                    or len(set(train)) != len(train)
                    or splits.setdefault(budget, train) != train
                ):
                    raise ValueError("Training sets differ across widths")
                if (
                    run["architecture"] != architecture
                    or run["seed"] != seed
                    or run["size"] != size
                    or run["per_family"] != budget
                ):
                    raise ValueError("Architecture metadata mismatch")
                if len(run["rows"]) != 152 or any(
                    set(r["results"]) != {"top", "110", "111"} for r in run["rows"]
                ):
                    raise ValueError("Incomplete test predictions")
                for part, count in (("audit", 120), ("unseen", 32)):
                    ids = tuple(r["case"] for r in run["rows"] if r["part"] == part)
                    if len(set(ids)) != count or held_out.setdefault(part, ids) != ids:
                        raise ValueError("Inconsistent test cases across model runs")
                for row in run["rows"]:
                    extra = {k: v for k, v in row.items() if k != "results"}
                    for criterion, result in row["results"].items():
                        results.append(
                            dict(
                                size=size,
                                seed=seed,
                                budget=budget,
                                train=len(train),
                                params=run["parameters"],
                                criterion=criterion,
                                best_step=run["best_step"],
                                validation=run["best_validation"],
                                **extra,
                                **result,
                            )
                        )
    df = pd.DataFrame(results)
    if not set(splits[6]) < set(splits[24]) or set(splits[24]) & set(df.case):
        raise ValueError("Training and test partitions are inconsistent")
    return df


def summary(df):
    rows = []
    selected = df[df.criterion == "111"]
    for (budget, size, part), group in selected.groupby(
        ["budget", "size", "part"], sort=False
    ):
        seeds = group.groupby("seed").exact.mean() * 100
        rows.append(
            dict(
                size=size,
                train=int(group.train.iloc[0]),
                part=part,
                parameters=int(group.params.iloc[0]),
                predictions=len(group),
                correct=int(group.exact.sum()),
                dag_percent=seeds.mean(),
                std_percent=seeds.std(ddof=0),
                f1=group.f1.mean(),
                l2=group.l2.mean(),
                do_l2=group.do_l2.mean(),
                invalid=int((~group.valid).sum()),
                coverage=int(group.exact_in_beam.sum()),
                candidates=int(group.candidates.sum()),
                rejected=int(group.rejected.sum()),
                validation=group.groupby("seed").validation.first().mean(),
            )
        )
    return pd.DataFrame(rows)


def export(df, directory=DIRECTORY):
    directory.mkdir(parents=True, exist_ok=True)
    intervention_changes(df).to_csv(directory / "interventions.csv", index=False)
    summary(df).to_csv(directory / "summary.csv", index=False, float_format="%.8g")
    df.groupby(["train", "size", "seed", "part", "criterion"]).agg(
        count=("case", "size"),
        parameters=("params", "first"),
        correct=("exact", "sum"),
        valid=("valid", "sum"),
        f1=("f1", "mean"),
        l2=("l2", "mean"),
        do_l2=("do_l2", "mean"),
        in_beam=("exact_in_beam", "sum"),
        candidates=("candidates", "sum"),
        rejected=("rejected", "sum"),
        best_step=("best_step", "first"),
        validation=("validation", "first"),
    ).to_csv(directory / "by_seed.csv", float_format="%.8g")
    if directory != DIRECTORY:
        selected = df[(df.criterion == "111") & (df.part == "unseen")]
        selected.groupby(["size", "train", "family"]).agg(
            predictions=("case", "size"),
            correct=("exact", "sum"),
            coverage=("exact_in_beam", "sum"),
            f1=("f1", "mean"),
            l2=("l2", "mean"),
            invalid=("valid", lambda x: (~x).sum()),
        ).to_csv(directory / "families.csv", float_format="%.8g")
        return
    inventory, counts, groups = data_inventory()
    inventory.to_csv(directory / "graphs.csv")
    (directory / "data_counts.json").write_text(
        json.dumps(dict(rows=counts, groups=groups), indent=2)
    )


def display_summary(df):
    data = summary(df)
    data["Модель"] = data["size"].map(MODEL_NAMES)
    data["Выборка"] = data.part.map(PARTS)
    data["DAG, %"] = data.apply(
        lambda r: f"{r.dag_percent:.1f} ± {r.std_percent:.1f}", axis=1
    )
    return (
        data[
            [
                "Модель",
                "parameters",
                "train",
                "Выборка",
                "DAG, %",
                "f1",
                "l2",
                "do_l2",
                "invalid",
            ]
        ]
        .rename(
            columns={
                "parameters": "Параметры",
                "train": "Обучение",
                "f1": "F1",
                "l2": "L₂",
                "do_l2": "L₂ после воздействия",
                "invalid": "Отказы",
            }
        )
        .round(4)
    )


def plot_scores(df, names=SIZE_NAMES):
    """Show every initialization and the mean, on separate scales for the two tasks."""
    data = df[df.criterion == "111"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), layout="constrained")
    for ax, (part, name) in zip(axes, PARTS.items()):
        part_df = data[data.part == part]
        for offset, budget, color in [(-0.135, 90, COLORS[2]), (0.135, 360, COLORS[0])]:
            for i, size in enumerate(names):
                sub = part_df[(part_df.train == budget) & (part_df["size"] == size)]
                rates = 100 * sub.groupby("seed").exact.mean().to_numpy()
                x = i + offset
                ax.scatter(
                    x + np.linspace(-0.055, 0.055, len(rates)),
                    rates,
                    facecolors="white",
                    edgecolors=color,
                    s=45,
                    lw=1.6,
                    zorder=3,
                    label=f"{budget} реализаций" if not i else None,
                )
                ax.plot(
                    [x - 0.096, x + 0.096],
                    [rates.mean()] * 2,
                    color=color,
                    lw=3,
                    zorder=4,
                )
        ax.set_xticks(range(len(names)), names.values())
        ax.grid(axis="y", alpha=0.19)
        ax.set_title(name + " структуры", pad=12, fontsize=15)
        ax.set_ylabel("Доля точных DAG, %")
        ax.set_xlim(-0.5, len(names) - 0.5)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(max(-2, ymin - 1.2), min(102, ymax + 1.2))
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    return fig


def intervention_changes(df):
    """Pair the same candidate lists, switching only the intervention term."""
    rows = []
    for size in df["size"].unique():
        title = MODEL_NAMES[size]
        for train in (90, 360):
            subset = df[(df["size"] == size) & (df.train == train)]
            before, after = (
                subset[subset.criterion == key]
                .set_index(["part", "case", "seed"])
                .sort_index()
                for key in ("110", "111")
            )
            if not before.index.equals(after.index) or not before.index.is_unique:
                raise ValueError("Unpaired predictions")
            changed = (before.nodes.map(str) != after.nodes.map(str)) | (
                before.roots.map(str) != after.roots.map(str)
            )
            rows.append(
                {
                    "Модель": title,
                    "Обучение": train,
                    "Знакомые, смен": int(changed.loc["audit"].sum()),
                    "Новые, смен": int(changed.loc["unseen"].sum()),
                    "Стало верно": int((~before.exact & after.exact).sum()),
                    "Стало неверно": int((before.exact & ~after.exact).sum()),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    export(size_records())
    if (DIRECTORY / "architectures.json").exists():
        export(size_records(architectures=True), OUT / "architectures")
