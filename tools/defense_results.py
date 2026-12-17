"""Read paired projections for a presentation organized by the train/test split."""

import json

import pandas as pd

from src.data import ROOT
from tools.report_inputs import verify_inputs
from tools.graph_report import OUT, aggregate, similarity
from tools.size_report import MODEL_NAMES, size_records


def comparison(graphs):
    """Evaluate all encoders on the same ten held-out equations, once per seed."""
    sizes = size_records(architectures=True)
    original = sizes[(sizes.criterion == "111") & (sizes.train == 360)].copy()
    original["similarity"] = [
        similarity(row, row["family"]) for row in original.to_dict("records")
    ]
    original["model"] = original["size"]
    rest = graphs[
        graphs.model.isin(MODEL_NAMES) & (graphs.block == "transfer") & graphs.added
    ].assign(part="unseen")
    combined = pd.concat([original, rest], ignore_index=True)
    for part, count in (("audit", 120), ("unseen", 80)):
        cases = combined[combined.part == part]
        indices = cases.groupby(["seed", "model"]).case.agg(frozenset)
        if (
            len(indices) != 18
            or len(set(indices)) != 1
            or len(indices.iloc[0]) != count
            or len(cases) != count * 18
        ):
            raise ValueError("Architecture comparison is not paired")
    results = aggregate(combined, ["model", "part"])
    results["parameters"] = (
        original.groupby("model").params.first().reindex(results.index, level="model")
    )
    return results


def metrics(graphs):
    selected = graphs[graphs.model.isin(["wide12", "wide24"])].copy()
    selected["part"] = selected.block.map(
        {"original": "audit", "added": "audit", "transfer": "unseen"}
    )
    return aggregate(selected, ["model", "part"])


def baselines(graphs):
    info = json.loads((OUT / "baseline_manifest.json").read_text())
    verify_inputs(info["sha256"], OUT)
    rows = json.loads((OUT / "baselines.json").read_text())
    methods = pd.DataFrame(rows)
    cnn = graphs[graphs.model == "wide24"].copy()
    cnn["part"] = cnn.block.map(
        {"original": "audit", "added": "audit", "transfer": "unseen"}
    )
    expected = set(zip(cnn.case, cnn.part))
    for name in ("catalogue", "STLSQ", "NOTEARS"):
        subset = methods[methods.method == name]
        if len(subset) != 320 or set(zip(subset.case, subset.part)) != expected:
            raise ValueError("Different evaluation splits")
    data = pd.concat([methods, cnn.assign(method="CNN")], ignore_index=True)
    return data.groupby(["method", "part"]).agg(
        n=("case", "size"),
        f1=("f1", "mean"),
        l2=("l2", "mean"),
        invalid=("valid", lambda x: (~x).sum()),
    )


def method_example():
    """Display one matched prediction per method on the same held-out field."""
    case = "unseen_burgers_00"
    cnn = json.loads((OUT / "predictions_wide24_41.json").read_text())["records"]
    rows = {"CNN": next(r["results"]["111"] for r in cnn if r["case"] == case)}
    for row in json.loads((OUT / "baselines.json").read_text()):
        if row["case"] == case:
            rows[row["method"]] = row
    target = {"u_xx", "u*u_x"}
    labels = {"u_xx": "uₓₓ", "u*u_x": "u · uₓ", "u": "u"}
    result = {}
    for key, row in rows.items():
        terms = set(row["terms"])
        if (
            not row["valid"]
            or set(row["target"]) != target
            or not terms <= labels.keys()
        ):
            raise ValueError("Check the Burgers comparison example")
        result[key] = (",  ".join(labels[t] for t in labels if t in terms), row["f1"])
    return result


def ranking():
    rows = []
    for seed in (17, 23, 41):
        result = json.loads((OUT / f"predictions_wide24_{seed}.json").read_text())
        for c in result["records"]:
            for key, row in c["results"].items():
                rows.append(
                    dict(
                        part=c["partition"],
                        criterion=key,
                        seed=seed,
                        case=c["case"],
                        **dict(row, similarity=similarity(row, c["family"])),
                    )
                )
    return (
        pd.DataFrame(rows)
        .groupby(["part", "criterion"])
        .agg(
            correct=("exact", "sum"),
            similarity=("similarity", "mean"),
            n=("case", "size"),
            invalid=("valid", lambda x: (~x).sum()),
            f1=("f1", "mean"),
            l2=("l2", "mean"),
            do_l2=("do_l2", "mean"),
        )
    )


def criterion_study():
    info = json.loads((OUT / "j_manifest.json").read_text())
    verify_inputs(info["sha256"])
    grid = pd.read_csv(OUT / "j_grid.csv").set_index(["alpha", "beta"])
    if len(grid) != 25 or list(grid.index[grid.chosen]) != [tuple(info["selected"])]:
        raise ValueError("Inconsistent grid")
    audit = pd.read_csv(OUT / "j_audit.csv")
    pairs = audit.groupby(["part", "case", "seed"]).rule.agg(frozenset)
    if (
        len(audit) != 1920
        or len(pairs) != 960
        or not pairs.eq(frozenset(("fixed", "tuned"))).all()
    ):
        raise ValueError("Unpaired criterion comparison")
    summary = audit.groupby(["rule", "part"]).agg(
        n=("case", "size"),
        correct=("exact", "sum"),
        similarity=("similarity", "mean"),
        l2=("l2", "mean"),
        do_l2=("do_l2", "mean"),
        invalid=("valid", lambda valid: (~valid).sum()),
        changed=("changed", "sum"),
    )
    summary["similarity_sd"] = (
        audit.groupby(["rule", "part", "seed"])
        .similarity.mean()
        .groupby(level=[0, 1])
        .std(ddof=0)
    )
    return grid, summary


def paired_interventions():
    info = json.loads((OUT / "intervention_manifest.json").read_text())
    verify_inputs(info["sha256"])
    rows = pd.read_csv(OUT / "intervention_choices.csv")
    expected = frozenset(("none", "A", "B", "mixed", "full"))
    pairs = rows.groupby(["part", "seed", "case"]).plan.agg(frozenset)
    if len(rows) != 4800 or len(pairs) != 960 or not pairs.eq(expected).all():
        raise ValueError("Unpaired intervention comparison")

    def summary(keys):
        return rows.groupby(keys).agg(
            n=("case", "size"),
            correct=("exact", "sum"),
            similarity=("similarity", "mean"),
            l2=("l2", "mean"),
            l2_a=("do_l2", "mean"),
            l2_b=("b_l2", "mean"),
            invalid=("valid", lambda v: (~v).sum()),
            invalid_b=("b_l2", lambda v: v.isna().sum()),
            changed=("changed", "sum"),
            gains=("gain", lambda d: (d > 0).sum()),
            losses=("gain", lambda d: (d < 0).sum()),
        )

    by_seed = summary(["part", "plan", "seed"])
    totals = summary(["part", "plan"])
    for col in ("correct", "similarity", "l2", "l2_a", "l2_b"):
        totals[col + "_sd"] = by_seed[col].groupby(level=[0, 1]).std(ddof=0)
    by_seed.to_csv(OUT / "intervention_seeds.csv", float_format="%.8g")
    return totals


def export(graphs):
    data = {
        "architectures": comparison(graphs),
        "scores": metrics(graphs),
        "methods": baselines(graphs),
        "selection": ranking(),
        "weights": criterion_study()[1],
        "interventions": paired_interventions(),
    }
    for key, table in data.items():
        table.to_csv(OUT / f"defense_{key}.csv", float_format="%.8g")
    return data


def transport_example():
    """Run one archived row through the two branches of the transport equation."""
    import numpy as np
    from src.differential import as_table
    from src.numerics import fit, predict
    from tools.graph_report import graph, EQ

    eq = EQ["transport"]
    g = graph(eq)
    with np.load(ROOT / "data/differential/observations.npz") as archive:
        train = as_table(archive["audit_transport_00_train"], eq.inputs)
        check = archive["audit_transport_00_validation"][:1]
    w, _, _ = fit(g, *train)
    ux, uxx, observed = check[0]
    diffusion, drift = w[0] * uxx, w[1] * ux
    pred = predict(g, as_table(check, eq.inputs)[0], w).item()
    np.testing.assert_allclose(pred, diffusion - drift)
    return dict(
        nu=w[0],
        v=w[1],
        ux=ux,
        uxx=uxx,
        diffusion=diffusion,
        drift=drift,
        pred=pred,
        observed=observed,
    )


def duffing_comparison():
    """Explain the two archived choices on validation rows, holding the fit fixed."""
    import numpy as np
    from src.differential import as_table
    from src.selection import objective
    from tools.graph_report import graph, EQ

    name = "audit_free_duffing_04"
    eq = EQ["free_duffing"]

    def table(values):
        return as_table(values, eq.inputs)

    path = ROOT / "data/more_graphs"
    with np.load(path / "observations.npz") as first, np.load(
        path / "alternative.npz"
    ) as second:
        data = dict(
            outputs=(eq.output,),
            splits={
                key: table(first[name + "_" + key]) for key in ("train", "validation")
            },
        )
        a = table(first[name + "_do_validation"])
        b = table(second[name + "_validation"])
    scores = {}
    for plan, experiments in [("none", ()), ("A", (a,)), ("B", (b,)), ("full", (a, b))]:
        scores[plan] = [
            objective(graph(EQ[key]), data, experiments=experiments)["J"]
            for key in ("spring", "free_duffing")
        ]
    choices = pd.read_csv(OUT / "intervention_choices.csv")
    subset = choices[(choices.seed == 41) & (choices.case == name)].set_index("plan")
    for plan, (linear, cubic) in scores.items():
        row = subset.loc[plan]
        if (cubic < linear) != row.exact or row["rank"] != (1 if cubic < linear else 4):
            raise ValueError("Selected Duffing example changed")
    return (
        pd.DataFrame.from_dict(scores, orient="index", columns=["linear", "cubic"]),
        subset,
    )
