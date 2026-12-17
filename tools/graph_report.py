"""Load and validate the 40-equation experiment without importing PyTorch."""

import json
import numpy as np
import pandas as pd
from src.data import ROOT
from tools.report_inputs import verify_inputs
from src.expressions import reference_graph
from src.more_graphs import OUT, ARCHIVE, COLLECTION, ADDED, TRANSFER
from src.research_data import HELD_OUT
from src.research_methods import inventory, recorded_similarity

MODES = {"base": "15 × 24", "wide12": "30 × 12", "wide24": "30 × 24"}
BLOCKS = {
    "original": "Исходные 15",
    "added": "Добавленные 15",
    "transfer": "Отложенные 10",
}
EQ = {e.name: e for e in COLLECTION}
GROUP = {
    e.name: (
        "transfer"
        if e in TRANSFER + HELD_OUT
        else "added" if e in ADDED else "original"
    )
    for e in COLLECTION
}


def graph(eq):
    return reference_graph(eq.inputs, eq.parameters, (eq.formula,))


def catalogue():
    result = []
    signatures = []
    for e in COLLECTION:
        g = graph(e)
        signature = inventory(g)
        if signature in signatures:
            raise ValueError(f"Duplicate graph for {e.name}")
        signatures.append(signature)
        matrix, labels = g.matrix((e.output,), parameter_names=e.parameters)
        result.append(
            dict(
                family=e.name,
                title=e.title,
                block=GROUP[e.name],
                formula=f"{e.output} = {e.formula}",
                vertices=len(labels),
                edges=int(matrix.sum()),
                operations=len(g.nodes),
                coefficients=len(g.coefficient_ids()),
            )
        )
    return pd.DataFrame(result).set_index("family")


def verify_data():
    counts = {}
    registered = set()
    for path in [ROOT / "data/differential", ROOT / "data/research", ARCHIVE]:
        with np.load(path / "observations.npz") as arrays:
            for record in json.loads((path / "cases.json").read_text()):
                name, part = record["name"], record["partition"]
                if name in registered:
                    raise ValueError("Repeated realization")
                registered.add(name)
                g = graph(EQ[record["family"]])
                if (
                    tuple(map(tuple, record["graph"]["nodes"])) != g.nodes
                    or tuple(record["graph"]["roots"]) != g.roots
                ):
                    raise ValueError("Graph differs from archived label")
                n = sum(
                    len(arrays[f"{name}_{split}"])
                    for split in (
                        "train",
                        "validation",
                        "do_validation",
                        "test",
                        "do_test",
                    )
                )
                if n != 704:
                    raise ValueError("Incomplete observation set")
                counts[part] = counts.get(part, 0) + 1
    if counts != dict(train=720, validation=120, audit=240, unseen=80):
        raise ValueError(counts)
    return counts


def similarity(result, family):
    return recorded_similarity(result, graph(EQ[family]))


def records():
    meta = json.loads((OUT / "manifest.json").read_text())
    verify_inputs(meta["sha256"])
    rows = []
    for model in meta["models"]:
        families = COLLECTION if model in MODES else ADDED + TRANSFER
        expected = {
            f"{'unseen' if GROUP[e.name]=='transfer' else 'audit'}_{e.name}_{i:02}"
            for e in families
            for i in range(8)
        }
        for seed in meta["seeds"]:
            result = json.loads((OUT / f"predictions_{model}_{seed}.json").read_text())
            if (
                result["seed"] != seed
                or result["model"] != model
                or len(result["records"]) != len(expected)
                or {r["case"] for r in result["records"]} != expected
            ):
                raise ValueError("Incomplete or mismatched evaluation")
            for r in result["records"]:
                score = r["results"]["111"]
                old = r["results"]["110"]
                rows.append(
                    dict(
                        model=model,
                        seed=seed,
                        family=r["family"],
                        block=GROUP[r["family"]],
                        added=r["added"],
                        case=r["case"],
                        similarity=similarity(score, r["family"]),
                        exact=score["exact"],
                        valid=score["valid"],
                        f1=score["f1"],
                        l2=score.get("l2"),
                        do_l2=score.get("do_l2"),
                        coverage=r["exact_in_beam"],
                        candidates=r["candidates"],
                        rejected=r["rejected"],
                        changed=(score.get("nodes"), score.get("roots"))
                        != (old.get("nodes"), old.get("roots")),
                        gain=int(score["exact"]) - int(old["exact"]),
                        formula=score.get("formula", "Отказ"),
                    )
                )
    return pd.DataFrame(rows)


def aggregate(df, cols):
    result = df.groupby(cols, sort=False).agg(
        n=("case", "size"),
        correct=("exact", "sum"),
        similarity=("similarity", "mean"),
        f1=("f1", "mean"),
        l2=("l2", "mean"),
        do_l2=("do_l2", "mean"),
        invalid=("valid", lambda x: (~x).sum()),
        coverage=("coverage", "sum"),
        rejected=("rejected", "sum"),
        candidates=("candidates", "sum"),
        changed=("changed", "sum"),
        gain=("gain", "sum"),
    )
    if "seed" not in cols:
        by_seed = df.groupby([*cols, "seed"]).similarity.mean()
        result["similarity_sd"] = by_seed.groupby(level=list(range(len(cols)))).std(
            ddof=0
        )
        rates = 100 * df.groupby([*cols, "seed"]).exact.mean()
        result["dag_percent"] = rates.groupby(level=list(range(len(cols)))).mean()
        result["std_percent"] = rates.groupby(level=list(range(len(cols)))).std(ddof=0)
    return result


def tables(df):
    primary = df[df.model.isin(MODES)]
    frozen = df[df.added & ~df.model.isin(["wide12", "wide24"])]
    return {
        "summary": aggregate(primary, ["model", "block"]),
        "by_seed": aggregate(primary, ["model", "block", "seed"]),
        "by_family": aggregate(df, ["model", "family"]),
        "frozen": aggregate(frozen, ["model"]),
        "transfer": aggregate(primary[primary.block == "transfer"], ["model", "added"]),
    }


def export():
    counts = verify_data()
    df = records()
    catalogue().to_csv(OUT / "graphs.csv")
    df.to_csv(OUT / "predictions.csv", index=False, float_format="%.8g")
    results = tables(df)
    for name, table in results.items():
        table.to_csv(OUT / f"{name}.csv", float_format="%.8g")
    print(counts)
    return df


if __name__ == "__main__":
    export()
