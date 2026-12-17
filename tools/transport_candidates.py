"""Reproduce the transport example for slide 5 from the frozen CNN."""

import csv
import json

import torch

from src.criterion_study import model_for
from src.differential import load_collection
from src.differential_experiment import proposals
from src.graph_experiment import digest, weights
from src.more_graphs import OUT
from src.numerics import fit
from src.research_methods import available, choose, score_candidates
from src.selection import objective


@torch.no_grad()
def export():
    seed = 41
    name = "audit_transport_00"
    data = available(next(c for c in load_collection()["audit"] if c["name"] == name))
    _, graphs = proposals(model_for(seed), data)
    valid = score_candidates(graphs, data)
    selected = choose(valid)["111"]
    record = json.loads((OUT / f"predictions_wide24_{seed}.json").read_text())
    row = next(c for c in record["records"] if c["case"] == name)
    if (
        digest(weights("wide24", seed)) != record["weight_hash"]
        or len(graphs) != row["candidates"]
        or len(graphs) - len(valid) != row["rejected"]
        or graphs.index(selected) + 1 != row["selected_rank"]
        or list(map(list, selected.nodes)) != row["results"]["111"]["nodes"]
        or list(selected.roots) != row["results"]["111"]["roots"]
    ):
        raise ValueError("Candidate list differs from the archived run")
    rows = []
    for rank, g in enumerate(graphs, 1):
        entry = dict(
            rank=rank, formula=g.formulas(data["outputs"])[0], selected=g == selected
        )
        try:
            params, _, ids = fit(g, *data["splits"]["train"])
            entry.update({f"w{i}": value for i, value in zip(ids, params)})
            entry.update(
                objective(g, data),
                fitted=g.formulas(data["outputs"], dict(zip(ids, params)))[0],
            )
        except ValueError as exc:
            entry["reason"] = str(exc)
        rows.append(entry)
    with (OUT / "transport_candidates_41.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "rank",
                "formula",
                "fitted",
                "w0",
                "w1",
                "validation_nmse",
                "edges",
                "intervention_nmse",
                "J",
                "selected",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    export()
