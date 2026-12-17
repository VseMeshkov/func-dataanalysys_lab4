"""Validation-only grid search followed by a paired audit of two fixed rules."""

import csv
import json
from itertools import product

import numpy as np
import torch

from src.data import ROOT
from src.differential import as_table
from src.differential_experiment import proposals
from src.graph_experiment import weights, digest
from src.models import GraphPredictor
from src.more_graphs import COLLECTION, expanded, OUT
from src.research_methods import available, evaluate, score_candidates
from src.research_train import SEEDS, CONFIGS
from src.selection import EDGE_WEIGHT, INTERVENTION_WEIGHT

BASE = EDGE_WEIGHT, INTERVENTION_WEIGHT
GRID = tuple(
    product(
        (0.0, 0.00002, 0.0002, EDGE_WEIGHT, 0.02),
        (0.0, 0.05, INTERVENTION_WEIGHT, 1.0, 5.0),
    )
)
FOLD_SEED = 56105


def validation_contexts():
    """Only read context and paired validation rows of validation realizations."""
    equations = {eq.name: eq for eq in COLLECTION}
    for folder in ("differential", "research", "more_graphs"):
        path = ROOT / "data" / folder
        with np.load(path / "observations.npz") as data:
            for row in json.loads((path / "cases.json").read_text()):
                if row["partition"] != "validation":
                    continue
                eq = equations[row["family"]]
                name = row["name"]
                yield name, available(
                    dict(
                        group=eq.group,
                        inputs=eq.inputs,
                        outputs=(eq.output,),
                        parameter_names=row["parameters"],
                        splits={
                            k: as_table(data[f"{name}_{k}"], eq.inputs)
                            for k in ("train", "validation")
                        },
                        interventions={
                            "validation": as_table(
                                data[f"{name}_do_validation"], eq.inputs
                            )
                        },
                    )
                )


def split_context(data, indices):
    def take(pair):
        return tuple(x[indices] for x in pair)

    return dict(
        data,
        splits=dict(
            train=data["splits"]["train"], validation=take(data["splits"]["validation"])
        ),
        interventions=dict(validation=take(data["interventions"]["validation"])),
    )


def best(scores, pair):
    if not scores:
        return None
    return min(scores, key=lambda item: np.dot(item[1], (1.0, *pair)))[0]


def cross_scores(graphs, data, folds):
    """Keep paired observations together and never filter using the scoring half."""
    parts = [score_candidates(graphs, split_context(data, idx)) for idx in folds]
    for train, check in (parts, parts[::-1]):
        held = dict(check)
        for pair in GRID:
            graph = best(train, pair)
            yield pair, held.get(graph)


def model_for(seed):
    model = GraphPredictor(**CONFIGS["base"])
    model.load_state_dict(
        torch.load(weights("wide24", seed), map_location="cpu", weights_only=True)
    )
    return model.eval()


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def tune():
    contexts = list(validation_contexts())
    assert len(set(k for k, _ in contexts)) == len(contexts) == 120
    rng = np.random.default_rng(FOLD_SEED)
    folds = [np.split(rng.permutation(128), 2) for _ in contexts]
    rows = []
    for seed in SEEDS:
        model = model_for(seed)
        values = {p: [] for p in GRID}
        for (_, data), idx in zip(contexts, folds, strict=True):
            _, graphs = proposals(model, data)
            for pair, score in cross_scores(graphs, data, idx):
                if score is not None:
                    values[pair].append(score)
        for (a, b), scores in values.items():
            ordinary, edges, intervention = np.mean(scores, axis=0)
            rows.append(
                dict(
                    seed=seed,
                    alpha=a,
                    beta=b,
                    invalid=2 * len(contexts) - len(scores),
                    ordinary=ordinary,
                    intervention=intervention,
                    edges=edges,
                    risk=(ordinary + intervention) / 2,
                )
            )
        print("Validation", seed, flush=True)
    write_csv("j_by_seed.csv", rows)
    grid = []
    for a, b in GRID:
        sub = [r for r in rows if (r["alpha"], r["beta"]) == (a, b)]
        grid.append(
            dict(
                alpha=a,
                beta=b,
                invalid=sum(r["invalid"] for r in sub),
                **{
                    key: np.mean([r[key] for r in sub])
                    for key in ("ordinary", "intervention", "edges", "risk")
                },
                seed_sd=np.std([r["risk"] for r in sub]),
            )
        )
    chosen = min(
        grid, key=lambda r: (r["invalid"], r["risk"], r["edges"], r["alpha"], r["beta"])
    )
    for row in grid:
        row["chosen"] = row is chosen
    write_csv("j_grid.csv", grid)
    print(chosen, flush=True)
    return chosen["alpha"], chosen["beta"]


@torch.no_grad()
def audit(pair):
    data = expanded()
    rows = []
    for seed in SEEDS:
        model = model_for(seed)
        old = json.loads((OUT / f"predictions_wide24_{seed}.json").read_text())
        archived = {r["case"]: r["results"]["111"] for r in old["records"]}
        if old["weight_hash"] != digest(weights("wide24", seed)):
            raise ValueError("Wrong checkpoint")
        for part in ("audit", "unseen"):
            for case in data[part]:
                context = available(case)
                _, graphs = proposals(model, context)
                scores = score_candidates(graphs, context)
                fixed = best(scores, BASE)
                tuned = best(scores, pair)
                for name, graph in [("fixed", fixed), ("tuned", tuned)]:
                    info = evaluate(graph, case)
                    if name == "fixed":
                        previous = archived[case["name"]]
                        for key in ("valid", "nodes", "roots", "exact"):
                            if json.loads(json.dumps(info.get(key))) != previous.get(
                                key
                            ):
                                raise ValueError("Baseline could not be reproduced")
                    rows.append(
                        dict(
                            seed=seed,
                            part=part,
                            case=case["name"],
                            rule=name,
                            changed=tuned != fixed,
                            **{
                                key: info.get(key)
                                for key in (
                                    "valid",
                                    "exact",
                                    "similarity",
                                    "f1",
                                    "l2",
                                    "do_l2",
                                    "formula",
                                )
                            },
                        )
                    )
        print("Audit", seed, flush=True)
    write_csv("j_audit.csv", rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    selected = tune()
    audit(selected)
    paths = (
        [weights("wide24", seed) for seed in SEEDS]
        + [
            ROOT / "data" / folder / file
            for folder in ("differential", "research", "more_graphs")
            for file in ("observations.npz", "cases.json")
        ]
        + [OUT / name for name in ("j_by_seed.csv", "j_grid.csv", "j_audit.csv")]
    )
    (OUT / "j_manifest.json").write_text(
        json.dumps(
            dict(
                seeds=SEEDS,
                fold_seed=FOLD_SEED,
                base=BASE,
                selected=selected,
                sha256={str(p.relative_to(ROOT)): digest(p) for p in paths},
            ),
            indent=2,
        )
    )
