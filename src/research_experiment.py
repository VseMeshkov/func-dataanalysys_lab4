"""Evaluate paired forecasts, validation criteria and independent baselines."""

import json
from hashlib import sha256
import numpy as np
import torch

from src.data import ROOT
from src.differential_experiment import proposals
from src.models import GraphPredictor
from src.research_data import study_data, SEEDS as DATA_SEEDS
from src.research_methods import available, catalogue, evaluate, notears, rank, sparse
from src.research_train import OUT, SEEDS, LAMBDAS


def load_model(seed, lam):
    model = GraphPredictor()
    path = OUT / f"cnn_{seed}_{lam:g}.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def baselines(data, library):
    compatible = library[data["inputs"], data["outputs"]]
    closest = rank(compatible, data)["111"]
    yield "catalogue", closest, dict(nearest=compatible.get(closest))
    yield "STLSQ", sparse(data), {}
    try:
        graph, w, h = notears(data)
        yield "NOTEARS", graph, dict(weights=w, h=h)
    except (ValueError, np.linalg.LinAlgError) as exc:
        yield "NOTEARS", None, dict(reason=str(exc))


def save(name, records):
    (OUT / name).write_text(json.dumps(records, allow_nan=False, ensure_ascii=False))


def evaluate_models(groups):
    library = catalogue(groups["train"])
    cases = [(part, c) for part in ("audit", "unseen") for c in groups[part]]
    baseline = []
    for part, case in cases:
        data = available(case)
        for method, graph, extra in baselines(data, library):
            baseline.append(
                dict(
                    part=part,
                    case=case["name"],
                    family=case["family"],
                    method=method,
                    **{**evaluate(graph, case), **extra},
                )
            )
    save("baselines.json", baseline)
    print("Baselines", len(baseline), flush=True)
    for seed in SEEDS:
        for lam in LAMBDAS:
            model = load_model(seed, lam)
            rows = []
            for part, case in cases:
                data = available(case)
                _, graphs = proposals(model, data)
                decisions = {"top": graphs[0], **rank(graphs, data)}
                cache = {g: evaluate(g, case) for g in set(decisions.values())}
                rows.append(
                    dict(
                        part=part,
                        case=case["name"],
                        family=case["family"],
                        seed=seed,
                        lambda4=lam,
                        candidates=len(graphs),
                        results={name: cache[g] for name, g in decisions.items()},
                    )
                )
            save(f"predictions_{seed}_{lam:g}.json", rows)
            print(
                seed, lam, sum(r["results"]["111"]["exact"] for r in rows), flush=True
            )


def manifest(groups):
    files = [
        OUT / "external.json",
        *(ROOT / "data/prepared").glob("*"),
        *(ROOT / "data/research").glob("*"),
        *(ROOT / "data/differential").glob("*"),
        *OUT.glob("cnn_*"),
        *OUT.glob("predictions_*"),
        OUT / "baselines.json",
        OUT / "design.json",
        OUT / "ablations.json",
        OUT / "noise.json",
    ]
    hashes = {
        str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in files
    }
    save(
        "manifest.json",
        dict(
            extra_seeds=DATA_SEEDS,
            model_seeds=SEEDS,
            counts={p: len(g) for p, g in groups.items()},
            sha256=hashes,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    groups = study_data()
    with torch.no_grad():
        evaluate_models(groups)
