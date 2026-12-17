"""Paired assessment of graph predictors at two training budgets, with a beam audit."""

import argparse
import json
from hashlib import sha256

import numpy as np
import torch

from src.data import ROOT
from src.differential_experiment import proposals
from src.models import GraphPredictor
from src.research_data import study_data
from src.research_methods import (
    available,
    choose,
    evaluate,
    inventory,
    score_candidates,
)
from src.research_train import (
    CONFIGS,
    OUT,
    SEEDS,
    SIZES,
    VARIANTS,
    model_path,
    training_subset,
)

BUDGETS = (24, 6)
DIRECTORY = OUT / "sizes"


def assess_candidates(graphs, case):
    """Only use held-back values and labels once all choices are fixed."""
    scores = score_candidates(graphs, available(case))
    choices = choose(scores)
    decisions = {"top": graphs[0], "110": choices["110"], "111": choices["111"]}
    cache = {graph: evaluate(graph, case) for graph in set(decisions.values())}
    reference = inventory(case["reference"])
    in_beam = [i for i, g in enumerate(graphs) if inventory(g) == reference]
    return dict(
        candidates=len(graphs),
        rejected=len(graphs) - len(scores),
        exact_in_beam=bool(in_beam),
        exact_among_valid=any(inventory(g) == reference for g, _ in scores),
        selected_rank=(
            graphs.index(decisions["111"]) + 1 if decisions["111"] is not None else None
        ),
        results={key: cache[g] for key, g in decisions.items()},
    )


@torch.no_grad()
def assess_run(groups, size, per_family, seed):
    path = model_path(size, seed, per_family=per_family)
    info = json.loads(path.with_suffix(".json").read_text())
    model = GraphPredictor(**CONFIGS[size])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    train = training_subset(groups["train"], per_family)
    if (
        info["seed"] != seed
        or info["steps"] != 1000
        or info["lambda4"] != 0
        or info.get("per_family", 24) != per_family
        or info.get("size", "base") != size
        or info["families"] != sorted({c["family"] for c in train})
    ):
        raise ValueError(f"Unexpected training protocol in {path}")
    rows = []
    for part in ("audit", "unseen"):
        for case in groups[part]:
            _, graphs = proposals(model, available(case))
            audit = assess_candidates(graphs, case)
            rows.append(
                dict(case=case["name"], part=part, family=case["family"], **audit)
            )
    if size == "base" and per_family == 24:
        previous = json.loads((OUT / f"predictions_{seed}_0.json").read_text())
        for old, new in zip(previous, rows, strict=True):
            for key, actual in new["results"].items():
                expected = old["results"][key]
                if (
                    old["case"] != new["case"]
                    or expected["valid"] != actual["valid"]
                    or (
                        actual["valid"]
                        and (
                            expected["nodes"] != [list(n) for n in actual["nodes"]]
                            or expected["roots"] != list(actual["roots"])
                            or not np.isclose(expected["l2"], actual["l2"])
                        )
                    )
                ):
                    raise ValueError(f"Baseline mismatch: {new['case']}, seed {seed}")
    result = dict(
        size=size,
        per_family=per_family,
        seed=seed,
        architecture=CONFIGS[size],
        train_cases=[c["name"] for c in train],
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        best_step=info["best_step"],
        best_validation=min(p["validation"] for p in info["history"]),
        weights_sha256=sha256(path.read_bytes()).hexdigest(),
        rows=rows,
    )
    DIRECTORY.mkdir(exist_ok=True)
    (DIRECTORY / f"{size}_{per_family}_{seed}.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    )
    print(
        size,
        per_family,
        seed,
        result["parameters"],
        [
            sum(r["results"]["111"]["exact"] for r in rows if r["part"] == part)
            for part in ("audit", "unseen")
        ],
        flush=True,
    )


def manifest(architectures=False):
    configs = CONFIGS if architectures else SIZES
    files = [OUT / "manifest.json"]
    for per_family in BUDGETS:
        for size in configs:
            for seed in SEEDS:
                path = model_path(size, seed, per_family=per_family)
                result = DIRECTORY / f"{size}_{per_family}_{seed}.json"
                if (
                    json.loads(result.read_text())["weights_sha256"]
                    != sha256(path.read_bytes()).hexdigest()
                ):
                    raise ValueError(f"Predictions are stale for {path}")
                files.extend([path, path.with_suffix(".json"), result])
    hashes = {
        str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    info = dict(
        seeds=SEEDS,
        budgets=BUDGETS,
        sizes=configs,
        torch=str(torch.__version__),
        numpy=np.__version__,
        sha256=hashes,
    )
    name = "architectures.json" if architectures else "manifest.json"
    (DIRECTORY / name).write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", choices=CONFIGS)
    parser.add_argument(
        "--architectures",
        action="store_true",
        help="Evaluate the three additional encoders and index all six configurations",
    )
    parser.add_argument(
        "--budgets", nargs="+", choices=BUDGETS, type=int, default=BUDGETS
    )
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    defaults = list(VARIANTS if args.architectures else SIZES)
    args.sizes = args.sizes or defaults
    if not args.manifest_only:
        torch.set_num_threads(1)
        data = study_data()
        for budget in args.budgets:
            for size in args.sizes:
                for seed in args.seeds:
                    assess_run(data, size, budget, seed)
    if args.manifest_only or (
        args.sizes == defaults
        and tuple(args.budgets) == BUDGETS
        and tuple(args.seeds) == SEEDS
    ):
        manifest(args.architectures)
