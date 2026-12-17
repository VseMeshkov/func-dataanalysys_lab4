"""Compare physical interventions at equal validation cost on frozen 40-equation beams."""

import json
import numpy as np
import torch

from src import differential as base, research_data as extra, more_graphs as more
from src.criterion_study import BASE, best, model_for, write_csv
from src.data import ROOT
from src.differential_experiment import proposals
from src.graph_experiment import digest, weights
from src.more_graphs import OUT
from src.numerics import fit, predict, errors
from src.research_methods import available, evaluate, score_candidates
from src.research_train import SEEDS

SPLIT_SEED = 56106
DATA = ROOT / "data/more_graphs/alternative.npz"


def simulate_b(part, cases):
    """Replay the original random draws, verifying A before changing conditions."""
    sources = [
        (extra, extra.EXTRA if part == "audit" else extra.HELD_OUT),
        (more, more.ADDED if part == "audit" else more.TRANSFER),
    ]
    if part == "audit":
        sources.insert(0, (base, base.EQUATIONS))
    result = {}
    for source, equations in sources:
        rng = np.random.default_rng(source.SEEDS[part])
        for eq in equations:
            simulate = (
                base.GENERATORS[eq.group]
                if source is base
                else extra.generate if source is extra else more.simulate
            )
            for i in range(8):
                name = f"{part}_{eq.name}_{i:02}"
                params = tuple(rng.uniform(*bound) for bound in eq.bounds)
                for split, count in base.ROWS.items():
                    key = rng.integers(2**32)
                    rng.standard_normal(count)  # noise stream of the ordinary response
                    if split == "train":
                        continue
                    first = simulate(
                        eq, params, np.random.default_rng(key), count, True
                    )
                    expected = cases[name]["interventions"][split]
                    for observed, archived in zip(
                        base.as_table(first, eq.inputs), expected, strict=True
                    ):
                        np.testing.assert_allclose(
                            observed, archived, rtol=1e-10, atol=1e-11
                        )
                    second = simulate(
                        eq,
                        params,
                        np.random.default_rng(key),
                        count,
                        False,
                        alternative=True,
                    )
                    if not np.isfinite(second).all() or np.allclose(
                        first[:, -1], second[:, -1]
                    ):
                        raise ValueError(f"Invalid alternative {name} {split}")
                    result[f"{name}_{split}"] = second
    if len(result) != 2 * len(cases):
        raise ValueError("Incomplete paired simulation")
    return result


def designs(first, second, permutation):
    """Allocate 128 changed observations across conditions, plus a full-budget control."""
    left, right = np.split(permutation, 2)
    return {
        "none": (),
        "A": (first,),
        "B": (second,),
        "mixed": (tuple(x[left] for x in first), tuple(x[right] for x in second)),
        "full": (first, second),
    }


def decide(graphs, data, second, permutation):
    plans = designs(data["interventions"]["validation"], second, permutation)
    choices = {}
    for key, experiments in plans.items():
        scores = score_candidates(graphs, data, experiments=experiments)
        choices[key] = best(scores, BASE)
    return choices


def measure(graph, case, second):
    info = evaluate(graph, case)
    if info["valid"]:
        w, _, _ = fit(graph, *case["splits"]["train"])
        x, y = second
        try:
            mse = errors(y, predict(graph, x, w))["mse"]
            info["b_l2"] = float(
                np.sqrt(mse / max(np.mean(case["splits"]["test"][1] ** 2), 1e-12))
            )
        except (ValueError, np.linalg.LinAlgError):
            info["b_l2"] = None
    return info


@torch.no_grad()
def run():
    groups = more.expanded()
    cases = {part: {c["name"]: c for c in groups[part]} for part in ("audit", "unseen")}
    arrays = {}
    for part, subset in cases.items():
        arrays.update(simulate_b(part, subset))
        print("Simulated", part, len(subset), flush=True)
    np.savez_compressed(DATA, **arrays)
    rng = np.random.default_rng(SPLIT_SEED)
    order = {
        name: rng.permutation(128)
        for name in sorted(c for sub in cases.values() for c in sub)
    }
    rows = []
    for seed in SEEDS:
        model = model_for(seed)
        original = json.loads((OUT / f"predictions_wide24_{seed}.json").read_text())
        archived = {row["case"]: row["results"] for row in original["records"]}
        if original["weight_hash"] != digest(weights("wide24", seed)):
            raise ValueError("Checkpoint mismatch")
        for part, subset in cases.items():
            for name, case in subset.items():
                data = available(case)
                _, graphs = proposals(model, data)
                second = base.as_table(arrays[name + "_validation"], data["inputs"])
                choices = decide(graphs, data, second, order[name])
                test = base.as_table(arrays[name + "_test"], data["inputs"])
                results = {g: measure(g, case, test) for g in set(choices.values())}
                for key, g in choices.items():
                    info = results[g]
                    if key in ("none", "A"):
                        old = archived[name]["111" if key == "A" else "110"]
                        for attr in ("nodes", "roots", "valid", "exact"):
                            if json.loads(json.dumps(info.get(attr))) != old.get(attr):
                                raise ValueError(f"Mismatch {name} {seed} {key}")
                    rows.append(
                        dict(
                            seed=seed,
                            part=part,
                            case=name,
                            family=case["family"],
                            plan=key,
                            rank=graphs.index(g) + 1 if g is not None else None,
                            changed=g != choices["A"],
                            gain=int(info["exact"])
                            - int(results[choices["A"]]["exact"]),
                            **{
                                k: info.get(k)
                                for k in (
                                    "valid",
                                    "exact",
                                    "similarity",
                                    "f1",
                                    "l2",
                                    "do_l2",
                                    "b_l2",
                                    "formula",
                                )
                            },
                        )
                    )
            print("Evaluated", seed, part, flush=True)
    write_csv("intervention_choices.csv", rows)
    files = [DATA, OUT / "intervention_choices.csv", OUT / "manifest.json"]
    files.extend(
        ROOT / "data" / folder / file
        for folder in ("differential", "research", "more_graphs")
        for file in ("observations.npz", "cases.json")
    )
    for seed in SEEDS:
        files.extend([weights("wide24", seed), OUT / f"predictions_wide24_{seed}.json"])
    info = dict(
        seeds=SEEDS,
        split_seed=SPLIT_SEED,
        weights=BASE,
        generation={
            k: m.SEEDS for k, m in [("base", base), ("research", extra), ("more", more)]
        },
        sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    (OUT / "intervention_manifest.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
