"""Fit CNN graph forecasts on simulated differential equations and test physical tables."""

import argparse
import json
import time

import numpy as np
import torch

from src.controlled_experiment import encode_contexts
from src.data import ROOT, context, load_cases
from src.decoding import typed_candidates
from src.differential import EQUATIONS, collection, save_collection
from src.graph import NODE_START, OPS, SOURCES, WEIGHT_START
from src.models import GraphPredictor, loss, targets
from src.numerics import errors, fit, predict, report
from src.selection import removal_audit, select


EXTERNAL = {
    "t01_ns2d_spectral": "navier",
    "t05_spring_measurement": "spring",
    "t08_single_wave": "wave",
    "t09_pendulum_measurement": "pendulum",
}


def signature(graph):
    return graph.signature_edges()


def proposals(model, case):
    logits = [head[0] for head in encode_contexts(model, [case])]
    return logits, typed_candidates(logits, case)


def trace(case, graph, logits):
    """Report actual CNN head outputs for a selected predicted wave node."""
    index = min(1, len(graph.nodes) - 1)
    operation, first, second = graph.nodes[index]
    names = list(SOURCES) + [
        f"n{i + 1}" for i in range(logits[1].shape[-1] - NODE_START)
    ]
    names[WEIGHT_START : WEIGHT_START + len(case["parameter_names"])] = case[
        "parameter_names"
    ]
    decisions = (OPS.index(operation), first, second)
    heads = []
    for label, matrix, labels, chosen in zip(
        ("Операция", "Аргумент 1", "Аргумент 2"),
        logits[:3],
        (OPS, names, names),
        decisions,
    ):
        if chosen < 0:
            continue
        p = matrix[index].softmax(-1)
        heads.append(
            dict(label=label, value=labels[chosen], probability=float(p[chosen]))
        )
    return dict(node=index + 1, heads=heads)


def evaluate(model, cases):
    model.eval()
    rows = []
    for case in cases:
        logits, graphs = proposals(model, case)
        chosen = select(graphs, case)
        graph = chosen[0] if chosen else graphs[0]
        row = report(graph, case)
        row.update(
            name=case["name"],
            family=case["family"],
            selection=chosen[1] if chosen else None,
            probability_exact=signature(graphs[0]) == signature(case["reference"]),
            coverage=any(signature(g) == signature(case["reference"]) for g in graphs),
        )
        if row["valid"]:
            w, _, ids = fit(graph, *case["splits"]["train"])
            xi, yi = case["interventions"]["test"]
            try:
                error = errors(yi, predict(graph, xi, w))
                # The ordinary test response gives a common scale when an intervention zeros the response.
                energy = max(float(np.mean(case["splits"]["test"][1] ** 2)), 1e-12)
                row["intervention_test"] = dict(
                    mse=error["mse"], scaled_l2=float(np.sqrt(error["mse"] / energy))
                )
            except ValueError as exc:
                row["intervention_failure"] = str(exc)
            if row["exact_graph"]:
                expected = np.asarray(case["true_coefficients"])[list(ids)]
                row["coefficient_error"] = float(
                    np.linalg.norm(w - expected) / np.linalg.norm(expected)
                )
            if chosen:
                row["removal"] = removal_audit(graph, case)
        if row["exact_graph"] and row["valid"] and case["family"] == "wave":
            row["decoder_trace"] = trace(case, graph, logits)
        rows.append(row)
    return rows


def external_evaluation(model):
    """Score four original tables without training on them or injecting missing measurements."""
    rows = []
    for case in load_cases():
        if case["name"] not in EXTERNAL:
            continue
        _, candidates = proposals(model, case)
        best = None
        xt, yt = case["splits"]["train"]
        xv, yv = case["splits"]["validation"]
        norm = max(float(np.mean(yt**2)), 1e-12)
        for graph in candidates:
            try:
                weights, _, _ = fit(graph, xt, yt)
                mse = errors(yv, predict(graph, xv, weights))["mse"]
            except (ValueError, np.linalg.LinAlgError):
                continue
            score = mse / norm + 0.002 * graph.matrix(case["outputs"])[0].sum()
            if best is None or score < best[0]:
                best = score, graph
        row = report(best[1] if best else candidates[0], case)
        row.update(
            name=case["name"], family=EXTERNAL[case["name"]], title=case["title"]
        )
        rows.append(row)
    return rows


def run(updates, seeds):
    torch.set_num_threads(2)
    groups = collection()
    save_collection(groups)
    print("Generated", {p: len(cases) for p, cases in groups.items()}, flush=True)
    by_family = [
        [c for c in groups["train"] if c["family"] == eq.name] for eq in EQUATIONS
    ]
    validation = groups["validation"]
    validation_targets = targets(validation, "cpu")
    path = ROOT / "outputs/differential"
    path.mkdir(exist_ok=True)
    result = dict(
        updates=updates,
        seeds=seeds,
        counts={p: len(g) for p, g in groups.items()},
        runs=[],
    )
    for seed in seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = GraphPredictor()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
        best, best_loss = None, float("inf")
        history, start = [], time.monotonic()
        for update in range(1, updates + 1):
            batch = [
                cases[i]
                for cases in by_family
                for i in rng.choice(len(cases), 2, replace=False)
            ]
            table = torch.from_numpy(
                np.stack([context(case, rng, rows=48) for case in batch])
            )
            model.train()
            objective = loss(model(table), targets(batch, "cpu"))
            optimizer.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if update == 1 or update % 25 == 0:
                model.eval()
                with torch.no_grad():
                    val = float(
                        loss(encode_contexts(model, validation), validation_targets)
                    )
                history.append(
                    dict(epoch=update, train=float(objective.detach()), validation=val)
                )
                if val < best_loss:
                    best_loss = val
                    best = {
                        key: value.detach().clone()
                        for key, value in model.state_dict().items()
                    }
            if update % 250 == 0:
                print(seed, update, history[-1], flush=True)
        model.load_state_dict(best)
        model.eval()
        torch.save(best, path / f"cnn_{seed}.pt")
        with torch.no_grad():
            audit = evaluate(model, groups["audit"])
            external = external_evaluation(model)
        result["runs"].append(
            dict(
                seed=seed,
                history=history,
                audit=audit,
                external=external,
                seconds=time.monotonic() - start,
            )
        )
        (path / "results.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        )
        print(
            seed,
            "exact",
            sum(c["exact_graph"] for c in audit),
            "/",
            len(audit),
            "valid",
            sum(c["valid"] for c in audit),
            "external",
            [(c["family"], c.get("test", {}).get("relative_l2")) for c in external],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 23, 41])
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    run(args.updates, args.seeds)
