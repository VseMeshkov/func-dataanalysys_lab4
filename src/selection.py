"""Validation-only graph selection using accuracy, complexity and intervention fit."""

import numpy as np
from src.numerics import fit, predict, errors

EDGE_WEIGHT = 0.002
INTERVENTION_WEIGHT = 0.2


def objective(graph, case, *, experiments=None):
    """Average validation MSEs across interventions, with one common parameter fit.

    The default uses the original single experiment. Pass an empty sequence
    to omit interventions entirely. Each experiment contributes equally.
    """
    x, y = case["splits"]["train"]
    weights, _, _ = fit(graph, x, y)
    xv, yv = case["splits"]["validation"]
    if experiments is None:
        experiments = (case["interventions"]["validation"],)
    energy = max(float(np.mean(y * y)), 1e-12)
    mse = errors(yv, predict(graph, xv, weights))["mse"]
    per_experiment = [
        errors(yi, predict(graph, xi, weights))["mse"] for xi, yi in experiments
    ]
    intervention = float(np.mean(per_experiment)) if per_experiment else 0.0
    edges = int(graph.matrix(case["outputs"])[0].sum())
    return dict(
        J=mse / energy
        + EDGE_WEIGHT * edges
        + INTERVENTION_WEIGHT * intervention / energy,
        validation_nmse=mse / energy,
        edges=edges,
        intervention_nmse=intervention / energy,
    )


def select(graphs, case, *, experiments=None):
    best = None
    for graph in dict.fromkeys(graphs):
        try:
            score = objective(graph, case, experiments=experiments)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or score["J"] < best[1]["J"]:
            best = graph, score
    return best


def removal_audit(graph, case):
    """Remove a branch only when the same three-term criterion improves."""
    from src.graph import NODE_START

    baseline = objective(graph, case)
    rows = []
    for node, (operation, _, _) in enumerate(graph.nodes, NODE_START):
        if node not in graph.live() or operation not in {"ADD", "SUB"}:
            continue
        for port in (0, 1):
            candidate = graph.bypass_additive_branch(node, port)
            try:
                score = objective(candidate, case)
                keep = score["edges"] >= baseline["edges"] or score["J"] > baseline["J"]
                rows.append(
                    dict(
                        node=node,
                        retained_port=port,
                        **score,
                        decision="сохранить" if keep else "можно удалить"
                    )
                )
            except ValueError as error:
                rows.append(dict(node=node, reason=str(error), decision="сохранить"))
    return rows
