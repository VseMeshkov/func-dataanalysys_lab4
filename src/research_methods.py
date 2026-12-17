"""Prediction methods and separate, post-selection graph diagnostics."""

from collections import Counter
from hashlib import sha256

import numpy as np

from src.expressions import reference_graph
from src.graph import INPUTS, NODE_START, SOURCES, WEIGHT_START
from src.numerics import errors, fit, predict
from src.selection import EDGE_WEIGHT, INTERVENTION_WEIGHT, objective

# Fixed before evaluation. Bit positions switch approximation, cost, response.
CRITERIA = {
    key: (int(key[0]), EDGE_WEIGHT * int(key[1]), INTERVENTION_WEIGHT * int(key[2]))
    for key in ("100", "010", "001", "110", "101", "011", "111")
}
LIBRARIES = {
    "ode": ("q", "q_t", "x", "sin(q)", "q*q*q"),
    "wave": ("wave_xx", "wave_yy", "wave_zz", "u"),
    "heat": ("u_x", "u_xx", "u_x*u_x"),
    "vorticity": ("omega_adv", "omega_lap", "curl_force", "omega_adv*omega_lap"),
    "field": ("u", "u_x", "u_xx", "v_x", "u*u_x"),
}


def available(case):
    """Explicit boundary between selection and evaluation."""
    return dict(
        inputs=case["inputs"],
        outputs=case["outputs"],
        group=case["group"],
        parameter_names=tuple(f"w{i}" for i in range(len(case["parameter_names"]))),
        splits={s: case["splits"][s] for s in ("train", "validation")},
        interventions={"validation": case["interventions"]["validation"]},
    )


def score_candidates(graphs, data, *, experiments=None):
    valid = []
    for graph in dict.fromkeys(graphs):
        try:
            info = objective(graph, data, experiments=experiments)
            scores = (info["validation_nmse"], info["edges"], info["intervention_nmse"])
            valid.append((graph, scores))
        except (ValueError, np.linalg.LinAlgError):
            continue
    return valid


def choose(valid):
    return {
        key: min(valid, key=lambda row: np.dot(row[1], weights))[0] if valid else None
        for key, weights in CRITERIA.items()
    }


def rank(graphs, data):
    return choose(score_candidates(graphs, data))


def catalogue(train):
    by_schema = {}
    for case in train:
        schema = (case["inputs"], case["outputs"])
        by_schema.setdefault(schema, {})[case["reference"]] = case["family"]
    return by_schema


def linear_graph(data, terms):
    names = tuple(f"w{i}" for i in range(len(terms)))
    formula = " + ".join(f"w{i}*({term})" for i, term in enumerate(terms)) or "0"
    return reference_graph(data["inputs"], names, (formula,))


def sparse(data, threshold=0.03):
    """Sequential thresholded least squares on normalized columns."""
    terms = list(LIBRARIES[data["group"]])
    x, y = data["splits"]["train"]
    while terms:
        graph = linear_graph(data, terms)
        (_, matrix, _), reason = graph.design_result(x)
        if reason:
            raise ValueError(reason)
        a = matrix[:, 0, :]
        scales = np.linalg.norm(a, axis=0)
        coeff = np.linalg.lstsq(a / np.maximum(scales, 1e-12), y.ravel(), rcond=1e-8)[0]
        keep = np.abs(coeff) > threshold * np.linalg.norm(y)
        if keep.all():
            return graph
        terms = [term for term, k in zip(terms, keep) if k]
    return linear_graph(data, [])


def notears(data):
    """Linear NOTEARS with known sink y. Use its parents for an OLS readout."""
    from scipy.linalg import expm
    from scipy.optimize import minimize

    x, y = data["splits"]["train"]
    z = np.column_stack((x[:, [INPUTS.index(c) for c in data["inputs"]]], y))
    z = (z - z.mean(0)) / np.maximum(z.std(0), 1e-12)
    d = z.shape[1]
    gram = z.T @ z / len(z)
    # Split each signed weight into nonnegative parts for the L1 penalty.
    bounds = [
        (0.0, 0.0) if i == j or i == d - 1 else (0.0, None)
        for i in range(d)
        for j in range(d)
    ] * 2

    def unpack(v):
        a, b = v.reshape(2, d, d)
        return a - b

    def value(v):
        w = unpack(v)
        residual = w - np.eye(d)
        grad = gram @ residual
        e = expm(w * w)
        h = np.trace(e) - d
        cost = (
            0.5 * np.sum(residual * grad)
            + alpha * h
            + 0.5 * rho * h * h
            + 0.02 * v.sum()
        )
        grad = grad + (alpha + rho * h) * 2 * w * e.T
        return cost, np.concatenate((grad.ravel(), -grad.ravel())) + 0.02

    alpha, rho, previous = 0.0, 1.0, np.inf
    v = np.zeros(2 * d * d)
    for _ in range(30):
        result = minimize(value, v, jac=True, method="L-BFGS-B", bounds=bounds)
        if not result.success:
            raise ValueError("NOTEARS: " + result.message)
        w = unpack(result.x)
        h = float(np.trace(expm(w * w)) - d)
        if h < 1e-8:
            break
        if h > 0.25 * previous:
            rho *= 10
        else:
            v = result.x
            alpha += rho * h
            previous = h
    else:
        raise ValueError("NOTEARS: ограничение ацикличности не достигнуто")
    parents = [
        col for col, weight in zip(data["inputs"], w[:-1, -1]) if abs(weight) > 0.05
    ]
    return linear_graph(data, parents), w.tolist(), h


def terms(graph):
    """Formal additive support. Ignore scalar multipliers, distribute products."""
    one = {()}
    values = {i: {(name,)} for i, name in enumerate(INPUTS)}
    values.update({len(INPUTS): set(), len(INPUTS) + 1: one})
    values.update({i: one for i in range(WEIGHT_START, NODE_START)})
    for i, (op, a, b) in enumerate(graph.nodes, NODE_START):
        if i not in graph.live():
            continue
        x, y = values[a], values.get(b, one)
        if op in ("ADD", "SUB"):
            value = x | y
        elif op in ("ID", "NEG", "SCALE"):
            value = x
        elif op in ("MUL", "SQUARE"):
            value = {
                tuple(sorted(u + v)) for u in x for v in (x if op == "SQUARE" else y)
            }
        elif op == "DIV" and y == one:
            value = x
        else:
            symbol = "+".join("*".join(t) for t in sorted(x))
            if op == "DIV":
                symbol += "/" + repr(sorted(y))
            value = {(op.lower() + "(" + symbol + ")",)}
        values[i] = value
    return {"*".join(t) or "1" for t in values[graph.roots[0]]}


def inventory(graph):
    """Multisets of labelled vertices and port edges under a fixed alignment."""
    live = graph.live()
    keys = {i: name for i, name in enumerate(SOURCES) if i in live}
    vertices = Counter(keys.values())
    edges = Counter()
    for i, (op, a, b) in enumerate(graph.nodes, NODE_START):
        if i not in live:
            continue
        args = [keys[a]] + ([keys[b]] if b >= 0 else [])
        if op == "ID":
            keys[i] = keys[a]
            continue
        if op in ("ADD", "MUL"):
            args.sort()
        key = sha256(repr((op, args)).encode()).hexdigest()
        keys[i] = key
        vertices[key] += 1
        edges.update((arg, key, port) for port, arg in enumerate(args))
    for j, root in enumerate(graph.roots):
        vertices[("out", j)] += 1
        edges[(keys[root], "out", j)] += 1
    return vertices, edges


def dice_counts(left, right):
    """Common and total labelled elements, preserving multiplicity and edge ports."""
    common = sum(sum((a & b).values()) for a, b in zip(left, right, strict=True))
    total = sum(sum(group.values()) for group in (*left, *right))
    return common, total


def graph_similarity(graph, reference):
    """Sørensen–Dice similarity on the same inventory as exact reconstruction."""
    if graph is None:
        return 0.0
    common, total = dice_counts(inventory(graph), inventory(reference))
    return 2 * common / total


def recorded_similarity(result, reference):
    """Recompute from an archived prediction without changing the signed data."""
    from src.graph import Graph

    if not result["valid"]:
        return 0.0
    g = Graph(tuple(map(tuple, result["nodes"])), tuple(result["roots"]))
    score = graph_similarity(g, reference)
    if (score == 1) != result["exact"]:
        raise ValueError("Inconsistent exact graph score")
    return score


def compare(graph, reference):
    actual, target = terms(graph), terms(reference)
    nv, ne = inventory(graph)
    tv, te = inventory(reference)
    common, total = dice_counts((nv, ne), (tv, te))
    edits = [sum(diff.values()) for diff in (tv - nv, nv - tv, te - ne, ne - te)]
    overlap = len(actual & target)
    level = (
        "DAG"
        if not any(edits)
        else (
            "Все члены"
            if actual == target
            else "Часть членов" if overlap else "Нет совпадения"
        )
    )
    return dict(
        level=level,
        exact=not any(edits),
        similarity=2 * common / total,
        terms=sorted(actual),
        target=sorted(target),
        f1=2 * overlap / max(1, len(actual) + len(target)),
        recall=overlap / max(1, len(target)),
        add_vertices=edits[0],
        remove_vertices=edits[1],
        add_edges=edits[2],
        remove_edges=edits[3],
    )


def evaluate(graph, case):
    if graph is None:
        return dict(
            valid=False,
            reason="Нет допустимого кандидата",
            exact=False,
            similarity=0.0,
            level="Отказ",
            f1=0.0,
            recall=0.0,
        )
    try:
        w, _, ids = fit(graph, *case["splits"]["train"])
        x, y = case["splits"]["test"]
        xi, yi = case["interventions"]["test"]
        ordinary = errors(y, predict(graph, x, w))["relative_l2"]
        changed = errors(yi, predict(graph, xi, w))["mse"]
        info = compare(graph, case["reference"])
        return dict(
            valid=True,
            **info,
            l2=ordinary,
            do_l2=float(np.sqrt(changed / max(np.mean(y * y), 1e-12))),
            formula=graph.formulas(case["outputs"], dict(zip(ids, w)))[0],
            nodes=graph.nodes,
            roots=graph.roots,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(
            valid=False,
            reason=str(exc),
            exact=False,
            similarity=0.0,
            level="Отказ",
            f1=0.0,
            recall=0.0,
        )
