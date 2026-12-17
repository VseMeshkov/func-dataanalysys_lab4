"""Typed beam search: build only acyclic graphs affine in the fitted parameters."""

import torch
from src.graph import INPUTS, NODE_START, WEIGHT_START, OPS, BINARY, Graph
from src.models import MAX_NODES


def _sources(case):
    ids = [INPUTS.index(name) for name in case["inputs"]]
    ids += list(range(len(INPUTS), WEIGHT_START + len(case["parameter_names"])))
    return {i: WEIGHT_START <= i < NODE_START for i in ids}


def _best(logits, ids, count):
    ids = list(ids)
    return sorted(ids, key=lambda i: (-logits[i], i))[:count]


def _arguments(operation, types):
    # Nonlinear operations must not contain fitted coefficients.
    if operation in {"SCALE", "LOG", "SIN", "SQUARE"}:
        return [i for i, affine in types.items() if not affine]
    return list(types)


def _second(operation, first, types):
    if operation == "SCALE":
        return [i for i in types if WEIGHT_START <= i < NODE_START]
    if operation == "DIV" or (operation == "MUL" and types[first]):
        return [i for i, affine in types.items() if not affine]
    return list(types)


def _expand(values, nodes, types, case, choices):
    ops, first, second, root_logits = values
    index = len(nodes)
    operations = [
        i
        for i, name in enumerate(OPS)
        if name != "STOP" or len(nodes) >= len(case["outputs"])
    ]
    for op_id in _best(ops[index], operations, choices):
        operation = OPS[op_id]
        op_score = float(ops[index, op_id])
        if operation == "STOP":
            roots = tuple(
                range(NODE_START + index - len(case["outputs"]), NODE_START + index)
            )
            root_score = sum(
                float(root_logits[j, root]) for j, root in enumerate(roots)
            )
            yield Graph(nodes, roots), None, op_score + root_score
            continue
        for a in _best(first[index], _arguments(operation, types), choices):
            bs = (
                _best(second[index], _second(operation, a, types), choices)
                if operation in BINARY
                else [-1]
            )
            for b in bs:
                new_types = dict(types)
                new_types[NODE_START + index] = types[a] or (
                    types[b] if b >= 0 else False
                )
                score = (
                    op_score
                    + float(first[index, a])
                    + (float(second[index, b]) if b >= 0 else 0.0)
                )
                yield nodes + ((operation, a, b),), new_types, score


def typed_candidates(logits, case, beam_width=12, choices=3):
    """No coefficients, reference graph, validation or test values enter this search.

    Canonical expression compilation always places output roots in the last K nodes.
    Beam scores are CNN log probabilities; the separate validation criterion selects G.
    """
    values = [torch.log_softmax(v, dim=-1).detach().cpu().numpy() for v in logits]
    beams = [(0.0, (), _sources(case))]
    completed = []
    for _ in range(MAX_NODES):
        expanded = []
        for score, nodes, types in beams:
            for candidate, new_types, increment in _expand(
                values, nodes, types, case, choices
            ):
                if new_types is None:
                    completed.append((score + increment, candidate))
                else:
                    expanded.append((score + increment, candidate, new_types))
        if not expanded:
            break
        beams = sorted(expanded, key=lambda row: -row[0])[:beam_width]
        finished = sorted(completed, key=lambda row: -row[0])
        scores = {}
        for value, graph in finished:
            scores.setdefault(graph, value)
        # All future log probabilities are <= 0: this bound cannot discard a better finish.
        if (
            len(scores) >= beam_width
            and beams[0][0] < list(scores.values())[beam_width - 1]
        ):
            break
    completed.sort(key=lambda row: -row[0])
    # Early STOPs and repeated prefixes may describe the same completed DAG.
    unique = list(dict.fromkeys(graph for _, graph in completed))[:beam_width]
    if not unique:
        score, nodes, _ = beams[0]
        roots = tuple(
            range(
                NODE_START + len(nodes) - len(case["outputs"]), NODE_START + len(nodes)
            )
        )
        unique = [Graph(nodes, roots)]
    return unique
