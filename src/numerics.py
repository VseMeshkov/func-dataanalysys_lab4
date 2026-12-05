"""Affine-in-parameters graph execution, least squares and sensitivity diagnostics."""

import numpy as np
from src.graph import INPUTS, NODE_START, WEIGHT_START, graph_distance


def affine_design(graph, table):
    live = graph.live()
    ids = graph.coefficient_ids()
    n = len(table)
    k = len(ids)
    values = {}

    def pair(v):
        return np.broadcast_to(v, (n,)).copy(), np.zeros((n, k))

    for i in live:
        if i < len(INPUTS):
            if not np.isfinite(table[:, i]).all():
                return None, "Недоступный вход"
            values[i] = pair(table[:, i])
    values[len(INPUTS)] = pair(0.0)
    values[len(INPUTS) + 1] = pair(1.0)
    for j, p in enumerate(ids):
        z, w = pair(0.0)
        w[:, j] = 1.0
        values[WEIGHT_START + p] = (z, w)
    with np.errstate(all="ignore"):
        for i, (op, a, b) in enumerate(graph.nodes, NODE_START):
            if i not in live:
                continue
            x, xc = values[a]
            y, yc = values.get(b, pair(0.0))
            xp = np.any(xc)
            yp = np.any(yc)
            if op == "ADD":
                z, zc = x + y, xc + yc
            elif op == "SUB":
                z, zc = x - y, xc - yc
            elif op == "NEG":
                z, zc = -x, -xc
            elif op == "ID":
                z, zc = x, xc
            elif op in {"MUL", "SCALE"}:
                if xp and yp:
                    return None, "Нелинейность по параметрам: произведение"
                z, zc = x * y, xc * y[:, None] + yc * x[:, None]
            elif op == "DIV":
                if yp or np.any(abs(y) < 1e-10):
                    return None, "Недопустимый знаменатель"
                z, zc = x / y, xc / y[:, None]
            elif op in {"LOG", "SIN", "SQUARE"}:
                if xp:
                    return None, "Нелинейность по параметрам: функция"
                if op == "LOG" and np.any(x <= 0):
                    return None, "LOG вне области определения"
                z = {"LOG": np.log, "SIN": np.sin, "SQUARE": np.square}[op](x)
                zc = xc
            else:
                return None, "Неизвестная операция"
            if not np.isfinite(z).all() or not np.isfinite(zc).all():
                return None, "Нечисловой результат"
            values[i] = (z, zc)
    return (
        np.stack([values[r][0] for r in graph.roots], 1),
        np.stack([values[r][1] for r in graph.roots], 1),
        ids,
    ), None


def fit(graph, x, y):
    design, reason = affine_design(graph, x)
    if reason:
        raise ValueError(reason)
    offset, matrix, ids = design
    a = matrix.reshape(y.size, len(ids)) if ids else np.empty((y.size, 0))
    target = (y - offset).ravel()
    if ids:
        scale = np.maximum(np.linalg.norm(a, axis=0), 1e-15)
        scaled = a / scale
        if np.linalg.matrix_rank(scaled, tol=1e-8) < len(ids):
            raise ValueError("Неидентифицируемые параметры")
        w = np.linalg.lstsq(scaled, target, rcond=1e-8)[0] / scale
        residual = target - a @ w
        variance = max(
            float(residual @ residual) / max(1, len(target) - len(ids)),
            1e-12 * max(float(np.mean(y * y)), 1e-12),
        )
        cov = (
            np.linalg.pinv(scaled.T @ scaled) / scale[:, None] / scale[None, :]
        ) * variance
    else:
        w = np.empty(0)
        cov = np.empty((0, 0))
    return w, cov, ids


def predict(graph, x, w):
    design, reason = affine_design(graph, x)
    if reason:
        raise ValueError(reason)
    offset, matrix, _ = design
    return offset + matrix @ w


def errors(y, p):
    mse = float(np.mean((y - p) ** 2))
    energy = max(float(np.mean(y * y)), 1e-12)
    if not np.isfinite(mse):
        raise ValueError("Неконечная ошибка прогноза")
    return dict(mse=mse, relative_l2=float(np.sqrt(mse / energy)))


def sensitivity(graph, case):
    """Feature ablation with Y held fixed is NOT a physical do-intervention."""
    x, y = case["splits"]["train"]
    x = x[:256]
    y = y[:256]
    if not case["zero_columns"]:
        return {"status": "Нет заданного воздействия"}
    changed = x.copy()
    changed[:, case["zero_columns"]] = 0.0
    try:
        w, cov, ids = fit(graph, x, y)
        v, other, jds = fit(graph, changed, y)
        if not ids:
            return {"status": "Нет подбираемых коэффициентов"}
        if ids != jds:
            return {"status": "Изменились параметры"}
        # Positive ridge ensures numerical PD; undefined fits are reported above.
        ridge = max(np.trace(cov), np.trace(other), 1e-12) * 1e-9
        a = cov + ridge * np.eye(len(w))
        b = other + ridge * np.eye(len(w))
        delta = v - w
        kl = 0.5 * (
            np.trace(np.linalg.solve(b, a))
            + delta @ np.linalg.solve(b, delta)
            - len(w)
            + np.linalg.slogdet(b)[1]
            - np.linalg.slogdet(a)[1]
        )
        return dict(
            status="ok",
            kl=max(0.0, float(kl)),
            parameter_shift=float(np.linalg.norm(delta)),
        )
    except (ValueError, np.linalg.LinAlgError) as e:
        return {"status": str(e)}


def report(graph, case):
    result = {
        "valid": False,
        "nodes": len(graph.nodes),
        "structure_distance": graph_distance(graph, case["reference"]),
        "exact_graph": graph.signature_edges() == case["reference"].signature_edges(),
        "graph": dict(nodes=graph.nodes, roots=graph.roots),
    }
    try:
        w, _, ids = fit(graph, *case["splits"]["train"])
        for split in ("validation", "test"):
            x, y = case["splits"][split]
            result[split] = errors(y, predict(graph, x, w))
        result.update(
            valid=True,
            parameters={case["parameter_names"][i]: float(v) for i, v in zip(ids, w)},
            formulas=graph.formulas(
                case["outputs"],
                dict(zip(ids, w)),
                parameter_names=case["parameter_names"],
            ),
            edges=int(graph.matrix(case["outputs"])[0].sum()),
            sensitivity=sensitivity(graph, case),
        )
    except (ValueError, np.linalg.LinAlgError, OverflowError) as e:
        result["reason"] = str(e)
    return result


def deletion_audit(graph, case):
    rows = []
    try:
        w, _, _ = fit(graph, *case["splits"]["train"])
        x, y = case["splits"]["validation"]
        base = errors(y, predict(graph, x, w))["mse"]
        for i, (op, _, _) in enumerate(graph.nodes, NODE_START):
            if i not in graph.live() or op not in {"ADD", "SUB"}:
                continue
            for port in (0, 1):
                smaller = graph.bypass_additive_branch(i, port)
                try:
                    v, _, _ = fit(smaller, *case["splits"]["train"])
                    mse = errors(y, predict(smaller, x, v))["mse"]
                    fewer = (
                        smaller.matrix(case["outputs"])[0].sum()
                        < graph.matrix(case["outputs"])[0].sum()
                    )
                    rows.append(
                        dict(
                            node=i,
                            retained_port=port,
                            validation_mse=mse,
                            decision=(
                                "можно удалить"
                                if fewer and mse <= base * 1.02 + 1e-12
                                else "сохранить"
                            ),
                            sensitivity=sensitivity(smaller, case),
                        )
                    )
                except ValueError as e:
                    rows.append(dict(node=i, reason=str(e)))
    except ValueError:
        pass
    return rows


def physical_intervention(graph, case):
    """Synthetic intervention: replace one exogenous input and recompute true Y."""
    if "true_coefficients" not in case or not case["zero_columns"]:
        return {"status": "Не задана синтетическая физическая интервенция"}
    x, _ = case["splits"]["test"]
    changed = x.copy()
    changed[:, case["zero_columns"]] = 0.0
    reference = case["reference"]
    try:
        design, reason = affine_design(reference, changed)
        if reason:
            raise ValueError(reason)
        offset, matrix, ids = design
        truth = offset + matrix @ np.take(case["true_coefficients"], ids)
        w, _, _ = fit(graph, *case["splits"]["train"])
        return dict(status="ok", **errors(truth, predict(graph, changed, w)))
    except ValueError as e:
        return {"status": str(e)}
