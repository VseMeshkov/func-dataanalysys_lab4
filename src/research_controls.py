"""Matched wave experiments, sensitivity to input ablations and grid resolution."""

from itertools import combinations, product
import numpy as np
import torch

from src.differential import as_table, modal_heat
from src.differential_experiment import proposals
from src.expressions import reference_graph
from src.graph import INPUTS
from src.numerics import errors, fit, predict
from src.research_data import EQUATIONS, study_data, save_extra
from src.research_experiment import load_model, manifest, save
from src.research_methods import available, evaluate, rank, sparse
from src.research_train import SEEDS

CONTROL_SEED = 6317
DIRECTIONS = np.array([v for v in product((0, 1), repeat=3) if any(v)])


def wave_rows(modes, speed, rng, rows):
    points = rng.uniform(0, 2 * np.pi, (rows, 3))
    t = rng.uniform(0, 4, (rows, 1))
    phase = rng.uniform(-np.pi, np.pi, len(modes))
    omega2 = modes**2 @ speed
    u = np.cos(points @ modes.T - t * np.sqrt(omega2) + phase)
    return -u @ (modes**2), -u @ omega2


def identify_axes(x, y):
    """Compare identifiable subsets only. Ties favor the smallest support."""
    best = None
    for size in range(1, 4):
        for support in combinations(range(3), size):
            a = x[:, support]
            if np.linalg.matrix_rank(a) < size:
                continue
            w = np.linalg.lstsq(a, y, rcond=None)[0]
            score = np.mean((y - a @ w) ** 2) / np.mean(y**2) + 0.0001 * size
            if best is None or score < best[0]:
                coeff = np.zeros(3)
                coeff[list(support)] = w
                best = score, coeff
    return None if best is None else best[1]


def wave_design(trials=120):
    records = []
    for seed in range(CONTROL_SEED, CONTROL_SEED + trials):
        rng = np.random.default_rng(seed)
        speed = rng.uniform([0.3, 0.85, 1.45], [0.65, 1.25, 1.95])
        xt, yt = wave_rows(DIRECTIONS, speed, rng, 256)
        plans = {
            "single": np.ones((3, 3), int),
            "random": DIRECTIONS[rng.choice(len(DIRECTIONS), 3)],
            "axes": np.eye(3, dtype=int),
        }
        for name, plan in plans.items():
            paired = np.random.default_rng(seed + 10000)
            experiments = [wave_rows(k[None, :], speed, paired, 64) for k in plan]
            x, y = (np.concatenate(values) for values in zip(*experiments))
            y += paired.normal(0, 0.001 * y.std(), len(y))
            w = identify_axes(x, y)
            row = dict(
                seed=seed,
                strategy=name,
                modes=plan.tolist(),
                rank=int(np.linalg.matrix_rank(x)),
                valid=w is not None,
            )
            if w is not None:
                row.update(
                    terms=int(np.count_nonzero(abs(w) > 1e-6)),
                    coefficients=w.tolist(),
                    l2=errors(yt, xt @ w)["relative_l2"],
                )
            records.append(row)
    return records


def ablations(cases):
    """Perturb a feature, keeping y fixed. This estimates sensitivity only."""
    records = []
    for i, case in enumerate(cases):
        data = available(case)
        graph = sparse(data)
        w, _, _ = fit(graph, *data["splits"]["train"])
        x, y = case["splits"]["test"]
        ids = [INPUTS.index(k) for k in case["inputs"]]
        base = predict(graph, x, w)
        rng = np.random.default_rng(7310 + i)
        for j in ids:
            # Condition on the nearest rows in the remaining standardized inputs.
            z = x[:, [k for k in ids if k != j]]
            z = (z - z.mean(0)) / np.maximum(z.std(0), 1e-12)
            distance = ((z[:, None] - z[None, :]) ** 2).sum(2)
            np.fill_diagonal(distance, np.inf)
            nearest = distance.argsort(axis=1)[:, :12]
            neighbours = x[nearest, j]
            resampled = neighbours[np.arange(len(x)), rng.integers(12, size=len(x))]
            for name, values in (
                ("zero", 0.0),
                ("conditional", resampled),
                ("noise", x[:, j] + rng.normal(size=len(x)) * neighbours.std(1)),
            ):
                changed = x.copy()
                changed[:, j] = values
                difference = predict(graph, changed, w) - base
                impact = float(
                    np.linalg.norm(difference) / max(np.linalg.norm(y), 1e-12)
                )
                records.append(
                    dict(
                        case=case["name"],
                        feature=INPUTS[j],
                        method=name,
                        active=j in case["reference"].live(),
                        impact=impact,
                    )
                )
    return records


def grid_table(eq, w, key, nx, nt, sigma, finite, changed=False):
    """Periodic x and centered t differences from a noisy scalar field."""
    rng = np.random.default_rng(key)
    k = np.arange(1, 5)
    x = np.arange(nx)[None, :, None] * 2 * np.pi / nx
    t = np.linspace(0, 2, nt)[:, None, None]
    amp = rng.uniform(0.3, 1.2, 4)
    phase = rng.uniform(-np.pi, np.pi, 4)
    if changed:
        amp[[0, 2]] *= 0.3
        amp[1] *= 1.5
    velocity = w[1] if eq.name == "transport" else 0.0
    angle = k * (x - velocity * t) + phase
    decay = amp * np.exp(-w[0] * t * k**2)
    modes = decay * np.sin(angle)
    if finite:
        u = modes.sum(2)
        u += rng.normal(0, sigma * u.std(), u.shape)
        left, right = np.roll(u, 1, axis=1), np.roll(u, -1, axis=1)
        dx = 2 * np.pi / nx
        ux = ((right - left) / (2 * dx))[1:-1]
        uxx = ((left - 2 * u + right) / dx**2)[1:-1]
        ut = (u[2:] - u[:-2]) * (nt - 1) / 4
    else:
        ux = ((decay * np.cos(angle)) @ k)[1:-1]
        uxx = (-modes @ (k**2))[1:-1]
        ut = w[0] * uxx - velocity * ux
    return as_table(np.column_stack([a.ravel() for a in (ux, uxx, ut)]), eq.inputs)


def noisy_case(eq, w, key, nx, nt, sigma, finite):
    splits = {}
    interventions = {}
    for i, split in enumerate(("train", "validation")):
        splits[split] = grid_table(eq, w, key + i, nx, nt, sigma, finite)
    interventions["validation"] = grid_table(
        eq, w, key + 1, nx, nt, sigma, finite, True
    )
    for store, changed in ((splits, False), (interventions, True)):
        store["test"] = as_table(
            modal_heat(eq, w, np.random.default_rng(key + 2), 256, changed), eq.inputs
        )
    return dict(
        group="heat",
        inputs=eq.inputs,
        outputs=(eq.output,),
        parameter_names=("nu", "v"),
        reference=reference_graph(eq.inputs, eq.parameters, (eq.formula,)),
        splits=splits,
        interventions=interventions,
    )


def robustness():
    models = {seed: load_model(seed, 0.0) for seed in SEEDS}
    rows = []
    for eq in (eq for eq in EQUATIONS if eq.group == "heat"):
        for trial in range(4):
            key = 13000 + trial * 10
            rng = np.random.default_rng(key + 3)
            w = tuple(rng.uniform(*b) for b in eq.bounds)
            for nx, nt, sigma in product(
                (16, 32), (12, 30), (None, 0.0, 0.001, 0.01, 0.05, 0.1)
            ):
                case = noisy_case(eq, w, key, nx, nt, sigma or 0.0, sigma is not None)
                data = available(case)
                methods = [("STLSQ", None, sparse(data))]
                for seed, model in models.items():
                    _, graphs = proposals(model, data)
                    methods.append(("CNN", seed, rank(graphs, data)["111"]))
                for method, seed, graph in methods:
                    result = evaluate(graph, case)
                    rows.append(
                        dict(
                            method=method,
                            seed=seed,
                            trial=trial,
                            nx=nx,
                            nt=nt,
                            sigma=sigma,
                            family=eq.name,
                            **result
                        )
                    )
    return rows


def external_checks():
    """Independent operator checks on supplied Maxwell and acoustic tables."""
    from src.data import load_cases
    from src.graph import INPUTS

    rows = []
    for case in load_cases():
        name = case["name"]
        if not name.startswith(("t03_maxwell", "t04_maxwell", "t10_acoustic")):
            continue
        fields = (
            ("bulk*flux_x", "bulk*flux_y", "flux_x", "flux_y")
            if name.startswith("t10")
            else ("curl_h", "curl_e")
        )

        def basis(x):
            return np.column_stack(
                [
                    np.prod(
                        x[:, [INPUTS.index(col) for col in term.split("*")]], axis=1
                    )
                    for term in fields
                ]
            )

        x, y = case["splits"]["train"]
        xt, yt = case["splits"]["test"]
        for j, target in enumerate(case["outputs"]):
            a = basis(x)
            scale = np.maximum(np.linalg.norm(a, axis=0), 1e-12)
            initial = np.linalg.lstsq(a / scale, y[:, j], rcond=1e-8)[0]
            keep = abs(initial) > 0.03 * np.linalg.norm(y[:, j])
            try:
                if np.linalg.matrix_rank(a[:, keep]) != keep.sum():
                    raise ValueError("Неидентифицируемые параметры")
                w = np.linalg.lstsq(a[:, keep], y[:, j], rcond=1e-8)[0]
                result = errors(yt[:, j], basis(xt)[:, keep] @ w)
                rows.append(
                    dict(
                        name=name,
                        target=target,
                        valid=True,
                        terms=np.array(fields)[keep].tolist(),
                        weights=w.tolist(),
                        l2=result["relative_l2"],
                    )
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append(
                    dict(name=name, target=target, valid=False, reason=str(exc))
                )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    groups = study_data()
    save_extra(groups)
    save("external.json", external_checks())
    save("design.json", wave_design())
    save("ablations.json", ablations(groups["audit"] + groups["unseen"]))
    with torch.no_grad():
        save("noise.json", robustness())
    manifest(groups)
