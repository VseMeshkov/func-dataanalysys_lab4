"""Extra simulated families and fixed splits for the intervention study."""

import numpy as np

from src.differential import (
    COUNTS,
    ROWS,
    EQUATIONS,
    Equation,
    as_table,
    load_collection,
    oscillator,
    rk4,
    wave,
)
from src.expressions import reference_graph

FIELD = ("u", "u_x", "u_xx", "v_x")
EXTRA = (
    Equation(
        "maxwell",
        "Максвелл, поперечная волна",
        "field",
        FIELD,
        "u_t",
        ("a",),
        "-a*v_x",
        ((0.6, 1.4),),
    ),
    Equation(
        "alfven",
        "МГД, волна Альвена",
        "field",
        FIELD,
        "u_t",
        ("a", "nu"),
        "a*v_x + nu*u_xx",
        ((0.6, 1.4), (0.03, 0.15)),
    ),
    Equation(
        "acoustic",
        "Акустика с потерями",
        "field",
        FIELD,
        "u_t",
        ("a", "d"),
        "-a*v_x - d*u",
        ((0.6, 1.4), (0.2, 0.6)),
    ),
    oscillator("drag", "Свободное торможение", "-d*q_t", ("d",), ((0.1, 0.5),)),
)
HELD_OUT = (
    oscillator(
        "driven_pendulum",
        "Вынужденный маятник",
        "-k*sin(q) - d*q_t + b*x",
        ("k", "d", "b"),
        ((0.6, 2.2), (0.1, 0.5), (0.55, 1.35)),
    ),
    wave(
        "planar",
        "Плоская волна",
        "a*wave_xx + b*wave_yy",
        ("a", "b"),
        ((0.4, 0.8), (1.1, 1.6)),
    ),
    Equation(
        "advection",
        "Чистая адвекция",
        "heat",
        ("u_x", "u_xx"),
        "u_t",
        ("v",),
        "-v*u_x",
        ((0.35, 1.15),),
    ),
    Equation(
        "burgers",
        "Вязкое уравнение Бюргерса",
        "field",
        FIELD,
        "u_t",
        ("nu",),
        "nu*u_xx - u*u_x",
        ((0.07, 0.18),),
    ),
)
ALL = EQUATIONS + EXTRA + HELD_OUT
SLOTS = {"field": 2, "ode": 4, "wave": 3, "heat": 2}
SEEDS = {"train": 4141, "validation": 4142, "audit": 4143, "unseen": 4144}


def coupled(eq, w, rng, rows, changed, *, alternative=False):
    """Right/left characteristics for symmetric 1D systems, in scaled units."""
    x, t = rng.uniform(0, 2 * np.pi, (rows, 1)), rng.uniform(0, 2, (rows, 1))
    k = np.arange(1, 6)
    phase = rng.uniform(-np.pi, np.pi, 5)
    amp = rng.uniform(0.3, 0.9, 5)
    if alternative:
        amp[1::2] *= 0.2
    if changed:
        amp[::2] *= 0.2
    if eq.name == "burgers":
        # Cole-Hopf potential phi > 0. The extra channel is a passive probe.
        amp /= 6
        angle = k * x + phase
        decay = amp * np.exp(-w[0] * k**2 * t)
        p, px, pxx, pxxx = [
            (decay * k**j * np.cos(angle + j * np.pi / 2)).sum(1) for j in range(4)
        ]
        p += 1
        u = -2 * w[0] * px / p
        ux = -2 * w[0] * (pxx / p - (px / p) ** 2)
        uxx = -2 * w[0] * (pxxx / p - 3 * px * pxx / p**2 + 2 * (px / p) ** 3)
        ut = -2 * w[0] ** 2 * (pxxx / p - px * pxx / p**2)
        return np.column_stack((u, ux, uxx, np.cos(x + phase[0]), ut))
    direction = np.array([1, -1, 1, -1, 1])
    sign = 1 if eq.name == "alfven" else -1
    rate = {"alfven": w[-1] * k**2, "maxwell": 0.0, "acoustic": w[-1]}[eq.name]
    angle = k * (x - direction * w[0] * t) + phase
    decay = amp * np.exp(-rate * t)
    modes = decay * np.cos(angle)
    dx = -k * decay * np.sin(angle)
    dt = -direction * w[0] * dx - rate * modes
    return np.column_stack(
        (modes.sum(1), dx.sum(1), -modes @ (k**2), -sign * dx @ direction, dt.sum(1))
    )


def generate(eq, w, rng, rows, changed, *, alternative=False):
    from src.differential import modal_heat, modal_wave

    if eq.group == "field":
        return coupled(eq, w, rng, rows, changed, alternative=alternative)
    if eq.group == "wave":
        # In a stack of independent planes the z derivative is a distractor.
        from dataclasses import replace

        return modal_wave(
            replace(eq, name="anisotropic"),
            (*w, 0.0),
            rng,
            rows,
            changed,
            alternative=alternative,
        )
    if eq.group == "heat":
        from dataclasses import replace

        return modal_heat(
            replace(eq, name="transport"),
            (0.0, w[0]),
            rng,
            rows,
            changed,
            alternative=alternative,
        )
    state = rng.uniform(-1.6, 1.6, (6, 2))
    phase = rng.uniform(-np.pi, np.pi, 6)
    driven = eq.name == "driven_pendulum"
    if alternative:
        state[:, 1] *= 1.5
    if changed and not driven:
        state[:, 1] *= 0.3

    def drive(t):
        return np.sin(t + phase) * (0 if changed and driven else 1)

    def rhs(t, s):
        q, v = s.T
        acc = -w[0] * np.sin(q) - w[1] * v + w[2] * drive(t) if driven else -w[0] * v
        return np.column_stack((v, acc))

    values = []
    for i in range(55):
        t = i * 0.08
        values.append(np.column_stack((state, drive(t), rhs(t, state)[:, 1])))
        state = rk4(rhs, state, t, 0.08)
    data = np.concatenate(values)
    return data[rng.choice(len(data), rows, replace=False)]


def study_data():
    groups = load_collection()
    for part, seed in SEEDS.items():
        rng = np.random.default_rng(seed)
        cases = groups.setdefault(part, [])
        for eq in HELD_OUT if part == "unseen" else EXTRA:
            names = eq.parameters + tuple(
                f"spare{i}" for i in range(SLOTS[eq.group] - len(eq.parameters))
            )
            graph = reference_graph(eq.inputs, names, (eq.formula,))
            for i in range(COUNTS.get(part, 8)):
                w = tuple(rng.uniform(*bounds) for bounds in eq.bounds)
                splits, interventions = {}, {}
                for split, rows in ROWS.items():
                    key = rng.integers(2**32)
                    obs = generate(eq, w, np.random.default_rng(key), rows, False)
                    obs[:, -1] += rng.normal(0, 0.001 * obs[:, -1].std(), rows)
                    splits[split] = as_table(obs, eq.inputs)
                    if split != "train":
                        changed = generate(
                            eq, w, np.random.default_rng(key), rows, True
                        )
                        interventions[split] = as_table(changed, eq.inputs)
                cases.append(
                    dict(
                        name=f"{part}_{eq.name}_{i:02}",
                        family=eq.name,
                        group=eq.group,
                        inputs=eq.inputs,
                        outputs=(eq.output,),
                        parameter_names=names,
                        splits=splits,
                        interventions=interventions,
                        reference=graph,
                        true_coefficients=w,
                    )
                )
    return groups


def save_extra(groups):
    """Archive only the new data, leaving the original 396 cases unchanged."""
    from src.data import ROOT
    from src.differential import save_collection

    names = {eq.name for eq in EXTRA + HELD_OUT}
    subsets = {
        part: [case for case in cases if case["family"] in names]
        for part, cases in groups.items()
    }
    save_collection(
        subsets,
        path=ROOT / "data/research",
        seeds=SEEDS,
        counts={**COUNTS, "unseen": 8},
    )
