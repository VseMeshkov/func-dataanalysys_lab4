"""A second, disjoint collection of 15 training and six transfer equations."""

import numpy as np

from src.data import ROOT
from src.differential import (
    Equation,
    oscillator,
    wave,
    rk4,
    modal_wave,
    as_table,
    save_collection,
    load_collection,
    COUNTS,
    ROWS,
)
from src.expressions import reference_graph
from src.research_data import ALL, FIELD, SLOTS, study_data

ARCHIVE = ROOT / "data/more_graphs"
OUT = ROOT / "outputs/research/more_graphs"
SEEDS = dict(train=56101, validation=56102, audit=56103, unseen=56104)
K, D, B, C = (0.65, 1.85), (0.12, 0.45), (0.45, 1.05), (0.18, 0.55)
A, M, N = (0.55, 1.35), (0.25, 0.75), (0.04, 0.15)


def field(name, title, expr, params, bounds):
    return Equation(name, title, "field", FIELD, "u_t", params, expr, bounds)


ADDED = (
    oscillator("harmonic", "Гармонический осциллятор", "-k*q", ("k",), (K,)),
    oscillator("simple_pendulum", "Маятник без потерь", "-k*sin(q)", ("k",), (K,)),
    oscillator(
        "driven_drag", "Торможение с внешней силой", "-d*q_t + b*x", ("d", "b"), (D, B)
    ),
    oscillator(
        "free_duffing",
        "Дуффинг без внешней силы",
        "-k*q - d*q_t - b*(q*q*q)",
        ("k", "d", "b"),
        (K, D, C),
    ),
    oscillator("cubic", "Кубическая пружина", "-b*(q*q*q)", ("b",), (C,)),
    oscillator(
        "vdp", "Осциллятор Ван дер Поля", "a*((1-q**2)*q_t) - k*q", ("a", "k"), (C, K)
    ),
    oscillator(
        "rayleigh",
        "Осциллятор Рэлея",
        "a*q_t - b*(q_t*q_t*q_t) - k*q",
        ("a", "b", "k"),
        (C, C, K),
    ),
    oscillator(
        "cubic_drag", "Кубическое сопротивление", "-d*(q_t*q_t*q_t)", ("d",), (D,)
    ),
    wave("string", "Колебания струны", "a*wave_xx", ("a",), (A,)),
    wave("membrane", "Изотропная мембрана", "a*(wave_xx + wave_yy)", ("a",), (A,)),
    wave(
        "axial",
        "Аксиально-симметричная волна",
        "a*(wave_xx + wave_yy) + b*wave_zz",
        ("a", "b"),
        (A, (1.5, 2.0)),
    ),
    field("decay", "Линейный распад", "-d*u", ("d",), (D,)),
    field(
        "diffusion_decay", "Диффузия с распадом", "nu*u_xx - d*u", ("nu", "d"), (N, D)
    ),
    field("drift_decay", "Перенос с распадом", "-v*u_x - d*u", ("v", "d"), (A, D)),
    field("logistic", "Логистический рост", "r*(u*(1-u))", ("r",), (A,)),
)
TRANSFER = (
    oscillator(
        "driven_spring",
        "Вынужденные колебания без потерь",
        "-k*q + b*x",
        ("k", "b"),
        (K, B),
    ),
    oscillator(
        "hardening",
        "Консервативный осциллятор Дуффинга",
        "-k*q - b*(q*q*q)",
        ("k", "b"),
        (K, C),
    ),
    oscillator(
        "sine_drive",
        "Маятник с силой без потерь",
        "-k*sin(q) + b*x",
        ("k", "b"),
        (K, B),
    ),
    wave(
        "mass_plane",
        "Плоская волна с массовым членом",
        "a*wave_xx + b*wave_yy - m2*u",
        ("a", "b", "m2"),
        (A, (1.5, 2.0), M),
    ),
    field("quadratic_decay", "Квадратичный распад", "-d*(u**2)", ("d",), (D,)),
    field(
        "drift_diffusion_decay",
        "Перенос, диффузия и распад",
        "nu*u_xx - u_x - d*u",
        ("nu", "d"),
        (N, D),
    ),
)
COLLECTION = ALL + ADDED + TRANSFER


def trajectory(name, w, rng, rows, changed, *, alternative=False):
    state = rng.uniform(-1.35, 1.35, (6, 2))
    phases = rng.uniform(-np.pi, np.pi, 6)
    freq = rng.uniform(0.7, 1.4, 6)
    forced = name in {"driven_drag", "driven_spring", "sine_drive"}
    if alternative:
        state[:, 1] *= 1.5
    if changed and not forced:
        state[:, 1 if name == "cubic_drag" else 0] *= 0.4

    def force(t):
        return np.sin(freq * t + phases) * (0 if changed and forced else 1)

    def rhs(t, s):
        q, v = s.T
        a = w[0]
        functions = {
            "harmonic": lambda: -a * q,
            "simple_pendulum": lambda: -a * np.sin(q),
            "driven_drag": lambda: -a * v + w[1] * force(t),
            "free_duffing": lambda: -a * q - w[1] * v - w[2] * q**3,
            "cubic": lambda: -a * q**3,
            "vdp": lambda: a * (1 - q**2) * v - w[1] * q,
            "rayleigh": lambda: a * v - w[1] * v**3 - w[2] * q,
            "cubic_drag": lambda: -a * v**3,
            "driven_spring": lambda: -a * q + w[1] * force(t),
            "hardening": lambda: -a * q - w[1] * q**3,
            "sine_drive": lambda: -a * np.sin(q) + w[1] * force(t),
        }
        return np.column_stack((v, functions[name]()))

    samples = []
    for step in range(55):
        t = step * 0.06
        samples.append(np.column_stack((state, force(t), rhs(t, state)[:, 1])))
        state = rk4(rhs, state, t, 0.06)
    data = np.concatenate(samples)
    return data[rng.choice(len(data), rows, replace=False)]


def scalar_field(name, w, rng, rows, changed, *, alternative=False):
    x = rng.uniform(0, 2 * np.pi, (rows, 1))
    t = rng.uniform(0, 2, (rows, 1))
    k = np.arange(1, 6)
    phase = rng.uniform(-np.pi, np.pi, 5)
    amp = rng.uniform(0.03, 0.075, 5)
    if alternative:
        amp[1::2] *= 0.2
    if changed:
        amp[::2] *= 0.2
    probe = np.cos(2 * x + phase[1])
    if name in {"logistic", "quadratic_decay"}:
        angle = k * x + phase
        initial = 0.5 + (amp * np.cos(angle)).sum(1, keepdims=True)
        ix = -(k * amp * np.sin(angle)).sum(1, keepdims=True)
        ixx = -(k**2 * amp * np.cos(angle)).sum(1, keepdims=True)
        if name == "logistic":
            scale = np.exp(w[0] * t)
            slope = scale - 1
            dt = w[0] * scale * initial * (1 - initial)
        else:
            scale = 1.0
            slope = w[0] * t
            dt = -w[0] * initial**2
        den = 1 + slope * initial
        u = scale * initial / den
        ux = scale * ix / den**2
        uxx = scale * (ixx / den**2 - 2 * slope * ix**2 / den**3)
        return np.column_stack((u, ux, uxx, probe, dt / den**2))
    drift = w[0] if name == "drift_decay" else float(name == "drift_diffusion_decay")
    nu = w[0] if name in {"diffusion_decay", "drift_diffusion_decay"} else 0.0
    rate = nu * k**2 + w[-1]
    angle = k * (x - drift * t) + phase
    env = amp * np.exp(-rate * t)
    cos = env * np.cos(angle)
    dx = -k * env * np.sin(angle)
    return np.column_stack(
        (
            cos.sum(1),
            dx.sum(1),
            -(cos * k**2).sum(1),
            probe,
            (-rate * cos - drift * dx).sum(1),
        )
    )


def simulate(eq, w, rng, rows, changed, *, alternative=False):
    if eq.group == "ode":
        return trajectory(eq.name, w, rng, rows, changed, alternative=alternative)
    if eq.group == "field":
        return scalar_field(eq.name, w, rng, rows, changed, alternative=alternative)
    from dataclasses import replace

    axes = {
        "string": (w[0], 0.0, 0.0),
        "membrane": (w[0], w[0], 0.0),
        "axial": (w[0], w[0], w[-1]),
        "mass_plane": (w[0], w[1] if len(w) > 1 else 0.0, 0.0),
    }
    mass = w[-1] if eq.name == "mass_plane" else 0.0
    return modal_wave(
        replace(eq, name="anisotropic"),
        axes[eq.name],
        rng,
        rows,
        changed,
        mass2=mass,
        alternative=alternative,
    )


def generate():
    groups = {}
    for part, seed in SEEDS.items():
        rng = np.random.default_rng(seed)
        cases = groups[part] = []
        for eq in TRANSFER if part == "unseen" else ADDED:
            params = eq.parameters + tuple(
                f"spare{i}" for i in range(SLOTS[eq.group] - len(eq.parameters))
            )
            g = reference_graph(eq.inputs, params, (eq.formula,))
            for i in range(COUNTS.get(part, 8)):
                w = tuple(rng.uniform(*b) for b in eq.bounds)
                splits, interventions = {}, {}
                for split, rows in ROWS.items():
                    key = rng.integers(2**32)
                    obs = simulate(eq, w, np.random.default_rng(key), rows, False)
                    obs[:, -1] += rng.normal(0.0, 0.001 * obs[:, -1].std(), rows)
                    splits[split] = as_table(obs, eq.inputs)
                    if split != "train":
                        alt = simulate(eq, w, np.random.default_rng(key), rows, True)
                        interventions[split] = as_table(alt, eq.inputs)
                cases.append(
                    dict(
                        name=f"{part}_{eq.name}_{i:02}",
                        family=eq.name,
                        group=eq.group,
                        inputs=eq.inputs,
                        outputs=(eq.output,),
                        parameter_names=params,
                        true_coefficients=w,
                        reference=g,
                        splits=splits,
                        interventions=interventions,
                    )
                )
    return groups


def expanded():
    groups = study_data()
    extra = load_collection(path=ARCHIVE, equations=ADDED + TRANSFER, partitions=SEEDS)
    return {part: groups[part] + extra[part] for part in SEEDS}


if __name__ == "__main__":
    save_collection(
        generate(), path=ARCHIVE, seeds=SEEDS, counts={**COUNTS, "unseen": 8}
    )
