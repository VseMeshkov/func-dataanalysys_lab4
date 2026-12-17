"""Generate trajectories and derivative tables for the differential-equation experiment."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.data import ROOT
from src.expressions import reference_graph
from src.graph import INPUTS

COUNTS = {"train": 24, "validation": 4, "audit": 8}
GROUP_SLOTS = {"ode": 4, "wave": 3, "heat": 2, "vorticity": 1}
SEEDS = {"train": 352, "validation": 921, "audit": 1729}
ROWS = {"train": 192, "validation": 128, "test": 128}


@dataclass(frozen=True)
class Equation:
    name: str
    title: str
    group: str
    inputs: tuple
    output: str
    parameters: tuple
    formula: str
    bounds: tuple


def oscillator(name, title, formula, parameters, bounds):
    return Equation(
        name, title, "ode", ("q", "q_t", "x"), "q_tt", parameters, formula, bounds
    )


def wave(name, title, formula, parameters, bounds):
    return Equation(
        name,
        title,
        "wave",
        ("wave_xx", "wave_yy", "wave_zz", "u"),
        "wave_tt",
        parameters,
        formula,
        bounds,
    )


EQUATIONS = (
    oscillator(
        "spring",
        "Линейный осциллятор",
        "-k*q - d*q_t",
        ("k", "d"),
        ((0.6, 2.2), (0.10, 0.5)),
    ),
    oscillator(
        "forced",
        "Вынужденный осциллятор",
        "-k*q - d*q_t + b*x",
        ("k", "d", "b"),
        ((0.6, 2.2), (0.10, 0.5), (0.55, 1.35)),
    ),
    oscillator(
        "pendulum",
        "Маятник с затуханием",
        "-k*sin(q) - d*q_t",
        ("k", "d"),
        ((0.6, 2.2), (0.10, 0.5)),
    ),
    oscillator(
        "duffing",
        "Осциллятор Дуффинга",
        "-k*q - d*q_t - b*(q*q*q) + c*x",
        ("k", "d", "b", "c"),
        ((0.6, 1.5), (0.10, 0.5), (0.35, 0.85), (0.55, 1.15)),
    ),
    wave(
        "wave",
        "Изотропная волна",
        "c2*(wave_xx + wave_yy + wave_zz)",
        ("c2",),
        ((0.55, 1.55),),
    ),
    wave(
        "anisotropic",
        "Анизотропная волна",
        "cx*wave_xx + cy*wave_yy + cz*wave_zz",
        ("cx", "cy", "cz"),
        ((0.3, 0.65), (0.85, 1.25), (1.45, 1.95)),
    ),
    wave(
        "klein_gordon",
        "Уравнение Клейна–Гордона",
        "c2*(wave_xx + wave_yy + wave_zz) - m2*u",
        ("c2", "m2"),
        ((0.55, 1.35), (0.9, 2.9)),
    ),
    Equation(
        "heat",
        "Уравнение теплопроводности",
        "heat",
        ("u_x", "u_xx"),
        "u_t",
        ("nu",),
        "nu*u_xx",
        ((0.035, 0.15),),
    ),
    Equation(
        "transport",
        "Адвекция с диффузией",
        "heat",
        ("u_x", "u_xx"),
        "u_t",
        ("nu", "v"),
        "nu*u_xx - v*u_x",
        ((0.035, 0.15), (0.35, 1.15)),
    ),
    Equation(
        "navier",
        "Навье–Стокс 2D",
        "vorticity",
        ("omega_adv", "omega_lap", "curl_force"),
        "omega_t",
        ("nu",),
        "nu*omega_lap - omega_adv",
        ((0.022, 0.055),),
    ),
    Equation(
        "navier_forced",
        "Навье–Стокс 2D с силой",
        "vorticity",
        ("omega_adv", "omega_lap", "curl_force"),
        "omega_t",
        ("nu",),
        "nu*omega_lap - omega_adv + curl_force",
        ((0.022, 0.055),),
    ),
)


def rk4(rhs, state, t, dt):
    a = rhs(t, state)
    b = rhs(t + dt / 2, state + dt * a / 2)
    c = rhs(t + dt / 2, state + dt * b / 2)
    d = rhs(t + dt, state + dt * c)
    return state + dt * (a + 2 * b + 2 * c + d) / 6


def ode(eq, weights, rng, rows, changed, *, alternative=False):
    """Integrate six trajectories. The intervention changes the drive or initial angle."""
    state = rng.uniform([-1.95, -1.2], [1.95, 1.2], size=(6, 2))
    phase = rng.uniform(-np.pi, np.pi, size=6)
    frequency = rng.uniform(0.5, 1.7, size=6)
    driven = eq.name in {"forced", "duffing"}
    strength = 0.0 if changed and driven else 1.0
    if alternative:
        state[:, 1] *= 1.5
    if changed and not driven:
        state[:, 0] *= 0.55

    def forcing(t):
        return strength * np.sin(frequency * t + phase)

    def rhs(t, state):
        q, rate = state.T
        acceleration = (
            -weights[0] * (np.sin(q) if eq.name == "pendulum" else q)
            - weights[1] * rate
        )
        if eq.name == "forced":
            acceleration += weights[2] * forcing(t)
        if eq.name == "duffing":
            acceleration += -weights[2] * q**3 + weights[3] * forcing(t)
        return np.column_stack((rate, acceleration))

    pieces = []
    dt = 0.045
    for i in range(110):
        t = i * dt
        if i % 2 == 0:
            pieces.append(np.column_stack((state, forcing(t), rhs(t, state)[:, 1])))
        state = rk4(rhs, state, t, dt)
    data = np.concatenate(pieces)
    return data[rng.choice(len(data), rows, replace=False)]


def modal_wave(eq, weights, rng, rows, changed, *, mass2=0.0, alternative=False):
    """Evaluate a superposition of Fourier modes of the three-dimensional PDE."""
    k = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 1, 0], [0, 2, 1], [1, 0, 2], [2, 1, 1]]
    )
    points = rng.uniform(0, 2 * np.pi, size=(rows, 3))
    times = rng.uniform(0, 4, size=(rows, 1))
    amplitudes = rng.uniform(0.25, 1.05, size=len(k))
    phase = rng.uniform(-np.pi, np.pi, size=len(k))
    if alternative:
        amplitudes[[2, 5]] *= 1.4
        amplitudes[[1, 4]] *= 0.25
    if changed:
        amplitudes[[0, 3]] *= 0.25
        amplitudes[[1, 4]] *= 1.4
    speed = np.array(weights) if eq.name == "anisotropic" else np.repeat(weights[0], 3)
    omega2 = k**2 @ speed + mass2
    if eq.name == "klein_gordon":
        omega2 = omega2 + weights[1]
    modes = np.cos(points @ k.T - times * np.sqrt(omega2) + phase) * amplitudes
    return np.column_stack((modes @ (-(k**2)), modes.sum(1), modes @ (-omega2)))


def modal_heat(eq, weights, rng, rows, changed, *, alternative=False):
    frequency = np.arange(1, 5)
    points = rng.uniform(0, 2 * np.pi, size=(rows, 1))
    times = rng.uniform(0, 2.1, size=(rows, 1))
    phase = rng.uniform(-np.pi, np.pi, size=4)
    amplitudes = rng.uniform(0.3, 1.2, size=4)
    if alternative:
        amplitudes[1::2] *= 0.2
    if changed:
        amplitudes[[0, 2]] *= 0.3
        amplitudes[1] *= 1.5
    nu = weights[0]
    velocity = weights[1] if eq.name == "transport" else 0.0
    angle = (points - velocity * times) * frequency + phase
    decay = amplitudes * np.exp(-nu * times * frequency**2)
    ux = (np.cos(angle) * decay) @ frequency
    uxx = -(np.sin(angle) * decay) @ frequency**2
    return np.column_stack((ux, uxx, nu * uxx - velocity * ux))


@lru_cache
def spectral_grid():
    n = 16
    kx, ky = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, indexing="ij")
    x, y = np.meshgrid(
        np.arange(n) * 2 * np.pi / n, np.arange(n) * 2 * np.pi / n, indexing="ij"
    )
    k2 = kx**2 + ky**2
    inv = np.divide(1, k2, out=np.zeros_like(k2), where=k2 > 0)
    return x, y, kx, ky, k2, inv, (abs(kx) <= 5) & (abs(ky) <= 5)


def fluid(eq, weights, rng, rows, changed, *, alternative=False):
    """Periodic 2D vorticity solver with spectral derivatives and 2/3 dealiasing."""
    x, y, kx, ky, k2, inv, mask = spectral_grid()
    phases = rng.uniform(-np.pi, np.pi, size=5)
    amps = rng.uniform(0.25, 0.8, size=3)
    if alternative:
        amps[1] *= 1.5
    if changed:
        amps[[0, 2]] *= (0.5, 1.45)
    field = (
        amps[0] * np.sin(x + phases[0])
        + amps[1] * np.cos(2 * y + phases[1])
        + amps[2] * np.sin(2 * x + y + phases[2])
    )
    force = 0.42 * np.sin(x + 2 * y + phases[3]) + 0.28 * np.cos(3 * x - y + phases[4])
    active = not changed and eq.name == "navier_forced"
    force_hat = np.fft.fft2(force) if active else np.zeros_like(field)
    nu = weights[0]

    def spatial(w_hat):
        def real(f):
            return np.fft.ifft2(f).real

        psi = w_hat * inv
        adv = real(1j * ky * psi) * real(1j * kx * w_hat) - real(1j * kx * psi) * real(
            1j * ky * w_hat
        )
        adv_hat = np.fft.fft2(adv) * mask
        return adv_hat, -k2 * w_hat

    def rhs(_t, w_hat):
        adv, lap = spatial(w_hat)
        return nu * lap - adv + force_hat

    w_hat = np.fft.fft2(field)
    pieces = []
    dt = 0.055
    for i in range(22):
        if i % 2 == 0:
            adv, lap = (np.fft.ifft2(term).real for term in spatial(w_hat))
            response = nu * lap - adv + (force if active else 0)
            pieces.append(
                np.column_stack(
                    (adv.ravel(), lap.ravel(), force.ravel(), response.ravel())
                )
            )
            if changed:
                pieces[-1][:, 2] = 0.0
        w_hat = rk4(rhs, w_hat, i * dt, dt)
    data = np.concatenate(pieces)
    return data[rng.choice(len(data), rows, replace=False)]


GENERATORS = {"ode": ode, "wave": modal_wave, "heat": modal_heat, "vorticity": fluid}
INTERVENTIONS = {
    "ode": "Убираем внешнюю силу или изменяем начальное отклонение свободного осциллятора",
    "wave": "Меняем амплитуды мод начального волнового поля",
    "heat": "Меняем амплитуды мод начального температурного поля",
    "vorticity": "Меняем начальную завихренность и отключаем внешнее воздействие",
}


def as_table(values, inputs):
    x = np.full((len(values), len(INPUTS)), np.nan)
    x[:, [INPUTS.index(name) for name in inputs]] = values[:, :-1]
    return x, values[:, -1:]


def collection():
    result = {}
    for partition, count in COUNTS.items():
        rng = np.random.default_rng(SEEDS[partition])
        cases = []
        for eq in EQUATIONS:
            padding = GROUP_SLOTS[eq.group] - len(eq.parameters)
            names = eq.parameters + tuple(f"spare{i+1}" for i in range(padding))
            graph = reference_graph(eq.inputs, names, (eq.formula,))
            for i in range(count):
                coefficients = tuple(rng.uniform(*bounds) for bounds in eq.bounds)
                splits, interventions = {}, {}
                for split, rows in ROWS.items():
                    seed = int(rng.integers(2**32))
                    generate = GENERATORS[eq.group]
                    values = generate(
                        eq, coefficients, np.random.default_rng(seed), rows, False
                    )
                    y = values[:, -1]
                    y += rng.normal(0, 0.001 * np.std(y), size=rows)
                    splits[split] = as_table(values, eq.inputs)
                    if split != "train":
                        changed = generate(
                            eq, coefficients, np.random.default_rng(seed), rows, True
                        )
                        interventions[split] = as_table(changed, eq.inputs)
                cases.append(
                    dict(
                        name=f"{partition}_{eq.name}_{i:02}",
                        family=eq.name,
                        group=eq.group,
                        title=eq.title,
                        inputs=eq.inputs,
                        outputs=(eq.output,),
                        parameter_names=names,
                        true_coefficients=coefficients + (0.0,) * padding,
                        reference=graph,
                        splits=splits,
                        interventions=interventions,
                        zero_columns=[],
                    )
                )
        result[partition] = cases
    return result


def save_collection(
    groups, *, path=ROOT / "data/differential", seeds=SEEDS, counts=COUNTS
):
    path.mkdir(exist_ok=True)
    arrays, records = {}, []
    for partition, cases in groups.items():
        for case in cases:
            name = case["name"]
            columns = [INPUTS.index(k) for k in case["inputs"]]
            for prefix, splits in (
                ("", case["splits"]),
                ("do_", case["interventions"]),
            ):
                for split, (x, y) in splits.items():
                    arrays[f"{name}_{prefix}{split}"] = np.column_stack(
                        (x[:, columns], y)
                    )
            g = case["reference"]
            records.append(
                dict(
                    name=name,
                    partition=partition,
                    family=case["family"],
                    inputs=case["inputs"],
                    outputs=case["outputs"],
                    parameters=case["parameter_names"],
                    coefficients=case["true_coefficients"],
                    graph=dict(nodes=g.nodes, roots=g.roots),
                )
            )
    np.savez_compressed(path / "observations.npz", **arrays)
    (path / "cases.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
    hashes = {
        file: hashlib.sha256((path / file).read_bytes()).hexdigest()
        for file in ("cases.json", "observations.npz")
    }
    (path / "manifest.json").write_text(
        json.dumps(dict(seeds=seeds, per_family=counts, sha256=hashes), indent=2)
    )


def load_collection(
    *, path=ROOT / "data/differential", equations=EQUATIONS, partitions=COUNTS
):
    """Load the saved archive for reports without running the solvers again."""
    from src.graph import Graph

    result = {partition: [] for partition in partitions}
    records = json.loads((path / "cases.json").read_text())
    equations = {eq.name: eq for eq in equations}
    with np.load(path / "observations.npz", allow_pickle=False) as arrays:
        for record in records:
            eq = equations[record["family"]]
            name = record["name"]
            g = record["graph"]
            result[record["partition"]].append(
                dict(
                    name=name,
                    family=eq.name,
                    group=eq.group,
                    title=eq.title,
                    inputs=eq.inputs,
                    outputs=(eq.output,),
                    parameter_names=tuple(record["parameters"]),
                    true_coefficients=tuple(record["coefficients"]),
                    reference=Graph(tuple(map(tuple, g["nodes"])), tuple(g["roots"])),
                    splits={
                        split: as_table(arrays[f"{name}_{split}"], eq.inputs)
                        for split in ROWS
                    },
                    interventions={
                        split: as_table(arrays[f"{name}_do_{split}"], eq.inputs)
                        for split in ("validation", "test")
                    },
                    zero_columns=[],
                )
            )
    return result
