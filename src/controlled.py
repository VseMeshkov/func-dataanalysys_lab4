"""Independent parameter realizations sharing exactly the same observed schema."""

import json
import hashlib
import numpy as np
from src.data import ROOT
from src.synthetic import TRAIN_FORMULAS, _case
from src.graph import INPUTS
from src.numerics import affine_design

FAMILIES = TRAIN_FORMULAS[:11]
COUNTS = {"train": 24, "validation": 4, "test": 8}


def collection():
    rng = np.random.default_rng(731)
    result = {part: [] for part in COUNTS}
    for family, title, formula, base, _ in FAMILIES:
        for part, count in COUNTS.items():
            for index in range(count):
                # Nonzero coefficients avoid deliberately ambiguous degenerate structures.
                coefficients = tuple(
                    rng.uniform(0.5, 2.0) * rng.choice([-1, 1]) if w else 0.0
                    for w in base
                )
                case = _case(
                    f"{part}_{family}_{index:02d}",
                    title,
                    formula,
                    coefficients,
                    rng,
                    part,
                    "y",
                )
                case["family"] = family
                case["interventions"] = {}
                for split in ("validation", "test"):
                    x, _ = case["splits"][split]
                    changed = x.copy()
                    changed[:, INPUTS.index("y")] = 0.0
                    offset, design, ids = affine_design(case["reference"], changed)[0]
                    target = offset + design @ np.take(coefficients, ids)
                    case["interventions"][split] = changed, target
                result[part].append(case)
    audit_rng = np.random.default_rng(1729)
    result["audit"] = []
    for family, title, formula, base, _ in FAMILIES:
        for index in range(8):
            coefficients = tuple(
                audit_rng.uniform(0.5, 2.0) * audit_rng.choice([-1, 1]) if w else 0.0
                for w in base
            )
            case = _case(
                f"audit_{family}_{index:02d}",
                title,
                formula,
                coefficients,
                audit_rng,
                "audit",
                "y",
            )
            case["family"] = family
            case["interventions"] = {}
            for split in ("validation", "test"):
                x, _ = case["splits"][split]
                changed = x.copy()
                changed[:, INPUTS.index("y")] = 0.0
                offset, design, ids = affine_design(case["reference"], changed)[0]
                case["interventions"][split] = changed, offset + design @ np.take(
                    coefficients, ids
                )
            result["audit"].append(case)
    return result


def save_collection(groups):
    """Store compact columns rather than mostly empty global feature tables."""
    path = ROOT / "data/controlled"
    path.mkdir(exist_ok=True)
    arrays = {}
    metadata = []
    columns = [INPUTS.index(v) for v in ("x", "y")]
    for part, cases in groups.items():
        for case in cases:
            name = case["name"]
            metadata.append(
                dict(
                    name=name,
                    part=part,
                    family=case["family"],
                    formula=case["description"],
                    coefficients=case["true_coefficients"],
                    graph=dict(
                        nodes=case["reference"].nodes, roots=case["reference"].roots
                    ),
                )
            )
            for split, (x, y) in case["splits"].items():
                arrays[f"{name}_{split}"] = np.column_stack((x[:, columns], y))
            for split, (x, y) in case["interventions"].items():
                arrays[f"{name}_do_{split}"] = np.column_stack((x[:, columns], y))
    np.savez_compressed(path / "observations.npz", **arrays)
    (path / "cases.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))


def write_manifest():
    path = ROOT / "data/controlled"
    records = {
        name: hashlib.sha256((path / name).read_bytes()).hexdigest()
        for name in ("cases.json", "observations.npz")
    }
    (path / "manifest.json").write_text(
        json.dumps(
            dict(
                seed=731,
                audit_seed=1729,
                counts=dict(COUNTS, audit=8),
                families=len(FAMILIES),
                noise_relative_std=0.001,
                columns=["x", "y", "f"],
                sha256=records,
            ),
            indent=2,
        )
    )
