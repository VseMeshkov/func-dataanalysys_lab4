"""Prepared collection and observation contexts; no test values enter training."""

import json
from pathlib import Path
import numpy as np
from src.graph import Graph, INPUTS, OUTPUTS, COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def standardize(values):
    scale = values.std(axis=0)
    return (values - values.mean(axis=0)) / np.where(scale > 1e-10, scale, 1.0)


def load_cases():
    cases = json.loads((ROOT / "data/prepared/cases.json").read_text())
    with np.load(ROOT / "data/prepared/observations.npz", allow_pickle=False) as arrays:
        for case in cases:
            g = case.pop("graph")
            case["reference"] = Graph(tuple(map(tuple, g["nodes"])), tuple(g["roots"]))
            case["splits"] = {
                s: (arrays[f"{case['name']}_{s}_x"], arrays[f"{case['name']}_{s}_y"])
                for s in ("train", "validation", "test")
            }
    return cases


def context(case, rng=None, rows=32, split="train", mask_only=False):
    """Normalize with TRAIN statistics even when encoding a validation/test window."""

    def values(split):
        x, y = case["splits"][split]
        v = np.full((len(x), len(COLUMNS)), np.nan)
        v[:, : len(INPUTS)] = x
        v[:, len(INPUTS) + np.array([OUTPUTS.index(o) for o in case["outputs"]])] = y
        return v

    train = values("train")
    present = np.isfinite(train[0])
    mean = np.zeros(len(COLUMNS))
    scale = np.ones(len(COLUMNS))
    mean[present] = train[:, present].mean(0)
    scale[present] = np.maximum(train[:, present].std(0), 1e-8)
    v = values(split)
    ids = (
        np.arange(rows) % len(v)
        if rng is None
        else rng.choice(len(v), rows, replace=len(v) < rows)
    )
    v = v[ids]
    measured = np.isfinite(v)
    normalized = np.clip(np.where(measured, (v - mean) / scale, 0.0), -10, 10)
    if mask_only:
        normalized[:] = 0
    target = np.zeros_like(v)
    target[:, len(INPUTS) + np.array([OUTPUTS.index(o) for o in case["outputs"]])] = 1
    return np.stack((normalized, measured, target), axis=1).astype(np.float32)
