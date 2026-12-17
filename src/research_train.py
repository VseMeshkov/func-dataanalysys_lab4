"""Paired CNN training with and without depth-weighted supervision."""

import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F

from src.controlled_experiment import encode_contexts
from src.data import ROOT, context
from src.graph import NODE_START
from src.models import GraphPredictor, targets, loss
from src.research_data import study_data

OUT = ROOT / "outputs/research"
SEEDS = (17, 23, 41)
LAMBDAS = (0.0, 0.5)
SIZES = {
    "small": dict(channels=(8, 12, 12), width=48),
    "base": dict(channels=(16, 24, 24), width=96),
    "large": dict(channels=(32, 48, 48), width=192),
}


VARIANTS = {
    "deepsets": dict(kind="deepsets", channels=(128, 128), width=96),
    "residual": dict(kind="residual", **SIZES["base"]),
    "attention": dict(kind="attention", **SIZES["base"]),
}
CONFIGS = {**SIZES, **VARIANTS}


def model_path(size, seed, lam=0.0, per_family=24):
    directory = OUT if size == "base" else OUT / "sizes" / size
    if per_family != 24:
        directory = OUT / "sizes" / f"{size}_{per_family}"
    return directory / f"cnn_{seed}_{lam:g}.pt"


def depth_weights(graph):
    """Weight a decision by inverse distance to the output in the labelled DAG."""
    depths = dict.fromkeys(graph.roots, 0)
    for i in reversed(range(len(graph.nodes))):
        node = NODE_START + i
        if node in depths:
            for arg in graph.nodes[i][1:]:
                if arg >= NODE_START:
                    depths[arg] = min(depths.get(arg, np.inf), depths[node] + 1)
    return [
        1 / (1 + depths[NODE_START + i]) if NODE_START + i in depths else 0
        for i in range(len(graph.nodes))
    ] + [1.0]


def hierarchy(logits, labels, weights):
    total = 0.0
    for head, target in zip(logits[:3], labels[:3]):
        ce = F.cross_entropy(head.transpose(1, 2), target, reduction="none")
        total = total + (ce * weights).sum() / (
            weights * (target != -100)
        ).sum().clamp_min(1)
    return total


def training_subset(cases, per_family):
    """Nested subsets of the iid training realizations, preserving archive order."""
    counts = {}
    selected = []
    for case in cases:
        family = case["family"]
        count = counts.get(family, 0)
        if count < per_family:
            selected.append(case)
        counts[family] = count + 1
    if per_family < 2 or not counts or min(counts.values()) < per_family:
        raise ValueError("Insufficient realizations for this budget")
    return selected


def train(
    groups,
    seed,
    lam,
    steps,
    size="base",
    per_family=24,
    *,
    path=None,
    batch_per_family=2,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cases = training_subset(groups["train"], per_family)
    families = sorted({c["family"] for c in cases})
    by_family = [[i for i, c in enumerate(cases) if c["family"] == f] for f in families]
    model = GraphPredictor(**CONFIGS[size])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    labels = targets(cases, "cpu")
    weights = torch.zeros_like(labels[0], dtype=torch.float32)
    for i, case in enumerate(cases):
        w = depth_weights(case["reference"])
        weights[i, : len(w)] = torch.tensor(w)
    validation = groups["validation"]
    val_labels = targets(validation, "cpu")
    best_loss = float("inf")
    history = []
    for step in range(1, steps + 1):
        ids = np.concatenate(
            [
                rng.choice(indices, batch_per_family, replace=False)
                for indices in by_family
            ]
        )
        table = torch.from_numpy(np.stack([context(cases[i], rng, 48) for i in ids]))
        batch = [label[ids] for label in labels]
        model.train()
        logits = model(table)
        objective = loss(logits, batch)
        if lam:
            objective = objective + lam * hierarchy(logits, batch, weights[ids])
        optimizer.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 25 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val = float(loss(encode_contexts(model, validation), val_labels))
            history.append(
                dict(step=step, train=float(objective.detach()), validation=val)
            )
            if val < best_loss:
                best_loss = val
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_step = step
    if path is None:
        path = model_path(size, seed, lam, per_family)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best, path)
    info = dict(
        size=size,
        per_family=per_family,
        train_count=len(cases),
        batch_per_family=batch_per_family,
        architecture=CONFIGS[size],
        parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
        seed=seed,
        lambda4=lam,
        steps=steps,
        best_step=best_step,
        history=history,
        families=families,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(path, best_step, best_loss, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--sizes", choices=CONFIGS, nargs="+", default=["base"])
    parser.add_argument("--per-family", type=int, choices=(6, 24), default=24)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(2)
    data = study_data()
    for size in args.sizes:
        for seed in args.seeds:
            for lam in LAMBDAS if size == "base" and args.per_family == 24 else (0.0,):
                train(data, seed, lam, args.steps, size, args.per_family)
