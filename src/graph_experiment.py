"""Paired comparison of reference graph diversity, holding the batch at 30."""

import argparse
import json
from hashlib import sha256

import torch
from src.data import ROOT
from src.more_graphs import expanded, OUT, ARCHIVE, ADDED, TRANSFER
from src.research_train import train, SEEDS, CONFIGS, model_path
from src.research_methods import available
from src.research_sizes import assess_candidates
from src.differential_experiment import proposals
from src.models import GraphPredictor

EXPERIMENTS = tuple(CONFIGS) + ("wide12", "wide24")


def weights(key, seed):
    if key in CONFIGS:
        return model_path(key, seed)
    return OUT / f"{key}_{seed}.pt"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit_expanded(data, key, seed):
    assert key in ("wide12", "wide24")
    train(
        data,
        seed,
        0.0,
        1000,
        per_family=int(key[-2:]),
        path=weights(key, seed),
        batch_per_family=1,
    )


@torch.no_grad()
def assess(data, key, seed):
    path = weights(key, seed)
    model = GraphPredictor(**CONFIGS.get(key, CONFIGS["base"]))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    new = {eq.name for eq in ADDED + TRANSFER}
    records = []
    for partition in ("audit", "unseen"):
        for case in data[partition]:
            added = case["family"] in new
            if key in CONFIGS and key != "base" and not added:
                continue
            _, candidates = proposals(model, available(case))
            info = assess_candidates(candidates, case)
            records.append(
                dict(
                    case=case["name"],
                    family=case["family"],
                    partition=partition,
                    added=added,
                    **info,
                )
            )
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(model=key, seed=seed, weight_hash=digest(path), records=records)
    (OUT / f"predictions_{key}_{seed}.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    )
    print(
        key,
        seed,
        len(records),
        sum(row["results"]["111"]["exact"] for row in records),
        flush=True,
    )


def manifest():
    files = [
        ARCHIVE / file for file in ("observations.npz", "cases.json", "manifest.json")
    ]
    files.append(OUT.parent / "manifest.json")
    for key in EXPERIMENTS:
        for seed in SEEDS:
            path = weights(key, seed)
            result = OUT / f"predictions_{key}_{seed}.json"
            if digest(path) != json.loads(result.read_text())["weight_hash"]:
                raise ValueError("Stale predictions")
            files.extend([path, path.with_suffix(".json"), result])
    info = dict(
        seeds=SEEDS,
        models=EXPERIMENTS,
        torch=str(torch.__version__),
        sha256={str(f.relative_to(ROOT)): digest(f) for f in files},
    )
    (OUT / "manifest.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "assess", "manifest"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--models", nargs="+", choices=EXPERIMENTS)
    args = parser.parse_args()
    if args.action == "manifest":
        manifest()
    else:
        torch.set_num_threads(2 if args.action == "train" else 1)
        data = expanded()
        for key in args.models or (
            EXPERIMENTS[-2:] if args.action == "train" else EXPERIMENTS
        ):
            for seed in args.seeds:
                (fit_expanded if args.action == "train" else assess)(data, key, seed)
