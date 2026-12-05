"""Parameter generalization benchmark; no model identity is available in feature masks."""

import argparse
import json
import time
import numpy as np
import torch
from src.controlled import collection, save_collection, FAMILIES, write_manifest
from src.data import ROOT, context
from src.models import GraphPredictor, targets, loss
from src.decoding import typed_candidates
from src.numerics import report, fit, predict, errors
from src.selection import select, removal_audit


def encode_contexts(model, cases, windows=4):
    """Average predictions from fixed random windows of the available context only."""
    tables = []
    for case in cases:
        rng = np.random.default_rng(991)
        tables.extend(context(case, rng, 48) for _ in range(windows))
    logits = model(torch.from_numpy(np.stack(tables)))
    return [
        value.reshape(len(cases), windows, *value.shape[1:]).mean(1) for value in logits
    ]


def evaluate(model, cases):
    reports = []
    model.eval()
    with torch.no_grad():
        for case in cases:
            logits = [v[0] for v in encode_contexts(model, [case])]
            proposals = typed_candidates(logits, case)
            selected = select(proposals, case)
            # If no proposal is executable, retain the failure rather than substitute ground truth.
            graph = selected[0] if selected else proposals[0]
            row = report(graph, case)
            row.update(
                name=case["name"],
                family=case["family"],
                top_probability_exact=proposals[0].signature_edges()
                == case["reference"].signature_edges(),
                selection=selected[1] if selected else None,
                proposal_count=len(proposals),
                proposal_coverage=any(
                    g.signature_edges() == case["reference"].signature_edges()
                    for g in proposals
                ),
            )
            if row["valid"]:
                weights, _, ids = fit(graph, *case["splits"]["train"])
                xi, yi = case["interventions"]["test"]
                row["intervention_test"] = errors(yi, predict(graph, xi, weights))
                row["coefficient_relative_error"] = (
                    float(
                        np.linalg.norm(
                            weights - np.take(case["true_coefficients"], ids)
                        )
                        / max(
                            np.linalg.norm(np.take(case["true_coefficients"], ids)),
                            1e-12,
                        )
                    )
                    if row["exact_graph"]
                    else None
                )
                row["deletions"] = removal_audit(graph, case)
            reports.append(row)
    return reports


def run(epochs=1000, seeds=(17, 23, 41)):
    torch.set_num_threads(2)
    groups = collection()
    save_collection(groups)
    write_manifest()
    by_family = [
        [c for c in groups["train"] if c["family"] == family] for family, *_ in FAMILIES
    ]
    destination = ROOT / "outputs/controlled"
    destination.mkdir(exist_ok=True)
    result = dict(
        epochs=epochs,
        seeds=list(seeds),
        counts={k: len(v) for k, v in groups.items()},
        families=len(FAMILIES),
        context_rows=48,
        beam_width=12,
        context_windows=4,
        evaluation_split="audit",
        stop_padding="ignored after first STOP",
        models=[],
    )
    validation = groups["validation"]
    kind = "cnn"
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = GraphPredictor()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
        check_labels = targets(validation, "cpu")
        history = []
        best = None
        best_loss = float("inf")
        started = time.monotonic()
        for epoch in range(1, epochs + 1):
            # Two independent realizations per family; family weight stays balanced.
            batch = [
                family[i]
                for family in by_family
                for i in rng.choice(len(family), 2, replace=False)
            ]
            tables = torch.from_numpy(np.stack([context(c, rng, 48) for c in batch]))
            model.train()
            value = loss(model(tables), targets(batch, "cpu"))
            optimizer.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if epoch % 25 == 0 or epoch == 1:
                model.eval()
                with torch.no_grad():
                    score = float(
                        loss(encode_contexts(model, validation), check_labels)
                    )
                history.append(
                    dict(epoch=epoch, train=float(value.detach()), validation=score)
                )
                if score < best_loss:
                    best_loss = score
                    best = {
                        k: v.detach().clone() for k, v in model.state_dict().items()
                    }
            if epoch % 250 == 0:
                print(seed, kind, epoch, history[-1], flush=True)
        model.load_state_dict(best)
        torch.save(best, destination / f"{kind}_{seed}.pt")
        rows = evaluate(model, groups["audit"])
        record = dict(
            seed=seed,
            kind=kind,
            history=history,
            seconds=time.monotonic() - started,
            cases=rows,
            exact=sum(r["exact_graph"] for r in rows) / len(rows),
            top_probability_exact=sum(r["top_probability_exact"] for r in rows)
            / len(rows),
            valid=sum(r["valid"] for r in rows) / len(rows),
        )
        result["models"].append(record)
        (destination / "results.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        )
        print(
            "RESULT",
            seed,
            kind,
            record["exact"],
            record["top_probability_exact"],
            record["valid"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 41])
    args = parser.parse_args()
    run(args.epochs, args.seeds)
