"""Evaluate the fixed comparison methods on the same 320 cases as the CNN."""

from hashlib import sha256
import json

import numpy as np
import scipy
from src.more_graphs import OUT, expanded
from src.research_methods import available, catalogue, evaluate, notears, rank, sparse


def run():
    data = expanded()
    library = catalogue(data["train"])
    results = []
    for split in ("audit", "unseen"):
        for case in data[split]:
            context = available(case)
            candidates = library[context["inputs"], context["outputs"]]
            for method, estimator in (
                ("catalogue", lambda: rank(candidates, context)["111"]),
                ("STLSQ", lambda: sparse(context)),
                ("NOTEARS", lambda: notears(context)[0]),
            ):
                try:
                    prediction = estimator()
                    result = evaluate(prediction, case)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    result = evaluate(None, case)
                    result["reason"] = str(exc)
                results.append(
                    dict(case=case["name"], part=split, method=method, **result)
                )
    path = OUT / "baselines.json"
    path.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False))
    files = [path, OUT / "manifest.json"]
    meta = dict(
        numpy=np.__version__,
        scipy=scipy.__version__,
        sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in files},
    )
    (OUT / "baseline_manifest.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    run()
