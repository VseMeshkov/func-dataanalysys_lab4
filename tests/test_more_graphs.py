"""Independent checks of solver outputs, expanded splits and selection."""

import json
import unittest
import numpy as np

from src.more_graphs import ADDED, TRANSFER, COLLECTION, ARCHIVE, expanded, simulate
from src.expressions import reference_graph
from src.differential import as_table
from src.numerics import predict, fit
from src.research_methods import inventory
from src.research_train import training_subset


class MoreGraphTests(unittest.TestCase):
    def test_all_structures_differ(self):
        signatures = []
        for eq in COLLECTION:
            graph = reference_graph(eq.inputs, eq.parameters, (eq.formula,))
            sig = inventory(graph)
            self.assertNotIn(sig, signatures, eq.name)
            signatures.append(sig)
        self.assertEqual(len(signatures), 40)

    def test_solvers_and_interventions(self):
        for eq in ADDED + TRANSFER:
            with self.subTest(family=eq.name):
                weights = np.array([np.mean(bounds) for bounds in eq.bounds])
                g = reference_graph(eq.inputs, eq.parameters, (eq.formula,))
                outputs = []
                for changed in (False, True):
                    clean = simulate(
                        eq, weights, np.random.default_rng(731), 128, changed
                    )
                    x, y = as_table(clean, eq.inputs)
                    outputs.append(y)
                    np.testing.assert_allclose(predict(g, x, weights), y, atol=1e-10)
                    if not changed:
                        np.testing.assert_allclose(fit(g, x, y)[0], weights, atol=1e-9)
                self.assertFalse(np.allclose(*outputs))

    def test_expanded_partitions(self):
        groups = expanded()
        self.assertEqual(
            {k: len(v) for k, v in groups.items()},
            dict(train=720, validation=120, audit=240, unseen=80),
        )
        families = {k: {row["family"] for row in v} for k, v in groups.items()}
        self.assertEqual(families["train"], families["audit"])
        self.assertEqual(families["train"], families["validation"])
        self.assertTrue(families["train"].isdisjoint(families["unseen"]))
        self.assertEqual(len(families["unseen"]), 10)
        self.assertEqual(len(training_subset(groups["train"], 12)), 360)
        self.assertEqual(
            len({c["name"] for cases in groups.values() for c in cases}), 1160
        )
        self.assertEqual(
            len(
                {
                    c["splits"]["train"][1].tobytes()
                    for cases in groups.values()
                    for c in cases
                }
            ),
            1160,
        )
        archive = json.loads((ARCHIVE / "cases.json").read_text())
        self.assertEqual(len(archive), 588)
