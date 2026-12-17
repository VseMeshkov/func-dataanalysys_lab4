"""Numerical checks for the structure score and validation-only weight study."""

import unittest
from unittest.mock import patch

import numpy as np

from src.criterion_study import GRID, BASE, best, cross_scores, validation_contexts
from src.expressions import reference_graph
from src.research_methods import compare, graph_similarity, evaluate


class CriterionTests(unittest.TestCase):
    def test_shared_branches_and_argument_order(self):
        def make(formula):
            return reference_graph(("u_x", "u_xx"), ("a", "b"), (formula,))

        grouped = make("a*(u_x + u_xx)")
        separate = make("a*u_x + b*u_xx")
        self.assertAlmostEqual(graph_similarity(grouped, separate), 8 / 26)
        self.assertEqual(compare(grouped, separate)["f1"], 1)
        self.assertEqual(
            graph_similarity(separate, grouped),
            compare(grouped, separate)["similarity"],
        )
        self.assertEqual(graph_similarity(grouped, make("a*(u_xx + u_x)")), 1)
        self.assertLess(graph_similarity(make("u_x - u_xx"), make("u_xx - u_x")), 1)
        self.assertEqual(graph_similarity(None, grouped), 0)
        self.assertEqual(evaluate(None, {})["similarity"], 0)

    def test_edge_penalty_and_intervention(self):
        self.assertEqual(len(set(GRID)), 25)
        self.assertIsNone(best([], BASE))
        for improvement, expected in ((0.009, "short"), (0.011, "long")):
            rows = [("short", (0.1, 5, 0.02)), ("long", (0.1, 6, 0.02 - improvement))]
            self.assertEqual(best(rows, BASE), expected)
            self.assertEqual(best(rows, (BASE[0], 0)), "short")

    def test_validation_isolation(self):
        contexts = list(validation_contexts())
        self.assertEqual(len(contexts), 120)
        for name, data in contexts:
            self.assertTrue(name.startswith("validation_"))
            self.assertEqual(set(data["splits"]), {"train", "validation"})
            self.assertEqual(set(data["interventions"]), {"validation"})
            self.assertFalse({"reference", "family", "true_coefficients"} & data.keys())

    def test_no_reselection_on_holdout_failure(self):
        _, data = next(validation_contexts())
        folds = np.split(np.arange(128), 2)
        first = [("A", (0, 1, 0)), ("B", (1, 2, 1))]
        second = [("B", (2, 2, 2))]
        with patch(
            "src.criterion_study.score_candidates", side_effect=[first, second]
        ) as mock:
            scores = list(cross_scores(["A", "B"], data, folds))
        self.assertEqual(scores[:25], [(p, None) for p in GRID])
        self.assertEqual(scores[25:], [(p, (1, 2, 1)) for p in GRID])
        for call, idx in zip(mock.call_args_list, folds, strict=True):
            for split in ("splits", "interventions"):
                np.testing.assert_array_equal(
                    call.args[1][split]["validation"][1],
                    data[split]["validation"][1][idx],
                )
