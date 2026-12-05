"""Checks numerical validity, leakage boundaries and actual CNN invariance."""

import copy
import unittest
import numpy as np
import torch
from src.data import load_cases, context
from src.graph import INPUTS, NODE_START
from src.expressions import reference_graph
from src.synthetic import synthetic_collection
from src.numerics import fit, predict, affine_design, physical_intervention
from src.models import GraphPredictor, decode


class PipelineTests(unittest.TestCase):
    def test_reference_quality(self):
        for case in load_cases():
            w, _, _ = fit(case["reference"], *case["splits"]["train"])
            for split in ("validation", "test"):
                x, y = case["splits"][split]
                error = np.linalg.norm(
                    predict(case["reference"], x, w) - y
                ) / np.linalg.norm(y)
                self.assertLessEqual(error, 0.1, case["name"])

    def test_affine_solver_and_reject_nonlinearity(self):
        x = np.full((40, len(INPUTS)), np.nan)
        x[:, INPUTS.index("x")] = np.linspace(-2, 2, 40)
        graph = reference_graph(("x",), ("a",), ("a*x",))
        y = 3 * x[:, INPUTS.index("x"), None]
        w, _, _ = fit(graph, x, y)
        np.testing.assert_allclose(w, [3.0], rtol=1e-12)
        nonlinear = reference_graph(("x",), ("a",), ("a*a*x",))
        self.assertIsNotNone(affine_design(nonlinear, x)[1])

    def test_no_test_values_in_context_or_fit(self):
        case = load_cases()[0]
        changed = copy.deepcopy(case)
        changed["splits"]["test"][0][:] = 123456.0
        changed["splits"]["test"][1][:] = -9876.0
        np.testing.assert_array_equal(context(case), context(changed))
        np.testing.assert_array_equal(
            fit(case["reference"], *case["splits"]["train"])[0],
            fit(changed["reference"], *changed["splits"]["train"])[0],
        )

    def test_rows_are_permutation_invariant_and_graph_acyclic(self):
        torch.manual_seed(1)
        model = GraphPredictor().eval()
        case = load_cases()[0]
        a = torch.from_numpy(context(case)[None])
        permutation = torch.randperm(a.shape[1])
        with torch.no_grad():
            original = model(a)
            shuffled = model(a[:, permutation])
        for x, y in zip(original, shuffled):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)
        graph = decode([v[0] for v in original], case)
        for i, (_, a, b) in enumerate(graph.nodes):
            self.assertLess(a, NODE_START + i)
            self.assertLess(b, NODE_START + i)

    def test_holdouts_disjoint_and_physical_intervention(self):
        training, heldout = synthetic_collection()
        signatures = [c["reference"].signature_edges() for c in training]
        for c in heldout:
            self.assertNotIn(c["reference"].signature_edges(), signatures)
            metric = physical_intervention(c["reference"], c)
            if c["zero_columns"]:
                self.assertEqual(metric["status"], "ok")
                self.assertLess(metric["relative_l2"], 0.01)


class ControlledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.controlled import collection

        cls.groups = collection()

    def test_independent_realizations_share_schema(self):
        names = []
        coefficients = []
        for part, cases in self.groups.items():
            self.assertEqual(len({c["family"] for c in cases}), 11)
            for c in cases:
                self.assertEqual(c["inputs"], ("x", "y"))
                self.assertEqual(c["outputs"], ("f",))
                self.assertEqual(c["parameter_names"], ("a", "b"))
                names.append(c["name"])
                coefficients.append(tuple(c["true_coefficients"]))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(coefficients), len(set(coefficients)))

    def test_selection_does_not_read_test_or_reference(self):
        from src.selection import objective, select

        case = self.groups["validation"][20]
        graph = case["reference"]
        original = objective(graph, case)
        changed = copy.deepcopy(case)
        changed["splits"]["test"][0][:] = float("nan")
        changed["splits"]["test"][1][:] = 1e30
        changed["interventions"]["test"][1][:] = -1e30
        changed.pop("reference")
        changed.pop("true_coefficients")
        self.assertEqual(original, objective(graph, changed))
        self.assertIsNotNone(select([graph], changed))

    def test_intervention_recalculates_response(self):
        case = next(c for c in self.groups["test"] if c["family"] == "sum")
        x, y = case["interventions"]["test"]
        w = case["true_coefficients"]
        np.testing.assert_array_equal(x[:, INPUTS.index("y")], 0.0)
        np.testing.assert_allclose(y[:, 0], w[0] * x[:, INPUTS.index("x")], atol=1e-12)


class DecoderTests(unittest.TestCase):
    def test_exactly_one_stop_and_ignore_padding(self):
        from src.models import targets
        from src.graph import OPS

        case = load_cases()[0]
        op, first, second, roots = targets([case], "cpu")
        count = len(case["reference"].nodes)
        self.assertEqual(int((op == OPS.index("STOP")).sum()), 1)
        self.assertEqual(int(op[0, count]), OPS.index("STOP"))
        self.assertTrue(torch.all(op[0, count + 1 :] == -100))

    def test_beam_is_deterministic_typed_and_label_independent(self):
        from src.decoding import typed_candidates
        from src.controlled import collection

        case = collection()["validation"][0]
        torch.manual_seed(7)
        logits = [
            v[0] for v in GraphPredictor().eval()(torch.from_numpy(context(case)[None]))
        ]
        first = typed_candidates(logits, case, beam_width=4)
        independent = {
            "inputs": case["inputs"],
            "outputs": case["outputs"],
            "parameter_names": case["parameter_names"],
        }
        self.assertEqual(first, typed_candidates(logits, independent, beam_width=4))
        for graph in first:
            for i, (_, a, b) in enumerate(graph.nodes):
                self.assertLess(a, NODE_START + i)
                self.assertLess(b, NODE_START + i)
            _, reason = affine_design(graph, case["splits"]["train"][0])
            self.assertTrue(reason is None or "Нелинейность" not in reason)

    def test_audit_is_separate(self):
        from src.controlled import collection

        groups = collection()
        self.assertEqual(len(groups["audit"]), 88)
        self.assertEqual(len(groups["train"]), 264)
        # No realization name or coefficients are reused across the four partitions.
        seen = set()
        for part in groups.values():
            for case in part:
                key = tuple(case["true_coefficients"])
                self.assertNotIn(key, seen)
                seen.add(key)


if __name__ == "__main__":
    unittest.main()
