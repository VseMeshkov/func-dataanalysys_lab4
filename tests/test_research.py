"""Numerical checks and isolation of the research audit."""

import unittest

import numpy as np
import torch

from src.expressions import reference_graph
from src.graph import COLUMNS, Graph, INPUTS, NODE_START
from src.models import GraphPredictor
from src.research_sizes import assess_candidates
from src.numerics import fit, predict
from src.research_controls import grid_table, wave_design
from src.research_data import EXTRA, HELD_OUT, generate, study_data, as_table, EQUATIONS
from src.research_methods import (
    available,
    catalogue,
    compare,
    evaluate,
    notears,
    rank,
    sparse,
    terms,
)
from src.research_train import (
    SIZES,
    VARIANTS,
    depth_weights,
    hierarchy,
    training_subset,
)


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = study_data()

    def test_cnn_widths_preserve_heads(self):
        sample = torch.zeros(2, 48, 3, len(COLUMNS))
        baseline = GraphPredictor()
        shapes = [logits.shape for logits in baseline(sample)]
        counts = {"small": 243987, "base": 519755, "large": 1180443}
        for size, config in SIZES.items():
            model = GraphPredictor(**config)
            if size == "base":
                model.load_state_dict(baseline.state_dict())
            self.assertEqual(sum(p.numel() for p in model.parameters()), counts[size])
            self.assertEqual([x.shape for x in model(sample)], shapes)

    def test_new_encoders_preserve_row_symmetry_and_head_shapes(self):
        rng = torch.Generator().manual_seed(173)
        x = torch.randn(3, 48, 3, len(COLUMNS), generator=rng)
        order = torch.randperm(48, generator=rng)
        expected_shapes = [part.shape for part in GraphPredictor()(x)]
        counts = {"deepsets": 526683, "attention": 522891, "residual": 523259}
        for name, config in VARIANTS.items():
            with self.subTest(model=name):
                model = GraphPredictor(**config).eval()
                logits = model(x)
                self.assertEqual([part.shape for part in logits], expected_shapes)
                self.assertEqual(
                    sum(p.numel() for p in model.parameters()), counts[name]
                )
                for plain, permuted in zip(logits, model(x[:, order]), strict=True):
                    torch.testing.assert_close(plain, permuted, atol=1e-6, rtol=1e-5)
                sum(part.square().mean() for part in logits).backward()
                for param in model.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())

    def test_budget_subsets_preserve_families(self):
        from collections import Counter

        train = self.groups["train"]
        small = training_subset(train, 6)
        self.assertEqual(len(small), 90)
        self.assertEqual(
            Counter(c["family"] for c in small), {c["family"]: 6 for c in train}
        )
        self.assertEqual(
            [id(c) for c in training_subset(train, 24)], list(map(id, train))
        )
        self.assertLess(set(map(id, small)), set(map(id, train)))
        with self.assertRaises(ValueError):
            training_subset(train, 25)

    def test_rejected_candidates_never_become_reference(self):
        case = self.groups["audit"][0]
        bad = Graph((("LOG", len(INPUTS), -1),), (NODE_START,))
        failed = assess_candidates([bad], case)
        self.assertIsNone(failed["selected_rank"])
        self.assertEqual(failed["rejected"], 1)
        self.assertFalse(failed["exact_in_beam"])
        self.assertFalse(any(x["valid"] for x in failed["results"].values()))
        mixed = assess_candidates([bad, case["reference"]], case)
        self.assertTrue(mixed["exact_among_valid"])
        self.assertFalse(mixed["results"]["top"]["valid"])
        self.assertEqual(mixed["selected_rank"], 2)
        self.assertTrue(mixed["results"]["111"]["exact"])

    def test_new_solutions_and_interventions(self):
        for eq in EXTRA + HELD_OUT:
            w = np.array([np.mean(bounds) for bounds in eq.bounds])
            graph = reference_graph(eq.inputs, eq.parameters, (eq.formula,))
            values = []
            for changed in (False, True):
                data = generate(eq, w, np.random.default_rng(68), 128, changed)
                values.append(data)
                x, y = as_table(data, eq.inputs)
                np.testing.assert_allclose(predict(graph, x, w), y, atol=1e-10)
                if not changed:
                    np.testing.assert_allclose(fit(graph, x, y)[0], w, atol=1e-9)
            self.assertFalse(np.allclose(values[0][:, -1], values[1][:, -1]), eq.name)

    def test_disjoint_families_and_realizations(self):
        groups = self.groups
        self.assertEqual(
            [len(groups[p]) for p in ("train", "validation", "audit", "unseen")],
            [360, 60, 120, 32],
        )

        def families(p):
            return {c["family"] for c in groups[p]}

        self.assertEqual(families("train"), families("audit"))
        self.assertFalse(
            (families("train") | families("validation")) & families("unseen")
        )
        library = catalogue(groups["train"])
        for c in groups["unseen"]:
            self.assertNotIn(c["reference"], library[c["inputs"], c["outputs"]])
        hashes = {
            c["splits"]["train"][1].tobytes()
            for cases in groups.values()
            for c in cases
        }
        self.assertEqual(len(hashes), 572)

    def test_selection_only_observes_context(self):
        c = self.groups["unseen"][0]
        a = available(c)
        self.assertEqual(set(a["splits"]), {"train", "validation"})
        self.assertEqual(set(a["interventions"]), {"validation"})
        self.assertFalse(set(a) & {"reference", "true_coefficients", "family", "name"})
        self.assertEqual(len(rank([sparse(a)], a)), 7)
        bad = Graph((("LOG", len(INPUTS), -1),), (NODE_START,))
        self.assertTrue(all(g is None for g in rank([bad], a).values()))
        self.assertFalse(evaluate(None, c)["valid"])

    def test_terms_and_edit_counts(self):
        def graph(f):
            return reference_graph(("u_x", "u_xx"), ("a", "b"), (f,))

        first = graph("a*(u_x + u_xx)")
        second = graph("a*u_x + b*u_xx")
        self.assertEqual(terms(first), terms(second))
        self.assertTrue(compare(first, graph("a*(u_xx + u_x)"))["exact"])
        self.assertEqual(compare(first, second)["level"], "Все члены")
        self.assertGreater(compare(first, second)["add_vertices"], 0)
        self.assertEqual(
            compare(first, second)["add_edges"], compare(second, first)["remove_edges"]
        )
        self.assertEqual(compare(first, graph("a*u_x"))["level"], "Часть членов")
        self.assertEqual(terms(graph("u_x*u_x")), {"u_x*u_x"})

    def test_depth_supervision_and_padding(self):
        graph = reference_graph(("u_x", "u_xx"), ("a",), ("a*(u_x+u_xx)",))
        self.assertEqual(depth_weights(graph), [0.5, 1.0, 1.0])
        logits = [torch.zeros(1, 3, 2, requires_grad=True) for _ in range(3)]
        targets = [torch.tensor([[0, 0, -100]])] * 3
        hierarchy(logits, targets, torch.tensor([[0.5, 1.0, 0.0]])).backward()
        self.assertEqual(float(logits[0].grad[0, 2, 0]), 0.0)
        self.assertAlmostEqual(
            float(logits[0].grad[0, 1, 0] / logits[0].grad[0, 0, 0]), 2.0
        )

    def test_notears_sink_and_constraint(self):
        case = next(c for c in self.groups["audit"] if c["family"] == "transport")
        graph, w, h = notears(available(case))
        np.testing.assert_array_equal(w[-1], np.zeros(len(w)))
        self.assertLess(h, 1e-8)
        self.assertEqual(terms(graph), {"u_x", "u_xx"})

    def test_grid_convergence_and_wave_rank(self):
        eq = next(e for e in EQUATIONS if e.name == "transport")
        errors = []
        for n in (16, 64):
            x, y = grid_table(eq, (0.1, 0.75), 33, n, n, 0.0, False)
            xd, yd = grid_table(eq, (0.1, 0.75), 33, n, n, 0.0, True)
            errors.append(np.nanmean((x - xd) ** 2) + np.mean((y - yd) ** 2))
        self.assertLess(errors[1], errors[0] / 20)
        records = wave_design(4)
        self.assertTrue(
            all(r["rank"] == 1 for r in records if r["strategy"] == "single")
        )
        self.assertTrue(
            all(
                r["terms"] == 3 and r["l2"] < 0.002
                for r in records
                if r["strategy"] == "axes"
            )
        )
